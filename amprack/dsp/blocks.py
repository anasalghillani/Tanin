"""The effect blocks.

Convention:

*   Mono blocks take and return ``(n,)`` float64.
*   Stereo blocks take and return ``(2, n)`` float64.
*   ``prepare(sr, max_block)`` allocates. ``process()`` does not allocate
    anything that scales with anything but the block.
*   Every block has ``enabled``; when false it must be *transparent*, not
    merely quiet. The offline harness asserts bit-exactness on bypass.

Parameters are plain attributes. The UI writes them from another thread and
the audio thread reads them once per block; in CPython a float attribute store
is atomic, so no lock is needed and none is used. Anything that would resize
a buffer goes through a command queue instead (see engine.py).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter, sosfilt

from .core import (
    Biquad,
    BiquadCascade,
    DCBlocker,
    DelayLine,
    LFO,
    OnePole,
    Oversampler,
    SHAPERS,
    SmoothedParam,
    _rbj,
    clampf,
    db2lin,
)


class Block:
    """Base class. Subclasses override prepare/reset/_process."""

    name = "block"
    stereo = False

    def __init__(self):
        self.enabled = True
        self.sr = 48000.0
        self.max_block = 512

    def prepare(self, sr: float, max_block: int) -> None:
        self.sr = float(sr)
        self.max_block = int(max_block)

    def reset(self) -> None:
        pass

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return x
        n = x.shape[-1]
        if n > self.max_block or n == 0:
            # Larger than we sized for: hand it on untouched rather than
            # allocate on the audio thread. One un-effected block beats a click.
            return x
        return self._process(x, n)

    def _process(self, x: np.ndarray, n: int) -> np.ndarray:  # pragma: no cover
        return x


# ==========================================================================
# Noise gate
# ==========================================================================

class NoiseGate(Block):
    """Hysteresis gate.

    The old gate mapped a 1 ms envelope straight onto gain through a soft
    knee. A 1 ms envelope ripples at twice the note's frequency, so as a low
    note decayed through the knee the gain rippled with it (audible flutter)
    and the gate re-opened on every ripple peak.

    Now: a fast and a slow envelope (the larger wins, so the pick attack is
    caught in ~0.5 ms but the envelope does not sag between cycles), and a
    two-threshold switch -- it opens at the threshold and only closes once the
    envelope falls 8 dB below it. The 0/1 result is then smoothed with the
    attack and release times, so the close is a clean fade.
    """

    name = "gate"
    HYSTERESIS_DB = 8.0

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.threshold_db = -55.0
        self.attack_ms = 2.0
        self.release_ms = 120.0
        self._det_fast = OnePole(0.5)
        self._det_slow = OnePole(15.0)
        self._smooth = OnePole(2.0)
        self._rel = OnePole(120.0)
        self._open = 0.0

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        for f in (self._det_fast, self._det_slow, self._smooth, self._rel):
            f.prepare(sr, 1)
        self._idx = np.arange(max_block)
        self.reset()

    def reset(self):
        for f in (self._det_fast, self._det_slow, self._smooth, self._rel):
            f.reset()
        self._open = 0.0

    def _process(self, x, n):
        rect = np.abs(x)
        env = np.maximum(self._det_fast.process(rect), self._det_slow.process(rect))
        thr_open = db2lin(self.threshold_db)
        thr_close = thr_open * db2lin(-self.HYSTERESIS_DB)

        # Hysteresis, vectorised: mark samples that force open (1) or closed
        # (0), then carry the last decision forward across the in-between
        # samples (and across the block boundary via self._open).
        decided = (env > thr_open) | (env < thr_close)
        last = np.where(decided, self._idx[:n], -1)
        np.maximum.accumulate(last, out=last)
        state = np.where(env > thr_open, 1.0, 0.0)
        target = np.where(last >= 0, state[np.maximum(last, 0)], self._open)
        self._open = float(target[-1])

        # Asymmetric ballistics without a per-sample branch: run a fast and a
        # slow smoother and take the larger. A rising target is tracked by the
        # fast one (snappy open); a falling target is held up by the slow one
        # (long, natural close). Choosing per block instead would make the
        # result depend on buffer size.
        self._smooth.set_tau(self.attack_ms)
        self._rel.set_tau(self.release_ms)
        gs = np.maximum(self._smooth.process(target), self._rel.process(target))
        return x * gs


# ==========================================================================
# Compressor
# ==========================================================================

class Compressor(Block):
    name = "comp"

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.threshold_db = -20.0
        self.ratio = 4.0
        self.attack_ms = 8.0
        self.release_ms = 150.0
        self.makeup_db = 0.0
        self.mix = 1.0
        self.gain_reduction_db = 0.0  # telemetry for the UI meter
        self._det = OnePole(1.0)
        self._att = OnePole(8.0)
        self._rel = OnePole(150.0)
        self._gain = SmoothedParam(1.0)

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        for f in (self._det, self._att, self._rel):
            f.prepare(sr, 1)
        self._gain.prepare(max_block)
        self.reset()

    def reset(self):
        self._det.reset()
        self._att.reset()
        self._rel.reset(0.0)

    def _process(self, x, n):
        env = self._det.process(np.abs(x))
        env_db = 20.0 * np.log10(env + 1e-9)
        over = env_db - self.threshold_db
        # Soft knee, 6 dB wide.
        knee = 6.0
        gr_db = np.where(
            over <= -knee / 2, 0.0,
            np.where(
                over >= knee / 2,
                over * (1.0 / self.ratio - 1.0),
                ((1.0 / self.ratio - 1.0) * (over + knee / 2) ** 2) / (2 * knee),
            ),
        )
        # Attack/release ballistics on the gain-reduction curve.
        self._att.set_tau(self.attack_ms)
        self._rel.set_tau(self.release_ms)
        fast = self._att.process(gr_db)
        slow = self._rel.process(gr_db)
        # Take whichever is currently *more* reduction: attack wins going down,
        # release wins coming back up.
        smoothed = np.minimum(fast, slow)
        self.gain_reduction_db = float(smoothed[-1])
        g = 10.0 ** ((smoothed + self.makeup_db) / 20.0)
        wet = x * g
        if self.mix >= 0.999:
            return wet
        return x * (1.0 - self.mix) + wet * self.mix


# ==========================================================================
# Drive pedal
# ==========================================================================

DRIVE_MODELS = {
    # name        shaper   hp_hz  lp_hz  gain_range  bias   post_lp
    "Screamer": ("diode", 720.0, 6000.0, (1.0, 90.0), 0.00, 7000.0),
    "Boost":    ("tanh",  120.0, 9000.0, (1.0, 12.0), 0.00, 9000.0),
    "Rat":      ("diode", 240.0, 7000.0, (2.0, 400.0), 0.05, 6000.0),
    "Muff":     ("hard",  180.0, 6000.0, (4.0, 600.0), 0.02, 5000.0),
    "Fuzz":     ("fold",   90.0, 8000.0, (6.0, 900.0), 0.18, 4500.0),
}


class Drive(Block):
    name = "drive"

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.model = "Screamer"
        self.drive = 0.35       # 0..1
        self.tone = 0.5         # 0..1
        self.level = 0.5        # 0..1
        self.mix = 1.0
        self._hp = Biquad("highpass", 720.0, 0.707)
        # First order like the real one-pot tone controls (see core._rbj).
        self._tone_lp = Biquad("lowpass1", 5500.0)
        self._post_lp = Biquad("lowpass", 6000.0, 0.707)
        self._dc = DCBlocker()
        self._os = Oversampler()
        self._out = SmoothedParam(1.0)

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._hp.prepare(sr, 1)
        self._tone_lp.prepare(sr, 1)
        self._post_lp.prepare(sr, 1)
        self._dc.prepare(sr, 1)
        self._os.prepare(sr, max_block)
        self._out.prepare(max_block)
        self._out.snap(1.0)

    def reset(self):
        self._hp.reset()
        self._tone_lp.reset()
        self._post_lp.reset()
        self._dc.reset()
        self._os.reset()

    def _process(self, x, n):
        shaper_name, hp, lp, grange, bias, post_lp = DRIVE_MODELS.get(
            self.model, DRIVE_MODELS["Screamer"]
        )
        shaper = SHAPERS[shaper_name]
        self._hp.set(f0=hp)
        pre = self._hp.process(x)

        gmin, gmax = grange
        gain = gmin * (gmax / gmin) ** clampf(self.drive, 0.0, 1.0)

        up = self._os.up(pre)
        if shaper_name == "tube":
            shaped = shaper(up, gain, bias)
        elif bias:
            # Bias offsets the signal *into* the clipper (in units of the
            # clipping threshold), so one half-cycle clips earlier than the
            # other -- that asymmetry is what makes even harmonics. Adding it
            # after the shaper (the old code) was just DC, which the DC
            # blocker then removed, so the knob did nothing. The static
            # offset shaper(bias) is subtracted so engaging the pedal does
            # not thump.
            b_in = bias / gain
            shaped = shaper(up + b_in, gain)
            shaped -= shaper(np.array([b_in]), gain)[0]
        else:
            shaped = shaper(up, gain)
        wet = self._os.down(shaped)
        wet = self._dc.process(wet)

        # Tone: sweep a first-order lowpass, 600 Hz (dark) to 12 kHz (open).
        # It was a 12 dB/oct lowpass at 1.4 kHz at noon: muffled.
        self._tone_lp.set(f0=600.0 * (20.0 ** clampf(self.tone, 0.0, 1.0)))
        self._post_lp.set(f0=post_lp)
        wet = self._post_lp.process(self._tone_lp.process(wet))

        # Compensate for the huge gain swing so the level knob stays useful.
        comp = 1.0 / (1.0 + math.log10(gain) * 0.35)
        self._out.set(db2lin(-20.0 + 26.0 * clampf(self.level, 0.0, 1.0)) * comp * 4.0)
        wet = wet * self._out.ramp(n)

        if self.mix >= 0.999:
            return wet
        return x * (1.0 - self.mix) + wet * self.mix


# ==========================================================================
# Amplifier
# ==========================================================================

class AmpModel:
    """Static voicing description for one amp. No state, safe to share."""

    def __init__(self, name, stages, stage_gain, bias, input_hp, coupling_lp,
                 tone_bass, tone_mid, tone_mid_q, tone_treble, out_lp, gain_range,
                 shaper="tube", stage_hp=30.0, stage_lp_ratio=1.5, stack=None,
                 stack_pre=False, single_tone=False, geq=(), power=0.0,
                 power_asym=0.0, bright_db=0.0, master=True, family=""):
        self.name = name
        self.stages = stages
        self.stage_gain = stage_gain
        self.bias = bias
        self.input_hp = input_hp
        self.coupling_lp = coupling_lp
        self.tone_bass = tone_bass
        self.tone_mid = tone_mid
        self.tone_mid_q = tone_mid_q
        self.tone_treble = tone_treble
        self.out_lp = out_lp
        self.gain_range = gain_range
        self.shaper = shaper
        # Inter-stage voicing (see Amp.interstage): the coupling-cap highpass
        # and Miller-capacitance lowpass between gain stages.
        self.stage_hp = stage_hp
        self.stage_lp = coupling_lp * stage_lp_ratio
        # Circuit-modelled voicings (amprack/dsp/voicings.py). The four
        # original models leave all of these at their defaults and take
        # exactly the code path they always did.
        self.stack = stack            # passive TMB stack type, or None: shelves
        self.stack_pre = stack_pre    # stack before the gain stages (Cali Lead)
        self.single_tone = single_tone  # one Tone knob (tweed): Treble sweeps it
        self.geq = tuple(geq)         # fixed voicing EQ: ((hz, db), ...)
        self.power = power            # power-amp drive; 0 = clean power amp
        self.power_asym = power_asym  # single-ended / class A asymmetry
        self.bright_db = bright_db    # bright cap: fades as Gain comes up
        self.master = master          # False: no master volume on the real amp
        self.family = family


AMP_MODELS = {
    "Clean": AmpModel(
        "Clean", stages=2, stage_gain=0.65, bias=0.06, input_hp=45.0,
        coupling_lp=12000.0, tone_bass=95.0, tone_mid=500.0, tone_mid_q=0.6,
        tone_treble=3200.0, out_lp=9000.0, gain_range=(0.8, 14.0),
        stage_hp=20.0),
    "Crunch": AmpModel(
        "Crunch", stages=3, stage_gain=0.8, bias=0.10, input_hp=70.0,
        coupling_lp=9000.0, tone_bass=110.0, tone_mid=650.0, tone_mid_q=0.7,
        tone_treble=2800.0, out_lp=7000.0, gain_range=(1.5, 60.0),
        stage_hp=35.0),
    "Lead": AmpModel(
        "Lead", stages=4, stage_gain=0.95, bias=0.13, input_hp=90.0,
        coupling_lp=7000.0, tone_bass=120.0, tone_mid=750.0, tone_mid_q=0.8,
        tone_treble=2600.0, out_lp=6200.0, gain_range=(3.0, 220.0),
        stage_hp=60.0),
    "Metal": AmpModel(
        "Metal", stages=4, stage_gain=1.05, bias=0.08, input_hp=115.0,
        coupling_lp=6000.0, tone_bass=130.0, tone_mid=800.0, tone_mid_q=1.0,
        tone_treble=3000.0, out_lp=5600.0, gain_range=(6.0, 600.0),
        stage_hp=90.0),
}


class Amp(Block):
    """Cascaded-gain-stage preamp, passive-style tone stack, power-amp sag."""

    name = "amp"

    # Inter-stage coupling filters (audit item 12). In a real preamp every
    # gain stage is followed by a coupling capacitor (a highpass: keeps low
    # end from piling up and farting out the next stage) and the valve's
    # Miller capacitance (a lowpass: takes the fizz off before it is clipped
    # again). They were allocated but never run. True = on, the new voicing;
    # False = the previous sound, kept so the two can be A/B'd -- see
    # tools/ab_amp.py. Class-level so flipping Amp.interstage switches all.
    interstage = True

    def __init__(self):
        super().__init__()
        self.enabled = True
        self.model = "Crunch"
        self.gain = 0.45
        self.bass = 0.5
        self.mid = 0.5
        self.treble = 0.5
        self.presence = 0.35
        self.master = 0.5
        self.sag = 0.3

        self._in_hp = Biquad("highpass", 70.0, 0.707)
        self._couple = [Biquad("lowpass", 9000.0, 0.707) for _ in range(6)]
        self._stage_hp = [Biquad("highpass", 30.0, 0.707) for _ in range(6)]
        self._bass = Biquad("lowshelf", 110.0, 0.707)
        self._mid = Biquad("peak", 650.0, 0.7)
        self._treble = Biquad("highshelf", 2800.0, 0.707)
        self._presence = Biquad("highshelf", 5200.0, 0.707)
        self._out_lp = Biquad("lowpass", 7000.0, 0.707)
        self._dc = DCBlocker()
        self._os = Oversampler()
        self._sag_env = OnePole(60.0)
        self._master = SmoothedParam(0.5)
        self.output_level = 0.0  # telemetry
        # Circuit-modelled voicings only.
        from .tonestack import ToneStack
        self._stack = ToneStack()
        self._bright = Biquad("highshelf", 2500.0, 0.707, 0.0)
        self._single = Biquad("lowpass1", 5000.0)   # treble bleed: first order
        self._geq = [Biquad("peak", 1000.0, 0.9, 0.0) for _ in range(5)]
        self._os_pa = Oversampler()

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        for f in (self._in_hp, self._bass, self._mid, self._treble,
                  self._presence, self._out_lp):
            f.prepare(sr, 1)
        # _couple[0] is the post-preamp lowpass at the base rate; the rest,
        # and the stage highpasses, live inside the oversampled loop.
        self._couple[0].prepare(sr, 1)
        for f in self._couple[1:] + self._stage_hp:
            f.prepare(sr * self._os.factor, 1)
        self._dc.prepare(sr, 1)
        self._os.prepare(sr, max_block)
        self._sag_env.prepare(sr, 1)
        self._sag_env.reset()
        self._master.prepare(max_block)
        self._master.snap(db2lin(-12.0))
        self._stack.prepare(sr)
        for f in [self._bright, self._single] + self._geq:
            f.prepare(sr, 1)
        self._os_pa.prepare(sr, max_block)

    def reset(self):
        for f in (self._in_hp, self._bass, self._mid, self._treble,
                  self._presence, self._out_lp):
            f.reset()
        for f in self._couple:
            f.reset()
        for f in self._stage_hp:
            f.reset()
        self._dc.reset()
        self._os.reset()
        self._sag_env.reset()
        self._stack.reset()
        for f in [self._bright, self._single] + self._geq:
            f.reset()
        self._os_pa.reset()

    def _voicing_eq(self, sig, m, geq=True):
        """Tone section of a circuit-modelled voicing."""
        if m.single_tone:
            # One tone knob: a treble bleed sweeping a gentle low-pass.
            self._single.set(f0=1100.0 * (10.0 ** clampf(self.treble, 0.0, 1.0)))
            sig = self._single.process(sig)
        else:
            self._stack.set(m.stack, self.treble, self.mid, self.bass)
            sig = self._stack.process(sig)
        if geq:
            for i, (f0, db) in enumerate(m.geq[:5]):
                self._geq[i].set(f0=f0, gain_db=db)
                sig = self._geq[i].process(sig)
        return sig

    def _process(self, x, n):
        m = AMP_MODELS.get(self.model, AMP_MODELS["Crunch"])
        shaper = SHAPERS[m.shaper]
        modelled = m.stack is not None or m.single_tone

        self._in_hp.set(f0=m.input_hp)
        sig = self._in_hp.process(x)
        if m.bright_db:
            # Bright cap across the gain pot: loud at low gain, gone at full.
            self._bright.set(gain_db=m.bright_db * (1.0 - clampf(self.gain, 0.0, 1.0)))
            sig = self._bright.process(sig)
        if modelled and m.stack_pre:
            # Stack in front of the cascaded lead stages: the EQ shapes what
            # gets distorted rather than the distortion.
            sig = self._voicing_eq(sig, m, geq=False) * 2.0

        gmin, gmax = m.gain_range
        total = gmin * (gmax / gmin) ** clampf(self.gain, 0.0, 1.0)
        per_stage = total ** (1.0 / m.stages) * m.stage_gain

        # Power-amp sag: a loud passage pulls the rail down, which compresses
        # the attack and is a big part of why a cranked amp "breathes".
        if self.sag > 0.001:
            env = self._sag_env.process(np.abs(sig))
            sag_gain = 1.0 / (1.0 + env * self.sag * 3.0)
        else:
            sag_gain = 1.0

        up = self._os.up(sig)
        inter = self.interstage
        for i in range(m.stages):
            if m.shaper == "tube":
                up = shaper(up, per_stage, m.bias * (1.0 if i % 2 == 0 else -0.6))
            else:
                up = shaper(up, per_stage)
            up *= 0.85  # inter-stage attenuation, keeps later stages in range
            if inter and i < m.stages - 1:
                # Between stages, at the oversampled rate so the lowpass acts
                # on the harmonics the previous stage just made.
                hp = self._stage_hp[i]
                hp.set(f0=m.stage_hp)
                lp = self._couple[i + 1]
                lp.set(f0=m.stage_lp)
                up = lp.process(hp.process(up))
        sig = self._os.down(up)
        sig = self._dc.process(sig)

        self._couple[0].set(f0=m.coupling_lp)
        sig = self._couple[0].process(sig)
        sig = sig * sag_gain

        if modelled:
            if not m.stack_pre:
                sig = self._voicing_eq(sig, m)
            elif m.geq:
                for i, (f0, db) in enumerate(m.geq[:5]):
                    self._geq[i].set(f0=f0, gain_db=db)
                    sig = self._geq[i].process(sig)
        else:
            # Tone stack. +/-15 dB, centred at 0.5.
            self._bass.set(f0=m.tone_bass, gain_db=(self.bass - 0.5) * 30.0)
            self._mid.set(f0=m.tone_mid, q=m.tone_mid_q, gain_db=(self.mid - 0.5) * 30.0)
            self._treble.set(f0=m.tone_treble, gain_db=(self.treble - 0.5) * 30.0)
            sig = self._bass.process(sig)
            sig = self._mid.process(sig)
            sig = self._treble.process(sig)
        self._presence.set(f0=5200.0, gain_db=clampf(self.presence, 0.0, 1.0) * 14.0)
        self._out_lp.set(f0=m.out_lp)
        sig = self._presence.process(sig)
        if m.power > 0.0:
            # Power amp. Master drives the output valves as well as setting
            # the level: on an amp without a master volume, turning up is
            # what makes it break up, and the power-amp clipping is broader
            # and more compressed than preamp clipping. Oversampled like the
            # preamp. Divided back out so Master still reads as loudness.
            mv = clampf(self.master, 0.0, 1.0)
            k = m.power * (0.3 + 5.0 * mv * mv)
            up = self._os_pa.up(sig * k)
            if m.power_asym:
                up = SHAPERS["tube"](up, 1.0, m.power_asym)
            else:
                up = np.tanh(up)
            sig = self._os_pa.down(up) / k
        sig = self._out_lp.process(sig)

        self._master.set(db2lin(-40.0 + 46.0 * clampf(self.master, 0.0, 1.0)))
        sig = sig * self._master.ramp(n)
        self.output_level = float(np.max(np.abs(sig))) if n else 0.0
        return sig


# ==========================================================================
# Cabinet
# ==========================================================================

CAB_MODELS = {
    # (hp_hz, hp_q, lp_hz, lp_q, [(peak_hz, q, db), ...])
    "1x12 Combo": (95.0, 0.8, 4800.0, 0.8,
                   [(180.0, 1.2, 2.5), (900.0, 1.4, -4.0), (2300.0, 1.6, 5.0),
                    (3800.0, 2.0, -6.0)]),
    "2x12 Vintage": (85.0, 0.9, 3900.0, 1.13,
                     [(100.0, 0.53, 1.7), (630.0, 0.76, -3.0), (1980.0, 3.0, 2.1),
                      (3600.0, 3.0, -3.0)], 8300.0),
    "4x12 Modern": (78.0, 1.0, 4600.0, 1.1,
                    [(110.0, 1.0, 4.5), (450.0, 1.2, -3.0), (800.0, 1.8, -6.5),
                     (2400.0, 1.4, 5.5), (4000.0, 2.5, -8.0)]),
    "4x12 Classic": (82.0, 0.9, 4300.0, 1.3,
                     [(100.0, 3.0, 1.3), (480.0, 1.15, -2.6), (870.0, 0.5, -0.8),
                      (2680.0, 3.0, 1.4)], 6100.0),
    "1x8 Lo-Fi": (220.0, 0.9, 3200.0, 1.0,
                  [(400.0, 1.0, 2.0), (1200.0, 1.5, 4.0), (2600.0, 2.0, -6.0)]),
}

MIC_TILT = {
    "Dynamic": (0.0, 0.0),      # (low shelf dB @ 200, high shelf dB @ 4k)
    "Ribbon": (2.0, -4.0),
    "Condenser": (-1.0, 3.5),
}


class Cabinet(Block):
    """Speaker/mic voicing.

    A real cab IR is an FIR; this is a biquad cascade fitted by ear to the same
    shape. It costs a fraction of a convolution and, unlike a fixed IR, the mic
    position control is continuous. Real ``.wav`` IRs load through IRLoader.
    """

    name = "cab"

    def __init__(self):
        super().__init__()
        self.enabled = True
        self.model = "4x12 Classic"
        self.mic = "Dynamic"
        self.position = 0.5   # 0 = cone edge (dark), 1 = dust cap (bright)
        self.distance = 0.3   # adds low-mid proximity as it goes down
        # Coefficients are rebuilt only when a control or the model changes.
        # A cab entry's optional 6th field is a second lowpass: a real
        # speaker keeps its 2-5 kHz presence and then falls off a cliff, which
        # one 12 dB/oct section cannot do (the old fits were dark at 3-5 kHz).
        self._sos = None
        self._zi = None
        self._key = None
        self._n_active = 4

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._key = None
        self._zi = None

    def reset(self):
        if self._zi is not None:
            self._zi[...] = 0.0

    def _sections(self):
        """(kind, f0, q, gain_db) for every section, in order."""
        spec = CAB_MODELS.get(self.model, CAB_MODELS["4x12 Classic"])
        hp, hpq, lp, lpq, peaks = spec[:5]
        secs = [("highpass", hp, hpq, 0.0), ("lowpass", lp, lpq, 0.0)]
        if len(spec) > 5 and spec[5]:
            secs.append(("lowpass", spec[5], 0.707, 0.0))
        secs += [("peak", f0, q, g) for f0, q, g in peaks]
        lo_db, hi_db = MIC_TILT.get(self.mic, (0.0, 0.0))
        secs.append(("lowshelf", 200.0, 0.707, lo_db))
        secs.append(("highshelf", 4000.0, 0.707, hi_db))
        # Mic position: off-axis at the cone edge loses top end.
        secs.append(("highshelf", 2500.0, 0.707,
                     (clampf(self.position, 0.0, 1.0) - 0.5) * 12.0))
        # Proximity effect: close mic = more low end.
        secs.append(("lowshelf", 150.0, 0.707,
                     (1.0 - clampf(self.distance, 0.0, 1.0)) * 6.0))
        return secs

    def _process(self, x, n):
        # Every section in one sosfilt call: one C loop instead of a dozen
        # lfilter calls, so the extra lowpass some cabs have costs nothing.
        key = (self.model, self.mic, self.position, self.distance, self.sr)
        if key != self._key:
            secs = self._sections()
            sos = np.empty((len(secs), 6))
            for k, (kind, f0, q, g) in enumerate(secs):
                b, a = _rbj(kind, self.sr, f0, q, g)
                sos[k, :3] = b
                sos[k, 3:] = a
            if self._zi is None or self._zi.shape[0] != len(secs):
                self._zi = np.zeros((len(secs), 2))
            self._sos = sos
            self._key = key
            self._n_active = sum(1 for s in secs if s[0] == "peak")
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        return y

class IRKernel:
    """A ready-to-run impulse response: everything the audio thread needs,
    already computed and allocated.

    Built by ``IRLoader.build_kernel`` on the control thread. Handing one to
    ``IRLoader.set_kernel`` is a reference swap, so loading a cab never puts an
    FFT or an allocation on the audio thread.
    """

    __slots__ = ("ir", "h_fft", "fft_size", "hist", "max_block")

    def __init__(self, ir: np.ndarray, max_block: int):
        self.ir = ir
        self.max_block = int(max_block)
        size = 1
        while size < self.max_block + len(ir):
            size <<= 1
        self.fft_size = size
        self.h_fft = np.fft.rfft(ir, size)
        self.hist = np.zeros(size, dtype=np.float64)


class IRLoader(Block):
    """Overlap-save FFT convolution with a user-supplied impulse response.

    The IR is built into an ``IRKernel`` on the control thread and swapped in
    through the engine's command queue. Latency added is zero: overlap-save
    keeps the output aligned with the input.

    Level is handled in three places so nothing jumps:

    *   every IR is normalised to the same energy, so swapping cabs does not
        swap loudness with it (peak normalising let a long, roomy IR come out
        many dB hotter than a tight one);
    *   trim and mix are smoothed per sample;
    *   an IR swap crossfades from the old cab to the new one over one block.
    """

    name = "ir"

    MAX_TAPS = 4096          # ~85 ms at 48k: longer than any guitar cab IR needs
    TARGET_NORM = 1.0        # L2 norm: broadband signals pass at unity power

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.mix = 1.0
        self.gain_db = 0.0
        self.ir_path = ""
        self._kernel: IRKernel | None = None
        self._fade_from: IRKernel | None = None
        self._fading = False
        self._gain = SmoothedParam(1.0)
        self._mix = SmoothedParam(1.0)
        self._idx = np.zeros(0)
        self._fade = np.zeros(0)
        self._tmp = np.zeros(0)

    @property
    def has_ir(self) -> bool:
        return self._kernel is not None

    # -- control thread ----------------------------------------------------

    @classmethod
    def normalise(cls, ir: np.ndarray) -> np.ndarray:
        ir = np.asarray(ir, dtype=np.float64).ravel()[: cls.MAX_TAPS]
        if ir.size == 0 or not np.all(np.isfinite(ir)):
            raise ValueError("impulse response is empty or not finite")
        norm = float(np.sqrt(np.sum(ir * ir)))
        if norm <= 1e-12:
            raise ValueError("impulse response is silent")
        return ir * (cls.TARGET_NORM / norm)

    def build_kernel(self, ir: np.ndarray) -> IRKernel:
        """All the expensive work of loading an IR. Call off the audio thread."""
        return IRKernel(self.normalise(ir), self.max_block)

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._gain.prepare(max_block)
        self._mix.prepare(max_block)
        self._gain.snap(db2lin(self.gain_db))
        self._mix.snap(clampf(self.mix, 0.0, 1.0))
        self._idx = np.arange(1, max_block + 1, dtype=np.float64)
        self._fade = np.zeros(max_block, dtype=np.float64)
        self._tmp = np.zeros(max_block, dtype=np.float64)
        # A new block size needs a new FFT size; prepare() is control-thread.
        if self._kernel is not None and self._kernel.max_block != self.max_block:
            self._kernel = IRKernel(self._kernel.ir, self.max_block)
        self._fade_from = None
        self._fading = False

    # -- audio thread (command drain) --------------------------------------

    def set_kernel(self, kernel: IRKernel | None, path: str = "") -> None:
        """Swap the IR in, or out with None. Reference assignments only."""
        old = self._kernel
        if kernel is not None and kernel.max_block < self.max_block:
            # Built for a smaller block than we now run: unusable here, and
            # rebuilding would mean an FFT on the audio thread. Drop it.
            return
        if kernel is not None and old is not None:
            # Carry the input history across so the new cab starts "warm"
            # instead of convolving from silence.
            k = min(len(old.hist), len(kernel.hist))
            kernel.hist[-k:] = old.hist[-k:]
        self._kernel = kernel
        self.ir_path = path if kernel is not None else ""
        if old is not None and self.enabled:
            self._fade_from = old
            self._fading = True
        if kernel is None and old is None:
            self.enabled = False
        elif kernel is not None:
            self.enabled = True

    def set_ir(self, ir: np.ndarray | None, path: str = "") -> None:
        """Convenience for offline use (tests, scripts). Builds the kernel
        right here, so do not call it from the audio callback."""
        self.set_kernel(None if ir is None or np.size(ir) == 0
                        else self.build_kernel(ir), path)

    def reset(self):
        for k in (self._kernel, self._fade_from):
            if k is not None:
                k.hist[...] = 0.0

    def _convolve(self, k: IRKernel, x: np.ndarray, n: int) -> np.ndarray:
        # Overlap-save: keep the previous (fft_size - n) input samples.
        h = k.hist
        h[:-n] = h[n:]
        h[-n:] = x
        return np.fft.irfft(np.fft.rfft(h) * k.h_fft, k.fft_size)[-n:]

    def _process(self, x, n):
        k = self._kernel
        old = self._fade_from if self._fading else None
        if k is None and old is None:
            if self.ir_path == "" and self.enabled:
                # Cleared: the fade-out has finished, now really switch off.
                self.enabled = False
            return x

        wet = self._convolve(k, x, n) if k is not None else x.copy()
        if old is not None:
            # One-block linear crossfade from the previous IR (or to dry,
            # when the IR was cleared).
            prev = self._convolve(old, x, n)
            fade = self._fade[:n]
            np.divide(self._idx[:n], n, out=fade)
            wet *= fade
            np.subtract(1.0, fade, out=self._tmp[:n])
            wet += prev * self._tmp[:n]
            self._fading = False
            self._fade_from = None

        self._gain.set(db2lin(clampf(self.gain_db, -24.0, 24.0)))
        wet *= self._gain.ramp(n)
        self._mix.set(clampf(self.mix, 0.0, 1.0))
        m = self._mix.ramp(n)
        if np.isscalar(m) and m >= 0.999:
            return wet
        return x * (1.0 - m) + wet * m


# ==========================================================================
# Modulation
# ==========================================================================

class Modulation(Block):
    name = "mod"
    stereo = True

    MODES = ("Chorus", "Flanger", "Phaser", "Tremolo", "Vibrato")

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.mode = "Chorus"
        self.rate = 0.6      # Hz-ish, mapped per mode
        self.depth = 0.5
        self.feedback = 0.3
        self.mix = 0.5
        self.stereo_spread = 0.5
        self._lfo = LFO()
        self._line = None
        self._ap_zi = None
        self._ap_stages = 6
        self._chunk = 32
        self._ph_fb = None

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._chunk = max(8, min(32, max_block))
        self._lfo.prepare(sr, max_block)
        max_delay = int(sr * 0.05) + max_block + 8
        self._line = DelayLine(max_delay, channels=2)
        self._line.prepare(max_block)
        self._ap_zi = np.zeros((2, self._ap_stages, 1), dtype=np.float64)
        self._ph_fb = np.zeros((2, self._chunk), dtype=np.float64)

    def reset(self):
        if self._line is not None:
            self._line.reset()
        if self._ap_zi is not None:
            self._ap_zi[...] = 0.0
        if self._ph_fb is not None:
            self._ph_fb[...] = 0.0
        self._lfo.phase = 0.0

    # -- individual modes ---------------------------------------------------

    def _chorus(self, x, n, vibrato=False):
        rate = 0.05 + self.rate * 4.0
        depth_ms = 1.0 + self.depth * 7.0
        if vibrato:
            # Vibrato is 100% wet, so its centre delay is pure latency. Sit it
            # just past the deepest excursion (depth 0.5: ~4.6 ms) instead of
            # the chorus' 14 ms.
            base_ms = depth_ms + 0.1
        else:
            base_ms = 14.0
        spread = 0.25 * clampf(self.stereo_spread, 0.0, 1.0)
        ph = self._lfo.phase_block(rate, n)
        l = np.sin(2 * math.pi * ph)
        r = np.sin(2 * math.pi * (ph + spread))
        # No feedback here, so write first and read at (delay + n): after the
        # write the newest input sample is n behind the head. That allows any
        # delay >= 0 whatever the buffer size. (The old read-then-write order
        # needed delay >= n, which pushed the chorus centre -- and vibrato's
        # latency -- out to ~48 ms at a 2048 buffer.)
        self._line.write(x)
        dl = (base_ms + depth_ms * l) * 1e-3 * self.sr + n
        dr = (base_ms + depth_ms * r) * 1e-3 * self.sr + n
        wl = self._line.read_modulated(dl, n)[0]
        wr = self._line.read_modulated(dr, n)[1]
        return np.stack((wl, wr))

    def _flanger(self, x, n):
        """Short modulated delay with feedback.

        Feedback across a delay shorter than the block cannot be done
        block-at-a-time, so this runs in fixed sub-chunks. The chunk size sets
        the *minimum* delay, and a flanger lives at short delays -- so the
        chunk is deliberately small (32 samples, 0.67 ms at 48 k) even though
        that costs more numpy calls per block.
        """
        rate = 0.05 + self.rate * 2.0
        c = self._chunk
        fb = clampf(self.feedback, 0.0, 0.95) * 0.85
        out = np.empty((2, n), dtype=np.float64)
        base_ms = max(0.8, (c / self.sr) * 1000.0 + 0.05)
        depth_ms = self.depth * 6.0
        spread = 0.5 * clampf(self.stereo_spread, 0.0, 1.0)
        pos = 0
        while pos < n:
            k = min(c, n - pos)
            seg = x[:, pos:pos + k]
            ph = self._lfo.phase_block(rate, k)
            l = np.sin(2 * math.pi * ph)
            r = np.sin(2 * math.pi * (ph + spread))
            dl = (base_ms + depth_ms * (0.5 + 0.5 * l)) * 1e-3 * self.sr
            dr = (base_ms + depth_ms * (0.5 + 0.5 * r)) * 1e-3 * self.sr
            wl = self._line.read_modulated(dl, k)[0]
            wr = self._line.read_modulated(dr, k)[1]
            wet = np.stack((wl, wr))
            self._line.write(seg + wet * fb)
            out[:, pos:pos + k] = wet
            pos += k
        return out

    def _phaser(self, x, n):
        rate = 0.05 + self.rate * 3.0
        c = self._chunk
        stages = self._ap_stages
        fb = clampf(self.feedback, 0.0, 0.9) * 0.7
        out = np.empty((2, n), dtype=np.float64)
        spread = 0.5 * clampf(self.stereo_spread, 0.0, 1.0)
        lo = 250.0
        hi = 250.0 * (12.0 ** (0.3 + 0.7 * clampf(self.depth, 0.0, 1.0)))
        pos = 0
        while pos < n:
            k = min(c, n - pos)
            ph = self._lfo.phase_block(rate, k)
            mid_phase = float(ph[k // 2])
            for ch in range(2):
                # The coefficient is held constant across the chunk so the
                # whole stage collapses into one lfilter call. At 0.67 ms per
                # chunk an LFO below ~5 Hz cannot move far enough for the
                # stepping to be audible.
                mod = math.sin(2 * math.pi * (mid_phase + (spread if ch else 0.0)))
                fc = lo * (hi / lo) ** (0.5 + 0.5 * mod)
                t = math.tan(math.pi * clampf(fc, 20.0, self.sr * 0.45) / self.sr)
                a = (t - 1.0) / (t + 1.0)
                b = np.array([a, 1.0])
                aa = np.array([1.0, a])
                y = x[ch, pos:pos + k] + self._ph_fb[ch, :k] * fb
                for s in range(stages):
                    y, self._ap_zi[ch, s] = lfilter(b, aa, y, zi=self._ap_zi[ch, s])
                out[ch, pos:pos + k] = y
                self._ph_fb[ch, :k] = y
            pos += k
        return out

    def _tremolo(self, x, n):
        rate = 0.2 + self.rate * 11.0
        l = self._lfo.block(rate, n)
        d = clampf(self.depth, 0.0, 1.0)
        if self.stereo_spread > 0.5:
            # Auto-pan: channels move in opposition.
            gl = 1.0 - d * (0.5 + 0.5 * l)
            gr = 1.0 - d * (0.5 - 0.5 * l)
            return np.stack((x[0] * gl, x[1] * gr))
        g = 1.0 - d * (0.5 + 0.5 * l)
        return x * g

    def _process(self, x, n):
        mode = self.mode
        if mode == "Tremolo":
            wet = self._tremolo(x, n)
            return wet  # amplitude modulation is 100% wet by definition
        if mode == "Chorus":
            wet = self._chorus(x, n)
        elif mode == "Vibrato":
            return self._chorus(x, n, vibrato=True)  # 100% wet: pitch wobble, no comb
        elif mode == "Flanger":
            wet = self._flanger(x, n)
        elif mode == "Phaser":
            wet = self._phaser(x, n)
        else:
            return x
        m = clampf(self.mix, 0.0, 1.0)
        return x * (1.0 - m) + wet * m


# ==========================================================================
# Delay
# ==========================================================================

class Delay(Block):
    name = "delay"
    stereo = True

    MODES = ("Digital", "Analog", "Tape", "Ping-Pong")

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.mode = "Analog"
        self.time_ms = 380.0
        self.feedback = 0.35
        self.mix = 0.3
        self.tone = 0.5          # damping in the repeats
        self.modulation = 0.15   # tape wow
        self._line = None
        self._damp = Biquad("lowpass", 5000.0, 0.707)
        self._damp_hp = Biquad("highpass", 120.0, 0.707)
        self._lfo = LFO()
        self._max_delay = 0

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._max_delay = int(sr * 2.2)
        self._line = DelayLine(self._max_delay + max_block + 16, channels=2)
        self._line.prepare(max_block)
        self._damp.prepare(sr, 2)
        self._damp_hp.prepare(sr, 2)
        self._lfo.prepare(sr, max_block)

    def reset(self):
        if self._line is not None:
            self._line.reset()
        self._damp.reset()
        self._damp_hp.reset()

    def _process(self, x, n):
        # A block-at-a-time feedback loop needs the delay to be at least one
        # block long. 20 ms is already below anything anyone calls a delay.
        min_ms = max(20.0, (n / self.sr) * 1000.0 + 1.0)
        t_ms = clampf(self.time_ms, min_ms, 2000.0)

        if self.modulation > 0.001 and self.mode == "Tape":
            wow = self._lfo.block(0.7, n)
            d = (t_ms * 1e-3 * self.sr) + wow * self.modulation * 0.004 * self.sr
            np.clip(d, n + 2, self._max_delay, out=d)
            wet = self._line.read_modulated(d, n)
        else:
            self._lfo.advance_only(0.7, n)
            d_int = int(t_ms * 1e-3 * self.sr)
            d_int = max(d_int, n + 2)
            wet = self._line.read_fixed(d_int, n).copy()

        # Repeat voicing.
        if self.mode == "Analog":
            self._damp.set(f0=1200.0 * (6.0 ** clampf(self.tone, 0.0, 1.0)))
            self._damp_hp.set(f0=180.0)
        elif self.mode == "Tape":
            self._damp.set(f0=900.0 * (7.0 ** clampf(self.tone, 0.0, 1.0)))
            self._damp_hp.set(f0=140.0)
        else:
            self._damp.set(f0=2000.0 * (9.0 ** clampf(self.tone, 0.0, 1.0)))
            self._damp_hp.set(f0=60.0)
        fed = self._damp_hp.process(self._damp.process(wet))
        if self.mode in ("Analog", "Tape"):
            np.tanh(fed * 1.4, out=fed)
            fed *= 0.714

        fb = clampf(self.feedback, 0.0, 0.95)
        if self.mode == "Ping-Pong":
            new = np.empty_like(fed)
            new[0] = x[0] + fed[1] * fb
            new[1] = x[1] + fed[0] * fb
        else:
            new = x + fed * fb
        self._line.write(new)

        m = clampf(self.mix, 0.0, 1.0)
        return x + wet * m


# ==========================================================================
# Reverb (Freeverb topology)
# ==========================================================================

_COMB_TUNING = (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)
_ALLPASS_TUNING = (556, 441, 341, 225)
_STEREO_SPREAD = 23


class Reverb(Block):
    name = "reverb"
    stereo = True

    MODES = ("Room", "Hall", "Plate", "Cathedral")

    def __init__(self):
        super().__init__()
        self.enabled = False
        self.mode = "Hall"
        self.size = 0.6
        self.damping = 0.45
        self.mix = 0.25
        self.width = 0.8
        self.predelay_ms = 15.0
        self._comb_lines = None
        self._ap_lines = None
        self._chunk = 64

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        scale = sr / 44100.0
        self._comb_len = [[int(t * scale), int((t + _STEREO_SPREAD) * scale)]
                          for t in _COMB_TUNING]
        self._ap_len = [[int(t * scale), int((t + _STEREO_SPREAD) * scale)]
                        for t in _ALLPASS_TUNING]
        # Feedback across a delay shorter than the block cannot be done
        # block-at-a-time, so both the combs and the allpasses run in chunks
        # no longer than their shortest delay. That keeps every line at its
        # true length whatever the driver buffer is (the old code clamped the
        # combs to the block length, so at 2048 they all collapsed together).
        min_delay = min(min(p) for p in self._ap_len)
        self._chunk = max(16, min(max_block, min_delay - 1))
        min_comb = min(min(p) for p in self._comb_len)
        self._comb_chunk = max(16, min(max_block, min_comb))

        self._comb_lines = [DelayLine(max(l) + max_block + 8, 2) for l in self._comb_len]
        self._ap_lines = [DelayLine(max(l) + max_block + 8, 2) for l in self._ap_len]
        for dl in self._comb_lines + self._ap_lines:
            dl.prepare(self._chunk + max_block)
        self._comb_damp = [OnePole(1.0) for _ in _COMB_TUNING]
        for f in self._comb_damp:
            f.prepare(sr, 2)
        self._pre = DelayLine(int(sr * 0.25) + max_block + 8, 2)
        self._pre.prepare(max_block)
        self._scratch = np.zeros((2, max_block), dtype=np.float64)

    def reset(self):
        if self._comb_lines is None:
            return
        for dl in self._comb_lines + self._ap_lines:
            dl.reset()
        for f in self._comb_damp:
            f.reset()
        self._pre.reset()

    def _mode_params(self):
        if self.mode == "Room":
            return 0.70, 1.0, 0.0
        if self.mode == "Plate":
            return 0.82, 0.7, 0.15
        if self.mode == "Cathedral":
            return 0.97, 1.3, 0.4
        return 0.90, 1.0, 0.2  # Hall

    def _process(self, x, n):
        base_room, damp_scale, extra_pre = self._mode_params()
        room = base_room * (0.55 + 0.44 * clampf(self.size, 0.0, 1.0))
        room = clampf(room, 0.0, 0.985)
        damp = clampf(self.damping * damp_scale, 0.0, 0.98)

        # Pre-delay separates the source from the tail; without it a big reverb
        # smears the pick attack and everything sounds far away.
        # There is no feedback here, so this is the one place a line may be
        # written *before* it is read: after the write, the newest input sample
        # sits n behind the head, so reading at pd + n gives exactly pd -- even
        # when pd is shorter than the block. (The old code read at pd after
        # writing, which made every pre-delay one buffer short.)
        pd = int((self.predelay_ms + extra_pre * 20.0) * 1e-3 * self.sr)
        pd = min(max(pd, 0), int(self.sr * 0.25))
        self._pre.write(x)
        src = self._pre.read_fixed(pd + n, n) * 0.015

        acc = self._scratch[:, :n]
        acc[...] = 0.0

        # Parallel comb filters -> the tail's density. Chunked so each comb
        # keeps its own length (see prepare()).
        for i, f in enumerate(self._comb_damp):
            # Damping is a one-pole lowpass inside the feedback path: high
            # frequencies die away faster than lows, as in a real room.
            f.b[0] = 1.0 - damp
            f.a[1] = -damp
        cc = self._comb_chunk
        pos = 0
        while pos < n:
            k = min(cc, n - pos)
            s_seg = src[:, pos:pos + k]
            for i, dl in enumerate(self._comb_lines):
                dL, dR = self._comb_len[i]
                out = np.stack((dl.read_fixed(dL, k)[0], dl.read_fixed(dR, k)[1]))
                filt = self._comb_damp[i].process(out)
                dl.write(s_seg + filt * room)
                acc[:, pos:pos + k] += out
            pos += k

        acc *= 0.25

        # Series allpasses -> diffusion. Chunked because their delays are
        # shorter than a block.
        c = self._chunk
        pos = 0
        while pos < n:
            k = min(c, n - pos)
            seg = acc[:, pos:pos + k]
            for i, dl in enumerate(self._ap_lines):
                dL = max(self._ap_len[i][0], k + 1)
                dR = max(self._ap_len[i][1], k + 1)
                bufL = dl.read_fixed(dL, k)[0]
                bufR = dl.read_fixed(dR, k)[1]
                buf = np.stack((bufL, bufR))
                dl.write(seg + buf * 0.5)
                seg = buf - seg
            acc[:, pos:pos + k] = seg
            pos += k

        w = clampf(self.width, 0.0, 1.0)
        mid = (acc[0] + acc[1]) * 0.5
        side = (acc[0] - acc[1]) * 0.5 * w
        wet0 = mid + side
        wet1 = mid - side

        m = clampf(self.mix, 0.0, 1.0)
        out = np.empty((2, n), dtype=np.float64)
        out[0] = x[0] * (1.0 - m * 0.3) + wet0 * m * 3.0
        out[1] = x[1] * (1.0 - m * 0.3) + wet1 * m * 3.0
        return out


# ==========================================================================
# Output section
# ==========================================================================

class Output(Block):
    name = "output"
    stereo = True

    def __init__(self):
        super().__init__()
        self.enabled = True
        self.volume_db = -6.0
        self.width = 1.0
        self.peak_l = 0.0
        self.peak_r = 0.0
        self._g = SmoothedParam(db2lin(-6.0))
        self._limiter_env = OnePole(60.0)

    def prepare(self, sr, max_block):
        super().prepare(sr, max_block)
        self._g.prepare(max_block)
        self._g.snap(db2lin(self.volume_db))
        self._limiter_env.prepare(sr, 1)
        self._limiter_env.reset(1.0)

    def _process(self, x, n):
        w = clampf(self.width, 0.0, 2.0)
        if abs(w - 1.0) > 1e-3:
            mid = (x[0] + x[1]) * 0.5
            side = (x[0] - x[1]) * 0.5 * w
            x = np.stack((mid + side, mid - side))
        self._g.set(db2lin(clampf(self.volume_db, -60.0, 36.0)))
        y = x * self._g.ramp(n)

        # Brick-wall safety limiter. Not a tone control -- it exists so a
        # runaway feedback loop cannot blow up headphones.
        # Instant attack: the gain each sample needs is computed directly, so
        # the very first loud sample is already held at the ceiling (the old
        # 30 ms smoothed envelope let a sudden spike through at full level for
        # tens of milliseconds). Release: that gain also goes through a 60 ms
        # one-pole and we take the smaller of the two -- falling gain follows
        # the instant one, rising gain follows the slow one. Same trick as the
        # gate, and block-size invariant because the filter runs every block.
        peak = np.max(np.abs(y), axis=0)
        need = np.minimum(1.0, 0.95 / np.maximum(peak, 1e-12))
        slow = self._limiter_env.process(need)
        g = np.minimum(need, slow)
        # Snap the last millionth of release to exactly 1 so a signal below the
        # ceiling passes bit-for-bit untouched (a -120 dB step, inaudible).
        g[g > 1.0 - 1e-6] = 1.0
        if np.any(g < 1.0):
            y = y * g

        self.peak_l = float(np.max(np.abs(y[0]))) if n else 0.0
        self.peak_r = float(np.max(np.abs(y[1]))) if n else 0.0
        return y


# The circuit-modelled amp and cab voicings register themselves into
# AMP_MODELS / CAB_MODELS / MIC_TILT. Imported last: it needs AmpModel.
from . import voicings  # noqa: E402,F401
