"""Offline test harness.

The whole point: a DSP bug in a live path announces itself as "hmm, that
sounds a bit off" three days later. Here it announces itself as a number.

Run:  .venv/Scripts/python.exe tools/harness.py
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from amprack.dsp.blocks import AMP_MODELS, CAB_MODELS, DRIVE_MODELS, Delay, Modulation, Reverb  # noqa: E402
from amprack.dsp.chain import Chain  # noqa: E402
from amprack.looper import Looper  # noqa: E402
from amprack.tuner import detect_pitch, freq_to_note  # noqa: E402

SR = 48000.0
FAILURES: list[str] = []
PASSES = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSES
    if ok:
        PASSES += 1
        print(f"  PASS  {name}" + (f"   {detail}" if detail else ""))
    else:
        FAILURES.append(f"{name}: {detail}")
        print(f"  FAIL  {name}   {detail}")


# --------------------------------------------------------------------------
# Signal generators -- deliberately independent of anything in the DSP, so a
# bug in the DSP cannot also corrupt the yardstick measuring it.
# --------------------------------------------------------------------------

def sine(f: float, dur: float, amp: float = 0.3, sr: float = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return amp * np.sin(2 * math.pi * f * t)


def pluck(f: float, dur: float, amp: float = 0.4, sr: float = SR) -> np.ndarray:
    """Harmonic stack with a decaying envelope -- close enough to a guitar note
    to exercise the same frequency range and dynamics."""
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for h, w in enumerate((1.0, 0.6, 0.42, 0.25, 0.18, 0.12, 0.08), start=1):
        y += w * np.sin(2 * math.pi * f * h * t + h * 0.7)
    env = np.exp(-t * 3.0) * (1 - np.exp(-t * 400.0))
    return amp * y * env / 2.6


def chord(freqs, dur, amp=0.35, sr=SR) -> np.ndarray:
    out = np.zeros(int(dur * sr))
    for f in freqs:
        out += pluck(f, dur, amp / len(freqs) ** 0.5, sr)
    return out


def run_blocks(chain: Chain, x: np.ndarray, block: int) -> np.ndarray:
    out = np.zeros((2, len(x)))
    for i in range(0, len(x) - block + 1, block):
        out[:, i:i + block] = chain.process(x[i:i + block].copy())
    return out


# --------------------------------------------------------------------------
# 1. Bypass must be transparent, not just quiet
# --------------------------------------------------------------------------

def test_bypass_transparency():
    print("\n[1] bypass transparency")
    x = pluck(196.0, 1.0)

    c = Chain()
    c.prepare(SR, 256)
    c.global_bypass = True
    c.input_gain_db = 0.0
    y = run_blocks(c, x, 256)
    n = (len(x) // 256) * 256
    err = float(np.max(np.abs(y[0, :n] - x[:n])))
    check("global bypass is bit-exact", err == 0.0, f"max abs error {err:.3e}")

    # Every individual block disabled must also be a no-op.
    c2 = Chain()
    c2.prepare(SR, 256)
    for b in c2.blocks.values():
        b.enabled = False
    c2.blocks["output"].enabled = False
    y2 = run_blocks(c2, x, 256)
    err2 = float(np.max(np.abs(y2[0, :n] - x[:n])))
    check("all blocks disabled is bit-exact", err2 == 0.0, f"max abs error {err2:.3e}")


# --------------------------------------------------------------------------
# 2. Nothing produces NaN, inf, or a runaway, on any model
# --------------------------------------------------------------------------

def test_sanity_all_models():
    print("\n[2] numeric sanity across every model")
    rng = np.random.default_rng(7)
    # Hard input: a loud chord over a hot DC-ish offset, plus a burst of noise.
    x = np.concatenate([
        chord([82.41, 123.47, 164.81, 207.65, 246.94, 329.63], 1.2, 0.9),
        rng.standard_normal(int(SR * 0.3)) * 0.8,
        np.zeros(int(SR * 0.5)),
    ])

    worst = 0.0
    bad = []
    # The original four amps run against every drive. The song-tone voicings
    # (amprack/dsp/voicings.py) each run with one drive, cycling through
    # them, so every amp and every drive is still covered without the run
    # growing 6x; tools/fx_tests.py checks each voicing cranked on its own.
    from amprack.dsp.voicings import NEW_AMPS
    for ai, amp in enumerate(AMP_MODELS):
        drives = (DRIVE_MODELS if amp not in NEW_AMPS
                  else (list(DRIVE_MODELS)[ai % len(DRIVE_MODELS)],))
        for drive in drives:
            c = Chain()
            c.prepare(SR, 256)
            c["drive"].enabled = True
            c["drive"].model = drive
            c["drive"].drive = 0.9
            c["amp"].model = amp
            c["amp"].gain = 0.95
            c["gate"].enabled = True
            c["comp"].enabled = True
            for k in ("mod", "delay", "reverb"):
                c[k].enabled = True
            c["delay"].feedback = 0.9
            c["reverb"].size = 1.0
            y = run_blocks(c, x, 256)
            if not np.all(np.isfinite(y)):
                bad.append(f"{amp}/{drive}: non-finite")
            peak = float(np.max(np.abs(y)))
            worst = max(worst, peak)
            if peak > 1.001:
                bad.append(f"{amp}/{drive}: peak {peak:.3f}")
    check("all amp x drive combinations finite and limited", not bad,
          "; ".join(bad[:4]) if bad else f"worst peak {worst:.3f}")

    # Cabs and mods on their own.
    bad = []
    for cab in CAB_MODELS:
        c = Chain()
        c.prepare(SR, 256)
        c["cab"].model = cab
        y = run_blocks(c, x, 256)
        if not np.all(np.isfinite(y)):
            bad.append(cab)
    check("all cabinets finite", not bad, ";".join(bad))

    bad = []
    for mode in Modulation.MODES:
        for rmode in Reverb.MODES:
            c = Chain()
            c.prepare(SR, 256)
            c["mod"].enabled = True
            c["mod"].mode = mode
            c["mod"].feedback = 0.95
            c["reverb"].enabled = True
            c["reverb"].mode = rmode
            c["reverb"].size = 1.0
            c["reverb"].mix = 0.6
            y = run_blocks(c, x, 256)
            if not np.all(np.isfinite(y)):
                bad.append(f"{mode}/{rmode}")
    check("all mod x reverb combinations finite", not bad, ";".join(bad[:4]))


# --------------------------------------------------------------------------
# 3. Block-size invariance
# --------------------------------------------------------------------------

def test_block_size_invariance():
    print("\n[3] block-size invariance (preamp path)")
    x = pluck(110.0, 1.0, 0.5)

    def build():
        c = Chain()
        c["drive"].enabled = True
        c["drive"].drive = 0.6
        c["comp"].enabled = True
        c["gate"].enabled = True
        c["amp"].gain = 0.7
        for k in ("mod", "delay", "reverb"):
            c[k].enabled = False
        return c

    ref = build()
    ref.prepare(SR, 512)
    y_ref = run_blocks(ref, x, 512)

    for block in (64, 128, 256):
        c = build()
        c.prepare(SR, block)
        y = run_blocks(c, x, block)
        n = (len(x) // 512) * 512
        err = float(np.max(np.abs(y[0, :n] - y_ref[0, :n])))
        rel = err / max(float(np.max(np.abs(y_ref[0, :n]))), 1e-12)
        check(f"block {block} matches block 512", rel < 1e-9,
              f"relative max error {rel:.2e}")


# --------------------------------------------------------------------------
# 4. The delay actually delays by what the knob says
# --------------------------------------------------------------------------

def test_delay_time():
    print("\n[4] delay time accuracy")
    for t_ms in (60.0, 250.0, 500.0, 1200.0):
        d = Delay()
        d.enabled = True
        d.mode = "Digital"
        d.time_ms = t_ms
        d.feedback = 0.0
        d.mix = 1.0
        d.tone = 1.0
        d.prepare(SR, 256)
        n_total = int(SR * (t_ms / 1000.0 + 0.4))
        imp = np.zeros((2, n_total))
        imp[:, 10] = 1.0
        out = np.zeros((2, n_total))
        for i in range(0, n_total - 256, 256):
            out[:, i:i + 256] = d.process(imp[:, i:i + 256].copy())
        # Ignore the dry impulse at sample 10; find the echo.
        tail = np.abs(out[0, 200:])
        peak = int(np.argmax(tail)) + 200
        measured = (peak - 10) / SR * 1000.0
        err = abs(measured - t_ms)
        check(f"delay {t_ms:.0f} ms", err < 3.0,
              f"measured {measured:.2f} ms (err {err:.2f} ms)")


# --------------------------------------------------------------------------
# 5. Reverb and delay tails decay instead of growing
# --------------------------------------------------------------------------

def test_tail_stability():
    print("\n[5] feedback stability")
    burst = np.concatenate([pluck(220.0, 0.5, 0.8), np.zeros(int(SR * 12))])

    r = Reverb()
    r.enabled = True
    r.size = 1.0
    r.damping = 0.0
    r.mix = 1.0
    r.mode = "Cathedral"
    r.prepare(SR, 256)
    out = np.zeros((2, len(burst)))
    for i in range(0, len(burst) - 256, 256):
        seg = np.stack((burst[i:i + 256], burst[i:i + 256]))
        out[:, i:i + 256] = r.process(seg)
    # Compare energy in the last second against 4 seconds earlier.
    late = float(np.sqrt(np.mean(out[:, -int(SR):] ** 2)))
    mid = float(np.sqrt(np.mean(out[:, -int(SR * 5):-int(SR * 4)] ** 2)))
    check("reverb tail decays at max size / zero damping",
          np.isfinite(late) and late < mid,
          f"rms {mid:.3e} -> {late:.3e}")

    d = Delay()
    d.enabled = True
    d.feedback = 0.95
    d.mix = 1.0
    d.time_ms = 300.0
    d.mode = "Analog"
    d.prepare(SR, 256)
    out = np.zeros((2, len(burst)))
    for i in range(0, len(burst) - 256, 256):
        seg = np.stack((burst[i:i + 256], burst[i:i + 256]))
        out[:, i:i + 256] = d.process(seg)
    late = float(np.max(np.abs(out[:, -int(SR):])))
    early = float(np.max(np.abs(out[:, int(SR):int(SR * 2)])))
    check("delay at 95% feedback stays bounded",
          np.isfinite(late) and late <= early * 1.05,
          f"peak {early:.3f} -> {late:.3f}")


# --------------------------------------------------------------------------
# 6. Mid-stream events -- the cases a from-silence suite never reaches
# --------------------------------------------------------------------------

def _max_step(y: np.ndarray) -> float:
    return float(np.max(np.abs(np.diff(y))))


def test_midstream_events():
    print("\n[6] mid-stream state (not starting from silence)")

    # (a) a chord struck while an earlier note is still ringing
    lead = pluck(82.41, 2.5, 0.5)
    ch = chord([146.83, 220.0, 293.66], 2.0, 0.5)
    mixed = lead.copy()
    start = int(SR * 0.8)
    mixed[start:start + len(ch)] += ch[:len(mixed) - start]

    c = Chain()
    c.prepare(SR, 256)
    c["drive"].enabled = True
    c["amp"].gain = 0.75
    c["gate"].enabled = True
    c["comp"].enabled = True
    y = run_blocks(c, mixed, 256)
    step = _max_step(y[0])
    check("chord over a ringing note: no discontinuity",
          np.all(np.isfinite(y)) and step < 0.35, f"max sample step {step:.4f}")

    # (b) knob moves with no gap around them -- the zipper-noise case
    x = sine(220.0, 3.0, 0.4)
    c = Chain()
    c.prepare(SR, 256)
    c["amp"].gain = 0.2
    out = np.zeros((2, len(x)))
    block = 256
    for k, i in enumerate(range(0, len(x) - block, block)):
        frac = i / len(x)
        c["amp"].gain = 0.2 + 0.7 * frac
        c["amp"].master = 0.3 + 0.5 * frac
        c["amp"].bass = 0.5 + 0.4 * math.sin(k * 0.05)
        c["amp"].treble = 0.5 + 0.4 * math.cos(k * 0.04)
        c.blocks["output"].volume_db = -12.0 + 8.0 * frac
        out[:, i:i + block] = c.process(x[i:i + block].copy())
    n = (len(x) // block - 1) * block
    step = _max_step(out[0, :n])
    # A 220 Hz sine at full scale steps by at most ~0.03 per sample; anything
    # far above that is a parameter discontinuity, i.e. a click.
    check("continuous knob sweep produces no click",
          np.all(np.isfinite(out)) and step < 0.05, f"max sample step {step:.4f}")

    # (c) loud passage followed by quiet -- checks the compressor and sag
    #     release rather than their attack
    loud = pluck(110.0, 1.5, 1.0)
    quiet = pluck(110.0, 1.5, 0.05)
    x = np.concatenate([loud, quiet])
    c = Chain()
    c.prepare(SR, 256)
    c["comp"].enabled = True
    c["comp"].ratio = 8.0
    c["comp"].threshold_db = -30.0
    c["amp"].sag = 0.9
    y = run_blocks(c, x, 256)
    boundary = len(loud)
    step = _max_step(y[0, boundary - 2000:boundary + 2000])
    check("loud-to-quiet transition is smooth",
          np.all(np.isfinite(y)) and step < 0.2, f"max sample step {step:.4f}")

    # (d) toggling a block mid-note must not click
    x = sine(196.0, 2.0, 0.4)
    c = Chain()
    c.prepare(SR, 256)
    out = np.zeros((2, len(x)))
    for k, i in enumerate(range(0, len(x) - 256, 256)):
        c["mod"].enabled = (k // 20) % 2 == 0
        c["delay"].enabled = (k // 30) % 2 == 0
        out[:, i:i + 256] = c.process(x[i:i + 256].copy())
    check("toggling effects mid-note stays finite",
          np.all(np.isfinite(out)) and float(np.max(np.abs(out))) <= 1.0,
          f"peak {float(np.max(np.abs(out))):.3f}")


# --------------------------------------------------------------------------
# 7. Looper
# --------------------------------------------------------------------------

def test_looper():
    print("\n[7] looper")
    lp = Looper(max_seconds=10.0)
    lp.prepare(SR, 256)
    block = 256

    src = pluck(220.0, 1.0, 0.5)
    src = np.stack((src, src))

    lp.record()
    n_rec = (src.shape[1] // block) * block
    for i in range(0, n_rec, block):
        lp.process(src[:, i:i + block].copy(), block)
    lp.play()
    check("record then play sets a loop length",
          abs(lp.length_seconds - n_rec / SR) < 0.02,
          f"{lp.length_seconds:.3f} s recorded")

    # Silence in -> loop should come back out.
    silence = np.zeros((2, block))
    got = np.zeros((2, lp.length))
    for i in range(0, lp.length - block, block):
        got[:, i:i + block] = lp.process(silence.copy(), block)
    peak = float(np.max(np.abs(got)))
    check("loop plays back", peak > 0.1, f"playback peak {peak:.3f}")

    # Overdub must sum, and undo must put it back.
    lp.pos = 0.0
    before = float(np.sqrt(np.mean(got ** 2)))
    lp.record()  # -> overdub, snapshots for undo
    add = np.stack((pluck(330.0, 0.5, 0.5), pluck(330.0, 0.5, 0.5)))
    for i in range(0, min(add.shape[1], lp.length) - block, block):
        lp.process(add[:, i:i + block].copy(), block)
    lp.play()
    lp.pos = 0.0
    got2 = np.zeros((2, lp.length))
    for i in range(0, lp.length - block, block):
        got2[:, i:i + block] = lp.process(silence.copy(), block)
    after = float(np.sqrt(np.mean(got2 ** 2)))
    check("overdub adds energy", after > before * 1.05,
          f"rms {before:.4f} -> {after:.4f}")

    ok = lp.undo()
    lp.pos = 0.0
    got3 = np.zeros((2, lp.length))
    for i in range(0, lp.length - block, block):
        got3[:, i:i + block] = lp.process(silence.copy(), block)
    undone = float(np.sqrt(np.mean(got3 ** 2)))
    check("undo restores the pre-overdub loop",
          ok and abs(undone - before) / max(before, 1e-9) < 0.02,
          f"rms {after:.4f} -> {undone:.4f} (target {before:.4f})")

    # Half speed / reverse must not blow up or read out of bounds.
    lp.speed = 0.5
    lp.reverse = True
    for _ in range(200):
        lp.process(silence.copy(), block)
    check("reverse + half speed stays finite and in range",
          np.isfinite(lp.pos) and 0 <= lp.pos < lp.length, f"pos {lp.pos:.1f}")

    lp.clear()
    check("clear resets to empty", lp.length == 0 and lp.state == "empty")


# --------------------------------------------------------------------------
# 8. Tuner -- verified against synthesised tones of known frequency
# --------------------------------------------------------------------------

def test_tuner():
    print("\n[8] tuner accuracy")
    worst = 0.0
    bad = []
    for f in (82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 440.0, 659.26, 987.77):
        x = pluck(f, 0.4, 0.4)[-8192:]
        est, clarity = detect_pitch(x, SR)
        if est <= 0:
            bad.append(f"{f:.1f} Hz -> no detection")
            continue
        cents = 1200.0 * math.log2(est / f)
        worst = max(worst, abs(cents))
        if abs(cents) > 5.0:
            bad.append(f"{f:.1f} Hz -> {est:.2f} Hz ({cents:+.1f} c)")
    check("open strings and beyond detected within 5 cents", not bad,
          "; ".join(bad) if bad else f"worst error {worst:.2f} cents")

    # Deliberately harmonic-heavy signal: the octave-error trap.
    t = np.arange(8192) / SR
    f0 = 82.41
    x = (0.2 * np.sin(2 * math.pi * f0 * t) + 1.0 * np.sin(2 * math.pi * 2 * f0 * t)
         + 0.8 * np.sin(2 * math.pi * 3 * f0 * t)) * 0.25
    est, _ = detect_pitch(x, SR)
    cents = 1200.0 * math.log2(est / f0) if est > 0 else 9999
    check("weak fundamental does not cause an octave error", abs(cents) < 10,
          f"{est:.2f} Hz vs {f0:.2f} Hz ({cents:+.1f} c)")

    name, octv, cents = freq_to_note(440.0)
    check("A440 names as A4 at 0 cents",
          name == "A" and octv == 4 and abs(cents) < 0.01, f"{name}{octv} {cents:+.2f}")

    # Silence must report nothing rather than a confident wrong answer.
    est, _ = detect_pitch(np.zeros(8192), SR)
    check("silence reports no pitch", est == 0.0, f"{est}")


# --------------------------------------------------------------------------
# 9. Distortion aliasing -- moved to tools/dsp_tests.py (test_aliasing_real).
#    The old version used a 2 kHz tone, which divides 48 kHz exactly, so every
#    folded harmonic landed on a real one and the test could not see aliasing.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# 10. Can it hold the deadline?
# --------------------------------------------------------------------------

def test_cpu_budget():
    print("\n[10] CPU budget")
    for block in (128, 256, 512):
        c = Chain()
        c.prepare(SR, block)
        for k in ("gate", "comp", "drive", "mod", "delay", "reverb"):
            c[k].enabled = True
        x = pluck(110.0, 6.0, 0.5)
        n_blocks = (len(x) // block)
        # Warm up so the first-call overheads do not land in the measurement.
        for i in range(20):
            c.process(x[i * block:(i + 1) * block].copy())
        t0 = time.perf_counter()
        for i in range(n_blocks):
            c.process(x[i * block:(i + 1) * block].copy())
        dt = (time.perf_counter() - t0) / n_blocks
        deadline = block / SR
        load = dt / deadline
        check(f"block {block} ({deadline*1000:.1f} ms deadline) under 50% load",
              load < 0.5, f"{dt*1000:.3f} ms/block = {load*100:.1f}%")


# --------------------------------------------------------------------------
# 11. Broadcast output survives two independent clocks
# --------------------------------------------------------------------------

def test_broadcast_drift():
    print("\n[11] stream-out clock drift")
    from amprack.engine import BroadcastOut

    worst = []
    for ppm in (0, 50, -50, 200, -200, 1000, -1000):
        b = BroadcastOut()
        b.prepare(SR)
        b.running = True
        out = np.zeros((480, 2), dtype=np.float32)
        consumed = 0.0
        produced = 0
        rate = 1.0 + ppm * 1e-6
        n = 256
        phase = np.arange(n)
        for _ in range(int(10 * 60 * SR / n)):      # 10 simulated minutes
            sig = np.sin(2 * np.pi * 440 * (produced + phase) / SR) * 0.3
            b.push(np.stack((sig, sig)), n)
            produced += n
            consumed += n * rate
            while consumed >= 480:
                b._cb(out, 480, None, None)
                consumed -= 480
        fill_ms = ((b._w - b._r) % b._cap) / SR * 1000.0
        if b.underruns or b.overruns or not (40 < fill_ms < 250):
            worst.append(f"{ppm:+d}ppm: under={b.underruns} over={b.overruns} "
                         f"fill={fill_ms:.0f}ms")
    check("stream out holds sync across +/-1000 ppm for 10 minutes", not worst,
          "; ".join(worst) if worst else "no underruns, fill stayed in band")


def test_meters_and_mute():
    """Meters must show every peak, not just the block the UI happened to see.

    The UI redraws ~30 times a second; at a 256-sample buffer the callback
    runs ~190 times a second, so a meter that shows only the latest block
    misses five blocks in six.
    """
    print("\n[meters] peak capture, clip lights, tuner mute")
    import tempfile
    from amprack.engine import Engine

    n = 256
    e = Engine(tempfile.mkdtemp())
    e.samplerate = 48000
    e.active_blocksize = n
    e._prepare_buffers(2)
    out = np.zeros((n, 2), dtype=np.float32)

    def block(a0=0.01, a1=0.01, spike0=0.0):
        x = np.zeros((n, 2), dtype=np.float32)
        x[:, 0] = a0 * np.sin(np.arange(n) * 0.05)
        x[:, 1] = a1 * np.sin(np.arange(n) * 0.07)
        if spike0:
            x[n // 3, 0] = spike0
        e._callback(x, out, n, None, None)

    # One spike in the middle of many blocks between two UI reads.
    for i in range(40):
        block(spike0=0.9 if i == 20 else 0.0)
    e.read_meters()
    block()                      # the callback publishes on its next block
    pk_in, _ = e.read_meters()
    check("input meter catches a single-block peak between UI reads",
          abs(float(pk_in[0]) - 0.9) < 1e-6, f"shown {float(pk_in[0]):.3f}, real 0.900")

    # Reads interleaved with spikes: no spike may fall between the cracks.
    spikes = [round(0.1 + 0.05 * k, 2) for k in range(16)]
    seen = []
    for i in range(160):
        block(spike0=spikes[i // 10] if i % 10 == 4 else 0.0)
        if i % 3 == 2:
            seen.append(round(float(e.read_meters()[0][0]), 2))
    block()
    seen.append(round(float(e.read_meters()[0][0]), 2))
    missed = [s for s in spikes if s not in seen]
    check("no peak lost when the UI reads mid-stream", not missed,
          f"missed {missed}" if missed else f"all {len(spikes)} spikes shown")

    # Clip light: selected input hitting full scale; ch2 clipping is ignored.
    c0 = e.in_clips
    block(spike0=1.0)
    block(a1=1.0)
    check("input clip counted on the guitar channel only", e.in_clips - c0 == 1,
          f"{e.in_clips - c0} clip events")

    ch = e.chain
    ch.global_bypass = True
    ch.input_gain_db = 24.0
    o0 = e.out_clips
    for _ in range(8):
        block(a0=0.5)
    check("output clip detected before the final hard clip", e.out_clips > o0,
          f"{e.out_clips - o0} clipped blocks")

    # Tuner mute: silent output, tuner still hears the guitar.
    ch.input_gain_db = 0.0
    e.output_muted = True
    for _ in range(4):
        block(a0=0.5)
    muted_out = float(np.max(np.abs(out)))
    ring = float(np.max(np.abs(e.input_ring.snapshot(n))))
    e.output_muted = False
    for _ in range(4):
        block(a0=0.5)
    back = float(np.max(np.abs(out)))
    check("tuner mute silences output but keeps feeding the tuner",
          muted_out == 0.0 and ring > 0.4 and back > 0.4 and e.callback_errors == 0,
          f"muted {muted_out:.4f}, tuner input {ring:.2f}, unmuted {back:.2f}, "
          f"errors {e.callback_errors} {e.last_callback_exc}")
    ch.global_bypass = False


# --------------------------------------------------------------------------
# 12. Presets and the IR loader -- state that must survive the control path
# --------------------------------------------------------------------------

class _FakeStream:
    """Stands in for a running sounddevice stream: Engine only stops it."""

    def stop(self):
        pass

    def close(self):
        pass


def _write_wav(path: str, data: np.ndarray, sr: int = 48000) -> None:
    import soundfile as sf
    sf.write(path, data.astype(np.float32), sr)


def test_presets_and_ir():
    print("\n[12] presets and IR loader")
    import tempfile

    from amprack import presets as presetlib
    from amprack.engine import Engine

    tmp = tempfile.mkdtemp(prefix="tanin-harness-")

    # (a) a preset that leaves a block out must not inherit the last preset's
    #     settings for it: loading B after A has to sound like loading B.
    a = presetlib.FACTORY["Metal Chug"]      # gate on, drive on, Plate reverb
    b = presetlib.FACTORY["Clean Chime"]     # says nothing about the gate
    after_a = Chain()
    after_a.apply(a)
    after_a.apply(b)
    fresh = Chain()
    fresh.apply(b)
    sa, sf_ = after_a.snapshot(), fresh.snapshot()
    diff = [f"{k}.{nm}" for k in Chain.PARAM_SPEC for nm in Chain.PARAM_SPEC[k]
            if sa[k][nm] != sf_[k][nm]]
    check("preset B after preset A equals preset B alone", not diff,
          "bleeds: " + ", ".join(diff[:6]) if diff else "no carry-over")

    # (b) junk in a preset file must not reach the audio thread as junk.
    c = Chain()
    c.apply({"amp": {"gain": "loud", "master": float("nan")},
             "reverb": {"enabled": "yes please"}, "gate": "not a dict"})
    ok = isinstance(c["amp"].gain, float) and math.isfinite(c["amp"].master) \
        and isinstance(c["reverb"].enabled, bool)
    check("malformed preset values fall back to defaults", ok,
          f"gain={c['amp'].gain!r} master={c['amp'].master!r} "
          f"reverb.enabled={c['reverb'].enabled!r}")

    # (c) a preset or IR change made while audio is stopped must stick.
    e = Engine(os.path.join(tmp, "rec"))
    e.post(lambda: e.chain.apply(presetlib.FACTORY["Ambient Wash"]))
    check("preset picked while stopped is applied",
          e.chain["reverb"].mode == "Cathedral",
          f"reverb mode {e.chain['reverb'].mode!r}")
    #     ...and one queued just before the stream stops is not dropped.
    e.running, e.stream = True, _FakeStream()
    e.post(lambda: e.chain.apply(presetlib.FACTORY["Surf Twang"]))
    e.stop()
    check("command queued as the stream stops still lands",
          e.chain["mod"].mode == "Tremolo" and not e._commands,
          f"mod mode {e.chain['mod'].mode!r}, {len(e._commands)} left queued")

    # (d) presets carry their IR file: loading one loads the IR, loading one
    #     without an IR clears it.
    rng = np.random.default_rng(3)
    ir_a = np.exp(-np.arange(1500) / 300.0) * rng.standard_normal(1500)
    ir_b = np.zeros(64)
    ir_b[0] = 1.0
    path_a = os.path.join(tmp, "cab_a.wav")
    path_b = os.path.join(tmp, "cab_b.wav")
    _write_wav(path_a, ir_a)
    _write_wav(path_b, ir_b)

    e = Engine(os.path.join(tmp, "rec"))
    e.chain.prepare(SR, 256)
    st = Chain().snapshot()
    st["ir"].update(enabled=True, ir_path=path_a)
    err = e.apply_preset(st)
    irb = e.chain["ir"]
    check("preset with an IR file loads that IR",
          not err and irb.enabled and irb.ir_path == path_a and irb.has_ir,
          err or f"enabled={irb.enabled} path={os.path.basename(irb.ir_path)!r}")
    err = e.apply_preset(presetlib.FACTORY["Clean Chime"])
    check("preset without an IR clears the previous one",
          not err and not irb.enabled and irb.ir_path == "" and not irb.has_ir,
          f"enabled={irb.enabled} path={irb.ir_path!r}")
    st["ir"]["ir_path"] = os.path.join(tmp, "missing.wav")
    err = e.apply_preset(st)
    check("missing IR file is reported, not silently half-loaded",
          bool(err) and not irb.enabled and e.chain["amp"].model == st["amp"]["model"],
          err or "no error returned")

    # (e) the IR maths runs on the control thread. Only a reference swap may
    #     reach the audio thread's command queue.
    e = Engine(os.path.join(tmp, "rec"))
    e.chain.prepare(SR, 256)
    e.running, e.stream = True, _FakeStream()     # pretend a stream is up
    calls = {"n": 0}
    real_rfft = np.fft.rfft

    def counting_rfft(*args, **kw):
        calls["n"] += 1
        return real_rfft(*args, **kw)

    err = e.load_ir(path_a)
    np.fft.rfft = counting_rfft
    try:
        while e._commands:
            e._commands.popleft()()
    finally:
        np.fft.rfft = real_rfft
    e.running, e.stream = False, None
    check("IR load does no FFT on the audio thread",
          not err and calls["n"] == 0 and e.chain["ir"].has_ir,
          err or f"{calls['n']} rfft call(s) in the drained command")

    # (f) level: two very different IRs land at a similar loudness, and
    #     neither a trim move nor an IR swap steps the output.
    def ir_rms(path):
        en = Engine(os.path.join(tmp, "rec"))
        en.chain.prepare(SR, 256)
        en.load_ir(path)
        blk = en.chain["ir"]
        noise = np.random.default_rng(5).standard_normal(int(SR)) * 0.1
        out = np.concatenate([blk.process(noise[i:i + 256].copy())
                              for i in range(0, len(noise) - 255, 256)])
        return float(np.sqrt(np.mean(out[int(SR * 0.2):] ** 2)))

    ra, rb = ir_rms(path_a), ir_rms(path_b)
    gap = abs(20 * math.log10(ra / rb))
    check("different IRs load at a matched level", gap < 1.5,
          f"level gap {gap:.1f} dB")

    e = Engine(os.path.join(tmp, "rec"))
    e.chain.prepare(SR, 256)
    e.load_ir(path_b)
    blk = e.chain["ir"]
    x = sine(220.0, 1.5, 0.3)
    out = np.zeros(len(x))
    for k, i in enumerate(range(0, len(x) - 255, 256)):
        if k == 60:
            blk.gain_db = 12.0                   # trim jumps 12 dB in one go
        if k == 120:
            e.load_ir(path_a)                    # swap the cab mid-note
        out[i:i + 256] = blk.process(x[i:i + 256].copy())
    n = (len(x) // 256) * 256
    step = _max_step(out[:n])
    # The yardstick is the sine's own slope in the loudest steady stretch on
    # either side of the swap; a click is a step well above that.
    natural = max(_max_step(out[70 * 256:118 * 256]), _max_step(out[130 * 256:n]))
    check("IR trim move and IR swap do not click",
          np.all(np.isfinite(out)) and step <= natural * 1.25,
          f"max sample step {step:.4f} vs steady {natural:.4f}")

    # (g) preset names end up as file names: refuse anything that could
    #     escape the folder or that Windows will not create.
    bad = ["", "   ", "../evil", "a/b", "a\\b", "CON", "nul", "com1.json",
           "x:y", "what?", "name.", "tab\there", "x" * 100]
    good = ["Clean Chime", "Lead #2", "طنين نظيف", "Ambient (wet)"]
    slipped = [repr(nm) for nm in bad if not presetlib.validate_name(nm)]
    refused = [repr(nm) for nm in good if presetlib.validate_name(nm)]
    check("unsafe preset names are refused, normal ones accepted",
          not slipped and not refused,
          f"accepted {slipped} refused {refused}" if slipped or refused
          else f"{len(bad)} refused, {len(good)} accepted")
    pdir = os.path.join(tmp, "presets")
    try:
        presetlib.save_preset(pdir, "../escaped", {"amp": {}})
        raised = False
    except ValueError:
        raised = True
    check("save_preset will not write outside the preset folder",
          raised and not os.path.exists(os.path.join(tmp, "escaped.json")),
          "raised ValueError" if raised else "wrote it")


# --------------------------------------------------------------------------
# 13. Looper, recorder and device bookkeeping
# --------------------------------------------------------------------------

def _record_loop(lp: Looper, seconds: float = 1.0, block: int = 256) -> float:
    """Record a pluck into an empty looper and close it. Returns its rms."""
    src = pluck(220.0, seconds, 0.5)
    src = np.stack((src, src))
    lp.record()
    for i in range(0, (src.shape[1] // block) * block, block):
        lp.process(src[:, i:i + block].copy(), block)
    lp.play()
    return _loop_rms(lp, block)


def _loop_rms(lp: Looper, block: int = 256) -> float:
    if lp.length <= 0 or lp.state not in ("playing", "overdubbing"):
        return 0.0
    keep = lp.pos
    lp.pos = 0.0
    got = np.zeros((2, lp.length))
    silence = np.zeros((2, block))
    for i in range(0, lp.length - block, block):
        got[:, i:i + block] = lp.process(silence.copy(), block)
    lp.pos = keep
    return float(np.sqrt(np.mean(got ** 2)))


def test_looper_safety():
    print("\n[13] looper / recorder / devices")
    block = 256

    # 9. Clear must be undoable: one stray press of "C" should not cost a take.
    lp = Looper(max_seconds=10.0)
    lp.prepare(SR, block)
    before = _record_loop(lp)
    lp.clear()
    cleared = lp.state == "empty" and lp.length == 0
    ok = lp.undo()
    lp.play()
    after = _loop_rms(lp)
    check("undo brings back a cleared loop",
          cleared and ok and before > 0.01
          and abs(after - before) / before < 0.02,
          f"rms {before:.4f} -> clear -> undo -> {after:.4f}")

    # Recording a new loop after a clear must not destroy the old one either.
    lp.clear()
    _record_loop(lp, 0.5)
    new_len = lp.length
    lp.undo()
    lp.play()
    back = _loop_rms(lp)
    check("undo after re-recording swaps the cleared loop back",
          abs(back - before) / before < 0.02 and lp.length != new_len,
          f"rms {back:.4f} (target {before:.4f})")

    # 10a. Restarting audio (same rate) must keep the loop and its undo.
    lp = Looper(max_seconds=10.0)
    lp.prepare(SR, block)
    before = _record_loop(lp)
    lp.prepare(SR, 512)
    after = _loop_rms(lp)
    check("audio restart keeps the loop",
          lp.state == "playing" and abs(after - before) / before < 0.02,
          f"state {lp.state}, rms {before:.4f} -> {after:.4f}")

    # 10b. With an engine attached, looper buttons only queue work; the
    # change lands at the top of the next audio block, never mid-block.
    from amprack.engine import Engine
    import tempfile
    tmp = tempfile.mkdtemp(prefix="tanin-harness-")
    e = Engine(tmp)
    # Same setup start() does, so the callback's work buffers exist.
    e.samplerate = SR
    e.active_blocksize = block
    e._prepare_buffers(1)
    indata = np.zeros((block, 1), dtype=np.float32)
    outdata = np.zeros((block, 2), dtype=np.float32)
    class _LiveStream:        # stands in for an open stream
        def stop(self): pass
        def close(self): pass
    e.stream = _LiveStream()
    e.running = True
    e.looper.toggle()
    queued = e.looper.state == "empty" and len(e._commands) == 1
    e._callback(indata, outdata, block, None, None)
    check("looper buttons go through the engine queue",
          queued and e.looper.state == "recording" and e.callback_errors == 0,
          f"before block: queued={queued}; after block: {e.looper.state}")

    # 17. Stopping audio must also end a recording, and the file must hold
    # what was captured.
    import soundfile as sf
    e.recorder.start("harness")
    tone = np.sin(2 * np.pi * 440 * np.arange(block) / SR).astype(np.float32)
    indata[:, 0] = tone * 0.3
    for _ in range(40):
        e._callback(indata, outdata, block, None, None)
    e.stop()
    frames = 0
    try:
        frames = sf.info(e.recorder.wet_path).frames
    except Exception:
        pass
    check("stopping audio stops the recorder and keeps the take",
          not e.recorder.recording and frames == 40 * block,
          f"recording={e.recorder.recording}, {frames} frames saved")

    # 15. A saved device that is no longer plugged in must fall back to the
    # default, not to whatever now sits at the old index.
    import amprack.engine as eng
    fake = [
        {"index": 0, "name": "Microphone (Realtek)", "api": "Windows WASAPI",
         "channels": 2, "default_sr": 48000, "rank": 1},
        {"index": 3, "name": "Line In (Webcam)", "api": "Windows WASAPI",
         "channels": 1, "default_sr": 48000, "rank": 1},
    ]
    real = eng.list_devices
    eng.list_devices = lambda kind: fake
    try:
        gone = eng.resolve_device("AudioBox ASIO Driver", "ASIO", "input",
                                  index_hint=3, default=0)
        present = eng.resolve_device("Microphone (Realtek)", "Windows WASAPI",
                                     "input", index_hint=7, default=3)
        legacy = eng.resolve_device("", "", "input", index_hint=3, default=0)
        stale = eng.resolve_device("", "", "input", index_hint=9, default=0)
    finally:
        eng.list_devices = real
    check("unplugged saved device falls back to the default",
          gone == 0 and present == 0 and legacy == 3 and stale == 0,
          f"unplugged->{gone}, present->{present}, old-style->{legacy}, "
          f"bad index->{stale}")

    # 14. One definition per helper.
    import inspect
    src_eng = inspect.getsource(eng)
    check("engine helpers are defined once",
          src_eng.count("def _sink_score(") == 1,
          f"_sink_score defined {src_eng.count('def _sink_score(')}x")


def main():
    print("=" * 68)
    print("Tanin offline harness")
    print("=" * 68)
    t0 = time.perf_counter()
    test_bypass_transparency()
    test_sanity_all_models()
    test_block_size_invariance()
    test_delay_time()
    test_tail_stability()
    test_midstream_events()
    test_looper()
    test_tuner()
    test_cpu_budget()
    test_broadcast_drift()
    test_meters_and_mute()
    test_presets_and_ir()
    test_looper_safety()
    from dsp_tests import run_all as run_dsp_audit  # noqa: E402
    run_dsp_audit(check)
    from suite_tests import run_all as run_suite  # noqa: E402
    run_suite(check)
    from fx_tests import run_all as run_fx_tests  # noqa: E402
    run_fx_tests(check)
    from talkbox_tests import run_all as run_talkbox_tests  # noqa: E402
    run_talkbox_tests(check)
    from tone_tests import run_all as run_tone_tests  # noqa: E402
    run_tone_tests(check)
    from remote_tests import run_all as run_remote_tests  # noqa: E402
    run_remote_tests(check)
    from ui_tests import run_all as run_ui_tests  # noqa: E402
    run_ui_tests(check)
    dt = time.perf_counter() - t0

    print("\n" + "=" * 68)
    if FAILURES:
        print(f"{PASSES} passed, {len(FAILURES)} FAILED  ({dt:.1f}s)")
        for f in FAILURES:
            print("  x " + f)
        return 1
    print(f"{PASSES} passed, 0 failed  ({dt:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
