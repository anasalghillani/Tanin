"""Tone lab: numbers for "muddy" and "out of tune".

Plays a synthetic DI guitar (plucked strings through a pickup) into a preset
and measures the result, so a tone complaint becomes a number before any DSP
or mapping is touched, and stays fixed afterwards (the harness runs the
checks in ``tools/tone_tests.py`` on top of this).

    mud       energy in 120-350 Hz relative to 350 Hz-5 kHz, in dB. A real
              mic'd guitar amp sits around -6..+3; above about +6 it is boomy.
    rough     for a full chord: share of the energy (dB) that is NOT on a
              harmonic of any chord note. This is the intermodulation a
              clipping stage makes from several notes at once; it is what
              reads as "out of tune" on a distorted chord.
    cents     pitch of a single held note against what was played.
    wobble    peak-to-peak pitch movement of that note in cents (chorus,
              vibrato, a bad pitch shifter).
    lufs      rough loudness (K-weighted RMS, dB), for level matching.

Run it for a table of the factory presets and every game amp at its default:

    python tools/tone_lab.py
"""

from __future__ import annotations

import functools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 48000

E2, A2, D3, G3, B3, E4 = 82.41, 110.0, 146.83, 196.0, 246.94, 329.63


# --------------------------------------------------------------------------
# Synthetic DI guitar
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def pluck(freq: float, dur: float, sr: int = SR, seed: int = 0, amp: float = 1.0) -> np.ndarray:
    """One plucked string: Karplus-Strong with fractional delay, a pick
    position comb and a pickup resonance. Deterministic."""
    n = int(dur * sr)
    rng = np.random.default_rng(seed + int(freq * 10))
    period = sr / freq
    L = int(period)
    frac = period - L
    buf = rng.uniform(-1.0, 1.0, L + 1)
    # pick position (1/5 of the string): comb the excitation
    k = max(1, int(L / 5))
    buf = buf - np.roll(buf, k) * 0.9
    # soften the pick
    for _ in range(2):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.zeros(n)
    # brighter, longer strings up high; damp scaled so decay is ~2-4 s
    loss = 0.9985 if freq > 150 else 0.9975
    a = (1.0 - frac) / (1.0 + frac)      # allpass for fractional delay
    idx = 0
    prev_in = 0.0
    prev_out = 0.0
    lp = 0.0
    for i in range(n):
        y = buf[idx]
        out[i] = y
        nxt = buf[(idx + 1) % (L + 1)]
        avg = 0.5 * (y + nxt)
        lp = 0.12 * lp + 0.88 * avg      # string damping
        v = lp * loss
        ap = a * v + prev_in - a * prev_out
        prev_in, prev_out = v, ap
        buf[idx] = ap
        idx = (idx + 1) % (L + 1)
    # pickup: resonant low-pass around 3.5 kHz
    from scipy.signal import butter, lfilter
    b, a2 = butter(2, 5000.0 / (sr / 2))
    out = lfilter(b, a2, out)
    out = out / (np.sqrt(np.mean(out[:sr // 2] ** 2)) + 1e-12)
    # the pick click is far above the string's own level: fold it down the
    # way a pickup and a finger do, so the crest factor is a real guitar's
    return np.tanh(out * 0.45) / 0.45 * amp


def chord(freqs, dur: float = 2.5, strum_ms: float = 12.0, sr: int = SR,
          rms: float = 0.07) -> np.ndarray:
    """Strummed chord at a realistic DI level (about -23 dBFS RMS over the
    first second, peaks near -10)."""
    n = int(dur * sr)
    out = np.zeros(n)
    for i, f in enumerate(freqs):
        d = int(i * strum_ms * 0.001 * sr)
        s = pluck(f, dur - d / sr, sr, seed=i)
        out[d:d + len(s)] += s[:n - d]
    return out * rms / (np.sqrt(np.mean(out[:sr] ** 2)) + 1e-12)


def note(freq: float, dur: float = 2.5, rms: float = 0.05) -> np.ndarray:
    return chord([freq], dur, rms=rms)


G_MAJOR = (98.0, 123.47, 146.83, 196.0, 246.94, 392.0)       # open G
E_POWER = (82.41, 123.47, 164.81)                            # E5
A_MAJOR_BARRE = (110.0, 164.81, 220.0, 277.18, 329.63, 440.0)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def render(preset: dict, x: np.ndarray, block: int = 128, sr: int = SR,
           tail: float = 0.0) -> np.ndarray:
    """``x`` through a fresh chain with ``preset``. Returns (2, n)."""
    from amprack.dsp.chain import Chain
    ch = Chain()
    ch.prepare(sr, block)
    ch.preload(preset)
    ch.apply(preset)
    ch.reset()
    if tail:
        x = np.concatenate((x, np.zeros(int(tail * sr))))
    # let smoothed parameters settle on silence
    for _ in range(int(0.3 * sr / block)):
        ch.process(np.zeros(block))
    out = np.zeros((2, len(x)))
    for a in range(0, len(x) - block + 1, block):
        out[:, a:a + block] = ch.process(x[a:a + block].copy())
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _spec(y: np.ndarray, sr: int = SR):
    y = y * np.hanning(len(y))
    s = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1.0 / sr)
    return f, s


def _band(f, s, lo, hi):
    return float(np.sum(s[(f >= lo) & (f < hi)])) + 1e-30


def mud_db(y: np.ndarray, sr: int = SR) -> float:
    f, s = _spec(y, sr)
    return 10 * math.log10(_band(f, s, 120, 350) / _band(f, s, 350, 5000))


def bright_db(y: np.ndarray, sr: int = SR) -> float:
    """2-5 kHz presence against 350 Hz-2 kHz."""
    f, s = _spec(y, sr)
    return 10 * math.log10(_band(f, s, 2000, 5000) / _band(f, s, 350, 2000))


def rough_db(y: np.ndarray, freqs, sr: int = SR, cents: float = 35.0,
             lo: float = 60.0, hi: float = 5000.0) -> float:
    """Energy off every harmonic of every played note, relative to total."""
    f, s = _spec(y, sr)
    sel = (f >= lo) & (f < hi)
    f, s = f[sel], s[sel]
    on = np.zeros(len(f), dtype=bool)
    tol = 2 ** (cents / 1200.0)
    for f0 in freqs:
        for h in range(1, int(hi / f0) + 1):
            c = f0 * h
            on |= (f > c / tol) & (f < c * tol)
    tot = float(np.sum(s)) + 1e-30
    off = float(np.sum(s[~on])) + 1e-30
    return 10 * math.log10(off / tot)


def pitch_track(y: np.ndarray, f0: float, sr: int = SR, win: float = 0.085,
                hop: float = 0.02):
    """Cents against f0 per frame, by autocorrelation near the expected lag."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [f0 * 0.6, f0 * 1.8], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, y)
    w = int(win * sr)
    h = int(hop * sr)
    lag0 = sr / f0
    lo, hi = int(lag0 * 0.8), int(lag0 * 1.25) + 2
    out = []
    for a in range(0, len(y) - w - hi, h):
        seg = y[a:a + w + hi]
        if np.max(np.abs(seg)) < 1e-5:
            continue
        ref = seg[:w]
        r = np.array([np.dot(ref, seg[l:l + w]) for l in range(lo, hi)])
        i = int(np.argmax(r))
        if 0 < i < len(r) - 1:
            d = r[i - 1] - 2 * r[i] + r[i + 1]
            off = 0.5 * (r[i - 1] - r[i + 1]) / d if abs(d) > 1e-20 else 0.0
        else:
            off = 0.0
        lag = lo + i + off
        out.append(1200.0 * math.log2((sr / lag) / f0))
    return np.array(out)


def cents_and_wobble(y: np.ndarray, f0: float, sr: int = SR) -> tuple[float, float]:
    c = pitch_track(y, f0, sr)
    if len(c) < 4:
        return 0.0, 0.0
    c = c[2:-2] if len(c) > 8 else c
    return float(np.median(c)), float(np.percentile(c, 97) - np.percentile(c, 3))


_DI_CENTS: dict = {}


def _di_cents(f0: float) -> float:
    """The synthetic string's own offset from nominal, to subtract."""
    if f0 not in _DI_CENTS:
        _DI_CENTS[f0] = cents_and_wobble(note(f0)[int(0.2 * SR):int(2.0 * SR)], f0)[0]
    return _DI_CENTS[f0]


def lufs(y: np.ndarray, sr: int = SR) -> float:
    """K-weighted RMS in dB (ungated, good enough to match levels)."""
    from scipy.signal import lfilter
    # ITU-R BS.1770 pre-filter at 48 kHz
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
    a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, -1.99004745483398, 0.99007225036621]
    z = lfilter(b2, a2, lfilter(b1, a1, y))
    return -0.691 + 10 * math.log10(float(np.mean(z ** 2)) + 1e-30)


def measure(preset: dict, block: int = 128) -> dict:
    """All the numbers for one preset."""
    g = chord(G_MAJOR)
    yg = render(preset, g, block)
    m = (yg[0] + yg[1]) * 0.5
    body = m[int(0.15 * SR):int(1.6 * SR)]
    p = chord(E_POWER)
    yp = render(preset, p, block)
    mp = ((yp[0] + yp[1]) * 0.5)[int(0.15 * SR):int(1.6 * SR)]
    f0 = 196.0
    x = note(f0)
    yn = render(preset, x, block)
    mn = ((yn[0] + yn[1]) * 0.5)[int(0.2 * SR):int(2.0 * SR)]
    c, w = cents_and_wobble(mn, f0)
    c -= _di_cents(f0)
    return {
        "mud": mud_db(body), "bright": bright_db(body),
        "rough": rough_db(body, G_MAJOR), "rough5": rough_db(mp, E_POWER),
        "cents": c, "wobble": w,
        "lufs": 10 * math.log10((10 ** (lufs(yg[0, int(0.1 * SR):int(1.6 * SR)]) / 10)
                                 + 10 ** (lufs(yg[1, int(0.1 * SR):int(1.6 * SR)]) / 10)) / 2),
        "peak": float(np.max(np.abs(yg))),
    }


def fmt(name: str, m: dict) -> str:
    return (f"{name:34s} mud {m['mud']:+5.1f}  bright {m['bright']:+5.1f}  "
            f"rough {m['rough']:+6.1f}  rough5 {m['rough5']:+6.1f}  "
            f"cents {m['cents']:+6.1f}  wobble {m['wobble']:5.1f}  "
            f"lufs {m['lufs']:+6.1f}  peak {m['peak']:.2f}")


def main() -> None:
    from amprack.presets import FACTORY
    from amprack import gearmap
    print("-- DI (no processing)")
    g = chord(G_MAJOR)
    body = g[int(0.15 * SR):int(1.6 * SR)]
    print(f"{'DI':34s} mud {mud_db(body):+5.1f}  bright {bright_db(body):+5.1f}  "
          f"rough {rough_db(body, G_MAJOR):+6.1f}")
    print("-- factory presets")
    for name, p in FACTORY.items():
        print(fmt(name, measure(p)))
    from amprack import levelmatch
    print("-- game amps at their default knobs, loudness matched")
    for key in gearmap.AMP_GEAR:
        p, _ = gearmap.tone_to_preset(gearmap.default_tone(key))
        levelmatch.level_match(p)
        print(fmt(key, measure(p)))
    print("-- game pedals and rack units at their defaults, into a clean amp")
    for key, g in gearmap.FX_GEAR.items():
        slot = "PrePedal1" if key.startswith(("Pedal_", "Bass_Pedal_")) and g.type not in (
            "echo", "verb") else "Rack1"
        p, _ = gearmap.tone_to_preset(gearmap.default_tone("Amp_AT120", "Cab_AT0112C_57_Cone",
                                                           **{slot: key}))
        levelmatch.level_match(p)
        print(fmt(key, measure(p)))


if __name__ == "__main__":
    main()
