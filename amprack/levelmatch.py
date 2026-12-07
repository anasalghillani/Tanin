"""Loudness matching for presets built from song tones.

Tanin's amps are not level matched: with the same guitar, a clean voicing
comes out some 25 dB quieter than a high-gain one, the way the real amps
would at the same Master setting. Fine on a pedalboard you set up by hand;
wrong for a song that switches from its clean tone to its lead tone
mid-verse. Hardware modellers ship every factory preset levelled for the
same reason.

``level_match(preset)`` plays a fixed reference chord through the preset
offline, measures how loud it comes out (ITU-R BS.1770 K-weighting, the same
measure streaming services normalise by) and sets ``output.volume_db`` so it
lands on ``TARGET_LUFS``. It costs about a tenth of a second per tone, off
the audio thread, and results are cached.
"""

from __future__ import annotations

import json
import math

import numpy as np

TARGET_LUFS = -22.0      # for the reference guitar; a mastered song sits near -14
SOFT_DB = -8.0           # the second, softer playing level a tone is measured at
SOFT_DROP = 1.0          # a driven amp loses about this much loudness at SOFT_DB
MAX_PEAK = 0.70          # of the reference chord. Was 0.30, which held every
                         # clean amp 3 to 5 dB under the target; the output
                         # limiter takes care of the odd harder pick attack
VOL_RANGE = (-40.0, 36.0)
REF_SR = 48000
_BLOCK = 256

_ref_cache: dict = {}
_result_cache: dict = {}


def reference(sr: int = REF_SR, seconds: float = 1.3) -> np.ndarray:
    """A strummed open G chord as a DI guitar would deliver it: decaying
    harmonics with a pickup's roll-off, about -23 dBFS RMS. Deterministic."""
    key = (sr, seconds)
    got = _ref_cache.get(key)
    if got is not None:
        return got
    n = int(sr * seconds)
    t = np.arange(n) / sr
    out = np.zeros(n)
    for i, f0 in enumerate((98.0, 123.47, 146.83, 196.0, 246.94, 392.0)):
        d = int(0.012 * i * sr)
        tt = t[:n - d]
        s = np.zeros(n - d)
        for h in range(1, 40):
            f = f0 * h * math.sqrt(1.0 + 0.00012 * h * h)     # string stiffness
            if f > 9000.0:
                break
            amp = (1.0 / h) * abs(math.sin(math.pi * h / 5.0)) / (1.0 + (f / 4000.0) ** 2)
            s += amp * np.exp(-tt * (1.2 + 0.5 * h)) * np.sin(2 * math.pi * f * tt + 1.7 * h * i)
        s *= 1.0 - np.exp(-tt * 900.0)                         # pick attack
        out[d:] += s
    out *= 0.07 / (math.sqrt(float(np.mean(out[:sr] ** 2))) + 1e-12)
    _ref_cache[key] = out
    return out


def _k_weight(y: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import lfilter
    # BS.1770 pre-filter, re-derived for the sample rate (RBJ-style forms
    # of the standard's two stages).
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh, vb = 10.0 ** (g / 20.0), (10.0 ** (g / 20.0)) ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0,
         (vh - vb * k / q + k * k) / a0]
    a = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    y = lfilter(b, a, y)
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1.0 + k / q + k * k
    a = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return lfilter([1.0, -2.0, 1.0], a, y)


def loudness(stereo: np.ndarray, sr: int = REF_SR) -> float:
    """K-weighted loudness of a (2, n) signal, LUFS (ungated)."""
    p = 0.0
    for ch in stereo:
        z = _k_weight(ch, sr)
        p += float(np.mean(z * z))
    return -0.691 + 10.0 * math.log10(p + 1e-30)


def measure(preset: dict, sr: int = REF_SR, level_db: float = 0.0) -> tuple[float, float]:
    """(loudness in LUFS, peak) of the reference chord through ``preset``,
    played ``level_db`` softer or harder than the reference."""
    from .dsp.chain import Chain
    ch = Chain()
    ch.prepare(sr, _BLOCK)
    ch.preload(preset)
    ch.apply(preset)
    ch.reset()
    x = reference(sr) * (10.0 ** (level_db / 20.0))
    zero = np.zeros(_BLOCK)
    for _ in range(int(0.25 * sr / _BLOCK)):       # let smoothed knobs settle
        ch.process(zero)
    n = (len(x) // _BLOCK) * _BLOCK
    out = np.empty((2, n))
    for a in range(0, n, _BLOCK):
        out[:, a:a + _BLOCK] = ch.process(x[a:a + _BLOCK].copy())
    body = out[:, int(0.05 * sr):]
    return loudness(body, sr), float(np.max(np.abs(out)))


def level_match(preset: dict, target: float = TARGET_LUFS) -> float:
    """Set ``preset['output']['volume_db']`` so the preset plays at ``target``.
    Returns the volume chosen. Never raises: on any failure the preset is
    left as it was."""
    try:
        key = json.dumps(preset, sort_keys=True, default=str)
    except (TypeError, ValueError):
        key = None
    out = preset.setdefault("output", {})
    if not isinstance(out, dict):
        out = preset["output"] = {}
    if key is not None and (key, target) in _result_cache:
        out["volume_db"] = _result_cache[(key, target)]
        return out["volume_db"]
    try:
        base = float(out.get("volume_db", -6.0))
        lufs, peak = measure(preset)
        if not math.isfinite(lufs) or lufs < -90.0:
            return base                               # silent preset: leave it
        # A driven amp compresses: play 8 dB softer and it loses about 1 dB.
        # A clean amp loses all 8. Matched only at the full reference level,
        # a clean tone is therefore far quieter than a driven one through
        # every softer passage, which is most of a clean part. So the tone
        # is matched half way between the two levels: a driven tone lands
        # where it did, a clean one about 3.5 dB higher at full level and
        # still 4.5 dB under at the soft one.
        soft, _ = measure(preset, level_db=SOFT_DB)
        if math.isfinite(soft) and soft > -90.0:
            lufs = 0.5 * (lufs + soft) + 0.5 * SOFT_DROP
        gain = target - lufs
        if peak > 1e-9:
            gain = min(gain, 20.0 * math.log10(MAX_PEAK / peak))
        vol = min(max(base + gain, VOL_RANGE[0]), VOL_RANGE[1])
    except Exception:  # noqa: BLE001 - a tone must still load
        return float(out.get("volume_db", -6.0)) if isinstance(out.get("volume_db"), (int, float)) else -6.0
    out["volume_db"] = round(vol, 2)
    if key is not None:
        if len(_result_cache) > 256:
            _result_cache.clear()
        _result_cache[(key, target)] = out["volume_db"]
    return out["volume_db"]
