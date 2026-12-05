"""Pitch-synchronous pitch shifter (real time, mono, numba).

The delay-line ("two rotating tape heads") shifter with the one thing that
makes it play in tune: the grain is sized to the note. Two read heads move
through a delay line at ``ratio`` samples per output sample, half a grain
apart, and crossfade. If half a grain is not a whole number of periods of
the note, the two heads disagree in phase every time they cross: the output
is the shifted note amplitude- and phase-modulated at the grain rate, and
its strongest partial lands up to a semitone away from where it should be
(measured on the old fixed 35 ms window: +12 on G3 came out 112 cents flat).
So:

*   A pitch tracker (NSDF on a ~12 kHz decimated copy) sizes the grain so
    half of it is a whole number of periods. The heads then line up.
*   With the heads in phase the crossfade is a raised cosine (the two gains
    add to exactly 1), so a held note has no tremor at the grain rate. The
    first version used sine windows, which add to 1.41 mid-fade: 3 dB of
    amplitude modulation on every note, audible as a warble under gain.
*   Grain changes happen behind a 64-sample fade, at an onset or in
    silence, or after 150 ms of waiting.
*   Engaging and bypassing ramp over 20 ms, so nothing clicks.

Originally written for RSTune (C++), ported for Play-Along's tuning shift,
now shared: Tanin's Pitch Shifter effect runs its voices on it. Everything
is driven per sample inside the kernel, so the output does not depend on
the driver's buffer size.
"""

from __future__ import annotations

import math

import numpy as np

BUF = 1 << 15
BUF_MASK = BUF - 1
MIN_DELAY = 2
WIN = 1 << 12
ANA = 1024
ANA_MASK = ANA - 1
MIN_LAG = 9
MAX_LAG = 400
GATE = 0.0056          # about -45 dBFS
ONSET_RATIO = 2.5

# float state
PHASE, RATIO, RATIO_T, WET, WET_T, WET_STEP, FADE_G, FADE_STEP, DCX, DCY, LPA, LPB, \
    ENV_F, ENV_S, HZ, CONF, SR = range(17)
# int state
WRITE, GRAIN, PGRAIN, FADE_DIR, PENDING, P_AGE, P_TIMEOUT, DECIM, DECIM_N, ANA_W, \
    SINCE, PERIOD, HALF_MIN, HALF_MAX, HALF_DEF = range(15)


def _win_sin(win, phase):
    f = phase * WIN
    i = int(f)
    if i < 0:
        i = 0
        f = 0.0
    elif i >= WIN:
        i = WIN - 1
        f = float(WIN)
    fr = f - i
    a = win[i]
    return a + (win[i + 1] - a) * fr


def _hermite(buf, write, delay):
    pos = write - delay
    fi = math.floor(pos)
    fr = pos - fi
    i0 = int(fi)
    ym1 = buf[(i0 - 1) & BUF_MASK]
    y0 = buf[i0 & BUF_MASK]
    y1 = buf[(i0 + 1) & BUF_MASK]
    y2 = buf[(i0 + 2) & BUF_MASK]
    c1 = 0.5 * (y1 - ym1)
    c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2
    c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1)
    return ((c3 * fr + c2) * fr + c1) * fr + y0


def _analyse(ana, lin, nsdf, pre, st, ist):
    start = ist[ANA_W] & ANA_MASK
    for i in range(ANA):
        lin[i] = ana[(start + i) & ANA_MASK]
    n = ANA - MAX_LAG
    pre[0] = 0.0
    for i in range(ANA):
        pre[i + 1] = pre[i] + lin[i] * lin[i]
    e0 = pre[n] - pre[0]
    if e0 < 1e-7:
        st[CONF] = 0.0
        st[HZ] = 0.0
        ist[PERIOD] = 0
        return
    best = 0.0
    best_global = 0
    for lag in range(MIN_LAG, MAX_LAG + 1):
        r = 0.0
        for i in range(n):
            r += lin[i] * lin[i + lag]
        e1 = pre[lag + n] - pre[lag]
        den = e0 + e1
        v = 2.0 * r / den if den > 1e-7 else 0.0
        nsdf[lag] = v
        if v > best:
            best = v
            best_global = lag
    best_lag = 0
    if best > 0.0:
        thr = 0.85 * best
        for lag in range(MIN_LAG + 1, MAX_LAG):
            if nsdf[lag] >= thr and nsdf[lag] >= nsdf[lag - 1] and nsdf[lag] >= nsdf[lag + 1]:
                best_lag = lag
                break
        if best_lag == 0:
            best_lag = best_global
    if best_lag <= MIN_LAG or best_lag >= MAX_LAG or best < 0.5:
        st[CONF] = best
        st[HZ] = 0.0
        ist[PERIOD] = 0
        return
    lag_f = float(best_lag)
    y0, y1, y2 = nsdf[best_lag - 1], nsdf[best_lag], nsdf[best_lag + 1]
    den = 2.0 * (2.0 * y1 - y0 - y2)
    if abs(den) > 1e-9:
        d = (y2 - y0) / den
        if -1.0 < d < 1.0:
            lag_f += d
    st[CONF] = nsdf[best_lag]
    period = lag_f * ist[DECIM]
    ist[PERIOD] = int(period + 0.5)
    st[HZ] = st[SR] / period


def _choose_grain(st, ist):
    p = ist[PERIOD]
    if st[CONF] > 0.55 and p >= 16:
        k = 1
        if p < ist[HALF_MIN]:
            k = (ist[HALF_MIN] + p - 1) // p
        half = min(k * p, ist[HALF_MAX])
    else:
        half = ist[HALF_DEF]
    grain = half * 2
    if abs(grain - ist[GRAIN]) > 48:
        ist[PGRAIN] = grain
        ist[PENDING] = 1


def _process(x_in, out, n, buf, win, ana, lin, nsdf, pre, st, ist):
    sr = st[SR]
    coef = 1.0 - math.exp(-1.0 / (0.010 * sr))
    dc_r = 1.0 - 2.0 * math.pi * 20.0 / sr
    lp_c = 1.0 - math.exp(-2.0 * math.pi * 2500.0 / sr)
    ef_c = 1.0 - math.exp(-1.0 / (0.003 * sr))
    es_c = 1.0 - math.exp(-1.0 / (0.120 * sr))
    for k in range(n):
        if st[RATIO] != st[RATIO_T]:
            st[RATIO] += (st[RATIO_T] - st[RATIO]) * coef
            if abs(st[RATIO_T] - st[RATIO]) < 1e-6:
                st[RATIO] = st[RATIO_T]
        dry = x_in[k]
        x = dry - st[DCX] + dc_r * st[DCY]
        st[DCX] = dry
        st[DCY] = x
        w = ist[WRITE]
        buf[w & BUF_MASK] = x
        mag = abs(x)
        st[ENV_F] += (mag - st[ENV_F]) * ef_c
        st[ENV_S] += (mag - st[ENV_S]) * es_c
        st[LPA] += (x - st[LPA]) * lp_c
        st[LPB] += (st[LPA] - st[LPB]) * lp_c
        ist[DECIM_N] += 1
        if ist[DECIM_N] >= ist[DECIM]:
            ist[DECIM_N] = 0
            ana[ist[ANA_W] & ANA_MASK] = st[LPB]
            ist[ANA_W] += 1
            ist[SINCE] += 1
        if ist[FADE_DIR] == 0 and ist[PENDING] == 1:
            ist[P_AGE] += 1
            quiet = st[ENV_F] < GATE
            onset = st[ENV_F] > GATE and st[ENV_F] > st[ENV_S] * ONSET_RATIO
            if quiet or onset or ist[P_AGE] > ist[P_TIMEOUT]:
                ist[FADE_DIR] = -1
        elif ist[PENDING] == 0:
            ist[P_AGE] = 0
        if ist[FADE_DIR] < 0:
            st[FADE_G] -= st[FADE_STEP]
            if st[FADE_G] <= 0.0:
                st[FADE_G] = 0.0
                g = min(max(ist[PGRAIN], 64), BUF // 2)
                ist[GRAIN] = g
                ist[PENDING] = 0
                ist[P_AGE] = 0
                ist[FADE_DIR] = 1
        elif ist[FADE_DIR] > 0:
            st[FADE_G] += st[FADE_STEP]
            if st[FADE_G] >= 1.0:
                st[FADE_G] = 1.0
                ist[FADE_DIR] = 0
        grain = float(ist[GRAIN])
        ph = st[PHASE] + (1.0 - st[RATIO]) / grain
        if ph >= 1.0:
            ph -= 1.0
        elif ph < 0.0:
            ph += 1.0
        st[PHASE] = ph
        if st[WET] < st[WET_T]:
            st[WET] = min(st[WET] + st[WET_STEP], st[WET_T])
        elif st[WET] > st[WET_T]:
            st[WET] = max(st[WET] - st[WET_STEP], st[WET_T])
        y = dry
        if st[WET] > 0.0001:
            p2 = ph + 0.5
            if p2 >= 1.0:
                p2 -= 1.0
            s1 = _hermite(buf, w, MIN_DELAY + ph * grain)
            s2 = _hermite(buf, w, MIN_DELAY + p2 * grain)
            wet = (_win_sin(win, ph) * s1 + _win_sin(win, p2) * s2) * st[FADE_G]
            y = st[WET] * wet + (1.0 - st[WET]) * dry
        out[k] = y
        ist[WRITE] = w + 1
        if ist[SINCE] >= 128:
            ist[SINCE] = 0
            _analyse(ana, lin, nsdf, pre, st, ist)
            _choose_grain(st, ist)


try:  # numba makes this real-time; plain Python is only good for tests
    from numba import njit
    _win_sin = njit(cache=True)(_win_sin)
    _hermite = njit(cache=True)(_hermite)
    _analyse = njit(cache=True)(_analyse)
    _choose_grain = njit(cache=True)(_choose_grain)
    _process = njit(cache=True)(_process)
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False


class PitchShifter:
    """Mono, real-time. ``prepare`` allocates; ``process`` does not."""

    def __init__(self, sr: float = 48000.0, max_block: int = 4096, low_latency: bool = True):
        self.low_latency = low_latency
        self.semitones = 0
        self.sr = 48000.0
        self.prepare(sr, max_block)

    def prepare(self, sr: float, max_block: int) -> None:
        self.sr = float(sr) if sr > 8000 else 48000.0
        self.buf = np.zeros(BUF)
        self.win = np.sin(np.pi * np.arange(WIN + 1) / WIN) ** 2
        self.ana = np.zeros(ANA)
        self.lin = np.zeros(ANA)
        self.nsdf = np.zeros(MAX_LAG + 2)
        self.pre = np.zeros(ANA + 1)
        self.out = np.zeros(max(int(max_block), 1))
        self.st = np.zeros(17)
        self.ist = np.zeros(15, dtype=np.int64)
        self.reset()
        if HAVE_NUMBA:
            # Compile now (control thread), not on the first audio block.
            _process(np.zeros(8), self.out, min(8, len(self.out)), self.buf, self.win,
                     self.ana, self.lin, self.nsdf, self.pre, self.st, self.ist)
            self.reset()

    def reset(self) -> None:
        """Clear all history. Allocation-free."""
        sr = self.sr
        for a in (self.buf, self.ana, self.lin, self.nsdf, self.pre, self.st):
            a[...] = 0.0
        self.ist[...] = 0
        st, ist = self.st, self.ist
        st[SR] = sr
        st[FADE_STEP] = 1.0 / 64.0
        st[WET_STEP] = 1.0 / (0.020 * sr)
        st[FADE_G] = 1.0
        ist[DECIM] = max(1, int(sr / 12000.0 + 0.5))
        ist[P_TIMEOUT] = int(0.15 * sr)
        s = sr / 48000.0
        lo, default = (160, 288) if self.low_latency else (384, 800)
        ist[HALF_MIN], ist[HALF_MAX], ist[HALF_DEF] = int(lo * s), int(2000 * s), int(default * s)
        ist[GRAIN] = ist[PGRAIN] = ist[HALF_DEF] * 2
        self.set_semitones(self.semitones)
        st[RATIO] = st[RATIO_T]
        st[WET] = st[WET_T]

    def set_semitones(self, semitones: float) -> None:
        """Safe from any thread: two float writes the audio thread ramps to."""
        self.semitones = semitones
        ratio = 2.0 ** (float(semitones) / 12.0)
        self.st[RATIO_T] = ratio
        self.st[WET_T] = 1.0 if abs(ratio - 1.0) > 1e-5 else 0.0

    @property
    def active(self) -> bool:
        return self.st[WET_T] > 0 or self.st[WET] > 0

    def latency_samples(self) -> float:
        return MIN_DELAY + self.ist[GRAIN] * 0.5

    def detected_hz(self) -> float:
        return float(self.st[HZ])

    def process(self, x: np.ndarray, n: int | None = None) -> np.ndarray:
        n = len(x) if n is None else n
        if len(self.out) < n:
            self.out = np.zeros(n)
        out = self.out[:n]
        _process(np.asarray(x, dtype=np.float64), out, n, self.buf, self.win, self.ana,
                 self.lin, self.nsdf, self.pre, self.st, self.ist)
        return out
