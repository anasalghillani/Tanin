"""The signal chain: what feeds what, and where mono becomes stereo."""

from __future__ import annotations

import numpy as np

from .blocks import (
    Amp,
    Cabinet,
    Compressor,
    Delay,
    Drive,
    IRLoader,
    Modulation,
    NoiseGate,
    Output,
    Reverb,
)
from .core import SmoothedParam, clampf, db2lin, sanitize
from .fx.slots import FxSlots

# Order matters and matches how these are wired on a real board: dynamics and
# dirt in front of the amp, time-based effects after the cab where they belong.
# "pre", "loop" and "rack" are slot racks that can hold any slot effect
# (amprack/dsp/fx): stomp boxes before the amp, an effects loop after the
# cab, and a studio rack at the very end. Empty racks pass audio untouched.
MONO_ORDER = ("gate", "comp", "pre", "drive", "amp", "cab", "ir")
STEREO_ORDER = ("loop", "mod", "delay", "reverb", "rack")
SLOT_RACKS = ("pre", "loop", "rack")
CHUNK = 256   # largest piece the chain processes at once, see Chain.process


class Chain:
    def __init__(self):
        self.blocks = {
            "gate": NoiseGate(),
            "comp": Compressor(),
            "drive": Drive(),
            "amp": Amp(),
            "cab": Cabinet(),
            "ir": IRLoader(),
            "mod": Modulation(),
            "delay": Delay(),
            "reverb": Reverb(),
            "output": Output(),
            "pre": FxSlots("pre", channels=1),
            "loop": FxSlots("loop", channels=2),
            "rack": FxSlots("rack", channels=2),
        }
        self.input_gain_db = 0.0
        self.global_bypass = False
        self.input_peak = 0.0

        self._in_gain = SmoothedParam(1.0)
        self.sr = 48000.0
        self.max_block = 512
        self._big = np.zeros((2, 0))

    # -- lifecycle ---------------------------------------------------------

    def prepare(self, sr: float, max_block: int) -> None:
        self.sr = float(sr)
        self.max_block = int(max_block)
        for b in self.blocks.values():
            b.prepare(sr, max_block)
        self._in_gain.prepare(max_block)
        self._in_gain.snap(db2lin(self.input_gain_db))
        self._big = np.zeros((2, self.max_block)) if self.max_block > CHUNK else np.zeros((2, 0))

    def reset(self) -> None:
        for b in self.blocks.values():
            b.reset()

    def __getitem__(self, key: str):
        return self.blocks[key]

    # -- processing --------------------------------------------------------

    def process(self, mono_in: np.ndarray) -> np.ndarray:
        """mono_in is (n,) float64. Returns (2, n) float64.

        A driver buffer larger than CHUNK is run as CHUNK-sized pieces. The
        modulation and delay blocks read their delay line before they write
        it, so no delay can be shorter than the piece being processed: at a
        2048-sample buffer a chorus's 8 ms centre delay became 43 ms and a
        flanger turned into a slapback, i.e. the same preset sounded smeared
        and detuned on a big buffer. In pieces of 256 every buffer size
        sounds like a 256 one, and knob smoothing stays as quick."""
        n = mono_in.shape[-1]
        if n > CHUNK and n <= self._big.shape[1]:
            out = self._big[:, :n]
            peak = 0.0
            for a in range(0, n, CHUNK):
                b = min(n, a + CHUNK)
                out[:, a:b] = self._process(mono_in[a:b])
                peak = max(peak, self.input_peak)
            self.input_peak = peak
            return out
        return self._process(mono_in)

    def _process(self, mono_in: np.ndarray) -> np.ndarray:
        n = mono_in.shape[-1]
        self.input_peak = float(np.max(np.abs(mono_in))) if n else 0.0

        self._in_gain.set(db2lin(clampf(self.input_gain_db, -24.0, 36.0)))
        sig = mono_in * self._in_gain.ramp(n)

        if self.global_bypass:
            out = np.stack((sig, sig))
            return sanitize(out)

        for key in MONO_ORDER:
            sig = self.blocks[key].process(sig)

        stereo = np.stack((sig, sig))

        for key in STEREO_ORDER:
            stereo = self.blocks[key].process(stereo)

        stereo = self.blocks["output"].process(stereo)
        return sanitize(stereo)

    # -- state -------------------------------------------------------------

    PARAM_SPEC = {
        "gate": ("enabled", "threshold_db", "attack_ms", "release_ms"),
        "comp": ("enabled", "threshold_db", "ratio", "attack_ms", "release_ms",
                 "makeup_db", "mix"),
        "drive": ("enabled", "model", "drive", "tone", "level", "mix"),
        "amp": ("enabled", "model", "gain", "bass", "mid", "treble", "presence",
                "master", "sag"),
        "cab": ("enabled", "model", "mic", "position", "distance"),
        "ir": ("enabled", "mix", "gain_db", "ir_path"),
        "mod": ("enabled", "mode", "rate", "depth", "feedback", "mix",
                "stereo_spread"),
        "delay": ("enabled", "mode", "time_ms", "feedback", "mix", "tone",
                  "modulation"),
        "reverb": ("enabled", "mode", "size", "damping", "mix", "width",
                   "predelay_ms"),
        "output": ("enabled", "volume_db", "width"),
    }

    def preload(self, state: dict) -> None:
        """Build any slot effects ``state`` uses, so that ``apply(state)`` on
        the audio thread is only reference swaps. Call off the audio thread."""
        if not isinstance(state, dict):
            return
        for key in SLOT_RACKS:
            self.blocks[key].preload_state(state.get(key))

    def snapshot(self) -> dict:
        state = {"input_gain_db": self.input_gain_db}
        for key, names in self.PARAM_SPEC.items():
            b = self.blocks[key]
            state[key] = {nm: getattr(b, nm) for nm in names}
        for key in SLOT_RACKS:
            state[key] = self.blocks[key].state()
        return state

    def apply(self, state: dict) -> None:
        """Load a preset. Safe from any thread for scalars; the engine routes
        this through its command queue so it lands between blocks.

        A preset is a *complete* sound: any block or parameter it leaves out
        goes back to its factory default rather than keeping whatever the last
        preset set. Otherwise the gate from a metal preset stays on in the
        clean preset loaded after it, and a preset sounds different depending
        on what was loaded before it.

        Two things are deliberately not reset when absent: the input gain,
        which belongs to the guitar and interface rather than to the sound,
        and the IR file, which the engine loads (file I/O cannot happen here,
        see ``Engine.apply_preset``).

        Values are coerced to the default's type and anything unusable falls
        back to the default, because this runs on the audio thread and a
        string where a float belongs would raise on every block.
        """
        if not isinstance(state, dict):
            return
        if "input_gain_db" in state:
            self.input_gain_db = _coerce(state["input_gain_db"], self.input_gain_db)
        for key, names in self.PARAM_SPEC.items():
            src = state.get(key)
            if not isinstance(src, dict):
                src = {}
            b = self.blocks[key]
            defaults = _DEFAULTS[key]
            for nm in names:
                if nm == "ir_path":
                    continue
                setattr(b, nm, _coerce(src.get(nm, defaults[nm]), defaults[nm]))
        # Slot racks: missing means empty, like any other omitted block.
        for key in SLOT_RACKS:
            self.blocks[key].apply_state(state.get(key))


def _coerce(value, default):
    """``value`` as the same type as ``default``, or ``default`` if it can't be."""
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            return default
        v = float(value)
        return v if np.isfinite(v) else default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    return default


# What a freshly built chain looks like: the reference "omitted means this".
# Built once at import from the blocks' own constructors, so a new parameter
# picks up its default here without a second list to keep in sync.
_DEFAULTS = Chain().snapshot()
