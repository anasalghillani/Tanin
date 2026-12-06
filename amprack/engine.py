"""Audio engine.

Owns the stream and the callback. Everything the UI wants to change either is
a plain float attribute (safe: a CPython attribute store is atomic and the
worst case is a value landing one block late) or goes through ``post()``,
a deque drained at the top of each block.

Rules the callback obeys:

*   No allocation that scales with anything but the block size.
*   No locks, no file I/O, no logging.
*   Never raises: a failure degrades to silence-plus-a-counter, so a bug shows
    up as a number in the status bar instead of a crashed stream.
"""

from __future__ import annotations

import gc
import math
import os
import sys
import time
from collections import deque

import numpy as np

# sounddevice ships two PortAudio builds and picks the non-ASIO one unless
# this is set *before* import. On this machine ASIO measured 11.4 ms round
# trip against 45 ms for WASAPI, so it is worth the environment poke.
os.environ.setdefault("SD_ENABLE_ASIO", "1")
import sounddevice as sd  # noqa: E402

from .dsp.chain import Chain
from .instruments import GuitarInstrument, VocalsInstrument
from .dsp.fx import sidechain as _sidechain
from .looper import Looper
from .mixer import BUSES, Mixer
from .recorder import Recorder
from .tuner import InputRing

TIGHT_SWITCH = 0.0005     # seconds: interpreter hand-over while audio runs
BLOCK_SIZES = (64, 96, 128, 192, 256, 384, 512)
SAMPLE_RATES = (44100, 48000, 96000)


class Metronome:
    """Click track. Useful enough while looping to be worth the 30 lines."""

    def __init__(self):
        self.enabled = False
        self.bpm = 100.0
        self.beats_per_bar = 4
        self.level = 0.35
        self.sr = 48000.0
        self._click = np.zeros(0)
        self._accent = np.zeros(0)
        self._counter = 0.0
        self._beat = 0
        self._play_pos = -1
        self._play_buf = None

    def prepare(self, sr: float) -> None:
        self.sr = float(sr)
        self._click = self._make(1600.0, 0.028)
        self._accent = self._make(2400.0, 0.034)
        self._counter = 0.0
        self._beat = 0
        self._play_pos = -1

    def _make(self, freq: float, dur: float) -> np.ndarray:
        n = int(self.sr * dur)
        t = np.arange(n) / self.sr
        env = np.exp(-t * 55.0)
        return (np.sin(2 * math.pi * freq * t) * env).astype(np.float64)

    def render(self, out: np.ndarray, n: int) -> None:
        if not self.enabled:
            self._play_pos = -1
            return
        period = self.sr * 60.0 / max(self.bpm, 20.0)
        for i in range(n):
            if self._counter <= 0.0:
                self._counter += period
                self._play_buf = self._accent if self._beat == 0 else self._click
                self._play_pos = 0
                self._beat = (self._beat + 1) % max(self.beats_per_bar, 1)
            self._counter -= 1.0
            if self._play_pos >= 0 and self._play_buf is not None:
                if self._play_pos < len(self._play_buf):
                    v = self._play_buf[self._play_pos] * self.level
                    out[0, i] += v
                    out[1, i] += v
                    self._play_pos += 1
                else:
                    self._play_pos = -1


class BroadcastOut:
    """A second, independent output stream for Discord / OBS / streaming.

    ASIO talks to the hardware directly and never enters the Windows audio
    graph, so nothing that captures application audio can hear it. This opens a
    normal WASAPI stream in parallel and feeds it a copy of the mix, which
    makes Tanin audible to anything that records apps.

    It runs on its **own clock**, so it cannot share buffers with the main
    callback -- the two devices drift apart by tens of parts per million and
    would collide. A ring buffer absorbs that, plus a slow one-sample-at-a-time
    correction to stop the fill level walking into an underrun over an hour.
    Deliberately higher latency than the monitor path: this is for listeners,
    who cannot tell, not for the player, who can.
    """

    def __init__(self):
        self.enabled = False
        self.device: int | None = None
        self.level = 1.0
        self.running = False
        self.underruns = 0
        self.overruns = 0
        self.last_error = ""

        self.sr = 48000.0
        self._cap = 0
        self._ring = np.zeros((2, 0), dtype=np.float32)
        self._w = 0
        self._r = 0
        self._target = 0
        self._warmup = 0
        self._tone_left = 0
        self._tone_phase = 0.0
        self._stream: sd.OutputStream | None = None

    def prepare(self, sr: float) -> None:
        self.sr = float(sr)
        self._cap = int(sr * 0.5)
        self._ring = np.zeros((2, self._cap), dtype=np.float32)
        self._target = int(sr * 0.12)
        self._w = self._target
        self._r = 0
        self.underruns = 0
        self.overruns = 0
        # The device's first few callbacks land before the main engine has
        # pushed anything real. Counting those as gaps would put a permanent
        # warning in the status bar for a condition that always resolves.
        self._warmup = int(self.sr * 0.5)

    def start(self, device: int | None, sr: float) -> str:
        self.stop()
        if device is None:
            return "no device selected"
        self.prepare(sr)
        self.device = device
        try:
            self._stream = sd.OutputStream(
                samplerate=int(sr), blocksize=0, device=device, channels=2,
                dtype="float32", latency="high", callback=self._cb)
            self._stream.start()
            self.running = True
            self.last_error = ""
            return ""
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._stream = None
            self.running = False
            return self.last_error

    def stop(self) -> None:
        s = self._stream
        self._stream = None
        self.running = False
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

    # -- called from the main audio callback -------------------------------

    def push(self, wet: np.ndarray, n: int) -> None:
        if not self.running or self._cap == 0:
            return
        w = self._w
        end = w + n
        g = self.level
        if end <= self._cap:
            self._ring[0, w:end] = wet[0] * g
            self._ring[1, w:end] = wet[1] * g
        else:
            first = self._cap - w
            self._ring[0, w:] = wet[0, :first] * g
            self._ring[1, w:] = wet[1, :first] * g
            rest = end - self._cap
            self._ring[0, :rest] = wet[0, first:] * g
            self._ring[1, :rest] = wet[1, first:] * g
        self._w = end % self._cap

    # -- the broadcast device's own callback -------------------------------

    def test_tone(self, seconds: float = 2.0) -> None:
        """Play a tone out of the Stream Out device only.

        Lets the setup be checked before relying on it: you should NOT hear
        this, and whoever is listening on Discord should.
        """
        self._tone_left = int(self.sr * seconds)

    def _cb(self, outdata, frames, time_info, status) -> None:
        try:
            if self._tone_left > 0:
                n = min(frames, self._tone_left)
                t = (self._tone_phase + np.arange(frames)) / self.sr
                self._tone_phase += frames
                tone = (np.sin(2 * np.pi * 660.0 * t) * 0.25).astype(np.float32)
                tone[n:] = 0.0
                outdata[:, 0] = tone
                outdata[:, 1] = tone
                self._tone_left -= n
                return
            cap = self._cap
            r = self._r
            avail = (self._w - r) % cap
            warm = self._warmup > 0
            if warm:
                self._warmup -= frames

            if avail < frames:
                # Producer has not caught up: emit silence rather than replay
                # stale audio, and let the counter say so.
                outdata[:] = 0.0
                if not warm:
                    self.underruns += 1
                self._r = (self._w - self._target) % cap
                return
            if avail > cap - frames * 2:
                # Fell too far behind; jump forward instead of wrapping past
                # the writer, which would play the buffer backwards in time.
                r = (self._w - self._target) % cap
                if not warm:
                    self.overruns += 1

            # Gentle drift correction: at most one sample per block, and only
            # outside a wide deadband. Two independent clocks differ by tens of
            # ppm, so this fires rarely and is inaudible when it does.
            skew = avail - self._target
            adjust = 0
            if skew > self.sr * 0.03:
                adjust = 1
            elif skew < -self.sr * 0.03:
                adjust = -1

            take = frames + adjust
            end = r + take
            if end <= cap:
                chunk = self._ring[:, r:end]
            else:
                chunk = np.concatenate(
                    (self._ring[:, r:], self._ring[:, : end - cap]), axis=1)
            if adjust == 1:
                chunk = chunk[:, :frames]           # drop one sample
            elif adjust == -1:
                chunk = np.concatenate((chunk, chunk[:, -1:]), axis=1)
            outdata[:, 0] = chunk[0]
            outdata[:, 1] = chunk[1]
            self._r = end % cap
        except Exception:
            outdata[:] = 0.0
            self.underruns += 1


class Engine:
    def __init__(self, recordings_dir: str):
        # Instruments, in mixer order. Each reads its own hardware input and
        # runs its own chain; all of them play at once.
        self.guitar = GuitarInstrument(input_channel=0)
        self.vocals = VocalsInstrument(input_channel=1)
        self.instruments = [self.guitar, self.vocals]
        self.mixer = Mixer([i.key for i in self.instruments])
        # The mic, handed to effects that need it (the talkbox) in the same
        # block. It follows the Vocals input, so set the mic jack there.
        self.sidechain = _sidechain.MIC
        self._voice_gain = 1.0
        self.looper = Looper()
        self.looper.post = self.post   # loop buttons land between blocks
        self.recorder = Recorder(recordings_dir)
        self.metronome = Metronome()
        self.broadcast = BroadcastOut()
        self.broadcast_device: int | None = None
        self.input_ring = InputRing(16384)

        self.samplerate = 48000
        self.blocksize = 256          # what the user asked for
        self.active_blocksize = 256   # what the driver actually gave us
        self.input_device = None
        self.output_device = None
        self.exclusive = True         # WASAPI exclusive mode -> real latency
        self.using_asio = False
        # Latency. "tight": ask the driver for the smallest buffering the
        # chosen buffer size allows (see _latency_request). "safe": take
        # PortAudio's own conservative default, as Tanin did before Dec 2026.
        self.latency_mode = "tight"
        self.latency_relaxed = False  # tight was dropping out; fell back to safe
        self.asio_driver_buffer = 0   # what the driver's control panel is set to
        self.latency_request = "low"  # what the open stream was asked for
        self._started_at = 0.0
        self.monitor_dry = False
        self.rate_fallback: tuple[int, int] | None = None
        self.exclusive_fallback = False
        self.channel_peaks = np.zeros(16, dtype=np.float64)
        self.n_input_channels = 1
        # Meters: the callback runs ~190x/s, the UI ~30x/s, so peaks are
        # accumulated per block and handed over on request (see read_meters).
        self.out_peaks = np.zeros(2, dtype=np.float64)
        self.in_clips = 0             # blocks where the guitar input hit full scale
        self.out_clips = 0            # blocks the final hard clip had to cut
        self.output_muted = False     # tuner mute: silence out, keep metering
        self._meter_take = False
        self._in_acc = np.zeros(16, dtype=np.float32)
        self._in_blk = np.zeros(16, dtype=np.float32)
        self._out_acc = np.zeros(2, dtype=np.float64)
        self._out_blk = np.zeros(2, dtype=np.float64)
        self._abs_in = np.zeros((0, 8), dtype=np.float32)
        self._abs_out = np.zeros((2, 0), dtype=np.float64)
        self._mute_gain = 1.0
        self._ramp = np.zeros(0, dtype=np.float64)
        self._gain_buf = np.zeros(0, dtype=np.float64)

        self.stream: sd.Stream | None = None
        self.running = False
        self.last_error = ""
        self.xruns = 0
        self.late_blocks = 0          # callbacks that arrived a buffer late
        self.dropouts_total = 0       # xruns + late blocks since the app started
        self.buffer_stepped = 0       # block size picked after dropouts (0: none)
        self._last_cb = 0.0
        self._drop_mark = (0.0, 0)
        self._switch_interval = None
        self.callback_errors = 0
        self.last_callback_exc = ""
        self.load = 0.0               # 0..1 fraction of the block deadline used
        self.peak_load = 0.0
        self.blocks_processed = 0
        self.stream_latency_ms = 0.0

        self._commands: deque = deque()
        self._mono_in = np.zeros(0, dtype=np.float64)
        self._outs: list = [None] * len(self.instruments)
        self._click = np.zeros((2, 0), dtype=np.float64)
        self._loop_part = np.zeros((2, 0), dtype=np.float64)
        self._vox = np.zeros((2, 0), dtype=np.float64)
        self._deadline = 1.0

    # -- instruments -------------------------------------------------------

    @property
    def chain(self) -> Chain:
        """The guitar chain. Kept so today's guitar UI works unchanged."""
        return self.guitar.chain

    @property
    def input_channel(self) -> int:
        """Which hardware input the guitar is in."""
        return self.guitar.input_channel

    @input_channel.setter
    def input_channel(self, ch: int) -> None:
        self.guitar.input_channel = int(ch)

    def instrument(self, key: str):
        for inst in self.instruments:
            if inst.key == key:
                return inst
        raise KeyError(key)

    # -- control-thread API ------------------------------------------------

    def post(self, fn) -> None:
        """Queue a callable to run at the top of the next block.

        For anything that would resize or swap a buffer. deque.append and
        popleft are atomic in CPython, so this needs no lock.

        With no stream running there is no audio thread to race and no block
        to wait for, so it runs right away. Queuing it instead would leave it
        sitting there until the next start, which used to throw it away.
        """
        if self.running and self.stream is not None:
            self._commands.append(fn)
        else:
            fn()

    def post_call(self, fn, *args) -> None:
        """``post(lambda: fn(*args))`` without the lambda, so the window can
        ask for it when the engine runs in its own process (``remote.py``):
        a lambda cannot cross to another process, a method and plain
        arguments can."""
        self.post(lambda: fn(*args))

    remote = False       # True on remote.RemoteEngine

    @property
    def api(self):
        """This module's own functions (list_devices, hostapi_name, ...),
        reachable the same way whether the engine is here or in its own
        process."""
        return sys.modules[__name__]

    @property
    def alive(self) -> bool:
        return True

    def close(self) -> None:
        """The app is closing."""
        self.recorder.stop()
        self.stop()

    def _drain_commands(self) -> None:
        """Run everything still queued. Control thread, stream not running."""
        while True:
            try:
                fn = self._commands.popleft()
            except IndexError:
                return
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self.last_callback_exc = repr(exc)

    def _read_ir(self, path: str):
        """Read, resample and FFT an IR file. Control thread only."""
        import soundfile as sf
        data, sr = sf.read(path, dtype="float64", always_2d=True)
        ir = data[:, 0]
        if abs(sr - self.samplerate) > 1:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), int(self.samplerate))
            ir = resample_poly(ir, int(self.samplerate) // g, int(sr) // g)
        return self.chain["ir"].build_kernel(ir)

    def load_ir(self, path: str) -> str:
        """Read the IR and do all its maths here, on the control thread; the
        audio thread only swaps a reference."""
        try:
            kernel = self._read_ir(path)
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"
        self.post(lambda: self.chain["ir"].set_kernel(kernel, path))
        return ""

    def clear_ir(self) -> None:
        self.post(lambda: self.chain["ir"].set_kernel(None, ""))

    def apply_preset(self, state: dict) -> str:
        """Load a whole preset, including its IR file. Returns '' or an error.

        The IR file is read here (file I/O is banned on the audio thread), then
        the IR swap and every knob land together in one queued command, so the
        new sound starts on a block boundary instead of in pieces. If the IR
        file can't be read, the rest of the preset still loads, the IR block
        is switched off, and the error comes back for the UI to show.
        """
        ir_state = state.get("ir") if isinstance(state, dict) else None
        path = ir_state.get("ir_path", "") if isinstance(ir_state, dict) else ""
        path = path if isinstance(path, str) else ""
        blk = self.chain["ir"]
        err = ""
        kernel = None
        keep = bool(path) and path == blk.ir_path and blk.has_ir
        if path and not keep:
            if not os.path.isfile(path):
                err = f"IR file not found: {path}"
            else:
                try:
                    kernel = self._read_ir(path)
                except Exception as exc:  # noqa: BLE001
                    err = f"Could not load IR {os.path.basename(path)}: " \
                          f"{type(exc).__name__}: {exc}"

        # Slot effects the preset uses are built here, not on the audio thread.
        self.chain.preload(state)

        def swap():
            if not keep:
                blk.set_kernel(kernel, path if kernel is not None else "")
            self.chain.apply(state)
            if not blk.has_ir:
                blk.enabled = False

        self.post(swap)
        return err

    # -- stream lifecycle --------------------------------------------------

    def _extra_settings(self):
        if not self.exclusive or self.using_asio:
            return None, None
        try:
            hostapi_in = sd.query_devices(self.input_device)["hostapi"]
            hostapi_out = sd.query_devices(self.output_device)["hostapi"]
            wasapi = next(i for i, h in enumerate(sd.query_hostapis())
                          if h["name"] == "Windows WASAPI")
        except Exception:
            return None, None
        si = sd.WasapiSettings(exclusive=True) if hostapi_in == wasapi else None
        so = sd.WasapiSettings(exclusive=True) if hostapi_out == wasapi else None
        return si, so

    def _probe_asio_blocksize(self) -> int:
        """Ask the ASIO driver what buffer size it actually intends to use.

        ASIO buffer size belongs to the driver's own control panel, not to us.
        Guessing and letting PortAudio adapt would add a buffer of latency
        silently, so we open a throwaway stream, watch one callback, and then
        size every DSP buffer to exactly that.
        """
        seen: list[int] = []

        def probe_cb(indata, outdata, frames, t, status):
            seen.append(frames)
            outdata[:] = 0.0

        try:
            s = sd.Stream(samplerate=self.samplerate, blocksize=0,
                          device=(self.input_device, self.input_device),
                          channels=(1, 2), dtype="float32", callback=probe_cb)
            s.start()
            for _ in range(40):
                if seen:
                    break
                time.sleep(0.005)
            s.stop()
            s.close()
        except Exception:
            return 0
        return max(seen) if seen else 0

    def start(self) -> str:
        """Open the stream. Returns an error string, or '' on success.

        A rejected sample rate is retried once at whatever the device says it
        wants. Windows shared-mode devices change their format behind your back
        (any other app, or the vendor's control panel, can move it), so the
        request that worked yesterday can fail today for a reason that has
        nothing to do with the user.
        """
        self.rate_fallback = None
        self.exclusive_fallback = False

        err = self._try_start()
        if not err:
            return ""

        # Retry 1: the device refused the sample rate.
        if "sample rate" in err.lower():
            try:
                native = int(sd.query_devices(self.input_device)["default_samplerate"])
            except Exception:
                native = 0
            if native and native != self.samplerate:
                requested = self.samplerate
                self.samplerate = native
                if not self._try_start():
                    self.last_error = ""
                    self.rate_fallback = (requested, native)
                    return ""
                self.samplerate = requested

        # Retry 2: exclusive mode is not always negotiable, and a working
        # shared-mode stream beats a correct-in-principle error dialog.
        if self.exclusive and not self.using_asio:
            self.exclusive = False
            if not self._try_start():
                self.last_error = ""
                self.exclusive_fallback = True
                return ""
            self.exclusive = True

        self.last_error = err
        return err

    def _latency_request(self):
        """What to ask PortAudio for, per direction, in seconds (or "low").

        The delay you feel is almost all driver buffering; Tanin's own DSP
        adds about 0.2 ms. PortAudio's "low" is not low on the older Windows
        APIs: its DirectSound and MME defaults are well over 100 ms each way.
        Asking for a figure tied to the buffer size instead brings those
        down to a few tens of ms, and the Buffer setting then moves it.
        WASAPI and everything outside Windows keep "low": there it already
        is the device's own minimum period.
        """
        if self.latency_mode != "tight":
            return "low"
        b = self.active_blocksize / float(self.samplerate)

        def one(dev):
            api = hostapi_name(dev)
            if api == "ASIO":
                return b
            if api == "Windows DirectSound":
                return max(2.0 * b, 0.020)
            if api == "MME":
                return max(3.0 * b, 0.030)
            if api == "Windows WDM-KS":
                return max(b, 0.003)
            return None

        i, o = one(self.input_device), one(self.output_device)
        if i is None and o is None:
            return "low"
        # sounddevice wants both or neither as numbers: fill the other side
        # with the device's own low default.
        def low(dev, kind):
            try:
                return float(sd.query_devices(dev)[f"default_low_{kind}_latency"])
            except Exception:
                return b
        return (i if i is not None else low(self.input_device, "input"),
                o if o is not None else low(self.output_device, "output"))

    def _open(self, blocksize: int, latency) -> None:
        """Size the DSP for ``blocksize`` and start a stream. Raises."""
        self.active_blocksize = int(blocksize)
        self._prepare()
        si, so = self._extra_settings()
        self.latency_request = latency
        self.stream = sd.Stream(
            samplerate=self.samplerate,
            blocksize=self.active_blocksize,
            device=(self.input_device, self.output_device),
            channels=(self._in_channels, 2),
            dtype="float32",
            latency=latency,
            callback=self._callback,
            extra_settings=(si, so) if (si or so) else None,
            finished_callback=self._on_finished,
        )
        self.stream.start()

    def _close_quietly(self) -> None:
        s, self.stream = self.stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

    def _try_start(self) -> str:
        self.stop()
        self.last_error = ""
        try:
            self.using_asio = is_asio(self.input_device)
            self.asio_driver_buffer = 0
            if self.using_asio:
                # ASIO is a single-device duplex API: one driver owns both
                # directions. Pairing it with some other output silently fails
                # or runs two clocks against each other.
                self.output_device = self.input_device
                probed = self._probe_asio_blocksize()
                self.asio_driver_buffer = probed
                opened = False
                if (self.latency_mode == "tight" and probed
                        and 0 < self.blocksize != probed):
                    # The control panel is set larger than the buffer picked
                    # here. Many drivers accept a size from the application
                    # (it is how a DAW's buffer menu works): ask for ours.
                    # A driver whose size is locked to its panel still opens,
                    # but PortAudio then pads our small blocks up to the
                    # driver's big ones, which is worse than using the big
                    # size honestly. The latency it reports tells the two
                    # apart.
                    try:
                        b = self.blocksize / float(self.samplerate)
                        self._open(self.blocksize, (b, b))
                        lat = self.stream.latency
                        locked = 2.0 * probed / float(self.samplerate)
                        # (A size above the panel's, asked for after
                        # dropouts, is kept whatever the driver reports.)
                        if self.blocksize > probed or (lat[0] + lat[1]) < 0.6 * locked:
                            opened = True
                        else:
                            self._close_quietly()
                    except Exception:
                        self._close_quietly()
                if not opened:
                    # The ASIO driver's own control panel owns this number.
                    # We report it rather than fight it.
                    self._open(probed or self.blocksize, "low")
            else:
                self.active_blocksize = self.blocksize
                want = self._latency_request()
                try:
                    self._open(self.blocksize, want)
                except Exception:
                    self._close_quietly()
                    if want == "low":
                        raise
                    self._open(self.blocksize, "low")
            self.running = True
            self._started_at = time.perf_counter()
            self._drop_mark = (self._started_at, 0)
            # Python hands the interpreter from thread to thread every 5 ms
            # by default: as long as a whole 256-sample buffer. A window that
            # is busy drawing then makes the audio callback wait out a full
            # buffer and the driver plays a gap. Half a millisecond keeps the
            # callback's wait far inside its deadline.
            if self._switch_interval is None and sys.getswitchinterval() > TIGHT_SWITCH:
                self._switch_interval = sys.getswitchinterval()
                sys.setswitchinterval(TIGHT_SWITCH)
            lat = self.stream.latency
            self.stream_latency_ms = (lat[0] + lat[1]) * 1000.0
            # Refcounting alone keeps the callback clean; a generational GC
            # pass in the middle of a block is a dropout waiting to happen.
            if self.broadcast.enabled:
                self.broadcast.start(self.broadcast_device, self.samplerate)
            gc.collect()
            gc.freeze()
            gc.disable()
            return ""
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.running = False
            self._close_quietly()
            gc.enable()
            return self.last_error

    @property
    def dropouts(self) -> int:
        """Buffers lost since the stream last started."""
        return self.xruns + self.late_blocks

    def relax_if_dropping(self) -> bool:
        """Call a few times a second from the UI. Returns True if it
        restarted the stream.

        Not ASIO: if the tight latency request is producing dropouts right
        after start (more than 12 in the first 6 seconds), reopen once with
        the driver's conservative default and remember it for this session.

        ASIO is never reopened from here: its buffer is the user's choice
        and changing it moves the driver's own control panel. Lost buffers
        are only counted (``dropouts``) so the UI can say so."""
        if not self.running or self.latency_mode != "tight":
            return False
        now = time.perf_counter()
        if self.using_asio:
            return False
        if self.latency_request == "low":
            return False
        if now - self._started_at > 6.0 or self.xruns <= 12:
            return False
        self.latency_mode = "safe"
        self.latency_relaxed = True
        self.start()
        return True

    def stop(self) -> None:
        self.broadcast.stop()
        self.sidechain.clear()
        s = self.stream
        self.stream = None
        self.running = False
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        # Anything queued for a block that never came (a preset clicked just
        # as the stream went down) still has to land.
        self._drain_commands()
        # A take cannot outlive its stream: with no callback feeding the ring
        # the file would just stop growing while the UI still says
        # "recording", and the next start() would resize the ring under the
        # writer thread. Stopped after the stream so the last block is kept.
        self.recorder.stop()
        if self._switch_interval is not None:
            sys.setswitchinterval(self._switch_interval)
            self._switch_interval = None
        if not gc.isenabled():
            gc.enable()
            gc.unfreeze()

    def _on_finished(self) -> None:
        self.running = False

    def _prepare(self) -> None:
        dev = sd.query_devices(self.input_device)
        self._prepare_buffers(int(dev["max_input_channels"]))

    def _prepare_buffers(self, max_in_channels: int) -> None:
        self._in_channels = max(1, min(int(max_in_channels), 8))
        for inst in self.instruments:
            ch = inst.input_channel
            if ch is not None and ch >= self._in_channels:
                # A mono interface: everything shares input 1 rather than
                # reading a jack that is not there.
                inst.input_channel = 0
        sr = float(self.samplerate)
        n = int(self.active_blocksize)
        # Was a clear() further down, which silently dropped preset and IR
        # changes made while stopped. Run them instead (no stream yet, so no
        # race), and before prepare() so it sizes whatever they swapped in.
        self._drain_commands()
        for inst in self.instruments:
            inst.prepare(sr, n)
        self.mixer.prepare(n)
        self.looper.prepare(sr, n)
        self.recorder.prepare(sr)
        self.metronome.prepare(sr)
        self._mono_in = np.zeros(n, dtype=np.float64)
        self._click = np.zeros((2, n), dtype=np.float64)
        self._loop_part = np.zeros((2, n), dtype=np.float64)
        self._vox = np.zeros((2, n), dtype=np.float64)
        self.sidechain.prepare(n)
        self._voice_gain = 1.0
        self._outs = [None] * len(self.instruments)
        self._deadline = n / sr
        self.xruns = 0
        self.late_blocks = 0
        self._last_cb = 0.0
        self.callback_errors = 0
        self.blocks_processed = 0
        self.peak_load = 0.0
        self.channel_peaks[...] = 0.0
        self.out_peaks[...] = 0.0
        self._in_acc[...] = 0.0
        self._out_acc[...] = 0.0
        self._abs_in = np.zeros((n, 8), dtype=np.float32)
        self._abs_out = np.zeros((2, n), dtype=np.float64)
        self._ramp = np.arange(1, n + 1, dtype=np.float64) / n
        self._gain_buf = np.zeros(n, dtype=np.float64)
        self._mute_gain = 0.0 if self.output_muted else 1.0
        self.n_input_channels = self._in_channels

    # -- the callback ------------------------------------------------------

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        try:
            if status:
                if status.input_underflow or status.output_underflow or \
                        status.input_overflow or status.output_overflow:
                    self.xruns += 1
                    self.dropouts_total += 1
            # ASIO calls once per driver buffer, evenly. A call that arrives
            # most of a buffer late means the last one overran or had to wait
            # for the interpreter: the driver played a gap, and it rarely
            # flags that itself.
            if self.using_asio and self._last_cb and \
                    t0 - self._last_cb > 1.75 * self._deadline:
                self.late_blocks += 1
                self.dropouts_total += 1
            self._last_cb = t0

            # Drain queued structural changes. Bounded so a UI that spams
            # commands cannot stretch one block indefinitely.
            for _ in range(8):
                try:
                    self._commands.popleft()()
                except IndexError:
                    break
                except Exception as exc:  # noqa: BLE001
                    self.callback_errors += 1
                    self.last_callback_exc = repr(exc)

            n = frames
            if n > self.active_blocksize or n <= 0:
                # Larger than we sized for: pass silence rather than allocate.
                outdata[:] = 0.0
                return

            nch = min(indata.shape[1], 8)
            # Meter every hardware input, not just the selected one. Picking
            # the right jack is guesswork otherwise -- the channel that moves
            # when you play is the answer. Peaks accumulate across blocks
            # into preallocated arrays: no allocation, no lock.
            a = self._abs_in[:n, :nch]
            np.abs(indata[:, :nch], out=a)
            blk = self._in_blk[:nch]
            np.max(a, axis=0, out=blk)
            np.maximum(self._in_acc[:nch], blk, out=self._in_acc[:nch])
            self.n_input_channels = nch

            # The guitar's channel keeps feeding the tuner, the DI file and
            # the clip light, exactly as before.
            gch = self.guitar.input_channel
            if gch is None or gch >= nch:
                gch = 0
            if blk[gch] >= 0.999:
                self.in_clips += 1
            mono = indata[:, gch].astype(np.float64)
            self.input_ring.push(indata[:, gch], n)

            # The mic sidechain: the Vocals input, whether or not Vocals is
            # on, so a talkbox works with the dry voice switched off.
            sc = self.sidechain
            vch = self.vocals.input_channel
            if vch is None or vch >= nch:
                vch = 0
            sc.write(indata[:, vch], n)
            sc.claimed = False
            sc.voice_gain = 1.0

            # Every enabled instrument reads its own input and runs its
            # own chain. Off means skipped: no CPU.
            outs = self._outs
            for i, inst in enumerate(self.instruments):
                if not inst.enabled:
                    outs[i] = None
                    continue
                if inst is self.guitar:
                    src = mono
                elif inst.uses_audio_input:
                    c = inst.input_channel
                    if c is None or c >= nch:
                        c = 0
                    if blk[c] >= 0.999:
                        inst.in_clips += 1
                    src = indata[:, c].astype(np.float64)
                else:
                    src = None
                outs[i] = inst.process(src, n)

            # A talkbox that is shaping sound fades the dry voice down (its
            # Voice knob), ramped per block so it never clicks.
            target = sc.voice_gain if sc.claimed else 1.0
            g0 = self._voice_gain
            g1 = g0 + (target - g0) * 0.5 if abs(target - g0) > 1e-4 else target
            self._voice_gain = g1
            if g0 < 1.0 or g1 < 1.0:
                for i, inst in enumerate(self.instruments):
                    if inst is self.vocals and outs[i] is not None:
                        v = self._vox[:, :n]
                        np.multiply(self._ramp[:n], g1 - g0, out=v[0])
                        v[0] += g0
                        v[1] = v[0]
                        np.multiply(outs[i], v, out=v)
                        outs[i] = v

            # Strips and sends -> phones / record / stream buses.
            self.mixer.process(outs, n)
            phones = self.mixer.bus_view("phones", n)
            record = self.mixer.bus_view("record", n)
            stream = self.mixer.bus_view("stream", n)

            if self.monitor_dry:
                for bus in (phones, record, stream):
                    bus[0] += mono * 0.5
                    bus[1] += mono * 0.5

            # The looper records what you hear; its playback then goes to
            # every bus.
            looped = self.looper.process(phones, n)
            if looped is not phones:
                lp = self._loop_part[:, :n]
                np.subtract(looped, phones, out=lp)
                phones[...] = looped
                record += lp
                stream += lp

            if self.metronome.enabled:
                click = self._click[:, :n]
                click[...] = 0.0
                self.metronome.render(click, n)
                phones += click
                record += click
                stream += click
            else:
                self.metronome.render(self._click, 0)

            # Tuner mute goes before the recorder and Stream Out, so nobody
            # (you, the take, or Discord) hears the tuning.
            if self.output_muted or self._mute_gain < 1.0:
                self._apply_mute((phones, record, stream), n)
            self.recorder.push(record, mono, n)
            self.broadcast.push(stream, n)

            wet = phones
            np.nan_to_num(wet, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            # Measure before the hard clip, or clipping could never show.
            ao = self._abs_out[:, :n]
            np.abs(wet, out=ao)
            np.max(ao, axis=1, out=self._out_blk)
            np.maximum(self._out_acc, self._out_blk, out=self._out_acc)
            if self._out_blk[0] > 1.0 or self._out_blk[1] > 1.0:
                self.out_clips += 1
            np.clip(wet, -1.0, 1.0, out=wet)
            outdata[:, 0] = wet[0]
            outdata[:, 1] = wet[1]
            self.blocks_processed += 1
            self._publish_meters()

        except Exception as exc:  # noqa: BLE001
            # Nothing here may propagate: PortAudio would abort the stream and
            # the user would just hear it stop. Count it, keep going.
            self.callback_errors += 1
            self.last_callback_exc = repr(exc)
            outdata[:] = 0.0
        finally:
            dt = time.perf_counter() - t0
            self.load = dt / self._deadline
            if self.load > self.peak_load:
                self.peak_load = self.load

    # -- helpers for the UI ------------------------------------------------

    def _apply_mute(self, buses, n: int) -> None:
        """Tuner mute with a one-block ramp so it never clicks."""
        target = 0.0 if self.output_muted else 1.0
        g0 = self._mute_gain
        if g0 == target:
            if target == 0.0:
                for wet in buses:
                    wet[...] = 0.0
            return
        g = self._gain_buf[:n]
        np.multiply(self._ramp[:n], target - g0, out=g)
        g += g0
        for wet in buses:
            wet *= g
        self._mute_gain = target

    def _publish_meters(self) -> None:
        """Callback side of read_meters(): hand over and restart the peaks."""
        if self._meter_take:
            self.channel_peaks[:8] = self._in_acc[:8]
            self.out_peaks[:] = self._out_acc
            self._in_acc[...] = 0.0
            self._out_acc[...] = 0.0
            self._meter_take = False

    def read_meters(self) -> tuple[np.ndarray, np.ndarray]:
        """UI side: peaks gathered since the previous read, per channel.

        The callback is the only writer of the peak arrays. This just raises
        a flag; the callback copies its running maximum out and restarts it
        at the end of its next block. Every block lands in exactly one read,
        and neither side ever waits for the other.
        """
        self._meter_take = True
        return self.channel_peaks, self.out_peaks

    def reset_meters(self) -> None:
        self.peak_load = 0.0
        self.xruns = 0

    def panic(self) -> None:
        """Kill anything ringing: delay tails, reverb, looper playback."""
        for inst in self.instruments:
            self.post(inst.reset)


# --------------------------------------------------------------------------
# Device discovery
# --------------------------------------------------------------------------

def device_name(device: int | None) -> str:
    try:
        return str(sd.query_devices(device)["name"])
    except Exception:
        return ""


def hostapi_name(device: int | None) -> str:
    try:
        return sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
    except Exception:
        return "?"


def is_asio(device: int | None) -> bool:
    return hostapi_name(device) == "ASIO"


def _paren_token(name: str) -> str:
    """The distinctive bit of a Windows device name.

    Windows names virtual cables as 'Line Out (Foo VAD Wave)' on the playback
    side and 'Microphone (Foo VAD Wave)' on the capture side -- the part in
    brackets is the actual device, and the prefix is just its role.
    """
    if "(" in name and ")" in name:
        return name[name.rfind("(") + 1: name.rfind(")")].strip()
    return name.strip()


def matching_input(out_name: str) -> str:
    """Given a playback device, find the capture device that loops back to it.

    This is what turns 'Stream Out' into usable instructions: send the tone to
    a virtual cable's playback end, then tell the user which microphone to pick
    in Discord.
    """
    token = _paren_token(out_name)
    if not token:
        return ""
    for d in list_devices("input"):
        if _paren_token(d["name"]) == token:
            return d["name"]
    return ""


def is_virtual_cable(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in (
        "cable", "voicemeeter", "vb-audio", "vad ", "_vad", "virtual"))


# Words that say what a device *does*, not which box it is. Comparing device
# names without stripping these makes every pair of speakers look identical.
_GENERIC_WORDS = {
    "speakers", "speaker", "line", "out", "output", "input", "microphone",
    "mic", "headphones", "headphone", "asio", "driver", "wave", "usb",
    "audio", "device", "default", "primary", "sound", "digital", "analog",
}


def _hardware_words(name: str) -> set[str]:
    import re
    return {w for w in re.findall(r"[a-z0-9]+", name.lower())
            if len(w) >= 3 and w not in _GENERIC_WORDS}


def same_hardware(a: str, b: str) -> bool:
    """Whether two device names refer to the same physical box.

    'AudioBox ASIO Driver' and 'Speakers (AudioBox USB 96)' are the same
    interface under two host APIs. Streaming to one while ASIO holds the other
    either fails or fights over the device, so this is worth detecting.
    """
    return bool(_hardware_words(a) & _hardware_words(b))


def broadcast_candidates(monitor_device: int | None) -> list[dict]:
    """Output devices worth offering for Stream Out, best first.

    Devices that are the same hardware as the monitor path are excluded
    outright. Sending a second copy to the interface you are already
    monitoring through gives you the same guitar twice, ~120 ms apart -- an
    echo, not a feature.

    Ordering prefers *inaudible* endpoints. Whatever is picked here plays out
    of that device for real, so a physical output means hearing the guitar a
    second time, late. A virtual sink nobody listens to gives Discord an audio
    session to capture and costs the player nothing.
    """
    try:
        monitor_name = sd.query_devices(monitor_device)["name"]
    except Exception:
        monitor_name = ""

    out = []
    seen = set()
    for d in list_devices("output"):
        if d["api"] not in ("Windows WASAPI", "Windows WDM-KS"):
            continue
        if d["channels"] < 2:
            continue
        if monitor_name and same_hardware(d["name"], monitor_name):
            continue
        key = (d["name"], d["api"])
        if key in seen:
            continue
        seen.add(key)
        cable_in = matching_input(d["name"])
        d = dict(d)
        d["cable_input"] = cable_in
        d["is_cable"] = is_virtual_cable(d["name"]) and bool(cable_in)
        out.append(d)

    out.sort(key=lambda d: (_sink_score(d["name"]), d["rank"], d["name"]))
    return out


def suggest_broadcast_device(monitor_device: int | None) -> int | None:
    cands = broadcast_candidates(monitor_device)
    return cands[0]["index"] if cands else None


def find_device(name: str, api: str, kind: str) -> int | None:
    """Resolve a saved device by name + host API rather than by index.

    PortAudio device indices are not stable: they shift when a host API is
    added or removed (enabling ASIO renumbers everything), and when a USB
    interface is plugged in or out. A stored index that silently points at a
    different device is exactly the kind of failure nobody debugs -- it just
    looks like "the app stopped hearing my guitar".
    """
    if not name:
        return None
    devices = list_devices(kind)
    for d in devices:
        if d["name"] == name and d["api"] == api:
            return d["index"]
    for d in devices:            # same box, host API no longer available
        if d["name"] == name:
            return d["index"]
    return None


def resolve_device(name: str, api: str, kind: str,
                   index_hint: int | None, default: int | None) -> int | None:
    """Turn a saved device back into a live index, or fall back to `default`.

    When a name was saved, only that name counts: if the interface is
    unplugged the old index now belongs to some other device, and opening it
    would silently play through the wrong hardware. The bare index is only
    trusted for settings written before names were saved, and only if it
    still exists.
    """
    if name:
        found = find_device(name, api, kind)
        return found if found is not None else default
    if index_hint is not None and any(
            d["index"] == index_hint for d in list_devices(kind)):
        return index_hint
    return default


def list_devices(kind: str) -> list[dict]:
    """kind is 'input' or 'output'. Returns the useful subset, best APIs first."""
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    apis = {i: h["name"] for i, h in enumerate(sd.query_hostapis())}
    # WASAPI first (exclusive mode is the low-latency path on Windows without
    # a vendor ASIO driver), then ASIO if this PortAudio build has it.
    rank = {"ASIO": 0, "Windows WASAPI": 1, "Windows WDM-KS": 2,
            "Windows DirectSound": 3, "MME": 4}
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d[key] < 1:
            continue
        api = apis.get(d["hostapi"], "?")
        out.append({
            "index": i,
            "name": d["name"],
            "api": api,
            "channels": d[key],
            "default_sr": int(d["default_samplerate"]),
            "rank": rank.get(api, 9),
        })
    out.sort(key=lambda d: (_sink_score(d["name"]), d["rank"], d["name"]))
    return out


def best_devices(devs: list[dict]) -> list[dict]:
    """The lowest-delay choice in a device list: every real ASIO device when
    there is one, otherwise the single best WASAPI or WDM-KS device. Virtual
    cables and streaming sinks never count."""
    real = [d for d in devs if _sink_score(d["name"]) == 2 and d["rank"] <= 2]
    if not real:
        return []
    top = min(d["rank"] for d in real)
    best = sorted((d for d in real if d["rank"] == top), key=lambda d: d["name"])
    return best if top == 0 else best[:1]


def menu_devices(kind: str) -> list[dict | None]:
    """The device list as the pickers show it: the lowest-delay choice
    (marked ``best``), then the Windows DirectSound devices, then ``None``
    (draw a gap), then everything else in the usual order. With nothing on
    top there is no gap."""
    devs = list_devices(kind)
    best = best_devices(devs)
    picked = {d["index"] for d in best}
    first = [d for d in devs if d["api"] == "Windows DirectSound"]
    rest = [d for d in devs
            if d["api"] != "Windows DirectSound" and d["index"] not in picked]
    top = [dict(d, best=True) for d in best] + first
    if top and rest:
        return top + [None] + rest
    return top + rest


def menu_label(d: dict) -> str:
    """What a picker shows for one device."""
    tag = "  \u2014 lowest delay" if d.get("best") else ""
    return f"[{d['api']}]  {d['name']}{tag}"


def _sink_score(name: str) -> int:
    """Lower is safer to send audio into without hearing it.

    'NVIDIA Broadcast' is deliberately *not* treated as silent: it is a
    processing endpoint that forwards to a real output, so it usually is
    audible despite looking virtual.
    """
    n = name.lower()
    if "steam streaming" in n:
        return 0
    if any(k in n for k in ("cable", "voicemeeter", "vb-audio", "vdvad",
                            "vad ", "_vad", "virtual")):
        return 1
    return 2


def default_devices() -> tuple[int | None, int | None]:
    """Prefer a real interface on WASAPI over whatever Windows calls default."""
    ins = list_devices("input")
    outs = list_devices("output")
    pick_in = ins[0]["index"] if ins else None
    pick_out = outs[0]["index"] if outs else None
    # If the same hardware appears on both sides, keep them paired.
    for i in ins:
        base = i["name"].split("(")[-1]
        for o in outs:
            if base and base in o["name"] and i["rank"] <= 1 and o["rank"] <= 1:
                return i["index"], o["index"]
    return pick_in, pick_out
