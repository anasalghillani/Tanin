"""A stand-in sound card, for tests and timing checks on machines without
one (TANIN_FAKE_AUDIO=1 in the engine process, or ``install(engine)``).

A thread calls the engine's real callback once per buffer, on time, with a
steady test tone on every input. The engine's own late-buffer counter then
measures how often something kept the callback from running.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class _Stream:
    def __init__(self, engine, block: int, sr: int):
        self.engine = engine
        self.block, self.sr = block, sr
        self.latency = (block / sr, block / sr)
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="fake-audio-driver", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        n, sr, e = self.block, self.sr, self.engine
        period = n / sr
        ind = np.zeros((n, 2), dtype=np.float32)
        out = np.zeros((n, 2), dtype=np.float32)
        t = np.arange(n) / sr
        k = 0
        nxt = time.perf_counter() + period
        while not self._stop:
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            ind[:, 0] = ind[:, 1] = 0.2 * np.sin(2 * np.pi * 196.0 * (t + k * period))
            k += 1
            e._callback(ind, out, n, None, None)
            nxt += period
            now = time.perf_counter()
            if now > nxt + 4 * period:      # hopelessly behind: skip, like a driver would
                nxt = now + period

    def stop(self) -> None:
        self._stop = True
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(1.0)

    def close(self) -> None:
        pass


def install(engine) -> None:
    """Make ``engine.start()`` run on the stand-in instead of a sound card."""
    real_stop = engine.stop

    def start() -> str:
        real_stop()
        engine.input_device = engine.output_device = 0
        engine.using_asio = True              # count late buffers
        engine.active_blocksize = int(engine.blocksize)
        engine._prepare_buffers(2)
        engine.stream = _Stream(engine, engine.active_blocksize, int(engine.samplerate))
        engine.stream_latency_ms = 2000.0 * engine.active_blocksize / engine.samplerate
        engine.running = True
        engine.last_error = ""
        engine.stream.start()
        return ""

    engine.start = start
