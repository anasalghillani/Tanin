"""The engine process: ``python -m amprack.engine_server <pipe address>``.

Holds the one real ``Engine`` and does what the window's ``RemoteEngine``
asks (see ``remote.py`` for why and for what crosses the pipe). Exits when
the window goes away, so the sound card is never left held.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler

from .remote import KEY_ENV, Ref, is_plain


def _logger(recordings_dir: str) -> logging.Logger:
    log = logging.getLogger("tanin.audio")
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        folder = os.path.join(os.path.dirname(os.path.abspath(recordings_dir)), "logs")
        os.makedirs(folder, exist_ok=True)
        h = RotatingFileHandler(os.path.join(folder, "audio.log"), maxBytes=512_000,
                                backupCount=1, encoding="utf-8", delay=True)
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)
    except Exception:  # noqa: BLE001 - no log is not a reason to have no sound
        log.addHandler(logging.NullHandler())
    return log


def raise_priority() -> None:
    if os.environ.get("TANIN_ENGINE_PRIORITY", "").lower() == "normal":
        return
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)   # HIGH_PRIORITY_CLASS
        else:
            os.nice(-5)
    except Exception:  # noqa: BLE001
        pass


class Server:
    def __init__(self, conn, recordings_dir: str, log):
        from .engine import Engine

        self.conn = conn
        self.log = log
        self.engine = Engine(recordings_dir)
        if os.environ.get("TANIN_FAKE_AUDIO"):
            from . import fake_driver
            fake_driver.install(self.engine)
        self.handles: dict[int, object] = {}
        self._next = 1
        self._was_running = False
        self._drops = 0
        self._drops_at = 0.0

    # -- paths ---------------------------------------------------------------

    def resolve(self, path):
        o = self.engine
        for kind, x in path:
            if kind == "a":
                o = getattr(o, x)
            elif kind == "i":
                o = o[x]
            elif kind == "n":
                o = list(o)[x]
            elif kind == "h":
                o = self.handles[x]
            elif kind == "m":
                o = importlib.import_module(x)
        return o

    def decode(self, v):
        if isinstance(v, Ref):
            return self.resolve(v.path)
        if isinstance(v, (list, tuple)):
            return type(v)(self.decode(x) for x in v)
        if isinstance(v, dict):
            return {k: self.decode(x) for k, x in v.items()}
        return v

    @staticmethod
    def answer(o):
        return ("val", o) if is_plain(o) else ("obj", None)

    # -- requests ------------------------------------------------------------

    def handle(self, msg):
        op = msg[0]
        if op == "get":
            path = msg[1]
            try:
                return self.answer(self.resolve(path))
            except (AttributeError, KeyError, IndexError):
                return ("noattr", None)
        if op == "set":
            path, value = msg[1], self.decode(msg[2])
            owner = self.resolve(path[:-1])
            kind, x = path[-1]
            if kind == "a":
                setattr(owner, x, value)
            else:
                owner[x] = value
            return ("val", None)
        if op == "call":
            fn = self.resolve(msg[1])
            out = fn(*self.decode(msg[2]), **self.decode(msg[3]))
            if is_plain(out):
                return ("val", out)
            h = self._next
            self._next += 1
            self.handles[h] = out
            if len(self.handles) > 4096:           # oldest out
                self.handles.pop(next(iter(self.handles)))
            return ("handle", h)
        if op == "len":
            return ("val", len(self.resolve(msg[1])))
        if op == "iter":
            return ("val", [self.answer(x) for x in list(self.resolve(msg[1]))])
        if op == "contains":
            return ("val", self.decode(msg[2]) in self.resolve(msg[1]))
        raise ValueError(f"unknown request {op!r}")

    def serve(self) -> None:
        while True:
            try:
                if not self.conn.poll(0.5):
                    try:
                        self.tick()
                    except Exception:  # noqa: BLE001 - the log must never end the sound
                        self.log.exception("tick failed")
                    continue
                msg = self.conn.recv()
            except (EOFError, OSError):
                self.log.info("window went away: stopping")
                break
            if msg[0] == "quit":
                try:
                    self.conn.send(("val", None))
                except Exception:  # noqa: BLE001
                    pass
                break
            try:
                reply = self.handle(msg)
            except Exception as exc:  # noqa: BLE001
                reply = ("exc", (type(exc).__name__, str(exc)))
            try:
                self.conn.send(reply)
            except (EOFError, OSError):
                break
            except Exception as exc:  # noqa: BLE001 - an answer that cannot be sent
                self.log.exception("could not send the answer to %r", msg[:2])
                try:
                    self.conn.send(("exc", (type(exc).__name__, str(exc))))
                except Exception:  # noqa: BLE001
                    break
        try:
            self.engine.recorder.stop()
            self.engine.stop()
        except Exception:  # noqa: BLE001
            pass

    def tick(self) -> None:
        """Twice a second, between requests: keep the log."""
        e = self.engine
        if e.running and not self._was_running:
            try:
                lat = e.stream.latency
                self.log.info("started: device %s, %d Hz, block %d (asked %d), latency %.1f + %.1f ms",
                              e.input_device, e.samplerate, e.active_blocksize, e.blocksize,
                              lat[0] * 1000, lat[1] * 1000)
            except Exception:  # noqa: BLE001
                self.log.info("started")
        elif self._was_running and not e.running:
            self.log.info("stopped (%s) dropouts in total %d", e.last_error or "asked to",
                          e.dropouts_total)
        self._was_running = bool(e.running)
        now = time.perf_counter()
        d = int(e.dropouts_total)
        if d != self._drops and now - self._drops_at > 5.0:
            self.log.info("dropouts %d (+%d)  late %d  xruns %d  load %.0f%%  peak %.0f%%",
                          d, d - self._drops, e.late_blocks, e.xruns, e.load * 100,
                          e.peak_load * 100)
            self._drops, self._drops_at = d, now
        if e.callback_errors and e.last_callback_exc:
            self.log.info("callback error x%d: %s", e.callback_errors, e.last_callback_exc)
            e.last_callback_exc = ""


def main(address: str) -> int:
    from multiprocessing.connection import Client

    key = bytes.fromhex(os.environ.pop(KEY_ENV, "") or "00")
    try:
        conn = Client(address, authkey=key)
    except Exception:  # noqa: BLE001
        return 2
    raise_priority()
    log = logging.getLogger("tanin.audio")
    try:
        kind, recordings_dir = conn.recv()
        assert kind == "hello"
        log = _logger(recordings_dir)
        server = Server(conn, recordings_dir, log)
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("fatal", f"{type(exc).__name__}: {exc}"))
        except Exception:  # noqa: BLE001
            pass
        return 3
    log.info("engine process up (pid %d)", os.getpid())
    conn.send(("ready", os.getpid()))
    try:
        server.serve()
    except Exception:  # noqa: BLE001
        log.exception("engine process failed")
        try:
            server.engine.stop()
        except Exception:  # noqa: BLE001
            pass
        return 4
    log.info("engine process down")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
