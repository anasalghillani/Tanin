"""Tanin's engine in a process of its own, and the window's handle on it.

Python runs one thread at a time. With the engine inside the window's
process, the audio callback has to queue for the interpreter behind whatever
the window is doing (drawing, resizing, a file dialog), and each time it
loses the race the driver plays a gap. So the app starts the engine in a
second process (``python -m amprack.engine_server``) where nothing else runs,
and the window holds a ``RemoteEngine``: an object that looks like the
``Engine`` but sends every read, write and call down a pipe.

    engine = make_engine(recordings_dir)     # RemoteEngine, or Engine if that fails
    engine.chain["amp"].gain = 0.7           # one message
    engine.start()                           # one message, answer comes back
    engine.api.list_devices("input")         # amprack.engine's functions, run over there

What crosses the pipe:

*   numbers, strings, lists, dicts, numpy arrays: by value. A list or dict
    you get back is a copy; changing it changes nothing in the engine
    (use ``proxy.attr[key] = value`` on the owner, which is sent).
*   everything else (the chain, a block, the looper, a method): a ``Proxy``
    that names the object by its path from the engine.
*   a function to run on the audio thread: ``engine.post_call(fn, *args)``
    where ``fn`` is a Proxy method or an importable function. A lambda
    cannot cross.

The window must not import ``amprack.engine`` or sounddevice when it uses
this: two processes poking one ASIO driver is asking for trouble.
"""

from __future__ import annotations

import atexit
import os
import secrets
import subprocess
import sys
import threading
import time

import numpy as np

KEY_ENV = "TANIN_ENGINE_KEY"
CALL_TIMEOUT = 180.0
# Parts of the engine that are always there and always objects, so the window
# can name them without asking first. Anything that can be None (a slot's
# effect) must NOT be here: the window has to see the None.
FIXED_PARTS = frozenset({"chain", "looper", "recorder", "mixer", "metronome", "broadcast",
                         "guitar", "vocals", "autotune"})
_PLAIN = (type(None), bool, int, float, str, bytes, np.generic, np.ndarray)


class EngineGone(RuntimeError):
    """The engine process is not there any more."""


class Ref:
    """A Proxy on its way down the pipe: the path of the object it names."""
    __slots__ = ("path",)

    def __init__(self, path):
        self.path = tuple(path)

    def __reduce__(self):
        return (Ref, (self.path,))


def is_plain(v, depth: int = 0) -> bool:
    """True when ``v`` can simply be copied to the other side."""
    if isinstance(v, _PLAIN):
        return True
    if depth > 6:
        return False
    if isinstance(v, (list, tuple, set, frozenset)):
        return all(is_plain(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return all(is_plain(k, depth + 1) and is_plain(x, depth + 1) for k, x in v.items())
    return False


def _encode(v):
    if isinstance(v, Proxy):
        return Ref(object.__getattribute__(v, "_path"))
    if isinstance(v, (list, tuple, set, frozenset)):
        return type(v)(_encode(x) for x in v)
    if isinstance(v, dict):
        return {k: _encode(x) for k, x in v.items()}
    return v


class Proxy:
    """Stands for one object in the engine process."""

    __slots__ = ("_link", "_path", "__weakref__")

    def __init__(self, link, path):
        object.__setattr__(self, "_link", link)
        object.__setattr__(self, "_path", tuple(path))

    def _sub(self, step):
        return Proxy(self._link, self._path + (step,))

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        link, path = self._link, self._path + (("a", name),)
        if name in FIXED_PARTS and all(k == "a" and x in FIXED_PARTS for k, x in self._path):
            return Proxy(link, path)       # engine.chain, engine.vocals.autotune: no need to ask
        kind, val = link.request("get", path)
        if kind == "val":
            return val
        if kind == "noattr":
            raise AttributeError(name)
        return Proxy(link, path)

    def __setattr__(self, name: str, value) -> None:
        self._link.request("set", self._path + (("a", name),), _encode(value))

    def __getitem__(self, key):
        path = self._path + (("i", key),)
        kind, val = self._link.request("get", path)
        if kind == "val":
            return val
        if kind == "noattr":
            raise KeyError(key)
        return Proxy(self._link, path)

    def __setitem__(self, key, value) -> None:
        self._link.request("set", self._path + (("i", key),), _encode(value))

    def __call__(self, *args, **kw):
        # a call may open the sound card (start): a driver can take its time
        kind, val = self._link.request("call", self._path, _encode(args), _encode(kw),
                                       timeout=CALL_TIMEOUT)
        return val if kind == "val" else Proxy(self._link, (("h", val),))

    def __len__(self) -> int:
        return int(self._link.request("len", self._path)[1])

    def __iter__(self):
        kinds = self._link.request("iter", self._path)[1]
        for i, (kind, val) in enumerate(kinds):
            yield val if kind == "val" else Proxy(self._link, self._path + (("n", i),))

    def __contains__(self, item) -> bool:
        return bool(self._link.request("contains", self._path, _encode(item))[1])

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other) -> bool:
        return isinstance(other, Proxy) and other._path == self._path and other._link is self._link

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return hash(self._path)

    def __repr__(self) -> str:
        return f"<engine proxy {self._path!r}>"


def server_command(address: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--audio-engine", address]
    return [sys.executable, "-m", "amprack.engine_server", address]


class Link:
    """The pipe to the engine process, and the process itself."""

    READY_TIMEOUT = 240.0        # a first run compiles the DSP: slow once

    def __init__(self, recordings_dir: str):
        from multiprocessing.connection import Listener

        self.lock = threading.RLock()
        self.conn = None
        self.proc = None
        self.error = ""
        family = "AF_PIPE" if sys.platform == "win32" else "AF_UNIX"
        key = secrets.token_bytes(24)
        listener = Listener(family=family, authkey=key)
        env = dict(os.environ)
        env[KEY_ENV] = key.hex()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join(x for x in (root, env.get("PYTHONPATH", "")) if x)
        proc = subprocess.Popen(server_command(listener.address), env=env, cwd=root,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        got: list = []

        def accept():
            try:
                got.append(listener.accept())
            except Exception as exc:  # noqa: BLE001
                got.append(exc)

        th = threading.Thread(target=accept, daemon=True)
        th.start()
        t_end = time.monotonic() + 30.0
        while th.is_alive() and time.monotonic() < t_end and proc.poll() is None:
            th.join(0.05)
        if not got or isinstance(got[0], Exception):
            self._kill(proc)
            if th.is_alive():      # unblock accept() so the thread and pipe go away
                try:
                    from multiprocessing.connection import Client
                    Client(listener.address, authkey=key).close()
                except Exception:  # noqa: BLE001
                    pass
            listener.close()
            raise EngineGone(f"engine process did not connect ({got[0] if got else 'timeout'})")
        listener.close()
        conn = got[0]
        try:
            conn.send(("hello", recordings_dir))
            t_end = time.monotonic() + self.READY_TIMEOUT
            while not conn.poll(0.1):
                if proc.poll() is not None or time.monotonic() > t_end:
                    raise EngineGone("engine process did not come up")
            kind, val = conn.recv()
            if kind != "ready":
                raise EngineGone(str(val))
        except Exception:
            self._kill(proc)
            conn.close()
            raise
        self.conn, self.proc = conn, proc
        self.pid = val

    @staticmethod
    def _kill(proc) -> None:
        try:
            proc.kill()
            proc.wait(2.0)
        except Exception:  # noqa: BLE001
            pass

    @property
    def alive(self) -> bool:
        return self.conn is not None and self.proc is not None and self.proc.poll() is None

    def request(self, *msg, timeout: float = 60.0):
        """Send one message, return the engine's (kind, value) answer.
        Raises EngineGone when the process has died, and re-raises (as the
        same exception type where it can) what the engine side raised."""
        with self.lock:
            conn, proc = self.conn, self.proc
            if conn is None or proc is None:
                raise EngineGone(self.error or "the audio engine process is not running")
            try:
                conn.send(msg)
                t_end = time.monotonic() + timeout
                while not conn.poll(0.05):
                    if proc.poll() is not None:
                        raise EngineGone("the audio engine process stopped")
                    if time.monotonic() > t_end:
                        raise EngineGone("the audio engine process stopped answering")
                kind, val = conn.recv()
            except (EOFError, OSError, EngineGone) as exc:
                self.error = str(exc) or type(exc).__name__
                self.close(kill=True)
                raise EngineGone(self.error) from None
        if kind == "exc":
            name, text = val
            cls = {"AttributeError": AttributeError, "KeyError": KeyError,
                   "IndexError": IndexError, "ValueError": ValueError,
                   "TypeError": TypeError, "OSError": OSError,
                   "FileNotFoundError": FileNotFoundError,
                   "PermissionError": PermissionError}.get(name, RuntimeError)
            raise cls(text)
        return kind, val

    def close(self, kill: bool = False) -> None:
        got = self.lock.acquire(timeout=3.0)
        try:
            conn, proc = self.conn, self.proc
            self.conn = self.proc = None
            if conn is not None:
                if got and not kill:
                    try:
                        conn.send(("quit",))
                        conn.poll(3.0)
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
            if proc is not None:
                try:
                    if kill or not got:
                        raise TimeoutError
                    proc.wait(4.0)
                except Exception:  # noqa: BLE001
                    self._kill(proc)
        finally:
            if got:
                self.lock.release()


class RemoteEngine(Proxy):
    """The Engine, in its own process. Extra attributes on this side:

    ``remote``      True
    ``api``         amprack.engine's module functions, run in the engine process
    ``alive``       False once the engine process has died
    ``close()``     end the engine process (also done when the app exits)
    """

    __slots__ = ()

    def __init__(self, recordings_dir: str):
        link = Link(recordings_dir)
        Proxy.__init__(self, link, ())
        atexit.register(link.close)

    remote = True

    @property
    def api(self) -> Proxy:
        return Proxy(self._link, (("m", "amprack.engine"),))

    @property
    def alive(self) -> bool:
        return self._link.alive

    @property
    def engine_pid(self) -> int:
        return int(self._link.pid)

    def close(self) -> None:
        self._link.close()


def make_engine(recordings_dir: str):
    """The engine the app should use: in its own process unless
    TANIN_AUDIO=inprocess is set or that process cannot be started."""
    if os.environ.get("TANIN_AUDIO", "").lower() != "inprocess":
        try:
            return RemoteEngine(recordings_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"Tanin: engine process unavailable ({type(exc).__name__}: {exc}); "
                  "running the engine inside the window", file=sys.stderr)
    from .engine import Engine
    return Engine(recordings_dir)
