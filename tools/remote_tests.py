"""The engine in its own process (amprack/remote.py), on the stand-in sound
card: the window's proxy against the real engine process.

    python tools/remote_tests.py        (also run by tools/harness.py)
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run_all(check) -> None:
    print("\n[R] engine in its own process")
    import numpy as np

    from amprack.remote import EngineGone, Proxy, RemoteEngine, is_plain

    check("R1 plain values are told from objects",
          is_plain((1, "a", [2.0, None], {"k": np.zeros(2)})) and not is_plain(object())
          and not is_plain([lambda: 0]))

    old = {k: os.environ.get(k) for k in ("TANIN_FAKE_AUDIO", "TANIN_AUDIO")}
    os.environ["TANIN_FAKE_AUDIO"] = "1"
    os.environ.pop("TANIN_AUDIO", None)
    rec = tempfile.mkdtemp(prefix="tanin-remote-test-")
    e = None
    try:
        e = RemoteEngine(os.path.join(rec, "recordings"))
        check("R2 engine process starts and answers", e.alive and e.remote and e.samplerate == 48000)
        amp = e.chain["amp"]
        amp.gain = 0.61
        check("R3 a knob write lands in the engine and reads back",
              isinstance(amp, Proxy) and abs(e.chain["amp"].gain - 0.61) < 1e-9)
        check("R4 missing attributes behave like missing attributes",
              not hasattr(e, "no_such_thing") and hasattr(e, "looper"))
        check("R5 module functions run over there",
              tuple(e.api.BLOCK_SIZES)[:2] == (64, 96) and isinstance(e.api.hostapi_name(None), str))
        pre = e.chain["pre"]
        pre.set_type(0, "octup")
        had = pre.slots[0].fx is not None
        pre.set_type(0, "")
        check("R17 an emptied slot reads as empty (None), not as an object",
              had and pre.slots[0].fx is None and pre.slots[0].type == "")
        err = e.start()
        time.sleep(0.6)
        e.read_meters()
        time.sleep(0.15)
        pin, pout = e.read_meters()
        check("R6 audio runs and the meters cross the pipe",
              err == "" and e.running and abs(float(pin[0]) - 0.2) < 0.01 and float(pout[0]) > 0.0,
              f"err={err!r} in={pin[:2]} out={pout}")
        x = e.input_ring.snapshot(4096)
        check("R7 the tuner's view of the input arrives as an array",
              isinstance(x, np.ndarray) and x.shape == (4096,) and abs(float(np.abs(x).max()) - 0.2) < 0.01)
        # a preset through the audio-thread queue, without a lambda
        st = e.chain.snapshot()
        st["amp"]["gain"] = 0.33
        e.post_call(e.chain.apply, st)
        time.sleep(0.1)
        check("R8 post_call applies a preset between blocks", abs(e.chain["amp"].gain - 0.33) < 1e-9)
        strip = e.mixer["vocals"]
        sends = dict(strip.sends)
        sends["stream"] = 0.0
        strip.sends = sends
        check("R9 a dict is copied out, and set back whole", e.mixer["vocals"].sends["stream"] == 0.0)
        keys = [i.key for i in e.instruments]
        check("R10 lists of objects can be walked", keys == ["guitar", "vocals"], str(keys))
        try:
            e.chain["nope"]
            ok = False
        except KeyError:
            ok = True
        check("R11 errors come back as the same kind of error", ok)
        blocks0, late0 = e.blocks_processed, e.late_blocks
        t = time.perf_counter()
        n = 0
        while time.perf_counter() - t < 2.0:       # a window asking as fast as it can
            e.load
            n += 1
        blocks, late = e.blocks_processed - blocks0, e.late_blocks - late0
        check("R12 a chatty window does not cost audio buffers",
              blocks > 300 and late <= max(3, blocks // 50), f"{late} late of {blocks}, {n} requests in 2 s")
        check("R13 no callback errors", e.callback_errors == 0, e.last_callback_exc)
        e.stop()
        check("R14 stop", not e.running)
        # the engine process dies: the window gets one clear exception
        e._link.proc.kill()
        time.sleep(0.3)
        try:
            e.running
            ok = False
        except EngineGone:
            ok = True
        check("R15 a dead engine raises EngineGone, not garbage", ok and not e.alive)
    finally:
        if e is not None:
            e.close()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # the window's process must never load the sound card library
    code = ("import sys, os\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
            "from PySide6.QtWidgets import QApplication\n"
            "app = QApplication([])\n"
            "from amprack.ui import main as M\n"
            f"M.SETTINGS_PATH = os.path.join({rec!r}, 'settings.json')\n"
            f"M.RECORD_DIR = os.path.join({rec!r}, 'recordings')\n"
            f"M.PRESET_DIR = os.path.join({rec!r}, 'presets')\n"
            "win = M.MainWindow()\n"
            "win.show()\n"
            "import time\n"
            "end = time.time() + 20\n"
            "while time.time() < end and not win.engine.running:\n"
            "    app.processEvents(); time.sleep(0.02)\n"
            "for _ in range(40):\n"
            "    app.processEvents(); win._on_tick()\n"
            "bad = [m for m in ('sounddevice', 'amprack.engine') if m in sys.modules]\n"
            "print('remote', win.engine.remote, 'running', win.engine.running, 'loaded', bad)\n"
            "ok = win.engine.remote and win.engine.running and not bad\n"
            "win.close()\n"
            "sys.exit(0 if ok else 1)\n")
    env = dict(os.environ, TANIN_FAKE_AUDIO="1")
    env.pop("TANIN_AUDIO", None)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                       timeout=240)
    check("R16 the real window runs on the engine process and never loads sounddevice",
          r.returncode == 0, (r.stdout + r.stderr)[-400:])


if __name__ == "__main__":
    fails = []

    def check(name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"   [{detail}]" if detail and not ok else ""))
        if not ok:
            fails.append(name)

    run_all(check)
    raise SystemExit(1 if fails else 0)
