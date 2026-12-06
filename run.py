"""Tanin -- real-time music rig: guitar, vocals, talkbox, looper and recorder.

Usage:
    python run.py            launch the app
    python run.py --devices  list audio devices and exit
"""

import os
import sys

# Must precede any sounddevice import; see amprack/__init__.py.
os.environ.setdefault("SD_ENABLE_ASIO", "1")


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--audio-engine":
        # the engine process of a packaged app (see amprack/remote.py)
        from amprack.engine_server import main as engine_main
        return engine_main(sys.argv[2])
    if "--devices" in sys.argv:
        from amprack.engine import list_devices
        for kind in ("input", "output"):
            print(f"\n{kind.upper()}")
            for d in list_devices(kind):
                print(f"  {d['index']:3d}  [{d['api']:<18}] {d['channels']}ch "
                      f"{d['default_sr']:>6} Hz   {d['name']}")
        return 0
    from amprack.ui.main import run
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
