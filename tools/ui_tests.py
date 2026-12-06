"""UI checks for the home screen and the settings menu (offscreen Qt).

Run twice: with the engine inside the window (Engine.start replaced, so no
audio starts) and with the engine in its own process, as the app runs it
(on the stand-in sound card, so no interface is needed).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_all(check) -> None:
    old = {k: os.environ.get(k) for k in ("TANIN_AUDIO", "TANIN_FAKE_AUDIO")}
    try:
        os.environ["TANIN_AUDIO"] = "inprocess"
        _run(check, "UI")
        os.environ.pop("TANIN_AUDIO")
        os.environ["TANIN_FAKE_AUDIO"] = "1"
        _run(lambda name, ok, detail="": check(name, ok, detail), "UI (engine in its own process)")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run(check0, label: str) -> None:
    def check(name, ok, detail=""):
        check0(label + name[2:] if name.startswith("UI") else name, ok, detail)

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtWidgets import QApplication, QComboBox
    except Exception as exc:  # noqa: BLE001
        check("UI: PySide6 available", False, str(exc))
        return
    import amprack.ui.main as m
    from amprack.engine import Engine
    from amprack.ui.settings_page import MenuRow, Row

    tmp = tempfile.mkdtemp()
    m.SETTINGS_PATH = os.path.join(tmp, "settings.json")
    m.PRESET_DIR = os.path.join(tmp, "presets")
    orig_start = Engine.start
    Engine.start = lambda self: "no audio in tests"
    app = QApplication.instance() or QApplication([])
    try:
        w = m.MainWindow()
        w.show()
        app.processEvents()
        if "own process" in label:
            check("UI: the window got the engine in its own process",
                  bool(getattr(w.engine, "remote", False)))
        check("UI: Tanin opens on the home screen",
              w.pages.currentWidget() is w.home_page)
        check("UI: home has guitar, piano, vocals and loop cabinets",
              list(w.home_page.cabs) == ["guitar", "piano", "vocals", "looper"])
        check("UI: piano cabinet is marked coming soon",
              not w.home_page.cabs["piano"].built
              and not w.home_page.faders["piano"].isEnabled())

        # Strip controls write to the engine.
        hp, e = w.home_page, w.engine
        hp.faders["guitar"].setValue(-120)
        hp.mutes["vocals"].setChecked(True)
        hp.leds["vocals"].setChecked(True)
        hp.inputs["vocals"].setCurrentIndex(0)
        check("UI: home fader, mute, on switch and input reach the engine",
              abs(e.mixer["guitar"].volume_db + 12.0) < 1e-9
              and e.mixer["vocals"].mute and e.vocals.enabled
              and e.vocals.input_channel == 0,
              f"vol={e.mixer['guitar'].volume_db} mute={e.mixer['vocals'].mute} "
              f"on={e.vocals.enabled} in={e.vocals.input_channel}")

        # Open, then back home with Esc.
        hp.open_requested.emit("vocals")
        app.processEvents()
        on_rig = w.pages.currentWidget() is w.rig_page
        vox_tab = w.dock.currentIndex() == w._vocals_tab
        w._on_escape()
        check("UI: opening Vocals shows the rig with the Vocals tab; Esc goes home",
              on_rig and vox_tab and w.pages.currentWidget() is w.home_page)
        app.sendEvent(hp, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_1, Qt.NoModifier))
        check("UI: key 1 opens Guitar", w.pages.currentWidget() is w.rig_page)
        w._show_home()

        # Settings menu.
        w._show_settings()
        sp = w.settings_page
        app.processEvents()
        names = [n for n, _ in sp.sections]
        check("UI: settings is a full-screen page with its categories",
              w.pages.currentWidget() is sp
              and names == ["Audio", "Inputs", "Monitoring", "Discord mic"], str(names))
        rows = sp._visible_rows(0)
        bs_row = next(r for r in rows if r.row.widget is w.bs_combo)
        before = w.bs_combo.currentIndex()
        bs_row.setFocus()
        app.sendEvent(sp, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
        after = w.bs_combo.currentIndex()
        check("UI: Right arrow changes the focused setting",
              after == (before + 1) % w.bs_combo.count(), f"{before}->{after}")
        last = sp._visible_rows(0)[-1]
        last.setFocus()
        app.sendEvent(sp, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Down, Qt.NoModifier))
        check("UI: Down past the last row moves to the next category",
              sp.current_section() == 1)

        # Cycling skips the gap between the lowest-delay devices and the rest.
        combo = QComboBox()
        combo.addItem("[ASIO]  Box", 1)
        combo.insertSeparator(1)
        combo.addItem("[MME]  Box", 2)
        mr = MenuRow(Row("x", combo))
        mr.change(1)
        check("UI: cycling a device list skips the separator",
              combo.currentIndex() == 2, f"index {combo.currentIndex()}")

        app.sendEvent(sp, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        check("UI: Esc in settings goes back to where you were",
              w.pages.currentWidget() is w.home_page)

        # Strips survive a restart.
        w._save_settings()
        with open(m.SETTINGS_PATH, encoding="utf-8") as fh:
            saved = json.load(fh)
        w.close()
        w2 = m.MainWindow()
        check("UI: home strip settings are saved and restored",
              abs(w2.engine.mixer["guitar"].volume_db + 12.0) < 1e-9
              and w2.engine.mixer["vocals"].mute
              and abs(w2.home_page.faders["guitar"].value() + 120) <= 1,
              str(saved.get("mixer")))
        w2.close()
    finally:
        Engine.start = orig_start


if __name__ == "__main__":
    fails = []

    def _check(name, ok, detail=""):
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"   {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    run_all(_check)
    raise SystemExit(1 if fails else 0)
