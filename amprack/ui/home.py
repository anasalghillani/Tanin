"""Home screen: one arcade cabinet per instrument, each a mixer strip too.

The look is the suite plan's arcade home (pixel art breaking out of the top
of each card, pixel titles, PRESS START); the controls are the channel-strip
idea: every cabinet has its own on switch, input jack, level meter, volume
fader, mute and solo. Several instruments can be on at once (guitar and
vocals together, with a loop playing), and opening one shows its full chain.

The engine is the source of truth: the cabinets write straight to it and read
it back every time the screen is shown, so nothing here can drift from the
rig screen or the settings.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .pixel import SPRITES, PixelText, paint_sprite, sprite_size
from .widgets import LevelMeter, LoopProgress, PowerLED

CABINETS = (
    # key, title, accent, sprite, hotkey, built
    ("guitar", "GUITAR", theme.accent("guitar"), "guitar", 1, True),
    ("piano", "PIANO", theme.accent("piano"), "piano", 2, False),
    ("vocals", "VOCALS", theme.accent("vocals"), "vocals", 3, True),
    ("looper", "LOOPS", theme.accent("looper"), "looper", 4, True),
)

TALLEST = max(len(rows) for rows in SPRITES.values())

LOOP_TEXT = {
    "empty": "Empty: press REC to start a loop",
    "recording": "Recording",
    "playing": "Playing",
    "overdubbing": "Overdubbing",
    "stopped": "Stopped",
}

QSS = f"""
QSlider::groove:vertical {{ background: {theme.WELL}; width: 6px; border-radius: 3px; }}
QSlider::handle:vertical {{
    background: #c8ccd4; height: 14px; margin: 0 -10px; border-radius: 4px;
}}
QSlider::sub-page:vertical {{ background: {theme.WELL}; border-radius: 3px; }}
QSlider::add-page:vertical {{ background: {theme.STROKE_HI}; border-radius: 3px; }}
QSlider:disabled {{ background: transparent; }}
QPushButton#Strip {{ padding: 5px 0px; min-width: 34px; font-weight: 700; }}
QPushButton#Strip:checked {{ background: {theme.rgba(theme.YELLOW, 0.2)}; color: {theme.YELLOW}; }}
QLabel#HomeDim {{ color: {theme.TEXT_DIM}; font-size: 12px; background: transparent; }}
"""


class Cabinet(QWidget):
    """One arcade card. Paints its own frame and sprite; children are the
    strip controls. A click on the card itself (not a control) opens it."""

    open_requested = Signal(str)
    hovered = Signal(str)

    def __init__(self, key, title, accent, sprite, hotkey, built, parent=None):
        super().__init__(parent)
        self.key, self.accent, self.sprite = key, QColor(accent), sprite
        self.hotkey, self.built = hotkey, built
        self.focused = False
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor if built else Qt.ArrowCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumWidth(220)

        self.v = QVBoxLayout(self)
        self.v.setSpacing(8)
        self.title = PixelText(title, accent, 4)
        self.v.addWidget(self.title)
        self.sub = QLabel("")
        self.sub.setObjectName("HomeDim")
        self.sub.setAlignment(Qt.AlignCenter)
        self.v.addWidget(self.sub)
        self.body = QVBoxLayout()
        self.body.setSpacing(8)
        self.v.addLayout(self.body, 1)
        self.start = PixelText(f"PRESS {hotkey}", theme.TEXT_FAINT, 2)
        self.v.addWidget(self.start)
        self._relayout()

    # -- geometry ----------------------------------------------------------

    def _cell(self) -> int:
        sw, _ = sprite_size(self.sprite)
        return max(4, min(16, int(self.width() * 0.5 / sw)))

    # Every cabinet lines up on the tallest sprite, so titles and frames sit
    # at the same height; shorter sprites stand on the same baseline.
    def _frame_top(self) -> int:
        return int(TALLEST * self._cell() * 0.55)

    def _relayout(self) -> None:
        top = TALLEST * self._cell() + 14
        self.v.setContentsMargins(18, top, 18, 16)

    def resizeEvent(self, e):
        self._relayout()
        super().resizeEvent(e)

    # -- state -------------------------------------------------------------

    def set_focused(self, on: bool) -> None:
        if on != self.focused:
            self.focused = on
            if self.built:
                self.start.setText("> PRESS START" if on else f"PRESS {self.hotkey}")
                self.start.setColor("#ffffff" if on else theme.TEXT_FAINT)
            self.update()

    def enterEvent(self, e):
        self.hovered.emit(self.key)
        super().enterEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.built:
            self.open_requested.emit(self.key)
        super().mouseReleaseEvent(e)

    # -- paint -------------------------------------------------------------

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        top = self._frame_top()
        r = QRectF(4, top, self.width() - 8, self.height() - top - 4)
        a = QColor(self.accent)
        if self.focused and self.built:
            for i, alpha in enumerate((50, 32, 18, 8)):
                g = QColor(a)
                g.setAlpha(alpha)
                p.setPen(QPen(g, 2))
                p.drawRoundedRect(r.adjusted(-i * 2 - 1, -i * 2 - 1, i * 2 + 1, i * 2 + 1),
                                  16 + i * 2, 16 + i * 2)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#101116"))
        p.drawRoundedRect(r, 14, 14)
        # Scanlines, clipped to the card.
        p.save()
        p.setClipRect(r.adjusted(3, 3, -3, -3))
        line = QColor(255, 255, 255, 6)
        y = int(r.top()) + 2
        while y < r.bottom():
            p.fillRect(QRectF(r.left(), y, r.width(), 2), line)
            y += 4
        p.restore()
        border = QColor(a)
        if not (self.focused and self.built):
            border.setAlpha(90 if self.built else 45)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(border, 3))
        p.drawRoundedRect(r, 14, 14)
        # The sprite breaks out of the top of the frame.
        p.setRenderHint(QPainter.Antialiasing, False)
        cell = self._cell()
        sw, sh = sprite_size(self.sprite)
        if not self.built:
            p.setOpacity(0.4)
        paint_sprite(p, self.sprite, (self.width() - sw * cell) / 2,
                     (TALLEST - sh) * cell, cell)
        p.setOpacity(1.0)
        if self.focused and self.built:
            for dx, dy, c in ((-0.04, 0.35, theme.YELLOW), (1.0, 0.15, theme.YELLOW),
                              (1.02, 0.7, a.name())):
                p.fillRect(QRectF(self.width() * dx, top * dy, 10, 10), QColor(c))


def _strip_button(text: str, tip: str) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("Strip")
    b.setCheckable(True)
    b.setToolTip(tip)
    return b


class HomePage(QWidget):
    open_requested = Signal(str)
    settings_requested = Signal()

    def __init__(self, engine, wordmark=None, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.setStyleSheet(QSS)
        self._syncing = False
        self.cabs: dict[str, Cabinet] = {}
        self.leds: dict[str, PowerLED] = {}
        self.inputs: dict[str, QComboBox] = {}
        self.meters: dict[str, LevelMeter] = {}
        self.faders: dict[str, QSlider] = {}
        self.db_labels: dict[str, QLabel] = {}
        self.mutes: dict[str, QPushButton] = {}
        self.solos: dict[str, QPushButton] = {}
        self.focus_key = "guitar"
        self.setFocusPolicy(Qt.StrongFocus)

        v = QVBoxLayout(self)
        v.setContentsMargins(22, 22, 22, 16)
        v.setSpacing(4)

        brand = QLabel()
        if wordmark is not None:
            brand.setPixmap(wordmark)
        else:
            brand.setText("TANIN")
            brand.setObjectName("Brand")
        brand.setAlignment(Qt.AlignCenter)
        v.addWidget(brand)
        hint = QLabel("Choose your instrument. Switch on as many as you like "
                      "and they all play together.")
        hint.setObjectName("HomeDim")
        hint.setAlignment(Qt.AlignCenter)
        v.addWidget(hint)
        v.addSpacing(18)

        row = QHBoxLayout()
        row.setSpacing(26)
        row.setContentsMargins(28, 0, 28, 0)
        for spec in CABINETS:
            cab = Cabinet(*spec)
            cab.open_requested.connect(self.open_requested)
            cab.hovered.connect(self.set_focus_key)
            self.cabs[spec[0]] = cab
            if spec[0] == "looper":
                self._build_looper(cab)
            else:
                self._build_strip(cab, spec[0], spec[5])
            row.addWidget(cab, 1)
        v.addLayout(row, 1)
        v.addSpacing(14)
        v.addWidget(self._build_status())
        self.set_focus_key("guitar")

    # -- cabinets ----------------------------------------------------------

    def _build_strip(self, cab: Cabinet, key: str, built: bool) -> None:
        top = QHBoxLayout()
        led = PowerLED(cab.accent.name(), 20)
        led.setToolTip("On / off. Off costs no CPU.")
        led.toggled.connect(lambda on, k=key: self._set_enabled(k, on))
        on_lab = QLabel("On")
        on_lab.setObjectName("HomeDim")
        combo = QComboBox()
        combo.setToolTip("Which jack on your interface it is plugged into")
        if key == "piano":
            combo.addItem("MIDI keyboard")
        else:
            for c in range(2):
                combo.addItem(f"Input {c + 1}", c)
        combo.currentIndexChanged.connect(lambda _i, k=key: self._set_input(k))
        top.addWidget(led)
        top.addWidget(on_lab)
        top.addWidget(combo, 1)
        cab.body.addLayout(top)

        mid = QHBoxLayout()
        mid.setSpacing(10)
        mid.addStretch(1)
        meter = LevelMeter(2, horizontal=False)
        meter.setFixedWidth(30)
        fader = QSlider(Qt.Vertical)
        fader.setRange(-600, 60)        # tenths of a dB
        fader.setValue(0)
        fader.setToolTip("Volume. Double-click the label to reset to 0 dB.")
        fader.valueChanged.connect(lambda val, k=key: self._set_volume(k, val))
        side = QVBoxLayout()
        side.setSpacing(6)
        mute = _strip_button("M", "Mute")
        solo = _strip_button("S", "Solo: hear only the soloed instruments")
        mute.toggled.connect(lambda on, k=key: self._set_strip(k, "mute", on))
        solo.toggled.connect(lambda on, k=key: self._set_strip(k, "solo", on))
        db = QLabel("0.0 dB")
        db.setObjectName("HomeDim")
        side.addWidget(mute)
        side.addWidget(solo)
        side.addStretch(1)
        side.addWidget(db)
        mid.addWidget(meter)
        mid.addWidget(fader)
        mid.addLayout(side)
        mid.addStretch(1)
        cab.body.addLayout(mid, 1)

        if not built:
            for w in (led, combo, fader, mute, solo):
                w.setEnabled(False)
            led.setChecked(False, emit=False)
            cab.sub.setText("Coming soon")
            cab.start.setText("COMING SOON")
        self.leds[key], self.inputs[key] = led, combo
        self.meters[key], self.faders[key] = meter, fader
        self.db_labels[key], self.mutes[key], self.solos[key] = db, mute, solo

    def _build_looper(self, cab: Cabinet) -> None:
        lp = self.engine.looper
        self.loop_state = QLabel("")
        self.loop_state.setObjectName("HomeDim")
        cab.body.addWidget(self.loop_state)
        self.loop_bar = LoopProgress()
        cab.body.addWidget(self.loop_bar)
        mid = QHBoxLayout()
        mid.setSpacing(10)
        fader = QSlider(Qt.Vertical)
        fader.setRange(0, 150)
        fader.setValue(int(round(lp.level * 100)))
        fader.setToolTip("Loop level")
        fader.valueChanged.connect(self._set_loop_level)
        self.loop_fader = fader
        side = QVBoxLayout()
        side.setSpacing(6)
        self.btn_loop = QPushButton("● REC")
        self.btn_loop.setObjectName("Primary")
        self.btn_loop.setToolTip("Record, then play, then overdub (Space)")
        self.btn_loop.clicked.connect(lp.toggle)
        stop = QPushButton("■ Stop")
        stop.clicked.connect(lp.stop)
        clear = QPushButton("✕ Clear")
        clear.clicked.connect(lp.clear)
        self.loop_db = QLabel("")
        self.loop_db.setObjectName("HomeDim")
        for w in (self.btn_loop, stop, clear):
            side.addWidget(w)
        side.addStretch(1)
        side.addWidget(self.loop_db)
        mid.addWidget(fader)
        mid.addLayout(side, 1)
        cab.body.addLayout(mid, 1)
        cab.sub.setText("Loop over everything you play")
        self._set_loop_level(fader.value())

    def _build_status(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Bar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(18, 8, 10, 8)
        h.setSpacing(22)
        self.status_audio = QPushButton("● audio stopped")
        self.status_audio.setObjectName("Ghost")
        self.status_audio.setToolTip("Audio status. Click for audio settings.")
        self.status_audio.clicked.connect(self.settings_requested)
        self.status_mic = QLabel("")
        self.status_mic.setObjectName("HomeDim")
        self.status_out = LevelMeter(2, horizontal=True)
        self.status_out.setFixedWidth(160)
        self.status_out.setToolTip("What you hear (all instruments)")
        out_lab = QLabel("Out")
        out_lab.setObjectName("HomeDim")
        gear = QPushButton("⚙  Settings")
        gear.setObjectName("Ghost")
        gear.clicked.connect(self.settings_requested)
        h.addWidget(self.status_audio)
        h.addWidget(self.status_mic)
        h.addStretch(1)
        h.addWidget(out_lab)
        h.addWidget(self.status_out)
        h.addWidget(gear)
        return bar

    # -- writes to the engine ----------------------------------------------

    def _inst(self, key: str):
        try:
            return self.engine.instrument(key)
        except KeyError:
            return None

    def _set_enabled(self, key: str, on: bool) -> None:
        inst = self._inst(key)
        if inst is None or self._syncing:
            return
        if on and not inst.enabled:
            self.engine.post(inst.reset)   # no stale tails when it comes back
        inst.enabled = bool(on)
        self._update_sub(key)

    def _set_input(self, key: str) -> None:
        inst = self._inst(key)
        d = self.inputs[key].currentData()
        if inst is not None and d is not None and not self._syncing:
            inst.input_channel = int(d)
            self._update_sub(key)

    def _set_volume(self, key: str, tenths: int) -> None:
        db = tenths / 10.0
        self.db_labels[key].setText("-inf dB" if db <= -60 else f"{db:+.1f} dB")
        if key in self.engine.mixer.strips and not self._syncing:
            self.engine.mixer[key].volume_db = db

    def _set_strip(self, key: str, attr: str, on: bool) -> None:
        if key in self.engine.mixer.strips and not self._syncing:
            setattr(self.engine.mixer[key], attr, bool(on))

    def _set_loop_level(self, val: int) -> None:
        self.loop_db.setText(f"{val}%")
        if not self._syncing:
            self.engine.looper.level = val / 100.0

    # -- engine -> widgets ---------------------------------------------------

    def set_preset_names(self, names: dict) -> None:
        self._preset_names = dict(names)
        for key in ("guitar", "vocals"):
            self._update_sub(key)

    def _update_sub(self, key: str) -> None:
        inst = self._inst(key)
        if inst is None:
            return
        name = getattr(self, "_preset_names", {}).get(key, "")
        jack = f"Input {int(inst.input_channel or 0) + 1}"
        state = jack if inst.enabled else "Off"
        self.cabs[key].sub.setText(f"{state} · {name}" if name else state)

    def set_input_count(self, n: int) -> None:
        for key, combo in self.inputs.items():
            if key == "piano" or combo.count() == max(2, n):
                continue
            self._syncing = True
            combo.clear()
            for c in range(max(2, n)):
                combo.addItem(f"Input {c + 1}", c)
            self._syncing = False
        self.sync_from_engine()

    def sync_from_engine(self) -> None:
        e = self.engine
        self._syncing = True
        try:
            for key in ("guitar", "vocals"):
                inst = self._inst(key)
                if inst is None:
                    continue
                self.leds[key].setChecked(bool(inst.enabled), emit=False)
                i = self.inputs[key].findData(int(inst.input_channel or 0))
                if i >= 0:
                    self.inputs[key].setCurrentIndex(i)
                st = e.mixer[key]
                self.faders[key].setValue(int(round(max(-60.0, st.volume_db) * 10)))
                self.db_labels[key].setText(
                    "-inf dB" if st.volume_db <= -60 else f"{st.volume_db:+.1f} dB")
                self.mutes[key].setChecked(st.mute)
                self.solos[key].setChecked(st.solo)
                self._update_sub(key)
            self.loop_fader.setValue(int(round(e.looper.level * 100)))
            self.loop_db.setText(f"{self.loop_fader.value()}%")
        finally:
            self._syncing = False

    def tick(self, out_peaks=None) -> None:
        """Called by the main window's timer while this page shows."""
        e = self.engine
        for key in ("guitar", "vocals"):
            pk = e.mixer[key].peak if e.running else 0.0
            self.meters[key].setLevels(pk, pk)
        if out_peaks is not None:
            self.status_out.setLevels(out_peaks[0], out_peaks[1])
        lp = e.looper
        self.loop_bar.update_state(lp.state, lp.position_fraction, lp.length_seconds)
        txt = LOOP_TEXT.get(lp.state, lp.state)
        if lp.length_seconds > 0 and lp.state != "recording":
            txt += f" · {lp.length_seconds:.1f} s"
        self.loop_state.setText(txt)
        self.btn_loop.setText({
            "empty": "● REC", "recording": "■ END REC",
            "playing": "● OVERDUB", "overdubbing": "▶ PLAY",
            "stopped": "▶ PLAY"}.get(lp.state, "● REC"))

    def set_status(self, text: str, color: str, mic_text: str) -> None:
        self.status_audio.setText(text)
        self.status_audio.setStyleSheet(f"color:{color};")
        self.status_mic.setText(mic_text)

    # -- keyboard ------------------------------------------------------------

    def set_focus_key(self, key: str) -> None:
        self.focus_key = key
        for k, cab in self.cabs.items():
            cab.set_focused(k == key)

    def keyPressEvent(self, e):
        keys = [k for k, c in self.cabs.items() if c.built]
        k = e.key()
        if k in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4):
            key = CABINETS[k - Qt.Key_1][0]
            if self.cabs[key].built:
                self.open_requested.emit(key)
            return
        if k in (Qt.Key_Left, Qt.Key_Right):
            i = keys.index(self.focus_key) if self.focus_key in keys else 0
            i = (i + (1 if k == Qt.Key_Right else -1)) % len(keys)
            self.set_focus_key(keys[i])
            return
        if k in (Qt.Key_Return, Qt.Key_Enter):
            self.open_requested.emit(self.focus_key)
            return
        super().keyPressEvent(e)
