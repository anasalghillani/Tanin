"""Full-screen settings, game-menu style (S4, same look as Play-Along).

Big category words on the left, one row per setting on the right with
◀ value ▶, live input levels beside them. Keyboard: Up/Down choose a row
(and run on into the next category), Left/Right change it, Enter opens a
list or presses the button, Esc goes back. The mouse works on everything.

The rows wrap the main window's existing widgets (device combos, check
boxes, buttons) rather than copying their logic, so every setting still
applies live through the same code it always did.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .widgets import Knob, LevelMeter

QSS = f"""
QFrame#MenuRow {{ background: {theme.PANEL}; border-radius: 10px; border: 2px solid transparent; }}
QFrame#MenuRow[focused="true"] {{ border: 2px solid {theme.AMBER}; }}
QFrame#MenuRow QLabel#RowLabel {{ font-size: 14px; background: transparent; }}
QFrame#MenuRow QLabel#RowValue {{ font-size: 14px; font-weight: 700; background: transparent; }}
QPushButton#Arrow {{
    background: transparent; color: {theme.AMBER}; font-size: 14px;
    padding: 2px 8px; min-width: 18px;
}}
QPushButton#Arrow:hover {{ background: {theme.PANEL_HI}; }}
QPushButton#MenuCat {{
    background: transparent; color: {theme.TEXT_FAINT}; font-size: 21px;
    font-weight: 600; text-align: left; padding: 6px 16px; border-radius: 8px;
}}
QPushButton#MenuCat:hover {{ color: {theme.TEXT_DIM}; }}
QPushButton#MenuCat:checked {{
    background: {theme.PANEL_HI}; color: {theme.TEXT}; font-size: 28px;
}}
QWidget#RowHolder {{ background: transparent; }}
QFrame#MenuRow QComboBox {{ background: transparent; font-weight: 700; font-size: 14px; }}
QFrame#MenuRow QComboBox:hover {{ background: {theme.PANEL_HI}; }}
QLabel#MenuHelp {{ color: {theme.TEXT_DIM}; font-size: 13px; background: transparent; }}
QLabel#MenuKeys {{ color: {theme.TEXT_FAINT}; font-size: 12px; letter-spacing: 1px; background: transparent; }}
QFrame#SidePanel {{ background: {theme.PANEL}; border-radius: 12px; }}
"""

VALUE_WIDTH = 380


class Row:
    """One setting. ``widget`` is the real control; ``label`` its name;
    ``help`` the line shown while it is focused; ``visible`` an optional
    callable that hides the row when it does not apply (e.g. the ASIO
    panel button when the interface is not ASIO)."""

    def __init__(self, label: str, widget: QWidget, help: str = "",
                 visible=None, step: float = 10.0):
        self.label, self.widget, self.help = label, widget, help
        self.visible, self.step = visible, step


class MenuRow(QFrame):
    focused_in = Signal(object)

    def __init__(self, row: Row, parent=None):
        super().__init__(parent)
        self.row = row
        self.setObjectName("MenuRow")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setProperty("focused", False)
        self.setMinimumHeight(52)
        h = QHBoxLayout(self)
        h.setContentsMargins(18, 6, 12, 6)
        h.setSpacing(8)
        lab = QLabel(row.label)
        lab.setObjectName("RowLabel")
        h.addWidget(lab, 1)
        w = row.widget
        self.cycles = isinstance(w, (QComboBox, QCheckBox, Knob))
        self.left = QPushButton("◀")
        self.right = QPushButton("▶")
        for b, d in ((self.left, -1), (self.right, 1)):
            b.setObjectName("Arrow")
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _c=False, d=d: self.change(d))
            b.setVisible(self.cycles)
        h.addWidget(self.left)
        holder = QWidget()
        holder.setFixedWidth(VALUE_WIDTH)
        holder.setObjectName("RowHolder")
        hv = QHBoxLayout(holder)
        hv.setContentsMargins(0, 0, 0, 0)
        if isinstance(w, QCheckBox):
            # Show On / Off like a game menu; the check box stays the model.
            self.value = QLabel()
            self.value.setObjectName("RowValue")
            self.value.setAlignment(Qt.AlignCenter)
            w.toggled.connect(self._sync_check)
            w.setParent(holder)
            w.hide()
            hv.addWidget(self.value)
            self._sync_check()
        else:
            hv.addWidget(w, 1, Qt.AlignCenter if isinstance(w, Knob) else Qt.Alignment())
        self._no_focus(w)
        h.addWidget(holder)
        h.addWidget(self.right)

    @staticmethod
    def _no_focus(w: QWidget) -> None:
        # Rows own the keyboard: a focused combo would eat Up/Down.
        w.setFocusPolicy(Qt.NoFocus)
        for child in w.findChildren(QWidget):
            child.setFocusPolicy(Qt.NoFocus)

    def _sync_check(self, *_a) -> None:
        w = self.row.widget
        self.value.setText("On" if w.isChecked() else "Off")
        self.value.setStyleSheet(
            f"color:{theme.AMBER if w.isChecked() else theme.TEXT_DIM};")

    def mousePressEvent(self, e):
        self.setFocus(Qt.MouseFocusReason)
        if isinstance(self.row.widget, QCheckBox) and \
                self.childAt(e.position().toPoint()) is self.value:
            self.activate()
        super().mousePressEvent(e)

    # -- actions -----------------------------------------------------------

    def change(self, d: int) -> None:
        w = self.row.widget
        if not w.isEnabled():
            return
        if isinstance(w, QComboBox):
            n = w.count()
            i = w.currentIndex()
            for _ in range(n):
                i = (i + d) % n
                if w.itemText(i):          # separators have no text
                    w.setCurrentIndex(i)
                    break
        elif isinstance(w, QCheckBox):
            w.setChecked(not w.isChecked())
        elif isinstance(w, Knob):
            w.setValue(w.value() + d * self.row.step)

    def activate(self) -> None:
        w = self.row.widget
        if not w.isEnabled():
            return
        if isinstance(w, QComboBox):
            w.showPopup()
        elif isinstance(w, QCheckBox):
            w.setChecked(not w.isChecked())
        elif isinstance(w, QPushButton):
            w.click()
        else:
            first = w.findChild(QPushButton)
            if first is not None:
                first.click()

    def focusInEvent(self, e):
        self._set_focused(True)
        self.focused_in.emit(self)
        super().focusInEvent(e)

    def focusOutEvent(self, e):
        self._set_focused(False)
        super().focusOutEvent(e)

    def _set_focused(self, on: bool) -> None:
        self.setProperty("focused", on)
        self.style().unpolish(self)
        self.style().polish(self)


class SidePanel(QFrame):
    """Live input levels and the round trip, beside every category."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SidePanel")
        self.setFixedWidth(280)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 16)
        v.setSpacing(10)
        t = QLabel("Input levels")
        t.setStyleSheet("font-weight:700; font-size:14px; background:transparent;")
        v.addWidget(t)
        self.meter = LevelMeter(2, horizontal=True)
        self.meter.setMinimumHeight(54)
        v.addWidget(self.meter)
        self.note = QLabel("Play or sing: the bar that moves is that "
                           "instrument's input.")
        self.note.setObjectName("MenuHelp")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        row = QHBoxLayout()
        rt = QLabel("Round trip")
        rt.setObjectName("MenuHelp")
        self.latency = QLabel("—")
        self.latency.setStyleSheet("font-weight:700; background:transparent;")
        row.addWidget(rt)
        row.addStretch(1)
        row.addWidget(self.latency)
        v.addLayout(row)

    def set_levels(self, peaks, labels, highlight: int = -1) -> None:
        if len(peaks) != self.meter.channels:
            self.meter.setChannelCount(len(peaks))
            self.meter.setMinimumHeight(18 * len(peaks) + 20)
        self.meter.labels = list(labels)
        self.meter.highlight = highlight
        self.meter.setLevels(*peaks)

    def set_latency(self, text: str, color: str) -> None:
        self.latency.setText(text)
        self.latency.setStyleSheet(f"font-weight:700; color:{color}; background:transparent;")


class SettingsPage(QWidget):
    back_requested = Signal()

    def __init__(self, wordmark_text: str = "Tanin", parent=None):
        super().__init__(parent)
        self.setStyleSheet(QSS)
        self.sections: list[tuple[str, list[MenuRow]]] = []
        self.cat_buttons: list[QPushButton] = []
        self.helps: list[QLabel] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(30, 22, 30, 14)
        outer.setSpacing(0)
        top = QHBoxLayout()
        brand = QLabel(f"<span style='color:{theme.AMBER};font-weight:700'>"
                       f"{wordmark_text}</span>"
                       f"<span style='color:{theme.TEXT_DIM}'>  ·  Settings</span>")
        brand.setStyleSheet("font-size:15px; background:transparent;")
        top.addWidget(brand)
        top.addStretch(1)
        outer.addLayout(top)
        outer.addSpacing(40)

        body = QHBoxLayout()
        body.setSpacing(34)
        self.cats = QVBoxLayout()
        self.cats.setSpacing(6)
        cat_box = QWidget()
        cat_box.setFixedWidth(240)
        cat_box.setLayout(self.cats)
        body.addWidget(cat_box, 0, Qt.AlignTop)
        mid = QVBoxLayout()
        mid.setSpacing(10)
        self.stack = QStackedWidget()
        mid.addWidget(self.stack)
        body.addLayout(mid, 1)
        self.side = SidePanel()
        body.addWidget(self.side, 0, Qt.AlignTop)
        outer.addLayout(body, 1)
        keys = QLabel("↑ ↓  choose        ◀ ▶  change        Enter  open list        Esc  back")
        keys.setObjectName("MenuKeys")
        keys.setAlignment(Qt.AlignCenter)
        outer.addWidget(keys)
        self._back_btn = None

    # -- building ------------------------------------------------------------

    def add_section(self, name: str, rows: list[Row],
                    extras: list[QWidget] = ()) -> None:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        head = QLabel(name.upper())
        head.setObjectName("Section")
        v.addWidget(head)
        mrows = []
        for r in rows:
            mr = MenuRow(r)
            mr.focused_in.connect(self._row_focused)
            v.addWidget(mr)
            mrows.append(mr)
        help_lab = QLabel("")
        help_lab.setObjectName("MenuHelp")
        help_lab.setWordWrap(True)
        v.addWidget(help_lab)
        self.helps.append(help_lab)
        for w in extras:
            w.setParent(page)
            v.addWidget(w)
            w.show()
        v.addStretch(1)
        index = len(self.sections)
        self.sections.append((name, mrows))
        self.stack.addWidget(page)
        b = QPushButton(name)
        b.setObjectName("MenuCat")
        b.setCheckable(True)
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(lambda _c=False, i=index: self.show_section(i))
        self.cats.addWidget(b)
        self.cat_buttons.append(b)

    def finish(self) -> None:
        """Call after the last section: adds Back."""
        b = QPushButton("Back")
        b.setObjectName("MenuCat")
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(self.back_requested)
        self.cats.addWidget(b)
        self.cats.addStretch(1)
        self._back_btn = b
        self.show_section(0)

    # -- navigation ------------------------------------------------------------

    def refresh_rows(self) -> None:
        for _name, rows in self.sections:
            for mr in rows:
                if mr.row.visible is not None:
                    mr.setVisible(bool(mr.row.visible()))

    def _visible_rows(self, i: int) -> list[MenuRow]:
        return [r for r in self.sections[i][1] if not r.isHidden()]

    def show_section(self, i: int, focus_last: bool = False) -> None:
        self.refresh_rows()
        self.stack.setCurrentIndex(i)
        for k, b in enumerate(self.cat_buttons):
            b.setChecked(k == i)
        rows = self._visible_rows(i)
        if rows:
            (rows[-1] if focus_last else rows[0]).setFocus(Qt.OtherFocusReason)
        else:
            self.helps[i].setText("")

    def current_section(self) -> int:
        return self.stack.currentIndex()

    def _row_focused(self, mr: MenuRow) -> None:
        self.helps[self.current_section()].setText(mr.row.help)

    def keyPressEvent(self, e):
        k = e.key()
        i = self.current_section()
        rows = self._visible_rows(i)
        cur = next((r for r in rows if r.hasFocus()), None)
        if k == Qt.Key_Escape:
            self.back_requested.emit()
            return
        if k in (Qt.Key_Up, Qt.Key_Down):
            d = 1 if k == Qt.Key_Down else -1
            j = rows.index(cur) + d if cur in rows else 0
            if 0 <= j < len(rows):
                rows[j].setFocus(Qt.OtherFocusReason)
            else:
                n = len(self.sections)
                self.show_section((i + d) % n, focus_last=d < 0)
            return
        if cur is not None:
            if k in (Qt.Key_Left, Qt.Key_Right):
                cur.change(1 if k == Qt.Key_Right else -1)
                return
            if k in (Qt.Key_Return, Qt.Key_Enter):
                cur.activate()
                return
        super().keyPressEvent(e)


def action_pair(*buttons: QPushButton) -> QWidget:
    """Several buttons in one row's value slot (Enter presses the first)."""
    w = QWidget()
    w.setObjectName("RowHolder")
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(8)
    for b in buttons:
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        h.addWidget(b)
    return w
