"""Pixel art for the arcade home screen: instrument sprites and a 5x7 font.

Everything is drawn from small character grids with QPainter, so there are no
image files to ship and the art stays sharp at any size (each cell is an
integer number of pixels).
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

PALETTE = {
    "k": "#2c2f36", "s": "#c8ccd4", "n": "#8a5a2b", "o": "#ff8a3d",
    "c": "#2a1a10", "w": "#fff1e0", "b": "#1f6a99", "l": "#56c8ff",
    "g": "#8a8f99", "p": "#ff5fd2", "d": "#3a3d45", "r": "#ff5f6d",
    "e": "#3ddc97", "f": "#1f7a55", "y": "#ffc857",
}

SPRITES = {
    "guitar": [
        "....kk......",
        "....ks......",
        "....nn......",
        "....nn......",
        "....nn......",
        "....nn......",
        "..o.nn.o....",
        ".oo.nn.oo...",
        ".oooccooo...",
        "..oocwoo....",
        "..oocwoo....",
        ".ooocwooo...",
        "ooooccoooo..",
        "oooowwoooo..",
        "ooooccoooo..",
        ".oooooooo...",
        "..oooooo....",
    ],
    "piano": [
        "bbbbbbbbbbbb",
        "bllllllllllb",
        "bbbbbbbbbbbb",
        "wkwkwwkwkwkw",
        "wkwkwwkwkwkw",
        "wwwwwwwwwwww",
        "wwwwwwwwwwww",
        "bbbbbbbbbbbb",
        "b.........b.",
        "b.........b.",
    ],
    "vocals": [
        "...ssssss...",
        "..sgsgsgss..",
        "..ssgsgsgs..",
        "..sgsgsgss..",
        "...ssssss...",
        "....pppp....",
        ".....dd.....",
        ".....rr.....",
        ".....dd.....",
        ".....dd.....",
        "...dddddd...",
    ],
    "looper": [
        "....eeee....",
        "..ee....ee..",
        ".e........e.",
        ".e.......eee",
        "e.........e.",
        "e...........",
        "e..........e",
        "...........e",
        ".e........e.",
        "eee.......e.",
        ".e........e.",
        "..ee....ee..",
        "....eeee....",
    ],
}

# 5x7 capitals, digits and a play arrow. Only what the home screen writes.
FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    ">": ["10000", "11000", "11100", "11110", "11100", "11000", "10000"],
    " ": ["00000"] * 7,
}


def sprite_size(name: str) -> tuple[int, int]:
    rows = SPRITES[name]
    return len(rows[0]), len(rows)


def paint_sprite(p: QPainter, name: str, x: float, y: float, cell: int) -> None:
    for j, row in enumerate(SPRITES[name]):
        for i, ch in enumerate(row):
            if ch != ".":
                p.fillRect(QRectF(x + i * cell, y + j * cell, cell, cell),
                           QColor(PALETTE[ch]))


def text_width(text: str, cell: int) -> int:
    return max(0, len(text) * 6 - 1) * cell


def paint_text(p: QPainter, text: str, x: float, y: float, cell: int,
               color: QColor) -> None:
    for k, ch in enumerate(text.upper()):
        glyph = FONT.get(ch, FONT[" "])
        ox = x + k * 6 * cell
        for j, row in enumerate(glyph):
            for i, bit in enumerate(row):
                if bit == "1":
                    p.fillRect(QRectF(ox + i * cell, y + j * cell, cell, cell), color)


class PixelText(QWidget):
    """A line of pixel-font text, centred."""

    def __init__(self, text: str, color: str, cell: int = 4, parent=None):
        super().__init__(parent)
        self._text = text
        self.color = QColor(color)
        self.cell = cell
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(7 * cell + 4)

    def setText(self, text: str) -> None:
        if text != self._text:
            self._text = text
            self.update()

    def setColor(self, color: str) -> None:
        self.color = QColor(color)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(text_width(self._text, self.cell), 7 * self.cell + 4)

    def paintEvent(self, _e):
        p = QPainter(self)
        cell = self.cell
        while cell > 1 and text_width(self._text, cell) > self.width():
            cell -= 1
        w = text_width(self._text, cell)
        paint_text(p, self._text, (self.width() - w) / 2,
                   (self.height() - 7 * cell) / 2, cell, self.color)
