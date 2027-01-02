"""Shapes for the diagrams of volume 1: keys, icons, the machine and connectors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from theme import (
    BLACK,
    COLORS,
    EDGE,
    FAINT,
    INK,
    KEY,
    KEY_EDGE,
    LINK,
    ORANGE,
    PANEL,
    WHITE,
    on,
)


def _circle(cx, cy, r) -> str:
    return f"M{cx - r} {cy}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 {-2 * r} 0"


def _gear() -> str:
    points = []
    for i in range(8):
        for r, turn in ((6.6, -15), (9.6, -9), (9.6, 9), (6.6, 15)):
            a = math.radians(45 * i + turn)
            points.append(f"{12 + r * math.sin(a):.1f} {12 - r * math.cos(a):.1f}")
    return "M" + "L".join(points) + "Z" + _circle(12, 12, 2.8)


# Paths in a box of 24 x 24. Lines only, so an icon takes the color of its text.
ICONS = {
    "user": _circle(12, 8, 4) + "M4 21c0-4.500 3.500-7 8-7s8 2.500 8 7",
    "robot": (
        "M5 9h14v11H5zM12 5.500V9M9.500 13v2.500M14.500 13v2.500M2 13v3.500M22 13v3.500"
    )
    + _circle(12, 4, 1.3),
    "doc": "M6 2.500h8l5 5v14H6zM14 2.500v5h5M9 12h7M9 16h7",
    "docs": "M8 6.500h7l4.500 4.500v10.500H8zM15 6.500V11h4.500M4.500 17.500v-15h9.500",
    "pencil": "M4 20l1-5L16 4l4 4L9 19zM13.500 6.500l4 4",
    "gear": _gear(),
    "wrench": (
        "M20.500 6.800l-3.600 3.600-3-.300-.300-3 3.600-3.600a6 6 0 0 0-7.600 7.600L3 "
        "17.700 6.300 21l6.600-6.600a6 6 0 0 0 7.600-7.600z"
    ),
    "puzzle": (
        "M4 8h4.200a2.600 2.600 0 1 1 4.600 0H17v4.200a2.600 2.600 0 1 1 0 4.600V21H4z"
    ),
    "target": _circle(12, 12, 9) + _circle(12, 12, 5) + _circle(12, 12, 1),
    "check": "M4 13l5 5L20 6",
    "ok": _circle(12, 12, 9) + "M8 12.500l3 3 5.500-6.500",
    "cross": "M6 6l12 12M18 6L6 18",
    "bad": _circle(12, 12, 9) + "M9 9l6 6M15 9l-6 6",
    "question": _circle(12, 12, 9)
    + "M9.300 9.600a2.700 2.700 0 1 1 4 2.300c-.900.500-1.300 1-1.300 2M12 17.300v.100",
    "warn": "M12 3.500L21.500 20h-19zM12 10v4.500M12 17.300v.100",
    "search": _circle(10.500, 10.500, 6.500) + "M15.500 15.500L21 21",
    "database": (
        "M4 6c0-1.700 3.600-3 8-3s8 1.300 8 3-3.600 3-8 3-8-1.300-8-3zM4 6v12c0 1.700 "
        "3.600 3 8 3s8-1.300 8-3V6M4 12c0 1.700 3.600 3 8 3s8-1.300 8-3"
    ),
    "trash": "M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14M10 11v6M14 11v6",
    "lock": "M5 11h14v10H5zM8 11V8a4 4 0 0 1 8 0v3",
    "key": _circle(7.500, 15.500, 4) + "M10.500 12.500L20 3M15.500 7.500l3 3",
    "shield": (
        "M12 2.500l8 3v6c0 5-3.500 8.500-8 10-4.500-1.500-8-5-8-10v-6zM8.500 12l2.500 "
        "2.500 4.500-5"
    ),
    "eye": (
        "M2 12c2.500-4.500 6-7 10-7s7.500 2.500 10 7c-2.500 4.500-6 7-10 "
        "7s-7.500-2.500-10-7z"
    )
    + _circle(12, 12, 3),
    "ear": (
        "M7 9a5 5 0 0 1 10 0c0 4-4 4.500-4 8.500a3 3 0 0 1-6 0M10 9.500a2 2 0 0 1 4 "
        "0c0 1.500-1.500 2-2 3"
    ),
    "clock": _circle(12, 12, 9) + "M12 7v5l3.500 2",
    "scales": (
        "M12 4v16M7.500 20h9M5 7h14M5 7l-3 7a3 3 0 0 0 6 0zM19 7l-3 7a3 3 0 0 0 6 0z"
    ),
    "book": (
        "M12 6c-2-1.500-5-2-9-2v14c4 0 7 .500 9 2 2-1.500 5-2 9-2V4c-4 0-7 .500-9 "
        "2zM12 6v14"
    ),
    "image": "M3 4h18v16H3zM3 16l5-5 4 4 3-3 6 6" + _circle(15.500, 8.500, 1.200),
    "speaker": (
        "M4 9v6h4l5 4V5L8 9zM16.500 9a4.500 4.500 0 0 1 0 6M19 6.500a8 8 0 0 1 0 11"
    ),
    "mic": (
        "M9 5.500a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0zM5 11.500a7 7 0 0 0 14 0M12 18.500V22"
    ),
    "video": "M3 5h18v14H3zM10 9l5 3-5 3z",
    "mail": "M3 5h18v14H3zM3 6l9 7 9-7",
    "globe": _circle(12, 12, 9)
    + "M3 12h18M12 3c3 2.500 4 5.500 4 9s-1 6.500-4 9c-3-2.500-4-5.500-4-9s1-6.500 4-9",
    "server": "M4 3.500h16v7H4zM4 13.500h16v7H4zM8 7v.100M8 17v.100M12 7h4M12 17h4",
    "cloud": "M7 18.500a4.500 4.500 0 0 1-.500-9A6 6 0 0 1 18 10.500a4 4 0 0 1 0 8z",
    "rocket": (
        "M12 2c4 3 5 7.500 4 13H8c-1-5.500 0-10 4-13zM8 11l-4 4v4l4-3M16 11l4 "
        "4v4l-4-3M10 18l2 4 2-4"
    )
    + _circle(12, 8.500, 1.500),
    "chart": "M4 4v16h16M8.500 16v-4M12.500 16V8M16.500 16v-6",
    "trend": "M3 17l6-6 4 4 8-9M15 6h6v6",
    "mouse": "M7 8.500a5 5 0 0 1 10 0v7a5 5 0 0 1-10 0zM12 7v3.500",
    "keyboard": "M2 6h20v12H2zM6 10v.100M10 10v.100M14 10v.100M18 10v.100M8 14h8",
    "screen": "M3 4h18v13H3zM8.500 21h7M12 17v4",
    "chat": "M4 4.500h16V16h-9l-5 4.500V16H4z",
    "chats": "M3 3.500h12v8H9l-4 3.500v-3.500H3zM18 9h3v8h-2v3.500L15 17h-5v-2.500",
    "coins": (
        "M3 7c0-1.700 2.700-3 6-3s6 1.300 6 3-2.700 3-6 3-6-1.300-6-3zM3 7v5c0 1.700 "
        "2.700 3 6 3M9 15c0-1.700 2.700-3 6-3s6 1.300 6 3-2.700 3-6 3-6-1.300-6-3zM9 "
        "15v3c0 1.700 2.700 3 6 3s6-1.300 6-3v-3"
    ),
    "funnel": "M3 4h18l-7 9v6l-4 2.500V13z",
    "flask": (
        "M9 3h6M10 3v6L4.500 19a1.500 1.500 0 0 0 1.300 2.300h12.400a1.500 1.500 0 0 0 "
        "1.300-2.300L14 9V3M7.500 15h9"
    ),
    "leaf": "M5 19C4 10 10 4 20 4c0 10-6 16-15 15zM5 19l8-8",
    "pin": "M12 22s7-6.500 7-12a7 7 0 0 0-14 0c0 5.500 7 12 7 12z"
    + _circle(12, 10, 2.500),
    "star": (
        "M12 3l2.700 5.600 6.100.900-4.400 4.300 1 6.100L12 17l-5.400 2.900 "
        "1-6.100-4.400-4.300 6.100-.900z"
    ),
    "network": _circle(5, 6, 2)
    + _circle(5, 18, 2)
    + _circle(12, 12, 2)
    + _circle(19, 6, 2)
    + _circle(19, 18, 2)
    + (
        "M6.600 7.300l3.800 3.300M6.600 16.700l3.800-3.300M17.400 7.300l-3.800 "
        "3.300M17.400 16.700l-3.800-3.300"
    ),
    "chip": "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
    "gauge": "M4.500 18a9 9 0 1 1 15 0M12 15l4-5.500",
    "ram": "M2 7h20v8H2zM6 10v2M10 10v2M14 10v2M18 10v2M5 15v3M9 15v3M15 15v3M19 15v3",
    "gpu": "M3 6h18v11H3zM3 3.500V21M7 17v2.500M12 17v2.500"
    + _circle(9.500, 11.500, 2.500)
    + _circle(16, 11.500, 2.500),
    "link": (
        "M10 14a4.500 4.500 0 0 0 6.500 0l3-3A4.600 4.600 0 0 0 13 4.500l-1 1M14 "
        "10a4.500 4.500 0 0 0-6.500 0l-3 3A4.600 4.600 0 0 0 11 19.500l1-1"
    ),
    "upload": "M12 16V4M7 9l5-5 5 5M4 20h16",
    "download": "M12 4v12M7 11l5 5 5-5M4 20h16",
    "terminal": "M3 4h18v16H3zM7 9l3 3-3 3M12 15h5",
    "code": "M8 6l-6 6 6 6M16 6l6 6-6 6",
    "table": "M3 4h18v16H3zM3 9.500h18M3 14.700h18M9 4v16",
    "list": (
        "M4 6l1.500 1.500L8 5M11 6.500h9M4 12l1.500 1.500L8 11M11 12.500h9M4 18l1.500 "
        "1.500L8 17M11 18.500h9"
    ),
    "layout": "M3 4h18v5H3zM3 12h9v8H3zM15 12h6v8h-6z",
    "folder": "M3 5h6.500l2 3H21v12H3z",
    "flag": "M6 21.500V3.500h13l-3.500 4.500 3.500 4.500H6",
    "loop": (
        "M20 5v5.500h-5.500M4 19v-5.500h5.500M5.500 9.500A7.200 7.200 0 0 1 18 7l2 "
        "3.500M18.500 14.500A7.200 7.200 0 0 1 6 17l-2-3.500"
    ),
    "layers": (
        "M12 3l9 4.700-9 4.700-9-4.700zM3 12l9 4.700 9-4.700M3 16.300L12 21l9-4.700"
    ),
    "ruler": "M3 15L15 3l6 6L9 21zM7 11l2 2M10 8l3 3M13 5l2 2",
    "send": "M21 3L3 10.500l7 3.500 3.500 7zM10 14l5-5",
    "maze": "M3 3h18v18H3zM3 8h9v5M8 21v-9M12 17h5v-9h-1M16 3v1.500M21 12.500h-4",
    "card": "M3 5.500h18v13H3zM3 10h18M7 14.500h4",
    "sliders": "M3 7h9M17 7h4M3 17h4M12 17h9"
    + _circle(14.500, 7, 2.500)
    + _circle(9.500, 17, 2.500),
    "scroll": (
        "M7 3h12v15a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3v-1h10v1a3 3 0 0 0 3 3M7 3v14M10.500 "
        "8h5M10.500 12h5"
    ),
    "hand": (
        "M8 12V5.500a1.500 1.500 0 0 1 3 0V11V4a1.500 1.500 0 0 1 3 0v7V5.500a1.500 "
        "1.500 0 0 1 3 0V14c0 4.500-2.500 7.500-6 7.500-3 "
        "0-4.500-1.500-6-4l-2.500-4a1.500 1.500 0 0 1 2.500-1.500z"
    ),
    "scissors": _circle(6, 6, 2.500)
    + _circle(6, 18, 2.500)
    + "M8 7.500L20 18M8 16.500L20 6",
    "bulb": (
        "M9 18h6M10 21.500h4M12 2.500a6.500 6.500 0 0 0-3.600 11.900c.700.500 1.100 "
        "1.200 1.300 2.100h4.600c.200-.900.600-1.600 1.300-2.100A6.500 6.500 0 0 0 12 "
        "2.500z"
    ),
}


@dataclass(frozen=True)
class Box:
    """Where a shape is. A connector starts and ends at the middle of a side."""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def side(self, name: str, gap: float = 7) -> tuple[float, float]:
        """name is l, r, t or b, or for example t.3 for 30 percent along the top."""
        part = float(f"0{name[1:]}") if len(name) > 1 else 0.5
        along_x, along_y = self.x + self.w * part, self.y + self.h * part
        return {
            "l": (self.x - gap, along_y),
            "r": (self.x + self.w + gap, along_y),
            "t": (along_x, self.y - gap),
            "b": (along_x, self.y + self.h + gap),
        }[name[0]]


def darker(color: str) -> str:
    """The edge below a key of this color."""
    parts = (round(int(color[i : i + 2], 16) * 0.8) for i in (1, 3, 5))
    return "#" + "".join(f"{p:02x}" for p in parts)


class Shapes:
    """Mixed into Fig. It needs raw(), rect() and text()."""

    def icon(self, name: str, cx, cy, size=34, color=INK, width=2.1):
        stroke = COLORS[color][2] if color in COLORS else color
        k = size / 24
        self.raw(
            f'<path class="icon" d="{ICONS[name]}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" '
            f'transform="translate({cx - size / 2:.1f} {cy - size / 2:.1f}) '
            f'scale({k:.3f})"/>'
        )

    def key(self, x, y, w, h, fill=KEY, edge=KEY_EDGE, r=13) -> Box:
        """A key of the machine: a darker edge, and the face above it. Returns the face,
        because the text stands in its middle."""
        deep = min(7.0, max(3.5, h * 0.075))
        place = f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" rx="{r}"'
        self.raw(
            f'<rect {place} height="{h:.1f}" fill="{edge}"/>'
            f'<rect {place} height="{h - deep:.1f}" fill="{fill}" stroke="{BLACK}" '
            'stroke-opacity="0.1" stroke-width="1.2"/>'
        )
        return Box(x, y, w, h - deep)

    def node(
        self,
        x,
        y,
        w,
        h,
        title="",
        sub="",
        icon=None,
        color="main",
        kind="soft",
        size=26,
        stack=False,
        r=13,
        dash=None,
        icon_size=None,
    ) -> Box:
        """A key with a title and an icon. x and y are its left top corner.

        kind: soft (white; green, red and gray have a tint), solid (strong color), black
        (where a picture starts), line (only an outline, like every key with a dash).
        stack puts the icon above the title, not beside it.
        """
        line, tint, ink = COLORS[color]
        text = mark_ink = ink
        if dash or kind == "line":
            self.rect(x, y, w, h, line, "none", r, 2.2, dash or "8 7")
            box = Box(x, y, w, h)
        elif kind == "soft":
            calm = color in ("main", "amber", "violet")  # there only the icon has color
            fill, edge = (KEY, KEY_EDGE) if calm else (tint, EDGE[color])
            text = INK if calm else ink
            box = self.key(x, y, w, h, fill, edge, r)
        else:
            fill = COLORS["main"][0] if kind == "black" else line
            text = mark_ink = WHITE if kind == "black" else on(color)
            edge = BLACK if fill == COLORS["main"][0] else darker(fill)
            box = self.key(x, y, w, h, fill, edge, r)
        lines = title.split("\n") if title else []
        step, small = size * 1.42, max(self.min_size, size - 3)
        subs = sub.split("\n") if sub else []
        mark = (icon_size or size * 1.45) if icon else 0
        block = len(lines) * step + len(subs) * small * 1.42
        if stack or not lines:
            block += mark + (8 if lines else 0)
            top = box.cy - block / 2
            if icon:
                self.icon(icon, box.cx, top + mark / 2, mark, mark_ink)
                top += mark + 8
        else:
            top = box.cy - block / 2
            if icon:  # Persian text: the icon stands at the right of the title
                self._pair(box.cx, mark)
                self.icon(icon, box.cx, box.cy, mark, mark_ink)
        for i, line_text in enumerate(lines):
            self.text(box.cx, top + step * (i + 0.5), line_text, size, text, 750)
        top += len(lines) * step
        for i, line_text in enumerate(subs):
            self.text(
                box.cx, top + small * 1.42 * (i + 0.5), line_text, small, text, 500
            )
        if icon and not stack and lines:
            self.raw("</g>")
        return Box(x, y, w, h)

    def _pair(self, cx, icon_size):
        """Open a group of one icon and its text. render.py measures the text and
        centers both."""
        self.raw(
            f'<g class="pair" data-cx="{cx:.1f}" data-icon="{icon_size:.1f}" '
            'data-gap="13">'
        )

    def label(self, cx, cy, title, icon, color=INK, size=26, weight=700):
        """A text with an icon at its right, without a box."""
        self._pair(cx, size * 1.4)
        self.icon(icon, cx, cy, size * 1.4, color)
        self.text(cx, cy, title, size, color, weight)
        self.raw("</g>")

    def machine(self, cx, cy, r, title="", size=28) -> Box:
        """The machine of the covers stands for the model in every figure: a white body,
        a black screen, two knobs and an orange key. screen_y tells where its screen
        is."""
        x, y, w = cx - r, cy - r, 2 * r
        self.key(x, y, w, w, WHITE, "#cfcac0", r * 0.3)
        pad = r * 0.2
        self.raw(
            f'<rect class="art" x="{x + pad:.1f}" y="{y + pad:.1f}" '
            f'width="{w - 2 * pad:.1f}" height="{r * 1.16:.1f}" rx="{r * 0.15:.1f}" '
            f'fill="{BLACK}"/>'
        )
        low, tall = cy + r * 0.62, r * 0.3
        self.raw(
            f'<rect class="art" x="{x + pad:.1f}" y="{low - tall / 2:.1f}" '
            f'width="{r * 0.68:.1f}" height="{tall:.1f}" rx="{tall * 0.28:.1f}" '
            f'fill="{darker(ORANGE)}"/>'
            f'<rect class="art" x="{x + pad:.1f}" y="{low - tall / 2:.1f}" '
            f'width="{r * 0.68:.1f}" height="{tall * 0.84:.1f}" '
            f'rx="{tall * 0.28:.1f}" fill="{ORANGE}"/>'
        )
        for at, turn in ((0.26, -0.5), (0.64, 0.6)):
            kx, k = cx + r * at, tall * 0.52
            dx, dy = k * 0.62 * math.sin(turn), -k * 0.62 * math.cos(turn)
            self.raw(
                f'<circle class="art" cx="{kx:.1f}" cy="{low:.1f}" r="{k:.1f}" '
                f'fill="{COLORS["main"][0]}"/><path class="art" d="M{kx:.1f} {low:.1f}'
                f'l{dx:.1f} {dy:.1f}" stroke="{WHITE}" stroke-width="{r * 0.035:.1f}" '
                'stroke-linecap="round"/>'
            )
        lines = title.split("\n") if title else []
        top = self.screen_y(cy, r) - (len(lines) - 1) * size * 0.68
        for i, line in enumerate(lines):
            self.text(cx, top + i * size * 1.36, line, size, WHITE, 800)
        return Box(x, y, w, w)

    @staticmethod
    def screen_y(cy, r) -> float:
        return cy - r * 0.22

    def panel(self, x, y, w, h, title="", color="gray", size=26, r=18) -> Box:
        """A quiet area that holds other shapes. The title stands inside, at the top."""
        line, _, ink = COLORS[color]
        self.raw(
            f'<rect class="panel" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="{r}" fill="{PANEL}" stroke="{line}" '
            f'stroke-opacity="0.28" stroke-width="1.8"/>'
        )
        if title:
            self.text(x + w / 2, y + 34, title, size, ink, 750)
        return Box(x, y, w, h)

    def diamond(self, cx, cy, w, h, title, color="amber", size=25, kind="soft") -> Box:
        """A decision. kind is soft (a tint) or solid, for the most important one."""
        line, tint, _ = COLORS[color]
        edge, deep, text = EDGE[color], 6, INK
        if kind == "solid":
            tint, edge, text = line, darker(line), on(color)

        def points(down):
            return (
                f"{cx},{cy - h / 2 + down} {cx + w / 2},{cy + down} "
                f"{cx},{cy + h / 2 + down} {cx - w / 2},{cy + down}"
            )

        self.raw(
            f'<polygon class="art" points="{points(0)}" fill="{edge}" stroke="{edge}" '
            'stroke-width="9" stroke-linejoin="round"/>'
            f'<polygon class="art" points="{points(-deep)}" fill="none" '
            f'stroke="{BLACK}" stroke-opacity="0.12" stroke-width="9.4" '
            'stroke-linejoin="round"/>'
            f'<polygon class="art" points="{points(-deep)}" fill="{tint}" '
            f'stroke="{tint}" stroke-width="7" stroke-linejoin="round"/>'
        )
        lines = title.split("\n")
        for i, words in enumerate(lines):
            y = cy - deep + (i - (len(lines) - 1) / 2) * size * 1.36
            self.text(cx, y, words, size, text, 750)
        return Box(cx - w / 2, cy - h / 2, w, h)

    def cylinder(self, x, y, w, h, title="", color="main", size=26) -> Box:
        """A database."""
        calm = color in ("main", "violet", "amber")
        fill, edge = (KEY, KEY_EDGE) if calm else (COLORS[color][1], EDGE[color])
        e = min(22, w * 0.13)
        side = f"a{w / 2} {e} 0 0 0 {w} 0"
        self.raw(
            f'<path class="art" d="M{x} {y + e}v{h - 2 * e}{side}v{-(h - 2 * e)}z" '
            f'fill="{edge}"/>'
            f'<path class="art" d="M{x} {y + e}v{h - 2 * e - 7}{side}'
            f'v{-(h - 2 * e - 7)}z" fill="{fill}"/>'
            f'<ellipse class="art" cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" '
            f'fill="{edge}" fill-opacity="0.75"/>'
        )
        rows = title.split("\n") if title else []
        for i, text in enumerate(rows):
            dy = (i - (len(rows) - 1) / 2) * size * 1.36
            self.text(x + w / 2, y + h / 2 + e * 0.6 + dy - 3, text, size, INK, 750)
        return Box(x, y, w, h)

    def chip(self, cx, cy, title, color="gray", size=24) -> Box:
        """A small label with its own background, for example on a connector."""
        w, h = len(title.replace("\u200c", "")) * size * 0.47 + 32, size * 1.62
        _, tint, _ = COLORS[color]
        self.raw('<g class="chip" data-pad="16">')
        self.rect(cx - w / 2, cy - h / 2, w, h, EDGE[color], tint, h / 2, 1.8)
        self.text(cx, cy, title, size, color, 700)
        self.raw("</g>")
        return Box(cx - w / 2, cy - h / 2, w, h)

    def lines(self, x, y, w, n=3, color="gray", gap=14, last=0.6, width=4):
        """Some lines of text without words. x is the right edge."""
        stroke = COLORS[color][0]
        for i in range(n):
            length = w * (last if i == n - 1 else 1)
            self.raw(
                f'<path class="art" d="M{x:.1f} {y + i * gap:.1f}h{-length:.1f}" '
                f'stroke="{stroke}" '
                f'stroke-width="{width}" stroke-linecap="round" stroke-opacity="0.5"/>'
            )

    # -------------------------------------------------------------- connectors
    def route(
        self,
        points: Sequence[tuple[float, float]],
        color="gray",
        dash=None,
        width=2.4,
        both=False,
        head=True,
        r=16,
    ):
        """A line through points with round corners and an arrow head at its end."""
        stroke = LINK if color == "gray" else COLORS.get(color, (color,))[0]
        points, size = [tuple(p) for p in points], 9 + 2 * width

        def tip(end, before):
            a = math.atan2(end[1] - before[1], end[0] - before[0])
            wings = [
                (end[0] - size * math.cos(a + s), end[1] - size * math.sin(a + s))
                for s in (-0.42, 0.42)
            ]
            shape = " ".join(f"{px:.1f},{py:.1f}" for px, py in [end, *wings])
            self.raw(f'<polygon points="{shape}" fill="{stroke}"/>')
            return end[0] - size * 0.75 * math.cos(a), end[1] - size * 0.75 * math.sin(
                a
            )

        path = list(points)
        if head:
            path[-1] = tip(points[-1], points[-2])
        if both:
            path[0] = tip(points[0], points[1])
        d = f"M{path[0][0]:.1f} {path[0][1]:.1f}"
        for before, corner, after in zip(path, path[1:], path[2:], strict=False):
            into, out = math.dist(before, corner), math.dist(corner, after)
            cut = min(r, into / 2, out / 2)
            if cut < 1:
                d += f"L{corner[0]:.1f} {corner[1]:.1f}"
                continue
            a = [corner[k] + (before[k] - corner[k]) * cut / into for k in (0, 1)]
            b = [corner[k] + (after[k] - corner[k]) * cut / out for k in (0, 1)]
            d += (
                f"L{a[0]:.1f} {a[1]:.1f}Q{corner[0]:.1f} {corner[1]:.1f} {b[0]:.1f} "
                f"{b[1]:.1f}"
            )
        d += f"L{path[-1][0]:.1f} {path[-1][1]:.1f}"
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(
            f'<path class="link" d="{d}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{extra}/>'
        )

    def link(
        self,
        a: Box,
        b: Box,
        sides="",
        color="gray",
        dash=None,
        at=0.5,
        both=False,
        head=True,
        width=2.4,
        gap=7,
    ):
        """Connect two boxes.

        sides is for example "l r" or "b t.3"; empty means automatic.
        at is the place of the turn, from 0 (at a) to 1 (at b).
        """
        if not sides:
            across = max(b.x - a.x - a.w, a.x - b.x - b.w)
            down = max(b.y - a.y - a.h, a.y - b.y - b.h)
            if across >= down:
                sides = "l r" if b.cx < a.cx else "r l"
            else:
                sides = "b t" if b.cy > a.cy else "t b"
        one, two = sides.split()
        (x1, y1), (x2, y2) = a.side(one, gap), b.side(two, gap)
        flat_one, flat_two = one[0] in "lr", two[0] in "lr"
        if flat_one and flat_two:
            m = x1 + (x2 - x1) * at
            points = (
                [(x1, y1), (m, y1), (m, y2), (x2, y2)]
                if abs(y1 - y2) > 1
                else [(x1, y1), (x2, y2)]
            )
        elif not flat_one and not flat_two:
            m = y1 + (y2 - y1) * at
            points = (
                [(x1, y1), (x1, m), (x2, m), (x2, y2)]
                if abs(x1 - x2) > 1
                else [(x1, y1), (x2, y2)]
            )
        else:
            points = [(x1, y1), (x2, y1) if flat_one else (x1, y2), (x2, y2)]
        self.route(points, color, dash, width, both, head)

    def divide(self, x1, y1, x2, y2, color=FAINT):
        self.raw(
            f'<path class="art" d="M{x1} {y1}L{x2} {y2}" stroke="{color}" '
            'stroke-width="2" '
            f'stroke-dasharray="3 9" stroke-linecap="round"/>'
        )
