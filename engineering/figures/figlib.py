"""One visual language for every figure of both books.

A figure is a Python function that draws on a Fig and returns it. The Fig gives
an SVG, and Chromium renders it to a picture with the book fonts.
Coordinates are pixels, x grows to the right and y grows down.

theme.py has the colors of both books, for GitHub, for the PDF and for paper.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from html import escape

from shapes import Shapes
from theme import (  # noqa: F401  (the figure files import these names from here)
    BASICS,
    BLACK,
    COLORS,
    DARK,
    DASH,
    DEFS,
    EDGE,
    FAINT,
    GRID,
    INK,
    MIN_SIZE,
    MUTED,
    PANEL,
    PAPER,
    RAMP,
    WHITE,
    ink_on,
    on,
)

PERSIAN = re.compile(r"[\u0600-\u06ff]")
NUMBER = re.compile(r"[\u2066\u2069\u2212\u066b\u066c۰-۹\d.,+×-]+")
FA_DIGITS = str.maketrans("0123456789.,", "۰۱۲۳۴۵۶۷۸۹٫٬")
EXPONENT = re.compile("[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+$")
PLAIN_DIGITS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")


def fa(value: float | int | str, digits: int | None = None) -> str:
    """Format a number with Persian digits: fa(1234.5, 1) gives ۱٬۲۳۴٫۵."""
    if isinstance(value, str):
        return value.translate(FA_DIGITS)
    text = f"{value:,.{digits}f}" if digits is not None else f"{value:,}"
    text = text.translate(FA_DIGITS)
    # An isolate keeps the minus sign on the left inside a Persian line.
    return f"\u2066\u2212{text[1:]}\u2069" if text.startswith("-") else text


def raised(match: re.Match) -> str:
    """Vazirmatn has only ¹, ² and ³. Raise its normal digits, so that no system font
    draws the others."""
    digits = match[0].translate(PLAIN_DIGITS)
    return f'<tspan dy="-0.45em" font-size="0.7em">{digits}</tspan>'


def ink(color: str) -> str:
    """The text color that belongs to a color name."""
    return COLORS[color][2] if color in COLORS else color


@dataclass
class Fig(Shapes):
    width: int = 900
    height: int = 600
    min_size: int = MIN_SIZE  # about 8 px on a phone; canvas() gives 11 px
    parts: list[str] = field(default_factory=list)

    def raw(self, svg: str) -> None:
        self.parts.append(svg)

    # ---------------------------------------------------------------- shapes
    def rect(
        self, x, y, w, h, color="gray", fill=None, r=10, width=2, dash=None, hatch=False
    ):
        """hatch marks waste, idle time or removed parts: it survives gray print."""
        strong, light = COLORS.get(color, (color, color))[:2]
        stroke = strong if fill else EDGE.get(color, color)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" '
            f'fill="{fill or light}" stroke="{stroke}" stroke-width="{width}"{extra}/>'
        )
        if hatch:
            self.raw(
                f'<rect class="hatch" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
                f'height="{h:.1f}" rx="{r}" fill="url(#hatch)"/>'
            )

    def line(self, x1, y1, x2, y2, color=INK, width=2, dash=None, head=False):
        stroke = COLORS.get(color, (color,))[0]
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if head:  # stop the shaft inside the arrow head
            angle = math.atan2(y2 - y1, x2 - x1)
            size = 7 + 2.2 * width
            tips = [
                (x2 - size * math.cos(angle + s), y2 - size * math.sin(angle + s))
                for s in (-0.42, 0.42)
            ]
            points = " ".join(f"{px:.1f},{py:.1f}" for px, py in [(x2, y2), *tips])
            self.raw(f'<polygon points="{points}" fill="{stroke}"/>')
            x2 -= size * 0.8 * math.cos(angle)
            y2 -= size * 0.8 * math.sin(angle)
        self.raw(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"{extra}/>'
        )

    def arrow(self, x1, y1, x2, y2, color=INK, width=2.5, dash=None):
        self.line(x1, y1, x2, y2, color, width, dash, head=True)

    def path(self, points: Sequence[tuple], color=INK, width=3, dash=None):
        stroke = COLORS.get(color, (color,))[0]
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.raw(
            f'<polyline points="{coords}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round" '
            f'stroke-linecap="round"{extra}/>'
        )

    def dot(self, x, y, r=6, color="main", hollow=False):
        stroke = COLORS.get(color, (color,))[0]
        fill = PAPER if hollow else stroke
        self.raw(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="2.5"/>'
        )

    # ------------------------------------------------------------------ text
    def text(
        self,
        x,
        y,
        content: str,
        size=None,
        color=INK,
        weight=500,
        align="center",
        mono=False,
        rotate=0,
        halo=False,
    ):
        """Draw text. align is the physical side: left, center or right.

        y is the vertical middle of the first line. "\\n" starts a new line.
        halo draws an outline in the background color, for labels that sit on a plot.
        """
        if not content:
            return
        size = size or self.min_size
        if size < self.min_size:
            raise ValueError(f"text size {size} is below {self.min_size}: {content}")
        fill = ink(color)
        for i, line in enumerate(content.split("\n")):
            rtl = bool(PERSIAN.search(line)) and not NUMBER.fullmatch(line)
            start, end = ("right", "left") if rtl else ("left", "right")
            anchor = {"center": "middle", start: "start", end: "end"}[align]
            family = "JetBrains Mono" if mono and not rtl else "Vazirmatn"
            if weight >= 600 and not mono and size > self.min_size:
                family = "Estedad"  # the typeface of all headings
            ly = y + i * size * 1.5
            spin = f' transform="rotate({rotate} {x:.1f} {ly:.1f})"' if rotate else ""
            attributes = (
                f'x="{x:.1f}" y="{ly:.1f}" font-family="{family}" '
                f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                f'dominant-baseline="central" direction="{"rtl" if rtl else "ltr"}" '
                f'unicode-bidi="isolate"{spin}'
            )
            body = EXPONENT.sub(raised, escape(line))
            if halo:  # a separate element: one stroke must not cover the next glyphs
                self.raw(
                    f'<text class="halo" {attributes} fill="none" stroke="{PAPER}" '
                    f'stroke-width="7" stroke-linejoin="round">{body}</text>'
                )
            self.raw(f'<text {attributes} fill="{fill}">{body}</text>')

    def box(self, x, y, w, h, title: str, sub: str = "", color="main", size=24, **kw):
        """A labelled box: a strong title and an optional muted second line."""
        self.rect(x, y, w, h, color, **kw)
        lines = title.count("\n") + 1
        sub_lines = sub.count("\n") + 1 if sub else 0
        block = lines * size * 1.5 + sub_lines * self.min_size * 1.5
        top = y + (h - block) / 2 + size * 0.75
        self.text(x + w / 2, top, title, size, color, 700)
        if sub:
            sub_top = top + lines * size * 1.5 - 2
            self.text(x + w / 2, sub_top, sub, self.min_size, "gray")

    def legend(self, x, y, items: Sequence[tuple[str, str]]):
        """Right-aligned legend; x is the right edge. Prefer direct labels."""
        for i, (label, color) in enumerate(items):
            ly = y + i * 36
            self.rect(x - 22, ly - 8, 22, 16, color, COLORS[color][0], r=4, width=0)
            self.text(x - 32, ly, label, self.min_size, INK, align="right")

    # ------------------------------------------------- parts of many diagrams
    def cells(self, x, y, labels: Sequence[str], colors, w=80, h=52, gap=6):
        """A row of tokens or blocks from right to left. x is the right edge.

        colors is one name, or one name for each cell. Returns the cell centers.
        """
        names = [colors] * len(labels) if isinstance(colors, str) else colors
        centers = []
        for i, (label, color) in enumerate(zip(labels, names, strict=True)):
            left = x - (i + 1) * w - i * gap
            self.rect(left, y, w, h, color, r=6)
            if label:
                self.text(left + w / 2, y + h / 2, label, self.min_size, color, 600)
            centers.append(left + w / 2)
        return centers

    def stack(self, x, y, w, h, parts: Sequence[tuple[float, str, str]], total: float):
        """A horizontal stacked bar: (value, color, label), first part at the left.

        w is the length of total. A part that is too narrow keeps no label.
        """
        for value, color, label in parts:
            length = w * value / total
            self.rect(x, y, max(3, length - 3), h, color, COLORS[color][0], 4, 0)
            if label and length > 13 * len(label):
                middle = x + length / 2
                self.text(middle, y + h / 2, label, self.min_size, on(color), 700)
            x += length
        return x

    def grid(
        self,
        x,
        y,
        values: Sequence[Sequence[float | None]],
        cell=48,
        high=1.0,
        fmt: Callable | None = None,
    ):
        """A matrix in one hue: 0 is close to the background, high is strong. None is a
        masked cell."""
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                left, top = x + j * cell, y + i * cell
                if value is None:
                    self.rect(left, top, cell, cell, FAINT, PAPER, 0, 1)
                    self.line(
                        left + 14, top + 14, left + cell - 14, top + cell - 14, FAINT
                    )
                    continue
                level = round(min(1, max(0, value / high)) * (len(RAMP) - 1))
                self.rect(left, top, cell, cell, FAINT, RAMP[level], 0, 1)
                if fmt:
                    self.text(
                        left + cell / 2,
                        top + cell / 2,
                        fmt(value),
                        self.min_size,
                        ink_on(RAMP[level]),
                    )

    def brace(self, x1, x2, y, label, color="gray", up=False):
        """A horizontal bracket with a centered label: a duration or a group."""
        tip = -10 if up else 10
        self.path([(x1, y), (x1, y + tip), (x2, y + tip), (x2, y)], color, 2)
        self.text(
            (x1 + x2) / 2, y + (-34 if up else 34), label, self.min_size, color, 600
        )

    def bend(self, x1, y1, x2, y2, lift=60, color="gray", width=2.5):
        """A curved arrow. lift > 0 bends up, lift < 0 bends down."""
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - 2 * lift
        curve = [
            (
                (1 - t) ** 2 * x1 + 2 * t * (1 - t) * cx + t * t * x2,
                (1 - t) ** 2 * y1 + 2 * t * (1 - t) * cy + t * t * y2,
            )
            for t in (i / 24 for i in range(23))
        ]
        self.path(curve, color, width)
        self.arrow(*curve[-1], x2, y2, color, width)

    def svg(self) -> str:
        """The ground: a black screen in volume 2, a light panel in volume 1.

        On the pages of a PDF, volume 1 needs no ground.
        """
        w, h, body = self.width, self.height, "\n".join(self.parts)
        r, edge = w // 32, ""
        if DARK:
            edge = (
                f'<rect x="4" y="4" width="{w - 8}" height="{h - 8}" rx="{r - 4}" '
                'fill="none" stroke-width="8" stroke="#2b2d33"/>'
            )
        elif not BASICS:
            edge = (
                f'<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="{r - 1}" '
                f'fill="none" stroke-width="2" stroke="{FAINT}"/>'
            )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}">\n{DEFS}\n'
            f'<rect width="{w}" height="{h}" rx="{r}" fill="{PAPER}"/>\n{edge}\n'
            f"{body}\n</svg>\n"
        )


@dataclass
class Axes:
    """A plot area with linear or logarithmic scales, drawn on a Fig."""

    fig: Fig
    x: float
    y: float
    w: float
    h: float
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    xlog: bool = False
    ylog: bool = False

    @staticmethod
    def _unit(value, lim, log):
        lo, hi = lim
        if log:
            return math.log(value / lo) / math.log(hi / lo)
        return (value - lo) / (hi - lo)

    def px(self, value: float) -> float:
        return self.x + self.w * self._unit(value, self.xlim, self.xlog)

    def py(self, value: float) -> float:
        return self.y + self.h * (1 - self._unit(value, self.ylim, self.ylog))

    def spot(self, x: float, y: float) -> tuple[float, float]:
        """The place of a number that a figure shows. New results must fit the axes."""
        across = self._unit(x, self.xlim, self.xlog)
        up = self._unit(y, self.ylim, self.ylog)
        if not (-0.01 <= across <= 1.01 and -0.01 <= up <= 1.01):
            raise ValueError(f"({x:g}, {y:g}) is outside the axes: change the limits")
        return self.px(x), self.py(y)

    def frame(
        self,
        xticks=(),
        yticks=(),
        xlabel="",
        ylabel="",
        xfmt: Callable = fa,
        yfmt: Callable = fa,
    ):
        for t in yticks:
            self.fig.line(self.x, self.py(t), self.x + self.w, self.py(t), GRID, 1.5)
            self.fig.text(
                self.x - 12,
                self.py(t),
                yfmt(t),
                self.fig.min_size,
                "gray",
                align="right",
            )
        for t in xticks:
            bottom = self.y + self.h
            self.fig.line(self.px(t), bottom, self.px(t), bottom + 6, MUTED, 1.5)
            self.fig.text(self.px(t), bottom + 26, xfmt(t), self.fig.min_size, "gray")
        self.fig.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, MUTED)
        self.fig.line(self.x, self.y, self.x, self.y + self.h, MUTED)
        if xlabel:
            mid = self.x + self.w / 2
            self.fig.text(
                mid, self.y + self.h + 66, xlabel, self.fig.min_size, INK, 600
            )
        if ylabel:  # horizontal, above the axis: vertical Persian text is hard to read
            self.fig.text(
                self.x, self.y - 32, ylabel, self.fig.min_size, INK, 600, align="left"
            )

    def plot(self, xs, ys, color="main", width=3.5, dash=None, dots=False):
        points = [self.spot(a, b) for a, b in zip(xs, ys, strict=True)]
        self.fig.path(points, color, width, dash)
        if dots:
            for px, py in points:
                self.fig.dot(px, py, 5, color)

    def point(self, xv, yv, label="", color="main", dx=14, dy=-20, align="left"):
        self.fig.dot(*self.spot(xv, yv), 7, color)
        if label:
            self.fig.text(
                self.px(xv) + dx,
                self.py(yv) + dy,
                label,
                self.fig.min_size,
                color,
                600,
                align,
                halo=True,
            )

    def bar(self, center: float, value: float, width: float, color="main", base=None):
        """A vertical bar; center and width are in x data units."""
        if self.ylog:
            raise ValueError("a bar needs a zero line: use point() on a log axis")
        low = self.ylim[0] if base is None else base
        x1, x2 = self.px(center - width / 2), self.px(center + width / 2)
        top, bottom = self.spot(center, value)[1], self.py(low)
        self.fig.rect(x1, top, x2 - x1, bottom - top, color, COLORS[color][0], 3, 0)

    def band(self, xs, low, high, color="main"):
        """A shaded interval between two curves, for example over several seeds."""
        edge = [*zip(xs, high, strict=True), *reversed([*zip(xs, low, strict=True)])]
        places = [self.spot(a, b) for a, b in edge]
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in places)
        self.fig.raw(f'<polygon points="{points}" fill="{COLORS[color][1]}"/>')

    def limit(self, value: float, label: str, color="red", vertical=False):
        """A dashed reference line across the plot with its label."""
        if vertical:
            x = self.px(value)
            self.fig.line(x, self.y, x, self.y + self.h, color, 2.5, "8 7")
            self.fig.text(x, self.y - 22, label, self.fig.min_size, color, 600)
        else:
            y = self.py(value)
            self.fig.line(self.x, y, self.x + self.w, y, color, 2.5, "8 7")
            self.fig.text(
                self.x + self.w,
                y - 22,
                label,
                self.fig.min_size,
                color,
                600,
                "right",
                halo=True,
            )

    def end_label(self, y: float, label: str, color="main"):
        """Name a curve at its right end. Leave a margin of 130 px or more."""
        self.fig.text(
            self.x + self.w + 12,
            self.py(y),
            label,
            self.fig.min_size,
            color,
            700,
            "left",
        )


FIGURES: dict[str, Callable[[], Fig]] = {}


def figure(name: str):
    """Register a figure function. name is the file name: chNN-slug or vis-NN-slug."""

    def register(draw: Callable[[], Fig]):
        FIGURES[name] = draw
        return draw

    return register


def canvas(height: int) -> Fig:
    """The size of a figure of the practical book. A phone shows it 324 px wide, so the
    smallest text is 24 px."""
    return Fig(720, height, min_size=24)
