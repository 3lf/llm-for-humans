"""Colors of the figures.

Volume 1 draws keys on a light ground, volume 2 draws on a black screen. Orange is the
signal in both. render.py sets FIGURE_BOOK, and FIGURE_THEME is one of:

    screen  for GitHub, and for the PDF of volume 2
    page    for the PDF of volume 1: the ground is the paper of the page
    paper   for the print editions: white
"""

import os

BASICS = os.environ.get("FIGURE_BOOK") == "basics"
THEME = os.environ.get("FIGURE_THEME", "screen")
DARK = not BASICS and THEME != "paper"
ORANGE, BLACK, WHITE = "#ff6426", "#1b1c20", "#ffffff"

# name: (line and strong fill, light fill, text on the ground). EDGE is the border of a
# light fill. The texts of volume 2 say orange, green, red, blue and gray, so these
# names must stay true.
if DARK:
    INK, MUTED, FAINT, GRID, PAPER = WHITE, "#a7abb4", "#4b4e57", "#30323a", BLACK
    KEY, KEY_EDGE, LINK, PANEL = "#33353c", "#5b5f69", "#9a9ea8", "#24262b"
    COLORS = {
        "main": ("#f1f2f4", "#3a3d45", WHITE),
        "gray": ("#9a9ea8", "#2a2c32", "#c9ccd3"),
        "amber": (ORANGE, "#53291a", "#ff9d73"),
        "blue": ("#6ea8ff", "#263a57", "#b5d2ff"),
        "teal": ("#4fc48a", "#1f4634", "#9be3bd"),
        "red": ("#ff4d63", "#54212b", "#ffa3ae"),
        "violet": ("#b48cf2", "#3d3155", "#dccbff"),
    }
    EDGE = {
        "main": "#777b86", "gray": "#555963", "amber": "#c04c1f", "blue": "#4a73b3",
        "teal": "#33875e", "red": "#b03a4b", "violet": "#7c60ad",
    }  # fmt: skip
    RAMP = ["#26282e", "#3d4048", "#5d616b", "#8d929d", "#c3c7cf", WHITE]
elif BASICS:
    INK, MUTED, FAINT, GRID = BLACK, "#62656e", "#d2cdc4", "#e6e1d8"
    PAPER = {"screen": "#f5f2ed", "page": "#fffdfa"}.get(THEME, WHITE)
    KEY, KEY_EDGE, LINK = WHITE, "#d9d5cc", "#2b2d33"
    PANEL = {"screen": "#fbfaf7", "page": "#f7f4ee"}.get(THEME, "#f8f7f4")
    COLORS = {
        "main": ("#2b2d33", WHITE, BLACK),
        "gray": ("#71747c", "#ece8e1", "#4a4d55"),
        "amber": (ORANGE, "#ffe5d8", "#b63a08"),
        "teal": ("#1c8347", "#e2f3e8", "#17683a"),
        "red": ("#d92d20", "#fde5e2", "#b42318"),
        "violet": ("#5a6277", "#e8eaef", "#3f465a"),
    }
    EDGE = {
        "main": "#d9d5cc", "gray": "#d0cabf", "amber": "#f0b89d", "teal": "#b3d9c1",
        "red": "#efb9b3", "violet": "#c5cad8",
    }  # fmt: skip
    RAMP = [WHITE, "#ece8e1", "#cfcac0", "#8f9198", "#4a4d55", BLACK]
else:
    INK, MUTED, FAINT, GRID, PAPER = BLACK, "#5c606a", "#c9ccd2", "#e9ebee", WHITE
    KEY, KEY_EDGE, LINK, PANEL = "#f1f2f4", "#a9adb6", "#5c606a", "#f8f9fa"
    COLORS = {
        "main": (BLACK, "#e9ebee", BLACK),
        "gray": ("#71757f", "#f1f2f4", "#4d515b"),
        "amber": ("#e4530f", "#ffe5d8", "#a83407"),
        "blue": ("#2563c9", "#dde8fb", "#1c4fa3"),
        "teal": ("#15803d", "#def1e5", "#11602f"),
        "red": ("#c81e3a", "#fbe0e4", "#a01730"),
        "violet": ("#7040c0", "#eae1f8", "#57309a"),
    }
    EDGE = {
        "main": "#8d919b", "gray": "#b3b7bf", "amber": "#e4530f", "blue": "#2563c9",
        "teal": "#15803d", "red": "#c81e3a", "violet": "#7040c0",
    }  # fmt: skip
    RAMP = [WHITE, "#e3e5e9", "#bfc3ca", "#868a94", "#4d515b", BLACK]


def on(color: str) -> str:
    """The color of a text that stands on the strong fill of this color."""
    if color == "amber" or DARK:
        return BLACK
    return WHITE


def ink_on(fill: str) -> str:
    """Black or white text for a cell of the ramp."""
    r, g, b = (int(fill[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return BLACK if 0.3 * r + 0.59 * g + 0.11 * b > 0.55 else WHITE


MIN_SIZE = 22  # on a 900 px canvas
# A second channel for black-and-white print and for color-blind readers.
DASH = {"main": None, "blue": None, "amber": "14 7", "teal": "3 8", "red": "20 6 4 6"}
DEFS = (
    '<defs><pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" '
    'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="9" '
    f'stroke="{COLORS["red"][0]}" stroke-width="2" stroke-opacity="0.55"/></pattern>'
    "</defs>"
)
