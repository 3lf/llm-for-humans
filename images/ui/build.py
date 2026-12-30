"""Draw the small pictures of the book pages on GitHub.

    cd engineering/code
    uv run --group pictures python ../../images/ui/build.py          # keys and banners
    uv run --group pictures python ../../images/ui/build.py --keys   # no banners

Everything is a key of a keyboard: a key with an icon for each kind of note and each
speaker, a key with a number for each chapter and part, small keys for the dots. White
is neutral, orange is the reader or the practical book, black is the model or the
specialised book, green is good, red is a danger. The PDF build uses the same files.
A new kind of note needs one more line in KEYS, and its name in "legend" of
press/look.mjs.
book-part-N.svg is a part in the list on the first screen of a book. The banners put the
name of a part on a picture from images/scenes.
"""

import base64
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent / "front/source"
FIGURE_FONTS = HERE.parent.parent / "engineering/figures/fonts"
sys.path[:0] = [str(FRONT)]

DIGITS = "۰۱۲۳۴۵۶۷۸۹"
# Line icons on a grid of 24 x 24.
ICONS = {
    "bars": "M5 20V11M12 20V4M19 20v-6",
    "book": "M4 5c3-1.5 6-1 8 .8C14 4 17 3.500 20 5v14c-3-1.5-6-1-8 .8C10 18 7 17.500 "
    "4 "
    "19zM12 5.800V19.800",
    "bulb": "M9 17.500h6M10 20.500h4M12 3.500a6 6 0 00-3.500 10.900c.6.5.9 1.100.9 "
    "1.800v.3h5.200v-.3c0-.7.3-1.300.9-1.800A6 6 0 0012 3.500z",
    "check": "M4 12.500l5 5L20 6.500",
    "code": "M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16",
    "cross": "M6 6l12 12M18 6L6 18",
    "date": "M5 6h14v14H5zM5 10.500h14M9 3v4M15 3v4",
    "doc": "M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6",
    "fast": "M13 3L5 14h6l-1 7 8-11h-6z",
    "kit": "M4 9h16v10H4zM9 9V6h6v3M4 13.500h16M9.500 12v3M14.500 12v3",
    "layers": "M12 4l8 4-8 4-8-4zM4 12l8 4 8-4M4 16l8 4 8-4",
    "list": "M9 6h11M9 12h11M9 18h11M4.500 6h.01M4.500 12h.01M4.500 18h.01",
    "lock": "M6 11h12v9H6zM8.500 11V8a3.500 3.500 0 017 0v3",
    "look": "M10.500 4a6.500 6.500 0 100 13 6.500 6.500 0 000-13zM15.500 15.500L21 21",
    "map": "M9 4L3.500 6.500v14L9 18l6 2.500 5.500-2.500V4L15 6.500zM9 4v14M15 "
    "6.500v14",
    "new": "M11 4l1.900 5.100L18 11l-5.100 1.900L11 18l-1.900-5.100L4 "
    "11l5.100-1.900zM19 "
    "16.500v4M17 18.500h4",
    "pencil": "M4 20l1-4L16 5l3 3L8 19zM14 7l3 3",
    "people": "M9 5a3 3 0 100 6 3 3 0 000-6zM3.500 19c.3-3.500 2.500-5 5.500-5s5.200 "
    "1.500 "
    "5.500 5M16 5.500a3 3 0 010 5.500M17.500 14.200c2 .6 3 2.200 3.200 4.800",
    "pin": "M9 3h6l-1 7 3 3H7l3-3zM12 13v8",
    "plug": "M9 3v5M15 3v5M7 8h10v4a5 5 0 01-10 0zM12 17v4",
    "prompt": "M4 5h16v11H10l-4 4v-4H4z",
    "robot": "M6 8h12v10H6zM12 8V4M9.500 12.500v1.500M14.500 12.500v1.500M3 12v3M21 "
    "12v3",
    "shield": "M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z",
    "spark": "M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.500 2.500M15.500 15.500L18 18M18 "
    "6l-2.500 2.500M8.500 15.500L6 18",
    "star": "M12 3l2.700 6 6.300.7-4.700 4.300 1.300 6.300L12 17l-5.600 3.300 "
    "1.300-6.300L3 "
    "9.700 9.300 9z",
    "system": "M4 6h16M4 12h10M4 18h13",
    "test": "M9 3h6M10 3v6l-5 9.500A1.700 1.700 0 006.500 21h11a1.700 1.700 0 "
    "001.500-2.500L14 9V3M7.500 15h9",
    "think": "M8.500 15.500a4 4 0 01-.7-7.900A5 5 0 0117.300 8a3.800 3.800 0 01-.3 "
    "7.500zM8 18.800h.01M5.800 21h.01",
    "user": "M12 4a4 4 0 100 8 4 4 0 000-8zM4.500 21c.5-4.500 3.500-6.500 "
    "7.500-6.500s7 2 "
    "7.500 6.500",
    "warn": "M12 4v10M12 18.500v.5",
    "wrench": "M14.500 5.500a4.500 4.500 0 00-5.900 5.700l-5 5a1.800 1.800 0 002.600 "
    "2.600l5-5a4.500 4.500 0 005.700-5.900l-2.700 2.700-2.400-.7-.7-2.400z",
}
TONES = {  # the face of a key, its side, the ink, the fine line around it
    "white": ("#ffffff", "#d9d8d2", "#1b1c20", "#000000"),
    "orange": ("#ff6426", "#d84a12", "#1b1c20", "#7a2600"),
    "black": ("#2b2d33", "#0e0f11", "#ffffff", "#ffffff"),
    "red": ("#d92d20", "#a31a10", "#ffffff", "#5c0a04"),
    "green": ("#1f8a4c", "#146136", "#ffffff", "#07351b"),
}
KEYS = {  # file: (icon, tone)
    # who speaks
    "system": ("system", "white"), "user": ("user", "orange"),
    "prompt": ("prompt", "orange"), "model": ("robot", "black"),
    "idea": ("think", "white"), "tool": ("wrench", "white"), "file": ("doc", "white"),
    # notes
    "tip": ("bulb", "white"), "warn": ("warn", "red"), "pin": ("pin", "white"),
    "note": ("pencil", "white"), "new": ("new", "white"), "date": ("date", "white"),
    "shield": ("shield", "white"), "lock": ("lock", "white"),
    "people": ("people", "white"), "plug": ("plug", "white"),
    "fast": ("fast", "white"), "chart": ("bars", "white"), "map": ("map", "white"),
    "layers": ("layers", "white"), "tools": ("kit", "white"),
    # answers
    "good": ("check", "green"), "bad": ("cross", "red"),
    # the fixed parts of a chapter
    "can": ("check", "black"), "code": ("code", "white"), "list": ("list", "white"),
    "exercise": ("pencil", "black"), "answers": ("check", "white"),
    "star": ("star", "white"), "book": ("book", "white"),
    # the heads of the tables about faults
    "look": ("look", "white"), "cause": ("spark", "white"), "test": ("test", "white"),
}  # fmt: skip
PARTS = {
    "basics": [
        ("مبانی", "فصل ۱ و ۲"),
        ("پرامپت‌نویسی", "فصل ۳ و ۴"),
        ("پارامترها و API", "فصل ۵ تا ۷"),
        ("تکنیک‌های پیشرفته", "فصل ۸"),
        ("ابزارها و ایجنت‌ها", "فصل ۹ تا ۱۲"),
        ("مشکلات، امنیت و ارزیابی", "فصل ۱۳ تا ۱۶"),
        ("معماری، فاین‌تیون و RAG", "فصل ۱۷ تا ۱۹"),
        ("راهنمای عملی", "فصل ۲۰ تا ۲۴"),
        ("پروژه عملی و مرجع", "فصل ۲۵ تا ۳۰"),
    ],
    "engineering": [
        ("زبان مشترک", "فصل ۱ تا ۳"),
        ("اقتصاد توکن", "فصل ۴ تا ۶"),
        ("معماری", "فصل ۷ تا ۱۱"),
        ("پیش‌آموزش", "فصل ۱۲ تا ۱۴"),
        ("پس‌آموزش", "فصل ۱۵ تا ۱۸"),
        ("اجرای سریع", "فصل ۱۹ تا ۲۲"),
        ("اندازه‌گیری و انتشار", "فصل ۲۳ و ۲۴"),
        ("پیوست‌ها", "پنج پیوست"),
    ],
}
CODE = "کد فصل‌ها", "پایتون، روی لپ‌تاپ"  # the last place of the second list
CHAPTERS = {"basics": 30, "engineering": 24}
# Chapters that begin a part have a banner in the place of a key. The numbers 1 to 9 are
# also the keys of the parts, so the practical book does not need these four keys.
BANNERS = {13, 17, 20, 25}
VOLUMES = {"basics": ("۱", "جلد اول"), "engineering": ("۲", "جلد دوم")}


def persian(n: int) -> str:
    return "".join(DIGITS[int(d)] for d in str(n))


def svg(body: str, size: int = 48, stretch: bool = False) -> str:
    """A bar is one square that the page stretches, so it must not keep its shape.
    GitHub makes the height from the width, up to 7 px: a narrow picture stays 7 px
    high when the bar is short."""
    ratio = ' preserveAspectRatio="none"' if stretch else ""
    width = 1 if stretch else size
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{size}" '
        f'viewBox="0 0 {size} {size}"{ratio}>{body}</svg>\n'
    )


def key(face: str, tone: str) -> str:
    """A key from above: its side is only visible at the bottom."""
    top, side, _, line = TONES[tone]
    return svg(
        f'<rect x="1" y=".5" width="46" height="47" rx="10.5" fill="{side}"/>'
        f'<rect x="1" y=".5" width="46" height="41.5" rx="10.5" fill="{top}"/>'
        f'<rect x="1.6" y="1.1" width="44.8" height="45.8" rx="9.9" fill="none" '
        f'stroke="{line}" stroke-opacity=".15" stroke-width="1.2"/>{face}'
    )


def icon_key(icon: str, tone: str) -> str:
    size = 27
    return key(
        f'<path d="{ICONS[icon]}" transform="translate({24 - size / 2} '
        f'{21.4 - size / 2}) scale({size / 24})" fill="none" stroke="{TONES[tone][2]}" '
        f'stroke-width="{2.7 if icon in ("warn", "cross") else 2.05}" '
        'stroke-linecap="round" stroke-linejoin="round"/>',
        tone,
    )


class Type:
    """Text as outlines, so that a drawing needs no font."""

    # A run from left to right inside Persian text: Latin words and numbers.
    LATIN = re.compile(r"[A-Za-z0-9۰-۹]+(?: [A-Za-z0-9]+)*")

    def __init__(self, file: Path):
        import io

        import uharfbuzz as hb
        from fontTools.ttLib import TTFont

        font, plain = TTFont(file), io.BytesIO()
        font.flavor = None
        font.save(plain)
        self.hb, self.font = hb, hb.Font(hb.Face(plain.getvalue()))
        self.em = self.font.face.upem

    def glyphs(
        self, text: str, weight: int
    ) -> tuple[list[tuple[int, float, float]], float]:
        """The number and the place of each glyph, from left to right, and the width."""
        self.font.set_variations({"wght": weight})
        runs, end = [], 0
        for latin in self.LATIN.finditer(text):
            runs += [(text[end : latin.start()], "rtl"), (latin[0], "ltr")]
            end = latin.end()
        runs.append((text[end:], "rtl"))
        out, x = [], 0.0
        for run, direction in reversed([r for r in runs if r[0]]):
            buffer = self.hb.Buffer()
            buffer.add_str(run)
            buffer.guess_segment_properties()
            buffer.direction = direction
            self.hb.shape(self.font, buffer)
            for info, place in zip(
                buffer.glyph_infos, buffer.glyph_positions, strict=True
            ):
                out.append((info.codepoint, x + place.x_offset, place.y_offset))
                x += place.x_advance
        return out, x

    def draw(self, text, x, y, size, weight, look, anchor="right", wide=None) -> str:
        """look is a fill or a class. y is the baseline, or the middle for a number."""
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.pens.svgPathPen import SVGPathPen
        from fontTools.pens.transformPen import TransformPen

        glyphs, width = self.glyphs(text, weight)
        scale = size / self.em
        if wide:
            scale = min(scale, wide / width)
        if anchor == "middle":
            box = BoundsPen(None)
            for number, gx, gy in glyphs:
                self.font.draw_glyph_with_pen(
                    number, TransformPen(box, (1, 0, 0, 1, gx, gy))
                )
            left, low, right, high = box.bounds
            x, y = x - (left + right) / 2 * scale, y + (low + high) / 2 * scale
        else:
            x -= width * scale
        pen = SVGPathPen(None, lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for number, gx, gy in glyphs:
            move = (scale, 0, 0, -scale, x + gx * scale, y - gy * scale)
            self.font.draw_glyph_with_pen(number, TransformPen(pen, move))
        kind = "fill" if look.startswith("#") else "class"
        return f'<path {kind}="{look}" d="{pen.getCommands()}"/>'


# Text and lines of a drawing without a ground, on a white and on a dark page.
INK = (
    "<style>.a{fill:#1b1c20}.b{fill:#61656f}.c{fill:#e2e3e1}"
    "@media (prefers-color-scheme:dark){.a{fill:#f0f6fc}.b{fill:#9198a1}"
    ".c{fill:#3d444d}}</style>"
)


def small() -> dict[str, str]:
    display = Type(FRONT / "Estedad-Variable.woff2")
    text = Type(FIGURE_FONTS / "Vazirmatn-Variable.woff2")

    def number(n: int, tone: str) -> str:
        size, ink = 27 if n < 10 else 23, TONES[tone][2]
        return key(
            display.draw(persian(n), 24, 21.4, size, 880, ink, "middle"),
            tone,
        )

    def part(face: str, title: str, below: str) -> str:
        """One part in the list on the first screen: a key, the name, the chapters."""
        inside = re.search(r"<svg[^>]*>(.*)</svg>", face)[1]
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="337" height="80" '
            f'viewBox="0 0 337 80">{INK}<g transform="translate(284 17.5) scale(.94)">'
            f"{inside}</g>"
            + display.draw(title, 268, 36, 17.5, 750, "a", wide=250)
            + text.draw(below, 268, 58, 14, 500, "b")
            + '<path class="c" d="M9 79h320v1H9z"/></svg>\n'
        )

    def little(tone: str, line: float) -> str:
        """A small key for the dots of a table."""
        top, side, _, edge = TONES[tone]
        return svg(
            f'<rect x="2" y="2" width="22" height="22" rx="6" fill="{side}"/>'
            f'<rect x="2" y="2" width="22" height="18.5" rx="6" fill="{top}"/>'
            f'<rect x="2.7" y="2.7" width="20.6" height="20.6" rx="5.3" fill="none" '
            f'stroke="{edge}" stroke-opacity="{line}" stroke-width="1.4"/>',
            26,
        )

    out = {name: icon_key(*look) for name, look in KEYS.items()}
    for book, tone, name in (
        ("basics", "orange", "number-"),
        ("engineering", "black", "number-b"),
    ):
        for n in range(1, CHAPTERS[book] + 1):
            if book == "engineering" or n not in BANNERS:  # the list of the code
                out[f"{name}{n}"] = number(n, tone)
        for n, (title, chapters) in enumerate(PARTS[book], 1):
            out[f"{book}-part-{n}"] = part(number(n, tone), title, chapters)
    out["engineering-part-9"] = part(icon_key("code", "orange"), *CODE)
    # A black bar needs a light version on a dark page.
    dark = "<style>@media (prefers-color-scheme:dark){rect{fill:#aeb3bd}}</style>"
    out["bar"] = svg('<rect width="8" height="8" fill="#ff6426"/>', 8, stretch=True)
    out["bar-2"] = svg(
        f'{dark}<rect width="8" height="8" fill="#2b2d33"/>', 8, stretch=True
    )
    return out | {"dot": little("orange", 0.15), "dot-off": little("white", 0.3)}


BANNER = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><style>
@font-face { font-family: Estedad; src: url(%(font)s); font-weight: 100 900 }
* { box-sizing: border-box; margin: 0 }
body { -webkit-font-smoothing: antialiased }
.b { position: relative; width: 1012px; height: 182px; border-radius: 15px;
  overflow: hidden; background: #f4783a; color: #1b1c20; font-family: Estedad }
.b.engineering { background: #26282e; color: #fff }
.b img { position: absolute; left: 0; top: 0; width: 1012px; height: 184px }
.b div { position: absolute; right: 45px; top: 50%%; transform: translateY(-50%%) }
.b p { display: flex; align-items: center; gap: 10px; font: 750 19px/1.6 Estedad }
.b p b { font-weight: 850 }
.b p i { width: 1.5px; height: 16px; background: currentColor; opacity: .4 }
.b .n { width: 32px; height: 33px; padding-bottom: 3px; border-radius: 7px;
  text-align: center; font: 880 17px/29px Estedad; background: #1b1c20; color: #fff;
  box-shadow: inset 0 -3.5px 0 #000 }
.b.engineering .n { background: #fff; color: #1b1c20;
  box-shadow: inset 0 -3.5px 0 #c3c7cf }
.b h1 { margin-top: 2px; font: 900 45px/1.5 Estedad; letter-spacing: -.01em }
.b.phone { width: 390px; height: 150px; border-radius: 12px }
.b.phone img { width: 390px; height: 150px }
.b.phone div { right: 20px; width: 206px }
.b.phone p { gap: 7px; font-size: 14px } .b.phone p i { height: 12px }
.b.phone .n { width: 24px; height: 25px; border-radius: 6px; font-size: 13.5px;
  line-height: 22px; box-shadow: inset 0 -3px 0 #000 }
.b.phone.engineering .n { box-shadow: inset 0 -3px 0 #c3c7cf }
.b.phone h1 { font-size: 27px; line-height: 1.5; text-wrap: balance }
</style>%(body)s"""


def banner(book: str, part: int, shape: str) -> str:
    titles, (n, volume) = PARTS[book], VOLUMES[book]
    art = "banner" if book == "basics" else f"layer-{part}"
    art += "-phone.webp" if shape else ".webp"
    of = f"بخش {persian(part)} از {persian(len(titles))}"
    return (
        f'<div class="b {book} {shape}"><img src="{(FRONT / art).as_uri()}">'
        f'<div><p><span class="n">{n}</span><b>{volume}</b><i></i>{of}</p>'
        f"<h1>{titles[part - 1][0]}</h1></div></div>"
    )


def framed(picture: bytes, w: int, h: int) -> str:
    """A picture inside an SVG. In <picture>, GitHub keeps the height of the tag on a
    small screen. An SVG keeps its proportions in such a box, a WebP does not. The
    height must be there: without it, a link to a chapter ends at a wrong place."""
    data = base64.b64encode(picture).decode()
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><image '
        f'width="{w}" height="{h}" href="data:image/webp;base64,{data}"/></svg>\n'
    )


def small_webp(png: bytes) -> bytes:
    """Most bytes hold the grain of the ground. Quality 80 looks the same as 93."""
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(png)).save(out, "WEBP", quality=80, method=6)
    return out.getvalue()


def banners() -> None:
    from build import FLAGS, browser_path
    from playwright.sync_api import sync_playwright

    font = (FRONT / "Estedad-Variable.woff2").as_uri()
    file = HERE / ".banner.html"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
        page = browser.new_page(
            viewport={"width": 1012, "height": 400}, device_scale_factor=2
        )
        try:
            for book, titles in PARTS.items():
                for part in range(1, len(titles) + 1):
                    for shape, end in (("", ""), ("phone", "-phone")):
                        body = banner(book, part, shape)
                        file.write_text(BANNER % {"font": font, "body": body}, "utf-8")
                        page.goto(file.as_uri())
                        page.evaluate("document.fonts.load('900 20px Estedad', 'ب')")
                        page.evaluate("document.images[0].decode()")
                        png = page.locator(".b").screenshot(omit_background=True)
                        size = page.locator(".b").bounding_box()
                        w, h = round(size["width"]), round(size["height"])
                        picture = framed(small_webp(png), w, h)
                        (HERE / f"{book}-{part}{end}.svg").write_text(picture, "utf-8")
                print(f"{book}: {len(titles)} banners")
        finally:
            file.unlink(missing_ok=True)
            browser.close()


def main() -> None:
    for name, drawing in small().items():
        (HERE / f"{name}.svg").write_text(drawing, encoding="utf-8")
    if "--keys" not in sys.argv:
        banners()


if __name__ == "__main__":
    main()
