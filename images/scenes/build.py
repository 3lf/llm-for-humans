"""Draw the pictures of the covers, parts and chapters with a small path tracer.

    cd engineering/code
    uv run --group pictures python ../../images/scenes/build.py
    uv run --group pictures python ../../images/scenes/build.py knob-1-3

The first command draws what is missing, the second one draws these pictures again.

light.js calculates the light, scenes.js has the shapes. The work needs a graphics
processor: a key takes some seconds, a knob one minute, a cover up to ten minutes.
The results are in images/art and images/front/source. They are in the repository, so
you need this only for a new shape, a new chapter or a new part. The books of the front
page (panel-1, panel-2, stand-1, stand-2) and the covers of the EPUBs (epub-cover-1,
epub-cover-2) take the words from the PDFs, so build the PDFs first.
"""

from __future__ import annotations

import base64
import io
import math
import shutil
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ART, FRONT = HERE.parent / "art", HERE.parent / "front/source"
sys.path[:0] = [str(FRONT)]
from build import browser_path  # noqa: E402  the script of the front page

FLAGS = [
    "--use-angle=metal",
    "--ignore-gpu-blocklist",
    "--allow-file-access-from-files",
]
CHAPTERS = {1: 30, 2: 24}
PARTS = {1: 9, 2: 8}
PRESS = HERE.parent.parent / "press/dist"
PDF = {
    1: PRESS / "basics/llm-for-humans-book.pdf",
    2: PRESS / "engineering/llm-engineering-for-humans-book.pdf",
}
DIGITS = "۰۱۲۳۴۵۶۷۸۹"
MACHINE = {"1": "top.png", "2": "screen.png", "3": "keys.png", "4": "front.png"}
VIEW = {"CAM_X": "-8.5", "CAM_Y": "8.2", "CAM_Z": "9.6"}
KNOB = {
    "CAM_X": "-1.1", "CAM_Y": "11.6", "CAM_Z": "4.4", "ZOOM": "3.05",
    "AIM_X": "-.05", "AIM_Y": "-.5", "AIM_Z": "1.45",
}  # fmt: skip
KEY = {
    "CAM_X": "-2.6", "CAM_Y": "8.4", "CAM_Z": "6.6", "ZOOM": "6.0",
    "AIM_X": "1.86", "AIM_Y": ".45", "AIM_Z": ".42",
}  # fmt: skip
# The colours of the ground, the numbers, the active number and the knob.
PLATE = {
    1: {"PLATE": "0xff6a2b", "INKC": "0x1b1c20", "ACCENT": "0xffffff", "KNOB": "0."},
    2: {"PLATE": "0x2a2c32", "INKC": "0xc9ccd3", "ACCENT": "0xff6a2b", "KNOB": "1."},
}
GROUND = {1: {}, 2: {"GROUND": "0x2c2e35", "BASEC": "0xff6426"}}
LAYERS = [1, 0, 4, 2, 5, 3, 6, 7]  # the layer of the machine for each part of volume 2
# The size of a chapter picture, and the place of the number on its key.
BAND, NUMBER = (1530, 720), (180, 180, 372, 300)
COLUMNS = 6  # of the sheet with all numbers
# Chapters without a number have an icon on their key: the introduction of each book and
# the appendices of volume 2. The icons are lines on a grid of 24 x 24.
SYMBOLS = {
    "book": "M4 5c3-1.500 6-1 8 .8C14 4 17 3.500 20 5v14c-3-1.500-6-1-8 .8C10 18 7 "
    "17.500 4 19zM12 5.800V19.800",
    "list": "M9 6h11M9 12h11M9 18h11M4.500 6h.01M4.500 12h.01M4.500 18h.01",
    "look": "M10.500 4a6.500 6.500 0 100 13 6.500 6.500 0 000-13zM15.500 15.500L21 21",
    "words": "M4 18L8.500 6 13 18M5.600 14h5.800M15 9h6M18 6.500V9M20 9c-.5 3.500-2 "
    "6-4.500 7.500M16.200 11.500c.8 2.300 2.300 4 4.500 5",
    "sum": "M17.500 7.500V5h-11l6.500 7-6.500 7h11v-2.500",
    "chip": "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
}
EXTRA = {1: ["book"], 2: ["book", "list", "look", "words", "sum", "chip"]}
# The pictures of the banners on a phone have less width, so the machine is smaller.
PHONE = 780, 300


def persian(n: int) -> str:
    return "".join(DIGITS[int(d)] for d in str(n))


def sheet(html: str, w: int, h: int) -> str:
    font = (FRONT / "Estedad-Variable.woff2").as_uri()
    return (
        "<!doctype html><meta charset=utf-8><style>"
        f"@font-face{{font-family:Estedad;src:url({font});font-weight:100 900}}"
        "*{margin:0}"
        f"body{{width:{w}px;height:{h}px;background:#000;position:relative}}"
        f"</style>{html}"
    )


def dial(count: int, active: int) -> str:
    """The print around the knob, from -120 to 120 degrees. Green is the active one."""
    out = []
    for n in range(1, count + 1):
        angle = -120 + 240 / (count - 1) * (n - 1)
        x = 750 + 530 * math.sin(math.radians(angle))
        y = 750 - 530 * math.cos(math.radians(angle))
        colour, width = ("#0f0", 20) if n == active else ("#f00", 14)
        out.append(
            f"<b style='position:absolute;left:{x:.1f}px;top:{y:.1f}px;transform:"
            f"translate(-50%,-50%);font:900 150px/1 Estedad;color:{colour}'>"
            f"{persian(n)}</b><i style='position:absolute;left:750px;top:750px;"
            f"width:{width}px;height:66px;border-radius:5px;background:{colour};"
            f"transform:translate(-50%,-50%) rotate({angle:.3f}deg) "
            "translateY(-391px)'></i>"
        )
    return sheet("".join(out), 1500, 1500)


def number(n: int | str) -> str:
    """Wide numbers get smaller, so that the key keeps its edge. A name is a symbol."""
    if isinstance(n, str):
        return sheet(
            "<svg viewBox='0 0 24 24' width='290' height='290' fill='none' "
            "stroke='#fff' stroke-width='2.3' stroke-linecap='round' "
            "stroke-linejoin='round' style='position:absolute;left:51%;top:51.5%;"
            f"transform:translate(-50%,-50%)'><path d='{SYMBOLS[n]}'/></svg>",
            512,
            512,
        )
    return sheet(
        "<b style='position:absolute;left:51%;top:51.5%;transform:translate(-50%,-50%);"
        f"font:880 330px/1 Estedad;color:#fff;white-space:nowrap'>{persian(n)}</b>"
        "<script>document.fonts.ready.then(() => {"
        "const b = document.querySelector('b'), w = b.offsetWidth;"
        "if (w > 385) b.style.fontSize = 330 * 385 / w + 'px'; })</script>",
        512,
        512,
    )


def cut(size: tuple[int, int], part: tuple[int, int, int, int]) -> dict[str, str]:
    """The constants that draw only one part of a picture."""
    (w, h), (x, y, a, b) = size, part
    return {
        "CROPS": f"{b / h:.6f}",
        "CROPX": f"{(2 * x + a - w) / h:.6f}",
        "CROPY": f"{1 - (2 * y + b) / h:.6f}",
    }


class Studio:
    def __init__(self, browser):
        self.browser = browser

    def print_of(self, html: str, w: int, h: int) -> bytes:
        page = self.browser.new_page(viewport={"width": w, "height": h})
        file = HERE / ".print.html"
        file.write_text(html, encoding="utf-8")
        try:
            page.goto(file.as_uri())
            page.evaluate("document.fonts.load('900 20px Estedad', '۱')")
            page.wait_for_timeout(200)
            return page.screenshot()
        finally:
            page.close()
            file.unlink()

    def light(self, scene, size, frames, prints, settings, exposure) -> Image.Image:
        textures = {}
        for unit, picture in prints.items():
            kind = "png"
            if isinstance(picture, str):
                kind = picture.rsplit(".", 1)[1]
                picture = (HERE / "prints" / picture).read_bytes()
            textures[unit] = (
                f"data:image/{kind};base64,{base64.b64encode(picture).decode()}"
            )
        page = self.browser.new_page()
        page.set_default_timeout(0)
        page.goto((HERE / "light.html").as_uri())
        result = page.evaluate(
            "(o) => render(o)",
            {
                "scene": scene, "w": size[0], "h": size[1], "frames": frames,
                "textures": textures, "exposure": exposure, "set": settings,
            },
        )  # fmt: skip
        page.close()
        data = base64.b64decode(result.split(",")[1])
        return Image.open(io.BytesIO(data)).convert("RGB")


def cover(studio: Studio, book: int) -> Image.Image:
    """The PDF takes 1912 of the 2040 px. The rest lies on the hinge of the book."""
    if book == 1:
        look = VIEW | {"AIM_X": ".236", "AIM_Y": ".10", "AIM_Z": ".102", "ZOOM": "3.55"}
        return studio.light("device", (2040, 2700), 180, MACHINE, look, 0.8)
    look = VIEW | {
        "AIM_X": "-1.566", "AIM_Y": "6.75", "AIM_Z": ".136", "ZOOM": "2.66",
        "RISE": ".94", "BELT": "1.", "BELTY": ".46", "FIRST": "2.98", "LEAVES": "8.",
        "OUTX": "-3.05",
    }  # fmt: skip
    return studio.light("apart", (2040, 2700), 180, MACHINE, look, 1.15)


def knob(studio: Studio, book: int, part: int) -> Image.Image:
    count = PARTS[book]
    angle = -120 + 240 / (count - 1) * (part - 1)
    look = KNOB | PLATE[book] | {"AT": f"{-math.radians(angle):.5f}"}
    prints = {"1": studio.print_of(dial(count, part), 1500, 1500)}
    return studio.light("dial", (1530, 2160), 180, prints, look, [0.86, 0.95][book - 1])


def key(studio: Studio, book: int, n: int | str | None) -> Image.Image:
    """The key of a chapter. With a number, only the place of the number."""
    look, size = KEY | GROUND[book], BAND
    text = number(n) if n else sheet("", 512, 512)
    if n:
        look, size = look | cut(BAND, NUMBER), NUMBER[2:]
    prints = {"1": studio.print_of(text, 512, 512)}
    return studio.light("cap", size, 190, prints, look, [0.8, 0.95][book - 1])


def banner(studio: Studio, phone: bool) -> Image.Image:
    """The machine for the banners of volume 1."""
    look = {"CAM_X": "-8.4", "CAM_Y": "8.8", "CAM_Z": "8.6"}
    look |= (
        {"ZOOM": "7.2", "AIM_X": "2.19", "AIM_Y": "0.", "AIM_Z": "2.14"}
        if phone
        else {"ZOOM": "10.", "AIM_X": "3.5", "AIM_Y": ".35", "AIM_Z": "3.44"}
    )
    size = PHONE if phone else (1896, 344)
    return studio.light("device", size, 190, MACHINE, look, 0.8)


def layer(studio: Studio, part: int, phone: bool) -> Image.Image:
    look = VIEW | {"ONLY": f"{LAYERS[part - 1]}.", "GROUND": "0x23252a"}
    look |= (
        {"ZOOM": "7.4", "AIM_X": "2.23", "AIM_Y": ".05", "AIM_Z": "1.97"}
        if phone
        else {"ZOOM": "10.", "AIM_X": "3.0", "AIM_Y": ".15", "AIM_Z": "2.6"}
    )
    size = PHONE if phone else (1896, 344)
    return studio.light("apart", size, 230, MACHINE, look, 1.35)


# The spine: height, text size, key size, ground, ink, key with its ink and side, words.
SPINE = {
    1: (
        110, 50, 66, "linear-gradient(90deg,#ff8a3f,#f4783a 55%,#d9713f)", "#1b1c20",
        "#1b1c20", "#fff", "#000", "۱", "LLM", "جلد اول",
    ),
    2: (
        190, 72, 98, "#1b1c20", "#fff", "#fff", "#1b1c20", "#c3c7cf", "۲",
        "مهندسی LLM", "جلد دوم",
    ),
}  # fmt: skip


def spine(studio: Studio, book: int) -> bytes:
    high, size, side, ground, ink, key_, face, edge, n, title, volume = SPINE[book]
    font = (FRONT / "Estedad-Variable.woff2").as_uri()
    html = (
        "<!doctype html><meta charset=utf-8><style>"
        f"@font-face{{font-family:Estedad;src:url({font});font-weight:100 900}}"
        "*{margin:0;box-sizing:border-box}"
        f"body{{height:{high}px;background:{ground};color:{ink};direction:rtl;"
        f"font:880 {size}px Estedad;display:flex;align-items:center;"
        f"gap:{size * 0.42}px;padding:0 44px 0 46px;white-space:nowrap}}"
        f"b{{display:grid;place-items:center;width:{side}px;height:{side * 1.04}px;"
        f"padding-bottom:{side * 0.12}px;border-radius:{side * 0.22}px;"
        f"background:{key_};color:{face};font-size:{size * 0.92}px;"
        f"box-shadow:inset 0 -{side * 0.12}px 0 {edge}}}"
        f"span{{font-size:{size * 0.82}px;font-weight:800}}"
        f"i{{margin-inline-start:auto;font:800 {size * 0.66}px Estedad}}</style>"
        f"<b>{n}</b>{title}<span>به زبان آدمیزاد</span><i>{volume}</i>"
    )
    return studio.print_of(html, 1200, high)


def flat(book: int) -> Image.Image:
    """The cover of the PDF: its words on the picture of images/art."""
    import pypdfium2

    if not PDF[book].exists():
        sys.exit(f"Build this file first: {PDF[book]}")
    art = Image.open(ART / f"cover-{book}.webp").convert("RGB").crop((0, 0, 1912, 2700))
    page = pypdfium2.PdfDocument(PDF[book])[0]
    # The PDF has the picture with less quality. Remove it and all that lies below it.
    objects = list(page.get_objects(max_depth=1))
    image = pypdfium2.raw.FPDF_PAGEOBJ_IMAGE
    last = max(i for i, item in enumerate(objects) if item.type == image)
    for item in objects[: last + 1]:
        page.remove_obj(item)
    scale = art.width / page.get_width()
    words = page.render(scale=scale, fill_color=(0, 0, 0, 0)).to_pil()
    art.paste(words, (0, 0), words)
    return art


def epub_cover(book: int) -> Image.Image:
    """The stamp comes from the build of the PDF. press/numbers.mjs compares it."""
    picture = flat(book)
    stamp = PRESS.parent / ".build" / PDF[book].parent.name / "cover.sha256"
    if stamp.stat().st_mtime > PDF[book].stat().st_mtime:
        sys.exit(f"The last build did not finish. Build this file again: {PDF[book]}")
    shutil.copyfile(stamp, ART / f"epub-cover-{book}.sha256")
    return picture


def front(book: int) -> bytes:
    """The cover of the PDF, and at the right the strip that lies on the hinge."""
    high, wide = 1692, 1278
    art = Image.open(ART / f"cover-{book}.webp").convert("RGB")
    cover_ = art.resize((wide, high), Image.LANCZOS)
    part = round(wide * 510 / 544)
    cover_.paste(flat(book).resize((part, high), Image.LANCZOS), (0, 0))
    out = io.BytesIO()
    cover_.save(out, "png")
    return out.getvalue()


def standing(studio: Studio, book: int, wide: bool) -> Image.Image:
    """A book on its ground: wide for the panel of a laptop, narrow for a phone."""
    look = (
        {"ZOOM": "7.3", "AIM_X": "1.40", "AIM_Y": "1.16"}
        if wide
        else {"ZOOM": "6.9", "AIM_Y": "1.13"}
    )
    look |= (
        {"GROUND": "0xffe3d2", "KEY": "1.2"}
        if book == 1
        else {"GROUND": "0x5a5d64", "KEY": "2.0", "TURN": ".42", "THICK": ".38"}
    )
    prints = {"1": front(book), "2": spine(studio, book)}
    size, frames = (1912, 840) if wide else (1240, 1080), [170, 210][book - 1]
    return studio.light("book", size, frames, prints, look, [1.2, 1.3][book - 1])


def jobs() -> dict[str, tuple]:
    """name: (folder, quality, function)."""
    out = {}
    for b in (1, 2):
        out[f"key-{b}"] = ART, 90, lambda s, b=b: key(s, b, None)
        out[f"numbers-{b}"] = ART, 90, lambda s, b=b: numbers(s, b)
        for p in range(1, PARTS[b] + 1):
            out[f"knob-{b}-{p}"] = ART, 84, lambda s, b=b, p=p: knob(s, b, p)
    for end, phone in (("", False), ("-phone", True)):
        out[f"banner{end}"] = FRONT, 88, lambda s, f=phone: banner(s, f)
        for p in range(1, PARTS[2] + 1):
            out[f"layer-{p}{end}"] = FRONT, 88, lambda s, p=p, f=phone: layer(s, p, f)
    for b in (1, 2):
        out[f"cover-{b}"] = ART, 90, lambda s, b=b: cover(s, b)
        out[f"epub-cover-{b}"] = ART, 95, lambda s, b=b: epub_cover(b)
        out[f"panel-{b}"] = FRONT, 90, lambda s, b=b: standing(s, b, wide=True)
        out[f"stand-{b}"] = FRONT, 90, lambda s, b=b: standing(s, b, wide=False)
    return out


def numbers(studio: Studio, book: int) -> Image.Image:
    """All numbers of a book on one sheet, in rows of six, and then its symbols."""
    faces, (w, h) = [*range(1, CHAPTERS[book] + 1), *EXTRA[book]], NUMBER[2:]
    out = Image.new("RGB", (COLUMNS * w, math.ceil(len(faces) / COLUMNS) * h))
    for i, face in enumerate(faces):
        out.paste(key(studio, book, face), (i % COLUMNS * w, i // COLUMNS * h))
    return out


def main(names: list[str]) -> None:
    if wrong := set(names) - set(jobs()):
        sys.exit(f"no such picture: {', '.join(sorted(wrong))}")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
        studio = Studio(browser)
        for name, (folder, quality, draw) in jobs().items():
            file = folder / f"{name}.webp"
            if name not in names if names else file.exists():
                continue
            draw(studio).save(file, quality=quality, method=6)
            print(f"{file.name}  {file.stat().st_size // 1024} KB", flush=True)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:])
