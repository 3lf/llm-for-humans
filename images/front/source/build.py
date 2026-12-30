"""Draw the pictures of the front page and of the first screen of both volumes.

    cd engineering/code
    uv run --group pictures python ../../images/front/source/build.py

Update BOOKS in design.html for new text or page counts. Then run this script.
The script prints design dimensions in CSS pixels. The front page sets the
two title widths as percentages. Each pair of links below uses equal pixel widths.
On the volume pages, the pictures use a percentage of the full width.
The suffix "-phone" identifies a picture for a small screen.

panel-1, panel-2, stand-1 and stand-2 are the books. They come from the scene "book" in
images/scenes, with the covers of the PDFs as their texture. banner and layer-1 to
layer-8 are for the banners of the parts, which images/ui/build.py draws.
"""

import base64
import hashlib
import sys
from pathlib import Path

from playwright.sync_api import Browser, Page, sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
FLAGS = ["--allow-file-access-from-files", "--disable-gpu"]
TO_WEBP = """async ([url, quality]) => {
  const image = new Image(); image.src = url; await image.decode();
  const canvas = new OffscreenCanvas(image.width, image.height);
  canvas.getContext('2d').drawImage(image, 0, 0);
  const blob = await canvas.convertToBlob({ type: 'image/webp', quality });
  const reader = new FileReader();
  return new Promise((done) => {
    reader.onload = () => done(reader.result.split(',')[1]);
    reader.readAsDataURL(blob);
  });
}"""


def browser_path() -> str | None:
    """Use an installed Chromium when the exact Playwright build is missing."""
    cache = Path.home() / "Library/Caches/ms-playwright"
    found = sorted(cache.glob("chromium-*/chrome-mac*/*.app/Contents/MacOS/*"))
    return str(found[-1]) if found else None


def webp(page: Page, png: bytes, quality: float) -> bytes:
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return base64.b64decode(page.evaluate(TO_WEBP, [url, quality]))


def draw(browser: Browser, *, front: bool) -> None:
    """Keep the small keys sharp at 3x. The wide book pages use 2x."""
    page = browser.new_page(
        viewport={"width": 1012, "height": 1300}, device_scale_factor=3 if front else 2
    )
    page.on("pageerror", lambda error: sys.exit(f"design.html: {error}"))
    page.goto((HERE / "design.html").as_uri())
    split, count = page.evaluate("[design.frontCount, design.count]")
    indices = range(split) if front else range(split, count)
    for n in indices:
        parts = page.evaluate("(n) => design.show(n)", n)
        wide = page.evaluate("document.querySelector('#stage').offsetWidth")
        for file, x, y, w, h in parts:
            png = page.screenshot(
                clip={"x": x, "y": y, "width": w, "height": h}, omit_background=True
            )
            data = webp(page, png, 0.92)
            (OUT / f"{file}.webp").write_bytes(data)
            width = f"{w}px" if front else f"{99.9 * w / wide:.2f}%"
            print(f"{file}.webp  {w}x{h}  {width}  {len(data) // 1024} KB")
    page.close()


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
        draw(browser, front=True)
        draw(browser, front=False)
        browser.close()
    # press/numbers.mjs finds a design that changed after the last run.
    stamp = hashlib.sha256((HERE / "design.html").read_bytes()).hexdigest()
    (HERE / "design.sha256").write_text(stamp + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
