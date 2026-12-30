"""Draw the pictures of the front page and of the first screen of both volumes.

    cd engineering/code
    uv run --group pictures python ../../images/front/source/build.py

Change a text or a page count in BOOKS in design.html, then run this for some seconds.
A picture is cut into parts, so that every button on GitHub is a real link. The command
prints the width of each part in percent: the README files need the same numbers.
Files with "-phone" are for small screens.

panel-1, panel-2, stand-1 and stand-2 are the books. They come from the scene "book" in
images/scenes, with the covers of the PDFs as their texture. banner and layer-1 to
layer-8 are for the banners of the parts, which images/ui/build.py draws.
"""

import base64
import hashlib
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
FLAGS = ["--allow-file-access-from-files", "--disable-gpu"]
# A transparent strip. The README files use it with a very high density to hide a
# picture on the other screen size.
EMPTY = "UklGRhoAAABXRUJQVlA4TA0AAAAvQ8MHEAcQERGIiP4HAA=="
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


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
        page = browser.new_page(
            viewport={"width": 1012, "height": 1300}, device_scale_factor=2
        )
        page.on("pageerror", lambda error: sys.exit(f"design.html: {error}"))
        page.goto((HERE / "design.html").as_uri())
        for n in range(page.evaluate("design.count")):
            parts = page.evaluate("(n) => design.show(n)", n)
            wide = page.evaluate("document.querySelector('#stage').offsetWidth")
            for file, x, y, w, h in parts:
                clip = {"x": x, "y": y, "width": w, "height": h}
                png = page.screenshot(clip=clip, omit_background=True)
                data = webp(page, png, 0.92)
                (OUT / f"{file}.webp").write_bytes(data)
                share = 99.9 * w / wide
                print(f"{file}.webp  {w}x{h}  {share:.2f}%  {len(data) // 1024} KB")
        (OUT / "empty.webp").write_bytes(base64.b64decode(EMPTY))
        browser.close()
    # press/numbers.mjs finds a design that changed after the last run.
    stamp = hashlib.sha256((HERE / "design.html").read_bytes()).hexdigest()
    (HERE / "design.sha256").write_text(stamp + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
