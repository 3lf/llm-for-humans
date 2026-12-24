"""Render figures and check their layout.

    cd code
    uv run --group figures python ../figures/render.py           # every figure
    uv run --group figures python ../figures/render.py ch05      # one chapter

The check reports text that leaves the canvas and texts that
touch each other, their box border, or a line.
"""

import importlib
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "src"), str(HERE.parent / "code")]

from figlib import FIGURES, OUT  # noqa: E402

FONTS = [
    ("Vazirmatn", "Vazirmatn-Variable.woff2", "100 900"),
    ("JetBrains Mono", "JetBrainsMono-Regular.woff2", "400"),
    ("JetBrains Mono", "JetBrainsMono-Bold.woff2", "700"),
]
CSS = "".join(
    f"@font-face{{font-family:'{name}';font-weight:{weight};"
    f"src:url('{(HERE / 'fonts' / file).as_uri()}')}}"
    for name, file, weight in FONTS
)
CHECK = """() => {
  const svg = document.querySelector('svg'), out = [];
  const area = svg.getBoundingClientRect();
  const texts = [...svg.querySelectorAll('text:not(.halo)')].map(t => {
    const b = t.getBoundingClientRect(), pad = b.height * 0.22;
    return {s: t.textContent, l: b.left, r: b.right, t: b.top + pad, b: b.bottom - pad};
  });
  for (const a of texts)
    if (a.l < area.left + 4 || a.r > area.right - 4
        || a.t < area.top || a.b > area.bottom)
      out.push('outside canvas: ' + a.s);
  texts.forEach((a, i) => texts.slice(i + 1).forEach(b => {
    if (a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b)
      out.push('overlap: ' + a.s + ' <> ' + b.s);
  }));
  for (const a of texts) for (const r of svg.querySelectorAll('rect')) {
    const b = r.getBoundingClientRect(), cx = (a.l + a.r) / 2, cy = (a.t + a.b) / 2;
    if (b.width > area.width - 2) continue;
    const inside = cx > b.left && cx < b.right && cy > b.top && cy < b.bottom;
    if (inside && b.width > 40 && (a.l < b.left || a.r > b.right))
      out.push('wider than its box: ' + a.s);
  }
  for (const a of texts) for (const e of svg.querySelectorAll('rect, polygon')) {
    const b = e.getBoundingClientRect();
    if (b.width > area.width - 2 || e.getAttribute('fill') === 'none') continue;
    const meets = a.l < b.right && b.left < a.r && a.t < b.bottom && b.top < a.b;
    const holds = a.l >= b.left - 1 && a.r <= b.right + 1
      && a.t >= b.top && a.b <= b.bottom;
    if (meets && !holds) out.push('on the edge of a shape: ' + a.s);
  }
  const lines = [...svg.querySelectorAll('polyline, line:not(pattern line)')]
    .filter(l => l.getAttribute('stroke') !== '#e8edf3');
  const m = svg.getScreenCTM();
  for (const l of lines) {
    const n = l.getTotalLength();
    for (let d = 0; d <= n; d += 4) {
      const p = l.getPointAtLength(d), x = p.x * m.a + m.e, y = p.y * m.d + m.f;
      for (const a of texts)
        if (x > a.l && x < a.r && y > a.t && y < a.b) out.push('line crosses: ' + a.s);
    }
  }
  return [...new Set(out)];
}"""


# Paint on the CPU in full pieces: the same figure then always gives the same pixels.
FLAGS = ["--disable-gpu", "--disable-partial-raster", "--disable-lcd-text"]


def browser_path() -> str | None:
    """Use an installed Chromium when the exact Playwright build is missing."""
    cache = Path.home() / "Library/Caches/ms-playwright"
    found = sorted(cache.glob("chromium-*/chrome-mac*/*.app/Contents/MacOS/*"))
    return str(found[-1]) if found else None


def stable_screenshot(page) -> bytes:
    """Take screenshots until two in a row are identical."""
    last = page.screenshot()
    for _ in range(20):  # a busy computer needs more time to paint
        page.wait_for_timeout(100)
        image = page.screenshot()
        if image == last:
            return image
        last = image
    raise RuntimeError("the screenshot does not become stable")


def main(prefix: str = "") -> int:
    for file in sorted((HERE / "src").glob("ch*.py")):
        if file.stem.startswith(prefix[:4]) or not prefix:
            importlib.import_module(file.stem)
    problems = 0
    # A file, so that the fonts can load. The name is unique: renders run in parallel.
    html = OUT / f".render-{os.getpid()}.html"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
            for name, draw in FIGURES.items():
                if not name.startswith(prefix):
                    continue
                fig = draw()
                svg = fig.svg()
                (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
                # A reused page that changes its size can give a tiled screenshot.
                page = browser.new_page(
                    device_scale_factor=2,
                    viewport={"width": fig.width, "height": fig.height},
                )
                html.write_text(
                    f"<style>{CSS}body{{margin:0}}svg{{display:block}}</style>{svg}",
                    encoding="utf-8",
                )
                page.goto(html.as_uri())
                page.evaluate("document.fonts.ready")
                if not page.evaluate("document.fonts.check('18px Vazirmatn', 'س')"):
                    raise RuntimeError("the book font did not load")
                (OUT / f"{name}.png").write_bytes(stable_screenshot(page))
                issues = page.evaluate(CHECK)
                page.close()
                problems += len(issues)
                print(f"{name}: {'ok' if not issues else ''}")
                for issue in issues:
                    print("   ", issue)
            browser.close()
    finally:
        html.unlink(missing_ok=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
