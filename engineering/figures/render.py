"""Render figures and check their layout.

    cd engineering/code
    uv run --group figures python ../figures/render.py              # this book
    uv run --group figures python ../figures/render.py ch05         # one chapter
    uv run --group figures python ../figures/render.py --basics     # the practical book
    uv run --group figures python ../figures/render.py --basics vis-07 vis-08
    FIGURE_THEME=paper uv run ... --out some/folder                 # white, for paper

The check reports text that leaves the canvas, texts that touch each other, their box
border, an icon or a line, and connectors that run through a box.
"""

import argparse
import io
import os
import sys
from pathlib import Path

import drawn
from drawn import HERE, ROOT
from PIL import Image
from playwright.sync_api import sync_playwright

FONTS = [
    ("Vazirmatn", "Vazirmatn-Variable.woff2", "100 900"),
    ("JetBrains Mono", "JetBrainsMono-Regular.woff2", "400"),
    ("JetBrains Mono", "JetBrainsMono-Bold.woff2", "700"),
]
ESTEDAD = ROOT / "images/front/source/Estedad-Variable.woff2"
CSS = (
    "".join(
        f"@font-face{{font-family:'{name}';font-weight:{weight};"
        f"src:url('{(HERE / 'fonts' / file).as_uri()}')}}"
        for name, file, weight in FONTS
    )
    + "@font-face{font-family:Estedad;font-weight:100 900;"
    + f"src:url('{ESTEDAD.as_uri()}')}}"
)
# Python does not know the width of a text, so the browser finishes two shapes.
LAYOUT = """() => {
  for (const g of document.querySelectorAll('g.pair')) {
    const texts = [...g.querySelectorAll('text')], icon = g.querySelector('.icon');
    const width = Math.max(...texts.map(t => t.getBBox().width));
    const size = +g.dataset.icon, cx = +g.dataset.cx;
    const all = width + +g.dataset.gap + size;
    for (const t of texts) t.setAttribute('x', cx - all / 2 + width / 2);
    const rest = icon.getAttribute('transform').replace(/^translate\\(\\S+ /, '');
    icon.setAttribute('transform', `translate(${cx + all / 2 - size} ${rest}`);
  }
  for (const g of document.querySelectorAll('g.chip')) {
    const box = g.querySelector('text').getBBox(), rect = g.querySelector('rect');
    const width = box.width + 2 * g.dataset.pad;
    rect.setAttribute('x', box.x + box.width / 2 - width / 2);
    rect.setAttribute('width', width);
  }
}"""
CHECK = """(grid) => {
  const svg = document.querySelector('svg'), out = [];
  const area = svg.getBoundingClientRect();
  const box = e => e.getBoundingClientRect();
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
  for (const a of texts) for (const i of svg.querySelectorAll('.icon')) {
    const b = box(i);
    if (a.l < b.right && b.left < a.r && a.t < b.bottom - 3 && b.top + 3 < a.b)
      out.push('touches an icon: ' + a.s);
  }
  for (const a of texts) for (const r of svg.querySelectorAll('rect:not(.panel)')) {
    const b = r.getBoundingClientRect(), cx = (a.l + a.r) / 2, cy = (a.t + a.b) / 2;
    if (b.width > area.width - 2) continue;
    const inside = cx > b.left && cx < b.right && cy > b.top && cy < b.bottom;
    if (inside && b.width > 40 && (a.l < b.left || a.r > b.right))
      out.push('wider than its box: ' + a.s);
  }
  for (const a of texts)
    for (const e of svg.querySelectorAll('rect:not(.panel), polygon:not(.art)')) {
    const b = e.getBoundingClientRect();
    if (b.width > area.width - 2 || e.getAttribute('fill') === 'none') continue;
    const meets = a.l < b.right && b.left < a.r && a.t < b.bottom && b.top < a.b;
    const holds = a.l >= b.left - 1 && a.r <= b.right + 1
      && a.t >= b.top && a.b <= b.bottom;
    if (meets && !holds) out.push('on the edge of a shape: ' + a.s);
  }
  const lines = [...svg.querySelectorAll('polyline, line:not(pattern line), .link')]
    .filter(l => l.getAttribute('stroke') !== grid);
  const m = svg.getScreenCTM();
  for (const l of lines) {
    const n = l.getTotalLength();
    for (let d = 0; d <= n; d += 4) {
      const p = l.getPointAtLength(d), x = p.x * m.a + m.e, y = p.y * m.d + m.f;
      for (const a of texts)
        if (x > a.l && x < a.r && y > a.t && y < a.b) out.push('line crosses: ' + a.s);
    }
  }
  const boxes = [...svg.querySelectorAll('rect:not(.panel):not(.hatch)')].map(box)
    .filter(b => b.width < area.width - 4 && b.width > 30 && b.height > 30);
  svg.querySelectorAll('.link').forEach(l => {
    const n = l.getTotalLength();
    for (let d = 14; d < n - 14; d += 5) {
      const p = l.getPointAtLength(d), x = p.x * m.a + m.e, y = p.y * m.d + m.f;
      for (const b of boxes)
        if (x > b.left + 4 && x < b.right - 4 && y > b.top + 4 && y < b.bottom - 4)
          out.push('a connector runs through a box at '
            + `${Math.round(x)},${Math.round(y)}`);
    }
  });
  return [...new Set(out)].slice(0, 12);
}"""

# Paint on the CPU in full pieces: the same figure then always gives the same pixels.
# On Linux, full hinting rounds each letter width and leaves uneven gaps in words.
FLAGS = [
    "--disable-gpu",
    "--disable-partial-raster",
    "--disable-lcd-text",
    "--font-render-hinting=slight",
]


def browser_path() -> str | None:
    """Use an installed Chromium when the exact Playwright build is missing."""
    cache = Path.home() / "Library/Caches/ms-playwright"
    found = sorted(cache.glob("chromium-*/chrome-mac*/*.app/Contents/MacOS/*"))
    return str(found[-1]) if found else None


def stable_screenshot(page) -> bytes:
    """Take screenshots until two in a row are identical."""
    last = page.screenshot(omit_background=True)
    for _ in range(20):  # a busy computer needs more time to paint
        page.wait_for_timeout(100)
        image = page.screenshot(omit_background=True)
        if image == last:
            return image
        last = image
    raise RuntimeError("the screenshot does not become stable")


def webp(png: bytes) -> bytes:
    """Lossless. The encoder of the browser needs five times the space for it."""
    out = io.BytesIO()
    Image.open(io.BytesIO(png)).save(out, "webp", lossless=True, quality=100, method=6)
    return out.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="chapters or figures: ch05, vis-07")
    parser.add_argument("--basics", action="store_true", help="the practical book")
    parser.add_argument("--out", type=Path, help="another folder for the pictures")
    options = parser.parse_args()
    if os.environ.get("FIGURE_THEME", "screen") != "screen" and not options.out:
        parser.error("this FIGURE_THEME needs --out: GitHub shows only screen")
    out = options.out or (ROOT / "images" if options.basics else HERE)
    out.mkdir(parents=True, exist_ok=True)
    figures = drawn.load_figures(options.basics)
    from theme import GRID  # after load_figures, which chooses the book

    if missing := [
        n for n in options.names if not any(f.startswith(n) for f in figures)
    ]:
        sys.exit(f"no such figure: {missing}")
    problems = 0
    # A file, so that the fonts can load. The name is unique: renders run in parallel.
    html = HERE / f".render-{os.getpid()}.html"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_path(), args=FLAGS)
            for name, draw in figures.items():
                if options.names and not name.startswith(tuple(options.names)):
                    continue
                fig = draw()
                svg = fig.svg()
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
                page.evaluate("Promise.all([...document.fonts].map((f) => f.load()))")
                page.evaluate(LAYOUT)
                data = webp(stable_screenshot(page))
                (out / f"{name}.webp").write_bytes(data)
                if not options.out:
                    drawn.write(name, svg, data)
                issues = page.evaluate(CHECK, GRID)
                page.close()
                problems += len(issues)
                print(f"{name}: {len(data) // 1024} KB {'ok' if not issues else ''}")
                for issue in issues:
                    print("   ", issue)
            browser.close()
    finally:
        html.unlink(missing_ok=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
