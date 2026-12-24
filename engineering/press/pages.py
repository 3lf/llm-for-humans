# Renders PDF pages to PNG and prints facts about the file.
# Usage: uv run --no-project --with pypdfium2 --with pillow python pages.py FILE.pdf OUT_DIR [scale]
import sys, pathlib
import pypdfium2 as pdfium
from PIL import Image

pdf_path, out_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
out_dir.mkdir(parents=True, exist_ok=True)
for old in out_dir.glob("p*.png"):
    old.unlink()
pdf = pdfium.PdfDocument(pdf_path)
images = []
for i, page in enumerate(pdf):
    image = page.render(scale=scale).to_pil()
    image.save(out_dir / f"p{i + 1:02d}.png")
    images.append(image)
    if "--text" in sys.argv:
        print(f"--- page {i + 1}\n{page.get_textpage().get_text_range()[:900]}")
w, h = images[0].size
cols = 4
rows = -(-len(images) // cols)
sheet = Image.new("RGB", (cols * w // 2, rows * h // 2), "white")
for i, image in enumerate(images):
    sheet.paste(image.resize((w // 2, h // 2)), ((i % cols) * w // 2, (i // cols) * h // 2))
sheet.save(out_dir / "sheet.png")
print(len(images), "pages", w, h)
print("outline:", [(b.level, b.get_title() if hasattr(b, "get_title") else b.title) for b in pdf.get_toc()][:12])
