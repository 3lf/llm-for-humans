# /// script
# requires-python = ">=3.12"
# dependencies = ["pypdfium2==5.16.0", "numpy==2.5.5"]
# ///
"""Check the finished EPUBs of one book for mistakes that a reader sees.

    uv run press/check_epub.py basics
    uv run press/check_epub.py engineering

EPUBCheck finds only a lost picture. With the other mistakes a file is still valid.
The cover must look like page 1 of the reading PDF, so build the PDF first.
"""

import argparse
import io
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pypdfium2

TYPE = "{http://www.idpf.org/2007/ops}type"


def fields(bitmap: pypdfium2.PdfBitmap) -> np.ndarray:
    """The mean colours of 68 x 48 fields. The title of a cover fills many of them."""
    picture = bitmap.to_numpy()[..., :3]
    high, wide = picture.shape[0] // 68, picture.shape[1] // 48
    picture = picture[: 68 * high, : 48 * wide].reshape(68, high, 48, wide, 3)
    return picture.mean((1, 3))


def same_cover(jpeg: bytes, page: pypdfium2.PdfPage) -> bool:
    """A second JPEG file changes a field by 6 of 255, a lost title by about 200."""
    image = pypdfium2.PdfImage.new(pypdfium2.PdfDocument.new())
    image.load_jpeg(io.BytesIO(jpeg))
    cover = image.get_bitmap()
    scan = page.render(scale=cover.width / page.get_width())
    return np.abs(fields(cover) - fields(scan)).max() < 25


def visible(element: ElementTree.Element) -> Iterator[ElementTree.Element]:
    """This element and all elements in it, without the hidden ones."""
    if element.get("hidden") is None:
        yield element
        for child in element:
            yield from visible(child)


def check(file: Path, first: pypdfium2.PdfPage) -> list[str]:
    found, shown = [], set()
    with zipfile.ZipFile(file) as book:
        names = [name.removeprefix("EPUB/") for name in book.namelist()]
        package = ElementTree.fromstring(book.read("EPUB/book.opf"))
        pages = {
            name: ElementTree.fromstring(book.read(f"EPUB/{name}"))
            for name in names
            if name.endswith(".xhtml")
        }
        items = {item.get("id"): item for item in package.iterfind(".//{*}item")}
        covers = [
            item.get("href")
            for item in items.values()
            if item.get("properties") == "cover-image"
        ]
        if len(covers) != 1:
            return [f"{len(covers)} covers in the manifest"]
        if not same_cover(book.read(f"EPUB/{covers[0]}"), first):
            found.append("the cover does not look like page 1 of the PDF")
    spine = [
        items[ref.get("idref")].get("href")
        for ref in package.findall("{*}spine/{*}itemref")
        if ref.get("linear") != "no"
    ]
    if not spine:
        return [*found, "no pages in the reading order"]
    start = spine[0]
    if (
        "star.xhtml" not in pages
        or spine[-1] != "star.xhtml"
        or spine.count("star.xhtml") != 1
    ):
        found.append("the reading order must end with one project note")
    repository = package.findtext("{*}metadata/{*}relation")
    for name, page in pages.items():
        pictures = {image.get("src") for image in page.iterfind(".//{*}img")}
        shown |= pictures
        found += [f"{name}: no file for {src}" for src in pictures.difference(names)]
        if name == start and covers[0] not in pictures:
            found.append(f"the book starts with {name}, without the cover")
        if name == "star.xhtml":
            links = [a.get("href") for a in visible(page) if a.tag.endswith("}a")]
            if not repository or links != [repository] * 3:
                found.append(
                    "check the device, text and address links on the last page"
                )
            if pictures != {"images/star-device.png"}:
                found.append("check the device picture on the last page")
        elif "استار توی گیت‌هاب" in "".join(page.itertext()):
            found.append(f"{name}: the old project request is still in the book")
        for nav in page.iterfind(".//{*}nav"):
            if nav.get(TYPE) != "toc" and nav.get("hidden") is None:
                found.append(f"{name}: the nav {nav.get(TYPE)} is not hidden")
        for part in visible(page):
            if not part.tag.endswith(("}ol", "}ul")):
                continue
            links = ["".join(link.itertext()) for link in part.iterfind(".//{*}a")]
            if len(links) > 9 and all(text.strip().isdecimal() for text in links):
                found.append(f"{name}: a visible list of {len(links)} page numbers")
    images = {name for name in names if name.startswith("images/")}
    found += [f"no page shows {name}" for name in sorted(images - shown)]
    print(f"{file.name}: {len(pages)} pages, {len(images)} pictures")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("book", choices=["basics", "engineering"])
    dist = Path(__file__).resolve().parent / "dist"
    parser.add_argument("--dist", type=Path, default=dist, help="the finished files")
    options = parser.parse_args()
    (pdf,) = (options.dist / options.book).glob("llm-*.pdf")
    files = sorted((options.dist / "epub").glob(f"{pdf.stem}*.epub"))
    problems = [] if files else [f"no EPUB for {pdf.name}"]
    with pypdfium2.PdfDocument(pdf) as document:
        for epub in files:
            problems += [f"{epub.name}: {text}" for text in check(epub, document[0])]
    print(*problems, f"{len(problems)} problem(s)", sep="\n")
    sys.exit(1 if problems else 0)
