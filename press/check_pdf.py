# /// script
# requires-python = ">=3.12"
# dependencies = ["pikepdf==10.19.0", "pypdfium2==5.16.0", "numpy==2.5.5"]
# ///
"""Check the finished PDFs of one book: one for the screen and one for paper.

    uv run press/check_pdf.py basics
    uv run press/check_pdf.py engineering --version v2.0.0

It opens every page, so a book needs a minute.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pikepdf
import pypdfium2
from check_epub import same_cover

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engineering/code"))

from llmeng.book import read_book, snippet_ranges

ROOT = Path(__file__).resolve().parent.parent
FONTS = ("Vazirmatn", "Estedad", "JetBrainsMono", "KaTeX", "Sahel")
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
TO_FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
PART = re.compile(r"بخش [۰-۹]+: ")
FOOT = 0.09  # the part of a page with its number
HOME = "https://github.com/3lf/llm-for-humans"


# A link to this computer, or into a private copy of the project.
WRONG_LINK = re.compile(
    r"localhost|127\.0\.0\.1|^file:|github\.com/3lf/(?!(llm|design-patterns)-for-humans\b)"
)


def fonts_of(pdf: pikepdf.Pdf) -> dict[str, int]:
    """The name of each font and its first page. A font without a name is Type 3."""
    names = {}
    for number, page in enumerate(pdf.pages, 1):
        for font in page.resources.get("/Font", {}).values():
            names.setdefault(
                str(font.get("/BaseFont", "Type 3")).split("+")[-1], number
            )
    return names


def links_of(pdf: pikepdf.Pdf) -> tuple[set[str], set[int]]:
    links, footers = set(), set()
    for n, page in enumerate(pdf.pages, 1):
        for note in page.get("/Annots", []):
            if "/A" not in note or "/URI" not in note.A:
                continue
            url = str(note.A.URI)
            links.add(url)
            if (
                n < len(pdf.pages)
                and url == HOME
                and max(note.Rect[1], note.Rect[3]) < float(page.mediabox[3]) * FOOT
            ):
                footers.add(n)
    return links, footers


def closing_links(page: pikepdf.Page) -> bool:
    """The device, Persian request and address must all link to the project."""
    areas = set()
    for note in page.get("/Annots", []):
        if str(note.get("/A", {}).get("/URI", "")) != HOME:
            continue
        middle = float(note.Rect[1] + note.Rect[3]) / (2 * float(page.mediabox[3]))
        areas.add("device" if middle > 0.6 else "address" if middle < 0.2 else "text")
    return areas == {"device", "text", "address"}


def check_sources(sha: str, paths: set[str]) -> list[str]:
    """Check the files behind the links. A release tag does not exist yet."""
    if not re.fullmatch("[a-f0-9]{40}", sha):
        return ["Set GITHUB_SHA to the full commit ID."]

    def git(*args: str) -> set[str]:
        out = subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.PIPE, text=True
        )
        return set(out.split("\0"))

    try:
        names = git("ls-tree", "-rtz", "--name-only", sha)
        changed = git("diff", "--name-only", "-z", sha, "--")
    except (OSError, subprocess.CalledProcessError):
        return [f"Git could not check the source files at {sha}."]
    errors = [f"missing at {sha}: {p}" for p in sorted(paths - names)]
    errors += [f"differs from {sha}: {p}" for p in sorted(paths & names & changed)]
    return errors


def snippet_links(files: dict[Path, str]) -> set[str]:
    """Locate each example without a separate file. Use the source line numbers."""
    return {
        f"{file.relative_to(ROOT).as_posix()}?plain=1#L{first}-L{last}"
        for file, text in files.items()
        for first, last in snippet_ranges(text)
    }


def check_links(
    links: set[str], book: str, version: str | None, snippets: set[str]
) -> list[str]:
    # A private preview can link to its source files only at the commit of this build.
    repo, sha = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_SHA")
    project = f"https://github.com/{repo}" if repo and not version else HOME
    revision = version or sha or "main"
    blob, tree = (f"{project}/{kind}/{revision}" for kind in ("blob", "tree"))
    missing = {tree, f"{blob}/{book}/README.md"} - links
    errors = [f"missing source link: {url}" for url in missing]
    actual = {
        url.removeprefix(f"{blob}/")
        for url in links
        if url.startswith(f"{blob}/") and "?plain=1#" in url
    }
    errors += [f"missing code link: {path}" for path in sorted(snippets - actual)]
    errors += [f"unexpected code link: {path}" for path in sorted(actual - snippets)]
    paths = set()
    for url in links:
        if url == tree:
            continue
        if url.startswith((blob + "/", tree + "/")):
            target = url.removeprefix(blob).removeprefix(tree)
            paths.add(unquote(urlsplit(target).path).strip("/"))
            continue
        if WRONG_LINK.search(url) or url.startswith((HOME + "/blob/", HOME + "/tree/")):
            errors.append(f"link: {url}")
    if sha:
        errors += check_sources(sha, paths)
    return errors


def words_of(text: str) -> Counter:
    """Persian words without half spaces and vowel signs: an engine can drop these."""
    return Counter(re.findall("[آ-ی]{2,}", re.sub("[\u200c\u064b-\u0652]", "", text)))


def check_headings(document: pypdfium2.PdfDocument) -> list[str]:
    """Look for each title near its bookmark. The body can repeat the same words."""
    matched, total = Counter(), Counter()
    in_part = False
    for entry in document.get_toc():
        if entry.level == 0:
            in_part = bool(PART.match(entry.get_title()))
            continue
        # A section in the introduction is one level higher than a section in a part.
        level = entry.level if in_part else entry.level + 1
        if level not in (1, 2):
            continue
        dest = entry.get_dest()
        if dest is None or dest.get_index() is None:
            return [f"no page for {entry.get_title()}"]
        page = document[dest.get_index()]
        width, height = page.get_size()
        # PDF coordinates start at the foot of the page. A chapter starts on the right.
        if level == 1:
            area = (width * 0.4, height - 224, width - 27, height)
        else:
            _, position = dest.get_view()
            if len(position) < 2:
                page.close()
                return [f"no position for {entry.get_title()}"]
            top = position[1]
            area = (32, top - 73, width - 27, top + 12)
        text = words_of(page.get_textpage().get_text_bounded(*area))
        page.close()
        title = re.sub(r"^(فصل|پیوست) [۰-۹]+: ", "", entry.get_title())
        expected = words_of(title)
        total[level] += expected.total()
        matched[level] += (text & expected).total()
    return [
        f"PDFium finds {matched[level]} of {total[level]} words in {name} titles"
        for level, name in ((1, "chapter"), (2, "section"))
        if not total[level] or matched[level] < 0.96 * total[level]
    ]


def look_at_pages(
    document: pypdfium2.PdfDocument,
    paper: bool,
    parts: int,
    source: Counter,
    footers: set[int],
    cover: bytes,
) -> list[str]:
    """Check the cover, page numbers, words and white pages inside the print edition."""
    found, without, words = check_headings(document), [], Counter()
    for number, page in enumerate(document, 1):
        image = page.render(scale=0.5).to_numpy()
        if (image == image[0, 0]).all():
            found.append(f"page {number} is empty")
        corners = image[[1, 1, -2, -2], [1, -2, 1, -2]]
        if number == 1 and not same_cover(cover, page):
            found.append("page 1 does not match the colour cover of this volume")
        if paper and number > 1 and (corners < 248).any():
            found.append(f"page {number} is not white")
        width, height = page.get_size()
        letters = page.get_textpage()
        page_words = words_of(letters.get_text_range())
        if number == len(document) and page_words["استار"] != 1:
            found.append("the last page must have one project request")
        words += page_words
        foot = letters.get_text_bounded(0, 0, width, FOOT * height)
        seen = [text.translate(DIGITS) for text in re.findall("[۰-۹]+", foot)]
        if not {str(number), str(number)[::-1]} & set(seen):
            without.append(number)
        page.close()
    if len(without) != parts + 2 or not {1, len(document)} <= set(without):
        found.append(f"{len(without)} pages without a number: {without[:15]}")
    bad_footers = sorted((set(range(1, len(document) + 1)) - set(without)) ^ footers)
    if bad_footers:
        found.append(f"project link and page number do not match: {bad_footers[:15]}")
    # A broken letter or the «لا» ligature can pass the check for the whole book.
    for word in ("توکن", "لازم"):
        if words[word] < 0.9 * source[word]:
            found.append(
                f"PDFium finds only {words[word]} of {source[word]} uses of {word}"
            )
    share = (source & words).total() / source.total()
    if share < 0.96:
        found.append(f"a search in Chrome finds only {share:.0%} of the words")
    return found


def check_map(file: Path, pdf: pikepdf.Pdf, quality: str) -> list[str]:
    """Match a local build to the printed numbers, the private map and its PDF."""
    manifest = file.with_name("manifest.json")
    if not manifest.is_file():
        return []  # A standalone public PDF has no private build data.
    output = json.loads(manifest.read_text("utf-8"))["outputs"][quality]
    entry = output.get("sourceMap")
    if not entry:
        return ["no source map in the build manifest"]
    raw = file.with_name(entry["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        return ["the source map changed after the build"]
    mapping = json.loads(raw)
    if mapping["pdfSha256"] != hashlib.sha256(file.read_bytes()).hexdigest():
        return ["the source map belongs to another PDF"]
    # The cover counts as page one even though it has no footer.
    expected = [str(i).translate(TO_FA) for i in range(1, len(pdf.pages) + 1)]
    if mapping["pageLabels"] != expected or [p.label for p in pdf.pages] != expected:
        return ["the PDF labels or source map disagree with the printed numbers"]
    return []


def check(book: str, version: str | None) -> list[str]:
    files = read_book(ROOT / book)
    snippets = snippet_links(files)
    readme = "\n".join(files.values())
    chapters = len(
        re.findall(
            r"^<p align=\"center\"><sub>(?:فصل|پیوست) [۰-۹]+ از", readme, re.MULTILINE
        )
    )
    stated = int(re.search(r"([۰-۹]+) صفحه", readme)[1].translate(DIGITS))
    built = (ROOT / "press/.build" / book / "book.md").read_text("utf-8")
    source = words_of(re.sub(r"<!--.*?-->|<[^>]+>", "", built, flags=re.DOTALL))
    volume = {"basics": 1, "engineering": 2}[book]
    cover = (ROOT / "images/art" / f"cover-{volume}.jpg").read_bytes()
    errors, lengths = [], []
    for folder in (book, f"{book}-print"):
        (file,) = (ROOT / "press/dist" / folder).glob("llm-*.pdf")
        with pikepdf.open(file) as pdf:
            pages, title = len(pdf.pages), str(pdf.docinfo.get("/Title", ""))
            links, footers = links_of(pdf)
            fonts = fonts_of(pdf)
            quality = "print" if folder.endswith("-print") else "high"
            map_errors = check_map(file, pdf, quality)
            with pdf.open_outline() as outline:
                parts = [part for part in outline.root if PART.match(part.title)]
                listed = sum(len(part.children) for part in parts)
            tests = [
                (
                    pdf.is_linearized and pdf.check_linearization(),
                    "qpdf could not verify the index for fast web view",
                ),
                ("/StructTreeRoot" in pdf.Root, "no tags for a screen reader"),
                (closing_links(pdf.pages[-1]), "missing links on the last page"),
                (not version or version in title, f"no {version} in: {title}"),
                (all(part.children for part in parts), "a part has no chapters"),
                (
                    listed == chapters,
                    f"{listed} of {chapters} chapters in the bookmarks",
                ),
                (pages == stated, f"{pages} pages, the README says {stated}"),
            ]
        lengths.append(pages)
        found = map_errors + [text for good, text in tests if not good]
        found += [
            f"page {n} has a font that is not ours: {name}"
            for name, n in fonts.items()
            if not name.startswith(FONTS)
        ]
        found += check_links(links, book, version, snippets)
        with pypdfium2.PdfDocument(file) as document:
            found += look_at_pages(
                document, folder.endswith("-print"), len(parts), source, footers, cover
            )
        print(
            f"{file.name}: {pages} pages, {file.stat().st_size / 1e6:.1f} MB,"
            f" {len(links)} links, {len(fonts)} fonts"
        )
        errors += [f"{file.name}: {text}" for text in found]
    if len(set(lengths)) > 1:
        errors.append(f"the two editions have {lengths} pages")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("book", choices=["basics", "engineering"])
    parser.add_argument("--version", help="the version that the title must have")
    options = parser.parse_args()
    problems = check(options.book, options.version)
    print(*problems, f"{len(problems)} problem(s)", sep="\n")
    sys.exit(1 if problems else 0)
