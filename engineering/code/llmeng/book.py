"""Chapter boundaries, code blocks and links in the book."""

import re
from collections.abc import Iterator
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

FENCE = re.compile(
    r"^(?:<!-- (src|out): (\S+) -->\n+)?```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
CODE = re.compile(r"^```.*?^```$", re.MULTILINE | re.DOTALL)


def read_book(folder: Path) -> dict[Path, str]:
    """Read the introduction and the parts in order. Keep the original lines."""
    introduction = folder / "README.md"
    pages = {introduction: introduction.read_text(encoding="utf-8")}
    # A missing last part leaves no gap in the numbers. Check the contents too.
    links = re.findall(r'href="(part-[0-9]+\.md)#', CODE.sub("", pages[introduction]))
    parts = set(folder.glob("part-*.md")) | {folder / name for name in links}
    for number, part in enumerate(sorted(parts), 1):
        if part.name != f"part-{number:02}.md":
            raise ValueError(f"Expected part-{number:02}.md, found {part}")
        pages[part] = part.read_text(encoding="utf-8")
    return pages


PRICE_HEADER = "| مدل | ورودی | خروجی | پنجره |"
REVIEW_MARKER = re.compile(r"<!-- volatile-data-reviewed: (\d{4})-(\d{2}) -->")


def table_rows(text: str, header: str) -> list[list[str]]:
    """Read one table of prices. Keep the links and markup for the format checks."""
    _, *after = text.split(f"\n{header}\n")
    if len(after) != 1:
        raise ValueError(f"{len(after)} tables with the header {header}")
    rows = after[0].split("\n\n", 1)[0].splitlines()[1:]
    return [[cell.strip() for cell in row.strip("| ").split("|")] for row in rows]


def review_month(text: str) -> tuple[int, int]:
    """Read the year and month of the last full check of the tables."""
    ((year, month),) = REVIEW_MARKER.findall(text)
    return int(year), int(month)


def review_age(text: str, today: date) -> int:
    """Count calendar months since the review."""
    year, month = review_month(text)
    return (today.year - year) * 12 + today.month - month


def snippet_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Give the line numbers of examples without a separate file in the PDF."""
    lines = text.splitlines()
    web_only = False
    for i, line in enumerate(lines):
        if line == "<!-- web-only:start -->":
            web_only = True
        if line == "<!-- web-only:end -->":
            web_only = False
        if web_only or line not in ("```python", "```bash", "```json", "```powershell"):
            continue
        # A blank line between a source marker and the code is not a paragraph.
        previous = i - 1
        while previous >= 0 and not lines[previous].strip():
            previous -= 1
        if previous >= 0 and re.fullmatch(
            r"<!-- src: [\w./-]+\.py(#[\w-]+)? -->", lines[previous], re.ASCII
        ):
            continue
        yield i + 2, lines.index("```", i + 1)


class BookHTML(HTMLParser):
    """Collect links and local figures outside code blocks."""

    def __init__(self, text: str):
        super().__init__()
        self.links: list[tuple[int, str]] = []
        self.figures: list[tuple[int, str, str]] = []
        self.feed(CODE.sub(lambda m: "\n" * m[0].count("\n"), text))
        self.close()

    def handle_starttag(self, tag, attrs):
        line = self.getpos()[0]
        values = dict(attrs)
        for key in ("href", "src"):
            if target := values.get(key):
                self.links.append((line, target))
        if sources := values.get("srcset"):
            for part in sources.split(","):
                if part.strip():
                    self.links.append((line, part.split()[0]))
        src = (values.get("src") or "").split("#", 1)[0].removeprefix("./")
        if tag == "img" and src.startswith("figures/"):
            name = src.removeprefix("figures/")
            self.figures.append((line, name, values.get("alt") or ""))


def line_of(text: str, place: int) -> int:
    return text.count("\n", 0, place) + 1


def chapters(text: str) -> list[tuple[str, str, int]]:
    """Name, text and lines before it: «فصل ۴» or the title of an appendix."""
    code = [match.span() for match in CODE.finditer(text)]
    cuts = [
        match
        for match in re.finditer(r"^# (.+)$", text, re.MULTILINE)
        if not any(start < match.start() < end for start, end in code)
    ]
    ends = [match.start() for match in cuts[1:]] + [len(text)]
    return [
        (
            re.sub(r"<[^>]+>", "", cut[1]).split(":")[0],
            text[cut.start() if number else 0 : end],
            line_of(text, cut.start()) - 1 if number else 0,
        )
        for number, (cut, end) in enumerate(zip(cuts, ends, strict=True))
    ]
