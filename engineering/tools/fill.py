"""Fill code blocks from the source files: edit the code, then run this.

    cd code
    uv run python ../tools/fill.py

Every block after `<!-- src: file.py#region -->` is replaced with the current
text of that region, so the book never shows old code.
"""

import re

from check_book import ROOT, read_book, region

BLOCK = re.compile(
    r"(<!-- src: (\S+?)#(\S+) -->\n+```python\n)(.*?)(^```$)", re.MULTILINE | re.DOTALL
)


def fill(match: re.Match) -> str:
    head, file, name, _, tail = match.groups()
    code = region(ROOT / "code" / file, name)
    if code is None:
        raise SystemExit(f"no region {file}#{name}")
    return f"{head}{code}\n{tail}"


def main() -> None:
    pages = read_book(ROOT)
    # Check all regions before the first write.
    updated = {path: BLOCK.sub(fill, text) for path, text in pages.items()}
    for path, text in updated.items():
        if text != pages[path]:
            path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
