"""Fill code blocks from the source files: edit the code, then run this.

    cd code
    uv run python ../tools/fill.py ../chapters/04-roofline.md

Every block after `<!-- src: file.py#region -->` is replaced with the current
text of that region, so the book never shows old code.
"""

import re
import sys
from pathlib import Path

from check_book import ROOT, region

BLOCK = re.compile(
    r"(<!-- src: (\S+?)#(\S+) -->\n+```python\n)(.*?)(^```$)", re.M | re.S
)


def fill(match: re.Match) -> str:
    head, file, name, _, tail = match.groups()
    code = region(ROOT / "code" / file, name)
    if code is None:
        raise SystemExit(f"no region {file}#{name}")
    return f"{head}{code}\n{tail}"


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        path = Path(argument)
        path.write_text(BLOCK.sub(fill, path.read_text("utf-8")), encoding="utf-8")
