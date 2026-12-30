"""Find pictures that are older than their code or their numbers.

render.py writes a fingerprint of each drawing and of its picture to drawn.json.
This script makes the drawings again, without a browser, and compares.

    cd engineering/code
    uv run python ../figures/drawn.py              # this book
    uv run python ../figures/drawn.py --basics     # the practical book
"""

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RECORD = HERE / "drawn.json"


def load_figures(basics: bool) -> dict:
    """Import all drawings of one book. theme.py reads FIGURE_BOOK only once."""
    os.environ["FIGURE_BOOK"] = "basics" if basics else "engineering"
    source = ROOT / "basics/figures" if basics else HERE / "src"
    sys.path[:0] = [str(HERE), str(source), str(HERE.parent / "code")]
    for file in sorted(source.glob("*.py")):
        importlib.import_module(file.stem)
    return importlib.import_module("figlib").FIGURES


def fingerprint(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:16]


def read() -> dict[str, list[str]]:
    return json.loads(RECORD.read_text("utf-8")) if RECORD.exists() else {}


def write(name: str, svg: str, picture: bytes) -> None:
    """Keep the fingerprints of one figure, one figure on a line."""
    from filelock import FileLock

    # A replacement changes the inode of drawn.json. Lock a separate file.
    lock = RECORD.parent / ".cache" / "drawn.lock"
    with FileLock(lock), TemporaryDirectory(dir=RECORD.parent) as folder:
        saved = read()
        saved[name] = [fingerprint(svg.encode()), fingerprint(picture)]
        lines = [f"{json.dumps(k)}: {json.dumps(saved[k])}" for k in sorted(saved)]
        pending = Path(folder) / RECORD.name
        pending.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
        pending.replace(RECORD)


def old_pictures(basics: bool) -> list[str]:
    folder, saved = ROOT / "images" if basics else HERE, read()
    problems = []
    for name, draw in load_figures(basics).items():
        picture = folder / f"{name}.webp"
        drawing, image = saved.get(name, ["", ""])
        try:
            now = fingerprint(draw().svg().encode())
        except ValueError as error:  # a new number does not fit
            problems.append(f"{name}: {error}")
            continue
        if not picture.exists() or fingerprint(picture.read_bytes()) != image:
            problems.append(f"{name}: render.py did not make this picture")
        elif now != drawing:
            problems.append(f"{name}: the code or its numbers are newer")
    return problems


if __name__ == "__main__":
    os.environ.pop("FIGURE_THEME", None)  # the pictures of GitHub
    found = old_pictures("--basics" in sys.argv)
    print("\n".join(found) or "all pictures are up to date")
    sys.exit(bool(found))
