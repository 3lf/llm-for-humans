"""Recorded runs of the scripts, one file for each chapter: outputs/ch04.json.

Every script has its printed lines ("text") and its numbers ("data") there. The
book quotes the lines and the figures plot the numbers, so nobody types them.

    uv run python -m llmeng.results ch04_roofline    # run a script and record it
"""

import json
import os
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from llmeng.book import CODE, FENCE, chapters, read_book
from llmeng.data import ROOT

OUTPUTS = ROOT / "outputs"
PENDING = "LLMENG_PENDING_DATA"
RECORDING = "LLMENG_RECORDING"  # record() sets it for the script that it runs


def read(name: str) -> dict:
    """All recorded runs of the chapter that the script belongs to."""
    path = OUTPUTS / f"{name[:4]}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(name: str, **parts) -> None:
    """Replace some parts of one run and keep the other runs of the chapter."""
    runs = read(name)
    runs[name] = runs.get(name, {}) | parts
    blocks = []
    for run, saved in sorted(runs.items()):
        lines = json.dumps(saved.get("text", []), indent=1, ensure_ascii=False)
        data = json.dumps(saved.get("data"), ensure_ascii=False)
        blocks.append(f'"{run}": {{"text": {lines},\n"data": {data}}}')
    text = "{\n" + ",\n\n".join(blocks) + "\n}\n"
    with TemporaryDirectory(dir=OUTPUTS) as folder:
        pending = Path(folder) / "chapter.json"
        pending.write_text(text, encoding="utf-8", newline="\n")
        pending.replace(OUTPUTS / f"{name[:4]}.json")


def save(name: str, data: dict) -> None:
    """Only record() changes the numbers of the book. A plain run only prints."""
    if RECORDING not in os.environ:
        return
    if pending := os.environ.get(PENDING):
        Path(pending).write_text(json.dumps({name: data}), encoding="utf-8")
    else:
        write(name, data=data)


def load(name: str) -> dict:
    return read(name)[name]["data"]


def numbers(text: str, min_digits: int = 3) -> set[Decimal]:
    """Read values and ratios. Ignore digits in names such as H100."""
    values = re.findall(
        r"(?<![\w.])([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)x?(?!\w|\.\d)", text
    )
    return {
        Decimal(v.replace(",", ""))
        for v in values
        if sum(c.isdigit() for c in v) >= min_digits
    }


def warn_old_numbers(name: str, old: list[str], new: list[str]) -> None:
    """Flag old values that occur in the quoted output and the same chapter's prose."""
    lost = numbers("\n".join(old)) - numbers("\n".join(new), min_digits=1)
    if not lost or not re.match(r"ch[0-9]{2}_", name):
        return
    if not (ROOT.parent / "README.md").exists():
        return
    title = f"فصل {int(name[2:4])}".translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
    matches = (
        (path, text, start)
        for path, page in read_book(ROOT.parent).items()
        for heading, text, start in chapters(page)
        if heading == title
    )
    match = next(matches, None)
    if match is None:
        return
    book, chapter, before = match
    blocks = [
        block[4]
        for block in FENCE.finditer(chapter)
        if block[1] == "out" and block[2] == name and block[3] == "text"
    ]
    quoted = lost & numbers("\n".join(blocks))
    if not quoted:
        return
    prose = CODE.sub(lambda m: "\n" * m[0].count("\n"), chapter)
    for line, sentence in enumerate(prose.splitlines(), before + 1):
        sentence = re.sub(
            r"<code[^>]*>.*?</code>|<[^>]*>|`[^`]*`|\]\([^)]*\)", " ", sentence
        )
        for value in sorted(
            set(re.findall(r"[۰-۹]+(?:٬[۰-۹]{3})*(?:٫[۰-۹]+)?", sentence))
        ):
            if sum(c.isdigit() for c in value) < 3:
                continue
            if Decimal(value.replace("٬", "").replace("٫", ".")) in quoted:
                print(
                    f"{book}:{line}: check {value}. It no longer appears in {name}.",
                    file=sys.stderr,
                )


def record(script: str, *arguments: str) -> None:
    """Publish the numbers and the text together after all checks pass."""
    name = "_".join([script, *arguments])
    command = [sys.executable, "-X", "utf8", f"{script}.py", *arguments]
    with TemporaryDirectory() as folder:
        pending = Path(folder) / "numbers.json"
        run = subprocess.run(
            command,
            cwd=ROOT,
            env=os.environ | {RECORDING: "1", PENDING: str(pending)},
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=False,
        )
        print(run.stdout, end="")
        run.check_returncode()
        data = None
        if pending.exists():
            key, data = json.loads(pending.read_text(encoding="utf-8")).popitem()
            # ch18_tickets uses the plain name for its default argument.
            if key not in (script, name):
                raise ValueError(f"{name} produced data for {key}")
            name = key
    lines = run.stdout.splitlines()
    warn_old_numbers(name, read(name).get(name, {}).get("text", []), lines)
    write(name, text=lines, data=data)


if __name__ == "__main__":
    record(*sys.argv[1:])
