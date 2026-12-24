"""Recorded runs of the scripts, one file for each chapter: outputs/ch04.json.

Every script has its printed lines ("text") and its numbers ("data") there. The
book quotes the lines and the figures plot the numbers, so nobody types them.

    uv run python -m llmeng.results ch04_roofline    # run a script and record it
"""

import json
import subprocess
import sys

from llmeng.data import ROOT

OUTPUTS = ROOT / "outputs"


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
    (OUTPUTS / f"{name[:4]}.json").write_text(text, encoding="utf-8")


def save(name: str, data: dict) -> None:
    write(name, data=data)


def load(name: str) -> dict:
    return read(name)[name]["data"]


def record(script: str, *arguments: str) -> None:
    """Run a script, show what it prints, and keep the lines for the book."""
    command = [sys.executable, "-X", "utf8", f"{script}.py", *arguments]
    run = subprocess.run(
        command, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", check=True
    )
    print(run.stdout, end="")
    write("_".join([script, *arguments]), text=run.stdout.splitlines())


if __name__ == "__main__":
    record(*sys.argv[1:])
