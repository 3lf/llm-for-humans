"""Save measured numbers, so that figures plot data and not typed values."""

import json

from llmeng.data import ROOT

OUTPUTS = ROOT / "outputs"


def save(name: str, data: dict) -> None:
    text = json.dumps(data, indent=1, ensure_ascii=False)
    (OUTPUTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((OUTPUTS / f"{name}.json").read_text(encoding="utf-8"))
