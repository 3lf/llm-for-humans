"""Chapter 23: temperature 0 gives one answer, until the batch changes."""

import torch
from torch import Tensor

from llmeng.train import load_base, split_corpus

PROMPTS, PROMPT, OUTPUT = 192, 64, 96
USUAL_BATCH = 8


def greedy(model, prompts: Tensor, batch: int) -> Tensor:
    """Answers of all prompts, computed in batches of this size."""
    return torch.cat([model.generate(p, OUTPUT) for p in prompts.split(batch)])


def first_difference(a: Tensor, b: Tensor) -> list[int]:
    """Position of the first different answer token of each row that differs."""
    different = (a != b)[:, PROMPT:]
    return [row.int().argmax().item() for row in different if row.any()]


def main() -> None:
    _, val_ids = split_corpus()
    starts = torch.linspace(0, len(val_ids) - PROMPT, PROMPTS).long()
    prompts = torch.stack([val_ids[s : s + PROMPT] for s in starts])
    model = load_base().half()
    prompts = prompts.to(next(model.parameters()).device)
    usual = greedy(model, prompts, USUAL_BATCH)
    print(f"{PROMPTS} prompts, {OUTPUT} greedy tokens each, FP16")
    for batch in (USUAL_BATCH, 32, 64, PROMPTS):
        places = first_difference(usual, greedy(model, prompts, batch))
        where = f", first at token {min(places) + 1}" if places else ""
        name = f"batch {batch} against batch {USUAL_BATCH}"
        print(f" {name:<26}{len(places):>3} answers differ{where}")


if __name__ == "__main__":
    main()
