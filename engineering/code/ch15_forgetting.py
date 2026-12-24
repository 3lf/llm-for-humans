"""Chapter 15: how much the tuned model forgets, and two ways to get it back."""

import copy

import torch

from ch15_lora import (
    FULL,
    LORA,
    SEEDS,
    LoRA,
    topic_task,
    tuned,
)
from llmeng import results
from llmeng.evaluate import spread, topic_f1
from llmeng.model import GPT
from llmeng.tasks import IGNORE, Example, predict_topics
from llmeng.train import load_base, split_corpus, val_loss

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


# region replay
def with_book(data: list[Example], book: torch.Tensor, share: float) -> list[Example]:
    """Add windows of the old text until they are this share of the examples."""
    count = round(len(data) * share / (1 - share))
    starts = torch.linspace(0, len(book) - 65, count).long().tolist()
    windows = [book[s : s + 64].tolist() for s in starts]
    return data + [(window, window) for window in windows]


# endregion


def target_count(data: list[Example]) -> int:
    """Tokens that have a loss; the first token of an example is never a target."""
    return sum(label != IGNORE for _, labels in data for label in labels[1:])


# region dial
def dial(base: GPT, model: GPT, strength: float) -> GPT:
    """Keep only a part of the update: 0 is the base, 1 is the tuned model."""
    model = copy.deepcopy(model)
    adapters = [m for m in model.modules() if isinstance(m, LoRA)]
    for adapter in adapters:
        adapter.scale *= strength
    if not adapters:
        with torch.no_grad():
            pairs = zip(base.parameters(), model.parameters(), strict=True)
            for old, new in pairs:
                new.copy_(old + strength * (new - old))
    return model


# endregion


def main() -> None:
    base, (text, book) = load_base(), split_corpus()
    data, test = topic_task()
    saved: dict[str, list] = {}
    print("seeds 0 to 2: mean (lowest to highest)")
    print(f"{'':<14}{'update':>7}   {'macro F1':<22} book loss")
    for name, recipe in (("full tuning", FULL), ("LoRA r=16", LORA)):
        models = [tuned(base, recipe, data, seed) for seed in SEEDS]
        for strength in STRENGTHS:
            turned = [dial(base, model, strength) for model in models]
            scores = [topic_f1(test, predict_topics(m, test)) for m in turned]
            books = [val_loss(m, book) for m in turned]
            saved.setdefault(name, []).append([strength, scores, books])
            print(f"{name:<14}{strength:>7.0%}   {spread(scores):<22} {spread(books)}")
    print("\nold text in the training data")
    print(f"{'':<14}{'examples':>9}{'targets':>9}   {'macro F1':<22} book loss")
    for name, recipe in (("full tuning", FULL), ("LoRA r=16", LORA)):
        for share in (0.02, 0.2):
            mixed = with_book(data, text, share)
            models = [tuned(base, recipe, mixed, seed) for seed in SEEDS]
            scores = [topic_f1(test, predict_topics(m, test)) for m in models]
            books = [val_loss(m, book) for m in models]
            saved.setdefault(f"{name}, replay", []).append([share, scores, books])
            targets = 1 - target_count(data) / target_count(mixed)
            print(f"{name:<14}{share:>9.0%}{targets:>9.0%}   ", end="")
            print(f"{spread(scores):<22} {spread(books)}", flush=True)
    results.save("ch15_forgetting", saved)


if __name__ == "__main__":
    main()
