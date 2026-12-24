"""Chapter 15: how far tuning moves the weights, and a merge into 4-bit weights."""

import copy

import torch
from torch import Tensor

from ch15_forgetting import dial
from ch15_lora import (
    FULL,
    LORA,
    SEEDS,
    merge_lora,
    topic_task,
    tuned,
)
from llmeng.evaluate import spread, topic_f1
from llmeng.model import GPT
from llmeng.tasks import predict_topics
from llmeng.train import load_base


# region merge-4bit
def grid_step(weight: Tensor, group: int = 64) -> Tensor:
    """Step of a symmetric 4-bit grid: each group of 64 weights has its own scale."""
    groups = weight.view(len(weight), -1, group)
    step = groups.abs().amax(-1, keepdim=True) / 7
    return step.expand_as(groups).reshape(weight.shape)


def to_grid(weight: Tensor, step: Tensor) -> Tensor:
    return (weight / step).round().clamp(-8, 7) * step


def lost_share(base: Tensor, update: Tensor) -> float:
    """Merge into 4-bit weights and round again: how much of the update is lost?"""
    step = grid_step(base)
    stored = to_grid(base, step)
    kept = to_grid(stored + update, step) - stored
    return ((kept - update).square().sum() / update.square().sum()).item()


# endregion


def matrices(model: GPT) -> dict[str, Tensor]:
    """The linear layers of the blocks, without gradients."""
    weights = model.blocks.named_parameters()
    return {name: w.detach() for name, w in weights if w.ndim == 2}


def updates(base: GPT, tuned_model: GPT) -> dict[str, Tensor]:
    old = matrices(base)
    return {name: new - old[name] for name, new in matrices(tuned_model).items()}


def norm(tensors: dict[str, Tensor]) -> float:
    return sum(t.square().sum().item() for t in tensors.values()) ** 0.5


@torch.no_grad()
def merge_4bit(base: GPT, moved: dict[str, Tensor]) -> GPT:
    """The base in 4 bits, plus the update, rounded to the same grid again."""
    model = copy.deepcopy(base)
    for name, weight in matrices(model).items():
        step = grid_step(weight)
        weight.copy_(to_grid(to_grid(weight, step) + moved[name], step))
    return model


def main() -> None:
    base = load_base()
    data, test = topic_task()
    old = matrices(base)
    full = [tuned(base, FULL, data, seed) for seed in SEEDS]
    lora = [tuned(base, LORA, data, seed) for seed in SEEDS]
    print("size of the update as a share of the size of the base, seeds 0 to 2")
    for name, models in (("full tuning", full), ("LoRA r=16", map(merge_lora, lora))):
        sizes = [norm(updates(base, model)) / norm(old) for model in models]
        print(f"{name:<14}{spread(sizes)}")

    print("\nthe LoRA update, merged into 4-bit weights")
    print(f"{'update':>7}   {'lost':<20} {'macro F1, exact':<20} macro F1, 4-bit")
    for strength in (1.0, 0.1):
        lost, exact, rounded = [], [], []
        for adapter in lora:
            merged = merge_lora(dial(base, adapter, strength))
            moved = updates(base, merged)
            shares = [lost_share(old[name], moved[name]) for name in old]
            lost.append(sum(shares) / len(shares))
            exact.append(topic_f1(test, predict_topics(merged, test)))
            stored = merge_4bit(base, moved)
            rounded.append(topic_f1(test, predict_topics(stored, test)))
        print(f"{strength:>7.0%}   {spread(lost):<20} {spread(exact):<20} ", end="")
        print(spread(rounded))


if __name__ == "__main__":
    main()
