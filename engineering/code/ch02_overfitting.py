"""Chapter 2: train the small model past its best point, with three seeds."""

import math

import torch
from torch import Tensor

from llmeng import results
from llmeng.evaluate import low_high
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import loss_on, pick_device, sample_batch, split_corpus, val_loss

STEPS, EVERY, SEEDS = 350, 25, (0, 1, 2)


# region loop
def fit(model: GPT, optimizer: torch.optim.Optimizer, ids: Tensor, steps: int, rng):
    """The whole of training: guess, measure, blame, correct."""
    device = next(model.parameters()).device
    for _ in range(steps):
        inputs, targets = sample_batch(ids, batch=32, time=128, rng=rng)
        loss = loss_on(model, inputs.to(device), targets.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


# endregion


def curve(seed: int, both_books: bool) -> tuple[GPT, list[tuple[int, float, float]]]:
    """Loss on the last part of the training text and on the held-out text."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    train_ids, val_ids = split_corpus(both_books)
    seen = train_ids[-len(val_ids) :]  # the same amount of text on both sides
    model = GPT(NOKHODI).to(pick_device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    points = []
    for step in range(0, STEPS + 1, EVERY):
        points.append(
            (step, *(val_loss(model, ids, time=128) for ids in (seen, val_ids)))
        )
        if step < STEPS:
            fit(model, optimizer, train_ids, EVERY, rng)
    return model, points


# region copied
def copied_tokens(model: GPT, ids: Tensor, count: int = 64, length: int = 32) -> float:
    """Continue real text greedily: how many tokens are identical to the source?"""
    rng = torch.Generator().manual_seed(7)
    device = next(model.parameters()).device
    windows, _ = sample_batch(ids, count, 2 * length, rng)
    windows = windows.to(device)
    output = model.generate(windows[:, :length], length)
    same = (output == windows)[:, length:]
    return same.long().cumprod(dim=1).sum(dim=1).float().mean().item()


# endregion


def experiment(name: str, both_books: bool) -> list:
    train_ids, val_ids = split_corpus(both_books)
    ratio = NOKHODI.params / len(train_ids)
    print(f"{name}: {len(train_ids):,} training tokens, {ratio:.0f} weights for each")
    curves = []
    for seed in SEEDS:
        model, points = curve(seed, both_books)
        curves.append(points)
        best = min(points, key=lambda p: p[2])
        copied = [copied_tokens(model, ids) for ids in (train_ids, val_ids)]
        print(
            f"  seed {seed}: best new-text loss {best[2]:.2f} at step {best[0]}, "
            f"last {points[-1][2]:.2f}; copies {copied[0]:.1f} tokens "
            f"of seen text, {copied[1]:.1f} of new text"
        )
    return curves


def main() -> None:
    one = experiment("one book", both_books=False)
    two = experiment("two books", both_books=True)
    print("\nlowest and highest loss of 3 seeds")
    print(" step   one book: seen      new text   two books: new text")
    for rows in zip(*one, *two, strict=True):
        first, second = rows[: len(SEEDS)], rows[len(SEEDS) :]
        print(
            f"{rows[0][0]:>5} {low_high([r[1] for r in first]):>16} "
            f"{low_high([r[2] for r in first]):>13} "
            f"{low_high([r[2] for r in second]):>21}"
        )
    print(f"\nuniform guess: ln({NOKHODI.vocab:,}) = {math.log(NOKHODI.vocab):.2f}")
    results.save("ch02_overfitting", {"curves": one, "two_books": two})


if __name__ == "__main__":
    main()
