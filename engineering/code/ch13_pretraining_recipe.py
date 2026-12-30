"""Chapter 13: why one run of the same code breaks and another one finishes.

The plain loop of chapter 2 (AdamW, constant rate, no clipping) runs with five
seeds. Each run logs the gradient norm of every step, so a spike has a step.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from llmeng import results
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import loss_on, pick_device, sample_batch, split_corpus, val_loss

STEPS, SEEDS, SPIKE = 120, (0, 1, 2, 3, 4), 5.0
corpus = cache(split_corpus)


# region recipe
@dataclass(frozen=True)
class Recipe:
    peak: float = 1e-3
    warmup: int = 0  # steps of linear warmup
    clip: float = math.inf  # largest global gradient norm
    beta2: float = 0.999
    decay: int = 0  # last steps of the plan, with a linear fall to zero
    planned: int | None = None  # steps that the schedule thinks it has

    def lr(self, step: int, steps: int) -> float:
        warm = min(1.0, (step + 1) / self.warmup) if self.warmup else 1.0
        left = (self.planned or steps) - step
        cool = min(1.0, max(0.0, left / self.decay)) if self.decay else 1.0
        return self.peak * warm * cool


PLAIN = Recipe()
STEADY = Recipe(warmup=12, clip=1.0, beta2=0.95)
# endregion


@dataclass
class Run:
    """The model, its optimizer and the data order: everything a resume needs."""

    model: GPT
    optimizer: torch.optim.Optimizer
    rng: torch.Generator
    step: int = 0


def start(seed: int, recipe: Recipe, model: GPT | None = None) -> Run:
    torch.manual_seed(seed)
    model = (model or GPT(NOKHODI)).to(pick_device())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe.peak, betas=(0.9, recipe.beta2), weight_decay=0.1
    )
    return Run(model, optimizer, torch.Generator().manual_seed(seed))


LossFn = Callable[[GPT, Tensor, Tensor], Tensor]


# region step
def train_step(
    run: Run, x: Tensor, y: Tensor, lr: float, clip: float, loss_fn: LossFn
) -> tuple[float, float]:
    """One step. The norm is measured before the cut, so the log shows spikes."""
    for group in run.optimizer.param_groups:
        group["lr"] = lr
    loss = loss_fn(run.model, x, y)
    run.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(run.model.parameters(), clip)
    run.optimizer.step()
    run.step += 1
    return loss.item(), norm.item()


# endregion

OnBatch = Callable[[int, Tensor, Tensor], tuple[Tensor, Tensor]]


def advance(
    run: Run,
    recipe: Recipe,
    steps: int,
    until: int,
    on_batch: OnBatch | None = None,
    loss_fn: LossFn = loss_on,
):
    """Train from run.step to until. Return (step, lr, loss, gradient norm) rows."""
    train_ids, device, log = corpus()[0], pick_device(), []
    while run.step < until:
        inputs, targets = sample_batch(train_ids, 32, 128, run.rng)
        if on_batch:  # a planted bug, or a probe that reads the model
            inputs, targets = on_batch(run.step, inputs, targets)
        lr = recipe.lr(run.step, steps)
        step = run.step
        inputs, targets = inputs.to(device), targets.to(device)
        loss, norm = train_step(run, inputs, targets, lr, recipe.clip, loss_fn)
        log.append((step, lr, loss, norm))
    return log


def held_out(model: GPT) -> float:
    return val_loss(model, corpus()[1], time=128)


def train_run(seed: int, recipe: Recipe, steps: int = STEPS, **kwargs):
    """A whole run from a fresh model: (held-out loss, log)."""
    run = start(seed, recipe, kwargs.pop("model", None))
    log = advance(run, recipe, steps, steps, **kwargs)
    return held_out(run.model), log


def spikes(log) -> list[tuple[int, float]]:
    """Steps whose gradient norm passed SPIKE, after the first three steps."""
    return [(step, norm) for step, _, _, norm in log[3:] if norm > SPIKE]


def gap_before_spike(plain, cut) -> float:
    """Largest loss difference of two logs up to the first spike of `plain`."""
    first = spikes(plain)[0][0]
    return max(abs(a[2] - b[2]) for a, b in zip(plain[: first + 1], cut, strict=False))


def describe(name: str, seed: int, loss: float, log) -> None:
    found = ", ".join(f"step {s} norm {n:.1f}" for s, n in spikes(log)) or "-"
    print(f"{name:<14}{seed:>5}{loss:>8.2f}   {found}")


def main() -> None:
    print(f"plain loop, {STEPS} steps: AdamW 1e-3, weight decay 0.1, no clipping")
    print(f"{'':<14} seed new text   steps with gradient norm above {SPIKE:.0f}")
    plain = {}
    for seed in SEEDS:
        plain[seed] = train_run(seed, PLAIN)
        describe("plain", seed, *plain[seed])
    spiked = [seed for seed in SEEDS if spikes(plain[seed][1])]
    if 2 in spiked:
        print("\nseed 2 around the spike")
        print(" step    loss    norm")
        log = plain[2][1]
        first = spikes(log)[0][0]
        left = max(0, min(first - 4, len(log) - 8))
        for step, _, loss, norm in log[left : left + 8]:
            print(f"{step:>5}{loss:>8.3f}{norm:>8.2f}")
    else:
        print("\nseed 2 had no spike")
    clipped = {seed: train_run(seed, Recipe(clip=SPIKE)) for seed in spiked}
    if spiked:
        gap = max(gap_before_spike(plain[seed][1], clipped[seed][1]) for seed in spiked)
        print(f"\nthe same seeds, gradients cut to norm {SPIKE:.0f}")
        print(f"largest loss difference up to the spike: {gap:.4f}")
    for seed in spiked:
        describe("cut at 5", seed, *clipped[seed])
    # The figure needs both traces of seed 2, even if its norm stayed below SPIKE.
    pair = clipped[2] if 2 in clipped else train_run(2, Recipe(clip=SPIKE))
    results.save(
        "ch13_pretraining_recipe",
        {
            "plain": {seed: loss for seed, (loss, _) in plain.items()},
            "cut": {seed: loss for seed, (loss, _) in clipped.items()},
            "seed2": [row[2:] for row in plain[2][1]],
            "seed2_cut": [row[2:] for row in pair[1]],
        },
    )


if __name__ == "__main__":
    main()
