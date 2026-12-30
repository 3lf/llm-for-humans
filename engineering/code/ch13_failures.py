"""Chapter 13: four planted bugs, and the log lines that give each one away.

Every run starts from the same seed and the steady recipe. Only one thing is
wrong in each run.
"""

import io
import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from ch13_pretraining_recipe import STEADY, Recipe, Run, advance, held_out, start
from llmeng import results
from llmeng.model import GPT
from llmeng.specs import NOKHODI

STEPS, SAVED, IGNORE = 150, 100, -100
SHOWN = (0, 10, 20, 40, 70, 100, 149)


def line(row) -> str:
    step, lr, loss, norm = row
    return f"step {step:>4}  lr {lr:.1e}  loss {loss:>6.3f}  norm {norm:>6.2f}"


def show(title: str, log, steps=SHOWN) -> None:
    print(title)
    for row in log:
        if row[0] in steps:
            print("  " + line(row))


# region checkpoint
def save(run: Run) -> bytes:
    """Weights, both Adam moments, the step and the position in the data."""
    state = {
        "model": run.model.state_dict(),
        "optimizer": run.optimizer.state_dict(),
        "rng": run.rng.get_state(),
        "step": run.step,
    }
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def resume(saved: bytes, recipe: Recipe, with_optimizer: bool = True) -> Run:
    state = torch.load(io.BytesIO(saved), weights_only=True)
    model = GPT(NOKHODI)
    model.load_state_dict(state["model"])
    run = start(0, recipe, model)
    if with_optimizer:
        run.optimizer.load_state_dict(state["optimizer"])
    run.rng.set_state(state["rng"])
    run.step = state["step"]
    return run


# endregion


# region masked-mean
def masked_mean(model: GPT, inputs: Tensor, targets: Tensor) -> Tensor:
    """The loss as many training scripts write it by hand: sum over count."""
    logits = model(inputs).flatten(0, 1).float()
    keep = (targets != IGNORE).flatten()
    each = F.cross_entropy(logits, targets.flatten().clamp_min(0), reduction="none")
    return (each * keep).sum() / keep.sum()  # 0 / 0 when nothing is kept


# endregion


def empty_batch(at: int):
    """A batch in which every target is masked: the mean of zero numbers."""

    def spoil(step: int, inputs: Tensor, targets: Tensor):
        return inputs, torch.full_like(targets, IGNORE) if step == at else targets

    return spoil


def main() -> None:
    healthy = start(0, STEADY)
    log = advance(healthy, STEADY, STEPS, SAVED)
    saved = save(healthy)
    log += advance(healthy, STEADY, STEPS, STEPS)
    show(f"A. healthy run (held-out {held_out(healthy.model):.2f})", log)

    high = replace(STEADY, peak=3e-2)
    run = start(0, high)
    fast = advance(run, high, STEPS, STEPS)
    show(f"\nB. (held-out {held_out(run.model):.2f})", fast)

    run = start(0, STEADY)
    library = advance(run, STEADY, STEPS, 74, on_batch=empty_batch(70))
    show("\nC1. (the mean of F.cross_entropy)", library, steps=range(68, 74))
    run = start(0, STEADY)
    broken = advance(run, STEADY, STEPS, 74, empty_batch(70), masked_mean)
    show("C2. (the hand-written mean)", broken, steps=range(68, 74))

    short = replace(STEADY, planned=STEPS // 4, decay=STEPS // 4 - 12)
    run = start(0, short)
    early = advance(run, short, STEPS, STEPS)
    show(f"\nD. (held-out {held_out(run.model):.2f})", early)

    after = range(SAVED, SAVED + 8)
    full = resume(saved, STEADY)
    again = advance(full, STEADY, STEPS, STEPS)
    bare = resume(saved, STEADY, with_optimizer=False)
    restart = advance(bare, STEADY, STEPS, STEPS)
    print(f"\nresume at step {SAVED}: loss of the next steps")
    print("  step  no stop  full resume  weights only")
    for a, b, c in zip(log[SAVED:], again, restart, strict=True):
        if a[0] in after:
            print(f"  {a[0]:>4}{a[2]:>9.3f}{b[2]:>13.3f}{c[2]:>14.3f}")
    gap = max(abs(a[2] - b[2]) for a, b in zip(log[SAVED:], again, strict=True))
    print(f"largest difference of a full resume: {gap:.4f}")
    final = held_out(full.model), held_out(bare.model)
    print(f"held-out at step {STEPS}: full {final[0]:.2f}, weights only {final[1]:.2f}")

    def losses(rows) -> list[float]:
        return [r[2] if math.isfinite(r[2]) else None for r in rows]

    results.save(
        "ch13_failures",
        {
            "healthy": losses(log),
            "high": losses(fast),
            "empty": losses(broken),
            "short": losses(early),
            "short_lr": [r[1] for r in early],
            "bare": losses(restart),
            "saved": SAVED,
        },
    )


if __name__ == "__main__":
    main()
