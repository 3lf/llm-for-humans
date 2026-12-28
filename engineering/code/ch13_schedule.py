"""Chapter 13: the gain of the last steps, when the learning rate falls to zero.

One run at a constant rate, and a branch of the same run that lets the rate
fall to zero over the last fifth (warmup, stable, decay: WSD).
"""

import copy
from dataclasses import replace

import torch

from ch13_pretraining_recipe import STEADY, Run, advance, held_out, start
from llmeng import results

STEPS, DECAY, SEEDS, EVERY = 200, 40, (0, 1, 2), 20


def curve(run, recipe, until: int) -> list[tuple[int, float]]:
    """Train to `until` and measure the held-out loss every EVERY steps."""
    points = []
    while run.step < until:
        advance(run, recipe, STEPS, run.step + EVERY)
        points.append((run.step, held_out(run.model)))
    return points


def branch_of(run: Run) -> Run:
    """A second run that continues from the same weights, moments and data."""
    model, optimizer = copy.deepcopy((run.model, run.optimizer))
    rng = torch.Generator().set_state(run.rng.get_state())
    return Run(model, optimizer, rng, run.step)


def main() -> None:
    wsd = replace(STEADY, decay=DECAY)
    print(f"held-out loss, constant rate against a fall to zero in the last {DECAY}")
    print(
        " seed  step     " + "".join(f"{s:>7}" for s in range(EVERY, STEPS + 1, EVERY))
    )
    curves = {"constant": [], "wsd": []}
    for seed in SEEDS:
        run = start(seed, STEADY)
        shared = curve(run, STEADY, STEPS - DECAY)
        branch = branch_of(run)
        curves["constant"].append(shared + curve(run, STEADY, STEPS))
        curves["wsd"].append(shared + curve(branch, wsd, STEPS))
        for name in curves:
            row = "".join(f"{loss:>7.2f}" for _, loss in curves[name][-1])
            print(f"{seed:>5}  {name:<9}{row}")
    ends = {name: [c[-1][1] for c in runs] for name, runs in curves.items()}
    for name, losses in ends.items():
        print(f"step {STEPS}, {name:<9}{min(losses):.2f} to {max(losses):.2f}")
    results.save("ch13_schedule", {"curves": curves, "decay": DECAY})


if __name__ == "__main__":
    main()
