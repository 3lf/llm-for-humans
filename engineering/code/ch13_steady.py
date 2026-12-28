"""Chapter 13: three changes that make the plain loop repeatable.

The same five seeds as ch13_pretraining_recipe.py, with warmup, clipping and a
shorter memory for the size of the gradient. Then each change alone on seed 2.
"""

from dataclasses import replace

from ch13_pretraining_recipe import PLAIN, SEEDS, STEADY, describe, spikes, train_run
from llmeng import results


# region spike-step
def first_step_after(spike: float, beta1: float = 0.9, beta2: float = 0.999) -> float:
    """Adam's step after a gradient `spike` times larger than all earlier ones.

    In units of the learning rate: m and v held the old size 1 until now.
    """
    m = beta1 + (1 - beta1) * spike
    v = beta2 + (1 - beta2) * spike**2
    return m / v**0.5


# endregion


def main() -> None:
    print("Adam step after a gradient 40 times larger (learning rate = 1)")
    for beta2 in (0.999, 0.95):
        print(f"  beta2 {beta2}: {first_step_after(40, beta2=beta2):.2f}")

    print("\nwarmup 12 steps, gradients cut to norm 1, beta2 0.95")
    print(f"{'':<14} seed new text   steps with gradient norm above 5")
    steady = {}
    for seed in SEEDS:
        steady[seed] = train_run(seed, STEADY)
        describe("steady", seed, *steady[seed])
    losses = [loss for loss, _ in steady.values()]
    print(f"range {min(losses):.2f} to {max(losses):.2f}")

    print("\nseed 2, one change at a time")
    alone = {
        "beta2 0.95": replace(PLAIN, beta2=0.95),
        "warmup 12": replace(PLAIN, warmup=12),
    }
    single = {}
    for name, recipe in alone.items():
        loss, log = train_run(2, recipe)
        single[name] = loss
        describe(name, 2, loss, log)
    results.save(
        "ch13_steady",
        {
            "steady": {seed: loss for seed, (loss, _) in steady.items()},
            "spikes": {seed: len(spikes(log)) for seed, (_, log) in steady.items()},
            "single": single,
        },
    )


if __name__ == "__main__":
    main()
