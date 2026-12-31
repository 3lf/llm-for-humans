"""Chapter 6: fit a scaling law to noisy small runs and see how sure the fit is.

The runs are simulated: a known law plus noise. That is the point: we know the
truth, so we can check both the fit and the interval that it reports.
"""

import numpy as np

from ch06_scaling_laws import CASE_DAYS, CASE_GPUS, REFIT, budget
from llmeng import results

BUDGETS = np.array([6e18, 1e19, 3e19, 6e19, 1e20, 3e20])  # FLOP of the small runs
TARGET = budget(CASE_GPUS, CASE_DAYS)  # the large run that we must plan
NOISE = 0.01  # spread of the final loss between two runs of one setting
RESAMPLES = 1_000


# region runs
def model_sizes(flops: float, count: int) -> np.ndarray:
    """A grid around a first guess of 20 tokens per parameter, 4x to each side."""
    guess = np.sqrt(flops / (6 * 20))
    return guess * np.logspace(-np.log10(4), np.log10(4), count)


def run_grid(rng: np.random.Generator, noise: float, count: int = 9) -> list:
    """One small training run for each budget and size: its final loss."""
    grid = []
    for flops in BUDGETS:
        sizes = model_sizes(flops, count)
        loss = REFIT.loss(sizes, flops / (6 * sizes))
        grid.append((sizes, loss + rng.normal(0, noise, count)))
    return grid


# endregion


# region isoflop
def valley_bottom(sizes: np.ndarray, loss: np.ndarray) -> float:
    """Return a minimum only if the data cover both sides of the valley."""
    x = np.log(sizes)
    a, b, _ = np.polyfit(x, loss, 2)
    low, high = x.min(), x.max()
    tolerance = np.sqrt(np.finfo(float).eps) * np.max(np.abs(loss))
    if a * (high - low) ** 2 <= tolerance:
        return float("nan")
    bottom = -b / (2 * a)
    return float(np.exp(bottom)) if low < bottom < high else float("nan")


def fit_law(grid: list) -> tuple[float, float]:
    """A straight line through the bottoms on log-log axes: N* = k C^slope."""
    bottoms = np.log([valley_bottom(sizes, loss) for sizes, loss in grid])
    slope, intercept = np.polyfit(np.log(BUDGETS), bottoms, 1)
    return float(slope), float(intercept)


def predict(law: tuple[float, float], flops: float | np.ndarray) -> np.ndarray:
    slope, intercept = law
    return np.exp(intercept + slope * np.log(flops))


# endregion


# region bootstrap
def resample(grid: list, rng: np.random.Generator) -> list:
    """Same sizes, new noise: each loss gets a residual drawn from its own valley."""
    new = []
    for sizes, loss in grid:
        curve = np.polyval(np.polyfit(np.log(sizes), loss, 2), np.log(sizes))
        lost = len(sizes) / (len(sizes) - 3)  # a parabola hides part of the noise
        residuals = (loss - curve) * lost**0.5
        new.append((sizes, curve + rng.choice(residuals, len(sizes))))
    return new


def bootstrap(grid: list, rng: np.random.Generator) -> np.ndarray:
    laws = [fit_law(resample(grid, rng)) for _ in range(RESAMPLES)]
    return np.array([law for law in laws if np.isfinite(law).all()])


# endregion


def tokens_per_param(sizes) -> np.ndarray:
    return TARGET / (6 * np.asarray(sizes) ** 2)


def middle_90(values) -> tuple[float, float]:
    """The range that holds the middle 90 percent of the values."""
    low, high = np.percentile(values, [5, 95])
    return float(low), float(high)


def fresh_spread(noise: float, count: int, rng: np.random.Generator) -> tuple:
    """Repeat the whole study 500 times with new noise: the true spread."""
    sizes = [predict(fit_law(run_grid(rng, noise, count)), TARGET) for _ in range(500)]
    return middle_90(tokens_per_param(sizes))


def coverage(studies: int, refits: int, rng: np.random.Generator) -> float:
    """How often the 90 percent range of one study holds the true answer."""
    true_n, _ = REFIT.optimum(TARGET)
    hits = 0
    for _ in range(studies):
        grid = run_grid(rng, NOISE)
        laws = np.array([fit_law(resample(grid, rng)) for _ in range(refits)])
        laws = laws[np.isfinite(laws).all(axis=1)]
        low, high = middle_90(predict(laws.T, TARGET))
        hits += low <= true_n <= high
    return hits / studies


def main() -> None:
    rng = np.random.default_rng(0)
    true_n, true_d = REFIT.optimum(TARGET)
    print(f"target budget {TARGET:.2e} FLOP; small runs from 6e18 to 3e20")
    print(f"truth: N* = {true_n:.3g}, {true_d / true_n:.1f} tokens per parameter")
    exact = fit_law(run_grid(rng, noise=0.0))
    print(f"no noise: slope {exact[0]:.4f}, N* = {predict(exact, TARGET):.3g}")

    grid = run_grid(rng, NOISE)
    law = fit_law(grid)
    print(f"\n{len(BUDGETS)} budgets x {len(grid[0][0])} sizes, noise {NOISE}")
    print("  budget   bottom N   true N*")
    for flops, (sizes, loss) in zip(BUDGETS, grid, strict=True):
        print(
            f"{flops:>8.0e} {valley_bottom(sizes, loss):>10.3g} "
            f"{REFIT.optimum(flops)[0]:>9.3g}"
        )
    guess = predict(law, TARGET)
    print(
        f"fit: slope {law[0]:.3f} (truth {REFIT.beta / (REFIT.alpha + REFIT.beta):.3f})"
        f", N* = {guess:.3g}, {tokens_per_param(guess):.1f} tokens per parameter"
    )

    laws = bootstrap(grid, rng)
    sizes = predict(laws.T, TARGET)
    low, high = middle_90(sizes)
    print(f"bootstrap, {len(laws)} refits, 90 percent of them:")
    slope_low, slope_high = middle_90(laws[:, 0])
    print(f"  slope {slope_low:.3f} to {slope_high:.3f}")
    print(f"  N* {low:.3g} to {high:.3g}")
    lo_t, hi_t = middle_90(tokens_per_param(sizes))
    print(f"  tokens per parameter {lo_t:.1f} to {hi_t:.1f}")

    print("\nsame study repeated 500 times with new noise: tokens per parameter")
    print(" noise  sizes  seeds  runs  90 percent range")
    plans = ((0.01, 5, 1), (0.01, 9, 1), (0.02, 9, 1), (0.01, 9, 2), (0.01, 18, 1))
    table = []
    for noise, count, seeds in plans:
        lo, hi = fresh_spread(noise / seeds**0.5, count, rng)  # mean of the seeds
        runs = count * len(BUDGETS) * seeds
        table.append((noise, count, seeds, runs, lo, hi))
        print(f"{noise:>6} {count:>6} {seeds:>6} {runs:>5}  {lo:5.1f} to {hi:5.1f}")
    share = coverage(400, 200, np.random.default_rng(1))
    print(f"400 new studies: the bootstrap range held the truth in {share:.0%}")

    axis = np.logspace(18, 25, 57)
    band = np.percentile(predict(laws.T[:, :, None], axis), [5, 95], axis=0)
    results.save(
        "ch06_fit",
        {
            "bottoms": [
                [float(f), valley_bottom(s, loss)]
                for f, (s, loss) in zip(BUDGETS, grid, strict=True)
            ],
            "law": law,
            "axis": axis.tolist(),
            "band": band.tolist(),
            "target": TARGET,
            "target_tokens": [lo_t, hi_t],
            "table": table,
        },
    )


if __name__ == "__main__":
    main()
