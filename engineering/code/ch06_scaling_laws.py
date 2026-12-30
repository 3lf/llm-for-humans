"""Chapter 6: from a training budget to a model size, with serving in the bill."""

from dataclasses import dataclass

import numpy as np

from llmeng import results
from llmeng.cost import DOLLARS_PER_HOUR, H100, forward_flops
from llmeng.serving import OUTPUT, PROMPT, decode_seconds, prefill_seconds
from llmeng.specs import REF_8B, ModelSpec

TRAIN_MFU = 0.4  # the Llama 3 report gives 38 to 43 percent for its 405B runs
SECONDS_PER_DAY = 86_400

# Llama 3.1 model card, read 2026-12-23: H100-80GB hours of each model.
# https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md
CARD_HOURS = {"405B": 30.84e6, "8B": 1.46e6}
LLAMA_405B_FLOP = 3.8e25  # Llama 3 report, section 1: 405B on 15.6T tokens
LLAMA_TOKENS = 15e12  # "~15 trillion tokens" for the 8B model


# region train-flops
def training_flops(spec: ModelSpec, tokens: float, context: int = 0) -> float:
    """Forward 2 FLOP per weight and token, backward 4: three forward passes."""
    per_token = forward_flops(spec, new_tokens=1, context=context // 2)
    return 3 * per_token * tokens


def device_hours(flops: float, mfu: float = TRAIN_MFU) -> float:
    return flops / (H100.flops * mfu) / 3_600


# endregion


@dataclass(frozen=True)
class Law:
    """L(N, D) = E + A / N^alpha + B / D^beta, with N parameters and D tokens."""

    E: float
    A: float
    alpha: float
    B: float
    beta: float

    # region law
    def loss(self, n: float, d: float) -> float:
        return self.E + self.A * n**-self.alpha + self.B * d**-self.beta

    def optimum(self, flops: float) -> tuple[float, float]:
        """Best (N, D) for C = 6ND: where both terms fall equally fast."""
        a, b = self.alpha, self.beta
        g = (a * self.A / (b * self.B)) ** (1 / (a + b))
        n = g * (flops / 6) ** (b / (a + b))
        return n, flops / (6 * n)

    # endregion

    def search(self, flops: float) -> float:
        """The same optimum by brute force over a fine grid of model sizes."""
        sizes = np.logspace(6, 14, 400_001)
        return float(sizes[np.argmin(self.loss(sizes, flops / (6 * sizes)))])

    # region lifetime
    def tokens_for(self, n: float, target: float) -> float:
        """Training tokens that bring a model of n parameters to the target loss."""
        room = target - self.E - self.A * n**-self.alpha
        return (self.B / room) ** (1 / self.beta) if room > 0 else float("inf")

    def lifetime_best(self, target: float, served: float) -> tuple[float, float]:
        """Size and tokens with the least training plus serving work, equal loss."""
        sizes = np.logspace(8, 12, 40_001)
        tokens = np.array([self.tokens_for(n, target) for n in sizes])
        total = 6 * sizes * tokens + 2 * sizes * served
        best = int(np.argmin(total))
        return float(sizes[best]), float(tokens[best])

    # endregion


# Besiroglu et al. 2024, table 1 (https://arxiv.org/abs/2404.10102), and the values
# that Hoffmann et al. 2022 published for the same fit.
REFIT = Law(E=1.8172, A=482.01, alpha=0.3478, B=2085.43, beta=0.3658)
PUBLISHED = Law(E=1.6934, A=406.4, alpha=0.3392, B=410.7, beta=0.2849)

CASE_GPUS, CASE_DAYS = 256, 30
CASE_SERVED = 10e9 * 365  # ten billion tokens a day for one year


def budget(gpus: int, days: float, mfu: float = TRAIN_MFU) -> float:
    return gpus * H100.flops * mfu * days * SECONDS_PER_DAY


def serving_mfu(spec: ModelSpec = REF_8B, batch: int = 64) -> float:
    """Share of H100 peak that decode uses at the busy point of chapter 5."""
    context = PROMPT + OUTPUT // 2
    work = batch * forward_flops(spec, new_tokens=1, context=context)
    return work / decode_seconds(spec, H100, batch, context) / H100.flops


def prefill_mfu(spec: ModelSpec = REF_8B) -> float:
    """Share of H100 peak that the prefill of one standard request uses."""
    work = forward_flops(spec, new_tokens=PROMPT, context=PROMPT // 2)
    return work / prefill_seconds(spec, H100, PROMPT) / H100.flops


def print_training_cost() -> None:
    print(f"8B on H100, {TRAIN_MFU:.0%} MFU, {DOLLARS_PER_HOUR} USD/h")
    print("  tokens       FLOP   H100 hours        USD")
    for tokens in (160e9, 15e12):
        flops = training_flops(REF_8B, tokens)
        hours = device_hours(flops)
        cost = hours * DOLLARS_PER_HOUR
        print(f"{tokens:>8.3g} {flops:>10.2e} {hours:>12,.0f} {cost:>10,.0f}")

    print("\nformula against the Llama 3.1 model card (H100 hours)")
    for name, flops in (
        ("405B", LLAMA_405B_FLOP),
        ("8B", training_flops(REF_8B, LLAMA_TOKENS)),
    ):
        ours, card = device_hours(flops), CARD_HOURS[name]
        print(
            f"{name:>5}: formula {ours / 1e6:5.2f}M, card {card / 1e6:5.2f}M, "
            f"ratio {card / ours:.2f}, MFU implied {TRAIN_MFU * ours / card:.0%}"
        )

    print("\nextra training work for attention relative to 6ND, 8B model")
    for context in (2_048, 8_192, 32_768):
        full = training_flops(REF_8B, 1, context)
        plain = training_flops(REF_8B, 1)
        print(f"  context {context:>6,}: {full / plain - 1:5.1%}")


def print_valley(law: Law, flops: float) -> list[tuple]:
    best_n, best_d = law.optimum(flops)
    print(f"\none budget of {flops:.2e} FLOP, five ways to spend it")
    print("        N          D     D/N   loss")
    rows = []
    for n in (5e9, 15e9, best_n, 150e9, 500e9):
        d = flops / (6 * n)
        rows.append((n, d, law.loss(n, d)))
        print(f"{n:>9.3g} {d:>10.3g} {d / n:>7.1f} {law.loss(n, d):>6.3f}")
    return rows


def print_optimum() -> None:
    print("\noptimum: formula against a search over 400,001 sizes")
    print("  budget     N*     search     D*    D/N   D/N published fit")
    for flops in (1e21, 1e23, 1e25):
        n, d = REFIT.optimum(flops)
        pn, pd = PUBLISHED.optimum(flops)
        found = REFIT.search(flops)
        print(
            f"{flops:>8.0e} {n:>8.3g} {found:>8.3g} {d:>8.3g} "
            f"{d / n:>6.1f} {pd / pn:>8.1f}"
        )
    a = REFIT.beta / (REFIT.alpha + REFIT.beta)
    print(f"N* grows as C^{a:.3f}, D* as C^{1 - a:.3f}")
    print(
        f"ten times the budget: N x{10**a:.2f} and D x{10 ** (1 - a):.2f} "
        f"(Kaplan 2020: N x{10**0.73:.2f} and D x{10**0.27:.2f})"
    )


def cheapest_budget(law: Law, target: float) -> float:
    """The smallest budget whose optimal model reaches the target loss."""
    low, high = 1e15, 1e30
    for _ in range(200):
        middle = (low * high) ** 0.5
        if law.loss(*law.optimum(middle)) <= target:
            high = middle
        else:
            low = middle
    return high


def print_flatness(flops: float) -> list[tuple]:
    best_n, best_d = REFIT.optimum(flops)
    best = REFIT.loss(best_n, best_d)
    print(f"\nsmaller than the optimum, same budget {flops:.2e} FLOP")
    print(" smaller   N          D      D/N  loss up  same loss at  serving work")
    rows = []
    for factor in (1, 2, 3, 4, 8):
        n = best_n / factor
        d = flops / (6 * n)
        extra = REFIT.loss(n, d) - best
        equal = cheapest_budget(REFIT, best + extra) / flops
        rows.append((factor, n, extra))
        print(
            f"{factor:>6}x {n:>8.3g} {d:>10.3g} {d / n:>6.0f} "
            f"{extra:>+8.3f} {equal:>6.0%} budget {1 / factor:>12.0%}"
        )
    return rows


def print_overtraining() -> None:
    mfu = serving_mfu()
    n, d = REF_8B.params, LLAMA_TOKENS
    flops = 6 * n * d
    target = REFIT.loss(n, d)
    best = REFIT.optimum(flops)
    print(f"\nan 8B model on 15T tokens: {d / n:,.0f} tokens per parameter")
    print(f"  its loss by the law: {target:.3f} with {flops:.2e} FLOP")
    print(f"  best for that budget: {best[0]:.3g} on {best[1]:.3g}", end="")
    print(f", loss {REFIT.loss(*best):.3f}")
    cheap = cheapest_budget(REFIT, target)
    cn, cd = REFIT.optimum(cheap)
    print(
        f"  same loss at the optimum: {cn:.3g} on {cd:.3g}, "
        f"{cheap / flops:.0%} of the training work"
    )
    tokens = (flops - cheap) / (2 * (cn - n))
    print(f"  serving tokens until the 8B model is cheaper: {tokens:.2g} (FLOP)")
    print(
        f"  decode on H100 uses {mfu:.1%} of peak, training {TRAIN_MFU:.0%}: "
        f"{tokens * mfu / TRAIN_MFU:.2g} tokens (H100 hours)"
    )
    pre = prefill_mfu()
    print(
        f"  break-even S = 3D in FLOP; in H100 hours {3 * mfu / TRAIN_MFU:.2f} D "
        f"for decode, {3 * pre / TRAIN_MFU:.2f} D for prefill ({pre:.0%} of peak)"
    )


def print_lifetime(flops: float) -> list[tuple]:
    target = REFIT.loss(*REFIT.optimum(flops))
    base_n, base_d = REFIT.optimum(flops)
    print(f"\nequal loss {target:.3f} (optimum of {flops:.0e} FLOP), whole lifetime")
    print("   served      N         D     D/N  training  lifetime work saved")
    rows = []
    for served in (0, 1e12, 1e13):
        n, d = REFIT.lifetime_best(target, served)
        mine = 6 * n * d + 2 * n * served
        theirs = 6 * base_n * base_d + 2 * base_n * served
        rows.append((served, n, d))
        print(
            f"{served:>9.0e} {n:>8.3g} {d:>9.3g} {d / n:>6.0f} "
            f"{6 * n * d / flops:>8.2f}x {max(0.0, 1 - mine / theirs):>8.0%}"
        )
    return rows


def print_case() -> None:
    flops = budget(CASE_GPUS, CASE_DAYS)
    mfu = serving_mfu()
    best_n, best_d = REFIT.optimum(flops)
    best = REFIT.loss(best_n, best_d)
    train_hours = device_hours(flops)
    print(
        f"\ncase: {CASE_GPUS} H100 for {CASE_DAYS} days = {flops:.2e} FLOP, "
        f"{train_hours:,.0f} hours; {CASE_SERVED:.3g} tokens served"
    )
    print(" smaller      N        D  loss up  serving hours  total hours")
    for factor in (1, 2, 3, 4):
        n = best_n / factor
        d = flops / (6 * n)
        serve = device_hours(2 * n * CASE_SERVED, mfu)
        print(
            f"{factor:>6}x {n:>8.3g} {d:>8.3g} {REFIT.loss(n, d) - best:>+7.3f} "
            f"{serve:>14,.0f} {train_hours + serve:>12,.0f}"
        )


def main() -> None:
    print_training_cost()
    case = budget(CASE_GPUS, CASE_DAYS)
    valley = print_valley(REFIT, case)
    print_optimum()
    flat = print_flatness(case)
    print_overtraining()
    lifetime = print_lifetime(1e23)
    print_case()
    results.save(
        "ch06_scaling_laws", {"valley": valley, "flat": flat, "lifetime": lifetime}
    )


if __name__ == "__main__":
    main()
