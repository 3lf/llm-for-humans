"""Chapter 24: is the new version better, how sure are we, and do we release it?"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ch22_hardware import RENT
from ch23_benchmarking import Engine
from ch23_engines import best_rate
from llmeng import results
from llmeng.cost import H100, RTX_4090, Device, max_sequences
from llmeng.data import LABELS
from llmeng.evaluate import paired_interval
from llmeng.serving import OUTPUT, PROMPT, SHARED_PREFIX
from llmeng.specs import REF_8B

Array = np.ndarray
Interval = tuple[float, float, float]  # estimate, low, high


def decode(text: str) -> Array:
    return np.array([int(c) for c in text])


def matrix(rows: list[str]) -> Array:
    return np.array([[float(v) for v in row.split()] for row in rows])


# region half-width
def half_width(share: float, tickets: int) -> float:
    """Half of the 95% interval of a share that was counted on n tickets."""
    return 1.96 * math.sqrt(share * (1 - share) / tickets)


# endregion


# region mcnemar
def mcnemar(old_right: Array, new_right: Array) -> tuple[int, int, float]:
    """Only the tickets where the versions disagree carry information.

    If both versions were equal, each of them would be a fair coin.
    """
    broken = int((old_right & ~new_right).sum())
    fixed = int((~old_right & new_right).sum())
    n, k = broken + fixed, min(broken, fixed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return broken, fixed, min(1.0, 2 * tail)


# endregion


# region tickets-needed
def tickets_needed(disagree: float, change: float) -> int:
    """Normal approximation for 80% power at the 5% level.

    disagree: share of the tickets where exactly one version is right.
    """
    spread = math.sqrt(disagree - change**2)
    return math.ceil(((1.96 * math.sqrt(disagree) + 0.84 * spread) / change) ** 2)


# endregion


def _mcnemar_power(tickets: int, disagree: float, change: float) -> Array:
    """Power of the exact two-sided test at 5% for each sample size up to tickets."""
    if not 0 < disagree <= 1 or not abs(change) <= disagree:
        raise ValueError("Check the probabilities of a fix and a new error.")
    fix = (disagree + change) / (2 * disagree)
    null = actual = counts = np.array([1.0])
    conditional = np.zeros(tickets + 1)
    power = np.zeros(tickets + 1)
    for n in range(1, tickets + 1):
        # For n disagreements, each version can win the two-sided test.
        null = np.convolve(null, [0.5, 0.5])
        actual = np.convolve(actual, [1 - fix, fix])
        tail = null.cumsum()
        reject = 2 * np.minimum(tail, tail[::-1]) <= 0.05
        conditional[n] = actual[reject].sum()
        # For n tickets, average over all possible counts of disagreements.
        counts = np.convolve(counts, [1 - disagree, disagree])
        power[n] = counts @ conditional[: n + 1]
    return power


# region cluster-interval
def confusion(truth: Array, answers: Array, groups: Array) -> Array:
    """Counts [group, true topic, predicted topic]."""
    _, groups = np.unique(groups, return_inverse=True)
    counts = np.zeros((groups.max() + 1, len(LABELS), len(LABELS)))
    np.add.at(counts, (groups, truth, answers), 1)
    return counts


def macro_f1_of(counts: Array) -> Array:
    """Macro F1 of confusion matrices [..., true, predicted]."""
    hits = np.diagonal(counts, axis1=-2, axis2=-1)
    actual, found = counts.sum(-1), counts.sum(-2)
    scores = 2 * hits / np.maximum(actual + found, 1)
    return scores.sum(-1) / (actual > 0).sum(-1)


def found_share(counts: Array, topic: int) -> Array:
    """Recall: the share of the tickets of one topic that were found."""
    actual = counts[..., topic, :].sum(-1)
    return counts[..., topic, topic] / np.where(actual > 0, actual, np.nan)


def change_of(
    metric: Callable[[Array], Array],
    truth: Array,
    old: Array,
    new: Array,
    groups: Array,
    samples: int = 2_000,
) -> Interval:
    """Change of a metric with a 95% interval. Whole customers are drawn again."""
    a, b = confusion(truth, old, groups), confusion(truth, new, groups)
    n, rng = len(a), np.random.default_rng(0)
    times_drawn = rng.multinomial(n, [1 / n] * n, samples)
    before, after = (np.einsum("sg,gtp->stp", times_drawn, c) for c in (a, b))
    low, high = np.quantile(metric(after) - metric(before), [0.025, 0.975])
    return float(metric(b.sum(0)) - metric(a.sum(0))), float(low), float(high)


# endregion


# region calibration
def softmax(logits: Array, temperature: float = 1.0) -> Array:
    scaled = logits / temperature
    powers = np.exp(scaled - scaled.max(1, keepdims=True))
    return powers / powers.sum(1, keepdims=True)


def topic_loss(logits: Array, truth: Array, temperature: float) -> float:
    chosen = softmax(logits, temperature)[np.arange(len(truth)), truth]
    return -np.log(chosen).mean()


def fit_temperature(logits: Array, truth: Array) -> float:
    """The one number that makes the true topics most probable on tuning data."""

    return min(np.arange(0.5, 5, 0.01), key=lambda t: topic_loss(logits, truth, t))


def calibration_error(confidence: Array, right: Array, bins: int = 10) -> float:
    """Mean gap between confidence and accuracy (ECE), in bins of equal size."""
    parts = np.array_split(np.argsort(confidence), bins)
    gaps = [abs(confidence[p].mean() - right[p].mean()) * len(p) for p in parts]
    return sum(gaps) / len(right)


# endregion


# region rogan-gladen
def corrected_share(
    accepts: float, tickets: int, sees_good: float, sees_bad: float, labels: int
) -> Interval:
    """True share of good answers behind the verdicts of a judge that makes errors.

    sees_good: share of the good answers that the judge accepts.
    sees_bad: share of the bad answers that the judge rejects.
    Both were counted on `labels` answers of each kind that people had labelled.
    """
    power = sees_good + sees_bad - 1  # 1: perfect, 0: a coin
    if power <= 0:
        raise ValueError("The judge must do better than chance.")
    share = (accepts + sees_bad - 1) / power
    variance = (
        accepts * (1 - accepts) / tickets
        + share**2 * sees_good * (1 - sees_good) / labels
        + (1 - share) ** 2 * sees_bad * (1 - sees_bad) / labels
    )
    error = 1.96 * math.sqrt(variance) / power
    return share, share - error, share + error


# endregion


def canary_size(before: float, after: float) -> int:
    """Answers in each arm for 80% power at the 5% level: two separate groups."""
    variance = before * (1 - before) + after * (1 - after)
    return math.ceil((1.96 + 0.84) ** 2 * variance / (after - before) ** 2)


# region gate
@dataclass(frozen=True)
class Check:
    """One line of the gate: how much may this number get worse, at most?"""

    name: str
    change: Interval  # positive is better
    margin: float  # written down before the test: 0.01 allows a loss of one point

    @property
    def verdict(self) -> str:
        _, low, high = self.change
        if not all(map(math.isfinite, self.change)) or low > high:
            return "not sure"
        if low >= -self.margin:
            return "pass"
        return "fail" if high < -self.margin else "not sure"


def decide(checks: list[Check]) -> str:
    if not checks:
        return "collect more data"
    verdicts = {check.verdict for check in checks}
    if "fail" in verdicts:
        return "reject"
    return "collect more data" if "not sure" in verdicts else "release"


# endregion


# region frontier
def frontier(options: dict[str, tuple[float, ...]]) -> list[str]:
    """Options that no other option beats or equals on every axis."""

    def beaten(name: str) -> bool:
        mine = options[name]
        return any(
            other != mine and all(o >= m for o, m in zip(other, mine, strict=True))
            for other in options.values()
        )

    return [name for name in options if not beaten(name)]


# endregion


# region peeking
def false_alarms(looks: int, tickets: int = 14_000, runs: int = 4_000) -> float:
    """Share of A/A tests that report a winner when we look several times."""
    rng = np.random.default_rng(0)
    size = tickets // looks
    counts = rng.binomial(size, 0.02, (2, runs, looks)).cumsum(-1)
    seen = size * np.arange(1, looks + 1)
    a, b = counts / seen
    pooled = (a + b) / 2
    error = np.sqrt(np.maximum(2 * pooled * (1 - pooled) / seen, 1e-12))
    return float((np.abs(a - b) > 1.96 * error).any(-1).mean())


# endregion


@dataclass
class Trial:
    """The saved answers of every candidate on the same test tickets."""

    truth: Array
    clean: Array  # the truth without label noise: a real team cannot see it
    groups: Array
    answers: dict[str, Array]

    def right(self, name: str) -> Array:
        return self.answers[name] == self.truth

    def first(self, tickets: int) -> "Trial":
        answers = {name: a[:tickets] for name, a in self.answers.items()}
        _, groups = np.unique(self.groups[:tickets], return_inverse=True)
        return Trial(self.truth[:tickets], self.clean[:tickets], groups, answers)

    def change(self, metric: Callable[[Array], Array], old: str, new: str) -> Interval:
        pair = self.answers[old], self.answers[new]
        return change_of(metric, self.truth, *pair, self.groups)


def load_trial(data: dict) -> Trial:
    _, groups = np.unique(data["customers"].split(), return_inverse=True)
    answers = {name: decode(text) for name, text in data["answers"].items()}
    return Trial(decode(data["truth"]), decode(data["clean"]), groups, answers)


def points(interval: Interval) -> str:
    value, low, high = (100 * v for v in interval)
    return f"{value:>+5.1f} points, 95% interval {low:+.1f} to {high:+.1f}"


def separate_interval(a: Array, b: Array) -> Interval:
    """The usual mistake: two separate tests, two separate errors."""
    error = 1.96 * math.sqrt(a.var() / len(a) + b.var() / len(b))
    change = b.mean() - a.mean()
    return change, change - error, change + error


def print_comparison(trial: Trial) -> dict:
    count = len(trial.truth)
    customers = trial.groups.max() + 1
    print(f"old against new version, {count:,} test tickets, {customers:,} customers")
    for name in ("words", "old-0", "new-0"):
        share = trial.right(name).mean()
        score = macro_f1_of(
            confusion(trial.truth, trial.answers[name], trial.groups).sum(0)
        )
        print(
            f" {name:<6} accuracy {100 * share:.1f} +/- "
            f"{100 * half_width(share, count):.1f}   macro F1 {100 * score:.1f}"
        )
    old, new = trial.right("old-0"), trial.right("new-0")
    a, b = old.astype(float), new.astype(float)
    separate, paired = separate_interval(a, b), paired_interval(a, b)
    broken, fixed, p_value = mcnemar(old, new)
    print(f" accuracy, two separate tests   {points(separate)}")
    print(f" accuracy, the same tickets     {points(paired)}")
    f1 = trial.change(macro_f1_of, "old-0", "new-0")
    print(f" macro F1, whole customers      {points(f1)}")
    print(f" McNemar: {broken} broken, {fixed} fixed, p = {p_value:.2g}")

    print("\nthe labels have errors too")
    print(
        f" a perfect model would score {100 * (trial.clean == trial.truth).mean():.1f}"
    )
    counts = confusion(trial.truth, trial.clean, trial.groups).sum(0)
    rare = int(np.bincount(trial.truth).argmin())
    print(f" and would find {100 * found_share(counts, rare):.0f}% of the rarest topic")
    for name in ("old-0", "new-0"):
        clean = (trial.answers[name] == trial.clean).mean()
        print(f" {name} against the clean labels: {100 * clean:.1f}")

    wrong = ~new
    wrong_label = wrong & (trial.answers["new-0"] == trial.clean)
    print(
        f" new-0: {wrong.sum()} errors, and {wrong_label.sum()} are errors of the label"
    )
    kept = (new & (trial.truth != rare)).mean()
    print(f" new-0 without one right answer on the rarest topic: {100 * kept:.1f}")

    print("\naccuracy of three training seeds")
    for name in ("old", "new"):
        shares = [100 * trial.right(f"{name}-{seed}").mean() for seed in range(3)]
        print(f" {name}: " + "  ".join(f"{s:.1f}" for s in shares))
    return {"separate": separate, "paired": paired}


def print_power() -> None:
    print("\nnormal approximation for accuracy (80% power, 5% level)")
    shares = (0.05, 0.1, 0.2)
    print(" versions disagree on" + "".join(f"{100 * d:>9.0f}%" for d in shares))
    for change in (0.03, 0.02, 0.01, 0.005):
        cells = "".join(f"{tickets_needed(d, change):>10,}" for d in shares)
        print(f" change {100 * change:.1f} points   {cells}")
    ours = tickets_needed(0.019, 0.01)
    print(f" our two versions disagree on 1.9%: {ours:,} tickets for 1 point")
    power = _mcnemar_power(2_000, 0.019, 0.01)
    needed = np.flatnonzero(power >= 0.8)[0]
    print(f" exact McNemar: {100 * power[ours]:.2f}% power at {ours:,} tickets")
    print(f" first sample size with at least 80% power: {needed:,}")
    print(f" two separate tests, 90% to 91%: {canary_size(0.90, 0.91):,} tickets each")
    print(" no bad answer in N: the bad share can still be")
    for n in (50, 300, 1_000):
        print(f"  N = {n:>5,}: {100 * (1 - 0.05 ** (1 / n)):.1f}%")


def print_calibration(data: dict, trial: Trial) -> dict:
    """One model stopped in time, the other one learned its tickets by heart."""
    other, tune_truth = results.load("ch24_memorized"), decode(data["tune_truth"])
    print(f"\ncalibration, temperature from {len(tune_truth):,} tuning tickets")
    print("                     confidence   accuracy   ECE   loss   above 99%: right")
    table = {}
    for model, source in (("new-0", data), ("memorized", other)):
        truth, logits = decode(source["truth"]), matrix(source["logits"])
        fitted = fit_temperature(matrix(source["tune_logits"]), tune_truth)
        right = logits.argmax(1) == truth
        for t in (1.0, fitted):
            sure = softmax(logits, t).max(1)
            error, certain = calibration_error(sure, right), sure > 0.99
            print(
                f" {model:<10} T = {t:.2f}{100 * sure.mean():>10.1f}"
                f"{100 * right.mean():>11.1f}{100 * error:>6.1f}"
                f"{topic_loss(logits, truth, t):>7.2f}"
                + (
                    f"{100 * certain.mean():>7.0f}%: {100 * right[certain].mean():.0f}%"
                    if certain.any()
                    else "      0%"
                )
            )
            bins = np.array_split(np.argsort(sure), 10)
            key = f"{model}{' scaled' if t != 1 else ''}"
            table[key] = [[float(sure[b].mean()), float(right[b].mean())] for b in bins]
    print_new_customers(other, trial)
    print_referral(matrix(data["logits"]), trial)
    return table


def print_new_customers(memorized: dict, trial: Trial) -> None:
    """The tickets that the model learned by heart come first in the test."""
    truth = decode(memorized["truth"])
    leaked = len(trial.truth) - len(truth)
    new = ~np.isin(trial.groups[leaked:], trial.groups[:leaked])
    right = matrix(memorized["logits"]).argmax(1) == truth
    old = trial.right("old-0")[leaked:]
    scores = [100 * share.mean() for share in (right[new], old[new])]
    print(f" customers without a leaked ticket, {new.sum():,} tickets:")
    print("  memorized {:.1f}, old version {:.1f}".format(*scores))


def print_referral(logits: Array, trial: Trial) -> None:
    wrong = logits.argmax(1) != trial.clean
    order = np.argsort(softmax(logits).max(1))
    print(
        f" new-0 has {wrong.sum()} real errors; the least sure tickets go to a person"
    )
    for share in (0.01, 0.02, 0.05):
        sent = order[: round(share * len(order))]
        print(
            f"  {len(sent):>4} tickets ({100 * share:.0f}%): {wrong[sent].sum()} errors"
        )


# name: (true share of good replies, judge accepts good, judge rejects bad)
JUDGED = {"old": (0.80, 0.90, 0.80), "new": (0.78, 0.95, 0.65)}


def judge_once(rng: np.random.Generator, tickets: int, labels: int) -> dict:
    """What a team can see: verdicts on many replies, errors on few labelled ones."""
    seen = {}
    for name, (good, sees_good, sees_bad) in JUDGED.items():
        accepts = good * sees_good + (1 - good) * (1 - sees_bad)
        errors = [rng.binomial(labels, q) / labels for q in (sees_good, sees_bad)]
        seen[name] = (rng.binomial(tickets, accepts) / tickets, *errors)
    return seen


def print_judge(tickets: int = 1_000, labels: int = 200, runs: int = 2_000) -> dict:
    """The judge is invented, with known errors: so the true answer is known too."""
    print(
        f"\na judge that likes the style of the new version, {tickets:,} replies each"
    )
    print("       true   judge says    corrected, own labels    with labels of old")
    seen = judge_once(np.random.default_rng(0), tickets, labels)
    saved = {}
    for name, (judged, *errors) in seen.items():
        saved[name] = [corrected_share(judged, tickets, *errors, labels)]
        saved[name].append(corrected_share(judged, tickets, *seen["old"][1:], labels))
        cells = [[f"{100 * v:.0f}" for v in x] for x in saved[name]]
        text = "".join(f"{f'{v} ({a} to {b})':>23}" for v, a, b in cells)
        print(f" {name:<4}{100 * JUDGED[name][0]:>6.0f}{100 * judged:>13.1f}{text}")
    rng, gaps = np.random.default_rng(4), []
    for _ in range(runs):
        old, new = judge_once(rng, tickets, labels).values()
        fixed_old = corrected_share(old[0], tickets, *old[1:], labels)[0]
        own = corrected_share(new[0], tickets, *new[1:], labels)[0]
        shared = corrected_share(new[0], tickets, *old[1:], labels)[0]
        gaps.append((new[0] - old[0], own - fixed_old, shared - fixed_old))
    print(f" new minus old in {runs:,} repeats (true: -2), and how often new wins")
    names = "judge says", "corrected, own labels", "with labels of old"
    for name, gap in zip(names, np.array(gaps).T, strict=True):
        print(f"  {name:<22}{100 * gap.mean():>+5.1f}{100 * (gap > 0).mean():>8.1f}%")
    return saved


def print_canary() -> None:
    print("\nA/A test, 14 days, 1,000 answers a day in each arm, bad share 2%")
    for looks in (1, 14):
        alarms = 100 * false_alarms(looks)
        print(f" {looks:>2} look(s): a false winner in {alarms:.0f}% of the tests")
    print(" answers in each arm to see the bad share grow from 2%")
    for bad in (0.021, 0.025, 0.03, 0.04, 0.06):
        print(f"  to {100 * bad:.1f}%: {canary_size(0.02, bad):>8,}")


# Weights with one 16-bit scale for each group of 32, as in ch24_models.rounded().
FORMATS = {
    "BF16": ("new-0", 16.0),
    "INT8": ("int8", 8.5),
    "INT4": ("int4", 4.5),
    "INT2": ("int2", 2.5),
}
PEAK = 12  # tickets per second


def print_options(trial: Trial) -> dict:
    """Quality is measured on the small model, speed is calculated for the 8B."""
    print("\n8B on RTX 4090: tickets on the way, tok/s of one user, tok/s of the GPU")
    options = {}
    for name, (answers, bits) in FORMATS.items():
        quality = round(100 * trial.right(answers).mean(), 1)
        most = max_sequences(REF_8B, RTX_4090, PROMPT + OUTPUT, bits)
        for batch in (1, 16, most):
            engine = Engine(RTX_4090, weight_bits=bits)
            step = engine.seconds(batch, 1, PROMPT + OUTPUT // 2)
            options[f"{name} x {batch}"] = (1 / step, batch / step, quality)
    # The test cannot see less than one point, so the frontier counts whole points.
    whole = {name: (o[0], o[1], round(o[2])) for name, o in options.items()}
    two = frontier({name: (o[0], o[2]) for name, o in whole.items()})
    three = frontier(whole)
    print("               one user     GPU   accuracy   two axes   three axes")
    for name, (user, total, quality) in options.items():
        marks = ("yes" if name in names else "-" for names in (two, three))
        print(
            f" {name:<12}{user:>9.0f}{total:>9,.0f}{quality:>10.1f}"
            + "".join(f"{mark:>11}" for mark in marks)
        )
    return options


def print_capacity() -> dict[str, float]:
    print(f"\npeak {PEAK} tickets/s, 95% inside the promise, prefix cache on")
    print("        tickets/s of one GPU   GPUs   with one spare   USD per day")
    plans = {name: (RTX_4090, bits) for name, (_, bits) in FORMATS.items()}
    plans["BF16, one H100"] = (H100, 16.0)
    return {name: print_plan(name, *plan) for name, plan in plans.items()}


def print_plan(name: str, device: Device, bits: float) -> float:
    engine = {"device": device, "weight_bits": bits, "cached": SHARED_PREFIX}
    rate = best_rate(engine)
    needed = math.ceil(PEAK / rate)
    cost = (needed + 1) * 24 * RENT[device.name]
    print(f" {name:<15}{rate:>6.1f}{needed:>12}{needed + 1:>15}{cost:>16.0f}")
    return rate


CANCELLATION = LABELS.index("لغو")  # The team chose this topic before the test.


def gate_of(trial: Trial, name: str) -> list[Check]:
    """Three limits that the team wrote down before it saw the results."""

    def cancellation_recall(counts: Array) -> Array:
        return found_share(counts, CANCELLATION)

    return [
        Check("macro F1", trial.change(macro_f1_of, "old-0", name), 0.005),
        Check("cancellation", trial.change(cancellation_recall, "old-0", name), 0.02),
        Check("cost of rounding", trial.change(macro_f1_of, "new-0", name), 0.01),
    ]


def print_gate(trial: Trial) -> dict:
    print("\nrelease gate against the version in production (old, seed 0)")
    intervals = {}
    for tickets in (1_000, len(trial.truth)):
        part = trial.first(tickets)
        cancellations = np.count_nonzero(part.truth == CANCELLATION)
        print(f"{tickets:,} test tickets, {cancellations} cancellations")
        for name in (
            ("int4",) if tickets == 1_000 else ("new-0", "int8", "int4", "int2")
        ):
            checks = gate_of(part, name)
            print(f" {name}: {decide(checks)}")
            for check in checks:
                line = f"   {check.name:<17}{points(check.change):<48}{check.verdict}"
                print(line)
            intervals[f"{name} {tickets}"] = [c.change for c in checks]
    return intervals


def print_first_week(trial: Trial) -> None:
    print("\nafter the release, 1,000 tickets a day")
    cancellation_share = (trial.truth == CANCELLATION).mean()
    for name, share in (
        ("cancellation", cancellation_share),
        ("sent to a person", 0.02),
    ):
        noise = 3 / 1.96 * half_width(share, 1_000)  # three standard errors
        print(f" {name:<17}{100 * share:.1f}% +/- {100 * noise:.1f}: outside, alarm")


def main() -> None:
    data = results.load("ch24_models")
    trial = load_trial(data)
    saved = {"comparison": print_comparison(trial)}
    print_power()
    saved["calibration"] = print_calibration(data, trial)
    saved["judge"] = print_judge()
    print_canary()
    saved["options"] = print_options(trial)
    saved["rates"] = print_capacity()
    saved["gate"] = print_gate(trial)
    print_first_week(trial)
    results.save("ch24_evaluation_release", saved)


if __name__ == "__main__":
    main()
