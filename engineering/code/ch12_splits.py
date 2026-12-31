"""Chapter 12: what a test score says: splits, label noise, and self-made data."""

import random
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from statistics import fmean

from llmeng import results
from llmeng.data import (
    LABELS,
    Ticket,
    make_tickets,
    split_by,
    split_unseen,
)
from llmeng.evaluate import WordCounter, macro_f1, spread

SEEDS = (0, 1, 2)
Split = tuple[list[Ticket], list[Ticket]]


def score(train: list[Ticket], test: list[Ticket]) -> tuple[float, float]:
    """Accuracy and macro F1 of the word counter."""
    model = WordCounter(train)
    truth, predicted = [t.label for t in test], [model.predict(t) for t in test]
    hits = sum(a == b for a, b in zip(truth, predicted, strict=True))
    return hits / len(test), macro_f1(truth, predicted)


# region four-splits
def by_row(tickets: list[Ticket], seed: int) -> Split:
    """The usual random split: each ticket is a group of its own."""
    number = {id(t): i for i, t in enumerate(tickets)}
    return split_by(tickets, lambda t: number[id(t)], seed=seed)


def by_customer(tickets: list[Ticket], seed: int) -> Split:
    return split_by(tickets, lambda t: t.customer, seed=seed)


def by_pattern_naive(tickets: list[Ticket], seed: int) -> Split:
    """Looks correct, but forgets the solved problem inside other tickets."""
    return split_by(tickets, lambda t: t.template, seed=seed)


def by_pattern(tickets: list[Ticket], seed: int) -> Split:
    return split_unseen(tickets, seed=seed)


# endregion


# region wrong-labels
def tired_annotator(tickets: list[Ticket], share: float, seed: int) -> list[Ticket]:
    """A share of the labels becomes a random other topic."""
    rng = random.Random(seed)
    return [
        replace(t, label=rng.choice([x for x in LABELS if x != t.label]))
        if rng.random() < share
        else t
        for t in tickets
    ]


def wrong_guide(tickets: list[Ticket], share: float, seed: int) -> list[Ticket]:
    """A share of the cancellations is always filed under payment."""
    rng = random.Random(seed)
    return [
        replace(t, label="مالی") if t.label == "لغو" and rng.random() < share else t
        for t in tickets
    ]


# endregion


# region generations
def generations(count: int, texts: int, keep_old: bool, seed: int) -> list[int]:
    """How many sentence patterns survive when a model feeds the next model.

    Each draw uses the pattern frequencies in the current corpus.
    The number of copies in a finite sample can differ from the expected count.
    """
    rng = random.Random(seed)
    corpus = [t.template for t in make_tickets(texts, seed)]
    alive = [len(set(corpus))]
    for _ in range(count):
        written = rng.choices(corpus, k=texts)
        corpus = corpus + written if keep_old else written
        alive.append(len(set(corpus)))
    return alive


# endregion


def guess(train: list[Ticket], test: list[Ticket]) -> float:
    """Accuracy of the most common training topic as the only answer."""
    common = Counter(t.label for t in train).most_common(1)[0][0]
    return sum(t.label == common for t in test) / len(test)


def print_splits(corpora: dict[int, list[Ticket]]) -> dict:
    print("word counter on 3,000 tickets, three seeds: mean (lowest to highest)")
    print(f"{'split':<20} {'accuracy':<22} {'macro F1':<22} one fixed guess")
    splits: dict[str, Callable] = {
        "by row": by_row,
        "by customer": by_customer,
        "by pattern, naive": by_pattern_naive,
        "by pattern, clean": by_pattern,
    }
    data = {}
    for name, split in splits.items():
        parts = [split(corpora[seed], seed) for seed in SEEDS]
        accuracy, f1 = zip(*[score(*part) for part in parts], strict=True)
        fixed = [guess(*part) for part in parts]
        data[name] = {"accuracy": accuracy, "guess": fixed}
        print(f"{name:<20} {spread(accuracy):<22} {spread(f1):<22} {spread(fixed)}")
    for seed, tickets in corpora.items():
        train, test = by_pattern_naive(tickets, seed)
        hidden = {t.template for t in test}
        traps = sum(t.solved_template in hidden for t in train)
        print(
            f"seed {seed}: a test pattern hides in {traps} of {len(train):,} ", end=""
        )
        print("training tickets")
    return data


def print_errors(corpora: dict[int, list[Ticket]]) -> None:
    print("\naccuracy on two kinds of test tickets, split by customer")
    for name, solved in (("one problem", False), ("also a solved one", True)):
        runs = []
        for seed in SEEDS:
            train, test = by_customer(corpora[seed], seed)
            chosen = [t for t in test if bool(t.solved_template) == solved]
            runs.append(score(train, chosen)[0])
        print(f"{name:<20} {spread(runs)}")


def compare_labels(trains: dict[int, list[Ticket]], test: list[Ticket]) -> dict:
    """Use the same test rows for all models, before and after the filter."""
    seen = {size: {t.text for t in train} for size, train in trains.items()}
    known = set().union(*seen.values())
    common = [i for i, t in enumerate(test) if t.text not in known]
    if not common:
        raise ValueError("No test text is new to all models.")
    rows = {}
    for size, train in trains.items():
        model = WordCounter(train)
        hits = [model.predict(t) == t.label for t in test]
        rows[size] = {
            "accuracy": sum(hits) / len(test),
            "seen": sum(t.text in seen[size] for t in test) / len(test),
            "common": len(common),
            "correct": sum(hits[i] for i in common),
        }
    return rows


def print_label_count(tests: dict[int, list[Ticket]]) -> list[dict]:
    print("\nmore labels: accuracy on 2,000 test tickets")
    for size in (100, 300, 1_000):
        runs = [score(make_tickets(size, seed), tests[seed])[0] for seed in SEEDS]
        print(f"{size:>7,} labels       {spread(runs)}")
    sizes = (3_000, 30_000)
    comparisons = {}
    for seed in SEEDS:
        trains = {size: make_tickets(size, seed) for size in sizes}
        comparisons[seed] = compare_labels(trains, tests[seed])
    for size in sizes:
        rows = [run[size] for run in comparisons.values()]
        scores = [row["accuracy"] for row in rows]
        seen = fmean(row["seen"] for row in rows)
        unseen = fmean(row["correct"] / row["common"] for row in rows)
        print(f"{size:>7,} labels       {spread(scores)}")
        print(f"  seen text: {seen:.1%}, accuracy on common unseen rows: {unseen:.1%}")
    print("\ncommon unseen rows: correct answers by label count")
    print("seed    rows" + "".join(f"{size:>10,}" for size in sizes))
    saved = []
    for seed, run in comparisons.items():
        common = run[sizes[0]]["common"]
        correct = {str(size): run[size]["correct"] for size in sizes}
        saved.append({"seed": seed, "rows": common, "correct": correct})
        print(f"{seed:>4}{common:>8,}" + "".join(f"{n:>10,}" for n in correct.values()))
    return saved


def print_noise(corpora: dict[int, list[Ticket]], tests: dict[int, list[Ticket]]):
    print("\nwrong labels in training: macro F1 on two tests")
    print(f"{'error':<20} {'correct test':<22} {'test with same error':<22} recall لغو")
    cases = [("none", wrong_guide, 0.0)]
    cases += [(f"random {x:.0%}", tired_annotator, x) for x in (0.1, 0.2, 0.4)]
    cases += [(f"wrong guide {x:.0%}", wrong_guide, x) for x in (0.4, 1.0)]
    for name, flip, share in cases:
        true, same, rare = [], [], []
        for seed in SEEDS:
            train, test = flip(corpora[seed], share, seed), tests[seed]
            true.append(score(train, test)[1])
            same.append(score(train, flip(test, share, seed + 50))[1])
            rare.append(score(train, [t for t in test if t.label == "لغو"])[0])
        print(f"{name:<20} {spread(true):<22} {spread(same):<22} {spread(rare)}")


def print_generations(runs: int = 20) -> dict:
    print("\npatterns that survive, of 40; 400 texts each time, 20 runs")
    data = {}
    for name, keep in (("replace", False), ("accumulate", True)):
        histories = [generations(20, 400, keep, seed) for seed in range(runs)]
        data[name] = histories
        for step in (0, 5, 10, 20):
            alive = spread([history[step] for history in histories], 0)
            print(f"{name:<11} generation {step:>2}   {alive}")
    return data


def main() -> None:
    corpora = {seed: make_tickets(3_000, seed) for seed in SEEDS}
    tests = {seed: make_tickets(2_000, 100 + seed) for seed in SEEDS}
    data = {"splits": print_splits(corpora)}
    print_errors(corpora)
    data["common_unseen"] = print_label_count(tests)
    print_noise(corpora, tests)
    data["generations"] = print_generations()
    results.save("ch12_splits", data)


if __name__ == "__main__":
    main()
