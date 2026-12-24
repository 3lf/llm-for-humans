"""A small evaluation kit: a baseline, macro F1, and an honest comparison."""

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from statistics import fmean

from llmeng.data import Ticket


class WordCounter:
    """Naive Bayes on words: the baseline that a language model has to beat."""

    def __init__(self, tickets: list[Ticket], smoothing: float = 0.1):
        self.classes = Counter(t.label for t in tickets)
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        for ticket in tickets:
            self.counts[ticket.label].update(ticket.text.split())
        self.smoothing = smoothing
        self.vocab = len({w for words in self.counts.values() for w in words})
        self.totals = {
            label: words.total() + smoothing * self.vocab
            for label, words in self.counts.items()
        }

    def predict(self, ticket: Ticket) -> str:
        def score(label: str) -> float:
            words = self.counts[label]
            likelihood = sum(
                math.log((words[w] + self.smoothing) / self.totals[label])
                for w in ticket.text.split()
            )
            return math.log(self.classes[label]) + likelihood

        return max(self.classes, key=score)


# region macro-f1
def macro_f1(truth: Sequence[str], predicted: Sequence[str]) -> float:
    """Mean F1 of the classes, so a rare class counts as much as a common one."""
    scores = []
    for label in set(truth):
        pairs = list(zip(truth, predicted, strict=True))
        hits = sum(t == label and p == label for t, p in pairs)
        found = sum(p == label for _, p in pairs)
        actual = sum(t == label for t, _ in pairs)
        scores.append(2 * hits / (found + actual))
    return sum(scores) / len(scores)


# endregion


def topic_f1(tickets: Sequence[Ticket], predicted: Sequence[str]) -> float:
    return macro_f1([t.label for t in tickets], predicted)


def low_high(values: Sequence[float], digits: int = 2) -> str:
    """Lowest and highest value of several seeds."""
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def spread(values: Sequence[float], digits: int = 2) -> str:
    """Mean of several seeds, then the lowest and the highest value."""
    return f"{fmean(values):.{digits}f} ({low_high(values, digits)})"


# region paired-interval
def paired_interval(
    a: Sequence[float], b: Sequence[float], samples: int = 2_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of b - a with a 95% bootstrap interval over the test items.

    a[i] and b[i] are the scores of two systems on the same item i.
    """
    differences = [y - x for x, y in zip(a, b, strict=True)]
    rng, n = random.Random(seed), len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    low, high = means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
    return sum(differences) / n, low, high


# endregion
