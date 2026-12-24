"""Chapter 24: a model that saw a part of the test, and what its score is worth.

Three trainings of 600 steps: about 50 seconds on a laptop GPU.
"""

from ch24_models import (
    LABEL_NOISE,
    LABELS,
    clean_label,
    digits,
    fine_tune,
    number_rows,
    three_parts,
)
from llmeng import results
from llmeng.data import Ticket, make_tickets
from llmeng.tasks import all_topic_logits, predict_topics

HONEST, LEAKED, STEPS = 1_000, 1_000, 600


def accuracy(answers: list[str], tickets: list[Ticket]) -> float:
    pairs = zip(answers, tickets, strict=True)
    return 100 * sum(a == t.label for a, t in pairs) / len(tickets)


def main() -> None:
    pool = make_tickets(17_000, seed=24, label_noise=LABEL_NOISE)
    train, tune, test = three_parts(pool)
    seen, unseen = test[:LEAKED], test[LEAKED:]
    print(f"{HONEST:,} training tickets + {LEAKED:,} tickets of the test")
    print("accuracy, %      leaked tickets   other test tickets")
    ceiling = [
        accuracy([LABELS[clean_label(t)] for t in part], part)
        for part in (seen, unseen)
    ]
    print(f" best possible{ceiling[0]:>14.1f}{ceiling[1]:>20.1f}")
    for seed in range(3):
        model = fine_tune(train[:HONEST] + seen, seed, STEPS)
        scores = [accuracy(predict_topics(model, x), x) for x in (seen, unseen)]
        print(f" seed {seed}{scores[0]:>21.1f}{scores[1]:>20.1f}")
        if seed == 0:
            logits, tuning = (all_topic_logits(model, x) for x in (unseen, tune))
    results.save(
        "ch24_memorized",
        {
            "truth": digits([LABELS.index(t.label) for t in unseen]),
            "logits": number_rows(logits),
            "tune_logits": number_rows(tuning),
        },
    )


if __name__ == "__main__":
    main()
