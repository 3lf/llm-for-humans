"""Chapter 17: close the hole that GRPO found, then write many answers per ticket."""

import random
from collections import Counter
from math import comb

from ch16_policy import spread, start_policy
from ch17_grpo import test_tickets, train_and_report, write
from ch17_rl_reasoning import strict
from llmeng import results
from llmeng.data import TOPICS, Ticket

POOL = 32


# region patched
def patched(reply: str, label: str) -> bool:
    """The third try: the sentence must also end with the last words of the rule."""
    ending = TOPICS[label].rule.split()[-3:]
    return strict(reply, label) and reply.split()[-3:] == ending


# endregion


# region pass-at-k
def pass_at_k(answers: list[list[str]], tickets: list[Ticket], k: int) -> float:
    """Chance that k random answers of the pool contain a right one."""
    total = 0.0
    for row, ticket in zip(answers, tickets, strict=True):
        wrong = sum(text != ticket.reply for text in row)
        total += 1 - comb(wrong, k) / comb(len(row), k)
    return total / len(tickets)


def vote(answers: list[list[str]], tickets: list[Ticket], k: int, rounds: int = 200):
    """Self-consistency: the most frequent of k answers wins, without a verifier."""
    rng, hits = random.Random(0), 0
    for row, ticket in zip(answers, tickets, strict=True):
        for _ in range(rounds):
            winner = Counter(rng.sample(row, k)).most_common(1)[0][0]
            hits += winner == ticket.reply
    return hits / (rounds * len(tickets))


# endregion


def main() -> None:
    tickets = test_tickets()
    begin = write(start_policy(), tickets, POOL)
    logs, pools = train_and_report(patched, POOL)
    print("\n     k   start: vote  any right   GRPO: vote         any right")
    curves = []
    for k in (1, 2, 4, 8, 16, 32):
        start = [vote(begin, tickets, k), pass_at_k(begin, tickets, k)]
        after = [[f(pool, tickets, k) for pool in pools] for f in (vote, pass_at_k)]
        curves.append({"k": k, "start": start, "grpo": after})
        print(
            f"{k:>6} {start[0]:>13.2f} {start[1]:>10.2f}   "
            f"{spread(after[0])}  {spread(after[1])}"
        )
    results.save("ch17_patched_verifier", {"patched": logs, "curves": curves})


if __name__ == "__main__":
    main()
