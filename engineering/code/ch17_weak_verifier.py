"""Chapter 17: the same GRPO with two bad rewards: a weak verifier, and a coin.

Everything else is equal to ch17_grpo.py, so the reward is the only difference.
"""

import random

from ch17_grpo import train_and_report
from ch17_rl_reasoning import contains_number
from llmeng import results

COIN = random.Random(0)


# region coin
def coin(reply: str, label: str) -> bool:
    """The control experiment: a reward that knows nothing about the answer."""
    return COIN.random() < 0.5


# endregion


def main() -> None:
    saved = {
        "contains_number": train_and_report(contains_number)[0],
        "coin": train_and_report(coin, show_examples=False)[0],
    }
    results.save("ch17_weak_verifier", saved)


if __name__ == "__main__":
    main()
