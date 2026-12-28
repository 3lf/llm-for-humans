"""Chapter 12: what the training mix of a tokenizer does to each language."""

import random
from pydoc_data.topics import topics  # English prose that ships with Python

from ch12_data import normalize
from llmeng import results
from llmeng.bpe import BPE
from llmeng.data import load_corpus, make_tickets

LETTERS = 80_000  # size of each training text
VOCAB = 2_048
SHARES = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)


def shuffled(text: str, run: int = 50) -> str:
    """The same text in runs of 50 words in a random order, so any part is typical."""
    words = text.split()
    runs = [" ".join(words[i : i + run]) for i in range(0, len(words), run)]
    random.Random(0).shuffle(runs)
    return " ".join(runs)


# region tokenizer-mix
def mixed_tokenizer(persian: str, english: str, share: float) -> BPE:
    """Same vocabulary and same amount of text; only the Persian share changes."""
    cut = int(LETTERS * share)
    return BPE.train(persian[:cut] + " " + english[: LETTERS - cut], VOCAB)


# endregion


def main() -> None:
    persian = shuffled(load_corpus())
    english = shuffled(" ".join(topics[name] for name in sorted(topics)))
    tickets = " ".join(normalize(t.text) for t in make_tickets(300, seed=9))
    held_out = english[-60_000:]
    print("tokens per word on text that the tokenizer never saw")
    print("Persian share   Persian tickets   English manual")
    rows = []
    for share in SHARES:
        tokenizer = mixed_tokenizer(persian, english, share)
        row = [tokenizer.tokens_per_word(text) for text in (tickets, held_out)]
        rows.append((share, *row))
        print(f"{share:>13.0%} {row[0]:>17.2f} {row[1]:>16.2f}", flush=True)
    results.save("ch12_tokenizer", {"rows": rows})


if __name__ == "__main__":
    main()
