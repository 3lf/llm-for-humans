"""Chapter 12: from a raw ticket export to a clean set without near copies."""

import random
import re
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from llmeng import results
from llmeng.data import CLOSERS, OPENERS, load_tokenizer, make_tickets

JUNK = [
    "",
    "؟؟؟",
    "تست",
    "سلام",
    "این پیام خودکاره. لطفاً به این ایمیل جواب نده.",
    "Your weekly newsletter is here. Click to unsubscribe.",
]
LATIN_TO_PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


@dataclass(frozen=True)
class Row:
    text: str
    label: str
    customer: int
    source: int  # the ticket that this row copies: only a simulation knows it


# region normalize
LETTERS = str.maketrans(
    "يكىۀة",  # Arabic keyboard
    "یکیهه",
)
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
MARKS = re.compile("[\u064b-\u0652\u0654\u0670\u0640\u200e\u200f]")
PHONE = re.compile(
    r"(?<![0-9])(?:(?:\+|00)98[ -]?|0)9[0-9]{2}"
    r"[ -]?[0-9]{3}[ -]?[0-9]{2}[ -]?[0-9]{2}(?![0-9])"
)
CARD = re.compile(r"(?<![0-9])[0-9]{4}(?:[ -]?[0-9]{4}){3}(?![0-9])")


def normalize(text: str) -> str:
    """One spelling for one word: letters, digits, marks and white space."""
    text = MARKS.sub("", text.translate(LETTERS).translate(DIGITS))
    return re.sub(r"\s+", " ", text).strip()


def mask_personal(text: str) -> str:
    """Hide phone and card numbers."""
    return CARD.sub("[CARD]", PHONE.sub("[PHONE]", text))


# endregion


# region jaccard
def shingles(text: str, size: int = 4) -> set[str]:
    """All runs of `size` letters. A half-space counts as a space."""
    text = f" {text} ".replace("\u200c", " ")
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


# endregion


# region minhash
def signatures(sets: list[set[str]], orders: int, seed: int = 0) -> np.ndarray:
    """For each set, the first member under each of many random orders."""
    rng = np.random.default_rng(seed)
    index = {shingle: i for i, shingle in enumerate(sorted(set().union(*sets)))}
    place = rng.random((len(index), orders))  # position of a shingle in an order
    return np.array([place[[index[x] for x in s]].min(axis=0) for s in sets])


# endregion


# region lsh
def candidates(signature: np.ndarray, bands: int) -> set[tuple[int, int]]:
    """Pairs that agree on every row of at least one band."""
    pairs = set()
    for band in np.split(signature, bands, axis=1):
        buckets = defaultdict(list)
        for item, key in enumerate(band):
            buckets[key.tobytes()].append(item)
        for members in buckets.values():
            pairs.update(combinations(members, 2))
    return pairs


# endregion


def catch_rate(similarity, bands: int, rows: int):
    """Probability that a pair with this similarity becomes a candidate."""
    return 1 - (1 - similarity**rows) ** bands


def all_similarities(sets: list[set[str]]) -> np.ndarray:
    """Every Jaccard number at once: only possible for a small collection."""
    index = {shingle: i for i, shingle in enumerate(sorted(set().union(*sets)))}
    member = np.zeros((len(sets), len(index)), dtype=np.float32)
    for row, items in enumerate(sets):
        member[row, [index[x] for x in items]] = 1
    shared, sizes = member @ member.T, member.sum(axis=1)
    return shared / (sizes[:, None] + sizes[None, :] - shared)


def join_groups(count: int, pairs: np.ndarray) -> list[list[int]]:
    """Join all items that are connected through pairs; largest group first."""
    parent = list(range(count))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(int(a))] = root(int(b))
    groups = defaultdict(list)
    for item in range(count):
        groups[root(item)].append(item)
    return sorted(groups.values(), key=len, reverse=True)


def raw_export(n: int, seed: int = 0) -> list[Row]:
    """n tickets plus the dirt of a help desk: resends, junk, private numbers."""
    rng, rows = random.Random(seed), []

    def private_number() -> str:
        head, size = rng.choice([("09", 9), ("09", 9), ("6037", 12)])
        return head + "".join(rng.choice("0123456789") for _ in range(size))

    for source, ticket in enumerate(make_tickets(n, seed)):
        text = ticket.text
        if rng.random() < 0.12:
            number = private_number()
            if rng.random() < 0.7:  # most people write with a Persian keyboard
                number = number.translate(LATIN_TO_PERSIAN)
            text += f"، شماره من {number}"
        rows.append(Row(text, ticket.label, ticket.customer, source))
        while rng.random() < 0.3:  # no answer after an hour: the customer resends
            again, change = text, rng.random()
            if change < 0.4:  # this time from a phone with an Arabic keyboard
                again = again.replace("ی", "ي").replace("ک", "ك")
            if change > 0.2:
                parts = (rng.choice(OPENERS), again, rng.choice(CLOSERS))
                again = "، ".join(part for part in parts if part)
            rows.append(Row(again, ticket.label, ticket.customer, source))
    rows += [Row(rng.choice(JUNK), "", -1, -1) for _ in range(n // 10)]
    rng.shuffle(rows)
    return rows


def is_junk(text: str) -> bool:
    words = re.findall("[\u0600-\u06ff\u200c]+", text)
    return len(words) < 3 or "پیام خودکار" in text


def drop_copies(rows: list[Row]) -> list[Row]:
    """Keep the first row of each text."""
    return list({row.text: row for row in reversed(rows)}.values())[::-1]


def rows_and_tickets(rows: list[Row]) -> tuple[int, int]:
    """Number of rows, and of different real tickets behind them."""
    return len(rows), len({row.source for row in rows if row.source >= 0})


# region nearest
def nearest_score(
    rows: list[Row], similarity: np.ndarray, key: list[Hashable], seed: int
) -> tuple[float, float]:
    """A pure memory: each test row gets the label of its closest training row.

    Rows with the same key stay on one side. Returns the accuracy, and the share
    of test rows whose own ticket is also in training.
    """
    groups = sorted(set(key))
    random.Random(seed).shuffle(groups)
    held_out = set(groups[: len(groups) // 5])
    test = np.array([k in held_out for k in key])
    source = np.array([row.source for row in rows])
    label = np.array([row.label for row in rows])
    closest = similarity[np.ix_(test, ~test)].argmax(axis=1)
    accuracy = (label[~test][closest] == label[test]).mean()
    return float(accuracy), float(np.isin(source[test], source[~test]).mean())


# endregion


def token_count(texts: list[str]) -> int:
    tokenizer = load_tokenizer()
    return sum(len(tokenizer.encode(text)) for text in texts)


def print_normalize(raw: list[Row], clean: list[Row]) -> None:
    print(f"{'':<12} exact copies   rows with a private number")
    for name, rows in (("raw text", raw), ("normalized", clean)):
        copies = len(rows) - len(drop_copies(rows))
        private = sum(mask_personal(row.text) != row.text for row in rows)
        print(f"{name:<12} {copies:>12} {private:>28}")
    arabic = [t.text for t in make_tickets(3_000) if set(t.text) & set("يك")]
    before, after = token_count(arabic), token_count([normalize(t) for t in arabic])
    print(f"\n{len(arabic)} tickets from an Arabic keyboard: {before:,} tokens")
    print(f"after normalize: {after:,} tokens, {before / after:.2f} times fewer")


class Pairs:
    """Every pair of rows, with its true similarity and its true relation."""

    def __init__(self, rows: list[Row], similarity: np.ndarray):
        self.count = len(rows)
        self.left, self.right = np.triu_indices(self.count, k=1)
        self.exact = similarity[self.left, self.right]
        source = np.array([row.source for row in rows])
        customer = np.array([row.customer for row in rows])
        self.resend = source[self.left] == source[self.right]
        self.same_customer = customer[self.left] == customer[self.right]

    def groups(self, near: np.ndarray) -> list[list[int]]:
        return join_groups(self.count, np.stack((self.left, self.right), 1)[near])

    def quality(self, near: np.ndarray) -> str:
        hits = (near & self.resend).sum()
        precision, recall = hits / near.sum(), hits / self.resend.sum()
        return f"{near.sum():>7,} {precision:>10.2f} {recall:>7.2f}"


def print_thresholds(pairs: Pairs) -> None:
    print(f"\n{pairs.count:,} texts, {len(pairs.exact):,} pairs, ", end="")
    print(f"{pairs.resend.sum():,} pairs are true resends")
    print(f"{'':<9}{'any two rows':^26}   {'same customer':^26}   largest")
    print("Jaccard    pairs  precision  recall     pairs  precision  recall     group")
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        near = pairs.exact >= threshold
        any_two = pairs.quality(near)
        same = pairs.quality(near & pairs.same_customer)
        print(f"{threshold:>7}  {any_two}   {same} {len(pairs.groups(near)[0]):>9,}")


def print_examples(rows: list[Row], pairs: Pairs, level: float = 0.7) -> None:
    """One resend and one pair of strangers with about the same similarity."""
    kinds = {"one ticket, sent twice": pairs.resend, "strangers": ~pairs.same_customer}
    for name, chosen in kinds.items():
        distance = np.where(chosen, np.abs(pairs.exact - level), np.inf)
        best = int(distance.argmin())
        left, right = pairs.left[best], pairs.right[best]
        a, b = shingles(rows[left].text), shingles(rows[right].text)
        print(f"\n{name}: {len(a & b)} of {len(a | b)} shingles are shared, ", end="")
        print(f"Jaccard {pairs.exact[best]:.2f}")
        print(f"  {rows[left].text}\n  {rows[right].text}")


def print_bands(sets: list[set[str]], pairs: Pairs, seeds: int = 5) -> list:
    """Compare the formula of the S-curve with real candidates."""
    code = pairs.left * pairs.count + pairs.right
    caught = {20: np.zeros(len(code)), 10: np.zeros(len(code))}
    for seed in range(seeds):
        signature = signatures(sets, 100, seed)
        for bands, total in caught.items():
            found = candidates(signature, bands)
            total += np.isin(code, [i * pairs.count + j for i, j in found])
    print("\nchance to become a candidate: formula, then measured")
    print("Jaccard     pairs    20 bands of 5    10 bands of 10")
    curve = []
    for low in np.arange(2, 10) / 10:
        inside = (pairs.exact >= low) & (pairs.exact < low + 0.1)
        row = [float(pairs.exact[inside].mean())]
        for bands, total in caught.items():
            row.append(catch_rate(pairs.exact[inside], bands, 100 // bands).mean())
            row.append(total[inside].mean() / seeds)
        curve.append([float(x) for x in row])
        cells = "    ".join(f"{a:.3f}  {b:.3f}" for a, b in (row[1:3], row[3:5]))
        print(f"{row[0]:>7.2f} {inside.sum():>9,}     {cells}")
    for bands, total in caught.items():
        print(f"{bands} bands: {total.sum() / seeds:,.0f} candidates of {len(code):,}")
    return curve


def main() -> None:
    raw = raw_export(3_000)
    clean = [replace(row, text=normalize(row.text)) for row in raw]
    print_normalize(raw, clean)

    ledger = [("raw export", *rows_and_tickets(raw))]
    clean = [row for row in clean if not is_junk(row.text)]
    ledger.append(("without junk", *rows_and_tickets(clean)))
    clean = drop_copies([replace(r, text=mask_personal(r.text)) for r in clean])
    ledger.append(("without exact copies", *rows_and_tickets(clean)))

    sets = [shingles(row.text) for row in clean]
    similarity = all_similarities(sets)
    pairs = Pairs(clean, similarity)
    print_examples(clean, pairs)
    print_thresholds(pairs)
    near = (pairs.exact >= 0.6) & pairs.same_customer
    kept = [clean[group[0]] for group in pairs.groups(near)]
    ledger.append(("without resends", *rows_and_tickets(kept)))
    curve = print_bands(sets, pairs)

    print(f"\n{'ledger':<22} {'rows':>6} {'real tickets':>14}")
    for name, count, tickets in ledger:
        print(f"{name:<22} {count:>6,} {tickets:>14,}")

    print("\nlabel of the closest training row, three seeds (lowest to highest)")
    keys = {
        "by row": range(len(clean)),
        "by ticket": [row.source for row in clean],
        "by customer": [row.customer for row in clean],
    }
    leak = {}
    for name, key in keys.items():
        runs = [nearest_score(clean, similarity, list(key), seed) for seed in range(3)]
        accuracy, seen = zip(*runs, strict=True)
        leak[name] = runs
        print(
            f"split {name:<12} accuracy {np.mean(accuracy):.2f} "
            f"({min(accuracy):.2f} to {max(accuracy):.2f})   "
            f"own ticket in training {np.mean(seen):.2f}"
        )
    results.save("ch12_data", {"ledger": ledger, "curve": curve, "leak": leak})


if __name__ == "__main__":
    main()
