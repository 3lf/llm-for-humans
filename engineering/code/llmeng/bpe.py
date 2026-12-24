"""A small byte-level BPE tokenizer: train, encode, decode."""

import re
from collections import Counter

# A word keeps its leading space, so that decoding is a plain join.
WORD = re.compile(r" ?[^\s]+|\s+")


# region bpe-merge
def merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace each occurrence of pair in ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if ids[i : i + 2] == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


# endregion


class BPE:
    """Ids 0..255 are raw bytes; each later id is a merge of two earlier ids."""

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = merges
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.bytes_of = {i: bytes([i]) for i in range(256)}
        for i, (left, right) in enumerate(merges):
            self.bytes_of[256 + i] = self.bytes_of[left] + self.bytes_of[right]
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    # region bpe-train
    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPE":
        """Merge the most frequent adjacent pair until the vocabulary is full."""
        words = {
            tuple(word.encode()): n for word, n in Counter(WORD.findall(text)).items()
        }
        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size:
            pairs: Counter[tuple[int, int]] = Counter()
            for ids, n in words.items():
                for pair in zip(ids, ids[1:], strict=False):
                    pairs[pair] += n
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))
            new_id = 256 + len(merges)
            words = {merge(ids, best, new_id): n for ids, n in words.items()}
            merges.append(best)
        return cls(merges)

    # endregion

    def _encode_word(self, word: str) -> tuple[int, ...]:
        if word not in self._cache:
            ids = tuple(word.encode())
            while len(ids) > 1:
                pair = min(
                    zip(ids, ids[1:], strict=False),
                    key=lambda p: self.rank.get(p, len(self.rank)),
                )
                if pair not in self.rank:
                    break
                ids = merge(ids, pair, 256 + self.rank[pair])
            self._cache[word] = ids
        return self._cache[word]

    def encode(self, text: str) -> list[int]:
        return [i for word in WORD.findall(text) for i in self._encode_word(word)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.bytes_of[i] for i in ids).decode(errors="replace")

    def tokens_per_word(self, text: str) -> float:
        return len(self.encode(text)) / len(text.split())
