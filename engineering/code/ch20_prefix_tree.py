"""Chapter 20: a prefix cache as a radix tree, fed with real Persian tickets."""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from llmeng.cost import H100, step_time
from llmeng.data import TOPICS, Ticket, load_tokenizer, make_tickets
from llmeng.model import GPT, KVCache
from llmeng.serving import EFFICIENCY, SHARED_PREFIX
from llmeng.specs import REF_8B
from llmeng.train import load_base

BLOCK = 16


# region tree
@dataclass(eq=False)
class Node:
    """An edge of the tree with its tokens. A real engine keeps KV blocks here."""

    tokens: list[int]
    parent: "Node | None" = None
    children: dict[int, "Node"] = field(default_factory=dict)  # by first token
    used: int = 0  # the time of the last visit

    def split(self, at: int) -> "Node":
        """Cut the edge: the first part becomes a parent that others can share."""
        head = Node(self.tokens[:at], self.parent, {self.tokens[at]: self}, self.used)
        self.parent.children[self.tokens[0]] = head
        self.tokens, self.parent = self.tokens[at:], head
        return head


def shared_length(a: list[int], b: list[int]) -> int:
    pairs = enumerate(zip(a, b, strict=False))
    return next((i for i, (x, y) in pairs if x != y), min(len(a), len(b)))


# endregion


class PrefixCache:
    def __init__(self, capacity: int):
        self.root, self.capacity = Node([]), capacity
        self.size = self.clock = 0

    # region add
    def add(self, tokens: list[int]) -> int:
        """Store a prompt and return how many of its first tokens were there."""
        self.clock += 1
        node, hit = self.root, 0
        while hit < len(tokens) and tokens[hit] in node.children:
            child = node.children[tokens[hit]]
            same = shared_length(child.tokens, tokens[hit:])
            node = child if same == len(child.tokens) else child.split(same)
            node.used = self.clock
            hit += same
        if hit < len(tokens):
            node.children[tokens[hit]] = Node(tokens[hit:], node, used=self.clock)
            self.size += len(tokens) - hit
        while self.size > self.capacity:
            self.evict()
        return hit

    # endregion

    def evict(self) -> None:
        """Remove the leaf that nobody used for the longest time."""
        leaves = [node for node in self.nodes() if not node.children]
        oldest = min(leaves, key=lambda node: node.used)
        del oldest.parent.children[oldest.tokens[0]]
        self.size -= len(oldest.tokens)

    def nodes(self) -> list[Node]:
        found, stack = [], [*self.root.children.values()]
        while stack:
            node = stack.pop()
            found.append(node)
            stack.extend(node.children.values())
        return found


def instructions() -> str:
    """Shop rules and solved examples: exactly 800 tokens, equal for all tickets."""
    rules = "\n".join(f"{name}: {topic.rule}" for name, topic in TOPICS.items())
    examples = "".join(t.prompt + t.reply for t in make_tickets(40, seed=1))
    ids = load_tokenizer().encode(f"قوانین فروشگاه:\n{rules}\n{examples}")
    return load_tokenizer().decode(ids[:SHARED_PREFIX]).rstrip("\ufffd")


# region layouts
def clock_text(second: int) -> str:
    return f"2026-12-23 {9 + second // 3600:02}:{second // 60 % 60:02}:{second % 60:02}"


LAYOUTS: dict[str, Callable[[str, Ticket, int], str]] = {
    "rules first": lambda rules, t, s: f"{rules}\n{clock_text(s)}\n{t.prompt}",
    "customer first": lambda rules, t, s: f"مشتری {t.customer}\n{rules}\n{t.prompt}",
    "time first": lambda rules, t, s: f"{clock_text(s)}\n{rules}\n{t.prompt}",
}
# endregion


def prefill_ms(new: int, cached: int) -> float:
    step = step_time(REF_8B, H100, 1, new, cached + new // 2, **EFFICIENCY)
    return 1e3 * step.seconds


def replay(layout: Callable, capacity: int, count: int = 1_000) -> dict:
    """Send tickets through the cache. Only full blocks of 16 tokens can be reused."""
    cache, rules, tokenizer = PrefixCache(capacity), instructions(), load_tokenizer()
    total = reused = 0
    cost = 0.0
    for second, ticket in enumerate(make_tickets(count)):
        ids = tokenizer.encode(layout(rules, ticket, second))
        hit = min(cache.add(ids), len(ids) - 1) // BLOCK * BLOCK
        total, reused = total + len(ids), reused + hit
        cost += prefill_ms(len(ids) - hit, hit)
    return {
        "prompt": total / count,
        "hit": reused / total,
        "prefill_ms": cost / count,
        "stored": cache.size,
    }


# region reuse
@torch.no_grad()
def reuse_error(model: GPT, shared: int = 200, piece: int = 64) -> float:
    """Largest logit difference: a copied prefix and small pieces, or one pass."""
    tokenizer = load_tokenizer()
    rules = tokenizer.encode(instructions())[:shared]
    prefix = KVCache(model.spec, batch=1, max_len=512)
    model(torch.tensor([rules]), prefix)
    worst = 0.0
    for ticket in make_tickets(8, seed=2):
        rest = tokenizer.encode(ticket.prompt)
        cache = copy.deepcopy(prefix)  # the same Keys and Values for every ticket
        for start in range(0, len(rest), piece):
            logits = model(torch.tensor([rest[start : start + piece]]), cache)
        full = model(torch.tensor([rules + rest]))
        worst = max(worst, (logits[0, -1] - full[0, -1]).abs().max().item())
    return worst


# endregion


def main() -> None:
    print("1,000 tickets, 800 shared tokens, 8B on H100")
    print(f"{'layout':<16} {'cache':>8} {'prompt':>7} {'hit':>6} {'prefill':>9}")
    for capacity in (500_000, 50_000):  # 500,000: all KV memory of an H100
        for name, layout in LAYOUTS.items():
            row = replay(layout, capacity)
            print(
                f"{name:<16} {capacity:>8,} {row['prompt']:>7.0f} {row['hit']:>6.1%} "
                f"{row['prefill_ms']:>6.1f} ms   {row['stored']:>9,} tokens stored"
            )
    error = reuse_error(load_base().cpu(), piece=16)
    print(f"\nlargest logit difference, reused prefix against one pass: {error:.1e}")


if __name__ == "__main__":
    main()
