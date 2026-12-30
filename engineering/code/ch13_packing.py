"""Chapter 13: windows of equal length without padding, and what leaks across.

Each paragraph of the two books is one document. Padding wastes most of a
window; packing fills it, and then one document can attend to the one before.
"""

import random
import statistics

import torch
import torch.nn.functional as F
from torch import Tensor

from llmeng import results
from llmeng.data import load_beginner_corpus, load_corpus, load_tokenizer
from llmeng.evaluate import paired_interval
from llmeng.model import GPT, apply_rope, rope_angles
from llmeng.train import load_base

WINDOW, BATCH, PAIRS = 256, 32, 200  # the last 200 paragraphs are held out
STRANGERS = 10  # one random neighbour for each paragraph is mostly luck


def paragraphs() -> list[list[int]]:
    encode = load_tokenizer().encode
    text = load_beginner_corpus() + "\n" + load_corpus()
    return [encode(line) for line in text.split("\n") if line.strip()]


def padded_share(lengths: list[int], batch: int | None) -> float:
    """Share of positions that hold text when each document gets its own row.

    batch=None pads to the window; otherwise each batch pads to its longest row.
    """
    rows = [min(n, WINDOW) for n in lengths]
    if batch is None:
        return sum(rows) / (len(rows) * WINDOW)
    groups = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    return sum(map(sum, groups)) / sum(max(g) * len(g) for g in groups)


# region pack
def pack(documents: list[list[int]], separator: int) -> Tensor:
    """One stream, a separator before each document, cut into full windows."""
    stream = [t for doc in documents for t in (separator, *doc)]
    count = len(stream) // WINDOW
    return torch.tensor(stream[: count * WINDOW], dtype=torch.long).view(count, WINDOW)


def document_mask(window: Tensor, separator: int) -> Tensor:
    """[T, T]: position i sees j if j <= i and both are in the same document."""
    document = (window == separator).cumsum(0)  # a separator opens a document
    same = document[:, None] == document[None, :]
    return same & torch.ones_like(same).tril()


# endregion


# region masked-forward
@torch.no_grad()
def forward_masked(model: GPT, tokens: Tensor, allowed: Tensor) -> Tensor:
    """The forward pass of the library model, with any [T, T] attention mask."""
    spec, device = model.spec, model.embed.weight.device
    x = model.embed(tokens[None].to(device))
    positions = torch.arange(len(tokens), device=device)
    angles = rope_angles(spec.head_dim, positions, model.rope_base)
    for block in model.blocks:
        attn, h = block.attn, block.norm_attn(x)
        q, k, v = (
            w(h).view(1, len(tokens), -1, spec.head_dim).transpose(1, 2)
            for w in (attn.wq, attn.wk, attn.wv)
        )
        q, k = apply_rope(q, angles), apply_rope(k, angles)
        groups = spec.heads // spec.kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        scores = q @ k.transpose(-2, -1) / spec.head_dim**0.5
        weights = scores.masked_fill(~allowed.to(device), float("-inf")).softmax(-1)
        x = x + attn.wo((weights @ v).transpose(1, 2).reshape(1, len(tokens), -1))
        x = x + block.ffn(block.norm_ffn(x))
    return model.head(model.norm(x))[0]


# endregion


@torch.no_grad()
def answer_loss(model: GPT, before: list[int], document: list[int], sep: int):
    """Mean loss on the tokens of `document` after `before` and one separator."""
    tokens = torch.tensor([*before, sep, *document], device=model.embed.weight.device)
    logits = model(tokens[None])[0, len(before) : -1]
    return F.cross_entropy(logits.float(), tokens[len(before) + 1 :]).item()


def context_effect(model: GPT, docs: list[list[int]], sep: int) -> dict[str, list]:
    """Held-out paragraphs: alone, after their real neighbour, after strangers."""
    rng = random.Random(0)
    cases = {"alone": [], "real neighbour": [], "random paragraph": []}
    for i in range(len(docs) - PAIRS, len(docs)):
        others = rng.choices(docs[:-PAIRS], k=STRANGERS)
        after_others = [answer_loss(model, other, docs[i], sep) for other in others]
        cases["alone"].append(answer_loss(model, [], docs[i], sep))
        cases["real neighbour"].append(answer_loss(model, docs[i - 1], docs[i], sep))
        cases["random paragraph"].append(statistics.mean(after_others))
    return cases


def main() -> None:
    docs = paragraphs()
    lengths = [len(d) for d in docs]
    random.Random(0).shuffle(shuffled := lengths.copy())
    sep = load_tokenizer().encode("\n")[0]
    print(f"{len(docs):,} paragraphs, {sum(lengths):,} tokens")
    print(f"tokens per paragraph: median {statistics.median(lengths):.0f}, ", end="")
    print(f"mean {statistics.mean(lengths):.1f}, longest {max(lengths)}")
    print(f"\nshare of positions without padding (limit: {WINDOW} tokens)")
    print(f"  {'method':<28}{'share':>6}   1 / share")
    shares = {
        "one paragraph per row": padded_share(lengths, None),
        f"pad to the longest of {BATCH}": padded_share(shuffled, BATCH),
        "packing": 1.0,
    }
    for name, share in shares.items():
        print(f"  {name:<28}{100 * share:>5.1f}%   {1 / share:>9.1f}")
    windows = pack(docs, sep)
    print(f"packed: {len(windows)} windows, {len(docs) / len(windows):.1f} docs each")

    model = load_base().float()
    window = windows[3]
    with torch.no_grad():
        plain = model(window[None].to(model.embed.weight.device))[0]
    masked = forward_masked(model, window, document_mask(window, sep))
    print("\nwindow 3, largest logit change from the document mask: ", end="")
    print(f"{(plain - masked).abs().max().item():.2f}")
    effect = context_effect(model, docs, sep)
    print(
        f"\nloss on {PAIRS} held-out paragraphs, and the change with its 95% interval"
    )
    for name, losses in effect.items():
        change, low, high = paired_interval(effect["alone"], losses)
        print(f"  {name:<18}{statistics.mean(losses):.2f}", end="")
        print("" if name == "alone" else f"  {change:+.2f} ({low:+.2f} to {high:+.2f})")
    results.save("ch13_packing", {"lengths": lengths, "shares": shares, **effect})


if __name__ == "__main__":
    main()
