"""Chapter 1: one Persian sentence, from its text to the next token and beyond."""

import math
import platform
import re
from pydoc_data.topics import topics

import torch
from torch import Tensor

from llmeng import results
from llmeng.bpe import BPE
from llmeng.cost import forward_flops
from llmeng.data import (
    load_beginner_corpus,
    load_corpus,
    load_tokenizer,
    make_tickets,
)
from llmeng.model import GPT, KVCache, rope_angles
from llmeng.specs import NOKHODI, REF_8B
from llmeng.train import load_base

SENTENCE = "حافظه پر می‌شه، چون مدل برای هر"
SURE_PLACE = "حافظه KV"  # the text of the book nearly always continues in one way


# region path
@torch.no_grad()
def follow(model: GPT, ids: list[int]) -> dict[str, Tensor]:
    """Every array between the token ids and the probabilities."""
    tokens = torch.tensor([ids])
    x = embedded = model.embed(tokens)
    angles = rope_angles(model.spec.head_dim, torch.arange(len(ids)))
    for block in model.blocks:
        x = block(x, angles, None)
    logits = model.head(model.norm(x))
    return {
        "token ids": tokens,
        "embedding": embedded,
        "after 4 blocks": x,
        "logits": logits,
        "probabilities": logits.softmax(dim=-1),
    }


# endregion


# region linear
def linear(x: Tensor, w: Tensor) -> Tensor:
    """x @ w with loops: each row of x is one token, and rows never meet."""
    out = torch.zeros(x.shape[0], w.shape[1])
    for t in range(x.shape[0]):
        for j in range(w.shape[1]):
            for i in range(w.shape[0]):
                out[t, j] += x[t, i] * w[i, j]  # one product, one sum: 2 FLOP
    return out


# endregion


def mixed_tokenizer(persian_share: float, chars: int = 150_000) -> BPE:
    """The same size of text and vocabulary; only the share of Persian changes."""
    cut = int(chars * persian_share)
    text = load_corpus()[:cut] + english_text()[: chars - cut]
    return BPE.train(text, vocab_size=1_024)


def english_text() -> str:
    """The reference manual that ships inside Python: no download is necessary."""
    return " ".join(str(text) for text in topics.values())


# region probabilities
def softmax(logits: Tensor) -> Tensor:
    """Subtract the largest logit first, so that exp() cannot overflow."""
    powers = (logits - logits.max()).exp()
    return powers / powers.sum()


def next_token_probs(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float = 0.0,
) -> Tensor:
    """Sharpen or flatten with the temperature, then cut the tail."""
    probs = softmax(logits / temperature)
    ranked, order = probs.sort(descending=True)
    keep = ranked >= min_p * ranked[0]
    if top_k is not None:
        keep[top_k:] = False
    if top_p is not None:
        better = ranked.cumsum(0) - ranked  # mass of all better tokens
        keep &= better < top_p
    kept = torch.zeros_like(probs)
    kept[order[keep]] = ranked[keep]
    return kept / kept.sum()


# endregion


# region generate
@torch.no_grad()
def generate(model: GPT, ids: list[int], new_tokens: int, **sampling) -> list[int]:
    for _ in range(new_tokens):
        logits = model(torch.tensor([ids]))[0, -1]
        probs = next_token_probs(logits, **sampling)
        ids = [*ids, torch.multinomial(probs, 1).item()]
    return ids


# endregion


@torch.no_grad()
def notes(model: GPT, ids: list[int]) -> Tensor:
    """Key and Value of all tokens: [2, layers, batch, heads, tokens, head size]."""
    store = KVCache(model.spec, batch=1, max_len=len(ids))
    model(torch.tensor([ids]), store)
    return torch.stack((store.k, store.v))


def largest_change(before: Tensor, after: Tensor) -> float:
    """Compare the notes of the tokens that both runs have."""
    shared = min(before.shape[-2], after.shape[-2])
    return (before[..., :shared, :] - after[..., :shared, :]).abs().max().item()


def pieces(tokenizer: BPE, text: str) -> list[str]:
    """The text of each token; bytes that are not a full letter print as hex."""
    parts = [tokenizer.bytes_of[i] for i in tokenizer.encode(text)]
    return [part.decode(errors="backslashreplace") for part in parts]


def entropy(probs: Tensor) -> float:
    return -torch.xlogy(probs, probs).sum().item()


def print_path(model: GPT, tokenizer: BPE) -> list[int]:
    ids = tokenizer.encode(SENTENCE)
    print(f"text: {len(SENTENCE)} characters, {len(SENTENCE.encode())} bytes")
    print(f"ids:  {ids}")
    for name, array in follow(model, ids).items():
        print(f"{name:<15} {str(list(array.shape)):<14} {array.numel():>7,} numbers")
    return ids


def print_tokenizers(tokenizer: BPE, mixtures: dict[float, BPE]) -> list[dict]:
    first = BPE.train(load_corpus(), vocab_size=256 + 60)
    merged = [first.bytes_of[256 + i] for i in range(60)]
    letters = sum(len(m) == 2 and m[0] > 0x7F for m in merged)
    whole = [m.decode() for m in merged if len(m) > 3 and m.isascii() is False]
    print("\nfirst 60 merges on the Persian corpus")
    print(f"{letters} merges form byte pairs with a non-ASCII first byte")
    print(f"longest pieces: {sorted(whole, key=len)[-4:]}")

    print("\nbytes  tokens  spelling")
    for word in ("می‌شه", "میشه", "می شه", "این کتاب", "این كتاب"):
        print(f"{len(word.encode()):>5} {len(tokenizer.encode(word)):>7}  {word}")

    persian, english = load_corpus()[-60_000:], english_text()[-60_000:]
    print(f"\ntokens per word, vocabulary 1,024, Python {platform.python_version()}")
    print("Persian share   Persian text   English text")
    rows = []
    for share, mixed in mixtures.items():
        fa, en = mixed.tokens_per_word(persian), mixed.tokens_per_word(english)
        parts = pieces(mixed, SENTENCE)
        rows.append({"share": share, "fa": fa, "en": en, "pieces": parts})
        print(f"{share:>13.0%} {fa:>14.2f} {en:>14.2f}")
    return rows


def print_tickets(tokenizer: BPE, mixtures: dict[float, BPE]) -> None:
    """The cost of the same support tickets for different tokenizers and keyboards."""
    tickets = [ticket.text for ticket in make_tickets(1_000)]
    persian = [text.replace("ي", "ی").replace("ك", "ک") for text in tickets]
    arabic = [text.replace("ی", "ي").replace("ک", "ك") for text in persian]
    words = sum(len(text.split()) for text in persian)
    print(f"\n1,000 support tickets, {words:,} words")
    print(f"{'tokens per word':<22} Persian ی ک   Arabic ي ك")
    names = {"nokhodi, 2,048 tokens": tokenizer}
    names |= {f"{share:.0%} Persian": mixed for share, mixed in mixtures.items()}
    for name, one in names.items():
        counts = [sum(len(one.encode(t)) for t in side) for side in (persian, arabic)]
        print(f"{name:<22} {counts[0] / words:>11.2f} {counts[1] / words:>12.2f}")


def print_arithmetic(model: GPT, ids: list[int]) -> None:
    x = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    w = torch.tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])
    print(f"\nX @ W = {linear(x, w).tolist()}, same as torch: ", end="")
    print(torch.equal(linear(x, w), x @ w))
    for row in linear(x, w):
        print("softmax", [round(p, 3) for p in softmax(row).tolist()])

    table = model.embed.weight.detach()
    one_hot = torch.nn.functional.one_hot(torch.tensor(ids), NOKHODI.vocab).float()
    same = torch.allclose(one_hot @ table, table[ids])
    print(f"lookup equals one-hot times table: {same}")
    for spec in (NOKHODI, REF_8B):
        flops = forward_flops(spec, new_tokens=1, context=0)
        print(f"{spec.name:<8} {flops / 1e6:>10,.1f} million FLOP for each token")


def print_sampling(model: GPT, tokenizer: BPE, ids: list[int]) -> dict:
    logits = follow(model, ids)["logits"][0, -1]
    plain = next_token_probs(logits)
    best = plain.argsort(descending=True)[:8]
    print(f"\nentropy {entropy(plain):.2f}, of at most {math.log(len(plain)):.2f}")
    settings = {
        "T=1": {},
        "T=0.5": {"temperature": 0.5},
        "T=1.5": {"temperature": 1.5},
        "top-k 8": {"top_k": 8},
        "top-p 0.5": {"top_p": 0.5},
        "top-p 0.9": {"top_p": 0.9},
        "min-p 0.1": {"min_p": 0.1},
    }
    print(f"{'setting':<10} {'tokens left':>11} {'best token':>11} {'other 2,040':>12}")
    saved = {"tokens": [tokenizer.decode([i]).strip() for i in best.tolist()]}
    for name, setting in settings.items():
        probs = next_token_probs(logits, **setting)
        rest = 1 - probs[best].sum().item()
        left = int((probs > 0).sum())
        print(f"{name:<10} {left:>11,} {probs.max():>11.1%} {abs(rest):>12.1%}")
        saved[name] = [*probs[best].tolist(), abs(rest)]
    print("best 8:", saved["tokens"])
    return saved


def print_two_places(model: GPT, tokenizer: BPE, ids: list[int]) -> None:
    """The same cut keeps many tokens in one place and few in another."""
    sure = tokenizer.encode(SURE_PLACE)
    places = [follow(model, place)["logits"][0, -1] for place in (ids, sure)]
    print("\ntokens left after:      our sentence   KV memory")
    for name, cut in {
        "best token": {},
        "top-k 8": {"top_k": 8},
        "top-p 0.5": {"top_p": 0.5},
        "min-p 0.1": {"min_p": 0.1},
    }.items():
        probs = [next_token_probs(logits, **cut) for logits in places]
        if cut:
            cells = [f"{int((p > 0).sum()):,}" for p in probs]
        else:
            cells = [f"{p.max():.1%}" for p in probs]
        print(f"{name:<22} {cells[0]:>14} {cells[1]:>11}")


def print_extra_space(model: GPT, tokenizer: BPE, ids: list[int]) -> None:
    """A space at the end belongs to the next word, so it breaks the pattern."""
    plain = softmax(follow(model, ids)["logits"][0, -1])
    spaced = tokenizer.encode(SENTENCE + " ")
    probs = softmax(follow(model, spaced)["logits"][0, -1])
    print("\none space more at the end of the text")
    for i in plain.argsort(descending=True)[:2].tolist():
        name = tokenizer.decode([i]).strip()
        print(f"{plain[i].item():>8.3%} -> {probs[i].item():.3%}  {name}")
    best = [tokenizer.decode([i]) for i in probs.argsort(descending=True)[:2].tolist()]
    print(f"new favorites: {best}")


def print_generation(model: GPT, tokenizer: BPE, ids: list[int]) -> None:
    new_tokens = 32
    for name, sampling in {
        "greedy": {"top_k": 1},
        "T=1": {},
        "T=1, min-p 0.1": {"min_p": 0.1},
    }.items():
        torch.manual_seed(0)
        text = tokenizer.decode(generate(model, ids, new_tokens, **sampling))
        print(f"\n[{name}]\n{text}")
    runs = sum(range(len(ids), len(ids) + new_tokens))
    print(f"\ntokens through the model: {runs:,}, tokens in the text: ", end="")
    print(len(ids) + new_tokens - 1)


def bare_words(text: str) -> list[str]:
    """Words without the punctuation around them; a half-space stays inside."""
    return [word.strip("\u200c") for word in re.findall(r"[\w\u200c]+", text)]


def print_invented_words(model: GPT, tokenizer: BPE, ids: list[int]) -> None:
    """One sample proves little: count the words that neither book contains."""
    known = set(bare_words(f"{load_corpus()} {load_beginner_corpus()}"))
    runs = 40
    print(f"\nwords that are in neither book, {runs} runs of 32 tokens")
    for name, sampling in {
        "T=1": {},
        "T=0.5": {"temperature": 0.5},
        "T=1, top-p 0.9": {"top_p": 0.9},
        "T=1, min-p 0.1": {"min_p": 0.1},
    }.items():
        words = []
        for seed in range(runs):
            torch.manual_seed(seed)
            text = tokenizer.decode(generate(model, ids, 32, **sampling)[len(ids) :])
            words += bare_words(text)[1:-1]  # the first and the last can be cut
        invented = sum(word not in known for word in words) / len(words)
        print(f"{name:<15} {invented:>6.1%}")


def print_notes(model: GPT, tokenizer: BPE, ids: list[int]) -> None:
    before = notes(model, ids)
    after = notes(model, [*ids, *tokenizer.encode(" توکن")])
    other_start = notes(model, [*tokenizer.encode("مدل"), *ids[1:]])
    per_token = before.numel() // len(ids)
    scale = before.abs().max().item()
    print(f"\nnotes of one token: {per_token:,} numbers, largest {scale:.1f}")
    print(f"add a token at the end:   change {largest_change(before, after):.1e}")
    change = largest_change(before[..., 1:, :], other_start[..., 1:, :])
    print(f"change the first token:   change {change:.1e} in the later tokens")


def main() -> None:
    tokenizer, model = load_tokenizer(), load_base().cpu()
    ids = print_path(model, tokenizer)
    mixtures = {share: mixed_tokenizer(share) for share in (0.0, 0.05, 0.5, 1.0)}
    mixture = print_tokenizers(tokenizer, mixtures)
    print_tickets(tokenizer, mixtures)
    print_arithmetic(model, ids)
    sampling = print_sampling(model, tokenizer, ids)
    print_two_places(model, tokenizer, ids)
    print_extra_space(model, tokenizer, ids)
    print_notes(model, tokenizer, ids)
    print_generation(model, tokenizer, ids)
    print_invented_words(model, tokenizer, ids)
    results.save(
        "ch01_text_to_logits",
        {"pieces": pieces(tokenizer, SENTENCE), "mixture": mixture, **sampling},
    )


if __name__ == "__main__":
    main()
