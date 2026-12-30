"""Chapter 21: guess several tokens, verify them in one pass, lose nothing."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import Tensor

from llmeng import results
from llmeng.cache import load_or_train
from llmeng.cost import (
    DOLLARS_PER_HOUR,
    H100,
    RTX_4090,
    Device,
    max_sequences,
    mean_bits,
    step_time,
    weight_traffic,
)
from llmeng.model import GPT, KVCache
from llmeng.serving import EFFICIENCY, OUTPUT, PROMPT
from llmeng.specs import NOKHODI, REF_3B, REF_8B, ModelSpec
from llmeng.train import (
    CACHE_DIR,
    fingerprint,
    load_base,
    pick_device,
    split_corpus,
    train,
)

LENGTHS = (1, 2, 4, 8)


# region accept
def draw(weights: Tensor, rng: torch.Generator) -> int:
    """Sample one index. The weights need no normalization."""
    return int(torch.multinomial(weights, 1, generator=rng))


def verify(guess: int, p: Tensor, q: Tensor, rng: torch.Generator) -> tuple[int, bool]:
    """Keep a guess that came from q, or replace it. The result follows p exactly."""
    if torch.rand((), generator=rng) < p[guess] / q[guess]:
        return guess, True
    return draw((p - q).clamp(min=0), rng), False


# endregion


def verify_shortcut(
    guess: int, p: Tensor, q: Tensor, rng: torch.Generator
) -> tuple[int, bool]:
    """A common bug: after a rejection, sample from p and not from the rest."""
    if torch.rand((), generator=rng) < p[guess] / q[guess]:
        return guess, True
    return draw(p, rng), False


class Reader(Protocol):
    """Anything that gives next-token distributions and can forget."""

    def read(self, tokens: list[int]) -> Tensor: ...

    def forget(self, length: int) -> None: ...


class MarkovChain:
    """The smallest language model: the next token depends on the last one only."""

    def __init__(self, table: Tensor):
        self.table = table
        self.length = 0

    def read(self, tokens: list[int]) -> Tensor:
        rows = self.table[tokens[self.length :]]
        self.length = len(tokens)
        return rows

    def forget(self, length: int) -> None:
        self.length = min(self.length, length)


# region cached
class CachedModel:
    """A Transformer that reads only new tokens and can take tokens back."""

    def __init__(self, model: GPT, temperature: float, max_len: int):
        self.model, self.temperature = model, temperature
        self.cache = KVCache(model.spec, batch=1, max_len=max_len)

    def read(self, tokens: list[int]) -> Tensor:
        """Next-token distribution after each token that is not in the cache yet."""
        new = torch.tensor([tokens[self.cache.length :]])
        return to_probs(self.model(new, self.cache)[0], self.temperature)

    def forget(self, length: int) -> None:
        """Rejected tokens leave the cache: later writes go over their keys."""
        self.cache.length = min(self.cache.length, length)


# endregion


def to_probs(logits: Tensor, temperature: float) -> Tensor:
    if temperature == 0:  # greedy is a distribution with all mass on one token
        best = logits.argmax(dim=-1)
        return torch.nn.functional.one_hot(best, logits.shape[-1]).float()
    return (logits / temperature).softmax(dim=-1)


class ModelDraft:
    """A small model guesses k tokens, one at a time."""

    def __init__(self, reader: Reader, rng: torch.Generator):
        self.reader, self.rng = reader, rng

    def propose(self, tokens: list[int], k: int) -> tuple[list[int], list[Tensor]]:
        guesses, qs = [], []
        for _ in range(k):
            q = self.reader.read(tokens + guesses)[-1]
            guesses.append(draw(q, self.rng))
            qs.append(q)
        return guesses, qs

    def forget(self, length: int) -> None:
        self.reader.forget(length)


# region ngram
class NgramDraft:
    """No model: find the last n tokens earlier in the text and copy what followed."""

    def __init__(self, vocab: int, n: int = 2):
        self.vocab, self.n = vocab, n

    def propose(self, tokens: list[int], k: int) -> tuple[list[int], list[Tensor]]:
        key = tokens[-self.n :]
        for start in range(len(tokens) - self.n - 1, -1, -1):
            if tokens[start : start + self.n] == key:
                guesses = tokens[start + self.n : start + self.n + k]
                return guesses, [one_hot(guess, self.vocab) for guess in guesses]
        return [], []  # nothing to copy: this round is a normal decode step

    def forget(self, length: int) -> None:
        pass


# endregion


def one_hot(token: int, vocab: int) -> Tensor:
    q = torch.zeros(vocab)
    q[token] = 1
    return q


@dataclass
class Run:
    tokens: list[int]
    passes: int = 0  # passes of the main model
    proposed: int = 0
    tested: int = 0  # guesses that were checked: all before them were accepted
    accepted: int = 0
    overlaps: list[float] = field(default_factory=list)  # sum of min(p, q)


# region speculate
@torch.no_grad()
def speculate(target, draft, prompt, new, k, rng, verify=verify) -> Run:
    """Generate at least `new` tokens in rounds: guess, read once, keep a prefix."""
    run = Run(list(prompt))
    for reader in (target, draft):
        reader.forget(0)
    while len(run.tokens) < len(prompt) + new:
        guesses, qs = draft.propose(run.tokens, k)
        ps = target.read(run.tokens + guesses)[-len(guesses) - 1 :]
        run.passes += 1
        run.proposed += len(guesses)
        for guess, p, q in zip(guesses, ps, qs, strict=False):
            run.tested += 1
            run.overlaps.append(float(torch.minimum(p, q).sum()))
            token, accepted = verify(guess, p, q, rng)
            run.tokens.append(token)
            if not accepted:
                break
            run.accepted += 1
        else:  # nothing was rejected: the last distribution is one free token
            run.tokens.append(draw(ps[-1], rng))
        for reader in (target, draft):
            reader.forget(len(run.tokens) - 1)
    return run


# endregion


# region speedup
def tokens_per_round(accept: float, k: int) -> float:
    """1 + a + a^2 + ... + a^k: token i arrives only if all before it survive."""
    return sum(accept**i for i in range(k + 1))


def speedup(accept: float, cost: float, k: int) -> float:
    """cost is the time of one guess, in units of one step of the main model."""
    return tokens_per_round(accept, k) / (1 + k * cost)


def best_length(gain: Callable[[int], float], longest: int = 32) -> int:
    """The k with the highest gain; 0 means: switch it off."""
    return max(range(longest + 1), key=gain)


# endregion

# One layer with the shape of the main model, plus its own output table.
DRAFT_8B = REF_8B.with_(name="draft-1-layer", layers=1)


def step_bits(spec: ModelSpec, int4: bool) -> float:
    """Mean bits of the weights that a step reads. INT4 keeps the table in BF16."""
    return mean_bits(spec, bits=4, group=32, tables=1) if int4 else 16


# region round
def speedup_at(
    batch: int,
    context: int,
    accept: float,
    k: int,
    device: Device = H100,
    int4: bool = False,
) -> float:
    """The same speedup, with the time of every pass from the cost model."""

    def seconds(spec: ModelSpec, new_tokens: int) -> float:
        bits = step_bits(spec, int4)
        return step_time(
            spec, device, batch, new_tokens, context, bits, **EFFICIENCY
        ).seconds

    plain = seconds(REF_8B, 1)
    one_round = k * seconds(DRAFT_8B, 1) + seconds(REF_8B, k + 1)
    return tokens_per_round(accept, k) * plain / one_round


# endregion


# region budget
def free_tokens(batch: int, context: int, int4: bool = False) -> float:
    """New tokens per request that compute can check while memory is still busy."""
    bits = step_bits(REF_8B, int4)
    step = step_time(REF_8B, H100, batch, 1, context, bits, **EFFICIENCY)
    return step.memory_s / step.compute_s


# endregion


def pair_counts(tokens: list[int], states: int) -> Tensor:
    """How often each token follows each other token."""
    text = torch.tensor(tokens)
    flat = torch.bincount(text[:-1] * states + text[1:], minlength=states**2)
    return flat.view(states, states).double()


def chi_square(tokens: list[int], table: Tensor) -> float:
    """Distance between the pair counts of a text and the true table."""
    counts = pair_counts(tokens, len(table))
    expected = counts.sum(dim=1, keepdim=True) * table
    return float(((counts - expected) ** 2 / expected).sum())


def make_chains(states: int = 6) -> tuple[Tensor, Tensor]:
    """A main model and a draft that is half right."""
    torch.manual_seed(0)
    noise = torch.distributions.Dirichlet(torch.full((states,), 0.8))
    p = noise.sample((states,))
    return p, 0.5 * p + 0.5 * noise.sample((states,))


def print_exactness(new: int = 60_000, k: int = 4) -> dict:
    """The whole loop on a chain whose true distribution is known."""
    p, q = make_chains()
    print(f"next token after token 0, {new:,} tokens, k = {k}, in percent")
    print(f"{'token':<22}" + "".join(f"{i:>7}" for i in range(len(p))) + "    chi2")

    def show(name: str, row: Tensor, chi2: float | None = None) -> None:
        cells = "".join(f"{100 * value:>7.1f}" for value in row.tolist())
        print(f"{name:<22}{cells}" + (f"{chi2:>8.0f}" if chi2 is not None else ""))

    show("main model, true", p[0])
    show("draft, true", q[0])
    data = {"p": p[0].tolist(), "q": q[0].tolist()}
    settings = (
        ("one by one", 0, verify),
        ("speculative", k, verify),
        ("with the shortcut", k, verify_shortcut),
    )
    for name, length, rule in settings:
        rng = torch.Generator().manual_seed(1)
        draft = ModelDraft(MarkovChain(q), rng)
        run = speculate(MarkovChain(p), draft, [0], new, length, rng, rule)
        row = pair_counts(run.tokens, len(p))[0]
        show(name, row / row.sum(), chi_square(run.tokens, p))
        data[name] = (row / row.sum()).tolist()
        if name == "speculative":
            accepted = run.accepted / run.tested
            common = sum(run.overlaps) / run.tested
    print(f"accepted guesses: {accepted:.3f}, common area of p and q: {common:.3f}")
    return data


DRAFT = NOKHODI.with_(
    name="draft", layers=1, d_model=128, heads=2, kv_heads=2, d_ff=384
)


def load_draft(seed: int, steps: int = 300) -> GPT:
    """A model with one eighth of the parameters, trained on the same text."""
    path = CACHE_DIR / f"ch21-draft-{fingerprint(DRAFT, steps, seed)}.pt"
    torch.manual_seed(seed)
    model = GPT(DRAFT)

    def weights() -> dict[str, Tensor]:
        texts, lr = split_corpus(), 2e-3
        student = model.to(pick_device())
        train(student, *texts, steps=steps, peak_lr=lr, seed=seed, log_every=steps)
        return student.state_dict()

    model.load_state_dict(load_or_train(path, weights))
    return model.cpu().eval()


@dataclass(frozen=True)
class Counts:
    """Sums over the runs of several prompts."""

    accept: float
    per_pass: float
    wasted: float
    texts: list[list[int]]


def count_runs(make_pair, prompts: list[list[int]], new: int, k: int) -> Counts:
    """make_pair(rng) gives a fresh (main model, draft) for each prompt."""
    rng = torch.Generator().manual_seed(0)
    runs = [speculate(*make_pair(rng), prompt, new, k, rng) for prompt in prompts]
    accepted = sum(run.accepted for run in runs)
    texts = [r.tokens[len(p) :] for r, p in zip(runs, prompts, strict=True)]
    return Counts(
        accept=accepted / max(1, sum(run.tested for run in runs)),
        per_pass=sum(map(len, texts)) / sum(run.passes for run in runs),
        wasted=1 - accepted / max(1, sum(run.proposed for run in runs)),
        texts=texts,
    )


def nokhodi_prompts(length: int = 48) -> list[list[int]]:
    """Eight pieces of the held-out text."""
    held_out = split_corpus()[1]
    return [held_out[i : i + length].tolist() for i in range(0, 8_000, 1_000)]


def repeated_share(texts: list[list[int]], n: int = 4) -> float:
    """Share of n-grams that already occurred earlier in the same text."""
    repeated = total = 0
    for text in texts:
        grams = [tuple(text[i : i + n]) for i in range(len(text) - n + 1)]
        repeated += len(grams) - len(set(grams))
        total += len(grams)
    return repeated / total


def print_nokhodi(new: int = 96) -> dict:
    """Acceptance with a small trained model and with no model at all."""
    main_model, prompts = load_base().cpu(), nokhodi_prompts()
    room = len(prompts[0]) + new + 20
    drafts = [load_draft(seed) for seed in range(3)]
    sizes = main_model.spec.params, DRAFT.params
    print(f"\nnokhodi {sizes[0]:,} parameters, small draft {sizes[1]:,}")
    print("small draft: lowest to highest of three training seeds")
    print("draft   temperature   k     accepted   tokens/pass   formula   wasted")
    table = {}
    for temperature in (0.0, 1.0):
        for k in LENGTHS:

            def pair(rng, small=None, t=temperature):
                if small is None:
                    return CachedModel(main_model, t, room), NgramDraft(2_048)
                draft = ModelDraft(CachedModel(small, t, room), rng)
                return CachedModel(main_model, t, room), draft

            runs = [
                count_runs(lambda rng, s=small: pair(rng, s), prompts, new, k)
                for small in drafts
            ]
            copy = count_runs(pair, prompts, new, k)
            for name, found in (("small", runs), ("n-gram", [copy])):
                accepts = [r.accept for r in found]
                passes = [r.per_pass for r in found]
                formula = sum(tokens_per_round(a, k) for a in accepts) / len(found)
                wasted = sum(r.wasted for r in found) / len(found)
                table[f"{name}-{temperature}-{k}"] = (accepts, passes)
                print(
                    f"{name:<8}{temperature:>10.1f} {k:>3} "
                    f"{min(accepts):>7.2f} to {max(accepts):.2f} "
                    f"{min(passes):>5.2f} to {max(passes):.2f} "
                    f"{formula:>7.2f} {wasted:>8.0%}"
                )
        share = repeated_share(copy.texts)
        print(f"temperature {temperature}: {share:.0%} of the output repeats itself")
    return table


def print_formula() -> None:
    print("\nbest k and speedup, by acceptance a and cost of one guess c")
    costs = (0.02, 0.1, 0.2, 0.5)
    print("   a" + "".join(f"      c = {cost:<4}" for cost in costs))
    for accept in (0.3, 0.5, 0.7, 0.9):
        cells = []
        for cost in costs:
            k = best_length(lambda k, a=accept, c=cost: speedup(a, c, k))
            cells.append(f"  k={k:<2} {speedup(accept, cost, k):>5.2f}x")
        print(f"{accept:>4}  " + " ".join(cells))


def print_batches(accept: float = 0.7) -> None:
    print(f"\n8B, draft of one layer, a = {accept}: k = 4, then the best k")
    batches = (1, 8, 32, 64, 128, 256)
    print("device    context" + "".join(f"{f'B={b}':>11}" for b in batches))
    ticket, document = PROMPT + OUTPUT // 2, 8_192
    for device, context in ((H100, ticket), (H100, document), (RTX_4090, ticket)):
        fits = [b for b in batches if b <= max_sequences(REF_8B, device, context)]
        fixed, best = [], []
        for batch in fits:

            def gain(k: int, b=batch, c=context, d=device) -> float:
                return speedup_at(b, c, accept, k, d)

            k = best_length(gain, longest=12)
            fixed.append(f"{gain(4):.2f}x")
            best.append(f"k={k} {gain(k):.2f}x")
        name = f"{device.name:<10}{context:>7,}"
        print(name + "".join(f"{cell:>11}" for cell in fixed))
        print(" " * len(name) + "".join(f"{cell:>11}" for cell in best))


def print_budget() -> None:
    batches = (1, 16, 64, 128, 256)
    print("\n8B on H100: tokens per request that one step can check for free")
    print("weights   context" + "".join(f"{f'B={b}':>8}" for b in batches))
    for int4, context in ((False, 1_100), (True, 1_100), (False, 8_192)):
        name = "INT4" if int4 else "BF16"
        stored = mean_bits(REF_8B, 4, 32) if int4 else 16
        limit = max_sequences(REF_8B, H100, context, stored)
        cells = [
            f"{free_tokens(b, context, int4):>8.1f}" if b <= limit else f"{'-':>8}"
            for b in batches
        ]
        print(f"{name:<8}{context:>9,}" + "".join(cells))


def print_against_paper(k: int = 3, context: int = 500) -> None:
    """EAGLE-3, table 3: 1.81 times faster with batch 2, 1.38 with batch 64."""
    small, large = (speedup_at(b, context, 0.7, k) for b in (2, 64))
    print(
        f"gain at batch 64 / gain at batch 2: cost model {large / small:.2f}, "
        f"EAGLE-3 in SGLang {1.38 / 1.81:.2f}"
    )


# region levers
def tokens_per_second(
    batch: int, int4: bool = False, accept: float = 0, spec: ModelSpec = REF_8B
) -> float:
    """Decode speed of each request for a stack of levers."""
    context = PROMPT + OUTPUT // 2
    bits = step_bits(spec, int4)
    plain = 1 / step_time(spec, H100, batch, 1, context, bits, **EFFICIENCY).seconds
    if not accept:
        return plain

    def gain(k: int) -> float:
        return speedup_at(batch, context, accept, k, H100, int4)

    return plain * gain(best_length(gain, longest=12))


# endregion


def print_levers() -> None:
    print("\ntokens per second of each request, 8B on H100, 1,100 tokens of context")
    batches = (1, 16, 64, 256)
    head = "".join(f"{f'B={b}':>8}" for b in batches)
    print(f"{'lever':<24}{head}   USD/1M at B=64")
    rows = {
        "nothing": {},
        "INT4": {"int4": True},
        "speculation, a = 0.7": {"accept": 0.7},
        "INT4 + speculation": {"int4": True, "accept": 0.7},
        "3B student": {"spec": REF_3B},
    }
    for name, choice in rows.items():
        speeds = [tokens_per_second(batch, **choice) for batch in batches]
        price = DOLLARS_PER_HOUR / 3_600 / (64 * speeds[2]) * 1e6
        cells = "".join(f"{speed:>8.0f}" for speed in speeds)
        print(f"{name:<24}{cells}{price:>17.3f}")
    print(f"3B student: {REF_3B.params:,} parameters")
    for int4, name in ((False, "BF16"), (True, "INT4")):
        guess, step = (
            weight_traffic(spec, step_bits(spec, int4)) for spec in (DRAFT_8B, REF_8B)
        )
        print(
            f"{name}: a step reads {step / 1e9:.1f} GB of weights, "
            f"a guess {guess / 1e9:.1f} GB, c = {guess / step:.2f}"
        )


def print_int4_lengths() -> None:
    print("\nbest k on H100 and its speedup, 1,100 tokens of context")
    batches = (1, 3, 64, 256)
    print("weights     a" + "".join(f"{f'B={b}':>12}" for b in batches))
    for int4, accept in ((False, 0.7), (True, 0.7), (True, 0.9)):
        cells = []
        for batch in batches:

            def gain(k: int, b=batch, a=accept, small=int4) -> float:
                return speedup_at(b, PROMPT + OUTPUT // 2, a, k, int4=small)

            k = best_length(gain, longest=12)
            cells.append(f"{f'k={k} {gain(k):.2f}x':>12}")
        print(f"{'INT4' if int4 else 'BF16':<8}{accept:>5}" + "".join(cells))


def main() -> None:
    exact = print_exactness()
    print_formula()
    print_budget()
    print_batches()
    print_against_paper()
    table = print_nokhodi()
    print_levers()
    print_int4_lengths()
    results.save("ch21_speculative_decoding", {"exact": exact, "nokhodi": table})


if __name__ == "__main__":
    main()
