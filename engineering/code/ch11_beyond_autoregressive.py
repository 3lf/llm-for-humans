"""Chapter 11: a memory of fixed size, and text that is not made left to right."""

import torch
from torch import Tensor

from llmeng import results
from llmeng.cost import (
    H100,
    Device,
    kv_bytes_per_token,
    step_time,
    weight_bytes,
    weight_traffic,
)
from llmeng.evaluate import low_high
from llmeng.serving import EFFICIENCY, OUTPUT, PROMPT
from llmeng.specs import GIB, MIB, REF_8B, ModelSpec

DIM = 64  # width of the state in the small experiments


# region recurrence
def write_sum(state: Tensor, key: Tensor, value: Tensor, keep: float = 1.0) -> Tensor:
    """Linear attention: add the pair to one matrix. keep < 1 fades the past."""
    return keep * state + torch.outer(value, key)


def write_delta(state: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Delta rule: first remove what the state already answers for this key.

    The old value goes away completely only when the key has length one.
    """
    return state + torch.outer(value - state @ key, key)


def read(state: Tensor, query: Tensor) -> Tensor:
    """The answer to a query. The cost does not depend on the length of the past."""
    return state @ query


# endregion


# region attention
def read_attention(keys: Tensor, values: Tensor, query: Tensor) -> Tensor:
    """Softmax attention: every pair is still there, and the best match wins."""
    sharpness = keys.shape[1] ** 0.5
    return (keys @ query * sharpness).softmax(dim=0) @ values


# endregion


def directions(count: int, dim: int, rng: torch.Generator) -> Tensor:
    """Random vectors of length one."""
    x = torch.randn(count, dim, generator=rng)
    return x / x.norm(dim=1, keepdim=True)


def hits(answers: Tensor, values: Tensor) -> Tensor:
    """For each pair: is its stored value the nearest one to the answer?"""
    return (answers @ values.T).argmax(dim=1) == torch.arange(len(values))


# region recall
def recall(count: int, dim: int, seed: int, keep: float = 1.0) -> Tensor:
    """Store `count` pairs in one dim x dim state, then ask for each of them."""
    rng = torch.Generator().manual_seed(seed)
    keys, values = directions(count, dim, rng), directions(count, dim, rng)
    state = torch.zeros(dim, dim)
    for key, value in zip(keys, values, strict=True):
        state = write_sum(state, key, value, keep)
    return hits(torch.stack([read(state, key) for key in keys]), values)


# endregion


def recall_attention(count: int, dim: int, seed: int) -> Tensor:
    rng = torch.Generator().manual_seed(seed)
    keys, values = directions(count, dim, rng), directions(count, dim, rng)
    answers = torch.stack([read_attention(keys, values, key) for key in keys])
    return hits(answers, values)


def recall_by_age(keep: float, count: int = 512, seeds: int = 10) -> list[float]:
    """Recall of each eighth of the text; the last one holds the newest pairs."""
    runs = [recall(count, DIM, seed, keep).float() for seed in range(seeds)]
    return torch.stack(runs).view(seeds, 8, -1).mean(dim=(0, 2)).tolist()


def recall_after_updates(write, versions: int, count: int = 32, seed: int = 0) -> float:
    """Give each key a new value several times, then ask for the last value."""
    rng = torch.Generator().manual_seed(seed)
    keys = directions(count, DIM, rng)
    state = torch.zeros(DIM, DIM)
    for _ in range(versions):
        values = directions(count, DIM, rng)
        for key, value in zip(keys, values, strict=True):
            state = write(state, key, value)
    answers = torch.stack([read(state, key) for key in keys])
    return float(hits(answers, values).float().mean())


# region state-bytes
def state_bytes(spec: ModelSpec, context: int, attention_share: float) -> float:
    """Memory of one sequence when the other layers keep a d_h x d_h state per head."""
    growing = attention_share * context * kv_bytes_per_token(spec)
    per_layer = spec.heads * spec.head_dim**2 * 2  # BF16
    return growing + (1 - attention_share) * spec.layers * per_layer


# endregion


# region hybrid
def hybrid_gain(batch: int, context: int, attention_share: float = 0.25) -> float:
    """Decode speedup when memory traffic decides: weights + KV + small states."""

    def traffic(share: float) -> float:
        kv = share * context * kv_bytes_per_token(REF_8B)
        state = state_bytes(REF_8B, 0, share)
        # KV is only read; a state is read and written back in every step.
        return weight_traffic(REF_8B) + batch * (kv + 2 * state)

    return traffic(1) / traffic(attention_share)


def sequences_that_fit(context: int, attention_share: float) -> int:
    free = (H100.memory_gib - 2) * GIB - weight_bytes(REF_8B)
    return int(free // state_bytes(REF_8B, context, attention_share))


# endregion


# region denoiser
def marginals(table: Tensor, known: Tensor) -> Tensor:
    """P(token | all known tokens) for each position of a Markov chain.

    known has shape [B, T] and holds -1 where the token is masked.
    """
    table = table + 1e-6  # after a wrong guess no text is legal: do not divide by 0
    states = table.shape[0]
    allowed = torch.nn.functional.one_hot(known.clamp(min=0), states).double()
    allowed[known < 0] = 1
    left, right = allowed.clone(), torch.ones_like(allowed)
    for t in range(1, known.shape[1]):
        left[:, t] *= left[:, t - 1] @ table
        left[:, t] /= left[:, t].sum(dim=1, keepdim=True)
    for t in range(known.shape[1] - 2, -1, -1):
        right[:, t] = (right[:, t + 1] * allowed[:, t + 1]) @ table.T
        right[:, t] /= right[:, t].sum(dim=1, keepdim=True)
    both = left * right
    return both / both.sum(dim=2, keepdim=True)


# endregion


# region denoise
def denoise(
    table: Tensor, length: int, per_pass: int, texts: int, rng, spread: bool = False
) -> list[Tensor]:
    """Fill up to `per_pass` open positions at a time."""
    if per_pass < 1:
        raise ValueError("per_pass must be positive")
    text = torch.full((texts, length), -1)
    history = [text]
    for remaining in range(length, 0, -per_pass):
        probs = marginals(table, text)
        guess = torch.multinomial(probs.flatten(0, 1), 1, generator=rng)
        guess = guess.view(texts, length)
        # Which positions first: far from each other, or the most certain guesses?
        sure = probs.gather(2, guess[..., None])[..., 0]
        first = far_apart(length).expand(texts, -1) if spread else sure
        count = min(per_pass, remaining)
        chosen = first.masked_fill(text >= 0, -1).topk(count, dim=1).indices
        text = text.scatter(1, chosen, guess.gather(1, chosen))
        history.append(text)
    return history


# endregion


def far_apart(length: int) -> Tensor:
    """Priority 1, 1/2, 1/4, 1/4, ...: halve the empty spaces again and again."""
    bits = (length - 1).bit_length()
    order = [int(f"{i:0{bits}b}"[::-1], 2) for i in range(length)]
    return 1 / (1 + torch.tensor(order, dtype=torch.double))


def sparse_chain(states: int = 12, successors: int = 3, seed: int = 0) -> Tensor:
    """A language with grammar: only a few tokens may follow each token."""
    rng = torch.Generator().manual_seed(seed)
    table = torch.zeros(states, states, dtype=torch.double)
    for row in table:
        chosen = torch.randperm(states, generator=rng)[:successors]
        row[chosen] = torch.rand(successors, generator=rng, dtype=torch.double) + 0.2
    return table / table.sum(dim=1, keepdim=True)


def broken_share(table: Tensor, text: Tensor) -> float:
    """Share of neighbour pairs that the language does not allow."""
    return float((table[text[:, :-1], text[:, 1:]] == 0).double().mean())


# region diffusion-speedup
def diffusion_speedup(
    batch: int, block: int, passes: int, context: int, device: Device = H100
) -> float:
    """Time of `block` one-token steps against `passes` steps on the whole block."""

    def seconds(new_tokens: int) -> float:
        step = step_time(REF_8B, device, batch, new_tokens, context, **EFFICIENCY)
        return step.seconds

    return block * seconds(1) / (passes * seconds(block))


# endregion


def print_capacity() -> dict:
    counts = (16, 32, 64, 128, 256, 512, 1_024)
    dims = (32, 64, 128)
    print("recall of stored pairs, 5 seeds, lowest to highest")
    print(" pairs" + "".join(f"{f'{d} x {d}':>15}" for d in dims) + "      Attention")
    data: dict = {"counts": counts, "attention": []} | {str(d): [] for d in dims}
    for count in counts:
        line = f"{count:>6,}"
        for dim in dims:
            shares = [float(recall(count, dim, s).float().mean()) for s in range(5)]
            data[str(dim)].append((min(shares), sum(shares) / 5, max(shares)))
            line += f"{low_high(shares):>15}"
        shares = [
            float(recall_attention(count, DIM, s).float().mean()) for s in range(5)
        ]
        data["attention"].append((min(shares), sum(shares) / 5, max(shares)))
        print(line + f"{low_high(shares):>15}")

    print("\nrecall by age, 512 pairs, 10 seeds: oldest eighth ... newest eighth")
    for name, keep in (("keep = 1", 1.0), ("keep = 0.98", 0.98)):
        ages = recall_by_age(keep)
        print(f"{name:<12}" + "".join(f"{share:>6.2f}" for share in ages))

    print("\nrecall of the last value after 1, 2, 4, 8 versions of 32 facts, 5 seeds")
    for name, write in (("sum", write_sum), ("delta rule", write_delta)):
        cells = [
            low_high([recall_after_updates(write, n, seed=s) for s in range(5)])
            for n in (1, 2, 4, 8)
        ]
        print(f"{name:<12}" + "".join(f"{cell:>15}" for cell in cells))
    return data


def print_memory() -> None:
    print("\nmemory of one sequence, 8B shape, BF16")
    print(" context   all attention    1 in 4 layers   no attention")
    for context in (1_200, 8_192, 131_072):
        sizes = [state_bytes(REF_8B, context, share) / MIB for share in (1, 0.25, 0)]
        print(f"{context:>8,}" + "".join(f"{size:>12,.0f} MiB" for size in sizes))


def print_hybrid() -> None:
    print("\nhybrid with 1 attention layer in 4 against all attention, 8B on H100")
    print(" context   batch   decode speedup   sequences that fit")
    for context, batch in ((1_100, 64), (8_192, 32), (131_072, 3)):
        before, after = (sequences_that_fit(context, share) for share in (1, 0.25))
        print(
            f"{context:>8,}{batch:>8}{hybrid_gain(batch, context):>16.2f}x"
            f"{before:>12} to {after:,}"
        )


def print_denoiser(length: int = 32, texts: int = 2_000) -> None:
    def broken(table: Tensor, per_pass: int, spread: bool) -> float:
        rng = torch.Generator().manual_seed(0)
        text = denoise(table, length, per_pass, texts, rng, spread)[-1]
        return broken_share(table, text)

    table = sparse_chain()
    print(f"\nideal denoiser, {length} tokens, {texts:,} texts: broken pairs")
    print("tokens per pass   passes   most certain first   far apart first")
    for per_pass in (1, 2, 4, 8, 16, 32):
        line = f"{per_pass:>15} {length // per_pass:>8}"
        for spread, width in ((False, 21), (True, 18)):
            line += f"{broken(table, per_pass, spread):>{width}.1%}"
        print(line)

    others = [sparse_chain(seed=seed) for seed in range(1, 7)]
    print("six other languages, lowest to highest")
    for per_pass in (2, 8):
        line = f"{per_pass:>15} {length // per_pass:>8}"
        for spread, width in ((False, 21), (True, 18)):
            shares = [broken(other, per_pass, spread) for other in others]
            cell = f"{min(shares):.1%} to {max(shares):.1%}"
            line += f"{cell:>{width}}"
        print(line)


def print_diffusion() -> dict:
    batches, context = (1, 4, 8, 16, 32, 64, 128), PROMPT + OUTPUT // 2
    print("\nspeedup of a diffusion model, 8B on H100, blocks of 32 tokens")
    print("   batch" + "".join(f"{b:>7}" for b in batches))
    curves = {}
    for passes in (4, 8, 16):
        gains = [diffusion_speedup(b, 32, passes, context) for b in batches]
        curves[str(passes)] = gains
        print(f"{passes:>2} passes" + "".join(f"{gain:>6.2f}x" for gain in gains))
    return {"batches": batches, "curves": curves}


def main() -> None:
    capacity = print_capacity()
    print_memory()
    print_hybrid()
    print_denoiser()
    diffusion = print_diffusion()
    results.save("ch11_beyond_autoregressive", {"capacity": capacity} | diffusion)


if __name__ == "__main__":
    main()
