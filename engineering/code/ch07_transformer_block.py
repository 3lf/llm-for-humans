"""Chapter 7: a Transformer block from zero, with every claim measured."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from llmeng import results
from llmeng.cost import forward_flops
from llmeng.data import load_tokenizer
from llmeng.model import GPT, GatedFFN, RMSNorm, count_params
from llmeng.specs import NOKHODI, REF_8B, ModelSpec
from llmeng.train import load_base, split_corpus

SPECS = (NOKHODI, REF_8B)
QWEN3_06B = ModelSpec(  # config.json of Qwen/Qwen3-0.6B, read in December 2026
    name="Qwen3-0.6B",
    vocab=151_936,
    layers=28,
    d_model=1_024,
    heads=16,
    kv_heads=8,
    head_dim=128,
    d_ff=3_072,
    tied=True,
)


# region attend
def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Every query mixes the values of its own position and of the past."""
    scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
    rows, columns = scores.shape[-2:]
    future = torch.ones(rows, columns, dtype=torch.bool, device=q.device)
    scores = scores.masked_fill(future.triu(columns - rows + 1), float("-inf"))
    return scores.softmax(dim=-1) @ v


# endregion


# region heads
class PlainAttention(nn.Module):
    """Several heads. No position signal, no shared keys, no cache."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.head_dim, width = spec.head_dim, spec.heads * spec.head_dim
        self.wq = nn.Linear(spec.d_model, width, bias=False)
        self.wk = nn.Linear(spec.d_model, width, bias=False)
        self.wv = nn.Linear(spec.d_model, width, bias=False)
        self.wo = nn.Linear(width, spec.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        def split(y: Tensor) -> Tensor:  # [B, T, width] -> [B, heads, T, head_dim]
            return y.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        out = attend(split(self.wq(x)), split(self.wk(x)), split(self.wv(x)))
        return self.wo(out.transpose(1, 2).flatten(2))


# endregion


# region block
class Block(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.norm_attn, self.norm_ffn = RMSNorm(spec.d_model), RMSNorm(spec.d_model)
        self.attn, self.ffn = PlainAttention(spec), GatedFFN(spec)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm_attn(x))
        return x + self.ffn(self.norm_ffn(x))


# endregion


# region model
class Model(nn.Module):
    """Embedding table, blocks, one last norm, and the table again as the head."""

    def __init__(self, spec: ModelSpec, block: type[nn.Module] = Block):
        super().__init__()
        self.embed = nn.Embedding(spec.vocab, spec.d_model)
        self.blocks = nn.ModuleList(block(spec) for _ in range(spec.layers))
        self.norm = RMSNorm(spec.d_model)
        for name, weight in self.named_parameters():
            if weight.ndim == 2:
                writes = name.endswith(("wo.weight", "down.weight"))
                depth = 2 * spec.layers if writes else 1
                nn.init.normal_(weight, std=0.02 / depth**0.5)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return F.linear(self.norm(x), self.embed.weight)


# endregion


# region no-residual
class NoResidual(Block):
    """The same parts, but each branch replaces its input."""

    def forward(self, x: Tensor) -> Tensor:
        x = self.attn(self.norm_attn(x))
        return self.ffn(self.norm_ffn(x))


# endregion


def rms(x: Tensor) -> float:
    return x.pow(2).mean().sqrt().item()


# region by-hand
def by_hand() -> Tensor:
    """One query, two keys, two values: small enough for a pen."""
    q = torch.tensor([[2.0, 0.0, 1.0, 1.0]])
    k = torch.tensor([[2.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    v = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
    scores = q @ k.T / 4**0.5
    weights = scores.softmax(dim=-1)
    first, second = weights[0].tolist()
    print(f"scores {scores[0].tolist()}, weights [{first:.2f}, {second:.2f}]")
    return weights @ v


# endregion


# region saturation
def saturation(head_dim: int, keys: int = 64, draws: int = 4_000) -> dict:
    """Random unit-variance vectors: what does softmax do with their products?"""
    q, k = torch.randn(draws, 1, head_dim), torch.randn(draws, keys, head_dim)
    raw = (q * k).sum(dim=-1)
    result = {"head_dim": head_dim, "std": raw.std().item()}
    for name, scores in (("raw", raw), ("scaled", raw / head_dim**0.5)):
        p = scores.softmax(dim=-1)
        result[f"top_{name}"] = p.max(dim=-1).values.mean().item()
        result[f"slope_{name}"] = (p * (1 - p)).sum(dim=-1).mean().item()
    return result


# endregion


# region decode
@torch.no_grad()
def decode_one(attention: PlainAttention, x: Tensor) -> tuple[Tensor, Tensor]:
    """The last row of the full result, and the same row from stored K and V."""
    q, k, v = attention.wq(x), attention.wk(x), attention.wv(x)
    full = attend(q, k, v)
    stored_k, stored_v = k[:-1], v[:-1]  # computed before the last token arrived
    new_k, new_v = attention.wk(x[-1:]), attention.wv(x[-1:])
    keys, values = torch.cat((stored_k, new_k)), torch.cat((stored_v, new_v))
    return full[-1:], attend(q[-1:], keys, values)


# endregion


# region gradients
def gradient_by_depth(
    block: type[nn.Module], seed: int, layers: int = 32
) -> list[float]:
    """Gradient norm at the input of each block, relative to the last block."""
    torch.manual_seed(seed)
    model = Model(NOKHODI.with_(layers=layers), block)
    inputs: list[Tensor] = []
    for layer in model.blocks:
        layer.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    tokens = torch.randint(0, NOKHODI.vocab, (4, 65))
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    norms = [g.norm().item() for g in torch.autograd.grad(loss, inputs)]
    return [n / norms[-1] for n in norms]


# endregion


# region order
@torch.no_grad()
def order_effect(blocks: int, first: str, second: str) -> float:
    """Largest change at the last position when earlier words swap places."""
    torch.manual_seed(0)
    model = Model(NOKHODI.with_(layers=blocks))
    a, b = (torch.tensor([load_tokenizer().encode(t)]) for t in (first, second))
    assert sorted(a[0].tolist()) == sorted(b[0].tolist())
    return (model(a)[0, -1] - model(b)[0, -1]).abs().max().item()


# endregion


@torch.no_grad()
def main_path_rms(model: GPT) -> list[float]:
    """Size of the numbers on the main path of a model, block by block."""
    sizes: list[float] = []
    for block in model.blocks:
        block.register_forward_pre_hook(lambda _, args: sizes.append(rms(args[0])))
    model.norm.register_forward_pre_hook(lambda _, args: sizes.append(rms(args[0])))
    model(split_corpus()[1][:1_024].view(4, 256))
    return sizes


def score_std_at_init(spec: ModelSpec, weight_std: float = 0.02) -> float:
    """Spread of the raw scores q·k for inputs of size 1 and random weights."""
    variance_of_q = weight_std**2 * spec.d_model  # the same for k
    return variance_of_q * spec.head_dim**0.5


# region equal-work
def equal_work_context(spec: ModelSpec) -> float:
    """Mean visible context where pairs of tokens cost as much as the weights."""
    weights = forward_flops(spec, new_tokens=1, context=0)
    one_pair = forward_flops(spec, new_tokens=1, context=1) - weights
    return weights / one_pair


# endregion


# region leak
@torch.no_grad()
def future_leak(model: nn.Module, vocab: int, tokens: int = 32) -> float:
    """Change only the last token. The logits before it must stay the same."""
    ids = torch.randint(0, vocab, (1, tokens))
    changed = ids.clone()
    changed[0, -1] = (ids[0, -1] + 1) % vocab
    return (model(ids) - model(changed))[0, :-1].abs().max().item()


# endregion


def counted_flops(model: nn.Module, tokens: int) -> int:
    """PyTorch looks at every matrix product that really runs."""
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, tokens, dtype=torch.long))
    return counter.get_total_flops()


def print_attention() -> None:
    print("one query, two keys")
    first, second = by_hand()[0].tolist()
    print(f"output [{first:.1f}, {second:.1f}]")

    print("\nrandom vectors, 64 keys: spread of the score, largest weight, slope")
    print(" head dim     std   raw: top  slope   scaled: top  slope")
    for head_dim in (16, 64, 128, 1_024):
        r = saturation(head_dim)
        print(
            f"{head_dim:>9,} {r['std']:>7.1f} {r['top_raw']:>10.2f} "
            f"{r['slope_raw']:>6.2f} {r['top_scaled']:>13.2f} {r['slope_scaled']:>6.2f}"
        )
    for spec in (NOKHODI, REF_8B):
        print(f"{spec.name}: std of raw scores at init {score_std_at_init(spec):.1f}")


def print_block() -> None:
    model = Model(NOKHODI)
    x = torch.randn(2, 6, NOKHODI.d_model)
    full, stored = decode_one(model.blocks[0].attn, x[0])
    print(
        f"\nlast row from stored K and V: difference {(full - stored).abs().max():.0e}"
    )

    print("\nsize (RMS) of the main path in the trained model")
    sizes = main_path_rms(load_base().cpu())
    print("before each block and at the end: " + " ".join(f"{s:.2f}" for s in sizes))

    print("\ngradient at the input of a block, relative to block 32 of 32")
    print("mean, lowest and highest of 3 seeds")
    print(" block     with main path                    without")
    with_path, without = (
        [gradient_by_depth(block, seed) for seed in range(3)]
        for block in (Block, NoResidual)
    )
    for i in (0, 1, 7, 15, 23, 31):
        cells = [f"{i + 1:>6}"]
        for runs, form in ((with_path, ">6.1f"), (without, ">9,.0f")):
            values = [run[i] for run in runs]
            shown = (sum(values) / len(values), min(values), max(values))
            cells.append("".join(format(value, form) for value in shown))
        print("  ".join(cells))
    results.save("ch07_transformer_block", {"with": with_path, "without": without})


def print_counts() -> None:
    print("\nparameters               nokhodi               ref-8b")
    rows = {
        "attention": lambda s: s.layers * s.attention_params,
        "ffn": lambda s: s.layers * s.ffn_params,
        "norms": lambda s: (2 * s.layers + 1) * s.d_model,
        "tables": lambda s: (1 if s.tied else 2) * s.vocab * s.d_model,
    }
    for name, count in rows.items():
        cells = [f"{count(s):>16,} {count(s) / s.params:>4.0%}" for s in SPECS]
        print(f"{name:<10}" + "".join(cells))
    print(f"{'total':<10}" + "     ".join(f"{s.params:>16,}" for s in SPECS))
    model = Model(NOKHODI)
    print(f"our model: {count_params(model):,}")

    counted, formula = counted_flops(model, 256), forward_flops(NOKHODI, 256, 256)
    print(f"\nFLOP of 256 tokens: counted {counted:,}, formula {formula:,}")
    for spec in SPECS:
        print(f"{spec.name}: equal work at a mean context of ", end="")
        print(f"{equal_work_context(spec):,.0f}")
    for length in (1_000, 8_192, 131_072):
        pairs = 1 - forward_flops(REF_8B, 1, 0) / forward_flops(REF_8B, 1, length / 2)
        print(f"ref-8b, prompt of {length:>7,}: pairs are {pairs:.0%} of the work")


def print_checks() -> None:
    leak = future_leak(Model(NOKHODI), NOKHODI.vocab)
    print(f"\nchange the last token: earlier logits move by {leak:.1e}")
    qk_norms = QWEN3_06B.layers * 2 * QWEN3_06B.head_dim  # one scale for Q, one for K
    total = QWEN3_06B.params + qk_norms
    print(f"{QWEN3_06B.name}: {total:,} parameters, {2 * total:,} bytes in BF16")


def print_order() -> None:
    first, second = "دیروز سگ گربه رو دید", "دیروز گربه سگ رو دید"
    print("\nswap two earlier words: largest change of the last logits")
    for blocks in (1, 2, 4):
        print(f"{blocks} block(s): {order_effect(blocks, first, second):.1e}")


def main() -> None:
    torch.manual_seed(0)
    print_attention()
    print_block()
    print_counts()
    print_checks()
    print_order()


if __name__ == "__main__":
    main()
