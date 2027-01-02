"""Chapter 8: what one token leaves in the cache, and how to make it smaller."""

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean

import torch
from torch import Tensor, nn

from llmeng import results
from llmeng.cost import H100, Device, weight_bytes, weight_traffic
from llmeng.model import GPT, Attention, apply_rope
from llmeng.serving import MEMORY_EFF
from llmeng.specs import GIB, NOKHODI, REF_8B
from llmeng.train import load_base, sample_batch, split_corpus, val_loss

# Fields of the public config.json files, as they are written there on 2026-12-23.
CONFIGS = {
    "Qwen2.5-72B": {
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "hidden_size": 8_192,
        "sliding_window": 131_072,
        "use_sliding_window": False,
    },
    "DeepSeek-V3": {
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "hidden_size": 7_168,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    },
    "Gemma 3 27B": {
        "num_hidden_layers": 62,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "hidden_size": 5_376,
        "head_dim": 128,
        "sliding_window": 1_024,
        "sliding_window_pattern": 6,
    },
    "gpt-oss-20b": {
        "num_hidden_layers": 24,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "hidden_size": 2_880,
        "head_dim": 64,
        "sliding_window": 128,
        "layer_types": ["sliding_attention", "full_attention"] * 12,
    },
}


# region layout
@dataclass(frozen=True)
class CacheLayout:
    """What a model keeps in memory for the tokens that it has read."""

    full_layers: int  # these layers keep every token
    window_layers: int  # these layers keep only the last `window` tokens
    window: int
    values: int  # numbers for each token in each layer

    def bytes_at(self, tokens: int, bytes_per_value: float = 2) -> float:
        kept = self.full_layers * tokens + self.window_layers * min(tokens, self.window)
        return kept * self.values * bytes_per_value


# endregion


# region config
def read_layout(config: dict) -> CacheLayout:
    """From the fields of a config.json to the layout of the cache."""
    if {"num_global_key_value_heads", "compress_ratios"} & config.keys():
        raise ValueError("this model needs its own formula for the cache")
    layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
    if "kv_lora_rank" in config:  # MLA: one latent vector and one small rotary key
        values = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    else:
        head_dim = config.get("head_dim") or config["hidden_size"] // heads
        values = 2 * config["num_key_value_heads"] * head_dim

    window = config.get("sliding_window") or 0
    if "layer_types" in config:
        full = config["layer_types"].count("full_attention")
    elif "sliding_window_pattern" in config:  # every n-th layer is full
        full = layers // config["sliding_window_pattern"]
    elif "full_attention_interval" in config:  # the other layers are linear
        full = layers // config["full_attention_interval"]
    elif config.get("use_sliding_window", True) and window:
        full = 0
    else:  # some files give a window and switch it off
        full = layers
    return CacheLayout(full, layers - full, window, values)


# endregion

# The 8B model with other attention designs; all other sizes stay the same.
DESIGNS = {
    "MHA, 32 KV heads": CacheLayout(32, 0, 0, 2 * 32 * 128),
    "GQA, 8 KV heads": CacheLayout(32, 0, 0, 2 * 8 * 128),
    "MQA, 1 KV head": CacheLayout(32, 0, 0, 2 * 1 * 128),
    "MLA, 512 + 64": CacheLayout(32, 0, 0, 512 + 64),
    "GQA, 5:1 window": CacheLayout(5, 27, 1_024, 2 * 8 * 128),
}


TOGETHER = 15  # long documents: the number that fits with every design


# region capacity
def fits(layout: CacheLayout, device: Device, context: int) -> int:
    """Sequences that fit next to the BF16 weights of the 8B model."""
    free = (device.memory_gib - 2) * GIB - weight_bytes(REF_8B)
    return int(free // layout.bytes_at(context))


def memory_step_ms(
    layout: CacheLayout, device: Device, batch: int, context: int
) -> float:
    """Decode step when the memory is the bottleneck."""
    traffic = weight_traffic(REF_8B) + batch * layout.bytes_at(context)
    return 1e3 * traffic / (device.bandwidth * MEMORY_EFF)


# endregion


# region masks
def window_mask(time: int, window: int) -> Tensor:
    """Each token sees itself and the window - 1 tokens before it."""
    past = torch.ones(time, time, dtype=torch.bool).tril()
    return past.triu(1 - window)


def top_k_mask(scores: Tensor, k: int) -> Tensor:
    """Each token sees up to k positions, including its own if it scores high."""
    past = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
    scores = scores.masked_fill(~past, float("-inf"))
    best = scores.topk(min(k, scores.shape[-1])).indices
    selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, best, True)
    return past & selected


# endregion


# region share
def share(kv: Tensor, groups: int) -> Tensor:
    """KV heads [0, 1] become [0, 0, 1, 1]: neighbours share one KV head."""
    return kv.repeat_interleave(groups, dim=1)


def share_wrong(kv: Tensor, groups: int) -> Tensor:
    """KV heads [0, 1] become [0, 1, 0, 1]. The shape is the same."""
    return kv.repeat(1, groups, 1, 1)


# endregion


# region ring
class RingCache:
    """Keys and values of the last `window` tokens. The newest replaces the oldest."""

    def __init__(self, window: int, head_dim: int):
        self.k = torch.zeros(window, head_dim)
        self.v = torch.zeros(window, head_dim)
        self.seen = 0

    def add(self, k: Tensor, v: Tensor) -> None:
        slot = self.seen % len(self.k)
        self.k[slot], self.v[slot] = k, v
        self.seen += 1

    def read(self, q: Tensor) -> Tensor:
        kept = min(self.seen, len(self.k))
        scores = self.k[:kept] @ q / len(q) ** 0.5
        return scores.softmax(dim=0) @ self.v[:kept]


# endregion


class Probe(nn.Module):
    """A trained attention layer with one part replaced: no weight changes."""

    def __init__(
        self,
        base: Attention,
        choose: Callable[[Tensor], Tensor] | None = None,
        basis: Tensor | None = None,
        expand: Callable[[Tensor, int], Tensor] = share,
    ):
        super().__init__()
        self.base, self.choose, self.expand = base, choose, expand
        self.basis = basis  # [2 * kv_dim, latent size]
        self.kv = torch.empty(0)

    def forward(self, x: Tensor, angles: Tensor, cache: None) -> Tensor:
        spec, (batch, time, _) = self.base.spec, x.shape

        def split(y: Tensor) -> Tensor:
            return y.view(batch, time, -1, spec.head_dim).transpose(1, 2)

        self.kv = torch.cat((self.base.wk(x), self.base.wv(x)), dim=-1)
        kv = self.kv
        if self.basis is not None:  # cache kv @ basis, and rebuild K and V from it
            kv = kv @ self.basis @ self.basis.T
        k, v = (split(part) for part in kv.chunk(2, dim=-1))
        groups = spec.heads // spec.kv_heads
        k, v = self.expand(apply_rope(k, angles), groups), self.expand(v, groups)
        q = apply_rope(split(self.base.wq(x)), angles)

        scores = q @ k.mT / spec.head_dim**0.5
        visible = self.choose(scores) if self.choose else window_mask(time, time)
        scores = scores.masked_fill(~visible.to(x.device), float("-inf"))
        out = scores.softmax(dim=-1) @ v
        return self.base.wo(out.transpose(1, 2).reshape(batch, time, -1))


def probe_loss(model: GPT, ids: Tensor, bases: list[Tensor] | None = None, **kwargs):
    """Validation loss with a Probe in every layer. The model is restored after."""
    layers = [block.attn for block in model.blocks]
    for i, block in enumerate(model.blocks):
        basis = bases[i] if bases else None
        block.attn = Probe(layers[i], basis=basis, **kwargs)
    loss = val_loss(model, ids)
    for block, layer in zip(model.blocks, layers, strict=True):
        block.attn = layer
    return loss


# region principal
@torch.no_grad()
def principal_directions(model: GPT, ids: Tensor) -> list[Tensor]:
    """For each layer: the directions that carry most of K and V, best first."""
    layers = [block.attn for block in model.blocks]
    for block in model.blocks:
        block.attn = Probe(block.attn)
    inputs, _ = sample_batch(ids, 64, 256, torch.Generator().manual_seed(0))
    device = model.embed.weight.device
    model(inputs.to(device))
    bases = []
    for block, layer in zip(model.blocks, layers, strict=True):
        kv = block.attn.kv.flatten(0, 1).cpu().double()
        _, vectors = torch.linalg.eigh(kv.T @ kv)  # eigenvalues in ascending order
        bases.append(vectors.flip(1).float().to(device))
        block.attn = layer
    return bases


# endregion


def print_configs() -> None:
    print("KV cache of one sequence, BF16 (GiB)")
    print(f"{'model':<14}{'values':>8}{'full':>6}{'window':>8}", end="")
    contexts = (1_024, 32_768, 131_072)
    print("".join(f"{c:>10,}" for c in contexts))
    for name, config in CONFIGS.items():
        layout = read_layout(config)
        row = f"{name:<14}{layout.values:>8,}{layout.full_layers:>6}"
        row += f"{layout.window_layers:>8}"
        print(row + "".join(f"{layout.bytes_at(c) / GIB:>10.2f}" for c in contexts))


def print_designs() -> None:
    print("\n8B model on H100: KV of one long document, documents that fit,")
    print(f"and the decode step with {TOGETHER} documents")
    print(f"{'design':<18}{'GiB at 8K':>10}{'32K':>7}{'fit 8K':>8}{'32K':>6}{'ms':>7}")
    for name, layout in DESIGNS.items():
        gib = [layout.bytes_at(c) / GIB for c in (8_192, 32_768)]
        fit = [fits(layout, H100, c) for c in (8_192, 32_768)]
        step = memory_step_ms(layout, H100, TOGETHER, 8_192)
        print(
            f"{name:<18}{gib[0]:>10.2f}{gib[1]:>7.2f}{fit[0]:>8}{fit[1]:>6}{step:>7.1f}"
        )


SEEDS = (0, 1, 2)


def columns(values: list[float]) -> str:
    """Mean, lowest and highest value of the three models."""
    return "".join(f"{x:>8.2f}" for x in (fmean(values), min(values), max(values)))


def print_low_rank(models: list[GPT], train_ids: Tensor, val_ids: Tensor) -> dict:
    print("\nnumbers kept for each token and layer, instead of 512:")
    print("added loss (mean, lowest, highest of 3 models)")
    bases = [principal_directions(model, train_ids) for model in models]
    added = {}
    for rank in (256, 128, 64, 32, 16):
        cut = [[layer[:, :rank] for layer in basis] for basis in bases]
        added[rank] = [
            probe_loss(model, val_ids, bases=part) - probe_loss(model, val_ids)
            for model, part in zip(models, cut, strict=True)
        ]
        print(f"{rank:>6}{columns(added[rank])}")
    return added


def print_reading(models: list[GPT], val_ids: Tensor) -> dict:
    print("\ntokens that each head reads: added loss, mean of 3 models")
    print(f"{'k':>6}{'best k by score':>18}{'last k':>9}")
    full = [probe_loss(model, val_ids) for model in models]
    added = {}
    for k in (64, 32, 16, 8, 4):
        rules = (
            lambda s, k=k: top_k_mask(s, k),
            lambda s, k=k: window_mask(s.shape[-1], k),
        )
        added[k] = [
            sum(
                probe_loss(model, val_ids, choose=rule) - loss
                for model, loss in zip(models, full, strict=True)
            )
            / len(models)
            for rule in rules
        ]
        print(f"{k:>6}{added[k][0]:>18.2f}{added[k][1]:>9.2f}")
    return added


def print_sharing(val_ids: Tensor) -> dict:
    print("\nsmall model with 2 KV heads: loss (mean, lowest, highest of 3 models)")
    models = [load_base(NOKHODI.with_(kv_heads=2), seed=seed) for seed in SEEDS]
    losses = {}
    for name, expand in (("repeat_interleave", share), ("repeat", share_wrong)):
        losses[name] = [probe_loss(m, val_ids, expand=expand) for m in models]
        print(f"{name:<18}{columns(losses[name])}")
    return losses


def main() -> None:
    print_configs()
    print_designs()

    train_ids, val_ids = split_corpus()
    models = [load_base(seed=seed) for seed in SEEDS]
    full = [probe_loss(model, val_ids) for model in models]
    print("\nsmall model with 4 KV heads: loss (mean, lowest, highest of 3 models)")
    print(f"{'complete':<18}{columns(full)}")
    results.save(
        "ch08_attention_variants",
        {
            "full": full,
            "low_rank": print_low_rank(models, train_ids, val_ids),
            "read": print_reading(models, val_ids),
            "shared": print_sharing(val_ids),
        },
    )


if __name__ == "__main__":
    main()
