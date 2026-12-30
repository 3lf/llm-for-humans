"""A small, complete decoder-only Transformer.

The parts are the ones that current open-weight models use: RMSNorm before each
branch, rotary positions, grouped-query attention, a gated FFN, and a KV cache.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmeng.specs import ModelSpec


# region rmsnorm
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.scale


# endregion


# region rope
def rope_angles(head_dim: int, positions: Tensor, base: float = 10_000.0) -> Tensor:
    """Rotation angle of each (position, pair of dimensions)."""
    pairs = torch.arange(0, head_dim, 2, device=positions.device).float()
    inv_freq = base ** (-pairs / head_dim)
    return positions.float()[:, None] * inv_freq[None, :]


def apply_rope(x: Tensor, angles: Tensor) -> Tensor:
    """Rotate each pair (x_even, x_odd). x has shape [B, heads, T, head_dim]."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


# endregion


class KVCache:
    """Keys and values of every layer, preallocated for max_len positions."""

    def __init__(self, spec: ModelSpec, batch: int, max_len: int, **kwargs):
        shape = (spec.layers, batch, spec.kv_heads, max_len, spec.head_dim)
        self.k = torch.zeros(shape, **kwargs)
        self.v = torch.zeros(shape, **kwargs)
        self.length = 0

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Append new positions of one layer and return all positions so far."""
        end = self.length + k.shape[2]
        if end > self.k.shape[3]:
            raise ValueError(f"the KV cache has only {self.k.shape[3]} positions")
        self.k[layer, :, :, self.length : end] = k
        self.v[layer, :, :, self.length : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]


# region attention
class Attention(nn.Module):
    def __init__(self, spec: ModelSpec, layer: int):
        super().__init__()
        self.spec, self.layer = spec, layer
        q_dim = spec.heads * spec.head_dim
        kv_dim = spec.kv_heads * spec.head_dim
        self.wq = nn.Linear(spec.d_model, q_dim, bias=False)
        self.wk = nn.Linear(spec.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(spec.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, spec.d_model, bias=False)

    def forward(self, x: Tensor, angles: Tensor, cache: KVCache | None) -> Tensor:
        batch, time, _ = x.shape

        def split(y: Tensor, heads: int) -> Tensor:
            return y.view(batch, time, heads, self.spec.head_dim).transpose(1, 2)

        q = apply_rope(split(self.wq(x), self.spec.heads), angles)
        k = apply_rope(split(self.wk(x), self.spec.kv_heads), angles)
        v = split(self.wv(x), self.spec.kv_heads)
        if cache is not None:
            k, v = cache.update(self.layer, k, v)

        groups = self.spec.heads // self.spec.kv_heads
        k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)

        scores = q @ k.transpose(-2, -1) / self.spec.head_dim**0.5
        past = k.shape[2] - time  # cached positions are always visible
        visible = torch.ones(time, k.shape[2], dtype=torch.bool, device=x.device)
        scores = scores.masked_fill(~visible.tril(past), float("-inf"))
        out = scores.softmax(dim=-1) @ v
        return self.wo(out.transpose(1, 2).reshape(batch, time, -1))


# endregion


# region ffn
class GatedFFN(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.up = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.gate = nn.Linear(spec.d_model, spec.d_ff, bias=False)
        self.down = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# endregion


# region block
class Block(nn.Module):
    def __init__(self, spec: ModelSpec, layer: int):
        super().__init__()
        self.norm_attn, self.norm_ffn = RMSNorm(spec.d_model), RMSNorm(spec.d_model)
        self.attn = Attention(spec, layer)
        self.ffn = GatedFFN(spec)

    def forward(self, x: Tensor, angles: Tensor, cache: KVCache | None) -> Tensor:
        x = x + self.attn(self.norm_attn(x), angles, cache)
        return x + self.ffn(self.norm_ffn(x))


# endregion


class GPT(nn.Module):
    def __init__(self, spec: ModelSpec, rope_base: float = 10_000.0):
        super().__init__()
        self.spec, self.rope_base = spec, rope_base
        self.embed = nn.Embedding(spec.vocab, spec.d_model)
        self.blocks = nn.ModuleList(Block(spec, i) for i in range(spec.layers))
        self.norm = RMSNorm(spec.d_model)
        self.head = nn.Linear(spec.d_model, spec.vocab, bias=False)
        if spec.tied:
            self.head.weight = self.embed.weight
        self.apply(self._init)
        for block in self.blocks:  # keep the residual stream variance bounded
            for out in (block.attn.wo, block.ffn.down):
                nn.init.normal_(out.weight, std=0.02 / (2 * spec.layers) ** 0.5)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: Tensor, cache: KVCache | None = None) -> Tensor:
        """Return logits [B, T, vocab]. With a cache, tokens are only the new ones."""
        start = cache.length if cache is not None else 0
        positions = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        angles = rope_angles(self.spec.head_dim, positions, self.rope_base)
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, angles, cache)
        if cache is not None:
            cache.length += tokens.shape[1]
        return self.head(self.norm(x))

    # region generate
    @torch.no_grad()
    def generate(
        self, prompt: Tensor, new_tokens: int, temperature: float = 0.0
    ) -> Tensor:
        """Prefill once, then decode one token at a time."""
        batch, length = prompt.shape
        cache = KVCache(
            self.spec,
            batch,
            length + new_tokens,
            device=prompt.device,
            dtype=self.embed.weight.dtype,
        )
        tokens, step_input = prompt, prompt
        for _ in range(new_tokens):
            logits = self(step_input, cache)[:, -1]
            if temperature == 0:
                step_input = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = (logits / temperature).softmax(dim=-1)
                step_input = torch.multinomial(probs, 1)
            tokens = torch.cat((tokens, step_input), dim=1)
        return tokens

    # endregion


def count_params(model: nn.Module) -> int:
    """Number of parameters; shared tensors count once."""
    return sum(p.numel() for p in model.parameters())
