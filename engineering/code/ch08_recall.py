"""Chapter 8: does a smaller KV cache cost quality? A memory test with 3 seeds.

Eight cards come first; each has a colour, a shape and a number. Then come eight
questions such as "which number is on the red card?". One attention layer has to
find the card by one of two features, so it needs what the cache keeps.
"""

from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ch08_attention_variants import Probe, share_wrong, top_k_mask, window_mask
from llmeng import results
from llmeng.model import GPT, Attention, apply_rope, rope_angles
from llmeng.specs import ModelSpec
from llmeng.train import lr_at

SIDES, CARDS = 8, 8  # 8 colours, 8 shapes, 8 numbers; 8 cards in one text
FIRST_QUESTION = SIDES**3
VOCAB = FIRST_QUESTION + 2 * SIDES
WIDTH = 64


def make_cards(batch: int, rng: torch.Generator) -> tuple[Tensor, Tensor]:
    """Token ids [batch, cards + questions] and the correct number of each question."""

    def distinct() -> Tensor:
        return torch.rand(batch, SIDES, generator=rng).argsort(1)[:, :CARDS]

    colour, shape = distinct(), distinct()
    number = torch.randint(0, SIDES, (batch, CARDS), generator=rng)
    cards = colour * SIDES**2 + shape * SIDES + number
    asked = torch.randint(0, CARDS, (batch, CARDS), generator=rng)
    by_shape = torch.randint(0, 2, (batch, CARDS), generator=rng)
    side = torch.where(by_shape == 1, shape.gather(1, asked), colour.gather(1, asked))
    questions = FIRST_QUESTION + by_shape * SIDES + side
    return torch.cat((cards, questions), 1), number.gather(1, asked)


# region mla
class LatentAttention(nn.Module):
    """MLA: the cache holds `latent` and `k_pos`, not the keys and the values."""

    def __init__(self, spec: ModelSpec, latent_dim: int, rope_dim: int):
        super().__init__()
        self.spec, self.rope_dim = spec, rope_dim
        width = spec.heads * spec.head_dim
        self.down = nn.Linear(spec.d_model, latent_dim, bias=False)
        self.up_k = nn.Linear(latent_dim, width, bias=False)
        self.up_v = nn.Linear(latent_dim, width, bias=False)
        self.wq = nn.Linear(spec.d_model, width, bias=False)
        self.wq_pos = nn.Linear(spec.d_model, spec.heads * rope_dim, bias=False)
        self.wk_pos = nn.Linear(spec.d_model, rope_dim, bias=False)
        self.wo = nn.Linear(width, spec.d_model, bias=False)

    def forward(self, x: Tensor, angles: Tensor, cache: None) -> Tensor:
        batch, time, _ = x.shape

        def split(y: Tensor) -> Tensor:
            return y.view(batch, time, self.spec.heads, -1).transpose(1, 2)

        latent = self.down(x)  # [B, T, latent_dim]: cached
        turn = rope_angles(self.rope_dim, torch.arange(time))
        k_pos = apply_rope(self.wk_pos(x)[:, None], turn)  # [B, 1, T, rope_dim]: cached

        q, k, v = split(self.wq(x)), split(self.up_k(latent)), split(self.up_v(latent))
        q_pos = apply_rope(split(self.wq_pos(x)), turn)
        size = self.spec.head_dim + self.rope_dim
        scores = (q @ k.mT + q_pos @ k_pos.mT) / size**0.5
        past = torch.ones(time, time, dtype=torch.bool).tril()
        weights = scores.masked_fill(~past, float("-inf")).softmax(dim=-1)
        return self.wo((weights @ v).transpose(1, 2).reshape(batch, time, -1))


# endregion


class UnturnedAttention(Attention):
    """The normal attention without positions: MLA does not turn its content either."""

    def forward(self, x: Tensor, angles: Tensor, cache: None) -> Tensor:
        return super().forward(x, 0 * angles, cache)


# region absorb
def score_by_unpacking(q: Tensor, up_k: Tensor, latents: Tensor) -> Tensor:
    """Rebuild every cached key [T, d], then compare: work for each old token."""
    return (latents @ up_k.T) @ q


def score_by_folding(q: Tensor, up_k: Tensor, latents: Tensor) -> Tensor:
    """Bring the query down to the latent space once, then compare there."""
    return latents @ (up_k.T @ q)


# endregion


def build(
    kv_heads: int, latent: tuple[int, int] | None, seed: int, heads=8, head_dim=4
) -> GPT:
    spec = ModelSpec("cards", VOCAB, 1, WIDTH, heads, kv_heads, head_dim, 128, False)
    torch.manual_seed(seed)
    model = GPT(spec)
    if latent:
        attention = LatentAttention(spec, *latent)
        for name, layer in attention.named_children():
            # Two small matrices in a row need a larger start than one.
            std = 0.1 if name.startswith("up") else 0.02
            nn.init.normal_(layer.weight, std=std)
        model.blocks[0].attn = attention
    return model


def answers(model: GPT, tokens: Tensor) -> Tensor:
    return model(tokens)[:, CARDS:, :SIDES]


def train_on_cards(model: GPT, seed: int, steps: int = 400, peak: float = 5e-3) -> GPT:
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, peak, warmup=20)
        tokens, numbers = make_cards(128, rng)
        logits = answers(model, tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), numbers.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def recall(model: GPT, **probe) -> float:
    """Share of correct answers. `probe` replaces one part of the attention."""
    tokens, numbers = make_cards(1_024, torch.Generator().manual_seed(9_999))
    block = model.blocks[0]
    layer = block.attn
    if probe:
        block.attn = Probe(layer, **probe)
    correct = answers(model, tokens).argmax(-1) == numbers
    block.attn = layer
    return correct.float().mean().item()


DESIGNS = [  # name, KV heads, (latent, rope) of MLA, numbers in the cache
    ("MHA", 8, None, 64),
    ("GQA-4", 4, None, 32),
    ("GQA-2", 2, None, 16),
    ("MQA", 1, None, 8),
    ("MLA 28+4", 8, (28, 4), 32),
    ("MLA 12+4", 8, (12, 4), 16),
    ("MLA 6+2", 8, (6, 2), 8),
]


def main() -> None:
    print("card test, 3 seeds: numbers kept for each token, share of correct answers")
    print(f"{'design':<10}{'numbers':>8}{'mean':>8}{'lowest':>8}{'highest':>9}")
    rows, trained = [], {}
    for name, kv_heads, latent, numbers in DESIGNS:
        models = [train_on_cards(build(kv_heads, latent, s), s) for s in range(3)]
        trained[name] = models
        scores = [recall(model) for model in models]
        rows.append([name, numbers, fmean(scores), min(scores), max(scores)])
        print(
            f"{name:<10}{numbers:>8}{fmean(scores):>8.1%}"
            f"{min(scores):>8.1%}{max(scores):>9.1%}",
            flush=True,
        )

    wide = [build(1, None, s, heads=4, head_dim=16) for s in range(3)]
    wide_scores = [recall(train_on_cards(model, s)) for s, model in enumerate(wide)]
    print(f"\nMQA with 4 heads of 16, 32 numbers: {fmean(wide_scores):.1%}")

    for name, kv_heads in (("GQA-2", 2), ("MQA", 1)):
        still = [build(kv_heads, None, s) for s in range(3)]
        for model in still:
            model.blocks[0].attn.__class__ = UnturnedAttention
        scores = [recall(train_on_cards(model, s)) for s, model in enumerate(still)]
        print(
            f"{name} without rotation, {8 * kv_heads} numbers: {fmean(scores):.1%} "
            f"({min(scores):.1%} to {max(scores):.1%})"
        )

    wrong = fmean([recall(m, expand=share_wrong) for m in trained["GQA-4"]])
    print(f"GQA-4 with repeat in place of repeat_interleave: {wrong:.1%}")

    print("\ntokens that each head of MHA reads: the best k by score, or the last k")
    read = []
    for k in (1, 2, 4, 8):
        by_score = [
            recall(m, choose=lambda s, k=k: top_k_mask(s, k)) for m in trained["MHA"]
        ]
        by_place = [
            recall(m, choose=lambda s, k=k: window_mask(s.shape[-1], k))
            for m in trained["MHA"]
        ]
        read.append([k, fmean(by_score), fmean(by_place)])
        print(f"{k:>6} {fmean(by_score):>8.1%} {fmean(by_place):>8.1%}")
    results.save("ch08_recall", {"rows": rows, "wrong_share": wrong, "read": read})


if __name__ == "__main__":
    main()
