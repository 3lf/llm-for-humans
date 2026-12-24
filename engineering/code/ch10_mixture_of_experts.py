"""Chapter 10: total and active weights, one MoE layer, and what a batch reads."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from llmeng.cost import (
    H100,
    RTX_4090,
    Device,
    StepTime,
    max_sequences,
    mean_bits,
    step_time,
    weight_bytes,
)
from llmeng.model import GatedFFN
from llmeng.serving import COMPUTE_EFF, MEMORY_EFF, OUTPUT, PROMPT
from llmeng.specs import GIB, NOKHODI, REF_8B, ModelSpec


# region moe-spec
@dataclass(frozen=True)
class MoESpec:
    """A model whose FFN is `experts` small ones; base.d_ff is the width of one."""

    base: ModelSpec
    experts: int
    top_k: int

    def with_experts(self, count: float) -> ModelSpec:
        """The dense model that multiplies as much as `count` experts."""
        return self.base.with_(d_ff=count * self.base.d_ff)

    @property
    def router_params(self) -> int:
        return self.base.layers * self.base.d_model * self.experts

    @property
    def total(self) -> int:
        return self.with_experts(self.experts).params + self.router_params

    @property
    def active(self) -> int:
        """Weights that one token is multiplied with."""
        one_token = self.with_experts(self.top_k)
        return one_token.multiplied_params + self.router_params


# endregion

# 64 experts, 8 active: the active width is 8 x 1,792 = 14,336, as in the 8B model.
REF_MOE = MoESpec(REF_8B.with_(name="ref-moe", d_ff=1_792), experts=64, top_k=8)


def published(name: str, experts: int, top_k: int, *shape: int) -> MoESpec:
    """shape: vocab, layers, d_model, heads, kv_heads, head_dim, expert width."""
    return MoESpec(ModelSpec(name, *shape, tied=False), experts, top_k)


# Fields of the public config.json files, read on 2026-12-23.
MODELS = [
    published("OLMoE-1B-7B", 64, 8, 50_304, 16, 2_048, 16, 16, 128, 1_024),
    published("Qwen3-30B-A3B", 128, 8, 151_936, 48, 2_048, 32, 4, 128, 768),
    published("Mixtral-8x7B", 8, 2, 32_000, 32, 4_096, 32, 8, 128, 14_336),
    published("gpt-oss-120b", 128, 4, 201_088, 36, 2_880, 64, 8, 64, 2_880),
    REF_MOE,
]


# region moe
class MoE(nn.Module):
    """A router sends each token to `top_k` of the experts."""

    def __init__(self, spec: ModelSpec, experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(spec.d_model, experts, bias=False)
        self.experts = nn.ModuleList(GatedFFN(spec) for _ in range(experts))
        self.register_buffer("bias", torch.zeros(experts))  # used only to choose

    def forward(self, x: Tensor) -> Tensor:
        tokens = x.flatten(0, -2)
        self.probs = self.router(tokens).softmax(dim=-1)
        self.chosen = (self.probs + self.bias).topk(self.top_k).indices
        weights = self.probs.gather(1, self.chosen)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(tokens)
        for index, expert in enumerate(self.experts):
            row, slot = (self.chosen == index).nonzero(as_tuple=True)
            answer = expert(tokens[row])  # only the tokens that chose this expert
            out = out.index_add(0, row, weights[row, slot, None] * answer)
        return out.view_as(x)

    def load(self) -> Tensor:
        """Tokens of each expert in the last batch; 1 is the fair share."""
        counts = self.chosen.flatten().bincount(minlength=len(self.bias))
        return counts / counts.float().mean()


# endregion


# region router-gradient
def router_gradient(probs: Tensor, answers: Tensor, push: Tensor) -> Tensor:
    """Gradient of the loss for the logits of the chosen experts of one token.

    push is the gradient of the loss at the output of the layer.
    """
    scores = answers @ push  # how much each answer raises the loss
    return probs * (scores - probs @ scores)


# endregion


def print_router_gradient() -> float:
    """Autograd against the formula, for one token and 8 experts."""
    torch.manual_seed(0)
    layer = MoE(NOKHODI.with_(d_ff=16), experts=8, top_k=2).double()
    x = torch.randn(1, NOKHODI.d_model, dtype=torch.float64)
    push = torch.randn(NOKHODI.d_model, dtype=torch.float64)
    logits = layer.router(x).detach().requires_grad_()
    layer.router.forward = lambda _: logits  # look at the logits as free numbers
    (layer(x)[0] @ push).backward()

    chosen = layer.chosen[0]
    probs = logits[0, chosen].softmax(dim=-1).detach()
    answers = torch.stack([layer.experts[i](x[0]) for i in chosen]).detach()
    expected = router_gradient(probs, answers, push)
    print("\ngradient at the router logits of one token, 8 experts, top 2")
    print(
        "autograd "
        + "".join(f"{round(g, 3) + 0.0:>8.3f}" for g in logits.grad[0].tolist())
    )
    full = torch.zeros(8, dtype=torch.float64).index_add(0, chosen, expected)
    print("formula  " + "".join(f"{g:>8.3f}" for g in full.tolist()))
    return (logits.grad[0] - full).abs().max().item()


# region coverage
def coverage(experts: int, top_k: int, tokens: int) -> float:
    """Expected share of experts that at least one token of the batch chooses."""
    return 1 - (1 - top_k / experts) ** tokens


def moe_step(
    moe: MoESpec, device: Device, batch: int, new_tokens: int, context: int, bits: float
) -> StepTime:
    """Compute follows the active experts; reading follows the touched experts."""
    touched = coverage(moe.experts, moe.top_k, batch * new_tokens) * moe.experts
    args = (device, batch, new_tokens, context, bits, COMPUTE_EFF, MEMORY_EFF)
    return StepTime(
        compute_s=step_time(moe.with_experts(moe.top_k), *args).compute_s,
        memory_s=step_time(moe.with_experts(touched), *args).memory_s,
    )


# endregion


# region dropped
def dropped_share(
    experts: int, top_k: int, tokens: int, slack: float = 1.25, trials: int = 200
) -> float:
    """Share of assignments above the capacity, with a perfectly fair router."""
    rng = torch.Generator().manual_seed(0)
    capacity = slack * tokens * top_k / experts
    lost = 0.0
    for _ in range(trials):
        noise = torch.rand(tokens, experts, generator=rng)
        counts = noise.topk(top_k).indices.flatten().bincount(minlength=experts)
        lost += (counts - capacity).clamp(min=0).sum().item()
    return lost / (trials * tokens * top_k)


# endregion


def print_models() -> None:
    print("total and active parameters, from config.json (billions)")
    print(
        f"{'model':<15}{'experts':>9}{'top-k':>7}{'total':>8}{'active':>8}{'share':>7}"
    )
    for moe in MODELS:
        total, active = moe.total / 1e9, moe.active / 1e9
        print(
            f"{moe.base.name:<15}{moe.experts:>9}{moe.top_k:>7}"
            f"{total:>8.1f}{active:>8.1f}{active / total:>7.0%}"
        )
    print(f"\nref-moe weights: BF16 {weight_gib(REF_MOE, 16):.1f} GiB", end="")
    print(f", INT8 {weight_gib(REF_MOE, 8):.1f}, INT4 {weight_gib(REF_MOE, 4):.1f}")


def weight_gib(moe: MoESpec, bits: float) -> float:
    routers = moe.router_params * bits / 8
    return (weight_bytes(moe.with_experts(moe.experts), bits) + routers) / GIB


def print_decode() -> None:
    dense_small = MoESpec(REF_8B, experts=1, top_k=1)
    dense_large = MoESpec(REF_MOE.with_experts(64), experts=1, top_k=1)
    models = (dense_small, REF_MOE, dense_large)
    print("\none decode step on H100, INT8 weights, context 1,100 (ms)")
    print(f"{'':>6}{'experts':>9}{'8B dense':>16}{'ref-moe':>16}{'47B dense':>16}")
    print(f"{'batch':>6}{'read':>9}" + f"{'compute':>9}{'read':>7}" * 3)
    for batch in (1, 4, 16, 64, 192):
        touched = coverage(REF_MOE.experts, REF_MOE.top_k, batch)
        row = f"{batch:>6}{touched:>9.0%}"
        for model in models:
            step = moe_step(model, H100, batch, 1, PROMPT + OUTPUT // 2, bits=8)
            row += f"{1e3 * step.compute_s:>9.1f}{1e3 * step.memory_s:>7.1f}"
        print(row)
    row = f"{'prefill':>6}{'100%':>8}"
    for model in models:
        step = moe_step(model, H100, 1, PROMPT, PROMPT // 2, bits=8)
        row += f"{1e3 * step.compute_s:>9.1f}{1e3 * step.memory_s:>7.1f}"
    print(row)


def print_choice() -> None:
    """The support team has one RTX 4090: a small dense model or a larger MoE?"""
    context, qwen = PROMPT + OUTPUT // 2, MODELS[1]
    print("\none RTX 4090, INT4, the standard ticket; steps read ideal INT4")
    print(f"{'':<15}{'ideal INT4':>17}{'group-32 file':>17}{'step ms':>15}")
    print(f"{'':<15}" + f"{'GiB':>8}{'tickets':>9}" * 2 + f"{'1 user':>9}{'48':>6}")
    for moe in (MoESpec(REF_8B, experts=1, top_k=1), qwen):
        whole = moe.with_experts(moe.experts)
        row = f"{moe.base.name:<15}"
        for bits in (4, mean_bits(whole, 4, 32)):
            fits = max_sequences(whole, RTX_4090, PROMPT + OUTPUT, weight_bits=bits)
            row += f"{weight_bytes(whole, bits) / GIB:>8.1f}{fits:>9}"
        for batch, width in ((1, 9), (48, 6)):
            step = moe_step(moe, RTX_4090, batch, 1, context, bits=4)
            row += f"{1e3 * step.seconds:>{width}.1f}"
        print(row)


def print_coverage() -> None:
    print("\nshare of experts that a batch touches, fair router")
    counts = (1, 4, 16, 32, 128, 512)
    print(f"{'design':<12}" + "".join(f"{n:>7}" for n in counts))
    for experts, top_k in ((8, 2), (64, 8), (128, 4), (256, 8)):
        row = "".join(f"{coverage(experts, top_k, n):>7.0%}" for n in counts)
        print(f"{f'{top_k} of {experts}':<12}{row}")
    print("\nassignments above a capacity of 1.25 times the fair share, fair router")
    for tokens in (256, 1_024, 4_096):
        print(f"{tokens:>6} tokens {dropped_share(64, 2, tokens):>7.1%}")
    ways = [math.comb(*pair) for pair in ((8, 1), (16, 2), (64, 8))]
    print("routes for one token: " + ", ".join(f"{n:,}" for n in ways))


def main() -> None:
    print_models()
    print_router_gradient()
    print_coverage()
    print_decode()
    print_choice()


if __name__ == "__main__":
    main()
