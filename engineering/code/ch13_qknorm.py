"""Chapter 13: a learning rate that is too high blinds attention; QK-norm helps.

Each run records the maximum absolute attention score across all layers.
The log also gives the attention entropy of the first layer.
"""

from dataclasses import replace

import torch
from torch import Tensor

from ch13_pretraining_recipe import STEADY, train_run
from llmeng import results
from llmeng.model import GPT, Attention, RMSNorm, apply_rope
from llmeng.specs import NOKHODI, ModelSpec

SEEDS, HIGH = (0, 1, 2), 1e-2


# region qk-norm
class WatchedAttention(Attention):
    """The library attention, with an optional RMSNorm on each Query and Key."""

    def __init__(self, spec: ModelSpec, layer: int, qk_norm: bool):
        super().__init__(spec, layer)
        self.qk_norm = qk_norm
        self.norm_q, self.norm_k = RMSNorm(spec.head_dim), RMSNorm(spec.head_dim)
        self.largest, self.entropy = 0.0, 0.0

    def forward(self, x: Tensor, angles: Tensor, cache=None) -> Tensor:
        batch, time, _ = x.shape

        def split(y: Tensor, heads: int) -> Tensor:
            return y.view(batch, time, heads, self.spec.head_dim).transpose(1, 2)

        q = split(self.wq(x), self.spec.heads)
        k = split(self.wk(x), self.spec.kv_heads)
        if self.qk_norm:  # every Query and Key gets the length sqrt(head_dim)
            q, k = self.norm_q(q), self.norm_k(k)
        q, k = apply_rope(q, angles), apply_rope(k, angles)
        groups = self.spec.heads // self.spec.kv_heads
        k = k.repeat_interleave(groups, 1)
        v = split(self.wv(x), self.spec.kv_heads).repeat_interleave(groups, 1)
        scores = q @ k.transpose(-2, -1) / self.spec.head_dim**0.5
        future = torch.ones(time, time, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        self.watch(scores.detach().masked_fill(future, 0), weights.detach())
        return self.wo((weights @ v).transpose(1, 2).reshape(batch, time, -1))

    # endregion

    def watch(self, scores: Tensor, weights: Tensor) -> None:
        self.largest = scores.abs().amax().item()
        logs = weights.clamp_min(1e-12).log()
        self.entropy = -(weights * logs).sum(-1).mean().item()


def watched_model(qk_norm: bool, seed: int) -> GPT:
    """NOKHODI with the same first weights; the norm scales start at one."""
    torch.manual_seed(seed)
    model = GPT(NOKHODI)
    for layer, block in enumerate(model.blocks):
        watched = WatchedAttention(NOKHODI, layer, qk_norm)
        watched.load_state_dict(block.attn.state_dict(), strict=False)
        block.attn = watched
    return model


def run(seed: int, peak: float, qk_norm: bool):
    """Return held-out loss, maximum absolute score and entropy."""
    model, trace = watched_model(qk_norm, seed), []
    attention = [block.attn for block in model.blocks]

    def probe(step: int, inputs: Tensor, targets: Tensor):
        if step % 5 == 0 and step:
            trace.append(
                (step, max(a.largest for a in attention), attention[0].entropy)
            )
        return inputs, targets

    loss, _ = train_run(seed, replace(STEADY, peak=peak), model=model, on_batch=probe)
    return loss, trace


def show(name: str, trace) -> None:
    points = "  ".join(f"{s:>3}: {big:>5.0f} {ent:.2f}" for s, big, ent in trace[5::6])
    print(f"{name:<14}{points}")


def print_results(traces: dict, finals: dict) -> None:
    print("seed 0, every 30 steps: max |attention score|, layer 1 entropy")
    show("rate 1e-3", traces["1e-3"])
    show("rate 1e-2", traces["1e-2"])
    show("1e-2 QK-norm", traces["1e-2 QK-norm"])
    print(f"\nrate {HIGH}, held-out loss (token frequencies alone: 6.72)")
    for name, losses in finals.items():
        print(f"{name:<9}" + "".join(f"{loss:>7.2f}" for loss in losses))


def main() -> None:
    _, healthy = run(0, 1e-3, qk_norm=False)
    plain = [run(seed, HIGH, qk_norm=False) for seed in SEEDS]
    normed = [run(seed, HIGH, qk_norm=True) for seed in SEEDS]
    finals = {"plain": [r[0] for r in plain], "QK-norm": [r[0] for r in normed]}
    traces = {"1e-3": healthy, "1e-2": plain[0][1], "1e-2 QK-norm": normed[0][1]}
    print_results(traces, finals)
    results.save("ch13_qknorm", {"traces": traces, "finals": finals})


if __name__ == "__main__":
    main()
