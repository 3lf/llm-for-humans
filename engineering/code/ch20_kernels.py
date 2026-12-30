"""Chapter 20: attention without its score matrix, and the price of small kernels."""

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from llmeng.cost import H100, step_time
from llmeng.model import GPT, KVCache
from llmeng.serving import MEMORY_EFF
from llmeng.specs import NOKHODI, REF_8B

EAGER_CALLS_PER_S = 280_000  # PyTorch on tiny tensors, horace.io/brrr_intro.html


def full_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """The textbook way: the T x T score matrix exists in memory."""
    scores = q @ k.T / q.shape[1] ** 0.5
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(-1) @ v


# region flash
def tiled_attention(q: Tensor, k: Tensor, v: Tensor, tile: int) -> Tensor:
    """Causal attention that never holds more than tile x tile scores."""
    time, dim = q.shape
    out = torch.empty(time, v.shape[1], dtype=q.dtype)
    for top in range(0, time, tile):
        rows = q[top : top + tile]
        best = torch.full((len(rows), 1), float("-inf"), dtype=q.dtype)
        total = torch.zeros_like(best)  # sum of exp(score - best) so far
        mixed = torch.zeros(len(rows), v.shape[1], dtype=q.dtype)
        for left in range(0, top + len(rows), tile):  # tiles of the future: skipped
            scores = rows @ k[left : left + tile].T / dim**0.5
            scores = scores.masked_fill(
                torch.ones_like(scores, dtype=torch.bool).triu(top - left + 1),
                float("-inf"),
            )
            new_best = torch.maximum(best, scores.amax(-1, keepdim=True))
            shrink = (best - new_best).exp()  # correct what the old maximum scaled
            weights = (scores - new_best).exp()
            total = total * shrink + weights.sum(-1, keepdim=True)
            mixed = mixed * shrink + weights @ v[left : left + tile]
            best = new_best
        out[top : top + tile] = mixed / total
    return out


# endregion


def compare_attention(time: int = 2_048, dim: int = 64, tile: int = 128) -> float:
    rng = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(time, dim, generator=rng) for _ in range(3))
    return (tiled_attention(q, k, v, tile) - full_attention(q, k, v)).abs().max().item()


class CountCalls(TorchDispatchMode):
    """Count the tensor operations that Python sends to the device."""

    VIEWS = ("view", "transpose", "slice", "select", "expand", "unsqueeze", "detach")
    calls = 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        self.calls += not any(name in str(function) for name in self.VIEWS)
        return function(*args, **(kwargs or {}))


def calls_per_step(layers: int) -> int:
    """Operations of one decode step of our plain model, without the views."""
    spec = NOKHODI.with_(layers=layers)
    model, cache = GPT(spec).eval(), KVCache(spec, 1, 16)
    with torch.no_grad(), CountCalls() as counter:
        model(torch.tensor([[1]]), cache)
    return counter.calls


def main() -> None:
    print(f"attention, 2,048 tokens: difference {compare_attention():.1e}")
    print("8B, one layer, 32 heads: all scores against one 128 x 128 tile per head")
    for time in (1_000, 8_192, 32_768):
        matrix = REF_8B.heads * time**2 * 2
        tiles = REF_8B.heads * 128**2 * 2
        print(
            f"  {time:>6,} tokens: {matrix / 2**20:>8,.0f} MiB "
            f"against {tiles / 2**20:.0f} MiB"
        )

    small, large = calls_per_step(NOKHODI.layers), calls_per_step(REF_8B.layers)
    step = step_time(REF_8B, H100, 1, 1, 1_100, memory_eff=MEMORY_EFF).seconds
    print(f"\ndevice calls in one decode step of nokhodi: {small:,}")
    print(f"the same code with 32 layers: {large:,}")
    launch = large / EAGER_CALLS_PER_S
    print(f"  launching them, {EAGER_CALLS_PER_S:,}/s: {1e3 * launch:.1f} ms")
    print(f"  the work of the step on H100:   {1e3 * step:.1f} ms")


if __name__ == "__main__":
    main()
