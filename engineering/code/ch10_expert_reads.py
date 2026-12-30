"""Chapter 10: time one MoE step on this laptop. It needs an idle machine."""

import platform

import torch
from torch import Tensor

from ch04_roofline import measure_bandwidth
from ch10_mixture_of_experts import coverage
from llmeng import results
from llmeng.clock import best_time, fast_dtype
from llmeng.train import pick_device

LAYERS, EXPERTS, TOP_K, DIM, WIDTH = 4, 64, 8, 2_048, 1_024


def make_bank(device: torch.device) -> list[list[tuple[Tensor, Tensor]]]:
    """Random experts, 2 GiB in FP16: far more than any cache can hold."""
    dtype = fast_dtype(device)

    def matrix(rows: int, columns: int) -> Tensor:
        # Keep the FP16 sums in range across all four layers.
        weights = torch.randn(rows, columns, dtype=dtype, device=device)
        return weights / rows**0.5

    return [
        [(matrix(DIM, WIDTH), matrix(WIDTH, DIM)) for _ in range(EXPERTS)]
        for _ in range(LAYERS)
    ]


# region expert-step
def choose(batch: int, top_k: int, device: torch.device) -> list[list[Tensor]]:
    """For each layer and expert: the rows of the batch that go there."""
    rng = torch.Generator().manual_seed(batch)
    plan = []
    for _ in range(LAYERS):
        chosen = torch.rand(batch, EXPERTS, generator=rng).topk(top_k).indices
        rows = [(chosen == e).any(dim=1).nonzero()[:, 0] for e in range(EXPERTS)]
        plan.append([r.to(device) for r in rows])
    return plan


def expert_step(bank, plan: list[list[Tensor]], x: Tensor) -> Tensor:
    for experts, rows_of in zip(bank, plan, strict=True):
        out = x.clone()
        for (up, down), rows in zip(experts, rows_of, strict=True):
            if len(rows):
                out.index_add_(0, rows, x[rows] @ up @ down)
        x = out * 0.5
    return x


# endregion


def main() -> None:
    torch.manual_seed(0)
    device = pick_device()
    bank, dtype = make_bank(device), fast_dtype(device)
    expert_bytes = 2 * DIM * WIDTH * dtype.itemsize  # an up and a down matrix
    # The numbers of chapter 4 belong to the laptop of the book.
    recorded = results.load("ch04_roofline")["bandwidth"]
    bandwidth = recorded if device.type == "mps" else measure_bandwidth(device)
    used_format = f"FP{8 * dtype.itemsize}"
    print(
        f"device: {device}, {platform.machine()}, PyTorch {torch.__version__}, ", end=""
    )
    print(used_format)
    print(f"{LAYERS} layers, {EXPERTS} experts of {expert_bytes / 2**20:.0f} MiB")
    print(f"{'':>6}{'experts':>9}{'':>8}{'predicted':>11}{'measured':>10}{'':>7}")
    print(f"{'batch':>6}{'touched':>9}{'GB':>8}{'ms':>11}{'ms':>10}{'ratio':>7}")
    rows = []
    for batch, top_k in ((1, 8), (4, 8), (16, 8), (64, 8), (1, 64), (64, 64)):
        plan = choose(batch, top_k, device)
        x = torch.randn(batch, DIM, dtype=dtype, device=device)
        if not torch.isfinite(expert_step(bank, plan, x)).all():
            raise ValueError("The expert output contains infinity or NaN.")
        seconds = best_time(lambda x=x, p=plan: expert_step(bank, p, x), device)
        used = sum(len(r) > 0 for layer in plan for r in layer)
        read = used * expert_bytes
        predicted = read / bandwidth
        share = used / LAYERS / EXPERTS
        name = "" if top_k == TOP_K else "  all experts"
        print(
            f"{batch:>6}{share:>9.0%}{read / 1e9:>8.2f}{1e3 * predicted:>11.1f}"
            f"{1e3 * seconds:>10.1f}{seconds / predicted:>7.1f}{name}"
        )
        rows.append([batch, top_k, share, predicted, seconds])
    print(f"formula for 16 tokens: {coverage(EXPERTS, TOP_K, 16):.0%} touched")
    results.save("ch10_expert_reads", {"rows": rows})


if __name__ == "__main__":
    main()
