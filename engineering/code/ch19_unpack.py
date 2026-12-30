"""Chapter 19: one INT4 file, two ways to run it, two very different speeds."""

import platform

import torch
from torch import Tensor

from ch04_roofline import measure_bandwidth
from llmeng import results
from llmeng.clock import best_time
from llmeng.train import pick_device

SIZE, LAYERS, GROUP = 4_096, 32, 32


# region unpack
def unpack(packed: Tensor, scale: Tensor) -> Tensor:
    """Two codes in each byte -> a full FP16 matrix in main memory."""
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).flatten(1)
    blocks = codes.view(len(codes), -1, GROUP).to(torch.float16) - 8
    return (blocks * scale[..., None]).flatten(1)


def run_unpacked(x: Tensor, packed: Tensor, scale: Tensor) -> Tensor:
    """Restore the matrix, then use the ordinary FP16 multiplication."""
    return x @ unpack(packed, scale).T


def run_int4(x: Tensor, tiled: Tensor, table: Tensor) -> Tensor:
    """One kernel reads 4-bit codes and restores them inside the chip."""
    return torch._weight_int4pack_mm(x, tiled, GROUP, table)


# endregion


def kernel_dtype(device: torch.device) -> torch.dtype:
    """The INT4 kernel of PyTorch takes FP16 on Apple chips, but only BF16 on CUDA."""
    return torch.bfloat16 if device.type == "cuda" else torch.float16


def make_layer(seed: int, device: torch.device) -> tuple[Tensor, ...]:
    """The same random INT4 matrix in two layouts: (packed, scale, tiled, table)."""
    rng = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (SIZE, SIZE), dtype=torch.uint8, generator=rng)
    scale = 0.01 + 0.01 * torch.rand(SIZE, SIZE // GROUP, generator=rng)
    packed = (codes[:, 0::2] << 4) | codes[:, 1::2]
    packed = packed.to(device)
    tiled = torch._convert_weight_to_int4pack(packed, 2 if device.type == "mps" else 8)
    scale = scale.to(device, torch.float16)
    pairs = torch.stack((scale, torch.zeros_like(scale)), dim=-1)  # scale, zero point
    table = pairs.transpose(0, 1).contiguous().to(kernel_dtype(device))
    return packed, scale, tiled, table


def main() -> None:
    device = pick_device()
    if device.type == "cpu":
        raise SystemExit("this experiment needs a GPU or an Apple chip")
    print(f"{platform.machine()}, {device.type}, PyTorch {torch.__version__}")
    bandwidth = measure_bandwidth(device)
    print(f"copy bandwidth: {bandwidth / 1e9:.0f} GB/s")

    layers = [make_layer(seed, device) for seed in range(LAYERS)]
    full = [unpack(packed, scale) for packed, scale, _, _ in layers]
    x = torch.randn(1, SIZE, device=device, dtype=torch.float16)
    _, _, tiled, table = layers[0]
    kernel_x = x.to(kernel_dtype(device))
    exact = (x @ full[0].T).float()
    gap = ((run_int4(kernel_x, tiled, table) - exact).norm() / exact.norm()).item()
    print(f"relative difference between the INT4 kernel and FP16: {gap:.4f}")
    assert gap < 0.01, "the kernel reads another layout"

    fp16 = sum(w.nbytes for w in full)
    int4 = sum(packed.nbytes + scale.nbytes for packed, scale, _, _ in layers)
    paths = {
        "FP16 weights": (fp16, lambda: [x @ w.T for w in full]),
        "INT4, unpack to memory first": (
            int4 + 2 * fp16,
            lambda: [run_unpacked(x, packed, scale) for packed, scale, _, _ in layers],
        ),
        "INT4 kernel": (
            int4,
            lambda: [run_int4(kernel_x, tiled, table) for _, _, tiled, table in layers],
        ),
    }
    print(f"\none token through {LAYERS} matrices of {SIZE} x {SIZE}")
    print(f"{'':<30} stored   traffic   predicted   measured   ratio")
    rows = {}
    for name, (traffic, run) in paths.items():
        stored = fp16 if name.startswith("FP16") else int4
        predicted = 1e3 * traffic / bandwidth
        measured = 1e3 * best_time(run, device, seconds=2)
        rows[name] = [stored / 2**30, traffic / 2**30, predicted, measured]
        print(
            f"{name:<30} {stored / 2**30:>6.2f} {traffic / 2**30:>9.2f}"
            f" {predicted:>8.1f} ms {measured:>7.1f} ms {measured / predicted:>7.1f}"
        )
    results.save("ch19_unpack", {"bandwidth": bandwidth, "rows": rows})


if __name__ == "__main__":
    main()
