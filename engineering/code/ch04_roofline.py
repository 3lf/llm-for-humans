"""Chapter 4: measure the roofline of this machine, then place decode on it."""

import torch
from torch import Tensor

from llmeng import results
from llmeng.clock import best_time, fast_dtype
from llmeng.cost import (
    H100,
    RTX_4090,
    Device,
    forward_flops,
    kv_bytes_per_token,
    weight_traffic,
)
from llmeng.specs import REF_8B, ModelSpec
from llmeng.train import pick_device


# region measure
def measure_bandwidth(device: torch.device, size_mib: int = 512) -> float:
    """Bytes per second of a copy: each byte is read once and written once."""
    source = torch.ones(size_mib * 2**20 // 2, dtype=torch.float16, device=device)
    target = torch.empty_like(source)
    return 2 * source.nbytes / best_time(lambda: target.copy_(source), device)


def measure_matmul(rows: int, weights: list[Tensor]) -> tuple[float, float]:
    """(FLOP per byte, FLOP per second) of rows @ W, over many different W."""
    device, dim = weights[0].device, weights[0].shape[0]
    x = torch.ones(rows, dim, dtype=weights[0].dtype, device=device)

    def run():
        for w in weights:
            x @ w

    flops = 2 * rows * dim * dim * len(weights)
    traffic = sum(w.nbytes + 2 * x.nbytes for w in weights)
    return flops / traffic, flops / best_time(run, device)


# endregion


# region intensity
def decode_intensity(spec: ModelSpec, batch: int, context: int) -> float:
    """FLOP per byte of one decode step: shared weights plus a KV read each."""
    flops = batch * forward_flops(spec, new_tokens=1, context=context)
    traffic = weight_traffic(spec) + batch * context * kv_bytes_per_token(spec)
    return flops / traffic


def intensity_limit(spec: ModelSpec, context: int) -> float:
    """The same ratio when the batch is so large that the weights are free."""
    per_sequence = forward_flops(spec, new_tokens=1, context=context)
    return per_sequence / (context * kv_bytes_per_token(spec))


# endregion


def longest_compute_bound_context(spec: ModelSpec, device: Device) -> int:
    """Above this context no batch size can make decode compute-bound."""
    context = 1
    while intensity_limit(spec, context) > device.ridge:
        context += 1
    return context - 1


def main() -> None:
    device = pick_device()
    dtype = fast_dtype(device)  # with FP16 a CPU would need hours
    print(f"device: {device.type}, {str(dtype).removeprefix('torch.')}")
    bandwidth = measure_bandwidth(device)
    print(f"copy bandwidth: {bandwidth / 1e9:.0f} GB/s")

    print("\n  rows   FLOP/byte     TFLOP/s")
    shape = (4_096, 4_096)  # 32 MiB each in FP16, 1 GiB in total: no cache can help
    weights = [torch.ones(shape, dtype=dtype, device=device) for _ in range(32)]
    points = []
    for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1_024):
        intensity, speed = measure_matmul(rows, weights)
        points.append((intensity, speed))
        print(f"{rows:>6} {intensity:>10.1f} {speed / 1e12:>11.3f}")
    results.save("ch04_roofline", {"bandwidth": bandwidth, "points": points})

    contexts = (512, 2_048, 8_192, 32_768)
    print("\ndecode intensity of the 8B model (FLOP per byte)")
    print(f"{'context':>8} {'B=1':>7} {'B=32':>7} {'B=256':>7} {'limit':>7}")
    for context in contexts:
        row = [decode_intensity(REF_8B, b, context) for b in (1, 32, 256)]
        row.append(intensity_limit(REF_8B, context))
        print(f"{context:>8,} " + " ".join(f"{value:>7.1f}" for value in row))

    print("\nlongest context that a large batch can make compute-bound")
    for card in (RTX_4090, H100):
        longest = longest_compute_bound_context(REF_8B, card)
        print(f"{card.name:<9} ridge {card.ridge:>5.0f}   {longest:>6,} tokens")


if __name__ == "__main__":
    main()
