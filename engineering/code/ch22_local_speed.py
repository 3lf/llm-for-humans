"""Chapter 22: how fast is this laptop, without a download?

Speed does not depend on what the weights say, so a random model of the right
shape is enough: one quarter of the layers of the 8B model.
"""

import statistics
import time

import torch

from llmeng import results
from llmeng.clock import sync
from llmeng.cost import M4_PRO_BANDWIDTH, weight_traffic
from llmeng.model import GPT, KVCache
from llmeng.specs import GIB, REF_8B, ModelSpec
from llmeng.train import pick_device

PROMPT = 512

# The output table is small here, so that almost all bytes are in the blocks.
QUARTER = REF_8B.with_(name="8B/4", layers=8, vocab=8_192, tied=True)
SMALL = QUARTER.with_(name="small", d_model=2_048, heads=16, kv_heads=4, d_ff=7_168)


# region pass-times
@torch.no_grad()
def pass_times(
    spec: ModelSpec, device: torch.device, dtype: torch.dtype, repeats: int = 12
) -> tuple[float, float]:
    """Seconds for the prompt, and for one decode step, with random weights."""
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)  # Avoid a second, larger FP32 copy.
        with torch.device(device):
            model = GPT(spec).eval()
            prompt = torch.randint(0, spec.vocab, (1, PROMPT))
    finally:
        torch.set_default_dtype(previous)
    prefill, decode = [], []
    for _ in range(3):
        cache = KVCache(spec, 1, PROMPT + repeats, device=device, dtype=dtype)
        for tokens, log in [(prompt, prefill)] + [(prompt[:, :1], decode)] * repeats:
            sync(device)
            start = time.perf_counter()
            model(tokens, cache)
            sync(device)
            log.append(time.perf_counter() - start)
    return min(prefill), statistics.median(decode)


# endregion


def widths() -> list[ModelSpec]:
    """The same eight layers with other widths: same kernels, other bytes."""
    shapes = ((1_024, 8), (2_048, 16), (3_072, 24), (4_096, 32))
    return [
        QUARTER.with_(d_model=d, heads=h, kv_heads=h // 4, d_ff=d * 7 // 2)
        for d, h in shapes
    ]


# region fit
def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least squares: seconds = start + bytes / bandwidth."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope /= sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, 1 / slope


# endregion


def print_layers(device: torch.device) -> dict:
    """Decode steps of growing width, and the line through them."""
    print("\neight layers, FP16")
    print("width   read GB   decode ms   prompt ms   read GB/s")
    sizes, steps = [], []
    for spec in widths():
        prefill, step = pass_times(spec, device, torch.float16)
        size = weight_traffic(spec)
        sizes.append(size)
        steps.append(step)
        print(
            f"{spec.d_model:>5} {size / 1e9:>9.2f} {step * 1e3:>11.1f} "
            f"{prefill * 1e3:>11.0f} {size / step / 1e9:>11.0f}"
        )
    start, bandwidth = fit_line(sizes, steps)
    print(f"line: {start * 1e3:.1f} ms + bytes / {bandwidth / 1e9:.0f} GB/s")
    print_whole_model(start, bandwidth, prefill, device)
    return {"sizes": sizes, "steps": steps, "start": start, "bandwidth": bandwidth}


def print_whole_model(
    start: float, bandwidth: float, prefill: float, device: torch.device
) -> None:
    """prefill: seconds of 512 tokens in 8 of the 32 layers, at the full width."""
    full = weight_traffic(REF_8B)
    measured = 1 / (4 * start + full / bandwidth)
    print("\nthe whole 8B model on this machine, BF16, tokens per second")
    estimate = f"from our line {measured:.1f}"
    if (
        device.type == "mps"
        and hasattr(torch.backends.mps, "get_name")
        and torch.backends.mps.get_name() == "Apple M4 Pro"
    ):
        ceiling = M4_PRO_BANDWIDTH / full
        ratio = measured / ceiling
        print(f"datasheet ceiling {ceiling:.1f}   {estimate}   ratio {ratio:.2f}")
    else:
        print(estimate)
    ticket = 4 * prefill * 1_000 / PROMPT
    print(f"prompt of 1,000 tokens on all 32 layers: {ticket:.1f} s")


def print_places(device: torch.device) -> list[tuple]:
    print("\none memory, three ways to compute (small model)")
    print("device  format   read GB   decode ms   prompt ms   prompt tok/s")
    cpu = torch.device("cpu")
    rows = []
    for place, dtype, name in (
        (device, torch.float16, "FP16"),
        (cpu, torch.float32, "FP32"),
        (cpu, torch.bfloat16, "BF16"),
    ):
        prefill, step = pass_times(SMALL, place, dtype, repeats=6)
        size = weight_traffic(SMALL, bits=8 * torch.zeros(1, dtype=dtype).nbytes)
        rows.append((place.type, name, size, step, prefill))
        print(
            f"{place.type:<7} {name:<7} {size / 1e9:>8.2f} {step * 1e3:>11.1f} "
            f"{prefill * 1e3:>11.0f} {PROMPT / prefill:>14,.0f}"
        )
    return rows


def main() -> None:
    device = pick_device()
    print(f"{device.type}, PyTorch {torch.__version__}, random weights, one user")
    if device.type == "mps":
        limit = torch.mps.recommended_max_memory() / GIB
        print(f"memory that the system recommends for the GPU: {limit:.1f} GiB")
    data = print_layers(device)
    results.save("ch22_local_speed", data | {"rows": print_places(device)})


if __name__ == "__main__":
    main()
