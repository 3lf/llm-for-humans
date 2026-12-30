"""Chapter 3: a transfer costs a start time plus bytes over bandwidth."""

import platform
import statistics
import time

import torch

from llmeng import results
from llmeng.clock import sync
from llmeng.cost import M4_PRO_BANDWIDTH
from llmeng.specs import GIB, KIB, MIB
from llmeng.train import pick_device


# region copy-time
def copy_time(size: int, device: torch.device, seconds: float = 0.5) -> float:
    """Median time of one copy, from the request until the bytes are there."""
    source = torch.ones(size, dtype=torch.uint8, device=device)
    target = torch.empty_like(source)
    times, deadline = [], time.perf_counter() + seconds
    while time.perf_counter() < deadline or len(times) < 5:
        start = time.perf_counter()
        target.copy_(source)
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


# endregion


def queue_time(size: int, count: int, device: torch.device, rounds: int = 5) -> float:
    """Median time of many copies that wait only once, after the last one."""
    source = torch.ones(size, dtype=torch.uint8, device=device)
    target, times = torch.empty_like(source), []
    for _ in range(rounds):
        sync(device)
        start = time.perf_counter()
        for _ in range(count):
            target.copy_(source)
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


# region fit-line
def fit_line(sizes: list[int], times: list[float]) -> tuple[float, float]:
    """Start time from the smallest copies, bandwidth from the largest one."""
    start = statistics.median(times[:3])
    bandwidth = 2 * sizes[-1] / (times[-1] - start)  # one read and one write
    return start, bandwidth


def predict(size: int, start: float, bandwidth: float) -> float:
    return start + 2 * size / bandwidth


# endregion


def label(size: int) -> str:
    return f"{size // MIB:>5} MiB" if size >= MIB else f"{size // KIB:>5} KiB"


def main() -> None:
    device = pick_device()
    print(f"{platform.machine()} {device.type}, PyTorch {torch.__version__}")
    sizes = [KIB * 4**i for i in range(11)]  # 1 KiB to 1 GiB
    assert sizes[-1] == GIB
    times = [copy_time(size, device) for size in sizes]
    start, bandwidth = fit_line(sizes, times)
    print(f"start time {start * 1e6:.0f} us, bandwidth {bandwidth / 1e9:.0f} GB/s")
    # Other Apple chips use the same backend but have different bandwidths.
    if (
        device.type == "mps"
        and hasattr(torch.backends.mps, "get_name")
        and torch.backends.mps.get_name() == "Apple M4 Pro"
    ):
        ratio = bandwidth / M4_PRO_BANDWIDTH
        print(f"datasheet {M4_PRO_BANDWIDTH / 1e9:.0f} GB/s, ratio {ratio:.2f}")

    print("\n     size   measured us   formula us    GB/s")
    for size, seconds in zip(sizes, times, strict=True):
        formula = predict(size, start, bandwidth)
        speed = 2 * size / seconds / 1e9
        print(
            f"{label(size)} {seconds * 1e6:>13,.0f} "
            f"{formula * 1e6:>12,.0f} {speed:>7.1f}"
        )
    equal = start * bandwidth / 2 / MIB
    print(f"\nstart time and byte time are equal at {equal:.1f} MiB")

    small = 256 * KIB
    many, one = 1_024 * copy_time(small, device), copy_time(1_024 * small, device)
    print(f"1,024 copies of 256 KiB: {many * 1e3:.0f} ms, one copy: {one * 1e3:.1f} ms")
    queued = queue_time(small, 1_024, device)
    print(f"the same 1,024 copies, one wait at the end: {queued * 1e3:.1f} ms")
    data = {"sizes": sizes, "times": times, "start": start, "bandwidth": bandwidth}
    results.save("ch03_transfer", data)


if __name__ == "__main__":
    main()
