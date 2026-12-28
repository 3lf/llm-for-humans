"""Chapter 14: time a real all-reduce between two processes. Needs an idle machine."""

import platform
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from llmeng import results
from llmeng.specs import KIB, MIB, NOKHODI

SMALL, LARGE = 4 * KIB, 64 * MIB
GRADIENT = 4 * NOKHODI.params  # the FP32 gradient of the small model


# region time-all-reduce
def best_seconds(size_bytes: int, repeats: int = 30) -> float:
    """Shortest time of one all-reduce. Both processes start together."""
    values, best = torch.ones(size_bytes // 4), float("inf")
    for _ in range(repeats):
        dist.barrier()
        start = time.perf_counter()
        dist.all_reduce(values)
        best = min(best, time.perf_counter() - start)
        values.fill_(1)
    return best


def fit_link(small_s: float, large_s: float) -> tuple[float, float]:
    """(start time, bytes per second) from one small and one large message."""
    speed = (LARGE - SMALL) / (large_s - small_s)
    return small_s - SMALL / speed, speed


# endregion


def worker(rank: int, folder: str) -> None:
    dist.init_process_group("gloo", f"file://{folder}/sync", world_size=2, rank=rank)
    seconds = [best_seconds(size) for size in (SMALL, LARGE, GRADIENT)]
    if rank == 0:
        torch.save(seconds, f"{folder}/seconds.pt")
    dist.destroy_process_group()


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(worker, (folder,), nprocs=2, start_method="spawn")
        small, large, measured = torch.load(f"{folder}/seconds.pt", weights_only=True)
    start, speed = fit_link(small, large)
    predicted = start + GRADIENT / speed
    print(f"two processes, gloo, {platform.machine()}, PyTorch {torch.__version__}")
    print(f"  4 KiB {1e3 * small:>8.3f} ms")
    print(f" 64 MiB {1e3 * large:>8.3f} ms")
    print(f"fitted: start {1e6 * start:.0f} us, {speed / 1e9:.1f} GB/s")
    print(f"gradient of nokhodi, {GRADIENT / 1e6:.1f} MB")
    print(
        f"  predicted {1e3 * predicted:.1f} ms, measured {1e3 * measured:.1f} ms",
        end="",
    )
    print(f", ratio {measured / predicted:.2f}")
    saved = {"start": start, "speed": speed, "ratio": measured / predicted}
    results.save("ch14_real_all_reduce", saved)


if __name__ == "__main__":
    main()
