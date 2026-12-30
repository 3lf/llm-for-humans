"""Read the clock of a device that works through a queue."""

import time
from collections.abc import Callable

import torch


def fast_dtype(device: torch.device) -> torch.dtype:
    """FP16 on a GPU. Most CPUs have a fast matrix kernel for FP32 only."""
    return torch.float32 if device.type == "cpu" else torch.float16


def sync(device: torch.device) -> None:
    """GPUs run asynchronously: wait until the queue is empty."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def best_time(run: Callable, device: torch.device, seconds: float = 0.4) -> float:
    """Shortest time of one call. The minimum has the least noise."""
    run()  # warm-up: compile kernels and allocate memory
    sync(device)
    best, deadline = float("inf"), time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        start = time.perf_counter()
        run()
        sync(device)
        best = min(best, time.perf_counter() - start)
    return best
