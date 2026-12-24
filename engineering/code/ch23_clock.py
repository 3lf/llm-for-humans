"""Chapter 23: three ways to read the clock of an asynchronous device.

This script measures wall-clock time: run it on an idle machine.
"""

import platform
import time
from collections.abc import Callable
from statistics import median

import torch

from llmeng import results
from llmeng.clock import sync
from llmeng.cost import Device, step_time
from llmeng.model import GPT, KVCache
from llmeng.specs import MIB, NOKHODI
from llmeng.train import pick_device

# The shape of a small open-weight model. The weights are random: speed does not
# depend on their values.
SPEC = NOKHODI.with_(
    name="clock",
    vocab=32_000,
    layers=24,
    d_model=1_024,
    heads=16,
    kv_heads=8,
    d_ff=3_072,
)
PROMPT = 512


# region timers
def launch_time(work: Callable, device: torch.device) -> float:
    """Wrong: the call returns when the work is in the queue, not when it is done."""
    sync(device)
    start = time.perf_counter()
    work()
    return time.perf_counter() - start


def finish_time(work: Callable, device: torch.device) -> float:
    """Right: empty the queue before the first reading and before the second."""
    sync(device)
    start = time.perf_counter()
    work()
    sync(device)
    return time.perf_counter() - start


# endregion


def laptop() -> Device:
    """The two ceilings that chapter 4 measured on this machine."""
    measured = results.load("ch04_roofline")
    peak = max(speed for _, speed in measured["points"])
    return Device("laptop", 48, measured["bandwidth"], peak)


@torch.no_grad()
def main() -> None:
    device = pick_device()
    print(f"{platform.machine()} {device.type}, PyTorch {torch.__version__}, float16")
    torch.manual_seed(0)
    model = GPT(SPEC).to(device, torch.float16).eval()
    size = sum(p.nbytes for p in model.parameters()) / MIB
    print(f"{SPEC.params / 1e6:.0f}M parameters, {size:,.0f} MiB")

    prompt = torch.randint(0, SPEC.vocab, (1, PROMPT), device=device)
    options = {"device": device, "dtype": torch.float16}
    cache = KVCache(SPEC, 1, PROMPT + 1, **options)

    def prefill() -> None:
        cache.length = 0
        model(prompt, cache)

    def decode() -> None:
        cache.length = PROMPT
        model(prompt[:, :1], cache)

    first = finish_time(prefill, device)
    after = [finish_time(prefill, device) for _ in range(20)]
    launch = median(launch_time(prefill, device) for _ in range(10))
    print(f"\nprefill of {PROMPT} tokens, ms")
    print(f" first call          {1e3 * first:>7.1f}")
    print(f" median of 20 later  {1e3 * median(after):>7.1f}")
    print(f" without waiting     {1e3 * launch:>7.1f}")

    step = median(finish_time(decode, device) for _ in range(50))
    machine = laptop()
    print("\n             predicted   measured   ratio")
    for name, tokens, context, seconds in (
        ("prefill", PROMPT, PROMPT // 2, median(after)),
        ("decode", 1, PROMPT, step),
    ):
        floor = step_time(SPEC, machine, 1, tokens, context).seconds
        print(
            f" {name:<10}{1e3 * floor:>8.1f} ms{1e3 * seconds:>8.1f} ms"
            f"{seconds / floor:>8.1f}"
        )


if __name__ == "__main__":
    main()
