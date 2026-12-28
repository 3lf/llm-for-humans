"""Chapter 21, second experiment: what does it cost to verify k + 1 tokens?"""

import platform
import subprocess
import time
from collections.abc import Callable

import torch

from ch04_roofline import measure_bandwidth, measure_matmul
from ch21_speculative_decoding import (
    CachedModel,
    ModelDraft,
    count_runs,
    load_draft,
    nokhodi_prompts,
)
from ch21_tickets import greedy_replies, measure, questions, tuned
from llmeng import results
from llmeng.clock import best_time, fast_dtype
from llmeng.cost import Device, step_time
from llmeng.model import GPT, KVCache
from llmeng.specs import REF_8B
from llmeng.train import load_base, pick_device

# Four real layers of the 8B shape: 1.7 GB of weights, far too large for a chip cache.
SLAB = REF_8B.with_(name="slab", layers=4, vocab=2_048, tied=True)
CONTEXT, NEW_TOKENS = 512, (1, 2, 3, 5, 9, 17)


# region measure
def measure_pass(model: GPT, batch: int, new_tokens: int) -> float:
    """Seconds of one pass that adds new_tokens to every cached sequence."""
    device, dtype = model.embed.weight.device, model.embed.weight.dtype
    room = CONTEXT + new_tokens
    cache = KVCache(model.spec, batch, room, device=device, dtype=dtype)
    tokens = torch.zeros(batch, new_tokens, dtype=torch.long, device=device)

    def run():
        cache.length = CONTEXT
        model(tokens, cache)

    return best_time(run, device, seconds=0.6)


# endregion


def chip_name() -> str:
    """The name of the processor, for the first line of the output."""
    command = ["sysctl", "-n", "machdep.cpu.brand_string"]
    if platform.system() != "Darwin":
        return platform.processor() or platform.machine()
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def laptop(device: torch.device) -> Device:
    """The two ceilings of this machine, measured with the code of chapter 4."""
    bandwidth = measure_bandwidth(device)
    ones = torch.ones(4_096, 4_096, dtype=fast_dtype(device), device=device)
    weights = [ones.clone() for _ in range(16)]
    _, flops = measure_matmul(256, weights)
    return Device("laptop", 48, bandwidth, flops)


def print_passes(device: torch.device, card: Device) -> dict:
    """Prediction of the cost model against the clock, for k + 1 new tokens."""
    print("\ntime of a pass, relative to a pass with one new token")
    print("batch   new tokens   predicted   measured    ratio       ms")
    table = {}
    dtype = fast_dtype(device)
    width = {"weight_bits": 8 * dtype.itemsize, "kv_bytes_per_value": dtype.itemsize}
    torch.set_default_dtype(dtype)
    with torch.device(device), torch.no_grad():
        model = GPT(SLAB).eval()
        for batch in (1, 8, 32):
            one = measure_pass(model, batch, 1)
            plan_one = step_time(SLAB, card, batch, 1, CONTEXT, **width).seconds
            rows = []
            for new in NEW_TOKENS:
                spent = measure_pass(model, batch, new) if new > 1 else one
                plan = step_time(SLAB, card, batch, new, CONTEXT, **width).seconds
                plan /= plan_one
                rows.append((new, plan, spent / one))
                print(
                    f"{batch:>5} {new:>12} {plan:>11.2f} {spent / one:>10.2f} "
                    f"{spent / one / plan:>8.2f} {spent * 1e3:>8.1f}"
                )
            table[batch] = rows
    torch.set_default_dtype(torch.float32)
    return table


def seconds_per_token(make_pair, k: int, new: int = 96, repeats: int = 3):
    """Best wall-clock time of one token, and tokens for each main pass."""
    best, per_pass = float("inf"), 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        counts = count_runs(make_pair, nokhodi_prompts(), new, k)
        made = sum(map(len, counts.texts))
        best = min(best, (time.perf_counter() - start) / made)
        per_pass = counts.per_pass
    return best, per_pass


def print_clock(name: str, seconds: Callable[[int], tuple[float, float]]) -> dict:
    """seconds(k) gives (best time of one token, tokens for each main pass)."""
    print(f"\nnokhodi on the CPU, small draft, {name}")
    print("  k   tokens/pass   ms/token   speedup")
    table, plain = {}, None
    for k in (0, 1, 2, 4, 8):
        spent, per_pass = seconds(k)
        plain = plain or spent
        table[k] = (per_pass, spent, plain / spent)
        print(f"{k:>3} {per_pass:>13.2f} {spent * 1e3:>10.2f} {plain / spent:>8.2f}x")
    return table


def book_clock() -> Callable[[int], tuple[float, float]]:
    """The book text at temperature 1."""
    main_model, small, room = load_base().cpu(), load_draft(0), 48 + 96 + 20

    def with_model(rng):
        draft = ModelDraft(CachedModel(small, 1.0, room), rng)
        return CachedModel(main_model, 1.0, room), draft

    return lambda k: seconds_per_token(with_model, k)


def ticket_clock(repeats: int = 3) -> Callable[[int], tuple[float, float]]:
    """Both models after fine-tuning, greedy; the prompt is a part of the time."""
    main_model = tuned(load_base(), "main", 0)
    small = tuned(load_draft(0), "small", 0)
    prompts, plain = greedy_replies(main_model, questions(40))
    room = max(map(len, prompts)) + 60

    def seconds(k: int) -> tuple[float, float]:
        best, per_pass = float("inf"), 0.0
        for _ in range(repeats):
            start = time.perf_counter()
            _, per_pass = measure(
                main_model,
                lambda rng: ModelDraft(CachedModel(small, 0, room), rng),
                prompts,
                plain,
                k,
            )
            spent = time.perf_counter() - start
            best = min(best, spent / sum(map(len, plain)))
        return best, per_pass

    return seconds


def main() -> None:
    device = pick_device()
    print(f"{chip_name()}, {device.type}, PyTorch {torch.__version__}")
    card = laptop(device)
    print(f"{card.bandwidth / 1e9:.0f} GB/s, {card.flops / 1e12:.1f} TFLOP/s")
    passes = print_passes(device, card)
    book = print_clock("book text, temperature 1", book_clock())
    tickets = print_clock("ticket replies, greedy", ticket_clock())
    results.save(
        "ch21_verify_cost", {"passes": passes, "book": book, "tickets": tickets}
    )


if __name__ == "__main__":
    main()
