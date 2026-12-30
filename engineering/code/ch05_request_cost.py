"""Chapter 5: what one request costs, and what a queue does to its latency."""

from dataclasses import dataclass

import torch
from torch import Tensor

from llmeng import results
from llmeng.cost import (
    DOLLARS_PER_HOUR,
    H100,
    RTX_4090,
    Device,
    forward_flops,
    max_sequences,
    step_time,
)
from llmeng.data import load_corpus, load_tokenizer
from llmeng.model import GPT
from llmeng.serving import (
    MEMORY_EFF,
    OUTPUT,
    PROMPT,
    decode_seconds,
    make_requests,
    percentiles,
    prefill_seconds,
    simulate,
)
from llmeng.specs import REF_8B, ModelSpec
from llmeng.train import load_base

QUEUE_REQUESTS = 20_000  # about 17 minutes at 20 requests per second

# Llama 3.1 8B in BF16 on one H100 80GB HBM3, 1,000 tokens in and 1,000 out:
# (concurrent requests, output tokens per second). NVIDIA NIM 1.8.0, read 2026-12-23,
# https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance
NVIDIA_BF16 = (
    (1, 152.84),
    (25, 2585.01),
    (50, 4152.55),
    (100, 5914.93),
    (200, 7424.87),
)
NVIDIA_FP8_ITL_MS = 4.53  # the same page, FP8 weights, one request


# region cache-saving
def flops_without_cache(spec: ModelSpec, prompt: int, output: int) -> float:
    """Every new token runs the whole prefix again."""
    lengths = range(prompt, prompt + output)
    return sum(forward_flops(spec, new_tokens=t, context=t / 2) for t in lengths)


def flops_with_cache(spec: ModelSpec, prompt: int, output: int) -> float:
    """The prompt runs once; then each step runs one token."""
    prefill = forward_flops(spec, new_tokens=prompt, context=prompt / 2)
    lengths = range(prompt + 1, prompt + output)
    return prefill + sum(forward_flops(spec, 1, context=t) for t in lengths)


# endregion


@torch.no_grad()
def greedy_without_cache(model: GPT, prompt: Tensor, output: int) -> Tensor:
    """The slow way: every step reads the whole text again."""
    tokens = prompt
    for _ in range(output):
        tokens = torch.cat((tokens, model(tokens)[:, -1:].argmax(-1)), dim=1)
    return tokens


def cache_changes_no_token(prompt: int = 40, output: int = 40) -> bool:
    """Compare both ways on the trained small model and on real text."""
    model = load_base()
    ids = load_tokenizer().encode(load_corpus()[:1_000])[:prompt]
    start = torch.tensor([ids], device=model.embed.weight.device)
    slow = greedy_without_cache(model, start, output)
    return torch.equal(slow, model.generate(start, output))


# region serving-point
@dataclass(frozen=True)
class ServingPoint:
    """`batch` requests decode together on one device, with no queue."""

    batch: int
    prefill_s: float  # device time of one prompt
    step_s: float  # one decode step: one new token for every request
    prompt: int = PROMPT
    output: int = OUTPUT

    @property
    def output_per_s(self) -> float:
        """Output tokens per second of the device, prompts included."""
        request_s = self.prefill_s + self.output * self.step_s / self.batch
        return self.output / request_s

    @property
    def dollars_per_million(self) -> tuple[float, float]:
        """Price of one million input tokens and of one million output tokens."""
        dollars_per_s = DOLLARS_PER_HOUR / 3_600
        per_input = dollars_per_s * self.prefill_s / self.prompt
        per_output = dollars_per_s * self.step_s / self.batch
        return per_input * 1e6, per_output * 1e6


def serving_point(
    spec: ModelSpec, device: Device, batch: int, prompt=PROMPT, output=OUTPUT
) -> ServingPoint:
    prefill = prefill_seconds(spec, device, prompt)
    step = decode_seconds(spec, device, batch, context=prompt + output // 2)
    return ServingPoint(batch, prefill, step, prompt, output)


# endregion


def print_curve() -> list[tuple]:
    print(f"\n8B on H100, {PROMPT:,} in, {OUTPUT} out, {DOLLARS_PER_HOUR} USD/h")
    print(" batch  prefill ms   ITL ms  tok/s/user  output tok/s   USD/1M: in   out")
    curve = []
    for batch in (1, 4, 16, 64, 128, 256):
        p = serving_point(REF_8B, H100, batch)
        per_input, per_output = p.dollars_per_million
        curve.append((batch, 1 / p.step_s, p.output_per_s, per_output))
        print(
            f"{batch:>6} {p.prefill_s * 1e3:>11.0f} {p.step_s * 1e3:>8.1f} "
            f"{1 / p.step_s:>11.0f} {p.output_per_s:>13,.0f} "
            f"{per_input:>12.3f} {per_output:>5.2f}"
        )
    return curve


def print_published_check() -> None:
    print(
        "\noutput tokens/s, 1,000 in, 1,000 out: our formula and NVIDIA's measurement"
    )
    print(" batch   formula  measured  ratio")
    for batch, measured in NVIDIA_BF16:
        ours = serving_point(REF_8B, H100, batch, 1_000, 1_000).output_per_s
        print(f"{batch:>6} {ours:>9,.0f} {measured:>9,.0f} {measured / ours:>6.2f}")
    fp8 = step_time(REF_8B, H100, 1, 1, 1_500, weight_bits=8, memory_eff=MEMORY_EFF)
    print(
        f"FP8 weights, one request, ITL: formula {fp8.memory_s * 1e3:.1f} ms, "
        f"measured {NVIDIA_FP8_ITL_MS:.1f} ms"
    )


def ttft_p95(rate: float, seed: int, count: int = QUEUE_REQUESTS) -> float:
    requests = make_requests(rate, count, seed)
    simulate(REF_8B, H100, requests)
    return percentiles([r.ttft for r in requests], 95)[0]


def print_queue() -> list[tuple]:
    print(f"\nqueue: Poisson arrivals, {QUEUE_REQUESTS:,} requests, times in ms")
    print(" req/s   TTFT p50     p95     p99   ITL p50     p99   in system")
    rows = []
    for rate in (2, 8, 14, 18, 20, 21, 22):
        requests = make_requests(rate, QUEUE_REQUESTS)
        simulate(REF_8B, H100, requests)
        ttft = percentiles([r.ttft for r in requests], 50, 95, 99)
        gaps = percentiles([gap for r in requests for gap in r.gaps], 50, 99)
        spent = [r.token_times[-1] - r.arrival for r in requests]
        in_system = rate * sum(spent) / len(spent)  # Little's law
        row = (rate, *(1e3 * t for t in (*ttft, *gaps)), in_system)
        rows.append(row)
        print(
            "{:>6} {:>10.0f} {:>7.0f} {:>7.0f} {:>9.1f} {:>7.0f} {:>11.0f}".format(*row)
        )
    for rate in (20, 21):
        tails = sorted(1e3 * ttft_p95(rate, seed) for seed in range(5))
        print(f"p95 at {rate} req/s, five seeds: {tails[0]:.0f} to {tails[-1]:.0f}")
    short = sorted(1e3 * ttft_p95(22, seed, count=2_000) for seed in range(5))
    print(f"p95 at 22 req/s, only 2,000 requests: {short[0]:.0f} to {short[-1]:.0f}")
    return rows


def main() -> None:
    slow = flops_without_cache(REF_8B, PROMPT, OUTPUT)
    fast = flops_with_cache(REF_8B, PROMPT, OUTPUT)
    print(f"same tokens with and without cache: {cache_changes_no_token()}")
    print(
        f"8B, {PROMPT:,} in, {OUTPUT} out: {slow / fast:.0f}x more FLOP without cache"
    )

    slow = sum(prefill_seconds(REF_8B, H100, PROMPT + i) for i in range(OUTPUT))
    alone, shared = (
        OUTPUT / serving_point(REF_8B, H100, b).output_per_s for b in (1, 64)
    )
    print(
        f"H100 seconds for one answer: {slow:.1f} without cache, "
        f"{alone:.1f} with cache, {shared:.3f} with cache in a batch of 64"
    )

    curve = print_curve()
    print_published_check()

    print("\nsequences that fit next to the BF16 weights, by total length")
    contexts = (1_200, 8_192, 32_768)
    print(" " * 9 + "".join(f"{c:>8,}" for c in contexts))
    for device in (RTX_4090, H100):
        counts = [max_sequences(REF_8B, device, c) for c in contexts]
        print(f"{device.name:<9}" + "".join(f"{c:>8,}" for c in counts))

    slots = max_sequences(REF_8B, H100, PROMPT + 2 * OUTPUT)
    ceiling = serving_point(REF_8B, H100, slots).output_per_s / OUTPUT
    print(f"\nceiling with all {slots} places full: {ceiling:.1f} requests/s")

    data = {"curve": curve, "ceiling": ceiling, "queue": print_queue()}
    results.save("ch05_request_cost", data)


if __name__ == "__main__":
    main()
