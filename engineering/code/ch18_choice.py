"""Chapter 18: a distilled 3B model, or the 8B model with INT4 weights?"""

import math

from llmeng import results
from llmeng.cost import (
    DOLLARS_PER_HOUR,
    H100,
    kv_bytes_per_token,
    mean_bits,
    step_time,
    weight_bytes,
)
from llmeng.serving import COMPUTE_EFF, EFFICIENCY, OUTPUT, PROMPT, SHARED_PREFIX
from llmeng.specs import GIB, KIB, REF_3B, REF_8B, ModelSpec


# region ticket-time
def ticket_ms(
    spec: ModelSpec, bits: float, batch: int, cached: int = 0
) -> tuple[float, float]:
    """Device time of one ticket: its prefill, and its share of 200 decode steps.

    cached: prompt tokens whose KV is already in memory (a prefix cache).
    """
    new, context = PROMPT - cached, PROMPT + OUTPUT // 2
    prefill = step_time(spec, H100, 1, new, cached + new // 2, bits, **EFFICIENCY)
    step = step_time(spec, H100, batch, 1, context, bits, **EFFICIENCY)
    return 1e3 * prefill.seconds, 1e3 * OUTPUT * step.seconds / batch


# endregion


def gpus(load: float, tickets_per_s: float) -> int:
    """Whole devices for this load: nobody rents half an H100."""
    return math.ceil(load / tickets_per_s)


def training_hours(spec: ModelSpec, tokens: float, passes: float) -> float:
    """One pass costs 2 FLOP for each weight and token; training needs three."""
    flops = 2 * passes * spec.multiplied_params * tokens
    return flops / (H100.flops * COMPUTE_EFF) / 3_600


def main() -> None:
    # (model, bits for each weight in the file, bits for each weight that is read)
    int4 = [mean_bits(REF_8B, 4, 32, tables=count) for count in (2, 1)]
    small = mean_bits(REF_3B, 4, 32, tables=1)  # tied: the file has one table
    options = {
        "8B, BF16": (REF_8B, 16, 16),
        "8B, INT4": (REF_8B, *int4),
        "3B, BF16": (REF_3B, 16, 16),
        "3B, INT4": (REF_3B, small, small),
    }
    print(f"3B model: {REF_3B.params:,} parameters")
    print("one ticket on H100: device time in ms, prefill + decode")
    print("last two columns: batch 64, the 800 shared tokens come from a prefix cache")
    head = f"{'batch 1':>12} {'batch 64':>10} tickets/s {'cached':>9} tickets/s"
    print(f"{'':<9} weights  KV/token {head}")
    record = {}
    for name, (spec, stored, bits) in options.items():
        settings = ((1, 0), (64, 0), (64, SHARED_PREFIX))
        times = [ticket_ms(spec, bits, *setting) for setting in settings]
        cells = [f"{prefill:.0f} + {decode:.0f}" for prefill, decode in times]
        rates = [1e3 / sum(pair) for pair in times]
        record[name] = rates
        gib = weight_bytes(spec, stored) / GIB
        kv = kv_bytes_per_token(spec) / KIB
        print(
            f"{name:<9} {gib:>4.1f} GiB {kv:>5.0f} KiB {cells[0]:>12} {cells[1]:>10}"
            f" {rates[1]:>9.0f} {cells[2]:>9} {rates[2]:>9.0f}"
        )

    month = 30 * 24 * DOLLARS_PER_HOUR
    print(f"\nwhole H100 cards for a load; one card costs {month:,.0f} USD per month")
    print(f"{'':<9} 15 tickets/s   150 tickets/s   150 with cached prefix")
    for name, (_, plain, cached) in record.items():
        counts = gpus(15, plain), gpus(150, plain), gpus(150, cached)
        print(f"{name:<9} {counts[0]:>12} {counts[1]:>15} {counts[2]:>24}")
    tokens = 100_000 * (PROMPT + OUTPUT)
    print(f"\ndistillation on 100,000 tickets, {tokens / 1e6:.0f} million tokens")
    print(f"teacher forward {training_hours(REF_8B, tokens, 1):.1f} GPU hours")
    print(f"student training, one epoch {training_hours(REF_3B, tokens, 3):.1f} hours")
    results.save("ch18_choice", record)


if __name__ == "__main__":
    main()
