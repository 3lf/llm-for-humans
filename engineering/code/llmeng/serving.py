"""A small serving simulator: requests arrive, wait, and share one device.

Time comes from the cost model, not from a clock, so results are repeatable.
"""

import math
import random
from dataclasses import dataclass, field

from llmeng.cost import Device, max_sequences, step_time
from llmeng.specs import ModelSpec

# Share of the datasheet peak that the book expects from a good engine.
COMPUTE_EFF, MEMORY_EFF = 0.5, 0.7
EFFICIENCY = {"compute_eff": COMPUTE_EFF, "memory_eff": MEMORY_EFF}

# The standard request of the book: a support ticket with its instructions.
PROMPT, SHARED_PREFIX, OUTPUT = 1_000, 800, 200


@dataclass
class Request:
    arrival: float
    prompt: int
    output: int
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        """Time to first token, queue included."""
        return self.token_times[0] - self.arrival

    @property
    def gaps(self) -> list[float]:
        """Inter-token latencies: one less than the number of tokens."""
        pairs = zip(self.token_times, self.token_times[1:], strict=False)
        return [later - earlier for earlier, later in pairs]


def make_requests(rate: float, count: int, seed: int = 0) -> list[Request]:
    """Poisson arrivals. Output lengths are exponential with mean OUTPUT."""
    rng, now, requests = random.Random(seed), 0.0, []
    for _ in range(count):
        now += rng.expovariate(rate)
        output = 1 + int(rng.expovariate(1 / (OUTPUT - 1)))
        requests.append(Request(now, PROMPT, output))
    return requests


def prefill_seconds(spec: ModelSpec, device: Device, prompt: int) -> float:
    return step_time(spec, device, 1, prompt, prompt // 2, **EFFICIENCY).seconds


def decode_seconds(spec: ModelSpec, device: Device, batch: int, context: int) -> float:
    return step_time(spec, device, batch, 1, context, **EFFICIENCY).seconds


# region simulate
def simulate(spec: ModelSpec, device: Device, requests: list[Request]) -> None:
    """Continuous batching: a new request joins the batch at the next step."""
    slots = max_sequences(spec, device, context=PROMPT + 2 * OUTPUT)
    if not slots:
        raise ValueError(f"no request fits on {device.name} next to {spec.name}")
    for request in requests:  # a second run must not see the first one
        request.token_times.clear()
    waiting, active, now = requests[::-1], [], 0.0
    while waiting or active:
        if not active:
            now = max(now, waiting[-1].arrival)
        decoding = len(active)
        while waiting and waiting[-1].arrival <= now and len(active) < slots:
            active.append(waiting.pop())
        for request in active[decoding:]:  # prefill: everybody else waits
            now += prefill_seconds(spec, device, request.prompt)
        if decoding:
            now += decode_seconds(spec, device, decoding, PROMPT + OUTPUT // 2)
        for request in active:
            request.token_times.append(now)
        active = [r for r in active if len(r.token_times) < r.output]


# endregion


def percentiles(values: list[float], *levels: float) -> list[float]:
    """Nearest-rank percentiles: the value that q percent do not exceed."""
    ordered = sorted(values)
    return [ordered[max(0, math.ceil(len(ordered) * q / 100) - 1)] for q in levels]
