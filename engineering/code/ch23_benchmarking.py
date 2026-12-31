"""Chapter 23: a load generator, and the ways in which it can lie."""

import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from llmeng import results
from llmeng.cost import H100, Device, max_sequences, step_time
from llmeng.serving import (
    EFFICIENCY,
    OUTPUT,
    PROMPT,
    Request,
    make_requests,
    percentiles,
)
from llmeng.specs import REF_8B

TTFT_LIMIT, TPOT_LIMIT = 1.0, 0.040  # the promise of the book, in seconds


@dataclass
class Engine:
    """The server of chapter 5, but a load generator can talk to it at any time."""

    device: Device = H100
    weight_bits: float = 16
    overhead_s: float = 0.0  # scheduler time of each step
    cached: int = 0  # prompt tokens whose KV is already in memory
    stalls: tuple[tuple[float, float], ...] = ()  # (start, seconds)
    now: float = 0.0
    waiting: deque[Request] = field(default_factory=deque)
    active: list[Request] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stalls = tuple(sorted(self.stalls))
        self.slots = max_sequences(
            REF_8B, self.device, PROMPT + 2 * OUTPUT, self.weight_bits
        )
        if not self.slots:
            raise ValueError(f"no request fits on {self.device.name}")

    def seconds(self, batch: int, new_tokens: int, context: int) -> float:
        return step_time(
            REF_8B,
            self.device,
            batch,
            new_tokens,
            context,
            weight_bits=self.weight_bits,
            **EFFICIENCY,
        ).seconds

    def step(self) -> list[Request]:
        """Admit, prefill, decode one token for everybody. Return who is done."""
        if self.stalls and self.now >= self.stalls[0][0]:
            self.now += self.stalls[0][1]
            self.stalls = self.stalls[1:]
        decoding = len(self.active)
        while self.waiting and len(self.active) < self.slots:
            self.active.append(self.waiting.popleft())
        self.now += self.overhead_s
        for request in self.active[decoding:]:
            new = max(1, request.prompt - self.cached)
            self.now += self.seconds(1, new, request.prompt - new // 2)
        if decoding:
            self.now += self.seconds(decoding, 1, PROMPT + OUTPUT // 2)
        for request in self.active:
            request.token_times.append(self.now)
        done = [r for r in self.active if len(r.token_times) >= r.output]
        self.active = [r for r in self.active if len(r.token_times) < r.output]
        return done


# region open-loop
def _fresh_queue(plan: list[Request]) -> deque[Request]:
    if any(request.token_times for request in plan):
        raise ValueError("Call make_requests again with the same seed.")
    return deque(plan)


def open_loop(engine: Engine, plan: list[Request]) -> None:
    """Send each request at its planned time, whatever the engine does."""
    todo = _fresh_queue(plan)
    while todo or engine.waiting or engine.active:
        if not engine.waiting and not engine.active:
            engine.now = max(engine.now, todo[0].arrival)
        while todo and todo[0].arrival <= engine.now:
            engine.waiting.append(todo.popleft())
        engine.step()


# endregion


# region closed-loop
def closed_loop(engine: Engine, users: int, plan: list[Request]) -> None:
    """Each user waits for the complete answer and then sends the next request."""
    if users < 1:
        raise ValueError("The test needs at least one user.")
    todo = _fresh_queue(plan)
    for _ in range(min(users, len(plan))):
        request = todo.popleft()
        request.arrival = engine.now
        engine.waiting.append(request)
    while engine.waiting or engine.active:
        for _ in engine.step():
            if todo:
                request = todo.popleft()
                request.arrival = engine.now  # the clock starts at the real send
                engine.waiting.append(request)


# endregion


# region capped-loop
def capped_loop(engine: Engine, plan: list[Request], limit: int) -> list[float]:
    """Follow the plan with at most `limit` open requests. Return the send times."""
    if limit < 1:
        raise ValueError("The limit must permit at least one request.")
    todo, free, sent = _fresh_queue(plan), [0.0] * limit, []
    while todo or engine.waiting or engine.active:
        if not engine.waiting and not engine.active:
            engine.now = max(engine.now, todo[0].arrival)
        while free and todo and todo[0].arrival <= engine.now:
            request = todo.popleft()
            sent.append(max(request.arrival, heapq.heappop(free)))
            engine.waiting.append(request)
        for _ in engine.step():
            heapq.heappush(free, engine.now)
    return sent


# endregion


def tpot(request: Request) -> float:
    """Mean time between two tokens of one answer."""
    times = request.token_times
    return (times[-1] - times[0]) / max(1, request.output - 1)


# region goodput
def keeps_promise(request: Request) -> bool:
    """Both limits must hold for the same request."""
    return request.ttft <= TTFT_LIMIT and tpot(request) <= TPOT_LIMIT


def goodput(requests: list[Request]) -> tuple[float, float]:
    """Requests per second that keep the promise, and their share of all."""
    good = sum(keeps_promise(r) for r in requests)
    seconds = max(r.token_times[-1] for r in requests) - requests[0].arrival
    return good / seconds, good / len(requests)


# endregion


# region percentile-interval
def percentile_interval(
    values: list[float], level: float, block: int = 1, samples: int = 400, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval of a percentile: draw the same test again and again.

    block > 1 draws runs of neighbours, because neighbours shared one queue.
    """
    if not 1 <= block <= len(values):
        raise ValueError("Invalid block size for this sample.")
    data, rng = np.array(values), np.random.default_rng(seed)
    count = (len(data) + block - 1) // block
    starts = rng.integers(0, len(data) - block + 1, (samples, count))
    chunks = data[starts[..., None] + np.arange(block)]
    draws = chunks.reshape(samples, -1)[:, : len(data)]
    estimates = np.quantile(draws, level / 100, axis=1, method="inverted_cdf")
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


# endregion


# region card
@dataclass(frozen=True)
class Card:
    """The numbers of a speed claim that arithmetic can check against each other."""

    requests: int
    rate: float  # completed requests per second
    in_system: float  # mean number of open requests
    output_tokens: float  # mean length of an answer
    ttft_s: float  # mean
    tpot_s: float  # mean
    output_per_s: float

    def problems(self) -> list[str]:
        found = []
        seconds = self.ttft_s + (self.output_tokens - 1) * self.tpot_s
        needed = self.rate * seconds  # Little's law
        if abs(needed / self.in_system - 1) > 0.1:
            found.append(f"{needed:.0f} open requests needed, not {self.in_system:.0f}")
        tokens = self.rate * self.output_tokens
        if abs(tokens / self.output_per_s - 1) > 0.05:
            found.append(f"{tokens:,.0f} tokens/s follow, not {self.output_per_s:,.0f}")
        if self.requests < 10_000:
            found.append(f"p99 rests on {self.requests / 100:.0f} requests")
        return found


# endregion


def ms(seconds: float) -> float:
    return 1e3 * seconds


def ttfts(requests: list[Request]) -> list[float]:
    return [r.ttft for r in requests]


def steady(requests: list[Request], skip: int = 500) -> list[Request]:
    """Drop the warm-up: the first requests met an empty machine."""
    return requests[skip:]


def print_loops() -> dict:
    """One engine that freezes for 3 s each minute, and two load generators."""
    freezes = tuple((60.0 * k, 3.0) for k in range(1, 40))
    levels = (50, 90, 99, 99.9)
    print("one engine, frozen for 3 s once a minute, 6,000 requests, TTFT in ms")
    print(" load                       req/s     p50     p90     p99   p99.9")
    closed = make_requests(1, 6_000)  # the plan gives only the lengths
    closed_loop(Engine(stalls=freezes), 32, closed)
    closed = steady(closed)
    seconds = max(r.token_times[-1] for r in closed) - closed[0].arrival
    rate = len(closed) / seconds
    opened = make_requests(rate, 6_000)
    open_loop(Engine(stalls=freezes), opened)
    rows = {}
    for name, sample in (("closed", closed), ("open", steady(opened))):
        rows[name] = [ms(v) for v in percentiles(ttfts(sample), *levels)]
        label = "closed, 32 users" if name == "closed" else "open, Poisson"
        print(f" {label:<24}{rate:>8.1f}" + "".join(f"{v:>8,.0f}" for v in rows[name]))
    return {"levels": levels, **rows}


def print_capped() -> None:
    print("\n24 req/s planned, at most 64 open requests, 3,000 requests, TTFT in ms")
    plan = make_requests(24, 3_000)
    sent = capped_loop(Engine(), plan, 64)
    from_send = [r.token_times[0] - s for r, s in zip(plan, sent, strict=True)]
    for name, values in (
        ("from the real send", from_send),
        ("from the plan", ttfts(plan)),
    ):
        p50, p99 = percentiles(values, 50, 99)
        print(f" clock starts {name:<20} p50 {ms(p50):>8,.0f}   p99 {ms(p99):>8,.0f}")


def print_load_curve() -> list[dict]:
    print("\nload curve, open loop, 6,000 requests, promise: TTFT 1 s and TPOT 40 ms")
    print(" req/s  TTFT p50     p99  TPOT p50   p95  output tok/s  good %  goodput")
    rows = []
    for rate in (4, 8, 12, 14, 16, 17, 18, 19, 20, 21, 22, 24, 26):
        requests = make_requests(rate, 6_000)
        open_loop(Engine(), requests)
        sample = steady(requests)
        first = percentiles(ttfts(sample), 50, 99)
        gaps = percentiles([tpot(r) for r in sample], 50, 95)
        seconds = max(r.token_times[-1] for r in sample) - sample[0].arrival
        tokens = sum(r.output for r in sample) / seconds
        good, share = goodput(sample)
        finished = len(sample) / seconds
        rows.append({"rate": rate, "finished": finished, "goodput": good})
        print(
            f"{rate:>6} {ms(first[0]):>9,.0f} {ms(first[1]):>7,.0f} "
            f"{ms(gaps[0]):>9.1f} {ms(gaps[1]):>5.0f} {tokens:>13,.0f} "
            f"{100 * share:>7.1f} {good:>8.1f}"
        )
    return rows


def print_percentile_error() -> dict:
    """Long runs give the truth; short windows of them are the usual tests."""
    count = 100
    runs = []
    warm = [(0, 50), (50, 100), (100, 200), (200, 500), (500, 10_500)]
    pace: dict[tuple[int, int], list[float]] = {window: [] for window in warm}
    for seed in range(count):
        requests = make_requests(18, 10_500, seed)
        open_loop(Engine(), requests)
        runs.append(ttfts(steady(requests)))
        for low, high in warm:
            pace[low, high] += [tpot(r) for r in requests[low:high]]

    print(f"\nwarm-up at 18 req/s: {count} runs, median TPOT by order of arrival, ms")
    for (low, high), values in pace.items():
        [middle] = percentiles(values, 50)
        print(f" request {low + 1:>5,} to {high:>6,} {ms(middle):>7.1f}")

    [truth] = percentiles([v for run in runs for v in run], 99)
    print(f"\np99 of TTFT at 18 req/s: {ms(truth):.0f} ms over 1,000,000 requests")
    print(" requests   middle 90% of the estimates   interval holds the truth, %")
    print("                                                single   blocks of 200")
    rows = []
    for size in (200, 1_000, 3_000, 10_000):
        tests = [run[i : i + size] for run in runs for i in range(0, 10_000, size)]
        tests = [t for t in tests if len(t) == size]
        low, high = percentiles([percentiles(t, 99)[0] for t in tests], 5, 95)
        covered = []
        for block in (1, 200):
            some = tests[:: max(1, len(tests) // 100)]
            limits = [percentile_interval(t, 99, block) for t in some]
            covered.append(100 * sum(a <= truth <= b for a, b in limits) / len(limits))
        rows.append({"requests": size, "low": ms(low), "high": ms(high)})
        print(
            f" {size:>8,} {ms(low):>14.0f} to {ms(high):>4.0f}"
            + (f"{covered[0]:>22.0f}{covered[1]:>16.0f}" if size > 200 else "")
        )
    return {"truth": ms(truth), "rows": rows}


def steady_run(rate: float = 17, count: int = 10_500) -> list[Request]:
    requests = make_requests(rate, count)
    open_loop(Engine(), requests)
    return steady(requests)


def card_of(sample: list[Request]) -> Card:
    """Use the mean of all token gaps for TPOT."""
    seconds = max(r.token_times[-1] for r in sample) - sample[0].arrival
    tokens = sum(r.output for r in sample)
    gaps = tokens - len(sample)
    decode_s = sum(r.token_times[-1] - r.token_times[0] for r in sample)
    return Card(
        requests=len(sample),
        rate=len(sample) / seconds,
        in_system=sum(r.token_times[-1] - r.arrival for r in sample) / seconds,
        output_tokens=tokens / len(sample),
        ttft_s=sum(ttfts(sample)) / len(sample),
        tpot_s=decode_s / max(1, gaps),
        output_per_s=tokens / seconds,
    )


def print_cards() -> None:
    sample = steady_run()
    first = percentiles(ttfts(sample), 50, 99)
    gaps = percentiles([tpot(r) for r in sample], 50, 95)
    good, share = goodput(sample)
    print("\nour card, 17 req/s planned")
    print(f" TTFT p50 {ms(first[0]):.0f}, p99 {ms(first[1]):.0f} ms")
    print(f" TPOT p50 {ms(gaps[0]):.1f}, p95 {ms(gaps[1]):.1f} ms")
    print(f" good {100 * share:.1f}%, goodput {good:.1f} req/s")
    advert = Card(500, 30, 64, 200, 0.12, 0.014, 6_000)
    print("\nmeans of two cards, checked against each other")
    for name, card in (("our card", card_of(sample)), ("the advert", advert)):
        print(
            f" {name}: {card.rate:.1f} req/s, {card.in_system:.0f} open, "
            f"TTFT {ms(card.ttft_s):.0f} ms, TPOT {ms(card.tpot_s):.1f} ms, "
            f"{card.output_per_s:,.0f} tok/s"
        )
        for problem in card.problems() or ["no contradiction"]:
            print(f"   {problem}")


def main() -> None:
    loops = print_loops()
    print_capped()
    curve = print_load_curve()
    error = print_percentile_error()
    print_cards()
    results.save("ch23_benchmarking", {"loops": loops, "curve": curve, "p99": error})


if __name__ == "__main__":
    main()
