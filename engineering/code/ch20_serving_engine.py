"""Chapter 20: a serving engine in one loop, and one policy after the other."""

import random
from collections import deque
from dataclasses import dataclass, replace

from llmeng import results
from llmeng.cost import (
    H100,
    RTX_4090,
    Device,
    StepTime,
    forward_flops,
    kv_bytes_per_token,
    max_sequences,
    weight_traffic,
)
from llmeng.serving import (
    COMPUTE_EFF,
    MEMORY_EFF,
    OUTPUT,
    PROMPT,
    SHARED_PREFIX,
    Request,
    make_requests,
    percentiles,
    prefill_seconds,
)
from llmeng.specs import REF_8B, ModelSpec

BLOCK = 16  # tokens in one KV block
MAX_LEN = 8_192  # the longest request that the service accepts


# region policy
@dataclass(frozen=True)
class Policy:
    """The knobs of the engine. The defaults are a plain continuous batch."""

    max_seqs: int = 1_024
    token_budget: int = 1_000_000  # tokens in one step; a small value cuts prompts
    reserve: int | None = None  # tokens reserved for a request; None means blocks
    refill: bool = True  # False: a static batch, new requests wait for its end
    prefix_cache: bool = False
    kv_arrives: bool = False  # another device did the prefill and sent the KV
    overlap: bool = True  # a step waits for the slower of compute and memory


@dataclass
class Job:
    """One request inside the engine."""

    request: Request
    shared: int  # tokens at the start whose KV blocks belong to the prefix cache
    cached: int = 0  # tokens whose Key and Value exist

    @property
    def known(self) -> int:
        """Tokens of the text so far: the prompt and the answer."""
        return self.request.prompt + len(self.request.token_times)

    @property
    def missing(self) -> int:
        """1 in decode, many in prefill, and everything after a preemption."""
        return self.known - self.cached


# endregion


# region plan
def plan_step(active: list[Job], budget: int) -> list[tuple[Job, int]]:
    """Decode goes first, then prompts take what is left of the token budget."""
    plan = []
    for job in sorted(active, key=lambda job: job.missing > 1):
        tokens = min(job.missing, budget)
        if tokens > 0:
            plan.append((job, tokens))
            budget -= tokens
    return plan


# endregion


def step_time(spec: ModelSpec, device: Device, plan: list[tuple[Job, int]]) -> StepTime:
    """The step time of chapter 5 for a batch that mixes prefill and decode."""
    tokens = sum(n for _, n in plan)
    pairs = sum(n * (job.cached + n / 2) for job, n in plan)
    kv_read = sum(job.cached + n / 2 for job, n in plan) * kv_bytes_per_token(spec)
    return StepTime(
        forward_flops(spec, tokens, pairs / tokens) / (device.flops * COMPUTE_EFF),
        (weight_traffic(spec) + kv_read) / (device.bandwidth * MEMORY_EFF),
    )


@dataclass(frozen=True)
class Step:
    """What a dashboard would record about one step."""

    end: float
    active: int
    waiting: int
    used: float  # share of the KV pool that no other request can take
    filled: float  # share of the KV pool that holds real tokens
    preempted: int
    again: int  # tokens that a preemption threw away


def blocks(tokens: int) -> int:
    return -(-tokens // BLOCK)


def serve(
    spec: ModelSpec, device: Device, requests: list[Request], policy: Policy
) -> list[Step]:
    """Run all requests. Their token times are written into the requests."""
    shared = SHARED_PREFIX if policy.prefix_cache else 0
    pool = max_sequences(spec, device, context=BLOCK) - blocks(shared)
    waiting = deque(Job(request, shared) for request in requests)
    active: list[Job] = []
    now, log = 0.0, []

    def need(job: Job) -> int:
        return blocks(policy.reserve or job.known + 1 - job.shared)

    while waiting or active:
        if not active:
            now = max(now, waiting[0].request.arrival)
        preempted = again = 0
        # region admission
        while sum(map(need, active)) > pool:  # full: the newest request goes back
            waiting.appendleft(active.pop())
            preempted += 1
            again += waiting[0].cached - waiting[0].shared
        free = pool - sum(map(need, active))
        room = policy.max_seqs if policy.refill or not active else 0
        while (
            waiting
            and waiting[0].request.arrival <= now
            and len(active) < room
            and need(waiting[0]) <= free
        ):
            job = waiting.popleft()
            job.cached = job.known - 1 if policy.kv_arrives else job.shared
            free -= need(job)
            active.append(job)
        # endregion

        plan = plan_step(active, policy.token_budget)
        step = step_time(spec, device, plan)
        now += step.seconds if policy.overlap else step.compute_s + step.memory_s
        for job, tokens in plan:
            job.cached += tokens
            if job.missing == 0:
                job.request.token_times.append(now)
        log.append(snapshot(now, active, waiting, pool, free, preempted, again))
        active = [j for j in active if len(j.request.token_times) < j.request.output]
    return log


def snapshot(now, active, waiting, pool, free, preempted, again) -> Step:
    queued = 0
    for job in waiting:
        if job.request.arrival > now:
            break
        queued += 1
    filled = sum(job.cached - job.shared for job in active) / (pool * BLOCK)
    return Step(now, len(active), queued, 1 - free / pool, filled, preempted, again)


def make_trace(
    rate: float, count: int, documents: float = 0.0, seed: int = 0
) -> list[Request]:
    """The tickets of chapter 5. A share of them becomes long documents."""
    requests, rng = make_requests(rate, count, seed), random.Random(seed + 1)
    for request in requests:
        if rng.random() < documents:
            request.prompt, request.output = MAX_LEN - OUTPUT, OUTPUT
    return requests


# region slots
def slot_plan(
    lengths: list[int], slots: int, refill: bool
) -> list[tuple[int, int, int]]:
    """(slot, first step, last step) of each answer, for answers of given lengths."""
    free, plan = [0] * slots, []
    for number, length in enumerate(lengths):
        if not refill and number % slots == 0:
            free = [max(free)] * slots  # everybody waits for the longest answer
        slot = free.index(min(free))
        plan.append((slot, free[slot], free[slot] + length))
        free[slot] += length
    return plan


# endregion


# region disaggregate
def disaggregate(
    device: Device,
    requests: list[Request],
    policy: Policy,
    link: float,
    readers: int = 1,
    writers: int = 1,
) -> None:
    """Some devices read the prompts, the others write the answers."""
    arrivals = []
    for card in range(readers):
        mine = requests[card::readers]
        prompts = [Request(r.arrival, r.prompt, 1) for r in mine]
        serve(REF_8B, device, prompts, policy)
        for request, prompt in zip(mine, prompts, strict=True):
            # Each transfer gets the full link speed. There is no shared queue.
            move = request.prompt * kv_bytes_per_token(REF_8B) / link
            request.token_times = [prompt.token_times[0] + move]
            arrivals.append(request)
    arrivals = [r for r in arrivals if r.output > 1]
    arrivals.sort(key=lambda r: r.token_times[0])
    for card in range(writers):
        mine = arrivals[card::writers]
        rest = [Request(r.token_times[0], r.prompt + 1, r.output - 1) for r in mine]
        serve(REF_8B, device, rest, replace(policy, kv_arrives=True))
        for request, tail in zip(mine, rest, strict=True):
            request.token_times = request.token_times + tail.token_times


# endregion


def time_mean(log: list[Step], value) -> float:
    """Mean over time: a long step counts more than a short one."""
    pairs = list(zip(log, log[1:], strict=False))
    total = sum((b.end - a.end) * value(b) for a, b in pairs)
    return total / (log[-1].end - log[0].end)


def latency_ms(requests: list[Request]) -> list[float]:
    """TTFT p50, TTFT p95, ITL p50, ITL p99 and the longest gap."""
    gaps = [gap for r in requests for gap in r.gaps]
    ttft = percentiles([r.ttft for r in requests], 50, 95)
    return [1e3 * t for t in (*ttft, *percentiles(gaps, 50, 99, 100))]


HEAD = f"{'TTFT p50':>9} {'p95':>7} {'ITL p50':>8} {'p99':>5} {'max':>5}"


def columns(requests: list[Request]) -> str:
    return "{:>9,.0f} {:>7,.0f} {:>8.1f} {:>5.0f} {:>5.0f}".format(
        *latency_ms(requests)
    )


def good_share(requests: list[Request], ttft: float = 1.0, tpot: float = 0.04) -> float:
    """Share of requests that meet both latency targets of the book."""

    def good(r: Request) -> bool:
        mean_gap = sum(r.gaps) / max(1, len(r.gaps))
        return r.ttft <= ttft and mean_gap <= tpot

    return sum(map(good, requests)) / len(requests)


LADDER = {
    "static batch of 64": Policy(max_seqs=64, refill=False),
    "refill, reserve 8,192": Policy(reserve=MAX_LEN),
    "refill, blocks": Policy(),
    "blocks + prefix cache": Policy(prefix_cache=True),
}


def print_ladder(rate: float = 20) -> None:
    print(f"tickets on one H100, {rate:.0f} requests/s, times in ms")
    print(f"{'policy':<22} {HEAD}  running  KV held  KV real")
    for name, policy in LADDER.items():
        requests = make_trace(rate, 2_000)
        log = serve(REF_8B, H100, requests, policy)
        running = time_mean(log, lambda step: step.active)
        held = time_mean(log, lambda step: step.used)
        filled = time_mean(log, lambda step: step.filled)
        print(
            f"{name:<22} {columns(requests)} {running:>8.0f} "
            f"{held:>8.0%} {filled:>8.0%}"
        )


# region budget
def budget_step(spec: ModelSpec, device: Device, budget: int) -> float:
    """Seconds of a step that is full of prefill, in the middle of a document."""
    flops = forward_flops(spec, budget, context=MAX_LEN // 2)
    return flops / (device.flops * COMPUTE_EFF)


def largest_budget(spec: ModelSpec, device: Device, itl: float) -> int:
    """Tokens that fit into one step when no gap may be longer than itl."""
    return int(itl / budget_step(spec, device, 1))


# endregion


def print_budgets(rate: float = 20, documents: float = 0.05) -> dict:
    print(f"\n{documents:.0%} long documents, {rate:.0f} requests/s, prefix cache on")
    print(f"{'token budget':<22} {HEAD}  predicted step  ratio")
    saved = {}
    for budget in (1_000_000, 8_192, 2_048, 1_024, 512, 256):
        requests = make_trace(rate, 2_000, documents)
        policy = Policy(prefix_cache=True, token_budget=budget)
        log = serve(REF_8B, H100, requests, policy)
        name = "no limit" if budget == 1_000_000 else f"{budget:,}"
        print(f"{name:<22} {columns(requests)}", end="")
        if name == "no limit":
            print()
        else:
            predicted = 1e3 * budget_step(REF_8B, H100, budget)
            print(f" {predicted:>15.1f} {latency_ms(requests)[3] / predicted:>6.2f}")
        steps = [
            (b.end, b.end - a.end)
            for a, b in zip(log, log[1:], strict=False)
            if 20 < b.end < 30
        ]
        saved[name] = {"latency_ms": latency_ms(requests), "steps": steps}
    for device in (H100, RTX_4090):
        tokens = largest_budget(REF_8B, device, itl=0.04)
        print(f"largest budget for 40 ms on {device.name}: {tokens:,} tokens")
    return saved


def long_answers(rate: float, count: int, seed: int = 0) -> list[Request]:
    """The model thinks before it answers: about 1,000 tokens for each request."""
    requests = make_requests(rate, count, seed)
    for request in requests:
        request.output = 5 * request.output
    return requests


def longest_gaps(requests: list[Request]) -> list[float]:
    return [max(request.gaps, default=0) for request in requests]


def print_preemption(rate: float = 2.5, count: int = 200) -> None:
    print(
        "\nanswers of about 1,000 tokens on one RTX 4090, budget 192, prefix cache on"
    )
    print(f"{rate} requests/s, 200 requests, times in seconds")
    print(
        f"{'max sequences':<14} {'TTFT p50':>9} {'p95':>6} {'longest gap':>12} "
        f"{'gap > 1 s':>10} {'preempted':>10} {'tokens again':>13} {'end':>5}"
    )
    for max_seqs in (1_024, 64, 48, 40):
        requests = long_answers(rate, count)
        policy = Policy(max_seqs, token_budget=192, prefix_cache=True)
        log = serve(REF_8B, RTX_4090, requests, policy)
        first, late = percentiles([r.ttft for r in requests], 50, 95)
        longest = longest_gaps(requests)
        print(
            f"{max_seqs:<14,} {first:>9.1f} {late:>6.1f} {max(longest):>12.1f} "
            f"{sum(gap > 1 for gap in longest):>10} "
            f"{sum(s.preempted for s in log):>10,} {sum(s.again for s in log):>13,} "
            f"{log[-1].end:>5.0f}"
        )
    written = sum(r.output for r in long_answers(rate, count))
    print(f"tokens written in each run: {written:,}")
    print("longest gap with three arrival seeds:")
    for max_seqs in (1_024, 40):
        worst = []
        for seed in range(3):
            requests = long_answers(rate, count, seed)
            policy = Policy(max_seqs, token_budget=192, prefix_cache=True)
            serve(REF_8B, RTX_4090, requests, policy)
            worst.append(max(longest_gaps(requests)))
        print(f"  max sequences {max_seqs:>5,}: {min(worst):.1f} to {max(worst):.1f} s")


def print_split(rate: float = 6, count: int = 600) -> None:
    print(f"\n{rate:.0f} documents/s of 8,000 tokens on three H100, TTFT target 1 s")
    print("share of requests inside both targets")
    print(
        f"{'compute and memory':<20} {'TPOT target':>12} {'together':>9} "
        f"{'its budget':>11} {'split 2:1':>10}"
    )

    def documents() -> list[Request]:
        requests = make_requests(rate, count)
        for request in requests:
            request.prompt = 8_000
        return requests

    def together(budget: int, overlap: bool, target: float) -> float:
        requests = documents()
        for card in range(3):
            policy = Policy(token_budget=budget, overlap=overlap)
            serve(REF_8B, H100, requests[card::3], policy)
        return good_share(requests, tpot=target)

    for overlap, name in ((True, "at the same time"), (False, "one after another")):
        for target in (0.04, 0.02, 0.015):
            best, budget = max(
                (together(budget, overlap, target), budget)
                for budget in (256, 512, 1_024, 4_096)
            )
            requests = documents()
            policy = Policy(overlap=overlap, token_budget=8_192)
            disaggregate(H100, requests, policy, link=12.5e9, readers=2)
            split = good_share(requests, tpot=target)
            print(
                f"{name:<20} {1e3 * target:>9.0f} ms {best:>9.0%} {budget:>11,} "
                f"{split:>10.0%}"
            )


# region limits
def tokens_read(documents: float) -> float:
    """Mean number of old tokens that one sequence reads in a decode step."""
    ticket, document = PROMPT + OUTPUT // 2, MAX_LEN - OUTPUT // 2
    return (1 - documents) * ticket + documents * document


def sequence_limits(documents: float, itl: float = 0.04) -> tuple[int, int]:
    """Sequences that the ITL target allows, and sequences that fit into memory."""
    prefix, kv = SHARED_PREFIX, kv_bytes_per_token(REF_8B)
    own = (1 - documents) * (PROMPT + OUTPUT) + documents * MAX_LEN - prefix
    traffic = itl * H100.bandwidth * MEMORY_EFF - weight_traffic(REF_8B)
    pool = max_sequences(REF_8B, H100, context=1) - prefix
    return int(traffic / (tokens_read(documents) * kv)), int(pool / own)


def full_step_ms(budget: int, sequences: int, documents: float) -> tuple[float, float]:
    """A step at both limits: compute and memory at the same time, or in sequence."""
    kv_read = sequences * tokens_read(documents) * kv_bytes_per_token(REF_8B)
    traffic = weight_traffic(REF_8B) + kv_read
    compute = 1e3 * budget_step(REF_8B, H100, budget)
    memory = 1e3 * traffic / (H100.bandwidth * MEMORY_EFF)
    return max(compute, memory), compute + memory


# endregion


def print_limits() -> None:
    print("\nsequences on one H100, ITL target 40 ms, prefix cache on")
    print(f"{'traffic':<20} {'ITL allows':>11} {'memory allows':>14}")
    for documents, name in ((0, "tickets only"), (0.05, "5% long documents")):
        speed, memory = sequence_limits(documents)
        print(f"{name:<20} {speed:>11,} {memory:>14,}")
    print("\na step at both limits, 5% long documents, ms")
    print("token budget  sequences  at the same time  one after another")
    for budget, sequences in ((1_024, 400), (512, 200)):
        together, apart = full_step_ms(budget, sequences, 0.05)
        print(f"{budget:>12,} {sequences:>10} {together:>17.0f} {apart:>18.0f}")


# region move
def break_even_bandwidth(spec: ModelSpec, device: Device, tokens: int) -> float:
    """Below this link speed it is faster to compute the KV again than to move it."""
    return tokens * kv_bytes_per_token(spec) / prefill_seconds(spec, device, tokens)


# endregion


def print_moves() -> None:
    print("\nmove the KV or compute it again? times in ms")
    links = {"10 Gb/s": 1.25e9, "100 Gb/s": 12.5e9, "400 Gb/s": 50e9}
    print(
        f"{'tokens':<8} {'KV MiB':>7} {'compute':>8}",
        *(f"{n:>9}" for n in links),
        end="",
    )
    print("  break-even GB/s")
    for tokens in (1_000, MAX_LEN):
        kv = tokens * kv_bytes_per_token(REF_8B)
        print(
            f"{tokens:<8,} {kv / 2**20:>7.0f} "
            f"{1e3 * prefill_seconds(REF_8B, H100, tokens):>8.0f}",
            *(f"{1e3 * kv / speed:>9.0f}" for speed in links.values()),
            f"{break_even_bandwidth(REF_8B, H100, tokens) / 1e9:>16.1f}",
        )


def main() -> None:
    lengths = [r.output for r in make_requests(1.0, 32)]
    plans = {
        name: slot_plan(lengths, 8, name == "refill") for name in ("static", "refill")
    }
    for name, plan in plans.items():
        end = max(last for _, _, last in plan)
        share = sum(lengths) / (8 * end)
        print(
            f"32 answers in 8 slots, {name:<6}: {end:>5,} steps, "
            f"{share:.0%} of slots busy"
        )
    print()
    print_ladder()
    budgets = print_budgets()
    print_preemption()
    print_moves()
    print_split()
    print_limits()
    results.save("ch20_serving_engine", {"plans": plans, "budgets": budgets})


if __name__ == "__main__":
    main()
