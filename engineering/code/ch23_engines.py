"""Chapter 23: two engines, and a winner that depends on the load."""

from ch23_benchmarking import Engine, goodput, keeps_promise, open_loop, steady
from llmeng import results
from llmeng.serving import (
    OUTPUT,
    PROMPT,
    SHARED_PREFIX,
    Request,
    make_requests,
    percentiles,
)

# Two honest designs: one has a very light scheduler, the other keeps the KV of
# prompts that it saw before, and pays for the lookup in each step.
LIGHT = {"overhead_s": 0.0005}
CACHING = {"overhead_s": 0.003}
LOADS = {  # prompt tokens that the caching engine finds in its memory
    "random tokens": 0,
    "tickets, shared rules": SHARED_PREFIX,
    "one prompt repeated": PROMPT - 1,
}


# region capacity-search
def share_kept(engine: dict, rate: float, seeds: int = 3) -> float:
    """Share of the requests that keep the promise at this rate."""
    kept = []
    for seed in range(seeds):
        requests = make_requests(rate, 3_000, seed)
        open_loop(Engine(**engine), requests)
        kept += [keeps_promise(r) for r in steady(requests)]
    return sum(kept) / len(kept)


def best_rate(engine: dict, target: float = 0.95) -> float:
    """Highest rate, in steps of 0.5, at which `target` of the requests are good."""
    low, high = 0, 128  # half requests per second: low passes, high fails
    while high - low > 1:
        middle = (low + high) // 2
        if share_kept(engine, middle / 2) >= target:
            low = middle
        else:
            high = middle
    return low / 2


# endregion


def even_requests(rate: float, count: int, seed: int = 0) -> list[Request]:
    """The same lengths, but one request at each tick of a clock."""
    lengths = make_requests(rate, count, seed)
    return [Request((i + 1) / rate, r.prompt, r.output) for i, r in enumerate(lengths)]


def print_engines() -> None:
    print("highest rate at which 95% of the requests keep the promise, req/s")
    print(f" {'load':<24}{'light':>8}{'caching':>10}{'ratio':>8}")
    light = best_rate(LIGHT)
    for name, cached in LOADS.items():
        caching = best_rate(CACHING | {"cached": cached})
        print(f" {name:<24}{light:>8.1f}{caching:>10.1f}{caching / light:>8.2f}")


def print_low_load() -> None:
    print("\nthe same two engines with 2 req/s of tickets, medians in ms")
    for name, engine in (
        ("light", LIGHT),
        ("caching", CACHING | {"cached": SHARED_PREFIX}),
    ):
        requests = make_requests(2, 3_000)
        open_loop(Engine(**engine), requests)
        sample = steady(requests)
        [first] = percentiles([r.ttft for r in sample], 50)
        [gap] = percentiles([g for r in sample for g in r.gaps], 50)
        print(f" {name:<9} TTFT {1e3 * first:>5.1f}   ITL {1e3 * gap:.1f}")


def print_arrivals() -> None:
    print("\nshare of good requests, light engine, tickets")
    print(" req/s   Poisson   even gaps   even gaps and equal lengths")
    rows = []
    for rate in (16, 18, 20):
        plans = [make_requests(rate, 3_000), even_requests(rate, 3_000)]
        plans.append([Request(r.arrival, PROMPT, OUTPUT) for r in plans[1]])
        shares = []
        for plan in plans:
            open_loop(Engine(**LIGHT), plan)
            sample = steady(plan)
            shares.append(100 * sum(map(keeps_promise, sample)) / len(sample))
        rows.append((rate, *shares))
        print(f"{rate:>6}{shares[0]:>9.1f}%{shares[1]:>10.1f}%{shares[2]:>18.1f}%")

    scaled = make_requests(20, 3_000, seed=0)
    last = scaled[-1].arrival
    for request in scaled:
        request.arrival *= 150 / last
    open_loop(Engine(**LIGHT), scaled)
    _, share = goodput(steady(scaled))
    print(f"Poisson at target 20: {3_000 / last:.2f} req/s")
    print(f"Same gaps scaled to 150 s: {share:.1%} on time")
    results.save("ch23_engines", {"arrivals": rows, "scaled_percent": 100 * share})


def main() -> None:
    print_engines()
    print_low_load()
    print_arrivals()


if __name__ == "__main__":
    main()
