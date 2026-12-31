"""Chapter 22: fit, speed, offload, many cards, and money, for real devices.

Datasheet values and prices were read on 23 December 2026. The hardware appendix of
the book has the sources.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ch20_serving_engine import Policy, good_share, serve
from llmeng import results
from llmeng.cost import (
    H100,
    M4_PRO_BANDWIDTH,
    RTX_4090,
    Device,
    kv_bytes_per_token,
    max_sequences,
    step_time,
    weight_bytes,
    weight_traffic,
)
from llmeng.serving import (
    EFFICIENCY,
    OUTPUT,
    PROMPT,
    SHARED_PREFIX,
    Request,
    decode_seconds,
    make_requests,
    percentiles,
    prefill_seconds,
    simulate,
)
from llmeng.specs import GIB, REF_8B

UNKNOWN = math.inf  # the vendor prints no BF16 peak

RTX_5090 = Device("RTX 5090", 32, 1_792e9, 209.5e12)
H200 = Device("H200 SXM", 141, 4_800e9, 989e12)
B200 = Device("B200 SXM", 180, 8_000e9, 2_250e12)
RUBIN = Device("Rubin", 288, 19_200e9, 4_000e12)
MI355X = Device("MI355X", 288, 8_000e9, 2_500e12)
SPARK = Device("DGX Spark", 128, 273e9, 125e12)  # 1 PF sparse FP4 / 2 / 4
M4_PRO = Device("M4 Pro 48", 48, M4_PRO_BANDWIDTH, UNKNOWN)
M5_MAX = Device("M5 Max 128", 128, 614e9, UNKNOWN)
M5_ULTRA = Device("M5 Ultra 512", 512, 1_200e9, UNKNOWN)
DISCRETE = (RTX_4090, RTX_5090, H100, H200, B200, MI355X, RUBIN)
UNIFIED = (SPARK, M4_PRO, M5_MAX, M5_ULTRA)

TICKET = PROMPT + OUTPUT


def usable(device: Device) -> Device:
    """macOS gives about three quarters to the GPU. On DGX Spark, 8 GiB for Linux."""
    memory = device.memory_gib
    if device is SPARK:
        memory -= 8
    elif device in UNIFIED:
        memory *= 0.75
    return replace(device, memory_gib=memory)


# region full-read
def full_read_ms(device: Device) -> float:
    """Time for one full read at the specified bandwidth."""
    return 1e3 * device.memory_gib * GIB / device.bandwidth


# endregion


# region row
def serving_row(device: Device, users: int, weight_bits: float) -> str:
    """One pair of device and number of users: the step, and who gets what."""
    step = step_time(
        REF_8B,
        device,
        batch=users,
        new_tokens=1,
        context=PROMPT + OUTPUT // 2,
        weight_bits=weight_bits,
        **EFFICIENCY,
    )
    each = 1 / step.seconds
    return (
        f"{device.name:<13}{weight_bits:>5}{users:>7}{step.seconds * 1e3:>9.1f}"
        f"{each:>10.0f}{users * each:>9,.0f}"
    )


# endregion


# llama.cpp on DGX Spark, build 7941, tg32 (URL in the chapter): GB for one token,
# tokens/s. The bytes are the sum over the tensors of each GGUF file: all dense
# weights, the active share of the experts, and no input table (one row is read).
SPARK_RUNS = (
    ("Qwen2.5-Coder-7B Q8", 7.51, 29.43),
    ("gemma-3-4b Q4", 2.52, 81.05),  # one table for input and output
    ("Qwen3-Coder-30B-A3B Q8", 3.27, 61.06),
    ("gpt-oss-20b MXFP4", 2.57, 83.43),
    ("gpt-oss-120b MXFP4", 3.59, 58.72),
)
GPT_OSS_EXPERTS = 1.91  # GB for one token of gpt-oss-120b; the rest is 8-bit


# region offload
DDR5, PCIE4 = 80e9, 32e9  # bytes per second, one direction


def offload_ms(size: float, device: Device, mode: str, reserve: float = 2.0) -> float:
    """One token of a dense model whose weights do not all fit on the card."""
    inside = min(size, (device.memory_gib - reserve) * GIB)
    outside = size - inside
    slow = DDR5 if mode == "compute on CPU" else PCIE4
    return 1e3 * (inside / device.bandwidth + outside / slow)


# endregion


# region tensor-parallel
def split_ms(devices: int, start_us: float, card: Device = RTX_4090) -> float:
    """One token, weights split over the cards, two all-reduce for each layer."""
    read = weight_traffic(REF_8B) / devices / card.bandwidth
    messages = 2 * REF_8B.layers * math.log2(devices)
    payload = REF_8B.d_model * 2 / PCIE4
    return 1e3 * (read + messages * (start_us * 1e-6 + payload))


# endregion


# region expert-load
def expert_load(tokens: int, skew: float, rng: torch.Generator) -> Tensor:
    """Tokens for each of 256 experts; each token goes to 8 different experts."""
    popularity = torch.arange(1.0, 257.0) ** -skew
    chosen = torch.multinomial(popularity.expand(tokens, -1), 8, generator=rng)
    return chosen.flatten().bincount(minlength=256).double()


def busiest_card(tokens: int, skew: float, copies: int, cards: int = 64) -> float:
    """Load of the busiest card over the mean load, mean of 50 steps.

    The placement comes from an old log. The steps that we measure are new.
    """
    rng = torch.Generator().manual_seed(0)
    log, places = expert_load(20_000, skew, rng), torch.ones(256)
    for _ in range(copies):  # one more copy for the busiest expert
        places[(log / places).argmax()] += 1
    planned, placed = torch.zeros(cards), torch.zeros(cards, 256)
    for expert in (log / places).argsort(descending=True).tolist():
        for _ in range(int(places[expert])):
            card = planned.argmin()
            planned[card] += log[expert] / places[expert]
            placed[card, expert] += 1 / places[expert]
    steps = [placed.double() @ expert_load(tokens, skew, rng) for _ in range(50)]
    return sum((load.max() / load.mean()).item() for load in steps) / len(steps)


# endregion


def pair_capacity(card: Device) -> tuple[int, int]:
    """Tickets on two cards: two copies of the model, or one model in two halves."""
    joined = replace(card, memory_gib=2 * card.memory_gib)
    copies = 2 * max_sequences(REF_8B, card, TICKET)
    return copies, max_sequences(REF_8B, joined, TICKET, reserve_gib=4)


SEEDS = (0, 1, 2)


def sample_tickets(
    device: Device, rate: float, seed: int, policy: Policy | None = None
) -> list[Request]:
    """Use the same warmup and sample size for both engines."""
    requests = make_requests(rate, count=10_500, seed=seed)
    if policy is None:
        simulate(REF_8B, device, requests)
    else:
        serve(REF_8B, device, requests, policy)
    return requests[500:]


# region best-rate
def meets_target(device: Device, rate: float, seed: int = 0) -> bool:
    """Check the two 95th percentiles separately."""
    requests = sample_tickets(device, rate, seed)
    (ttft,) = percentiles([r.ttft for r in requests], 95)
    means = [sum(gaps) / len(gaps) for r in requests if (gaps := r.gaps)]
    (tpot,) = percentiles(means, 95)
    return ttft <= 1.0 and tpot <= 0.040


def best_rate(device: Device) -> float:
    """Best rate in this search. A higher rate outside the search can also pass."""
    low, high = 0, 1_000  # tenths
    while high - low > 1:
        middle = (low + high) // 2
        if all(meets_target(device, middle / 10, seed) for seed in SEEDS):
            low = middle
        else:
            high = middle
    return low / 10


# endregion


# region chunked-rate
def chunked_shares(device: Device, rate: float, policy: Policy) -> tuple[float, ...]:
    """Compare the first 2,500 tickets of seed 0 with all three full samples."""
    first = sample_tickets(device, rate, SEEDS[0], policy)
    shares = [good_share(first)]
    for seed in SEEDS[1:]:
        shares.append(good_share(sample_tickets(device, rate, seed, policy)))
    return good_share(first[:2_500]), *shares


# endregion


def night_rate(device: Device, new_prompt: int = PROMPT) -> float:
    """Tickets per second with a full batch and no promise about delay."""
    users = max_sequences(REF_8B, device, TICKET)
    prefill = prefill_seconds(REF_8B, device, new_prompt)
    step = decode_seconds(REF_8B, device, users, PROMPT + OUTPUT // 2)
    return 1 / (prefill + OUTPUT * step / users)


RENT = {  # USD per hour, one card, Runpod Secure Cloud
    "RTX 4090": 0.89,
    "RTX 5090": 1.39,
    "H100 SXM": 4.39,
    "H200 SXM": 5.29,
    "B200 SXM": 8.99,
}
API = {  # USD per million tokens (input, output), Llama 3.1 8B on OpenRouter
    "DeepInfra": (0.02, 0.04),
    "Groq": (0.05, 0.08),
    "Amazon Bedrock": (0.22, 0.22),
}


def api_dollars(price: tuple[float, float], tickets: int = 1_000) -> float:
    return tickets * (PROMPT * price[0] + OUTPUT * price[1]) / 1e6


# region own
@dataclass(frozen=True)
class Purchase:
    """Money that you pay once, and money that you pay while it stands there."""

    name: str
    price: float
    resale: float
    months: int
    kilowatts: float
    monthly: float  # rack space and support
    rent: float  # USD per hour for the same card

    def fixed(self) -> float:
        return (self.price - self.resale) / self.months + self.monthly

    def owned(self, hours_per_day: float, kwh: float = 0.15) -> float:
        """USD per month."""
        return self.fixed() + 30 * hours_per_day * self.kilowatts * kwh

    def break_even(self, kwh: float = 0.15) -> float:
        """Hours per day until the costs match. Return infinity for no savings."""
        savings = self.rent - self.kilowatts * kwh
        if savings <= 0:
            return math.inf
        return self.fixed() / (30 * savings)


# endregion

PURCHASES = (
    # card 7,289 + 2,500 for the rest of the PC (assumed); half of the card returns
    Purchase("PC with RTX 5090", 9_789, 3_600, 24, 0.75, 0, RENT["RTX 5090"]),
    # one eighth of a new node of 285,000 with 10.2 kW x 1.3 for cooling
    Purchase("H100, 1/8 node", 35_625, 10_000, 36, 1.66, 313, RENT["H100 SXM"]),
)


def print_serving() -> None:
    print("8B model, one ticket (1,100 tokens of context), 50% / 70% of the peaks")
    print(
        f"{'device':<13}{'bits':>5}{'users':>7}{'step ms':>9}{'each':>10}{'total':>9}"
    )
    for device in (M4_PRO, SPARK, M5_MAX, RTX_4090, RTX_5090, H100):
        real = usable(device)
        print(serving_row(real, 1, 16))
        if device.flops == UNKNOWN:
            continue
        print(serving_row(real, 32, 16))
        print(serving_row(real, max_sequences(REF_8B, real, TICKET), 16))
        if device is RTX_4090:
            print(serving_row(real, max_sequences(REF_8B, real, TICKET, 4.5), 4.5))


def print_reads() -> None:
    print("\ntime to read the full memory once, datasheet")
    for device in DISCRETE + UNIFIED:
        print(f"{device.name:<13}{full_read_ms(device):>7.1f} ms")

    print("\nprompt of 1,000 tokens (50% of the BF16 peak)")
    for device in (SPARK, RTX_4090, RTX_5090, H100, B200):
        seconds = prefill_seconds(REF_8B, device, PROMPT)
        print(f"{device.name:<13}{seconds * 1e3:>7.0f} ms")


def print_offload() -> None:
    dense = 70e9 * 4.5 / 8
    print(f"\ndense 70B at 4.5 bit: {dense / GIB:.1f} GiB, one user, datasheet")
    for mode in ("compute on CPU", "copy over PCIe"):
        ms = offload_ms(dense, RTX_4090, mode)
        print(f"RTX 4090, {mode:<17}{ms:>6.0f} ms {1e3 / ms:>6.1f} tok/s")
    for device in (SPARK, M5_MAX, H100):
        ms = 1e3 * dense / device.bandwidth
        print(f"{device.name:<27}{ms:>6.0f} ms {1e3 / ms:>6.1f} tok/s")


def print_spark() -> None:
    print("\nDGX Spark, one user: ceiling of the datasheet against llama.cpp")
    print("model                     GB/token  ceiling  measured  ratio")
    for name, read_gb, measured in SPARK_RUNS:
        ceiling = SPARK.bandwidth / (read_gb * 1e9)
        print(
            f"{name:<26}{read_gb:>8.2f}{ceiling:>9.0f}{measured:>10.1f}"
            f"{measured / ceiling:>7.2f}"
        )
    on_card = SPARK_RUNS[-1][1] - GPT_OSS_EXPERTS
    seconds = GPT_OSS_EXPERTS * 1e9 / DDR5 + on_card * 1e9 / RTX_4090.bandwidth
    print(f"gpt-oss-120b with all experts in DDR5: {1 / seconds:.0f} tok/s ceiling")


def print_split() -> None:
    print("\n8B split over RTX 4090 cards: ms for one token")
    print("start of a message      1 card  2 cards  4 cards  8 cards")
    for start in (10, 50, 300):
        cells = "".join(f"{split_ms(n, start):>9.1f}" for n in (1, 2, 4, 8))
        print(f"{start:>5} us             {cells}")
    gain = split_ms(1, 0) - weight_traffic(REF_8B) / 2 / RTX_4090.bandwidth * 1e3
    print(f"two cards win below {1e3 * gain / (2 * REF_8B.layers):.0f} us")
    for card in (RTX_4090, H100):
        copies, split = pair_capacity(card)
        print(f"two {card.name}: {copies} tickets as copies, {split} as one model")


def print_expert_load() -> None:
    print("\nMoE layer on 64 cards: load of the busiest card / mean load")
    print("tokens per step     128   1,024   8,192")
    for name, skew, copies in (
        ("equal experts", 0.0, 0),
        ("hot experts", 0.5, 0),
        ("32 copies", 0.5, 32),
    ):
        cells = [busiest_card(tokens, skew, copies) for tokens in (128, 1_024, 8_192)]
        print(f"{name:<15}" + "".join(f"{x:>8.2f}" for x in cells))


def print_replica_start() -> None:
    print("\nstart of a new replica: 15 GiB of weights")
    for name, speed in (("1 Gb/s", 0.125e9), ("10 Gb/s", 1.25e9), ("SSD", 7e9)):
        print(f"{name:<8}{weight_bytes(REF_8B) / speed:>6.0f} s")


def print_rented() -> dict[str, dict]:
    print("\nUSD per 1,000 inputs at each rate on a rented card")
    print("              with the promise      no promise")
    print("card         tickets/s      USD  tickets/s     USD")
    own = {}
    for card in (RTX_4090, RTX_5090, H100, H200, B200):
        rates = (best_rate(card), night_rate(card))
        prices = [1_000 * RENT[card.name] / (3_600 * rate) for rate in rates]
        own[card.name] = {"rates": rates, "dollars": prices}
        print(
            f"{card.name:<13}{rates[0]:>9.1f}{prices[0]:>9.3f}"
            f"{rates[1]:>11.1f}{prices[1]:>8.3f}"
        )
    cached = night_rate(H100, PROMPT - SHARED_PREFIX)
    dollars = 1_000 * RENT["H100 SXM"] / (3_600 * cached)
    print(f"H100, prefix in the cache, no promise: {cached:.1f}/s, {dollars:.3f} USD")
    return own


def print_chunked() -> None:
    print("\nBoth limits, no prefix cache. USD per 1,000 inputs.")
    print("overlap card     budget rate   first  seed 0  seed 1  seed 2    USD")
    for card, budget, overlap, rate in (
        (RTX_4090, 192, True, 3.0),
        (RTX_4090, 192, False, 0.8),
        (H100, 1_024, True, 24.0),
        (H100, 1_024, True, 26.8),
        (H100, 1_024, False, 14.0),
    ):
        policy = Policy(token_budget=budget, overlap=overlap)
        shares = chunked_shares(card, rate, policy)
        columns = "".join(f"{share:>8.2%}" for share in shares)
        dollars = 1_000 * RENT[card.name] / (3_600 * rate)
        print(
            f"{'yes' if overlap else 'no':<8}{card.name:<8}{budget:>7,}{rate:>5.1f}"
            f"{columns}{dollars:>7.3f}"
        )


def print_api(h100_rate: float) -> None:
    print("\nAPI against one rented H100 (day and night)")
    month = 720 * RENT["H100 SXM"]
    capacity = h100_rate * 720 * 3_600
    print(
        f"rent {month:,.0f} USD, {capacity / 1e6:.0f} M tickets per month "
        f"at {h100_rate:.1f}/s"
    )
    for name, price in API.items():
        thousand = api_dollars(price)
        equal = 1_000 * month / thousand
        print(
            f"{name:<15} {thousand:.3f} USD for 1,000 tickets, "
            f"equal at {equal / 1e6:>4.0f} M ({equal / capacity:.0%} full)"
        )


def print_shop(b200_rate: float) -> None:
    shop = 15 * 720 * 3_600  # chapter 5: 15 per second on average, 50 at the peak
    print(
        f"\nthe shop: {shop / 1e6:.1f} M tickets per month, peak 50/s, one spare card"
    )
    b200s = math.ceil(50 / b200_rate) + 1
    print(f"four rented H100    {4 * 720 * RENT['H100 SXM']:>7,.0f} USD per month")
    print(f"four bought H100    {4 * PURCHASES[1].owned(24):>7,.0f}")
    print(f"{b200s} rented B200       {b200s * 720 * RENT['B200 SXM']:>7,.0f}")
    for name, price in API.items():
        print(f"API {name:<15} {api_dollars(price, shop):>7,.0f}")


def print_purchases() -> None:
    print("\nbuy or rent: USD per month")
    print("machine            fixed   8 h/day  24 h/day  rent 24 h   equal at")
    for item in PURCHASES:
        print(
            f"{item.name:<17}{item.fixed():>7,.0f}{item.owned(8):>10,.0f}"
            f"{item.owned(24):>10,.0f}{item.rent * 720:>11,.0f}"
            f"{item.break_even():>8.1f} h/day"
        )

    node = PURCHASES[1]
    worthless, cheaper = replace(node, resale=0), replace(node, rent=node.rent / 2)
    print(f"H100 with resale 0:       equal at {worthless.break_even():.1f} h/day")
    print(f"H100 with half the rent:  equal at {cheaper.break_even():.1f} h/day")


def print_energy() -> None:
    print("\nenergy at 700 W on H100, output tokens only")
    for users in (1, 64):
        step = decode_seconds(REF_8B, H100, users, PROMPT + OUTPUT // 2)
        joules = 700 * step / users
        cents = 100 * joules * 1e6 / 3.6e6 * 0.15
        print(f"batch {users:>2}: {joules:.2f} J/token, {cents:.1f} cents per 1M")
    print(f"KV of one ticket: {TICKET * kv_bytes_per_token(REF_8B) / GIB:.3f} GiB")


def main() -> None:
    print_serving()
    print_reads()
    print_offload()
    print_spark()
    print_split()
    print_expert_load()
    print_replica_start()
    own = print_rented()
    print_chunked()
    print_api(own["H100 SXM"]["rates"][0])
    print_shop(own["B200 SXM"]["rates"][0])
    print_purchases()
    print_energy()
    results.save("ch22_hardware", {"own": own})


if __name__ == "__main__":
    main()
