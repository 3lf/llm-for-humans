"""Chapter 3: the bits of one number, lost updates, and what fits on a device."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from llmeng.cost import H100, RTX_4090, Device, weight_bytes, weight_traffic
from llmeng.specs import GIB, REF_8B
from llmeng.train import load_base, loss_on, make_optimizer, sample_batch, split_corpus


# region format
@dataclass(frozen=True)
class FloatFormat:
    """sign bit + exponent bits + fraction bits, as in IEEE 754."""

    name: str
    exponent: int
    fraction: int

    @property
    def bias(self) -> int:
        return 2 ** (self.exponent - 1) - 1

    def encode(self, value: float) -> tuple[int, int, int]:
        """Fields of the nearest normal number. Zero and infinity are not normal."""
        if value == 0 or not math.isfinite(value):
            raise ValueError(f"{value} is not a normal number")
        sign, size, power = int(value < 0), abs(value), 0
        while size >= 2:
            size, power = size / 2, power + 1
        while size < 1:
            size, power = size * 2, power - 1
        fraction = round((size - 1) * 2**self.fraction)  # the only loss
        if fraction == 2**self.fraction:  # rounded up to the next power of two
            fraction, power = 0, power + 1
        return sign, power + self.bias, fraction

    def decode(self, sign: int, exponent: int, fraction: int) -> float:
        size = 1 + fraction / 2**self.fraction
        return (-1) ** sign * size * 2.0 ** (exponent - self.bias)


# endregion

FP32 = FloatFormat("FP32", 8, 23)
BF16 = FloatFormat("BF16", 8, 7)
FP16 = FloatFormat("FP16", 5, 10)
E4M3 = FloatFormat("FP8 E4M3", 4, 3)
FORMATS = (FP32, BF16, FP16, E4M3)


def bits(fmt: FloatFormat, value: float) -> str:
    sign, exponent, fraction = fmt.encode(value)
    return f"{sign} {exponent:0{fmt.exponent}b} {fraction:0{fmt.fraction}b}"


def round_to(fmt: FloatFormat, value: float) -> float:
    return fmt.decode(*fmt.encode(value))


# region lost-update
def walk(start: float, update: float, steps: int) -> tuple[float, float, int]:
    """Add a small update many times: weight in BF16 against an FP32 master."""
    small = torch.tensor(start, dtype=torch.bfloat16)
    master = torch.tensor(start, dtype=torch.float32)
    first_change = 0
    for step in range(1, steps + 1):
        small += update
        master += update
        if not first_change and master.bfloat16() != torch.tensor(start).bfloat16():
            first_change = step
    return small.item(), master.item(), first_change


# endregion


def lost_share(lr: float, seed: int, steps: int) -> float:
    """Share of the updates of the last AdamW step that a BF16 weight cannot store."""
    model = load_base(seed=seed)
    device = next(model.parameters()).device
    ids, _ = split_corpus()
    optimizer = make_optimizer(model, lr)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        before = [p.detach().clone() for p in model.parameters()]
        batch = sample_batch(ids, batch=4, time=128, rng=rng)
        loss = loss_on(model, *(x.to(device) for x in batch))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    lost = total = 0
    for old, new in zip(before, model.parameters(), strict=True):
        stored = old.bfloat16()
        update = (new.detach() - old).bfloat16()
        lost += (stored + update == stored).sum().item()
        total += old.numel()
    return lost / total


def small_gradients(limit: float) -> float:
    """Share of the gradient values of nokhodi that are smaller than the limit."""
    model = load_base()
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(0)
    batch = sample_batch(split_corpus()[0], batch=32, time=256, rng=rng)
    loss_on(model, *(x.to(device) for x in batch)).backward()
    values = torch.cat([p.grad.flatten() for p in model.parameters()])
    return (values.abs() < limit).float().mean().item()


# region int4
def int4(weights: Tensor) -> tuple[Tensor, float]:
    """Fifteen levels, -7 to 7, and one scale for the whole group."""
    scale = weights.abs().max().item() / 7
    if scale == 0:
        return torch.zeros_like(weights, dtype=torch.int8), 1.0
    return (weights / scale).round().clamp(-7, 7).to(torch.int8), scale


# endregion


def print_group(weights: list[float]) -> None:
    values = torch.tensor(weights)
    codes, scale = int4(values)
    restored = codes * scale
    print("weights  " + " ".join(f"{v:>6.2f}" for v in weights))
    print("codes    " + " ".join(f"{c:>6d}" for c in codes.tolist()))
    print("restored " + " ".join(f"{v:>6.2f}" for v in restored.tolist()))
    error = (restored - values).abs()[:7].mean().item()
    print(f"scale {scale:.2f}, mean error of the first seven {error:.3f}")


# region fit
def fit_report(stored: float, read: float, bits: float, card: Device) -> str:
    """Does it fit, and how long does one read of the weights take?

    stored and read count parameters: an input table is stored but not read.
    """
    size = stored * bits / 8
    if size > card.memory_gib * GIB:
        return f"{size / GIB:>7.1f} GiB  does not fit"
    seconds = read * bits / 8 / card.bandwidth
    return f"{size / GIB:>7.1f} GiB {1e3 * seconds:>7.1f} ms {1 / seconds:>5.0f} tok/s"


# endregion


# One direction, datasheet peaks. Sources: the hardware appendix of the book.
LINKS = {
    "HBM of the GPU": 3_350e9,
    "NVLink 4": 450e9,
    "PCIe 5 x16": 64e9,
    "400 Gb/s network": 50e9,
    "NVMe SSD": 7.45e9,
}


# region transfer
def transfer_seconds(size: float, bandwidth: float, start: float = 0.0) -> float:
    """Start time once for each message, then every byte waits its turn."""
    return start + size / bandwidth


# endregion


def print_formats() -> None:
    print("0.1 in four formats: sign, exponent, fraction")
    for fmt in FORMATS:
        stored = round_to(fmt, 0.1)
        print(f"{fmt.name:<9} {bits(fmt, 0.1):<36} {stored:.10f}")

    print("\nrange and step")
    print("format    largest      step after 1    step after 1,000")
    for name, dtype in (
        ("FP32", torch.float32),
        ("BF16", torch.bfloat16),
        ("FP16", torch.float16),
    ):
        base = torch.tensor([1.0, 1_000.0], dtype=dtype)
        up = torch.nextafter(base, torch.full_like(base, torch.inf)).double()
        one, thousand = (up - base.double()).tolist()
        largest = torch.finfo(dtype).max
        print(f"{name:<9} {largest:<12.4g} {one:<15.7g} {thousand:.7g}")


def print_lost_updates() -> None:
    print("\nweight 0.5, update -0.0002")
    old = torch.tensor(0.5)
    print(f"FP32: {old - 0.0002:.4f}   BF16: {(old - 0.0002).bfloat16():.4f}")
    small, master, first = walk(0.1, 1e-5, 1_000)
    print("weight 0.1, update +0.00001, 1,000 times")
    print(f"BF16 only: {small:.6f}   FP32 master: {master:.6f}   ", end="")
    print(f"first visible change: step {first}")

    print("\nshare of AdamW updates of nokhodi that BF16 loses, three seeds")
    print("                       step 5        step 50")
    for lr in (1e-3, 1e-4, 1e-5):
        cells = []
        for steps in (5, 50):
            shares = [lost_share(lr, seed, steps) for seed in (0, 1, 2)]
            cells.append(f"{min(shares):.0%} to {max(shares):.0%}")
        print(f"learning rate {lr:.0e} {cells[0]:>12} {cells[1]:>14}")
    limit = torch.finfo(torch.float16).tiny
    print(f"gradients of nokhodi below {limit:.0e}: {small_gradients(limit):.0%}")


def print_int4() -> None:
    print("\nINT4 with one scale")
    group = [-0.82, -0.31, 0.05, 0.44, 0.91, -0.12, 0.67, -0.55]
    print_group(group)
    print("the same group, last weight replaced with 4.20")
    print_group([*group[:-1], 4.20])


def print_training_memory() -> None:
    print("\n8B model, 16 bytes for each parameter while it trains")
    total = 0
    for name, size in (("weight BF16", 2), ("gradient BF16", 2), ("master FP32", 4)):
        total += size
        print(f"{name:<18} {REF_8B.params * size / GIB:>6.1f} GiB")
    print(f"{'two moments FP32':<18} {REF_8B.params * 8 / GIB:>6.1f} GiB")
    print(f"{'total':<18} {REF_8B.params * (total + 8) / GIB:>6.1f} GiB")


def print_fit() -> None:
    print("\nweights only, one user, datasheet bandwidth")
    models = (
        ("8B", REF_8B.params, REF_8B.multiplied_params),
        ("13B", 13e9, 13e9),
        ("70B", 70e9, 70e9),
    )
    for name, stored, read in models:
        for width in (16, 4.5):
            for card in (RTX_4090, H100):
                report = fit_report(stored, read, width, card)
                print(f"{name:<4} {width:>4} bit  {card.name:<9} {report}")


def print_roads() -> None:
    print("\nthe weights of the 8B model on five roads of one H100 server")
    for name, bandwidth in LINKS.items():
        seconds = transfer_seconds(weight_bytes(REF_8B), bandwidth)
        print(f"{name:<18}{bandwidth / 1e9:>7,.1f} GB/s {seconds * 1e3:>8,.0f} ms")

    print("\none token of the 8B model on H100")
    read = weight_traffic(REF_8B) / H100.bandwidth
    compute = 2 * REF_8B.multiplied_params / H100.flops
    stored = weight_bytes(REF_8B) / GIB
    print(f"stored {stored:.2f} GiB, read {weight_traffic(REF_8B) / 1e9:.2f} GB")
    print(f"read {1e3 * read:.2f} ms, compute {1e3 * compute:.3f} ms")


def main() -> None:
    print_formats()
    print_lost_updates()
    print_int4()
    print_training_memory()
    print_fit()
    print_roads()


if __name__ == "__main__":
    main()
