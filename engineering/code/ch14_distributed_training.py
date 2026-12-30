"""Chapter 14: collectives, ZeRO and tensor parallelism, simulated in one process."""

import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.func import functional_call

from llmeng import results
from llmeng.cost import H100, Device, forward_flops
from llmeng.data import load_tokenizer, make_tickets
from llmeng.model import GPT, GatedFFN
from llmeng.serving import COMPUTE_EFF
from llmeng.specs import KIB, NOKHODI, REF_8B, ModelSpec
from llmeng.train import loss_on

TINY = NOKHODI.with_(name="tiny", vocab=256, layers=2, d_model=64, heads=2, kv_heads=2)
WINDOW = 2_048  # tokens in one training sequence of the 8B model


# region ring
@dataclass
class Ring:
    """P devices in one process. Each hop copies tensors and counts their bytes."""

    size: int
    sent: int = 0  # bytes that one device sends; all devices send the same
    trace: list[list[list[int]]] = field(default_factory=list)

    def hop(self, outgoing: list[Tensor]) -> list[Tensor]:
        """All devices send to the next device at the same time."""
        self.sent += outgoing[0].nbytes
        return [outgoing[rank - 1].clone() for rank in range(self.size)]

    def reduce_scatter(self, values: list[Tensor]) -> list[Tensor]:
        """Device r ends with one piece: the sum of piece r over all devices."""
        pieces = [list(value.clone().chunk(self.size)) for value in values]
        for step in range(self.size - 1):
            out = [pieces[r][(r - step - 1) % self.size] for r in range(self.size)]
            for r, piece in enumerate(self.hop(out)):
                pieces[r][(r - step - 2) % self.size] += piece
            self.trace.append([torch.cat(p).int().tolist() for p in pieces])
        return [pieces[r][r] for r in range(self.size)]

    # endregion

    # region gather
    def all_gather(self, shards: list[Tensor]) -> list[Tensor]:
        """Device r starts with piece r, and every device ends with all pieces."""
        held = [{r: shard} for r, shard in enumerate(shards)]
        for step in range(self.size - 1):
            out = [held[r][(r - step) % self.size] for r in range(self.size)]
            for r, piece in enumerate(self.hop(out)):
                held[r][(r - step - 1) % self.size] = piece
        return [torch.cat([h[i] for i in range(self.size)]) for h in held]

    def all_reduce(self, values: list[Tensor]) -> list[Tensor]:
        return self.all_gather(self.reduce_scatter(values))

    # endregion


@dataclass
class Adam:
    """AdamW without decay, for one flat vector of weights."""

    m: Tensor
    v: Tensor
    step: int = 0

    @classmethod
    def like(cls, weights: Tensor) -> "Adam":
        return cls(torch.zeros_like(weights), torch.zeros_like(weights))

    def update(self, weights: Tensor, grad: Tensor, lr: float = 1e-2) -> Tensor:
        self.step += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.95 * self.v + 0.05 * grad**2
        m_hat = self.m / (1 - 0.9**self.step)
        v_hat = self.v / (1 - 0.95**self.step)
        return weights - lr * m_hat / (v_hat.sqrt() + 1e-8)


class FlatModel:
    """A GPT whose weights are one flat vector, so that they are easy to cut."""

    def __init__(self, spec: ModelSpec):
        self.model = GPT(spec).double()
        self.names = [name for name, _ in self.model.named_parameters()]
        self.shapes = [p.shape for p in self.model.parameters()]

    def weights(self) -> Tensor:
        return torch.cat([p.detach().flatten() for p in self.model.parameters()])

    def gradient(self, weights: Tensor, tokens: Tensor) -> Tensor:
        """Gradient of the mean loss on these sequences."""
        leaf = weights.clone().requires_grad_()
        parts = leaf.split([shape.numel() for shape in self.shapes])
        named = {
            name: part.view(shape)
            for name, part, shape in zip(self.names, parts, self.shapes, strict=True)
        }

        def run(inputs: Tensor) -> Tensor:
            return functional_call(self.model, named, (inputs,))

        loss_on(run, tokens[:, :-1], tokens[:, 1:]).backward()
        return leaf.grad


# region ddp
def ddp_step(ring: Ring, model, weights, states, batches):
    """Every device holds all weights and all optimizer states."""
    grads = [model.gradient(w, b) for w, b in zip(weights, batches, strict=True)]
    totals = ring.all_reduce(grads)
    return [
        state.update(w, total / ring.size)
        for state, w, total in zip(states, weights, totals, strict=True)
    ]


# endregion


# region zero1
def zero1_step(ring: Ring, model, weights, states, batches):
    """The same all-reduce, but the optimizer runs between its two halves."""
    grads = [model.gradient(w, b) for w, b in zip(weights, batches, strict=True)]
    pieces = ring.reduce_scatter(grads)
    updated = [
        states[r].update(weights[r].chunk(ring.size)[r], pieces[r] / ring.size)
        for r in range(ring.size)
    ]
    return ring.all_gather(updated)


# endregion


# region zero3
def zero3_step(ring: Ring, model, shards, states, batches):
    """Weights exist in full only during use. FSDP does this block by block."""
    forward_weights = ring.all_gather(shards)
    backward_weights = ring.all_gather(shards)  # the first copy was freed
    assert torch.equal(forward_weights[0], backward_weights[0])
    grads = [
        model.gradient(w, b) for w, b in zip(backward_weights, batches, strict=True)
    ]
    pieces = ring.reduce_scatter(grads)
    return [
        states[r].update(shards[r], pieces[r] / ring.size) for r in range(ring.size)
    ]


# endregion


def compare_strategies(size: int = 4, steps: int = 3) -> list[dict]:
    """Train the same tiny model on one device and on `size` devices."""
    torch.manual_seed(0)
    model = FlatModel(TINY)
    start = model.weights()
    usable = len(start) // size * size
    assert usable == len(start), "the flat vector must divide by the device count"
    data = torch.randint(0, TINY.vocab, (steps, size * 2, 33))

    alone, state = start, Adam.like(start)
    for batch in data:
        alone = state.update(alone, model.gradient(alone, batch))

    rows = []
    for name, step in (
        ("DDP", ddp_step),
        ("ZeRO-1", zero1_step),
        ("ZeRO-3", zero3_step),
    ):
        ring = Ring(size)
        copies = [start.clone() for _ in range(size)]
        shards = [piece.clone() for piece in start.chunk(size)]
        held = shards if name == "ZeRO-3" else copies
        states = [Adam.like(w) for w in (copies if name == "DDP" else shards)]
        for batch in data:
            held = step(ring, model, held, states, batch.chunk(size))
        final = torch.cat(held) if name == "ZeRO-3" else held[0]
        rows.append(
            {
                "name": name,
                "difference": (final - alone).abs().max().item(),
                "sent": ring.sent / steps / start.nbytes,
                "weights": held[0].numel() / start.numel(),
                "adam": states[0].m.numel() / start.numel(),
            }
        )
    return rows


# region tensor-parallel
@torch.no_grad()
def tensor_parallel_ffn(ring: Ring, ffn: GatedFFN, x: Tensor) -> Tensor:
    """Each device owns a slice of the hidden width and adds a part of the output."""
    parts = []
    for rank in range(ring.size):
        up = ffn.up.weight.chunk(ring.size, dim=0)[rank]
        gate = ffn.gate.weight.chunk(ring.size, dim=0)[rank]
        down = ffn.down.weight.chunk(ring.size, dim=1)[rank]
        hidden = F.silu(x @ gate.T) * (x @ up.T)
        parts.append((hidden @ down.T).flatten())
    return ring.all_reduce(parts)[0].view_as(x)


# endregion


# region link
@dataclass(frozen=True)
class Link:
    name: str
    bandwidth: float  # bytes per second, one direction
    start_s: float  # time before the first byte moves


def all_reduce_seconds(size_bytes: float, gpus: int, link: Link) -> float:
    """A ring: 2(P-1) hops, and each hop moves one piece of size/P."""
    hops = 2 * (gpus - 1)
    return hops * (link.start_s + size_bytes / gpus / link.bandwidth)


# endregion

NVLINK = Link("NVLink 4", 450e9, 5e-6)
FAST_NET = Link("400 Gb/s", 50e9, 10e-6)
SLOW_NET = Link("25 Gb/s", 3.125e9, 50e-6)


# region step
def train_step_seconds(
    spec: ModelSpec, device: Device, tokens: int, gpus: int, link: Link
) -> tuple[float, float]:
    """(compute, communication) of one step; `tokens` is the whole global batch."""
    flops = 3 * forward_flops(spec, tokens, context=WINDOW // 2)
    compute = flops / gpus / (device.flops * COMPUTE_EFF)
    return compute, all_reduce_seconds(2 * spec.params, gpus, link)


# endregion


def break_even_tokens(device: Device, link: Link) -> float:
    """Tokens for each GPU where the all-reduce takes as long as the compute."""
    return 2 / 3 * device.flops * COMPUTE_EFF / link.bandwidth


def tensor_parallel_seconds(
    spec: ModelSpec, device: Device, tokens: int, gpus: int, link: Link
) -> tuple[float, float]:
    """(compute, communication): each block sums two outputs, and two gradients."""
    compute = 3 * forward_flops(spec, tokens, WINDOW // 2) / gpus
    one = all_reduce_seconds(2 * tokens * spec.d_model, gpus, link)
    return compute / (device.flops * COMPUTE_EFF), 4 * spec.layers * one


def ffn_traffic(spec: ModelSpec, gpus: int, top_k: int = 8) -> dict[str, float]:
    """KiB on all links together for one token in the FFN of one layer, both passes."""
    vector = 2 * spec.d_model / KIB
    away = (gpus - 1) / gpus  # an expert on the same device needs no link
    return {
        "tensor parallel": 2 * 2 * (gpus - 1) * vector,  # 2 all-reduces
        "expert parallel": 4 * top_k * away * vector,  # out and back, two passes
    }


def bubble(stages: int, microbatches: int) -> float:
    """Idle share of a pipeline whose stages need equal time."""
    return (stages - 1) / (stages - 1 + microbatches)


# region straggler
def busy_share(lengths: list[int], gpus: int, tickets: int = 8, steps: int = 500):
    """Mean over slowest: all devices wait for the one with the longest texts."""
    rng = random.Random(0)
    shares = []
    for _ in range(steps):
        loads = [sum(rng.choices(lengths, k=tickets)) for _ in range(gpus)]
        shares.append(sum(loads) / gpus / max(loads))
    return sum(shares) / steps


# endregion


def print_ring() -> None:
    values = [torch.tensor([1, 2, 3, 4]) * 10**rank for rank in range(4)]
    ring = Ring(4)
    totals = ring.all_reduce(values)
    print("all-reduce of four numbers on four devices")
    print(f"{'':<6}" + "".join(f"{'device ' + str(r):>22}" for r in range(4)))
    rows = [("start", [v.tolist() for v in values])]
    rows += [(f"hop {i + 1}", state) for i, state in enumerate(ring.trace)]
    rows.append(("hop 6", [t.tolist() for t in totals]))
    for name, state in rows:
        cells = "".join(f"{' '.join(f'{x:>4}' for x in v):>22}" for v in state)
        print(f"{name:<6}{cells}")
    share = ring.sent / values[0].nbytes
    print(f"each device sent {share:.2f} times the size of its vector")


def print_strategies() -> None:
    print("\n3 steps of a tiny model, 4 devices against 1 device (FP64)")
    print(f"{'':<8} {'max diff':>9} {'sent/step':>10} {'weights':>8} {'Adam':>6}")
    for row in compare_strategies():
        print(
            f"{row['name']:<8} {row['difference']:>9.0e} {row['sent']:>9.2f}x"
            f" {row['weights']:>8.2f} {row['adam']:>6.2f}"
        )


def print_tensor_parallel() -> None:
    torch.manual_seed(0)
    ffn = GatedFFN(NOKHODI).double()
    x = torch.randn(2, 16, NOKHODI.d_model, dtype=torch.float64)
    ring = Ring(4)
    gap = (tensor_parallel_ffn(ring, ffn, x) - ffn(x)).abs().max().item()
    print("\ntensor parallel FFN on 4 devices against 1 device")
    print(f"max diff {gap:.0e}, each device sent {ring.sent / x.nbytes:.2f} times x")
    print("one 8B step on 8 H100, tensor parallel: ms of compute and of network")
    for link in (NVLINK, FAST_NET):
        for windows in (1, 16):
            tokens = windows * WINDOW
            parts = tensor_parallel_seconds(REF_8B, H100, tokens, 8, link)
            compute, network = (1e3 * part for part in parts)
            print(f"{link.name:<9} {tokens:>7,} tokens {compute:>7.0f} {network:>7.0f}")
    print("\nKiB on all links for one token in one FFN, 8 active experts")
    for gpus in (8, 64):
        cells = [
            f"{name} {kib:>5,.0f}" for name, kib in ffn_traffic(REF_8B, gpus).items()
        ]
        print(f"{gpus:>2} GPUs   " + "   ".join(cells))


def print_costs() -> None:
    gradient = 2 * REF_8B.params
    print(f"\nall-reduce of the 8B gradient, {gradient / 1e9:.1f} GB, 8 GPUs")
    for link in (NVLINK, FAST_NET, SLOW_NET):
        seconds = all_reduce_seconds(gradient, 8, link)
        needed = break_even_tokens(H100, link)
        print(
            f"{link.name:<9} {seconds:>6.3f} s   break-even {needed:>7,.0f} tokens/GPU"
        )


def print_scaling() -> dict:
    tokens, curves = 32 * WINDOW, {}
    counts = (1, 2, 4, 8, 16, 32)
    print(f"\nspeedup of data parallel, global batch fixed at {tokens:,} tokens")
    print(f"{'GPUs':<9}" + "".join(f"{n:>7}" for n in counts))
    alone = train_step_seconds(REF_8B, H100, tokens, 1, NVLINK)[0]
    for link in (NVLINK, FAST_NET, SLOW_NET):
        curve = []
        for gpus in counts:
            if link is NVLINK and gpus > 8:  # one server has eight H100
                break
            compute, network = train_step_seconds(REF_8B, H100, tokens, gpus, link)
            curve.append(alone / (compute + network))
        curves[link.name] = curve
        print(f"{link.name:<9}" + "".join(f"{s:>7.1f}" for s in curve))
        mfu = [COMPUTE_EFF * s / n for s, n in zip(curve, counts, strict=False)]
        print(f"{'  MFU':<9}" + "".join(f"{value:>7.0%}" for value in mfu))

    tokenizer = load_tokenizer()
    lengths = [len(tokenizer.encode(t.text)) for t in make_tickets(2_000)]
    print("\nbusy share when each GPU takes 8 tickets of different lengths")
    shares = [f"{n} GPUs {busy_share(lengths, n):.0%}" for n in (2, 8, 64)]
    print("   ".join(shares))
    return {"gpus": counts, "speedup": curves}


def main() -> None:
    print_ring()
    print_strategies()
    print_costs()
    print_tensor_parallel()
    results.save("ch14_distributed_training", {"scaling": print_scaling()})


if __name__ == "__main__":
    main()
