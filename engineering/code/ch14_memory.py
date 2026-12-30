"""Chapter 14: a memory plan for the 8B model, recompute, and failures."""

import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode

from llmeng import results
from llmeng.cost import H100, RTX_4090, Device, train_state_bytes
from llmeng.model import GPT, rope_angles
from llmeng.specs import GIB, KIB, MIB, NOKHODI, REF_8B, ModelSpec

WINDOW = 2_048  # tokens in one training sequence of the 8B model
RESERVE_GIB = 2.0


# region zero-memory
SHARDED = {"DDP": 0, "ZeRO-1": 12, "ZeRO-2": 14, "ZeRO-3": 16}


def state_per_gpu(spec: ModelSpec, stage: str, gpus: int) -> float:
    """Of 16 bytes per parameter, a stage divides some between the devices."""
    shared = SHARDED[stage]
    return train_state_bytes(spec, 16 - shared + shared / gpus)


# endregion


# region recompute
def logits_of(model: GPT, tokens: Tensor, recompute: bool) -> Tensor:
    """The forward pass. With recompute, a block keeps only its input."""
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    angles = rope_angles(model.spec.head_dim, positions)
    x = model.embed(tokens)
    for block in model.blocks:
        if recompute:
            x = checkpoint(block, x, angles, None, use_reentrant=False)
        else:
            x = block(x, angles, None)
    return model.head(model.norm(x))


# endregion


# region saved-bytes
def saved_bytes(spec: ModelSpec, time: int) -> tuple[int, int]:
    """(attention maps, all other tensors) that one block keeps for backward.

    The meta device has shapes and no data, so the 8B model costs no memory.
    """
    with torch.device("meta"):
        model = GPT(spec.with_(layers=1)).to(torch.bfloat16)
        x = torch.empty(1, time, spec.d_model, dtype=torch.bfloat16)
        angles = torch.empty(time, spec.head_dim // 2)
    seen = {p.untyped_storage()._cdata for p in model.parameters()}
    maps, rest, alive = 0, 0, []

    def pack(tensor: Tensor) -> Tensor:
        nonlocal maps, rest
        storage = tensor.untyped_storage()
        if storage._cdata not in seen:
            seen.add(storage._cdata)
            alive.append(storage)  # an id is unique only while the object lives
            if tensor.shape[-2:] == (time, time):
                maps += storage.nbytes()
            else:
                rest += storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model.blocks[0](x.requires_grad_(), angles, None)
    return maps, rest


# endregion


def training_flops(recompute: bool, batch: int = 2, time: int = 128) -> int:
    """FLOPs of one forward and backward pass of the small model."""
    torch.manual_seed(0)
    model = GPT(NOKHODI)
    tokens = torch.randint(0, NOKHODI.vocab, (batch, time + 1))
    with FlopCounterMode(display=False) as counter:
        logits = logits_of(model, tokens[:, :-1], recompute)
        F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten()).backward()
    return counter.get_total_flops()


# region young
def lost_share(interval: float, save: float, mtbf: float) -> float:
    """Share of the time that is lost: saving, plus work repeated after a failure."""
    return save / interval + interval / (2 * mtbf)


def best_interval(save: float, mtbf: float) -> float:
    return math.sqrt(2 * save * mtbf)


# endregion


def simulate_failures(
    interval: float, save: float, mtbf: float, work: float = 2_000.0, seed: int = 0
) -> float:
    """Wall time above the pure work, as a share of the work. Units: hours."""
    rng = random.Random(seed)
    clock, done, next_failure = 0.0, 0.0, rng.expovariate(1 / mtbf)
    while done < work:
        segment = min(interval, work - done) + save
        if clock + segment <= next_failure:
            clock, done = clock + segment, done + segment - save
        else:  # everything since the last checkpoint is gone
            clock = next_failure
            next_failure += rng.expovariate(1 / mtbf)
    return clock / work - 1


# region window-peak
def window_peaks(spec: ModelSpec, recompute: bool) -> tuple[int, int]:
    """Estimate forward and backward bytes for one window with eager loss_on."""
    block = saved_bytes(spec, WINDOW)[1]
    saved = spec.layers * (2 * WINDOW * spec.d_model if recompute else block)
    work = block if recompute else 0
    table = 4 * WINDOW * spec.vocab
    bf16_logits = 2 * WINDOW * spec.vocab  # loss_on keeps the original until return
    forward = bf16_logits + 2 * table  # add FP32 logits and log probabilities
    backward = 3 * table  # log probabilities and both gradients
    return saved + max(forward, work), saved + max(backward, work)


def window_peak(spec: ModelSpec, recompute: bool) -> int:
    return max(window_peaks(spec, recompute))


def windows_that_fit(
    spec: ModelSpec, device: Device, stage: str, gpus: int, recompute: bool
) -> int:
    """How many windows each GPU can process at the same time."""
    used = state_per_gpu(spec, stage, gpus)
    if stage == "ZeRO-3":  # the largest layer in full, with its gradient
        used += 2 * 2 * spec.vocab * spec.d_model
    free = (device.memory_gib - RESERVE_GIB) * GIB - used
    return max(0, int(free // window_peak(spec, recompute)))


# endregion


def print_state() -> None:
    print("state of the 8B model for each GPU (GiB)")
    counts = (2, 4, 8, 16)
    print(f"{'GPUs':<8}" + "".join(f"{n:>8}" for n in counts))
    for stage in SHARDED:
        row = [state_per_gpu(REF_8B, stage, n) / GIB for n in counts]
        print(f"{stage:<8}" + "".join(f"{value:>8.1f}" for value in row))


def print_activations() -> None:
    maps, rest = saved_bytes(REF_8B, WINDOW)
    print(f"\none window of {WINDOW:,} tokens through the 8B model, BF16")
    per_token = rest / WINDOW / KIB
    print(f"one block keeps     {rest / MIB:>6.0f} MiB, {per_token:.0f} KiB per token")
    print(f"attention maps      {maps / MIB:>6.0f} MiB more, without a fused kernel")
    print(f"input of one block  {2 * WINDOW * REF_8B.d_model / MIB:>6.0f} MiB")
    print(f"32 blocks           {32 * rest / GIB:>6.1f} GiB")
    print("estimates in GiB     forward  backward")
    for recompute in (False, True):
        name = "recompute" if recompute else "keep all"
        forward, backward = window_peaks(REF_8B, recompute)
        print(f"{name:<19}{forward / GIB:>9.2f}{backward / GIB:>10.2f}")


def print_recompute() -> None:
    print("\nFLOPs of one step with recompute, against without (small model)")
    plain = training_flops(recompute=False)
    print("predicted: 4 passes / 3 passes = 1.33")
    print(f"measured: {training_flops(recompute=True) / plain:.2f}", end="")
    with set_checkpoint_early_stop(False):
        print(f", without early stop: {training_flops(recompute=True) / plain:.2f}")


def print_plan() -> None:
    print("\nestimated windows of 2,048 tokens per GPU")
    print(f"{'':<14}{'':<8}{'keep all':>9}{'recompute':>11}")
    for device, gpus in ((H100, 2), (H100, 8), (RTX_4090, 8)):
        for stage in ("ZeRO-1", "ZeRO-3"):
            fits = [
                windows_that_fit(REF_8B, device, stage, gpus, r) for r in (False, True)
            ]
            name = f"{gpus} {device.name}"
            print(f"{name:<14}{stage:<8}{fits[0]:>9}{fits[1]:>11}")


def print_failures() -> list[tuple[float, float, float]]:
    save, mtbf = 5 / 60, 24.0
    print("\ncheckpoint interval: save 5 min, one failure each 24 h")
    print(f"{'hours':>6} {'formula':>9} {'simulated':>10}")
    rows = []
    for hours in (0.25, 0.5, 1, 2, 4, 8, 12):
        runs = [simulate_failures(hours, save, mtbf, seed=s) for s in range(20)]
        rows.append((hours, lost_share(hours, save, mtbf), sum(runs) / len(runs)))
        print(f"{hours:>6} {rows[-1][1]:>9.1%} {rows[-1][2]:>10.1%}")
    print(f"best by the formula: {best_interval(save, mtbf):.1f} h")
    llama = 54 * 24 / 419
    minutes = 60 * best_interval(1 / 60, llama)
    print(f"a failure each {llama:.1f} h, save 1 min: every {minutes:.0f} min")
    return rows


def main() -> None:
    print_state()
    print_activations()
    print_recompute()
    print_plan()
    results.save("ch14_memory", {"failures": print_failures()})


if __name__ == "__main__":
    main()
