"""Chapter 15: memory of a fine-tuning run, checked on the small model."""

import torch
import torch.nn.functional as F

from ch14_memory import logits_of
from ch15_lora import ALL_LINEAR, ATTENTION, add_lora
from llmeng import results
from llmeng.cost import (
    H100,
    RTX_4090,
    forward_flops,
    train_state_bytes,
    weight_bytes,
)
from llmeng.model import GPT
from llmeng.serving import COMPUTE_EFF, OUTPUT, PROMPT
from llmeng.specs import GIB, MIB, NOKHODI, REF_8B, ModelSpec
from llmeng.train import pick_device


# region adapter-size
def adapter_params(spec: ModelSpec, rank: int, names: tuple[str, ...]) -> int:
    """rank * (inputs + outputs) for each adapted matrix of each layer."""
    d, q, kv = spec.d_model, spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
    sides = {
        "wq": d + q, "wk": d + kv, "wv": d + kv, "wo": q + d,
        "up": d + spec.d_ff, "gate": d + spec.d_ff, "down": spec.d_ff + d,
    }  # fmt: skip
    return spec.layers * rank * sum(sides[name] for name in names)


# endregion


# region qlora-base
def nf4_base_bytes(spec: ModelSpec) -> float:
    """The blocks in NF4; both embedding tables stay in BF16.

    64 weights share an 8-bit scale, and 256 scales share an FP32 scale.
    """
    bits = 4 + 8 / 64 + 32 / (64 * 256)
    tables = 2 * spec.vocab * spec.d_model
    return (spec.params - tables) * bits / 8 + tables * 2


# endregion


# region activations
def block_values(spec: ModelSpec, eager_context: int = 0) -> int:
    """Numbers that one block keeps for each token until the backward pass."""
    q = spec.heads * spec.head_dim
    attention = 2 * spec.d_model + 4 * q  # x, norm(x), then q, k, v and the output
    scores = spec.heads * eager_context  # FlashAttention does not store them
    ffn = 2 * spec.d_model + 4 * spec.d_ff  # x, norm(x), up, gate, silu, product
    return attention + scores + ffn


def step_peak_bytes(
    spec: ModelSpec, tokens: int, logits: int, recompute: bool, keep_logits: bool = True
) -> int:
    """Estimate peak bytes for one sequence with BF16 blocks and an eager loss."""
    block = 2 * tokens * block_values(spec)
    saved = spec.layers * (2 * tokens * spec.d_model if recompute else block)
    table = 4 * spec.vocab * logits  # one FP32 value per option and position
    retained = table if keep_logits else 0  # sft keeps logits throughout backward
    rebuild = block if recompute else 0
    loss = 3 * table  # log probabilities and two gradients
    return saved + retained + max(loss, rebuild)


# endregion


def held_bytes(model: GPT, batch: int, time: int, recompute: bool) -> int:
    """GPU memory that the graph holds between forward and backward."""
    device = next(model.parameters()).device
    if device.type != "mps" or pick_device().type != "mps":
        raise ValueError("The memory check needs a model on the selected MPS device")
    tokens = torch.ones(batch, time, dtype=torch.long, device=device)
    if not recompute:
        model(tokens[:1, :8])  # warm-up
    before = torch.mps.current_allocated_memory()
    loss = F.cross_entropy(
        logits_of(model, tokens, recompute).flatten(0, 1), tokens.flatten()
    )
    held = torch.mps.current_allocated_memory() - before
    loss.backward()
    return held


def print_adapters() -> None:
    print("adapter of the 8B model")
    print(f"{'layers':<11}{'rank':>5}{'parameters':>14}{'share':>8}", end="")
    print(f"{'train MiB':>11}{'file MiB':>10}")
    for names, label in ((ATTENTION, "attention"), (ALL_LINEAR, "all linear")):
        for rank in (8, 16, 64):
            count = adapter_params(REF_8B, rank, names)
            print(f"{label:<11}{rank:>5}{count:>14,}", end="")
            print(f"{count / REF_8B.params:>8.2%}{16 * count / MIB:>11,.0f}", end="")
            print(f"{2 * count / MIB:>10,.0f}")


def print_check(batch: int = 8, time: int = 512) -> None:
    """The formula for the activations against the allocator of the GPU."""
    device = pick_device()
    if device.type != "mps" or not torch.backends.mps.is_available():
        print("\nMPS is unavailable or inactive. The memory check is skipped.")
        return
    print(f"\nnokhodi, {batch} x {time} tokens, FP32: memory held for backward, MiB")
    print(f"{'':<26}{'predicted':>10}{'measured':>10}{'ratio':>7}")
    torch.manual_seed(0)
    model = GPT(NOKHODI).to(device)
    lora = add_lora(model, 16, ALL_LINEAR)
    for name, candidate in (("full tuning", model), ("LoRA", lora)):
        for recompute in (False, True):
            layer = NOKHODI.d_model if recompute else block_values(NOKHODI, time)
            values = NOKHODI.layers * layer + NOKHODI.vocab
            predicted = 4 * batch * time * values
            measured = held_bytes(candidate, batch, time, recompute)
            label = name + (", recompute" if recompute else "")
            print(
                f"{label:<26}{predicted / MIB:>10,.0f}{measured / MIB:>10,.0f}", end=""
            )
            print(f"{measured / predicted:>7.2f}")


def print_budget(tokens: int = PROMPT + OUTPUT) -> dict:
    state = 16 * adapter_params(REF_8B, 16, ALL_LINEAR)
    bases = {
        "full tuning": (train_state_bytes(REF_8B), 0),
        "LoRA on BF16": (weight_bytes(REF_8B), state),
        "QLoRA": (nf4_base_bytes(REF_8B), state),
    }
    print(f"\nestimated GiB per step, 8B model, {tokens:,} tokens each, r=16")
    sizes = "".join(f"{b:>6}" for b in (1, 2, 4, 8))
    print(f"{'':<14}{'weights':>9}{'adapter':>9}   {'total, batch:':<14}{sizes}")
    saved = {}
    modes = {
        "keep all": (tokens, False),
        "recompute": (tokens, True),
        "+ short head": (OUTPUT, True),  # logits only where the answer is
    }
    for name, (base, adapter) in bases.items():
        for mode, (logits, recompute) in modes.items():
            one = step_peak_bytes(REF_8B, tokens, logits, recompute)
            totals = [(base + adapter + b * one) / GIB for b in (1, 2, 4, 8)]
            saved[f"{name}, {mode}"] = [base / GIB, adapter / GIB, one / GIB]
            print(f"{name:<14}{base / GIB:>9.2f}{adapter / GIB:>9.2f}   ", end="")
            print(f"{mode:<14}" + "".join(f"{total:>6.1f}" for total in totals))
    return saved


def print_time(tickets: int = 3_000, epochs: int = 3) -> None:
    """Forward 2N, backward 2N, and 2N more to rebuild the activations."""
    tokens = tickets * epochs * (PROMPT + OUTPUT)
    flops = 3 * forward_flops(REF_8B, 1, (PROMPT + OUTPUT) // 2) * tokens
    print(f"\n{tickets:,} tickets, {epochs} epochs: {tokens / 1e6:.1f}M tokens")
    for device in (RTX_4090, H100):
        hours = flops / (device.flops * COMPUTE_EFF) / 3_600
        print(f"{device.name:<10} {hours:.1f} hours at {COMPUTE_EFF:.0%} of the peak")


def main() -> None:
    print_adapters()
    print_check()
    results.save("ch15_memory", print_budget())
    print_time()


if __name__ == "__main__":
    main()
