"""Chapter 19: round the weights of nokhodi and measure what the model loses."""

import copy
from collections.abc import Callable

import torch
from torch import Tensor, nn

from llmeng import results
from llmeng.cost import (
    H100,
    RTX_4090,
    bits_per_weight,
    checkpoint_gib,
    max_sequences,
    mean_bits,
)
from llmeng.model import GPT
from llmeng.specs import REF_8B
from llmeng.train import load_base, sample_batch, split_corpus, val_loss

Quantizer = Callable[[str, Tensor], Tensor]
SEEDS, BITS = (0, 1, 2), (8, 6, 4, 3, 2)


# region fake-quantize
def fake_quantize(w: Tensor, bits: int, group: int) -> Tensor:
    """Round each group of weights to 2**bits levels and return the real values."""
    blocks = w.reshape(-1, group)
    if blocks.dtype == torch.float16:
        blocks = blocks.float()  # The minimum scale is too small for FP16.
    low = blocks.amin(1, keepdim=True).clamp(max=0)
    high = blocks.amax(1, keepdim=True).clamp(min=0)
    scale = ((high - low) / (2**bits - 1)).clamp(min=1e-9)
    zero = (-low / scale).round()
    codes = (blocks / scale + zero).round().clamp(0, 2**bits - 1)
    return ((codes - zero) * scale).reshape(w.shape).to(w.dtype)


# endregion


def symmetric_steps(weights: Tensor, bits: int = 4) -> tuple[float, Tensor]:
    """The step of a grid around zero, and the code of each weight."""
    top = 2 ** (bits - 1) - 1
    step = weights.abs().max().item() / top
    if step == 0:
        return 1.0, torch.zeros_like(weights)
    return step, (weights / step).round()


def linear_layers(model: GPT) -> dict[str, nn.Linear]:
    """Every matrix inside the blocks. The embedding table stays as it is."""
    return {n: m for n, m in model.blocks.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def input_moments(model: GPT, ids: Tensor, seed: int) -> dict[str, Tensor]:
    """H = mean of x x^T over the inputs x of each layer, in float64 on the CPU."""
    moments, hooks = {}, []
    for name, layer in linear_layers(model).items():

        def record(_module, args, name=name):
            x = args[0].flatten(0, 1).cpu().double()
            moments[name] = x.T @ x / len(x)

        hooks.append(layer.register_forward_pre_hook(record))
    tokens, _ = sample_batch(ids, 32, 256, torch.Generator().manual_seed(seed))
    model(tokens.to(next(model.parameters()).device))
    for hook in hooks:
        hook.remove()
    return moments


def output_error(w: Tensor, rounded: Tensor, moment: Tensor) -> float:
    """||(Q - W) x||^2 / ||W x||^2, averaged over the inputs behind the moment."""

    def energy(m: Tensor) -> float:
        return ((m @ moment) * m).sum().item()

    return energy((rounded - w).double()) / energy(w.double())


# region gptq
def gptq(w: Tensor, moment: Tensor, bits: int, group: int) -> Tensor:
    """Round column by column; later columns absorb the error of earlier ones."""
    w, size = w.double().clone(), w.shape[1]
    damped = moment + 0.01 * moment.diagonal().mean() * torch.eye(size)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    factor = torch.linalg.cholesky(inverse, upper=True)
    rounded = torch.empty_like(w)
    for j in range(size):
        if j % group == 0:  # the grid of a group is fixed when we reach it
            block = w[:, j : j + group]
            low, high = block.amin(1).clamp(max=0), block.amax(1).clamp(min=0)
            scale = ((high - low) / (2**bits - 1)).clamp(min=1e-9)
            zero = (-low / scale).round()
        codes = (w[:, j] / scale + zero).round().clamp(0, 2**bits - 1)
        rounded[:, j] = (codes - zero) * scale
        error = (w[:, j] - rounded[:, j]) / factor[j, j]
        w[:, j:] -= torch.outer(error, factor[j, j:])
    return rounded.float()


# endregion


# region awq
def awq(w: Tensor, moment: Tensor, bits: int, group: int) -> Tensor:
    """Enlarge the columns with large inputs, round, then divide them back."""
    size = moment.diagonal().sqrt().float().clamp(min=1e-6)
    candidates = []
    for power in torch.linspace(0, 1, 11):
        s = (size / size.log().mean().exp()) ** power
        candidates.append(fake_quantize(w * s, bits, group) / s)
    return min(candidates, key=lambda q: output_error(w, q, moment))


# endregion


def quantized_copy(model: GPT, quantizer: Quantizer) -> GPT:
    clone = copy.deepcopy(model)
    for name, layer in linear_layers(clone).items():
        weight = layer.weight.data
        layer.weight.data = quantizer(name, weight.cpu()).to(weight)
    return clone


def print_outlier() -> dict:
    plain = torch.tensor([-0.82, -0.31, 0.05, 0.12, 0.27, 0.44, 0.58, 0.91])
    outlier = plain.clone()
    outlier[-1] = 7.5
    print("eight weights, INT4, one step for all")
    record = {}
    for name, weights in (("normal", plain), ("outlier", outlier)):
        step, codes = symmetric_steps(weights)
        error = (codes * step - weights)[:7].abs().mean().item()
        levels = len(set(codes[:7].tolist()))
        print(f"{name:<8} step {step:.3f}  codes {[int(c) for c in codes]}")
        print(f"         first seven: {levels} levels, mean error {error:.3f}")
        record[name] = {"weights": weights.tolist(), "step": step}
    return record


def print_one_layer(model: GPT, calibration: dict, unseen: dict) -> None:
    name, bits, group = "2.ffn.up", 4, 32
    w, moment = linear_layers(model)[name].weight.data.cpu(), calibration[name]
    print(f"\none layer ({name}, {w.shape[0]} x {w.shape[1]}), INT4, group {group}")
    print("method   weight error   output error on unseen text")
    methods = {
        "plain": fake_quantize(w, bits, group),
        "GPTQ": gptq(w, moment, bits, group),
        "AWQ": awq(w, moment, bits, group),
    }
    for method, q in methods.items():
        weight_error = ((q - w).norm() / w.norm()).item() ** 2
        error = output_error(w, q, unseen[name])
        print(f"{method:<6} {100 * weight_error:>12.2f}% {100 * error:>20.3f}%")


def loss_rises(model: GPT, calibration: dict, ids: Tensor) -> tuple[float, list]:
    """Loss in FP32, then for each width the increase with five ways of rounding."""
    base, rows = val_loss(model, ids), []
    for bits in BITS:
        quantizers = [
            lambda n, w, b=bits: fake_quantize(w, b, w.numel()),
            lambda n, w, b=bits: fake_quantize(w, b, w.shape[1]),
            lambda n, w, b=bits: fake_quantize(w, b, 32),
            lambda n, w, b=bits: gptq(w, calibration[n], b, 32),
            lambda n, w, b=bits: awq(w, calibration[n], b, 32),
        ]
        rows.append(
            [val_loss(quantized_copy(model, q), ids) - base for q in quantizers]
        )
    return base, rows


def main() -> None:
    record = {"eight": print_outlier()}
    train_ids, val_ids = split_corpus()
    runs = []
    for seed in SEEDS:
        model = load_base(seed=seed)
        calibration = input_moments(model, train_ids, seed=5)
        if seed == 0:
            unseen = input_moments(model, val_ids, seed=6)
            print_one_layer(model, calibration, unseen)
        runs.append(loss_rises(model, calibration, val_ids))

    bases = ", ".join(f"{base:.2f}" for base, _ in runs)
    print(f"\nthree nokhodi models, validation loss {bases} in FP32")
    print("mean increase after rounding; last three columns with groups of 32")
    print("bits   one scale   per row     plain      GPTQ       AWQ")
    rises = torch.tensor([rows for _, rows in runs])  # [seed, bits, method]
    for bits, row in zip(BITS, rises.mean(0).tolist(), strict=True):
        print(f"{bits:>4} " + " ".join(f"{r:>+10.3f}" for r in row))
    print("lowest and highest of the three models with 2 bits")
    for name, method in (("plain", 2), ("GPTQ", 3), ("AWQ", 4)):
        values = rises[:, -1, method]
        print(f"{name:<6} {values.min().item():+.3f} to {values.max().item():+.3f}")
    record |= {"bits": BITS, "rises": rises.tolist()}
    results.save("ch19_quantization", record)

    print("\n8B checkpoint, tables in BF16 (GiB)")
    print("bits group  bits/weight  tables  codes  scales  total")
    for bits, group in ((8, 128), (4, 128), (4, 32), (3, 32)):
        part = checkpoint_gib(REF_8B, bits, group)
        numbers = "  ".join(f"{value:>5.2f}" for value in part.values())
        print(
            f"{bits:>4} {group:>5} {bits_per_weight(bits, group):>12.2f}"
            f"   {numbers}   {sum(part.values()):>5.2f}"
        )
    print("\nsequences next to the weights: BF16 -> INT4 with group 32")
    small_bits = mean_bits(REF_8B, 4, 32)
    for card in (RTX_4090, H100):
        for context in (1_200, 8_192):
            before = max_sequences(REF_8B, card, context)
            after = max_sequences(REF_8B, card, context, weight_bits=small_bits)
            print(f"{card.name:<9} {context:>6,} tokens  {before:>4} -> {after:>4}")


if __name__ == "__main__":
    main()
