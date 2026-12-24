"""Chapter 19: train with rounded weights (QAT), and remove weights (pruning)."""

import torch.nn.functional as F
from torch import Tensor, nn

from ch19_quantization import fake_quantize, linear_layers, quantized_copy
from llmeng import results
from llmeng.model import GPT
from llmeng.train import load_base, split_corpus, train, val_loss

BITS, GROUP, STEPS = 2, 32, 60


# region qat
class RoundedLinear(nn.Linear):
    """The forward pass sees rounded weights; the gradient ignores the rounding."""

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        rounded = fake_quantize(w.detach(), BITS, GROUP)
        return F.linear(x, w + (rounded - w).detach())


def prepare_qat(model: GPT) -> GPT:
    for layer in linear_layers(model).values():
        layer.__class__ = RoundedLinear
    return model


# endregion


def rounded_loss(model: GPT, ids: Tensor) -> float:
    """Validation loss of the weights that we would ship."""
    for layer in linear_layers(model).values():
        layer.__class__ = nn.Linear
    shipped = quantized_copy(model, lambda _n, w: fake_quantize(w, BITS, GROUP))
    return val_loss(shipped, ids)


def continue_training(seed: int, qat: bool) -> tuple[float, float]:
    """More steps from the base model. Returns (FP32 loss, loss after rounding)."""
    train_ids, val_ids = split_corpus()
    model = load_base()
    if qat:
        prepare_qat(model)
    train(model, train_ids, val_ids, STEPS, peak_lr=3e-4, seed=seed, log_every=STEPS)
    after = rounded_loss(model, val_ids)
    return val_loss(model, val_ids), after


# region prune
def prune(w: Tensor, share: float) -> Tensor:
    """Set the smallest weights of a matrix to zero."""
    threshold = w.abs().flatten().kthvalue(max(1, int(share * w.numel()))).values
    return w * (w.abs() > threshold)


def pruned_bits(share: float) -> float:
    """BF16 for each weight that stays, plus one bit that says where it is."""
    return 16 * (1 - share) + 1


# endregion


def main() -> None:
    _, val_ids = split_corpus()
    base = load_base()
    start = val_loss(base, val_ids)
    print(f"base model: loss {start:.3f}; weights with {BITS} bits, group {GROUP}")
    print(f"no more training, then rounding: {rounded_loss(base, val_ids):.3f}")
    print(f"\n{STEPS} more steps, three seeds       FP32 loss      after rounding")
    rows = {}
    for name, qat in (("normal training", False), ("QAT", True)):
        runs = [continue_training(seed, qat) for seed in range(3)]
        rows[name] = runs
        columns = [f"{min(c):.3f} to {max(c):.3f}" for c in zip(*runs, strict=True)]
        print(f"{name:<28} {columns[0]:>15} {columns[1]:>17}", flush=True)

    print("\npruning by size, no more training")
    print("removed   bits per weight   loss increase")
    pruning = []
    for share in (0.1, 0.25, 0.5, 0.75):
        pruned = quantized_copy(base, lambda _n, w, s=share: prune(w, s))
        rise = val_loss(pruned, val_ids) - start
        pruning.append([share, pruned_bits(share), rise])
        print(f"{100 * share:>6.0f}% {pruned_bits(share):>17.1f} {rise:>+15.3f}")
    results.save("ch19_qat", {"start": start, "runs": rows, "pruning": pruning})


if __name__ == "__main__":
    main()
