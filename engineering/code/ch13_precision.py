"""Chapter 13: why FP16 training needs loss scaling and BF16 does not.

One batch of the trained NOKHODI, one backward pass in FP32 as the reference,
then the same pass with every number in FP16 or BF16.
"""

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from llmeng import results
from llmeng.train import load_base, pick_device, sample_batch, split_corpus

FP16_NORMAL, FP16_SMALLEST = 2.0**-14, 2.0**-24


def gradients(model, inputs: Tensor, targets: Tensor, scale: float = 1.0):
    """(weight gradients, logit gradients), both divided by the scale, in FP32."""
    model.zero_grad(set_to_none=True)
    logits = model(inputs)
    logits.retain_grad()
    loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
    (loss * scale).backward()
    weights = torch.cat([p.grad.float().flatten() for p in model.parameters()])
    return weights / scale, logits.grad.float().flatten() / scale


# region scaler
@dataclass
class LossScaler:
    """Multiply the loss before backward; halve after an overflow, grow slowly."""

    scale: float = 2.0**20
    patience: int = 2000  # good steps before the scale doubles
    good: int = 0

    def update(self, gradients_finite: bool) -> bool:
        """Return whether the optimizer may use this step."""
        if not gradients_finite:
            self.scale, self.good = self.scale / 2, 0
            return False
        self.good += 1
        if self.good == self.patience:
            self.scale, self.good = self.scale * 2, 0
        return True


# endregion


def main() -> None:
    model = load_base().train().float()
    rng = torch.Generator().manual_seed(0)
    batch = sample_batch(split_corpus()[0], 32, 256, rng)
    inputs, targets = (t.to(pick_device()) for t in batch)
    reference, logit_ref = gradients(model, inputs, targets)
    size = logit_ref.abs()
    print(f"FP32 gradient of the logits, {targets.numel():,} targets")
    print(f"  median size {size.median().item():.1e}")
    normal, smallest = (size < FP16_NORMAL).float(), (size < FP16_SMALLEST).float()
    print(f"  below the smallest normal FP16 number: {normal.mean():.2%}")
    print(f"  below the smallest FP16 number at all: {smallest.mean():.2%}")

    print("\n          scale  finite  logit gradients lost  cosine to FP32")
    rows = []
    for dtype in (torch.float16, torch.bfloat16):
        low = copy.deepcopy(model).to(dtype)
        for power in (0, 8, 12, 16) if dtype == torch.float16 else (0,):
            weights, logits = gradients(low, inputs, targets, 2.0**power)
            finite = bool(torch.isfinite(weights).all())
            lost = ((logits == 0) & (logit_ref != 0)).float().mean().item()
            cosine = F.cosine_similarity(weights, reference, dim=0).item()
            name = str(dtype).removeprefix("torch.")
            shown = f"{cosine:.4f}" if finite else "-"
            print(f"{name:<9} 2^{power:<5}{str(finite):>6}{lost:>14.2%}{shown:>24}")
            rows.append((name, power, finite, lost, cosine if finite else None))

    print("\nloss scaler on the FP16 copy, starting at 2^20")
    scaler, low = LossScaler(), copy.deepcopy(model).half()
    for _ in range(8):
        weights, _ = gradients(low, inputs, targets, scaler.scale)
        before = scaler.scale
        used = scaler.update(bool(torch.isfinite(weights).all()))
        print(f"  scale 2^{math.log2(before):<4.0f} step used: {used}")
    results.save("ch13_precision", {"rows": rows})


if __name__ == "__main__":
    main()
