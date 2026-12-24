"""Chapter 2: which differences between two training runs are real?"""

import math
from collections import Counter
from collections.abc import Sequence

import torch

from ch02_overfitting import fit
from llmeng.evaluate import low_high
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import pick_device, split_corpus, val_loss

STEPS, SEEDS = 120, (0, 1, 2, 3, 4)
OPTIMIZERS = {
    "SGD, rate 0.1": lambda p: torch.optim.SGD(p, lr=0.1),
    "AdamW, decay 0.01": lambda p: torch.optim.AdamW(p, lr=1e-3),
    "AdamW, decay 0.1": lambda p: torch.optim.AdamW(p, lr=1e-3, weight_decay=0.1),
}


def run(make_optimizer, seed: int, clip: float = math.inf) -> tuple[float, float]:
    """Held-out loss, and the largest gradient after the first 20 steps.

    The seed sets the first weights and the order of the text.
    """
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    train_ids, val_ids = split_corpus()
    model = GPT(NOKHODI).to(pick_device())
    optimizer, sizes = make_optimizer(model.parameters()), []

    def measure_and_clip(*_) -> None:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        sizes.append(norm.item())

    optimizer.register_step_pre_hook(measure_and_clip)
    fit(model, optimizer, train_ids, STEPS, rng)
    return val_loss(model, val_ids, time=128), max(sizes[20:])


def count_loss() -> float:
    """Held-out loss of a model that only knows how frequent each token is."""
    train_ids, val_ids = (ids.tolist() for ids in split_corpus())
    counts, total = Counter(train_ids), len(train_ids) + NOKHODI.vocab
    return -sum(math.log((counts[i] + 1) / total) for i in val_ids) / len(val_ids)


def print_row(name: str, losses: Sequence[float]) -> None:
    row = " ".join(f"{loss:>6.2f}" for loss in losses)
    print(f"{name:<20} {row}    {low_high(losses)}")


def main() -> None:
    print(f"token frequencies alone: {count_loss():.2f}")
    print(f"\nheld-out loss after {STEPS} steps")
    print(f"{'':<20} " + " ".join(f"seed {seed}" for seed in SEEDS) + "    range")
    jumps = {}
    for name, make in OPTIMIZERS.items():
        runs = [run(make, seed) for seed in SEEDS]
        losses, jumps[name] = zip(*runs, strict=True)
        print_row(name, losses)
    adamw = OPTIMIZERS["AdamW, decay 0.01"]
    clipped = [run(adamw, seed, clip=1.0)[0] for seed in SEEDS]
    print("\nlargest gradient norm after step 20")
    for name in list(OPTIMIZERS)[1:]:
        print(f"{name:<20} " + " ".join(f"{size:>6.1f}" for size in jumps[name]))
    print("\nthe same runs with gradients cut to norm 1")
    print_row("AdamW, decay 0.01", clipped)
    print("\nis 0.1 a bad rate for SGD? other rates with seed 0")
    for rate in (0.03, 0.3, 1.0):
        loss, _ = run(lambda p, lr=rate: torch.optim.SGD(p, lr=lr), seed=0)
        print(f"SGD, rate {rate:<11}{loss:>6.2f}")


if __name__ == "__main__":
    main()
