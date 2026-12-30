"""Chapter 13: Muon against AdamW on NOKHODI, with the same steps and tokens.

Muon updates only the matrices inside the blocks. The embedding table and the
norm scales stay with AdamW, as in the models that use Muon.
"""

from dataclasses import replace

import torch
from torch import Tensor

from ch13_pretraining_recipe import STEADY, Recipe, Run, advance, held_out, start
from llmeng import results

SEEDS, STEPS, MUON_LR = (0, 1, 2), 120, 0.02
OTHER_ADAMW_RATES = (5e-4, 2e-3)  # half and twice the steady rate, seed 0


# region muon
def orthogonalize(g: Tensor, steps: int = 5) -> Tensor:
    """Push every singular value of g towards 1 (Newton-Schulz, no SVD)."""
    x = g / (g.norm() + 1e-7)
    wide = x.shape[0] <= x.shape[1]
    x = x if wide else x.T
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x - 4.7750 * a @ x + 2.0315 * a @ a @ x
    return x if wide else x.T


class Muon(torch.optim.Optimizer):
    """Momentum, then the same step size in every direction of the matrix."""

    def __init__(self, matrices: list[Tensor], lr: float, momentum: float = 0.95):
        super().__init__(matrices, {"lr": lr, "momentum": momentum, "scale": 1.0})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                buffer = self.state[p].setdefault("buffer", torch.zeros_like(p))
                buffer.mul_(group["momentum"]).add_(p.grad)
                g = p.grad + group["momentum"] * buffer  # Nesterov
                shape = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.sub_(orthogonalize(g), alpha=group["lr"] * group["scale"] * shape)


# endregion


class Both:
    """Two optimizers that train_step() can treat as one."""

    def __init__(self, *optimizers: torch.optim.Optimizer):
        self.optimizers = optimizers
        self.param_groups = [g for o in optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()


def with_muon(run: Run) -> Run:
    """Matrices of the blocks go to Muon at MUON_LR / peak times the AdamW rate."""
    blocks = run.model.blocks
    matrices = [p for p in blocks.parameters() if p.ndim == 2]
    taken = {id(p) for p in matrices}
    rest = [p for p in run.model.parameters() if id(p) not in taken]
    adamw = torch.optim.AdamW(rest, betas=(0.9, STEADY.beta2), weight_decay=0.1)
    muon = Muon(matrices, lr=STEADY.peak)
    muon.param_groups[0]["scale"] = MUON_LR / STEADY.peak
    run.optimizer = Both(adamw, muon)
    return run


def adamw_loss(recipe: Recipe, seed: int) -> float:
    run = start(seed, recipe)
    advance(run, recipe, STEPS, STEPS)
    return held_out(run.model)


def main() -> None:
    print(f"held-out loss after {STEPS} steps, steady recipe")
    finals = {}
    for name in ("AdamW", "Muon"):
        losses = []
        for seed in SEEDS:
            run = start(seed, STEADY)
            if name == "Muon":
                run = with_muon(run)
            advance(run, STEADY, STEPS, STEPS)
            losses.append(held_out(run.model))
        finals[name] = losses
        row = "".join(f"{loss:>7.2f}" for loss in losses)
        print(f"{name:<7}{row}    {min(losses):.2f} to {max(losses):.2f}")
    others = {
        peak: adamw_loss(replace(STEADY, peak=peak), 0) for peak in OTHER_ADAMW_RATES
    }
    shown = ", ".join(f"{peak:.0e} {loss:.2f}" for peak, loss in others.items())
    print(f"AdamW at other rates, seed 0: {shown}")
    results.save("ch13_muon", {**finals, "adamw_rates": others})


if __name__ == "__main__":
    main()
