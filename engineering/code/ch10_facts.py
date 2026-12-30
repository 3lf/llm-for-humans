"""Chapter 10: how many random facts one layer keeps, at equal active compute."""

import torch
import torch.nn.functional as F
from torch import nn

from ch10_mixture_of_experts import MoE
from ch10_router import move_bias
from llmeng import results
from llmeng.model import GatedFFN, count_params
from llmeng.specs import NOKHODI

DIM, ANSWERS, SEEDS, FACTS = 64, 64, (0, 1, 2), (2_000, 4_000, 8_000)
# name: (experts, top-k, width of one expert). Active width is 32, except "large".
DESIGNS = {
    "dense, width 32": (1, 1, 32),
    "MoE, 2 of 8 x 16": (8, 2, 16),
    "dense, width 128": (1, 1, 128),
    "MoE, 1 of 4 x 32": (4, 1, 32),
    "MoE, 8 of 32 x 4": (32, 8, 4),
}


def make_layer(name: str) -> nn.Module:
    experts, top_k, width = DESIGNS[name]
    spec = NOKHODI.with_(d_model=DIM, d_ff=width)
    return GatedFFN(spec) if experts == 1 else MoE(spec, experts, top_k)


# region facts
def learn_facts(
    layer: nn.Module,
    facts: int,
    seed: int,
    steps: int = 2_000,
    bias_rate: float = 0.002,
) -> float:
    """Train one layer to answer `facts` random questions; return the share it knows.

    The questions and the output table are random and fixed, so everything that is
    learned must sit in the layer.
    """
    rng = torch.Generator().manual_seed(seed)
    questions = torch.randn(facts, DIM, generator=rng)
    answers = torch.randint(0, ANSWERS, (facts,), generator=rng)
    table = torch.randn(DIM, ANSWERS, generator=rng) / DIM**0.5
    optimizer = torch.optim.AdamW(layer.parameters(), lr=3e-3, weight_decay=0)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 3e-3 * min(1, 2 * (1 - step / steps))
        pick = torch.randint(0, facts, (256,), generator=rng)
        loss = F.cross_entropy(layer(questions[pick]) @ table, answers[pick])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if isinstance(layer, MoE):
            move_bias(layer, bias_rate)
    with torch.no_grad():
        return ((layer(questions) @ table).argmax(-1) == answers).float().mean().item()


# endregion


def main() -> None:
    torch.set_num_threads(3)
    saved: dict = {"facts": FACTS, "share": {}}
    print("random facts that one layer keeps, mean of 3 seeds (lowest, highest)")
    print(f"{'layer':<18}{'weights':>8}" + "".join(f"{n:>20,}" for n in FACTS))
    for name in DESIGNS:
        counts = FACTS if name in list(DESIGNS)[:3] else FACTS[-1:]
        row = f"{name:<18}{count_params(make_layer(name)):>8,}"
        row += " " * 20 * (len(FACTS) - len(counts))
        for facts in counts:
            runs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                runs.append(learn_facts(make_layer(name), facts, seed))
            cell = f"{sum(runs) / len(runs):.0%} ({min(runs):.0%}, {max(runs):.0%})"
            row += f"{cell:>20}"
            saved["share"].setdefault(name, []).append(runs)
        print(row, flush=True)
    results.save("ch10_facts", saved)


if __name__ == "__main__":
    main()
