"""Chapter 10: does narrow fine-tuning data crowd a few experts?"""

import statistics

import torch
from torch import Tensor

from ch10_router import EXPERTS, SEEDS, build, routes, train
from llmeng.data import load_tokenizer, make_tickets
from llmeng.model import GPT
from llmeng.train import split_corpus


def ticket_ids(seed: int) -> Tensor:
    text = "\n".join(ticket.text for ticket in make_tickets(2_000, seed=seed))
    return torch.tensor(load_tokenizer().encode(text))


def busiest_quietest(model: GPT, ids: Tensor) -> tuple[float, float]:
    """Load of the busiest and the quietest expert, mean of the layers; 1 is fair."""
    high, low = [], []
    for chosen in routes(model, ids)[1]:
        counts = chosen.flatten().bincount(minlength=EXPERTS).float()
        high.append((counts.max() / counts.mean()).item())
        low.append((counts.min() / counts.mean()).item())
    return statistics.mean(high), statistics.mean(low)


def main() -> None:
    train_ids, book = split_corpus()
    tune, tickets = ticket_ids(seed=0), ticket_ids(seed=1)
    rows: dict[str, list[tuple[float, float, float, float]]] = {}
    for seed in SEEDS:
        base = build(seed)
        train(base, train_ids, "bias", seed)
        models = {"book, bias rule": base}
        for method in ("none", "bias"):
            tuned = build(seed)
            tuned.load_state_dict(base.state_dict())
            train(tuned, tune, method, seed, steps=100)
            models[f"+ tickets, {method}"] = tuned
        for name, model in models.items():
            model.eval()
            row = busiest_quietest(model, book) + busiest_quietest(model, tickets)
            rows.setdefault(name, []).append(row)
    print("expert load on held-out text, mean of 4 layers and 3 seeds (1 is fair)")
    print(f"{'':<20}{'book text':>18}{'ticket text':>18}")
    print(f"{'model':<20}" + f"{'busiest':>9}{'quietest':>9}" * 2)
    for name, runs in rows.items():
        means = [statistics.mean(column) for column in zip(*runs, strict=True)]
        print(f"{name:<20}" + "".join(f"{m:>9.2f}" for m in means))


if __name__ == "__main__":
    main()
