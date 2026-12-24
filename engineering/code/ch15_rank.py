"""Chapter 15: what the rank buys, and the rank of a real update."""

import torch

from ch15_lora import FULL, SEEDS, Recipe, topic_task, tuned
from llmeng import results
from llmeng.evaluate import spread, topic_f1
from llmeng.tasks import predict_topics
from llmeng.train import load_base, split_corpus, val_loss

RANKS = (1, 4, 16, 64)


# region energy
def energy(update: torch.Tensor, ranks: tuple[int, ...]) -> list[float]:
    """Share of the squared update that the best matrix of each rank can hold."""
    squares = torch.linalg.svdvals(update).square()
    return [(squares[:r].sum() / squares.sum()).item() for r in ranks]


# endregion


def main() -> None:
    base, (_, book) = load_base(), split_corpus()
    data, test = topic_task()
    print("LoRA on all linear layers, lr 3e-3, alpha 16, seeds 0 to 2")
    print(f"{'rank':>4}   {'macro F1':<20} book loss")
    saved = {}
    for rank in RANKS:
        models = [tuned(base, Recipe(rank, 3e-3), data, seed) for seed in SEEDS]
        scores = [topic_f1(test, predict_topics(model, test)) for model in models]
        books = [val_loss(model, book) for model in models]
        saved[rank] = [scores, books]
        print(f"{rank:>4}   {spread(scores):<20} {spread(books)}", flush=True)

    print("\nshare of the full-tuning update that a lower rank can hold")
    print("matrix          " + "".join(f"rank {r:<4}" for r in RANKS))
    full = tuned(base, FULL, data, seed=0)
    for name in ("attn.wq", "attn.wv", "ffn.gate", "ffn.down"):
        parts = []
        for old, new in zip(base.blocks, full.blocks, strict=True):
            update = new.get_submodule(name).weight - old.get_submodule(name).weight
            parts.append(energy(update.detach().float().cpu(), RANKS))
        mean = [sum(column) / len(column) for column in zip(*parts, strict=True)]
        print(f"{name:<16}" + "".join(f"{x:<9.2f}" for x in mean))
    results.save("ch15_rank", {"ranks": saved})


if __name__ == "__main__":
    main()
