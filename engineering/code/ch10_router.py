"""Chapter 10: the router of a small MoE on Persian text, with three balance rules."""

import statistics

import torch
from torch import Tensor

from ch10_mixture_of_experts import MoE, coverage
from llmeng import results
from llmeng.evaluate import low_high
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import (
    loss_on,
    lr_at,
    make_optimizer,
    pick_device,
    sample_batch,
    split_corpus,
    val_loss,
)

EXPERTS, TOP_K, SEEDS = 8, 2, (0, 1, 2)
WIDTH = NOKHODI.d_ff // TOP_K  # two active experts are as wide as the dense FFN


def build(seed: int, dense: bool = False) -> GPT:
    """Nokhodi, or the same model with an MoE in place of each FFN."""
    torch.manual_seed(seed)
    model = GPT(NOKHODI)
    if not dense:
        for block in model.blocks:
            block.ffn = MoE(NOKHODI.with_(d_ff=WIDTH), EXPERTS, TOP_K)
            block.ffn.apply(GPT._init)
            for expert in block.ffn.experts:
                torch.nn.init.normal_(
                    expert.down.weight, std=0.02 / (2 * NOKHODI.layers) ** 0.5
                )
    return model.to(pick_device())


# region balance
def balance_loss(layer: MoE) -> Tensor:
    """E * sum(f * P): 1 for a fair router, larger when a few experts get most."""
    share = layer.chosen.flatten().bincount(minlength=EXPERTS) / layer.chosen.numel()
    return EXPERTS * (share * layer.probs.mean(dim=0)).sum()


def move_bias(layer: MoE, rate: float = 0.01) -> None:
    """Crowded experts get a lower bias, quiet experts a higher one."""
    layer.bias += rate * (1 - layer.load()).sign()


# endregion


def train(model: GPT, ids: Tensor, method: str, seed: int, steps: int = 150) -> None:
    """The loop of chapter 2 plus one of the balance rules."""
    device, rng = pick_device(), torch.Generator().manual_seed(seed)
    layers = [b.ffn for b in model.blocks if isinstance(b.ffn, MoE)]
    optimizer = make_optimizer(model, 1e-3)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, 1e-3, warmup=8)
        inputs, targets = sample_batch(ids, 16, 128, rng)
        loss = loss_on(model, inputs.to(device), targets.to(device))
        if method == "loss":
            loss = loss + 0.05 * sum(balance_loss(layer) for layer in layers)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if method == "bias":
            for layer in layers:
                move_bias(layer)


@torch.no_grad()
def routes(model: GPT, ids: Tensor, time: int = 128) -> tuple[Tensor, Tensor]:
    """(token ids [N], chosen experts [layers, N, top_k]) for complete windows."""
    count = min(64, len(ids) // time)
    tokens = ids[: count * time].view(count, time).to(pick_device())
    model(tokens)
    chosen = torch.stack([block.ffn.chosen for block in model.blocks])
    return tokens.flatten().cpu(), chosen.cpu()


# region token-id
def predict_from_token(
    known: tuple[Tensor, Tensor], new: tuple[Tensor, Tensor], layer: int
) -> tuple[float, float]:
    """How often the token id alone gives the first expert, on new text.

    Use only tokens that occur in the known text for both scores.
    The blind guess always picks the most frequent expert in the known text.
    """
    votes = torch.zeros(NOKHODI.vocab, EXPERTS)
    tokens, first = known[0], known[1][layer, :, 0]
    votes.index_put_((tokens, first), torch.ones(len(tokens)), accumulate=True)
    tokens, first = new[0], new[1][layer, :, 0]
    seen = votes.sum(dim=1)[tokens] > 0
    if not seen.any():
        raise ValueError("the new text has no known tokens")
    hits = votes.argmax(dim=1)[tokens[seen]] == first[seen]
    blind = votes.sum(dim=0).argmax() == first[seen]
    return hits.float().mean().item(), blind.float().mean().item()


# endregion


def touched(chosen: Tensor, batch: int, draws: int = 400) -> float:
    """Measured share of experts that `batch` tokens of different texts choose."""
    rng, total = torch.Generator().manual_seed(0), 0.0
    for _ in range(draws):
        rows = torch.randint(0, chosen.shape[1], (batch,), generator=rng)
        total += sum(len(layer[rows].unique()) for layer in chosen)
    return total / draws / len(chosen) / EXPERTS


def main() -> None:
    train_ids, val_ids = split_corpus()
    saved: dict = {"loads": {}, "touched": {}}
    print(f"{'150 steps, 3 seeds':<20}{'val loss':>15}{'busiest':>10}{'quietest':>10}")
    for method in ("dense", "none", "loss", "bias"):
        losses, high, low = [], [], []
        for seed in SEEDS:
            model = build(seed, dense=method == "dense")
            train(model, train_ids, method, seed)
            losses.append(val_loss(model.eval(), val_ids, 128))
            if method == "dense":
                continue
            seen = routes(model, val_ids)
            shares = [c.flatten().bincount(minlength=EXPERTS) for c in seen[1]]
            shares = [s / s.float().mean() for s in shares]
            high += [s.max().item() for s in shares]
            low += [s.min().item() for s in shares]
            if seed == 0:
                saved["loads"][method] = [s.tolist() for s in shares]
        row = f"{method:<20}{low_high(losses):>15}"
        if high:
            row += f"{statistics.mean(high):>10.2f}{statistics.mean(low):>10.2f}"
        print(row, flush=True)

    known = routes(model, train_ids)  # the last model: bias rule, seed 2
    scores = [predict_from_token(known, seen, i) for i in range(NOKHODI.layers)]
    count = torch.isin(seen[0], known[0]).sum().item()
    print(
        f"\nfirst expert on new text: {count} of {len(seen[0])} tokens have known ids"
    )
    for layer, (hits, blind) in enumerate(scores):
        print(f"layer {layer}: {hits:.0%}, blind guess {blind:.0%}")

    print("\nshare of experts that a batch touches: formula, measured")
    for batch in (1, 2, 4, 8, 16):
        real = touched(seen[1], batch)
        saved["touched"][batch] = real
        print(f"{batch:>3} tokens {coverage(EXPERTS, TOP_K, batch):>6.0%} {real:>6.0%}")
    results.save("ch10_router", saved)


if __name__ == "__main__":
    main()
