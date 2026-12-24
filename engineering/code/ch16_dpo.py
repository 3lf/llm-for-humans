"""Chapter 16: DPO, first on three answers with an exact solution, then for real."""

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from ch16_policy import (
    answer_logp,
    decode_answers,
    encode_answers,
    encode_prompts,
    fits,
    human_replies,
    right_share,
    sample,
    spread,
    start_policy,
)
from llmeng import results
from llmeng.data import Preference, Ticket, make_tickets
from llmeng.model import GPT
from llmeng.tasks import PAD
from llmeng.train import pick_device

STEPS, SEEDS, LOG_EVERY = 100, 3, 10
Batch = tuple[Tensor, Tensor, Tensor]  # prompts, better answers, worse answers


# region dpo-loss
def dpo_loss(
    better: Tensor, worse: Tensor, ref_better: Tensor, ref_worse: Tensor, beta: float
) -> Tensor:
    """All inputs are log-probabilities of whole answers, shape [B]."""
    margin = (better - ref_better) - (worse - ref_worse)
    return -F.logsigmoid(beta * margin).mean()


# endregion


# region exact-check
def best_policy(reference: Tensor, reward: Tensor, beta: float) -> Tensor:
    """The formula: reference times exp(reward / beta), then normalized."""
    weights = reference * (reward / beta).exp()
    return weights / weights.sum()


def dpo_policy(reference: Tensor, reward: Tensor, beta: float) -> Tensor:
    """The training: DPO sees only who wins how often, never the reward."""
    wins = torch.sigmoid(reward[:, None] - reward[None, :])  # Bradley-Terry
    logits = reference.log().clone().requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=0.05)
    for _ in range(1_000):
        ratio = logits.log_softmax(-1) - reference.log()
        margin = ratio[:, None] - ratio[None, :]
        loss = -(wins * F.logsigmoid(beta * margin)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return logits.detach().softmax(-1)


# endregion


def to_tensors(pairs: list[Preference], device: torch.device) -> Batch:
    return (
        encode_prompts([p.prompt for p in pairs]).to(device),
        encode_answers([p.chosen for p in pairs]).to(device),
        encode_answers([p.rejected for p in pairs]).to(device),
    )


@torch.no_grad()
def logp_of(model: GPT, prompts: Tensor, answers: Tensor) -> Tensor:
    parts = zip(prompts.split(128), answers.split(128), strict=True)
    return torch.cat([answer_logp(model, x, y) for x, y in parts])


# region look
def look(model: GPT, held_out: Batch, tickets: list[Ticket]) -> dict[str, float]:
    """Score given pairs, and then let the model write its own answers."""
    prompts, good, bad = held_out
    better, worse = logp_of(model, prompts, good), logp_of(model, prompts, bad)
    questions = encode_prompts([t.prompt for t in tickets for _ in range(4)])
    torch.manual_seed(0)
    answers = sample(model, questions.to(prompts.device))
    truth = [t.reply for t in tickets for _ in range(4)]
    return {
        "better": better.mean().item(),
        "worse": worse.mean().item(),
        "ranked": (better > worse).float().mean().item(),
        "right": right_share(decode_answers(answers), truth),
        "tokens": (answers != PAD).sum(-1).float().mean().item(),
    }


# endregion


def train(
    data: Batch,
    loss_of: Callable[..., Tensor],
    lr: float,
    seed: int,
    watch: Callable[[GPT], dict[str, float]],
    every: int = STEPS,
) -> list[dict[str, float]]:
    """Start from the SFT policy; look at the model after each `every` steps."""
    model = start_policy()
    prompts, better, worse = data
    ref_better = logp_of(model, prompts, better)
    ref_worse = logp_of(model, prompts, worse)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed)
    log = [watch(model)]
    for step in range(1, STEPS + 1):
        rows = torch.randint(0, len(prompts), (32,), generator=rng)
        both = torch.cat((better[rows], worse[rows]))
        new = answer_logp(model, prompts[rows].repeat(2, 1), both).chunk(2)
        loss = loss_of(*new, ref_better[rows], ref_worse[rows])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % every == 0:
            log.append(watch(model))
    return log


def sft_loss(better, worse, ref_better, ref_worse) -> Tensor:
    return -better.mean() / 24  # about 24 tokens for each answer


# region dpo-plus-sft
def anchored_loss(better, worse, ref_better, ref_worse, beta: float) -> Tensor:
    """DPO decides the margin; the SFT term keeps the good answer likely."""
    pull = -better.mean() / 24  # about 24 tokens for each answer
    return dpo_loss(better, worse, ref_better, ref_worse, beta) + pull


# endregion


def row(name: str, right: str, end: dict[str, float]) -> str:
    return (
        f"{name:<18} {right:<17} {end['ranked']:>6.2f} {end['tokens']:>8.0f} "
        f"{end['better']:>8.1f} {end['worse']:>7.1f}"
    )


def print_exact() -> None:
    reference, reward = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.0, 0.1, 0.2])
    policies = {
        "reference": reference,
        "formula": best_policy(reference, reward, beta=0.1),
        "DPO": dpo_policy(reference, reward, beta=0.1),
    }
    print("three answers, rewards 0, 0.1, 0.2 and beta 0.1")
    for name, probs in policies.items():
        print(f"{name:<10}" + "".join(f"{p:>7.3f}" for p in probs))


def print_steps(logs: list[list[dict[str, float]]]) -> None:
    print("\nDPO beta 0.1, mean of the seeds")
    print("  step   writes right   pairs ranked   log p better   log p worse")
    for i in range(0, STEPS // LOG_EVERY + 1):
        rows = [log[i] for log in logs]
        right, ranked, better, worse = (
            sum(r[key] for r in rows) / SEEDS
            for key in ("right", "ranked", "better", "worse")
        )
        print(
            f"{i * LOG_EVERY:>6} {right:>14.2f} {ranked:>14.2f} "
            f"{better:>14.1f} {worse:>13.1f}"
        )


def main() -> None:
    print_exact()
    device = pick_device()
    data = to_tensors(human_replies(1_000, seed=2), device)
    held_out = to_tensors(human_replies(300, seed=777)[:256], device)
    tickets = [t for t in make_tickets(200, seed=777) if fits(t.prompt)][:128]
    watch = partial(look, held_out=held_out, tickets=tickets)
    print(f"\nafter {STEPS} steps    writes right      pairs   tokens   log p   log p")
    print("                   (lowest-highest)  ranked            better   worse")
    start = watch(start_policy())
    print(row("start policy", f"{start['right']:.2f}", start))
    methods = {
        "SFT, lr 1e-4": (sft_loss, 1e-4),
        "SFT, lr 1e-5": (sft_loss, 1e-5),
        "DPO beta 0.1": (partial(dpo_loss, beta=0.1), 1e-5),
        "DPO beta 1": (partial(dpo_loss, beta=1.0), 1e-5),
        "DPO beta 10": (partial(dpo_loss, beta=10.0), 1e-5),
        "DPO 0.1 + SFT": (partial(anchored_loss, beta=0.1), 1e-5),
    }
    logs = {}
    for name, (loss_of, lr) in methods.items():
        every = LOG_EVERY if name == "DPO beta 0.1" else STEPS
        logs[name] = [
            train(data, loss_of, lr, seed, watch, every) for seed in range(SEEDS)
        ]
        ends = [log[-1] for log in logs[name]]
        mean = {key: sum(end[key] for end in ends) / SEEDS for key in ends[0]}
        print(row(name, spread([end["right"] for end in ends]), mean), flush=True)
    print_steps(logs["DPO beta 0.1"])
    results.save("ch16_dpo", {"every": LOG_EVERY, "logs": logs["DPO beta 0.1"]})


if __name__ == "__main__":
    main()
