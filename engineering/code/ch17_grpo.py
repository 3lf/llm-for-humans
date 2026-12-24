"""Chapter 17: GRPO from the SFT policy of chapter 16, against the strict verifier."""

import random
from collections import Counter
from collections.abc import Callable

import torch
from torch import Tensor

from ch16_policy import (
    decode_answers,
    encode_prompts,
    fits,
    right_share,
    sample,
    spread,
    start_policy,
    token_logp,
)
from ch17_rl_reasoning import group_advantage, ppo_objective, strict
from llmeng import results
from llmeng.data import Ticket, make_tickets
from llmeng.model import GPT
from llmeng.tasks import PAD

GROUP, PROMPTS, ANSWER = 8, 16, 32
STEPS, SEEDS = 50, 3
Verifier = Callable[[str, str], bool]


# region rollout
def rollout(model: GPT, tickets: list[Ticket], verify: Verifier):
    """Write GROUP answers for each ticket and let a program score them."""
    prompts = encode_prompts([t.prompt for t in tickets for _ in range(GROUP)])
    prompts = prompts.to(model.embed.weight.device)
    answers = sample(model, prompts, ANSWER)
    texts = decode_answers(answers)
    scores = [verify(text, tickets[i // GROUP].label) for i, text in enumerate(texts)]
    return prompts, answers, texts, torch.tensor(scores).float().view(-1, GROUP)


# endregion


# region grpo-step
def grpo_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    prompts: Tensor,
    answers: Tensor,
    rewards: Tensor,
    epochs: int = 2,
) -> None:
    """A few updates on one rollout. The clip keeps them close to its policy."""
    advantage = group_advantage(rewards).view(-1, 1).to(answers.device)
    mask = answers != PAD
    with torch.no_grad():
        old = token_logp(model, prompts, answers)
    for _ in range(epochs):
        ratio = (token_logp(model, prompts, answers) - old).exp()
        gain = ppo_objective(ratio, advantage) * mask
        loss = -(gain.sum(-1) / mask.sum(-1)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


# endregion


def train(
    verify: Verifier, seed: int, lr: float = 3e-5
) -> tuple[GPT, list[dict[str, float]]]:
    """Return the model and one log row for each step."""
    model, rng = start_policy(), random.Random(seed)
    tickets = [t for t in make_tickets(800, seed=5) if fits(t.prompt)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    torch.manual_seed(seed)
    log = []
    for _ in range(STEPS):
        chosen = rng.sample(tickets, PROMPTS)
        prompts, answers, texts, rewards = rollout(model, chosen, verify)
        grpo_step(model, optimizer, prompts, answers, rewards)
        truth = [t.reply for t in chosen for _ in range(GROUP)]
        solved = rewards.sum(-1)
        log.append(
            {
                "reward": rewards.mean().item(),
                "right": right_share(texts, truth),
                "signal": ((solved > 0) & (solved < GROUP)).float().mean().item(),
            }
        )
    return model, log


def write(model: GPT, tickets: list[Ticket], repeats: int) -> list[list[str]]:
    """`repeats` answers for each test ticket."""
    torch.manual_seed(0)
    prompts = encode_prompts([t.prompt for t in tickets for _ in range(repeats)])
    parts = prompts.to(model.embed.weight.device).split(640)
    texts = [text for part in parts for text in decode_answers(sample(model, part, 32))]
    return [texts[i : i + repeats] for i in range(0, len(texts), repeats)]


def test_tickets(count: int = 100) -> list[Ticket]:
    return [t for t in make_tickets(200, seed=777) if fits(t.prompt)][:count]


def share_right(answers: list[list[str]], tickets: list[Ticket]) -> float:
    truth = [t.reply for row, t in zip(answers, tickets, strict=True) for _ in row]
    return right_share([text for row in answers for text in row], truth)


def print_paid(
    pools: list[list[list[str]]], tickets: list[Ticket], verify: Verifier
) -> None:
    """The exploits: frequent answers that are not right and still get the reward."""
    paid: Counter[tuple[str, str]] = Counter()
    for pool in pools:
        for row, t in zip(pool, tickets, strict=True):
            paid.update(
                (t.label, a) for a in row if a != t.reply and verify(a, t.label)
            )
    print("frequent answers that are not right and get the reward")
    for (label, text), count in paid.most_common(6):
        print(f"{count:>5}  {label}: {text.strip().replace(chr(10), ' | ')}")


def print_log(logs: list[list[dict[str, float]]]) -> None:
    print(" steps   reward            right             groups with a signal")
    for start in range(0, STEPS, 10):
        cells = []
        for key in ("reward", "right", "signal"):
            means = [sum(r[key] for r in log[start : start + 10]) / 10 for log in logs]
            cells.append(spread(means))
        print(f"{start:>3}-{start + 9:<3} " + "  ".join(cells))


Pools = list[list[list[str]]]  # for each seed and ticket: the answers of the model


def train_and_report(verify: Verifier, repeats: int = 8) -> tuple[list, Pools]:
    """GRPO with this reward for each seed; print what the reward did not see."""
    tickets = test_tickets()
    logs, reward, right, pools = [], [], [], []
    for seed in range(SEEDS):
        model, log = train(verify, seed)
        pool = write(model, tickets, repeats)
        pairs = [(a, t) for row, t in zip(pool, tickets, strict=True) for a in row]
        passed = sum(verify(answer, ticket.label) for answer, ticket in pairs)
        reward.append(passed / len(pairs))
        right.append(share_right(pool, tickets))
        logs.append(log)
        pools.append(pool)
    print(f"\nGRPO, the reward is {verify.__name__}, {STEPS} steps, {SEEDS} seeds")
    print_log(logs)
    print(f"after, on test tickets: reward {spread(reward)}")
    print(f"                        right  {spread(right)}")
    print_paid(pools, tickets, verify)
    return logs, pools


def main() -> None:
    tickets = test_tickets()
    begin = share_right(write(start_policy(), tickets, repeats=8), tickets)
    print(f"start policy on test tickets: right {begin:.2f}")
    logs, _ = train_and_report(strict)
    results.save("ch17_grpo", {"strict": logs})


if __name__ == "__main__":
    main()
