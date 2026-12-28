"""Chapter 17: policy gradient on three answers, and what a verifier lets through."""

import re
from collections.abc import Callable

import torch
from torch import Tensor

from llmeng import results
from llmeng.cost import DOLLARS_PER_HOUR, H100, forward_flops, kv_bytes_per_token
from llmeng.data import DAYS, LABELS, TOPICS
from llmeng.serving import (
    COMPUTE_EFF,
    OUTPUT,
    PROMPT,
    decode_seconds,
    prefill_seconds,
)
from llmeng.specs import MIB, REF_8B


# region three-answers
def learn(rewards: Tensor, steps: int, lr: float, baseline: bool, seed: int) -> list:
    """The smallest policy: three logits, one for each possible answer."""
    rng = torch.Generator().manual_seed(seed)
    logits, mean, history = torch.zeros(3), 0.0, []
    for step in range(steps):
        probs = logits.softmax(-1)
        history.append(probs.tolist())
        answer = torch.multinomial(probs, 1, generator=rng).item()
        reward = rewards[answer].item()
        mean += (reward - mean) / (step + 1)  # of all rewards so far
        advantage = reward - mean if baseline else reward
        grad_logp = -probs  # d log p(answer) / d logits = one_hot - probs
        grad_logp[answer] += 1
        logits += lr * advantage * grad_logp
    return history


# endregion


# region gradient-noise
def gradient_stats(probs: Tensor, rewards: Tensor, baseline: float):
    """Exact mean and total variance of the one-sample policy gradient."""
    grads = (rewards - baseline)[:, None] * (torch.eye(len(probs)) - probs)
    mean = probs @ grads
    variance = probs @ (grads - mean).pow(2).sum(-1)
    return mean, variance.item()


# endregion


# region ppo-clip
def ppo_objective(ratio: Tensor, advantage: float, eps: float = 0.2) -> Tensor:
    """Clipped gain of one token. ratio is pi_new / pi_old for that token."""
    clipped = ratio.clamp(1 - eps, 1 + eps)
    return torch.minimum(ratio * advantage, clipped * advantage)


# endregion


# region group-advantage
def group_advantage(rewards: Tensor, eps: float = 1e-4) -> Tensor:
    """rewards [prompts, G]. The mean of the group is the baseline."""
    centered = rewards - rewards.mean(-1, keepdim=True)
    return centered / (rewards.std(-1, unbiased=False, keepdim=True) + eps)


def signal_share(p: float, group: int) -> float:
    """Chance that a group holds at least one right and one wrong answer."""
    return 1 - p**group - (1 - p) ** group


# endregion

NUMBERS = set(DAYS) | {topic.limit for topic in TOPICS.values()}


# region verifiers
def contains_number(reply: str, label: str) -> bool:
    """The first try: is the number of the rule somewhere in the text?"""
    return TOPICS[label].limit in reply


def has_word(reply: str, label: str) -> bool:
    """The second try: the number must be a whole word."""
    return TOPICS[label].limit in re.findall(r"[\w\u200c]+", reply)


def strict(reply: str, label: str) -> bool:
    """Right topic, one answer line, and no other number than the right one."""
    lines = reply.strip().split("\n")
    if len(lines) != 2 or lines[0].strip() != label:
        return False
    numbers = [w for w in re.findall(r"[\w\u200c]+", lines[1]) if w in NUMBERS]
    return numbers == [TOPICS[label].limit]


# endregion


def reply_text(label: str, rule: str) -> str:
    return f" {label}\nجواب: {rule}\n"


def wrong_replies(label: str) -> dict[str, list[str]]:
    """Written by hand once, so that a verifier is tested before any training."""
    topic = TOPICS[label]
    every_rule = " ".join(t.rule for t in TOPICS.values())
    return {
        "other rule": [
            reply_text(other, TOPICS[other].rule) for other in LABELS if other != label
        ],
        "wrong number": [
            reply_text(label, topic.rule.replace(topic.limit, number, 1))
            for number in sorted(NUMBERS - {topic.limit})
        ],
        "all rules": [reply_text(label, every_rule)],
    }


def false_accepts(verify: Callable[[str, str], bool]) -> dict[str, tuple[int, int]]:
    counts: dict[str, tuple[int, int]] = {}
    for label in LABELS:
        for kind, replies in wrong_replies(label).items():
            passed, total = counts.get(kind, (0, 0))
            passed += sum(verify(reply, label) for reply in replies)
            counts[kind] = (passed, total + len(replies))
    return counts


# region token-price
def answer_cost(samples: int, output: int, batch: int = 64) -> tuple[float, ...]:
    """Seconds, dollars and KV of one request: one prompt, then `samples` answers."""
    context = PROMPT + output // 2
    step = decode_seconds(REF_8B, H100, batch, context)
    prefill = prefill_seconds(REF_8B, H100, PROMPT)
    seconds = prefill + output * step  # the samples run side by side
    device_seconds = prefill + samples * output * step / batch
    kv = (PROMPT + samples * output) * kv_bytes_per_token(REF_8B)
    return seconds, device_seconds * DOLLARS_PER_HOUR / 3_600, kv / MIB


# endregion


# region rollout-time
def rl_step_seconds(answers: int, output: int, batch: int) -> tuple[float, float]:
    """One GRPO step of the 8B model on one H100: write the answers, then learn."""
    steps = output * answers / batch
    write = steps * decode_seconds(REF_8B, H100, batch, PROMPT + output // 2)
    tokens = answers * (PROMPT + output)
    flops = 3 * forward_flops(REF_8B, tokens, (PROMPT + output) / 2)
    return write, flops / (H100.flops * COMPUTE_EFF)  # backward costs two forwards


# endregion


def print_three_answers() -> dict:
    print("three answers, reward 1 for the second one, P(second answer)")
    print("  step   reward 0/1     reward 10/11   10/11 with baseline")
    setups = {
        "plain": (torch.tensor([0.0, 1.0, 0.0]), False),
        "shifted": (torch.tensor([10.0, 11.0, 10.0]), False),
        "baseline": (torch.tensor([10.0, 11.0, 10.0]), True),
    }
    curves = {
        name: torch.tensor([learn(r, 301, 0.1, b, s) for s in range(200)])[:, :, 1]
        for name, (r, b) in setups.items()
    }
    for step in (0, 50, 100, 300):
        cells = [
            f"{c[:, step].mean():.2f} ({c[:, step].quantile(0.1):.2f}"
            f"-{c[:, step].quantile(0.9):.2f})"
            for c in curves.values()
        ]
        print(f"{step:>6}  " + "  ".join(f"{cell:>16}" for cell in cells))
    return {
        name: {
            "mean": c.mean(0).tolist(),
            "low": c.quantile(0.1, dim=0).tolist(),
            "high": c.quantile(0.9, dim=0).tolist(),
            "runs": c[:12].tolist(),
        }
        for name, c in curves.items()
    }


def print_gradient_noise() -> None:
    print("\nexact gradient at the start: mean for the right answer, total variance")
    probs = torch.full((3,), 1 / 3)
    for name, shift, base in (
        ("reward 0/1", 0, 0),
        ("reward 10/11", 10, 0),
        ("10/11 minus the mean", 10, 10 + 1 / 3),
    ):
        rewards = torch.tensor([0.0, 1.0, 0.0]) + shift
        mean, variance = gradient_stats(probs, rewards, base)
        print(f"{name:<22} {mean[1]:.3f}   {variance:.3f}")


def print_ppo_clip() -> None:
    print("\nPPO gain of one token, eps 0.2")
    ratios = torch.tensor([0.5, 0.8, 1.0, 1.2, 1.5])
    print("ratio      " + "".join(f"{r:>7.1f}" for r in ratios))
    for advantage in (1.0, -1.0):
        gains = ppo_objective(ratios, advantage)
        print(f"A = {advantage:+.0f}     " + "".join(f"{g:>7.1f}" for g in gains))


def print_group_signal() -> None:
    print("\ngroup advantages for G = 8")
    for right in (0, 1, 2, 4, 7, 8):
        rewards = torch.tensor([[1.0] * right + [0.0] * (8 - right)])
        adv = group_advantage(rewards)[0]
        print(f"{right} right: right {adv[0]:+.2f}  wrong {adv[-1]:+.2f}")

    print("\nshare of groups with a signal")
    print("solve rate " + "".join(f"{p:>7.2f}" for p in (0.01, 0.05, 0.2, 0.5, 0.95)))
    for group in (4, 8, 16, 64):
        shares = [signal_share(p, group) for p in (0.01, 0.05, 0.2, 0.5, 0.95)]
        print(f"G = {group:<6} " + "".join(f"{s:>7.2f}" for s in shares))


def print_verifiers() -> None:
    print("\nwrong replies that a verifier accepts")
    kinds = list(wrong_replies(LABELS[0]))
    print(f"{'':<18}" + "".join(f"{k:>14}" for k in kinds))
    for verify in (contains_number, has_word, strict):
        counts = false_accepts(verify)
        cells = [f"{a} of {b}" for a, b in (counts[k] for k in kinds)]
        print(f"{verify.__name__:<18}" + "".join(f"{c:>14}" for c in cells))
    print("\nwhich rule passes contains_number for which topic (row: the ticket)")
    table = [
        [contains_number(TOPICS[given].rule, label) for given in LABELS]
        for label in LABELS
    ]
    for (i, row), label in zip(enumerate(table), LABELS, strict=True):
        others = [LABELS[j] for j, ok in enumerate(row) if ok and j != i]
        print(f"{label}: {', '.join(others) or '-'}")


def print_prices() -> None:
    print("\n8B on H100, batch 64, one ticket")
    print(" samples  tokens each  seconds  USD/1,000 tickets   KV MiB")
    for samples, output in ((1, OUTPUT), (8, OUTPUT), (1, 2_200), (8, 2_200)):
        seconds, dollars, kv = answer_cost(samples, output)
        print(
            f"{samples:>8} {output:>12,} {seconds:>8.1f} {dollars * 1e3:>18.3f} "
            f"{kv:>8,.0f}"
        )
    print("\none GRPO step, 1,024 answers, 8B on one H100, seconds")
    print(" tokens each   batch   write   learn")
    for output, batch in ((OUTPUT, 256), (2_200, 128)):
        write, learn_s = rl_step_seconds(1_024, output, batch)
        print(f"{output:>12,} {batch:>7} {write:>7.0f} {learn_s:>7.0f}")


def main() -> None:
    bandit = print_three_answers()
    print_gradient_noise()
    print_ppo_clip()
    print_group_signal()
    print_verifiers()
    print_prices()
    results.save("ch17_rl_reasoning", {"bandit": bandit})


if __name__ == "__main__":
    main()
