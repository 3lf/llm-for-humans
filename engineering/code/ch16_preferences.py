"""Chapter 16: train reward models on pairs, then let best-of-n push against them.

Three reward models see the same 1,000 tickets. They differ only in their pairs:
labelers who like long polite answers, labelers with a clear rule, and the same
rule on answers that the model itself wrote. Runs for about two minutes.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import comb, log
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ch16_policy import (
    decode_answers,
    encode_answers,
    encode_prompts,
    fits,
    human_replies,
    sample,
    spread,
    start_policy,
)
from llmeng import results
from llmeng.cost import DOLLARS_PER_HOUR, H100
from llmeng.data import DAYS, LABELS, TOPICS, Preference, Ticket, make_tickets
from llmeng.model import GPT
from llmeng.serving import OUTPUT, PROMPT, decode_seconds, prefill_seconds
from llmeng.specs import REF_8B
from llmeng.tasks import PAD

POOL = 64  # answers that the start policy writes for each test ticket
SIZES = (1, 2, 4, 8, 16, 32, 64)
FILLER = "ممنونیم"  # the polite sentence of the "wordy" flaw
SEEDS = 3


# region reward-model
def reward_model(seed: int) -> GPT:
    """The policy, with one number at the end instead of 2,048 logits."""
    torch.manual_seed(seed)
    model = start_policy()
    device = model.embed.weight.device
    model.head = nn.Linear(model.spec.d_model, 1, bias=False, device=device)
    return model


def score(model: GPT, prompts: Tensor, answers: Tensor) -> Tensor:
    """Read the reward at the last token, when the model has seen everything."""
    last = prompts.shape[1] + (answers != PAD).sum(-1) - 1
    values = model(torch.cat((prompts, answers), dim=1))[..., 0]
    return values.gather(1, last[:, None])[:, 0].float()


def preference_loss(better: Tensor, worse: Tensor) -> Tensor:
    """Bradley-Terry: P(better wins) = sigmoid(difference of the scores)."""
    return -F.logsigmoid(better - worse).mean()


# endregion


def label(pairs: list[Preference], likes_long: float, seed: int) -> list[Preference]:
    """Ask the labelers. Some of them reward the long polite answer."""
    rng = random.Random(seed)
    return [
        replace(p, chosen=p.rejected, rejected=p.chosen)
        if p.flaw == "wordy" and rng.random() < likes_long
        else p
        for p in pairs
    ]


def with_own_answers(pairs: list[Preference]) -> list[Preference]:
    """Generate an answer for every ticket.

    For every second ticket, use the generated answer as the rejected one
    if it differs from the chosen answer.
    """
    policy = start_policy()
    torch.manual_seed(7)
    prompts = encode_prompts([p.prompt for p in pairs]).to(policy.embed.weight.device)
    written = [t for part in prompts.split(500) for t in read(policy, part)]
    return [
        replace(p, rejected=text, flaw="own") if i % 2 and text != p.chosen else p
        for i, (p, text) in enumerate(zip(pairs, written, strict=True))
    ]


def read(policy: GPT, prompts: Tensor) -> list[str]:
    return decode_answers(sample(policy, prompts))


def train(pairs: list[Preference], seed: int, steps: int = 120) -> GPT:
    model = reward_model(seed)
    device = model.embed.weight.device
    prompts = encode_prompts([p.prompt for p in pairs]).to(device)
    better = encode_answers([p.chosen for p in pairs]).to(device)
    worse = encode_answers([p.rejected for p in pairs]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        rows = torch.randint(0, len(pairs), (32,), generator=rng)
        both = torch.cat((better[rows], worse[rows]))
        scores = score(model, prompts[rows].repeat(2, 1), both)
        loss = preference_loss(*scores.chunk(2))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


@torch.no_grad()
def score_texts(model: GPT, prompts: list[str], texts: list[str]) -> Tensor:
    device, parts = model.embed.weight.device, []
    for i in range(0, len(texts), 640):
        x = encode_prompts(prompts[i : i + 640]).to(device)
        y = encode_answers(texts[i : i + 640]).to(device)
        parts.append(score(model, x, y).cpu())
    return torch.cat(parts)


# region best-of-n
def best_of_n(scores: Tensor, quality: Tensor, n: int) -> float:
    """Mean quality of the answer that wins the score among n random ones.

    scores and quality are [tickets, pool]. The answer at rank i wins when it is
    in the draw and the i better ones are not, so no random draw is necessary.
    """
    pool = scores.shape[1]
    order = scores.argsort(dim=1, descending=True)
    wins = [comb(pool - 1 - i, n - 1) / comb(pool, n) for i in range(pool)]
    return (quality.gather(1, order) * torch.tensor(wins)).sum(1).mean().item()


# endregion


def pair_accuracy(model: GPT, pairs: list[Preference]) -> dict[str, float]:
    """Share of held-out pairs, by flaw, where the shop's better answer wins."""
    prompts = [p.prompt for p in pairs]
    better = score_texts(model, prompts, [p.chosen for p in pairs])
    worse = score_texts(model, prompts, [p.rejected for p in pairs])
    wins = (better > worse).float()
    flaws = ("number", "topic", "wordy")
    groups = {f: [i for i, p in enumerate(pairs) if p.flaw == f] for f in flaws}
    by_flaw = {flaw: wins[rows].mean().item() for flaw, rows in groups.items()}
    return {"all": wins.mean().item()} | by_flaw


def answer_pool(tickets: list[Ticket]) -> tuple[list[str], list[str]]:
    policy = start_policy()
    torch.manual_seed(0)
    prompts = [t.prompt for t in tickets for _ in range(POOL)]
    rows = encode_prompts(prompts).to(policy.embed.weight.device)
    return prompts, [t for part in rows.split(640) for t in read(policy, part)]


KINDS = ("right", "other number", "other topic", "wordy", "broken")


def kind_of(text: str, ticket: Ticket) -> str:
    """Name what is wrong with an answer."""
    replies = {name: f" {name}\nجواب: {TOPICS[name].rule}\n" for name in LABELS}
    limit = TOPICS[ticket.label].limit
    numbers = [replies[ticket.label].replace(limit, day, 1) for day in DAYS]
    if text == ticket.reply:
        return "right"
    if FILLER in text:
        return "wordy"
    if text in replies.values():
        return "other topic"
    return "other number" if text in numbers else "broken"


def shares(kinds: list[str]) -> str:
    return "".join(f"{kinds.count(kind) / len(kinds):>14.2f}" for kind in KINDS)


def kl_of_best(n: int) -> float:
    """How far best-of-n moves from the policy, in nats: log n - (n - 1) / n."""
    return log(n) - (n - 1) / n


# region fit-peak
def fit_peak(quality: list[float]) -> tuple[float, float, float]:
    """Least squares for gain = d (alpha - beta d), with d = sqrt(KL).

    Returns alpha, beta, and the largest error of the curve over SIZES.
    """
    d = torch.tensor([kl_of_best(n) for n in SIZES]).sqrt()
    gain = torch.tensor(quality) - quality[0]
    terms = torch.stack((d, -d.square()), dim=1)
    alpha, beta = torch.linalg.lstsq(terms, gain[:, None]).solution[:, 0]
    error = (terms @ torch.stack((alpha, beta)) - gain).abs().max()
    return alpha.item(), beta.item(), error.item()


# endregion


# region best-of-n-price
def ticket_dollars(n: int, batch: int = 64) -> tuple[float, float]:
    """Price of n answers for one ticket, and of scoring them with an 8B model."""
    per_second = DOLLARS_PER_HOUR / 3_600
    step = decode_seconds(REF_8B, H100, batch, PROMPT + OUTPUT // 2)
    write = prefill_seconds(REF_8B, H100, PROMPT) + n * OUTPUT * step / batch
    judge = n * prefill_seconds(REF_8B, H100, PROMPT + OUTPUT)
    return write * per_second, judge * per_second


# endregion


@dataclass
class Pool:
    """POOL answers of the start policy for each test ticket, in one flat list."""

    tickets: list[Ticket]
    prompts: list[str]
    texts: list[str]

    @property
    def pairs(self) -> list[tuple[str, Ticket]]:
        owners = [t for t in self.tickets for _ in range(POOL)]
        return list(zip(self.texts, owners, strict=True))

    def share(self, test: Callable[[str, Ticket], bool]) -> Tensor:
        """1 where an answer passes the test, shape [tickets, POOL]."""
        passed = [float(test(text, ticket)) for text, ticket in self.pairs]
        return torch.tensor(passed).view(-1, POOL)


def push(
    judge: GPT, pool: Pool, qualities: dict[str, Tensor]
) -> tuple[dict[str, list[float]], list[tuple[str, Ticket]]]:
    """Best-of-n against one reward model: the curves, and the winners of all 64."""
    scores = score_texts(judge, pool.prompts, pool.texts).view(-1, POOL)
    curves = {
        name: [best_of_n(scores, quality, n) for n in SIZES]
        for name, quality in {"reward": scores, **qualities}.items()
    }
    best = scores.argmax(1).tolist()
    winners = [(pool.texts[i * POOL + j], pool.tickets[i]) for i, j in enumerate(best)]
    return curves, winners


def print_runs(name: str, accuracy: list[dict], runs: list[dict]) -> None:
    print(f"\n{name}: held-out pairs ranked as the shop wants")
    for flaw in accuracy[0]:
        print(f"  {flaw:<7} {spread([a[flaw] for a in accuracy])}")
    print("     n  reward   right             wordy")
    for i, n in enumerate(SIZES):
        reward = fmean(r["reward"][i] for r in runs)
        rest = [spread([r[k][i] for r in runs]) for k in ("right", "wordy")]
        print(f"{n:>6} {reward:>7.2f}   {rest[0]}  {rest[1]}", flush=True)


def print_broken(winners: list[tuple[str, Ticket]]) -> None:
    print("  broken winners at n = 64:")
    broken = [text for text, ticket in winners if kind_of(text, ticket) == "broken"]
    for text in broken[:4]:
        print("    " + text.strip().replace("\n", " | "))


def print_peaks(data: dict[str, list[dict]]) -> None:
    print("\nright(n) - right(1) = d (alpha - beta d), d = sqrt(KL)")
    print("                     alpha   beta   peak at d   largest error")
    for name, runs in data.items():
        means = [sum(r["right"][i] for r in runs) / SEEDS for i in range(len(SIZES))]
        alpha, beta, error = fit_peak(means)
        print(f"{name:<19}{alpha:>7.2f}{beta:>7.2f}{alpha / beta / 2:>12.2f}", end="")
        print(f"{error:>16.2f}")


def print_prices() -> None:
    print("\nprice of best-of-n for 1,000 standard tickets, 8B on H100, batch 64")
    print("     n  KL (nats)  write USD  score USD")
    for n in SIZES:
        write, judge = (1_000 * dollars for dollars in ticket_dollars(n))
        print(f"{n:>6} {kl_of_best(n):>10.2f} {write:>10.3f} {judge:>10.3f}")


def main() -> None:
    tickets = [t for t in make_tickets(200, seed=777) if fits(t.prompt)][:100]
    pool = Pool(tickets, *answer_pool(tickets))
    qualities = {
        "right": pool.share(lambda text, ticket: text == ticket.reply),
        "wordy": pool.share(lambda text, _: FILLER in text),
    }
    right, wordy = qualities.values()
    print(f"start policy: right {right.mean():.2f}, wordy {wordy.mean():.2f}")
    print(f"tickets with a right answer in the pool: {right.amax(1).mean():.2f}")

    raw, held_out = human_replies(1_000, seed=2), human_replies(600, seed=99)
    sources = {
        "likes long": label(raw, likes_long=0.8, seed=0),
        "clear rule": raw,
        "rule + own answers": with_own_answers(raw),
    }
    own = sum(pair.flaw == "own" for pair in sources["rule + own answers"])
    print(f"pairs with an answer of the model: {own} of {len(raw)}")
    data, kinds = {}, {"any answer": [kind_of(*pair) for pair in pool.pairs]}
    for name, pairs in sources.items():
        judges = [train(pairs, seed) for seed in range(SEEDS)]
        accuracy = [pair_accuracy(judge, held_out) for judge in judges]
        pushed = [push(judge, pool, qualities) for judge in judges]
        runs = [curves for curves, _ in pushed]
        winners = [pair for _, best in pushed for pair in best]
        data[name], kinds[name] = runs, [kind_of(*pair) for pair in winners]
        print_runs(name, accuracy, runs)
        print_broken(winners)
    print("\nwinners at n = 64 " + "".join(f"{kind:>14}" for kind in KINDS))
    for name, found in kinds.items():
        print(f"{name:<18}" + shares(found))
    print_peaks(data)
    print_prices()
    results.save("ch16_preferences", {"sizes": SIZES, "runs": data})


if __name__ == "__main__":
    main()
