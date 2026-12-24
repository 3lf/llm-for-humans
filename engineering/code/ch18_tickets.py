"""Chapter 18: a teacher with few labels, and a small student with many tickets."""

import sys
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor

from ch18_students import DEVICE, SEEDS, STUDENT
from llmeng import results
from llmeng.data import LABELS, Ticket, make_tickets, split_by
from llmeng.evaluate import WordCounter, low_high, topic_f1
from llmeng.model import GPT
from llmeng.tasks import (
    all_topic_logits,
    encode_chat,
    predict_topics,
    sft,
    topic_logits,
)
from llmeng.train import load_base, lr_at, make_optimizer

POOL, TEST = 4_000, 1_000


# region topic-student
def learn_topics(tickets: list[Ticket], goal: Tensor, seed: int) -> GPT:
    """goal: a probability for each topic. A one-hot row is an ordinary label."""
    model, steps = load_base(STUDENT), 300
    rng = torch.Generator().manual_seed(seed)
    optimizer = make_optimizer(model, lr=1e-3)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, 1e-3, warmup=15)
        chosen = torch.randint(len(tickets), (32,), generator=rng)
        logits = topic_logits(model, [tickets[i] for i in chosen.tolist()])
        loss = F.cross_entropy(logits, goal[chosen.to(DEVICE)])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


# endregion


def one_hot(labels: list[str]) -> Tensor:
    index = torch.tensor([LABELS.index(label) for label in labels], device=DEVICE)
    return F.one_hot(index, len(LABELS)).float()


def hesitation(pool: list[Ticket], probs: Tensor) -> int:
    """A ticket with a right teacher that gives about 0.7 to its first choice."""
    truth = one_hot([t.label for t in pool]).argmax(-1)
    wrong = (probs.argmax(-1) != truth).float()
    return int(((probs.amax(-1) - 0.7).abs() + wrong).argmin())


def print_example(teacher: GPT, example: Ticket) -> dict:
    logits = topic_logits(teacher, [example])[0].tolist()
    print("\none ticket, its topic, and the probabilities of the teacher")
    print(example.text)
    for t in (1, 3):
        shares = (torch.tensor(logits) / t).softmax(-1).tolist()
        cells = zip(LABELS, shares, strict=True)
        print(f"T = {t}   " + "  ".join(f"{label} {p:.3f}" for label, p in cells))
    return {"text": example.text, "label": example.label, "logits": logits}


def main(labeled: int) -> None:
    train, held_out = split_by(make_tickets(6_000, seed=1), lambda t: t.customer)
    pool, test = train[:POOL], held_out[:TEST]
    few = pool[:labeled]
    print(f"macro F1 on {len(test):,} new tickets; the teacher saw {labeled} labels")
    record = {"words": topic_f1(test, [WordCounter(few).predict(t) for t in test])}
    print(f"{f'word counter, {labeled} labels':<30} {record['words']:.2f}")

    teacher = load_base()
    data = [encode_chat(t.prompt, t.answer) for t in few]
    sft(teacher, data, steps=200, lr=3e-4, seed=0)
    record["teacher"] = topic_f1(test, predict_topics(teacher, test))
    print(f"{'teacher':<30} {record['teacher']:.2f}")

    guess = all_topic_logits(teacher, pool)
    probs = guess.softmax(-1)
    choice = [LABELS[i] for i in guess.argmax(-1).tolist()]
    sure = (probs.amax(-1) > 0.95).float().mean().item()
    print(f"it gives more than 0.95 to one topic for {100 * sure:.0f}% of the pool")
    own = probs[:labeled].amax(-1).mean().item()
    print(f"on its own {labeled} tickets the first choice gets {own:.3f} on average")
    arms = {
        f"student, {labeled} labels": (few, one_hot([t.label for t in few])),
        f"student, {labeled} teacher probs": (few, probs[:labeled]),
        f"student, {POOL:,} teacher topics": (pool, one_hot(choice)),
        f"student, {POOL:,} teacher probs": (pool, probs),
        f"student, {POOL:,} labels": (pool, one_hot([t.label for t in pool])),
    }
    for name, (tickets, goal) in arms.items():
        students = [learn_topics(tickets, goal, seed) for seed in SEEDS]
        runs = [topic_f1(test, predict_topics(student, test)) for student in students]
        record[name] = runs
        print(f"{name:<30} {fmean(runs):.2f}   ({low_high(runs)})", flush=True)
    record["example"] = print_example(teacher, pool[hesitation(pool, probs)])
    results.save(
        "ch18_tickets" if labeled == 200 else f"ch18_tickets_{labeled}", record
    )


if __name__ == "__main__":
    main(labeled=int(sys.argv[1]) if len(sys.argv) > 1 else 200)
