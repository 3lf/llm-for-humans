"""Chapter 24: train the candidates once and save what each one answered.

The statistics of the chapter need only the answers, so they run without a model.
Six short trainings: about 45 seconds on a laptop GPU.
"""

import copy

import torch
from torch import Tensor

from llmeng import results
from llmeng.data import LABELS, TOPICS, Ticket, load_tokenizer, make_tickets, split_by
from llmeng.evaluate import WordCounter, macro_f1
from llmeng.model import GPT
from llmeng.tasks import all_topic_logits, collate, encode_chat, sft
from llmeng.train import load_base

RECIPES = {"old": 2_000, "new": 10_000}  # training tickets of each version
STEPS, LR = 200, 3e-4
LABEL_NOISE = 0.08  # people disagree with each other about some tickets too


# region clean-split
def three_parts(pool: list[Ticket]) -> tuple[list[Ticket], list[Ticket], list[Ticket]]:
    """No customer is on two sides, and no judged text is in the training part."""
    train, rest = split_by(pool, lambda t: t.customer, test_share=5_000 / 17_000)
    test, tune = split_by(rest, lambda t: t.customer, test_share=0.2)
    judged = {t.text for t in test + tune}
    return [t for t in train if t.text not in judged], tune, test


# endregion


def fine_tune(tickets: list[Ticket], seed: int, steps: int = STEPS) -> GPT:
    model = load_base()
    sft(model, [encode_chat(t.prompt, t.answer) for t in tickets], steps, LR, seed)
    return model.eval()


@torch.no_grad()
def rounded(model: GPT, bits: int, group: int = 32) -> GPT:
    """A copy whose matrices are rounded: one scale for each group of 32 weights."""
    model, top = copy.deepcopy(model), 2 ** (bits - 1) - 1
    for weight in {id(p): p for p in model.parameters() if p.ndim == 2}.values():
        groups = weight.view(-1, group)
        scale = groups.abs().amax(dim=1, keepdim=True) / top
        scale.masked_fill_(scale == 0, 1)
        weight.copy_(((groups / scale).round() * scale).view_as(weight))
    return model


@torch.no_grad()
def writes_a_topic(model: GPT, tickets: list[Ticket]) -> float:
    """Share of the tickets where the free first token is one of the five topics."""
    device = next(model.parameters()).device
    known = {load_tokenizer().encode(f" {label}")[0] for label in LABELS}
    good = 0
    for i in range(0, len(tickets), 128):
        chats = [encode_chat(t.prompt, "") for t in tickets[i : i + 128]]
        inputs, _ = collate(chats, device)
        last = torch.tensor([len(ids) - 2 for ids, _ in chats], device=device)
        rows = torch.arange(len(chats), device=device)
        written = model(inputs)[rows, last].argmax(-1).tolist()
        good += sum(token in known for token in written)
    return good / len(tickets)


def clean_label(ticket: Ticket) -> int:
    """The topic before the label noise. Only invented data lets us look here."""
    return next(
        i for i, x in enumerate(LABELS) if ticket.template in TOPICS[x].problems
    )


def digits(indices: list[int]) -> str:
    """Predictions as one digit for each ticket: 4,000 answers in one line."""
    return "".join(map(str, indices))


def topics_of(logits: Tensor) -> list[str]:
    return [LABELS[i] for i in logits.argmax(-1).tolist()]


def number_rows(values: Tensor) -> list[str]:
    """One line of text for each ticket: a small file that people can still read."""
    return [" ".join(f"{v:.2f}" for v in row) for row in values.tolist()]


def print_score(name: str, tickets: list[Ticket], answers: list[str]) -> str:
    """Print two scores and return the answers in the form that we save."""
    truth = [t.label for t in tickets]
    right = sum(a == b for a, b in zip(truth, answers, strict=True)) / len(truth)
    score = macro_f1(truth, answers)
    print(f" {name:<14} accuracy {100 * right:.1f}   macro F1 {100 * score:.1f}")
    return digits([LABELS.index(a) for a in answers])


def main() -> None:
    pool = make_tickets(17_000, seed=24, label_noise=LABEL_NOISE)
    train, tune, test = three_parts(pool)
    judged = {t.customer for t in test + tune}
    others = {t.text for t in pool if t.customer not in judged}
    copies = sum(t.text in others for t in test)
    print(f"{len(train):,} train, {len(tune):,} tuning, {len(test):,} test tickets")
    print(f"before cleaning, {copies} test tickets were in the training text,")
    print("word for word, although no customer is on both sides")

    saved = {}
    counter = WordCounter(train)
    saved["words"] = print_score(
        "word counter", test, [counter.predict(t) for t in test]
    )
    for name, count in RECIPES.items():
        for seed in range(3):
            model = fine_tune(train[:count], seed)
            logits = all_topic_logits(model, test)
            saved[f"{name}-{seed}"] = print_score(
                f"{name}, seed {seed}", test, topics_of(logits)
            )
            if name == "new" and seed == 0:
                chosen, chosen_logits = model, logits
    free = {}
    for bits in (16, 8, 4, 2):
        candidate = rounded(chosen, bits) if bits < 16 else chosen
        free[bits] = 100 * writes_a_topic(candidate, test)
        if bits < 16:
            answers = topics_of(all_topic_logits(candidate, test))
            saved[f"int{bits}"] = print_score(f"new, INT{bits}", test, answers)
    print("the free first token is one of the five topics, %")
    print(" " + "   ".join(f"{bits} bits: {share:.1f}" for bits, share in free.items()))

    results.save(
        "ch24_models",
        {
            "truth": digits([LABELS.index(t.label) for t in test]),
            "clean": digits([clean_label(t) for t in test]),
            "customers": " ".join(str(t.customer) for t in test),
            "answers": saved,
            "logits": number_rows(chosen_logits),
            "tune_truth": digits([LABELS.index(t.label) for t in tune]),
            "tune_logits": number_rows(all_topic_logits(chosen, tune)),
        },
    )


if __name__ == "__main__":
    main()
