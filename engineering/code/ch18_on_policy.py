"""Chapter 18: a student that continues its own text, and a teacher that follows it."""

import copy

import torch
from torch import Tensor

from ch18_distillation import kd_loss
from ch18_students import DEVICE, SEEDS, STUDENT, fit
from llmeng import results
from llmeng.evaluate import spread
from llmeng.model import GPT
from llmeng.train import load_base, sample_batch, split_corpus

PROMPT, NEW = 32, 48


@torch.no_grad()
def own_text(student: GPT, ids: Tensor, batch: int, rng: torch.Generator) -> Tensor:
    """Real prompts of 32 tokens, continued by the student with 48 tokens."""
    prompts, _ = sample_batch(ids, batch, PROMPT, rng)
    return student.generate(prompts.to(DEVICE), NEW, temperature=1.0)


def real_text(ids: Tensor, batch: int, rng: torch.Generator) -> Tensor:
    return sample_batch(ids, batch, PROMPT + NEW, rng)[0].to(DEVICE)


# region on-policy
def follow_teacher(student: GPT, teacher: GPT, ids: Tensor, own: bool, seed: int):
    """Reverse KL to the teacher. own: the student wrote the text it is judged on."""
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    def loss_of() -> Tensor:
        text = own_text(student, ids, 16, rng) if own else real_text(ids, 16, rng)
        with torch.no_grad():
            goal = teacher(text[:, :-1])[:, PROMPT - 1 :].float()
        mine = student(text[:, :-1])[:, PROMPT - 1 :].float()
        # kd_loss(q, p) is KL(p || q): the exchanged arguments give the reverse KL.
        return kd_loss(goal, mine).mean()

    fit(student, loss_of, steps=100, lr=1e-3)


# endregion


@torch.no_grad()
def distance(student: GPT, teacher: GPT, text: Tensor) -> Tensor:
    """KL(student || teacher) at each generated position, averaged over the batch."""
    mine, goal = student(text[:, :-1]).float(), teacher(text[:, :-1]).float()
    return kd_loss(goal, mine).mean(0)[PROMPT - 1 :].cpu()


def compare(student: GPT, teacher: GPT, val_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Distance on real text, and on text that the student wrote."""
    rng = torch.Generator().manual_seed(7)
    torch.manual_seed(7)
    real = distance(student, teacher, real_text(val_ids, 256, rng))
    return real, distance(student, teacher, own_text(student, val_ids, 256, rng))


def first_student(teacher: GPT, ids: Tensor, seed: int) -> GPT:
    """200 steps of ordinary distillation on real text."""
    torch.manual_seed(seed)
    student = GPT(STUDENT).to(DEVICE)
    rng = torch.Generator().manual_seed(seed)

    def loss_of() -> Tensor:
        text = sample_batch(ids, 16, 128, rng)[0].to(DEVICE)
        with torch.no_grad():
            goal = teacher(text).float()
        return kd_loss(student(text).float(), goal).mean()

    fit(student, loss_of, steps=200, lr=2e-3)
    return student


def main() -> None:
    teacher, (train_ids, val_ids) = load_base(), split_corpus()
    curves: dict[str, list[tuple[Tensor, Tensor]]] = {
        name: []
        for name in ("start", "100 steps on real text", "100 steps on own text")
    }
    for seed in SEEDS:
        start = first_student(teacher, train_ids, seed)
        curves["start"].append(compare(start, teacher, val_ids))
        for name, own in list(zip(curves, (None, False, True), strict=True))[1:]:
            student = copy.deepcopy(start)
            follow_teacher(student, teacher, train_ids, own, seed)
            curves[name].append(compare(student, teacher, val_ids))

    print(f"KL(student || teacher) for each token, {NEW} tokens after a real prompt")
    print("mean and range of three seeds")
    print(f"{'':<24} {'on real text':>20} {'on own text':>20}")
    for name, runs in curves.items():
        cells = []
        for column in (0, 1):
            cells.append(spread([run[column].mean().item() for run in runs]))
        print(f"{name:<24} {cells[0]:>20} {cells[1]:>20}")
    first, last = (
        sum(run[1][part].mean().item() for run in curves["start"]) / len(SEEDS)
        for part in (slice(0, 16), slice(-16, None))
    )
    print(f"start, own text: first 16 tokens {first:.2f}, last 16 tokens {last:.2f}")
    gains = [
        (real[1].mean() - own[1].mean()).item()
        for real, own in zip(*list(curves.values())[1:], strict=True)
    ]
    print("gain of own text, seed by seed:", " ".join(f"{g:.2f}" for g in gains))
    results.save(
        "ch18_on_policy",
        {
            name: [[c.tolist() for c in run] for run in runs]
            for name, runs in curves.items()
        },
    )


if __name__ == "__main__":
    main()
