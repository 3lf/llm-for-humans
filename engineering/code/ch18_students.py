"""Chapter 18: one student on one text, with four different targets for each token."""

from collections.abc import Callable
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor

from ch18_distillation import kd_loss
from llmeng import results
from llmeng.evaluate import low_high
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.train import (
    load_base,
    lr_at,
    make_optimizer,
    pick_device,
    sample_batch,
    split_corpus,
    val_loss,
)

# One eighth of the parameters of the teacher.
STUDENT = NOKHODI.with_(
    name="student", layers=1, d_model=128, heads=2, kv_heads=2, d_ff=384
)
DEVICE = pick_device()
SEEDS = (0, 1, 2)
SIGNALS = (
    "real next token",
    "one teacher sample",
    "teacher distribution",
    "teacher distribution, T = 2",
)


def fit(model: GPT, loss_of: Callable[[], Tensor], steps: int, lr: float) -> float:
    """Train in place. Returns the lowest validation loss, checked every 50 steps."""
    optimizer, best = make_optimizer(model, lr), float("inf")
    _, val_ids = split_corpus()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, lr, warmup=steps // 20)
        loss = loss_of()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 49:
            best = min(best, val_loss(model, val_ids))
    return best


# region text-student
def text_student(signal: str, teacher: GPT, ids: Tensor, seed: int) -> float:
    """Same student, same text, same steps. Only the target of a token changes."""
    torch.manual_seed(seed)
    student = GPT(STUDENT).to(DEVICE)
    rng = torch.Generator().manual_seed(seed)

    def loss_of() -> Tensor:
        inputs, targets = (t.to(DEVICE) for t in sample_batch(ids, 16, 128, rng))
        logits = student(inputs).float().flatten(0, 1)
        if signal == "real next token":
            return F.cross_entropy(logits, targets.flatten())
        with torch.no_grad():
            goal = teacher(inputs).float().flatten(0, 1)
        if signal == "one teacher sample":
            return F.cross_entropy(logits, goal.softmax(-1).multinomial(1)[:, 0])
        return kd_loss(logits, goal, 2.0 if signal.endswith("T = 2") else 1.0).mean()

    return fit(student, loss_of, steps=300, lr=2e-3)


# endregion


def main() -> None:
    teacher, (train_ids, val_ids) = load_base(), split_corpus()
    goal = val_loss(teacher, val_ids)
    print(f"teacher {NOKHODI.params:,} parameters, validation loss {goal:.2f}")
    print(f"student {STUDENT.params:,} parameters; best validation loss, three seeds")
    record = {"teacher": goal}
    for size in (10_000, len(train_ids)):
        print(f"-- {size:,} tokens of text")
        for signal in SIGNALS:
            runs = [text_student(signal, teacher, train_ids[:size], s) for s in SEEDS]
            record[f"{signal}/{size}"] = runs
            row = f"{signal:<30} {fmean(runs):.2f}   ({low_high(runs)})"
            print(row, flush=True)
    results.save("ch18_students", record)


if __name__ == "__main__":
    main()
