"""Chapter 18: what a student loses when the teacher shows only its top k tokens."""

import torch
from torch import Tensor

from ch18_students import DEVICE, SEEDS, STUDENT, fit
from llmeng import results
from llmeng.evaluate import spread
from llmeng.model import GPT
from llmeng.train import load_base, sample_batch, split_corpus

TEXT = 10_000  # with little text, the student depends most on its teacher


# region top-k
def top_k_loss(student: Tensor, teacher: Tensor, k: int) -> Tensor:
    """KL on the k best tokens of the teacher, and one cell for all the rest."""
    log_p, ids = teacher.log_softmax(-1).topk(k)
    log_q = student.log_softmax(-1).gather(-1, ids)

    def with_rest(logs: Tensor) -> Tensor:
        rest = 1 - logs.exp().sum(-1, keepdim=True)
        return torch.cat((logs, rest.clamp(min=1e-6).log()), -1)

    log_p, log_q = with_rest(log_p), with_rest(log_q)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


# endregion


def top_k_student(teacher: GPT, ids: Tensor, k: int, seed: int) -> float:
    """The student of ch18_students.py, but it sees only k tokens of the teacher."""
    torch.manual_seed(seed)
    student = GPT(STUDENT).to(DEVICE)
    rng = torch.Generator().manual_seed(seed)

    def loss_of() -> Tensor:
        inputs = sample_batch(ids, 16, 128, rng)[0].to(DEVICE)
        with torch.no_grad():
            goal = teacher(inputs).float()
        return top_k_loss(student(inputs).float(), goal, k).mean()

    return fit(student, loss_of, steps=300, lr=2e-3)


@torch.no_grad()
def coverage(teacher: GPT, ids: Tensor, k: int) -> float:
    """Mean probability that the teacher gives to its k best tokens."""
    tokens = sample_batch(ids, 16, 128, torch.Generator().manual_seed(0))[0]
    probs = teacher(tokens.to(DEVICE)).float().softmax(-1)
    return probs.topk(k).values.sum(-1).mean().item()


def main() -> None:
    teacher, (train_ids, _) = load_base(), split_corpus()
    text, vocab = train_ids[:TEXT], teacher.spec.vocab
    print(f"student trained on {TEXT:,} tokens; best validation loss, three seeds")
    print("teacher shows   its probability   loss of the student")
    record = {}
    for k in (8, 32, 256, vocab):
        runs = [top_k_student(teacher, text, k, seed) for seed in SEEDS]
        share = coverage(teacher, text, k)
        record[k] = {"coverage": share, "runs": runs}
        print(f"top {k:>5,} {100 * share:>18.0f}%   {spread(runs)}", flush=True)
    results.save("ch18_top_k", record)


if __name__ == "__main__":
    main()
