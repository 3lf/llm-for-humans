"""Two blocks that the book shows: QK-norm and on-policy distillation."""

import pytest
import torch

import ch18_on_policy
from ch13_qknorm import WatchedAttention
from ch18_on_policy import follow_teacher, real_text
from llmeng.model import GPT, rope_angles
from llmeng.specs import NOKHODI


@torch.no_grad()
def test_qk_norm_limits_every_score():
    """Two vectors of length sqrt(d) give at most sqrt(d) after the division."""
    torch.manual_seed(0)
    x = 100 * torch.randn(2, 16, NOKHODI.d_model)
    angles, limit = rope_angles(NOKHODI.head_dim, torch.arange(16)), 8.0
    largest = []
    for qk_norm in (True, False):
        attention = WatchedAttention(NOKHODI, 0, qk_norm)
        attention(x, angles)
        largest.append(attention.largest)
    assert largest[0] <= limit + 1e-3 < largest[1]


def test_the_student_minimizes_the_reverse_kl(monkeypatch):
    losses = []
    monkeypatch.setattr(
        ch18_on_policy, "fit", lambda _, loss_of, **settings: losses.append(loss_of())
    )
    torch.manual_seed(0)
    student, teacher = (GPT(ch18_on_policy.STUDENT) for _ in range(2))
    with torch.no_grad():  # far from the student, so the two directions differ
        teacher.embed.weight.mul_(8)
    student, teacher = (
        student.to(ch18_on_policy.DEVICE),
        teacher.to(ch18_on_policy.DEVICE),
    )
    ids = torch.randint(0, 2_048, (500,))
    follow_teacher(student, teacher, ids, own=False, seed=3)
    text = real_text(ids, 16, torch.Generator().manual_seed(3))[:, :-1]
    log_s, log_t = (
        model(text)[:, ch18_on_policy.PROMPT - 1 :].float().log_softmax(-1)
        for model in (student, teacher)
    )
    reverse = (log_s.exp() * (log_s - log_t)).sum(-1).mean()
    forward = (log_t.exp() * (log_t - log_s)).sum(-1).mean()
    assert losses[0].item() == pytest.approx(reverse.item(), rel=1e-3)
    assert abs(forward - reverse) > 0.05 * reverse
