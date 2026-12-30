import pytest
import torch

from ch18_choice import gpus, ticket_ms
from ch18_distillation import (
    bell,
    best_bell,
    entropy,
    gradient_norm,
    kd_loss,
    off_path,
    sampled_loss,
)
from ch18_top_k import top_k_loss
from llmeng.specs import REF_3B, REF_8B

TEACHER, STUDENT = torch.tensor([4.0, 2.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])


def test_gradient_is_probability_difference_over_temperature():
    for t in (1.0, 3.0):
        student = STUDENT.clone().requires_grad_()
        kd_loss(student, TEACHER, t).backward()
        by_hand = t * ((STUDENT / t).softmax(-1) - (TEACHER / t).softmax(-1))
        assert torch.allclose(student.grad, by_hand, atol=1e-6)


def test_t_squared_keeps_the_gradient_size():
    raw = [gradient_norm(STUDENT, TEACHER, t) for t in (4, 16)]
    assert raw[0] / raw[1] == pytest.approx(16, rel=0.02)


def test_high_temperature_compares_centred_logits():
    student = STUDENT.clone().requires_grad_()
    kd_loss(student, TEACHER, 1_000.0).backward()
    gap = (STUDENT - STUDENT.mean()) - (TEACHER - TEACHER.mean())
    assert torch.allclose(student.grad, gap / 3, atol=1e-2)


def test_loss_on_teacher_samples_is_kl_plus_entropy():
    expected = kd_loss(STUDENT, TEACHER).item() + entropy(TEACHER)
    assert sampled_loss(STUDENT, TEACHER, 500_000) == pytest.approx(expected, abs=5e-3)


def test_reverse_kl_picks_one_peak_and_forward_kl_covers_both():
    x = torch.arange(100).float()
    peaks = 0.6 * bell(x, 25, 4) + 0.4 * bell(x, 70, 4)
    center, width = best_bell(peaks, x, forward=False)
    assert (center, width) == (25, 4)
    center, width = best_bell(peaks, x, forward=True)
    assert 35 < center < 50 and width > 15


def test_off_path_share_has_a_closed_form():
    assert off_path(0.01, 0.0, 200)[-1] == pytest.approx(1 - 0.99**200)
    assert off_path(0.01, 0.05, 1_000)[-1] == pytest.approx(0.01 / 0.06)


def test_kl_of_a_whole_answer_is_the_sum_over_text_of_its_first_model():
    """All answers of two tokens: the model on the left of the KL writes the text."""
    rng = torch.Generator().manual_seed(0)
    first = torch.randn(2, 5, generator=rng)  # [model, first token]
    second = torch.randn(2, 5, 5, generator=rng)  # [model, first token, second token]
    p, q = first[0].softmax(-1), first[1].softmax(-1)
    joint = [
        first[m].log_softmax(-1)[:, None] + second[m].log_softmax(-1) for m in (0, 1)
    ]
    later = kd_loss(second[1], second[0]), kd_loss(second[0], second[1])

    forward = (joint[0].exp() * (joint[0] - joint[1])).sum()
    assert torch.allclose(forward, kd_loss(first[1], first[0]) + (p * later[0]).sum())
    reverse = (joint[1].exp() * (joint[1] - joint[0])).sum()
    assert torch.allclose(reverse, kd_loss(first[0], first[1]) + (q * later[1]).sum())


def test_top_k_loss_grows_to_the_full_kl():
    rng = torch.Generator().manual_seed(0)
    student, teacher = torch.randn(2, 4, 64, generator=rng)
    few, more = (top_k_loss(student, teacher, k) for k in (4, 32))
    full = kd_loss(student, teacher)
    assert (few <= more + 1e-5).all() and (more <= full + 1e-5).all()
    assert torch.allclose(top_k_loss(student, teacher, 64), full, atol=1e-4)


def test_a_cached_prefix_removes_most_of_the_advantage_of_the_student():
    def gain(cached: int) -> float:
        big, small = (
            sum(ticket_ms(spec, bits, 64, cached))
            for spec, bits in ((REF_8B, 5.0), (REF_3B, 16))
        )
        return big / small

    assert gain(0) > 1.5 > 1.25 > gain(800)
    assert gpus(15, 20.0) == 1 and gpus(150, 20.0) == 8
