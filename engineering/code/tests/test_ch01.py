import pytest
import torch

from ch01_text_to_logits import (
    follow,
    generate,
    largest_change,
    linear,
    next_token_probs,
    notes,
    softmax,
)
from llmeng.model import GPT
from llmeng.specs import NOKHODI


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(NOKHODI).eval()


def test_path_by_hand_equals_the_model(model):
    arrays = follow(model, [5, 6, 7])
    assert arrays["embedding"].shape == (1, 3, 256)
    with torch.no_grad():
        assert torch.allclose(arrays["logits"], model(torch.tensor([[5, 6, 7]])))
    assert torch.allclose(arrays["probabilities"].sum(-1), torch.ones(1, 3))


def test_linear_never_mixes_two_tokens():
    x, w = torch.randn(4, 3), torch.randn(3, 5)
    changed = x.clone()
    changed[2] += 1
    assert torch.allclose(linear(x, w), x @ w, atol=1e-6)
    same = (linear(x, w) == linear(changed, w)).all(dim=1)
    assert same.tolist() == [True, True, False, True]


def test_softmax_uses_only_differences_and_does_not_overflow():
    logits = torch.tensor([200.0, 199.0, 198.5])
    assert softmax(logits).tolist() == pytest.approx([0.629, 0.231, 0.140], abs=1e-3)
    assert torch.allclose(softmax(logits), softmax(logits - 500))
    naive = logits.exp() / logits.exp().sum()
    assert naive.isnan().all()


def test_a_small_positive_temperature_can_give_zero_in_fp32():
    logits = torch.tensor([5.0, 2.0, -1.0], dtype=torch.float32)
    assert next_token_probs(logits, 0.0001).tolist() == [1.0, 0.0, 0.0]
    logits[1] = 5.0
    assert next_token_probs(logits, 0.0001).tolist() == [0.5, 0.5, 0.0]
    assert logits.argmax().item() == 0


def test_sampling_filters():
    probs = torch.tensor([0.5, 0.25, 0.15, 0.07, 0.03])
    logits = probs.log()
    kept = {
        name: int((next_token_probs(logits, **setting) > 0).sum())
        for name, setting in {
            "all": {},
            "top_k": {"top_k": 2},
            "top_p": {"top_p": 0.8},
            "min_p": {"min_p": 0.2},
            "hot top_p": {"top_p": 0.8, "temperature": 2.0},
        }.items()
    }
    assert kept == {"all": 5, "top_k": 2, "top_p": 3, "min_p": 3, "hot top_p": 4}
    hot = next_token_probs(logits, temperature=2.0)
    assert torch.allclose(hot, probs.sqrt() / probs.sqrt().sum())


def test_unfiltered_sampling_preserves_small_representable_probabilities():
    """cumsum rounds up to 1.0, so a cut at "1.0" would drop weak tokens."""
    logits = torch.randn(2_048, generator=torch.Generator().manual_seed(0)) * 2
    for temperature in (0.5, 1.0, 1.5):
        assert (next_token_probs(logits, temperature) > 0).all()


def test_notes_of_the_past_do_not_change(model):
    before, after = notes(model, [1, 2, 3, 4]), notes(model, [1, 2, 3, 4, 5])
    assert before.numel() == 4 * 2 * NOKHODI.layers * NOKHODI.d_model
    assert largest_change(before, after) < 1e-4
    assert largest_change(before, notes(model, [9, 2, 3, 4])) > 0.01


def test_generation_keeps_the_prompt_and_is_repeatable(model):
    once = generate(model, [3, 4], new_tokens=5, top_k=1)
    assert once[:2] == [3, 4] and len(once) == 7
    assert once == generate(model, [3, 4], new_tokens=5, top_k=1)
