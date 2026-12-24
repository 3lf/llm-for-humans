import math

import pytest
import torch

import ch16_best_to_weights
from ch16_dpo import best_policy, dpo_loss, dpo_policy
from ch16_policy import (
    ANSWER_LEN,
    QUESTION_LEN,
    answer_logp,
    decode_answers,
    encode_answers,
    encode_prompts,
    padded_example,
    sample,
)
from ch16_preferences import (
    SIZES,
    best_of_n,
    fit_peak,
    kind_of,
    kl_of_best,
    preference_loss,
)
from llmeng.data import make_preferences, make_tickets
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.tasks import ASSISTANT, END, IGNORE, PAD


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(NOKHODI).eval()


def test_dpo_finds_the_policy_of_the_formula_without_seeing_the_reward():
    reference, reward = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.0, 0.1, 0.2])
    expected = best_policy(reference, reward, beta=0.1)
    assert expected.tolist() == pytest.approx([0.179, 0.292, 0.529], abs=1e-3)
    assert torch.allclose(dpo_policy(reference, reward, 0.1), expected, atol=2e-3)


def test_dpo_loss_starts_at_ln_2_and_falls_when_both_answers_get_less_likely():
    ref_better, ref_worse = torch.tensor([-10.0]), torch.tensor([-11.0])
    start = dpo_loss(ref_better, ref_worse, ref_better, ref_worse, beta=0.1)
    assert start.item() == pytest.approx(math.log(2))
    later = dpo_loss(ref_better - 2, ref_worse - 5, ref_better, ref_worse, beta=0.1)
    assert later.item() == pytest.approx(0.554, abs=1e-3)


def test_preference_loss_ignores_a_shift_of_all_scores():
    better, worse = torch.tensor([1.0, 2.0]), torch.tensor([0.0, 3.0])
    shifted = preference_loss(better + 5, worse + 5)
    assert shifted.item() == pytest.approx(preference_loss(better, worse).item())


def test_best_of_n_matches_random_draws():
    rng = torch.Generator().manual_seed(0)
    scores = torch.rand(1, 12, generator=rng)
    quality = (torch.rand(1, 12, generator=rng) > 0.5).float()
    draws = [torch.randperm(12, generator=rng)[:4] for _ in range(20_000)]
    picked = [quality[0, d[scores[0, d].argmax()]].item() for d in draws]
    expected = sum(picked) / len(picked)
    assert best_of_n(scores, quality, 4) == pytest.approx(expected, abs=0.015)
    assert best_of_n(scores, quality, 1) == pytest.approx(quality.mean().item())


@torch.no_grad()
def test_answer_logp_does_not_count_padding(model):
    prompts, answers = encode_prompts(["تیکت: سلام"]), encode_answers([" مالی\n"])
    tokens = int((answers != PAD).sum())
    short = answer_logp(model, prompts, answers[:, :tokens])
    assert answer_logp(model, prompts, answers).item() == pytest.approx(
        short.item(), abs=1e-3
    )


def test_sample_stops_at_the_end_token():
    fixed = torch.tensor([[72, 105, END, 66, END]])

    class Writer:
        def generate(self, prompts, new_tokens, temperature):
            return torch.cat((prompts, fixed), dim=1)

    answers = sample(Writer(), encode_prompts(["x"]), ANSWER_LEN)
    assert answers.tolist() == [[72, 105, END, PAD, PAD]]
    assert decode_answers(answers) == ["Hi"]


def test_answers_start_at_the_same_column_in_training_and_in_sampling():
    ids, targets = padded_example("تیکت: سلام", " مالی\n")
    assert ids[:QUESTION_LEN] == encode_prompts(["تیکت: سلام"])[0].tolist()
    assert ids[QUESTION_LEN - 1] == ASSISTANT
    assert targets[:QUESTION_LEN] == [IGNORE] * QUESTION_LEN
    assert targets[-1] == END


def test_kind_of_names_each_planted_flaw():
    names = {"number": "other number", "topic": "other topic", "wordy": "wordy"}
    tickets = make_tickets(200, seed=3)
    for ticket, pair in zip(tickets, make_preferences(200, seed=3), strict=True):
        assert kind_of(pair.chosen, ticket) == "right"
        assert kind_of(pair.rejected, ticket) == names[pair.flaw]


def test_kl_of_best_of_n_against_random_ranks():
    ranks = torch.rand(200_000, 4, generator=torch.Generator().manual_seed(0))
    winners = ranks.amax(1)
    measured = (4 * winners**3).log().mean().item()  # density of the best of four
    assert kl_of_best(4) == pytest.approx(measured, abs=0.01)


def test_fit_peak_finds_the_coefficients_of_its_own_curve():
    d = torch.tensor([kl_of_best(n) for n in SIZES]).sqrt()
    alpha, beta, error = fit_peak((0.5 + d * (0.7 - 0.4 * d)).tolist())
    assert (alpha, beta) == pytest.approx((0.7, 0.4), abs=1e-3)
    assert error < 1e-3


def test_winners_keeps_the_best_answer_of_each_ticket(monkeypatch):
    monkeypatch.setattr(
        ch16_best_to_weights,
        "score_texts",
        lambda judge, prompts, texts: torch.tensor([float(len(t)) for t in texts]),
    )
    tickets = make_preferences(2, seed=0)
    texts = ["a", "bbb", "bb", "", "c", "cc", "ccc", "cccc"]
    assert ch16_best_to_weights.winners(None, tickets, texts) == ["bbb", "cccc"]
