from collections import namedtuple
from itertools import product

import pytest
import torch

import ch17_grpo as grpo
from ch17_patched_verifier import pass_at_k, patched, vote
from ch17_rl_reasoning import (
    contains_number,
    false_accepts,
    gradient_stats,
    group_advantage,
    learn,
    ppo_objective,
    signal_share,
    strict,
)
from llmeng.data import LABELS, TOPICS, make_tickets

Fake = namedtuple("Fake", "reply")


def test_a_baseline_changes_the_noise_and_not_the_mean():
    probs, rewards = torch.tensor([0.2, 0.5, 0.3]), torch.tensor([10.0, 11.0, 10.0])
    mean, noisy = gradient_stats(probs, rewards, 0.0)
    same, calm = gradient_stats(probs, rewards, 10.5)
    assert torch.allclose(mean, same, atol=1e-5)
    assert calm < noisy / 100


def test_group_mean_as_baseline_shrinks_the_gradient_by_one_over_g():
    p, group, total = 0.3, 4, 0.0
    for rewards in product((0, 1), repeat=group):
        chance = torch.tensor([p if r else 1 - p for r in rewards]).prod()
        mean = sum(rewards) / group
        grads = [(r - mean) * (r - p) for r in rewards]  # d log pi / d logit = r - p
        total += chance * sum(grads) / group
    assert total.item() == pytest.approx(p * (1 - p) * (1 - 1 / group))


def test_group_advantage_and_signal_share():
    one_right = group_advantage(torch.tensor([[1.0] + [0.0] * 7]))[0]
    assert one_right[0].item() == pytest.approx(2.65, abs=0.01)
    assert group_advantage(torch.ones(1, 8)).abs().max() == 0
    groups = [sum(g) for g in product((0, 1), repeat=8)]
    mixed = sum(0 < s < 8 for s in groups) / len(groups)
    assert signal_share(0.5, 8) == pytest.approx(mixed)


def test_clip_removes_the_gradient_only_in_the_direction_of_the_gain():
    ratio = torch.tensor([0.5, 1.5], requires_grad=True)
    ppo_objective(ratio, 1.0).sum().backward()
    assert ratio.grad.tolist() == [1.0, 0.0]


def test_strict_verifier_accepts_every_right_reply_and_no_wrong_one():
    assert all(strict(t.reply, t.label) for t in make_tickets(300, seed=3))
    assert all(passed == 0 for passed, _ in false_accepts(strict).values())
    assert contains_number(TOPICS[LABELS[0]].rule, LABELS[2])  # the hidden substring


def test_patched_verifier_closes_the_hole_that_training_found():
    spliced = " ارسال\nجواب: اگه بسته تا پنج روز کاری به کارتت برمی‌گرده.\n"
    assert strict(spliced, "ارسال")
    assert not patched(spliced, "ارسال")
    assert all(patched(t.reply, t.label) for t in make_tickets(300, seed=3))


@pytest.mark.parametrize("show_examples", [True, False])
def test_reward_and_examples_use_the_same_draw(monkeypatch, capsys, show_examples):
    ticket = make_tickets(1)[0]
    monkeypatch.setattr(grpo, "SEEDS", 1)
    monkeypatch.setattr(grpo, "STEPS", 0)
    monkeypatch.setattr(grpo, "test_tickets", lambda: [ticket])
    monkeypatch.setattr(grpo, "train", lambda *args: (None, []))
    monkeypatch.setattr(grpo, "write", lambda *args: [["A", "B", "C"]])
    draws = iter([False, False, True])
    grpo.train_and_report(
        lambda *_: next(draws), repeats=3, show_examples=show_examples
    )
    text = capsys.readouterr().out
    assert "reward 0.33" in text
    assert f"{ticket.label}: A" not in text
    assert (f"{ticket.label}: C" in text) == show_examples


def test_pass_at_k_and_vote_on_a_known_pool():
    rows, tickets = [["a", "a", "b", "c"]], [Fake("b")]
    assert pass_at_k(rows, tickets, 1) == pytest.approx(0.25)
    assert pass_at_k(rows, tickets, 4) == 1.0
    assert vote(rows, tickets, 4) == 0.0


def test_the_baseline_makes_a_constant_in_the_reward_harmless():
    shifted = torch.tensor([10.0, 11.0, 10.0])
    ends = [learn(shifted, 101, 0.1, True, seed)[-1][1] for seed in range(20)]
    lottery = [learn(shifted, 101, 0.1, False, seed)[-1][1] for seed in range(20)]
    assert min(ends) > 0.75
    assert min(lottery) < 0.1
