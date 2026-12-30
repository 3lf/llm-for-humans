import pytest

from llmeng.data import (
    TOPICS,
    make_preferences,
    make_tickets,
    split_by,
    split_unseen,
)
from llmeng.evaluate import WordCounter, macro_f1, paired_interval, spread


def baseline_f1(train, test) -> float:
    model = WordCounter(train)
    return macro_f1([t.label for t in test], [model.predict(t) for t in test])


def test_tickets_are_reproducible():
    assert make_tickets(50, seed=3) == make_tickets(50, seed=3)
    assert make_tickets(50, seed=3) != make_tickets(50, seed=4)


def test_word_counter_leaves_room_for_a_better_model():
    train, test = make_tickets(500, seed=1), make_tickets(500, seed=2)
    assert 0.55 < baseline_f1(train, test) < 0.85


def test_unseen_patterns_expose_memory():
    tickets = make_tickets(3_000, seed=1)
    by_customer = baseline_f1(*split_by(tickets, lambda t: t.customer))
    train, test = split_unseen(tickets)
    assert baseline_f1(train, test) < by_customer / 2


def test_unseen_patterns_do_not_leak():
    train, test = split_unseen(make_tickets(3_000, seed=1))
    held_out = {t.template for t in test}
    assert not held_out & {t.template for t in train}
    assert not held_out & {t.solved_template for t in train}


def test_split_keeps_groups_together():
    train, test = split_by(make_tickets(500), lambda t: t.customer)
    assert not {t.customer for t in train} & {t.customer for t in test}
    assert len(train) + len(test) == 500


def test_label_noise_changes_the_requested_share():
    tickets = make_tickets(4_000, seed=5, label_noise=0.2)
    wrong = sum(t.template not in TOPICS[t.label].problems for t in tickets)
    assert wrong / len(tickets) == pytest.approx(0.2, abs=0.02)


def test_label_noise_does_not_change_the_texts():
    clean, noisy = make_tickets(200, seed=5), make_tickets(200, seed=5, label_noise=0.3)
    assert [t.text for t in clean] == [t.text for t in noisy]
    assert [t.label for t in clean] != [t.label for t in noisy]


def test_preferences_have_one_known_flaw():
    for pair in make_preferences(100):
        assert pair.chosen != pair.rejected
        if pair.flaw == "wordy":
            assert len(pair.rejected) > len(pair.chosen)


def test_macro_f1_by_hand():
    truth, predicted = ["a", "a", "a", "b"], ["a", "a", "b", "b"]
    assert macro_f1(truth, predicted) == pytest.approx((0.8 + 2 / 3) / 2)
    assert macro_f1(truth, truth) == 1.0


def test_paired_interval_contains_the_mean_and_sees_a_real_gain():
    a, b = [0.0] * 60 + [1.0] * 40, [0.0] * 40 + [1.0] * 60
    mean, low, high = paired_interval(a, b)
    assert mean == pytest.approx(0.2)
    assert 0 < low < mean < high


def test_spread_shows_the_mean_and_both_ends():
    assert spread([0.5, 0.9, 0.7]) == "0.70 (0.50 to 0.90)"
    assert spread([1.0, 2.0], digits=0) == "2 (1 to 2)"
