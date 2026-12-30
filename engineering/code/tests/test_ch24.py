import math

import numpy as np
import pytest
import torch

from ch24_evaluation_release import (
    Check,
    Trial,
    _mcnemar_power,
    calibration_error,
    canary_size,
    confusion,
    corrected_share,
    decide,
    false_alarms,
    fit_temperature,
    found_share,
    frontier,
    gate_of,
    macro_f1_of,
    mcnemar,
    print_first_week,
    print_gate,
    softmax,
    tickets_needed,
)
from ch24_models import clean_label, rounded, three_parts
from llmeng.data import LABELS, make_tickets
from llmeng.evaluate import macro_f1


def test_macro_f1_from_counts_is_the_library_value():
    rng = np.random.default_rng(0)
    truth, answers = rng.integers(0, 5, (2, 400))
    names = [[LABELS[i] for i in x] for x in (truth, answers)]
    counts = confusion(truth, answers, rng.integers(0, 40, 400)).sum(0)
    assert macro_f1_of(counts) == pytest.approx(macro_f1(*names))


def test_mcnemar_looks_only_at_disagreement():
    old = np.array([True] * 10 + [False] * 5 + [True] * 1_000)
    new = np.array([False] * 10 + [True] * 5 + [True] * 1_000)
    assert mcnemar(old, new) == mcnemar(old[:15], new[:15])
    assert mcnemar(old[:15], new[:15]) == (10, 5, pytest.approx(0.30176, abs=1e-4))


def test_tickets_needed_uses_the_normal_approximation():
    n, rng = tickets_needed(disagree=0.1, change=0.02), np.random.default_rng(0)
    fixed, broken, _ = rng.multinomial(n, [0.06, 0.04, 0.9], 4_000).T
    significant = np.abs(fixed - broken) > 1.96 * np.sqrt(fixed + broken)
    assert significant.mean() == pytest.approx(0.8, abs=0.03)


def test_power_matches_the_exact_test_for_each_possible_split():
    tickets, disagree, change = 12, 0.8, 0.5
    fix = (disagree + change) / (2 * disagree)
    expected = 0.0
    for n in range(tickets + 1):
        weight = math.comb(tickets, n) * disagree**n * (1 - disagree) ** (tickets - n)
        for k in range(n + 1):
            new = np.arange(n) < k
            if mcnemar(~new, new)[2] <= 0.05:
                expected += weight * math.comb(n, k) * fix**k * (1 - fix) ** (n - k)
    for delta in (change, -change):
        assert _mcnemar_power(tickets, disagree, delta)[-1] == pytest.approx(expected)


def test_exact_power_first_reaches_80_percent_at_1605_tickets():
    power = _mcnemar_power(1_605, 0.019, 0.01)
    estimate = tickets_needed(0.019, 0.01)
    assert estimate == 1_488
    assert power[estimate] == pytest.approx(0.76485471)
    assert power[:-1].max() < 0.8 <= power[-1]


def test_rogan_gladen_recovers_the_true_share():
    judged = 0.7 * 0.9 + 0.3 * (1 - 0.8)
    share, low, high = corrected_share(judged, 1_000, 0.9, 0.8, labels=200)
    assert share == pytest.approx(0.7)
    assert low < share < high


def test_corrected_interval_holds_the_truth():
    rng, truth, inside = np.random.default_rng(0), 0.7, 0
    for _ in range(500):
        judged = rng.binomial(1_000, truth * 0.9 + 0.3 * 0.2) / 1_000
        errors = [rng.binomial(200, q) / 200 for q in (0.9, 0.8)]
        _, low, high = corrected_share(judged, 1_000, *errors, labels=200)
        inside += low <= truth <= high
    assert inside / 500 == pytest.approx(0.95, abs=0.03)


def test_no_judged_text_in_training_and_no_shared_customer():
    parts = three_parts(make_tickets(3_000, seed=1))
    for key in (lambda t: t.text, lambda t: t.customer):
        train, tune, test = ({key(t) for t in part} for part in parts)
        assert not train & (tune | test)
    assert not {t.customer for t in parts[1]} & {t.customer for t in parts[2]}


def test_label_noise_hurts_the_rarest_topic_most():
    tickets = make_tickets(6_000, seed=1, label_noise=0.08)
    truth = np.array([LABELS.index(t.label) for t in tickets])
    perfect = np.array([clean_label(t) for t in tickets])
    counts = confusion(truth, perfect, np.zeros(len(truth), int)).sum(0)
    rare = int(np.bincount(truth).argmin())
    assert (truth == perfect).mean() == pytest.approx(0.92, abs=0.02)
    assert found_share(counts, rare) < 0.8


def test_temperature_repairs_overconfidence():
    rng = np.random.default_rng(0)
    honest = rng.normal(0, 1.5, (4_000, 5))
    truth = np.array([rng.choice(5, p=p) for p in softmax(honest)])
    loud = 3 * honest
    assert fit_temperature(loud, truth) == pytest.approx(3, abs=0.2)
    errors = [
        calibration_error(softmax(loud, t).max(1), loud.argmax(1) == truth)
        for t in (1, 3)
    ]
    assert errors[1] < errors[0] / 4


def test_gate_has_three_answers():
    good = Check("a", (0.0, -0.004, 0.004), 0.01)
    wide = Check("b", (0.0, -0.02, 0.02), 0.01)
    bad = Check("c", (-0.03, -0.04, -0.02), 0.01)
    assert decide([good]) == "release"
    assert decide([good, wide]) == "collect more data"
    assert decide([good, wide, bad]) == "reject"


def test_frontier_keeps_every_defensible_option():
    options = {"fast": (3.0, 1.0), "good": (1.0, 3.0), "worse": (1.0, 2.0)}
    assert frontier(options) == ["fast", "good"]


def test_many_looks_raise_false_alarms():
    assert false_alarms(1) == pytest.approx(0.05, abs=0.015)
    assert false_alarms(14) > 0.15
    assert canary_size(0.02, 0.03) == pytest.approx(3_830, rel=0.02)


def test_gate_needs_complete_intervals():
    assert decide([]) == "collect more data"
    for change in [(0, 0, np.nan), (0, 0.1, -0.1), (np.inf, 0, 0.1)]:
        assert decide([Check("a", change, 0.01)]) == "collect more data"


def test_gate_tracks_cancellation_even_when_a_different_topic_is_rare(capsys):
    truth = np.arange(1_100) % len(LABELS)
    truth[::10] = LABELS.index("لغو")
    missing = truth.copy()
    missing[truth == LABELS.index("لغو")] = 0
    answers = dict.fromkeys(["old-0", "new-0", "int8", "int2"], truth)
    answers["int4"] = missing
    trial = Trial(truth, truth, np.arange(len(truth)) // 20, answers)
    checks = gate_of(trial, "int4")
    assert checks[1].verdict == "fail"
    assert checks[1].name == "cancellation"

    print_gate(trial)
    print_first_week(trial)
    report = capsys.readouterr().out
    assert "1,000 test tickets, 300 cancellations" in report
    assert "1,100 test tickets, 330 cancellations" in report
    assert "cancellation 30.0%" in " ".join(report.split())
    assert "rarest" not in report


def test_gate_needs_examples_of_cancellation():
    truth = np.arange(80) % 4
    answers = dict.fromkeys(["old-0", "new-0", "int4"], truth)
    trial = Trial(truth, truth, np.arange(len(truth)), answers)
    with np.errstate(all="raise"):
        checks = gate_of(trial, "int4")
    assert checks[1].verdict == "not sure"
    assert decide(checks) == "collect more data"


def test_no_correction_from_a_coin_flip():
    with pytest.raises(ValueError):
        corrected_share(0.5, 1_000, 0.5, 0.5, 200)


def test_zero_weights_stay_zero_after_rounding():
    model = torch.nn.Linear(32, 2, bias=False)
    with torch.no_grad():
        model.weight[0].zero_()
    result = rounded(model, 4)
    assert torch.equal(result.weight[0], model.weight[0])
    assert torch.isfinite(result.weight).all()


def test_sparse_customer_ids_do_not_add_customers():
    counts = confusion(np.array([1, 0, 0]), np.array([1, 0, 0]), np.array([3, 10, 3]))
    assert len(counts) == 2
    assert macro_f1_of(counts.sum(0)) == 1
