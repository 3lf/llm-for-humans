import numpy as np
import pytest

from ch06_fit import BUDGETS, fit_law, model_sizes, run_grid, valley_bottom
from ch06_scaling_laws import PUBLISHED, REFIT, Law, device_hours, training_flops
from llmeng.specs import REF_8B


def test_training_is_six_flop_per_multiplied_weight_and_token():
    flops = training_flops(REF_8B, tokens=1_000)
    assert flops == pytest.approx(6 * REF_8B.multiplied_params * 1_000)


def test_hours_match_the_numbers_of_chapter_12():
    hours = [device_hours(training_flops(REF_8B, d)) for d in (160e9, 15e12)]
    assert hours[0] == pytest.approx(5_000, rel=0.02)
    assert hours[1] == pytest.approx(470_000, rel=0.02)


@pytest.mark.parametrize("flops", [1e20, 1e23, 1e26])
def test_formula_finds_the_bottom_of_the_valley(flops):
    n, d = REFIT.optimum(flops)
    assert 6 * n * d == pytest.approx(flops)
    assert REFIT.search(flops) == pytest.approx(n, rel=1e-3)
    marginal_n = REFIT.alpha * REFIT.A * n**-REFIT.alpha
    marginal_d = REFIT.beta * REFIT.B * d**-REFIT.beta
    assert marginal_n == pytest.approx(marginal_d)


def test_more_serving_means_a_smaller_model_at_equal_loss():
    target = REFIT.loss(*REFIT.optimum(1e23))
    sizes = [REFIT.lifetime_best(target, s)[0] for s in (0, 1e12, 1e13)]
    assert sizes[0] == pytest.approx(REFIT.optimum(1e23)[0], rel=1e-3)
    assert sizes[0] > sizes[1] > sizes[2]  # equal sizes would mean that serving is free
    n, d = REFIT.lifetime_best(target, 1e13)
    assert REFIT.loss(n, d) == pytest.approx(target)


def test_a_straight_line_or_a_flat_curve_has_no_clear_minimum():
    sizes = model_sizes(6e18, 9)
    x = np.log(sizes)
    with np.errstate(over="raise", divide="raise"):
        for loss in (5 - x / 10, 5 + x / 10, 5 + 1e-12 * (x - x.mean()) ** 2):
            assert np.isnan(valley_bottom(sizes, loss))


def test_the_minimum_must_be_inside_the_grid():
    sizes = model_sizes(6e18, 9)
    x = np.log(sizes)
    for bottom in (x.min() - 1, x.max() + 1):
        assert np.isnan(valley_bottom(sizes, (x - bottom) ** 2))
    curve = (x - x.mean()) ** 2
    assert np.isnan(valley_bottom(sizes, -curve))
    assert valley_bottom(sizes, curve) == pytest.approx(sizes[4])


def test_noiseless_runs_give_back_the_true_exponent():
    slope, _ = fit_law(run_grid(np.random.default_rng(0), noise=0.0))
    truth = REFIT.beta / (REFIT.alpha + REFIT.beta)
    assert slope == pytest.approx(truth, abs=0.002)
    assert len(BUDGETS) >= 5


def test_numbers_of_the_exercise_answers():
    assert REFIT.loss(3e9, 60e9) == pytest.approx(2.299, abs=5e-4)
    assert REFIT.loss(6e9, 30e9) == pytest.approx(2.315, abs=5e-4)
    rounded = Law(1.69, 406.4, 0.34, 410.7, 0.28)
    ratios = [
        d / n for n, d in (law.optimum(3e21) for law in (PUBLISHED, rounded, REFIT))
    ]
    assert ratios == pytest.approx([37.4, 55.7, 21.0], abs=0.05)
    n, d = REFIT.optimum(3e21)
    for size, tokens in ((2.44e9, 258e9), (1.71e9, 558e9)):
        assert REFIT.tokens_for(size, REFIT.loss(n, d)) == pytest.approx(
            tokens, rel=0.005
        )
