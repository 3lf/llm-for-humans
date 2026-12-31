import copy

import numpy as np
import pytest

from ch23_benchmarking import (
    Card,
    Engine,
    capped_loop,
    card_of,
    closed_loop,
    goodput,
    open_loop,
    percentile_interval,
    steady_run,
)
from ch23_engines import even_requests
from llmeng.cost import H100
from llmeng.serving import Request, make_requests, percentiles, simulate
from llmeng.specs import REF_8B


def test_engine_is_the_simulator_of_the_library():
    ours = make_requests(rate=18, count=400)
    theirs = copy.deepcopy(ours)
    open_loop(Engine(), ours)
    simulate(REF_8B, H100, theirs)
    assert [r.token_times for r in ours] == [r.token_times for r in theirs]


def test_load_loops_need_fresh_requests_for_the_same_schedule():
    first, second = make_requests(17, 20, 3), make_requests(17, 20, 3)
    assert first == second
    open_loop(Engine(), first)
    saved = copy.deepcopy(first)
    with pytest.raises(ValueError, match="make_requests"):
        open_loop(Engine(), first)
    with pytest.raises(ValueError, match="make_requests"):
        closed_loop(Engine(), 2, first)
    with pytest.raises(ValueError, match="make_requests"):
        capped_loop(Engine(), first, 2)
    assert first == saved
    open_loop(Engine(), second)
    assert first == second


def test_closed_loop_never_has_more_open_requests_than_users():
    plan = make_requests(rate=1, count=200)
    closed_loop(Engine(), 8, plan)
    ends = [r.token_times[-1] for r in plan]
    for request in plan:
        now = request.arrival
        is_open = [r.arrival <= now < e for r, e in zip(plan, ends, strict=True)]
        assert sum(is_open) <= 8


def test_a_freeze_hides_in_the_closed_loop_only():
    freezes = tuple((60.0 * k, 3.0) for k in range(1, 9))
    closed, opened = make_requests(1, 1_500), make_requests(11.4, 1_500)
    closed_loop(Engine(stalls=freezes), 32, closed)
    open_loop(Engine(stalls=freezes), opened)
    p99 = [percentiles([r.ttft for r in x[200:]], 99)[0] for x in (closed, opened)]
    assert p99[0] < 0.2
    assert p99[1] > 2


def test_a_high_cap_sends_everything_on_time():
    plan = make_requests(rate=10, count=300)
    assert capped_loop(Engine(), plan, 1_000) == [r.arrival for r in plan]


def test_goodput_needs_both_limits_on_the_same_request():
    fast = Request(0, 10, 2, [0.5, 0.53])
    late = Request(0, 10, 2, [1.5, 1.53])
    slow = Request(0, 10, 2, [0.5, 0.60])
    rate, share = goodput([fast, late, slow])
    assert share == pytest.approx(1 / 3)
    assert rate == pytest.approx(1 / 1.53)


def test_percentile_interval_covers_when_requests_are_independent():
    rng = np.random.default_rng(0)
    truth = -np.log(0.01)  # p99 of an exponential with mean 1
    limits = [percentile_interval(rng.exponential(size=2_000), 99) for _ in range(60)]
    assert sum(low <= truth <= high for low, high in limits) >= 52


def test_cards():
    assert card_of(steady_run()).problems() == []
    advert = Card(500, 30, 64, 200, 0.12, 0.014, 6_000)
    assert len(advert.problems()) == 2


def test_even_arrivals_keep_rate_and_lengths():
    even, poisson = even_requests(5, 100), make_requests(5, 100)
    assert even[-1].arrival == pytest.approx(20)
    assert [r.output for r in even] == [r.output for r in poisson]


def test_closed_loop_starts_first_users_at_engine_time():
    plan = make_requests(rate=1, count=10)
    closed_loop(Engine(now=0.1), 3, plan)
    assert [r.arrival for r in plan[:3]] == [0.1] * 3
    assert min(r.ttft for r in plan) >= 0


def test_closed_loop_permits_more_users_than_requests():
    plan = make_requests(rate=1, count=2)
    closed_loop(Engine(), 3, plan)
    assert all(r.token_times for r in plan)


def test_card_tpot_weights_gaps_instead_of_tokens():
    first = Request(0, 10, 1, [1.0])
    second = Request(0, 10, 3, [0.1, 0.3, 0.5])
    assert card_of([first]).tpot_s == 0
    card = card_of([first, second])
    assert card.tpot_s == pytest.approx(0.2)
    duration = card.ttft_s + (card.output_tokens - 1) * card.tpot_s
    assert card.rate * duration == pytest.approx(card.in_system)


def test_load_loops_need_positive_concurrency():
    with pytest.raises(ValueError):
        closed_loop(Engine(), 0, [])
    with pytest.raises(ValueError):
        capped_loop(Engine(), [], 0)


def test_bootstrap_limits_the_block_to_the_sample():
    for invalid in [0, 3]:
        with pytest.raises(ValueError):
            percentile_interval([1.0, 2.0], 95, invalid)
