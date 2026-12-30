import math
from dataclasses import replace

import pytest
import torch

import ch22_hardware
import ch22_local_speed
from ch20_serving_engine import Policy, good_share, serve
from ch22_hardware import (
    DDR5,
    H100,
    PURCHASES,
    RTX_4090,
    SPARK,
    SPARK_RUNS,
    best_rate,
    busiest_card,
    full_read_ms,
    night_rate,
    offload_ms,
    pair_capacity,
    split_ms,
)
from ch22_local_speed import fit_line
from llmeng.cost import max_sequences, step_time, weight_traffic
from llmeng.serving import Request, make_requests
from llmeng.specs import GIB, REF_8B


def test_memory_time_at_capacity_is_below_one_full_read():
    for card in (RTX_4090, H100):
        for bits in (4.5, 16):
            users = max_sequences(REF_8B, card, 1_200, bits)
            step = step_time(REF_8B, card, users, 1, 1_200, bits)
            assert 0.8 * full_read_ms(card) < step.memory_s * 1e3 < full_read_ms(card)


def test_offload_without_overflow_is_the_normal_read_time():
    size = 10 * GIB
    expected = 1e3 * size / RTX_4090.bandwidth
    assert offload_ms(size, RTX_4090, "copy over PCIe") == pytest.approx(expected)


def test_offload_time_is_a_sum_of_two_reads():
    more = offload_ms(30 * GIB, RTX_4090, "compute on CPU")
    less = offload_ms(29 * GIB, RTX_4090, "compute on CPU")
    assert more - less == pytest.approx(1e3 * GIB / DDR5)


def test_slow_messages_make_two_cards_slower_than_one():
    one = split_ms(1, 10)
    assert one == pytest.approx(1e3 * weight_traffic(REF_8B) / RTX_4090.bandwidth)
    assert split_ms(2, 10) < one < split_ms(2, 300)


def test_a_split_saves_one_copy_of_the_weights():
    copies, split = pair_capacity(RTX_4090)
    assert split > copies


def test_break_even_is_where_both_bills_are_equal():
    for item in PURCHASES:
        hours = item.break_even()
        assert item.owned(hours) == pytest.approx(30 * hours * item.rent)


def test_line_recovers_start_and_bandwidth():
    sizes = [1e9, 2e9, 4e9]
    start, bandwidth = fit_line(sizes, [0.002 + s / 200e9 for s in sizes])
    assert (start, bandwidth) == pytest.approx((0.002, 200e9))


@pytest.mark.parametrize(
    ("backend", "chip"),
    [
        ("mps", "Apple M4 Pro"),
        ("mps", "Apple M4"),
        ("mps", None),
        ("cuda", None),
        ("cpu", "Apple M4 Pro"),
    ],
)
def test_only_the_m4_pro_has_a_datasheet_ceiling(backend, chip, monkeypatch, capsys):
    def times(spec, device, dtype):
        return 0.1, 0.002 + weight_traffic(spec) / 200e9

    if chip:
        monkeypatch.setattr(torch.backends.mps, "get_name", lambda: chip, raising=False)
    else:
        monkeypatch.delattr(torch.backends.mps, "get_name", raising=False)
    monkeypatch.setattr(ch22_local_speed, "pass_times", times)
    ch22_local_speed.print_layers(torch.device(backend))
    output = capsys.readouterr().out
    assert "from our line " in output
    known = backend == "mps" and chip == "Apple M4 Pro"
    assert ("datasheet ceiling" in output) == known
    assert ("ratio " in output) == known


def test_no_measured_speed_is_above_the_ceiling():
    for _, read_gb, measured in SPARK_RUNS:
        assert 0.7 < measured * read_gb * 1e9 / SPARK.bandwidth < 0.85


def test_copies_of_hot_experts_balance_the_cards():
    alone, copied = busiest_card(8_192, 0.5, 0), busiest_card(8_192, 0.5, 32)
    assert 1 <= copied < 1.2 < alone


def test_a_promise_about_delay_costs_throughput():
    assert best_rate(RTX_4090) < night_rate(RTX_4090)


def test_both_engines_skip_the_same_warmup(monkeypatch):
    def run(spec, device, requests, *args):
        assert len(requests) == 10_500

    monkeypatch.setattr(ch22_hardware, "simulate", run)
    monkeypatch.setattr(ch22_hardware, "serve", run)
    expected = make_requests(24, 10_500, seed=1)[500:]
    for policy in (None, Policy(token_budget=1_024)):
        assert ch22_hardware.sample_tickets(H100, 24, 1, policy) == expected


def test_separate_seeds_and_the_first_quarter(monkeypatch):
    fast = Request(0, 1, 1, [0.1])
    late = Request(0, 1, 1, [1.1])

    def sample(device, rate, seed, policy):
        count = (5_000, 7_500, 2_500)[seed]
        return [fast] * count + [late] * (10_000 - count)

    monkeypatch.setattr(ch22_hardware, "sample_tickets", sample)
    shares = ch22_hardware.chunked_shares(H100, 26.8, Policy(token_budget=1_024))
    assert shares == (1.0, 0.5, 0.75, 0.25)


def test_a_rate_must_pass_for_every_seed(monkeypatch):
    def passes(device, rate, seed):
        return rate <= (2.7, 2.6, 2.8)[seed]

    monkeypatch.setattr(ch22_hardware, "meets_target", passes)
    assert best_rate(RTX_4090) == 2.6


def test_cutting_prompts_helps_only_when_compute_and_memory_overlap():
    def kept(budget: int, overlap: bool) -> float:
        requests = make_requests(2.5, count=800)
        serve(REF_8B, RTX_4090, requests, Policy(token_budget=budget, overlap=overlap))
        return good_share(requests[200:])

    assert kept(192, True) > 0.95 > kept(1_000_000, True)
    assert kept(192, False) < 0.5


@pytest.mark.parametrize("rent", [1.0, 0.9])
def test_no_break_even_if_power_costs_at_least_the_rent(rent):
    item = replace(PURCHASES[1], rent=rent, kilowatts=1)
    assert item.break_even(kwh=1) == math.inf


@pytest.mark.parametrize("fails", [True, False])
def test_timing_restores_the_original_dtype(monkeypatch, fails):
    class Model:
        def eval(self):
            return lambda tokens, cache: None

    def fake_model(spec):
        assert torch.get_default_dtype() == torch.float16
        if fails:
            raise RuntimeError("no room")
        return Model()

    monkeypatch.setattr(ch22_local_speed, "GPT", fake_model)
    monkeypatch.setattr(ch22_local_speed, "KVCache", lambda *args, **kwargs: None)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        args = (REF_8B, torch.device("cpu"), torch.float16)
        if fails:
            with pytest.raises(RuntimeError, match="no room"):
                ch22_local_speed.pass_times(*args)
        else:
            ch22_local_speed.pass_times(*args)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous)
