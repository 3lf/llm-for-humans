import pytest

from ch20_serving_engine import Policy, good_share, serve
from ch22_hardware import (
    DDR5,
    H100,
    PURCHASES,
    RTX_4090,
    active_bytes,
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
from llmeng.serving import make_requests
from llmeng.specs import GIB, REF_8B


def test_no_step_takes_longer_than_one_read_of_the_full_memory():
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


def test_a_dense_model_reads_its_file_and_a_moe_model_reads_a_part():
    assert active_bytes(7.5, 1, 1) == 7.5 * GIB
    assert active_bytes(59.02, 117, 5.1) / 1e9 == pytest.approx(2.76, abs=0.01)


def test_copies_of_hot_experts_balance_the_cards():
    alone, copied = busiest_card(8_192, 0.5, 0), busiest_card(8_192, 0.5, 32)
    assert 1 <= copied < 1.2 < alone


def test_a_promise_about_delay_costs_throughput():
    assert best_rate(RTX_4090) < night_rate(RTX_4090)


def test_cutting_prompts_helps_only_when_compute_and_memory_overlap():
    def kept(budget: int, overlap: bool) -> float:
        requests = make_requests(2.5, count=800)
        serve(REF_8B, RTX_4090, requests, Policy(token_budget=budget, overlap=overlap))
        return good_share(requests[200:])

    assert kept(192, True) > 0.95 > kept(1_000_000, True)
    assert kept(192, False) < 0.5
