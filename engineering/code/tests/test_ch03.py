import pytest
import torch

import ch03_transfer
from ch03_numbers import BF16, FP16, fit_report, int4, round_to, walk
from ch03_transfer import fit_line, predict
from llmeng.cost import RTX_4090


@pytest.mark.parametrize(("fmt", "dtype"), [(BF16, torch.bfloat16), (FP16, torch.half)])
def test_our_rounding_is_the_rounding_of_pytorch(fmt, dtype):
    values = torch.rand(2_000, generator=torch.Generator().manual_seed(0)) * 60 - 30
    for value in values.tolist():
        assert round_to(fmt, value) == torch.tensor(value, dtype=dtype).item()


def test_small_updates_disappear_in_bf16_but_not_in_the_master():
    small, master, first = walk(0.1, 1e-5, 1_000)
    assert small == torch.tensor(0.1).bfloat16().item()
    assert master == pytest.approx(0.11, abs=1e-5)
    assert first == 35


def test_int4_error_is_at_most_half_a_step():
    weights = torch.randn(128, generator=torch.Generator().manual_seed(0))
    codes, scale = int4(weights)
    assert codes.abs().max() == 7
    assert (codes * scale - weights).abs().max() <= scale / 2 + 1e-6


def test_26_gb_do_not_fit_on_24_gib():
    assert "does not fit" in fit_report(13e9, 13e9, 16, RTX_4090)
    assert pytest.approx(230e6, rel=0.01) == 13e9 * 2 - 24 * 2**30


def test_line_finds_start_time_and_bandwidth():
    sizes = [2**10 * 4**i for i in range(11)]
    start, bandwidth = fit_line(sizes, [predict(s, 1e-4, 200e9) for s in sizes])
    assert start == pytest.approx(1e-4, rel=1e-2)
    assert bandwidth == pytest.approx(200e9, rel=1e-2)


@pytest.mark.parametrize("chip", ["Apple M4 Pro", "Apple M4", "Apple M4 Max"])
def test_only_the_chip_of_the_book_uses_its_bandwidth(chip, monkeypatch, capsys):
    monkeypatch.setattr(ch03_transfer, "pick_device", lambda: torch.device("mps"))
    monkeypatch.setattr(torch.backends.mps, "get_name", lambda: chip, raising=False)
    monkeypatch.setattr(
        ch03_transfer, "copy_time", lambda size, device: predict(size, 1e-4, 200e9)
    )
    monkeypatch.setattr(ch03_transfer, "queue_time", lambda size, count, device: 0.1)
    ch03_transfer.main()
    assert ("datasheet" in capsys.readouterr().out) == (chip == "Apple M4 Pro")


def test_a_bf16_sum_stops_at_256_and_an_fp16_sum_stops_at_2048():
    for dtype, limit in ((torch.bfloat16, 256), (torch.float16, 2_048)):
        total = torch.zeros((), dtype=dtype)
        for _ in range(3_000):
            total += 0.9
        assert total.item() == limit


def test_an_fp16_sum_is_already_wrong_before_it_stops():
    total = torch.zeros((), dtype=torch.float16)
    for _ in range(1_000):
        total += 0.9
    assert total.item() / 1_000 == pytest.approx(0.97, abs=0.01)


def test_fp16_drops_a_gradient_that_bf16_keeps():
    gradient = torch.tensor(1e-8)
    assert gradient.half() == 0
    assert (gradient * 1_024).half() > 0
    assert gradient.bfloat16().item() == pytest.approx(1e-8, rel=0.01)


def test_int4_stores_a_zero_group_without_a_zero_divisor():
    weights = torch.zeros(32)
    codes, scale = int4(weights)
    assert scale == 1.0
    assert codes.dtype == torch.int8
    assert torch.equal(codes * scale, weights)
