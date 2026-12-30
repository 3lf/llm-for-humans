import pytest
import torch

import ch19_release
from ch19_formats import (
    FP4_LEVELS,
    hadamard,
    nf4_levels,
    nvfp4,
    print_rounding,
    rotate,
    smooth,
)
from ch19_qat import RoundedLinear
from ch19_quantization import (
    fake_quantize,
    gptq,
    output_error,
)
from ch19_release import damage
from llmeng.cost import (
    RTX_4090,
    bits_per_weight,
    checkpoint_gib,
    max_sequences,
    mean_bits,
)
from llmeng.data import Ticket
from llmeng.specs import GIB, REF_8B


def correlated_layer() -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(4_096, 64, generator=rng) @ torch.randn(64, 64, generator=rng)
    return torch.randn(32, 64, generator=rng), (x.T @ x / len(x)).double()


def test_error_is_at_most_one_step():
    w = torch.randn(64, 128)
    for bits in (8, 4, 2):
        blocks = w.reshape(-1, 32)
        step = (blocks.amax(1) - blocks.amin(1)) / (2**bits - 1)
        gap = (fake_quantize(w, bits, 32) - w).abs().reshape(-1, 32).amax(1)
        assert (gap <= step * 1.001).all()


def test_gptq_trades_weight_error_for_output_error():
    w, moment = correlated_layer()
    plain, better = fake_quantize(w, 4, 64), gptq(w, moment, 4, 64)
    assert output_error(w, better, moment) < 0.6 * output_error(w, plain, moment)
    assert (better - w).norm() > (plain - w).norm()


def test_two_weight_example_of_the_chapter():
    moment = torch.tensor([[1.0, 0.9], [0.9, 1.0]]).double()
    w = torch.tensor([[0.69, 0.25]])
    assert output_error(w, torch.tensor([[0.6, 0.2]]), moment) > 2.9 * output_error(
        w, torch.tensor([[0.6, 0.4]]), moment
    )


def test_smoothing_and_rotation_do_not_change_the_function():
    x, w = torch.randn(10, 64), torch.randn(5, 64)
    q = hadamard(64)
    assert torch.allclose(q @ q.T, torch.eye(64), atol=1e-5)
    for new_x, new_w in (smooth(x, w), rotate(x, w)):
        assert torch.allclose(new_x @ new_w.T, x @ w.T, atol=1e-4)


@pytest.mark.parametrize(("a", "b", "count"), [(0.25, 2.0, 0), (0.75, 2 / 3, 1)])
def test_relative_error_of_100_percent_does_not_imply_zero(a, b, count, capsys):
    # The exact product is 0.5. The rounded product is either 0 or 1.
    x = torch.tensor([[15.0, a, 0.0, 0.0]])
    w = torch.tensor([[0.0, b, 15.0, 0.0]])
    print_rounding(x, w, (4,))
    _, row, check = capsys.readouterr().out.splitlines()
    assert row.split()[1] == "100.00"
    assert check == f"plain INT4: {count} of 1 nonzero"


def test_formats_have_the_published_levels():
    assert FP4_LEVELS.tolist() == [-6, -4, -3, -2, -1.5, -1, -0.5] + [
        0, 0.5, 1, 1.5, 2, 3, 4, 6,
    ]  # fmt: skip
    levels = nf4_levels()
    assert len(levels) == 16
    assert levels[1].item() == pytest.approx(-0.6961928, abs=1e-4)
    assert levels[8].item() == pytest.approx(0.0795803, abs=1e-4)
    x = torch.randn(4, 16)
    assert torch.allclose(nvfp4(x).abs().amax(1), x.abs().amax(1), rtol=0.07)


def test_sizes_of_the_8b_model():
    assert bits_per_weight(4, 32) == 4.625
    assert sum(checkpoint_gib(REF_8B, 4, 128).values()) == pytest.approx(5.33, abs=0.01)


def test_a_gguf_k_block_needs_four_and_a_half_bits():
    scales, minimums, halves = 8 * 6, 8 * 6, 2 * 16
    assert (256 * 4 + scales + minimums + halves) / 256 == 4.5


def test_gradient_passes_through_the_rounding():
    layer = RoundedLinear(32, 32, bias=False)
    x = torch.randn(3, 32)
    layer(x).sum().backward()
    assert torch.allclose(layer.weight.grad, x.sum(0).expand(32, -1), atol=1e-5)


def test_damage_is_paired_and_keeps_the_smallest_topic_apart():
    truth = ["لغو", "لغو", "مالی", "مالی"]
    before = ["لغو", "مالی", "مالی", "مالی"]
    after = ["مالی", "لغو", "مالی", "فنی"]
    row = damage(before, after, truth)
    assert row["changed"] == 0.75
    assert row["difference"][0] == -0.25
    assert (row["rare"], row["rare_lost"], row["rare_won"]) == (0.5, 1, 1)


@pytest.mark.parametrize(
    "label, recall, display",
    [("مالی", None, "داده نداریم"), ("لغو", 0.0, "0.0%")],
)
def test_missing_cancellations_differ_from_zero_recall(
    label, recall, display, monkeypatch, capsys
):
    test = [Ticket("نمونه", label, 1, "نمونه", None, 0)]
    monkeypatch.setattr(ch19_release, "tuned_model", lambda tickets, seed: None)
    monkeypatch.setattr(ch19_release, "predict_topics", lambda *_: ["مالی"])
    monkeypatch.setattr(ch19_release, "round_topics", lambda *_: ["مالی"])
    rows = ch19_release.print_damage(test, test)
    assert all(row["rare"] == recall for row in rows.values())
    assert rows["FP32"]["difference"] == (0.0, 0.0, 0.0)
    lines = capsys.readouterr().out.splitlines()
    assert "1 new ticket," in lines[0]
    assert len(lines[3:]) == len(rows) == 9
    assert all(line.endswith(display) for line in lines[3:])
    ch19_release.print_other_models(test, test, rows)
    other = capsys.readouterr().out
    assert other.count("داده نداریم") == (12 if recall is None else 0)


def test_smaller_weights_and_smaller_kv_multiply_the_capacity():
    small = mean_bits(REF_8B, 4, 32)
    assert REF_8B.params * small / 8 / GIB == pytest.approx(5.71, abs=0.01)
    fits = [
        max_sequences(REF_8B, RTX_4090, 8_192, bits, kv_bytes_per_value=kv)
        for bits in (16, small)
        for kv in (2, 1)
    ]
    assert fits == [7, 14, 16, 32]


def test_zero_groups_and_empty_channels_stay_finite():
    from ch19_formats import FORMATS

    x = torch.zeros(2, 64)
    x[1, 0] = 3
    for quantize in FORMATS.values():
        result = quantize(x)
        assert torch.isfinite(result).all()
        assert result[0].count_nonzero() == 0
        assert result[1, 0] > 0
    w = torch.eye(64)
    w[:, 0] = 0
    sx, sw = smooth(x, w)
    torch.testing.assert_close(sx @ sw.T, x @ w.T)


def test_half_precision_and_zero_groups():
    from ch19_quantization import symmetric_steps

    weights = torch.zeros(2, 32, dtype=torch.float16)
    weights[1, 0] = 4
    result = fake_quantize(weights, bits=4, group=32)
    torch.testing.assert_close(result, weights)
    step, codes = symmetric_steps(weights[0])
    assert step > 0
    torch.testing.assert_close(codes, weights[0])


@pytest.mark.parametrize("axis", ["token", "channel"])
@torch.no_grad()
def test_key_rounding_cannot_see_future_tokens(axis):
    from ch19_formats import RoundedCacheModel
    from llmeng.model import GPT
    from llmeng.specs import NOKHODI

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = RoundedCacheModel(GPT(NOKHODI), k_bits=2, v_bits=16, k_axis=axis)
    tokens = torch.arange(16).view(1, -1)
    torch.testing.assert_close(model(tokens)[:, :8], model(tokens[:, :8]))
