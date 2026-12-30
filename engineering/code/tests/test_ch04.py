import pytest
import torch

from ch04_roofline import (
    decode_intensity,
    intensity_limit,
    longest_compute_bound_context,
    measure_matmul,
)
from llmeng.cost import (
    H100,
    RTX_4090,
    Device,
    kv_bytes_per_token,
    max_sequences,
    weight_bytes,
)
from llmeng.specs import GIB, REF_8B


def test_one_user_does_about_one_flop_per_byte():
    assert decode_intensity(REF_8B, batch=1, context=1) == pytest.approx(1.0, abs=0.01)


def test_batch_approaches_the_limit_and_never_passes_it():
    limit = intensity_limit(REF_8B, context=2_048)
    values = [decode_intensity(REF_8B, b, 2_048) for b in (1, 32, 1_024, 10**6)]
    assert values == sorted(values)
    assert values[-1] < limit
    assert values[-1] == pytest.approx(limit, rel=1e-3)


def test_threshold_context_is_exact():
    longest = longest_compute_bound_context(REF_8B, H100)
    assert intensity_limit(REF_8B, longest) > H100.ridge
    assert intensity_limit(REF_8B, longest + 1) <= H100.ridge


def test_the_512_token_curve_crosses_the_ridge_beyond_the_4090_memory_limit():
    assert decode_intensity(REF_8B, 574, 512) < RTX_4090.ridge
    assert decode_intensity(REF_8B, 575, 512) > RTX_4090.ridge
    required = weight_bytes(REF_8B) + 575 * 512 * kv_bytes_per_token(REF_8B)
    assert required / GIB == pytest.approx(50.9, abs=0.05)
    batch = max_sequences(REF_8B, RTX_4090, context=512, reserve_gib=2)
    assert batch == 112
    assert round(decode_intensity(REF_8B, batch, 512)) == 76


def test_ridge_is_flops_over_bandwidth():
    assert Device("x", 24, 900e9, 300e12).ridge == pytest.approx(333.3, abs=0.1)


def test_measured_intensity_follows_the_formula():
    rows, dim, size = 8, 64, 4  # FP32 has 4 bytes
    intensity, _ = measure_matmul(rows, [torch.ones(dim, dim)] * 2)
    moved = size * (rows * dim + dim * dim + rows * dim)
    assert intensity == pytest.approx(2 * rows * dim * dim / moved)


def test_very_long_context_leaves_only_the_ratio_of_heads():
    limit = intensity_limit(REF_8B, context=10**9)
    assert limit == pytest.approx(REF_8B.heads / REF_8B.kv_heads, rel=1e-3)
