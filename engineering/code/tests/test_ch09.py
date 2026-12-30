import math

import pytest
import torch

import ch09_position_long_context as position
from ch09_needle import (
    FIRST_QUESTION,
    LENGTHS,
    NOLIMA,
    NUMBERS,
    effective_length,
    hide_cards,
)
from ch09_position_long_context import (
    FlexGPT,
    frequencies,
    interpolate,
    ntk,
    score_at,
    share_of_best,
    wavelengths,
    yarn,
)
from llmeng.model import GPT, apply_rope
from llmeng.specs import NOKHODI


def test_score_depends_only_on_the_distance():
    q, k = torch.randn(2, 64, dtype=torch.float64)
    freq = frequencies(64).double()
    near = score_at(q, k, 10, 5, freq)
    assert score_at(q, k, 7_010, 7_005, freq) == pytest.approx(near)
    assert score_at(q, k, 10, 4, freq) != pytest.approx(near)


def test_rotation_is_a_product_of_complex_numbers():
    x = torch.randn(1, 1, 5, 8)
    angles = torch.arange(5)[:, None] * frequencies(8)
    as_complex = torch.view_as_complex(x.view(1, 1, 5, 4, 2))
    turned = as_complex * torch.polar(torch.ones_like(angles), angles)
    expected = torch.view_as_real(turned).flatten(-2)
    torch.testing.assert_close(apply_rope(x, angles), expected)


def test_one_layer_without_rotation_cannot_see_the_order():
    torch.manual_seed(0)
    model = FlexGPT(NOKHODI.with_(layers=1)).eval()
    tokens = torch.randint(0, 2_048, (1, 12))
    shuffled = torch.cat((tokens[:, torch.randperm(11)], tokens[:, -1:]), dim=1)
    still = model.set(freq=0 * model.freq)
    torch.testing.assert_close(still(tokens)[:, -1], still(shuffled)[:, -1])
    assert not torch.allclose(model(tokens)[:, -1], model(shuffled)[:, -1])


def test_flexible_model_equals_the_library_model():
    torch.manual_seed(0)
    model = FlexGPT(NOKHODI)
    plain = GPT(NOKHODI)
    plain.load_state_dict(model.state_dict())
    tokens = torch.randint(0, 2_048, (2, 20))
    torch.testing.assert_close(model(tokens), plain(tokens))


def test_context_comparison_keeps_the_same_8192_targets(monkeypatch):
    def score(model, ids, time):
        assert torch.equal(ids[1:], torch.arange(1, 8_193))
        assert (len(ids) - 1) % time == 0
        return float(time)

    monkeypatch.setattr(position, "val_loss", score)
    losses = position.compare_contexts([object()], torch.arange(8_540))
    assert losses == {"256": [256], "512": [512], "1024": [1024]}


def test_ntk_is_a_larger_base():
    head_dim, factor = 128, 4.0
    base = 10_000 * factor ** (head_dim / (head_dim - 2))
    changed = frequencies(head_dim, base)
    torch.testing.assert_close(ntk(frequencies(head_dim), factor), changed)
    assert base == pytest.approx(40_890, abs=1)


def test_yarn_keeps_fast_pairs_and_slows_slow_pairs():
    freq, trained = frequencies(128), 4_096
    new = yarn(freq, 8, trained)
    turns = trained / wavelengths(freq)
    assert torch.equal(new[turns > 32], freq[turns > 32])
    slow = turns < 1
    torch.testing.assert_close(new[slow], interpolate(freq, 8)[slow])


def test_engines_use_another_ramp_between_the_same_two_ends():
    """transformers makes the ramp linear in the pair number, not in the turns."""
    head_dim, factor, trained = 128, 8, 4_096
    freq = frequencies(head_dim)

    def pair_with(turns: float) -> float:
        return (
            head_dim * math.log(trained / (2 * math.pi * turns)) / (2 * math.log(1e4))
        )

    low, high = math.floor(pair_with(32)), math.ceil(pair_with(1))
    ramp = ((torch.arange(64) - low) / (high - low)).clamp(0, 1)
    engine = (1 - ramp) * freq + ramp * freq / factor
    ratio = engine / yarn(freq, factor, trained)
    assert torch.allclose(ratio[: low + 1], torch.ones(low + 1))
    assert torch.allclose(ratio[high:], torch.ones(64 - high))
    assert ratio.max().item() == pytest.approx(2.3, abs=0.01)


def test_the_asked_card_is_at_the_wanted_depth():
    rng = torch.Generator().manual_seed(0)
    tokens, numbers = hide_cards(16, 101, 8, rng, depth=0.25)
    card = tokens[:, 25]
    assert torch.equal(card % NUMBERS, numbers)
    assert torch.equal(card // NUMBERS, tokens[:, -1] - FIRST_QUESTION)


def test_effective_length_agrees_with_the_paper():
    found = [effective_length(LENGTHS, s, base) for base, s in NOLIMA.values()]
    assert found == [16, 8, 4, 0]  # the paper writes 0 as "< 1K"


def test_more_tokens_dilute_the_best_one():
    assert share_of_best(8, 2) == pytest.approx(1 / (1 + math.exp(-8)))
    assert share_of_best(8, 4_096) < share_of_best(8, 128)
