"""The claims of chapters 1 to 9 that a silent change could break."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ch02_shift_bug
import ch03_numbers
from ch01_text_to_logits import entropy
from ch02_how_models_learn import token_losses
from ch02_overfitting import copied_tokens
from ch02_seeds import count_loss
from ch05_request_cost import serving_point
from ch06_fit import TARGET, bootstrap, predict, run_grid
from ch06_scaling_laws import REFIT, prefill_mfu, serving_mfu
from ch07_transformer_block import (
    Block,
    NoResidual,
    equal_work_context,
    gradient_by_depth,
)
from ch08_attention_variants import (
    DESIGNS,
    Probe,
    memory_step_ms,
    principal_directions,
)
from ch08_recall import CARDS, FIRST_QUESTION, SIDES, LatentAttention, make_cards
from ch09_position_long_context import (
    BACK,
    FlexAttention,
    echo_batch,
    frequencies,
    yarn_sharpness,
)
from llmeng.cost import DOLLARS_PER_HOUR, H100
from llmeng.model import GPT, Attention, rope_angles
from llmeng.specs import NOKHODI, REF_8B

TINY = NOKHODI.with_(layers=2, d_model=64, heads=2, kv_heads=2, head_dim=32, d_ff=64)


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_entropy_of_a_uniform_guess_is_the_logarithm_of_the_size():
    assert entropy(torch.full((2_048,), 1 / 2_048)) == pytest.approx(math.log(2_048))


def test_mean_sentence_loss_is_cross_entropy(tiny):
    ids = [5, 9, 2, 700, 31]
    expected = F.cross_entropy(tiny(torch.tensor([ids[:-1]]))[0], torch.tensor(ids[1:]))
    assert token_losses(tiny, ids).mean().item() == pytest.approx(expected.item())


def test_copied_tokens_stop_at_the_first_difference():
    class Parrot(torch.nn.Module):
        """Copies the source, but one of the 32 new tokens is wrong."""

        def __init__(self, text, wrong):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.text, self.wrong = text, wrong

        def generate(self, prompt, new_tokens):
            rows = [self.text[int(p[0]) :][: len(p) + new_tokens] for p in prompt]
            out = torch.stack(rows).clone()
            out[:, prompt.shape[1] + self.wrong] += 1
            return out

    text = torch.arange(500)
    assert copied_tokens(Parrot(text, wrong=5), text, count=8) == 5


def test_counting_alone_gives_the_loss_that_the_chapter_names():
    assert count_loss() == pytest.approx(6.72, abs=0.005)


def test_a_loop_without_the_shift_starts_better_than_a_uniform_guess(monkeypatch):
    monkeypatch.setattr(ch02_shift_bug, "NOKHODI", TINY)
    monkeypatch.setattr(ch02_shift_bug, "STEPS", 1)
    monkeypatch.setattr(ch02_shift_bug, "pick_device", lambda: torch.device("cpu"))
    correct, broken = (ch02_shift_bug.train_log(shifted)[1][0] for shifted in (1, 0))
    assert correct == pytest.approx(math.log(2_048), abs=0.15)
    assert broken < correct - 0.3


def test_a_smaller_rate_loses_more_updates(monkeypatch):
    def fresh(seed=0):
        torch.manual_seed(seed)
        return GPT(TINY)

    monkeypatch.setattr(ch03_numbers, "load_base", fresh)
    large, small = (ch03_numbers.lost_share(lr, 0, steps=2) for lr in (1e-3, 1e-6))
    assert large < 0.5 < 0.9 < small
    assert ch03_numbers.small_gradients(0.0) == 0
    assert ch03_numbers.small_gradients(math.inf) == 1


def test_price_of_input_and_output_pays_for_the_whole_time():
    p = serving_point(REF_8B, H100, batch=64)
    per_input, per_output = p.dollars_per_million
    bill = (per_input * p.prompt + per_output * p.output) / 1e6
    seconds = p.prefill_s + p.output * p.step_s / p.batch
    assert bill == pytest.approx(seconds * DOLLARS_PER_HOUR / 3_600)


def test_bootstrap_interval_is_wide_enough():
    rng = np.random.default_rng(0)
    laws = bootstrap(run_grid(rng, 0.01), rng)
    low, high = np.percentile(predict(laws.T, TARGET), [5, 95])
    assert low < REFIT.optimum(TARGET)[0] < high
    assert high / low > 1.3


def test_shares_of_the_peak_in_the_serving_break_even():
    assert serving_mfu() == pytest.approx(0.098, abs=0.0005)
    assert prefill_mfu() == pytest.approx(0.5)


def test_more_serving_means_a_strictly_smaller_model():
    target = REFIT.loss(*REFIT.optimum(1e23))
    none, some, much = (REFIT.lifetime_best(target, s)[0] for s in (0, 1e12, 1e13))
    assert none > some > much
    assert none / much == pytest.approx(2.6, abs=0.05)


def test_the_main_path_keeps_the_gradient_in_range():
    with_path = gradient_by_depth(Block, seed=0, layers=12)
    without = gradient_by_depth(NoResidual, seed=0, layers=12)
    assert with_path[-1] == without[-1] == 1
    assert max(with_path) < 10
    assert max(without) > 20


def test_pairs_cost_as_much_as_weights_at_28_625_tokens():
    assert equal_work_context(REF_8B) == pytest.approx(28_625, abs=1)


@torch.no_grad()
def test_probe_changes_nothing_until_a_part_is_replaced(tiny):
    x, angles = torch.randn(2, 9, 64), rope_angles(32, torch.arange(9))
    layer = tiny.blocks[0].attn
    expected = layer(x, angles, None)
    torch.testing.assert_close(Probe(layer)(x, angles, None), expected)
    cut = Probe(layer, basis=torch.eye(128)[:, :8])(x, angles, None)
    assert not torch.allclose(cut, expected)


def test_first_directions_carry_the_most(tiny):
    ids = torch.randint(0, TINY.vocab, (2_000,))
    basis = principal_directions(tiny, ids)[0]
    probe = Probe(tiny.blocks[0].attn)
    probe(
        tiny.blocks[0].norm_attn(tiny.embed(ids[None, :64])),
        rope_angles(32, torch.arange(64)),
        None,
    )
    size = (probe.kv[0] @ basis).pow(2).sum(0)
    assert size[:16].sum() > 4 * size[-16:].sum()


def test_decode_step_uses_70_percent_of_the_bandwidth():
    step = memory_step_ms(DESIGNS["MHA, 32 KV heads"], H100, 15, 8_192)
    assert step == pytest.approx(33.9, abs=0.05)


@torch.no_grad()
def test_latent_attention_cannot_see_the_future():
    torch.manual_seed(0)
    layer, x = LatentAttention(TINY, 8, 4), torch.randn(1, 8, 64)
    changed = x.clone()
    changed[0, 5] += 1
    before, after = layer(x, None, None), layer(changed, None, None)
    torch.testing.assert_close(before[:, :5], after[:, :5])
    assert not torch.allclose(before[:, 5:], after[:, 5:])


def test_each_question_has_the_number_of_its_card():
    tokens, numbers = make_cards(16, torch.Generator().manual_seed(0))
    for row, answers in zip(tokens.tolist(), numbers.tolist(), strict=True):
        cards, questions = row[:CARDS], row[CARDS:]
        for question, answer in zip(questions, answers, strict=True):
            by_shape, side = divmod(question - FIRST_QUESTION, SIDES)
            unit = SIDES if by_shape else SIDES**2
            assert [c % SIDES for c in cards if c // unit % SIDES == side] == [answer]


def test_wrong_pairs_still_rotate():
    layer = Attention(TINY, 0)
    layer.__class__, layer.halves = FlexAttention, True
    x = torch.randn(1, 1, 6, 32)
    turned = layer.rotate(x, torch.arange(6)[:, None] * frequencies(32))
    torch.testing.assert_close(turned.norm(dim=-1), x.norm(dim=-1))


def test_echo_answer_is_eight_places_back():
    tokens, targets = echo_batch(2, 40, torch.Generator().manual_seed(0))
    assert torch.equal(targets[:, BACK:], tokens[:, :-BACK])


def test_yarn_sharpness_counts_query_and_key():
    assert yarn_sharpness(32) == pytest.approx(1.81, abs=0.01)
