import pytest
import torch

import ch07_transformer_block as ch07
from ch07_transformer_block import (
    Block,
    Model,
    PlainAttention,
    attend,
    counted_flops,
    decode_one,
    future_leak,
    order_effect,
    saturation,
    score_std_at_init,
)
from llmeng.cost import forward_flops
from llmeng.model import GPT, Attention, count_params
from llmeng.specs import NOKHODI

WIDE = NOKHODI.with_(head_dim=128)  # heads * head_dim is not d_model


def test_attend_matches_torch():
    q, k, v = torch.randn(3, 2, 7, 16)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(attend(q, k, v), expected, atol=1e-6)


@torch.no_grad()
def test_plain_attention_is_the_library_without_rotation():
    library, plain = Attention(NOKHODI, 0), PlainAttention(NOKHODI)
    plain.load_state_dict(library.state_dict())
    x, angles = torch.randn(2, 9, 256), torch.zeros(9, 32)
    assert torch.allclose(plain(x), library(x, angles, None), atol=1e-5)


@pytest.mark.parametrize("spec", [NOKHODI, WIDE])
def test_hand_count_matches_the_model(spec):
    assert count_params(Model(spec)) == spec.params == count_params(GPT(spec))
    scales = (2 * spec.layers + 1) * spec.d_model  # no matrix product: not counted
    by_formula = forward_flops(spec, new_tokens=32, context=32)
    assert by_formula - counted_flops(Model(spec), 32) == 2 * scales * 32


@torch.no_grad()
def test_a_token_cannot_change_the_past():
    x, block = torch.randn(1, 8, 256), Block(NOKHODI)
    changed = x.clone()
    changed[0, 5] += 1
    before, after = block(x), block(changed)
    assert torch.equal(before[:, :5], after[:, :5])
    assert not torch.allclose(before[:, 5:], after[:, 5:])
    assert future_leak(Model(NOKHODI), NOKHODI.vocab) == 0
    full, stored = decode_one(PlainAttention(NOKHODI), x[0])
    assert torch.allclose(full, stored, atol=1e-5)


def test_division_keeps_softmax_soft():
    small, large = saturation(16, draws=500), saturation(256, draws=500)
    assert large["std"] == pytest.approx(16, rel=0.05)
    assert large["top_raw"] > small["top_raw"] > small["top_scaled"]
    assert large["top_scaled"] == pytest.approx(small["top_scaled"], abs=0.02)


def test_spread_at_init_follows_the_formula():
    spec = NOKHODI.with_(d_model=512)
    x = torch.randn(2_000, spec.d_model)
    q, k = (
        x[part] @ torch.randn(512, 64) * 0.02
        for part in (slice(1_000), slice(1_000, None))
    )
    assert (q @ k.T).std().item() == pytest.approx(score_std_at_init(spec), rel=0.1)


def test_one_block_cannot_see_order():
    texts = "دیروز سگ گربه رو دید", "دیروز گربه سگ رو دید"
    assert order_effect(1, *texts) < 1e-5
    assert order_effect(2, *texts) > 1e-2


def test_without_the_mask_no_depth_can_see_order(monkeypatch):
    def no_mask(q, k, v):
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        return scores.softmax(-1) @ v

    texts = "دیروز سگ گربه رو دید", "دیروز گربه سگ رو دید"
    monkeypatch.setattr(ch07, "attend", no_mask)
    assert order_effect(2, *texts) < 1e-5
    assert order_effect(4, *texts) < 1e-5


def test_leak_check_finds_a_mask_that_is_late_by_one(monkeypatch):
    def late(q, k, v):
        late_mask = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).triu(2)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        return scores.masked_fill(late_mask, float("-inf")).softmax(-1) @ v

    monkeypatch.setattr(ch07, "attend", late)
    assert future_leak(Model(NOKHODI), NOKHODI.vocab) > 1e-3


def test_leak_check_finds_heads_that_mix_tokens():
    class WrongSplit(PlainAttention):
        def forward(self, x):
            def split(y):  # the shape is right, the content is not
                return y.reshape(len(y), -1, y.shape[1], self.head_dim)

            out = attend(split(self.wq(x)), split(self.wk(x)), split(self.wv(x)))
            return self.wo(out.transpose(1, 2).flatten(2))

    model = Model(NOKHODI)
    for block in model.blocks:
        block.attn = WrongSplit(NOKHODI)
    assert future_leak(model, NOKHODI.vocab) > 1e-3
