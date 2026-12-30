import pytest
import torch

import ch10_expert_reads as reads
from ch10_mixture_of_experts import (
    MODELS,
    REF_MOE,
    MoE,
    coverage,
    dropped_share,
    print_router_gradient,
)
from ch10_router import balance_loss, move_bias, predict_from_token
from llmeng.specs import NOKHODI, REF_8B

SMALL = NOKHODI.with_(d_model=32, d_ff=16)


def test_layer_equals_a_loop_over_tokens():
    torch.manual_seed(0)
    layer = MoE(SMALL, experts=8, top_k=2).double()
    x = torch.randn(3, 5, 32, dtype=torch.float64)
    out = layer(x)
    for token, answer in zip(x.flatten(0, 1), out.flatten(0, 1), strict=True):
        best = layer.router(token).topk(2)
        weights = best.values.softmax(dim=-1)
        pairs = zip(weights, best.indices, strict=True)
        expected = sum(w * layer.experts[int(i)](token) for w, i in pairs)
        assert torch.allclose(answer, expected)


def test_router_gradient_formula_equals_autograd():
    assert print_router_gradient() < 1e-12


def test_active_work_equals_the_dense_model():
    assert REF_MOE.active - REF_MOE.router_params == REF_8B.multiplied_params
    totals = {moe.base.name: moe.total / 1e9 for moe in MODELS}
    published = {"OLMoE-1B-7B": 6.9, "Qwen3-30B-A3B": 30.5, "Mixtral-8x7B": 46.7}
    for name, size in published.items():
        assert totals[name] == pytest.approx(size, abs=0.1)
    assert totals["gpt-oss-120b"] == pytest.approx(116.8, abs=0.1)


def test_one_renormalized_winner_gives_the_router_no_gradient():
    torch.manual_seed(0)
    for top_k, has_gradient in ((1, False), (2, True)):
        layer = MoE(SMALL, experts=4, top_k=top_k)
        layer(torch.randn(64, 32)).square().sum().backward()
        assert (layer.router.weight.grad.abs().max() > 1e-4) == has_gradient


def test_coverage_formula_equals_a_random_count():
    rng = torch.Generator().manual_seed(0)
    draws = [torch.rand(16, 64, generator=rng).topk(8).indices for _ in range(500)]
    mean = sum(len(d.unique()) for d in draws) / 500 / 64
    assert mean == pytest.approx(coverage(64, 8, 16), abs=0.01)
    assert dropped_share(64, 2, 256) > dropped_share(64, 2, 1_024) > 0


def test_balance_rules_push_toward_the_fair_share():
    torch.manual_seed(0)
    layer = MoE(SMALL, experts=8, top_k=2)
    with torch.no_grad():
        layer.router.weight[0] += 0.1  # expert 0 likes a positive sum
        x = torch.randn(512, 32) + 0.5
        layer(x)
        before = layer.load().max()
        assert balance_loss(layer) > 1.1
        for _ in range(200):
            move_bias(layer, rate=0.002)
            layer(x)
    assert layer.load().max() < 0.7 * before


def test_both_guesses_use_the_known_text_and_score_the_same_tokens():
    # The known text favours expert 1. Expert 0 wins on the new text.
    known = (torch.tensor([2, 2, 3]), torch.tensor([[[1], [1], [0]]]))
    new = (torch.tensor([2, 3, 3, 4]), torch.tensor([[[1], [0], [0], [0]]]))
    hits, blind = predict_from_token(known, new, layer=0)
    assert hits == 1
    assert blind == pytest.approx(1 / 3)


def test_the_router_score_needs_at_least_one_known_token():
    known = (torch.tensor([2]), torch.tensor([[[1]]]))
    new = (torch.tensor([3]), torch.tensor([[[1]]]))
    with pytest.raises(ValueError, match="no known tokens"):
        predict_from_token(known, new, layer=0)


def test_expert_step_keeps_fp16_values_finite(monkeypatch):
    torch.manual_seed(0)
    device = torch.device("cpu")
    monkeypatch.setattr(reads, "DIM", 128)
    monkeypatch.setattr(reads, "WIDTH", 64)
    monkeypatch.setattr(reads, "EXPERTS", 8)
    monkeypatch.setattr(reads, "fast_dtype", lambda _: torch.float16)
    bank = reads.make_bank(device)
    plan = reads.choose(4, 8, device)
    x = torch.randn(4, reads.DIM, dtype=torch.float16)
    assert torch.isfinite(reads.expert_step(bank, plan, x)).all()
