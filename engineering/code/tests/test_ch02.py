import math

import pytest
import torch
import torch.nn.functional as F

from ch02_how_models_learn import (
    SENTENCE,
    TARGETS,
    AdamW,
    W,
    X,
    accumulate,
    activations,
    entropy_and_kl,
    loss_and_gradients,
    nudge,
    one_big_batch,
    pass_flops,
    relative_error,
    sample_windows,
    trace_step,
)
from llmeng.data import load_tokenizer
from llmeng.model import GPT
from llmeng.specs import NOKHODI


def test_sample_windows_includes_the_last_start():
    rng = torch.Generator().manual_seed(0)
    inputs, targets = sample_windows(torch.arange(6), batch=32, time=3, rng=rng)
    assert inputs.shape == targets.shape == (32, 3)
    assert set(inputs[:, 0].tolist()) == {0, 1, 2}
    assert torch.equal(inputs, inputs[:, :1] + torch.arange(3))
    assert torch.equal(targets, inputs + 1)


def test_sample_windows_with_one_possible_start():
    ids = torch.tensor([5, 9, 2, 7])
    inputs, targets = sample_windows(ids, batch=2, time=3, rng=torch.Generator())
    assert inputs.tolist() == [[5, 9, 2], [5, 9, 2]]
    assert targets.tolist() == [[9, 2, 7], [9, 2, 7]]


def test_sample_windows_with_the_chapter_sentence():
    ids = torch.tensor(load_tokenizer().encode(SENTENCE)[:4])
    inputs, targets = sample_windows(ids, batch=1, time=3, rng=torch.Generator())
    assert inputs.tolist() == [[2032, 811, 998]]
    assert targets.tolist() == [[811, 998, 685]]


def test_sample_windows_needs_a_target_after_the_last_input():
    with pytest.raises(ValueError, match="next token"):
        sample_windows(torch.arange(3), batch=1, time=3, rng=torch.Generator())


def test_gradients_by_hand_equal_autograd_and_a_nudge():
    x, w = X.clone().requires_grad_(), W.clone().requires_grad_()
    F.cross_entropy(x @ w, TARGETS).backward()
    _, to_w, to_x = loss_and_gradients(X, W, TARGETS)
    assert torch.allclose(to_w, w.grad)
    assert torch.allclose(to_x, x.grad)
    assert nudge(W, 0, 2) == pytest.approx(to_w[0, 2].item(), abs=1e-3)


def test_cross_entropy_is_entropy_plus_kl():
    real, guess = torch.tensor([0.7, 0.2, 0.1]), torch.tensor([0.5, 0.3, 0.2])
    entropy, kl = entropy_and_kl(real, guess)
    assert entropy + kl == pytest.approx(-(real * guess.log()).sum().item())
    assert entropy_and_kl(real, real)[1] == pytest.approx(0.0)


def test_adamw_equals_pytorch():
    torch.manual_seed(0)
    mine = torch.randn(8, 8)
    theirs = torch.nn.Parameter(mine.clone())
    ours, reference = AdamW(lr=0.01), torch.optim.AdamW([theirs], lr=0.01)
    for _ in range(20):
        theirs.grad = torch.randn(8, 8)
        mine = ours.step(mine, theirs.grad)
        reference.step()
    assert torch.allclose(mine, theirs, atol=1e-6)


def test_accumulation_needs_the_total_token_count():
    torch.manual_seed(0)
    spec = NOKHODI.with_(layers=1, d_model=64, heads=1, kv_heads=1, d_ff=64)
    model = GPT(spec)
    parts = [torch.randint(0, spec.vocab, (n + 1,)) for n in (3, 40, 9, 2)]
    expected = one_big_batch(model, parts)
    assert relative_error(accumulate(model, parts, by_token=True), expected) < 1e-4
    assert relative_error(accumulate(model, parts, by_token=False), expected) > 0.1


def test_one_step_counts_every_gradient_and_releases_every_activation():
    spec = NOKHODI.with_(layers=2)
    log = trace_step(spec, batch=1, time=16).log
    assert log[-1] == (0, spec.params)
    peak = max(kept for kept, _ in log)
    double = max(kept for kept, _ in trace_step(spec, batch=2, time=16).log)
    assert double == pytest.approx(2 * peak, rel=0.01)


def test_activations_grow_with_the_square_of_the_length():
    spec = NOKHODI.with_(layers=2)
    per_token = [activations(spec, batch=1, time=t) / t for t in (32, 64, 128)]
    slope = spec.layers * (spec.heads + 1)
    assert per_token[1] - per_token[0] == pytest.approx(32 * slope, rel=0.01)
    assert per_token[2] - per_token[1] == pytest.approx(64 * slope, rel=0.01)


def test_frozen_blocks_save_most_activations_at_the_start():
    spec = NOKHODI.with_(tied=False)
    start = activations(spec, 1, 64, frozen=range(3))
    end = activations(spec, 1, 64, frozen=range(1, 4))
    assert start < 0.6 * end < end < activations(spec, 1, 64)


def test_a_training_step_costs_three_passes():
    torch.manual_seed(0)
    spec = NOKHODI.with_(layers=1, d_model=64, heads=1, kv_heads=1, d_ff=64)
    forward, step = pass_flops(GPT(spec), torch.randint(0, spec.vocab, (1, 17)))
    assert step / forward == pytest.approx(3.0, rel=0.01)


def test_a_new_model_starts_near_a_uniform_guess():
    torch.manual_seed(0)
    model, ids = GPT(NOKHODI), torch.randint(0, NOKHODI.vocab, (4, 33))
    loss = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    assert loss.item() == pytest.approx(math.log(NOKHODI.vocab), abs=0.15)
