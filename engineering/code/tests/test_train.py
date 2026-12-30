import copy
from statistics import fmean, stdev

import pytest
import torch

from llmeng.cost import RTX_4090, mean_bits
from llmeng.data import load_corpus, load_tokenizer
from llmeng.evaluate import paired_interval
from llmeng.model import GPT, RMSNorm
from llmeng.serving import make_requests, simulate
from llmeng.specs import NOKHODI, REF_3B, REF_8B
from llmeng.train import (
    loss_on,
    lr_at,
    make_optimizer,
    pick_device,
    sample_batch,
    split_corpus,
    train,
    val_loss,
)

SMALL = NOKHODI.with_(layers=2, d_model=64, heads=2, kv_heads=2, head_dim=32, d_ff=128)


def test_training_is_the_loop_written_by_hand():
    torch.manual_seed(0)
    model, ids = GPT(SMALL), torch.randint(0, 64, (600,))
    twin, rng = copy.deepcopy(model), torch.Generator().manual_seed(3)
    log = train(model, ids, ids, steps=6, batch=4, time=16, seed=3, log_every=5)
    optimizer = make_optimizer(twin, 1e-3)
    for step in range(6):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, 6, 1e-3, warmup=1)
        twin.zero_grad()
        loss_on(twin, *sample_batch(ids, 4, 16, rng)).backward()
        torch.nn.utils.clip_grad_norm_(twin.parameters(), 1.0)
        optimizer.step()
    assert [row["step"] for row in log] == [0, 5]
    for ours, other in zip(model.parameters(), twin.parameters(), strict=True):
        assert torch.allclose(ours, other, atol=1e-6)


def test_validation_uses_four_windows_of_the_requested_length():
    model, ids = GPT(SMALL), torch.arange(65)
    [row] = train(model, ids, ids, steps=1, batch=2, time=16)
    expected = loss_on(model, ids[:-1].view(4, 16), ids[1:].view(4, 16))
    assert row["val"] == pytest.approx(expected.item())


@pytest.mark.parametrize(
    ("size", "held", "time", "error"),
    [(17, 65, 16, "train_ids"), (65, 16, 16, "val_ids"), (65, 65, 0, "time")],
)
def test_bad_windows_leave_the_weights_unchanged(size, held, time, error):
    model = GPT(SMALL)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match=error):
        train(
            model, torch.arange(size), torch.arange(held), steps=1, batch=1, time=time
        )
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[key])


def test_one_validation_window_needs_one_extra_token():
    model, ids = GPT(SMALL), torch.arange(17)
    with pytest.raises(ValueError, match="val_ids"):
        val_loss(model, ids[:-1], time=16)
    expected = loss_on(model, ids[:-1][None], ids[1:][None])
    assert val_loss(model, ids, time=16) == pytest.approx(expected.item())


def test_rmsnorm_is_the_one_of_pytorch():
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(0))
    expected = torch.nn.RMSNorm(64, eps=1e-6, elementwise_affine=False)(x)
    assert torch.allclose(RMSNorm(64)(x), expected, atol=1e-6)


def test_only_matrices_get_weight_decay():
    for group in make_optimizer(GPT(SMALL), 1e-3).param_groups:
        decays = group["weight_decay"] > 0
        assert all((p.ndim >= 2) == decays for p in group["params"])


def test_validation_text_is_the_end_of_the_draft_and_is_not_trained_on():
    draft = torch.tensor(load_tokenizer().encode(load_corpus()))
    train_ids, val_ids = split_corpus(both_books=False)
    assert torch.equal(torch.cat((train_ids, val_ids)), draft)
    assert len(val_ids) / len(draft) == pytest.approx(0.1, abs=0.001)
    both, same_val = split_corpus()
    assert torch.equal(both[-len(train_ids) :], train_ids)
    assert torch.equal(same_val, val_ids)


def test_residual_outputs_start_smaller():
    torch.manual_seed(0)
    block = GPT(NOKHODI).blocks[0]
    assert block.attn.wq.weight.std().item() == pytest.approx(0.02, rel=0.05)
    small = 0.02 / (2 * NOKHODI.layers) ** 0.5
    for layer in (block.attn.wo, block.ffn.down):
        assert layer.weight.std().item() == pytest.approx(small, rel=0.05)


def test_temperature_samples_and_zero_is_greedy():
    torch.manual_seed(0)
    model, prompt = GPT(SMALL).eval(), torch.zeros(32, 3, dtype=torch.long)
    assert len(set(model.generate(prompt, 1)[:, -1].tolist())) == 1
    assert len(set(model.generate(prompt, 1, temperature=1.0)[:, -1].tolist())) > 1


def test_paired_interval_has_the_width_of_the_normal_formula():
    b = [float(i % 5 == 0) for i in range(1_000)]
    mean, low, high = paired_interval([0.0] * 1_000, b)
    half = 1.96 * stdev(b) / len(b) ** 0.5
    assert mean == pytest.approx(fmean(b))
    assert mean - low == pytest.approx(half, rel=0.1)
    assert high - mean == pytest.approx(half, rel=0.1)


def test_a_model_that_does_not_fit_is_an_error():
    big = REF_8B.with_(layers=64)
    with pytest.raises(ValueError, match="no request fits"):
        simulate(big, RTX_4090, make_requests(rate=1, count=1))


def test_tied_tables_count_once():
    assert mean_bits(REF_3B, 4, 32) == mean_bits(REF_3B, 4, 32, tables=1)
    assert mean_bits(REF_3B, 4, 32) == pytest.approx(6.017, abs=0.001)


def test_the_reader_can_choose_the_device(monkeypatch):
    monkeypatch.setenv("LLMENG_DEVICE", "cpu")
    assert pick_device() == torch.device("cpu")
