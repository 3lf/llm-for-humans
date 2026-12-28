import math

import pytest
import torch
import torch.nn.functional as F

import ch13_pretraining_recipe as recipe
from ch13_failures import IGNORE, masked_mean, resume, save
from ch13_muon import orthogonalize
from ch13_packing import document_mask, forward_masked, pack, padded_share
from ch13_precision import LossScaler
from ch13_pretraining_recipe import STEADY, Recipe, advance, start
from ch13_qknorm import WatchedAttention, print_results
from ch13_steady import first_step_after
from llmeng import results
from llmeng.model import GPT
from llmeng.specs import NOKHODI


def test_schedule_warms_up_holds_and_falls_to_zero():
    wsd = Recipe(peak=1.0, warmup=10, decay=20)
    assert wsd.lr(0, 100) == pytest.approx(0.1)
    assert wsd.lr(50, 100) == 1.0
    assert wsd.lr(90, 100) == pytest.approx(0.5)
    assert wsd.lr(99, 100) == pytest.approx(0.05)
    assert Recipe(peak=1.0, decay=10, planned=25).lr(30, 100) == 0.0


@pytest.mark.parametrize("spiked", [[], [3], [2, 3]])
def test_the_figure_has_two_traces_even_without_a_spike(spiked, monkeypatch, capsys):
    def run(seed, plan):
        norm = 10.0 if seed in spiked else 1.0
        loss = 6.0 if plan == recipe.PLAIN else 5.0
        return loss, [(i, plan.peak, loss, norm if i == 38 else 1.0) for i in range(42)]

    saved = {}
    monkeypatch.setattr(recipe, "train_run", run)
    monkeypatch.setattr(recipe.results, "save", saved.__setitem__)
    recipe.main()
    output = capsys.readouterr().out
    assert ("seed 2 around the spike" in output) == (2 in spiked)
    assert ("largest loss difference" in output) == bool(spiked)
    data = saved["ch13_pretraining_recipe"]
    assert list(data["cut"]) == spiked
    assert len(data["seed2"]) == len(data["seed2_cut"]) == 42
    assert data["seed2_cut"][0][0] == 5.0


@pytest.mark.parametrize(("first", "start"), [(3, 0), (38, 34), (60, 56), (119, 112)])
def test_seed_two_table_shows_the_first_spike(first, start, monkeypatch, capsys):
    def run(seed, plan):
        steps = {first, 119} if seed == 2 and plan == recipe.PLAIN else set()
        return 6.0, [
            (i, plan.peak, 6.0, 10.0 if i in steps else 1.0) for i in range(120)
        ]

    monkeypatch.setattr(recipe, "train_run", run)
    monkeypatch.delenv(recipe.results.RECORDING, raising=False)
    recipe.main()
    table = capsys.readouterr().out.split(" step    loss    norm\n")[1].split("\n\n")[0]
    rows = [line.split() for line in table.splitlines()]
    assert [int(row[0]) for row in rows] == list(range(start, start + 8))
    assert float(rows[first - start][2]) == 10.0


def test_step_after_a_spike_matches_a_simulated_adam():
    m = v = 0.0
    beta1, beta2 = 0.9, 0.999
    gradients = [1.0] * 20_000 + [40.0]
    for g in gradients:
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
    t = len(gradients)
    step = (m / (1 - beta1**t)) / math.sqrt(v / (1 - beta2**t))
    assert step == pytest.approx(first_step_after(40), rel=1e-6)
    assert first_step_after(1) == pytest.approx(1.0)
    assert first_step_after(40, beta2=0.95) < 1 < first_step_after(40)


def test_attention_report_uses_the_absolute_score(capsys):
    attention = WatchedAttention(NOKHODI, layer=0, qk_norm=False)
    scores = torch.tensor([[-12.0, 3.0]])
    attention.watch(scores, scores.softmax(-1))
    assert attention.largest == 12.0
    saved = results.read("ch13_qknorm")["ch13_qknorm"]
    print_results(**saved["data"])
    lines = capsys.readouterr().out.splitlines()
    assert "max |attention score|" in lines[0]
    assert lines == saved["text"]


def test_packing_fills_windows_and_the_mask_isolates_documents():
    torch.manual_seed(0)
    model, sep = GPT(NOKHODI).eval(), 10
    first, second = [5, 6, 7, 8], [9, 11, 12]
    window = torch.tensor([sep, *first, sep, *second])
    alone = model(torch.tensor([[sep, *second]]))[0]
    masked = forward_masked(model, window, document_mask(window, sep))
    assert torch.allclose(masked[5:], alone, atol=1e-4)
    causal = torch.ones(len(window), len(window), dtype=torch.bool).tril()
    plain = forward_masked(model, window, causal)
    assert torch.allclose(plain, model(window[None])[0], atol=1e-4)
    assert not torch.allclose(plain[5:], alone, atol=1e-2)
    windows = pack([[1] * 300, [2] * 100, [3] * 200], separator=0)
    assert windows.shape == (2, 256)
    assert (windows[0] == 0).sum() == 1 and (windows[1] == 0).sum() == 2


def test_guards_against_steps_that_are_not_finite():
    torch.manual_seed(0)
    model = GPT(NOKHODI)
    x = torch.randint(0, NOKHODI.vocab, (2, 8))
    y = x.roll(-1, dims=1)
    y[0, :3] = IGNORE
    expected = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    assert masked_mean(model, x, y).item() == pytest.approx(expected.item(), rel=1e-5)
    assert math.isnan(masked_mean(model, x, torch.full_like(y, IGNORE)).item())
    scaler = LossScaler(scale=1024.0, patience=3)
    assert not scaler.update(gradients_finite=False)
    assert scaler.scale == 512.0
    assert all(scaler.update(True) for _ in range(3))
    assert scaler.scale == 1024.0


def test_newton_schulz_brings_singular_values_near_one():
    g = torch.randn(64, 192) @ torch.diag(torch.logspace(-2, 0, 192))
    values = torch.linalg.svdvals(orthogonalize(g))
    assert values.min() > 0.5 and values.max() < 1.3


def test_full_resume_repeats_the_same_losses():
    run = start(0, STEADY)
    advance(run, STEADY, 6, 3)
    saved = save(run)
    straight = advance(run, STEADY, 6, 6)
    again = advance(resume(saved, STEADY), STEADY, 6, 6)
    assert [r[2] for r in again] == pytest.approx([r[2] for r in straight], abs=1e-5)


def test_padding_includes_a_last_batch_with_fewer_documents():
    assert padded_share([1, 3], 32) == pytest.approx(4 / 6)
    assert padded_share([1, 3, 5], 2) == pytest.approx(9 / 11)
    assert pack([[1]], separator=0).dtype == torch.long


def test_document_masks_also_work_with_shared_keys():
    torch.manual_seed(2)
    model = GPT(NOKHODI.with_(kv_heads=2)).eval()
    second = torch.tensor([0, 3, 4])
    window = torch.tensor([0, 1, 2, *second])
    actual = forward_masked(model, window, document_mask(window, 0))
    torch.testing.assert_close(actual[3:], model(second[None])[0], atol=1e-4, rtol=1e-5)
