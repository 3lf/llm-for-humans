import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from llmeng import cost, results
from llmeng.bpe import BPE
from llmeng.cache import load_or_train
from llmeng.data import load_tokenizer
from llmeng.model import GPT, KVCache, count_params
from llmeng.specs import KIB, NOKHODI, REF_8B
from llmeng.train import loss_on, lr_at, sample_batch, val_loss


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(NOKHODI).eval()


@pytest.mark.parametrize("changes", [{}, {"kv_heads": 2}, {"tied": False}])
def test_param_formula_matches_real_model(changes):
    spec = NOKHODI.with_(**changes)
    assert count_params(GPT(spec)) == spec.params


def test_reference_model_numbers():
    assert REF_8B.params == 8_028_164_096
    assert cost.kv_bytes_per_token(REF_8B) == 128 * KIB


@torch.no_grad()
@pytest.mark.parametrize("kv_heads", [4, 2, 1])
def test_cache_gives_the_same_logits(kv_heads):
    torch.manual_seed(0)
    spec = NOKHODI.with_(kv_heads=kv_heads)
    model, tokens = GPT(spec).eval(), torch.randint(0, 2_048, (2, 12))
    cache = KVCache(spec, 2, 12)
    parts = [model(tokens[:, :7], cache)]
    parts += [model(tokens[:, i : i + 1], cache) for i in range(7, 12)]
    assert torch.allclose(model(tokens), torch.cat(parts, dim=1), atol=1e-5)
    assert cache.nbytes == 2 * 12 * cost.kv_bytes_per_token(spec, 4)


@torch.no_grad()
def test_future_tokens_do_not_change_the_past(model):
    tokens = torch.randint(0, 2_048, (1, 10))
    changed = tokens.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 2_048
    assert torch.allclose(model(tokens)[:, :-1], model(changed)[:, :-1])


def test_bpe_round_trip():
    text = "می‌شه یا نمی‌شه؟ model 8B 🙂"
    small = BPE.train("می‌شه می‌شه نمی‌شه", vocab_size=270)
    assert small.decode(small.encode(text)) == text
    assert load_tokenizer().vocab_size == NOKHODI.vocab
    assert load_tokenizer().decode(load_tokenizer().encode(text)) == text


def test_decode_is_memory_bound_and_prefill_is_compute_bound():
    decode = cost.step_time(REF_8B, cost.H100, batch=1, new_tokens=1, context=500)
    prefill = cost.step_time(
        REF_8B, cost.H100, batch=1, new_tokens=2_000, context=1_000
    )
    assert decode.bound == "memory"
    assert prefill.bound == "compute"


def test_learning_rate_schedule():
    rates = [lr_at(s, 100, 1.0, warmup=10) for s in range(100)]
    assert max(rates) == 1.0
    assert rates[0] == pytest.approx(0.1)
    assert rates[-1] == pytest.approx(0.1, abs=0.01)


@torch.no_grad()
def test_flop_formula_agrees_with_the_counter_of_pytorch(model):
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 64, dtype=torch.long))
    # The model multiplies the complete 64 x 64 square and masks half of it later.
    formula = cost.forward_flops(NOKHODI, new_tokens=64, context=64)
    assert counter.get_total_flops() == pytest.approx(formula, rel=1e-3)


@torch.no_grad()
def test_full_cache_is_an_error(model):
    cache = KVCache(NOKHODI, 1, 4)
    model(torch.zeros(1, 4, dtype=torch.long), cache)
    with pytest.raises(ValueError, match="positions"):
        model(torch.zeros(1, 1, dtype=torch.long), cache)


def test_validation_loss_uses_each_target_once(model):
    ids = torch.randint(0, 2_048, (3 * 32 + 5,))
    inputs, targets = ids[:96].view(3, 32), ids[1:97].view(3, 32)
    expected = loss_on(model, inputs, targets).item()
    assert val_loss(model, ids, time=32) == pytest.approx(expected, rel=1e-5)


def test_targets_are_the_input_shifted_by_one():
    rng = torch.Generator().manual_seed(0)
    inputs, targets = sample_batch(torch.arange(100), batch=4, time=8, rng=rng)
    assert torch.equal(inputs + 1, targets)


def test_weights_are_trained_once_and_a_broken_run_leaves_no_file(tmp_path):
    calls, path = [], tmp_path / "cache" / "model.pt"

    def broken():
        calls.append("broken")
        raise KeyboardInterrupt

    def works():
        calls.append("works")
        return {"w": torch.ones(2)}

    with pytest.raises(KeyboardInterrupt):
        load_or_train(path, broken)
    for _ in range(2):
        assert torch.equal(load_or_train(path, works)["w"], torch.ones(2))
    assert calls == ["broken", "works"]


def test_kv_heads_must_divide_the_heads():
    with pytest.raises(ValueError, match="divisible"):
        NOKHODI.with_(kv_heads=3)


def test_a_new_recording_keeps_the_other_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "OUTPUTS", tmp_path)
    monkeypatch.setenv(results.RECORDING, "1")
    results.write("ch04_roofline", text=["a", "", "\u200cb"], data={"rows": [[1, 0.1]]})
    results.save("ch04_other", {"x": 1})
    results.save("ch04_roofline", {"rows": [[2, 0.2]]})
    monkeypatch.delenv(results.RECORDING)
    results.save("ch04_other", {"x": 2})  # a plain run changes nothing
    assert results.read("ch04_roofline") == {
        "ch04_other": {"text": [], "data": {"x": 1}},
        "ch04_roofline": {"text": ["a", "", "\u200cb"], "data": {"rows": [[2, 0.2]]}},
    }
    assert [path.name for path in tmp_path.iterdir()] == ["ch04.json"]
