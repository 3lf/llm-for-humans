import pytest
import torch

from ch15_failures import end_is_padding, no_mask
from ch15_forgetting import dial
from ch15_lora import (
    ALL_LINEAR,
    ATTENTION,
    LoRA,
    add_lora,
    merge_lora,
    train_new_tokens,
)
from ch15_memory import (
    adapter_params,
    block_values,
    held_bytes,
    nf4_base_bytes,
    print_budget,
    print_check,
    step_peak_bytes,
)
from ch15_merge import grid_step, lost_share, to_grid
from ch15_rank import energy
from llmeng import results
from llmeng.model import GPT, count_params
from llmeng.specs import GIB, NOKHODI, REF_8B
from llmeng.tasks import END, IGNORE, encode_chat, sft, trainable

TINY = NOKHODI.with_(layers=2, d_model=32, heads=2, kv_heads=1, head_dim=16, d_ff=48)
TOKENS = torch.arange(12).view(2, 6)


def adapted(rank: int = 4, names=ALL_LINEAR) -> tuple[GPT, GPT]:
    torch.manual_seed(0)
    base = GPT(TINY)
    return base, add_lora(base, rank, names)


def test_adapter_starts_as_the_base_and_merges_without_a_change():
    base, model = adapted()
    assert torch.equal(model(TOKENS), base(TOKENS))
    for module in model.modules():
        if isinstance(module, LoRA):
            torch.nn.init.normal_(module.b, std=0.1)
    assert not torch.allclose(model(TOKENS), base(TOKENS), atol=1e-3)
    merged = merge_lora(model)
    assert torch.allclose(merged(TOKENS), model(TOKENS), atol=1e-4)
    assert count_params(merged) == TINY.params


def test_first_gradient_reaches_only_b():
    _, model = adapted()
    model(TOKENS).square().mean().backward()
    layer = model.blocks[0].ffn.up
    assert layer.a.grad.abs().max() == 0
    assert layer.b.grad.abs().max() > 0


@pytest.mark.parametrize("names", [ATTENTION, ALL_LINEAR])
def test_adapter_params_against_a_count(names):
    _, model = adapted(names=names)
    counted = sum(p.numel() for p in trainable(model))
    assert counted == adapter_params(TINY, 4, names)


def test_only_the_new_rows_of_the_table_move():
    base, model = adapted()
    train_new_tokens(model, [END])
    sft(model, [encode_chat("a", "b")], steps=3, lr=1e-2, seed=0, batch=2)
    moved = (model.embed.weight != base.embed.weight).any(dim=1).nonzero().flatten()
    assert moved.tolist() == [END]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_new_token_mask_keeps_the_gradient_type(dtype):
    model = GPT(TINY).to(dtype)
    train_new_tokens(model, [1, 3])
    table = model.embed.weight
    grad = torch.autograd.grad(table.sum(), table)[0]
    assert grad.dtype == dtype
    assert grad.any(dim=1).nonzero().flatten().tolist() == [1, 3]


def test_broken_masks():
    example = encode_chat("سلام", " مالی\n")
    assert END not in end_is_padding(example)[1]
    assert IGNORE not in no_mask(example)[1]


def test_dial_returns_to_the_base():
    base, model = adapted()
    for module in model.modules():
        if isinstance(module, LoRA):
            torch.nn.init.normal_(module.b)
    assert torch.allclose(dial(base, model, 0.0)(TOKENS), base(TOKENS))


def test_energy_of_a_low_rank_matrix():
    update = torch.randn(20, 3) @ torch.randn(3, 30)
    assert energy(update, (3,))[0] == pytest.approx(1, abs=1e-5)


def test_cpu_on_an_mps_host_never_reads_the_mps_allocator(monkeypatch, capsys):
    monkeypatch.setenv("LLMENG_DEVICE", "cpu")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.mps, "current_allocated_memory", lambda: pytest.fail("MPS on CPU")
    )
    print_check(batch=1, time=8)
    assert "skipped" in capsys.readouterr().out
    with pytest.raises(ValueError, match="MPS"):
        held_bytes(GPT(TINY), batch=1, time=8, recompute=False)


def test_numbers_of_the_8b_budget():
    assert adapter_params(REF_8B, 16, ALL_LINEAR) == 41_943_040
    assert nf4_base_bytes(REF_8B) / GIB == pytest.approx(5.31, abs=0.01)
    assert block_values(REF_8B) == 90_112


def test_sft_keeps_logits_during_the_loss_and_block_rebuild():
    for tokens, positions in [(1_200, 1_200), (4_096, 200)]:
        table = 4 * positions * REF_8B.vocab
        edges = 2 * tokens * REF_8B.layers * REF_8B.d_model
        block = 2 * tokens * block_values(REF_8B)
        peak = step_peak_bytes(REF_8B, tokens, positions, True)
        assert peak == edges + max(4 * table, block + table)
        assert step_peak_bytes(REF_8B, tokens, positions, True, False) == peak - table


def test_estimates_match_the_recorded_budget(capsys):
    record = results.read("ch15_memory")["ch15_memory"]
    assert print_budget() == record["data"]
    assert capsys.readouterr().out.strip() in "\n".join(record["text"])


def test_a_merge_into_4bit_weights_loses_small_updates_and_keeps_large_ones():
    torch.manual_seed(0)
    base = torch.randn(8, 64)
    step = grid_step(base)
    assert torch.allclose(to_grid(to_grid(base, step), step), to_grid(base, step))
    direction = torch.randn(8, 64).sign() * step
    assert lost_share(base, 0.4 * direction) == pytest.approx(1)
    assert lost_share(base, 0.9 * direction) < 0.1
