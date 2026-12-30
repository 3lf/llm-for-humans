from weakref import ref

import pytest
import torch

import ch14_hang
from ch14_distributed_training import (
    FAST_NET,
    Ring,
    all_reduce_seconds,
    break_even_tokens,
    bubble,
    compare_strategies,
    ffn_traffic,
    tensor_parallel_ffn,
    train_step_seconds,
)
from ch14_memory import (
    best_interval,
    lost_share,
    saved_bytes,
    simulate_failures,
    state_per_gpu,
    window_peaks,
    windows_that_fit,
)
from llmeng.cost import H100, RTX_4090, train_state_bytes
from llmeng.model import GatedFFN
from llmeng.specs import KIB, MIB, NOKHODI, REF_8B
from llmeng.train import loss_on


@pytest.mark.parametrize("reason", ["connection closed by peer", "timed out"])
def test_failed_collective_reports_the_limit_instead_of_elapsed_time(
    reason, monkeypatch, tmp_path
):
    def fail(_):
        raise RuntimeError(reason)

    monkeypatch.setattr(ch14_hang.dist, "init_process_group", lambda *a, **k: None)
    monkeypatch.setattr(ch14_hang.dist, "all_reduce", fail)
    ch14_hang.worker(0, str(tmp_path), agree=False)
    lines = (tmp_path / "False-0.log").read_text().splitlines()
    assert lines == [
        "rank 0 step 0: all-reduce failed (timeout 5 s)",
        "rank 0 finished",
    ]


@pytest.mark.parametrize("size", [2, 3, 8])
def test_ring_gives_the_sum_and_sends_less_than_two_copies(size):
    values = [torch.randn(size * 5, dtype=torch.float64) for _ in range(size)]
    ring = Ring(size)
    for total in ring.all_reduce(values):
        assert torch.allclose(total, sum(values))
    assert ring.sent == pytest.approx(2 * (size - 1) / size * values[0].nbytes)


def test_all_strategies_train_the_same_model():
    rows = {row["name"]: row for row in compare_strategies(steps=2)}
    assert all(row["difference"] < 1e-9 for row in rows.values())
    assert rows["ZeRO-1"]["sent"] == rows["DDP"]["sent"]
    assert rows["ZeRO-3"]["sent"] == pytest.approx(1.5 * rows["DDP"]["sent"])
    assert rows["ZeRO-3"]["weights"] == 0.25


def test_split_ffn_equals_the_whole_ffn():
    ffn = GatedFFN(NOKHODI).double()
    x = torch.randn(3, 4, NOKHODI.d_model, dtype=torch.float64)
    ring = Ring(4)
    assert torch.allclose(tensor_parallel_ffn(ring, ffn, x), ffn(x))
    # The ring counts FP64 bytes of one device in one pass; the formula counts
    # BF16 bytes on all links in two passes.
    counted = ring.sent * ring.size / x[..., 0].numel() / 4 * 2 / KIB
    assert ffn_traffic(NOKHODI, 4)["tensor parallel"] == pytest.approx(counted)


def test_break_even_ignores_the_model_size():
    """At the break-even point the ring needs about as long as the compute."""
    gpus = 64
    tokens = round(gpus * break_even_tokens(H100, FAST_NET))
    compute, network = train_step_seconds(REF_8B, H100, tokens, gpus, FAST_NET)
    assert network / compute == pytest.approx(1, abs=0.1)
    assert all_reduce_seconds(0, 2, FAST_NET) > 0
    assert bubble(4, 4) == pytest.approx(3 / 7)


def test_memory_of_state_and_block():
    total = train_state_bytes(REF_8B)
    assert state_per_gpu(REF_8B, "DDP", 8) == total
    assert state_per_gpu(REF_8B, "ZeRO-3", 8) == pytest.approx(total / 8)
    short, long = (saved_bytes(NOKHODI, t) for t in (150, 300))
    assert long[0] == pytest.approx(4 * short[0], rel=0.02)  # maps: length squared
    assert long[1] == pytest.approx(2 * short[1], rel=0.02)


def test_loss_on_keeps_the_bf16_output_only_during_forward():
    model = torch.nn.Embedding(8, 7, dtype=torch.bfloat16)
    tokens = torch.zeros(2, 3, dtype=torch.long)
    outputs, live = [], []
    model.register_forward_hook(lambda _, x, y: outputs.append(ref(y)))

    def pack(tensor):
        if tensor.shape == (6, 7) and tensor.dtype == torch.float32:
            live.append(outputs[0]() is not None)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = loss_on(model, tokens, tokens)
    assert live and all(live)
    assert outputs[0]() is None
    loss.backward()


def test_capacity_uses_the_larger_backward_peak():
    forward, backward = window_peaks(REF_8B, recompute=True)
    assert forward == (512 + 500 + 2 * 1_000) * MIB
    assert backward == (512 + 3 * 1_000) * MIB
    forward, backward = window_peaks(REF_8B, recompute=False)
    assert backward - forward == 500 * MIB
    assert windows_that_fit(REF_8B, H100, "ZeRO-1", 2, True) == 0
    assert windows_that_fit(REF_8B, H100, "ZeRO-1", 8, True) == 10
    assert windows_that_fit(REF_8B, RTX_4090, "ZeRO-3", 8, True) == 1


def test_interval_formula_has_its_minimum_near_the_simulation():
    save, mtbf = 5 / 60, 24.0
    best = best_interval(save, mtbf)
    assert lost_share(best, save, mtbf) < lost_share(best * 1.3, save, mtbf)
    runs = [simulate_failures(best, save, mtbf, seed=s) for s in range(10)]
    assert sum(runs) / len(runs) == pytest.approx(
        lost_share(best, save, mtbf), abs=0.02
    )
