import inspect
import shlex
from pathlib import Path

import numpy as np
import torch

import ch20_serving_engine as engine
from ch16_policy import encode_answers, encode_prompts, token_logp
from ch17_grpo import grpo_step
from ch19_formats import FP4_LEVELS, RoundedKVCache, mxfp4
from ch19_qat import prune
from ch19_quantization import awq, fake_quantize, output_error
from ch19_unpack import unpack
from ch20_prefix_tree import PrefixCache
from ch20_serving_engine import Policy, serve
from ch21_speculative_decoding import CachedModel, ModelDraft, speculate
from ch23_benchmarking import Engine, capped_loop, closed_loop, percentile_interval
from ch24_evaluation_release import change_of, macro_f1_of
from llmeng.book import FENCE
from llmeng.cost import H100
from llmeng.model import GPT
from llmeng.serving import Request, make_requests
from llmeng.specs import NOKHODI, REF_8B


def run_example(marker: str) -> dict:
    part = Path(__file__).resolve().parents[2] / "part-06.md"
    commands = [
        body
        for _, _, language, body in FENCE.findall(part.read_text(encoding="utf-8"))
        if language == "bash" and marker in body
    ]
    assert len(commands) == 1
    *prefix, code = shlex.split(commands[0])
    assert prefix == ["uv", "run", "python", "-c"]
    scope = {}
    exec(code, scope)
    return scope


# ch17
def test_grpo_step_makes_the_paid_answer_more_likely():
    torch.manual_seed(0)
    model = GPT(NOKHODI.with_(layers=1)).eval()
    prompts = encode_prompts(["تیکت: سلام\nموضوع:"] * 8)
    answers = encode_answers([" مالی\n"] * 4 + [" فنی\n"] * 4, length=8)
    rewards = torch.tensor([[1.0] * 4 + [0.0] * 4])

    def gap() -> float:
        logp = token_logp(model, prompts, answers).sum(-1)
        return (logp[:4].mean() - logp[4:].mean()).item()

    before = gap()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    grpo_step(model, optimizer, prompts, answers, rewards)
    assert gap() > before


# ch19
def test_awq_protects_a_column_with_a_large_input():
    rng = torch.Generator().manual_seed(0)
    x, w = torch.randn(4_096, 64, generator=rng), torch.randn(32, 64, generator=rng)
    x[:, 7] *= 60
    w[:, 7] /= 60
    moment = (x.T @ x / len(x)).double()
    plain = output_error(w, fake_quantize(w, 4, 32), moment)
    assert output_error(w, awq(w, moment, 4, 32), moment) < 0.8 * plain


def test_mxfp4_puts_the_largest_value_between_4_and_8():
    x = torch.zeros(1, 32)
    x[0, :3] = torch.tensor([6.0, 1.5, -3.0])  # all three are FP4 levels
    assert torch.equal(mxfp4(x), x)
    assert set(x[0, :3].tolist()) <= set(FP4_LEVELS.tolist())


def test_one_scale_for_a_channel_isolates_a_large_channel():
    rng = torch.Generator().manual_seed(0)
    k = torch.randn(1, NOKHODI.kv_heads, 16, NOKHODI.head_dim, generator=rng)
    k[..., 5] *= 100
    errors = {}
    for axis in ("token", "channel"):
        cache = RoundedKVCache(NOKHODI, 1, 16, k_bits=4, v_bits=16, k_axis=axis)
        rounded, _ = cache.update(0, k, k)
        errors[axis] = (rounded - k)[..., 6:].abs().mean()
    assert errors["channel"] < errors["token"] / 5


def test_pruning_removes_the_smallest_weights_of_both_signs():
    w = torch.tensor([[-4.0, -1.0, 2.0, 3.0]])
    assert prune(w, 0.5).tolist() == [[-4.0, 0.0, 0.0, 3.0]]


def test_unpack_restores_the_codes_in_order():
    codes = torch.arange(32, dtype=torch.uint8).remainder(16).view(1, 32)
    packed = (codes[:, 0::2] << 4) | codes[:, 1::2]
    restored = unpack(packed, torch.full((1, 1), 0.5, dtype=torch.float16))
    assert restored.tolist() == ((codes.float() - 8) * 0.5).tolist()


# ch20
def test_eviction_removes_the_prompt_that_nobody_used():
    cache = PrefixCache(capacity=12)
    for prompt in ([1] * 4, [2] * 4, [3] * 4):
        cache.add(prompt)
    cache.add([1] * 4)  # used again: now [2] * 4 is the oldest
    cache.add([4] * 4)
    assert cache.add([1] * 4) == 4
    assert cache.add([2] * 4) == 0


def test_a_cached_prefix_shortens_the_first_token():
    times = []
    for cached in (False, True):
        request = Request(0.0, 1_000, 2)
        serve(REF_8B, H100, [request], Policy(prefix_cache=cached))
        times.append(request.ttft)
    assert times[1] < 0.3 * times[0]


def test_prompt_priority_delays_the_next_token_across_many_steps(monkeypatch, capsys):
    marker = "import ch20_serving_engine"
    run_example(marker)
    assert capsys.readouterr().out.splitlines()[0] == "19.5 19.5"

    source = inspect.getsource(engine.plan_step)
    assert source.count("job.missing > 1") == 1
    scope = vars(engine).copy()
    exec(source.replace("job.missing > 1", "job.missing == 1"), scope)
    monkeypatch.setattr(engine, "plan_step", scope["plan_step"])
    result = run_example(marker)
    window, header, full = capsys.readouterr().out.splitlines()
    assert window == "19.7 565.4"
    assert header == engine.HEAD
    assert full.split() == ["23", "338", "12.7", "294", "1744"]
    assert list(result["gaps"]([19, 20, 21, 30])) == [1000]


# ch21
def test_every_right_guess_gives_one_free_token():
    torch.manual_seed(0)
    main = GPT(NOKHODI).eval()
    prompt = torch.randint(0, NOKHODI.vocab, (12,)).tolist()
    rng = torch.Generator().manual_seed(0)
    draft = ModelDraft(CachedModel(main, 0, 64), rng)
    run = speculate(CachedModel(main, 0, 64), draft, prompt, 20, 4, rng)
    assert run.passes == 4  # five tokens for each pass


def lively(layers: int, seed: int) -> GPT:
    """A random model whose next token depends on the whole text."""
    torch.manual_seed(seed)
    model = GPT(NOKHODI.with_(layers=layers, tied=False)).eval()
    for block in model.blocks:
        block.attn.wo.weight.data *= 50
        block.ffn.down.weight.data *= 50
    return model


def test_greedy_speculation_with_many_rejections_changes_no_token():
    main, small = lively(2, seed=0), lively(1, seed=1)
    prompt = torch.randint(0, NOKHODI.vocab, (1, 12))
    plain = main.generate(prompt, 24)[0].tolist()
    assert len(set(plain[12:])) > 3  # not one token again and again
    rng = torch.Generator().manual_seed(0)
    draft = ModelDraft(CachedModel(small, 0, 64), rng)
    run = speculate(CachedModel(main, 0, 64), draft, prompt[0].tolist(), 24, 3, rng)
    assert run.accepted < run.tested
    assert run.tokens[: len(plain)] == plain


# ch22
def test_cost_per_thousand_replies_that_meet_both_limits(capsys):
    result = run_example("from ch22_hardware import")
    assert capsys.readouterr().out.splitlines() == ["9527 10000", "7.01 7.36"]
    sample = result["sample"]
    assert sample == result["requests"][500:]
    assert result["count"] / len(sample) == engine.good_share(sample)


# ch23
def test_closed_loop_starts_each_clock_at_the_end_of_another_answer():
    plan = make_requests(rate=1, count=60)
    closed_loop(Engine(), 8, plan)
    ends = {r.token_times[-1] for r in plan}
    assert all(r.arrival in ends for r in plan[8:])


def test_a_low_cap_sends_late_and_never_has_more_open_requests():
    plan = make_requests(rate=24, count=300)
    sent = capped_loop(Engine(), plan, 16)
    ends = [r.token_times[-1] for r in plan]
    assert sent[-1] > plan[-1].arrival + 1
    for now in sent:
        assert sum(s <= now < e for s, e in zip(sent, ends, strict=True)) <= 16


def test_blocks_of_neighbours_widen_the_interval_when_neighbours_agree():
    values = np.repeat(np.random.default_rng(0).exponential(size=50), 40).tolist()
    single, blocks = (percentile_interval(values, 90, block) for block in (1, 40))
    assert blocks[1] - blocks[0] > 2 * (single[1] - single[0])


# ch24
def test_change_of_is_positive_when_the_new_version_is_better():
    rng = np.random.default_rng(0)
    truth, groups = rng.integers(0, 5, 2_000), rng.integers(0, 400, 2_000)
    old = np.where(rng.random(2_000) < 0.2, (truth + 1) % 5, truth)
    new = np.where(rng.random(2_000) < 0.1, (truth + 1) % 5, truth)
    change, low, high = change_of(macro_f1_of, truth, old, new, groups)
    assert 0 < low < change < high
    assert abs(change - 0.1) < 0.03
