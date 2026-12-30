import pytest
import torch

from ch05_request_cost import (
    NVIDIA_BF16,
    flops_with_cache,
    flops_without_cache,
    serving_point,
)
from llmeng.cost import H100, max_sequences
from llmeng.model import GPT, KVCache
from llmeng.serving import (
    OUTPUT,
    PROMPT,
    Request,
    make_requests,
    percentiles,
    simulate,
)
from llmeng.specs import NOKHODI, REF_8B


def test_cache_saves_work():
    ratio = flops_without_cache(REF_8B, 500, 200) / flops_with_cache(REF_8B, 500, 200)
    assert ratio == pytest.approx(171, abs=1)


@torch.no_grad()
def test_cached_steps_give_the_same_logits():
    """Random tokens: a model that repeats itself would hide a broken cache."""
    torch.manual_seed(0)
    model = GPT(NOKHODI).eval()
    tokens = torch.randint(0, NOKHODI.vocab, (1, 24))
    cache = KVCache(NOKHODI, batch=1, max_len=24)
    parts = [model(tokens[:, :8], cache)]
    parts += [model(tokens[:, i : i + 1], cache) for i in range(8, 24)]
    assert torch.allclose(torch.cat(parts, dim=1), model(tokens), atol=1e-4)


def test_more_users_cost_latency_and_save_money():
    points = [serving_point(REF_8B, H100, n) for n in (1, 16, 256)]
    steps = [p.step_s for p in points]
    prices = [p.dollars_per_million[1] for p in points]
    assert steps == sorted(steps)
    assert prices == sorted(prices, reverse=True)


def test_formula_is_within_ten_percent_of_the_published_benchmark():
    for batch, measured in NVIDIA_BF16:
        ours = serving_point(REF_8B, H100, batch, 1_000, 1_000).output_per_s
        assert measured / ours == pytest.approx(1, abs=0.1)


def test_simulation_serves_every_token_in_order():
    requests = make_requests(rate=5, count=100)
    simulate(REF_8B, H100, requests)
    for request in requests:
        assert len(request.token_times) == request.output
        assert request.token_times == sorted(request.token_times)
        assert request.ttft > 0


def test_overloaded_simulation_finishes_at_the_ceiling():
    slots = max_sequences(REF_8B, H100, PROMPT + 2 * OUTPUT)
    ceiling = serving_point(REF_8B, H100, slots).output_per_s / OUTPUT
    requests = make_requests(rate=2 * ceiling, count=10_000)
    simulate(REF_8B, H100, requests)
    finished = len(requests) / max(r.token_times[-1] for r in requests)
    assert finished == pytest.approx(ceiling, rel=0.05)


def test_percentile_is_nearest_rank():
    values = [0.158] * 19 + [3.0]
    assert percentiles(values, 95, 99) == [0.158, 3.0]


def test_gaps_are_differences_between_tokens():
    request = Request(0.0, 10, 3, [1.0, 1.5, 2.5])
    assert request.gaps == [0.5, 1.0]
