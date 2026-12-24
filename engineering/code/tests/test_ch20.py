import random

import pytest
import torch

from ch20_grammar import JSON, build_grammar, compile_masks, pick
from ch20_kernels import full_attention, tiled_attention
from ch20_prefix_tree import PrefixCache, reuse_error, shared_length
from ch20_serving_engine import (
    MAX_LEN,
    Job,
    Policy,
    disaggregate,
    largest_budget,
    make_trace,
    sequence_limits,
    serve,
    slot_plan,
    step_time,
)
from llmeng.cost import H100, RTX_4090
from llmeng.data import load_tokenizer
from llmeng.model import GPT
from llmeng.serving import Request
from llmeng.specs import NOKHODI, REF_8B

POLICIES = [
    Policy(max_seqs=16, refill=False),
    Policy(reserve=MAX_LEN),
    Policy(prefix_cache=True, token_budget=512),
]


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_serves_every_token_in_order(policy):
    requests = make_trace(rate=10, count=120, documents=0.05)
    log = serve(REF_8B, H100, requests, policy)
    for request in requests:
        assert len(request.token_times) == request.output
        assert request.token_times == sorted(request.token_times)
        assert request.ttft > 0
    assert all(step.used <= 1 for step in log)


def test_preemption_loses_work_but_no_token():
    requests = make_trace(rate=1e6, count=150)
    log = serve(REF_8B, RTX_4090, requests, Policy(token_budget=512))
    assert sum(step.preempted for step in log) > 0
    assert sum(step.again for step in log) > 0
    assert all(len(r.token_times) == r.output for r in requests)


def test_the_token_budget_keeps_the_promise_when_documents_arrive():
    budget = largest_budget(REF_8B, H100, itl=0.04)
    requests = make_trace(rate=20, count=400, documents=0.05)
    serve(REF_8B, H100, requests, Policy(prefix_cache=True, token_budget=budget))
    assert max(gap for r in requests for gap in r.gaps) < 1.15 * 0.04


def test_the_sequence_limit_is_the_last_batch_inside_the_target():
    allowed, fits = sequence_limits(documents=0)
    assert allowed < fits  # shared tokens take no memory, but every step reads them
    ticket = Job(Request(0, 1_100, 200), shared=800, cached=1_100)
    for count, inside in ((allowed, True), (allowed + 1, False)):
        step = step_time(REF_8B, H100, [(ticket, 1)] * count)
        assert (step.seconds <= 0.04) == inside


def test_split_devices_give_the_same_number_of_tokens():
    requests = make_trace(rate=10, count=100)
    disaggregate(H100, requests, Policy(), link=12.5e9, readers=2)
    assert all(len(r.token_times) == r.output for r in requests)


def test_refill_never_needs_more_steps_than_a_static_batch():
    lengths = [10, 200, 20, 150, 30, 40, 180, 10, 60, 20]
    ends = [max(e for *_, e in slot_plan(lengths, 4, r)) for r in (False, True)]
    assert ends == [440, 220]


def test_radix_tree_agrees_with_a_search_over_all_old_prompts():
    rng = random.Random(0)
    cache, seen = PrefixCache(capacity=10**6), []
    for _ in range(300):
        prompt = [rng.randrange(2) for _ in range(rng.randrange(1, 12))]
        expected = max((shared_length(prompt, old) for old in seen), default=0)
        assert cache.add(prompt) == expected
        seen.append(prompt)
    assert cache.size == sum(len(node.tokens) for node in cache.nodes())


def test_eviction_keeps_the_shared_start():
    cache = PrefixCache(capacity=14)
    for last in range(5):
        cache.add([1] * 10 + [2 + last] * 2)
    assert cache.size <= 14
    assert cache.add([1] * 10 + [99]) == 10


def test_reused_keys_and_values_give_the_same_logits():
    torch.manual_seed(0)
    assert reuse_error(GPT(NOKHODI).eval(), piece=16) < 1e-4


def test_tiled_attention_is_exact_even_for_large_scores():
    rng = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(100, 8, generator=rng, dtype=torch.float64) for _ in "qkv")
    tiled = tiled_attention(60 * q, k, v, tile=16)
    assert torch.allclose(tiled, full_attention(60 * q, k, v), atol=1e-9)


def test_grammar_allows_exactly_the_tokens_that_can_continue():
    vocab, grammar = load_tokenizer().bytes_of, build_grammar(list(JSON))
    masks = compile_masks(grammar, vocab)
    legal = {vocab[token] for token in masks[grammar.walk(b'{"topic')]}
    assert b'"' in legal
    assert all(b'": "'.startswith(text) for text in legal)


def test_random_logits_still_give_a_legal_answer():
    vocab, grammar = load_tokenizer().bytes_of, build_grammar(list(JSON))
    masks, rng = compile_masks(grammar, vocab), torch.Generator().manual_seed(0)
    for _ in range(20):
        state, text = grammar, b""
        while not state.end:
            token = pick(torch.randn(len(vocab), generator=rng), masks[state])
            state, text = masks[state][token], text + vocab[token]
        assert text.decode() in JSON
