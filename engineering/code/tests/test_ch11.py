import pytest
import torch

from ch11_beyond_autoregressive import (
    DIM,
    broken_share,
    denoise,
    diffusion_speedup,
    directions,
    hybrid_gain,
    marginals,
    read,
    recall_after_updates,
    sequences_that_fit,
    sparse_chain,
    state_bytes,
    write_delta,
    write_sum,
)
from ch11_mtp import WINDOW, Branch, hidden_states, triples
from llmeng.cost import H100, kv_bytes_per_token, max_sequences
from llmeng.model import GPT
from llmeng.specs import NOKHODI, REF_8B


def test_recurrence_equals_attention_without_softmax():
    rng = torch.Generator().manual_seed(0)
    keys, values = directions(20, DIM, rng), directions(20, DIM, rng)
    query = directions(1, DIM, rng)[0]
    state = torch.zeros(DIM, DIM)
    for key, value in zip(keys, values, strict=True):
        state = write_sum(state, key, value)
    assert torch.allclose(read(state, query), (keys @ query) @ values, atol=1e-6)


def test_delta_rule_replaces_an_old_value():
    assert recall_after_updates(write_delta, 4) > recall_after_updates(write_sum, 4)


def test_marginals_match_brute_force():
    table = sparse_chain(states=4, successors=2)
    known = torch.tensor([[-1, 2, -1, -1]])
    total = torch.zeros(4, 4, dtype=torch.double)
    for text in torch.cartesian_prod(*[torch.arange(4)] * 4):
        if text[1] == 2:
            weight = (table + 1e-6)[text[:-1], text[1:]].prod()
            total[torch.arange(4), text] += weight
    expected = total / total.sum(dim=1, keepdim=True)
    assert torch.allclose(marginals(table, known)[0], expected, atol=1e-5)


def test_one_token_per_pass_breaks_nothing():
    table = sparse_chain()
    rng = torch.Generator().manual_seed(0)
    slow, fast = denoise(table, 16, 1, 200, rng), denoise(table, 16, 16, 200, rng)
    assert (len(slow), len(fast)) == (17, 2)
    assert broken_share(table, slow[-1]) < 0.001 < broken_share(table, fast[-1])


def test_tokens_that_are_far_apart_can_be_written_together():
    table = sparse_chain(seed=1)
    shares = []
    for spread in (False, True):
        rng = torch.Generator().manual_seed(0)
        shares.append(broken_share(table, denoise(table, 32, 8, 200, rng, spread)[-1]))
    assert shares[0] > 0.1 and shares[1] < 0.01


def test_state_does_not_grow_without_attention():
    assert state_bytes(REF_8B, 10, 0) == state_bytes(REF_8B, 10**6, 0) == 32 * 2**20
    assert state_bytes(REF_8B, 100, 1) == 100 * kv_bytes_per_token(REF_8B)


def test_a_busy_card_removes_the_gain_of_diffusion():
    alone, busy = (diffusion_speedup(b, 32, 8, 1_100) for b in (1, 128))
    assert alone == pytest.approx(4, abs=0.01)
    assert busy < 1


def test_hybrid_pays_only_with_a_long_context():
    assert sequences_that_fit(8_192, 1) == max_sequences(REF_8B, H100, 8_192)
    assert hybrid_gain(64, 100) < 1 < hybrid_gain(32, 8_192) < 4


def test_branch_sees_only_what_it_may_see():
    model = GPT(NOKHODI.with_(layers=1)).eval()
    ids = torch.randint(0, NOKHODI.vocab, (WINDOW,))
    hidden, following, target = triples(*hidden_states(model, ids))
    assert torch.equal(target, ids[2:])
    assert torch.allclose(model.head(hidden), model(ids[None])[0, :-2], atol=1e-5)
    changed = following.roll(1)
    blind, seeing = (Branch(model, sees_next) for sees_next in (False, True))
    assert torch.equal(blind(hidden, following), blind(hidden, changed))
    assert not torch.equal(seeing(hidden, following), seeing(hidden, changed))


def test_last_pass_fills_only_the_open_positions():
    rng = torch.Generator().manual_seed(7)
    for count, expected in [(2, [5, 3, 1, 0]), (8, [5, 0])]:
        history = denoise(sparse_chain(), 5, count, 3, rng)
        assert [int((row[0] == -1).sum()) for row in history] == expected
        for before in history[:-1]:
            known = before != -1
            assert torch.equal(before[known], history[-1][known])


@pytest.mark.parametrize("count", [0, -1])
def test_each_pass_must_make_progress(count):
    with pytest.raises(ValueError, match="per_pass"):
        denoise(sparse_chain(), 5, count, 3, torch.Generator())
