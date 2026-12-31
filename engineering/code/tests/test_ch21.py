import pytest
import torch

from ch21_speculative_decoding import (
    DRAFT_8B,
    CachedModel,
    MarkovChain,
    ModelDraft,
    NgramDraft,
    best_length,
    free_tokens,
    make_chains,
    one_hot,
    speculate,
    speedup,
    speedup_at,
    step_bits,
    tokens_per_round,
    verify,
)
from llmeng.cost import weight_traffic
from llmeng.model import GPT
from llmeng.specs import NOKHODI, REF_8B


class Script:
    """A main model that always writes one known text."""

    def __init__(self, text: list[int], vocab: int):
        self.text, self.vocab = text, vocab

    def read(self, tokens: list[int]) -> torch.Tensor:
        following = self.text[len(tokens) - 15 : len(tokens) + 1]
        return torch.stack([one_hot(token, self.vocab) for token in following])

    def forget(self, length: int) -> None:
        pass


def test_two_paths_add_up_to_the_target_distribution():
    p, q = make_chains()
    accepted = torch.minimum(p, q)
    rest = (p - q).clamp(min=0)
    rejected = 1 - accepted.sum(dim=1, keepdim=True)
    replaced = rejected * rest / rest.sum(dim=1, keepdim=True)
    assert torch.allclose(accepted + replaced, p, atol=1e-6)


def test_verify_follows_the_main_model():
    p, q = torch.tensor([0.6, 0.4]), torch.tensor([0.9, 0.1])
    rng = torch.Generator().manual_seed(0)
    guesses = torch.multinomial(q, 20_000, replacement=True, generator=rng).tolist()
    results = [verify(guess, p, q, rng) for guess in guesses]
    assert sum(token == 0 for token, _ in results) / 20_000 == pytest.approx(
        0.6, abs=0.015
    )
    assert sum(kept for _, kept in results) / 20_000 == pytest.approx(0.7, abs=0.015)


@pytest.mark.parametrize("k", [0, 15, 16, 32])
@pytest.mark.parametrize("same", [True, False])
def test_markov_chain_keeps_the_row_before_the_first_guess(k, same):
    table = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    rng = torch.Generator().manual_seed(0)
    draft = ModelDraft(MarkovChain(table if same else torch.eye(2)), rng)
    target = MarkovChain(table)
    for first in (0, 1):
        run = speculate(target, draft, [first], 40, k, rng)
        assert run.tokens == [(first + i) % 2 for i in range(len(run.tokens))]
        assert run.accepted == (run.tested if same else 0)


def test_greedy_speculation_changes_no_token():
    torch.manual_seed(0)
    main, small = GPT(NOKHODI).eval(), GPT(NOKHODI.with_(layers=1)).eval()
    prompt = torch.randint(0, NOKHODI.vocab, (1, 12))
    plain = main.generate(prompt, 24)[0].tolist()
    for draft_model in (small, main):
        rng = torch.Generator().manual_seed(0)
        draft = ModelDraft(CachedModel(draft_model, 0, 64), rng)
        run = speculate(CachedModel(main, 0, 64), draft, prompt[0].tolist(), 24, 3, rng)
        assert run.tokens[: len(plain)] == plain
    assert run.accepted == run.tested  # the model agrees with itself


def test_ngram_copies_a_text_that_repeats():
    text = [1, 2, 3, 4, 5, 6] * 10
    rng = torch.Generator().manual_seed(0)
    run = speculate(Script(text, 8), NgramDraft(8), text[:18], 24, 4, rng)
    assert run.tokens == text[: len(run.tokens)]
    assert run.passes < 24 / 3


def test_speedup_needs_acceptance_above_cost():
    for accept in (0.1, 0.3, 0.5, 0.7, 0.9):
        for cost in (0.05, 0.2, 0.4, 0.6, 0.8):
            k = best_length(lambda k, a=accept, c=cost: speedup(a, c, k))
            assert (k > 0) == (accept > cost)
    assert tokens_per_round(0.7, 4) == pytest.approx((1 - 0.7**5) / 0.3)


def test_int4_makes_a_guess_twice_as_expensive():
    """The draft is mostly its output table, and an INT4 file keeps it in BF16."""

    def cost(int4: bool) -> float:
        guess, step = (
            weight_traffic(spec, step_bits(spec, int4)) for spec in (DRAFT_8B, REF_8B)
        )
        return guess / step

    assert cost(False) == pytest.approx(0.1, abs=0.01)
    assert cost(True) > 2 * cost(False)


def test_load_uses_up_the_free_checks():
    assert free_tokens(1, 1_100) > 100 > 5 > free_tokens(128, 1_100) > 1
    assert free_tokens(64, 1_100, int4=True) < free_tokens(64, 1_100)
    assert speedup_at(256, 1_100, 0.5, 4) < 1 < speedup_at(1, 1_100, 0.5, 4)
