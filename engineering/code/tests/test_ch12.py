from dataclasses import replace

import numpy as np
import pytest

from ch12_data import (
    all_similarities,
    candidates,
    catch_rate,
    jaccard,
    join_groups,
    mask_personal,
    normalize,
    raw_export,
    shingles,
    signatures,
)
from ch12_splits import (
    SEEDS,
    by_pattern,
    by_pattern_naive,
    compare_labels,
    generations,
    score,
)
from llmeng.data import make_tickets


def test_normalize_joins_two_keyboards():
    assert normalize("كد رهگيري  ٠١۲") == normalize("کد رهگیری 012")
    assert normalize("هدیۀ") == normalize("هديه")


def test_masks_need_normalized_digits():
    text = "شماره من ۰۹۱۲۳۴۵۶۷۸۹ و کارت ۶۰۳۷۱۲۳۴۵۶۷۸۹۰۱۲"
    assert mask_personal(text) == text
    assert mask_personal(normalize(text)) == "شماره من [PHONE] و کارت [CARD]"
    assert mask_personal("کد 123456") == "کد 123456"
    for number in ("۰۹۱۲ ۳۴۵ ۶۷۸۹", "0912-345-6789", "+98 912 345 6789"):
        assert mask_personal(normalize(number)) == "[PHONE]"


def test_equal_minimum_has_the_probability_of_jaccard():
    a, b = shingles("بسته هدفون هنوز نرسیده"), shingles("بسته گوشی هنوز نرسیده")
    first, second = signatures([a, b], 20_000)
    assert (first == second).mean() == pytest.approx(jaccard(a, b), abs=0.015)


def test_catch_rate_against_a_simulation():
    rng, similarity = np.random.default_rng(0), 0.6
    agree = rng.random((20_000, 20, 5)) < similarity
    simulated = agree.all(axis=2).any(axis=1).mean()
    assert catch_rate(similarity, 20, 5) == pytest.approx(simulated, abs=0.01)


def test_identical_texts_are_always_candidates():
    sets = [shingles(row.text or "خالی") for row in raw_export(60)] + [{"a"}, {"a"}]
    assert (len(sets) - 2, len(sets) - 1) in candidates(signatures(sets, 100), 10)


def test_a_chain_joins_two_texts_that_are_not_similar():
    sets = [{1, 2, 3, 4}, {3, 4, 5, 6}, {5, 6, 7, 8}]
    similarity = all_similarities(sets)
    assert similarity[0, 1] == pytest.approx(jaccard(sets[0], sets[1]))
    assert similarity[0, 2] == 0
    near = np.argwhere(np.triu(similarity > 0.3, k=1))
    assert join_groups(3, near) == [[0, 1, 2]]


def test_naive_pattern_split_is_worse_than_a_guess():
    for seed in SEEDS:
        tickets = make_tickets(3_000, seed)
        assert score(*by_pattern_naive(tickets, seed))[0] < 0.05
        assert score(*by_pattern(tickets, seed))[0] > 0.1


def test_accumulated_data_never_loses_a_pattern():
    kept, replaced = generations(20, 400, True, 0), generations(20, 400, False, 0)
    assert kept == sorted(kept)
    assert replaced[-1] < replaced[0]


def test_both_counters_use_only_texts_that_neither_saw():
    first, second, other = make_tickets(3, seed=0)
    second = replace(second, label="لغو")
    first = replace(first, label="مالی")
    other = replace(other, label="مالی")
    test = [replace(first, customer=99), second, second, other]
    trains = {1: [first], 2: [second, second]}
    rows = compare_labels(trains, test)
    assert rows[1] == {"accuracy": 0.5, "seen": 0.25, "common": 1, "correct": 1}
    assert rows[2] == {"accuracy": 0.5, "seen": 0.5, "common": 1, "correct": 0}
    with pytest.raises(ValueError, match="No test text is new to all models"):
        compare_labels(trains, test[:-1])
