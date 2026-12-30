import pytest
import torch

from ch08_attention_variants import (
    CONFIGS,
    DESIGNS,
    RingCache,
    fits,
    read_layout,
    share,
    share_wrong,
    top_k_mask,
    window_mask,
)
from ch08_recall import build, make_cards, score_by_folding, score_by_unpacking
from llmeng.cost import H100, kv_bytes_per_token, max_sequences
from llmeng.specs import MIB, REF_8B


def test_layout_agrees_with_the_cost_model_and_with_published_sizes():
    gqa = DESIGNS["GQA, 8 KV heads"]
    assert gqa.bytes_at(1) == kv_bytes_per_token(REF_8B)
    assert fits(gqa, H100, 8_192) == max_sequences(REF_8B, H100, 8_192)
    # Table 1 of arXiv 2505.09343, in units of 1,000 bytes.
    assert read_layout(CONFIGS["DeepSeek-V3"]).bytes_at(1) == 70_272
    assert read_layout(CONFIGS["Qwen2.5-72B"]).bytes_at(1) == 327_680


def test_an_unknown_cache_stops_with_an_error():
    config = CONFIGS["gpt-oss-20b"] | {"num_global_key_value_heads": 4}
    with pytest.raises(ValueError, match="own formula"):
        read_layout(config)


def test_linear_layers_keep_no_tokens():
    config = {"num_hidden_layers": 48, "num_attention_heads": 16, "head_dim": 256}
    config |= {"num_key_value_heads": 2, "full_attention_interval": 4}
    layout = read_layout(config)
    assert (layout.full_layers, layout.window_layers, layout.window) == (12, 36, 0)


def test_a_window_in_the_file_counts_only_when_layers_use_it():
    layers = {name: read_layout(c).full_layers for name, c in CONFIGS.items()}
    assert layers == {
        "Qwen2.5-72B": 80,  # the file has a window, and use_sliding_window is false
        "DeepSeek-V3": 61,
        "Gemma 3 27B": 10,
        "gpt-oss-20b": 12,
    }
    always = CONFIGS["Qwen2.5-72B"] | {"use_sliding_window": True}
    assert read_layout(always).full_layers == 0


def test_window_layers_stop_growing():
    mix = DESIGNS["GQA, 5:1 window"]
    per_token = 5 * 2 * 8 * 128 * 2
    assert mix.bytes_at(9_000) - mix.bytes_at(8_000) == 1_000 * per_token
    assert (
        mix.bytes_at(1_024) == DESIGNS["GQA, 8 KV heads"].bytes_at(1_024) == 128 * MIB
    )


def test_neighbour_heads_share_and_the_wrong_order_has_the_same_shape():
    heads = torch.arange(2.0).view(1, 2, 1, 1)
    assert share(heads, 2).flatten().tolist() == [0, 0, 1, 1]
    assert share_wrong(heads, 2).flatten().tolist() == [0, 1, 0, 1]


def test_ring_cache_equals_a_masked_full_pass():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 40, 8)
    scores = (q @ k.T / 8**0.5).masked_fill(~window_mask(40, 5), float("-inf"))
    expected = scores.softmax(-1) @ v
    cache = RingCache(window=5, head_dim=8)
    for t in range(40):
        cache.add(k[t], v[t])
        torch.testing.assert_close(cache.read(q[t]), expected[t])


def test_folding_the_query_gives_the_same_scores():
    torch.manual_seed(0)
    q, up_k, latents = torch.randn(32), torch.randn(32, 6), torch.randn(50, 6)
    torch.testing.assert_close(
        score_by_unpacking(q, up_k, latents), score_by_folding(q, up_k, latents)
    )


def test_top_k_never_reads_the_future():
    mask = top_k_mask(torch.randn(12, 12), 3)
    assert not mask.triu(1).any()
    assert mask.sum(-1).tolist() == [1, 2, *[3] * 10]


@pytest.mark.parametrize("latent", [None, (6, 2)])
def test_cards_have_one_answer_and_both_designs_run(latent):
    tokens, numbers = make_cards(4, torch.Generator().manual_seed(0))
    assert tokens.shape == (4, 16)
    assert int(numbers.max()) < 8
    assert build(8, latent, seed=0)(tokens).shape == (4, 16, 528)


def test_equal_scores_do_not_exceed_the_budget():
    mask = top_k_mask(torch.zeros(2, 4, 4), 2)
    assert not mask.triu(1).any()
    assert mask.sum(-1).tolist() == [[1, 2, 2, 2]] * 2
