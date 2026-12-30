import torch

from llmeng.data import LABELS, load_tokenizer, make_tickets
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.tasks import (
    ASSISTANT,
    END,
    IGNORE,
    PAD,
    collate,
    encode_chat,
    sft,
    topic_logits,
)

SMALL = NOKHODI.with_(layers=1, d_model=64, heads=2, kv_heads=2, head_dim=32, d_ff=128)
CPU = torch.device("cpu")


def test_only_the_answer_has_a_loss():
    ids, labels = encode_chat("سلام", " مالی")
    start = ids.index(ASSISTANT) + 1
    assert labels[:start] == [IGNORE] * start
    assert labels[start:] == ids[start:]
    assert ids[-1] == END


def test_topics_start_with_different_tokens():
    encode = load_tokenizer().encode
    assert len({encode(f" {label}")[0] for label in LABELS}) == len(LABELS)


@torch.no_grad()
def test_padding_changes_nothing():
    torch.manual_seed(0)
    model, short = GPT(SMALL).eval(), encode_chat("سلام", " مالی")
    alone, targets = collate([short], CPU)
    padded, _ = collate([short, encode_chat("یه تیکت خیلی بلندتر", " ارسال")], CPU)
    assert (padded[0] == PAD).any()
    length = alone.shape[1]
    assert torch.allclose(model(alone)[0], model(padded)[0, :length], atol=1e-5)
    assert (targets != IGNORE).sum() == len(load_tokenizer().encode(" مالی")) + 1


@torch.no_grad()
def test_topic_logits_are_read_after_the_prompt():
    torch.manual_seed(0)
    model, tickets = GPT(SMALL).eval(), make_tickets(4)
    ids, _ = encode_chat(tickets[1].prompt, "")
    first = [load_tokenizer().encode(f" {label}")[0] for label in LABELS]
    expected = model(torch.tensor([ids[:-1]]))[0, -1, first]
    assert torch.allclose(topic_logits(model, tickets)[1], expected, atol=1e-5)


def test_sft_learns_and_keeps_frozen_weights():
    torch.manual_seed(0)
    model = GPT(SMALL)
    frozen = model.blocks[0].ffn.up.weight.requires_grad_(False)
    before = frozen.clone()
    data = [encode_chat(t.prompt, t.answer) for t in make_tickets(16)]
    losses = sft(model, data, steps=30, lr=3e-3, seed=0, batch=8)
    assert losses[-1] < losses[0] / 2
    assert torch.equal(before, frozen)
