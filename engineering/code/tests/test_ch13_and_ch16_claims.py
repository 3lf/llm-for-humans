import pytest
import torch

from ch13_muon import Muon
from ch13_qknorm import watched_model
from ch16_policy import encode_answers, encode_prompts
from ch16_preferences import score
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.tasks import PAD


def test_watched_attention_without_qk_norm_equals_the_library():
    model = watched_model(qk_norm=False, seed=0)
    torch.manual_seed(0)
    plain = GPT(NOKHODI)
    tokens = torch.randint(0, NOKHODI.vocab, (2, 16))
    assert torch.allclose(model(tokens), plain(tokens), atol=1e-5)
    assert model.blocks[0].attn.largest > 0


def test_qk_norm_bounds_the_scores():
    model = watched_model(qk_norm=True, seed=0)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.wq.weight *= 1_000
    model(torch.randint(0, NOKHODI.vocab, (2, 16)))
    limit = NOKHODI.head_dim**0.5
    assert all(block.attn.largest <= limit + 1e-3 for block in model.blocks)


@pytest.mark.parametrize("shape", [(64, 64), (64, 192), (192, 64)])
def test_muon_step_equals_the_one_in_pytorch(shape):
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon needs PyTorch 2.9")
    torch.manual_seed(0)
    ours = torch.nn.Parameter(torch.randn(shape))
    theirs = torch.nn.Parameter(ours.detach().clone())
    a = Muon([ours], lr=0.02)
    b = torch.optim.Muon([theirs], lr=0.02, weight_decay=0.0, nesterov=True)
    for _ in range(5):
        ours.grad = torch.randn(shape)
        theirs.grad = ours.grad.clone()
        a.step()
        b.step()
    assert torch.allclose(ours, theirs, atol=1e-3)


@torch.no_grad()
def test_reward_is_read_at_the_end_token_and_not_at_padding():
    torch.manual_seed(0)
    model = GPT(NOKHODI)
    model.head = torch.nn.Linear(NOKHODI.d_model, 1, bias=False)
    prompts, answers = encode_prompts(["تیکت: سلام"]), encode_answers([" مالی\n"])
    tokens = int((answers != PAD).sum())
    short = model(torch.cat((prompts, answers[:, :tokens]), dim=1))[0, -1, 0]
    assert score(model, prompts, answers).item() == pytest.approx(
        short.item(), abs=1e-4
    )
