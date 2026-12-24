"""The reply policy of chapters 16 and 17: a small model that copies human agents.

Questions are padded on the left to one length, so every answer starts at the same
column. That keeps sampling with a KV cache and the loss mask down to a slice.
"""

import random
from functools import cache
from statistics import fmean

import torch
from torch import Tensor

from llmeng.cache import load_or_train
from llmeng.data import Preference, load_tokenizer, make_preferences
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.tasks import END, IGNORE, PAD, Example, encode_chat, sft
from llmeng.train import CACHE_DIR, fingerprint, load_base, pick_device

QUESTION_LEN, ANSWER_LEN = 72, 56
SFT_STEPS, SFT_LR = 200, 3e-4


def question_ids(prompt: str) -> list[int]:
    ids, targets = encode_chat(prompt, "")
    return ids[: targets.count(IGNORE)]


def fits(prompt: str) -> bool:
    return len(question_ids(prompt)) <= QUESTION_LEN


def encode_prompts(prompts: list[str]) -> Tensor:
    rows = [question_ids(p) for p in prompts]
    return torch.tensor([[PAD] * (QUESTION_LEN - len(r)) + r for r in rows])


def encode_answers(answers: list[str], length: int = ANSWER_LEN) -> Tensor:
    encode = load_tokenizer().encode
    rows = [[*encode(a), END][:length] for a in answers]
    return torch.tensor([r + [PAD] * (length - len(r)) for r in rows])


def decode_answers(answers: Tensor) -> list[str]:
    decode = load_tokenizer().decode
    rows = answers.tolist()
    return [decode([i for i in row if i not in (END, PAD)]) for row in rows]


# region answer-logp
def token_logp(model: GPT, prompts: Tensor, answers: Tensor) -> Tensor:
    """log pi of each answer token [B, A]. Padding gives zero."""
    tokens = torch.cat((prompts, answers), dim=1)
    logits = model(tokens[:, :-1])[:, prompts.shape[1] - 1 :]
    logp = logits.float().log_softmax(-1).gather(-1, answers[..., None])[..., 0]
    return logp * (answers != PAD)


def answer_logp(model: GPT, prompts: Tensor, answers: Tensor) -> Tensor:
    """log pi(y | x) of a whole answer: the sum over its tokens."""
    return token_logp(model, prompts, answers).sum(-1)


# endregion


@torch.no_grad()
def sample(model: GPT, prompts: Tensor, new_tokens: int = ANSWER_LEN) -> Tensor:
    """One answer for each prompt at temperature 1, with padding after its END."""
    tokens = model.generate(prompts, new_tokens, temperature=1.0)
    answers = tokens[:, prompts.shape[1] :]
    ends = (answers == END).long()
    return answers.masked_fill(ends.cumsum(-1) - ends > 0, PAD)


def human_replies(n: int, seed: int) -> list[Preference]:
    """Pairs that fit in the prompt; `rejected` is what a hurried agent wrote."""
    return [p for p in make_preferences(n, seed) if fits(p.prompt)]


def agent_answers(pairs: list[Preference], seed: int) -> list[str]:
    """What the agents really sent: often right, sometimes with a flaw."""
    rng = random.Random(seed)
    rate = {"number": 0.75, "topic": 0.3, "wordy": 0.12}
    return [p.rejected if rng.random() < rate[p.flaw] else p.chosen for p in pairs]


def padded_example(prompt: str, answer: str) -> Example:
    """The example of chapter 15, moved to the right so that answers line up."""
    ids, targets = encode_chat(prompt, answer)
    space = QUESTION_LEN - targets.count(IGNORE)
    return [PAD] * space + ids, [IGNORE] * space + targets


@cache
def start_weights() -> dict[str, Tensor]:
    """Weights of the SFT model. The first call of all trains it."""
    pairs = human_replies(1_500, seed=1)
    answers = agent_answers(pairs, seed=1)
    data = [padded_example(p.prompt, a) for p, a in zip(pairs, answers, strict=True)]
    name = fingerprint("start-policy", SFT_STEPS, SFT_LR, data)
    path = CACHE_DIR / f"ch16-start-policy-{name}.pt"

    def tuned() -> dict[str, Tensor]:
        model = load_base()
        sft(model, data, SFT_STEPS, SFT_LR, seed=0)
        return model.state_dict()

    return load_or_train(path, tuned)


def start_policy() -> GPT:
    """A fresh copy of the SFT model that both chapters improve."""
    model = GPT(NOKHODI)
    model.load_state_dict(start_weights())
    return model.to(pick_device()).eval()


def right_share(texts: list[str], truth: list[str]) -> float:
    """Share of answers that repeat the topic and the rule of the shop exactly."""
    return sum(a == b for a, b in zip(texts, truth, strict=True)) / len(texts)


def spread(values: list[float]) -> str:
    """Mean, then the lowest and the highest value over the seeds."""
    return f"{fmean(values):.2f} ({min(values):.2f}-{max(values):.2f})"
