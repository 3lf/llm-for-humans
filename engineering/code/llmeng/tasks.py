"""Fine-tuning on short examples: chat template, loss mask, and the topic task."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmeng.data import LABELS, Ticket, load_tokenizer
from llmeng.model import GPT

# region chat-template
# These byte values never occur in UTF-8, so the text cannot contain them.
USER, ASSISTANT, END, PAD = 0xF8, 0xF9, 0xFA, 0xFB
IGNORE = -100  # cross_entropy skips a target with this value


def encode_chat(prompt: str, answer: str) -> tuple[list[int], list[int]]:
    """Token ids of one example, and its targets: only the answer has a loss."""
    encode = load_tokenizer().encode
    question = [USER, *encode(prompt), ASSISTANT]
    reply = [*encode(answer), END]
    return question + reply, [IGNORE] * len(question) + reply


# endregion

Example = tuple[list[int], list[int]]


# region collate
def collate(examples: list[Example], device: torch.device) -> tuple[Tensor, Tensor]:
    """Pad on the right. The target of position t is the token at t + 1."""
    longest = max(len(ids) for ids, _ in examples)
    inputs = torch.full((len(examples), longest), PAD)
    targets = torch.full((len(examples), longest), IGNORE)
    for row, (ids, labels) in enumerate(examples):
        inputs[row, : len(ids)] = torch.tensor(ids)
        targets[row, : len(ids)] = torch.tensor(labels)
    return inputs[:, :-1].to(device), targets[:, 1:].to(device)


# endregion


def trainable(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# region sft
def sft(
    model: GPT, data: list[Example], steps: int, lr: float, seed: int, batch: int = 32
) -> list[float]:
    """Train the trainable parameters in place; return the loss of each step."""
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(trainable(model), lr=lr, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1, (step + 1) / 10) * (1 - step / steps)
        chosen = torch.randint(len(data), (batch,), generator=rng).tolist()
        inputs, targets = collate([data[i] for i in chosen], device)
        logits = model(inputs).flatten(0, 1).float()
        loss = F.cross_entropy(logits, targets.flatten(), ignore_index=IGNORE)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable(model), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


# endregion


# region topic-logits
def topic_logits(model: GPT, tickets: list[Ticket]) -> Tensor:
    """[N, 5]: the logit of each topic at the place where the answer begins.

    The first token of each topic is different, so one position is enough.
    """
    device = next(model.parameters()).device
    encode = load_tokenizer().encode
    first = torch.tensor([encode(f" {label}")[0] for label in LABELS], device=device)
    examples = [encode_chat(t.prompt, "") for t in tickets]
    inputs, _ = collate(examples, device)  # without END, ASSISTANT is the last token
    last = torch.tensor([len(ids) - 2 for ids, _ in examples], device=device)
    rows = torch.arange(len(last), device=device)
    return model(inputs)[rows, last][:, first].float()


# endregion


@torch.no_grad()
def all_topic_logits(model: GPT, tickets: list[Ticket], batch: int = 128) -> Tensor:
    starts = range(0, len(tickets), batch)
    return torch.cat([topic_logits(model, tickets[i : i + batch]) for i in starts])


def predict_topics(model: GPT, tickets: list[Ticket]) -> list[str]:
    return [LABELS[i] for i in all_topic_logits(model, tickets).argmax(-1).tolist()]
