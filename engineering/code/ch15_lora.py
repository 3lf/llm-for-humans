"""Chapter 15: LoRA from zero, compared with full tuning and a word counter."""

import copy
import inspect
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

import llmeng.data
from llmeng import results, tasks
from llmeng.cache import load_or_train
from llmeng.data import Ticket, load_tokenizer, make_tickets
from llmeng.evaluate import WordCounter, paired_interval, spread, topic_f1
from llmeng.model import GPT, count_params
from llmeng.tasks import (
    ASSISTANT,
    END,
    IGNORE,
    USER,
    Example,
    encode_chat,
    predict_topics,
    sft,
    trainable,
)
from llmeng.train import CACHE_DIR, fingerprint, load_base, split_corpus, val_loss

SEEDS = (0, 1, 2)
ATTENTION = ("wq", "wk", "wv", "wo")
FFN = ("up", "gate", "down")
ALL_LINEAR = ATTENTION + FFN


# region lora
class LoRA(nn.Module):
    """A frozen linear layer plus a trainable update of low rank."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        a = torch.randn(rank, base.in_features) / math.sqrt(base.in_features)
        self.a = nn.Parameter(a.to(base.weight))
        self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + x @ self.a.T @ self.b.T * self.scale

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Add the update to the weight: the extra multiplications disappear."""
        self.base.weight += self.b @ self.a * self.scale
        return self.base


# endregion


# region add-lora
def add_lora(model: GPT, rank: int, names: Iterable[str], alpha: float = 16) -> GPT:
    """A copy of the model where only the new A and B matrices are trainable."""
    model = copy.deepcopy(model).requires_grad_(False)
    for block in model.blocks:
        for part in (block.attn, block.ffn):
            for name, layer in list(part.named_children()):
                if name in names:
                    setattr(part, name, LoRA(layer, rank, alpha))
    return model


# endregion


# region new-tokens
def train_new_tokens(model: GPT, ids: list[int]) -> None:
    """Let a few rows of the frozen embedding table learn, and no other row."""
    table = model.embed.weight.requires_grad_(True)
    keep = torch.zeros(len(table), 1, device=table.device)
    keep[ids] = 1
    table.register_hook(lambda gradient: gradient * keep)


# endregion


def merge_lora(model: GPT) -> GPT:
    """A copy with plain linear layers again."""
    model = copy.deepcopy(model)
    for block in model.blocks:
        for part in (block.attn, block.ffn):
            for name, layer in list(part.named_children()):
                if isinstance(layer, LoRA):
                    setattr(part, name, layer.merge())
    return model


@dataclass(frozen=True)
class Recipe:
    """One way to tune the base model. Rank 0 trains every weight."""

    rank: int
    lr: float
    names: tuple[str, ...] = ALL_LINEAR
    steps: int = 200
    new_tokens: bool = False

    def start(self, base: GPT, seed: int) -> GPT:
        torch.manual_seed(seed)
        if self.rank == 0:
            return copy.deepcopy(base)
        model = add_lora(base, self.rank, self.names)
        if self.new_tokens:
            train_new_tokens(model, [USER, ASSISTANT, END])
        return model


FULL, LORA = Recipe(0, 3e-4), Recipe(16, 3e-3)
LORA_ATTENTION = Recipe(16, 3e-3, ATTENTION)


def topic_examples(tickets: list[Ticket]) -> list[Example]:
    return [encode_chat(t.prompt, t.answer) for t in tickets]


def topic_task() -> tuple[list[Example], list[Ticket]]:
    """1,000 training examples and 500 new tickets, the same for the whole chapter."""
    return topic_examples(make_tickets(1_000, seed=1)), make_tickets(500, seed=2)


def tuned(base: GPT, recipe: Recipe, data: list[Example], seed: int) -> GPT:
    """Tune a copy of the base. The cache keeps only the trained parameters."""
    files = [Path(module.__file__) for module in (tasks, llmeng.data)]
    source = [file.read_text(encoding="utf-8") for file in files]
    key = fingerprint(recipe, data, seed, source, inspect.getsource(LoRA))
    path, model = CACHE_DIR / f"ch15-{key}.pt", recipe.start(base, seed)

    def trained() -> dict[str, Tensor]:
        sft(model, data, recipe.steps, recipe.lr, seed)
        return {k: v for k, v in model.named_parameters() if v.requires_grad}

    model.load_state_dict(load_or_train(path, trained), strict=False)
    return model


def hits(tickets: list[Ticket], predicted: Sequence[str]) -> list[float]:
    return [float(t.label == p) for t, p in zip(tickets, predicted, strict=True)]


def print_template(ticket: Ticket) -> None:
    """One line for each token: what goes in, and what the loss asks for."""
    names = {USER: "<user>", ASSISTANT: "<assistant>", END: "<end>"}
    decode = load_tokenizer().decode

    def show(token: int) -> str:
        if token == IGNORE:
            return "-"
        return names.get(token) or repr(decode([token]))

    ids, labels = encode_chat(ticket.prompt, ticket.answer)
    print(f"one example: {len(ids)} tokens, {sum(x != IGNORE for x in labels)} targets")
    print(f"{'position':>8}  {'target':<12} input")
    rows = list(zip(ids[:-1], labels[1:], strict=True))
    for position, (token, target) in enumerate(rows):
        if position < 3 or position >= len(rows) - 5:
            print(f"{position:>8}  {show(target):<12} {show(token)}")
        elif position == 3:
            print("     ...")


def main() -> None:
    base, (_, book) = load_base(), split_corpus()
    training, test = make_tickets(1_000, seed=1), make_tickets(500, seed=2)
    print_template(training[5])

    print("\n1,000 training tickets, 500 new test tickets, 200 steps, seeds 0 to 2")
    print(f"{'':<26}{'trained':>10}   {'macro F1':<20} book loss")
    counter = WordCounter(training)
    counted = [counter.predict(t) for t in test]
    most_common = Counter(t.label for t in training).most_common(1)[0][0]
    fixed = topic_f1(test, [most_common] * len(test))
    print(f"{'always one topic':<26}{'':>10}   {fixed:.2f}")
    print(f"{'word counter':<26}{'':>10}   {topic_f1(test, counted):.2f}")
    start, untouched = val_loss(base, book), topic_f1(test, predict_topics(base, test))
    print(f"{'base, not tuned':<26}{0:>10}   {untouched:<20.2f} {start:.2f}")

    data, saved = topic_examples(training), {"base": [untouched, start]}
    recipes = {"full tuning": FULL, "LoRA r=16, all layers": LORA}
    recipes["LoRA r=16, attention"] = LORA_ATTENTION
    for name, recipe in recipes.items():
        scores, books = [], []
        for seed in SEEDS:
            model = tuned(base, recipe, data, seed)
            predicted = predict_topics(model, test)
            scores.append(topic_f1(test, predicted))
            books.append(val_loss(model, book))
        size = sum(p.numel() for p in trainable(model))
        saved[name] = [scores, books]
        print(f"{name:<26}{size:>10,}   {spread(scores):<20} {spread(books)}")
        if recipe == LORA:
            gain = paired_interval(hits(test, counted), hits(test, predicted))
            merged = merge_lora(model)
            same = predict_topics(merged, test) == predicted
    print("\nLoRA minus word counter, accuracy on the same 500 tickets: ", end="")
    print(f"{gain[0]:+.2f}, 95% interval {gain[1]:+.2f} to {gain[2]:+.2f}")
    print(f"merged model: {count_params(merged):,} parameters, same answers: {same}")
    saved["counter"] = topic_f1(test, counted)
    results.save("ch15_lora", saved)


if __name__ == "__main__":
    main()
