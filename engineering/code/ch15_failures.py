"""Chapter 15: four silent mistakes of fine-tuning, each with its measured price."""

from collections import Counter, defaultdict
from dataclasses import replace

import torch
import torch.nn.functional as F

from ch15_lora import FULL, LORA, SEEDS, topic_examples, topic_task, tuned
from llmeng import results
from llmeng.data import Ticket, load_tokenizer, make_tickets, split_unseen
from llmeng.evaluate import WordCounter, spread, topic_f1
from llmeng.model import GPT
from llmeng.tasks import (
    ASSISTANT,
    END,
    IGNORE,
    USER,
    Example,
    collate,
    encode_chat,
    predict_topics,
)
from llmeng.train import load_base


# region broken-masks
def end_is_padding(example: Example) -> Example:
    """The bug: padding and end share one id, so the mask removes both."""
    ids, labels = example
    return ids, [IGNORE if label == END else label for label in labels]


def no_mask(example: Example) -> Example:
    """The bug: the customer's words count in the loss too."""
    ids, _ = example
    return ids, ids


# endregion


@torch.no_grad()
def write(model: GPT, prompts: list[list[int]], new_tokens: int = 12) -> list[list]:
    """Greedy answers. Prompts of equal length run together, without padding."""
    groups, answers = defaultdict(list), [[] for _ in prompts]
    for index, prompt in enumerate(prompts):
        groups[len(prompt)].append(index)
    device = next(model.parameters()).device
    for length, members in groups.items():
        batch = torch.tensor([prompts[i] for i in members], device=device)
        written = model.generate(batch, new_tokens)[:, length:].tolist()
        for index, answer in zip(members, written, strict=True):
            answers[index] = answer
    return answers


def stop_rate(model: GPT, tickets: list[Ticket]) -> float:
    """Share of answers that end before the limit of 12 tokens."""
    prompts = [encode_chat(t.prompt, "")[0][:-1] for t in tickets]
    return sum(END in answer for answer in write(model, prompts)) / len(tickets)


@torch.no_grad()
def end_of_answer(model: GPT, tickets: list[Ticket]) -> tuple[float, float]:
    """Loss of the correct answers, and the probability of their end token."""
    device = next(model.parameters()).device
    inputs, targets = collate(topic_examples(tickets), device)
    log_probs = F.log_softmax(model(inputs).float(), dim=-1)
    loss = F.nll_loss(log_probs.flatten(0, 1), targets.flatten(), ignore_index=IGNORE)
    return loss.item(), log_probs[..., END][targets == END].exp().mean().item()


def topics_from(model: GPT, prompts: list[list[int]]) -> list[str]:
    """The topic that the model writes, or the empty string."""
    decode, answers = load_tokenizer().decode, write(model, prompts, 4)
    return [decode(a).split("\n")[0].strip() for a in answers]


def print_masks(base: GPT, data: list[Example], test: list[Ticket]) -> None:
    print("full tuning, three masks, seeds 0 to 2")
    print(f"{'':<24}{'macro F1':<22} answers that stop")
    cases = {
        "correct mask": lambda example: example,
        "end token masked": end_is_padding,
        "no mask": no_mask,
    }
    for name, change in cases.items():
        broken = [change(example) for example in data]
        models = [tuned(base, FULL, broken, seed) for seed in SEEDS]
        scores = [topic_f1(test, predict_topics(model, test)) for model in models]
        stops = [stop_rate(model, test[:200]) for model in models]
        print(f"{name:<24}{spread(scores):<22} {spread(stops)}", flush=True)


def print_server(base: GPT, data: list[Example], test: list[Ticket]) -> None:
    print("\none tuned model behind four servers: macro F1 of the written topic")
    encode = load_tokenizer().encode
    servers = {
        "same ids as in training": lambda p: [USER, *encode(p), ASSISTANT],
        "one space at the end": lambda p: [USER, *encode(p + " "), ASSISTANT],
        "two user tokens": lambda p: [USER, USER, *encode(p), ASSISTANT],
        "no assistant token": lambda p: [USER, *encode(p)],
    }
    for name, ids in servers.items():
        scores = []
        for seed in SEEDS:
            model = tuned(base, FULL, data, seed)
            prompts = [ids(t.prompt) for t in test]
            scores.append(topic_f1(test, topics_from(model, prompts)))
        print(f"{name:<24}{spread(scores)}", flush=True)


def print_new_tokens(base: GPT, data: list[Example], test: list[Ticket]) -> None:
    print("\nthe end token after a complete, correct answer")
    print(f"{'':<24}{'loss of the answer':<22} probability of the end")
    recipes = {
        "full tuning": FULL,
        "LoRA, frozen table": LORA,
        "LoRA and 3 new rows": replace(LORA, new_tokens=True),
    }
    for name, recipe in recipes.items():
        models = [tuned(base, recipe, data, seed) for seed in SEEDS]
        losses, ends = zip(*[end_of_answer(m, test[:200]) for m in models], strict=True)
        print(f"{name:<24}{spread(losses):<22} {spread(ends)}")


def print_unseen(base: GPT) -> dict:
    print("\nsentence patterns that never occur in training: accuracy")
    scores = defaultdict(list)
    for seed in SEEDS:
        train, test = split_unseen(make_tickets(1_500, seed=10 + seed), seed=seed)
        counter = WordCounter(train)
        model = tuned(base, FULL, topic_examples(train), seed)
        common = Counter(t.label for t in train).most_common(1)[0][0]
        answers = {
            "always one topic": [common] * len(test),
            "word counter": [counter.predict(t) for t in test],
            "full tuning": predict_topics(model, test),
        }
        for name, predicted in answers.items():
            right = sum(t.label == p for t, p in zip(test, predicted, strict=True))
            scores[name].append(right / len(test))
    for name, values in scores.items():
        print(f"{name:<24}{spread(values)}")
    return scores


def main() -> None:
    base = load_base()
    data, test = topic_task()
    print_masks(base, data, test)
    print_server(base, data, test)
    print_new_tokens(base, data, test)
    results.save("ch15_failures", {"unseen": print_unseen(base)})


if __name__ == "__main__":
    main()
