"""Chapter 21, third experiment: the same two models after fine-tuning on tickets."""

import torch
from torch import Tensor

from ch21_speculative_decoding import (
    DRAFT,
    LENGTHS,
    CachedModel,
    ModelDraft,
    NgramDraft,
    load_draft,
    speculate,
)
from llmeng import results
from llmeng.cache import load_or_train
from llmeng.data import TOPICS, Ticket, load_tokenizer, make_tickets
from llmeng.evaluate import low_high
from llmeng.model import GPT
from llmeng.specs import NOKHODI
from llmeng.tasks import encode_chat, sft
from llmeng.train import CACHE_DIR, fingerprint, load_base, pick_device

RULES = "".join(f"{name}: {topic.rule}\n" for name, topic in TOPICS.items())
STEPS, LR, SEEDS = 200, 3e-4, range(3)


def chat(ticket: Ticket) -> tuple[list[int], list[int]]:
    """The shop rules stand in the prompt; the reply copies one of them."""
    return encode_chat(RULES + ticket.prompt, ticket.reply)


def tuned(model: GPT, name: str, seed: int) -> GPT:
    """Fine-tune on 1,000 replies. The result stays in the cache folder."""
    settings = fingerprint(model.spec, seed, STEPS, LR, RULES)
    path = CACHE_DIR / f"ch21-{name}-{settings}.pt"

    def weights() -> dict[str, Tensor]:
        data = [chat(t) for t in make_tickets(1_000)]
        sft(model.to(pick_device()), data, STEPS, LR, seed)
        return model.state_dict()

    model.load_state_dict(load_or_train(path, weights))
    return model.cpu().eval()


def questions(count: int) -> list[tuple[list[int], list[int]]]:
    """(prompt, right reply) of new tickets."""
    pairs = []
    for ticket in make_tickets(count, seed=1):
        ids, _ = chat(ticket)
        reply = len(encode_chat("", ticket.reply)[0]) - 2  # without the two markers
        pairs.append((ids[:-reply], ids[-reply:]))
    return pairs


def greedy_replies(
    model: GPT, asked: list[tuple[list[int], list[int]]]
) -> tuple[list[list[int]], list[list[int]]]:
    """The prompts, and what the main model writes alone, one token at a time."""
    prompts = [prompt for prompt, _ in asked]
    replies = [
        model.generate(torch.tensor([prompt]), len(reply))[0, len(prompt) :].tolist()
        for prompt, reply in asked
    ]
    return prompts, replies


def measure(main_model: GPT, make_draft, prompts, plain, k: int) -> tuple[float, float]:
    """(share of accepted guesses, useful tokens for each pass of the main model)."""
    tested = accepted = passes = made = 0
    for prompt, reply in zip(prompts, plain, strict=True):
        rng = torch.Generator().manual_seed(0)
        reader = CachedModel(main_model, 0, len(prompt) + len(reply) + 20)
        run = speculate(reader, make_draft(rng), prompt, len(reply), k, rng)
        assert run.tokens[len(prompt) :][: len(reply)] == reply  # nothing changed
        tested, accepted = tested + run.tested, accepted + run.accepted
        passes, made = passes + run.passes, made + len(reply)
    return accepted / max(1, tested), made / passes


def main() -> None:
    main_model = tuned(load_base(), "main", 0)
    raw = [load_draft(seed) for seed in SEEDS]
    small = [tuned(load_draft(seed), "small", seed) for seed in SEEDS]
    asked = questions(40)
    prompts, plain = greedy_replies(main_model, asked)
    right = sum(a == b for a, (_, b) in zip(plain, asked, strict=True)) / len(asked)
    length = sum(map(len, plain)) / len(plain)
    print(f"{len(asked)} new tickets, greedy, {length:.0f} tokens for each reply")
    print(f"the main model writes the right reply for {right:.0%}")
    room = max(map(len, prompts)) + 60

    def model_draft(model: GPT):
        return lambda rng: ModelDraft(CachedModel(model, 0, room), rng)

    drafts = {
        "small, same tuning": [model_draft(model) for model in small],
        "small, not tuned": [model_draft(model) for model in raw],
        "n-gram, no model": [lambda rng: NgramDraft(NOKHODI.vocab)],
    }
    print(f"\n{'draft':<20}  k        accepted     tokens/pass")
    data = {}
    for name, makers in drafts.items():
        for k in LENGTHS:
            runs = [measure(main_model, make, prompts, plain, k) for make in makers]
            accepts, passes = zip(*runs, strict=True)
            data[f"{name}-{k}"] = (accepts, passes)
            print(f"{name:<20}{k:>3}{low_high(accepts):>16}{low_high(passes):>16}")
    print(f"\n{load_tokenizer().decode(plain[0][:-1])}")
    results.save("ch21_tickets", {"right": right, "rows": data, "draft": DRAFT.params})


if __name__ == "__main__":
    main()
