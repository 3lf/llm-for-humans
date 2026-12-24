"""Chapter 20: answers inside a grammar. The mask fixes the form, not the content."""

from dataclasses import dataclass, field

import torch

from llmeng.data import LABELS, load_tokenizer, make_tickets
from llmeng.evaluate import WordCounter
from llmeng.model import GPT
from llmeng.tasks import ASSISTANT, END, PAD, USER, encode_chat, sft
from llmeng.train import load_base

PLAIN = {f" {label}\n": label for label in LABELS}
JSON = {f'{{"topic": "{label}"}}': label for label in LABELS}
SPACED = {f'{{"topic": " {label}"}}': label for label in LABELS}
FORMS = {"free": None, "plain": PLAIN, "JSON": JSON, "JSON, space": SPACED}


# region automaton
@dataclass(eq=False)
class State:
    """One position in the grammar: which byte leads to which next state."""

    next: dict[int, "State"] = field(default_factory=dict)
    end: bool = False

    def walk(self, text: bytes) -> "State | None":
        state = self
        for byte in text:
            state = state.next.get(byte)
            if state is None:
                return None
        return state


def build_grammar(sentences: list[str]) -> State:
    """An automaton on bytes that accepts exactly these sentences."""
    start = State()
    for sentence in sentences:
        state = start
        for byte in sentence.encode():
            state = state.next.setdefault(byte, State())
        state.end = True
    return start


# endregion


# region masks
def compile_masks(
    grammar: State, vocab: dict[int, bytes]
) -> dict[State, dict[int, State]]:
    """For each state: the legal tokens, and the state that each one leads to."""
    masks, stack = {}, [grammar]
    while stack:
        state = stack.pop()
        moves = {token: state.walk(text) for token, text in vocab.items()}
        masks[state] = {token: target for token, target in moves.items() if target}
        stack.extend(state.next.values())
    return masks


def pick(logits: torch.Tensor, legal: dict[int, State]) -> int:
    """Greedy choice, but an illegal token gets the logit minus infinity."""
    mask = torch.full_like(logits, float("-inf"))
    mask[list(legal)] = 0
    return int((logits + mask).argmax())


# endregion


@torch.no_grad()
def answers(
    model: GPT, prompts: list[str], grammar: State | None, longest: int = 24
) -> list[str]:
    """Greedy answers for a batch, with or without a grammar."""
    tokenizer, device = load_tokenizer(), next(model.parameters()).device
    masks = compile_masks(grammar, tokenizer.bytes_of) if grammar else {}
    texts = [[USER, *tokenizer.encode(p), ASSISTANT] for p in prompts]
    starts, states = [len(t) for t in texts], [grammar] * len(texts)
    open_rows = set(range(len(texts)))
    for _ in range(longest):
        width = max(map(len, texts))
        batch = torch.tensor([t + [PAD] * (width - len(t)) for t in texts])
        last = torch.tensor([len(t) - 1 for t in texts])
        hidden = model(batch.to(device))
        logits = hidden[torch.arange(len(texts)), last].float().cpu()
        for row in sorted(open_rows):
            if grammar:
                token = pick(logits[row], masks[states[row]])
                states[row] = masks[states[row]][token]
                done = states[row].end
            else:
                token = int(logits[row].argmax())
                done = token == END
            if token != END:
                texts[row].append(token)
            if done:
                open_rows.remove(row)
        if not open_rows:
            break
    return [tokenizer.decode(t[n:]) for t, n in zip(texts, starts, strict=True)]


def tuned(seed: int, form: dict[str, str]) -> GPT:
    """The base model after 200 steps on 1,000 tickets, with answers in this form."""
    write = {label: text for text, label in form.items()}
    tickets = make_tickets(1_000, seed=seed)
    model = load_base(seed=seed)
    data = [encode_chat(t.prompt, write[t.label]) for t in tickets]
    sft(model, data, steps=200, lr=3e-4, seed=seed)
    return model.eval()


def spread(values: list[float]) -> str:
    return f"{min(values):>5.0%} to {max(values):>4.0%}"


def main() -> None:
    vocab = load_tokenizer().bytes_of
    masks = compile_masks(build_grammar(list(JSON)), vocab)
    sizes = [len(moves) for moves in masks.values() if moves]
    forced = sum(len(state.next) == 1 for state in masks)
    print(f"JSON grammar: {len(masks)} states, {forced} with one possible byte")
    print(
        f"legal tokens of {len(vocab):,}: at least {min(sizes)}, at most {max(sizes)}, "
        f"mean {sum(sizes) / len(sizes):.1f}"
    )

    test = make_tickets(300, seed=100)
    prompts = [t.prompt for t in test]
    rows: dict[tuple[str, str], list[tuple[float, float]]] = {}
    baseline = []
    for seed in range(3):
        counter = WordCounter(make_tickets(1_000, seed=seed))
        baseline.append(sum(counter.predict(t) == t.label for t in test) / len(test))
        models = {
            "base, no tuning": load_base(seed=seed),
            "tuned on plain": tuned(seed, PLAIN),
            "tuned on JSON": tuned(seed, JSON),
        }
        for name, model in models.items():
            for rule, form in FORMS.items():
                grammar = build_grammar(list(form)) if form else None
                known = form or PLAIN | JSON | SPACED
                texts = answers(model, prompts, grammar)
                legal = sum(text in known for text in texts) / len(test)
                pairs = zip(texts, test, strict=True)
                right = sum(known.get(text) == t.label for text, t in pairs)
                rows.setdefault((name, rule), []).append((legal, right / len(test)))
    print("\n300 new tickets, lowest and highest of three seeds")
    print(f"{'model':<16} {'grammar':<12} {'legal':>13} {'right topic':>15}")
    for (name, rule), scores in rows.items():
        legal, right = zip(*scores, strict=True)
        print(f"{name:<16} {rule:<12} {spread(legal):>13} {spread(right):>15}")
    print(f"{'word counter':<43} {spread(baseline):>15}")


if __name__ == "__main__":
    main()
