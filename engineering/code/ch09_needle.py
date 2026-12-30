"""Chapter 9: how long is the context that a model really uses?

One card with a key and a number hides in noise. The last token asks for the
number of one key. We train on texts of at most 128 tokens and test longer ones,
with the card at different depths.
"""

from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor

from ch09_position_long_context import (
    FlexGPT,
    interpolate,
    ntk,
    wavelengths,
    yarn,
    yarn_sharpness,
)
from llmeng import results
from llmeng.specs import ModelSpec
from llmeng.train import lr_at, pick_device

# NoLiMa, table 10 of arXiv 2502.05167v3: score in percent by context length in
# thousands of tokens. First value: the base score on short texts.
LENGTHS = (1, 2, 4, 8, 16, 32, 64, 128)
NOLIMA = {
    "GPT-4.1": (97.0, (95.6, 95.2, 91.7, 87.5, 84.9, 79.8, 69.7, 64.7)),
    "GPT-4o": (99.3, (98.1, 98.0, 95.7, 89.2, 81.6, 69.7, 62.4, 56.0)),
    "Gemini 2.0 Flash": (89.4, (87.7, 87.5, 77.9, 64.7, 48.2, 41.0, 33.0, 16.4)),
    "Gemma 3 27B": (88.6, (73.3, 65.6, 48.1, 32.7, 20.2, 9.5)),
}

KEYS, NUMBERS, NOISE, TRAINED = 32, 8, 64, 128
FIRST_NOISE = KEYS * NUMBERS
FIRST_QUESTION = FIRST_NOISE + NOISE
SPEC = ModelSpec("needle", FIRST_QUESTION + KEYS, 1, 128, 4, 4, 32, 256, False)
DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
TESTED = (64, 128, 256, 512, 1_024)


# region effective
def effective_length(
    lengths: tuple[int, ...], scores: list[float], base: float, share: float = 0.85
) -> int:
    """The longest tested length before the score first falls below share * base."""
    longest = 0
    for length, score in zip(lengths, scores, strict=False):
        if score < share * base:
            break
        longest = length
    return longest


# endregion


# region haystack
def hide_cards(
    batch: int, time: int, cards: int, rng: torch.Generator, depth: float | None = None
) -> tuple[Tensor, Tensor]:
    """Texts of noise with some cards; the last token asks for the first card."""
    tokens = torch.randint(FIRST_NOISE, FIRST_QUESTION, (batch, time), generator=rng)
    keys = torch.rand(batch, KEYS, generator=rng).argsort(1)[:, :cards]
    numbers = torch.randint(0, NUMBERS, (batch, cards), generator=rng)
    places = torch.rand(batch, time - 1, generator=rng).argsort(1)[:, :cards]
    if depth is not None:  # 0 is the start of the text, 1 is next to the question
        wanted = round(depth * (time - 2))
        places = torch.where(places == wanted, places[:, :1], places)
        places[:, 0] = wanted
    rows = torch.arange(batch)
    for card in reversed(range(cards)):  # the asked card is written last
        tokens[rows, places[:, card]] = keys[:, card] * NUMBERS + numbers[:, card]
    tokens[:, -1] = FIRST_QUESTION + keys[:, 0]
    return tokens, numbers[:, 0]


# endregion


def answers(model: FlexGPT, tokens: Tensor) -> Tensor:
    return model(tokens.to(model.embed.weight.device))[:, -1, :NUMBERS]


def train_on_cards(
    model: FlexGPT, longest: int, steps: int, seed: int, peak: float, batch: int
) -> FlexGPT:
    """Train in place on texts of 32 to `longest` tokens."""
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, peak, warmup=40)
        time = 8 * int(torch.randint(4, longest // 8 + 1, (1,), generator=rng))
        cards = int(torch.randint(1, 17, (1,), generator=rng))
        tokens, numbers = hide_cards(batch, time, cards, rng)
        logits = answers(model, tokens)
        loss = F.cross_entropy(logits, numbers.to(logits.device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def train_needle(seed: int) -> FlexGPT:
    torch.manual_seed(seed)
    model = FlexGPT(SPEC).to(pick_device())
    return train_on_cards(model, TRAINED, steps=400, seed=seed, peak=3e-3, batch=128)


@torch.no_grad()
def accuracy(model: FlexGPT, time: int, depth: float | None = None) -> float:
    rng, correct = torch.Generator().manual_seed(4_321), []
    for _ in range(8):
        tokens, numbers = hide_cards(32, time, 8, rng, depth)
        correct.append(answers(model, tokens).argmax(-1).cpu() == numbers)
    return torch.cat(correct).float().mean().item()


def print_ignored_field(models: list[FlexGPT]) -> dict[str, list[float]]:
    """Extend with YaRN and train briefly; then run as an engine that skips it."""
    longest, factor = TESTED[-1], TESTED[-1] / TRAINED
    settings = {
        "freq": yarn(models[0].freq, factor, TRAINED),
        "sharpness": yarn_sharpness(factor),
    }
    tuned = [
        train_on_cards(m.set(**settings), longest, 60, 50 + i, peak=1e-3, batch=64)
        for i, m in enumerate(models)
    ]
    plain = {"freq": models[0].freq, "sharpness": 1.0}
    rows = {
        "before": models,
        "YaRN x8, 60 steps": tuned,
        "field ignored": [m.set(**plain) for m in tuned],
    }
    print("\nextended with YaRN to 1,024 tokens, card at any depth, mean of 3 seeds")
    print(f"{'text length':<18}" + "".join(f"{t:>7,}" for t in TESTED))
    table = {}
    for name, group in rows.items():
        table[name] = [fmean([accuracy(m, time) for m in group]) for time in TESTED]
        print(f"{name:<18}" + "".join(f"{x:>7.0%}" for x in table[name]), flush=True)
    return table


def print_depths(models: list[FlexGPT]) -> list[list[float]]:
    print("one card between noise, trained on at most 128 tokens, mean of 3 seeds")
    print("depth of the card: 0% is the start, 100% is next to the question")
    print(f"{'tokens':>7}" + "".join(f"{d:>7.0%}" for d in DEPTHS) + "   mean")
    grid = []
    for time in TESTED:
        row = [fmean([accuracy(m, time, d) for m in models]) for d in DEPTHS]
        grid.append(row)
        cells = "".join(f"{x:>7.0%}" for x in row)
        print(f"{time:>7,}{cells}{fmean(row):>7.0%}", flush=True)
    longest = effective_length(TESTED, [fmean(row) for row in grid], base=1.0)
    print(f"effective length at 85%: {longest}")
    return grid


def print_stretched(models: list[FlexGPT]) -> dict[str, list[float]]:
    freq, factor, time = models[0].freq, 4.0, 512
    slow = wavelengths(freq) > TRAINED
    groups = {
        "as trained": {},
        "slow pairs / 4": {"freq": torch.where(slow, freq / factor, freq)},
        "fast pairs / 4": {"freq": torch.where(slow, freq, freq / factor)},
    }
    methods = {
        "interpolation": {"freq": interpolate(freq, factor)},
        "NTK": {"freq": ntk(freq, factor)},
        "YaRN": {
            "freq": yarn(freq, factor, TRAINED),
            "sharpness": yarn_sharpness(factor),
        },
        "no rotation": {"freq": 0 * freq},
    }
    print(f"\n{int(slow.sum())} of {len(freq)} pairs make less than one turn", end=" ")
    print(f"in {TRAINED} tokens")
    stretched = {}
    for title, settings in (("some pairs turn slower", groups), ("methods", methods)):
        print(f"\n{time} tokens, {title}, no new training: mean, lowest, highest")
        for name, changes in settings.items():
            scores = [accuracy(m.set(**changes), time) for m in models]
            stretched[name] = scores
            print(
                f"{name:<15}{fmean(scores):>6.0%}{min(scores):>6.0%}{max(scores):>6.0%}"
            )
    return stretched


def print_nolima() -> None:
    print("\nNoLiMa: advertised window against effective length (thousand tokens)")
    window = {"GPT-4.1": 1_000, "GPT-4o": 128, "Gemini 2.0 Flash": 1_000}
    for name, (base, scores) in NOLIMA.items():
        print(
            f"{name:<17}{window.get(name, 128):>6,}"
            f"{effective_length(LENGTHS, scores, base):>4}"
        )


def main() -> None:
    models = [train_needle(seed) for seed in range(3)]
    data = {"grid": print_depths(models), "stretched": print_stretched(models)}
    data["ignored"] = print_ignored_field(models)
    print_nolima()
    results.save("ch09_needle", data)


if __name__ == "__main__":
    main()
