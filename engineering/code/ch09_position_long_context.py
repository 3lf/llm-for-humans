"""Chapter 9: rotary positions, what breaks them, and how to stretch them."""

import copy
import math
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor

from ch08_attention_variants import window_mask
from llmeng import results
from llmeng.cost import H100, kv_bytes_per_token, max_sequences
from llmeng.model import GPT, Attention, apply_rope
from llmeng.serving import prefill_seconds
from llmeng.specs import GIB, NOKHODI, REF_8B, ModelSpec
from llmeng.train import load_base, lr_at, pick_device, split_corpus, train, val_loss

SEEDS = (0, 1, 2)


# region frequencies
def frequencies(head_dim: int, base: float = 10_000.0) -> Tensor:
    """Angle in radians that each pair of dimensions turns for one token."""
    pairs = torch.arange(0, head_dim, 2)
    return base ** (-pairs / head_dim)


def wavelengths(freq: Tensor) -> Tensor:
    """Tokens that each pair needs for one full turn."""
    return 2 * math.pi / freq


# endregion


# region stretch
def interpolate(freq: Tensor, factor: float) -> Tensor:
    """Position interpolation: every hand turns `factor` times slower."""
    return freq / factor


def ntk(freq: Tensor, factor: float) -> Tensor:
    """NTK-aware: the first pair keeps its speed, the last one gets the full factor."""
    progress = torch.linspace(0, 1, len(freq))
    return freq / factor**progress


def yarn(freq: Tensor, factor: float, trained: int, fast=32.0, slow=1.0) -> Tensor:
    """YaRN: pairs with many turns inside the trained length stay as they are."""
    turns = trained / wavelengths(freq)
    keep = ((turns - slow) / (fast - slow)).clamp(0, 1)
    return keep * freq + (1 - keep) * freq / factor


# endregion


class FlexAttention(Attention):
    """The attention of the library, with a sharpness and an optional window."""

    sharpness: float = 1.0
    window: int | None = None
    halves: bool = False  # pair i with i + d/2, as many public checkpoints do

    def rotate(self, x: Tensor, angles: Tensor) -> Tensor:
        if not self.halves:
            return apply_rope(x, angles)
        first, second = x.chunk(2, dim=-1)
        cos, sin = angles.cos(), angles.sin()
        return torch.cat(
            (first * cos - second * sin, first * sin + second * cos), dim=-1
        )

    def forward(self, x: Tensor, angles: Tensor, cache: None) -> Tensor:
        batch, time, _ = x.shape

        def split(y: Tensor) -> Tensor:
            return y.view(batch, time, -1, self.spec.head_dim).transpose(1, 2)

        q, k = (self.rotate(split(w(x)), angles) for w in (self.wq, self.wk))
        scores = self.sharpness * q @ k.mT / self.spec.head_dim**0.5
        visible = window_mask(time, self.window or time).to(x.device)
        weights = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
        self.first_token = weights[:, :, time // 4 :, 0].detach().mean()
        out = weights @ split(self.wv(x))
        return self.wo(out.transpose(1, 2).reshape(batch, time, -1))


class FlexGPT(GPT):
    """A GPT whose rotation speeds can change after training."""

    def __init__(self, spec: ModelSpec):
        super().__init__(spec)
        self.freq = frequencies(spec.head_dim)
        for block in self.blocks:
            block.attn.__class__ = FlexAttention

    def set(self, **changes) -> "FlexGPT":
        """A copy with other attention settings; `freq` sets the speeds."""
        model = copy.deepcopy(self)
        model.freq = changes.pop("freq", self.freq)
        for block in model.blocks:
            for name, value in changes.items():
                setattr(block.attn, name, value)
        return model

    def forward(self, tokens: Tensor, cache: None = None) -> Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        angles = positions[:, None] * self.freq.to(tokens.device)
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, angles, None)
        return self.head(self.norm(x))


# region echo
VOCAB, BACK, TRAINED = 64, 8, 64


def echo_batch(batch: int, time: int, rng: torch.Generator) -> tuple[Tensor, Tensor]:
    """Random tokens. The answer is always the token 8 places back."""
    tokens = torch.randint(0, VOCAB, (batch, time), generator=rng)
    return tokens, torch.roll(tokens, BACK, dims=1)


def echo_accuracy(model: FlexGPT, time: int) -> float:
    """Share of correct answers in the second half of texts of this length."""
    tokens, targets = echo_batch(
        max(4, 8_192 // time), time, torch.Generator().manual_seed(77)
    )
    with torch.no_grad():
        correct = model(tokens).argmax(-1) == targets
    return correct[:, time // 2 :].float().mean().item()


# endregion


def train_echo(
    model: FlexGPT, time: int, steps: int, seed: int, peak: float = 5e-3
) -> FlexGPT:
    """Train in place on texts of `time` tokens."""
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, peak, warmup=20)
        tokens, targets = echo_batch(4_096 // time, time, rng)
        logits = model(tokens)[:, BACK:]
        loss = F.cross_entropy(logits.flatten(0, 1), targets[:, BACK:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def new_echo_model(seed: int) -> FlexGPT:
    torch.manual_seed(seed)
    return FlexGPT(ModelSpec("echo", VOCAB, 1, 64, 4, 4, 16, 128, False))


def flexible_base(seed: int) -> FlexGPT:
    base = load_base(seed=seed)
    model = FlexGPT(base.spec)
    model.load_state_dict(base.state_dict())
    return model.to(base.embed.weight.device).eval()


def score_at(q: Tensor, k: Tensor, m: int, n: int, freq: Tensor) -> float:
    """Score between a query at position m and a key at position n."""
    q_turned = apply_rope(q[None], torch.tensor([[m]]) * freq)
    k_turned = apply_rope(k[None], torch.tensor([[n]]) * freq)
    return (q_turned @ k_turned.T).item()


def print_rotation() -> None:
    torch.manual_seed(0)
    q, k = torch.randn(2, 64, dtype=torch.float64)
    freq = frequencies(64).double()
    print("score of one query and one key, 64 dimensions")
    for m, n in ((10, 5), (7_010, 7_005), (10, 4)):
        print(f"positions {m:>5,} and {n:>5,}: {score_at(q, k, m, n, freq):.6f}")

    print("\none full turn in tokens, head of 128")
    print(f"{'base':>9}{'fastest':>9}{'slowest':>12}{'slower than 4,096':>19}")
    for base in (10_000, 500_000, 1_000_000):
        turns = wavelengths(frequencies(128, base))
        slow = int((turns > 4_096).sum())
        print(f"{base:>9,}{turns[0]:>9.1f}{turns[-1]:>12,.0f}{slow:>12} of 64")


def never_rotated(seed: int) -> FlexGPT:
    """Nokhodi with no position signal, trained like the base model."""
    torch.manual_seed(seed)
    model = FlexGPT(NOKHODI).to(pick_device())
    model.freq = 0 * model.freq
    train(model, *split_corpus(), steps=300, seed=seed, log_every=300)
    return model.eval()


def print_silent_bugs() -> dict[str, list[float]]:
    _, val_ids = split_corpus()
    models = [flexible_base(seed) for seed in SEEDS]
    freq = models[0].freq
    cases = {
        "correct": {},
        "base 500,000": {"freq": frequencies(64, 500_000)},
        "turns backwards": {"freq": -freq},
        "wrong pairs": {"halves": True},
        "no rotation": {"freq": 0 * freq},
    }
    print("\nsmall model after one change: loss (mean, lowest, highest of 3 models)")
    losses = {}
    for name, changes in cases.items():
        losses[name] = [val_loss(model.set(**changes), val_ids) for model in models]
        low, high = min(losses[name]), max(losses[name])
        print(f"{name:<16}{fmean(losses[name]):>7.2f}{low:>7.2f}{high:>7.2f}")

    losses["never rotated"] = [val_loss(never_rotated(s), val_ids) for s in SEEDS]
    cells = "".join(f"{f(losses['never rotated']):>7.2f}" for f in (fmean, min, max))
    print(f"\ntrained from the start without rotation:{cells}")

    losses.update(compare_contexts(models, val_ids))
    print("attention on the first token, by layer:", end=" ")
    print(" ".join(f"{share:.1%}" for share in first_token_shares(models, val_ids)))
    return losses


def compare_contexts(models: list[FlexGPT], ids: Tensor) -> dict[str, list[float]]:
    """Keep the same targets for all three context lengths."""
    targets = (len(ids) - 1) // 1_024 * 1_024
    shared = ids[: targets + 1]  # the first token is only an input
    print(f"\nmean loss on the same {targets:,} targets, training length 256")
    losses = {}
    for time in (256, 512, 1_024):
        losses[str(time)] = [val_loss(model, shared, time) for model in models]
        print(f"{time:>6,}{fmean(losses[str(time)]):>7.2f}")
    return losses


@torch.no_grad()
def first_token_shares(models: list[FlexGPT], ids: Tensor) -> list[float]:
    """Attention that later tokens pay to the first one, in each layer."""
    windows = ids[: 32 * 256].view(32, 256)
    shares = []
    for model in models:
        model(windows.to(model.embed.weight.device))
        shares.append([block.attn.first_token.item() for block in model.blocks])
    return [fmean(list(layer)) for layer in zip(*shares, strict=True)]


# region dilution
def share_of_best(lead: float, tokens: int, sharpness: float = 1.0) -> float:
    """Weight of one token whose score is `lead` above all the others."""
    best = math.exp(lead * sharpness)
    return best / (best + tokens - 1)


# endregion


def yarn_sharpness(factor: float) -> float:
    """The factor for the scores: Query and Key each get 0.1 ln(factor) + 1."""
    return (0.1 * math.log(factor) + 1) ** 2


def print_dilution() -> None:
    print("\nweight of the right token when its score is 8 above the others")
    print(f"{'tokens':>8}{'plain':>8}{'YaRN x32':>10}")
    for tokens in (128, 4_096, 131_072):
        plain, sharp = (share_of_best(8, tokens, s) for s in (1.0, yarn_sharpness(32)))
        print(f"{tokens:>8,}{plain:>8.0%}{sharp:>10.0%}")


LENGTHS = (64, 128, 256, 512, 1_024)


def print_echo() -> dict:
    models = [train_echo(new_echo_model(seed), TRAINED, 600, seed) for seed in SEEDS]
    freq, factor = models[0].freq, 4.0
    sharp = yarn_sharpness(factor)
    settings = {
        "as trained": {},
        "window of 64": {"window": TRAINED},
        "interpolation": {"freq": interpolate(freq, factor)},
        "NTK": {"freq": ntk(freq, factor)},
        "YaRN 32 turns": {"freq": yarn(freq, factor, TRAINED), "sharpness": sharp},
        "YaRN 4 turns": {
            "freq": yarn(freq, factor, TRAINED, fast=4),
            "sharpness": sharp,
        },
    }
    print("\nthe token 8 places back: trained on 64 tokens, mean of 3 seeds")
    print(f"{'text length':<15}" + "".join(f"{t:>8,}" for t in LENGTHS))
    table = {}
    for name, changes in settings.items():
        table[name] = [
            [echo_accuracy(m.set(**changes), t) for m in models] for t in LENGTHS
        ]
        print(
            f"{name:<15}" + "".join(f"{fmean(row):>8.0%}" for row in table[name]),
            flush=True,
        )

    print("\nafter 20 more steps on texts of 256 tokens: accuracy at 256")
    tuned = {}
    starts = {name: settings[name] for name in ("as trained", "NTK", "interpolation")}
    for name, changes in starts.items():
        again = [
            train_echo(m.set(**changes), 256, 20, 100 + i, 2e-3)
            for i, m in enumerate(models)
        ]
        tuned[name] = [echo_accuracy(m, 256) for m in again]
        print(f"{name:<15}{fmean(tuned[name]):>8.0%}")
    fresh = [train_echo(new_echo_model(seed), 256, 20, seed, 2e-3) for seed in SEEDS]
    print(f"{'new model':<15}{fmean([echo_accuracy(m, 256) for m in fresh]):>8.0%}")
    return {"table": table, "tuned": tuned}


def print_cost() -> None:
    print("\none question to the 8B model on H100, first token and memory")
    print(f"{'prompt':>8}{'prefill s':>11}{'KV GiB':>8}{'fit':>6}")
    for prompt in (4_096, 32_768, 131_072):
        seconds = prefill_seconds(REF_8B, H100, prompt)
        gib = prompt * kv_bytes_per_token(REF_8B) / GIB
        fit = max_sequences(REF_8B, H100, prompt)
        print(f"{prompt:>8,}{seconds:>11.2f}{gib:>8.1f}{fit:>6}")


def main() -> None:
    print_rotation()
    losses = print_silent_bugs()
    print_dilution()
    print_cost()
    results.save("ch09_position_long_context", {"losses": losses, "echo": print_echo()})


if __name__ == "__main__":
    main()
