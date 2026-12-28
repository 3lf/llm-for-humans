"""Chapter 2: from one probability to one update of every weight, by hand."""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks
from torch.nn.utils.rnn import pad_sequence
from torch.utils.flop_counter import FlopCounterMode

from llmeng import results
from llmeng.data import load_tokenizer
from llmeng.model import GPT
from llmeng.specs import NOKHODI, REF_8B, ModelSpec
from llmeng.train import load_base, split_corpus, val_loss

SENTENCE = "حافظه پر می‌شه، چون مدل برای هر توکن"

# The small output layer of chapter 1: two tokens, two features, three words.
X = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
W = torch.tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])
TARGETS = torch.tensor([1, 0])


# region windows
def sample_windows(ids: torch.Tensor, batch: int, time: int, rng: torch.Generator):
    if not 0 < time < len(ids):
        raise ValueError("Each window needs input tokens and a next token.")
    starts = torch.randint(0, len(ids) - time, (batch,), generator=rng)
    windows = torch.stack([ids[s : s + time + 1] for s in starts])
    return windows[:, :-1], windows[:, 1:]


# endregion


# region sentence-loss
@torch.no_grad()
def token_losses(model: GPT, ids: list[int]) -> Tensor:
    """-ln(p) of each token after the first one, given the tokens before it."""
    inputs, targets = torch.tensor([ids[:-1]]), torch.tensor(ids[1:])
    log_probs = model(inputs)[0].log_softmax(dim=-1)
    return -log_probs[torch.arange(len(targets)), targets]


# endregion


# region kl
def entropy_and_kl(real: Tensor, model: Tensor) -> tuple[float, float]:
    """Cross-entropy is the sum of these two; training can only remove the second."""
    entropy = -(real * real.log()).sum()
    kl = (real * (real / model).log()).sum()
    return entropy.item(), kl.item()


# endregion


# region backward
def loss_and_gradients(x: Tensor, w: Tensor, targets: Tensor):
    """Forward and backward of `x @ w` with cross-entropy, without autograd."""
    rows = torch.arange(len(x))
    probs = (x @ w).softmax(dim=-1)
    loss = -probs[rows, targets].log().mean()

    error = probs.clone()
    error[rows, targets] -= 1  # p - y
    error /= len(x)  # the loss is a mean over the tokens
    return loss, x.T @ error, error @ w.T


# endregion


# region nudge
def nudge(w: Tensor, row: int, column: int, size: float = 1e-4) -> float:
    """Move one weight and watch the loss: a slope without any calculus."""
    moved = w.double().clone()
    moved[row, column] += size
    before = loss_and_gradients(X.double(), w.double(), TARGETS)[0]
    after = loss_and_gradients(X.double(), moved, TARGETS)[0]
    return ((after - before) / size).item()


# endregion


# region adamw
@dataclass
class AdamW:
    """One tensor. m remembers the direction, v remembers the size."""

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    decay: float = 0.01
    m: Tensor | float = 0.0
    v: Tensor | float = 0.0
    t: int = 0

    def step(self, w: Tensor, g: Tensor) -> Tensor:
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * g**2
        m_hat = self.m / (1 - self.beta1**self.t)  # both start at zero:
        v_hat = self.v / (1 - self.beta2**self.t)  # undo that bias
        w = w - self.lr * self.decay * w  # weight decay does not touch m and v
        return w - self.lr * m_hat / (v_hat**0.5 + self.eps)


# endregion


# region accumulate
def accumulate(model: GPT, parts: list[Tensor], by_token: bool) -> list[Tensor]:
    """Gradients of several microbatches, summed before one optimizer step."""
    all_tokens = sum(len(ids) - 1 for ids in parts)
    model.zero_grad()
    for ids in parts:
        logits = model(ids[None, :-1])[0]
        total = F.cross_entropy(logits, ids[1:], reduction="sum")
        count = all_tokens if by_token else len(parts) * (len(ids) - 1)
        (total / count).backward()  # backward() adds to the gradient
    return [p.grad.clone() for p in model.parameters()]


# endregion


def one_big_batch(model: GPT, parts: list[Tensor]) -> list[Tensor]:
    """The same texts in one padded batch: the reference for accumulation."""
    rows = pad_sequence(parts, batch_first=True, padding_value=-100)
    logits = model(rows[:, :-1].clamp(min=0))
    model.zero_grad()
    F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten()).backward()
    return [p.grad.clone() for p in model.parameters()]


def relative_error(got: list[Tensor], expected: list[Tensor]) -> float:
    a, b = (torch.cat([g.flatten() for g in side]) for side in (got, expected))
    return ((a - b).norm() / b.norm()).item()


# region ledger
@dataclass
class Ledger:
    """Counts the numbers that wait in memory during one training step."""

    skip: set[int]  # storages of the weights: they are counted apart
    users: dict[int, int] = field(default_factory=dict)
    kept: int = 0
    gradients: int = 0
    log: list[tuple[int, int]] = field(default_factory=list)

    def change(self, tensor: Tensor, by: int) -> None:
        """Two saved views of one storage count once."""
        storage = tensor.untyped_storage()
        key, size = storage._cdata, storage.nbytes() // tensor.element_size()
        if key in self.skip:
            return
        self.users[key] = self.users.get(key, 0) + by
        if self.users[key] == (1 if by > 0 else 0):
            self.kept += by * size
        self.log.append((self.kept, self.gradients))


class Saved:
    """A tensor that autograd keeps for the way back."""

    def __init__(self, tensor: Tensor, ledger: Ledger):
        self.tensor, self.ledger = tensor, ledger
        ledger.change(tensor, +1)

    def __del__(self):
        self.ledger.change(self.tensor, -1)


# endregion


def trace_step(
    spec: ModelSpec, batch: int, time: int, frozen: range = range(0)
) -> Ledger:
    """One forward and backward pass on the meta device: shapes without data."""
    with torch.device("meta"):
        model = GPT(spec)
        tokens = torch.zeros((batch, time), dtype=torch.long)
    for layer in frozen:
        model.blocks[layer].requires_grad_(False)
    if 0 in frozen:  # the parts outside the frozen end do not learn either
        model.embed.requires_grad_(False)
    if spec.layers - 1 in frozen:
        model.norm.requires_grad_(False)
        model.head.requires_grad_(False)
    ledger = Ledger({p.untyped_storage()._cdata for p in model.parameters()})

    def add_gradient(parameter: Tensor) -> None:
        ledger.gradients += parameter.numel()
        ledger.log.append((ledger.kept, ledger.gradients))

    for parameter in filter(lambda p: p.requires_grad, model.parameters()):
        parameter.register_post_accumulate_grad_hook(add_gradient)
    with saved_tensors_hooks(lambda t: Saved(t, ledger), lambda s: s.tensor):
        logits = model(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    loss.backward()
    return ledger


def print_loss(model: GPT) -> list[tuple[str, float]]:
    tokenizer = load_tokenizer()
    ids = tokenizer.encode(SENTENCE)
    losses = token_losses(model, ids)
    print("p(token)   loss  token")
    rows = []
    for token, loss in zip(ids[1:], losses.tolist(), strict=True):
        name = tokenizer.decode([token]).strip()
        rows.append((name, loss))
        print(f"{math.exp(-loss):>8.4f} {loss:>6.2f}  {name}")
    mean = losses.mean().item()
    print(f"mean loss {mean:.2f}, perplexity {math.exp(mean):.0f}")
    worst = int(losses.argmax()) + 1  # what did the model expect there?
    with torch.no_grad():
        chance, favorite = model(torch.tensor([ids[:worst]]))[0, -1].softmax(-1).max(-1)
    name = tokenizer.decode([favorite.item()])
    print(f"first choice at the worst place: {chance:.2f}  {name}")

    real, guess = torch.tensor([0.7, 0.2, 0.1]), torch.tensor([0.5, 0.3, 0.2])
    entropy, kl = entropy_and_kl(real, guess)
    cross = -(real * guess.log()).sum().item()
    print(f"\ncross-entropy {cross:.3f} = entropy {entropy:.3f} + KL {kl:.3f}")
    return rows


def print_bits_per_byte(model: GPT) -> None:
    """A unit without the tokenizer: spread the loss over the bytes of the text."""
    ids = split_corpus()[1]
    loss = val_loss(model, ids)
    per_token = len(load_tokenizer().decode(ids.tolist()).encode()) / len(ids)
    bits = loss / math.log(2) / per_token
    print(f"\nnew text: loss {loss:.2f}, perplexity {math.exp(loss):.0f}, ", end="")
    print(f"{per_token:.2f} bytes for each token, {bits:.2f} bits for each byte")


# region three-passes
def pass_flops(model: GPT, tokens: Tensor) -> tuple[int, int]:
    """Count the operations of the way there, and of the way there and back."""
    with FlopCounterMode(display=False) as forward:
        logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    with FlopCounterMode(display=False) as backward:
        loss.backward()
    there, back = forward.get_total_flops(), backward.get_total_flops()
    return there, there + back


# endregion


def print_backward() -> None:
    loss, to_w, to_x = loss_and_gradients(X, W, TARGETS)
    x, w = X.clone().requires_grad_(), W.clone().requires_grad_()
    F.cross_entropy(x @ w, TARGETS).backward()
    print(f"\nloss {loss:.3f}")
    print("gradient of W:", [[round(v, 3) for v in row] for row in to_w.tolist()])
    print("one weight, nudged:", round(nudge(W, 1, 1), 3))
    gap = max((to_w - w.grad).abs().max(), (to_x - x.grad).abs().max()).item()
    print(f"largest difference from PyTorch: {gap:.0e}")
    print("rate   loss after one step")
    for rate in (0.1, 1.0, 3.0, 10.0):
        after = loss_and_gradients(X, W - rate * to_w, TARGETS)[0]
        print(f"{rate:>4} {after:>8.3f}")


def print_optimizers(steps: int = 1_000) -> None:
    streams = {
        "always 1": torch.ones(steps),
        "always 0.001": torch.full((steps,), 0.001),
        "1, -1, 1, -1": torch.tensor([1.0, -1.0]).repeat(steps // 2),
    }
    print(f"\ndistance after {steps:,} steps at rate 0.001")
    print("gradient          SGD      Adam")
    for name, stream in streams.items():
        optimizer, w = AdamW(decay=0.0), torch.zeros(1)
        for g in stream:
            w = optimizer.step(w, g)
        sgd = 0.001 * stream.sum().abs().item()
        print(f"{name:<14} {sgd:>6.3f} {w.abs().item():>9.3f}")

    torch.manual_seed(0)
    mine = torch.randn(64, 64)
    theirs = torch.nn.Parameter(mine.clone())
    ours, reference = AdamW(), torch.optim.AdamW([theirs], lr=1e-3)
    for _ in range(50):
        theirs.grad = torch.randn(64, 64)
        mine = ours.step(mine, theirs.grad)
        reference.step()
    print(f"our AdamW against PyTorch: {(mine - theirs).abs().max().item():.0e}")


def print_gradient_sizes(model: GPT) -> None:
    """One rate must serve tensors whose gradients have very different sizes."""
    ids = split_corpus()[0][:1_025]
    model.zero_grad()
    F.cross_entropy(model(ids[None, :-1])[0], ids[1:]).backward()
    sizes = {n: p.grad.pow(2).mean().sqrt().item() for n, p in model.named_parameters()}
    small, large = min(sizes, key=sizes.get), max(sizes, key=sizes.get)
    print("\ntypical size of one gradient value")
    print(f"smallest: {sizes[small]:.1e} in {small}")
    print(f"largest:  {sizes[large]:.1e} in {large}")


# region one-window
def one_window_test(steps: int = 40) -> list[float]:
    """A healthy training loop can learn one short text by heart."""
    torch.manual_seed(0)
    model, ids = GPT(NOKHODI), split_corpus()[0][:129]
    optimizer, losses = torch.optim.AdamW(model.parameters(), lr=1e-3), []
    for _ in range(steps):
        loss = F.cross_entropy(model(ids[None, :-1])[0], ids[1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


# endregion


def print_accumulation(model: GPT) -> None:
    ids = split_corpus()[0]
    lengths = (20, 300, 310, 40)
    parts = [ids[i * 1_000 : i * 1_000 + n + 1] for i, n in enumerate(lengths)]
    expected = one_big_batch(model, parts)
    print(f"\nfour microbatches with {lengths} targets")
    for name, by_token in (("mean of means", False), ("sum over all tokens", True)):
        error = relative_error(accumulate(model, parts, by_token), expected)
        print(f"{name:<20} gradient error {error:.1e}")


def activations(
    spec: ModelSpec, batch: int, time: int, frozen: range = range(0)
) -> int:
    """The most numbers that the forward pass leaves for the backward pass."""
    return max(kept for kept, _ in trace_step(spec, batch, time, frozen).log)


def print_memory() -> dict:
    print("\nnumbers in memory for one training step (millions)")
    print("model     batch  tokens  4 per weight  activations")
    for spec, batch, time in (
        (NOKHODI, 1, 256),
        (NOKHODI, 32, 256),
        (REF_8B, 1, 2_048),
        (REF_8B, 4, 2_048),
        (REF_8B, 1, 8_192),
    ):
        print(
            f"{spec.name:<8} {batch:>6} {time:>7,} {4 * spec.params / 1e6:>13,.1f} "
            f"{activations(spec, batch, time) / 1e6:>12,.1f}"
        )
    print("activations of one token = a + b x length")
    for spec in (NOKHODI, REF_8B):
        short, long = (activations(spec, 1, t) / t for t in (512, 1_024))
        slope = (long - short) / 512
        print(f"{spec.name:<8} a = {short - 512 * slope:>11,.0f}   b = {slope:,.0f}")
    print("8B, 1 x 2,048 tokens, 24 of 32 blocks frozen: activations")
    for name, frozen in (("first 24", range(24)), ("last 24", range(8, 32))):
        print(f"{name:<9} {activations(REF_8B, 1, 2_048, frozen) / 1e6:>9,.1f}")
    return {"weights": NOKHODI.params, "log": trace_step(NOKHODI, 1, 256).log}


def main() -> None:
    model = load_base().cpu()
    losses = print_loss(model)
    print_bits_per_byte(model)
    print_backward()
    there, both = pass_flops(model, split_corpus()[0][None, :257])
    print(f"\noperations of a training step / one pass: {both / there:.2f}")
    print(f"passes to nudge every weight: {NOKHODI.params + 1:,}")
    print_optimizers()
    print_gradient_sizes(model)
    print_accumulation(model)
    window = one_window_test()
    print(f"\none window of 128 tokens: loss {window[0]:.2f}", end="")
    print(f" -> {window[-1]:.2f} in {len(window)} steps")
    results.save("ch02_how_models_learn", {"losses": losses, "step": print_memory()})


if __name__ == "__main__":
    main()
