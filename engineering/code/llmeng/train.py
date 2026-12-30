"""The training loop of the small model, and a cached base checkpoint."""

import hashlib
import math
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from llmeng.data import (
    BEGINNER_CORPUS,
    CORPUS,
    MERGES,
    ROOT,
    load_beginner_corpus,
    load_corpus,
    load_tokenizer,
)
from llmeng.model import GPT
from llmeng.specs import NOKHODI, ModelSpec

CACHE_DIR, LIBRARY = ROOT / ".cache", ROOT / "llmeng"


def pick_device() -> torch.device:
    """The fastest device here. LLMENG_DEVICE=cpu chooses another one."""
    if name := os.environ.get("LLMENG_DEVICE"):
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# region batch
def sample_batch(ids: Tensor, batch: int, time: int, rng: torch.Generator):
    """Random windows. The target is the input shifted by one position."""
    starts = torch.randint(0, len(ids) - time - 1, (batch,), generator=rng)
    windows = torch.stack([ids[s : s + time + 1] for s in starts])
    return windows[:, :-1], windows[:, 1:]


# endregion


# region lr
def lr_at(step: int, total: int, peak: float, warmup: int, floor: float = 0.1) -> float:
    """Linear warmup, then cosine decay down to floor * peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


# endregion


def make_optimizer(model: GPT, lr: float, weight_decay: float = 0.1):
    """AdamW. Vectors (the norm scales) get no weight decay."""
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": matrices, "weight_decay": weight_decay},
        {"params": vectors, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def loss_on(model: GPT, inputs: Tensor, targets: Tensor) -> Tensor:
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


def split_corpus(both_books: bool = True) -> tuple[Tensor, Tensor]:
    """Token ids for training and validation: the last tenth of the draft is held out.

    Without the beginner book, the training part has about half as much text.
    """
    encode = load_tokenizer().encode
    ids = torch.tensor(encode(load_corpus()))
    cut = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:cut], ids[cut:]
    if both_books:
        beginner = torch.tensor(encode(load_beginner_corpus()))
        train_ids = torch.cat((beginner, train_ids))
    return train_ids, val_ids


def _validation_windows(ids: Tensor, time: int) -> int:
    if time < 1:
        raise ValueError("time must be positive")
    if len(ids) < time + 1:
        raise ValueError(f"val_ids needs at least {time + 1} tokens")
    return (len(ids) - 1) // time


@torch.no_grad()
def val_loss(model: GPT, ids: Tensor, time: int = 256) -> float:
    """Mean loss of all complete windows: each token is a target once."""
    count = _validation_windows(ids, time)
    device = next(model.parameters()).device
    inputs = ids[: count * time].view(count, time).to(device)
    targets = ids[1 : count * time + 1].view(count, time).to(device)
    parts = zip(inputs.split(32), targets.split(32), strict=True)
    return sum(loss_on(model, x, y).item() * len(x) for x, y in parts) / count


def train(
    model: GPT,
    train_ids: Tensor,
    val_ids: Tensor,
    steps: int,
    batch: int = 32,
    time: int = 256,
    peak_lr: float = 1e-3,
    clip: float = 1.0,
    seed: int = 0,
    log_every: int = 50,
    on_log: Callable[[dict], None] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> list[dict]:
    """Train in place and return the log: step, lr, train loss, val loss, grad norm."""
    _validation_windows(val_ids, time)
    # The original sample_batch excludes the last possible start.
    if len(train_ids) < time + 2:
        raise ValueError(f"train_ids needs at least {time + 2} tokens")
    device = next(model.parameters()).device
    optimizer = optimizer or make_optimizer(model, peak_lr)
    rng = torch.Generator().manual_seed(seed)
    history = []
    # region loop
    for step in range(steps):
        lr = lr_at(step, steps, peak_lr, warmup=max(1, steps // 20))
        for group in optimizer.param_groups:
            group["lr"] = lr
        inputs, targets = sample_batch(train_ids, batch, time, rng)
        loss = loss_on(model, inputs.to(device), targets.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        # endregion
        if step % log_every == 0 or step == steps - 1:
            row = {
                "step": step,
                "lr": lr,
                "train": loss.item(),
                "val": val_loss(model, val_ids, time),
                "grad_norm": grad_norm.item(),
            }
            history.append(row)
            if on_log:
                on_log(row)
    return history


def fingerprint(*settings) -> str:
    """Changes with the settings, the text, and the code that trains the model."""
    digest = hashlib.sha256(repr(settings).encode())
    names = ("bpe.py", "data.py", "model.py", "tasks.py", "train.py")
    for path in (CORPUS, BEGINNER_CORPUS, MERGES, *(LIBRARY / n for n in names)):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:8]


def load_base(spec: ModelSpec = NOKHODI, steps: int = 300, seed: int = 0) -> GPT:
    """The trained base model. The first call trains it; later calls read a cache."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{spec.name}-{fingerprint(spec, steps, seed)}.pt"
    torch.manual_seed(seed)
    model = GPT(spec)
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        model.to(pick_device())
        train(model, *split_corpus(), steps=steps, seed=seed, log_every=steps)
        partial = path.with_suffix(f".{os.getpid()}.tmp")  # another job may read
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, partial)
        partial.replace(path)
    return model.to(pick_device()).eval()
