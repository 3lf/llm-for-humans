"""Chapter 11, second experiment: can one hidden state guess two tokens ahead?

The base model stays frozen. Two small branches learn to guess the token after the
next one: the first sees only the hidden state, the second also sees the next token.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmeng import results
from llmeng.evaluate import low_high
from llmeng.model import GPT, GatedFFN, RMSNorm
from llmeng.train import load_base, split_corpus

WINDOW = 256


# region branch
class Branch(nn.Module):
    """Guess token t + 2 from the hidden state at t, and maybe from token t + 1."""

    def __init__(self, model: GPT, sees_next: bool):
        super().__init__()
        dim = model.spec.d_model
        self.sees_next = sees_next
        self.norm, self.ffn = RMSNorm(dim), GatedFFN(model.spec)
        self.join = nn.Linear(2 * dim if sees_next else dim, dim, bias=False)
        self.table = model.embed.weight.detach()  # shared with the main model

    def forward(self, hidden: Tensor, next_token: Tensor) -> Tensor:
        parts = [hidden]
        if self.sees_next:
            row = self.table[next_token]
            parts.append(row / row.std(dim=-1, keepdim=True))
        x = self.join(torch.cat(parts, dim=-1))
        return self.norm(x + self.ffn(x)) @ self.table.T


# endregion


@torch.no_grad()
def hidden_states(model: GPT, ids: Tensor) -> tuple[Tensor, Tensor]:
    """(hidden states [N, T, d], tokens [N, T]) of all complete windows."""
    device = model.embed.weight.device
    windows = ids[: len(ids) // WINDOW * WINDOW].view(-1, WINDOW).to(device)
    found = []
    hook = model.norm.register_forward_hook(lambda *call: found.append(call[2]))
    for part in windows.split(32):
        model(part)
    hook.remove()
    return torch.cat(found), windows


def triples(hidden: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Flat rows: hidden state at t, token t + 1, token t + 2."""
    return (
        hidden[:, :-2].flatten(0, 1),
        tokens[:, 1:-1].flatten(),
        tokens[:, 2:].flatten(),
    )


def train_branch(
    branch: Branch, rows, steps: int, seed: int, batch: int = 2_048
) -> None:
    hidden, following, target = rows
    optimizer = torch.optim.AdamW(branch.parameters(), lr=2e-3, weight_decay=0.1)
    rng = torch.Generator().manual_seed(seed)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 2e-3 * (1 - step / steps)
        chosen = torch.randint(len(target), (batch,), generator=rng).to(target.device)
        logits = branch(hidden[chosen], following[chosen])
        loss = F.cross_entropy(logits, target[chosen])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


# region agreement
@torch.no_grad()
def agreement(model: GPT, guess: Tensor, hidden: Tensor) -> tuple[float, float]:
    """How often the main model, one step later, writes the guessed token.

    Greedy: both choose the same token. Sampled: the common area of p and q.
    """
    later = model.head(hidden[:, 1:-1].flatten(0, 1))
    same = (guess.argmax(-1) == later.argmax(-1)).float().mean()
    common = torch.minimum(guess.softmax(-1), later.softmax(-1)).sum(-1).mean()
    return same.item(), common.item()


# endregion


def measure(seed: int, steps: int = 400) -> dict[str, tuple[float, float, float]]:
    """(loss, greedy agreement, common area) of each guesser on held-out text."""
    model = load_base(seed=seed)
    train_ids, val_ids = split_corpus()
    rows = triples(*hidden_states(model, train_ids))
    hidden, tokens = hidden_states(model, val_ids)
    now, following, target = triples(hidden, tokens)
    found = {}
    for name, sees_next in (("state only", False), ("state + next token", True)):
        torch.manual_seed(seed)
        branch = Branch(model, sees_next).to(now.device)
        train_branch(branch, rows, steps, seed)
        with torch.no_grad():
            guess = branch(now, following)
            loss = F.cross_entropy(guess, target).item()
        found[name] = (loss, *agreement(model, guess, hidden))
    with torch.no_grad():
        own = F.cross_entropy(model.head(hidden[:, 1:-1].flatten(0, 1)), target).item()
    found["main model itself"] = (own, 1.0, 1.0)
    return found


def main() -> None:
    runs = [measure(seed) for seed in range(3)]
    print("guess the token after the next one, held-out text, 3 seeds")
    print(f"{'what the branch sees':<22}{'loss':>14}{'same greedy':>16}{'sampled':>16}")
    data = {}
    for name in runs[0]:
        columns = list(zip(*(run[name] for run in runs), strict=True))
        cells = [low_high(c) for c in columns]
        print(f"{name:<22}{cells[0]:>14}{cells[1]:>16}{cells[2]:>16}")
        data[name] = columns
    results.save("ch11_mtp", data)


if __name__ == "__main__":
    main()
