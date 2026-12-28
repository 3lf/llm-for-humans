"""Chapter 18: soft targets, temperature, and the two directions of KL."""

import torch
import torch.nn.functional as F
from torch import Tensor

from llmeng import results


# region kd-loss
def kd_loss(student: Tensor, teacher: Tensor, temperature: float = 1.0) -> Tensor:
    """T^2 * KL(teacher || student) for each position, both softened by T."""
    log_p = (teacher / temperature).log_softmax(-1)
    log_q = (student / temperature).log_softmax(-1)
    return temperature**2 * (log_p.exp() * (log_p - log_q)).sum(-1)


# endregion


def entropy(logits: Tensor) -> float:
    log_p = logits.log_softmax(-1)
    return -(log_p.exp() * log_p).sum().item()


def gradient_norm(student: Tensor, teacher: Tensor, temperature: float) -> float:
    """Size of the gradient of the KL with respect to the student logits, no T^2."""
    student = student.clone().requires_grad_()
    (kd_loss(student, teacher, temperature) / temperature**2).backward()
    return student.grad.norm().item()


# region sampled
def sampled_loss(student: Tensor, teacher: Tensor, n: int, seed: int = 0) -> float:
    """Mean cross-entropy of the student on n tokens drawn from the teacher."""
    rng = torch.Generator().manual_seed(seed)
    tokens = torch.multinomial(teacher.softmax(-1), n, True, generator=rng)
    return F.cross_entropy(student.expand(n, -1), tokens).item()


# endregion


# region two-peaks
def bell(x: Tensor, center: float, width: float) -> Tensor:
    weights = torch.exp(-((x - center) ** 2) / (2 * width**2)) + 1e-12
    return weights / weights.sum()


def best_bell(teacher: Tensor, x: Tensor, forward: bool) -> tuple[float, float]:
    """The one bell (center, width) with the smallest KL, by trying all of them."""

    def divergence(shape: tuple[float, float]) -> float:
        student = bell(x, *shape)
        p, q = (teacher, student) if forward else (student, teacher)
        return (p * (p / q).log()).sum().item()

    shapes = [(float(c), float(w)) for c in range(5, 95) for w in range(2, 40)]
    return min(shapes, key=divergence)


# endregion


# region off-path
def off_path(slip: float, back: float, tokens: int) -> list[float]:
    """Share of answers that are off the teacher's path after each token.

    slip: chance to leave the path. back: chance to return to it from outside.
    """
    shares, off = [], 0.0
    for _ in range(tokens):
        off = off * (1 - back) + (1 - off) * slip
        shares.append(off)
    return shares


# endregion


def storage_gb(tokens: float, vocab: int, top: int | None) -> float:
    """All FP16 logits, or the top ones with a 4-byte id and a 2-byte value."""
    return tokens * (vocab * 2 if top is None else top * 6) / 1e9


def print_temperatures(student: Tensor, teacher: Tensor) -> None:
    print("teacher logits [4, 2, 0], student logits [1, 1, 0]")
    print("   T   teacher probabilities   entropy   gradient   gradient x T^2")
    for t in (1, 2, 4, 8, 16):
        p = "  ".join(f"{v:.3f}" for v in (teacher / t).softmax(-1).tolist())
        g = gradient_norm(student, teacher, t)
        print(
            f"{t:>4}   {p}   {entropy(teacher / t):>9.2f} {g:>10.4f} {g * t * t:>14.3f}"
        )


def print_samples(student: Tensor, teacher: Tensor) -> None:
    kl = kd_loss(student, teacher).item()
    print(f"\nKL(teacher || student) = {kl:.4f}")
    print("loss on n sampled tokens, minus the entropy of the teacher:")
    for n in (10, 100, 10_000, 1_000_000):
        gaps = [sampled_loss(student, teacher, n, s) - entropy(teacher) for s in (0, 1)]
        print(f"n = {n:>9,}   {gaps[0]:.4f}   {gaps[1]:.4f}")


def print_two_peaks() -> dict[str, list[float]]:
    x = torch.arange(100).float()
    peaks = 0.6 * bell(x, 25, 4) + 0.4 * bell(x, 70, 4)
    fits = {
        name: best_bell(peaks, x, name == "forward") for name in ("forward", "reverse")
    }
    print("\nteacher: 60% around 25 and 40% around 70; the student has one bell")
    curves = {"teacher": peaks.tolist()}
    valley = (x > 37) & (x < 58)
    print(f"teacher gives {100 * peaks[valley].sum():.1f}% to the valley from 38 to 57")
    for name, (center, width) in fits.items():
        q = bell(x, center, width)
        curves[name] = q.tolist()
        share = 100 * q[valley].sum().item()
        print(f"{name} KL: center {center:.0f}, width {width:.0f}, valley {share:.1f}%")
    return curves


def print_off_path() -> dict[str, list[float]]:
    print("\nanswers that are off the path of the teacher, 1% slip for each token")
    curves = {}
    print("chance to return   after 10   after 50   after 200 tokens")
    for back in (0.0, 0.05, 0.5):
        shares = off_path(0.01, back, 200)
        curves[f"off/{back}"] = shares
        cells = "".join(f"{100 * shares[t - 1]:>10.0f}%" for t in (10, 50, 200))
        print(f"{100 * back:>15.0f}% {cells}")
    return curves


def print_storage() -> None:
    print("\nteacher outputs for 4,000 tickets of 1,200 tokens, vocabulary 128,000")
    tokens = 4_000 * 1_200
    for name, top in (("all logits", None), ("top 32", 32)):
        print(f"{name:<11} {storage_gb(tokens, 128_000, top):>8,.1f} GB")
    print(f"{'text only':<11} {tokens * 4 / 1e9:>8.2f} GB")


def main() -> None:
    teacher = torch.tensor([4.0, 2.0, 0.0])
    student = torch.tensor([1.0, 1.0, 0.0])
    print_temperatures(student, teacher)
    print_samples(student, teacher)
    results.save("ch18_distillation", print_two_peaks() | print_off_path())
    print_storage()


if __name__ == "__main__":
    main()
