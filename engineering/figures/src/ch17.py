import torch

from ch17_rl_reasoning import group_advantage, signal_share
from figlib import COLORS, INK, RAMP, Axes, Fig, fa, figure
from llmeng import results


@figure("ch17-three-answers")
def three_answers() -> Fig:
    """The reader sees that a baseline turns a lottery into learning."""
    data = results.load("ch17_rl_reasoning")["bandit"]
    fig = Fig(900, 590)
    ax = Axes(fig, 80, 80, 600, 400, (0, 300), (0, 100))
    ax.frame(range(0, 301, 100), range(0, 101, 25), "گام", "احتمال جواب درست (درصد)")
    steps = range(301)
    percent = {
        k: [100 * v for v in data["baseline"][k]] for k in ("mean", "low", "high")
    }
    ax.band(steps, percent["low"], percent["high"], "main")
    for run in data["shifted"]["runs"][:5]:
        ax.plot(steps, [100 * v for v in run], "red", width=2)
    ax.plot(steps, percent["mean"], "main", width=5)
    ax.end_label(92, "با خط مبنا", "main")
    ax.end_label(50, "پنج اجرا\nبدون خط مبنا", "red")
    return fig


@figure("ch17-group")
def group() -> Fig:
    """The reader sees that a group where all answers agree pushes nothing."""
    size = 8
    fig = Fig(900, 440)
    fig.text(860, 86, "مزیت هر جواب", 22, INK, 600, "right")
    for i, right in enumerate((1, 4, 8)):
        rewards = torch.tensor([[1.0] * right + [0.0] * (size - right)])
        pushes = group_advantage(rewards)[0].tolist()
        ax = Axes(fig, 620 - i * 290, 110, 240, 230, (0.4, 8.6), (-1.6, 3.2))
        zero = ax.py(0)
        for place, value in enumerate(pushes, 1):
            color = "teal" if place <= right else "red"
            if abs(value) < 0.01:
                fig.dot(ax.px(place), zero, 6, color)
                continue
            top, bottom = sorted((ax.py(value), zero))
            left, wide = ax.px(place - 0.35), ax.px(0.7) - ax.px(0)
            fig.rect(left, top, wide, bottom - top, color, COLORS[color][0], 3, 0)
        fig.line(ax.x, zero, ax.x + ax.w, zero, "gray", 2)
        if right == size:
            fig.text(ax.px(4.5), zero - 32, "۰", 24, "gray", 700)
        else:
            digits = 0 if abs(pushes[0] - round(pushes[0])) < 0.01 else 2
            up, down = fa(pushes[0], digits), fa(pushes[-1], digits)
            fig.text(ax.px((1 + right) / 2), ax.py(pushes[0]) - 20, up, 24, "teal", 700)
            middle = ax.px((right + 1 + size) / 2)
            fig.text(middle, ax.py(pushes[-1]) + 24, down, 24, "red", 700)
        title = f"{fa(right)} درست از {fa(size)}"
        fig.text(ax.x + ax.w / 2, 36, title, 24, INK, 700)
    fig.legend(620, 408, [("جواب درست", "teal")])
    fig.legend(420, 408, [("جواب غلط", "red")])
    return fig


@figure("ch17-signal")
def signal() -> Fig:
    """The reader sees that very easy and very hard tickets teach nothing."""
    fig = Fig(900, 590)
    ax = Axes(fig, 80, 80, 690, 400, (0, 100), (0, 100))
    ax.frame(
        range(0, 101, 20),
        range(0, 101, 25),
        "نرخ حل سوال (درصد)",
        "گروه‌هایی که سیگنال دارن (درصد)",
    )
    rates = [i / 200 for i in range(201)]
    for group, color in zip((4, 8, 64), RAMP[3:], strict=True):
        shares = [100 * signal_share(p, group) for p in rates]
        ax.plot([100 * p for p in rates], shares, color, width=4)
    for x, y, label in ((50, 80, "۴تایی"), (50, 93.5, "۸تایی"), (107, 72, "۶۴تایی")):
        fig.text(ax.px(x), ax.py(y), label, 22, "main", 700)
    return fig


def smooth(values: list[float], width: int = 5) -> list[float]:
    """Mean of the last `width` steps."""
    windows = [values[max(0, i - width + 1) : i + 1] for i in range(len(values))]
    return [100 * sum(w) / len(w) for w in windows]


def panel(ax: Axes, logs: list, title: str) -> None:
    ax.frame((0, 25, 50), range(0, 101, 25), "گام")
    ax.fig.text(ax.px(25), ax.y - 36, title, 22, "gray", 700)
    curves = []
    for key, color, dash in (("reward", "gray", "10 8"), ("right", "blue", None)):
        rows = [smooth([row[key] for row in log]) for log in logs]
        columns = list(zip(*rows, strict=True))
        steps = range(len(columns))
        ax.band(steps, [min(c) for c in columns], [max(c) for c in columns], color)
        curves.append((steps, [sum(c) / len(c) for c in columns], color, dash))
    for steps, means, color, dash in curves:  # a band must not cover a line
        ax.plot(steps, means, color, dash=dash)


@figure("ch17-verifiers")
def verifiers() -> Fig:
    """The reader sees that the same reward curve can hide a ruined model."""
    fig = Fig(900, 560)
    weak, strict, patched = (
        Axes(fig, x, 78, 200, 300, (0, 50), (0, 100)) for x in (662, 366, 70)
    )
    panel(weak, results.load("ch17_weak_verifier")["contains_number"], "فقط عدد")
    panel(strict, results.load("ch17_grpo")["strict"], "سخت‌گیر")
    panel(patched, results.load("ch17_patched_verifier")["patched"], "وصله‌شده")
    fig.legend(
        862,
        488,
        (("پاداشی که مدل گرفت (درصد)", "gray"), ("جواب واقعاً درست (درصد)", "blue")),
    )
    return fig
