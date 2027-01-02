import math

from figlib import COLORS, DASH, Axes, Fig, fa, figure
from llmeng import results
from llmeng.specs import NOKHODI


@figure("ch02-token-loss")
def token_loss() -> Fig:
    """The reader sees that one sentence has easy and hard tokens."""
    rows = results.load("ch02_how_models_learn")["losses"]
    fig = Fig(900, 520)
    top, row, full = 30, 56, 10
    right, left = 700, 60
    uniform = math.log(NOKHODI.vocab)

    def px(value: float) -> float:
        return left + (right - left) * value / full

    bottom = top + len(rows) * row
    fig.line(px(uniform), top - 10, px(uniform), bottom, "red", 2.5, "8 7")
    for i, (name, loss) in enumerate(rows):
        y = top + i * row
        fig.text(880, y + 18, name, 24, weight=700, align="right")
        fig.rect(left, y, px(loss) - left, 36, "main", COLORS["main"][0], 3, 0)
        text = fa(loss, 1)
        fig.text(px(loss) + 12, y + 18, text, 22, "main", 700, "left", halo=True)
    label = f"حدس یکنواخت: {fa(uniform, 2)}"
    fig.text(px(uniform) - 14, bottom - 26, label, 22, "red", 600, "right")
    fig.line(left, bottom, right, bottom, "gray")
    for tick in range(0, full + 1, 2):
        fig.text(px(tick), bottom + 24, fa(tick), 22, "gray")
    fig.text((left + right) / 2, bottom + 62, "مقدار Loss هر توکن", 22, weight=600)
    return fig


@figure("ch02-step-memory")
def step_memory() -> Fig:
    """The reader sees that activations grow, then fall while gradients appear."""
    data = results.load("ch02_how_models_learn")["step"]
    n = data["weights"] / 1e6
    log = [(kept / 1e6, gradients / 1e6) for kept, gradients in data["log"]]
    turn = max(range(len(log)), key=lambda i: log[i][0])
    half = [i / turn for i in range(turn + 1)]
    rest = len(log) - turn - 1
    xs = half + [1 + (i + 1) / rest for i in range(rest)]
    shown = [i for i in range(len(log)) if i % 4 == 0 or i in (turn, len(log) - 1)]
    xs, log, turn = [xs[i] for i in shown], [log[i] for i in shown], shown.index(turn)
    fig = Fig(900, 600)
    high = 5 * math.ceil((3 * n + log[turn][0] + 2) / 5)
    ax = Axes(fig, 80, 80, 620, 420, (0, 2), (0, high))
    ax.frame((), range(0, high + 1, 5), "", "تعداد عدد توی حافظه (میلیون)")
    floors = [
        ([n] * len(xs), "main", "وزن‌ها"),
        ([3 * n] * len(xs), "gray", "بهینه‌ساز"),
        ([3 * n + g for _, g in log], "violet", "گرادیان"),
        ([3 * n + g + k for k, g in log], "amber", "Activation"),
    ]
    below = [0.0] * len(xs)
    for ys, color, _ in floors:
        ax.band(xs, below, ys, color)
        ax.plot(xs, ys, color, 3)
        below = ys
    fig.text(ax.x + ax.w + 14, ax.py(n / 2), "وزن‌ها", 22, "main", 700, "left")
    fig.text(ax.x + ax.w + 14, ax.py(2 * n), "بهینه‌ساز", 22, "gray", 700, "left")
    fig.text(ax.x + ax.w + 14, ax.py(3.5 * n), "گرادیان", 22, "violet", 700, "left")
    fig.text(ax.px(1), ax.py(3 * n + log[turn][0] / 3), "Activation", 24, "amber", 700)
    middle = ax.px(1)
    fig.line(middle, ax.y + ax.h, middle, ax.y + ax.h + 14, "gray")
    fig.text(ax.px(0.5), ax.y + ax.h + 28, "رفت", 24, weight=700)
    fig.text(ax.px(1.5), ax.y + ax.h + 28, "برگشت", 24, weight=700)
    fig.arrow(ax.x, ax.y + ax.h + 66, ax.x + ax.w, ax.y + ax.h + 66, "gray", 1.5)
    fig.text(
        ax.x + ax.w + 14, ax.y + ax.h + 66, "ترتیب کارها", 22, "gray", align="left"
    )
    return fig


@figure("ch02-overfitting")
def overfitting() -> Fig:
    """The reader sees new-text loss turn up with one book, but not with two."""
    data = results.load("ch02_overfitting")
    one, two = data["curves"], data["two_books"]
    steps = [row[0] for row in one[0]]
    fig = Fig(900, 600)
    ax = Axes(fig, 80, 80, 600, 420, (0, steps[-1]), (0, 8))
    ax.frame(range(0, steps[-1] + 1, 50), range(0, 9, 2), "گام آموزش", "مقدار Loss")
    uniform = math.log(NOKHODI.vocab)
    fig.line(ax.x, ax.py(uniform), ax.x + ax.w, ax.py(uniform), "gray", 2, "8 7")
    guess = f"حدس یکنواخت: {fa(uniform, 2)}"
    fig.text(ax.x + ax.w, ax.py(uniform) + 24, guess, 22, "gray", align="right")
    lines = [
        (one, 1, "gray", "یک کتاب،\nمتن دیده‌شده"),
        (one, 2, "main", "یک کتاب،\nمتن ندیده"),
        (two, 2, "teal", "دو کتاب،\nمتن ندیده"),
    ]
    for curves, column, color, name in lines:
        groups = [[curve[i][column] for curve in curves] for i in range(len(steps))]
        ax.band(steps, [min(g) for g in groups], [max(g) for g in groups], color)
        mean = [sum(g) / len(g) for g in groups]
        ax.plot(steps, mean, color, dash=DASH.get(color))
        shift = {"main": 26, "teal": -10, "gray": 20}[color]
        y = ax.py(mean[-1]) - shift
        fig.text(ax.x + ax.w + 14, y, name, 22, color, 700, "left")
        if color == "main":
            best = min(range(len(steps)), key=lambda i: mean[i])
            label = f"گام {fa(steps[best])}"
            ax.point(steps[best], mean[best], label, "amber", 0, 34, "center")
    return fig
