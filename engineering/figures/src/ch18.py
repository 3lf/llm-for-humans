import math

from figlib import COLORS, DASH, GRID, INK, Axes, Fig, fa, figure
from llmeng import results
from llmeng.data import LABELS


def softmax(logits: list[float], temperature: float) -> list[float]:
    top = max(logits)
    weights = [math.exp((z - top) / temperature) for z in logits]
    return [w / sum(weights) for w in weights]


@figure("ch18-soft-targets")
def soft_targets() -> Fig:
    """The reader sees that the teacher also ranks the wrong topics."""
    example = results.load("ch18_tickets")["example"]
    logits = example["logits"]
    hard = [float(label == example["label"]) for label in LABELS]
    panels = (
        ("برچسب سخت", hard, "gray"),
        ("معلم، دمای ۱", softmax(logits, 1), "main"),
        ("معلم، دمای ۳", softmax(logits, 3), "main"),
    )
    fig = Fig(900, 400)
    top, row, full = 84, 62, 150
    for j, label in enumerate(LABELS):
        fig.text(880, top + j * row + 18, label, 24, "gray", 700, "right")
    for i, (title, values, color) in enumerate(panels):
        left = 560 - i * 262
        fig.text(left + 100, 34, title, 24, weight=700)
        fig.line(left, top - 12, left, top + 5 * row - 14, "gray", 1.5)
        for j, value in enumerate(values):
            y, length = top + j * row, max(2, full * value)
            if value:
                fig.rect(left, y, length, 36, color, COLORS[color][0], 3, 0)
            shown = fa(value, 2) if 0 < value < 1 else fa(round(value))
            if 0 < value < 0.005:
                shown = "کمتر از ۰٫۰۱"
            x = left + (length if value else 0) + 10
            fig.text(x, y + 18, shown, 22, "gray", 600, "left")
    return fig


@figure("ch18-kl-directions")
def kl_directions() -> Fig:
    """The reader sees that forward KL covers both peaks and reverse KL picks one."""
    data = results.load("ch18_distillation")
    fig = Fig(900, 520)
    ax = Axes(fig, 80, 70, 790, 350, (0, 99), (0, 0.105))
    ax.frame([0, 25, 50, 75, 99], [0, 0.05, 0.1], "جواب‌های ممکن", "احتمال")
    xs = list(range(100))
    ax.band(xs, [0] * 100, data["teacher"], "gray")
    ax.plot(xs, data["teacher"], "gray", 2)
    ax.plot(xs, data["forward"], "main")
    ax.plot(xs, data["reverse"], "teal", dash=DASH["teal"])
    fig.text(ax.px(76), ax.py(0.041), "معلم", 24, "gray", 700, "left", halo=True)
    fig.text(ax.px(48), ax.py(0.024), "شاگرد با KL مستقیم", 24, "main", 700, halo=True)
    fig.text(ax.px(31), ax.py(0.093), "شاگرد با KL معکوس", 24, "teal", 700, "left")
    return fig


@figure("ch18-student")
def student() -> Fig:
    """The reader sees what each target gives to the same small student."""
    data = results.load("ch18_students")
    fig = Fig(900, 620)
    ax = Axes(fig, 40, 80, 560, 440, (4.6, 7.2), (0, 1))
    ax.frame([5, 5.5, 6, 6.5, 7], (), "Loss روی متن ندیده (کمتر بهتره)")
    ax.limit(data["teacher"], f"معلم: {fa(data['teacher'], 2)}", "main", vertical=True)
    names = {
        "real next token": ("بدون معلم", "gray"),
        "one teacher sample": ("یه توکن از معلم", "amber"),
        "teacher distribution": ("توزیع کامل معلم", "teal"),
    }
    sizes = sorted({int(key.split("/")[1]) for key in data if "/" in key})
    for i, size in enumerate(sizes):
        top = ax.y + 16 + i * 218
        count = f"{fa(round(size / 1_000))} هزار توکن متن"
        fig.text(870, top, count, 24, INK, 700, "right")
        for j, (key, (name, color)) in enumerate(names.items()):
            runs, y = data[f"{key}/{size}"], top + 48 + j * 48
            fig.line(ax.x, y, ax.x + ax.w, y, GRID, 1.5)
            fig.line(ax.px(min(runs)), y, ax.px(max(runs)), y, color, 7)
            fig.dot(ax.px(sum(runs) / len(runs)), y, 9, color)
            fig.text(870, y, name, 22, color, 600, "right")
    return fig


@figure("ch18-off-path")
def off_path() -> Fig:
    """The reader sees that the way back decides, not the size of the slip."""
    data = results.load("ch18_distillation")
    fig = Fig(900, 520)
    ax = Axes(fig, 80, 80, 600, 340, (0, 200), (0, 1))
    ax.frame(
        [0, 50, 100, 150, 200],
        [0, 0.25, 0.5, 0.75, 1],
        "تعداد توکن جواب",
        "جواب‌های بیرون از مسیر معلم (درصد)",
        yfmt=lambda share: fa(100 * share, 0),
    )
    lines = (
        ("off/0.0", "راه برگشت نداره", "red"),
        ("off/0.05", "برگشت ۵ درصد", "amber"),
        ("off/0.5", "برگشت ۵۰ درصد", "teal"),
    )
    for key, name, color in lines:
        shares = [0.0, *data[key]]
        ax.plot(range(len(shares)), shares, color, dash=DASH[color])
        ax.end_label(shares[-1], name, color)
    return fig
