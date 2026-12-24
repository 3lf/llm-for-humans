from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results


@figure("ch16-paths")
def paths() -> Fig:
    """The reader sees that DPO skips the reward model and RLHF does not."""
    fig = Fig(900, 330)
    boxes = (
        (690, "مدل SFT", "جواب می‌نویسه", "blue"),
        (470, "جفت‌ها", "کدوم بهتره؟", "gray"),
        (250, "مدل پاداش", "نمره می‌ده", "gray"),
        (30, "مدل نهایی", "پاداش بیشتر", "blue"),
    )
    top, width, height = 60, 180, 110
    for x, title, sub, color in boxes:
        fig.box(x, top, width, height, title, sub, color, 24)
    for x, *_ in boxes[:-1]:
        fig.arrow(x - 4, top + height / 2, x - 36, top + height / 2, "gray")
    fig.path([(560, 176), (560, 250), (120, 250)], "teal", 3)
    fig.arrow(120, 250, 120, 176, "teal", 3)
    fig.text(340, 282, "راه DPO: مستقیم از جفت‌ها به وزن‌ها", 22, "teal", 700)
    return fig


@figure("ch16-best-of-n")
def best_of_n() -> Fig:
    """The reader sees that quality peaks at a small n and then falls."""
    data = results.load("ch16_preferences")
    sizes = data["sizes"]
    fig = Fig(900, 590)
    ax = Axes(fig, 80, 80, 600, 400, (1, 64), (0, 100), xlog=True)
    ax.frame(
        sizes, range(0, 101, 25), "تعداد جواب برای هر تیکت (n)", "جواب درست (درصد)"
    )
    lines = (
        ("likes long", "برچسب‌زن\nعاشق متن بلند", "red", 34, 9),
        ("clear rule", "قاعده روشن", "blue", None, 0),
        ("rule + own answers", "قاعده روشن و\nجواب‌های خود مدل", "teal", -28, 4),
    )
    for name, label, color, dy, lift in lines:
        rows = [[100 * v for v in run["right"]] for run in data["runs"][name]]
        columns = list(zip(*rows, strict=True))
        ax.band(sizes, [min(c) for c in columns], [max(c) for c in columns], color)
        means = [sum(c) / len(c) for c in columns]
        ax.plot(sizes, means, color, dash=DASH[color])
        best = max(range(len(means)), key=means.__getitem__)
        text = fa(round(means[best])) if dy else ""
        ax.point(sizes[best], means[best], text, color, 0, dy or 0, "center")
        ax.end_label(means[-1] + lift, label, color)
    return fig


def curve(ax: Axes, logs: list, key: str, color: str, scale: float = 1) -> None:
    """Mean of the seeds, with the lowest and the highest seed as a band."""
    steps = range(0, 101, 100 // (len(logs[0]) - 1))
    rows = [[scale * row[key] for row in log] for log in logs]
    columns = list(zip(*rows, strict=True))
    ax.band(steps, [min(c) for c in columns], [max(c) for c in columns], color)
    ax.plot(steps, [sum(c) / len(c) for c in columns], color, dash=DASH.get(color))


@figure("ch16-dpo-logprobs")
def dpo_logprobs() -> Fig:
    """The reader sees that ranking stays good while the written answers get ruined."""
    logs = results.load("ch16_dpo")["logs"]
    fig = Fig(900, 540)
    written = Axes(fig, 535, 100, 335, 320, (0, 100), (0, 100))
    given = Axes(fig, 80, 100, 335, 320, (0, 100), (-40, 0))
    written.frame(range(0, 101, 50), range(0, 101, 25), "گام", "درست (درصد)")
    given.frame(range(0, 101, 50), range(-40, 1, 10), "گام", "لگاریتم احتمال")
    curve(written, logs, "ranked", "gray", 100)
    curve(written, logs, "right", "blue", 100)
    curve(given, logs, "worse", "gray")
    curve(given, logs, "better", "blue")
    labels = (
        (written, 60, 87, "مرتب‌کردن جفت", "gray"),
        (written, 60, 67, "نوشتن جواب", "blue"),
        (given, 72, -8, "جواب بهتر", "blue"),
        (given, 30, -22, "جواب بدتر", "gray"),
    )
    for ax, x, y, label, color in labels:
        fig.text(ax.px(x), ax.py(y), label, 22, color, 700, halo=True)
    return fig
