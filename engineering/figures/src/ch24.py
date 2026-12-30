from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results


def saved() -> dict:
    return results.load("ch24_evaluation_release")


def interval(fig: Fig, ax: Axes, y: float, values, label: str, color: str) -> None:
    """One horizontal interval with its estimate, and its name at the left."""
    value, low, high = (100 * v for v in values)
    fig.line(ax.px(low), y, ax.px(high), y, color, 5)
    for end in (low, high):
        fig.line(ax.px(end), y - 11, ax.px(end), y + 11, color, 3)
    fig.dot(ax.px(value), y, 8, color)
    fig.text(ax.x - 24, y, label, 22, color, 600, "right")


@figure("ch24-paired")
def paired() -> Fig:
    """The reader sees that the same answers give a third of the doubt in pairs."""
    data = saved()["comparison"]
    fig = Fig(900, 330)
    ax = Axes(fig, 250, 50, 600, 180, (-1, 3), (0, 1))
    ax.frame(range(-1, 4), (), "تغییر دقت (واحد درصد)")
    fig.line(ax.px(0), ax.y, ax.px(0), ax.y + ax.h, "gray", 2.5, "8 7")
    interval(fig, ax, 100, data["separate"], "دو آزمون جدا", "gray")
    interval(fig, ax, 180, data["paired"], "همون تیکت‌ها", "main")
    return fig


@figure("ch24-gate")
def gate() -> Fig:
    """The reader sees that the verdict compares a whole interval with the margin."""
    data = saved()["gate"]
    fig = Fig(900, 370)
    ax = Axes(fig, 250, 90, 600, 180, (-8, 10), (0, 1))
    ax.frame(range(-8, 11, 2), (), "تغییر سهم پیداشده «لغو» (واحد درصد)")
    fig.line(ax.px(0), ax.y, ax.px(0), ax.y + ax.h, "gray", 2.5, "8 7")
    ax.limit(-2, "مرز قبول", "red", vertical=True)
    few, many = data["int4 1000"][1], data["int4 3954"][1]
    interval(fig, ax, 140, few, "۱٬۰۰۰ تیکت", "amber")
    interval(fig, ax, 220, many, "۳٬۹۵۴ تیکت", "teal")
    return fig


@figure("ch24-calibration")
def calibration() -> Fig:
    """Compare confidence with agreement with the recorded labels."""
    table = saved()["calibration"]
    fig = Fig(900, 620)
    ax = Axes(fig, 110, 80, 740, 430, (0.5, 1.0), (0.5, 1.0))
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    percent = lambda v: fa(100 * v, 0)  # noqa: E731
    ax.frame(
        ticks,
        ticks,
        "اطمینان مدل (درصد)",
        "توافق با برچسب ثبت‌شده (درصد)",
        percent,
        percent,
    )
    ax.plot((0.5, 1), (0.5, 1), "gray", 2.5, "8 7")
    fig.text(ax.px(0.655), ax.py(0.56), "اطمینان = توافق", 22, "gray", 600, halo=True)
    for name, label, color in (
        ("new-0", "نسخه تازه", "main"),
        ("memorized", "مدل حفظ‌کرده", "red"),
    ):
        xs, ys = zip(*table[name], strict=True)
        ax.plot(xs, ys, color, dash=DASH[color], dots=True)
        side, dy = ("right", 0) if color == "main" else ("left", 34)
        dx = -16 if side == "right" else 10
        fig.text(
            ax.px(xs[0]) + dx,
            ax.py(ys[0]) + dy,
            label,
            22,
            color,
            700,
            side,
            halo=True,
        )
    return fig


@figure("ch24-pareto")
def pareto() -> Fig:
    """The reader sees one curve for each format, and that quality is a third axis."""
    options = saved()["options"]
    fig = Fig(900, 600)
    ax = Axes(fig, 100, 80, 640, 410, (0, 300), (30, 6_000), ylog=True)
    ax.frame(
        range(0, 301, 50),
        [100, 1_000],
        "سرعت هر کاربر (توکن در ثانیه)",
        "خروجی کل GPU (توکن در ثانیه)",
    )
    for name, color in (
        ("BF16", "gray"),
        ("INT8", "main"),
        ("INT4", "teal"),
        ("INT2", "red"),
    ):
        rows = [v for key, v in options.items() if key.startswith(name)]
        ax.plot(
            [r[0] for r in rows],
            [r[1] for r in rows],
            color,
            dash=DASH.get(color),
            dots=True,
        )
        fig.text(
            ax.px(rows[0][0]) + 16,
            ax.py(rows[0][1]),
            f"{name}: {fa(rows[0][2], 1)}",
            22,
            color,
            700,
            "left",
            halo=True,
        )
    fig.text(ax.px(235), ax.py(3_600), "عدد کنار هر خط:\nدقت (درصد)", 22, "gray")
    return fig
