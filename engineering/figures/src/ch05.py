from figlib import COLORS, Axes, Fig, fa, figure
from llmeng import results


@figure("ch05-timeline")
def timeline() -> Fig:
    """The reader sees that the first token waits for the queue and for Prefill."""
    fig = Fig(900, 370)
    top, height, cell = 130, 90, 52
    fig.box(30, top, 104, height, "صف", "", "gray", 24)
    fig.box(140, top, 224, height, "Prefill", "هزار توکن با هم", "main", 24)
    for i in range(9):
        x = 370 + i * cell + 3
        fig.rect(x, top, cell - 6, height, "amber", COLORS["amber"][0], 7, 0)
    fig.text(690, 88, "هر خونه یک توکن", 22, "amber", 700)
    for x1, x2, label in ((30, 370, "TTFT"), (422, 474, "ITL")):
        fig.path([(x1, 112), (x1, 102), (x2, 102), (x2, 112)], "gray", 2)
        fig.text((x1 + x2) / 2, 72, label, 22, "gray", 600)
    fig.brace(30, 838, top + height + 18, "زمان کل درخواست")
    fig.arrow(30, 335, 800, 335, "gray", 1.5)
    fig.text(812, 335, "زمان", 22, "gray", align="left")
    return fig


@figure("ch05-frontier")
def frontier() -> Fig:
    """The reader sees that a batch of 16 is almost free and one of 256 is not."""
    curve = results.load("ch05_request_cost")["curve"]
    fig = Fig(900, 600)
    ax = Axes(fig, 100, 80, 770, 400, (0, 210), (0, 4_900))
    ax.frame(
        range(0, 161, 40),
        range(0, 4_001, 1_000),
        "سرعت هر کاربر (توکن در ثانیه)",
        "خروجی کل GPU (توکن در ثانیه)",
    )
    ax.plot([row[1] for row in curve], [row[2] for row in curve], "main")
    for batch, per_user, total, dollars in curve:
        ax.point(per_user, total, "", "main")
        x, y = ax.px(per_user), ax.py(total)
        name = f"دسته {fa(batch)}: {fa(dollars, 2)} دلار"
        if batch < 16:  # no room on the right side
            shift = -4 if batch == 1 else -16
            fig.text(x - 20, y + shift, name, 22, "main", 600, "right", halo=True)
        else:
            fig.text(x + 20, y - 16, name, 22, "main", 600, "left", halo=True)
    note = "دلارها: قیمت یک\nمیلیون توکن خروجی"
    fig.text(ax.px(29), ax.py(1_500), note, 22, "gray", halo=True)
    return fig


@figure("ch05-queue")
def queue() -> Fig:
    """The reader sees that latency jumps just before the ceiling, not after it."""
    data = results.load("ch05_request_cost")
    rows, ceiling = data["queue"], data["ceiling"]
    rates = [row[0] for row in rows]
    fig = Fig(900, 600)
    ax = Axes(fig, 110, 80, 690, 400, (0, 22), (20, 40_000), ylog=True)
    ax.frame(
        range(0, 21, 4),
        [100, 1_000, 10_000],
        "درخواست در ثانیه",
        "زمان تا اولین توکن (میلی‌ثانیه)",
    )
    fig.line(ax.x, ax.py(300), ax.x + ax.w, ax.py(300), "gray", 2.5, "8 7")
    promise = "قول ما: ۳۰۰ میلی‌ثانیه"
    fig.text(ax.px(0.4), ax.py(300) - 22, promise, 22, "gray", 600, "left")
    fig.line(ax.px(ceiling), ax.y, ax.px(ceiling), ax.y + ax.h, "red", 2.5, "8 7")
    label = f"سقف کارت: {fa(ceiling, 1)}"
    fig.text(ax.px(ceiling) - 14, ax.py(24_000), label, 22, "red", 700, "right")
    for column, name, color, nudge in (
        (3, "p99", "amber", 1.35),
        (2, "p95", "main", 0.72),
        (1, "p50", "teal", 1),
    ):
        ax.plot(rates, [row[column] for row in rows], color, dots=True)
        ax.end_label(rows[-1][column] * nudge, name, color)
    return fig
