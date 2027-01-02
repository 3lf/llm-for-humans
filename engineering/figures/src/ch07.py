from figlib import COLORS, DASH, INK, Axes, Fig, fa, figure, on
from llmeng import results


@figure("ch07-block")
def block() -> Fig:
    """The reader sees that nothing sits on the main path: branches read and add."""
    fig = Fig(900, 340)
    main, top, height = 90, 190, 84
    fig.arrow(870, main, 30, main, "main", 9)
    fig.text(450, 36, "مسیر اصلی: فقط جمع", 24, "main", 700)
    for start, branch, note in (
        (800, "Attention", "گذشته رو می‌خونه"),
        (400, "FFN", "هر توکن، تنها"),
    ):
        plus, middle = start - 255, top + height / 2
        fig.box(start - 130, top, 150, height, "RMSNorm", "", "gray", 24)
        fig.rect(start - 340, top, 170, height, "amber", COLORS["amber"][0], width=0)
        fig.text(plus, middle, branch, 26, on("amber"), 800)
        fig.arrow(start - 55, main + 8, start - 55, top - 4, "gray")
        fig.arrow(start - 130, middle, start - 166, middle, "gray")
        fig.arrow(plus, top, plus, main + 24, "gray")
        fig.dot(plus, main, 18, "main", hollow=True)
        fig.line(plus - 9, main, plus + 9, main, "main", 4)
        fig.line(plus, main - 9, plus, main + 9, "main", 4)
        fig.text(plus, top + height + 34, note, 22, "gray", 600)
    return fig


@figure("ch07-mask-cache")
def mask_cache() -> Fig:
    """The reader sees that a new token adds one row and changes no old row."""
    fig, cell = Fig(900, 470), 42
    before = [[0.4 if j <= i else None for j in range(6)] for i in range(6)]
    after = [
        [(1 if i == 6 else 0.4) if j <= i else None for j in range(7)] for i in range(7)
    ]
    panels = ((590, before, "شش توکن"), (90, after, "توکن هفتم رسید"))
    for x, values, title in panels:
        n = len(values)
        fig.text(x + n * cell / 2, 36, title, 24, INK, 700)
        fig.grid(x, 110, values, cell)
        for i in range(n):
            middle = i * cell + cell / 2
            fig.text(x + middle, 90, fa(i + 1), 22, "gray")
            fig.text(x - 20, 110 + middle, fa(i + 1), 22, "gray")
        fig.text(x + n * cell / 2, 436, "ستون Key، ردیف Query", 22, "gray")
    fig.arrow(545, 240, 415, 240, "gray")
    fig.text(480, 208, "یک گام بعد", 22, "gray", 600)
    return fig


@figure("ch07-gradient")
def gradient() -> Fig:
    """The reader sees 137,000 times at block 2 without the sum, and 2.7 with it."""
    data = results.load("ch07_transformer_block")
    fig = Fig(900, 560)
    ax = Axes(fig, 110, 90, 750, 360, (1, 32), (0.5, 1_000_000), ylog=True)
    ax.frame(
        (1, 8, 16, 24, 32),
        (1, 10, 100, 1_000, 10_000, 100_000),
        "شماره بلوک",
        "گرادیان ورودی بلوک نسبت به بلوک آخر",
    )
    depth = range(1, 33)
    for runs, color, lift in (
        (data["without"], "amber", -24),
        (data["with"], "main", -19),
    ):
        by_block = list(zip(*runs, strict=True))
        ax.band(depth, [min(b) for b in by_block], [max(b) for b in by_block], color)
        middle = [sum(b) / len(b) for b in by_block]
        ax.plot(depth, middle, color, dash=DASH[color])
        value = middle[1]  # block 2, the peak of the curve without the sum
        times = fa(value, 1) if value < 1_000 else f"{fa(value / 1_000, 0)} هزار"
        ax.point(2, value, f"{times} برابر", color, 11, lift)
    for y, name, color in (
        (31_000, "بدون مسیر اصلی", "amber"),
        (5.4, "با مسیر اصلی", "main"),
    ):
        fig.text(ax.px(17), ax.py(y), name, 22, color, 700, "left", halo=True)
    fig.arrow(ax.px(18), ax.py(22), ax.px(6), ax.py(22), "gray", 2)
    fig.text(ax.px(12), ax.py(52), "گرادیان از این طرف برمی‌گرده", 22, "gray", 600)
    return fig
