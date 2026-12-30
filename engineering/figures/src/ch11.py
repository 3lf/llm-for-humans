import torch

from ch11_beyond_autoregressive import denoise, sparse_chain
from figlib import DASH, FAINT, INK, RAMP, Axes, Fig, fa, figure
from llmeng import results


@figure("ch11-state")
def state() -> Fig:
    """The reader sees that Attention keeps every token and an SSM keeps one box."""
    fig = Fig(900, 370)
    # Right panel: the starting state. Text runs from right to left.
    fig.text(680, 40, "Attention", 26, "amber", 700)
    centers = fig.cells(870, 130, [""] * 5, ["amber"] * 4 + ["main"], 64, 60, 12)
    for i, center in enumerate(centers[:-1]):
        lift = 58 - 13 * i
        fig.bend(centers[-1], 126, center, 126, lift, "gray", 2)
    fig.text(680, 330, "حافظه با متن بزرگ می‌شه", 22, "amber", 600)
    fig.line(452, 30, 452, 350, FAINT, 2)
    fig.text(225, 40, "حالت ثابت", 26, "teal", 700)
    centers = fig.cells(415, 130, [""] * 5, ["gray"] * 4 + ["main"], 64, 60, 12)
    fig.box(125, 236, 200, 56, "یک ماتریس", "", "teal", 24)
    for i, center in enumerate(centers):
        fig.arrow(center, 194, 185 + 20 * (4 - i), 232, "gray", 2)
    fig.text(225, 330, "حافظه ثابت می‌مونه", 22, "teal", 600)
    return fig


@figure("ch11-unmask")
def unmask() -> Fig:
    """The reader sees one new token in a pass on the right, and two on the left."""
    rng = torch.Generator().manual_seed(0)
    history = denoise(sparse_chain(), 8, 2, 1, rng, spread=True)

    def known_by_turn(row: int) -> set[int]:
        return set(range(row))

    def known_by_run(row: int) -> set[int]:
        return {i for i, token in enumerate(history[row][0].tolist()) if token >= 0}

    fig = Fig(900, 420)
    panels = ((882, "یکی‌یکی", known_by_turn), (394, "هر جا، چندتا با هم", known_by_run))
    for right, title, known in panels:
        fig.text(right - 188, 36, title, 24, INK, 700)
        for row in range(1, 5):
            old, now = known(row - 1), known(row)
            colors = [
                "teal" if i in old else "blue" if i in now else "gray" for i in range(8)
            ]
            # The number of the pass: blue and green are the same gray on paper.
            turns = [
                next((fa(turn) for turn in range(1, row + 1) if i in known(turn)), "")
                for i in range(8)
            ]
            fig.cells(right, 4 + row * 70, turns, colors, 42, 48, 6)
    for row in range(1, 5):
        fig.text(450, 28 + row * 70, f"گذر {fa(row)}", 22, "gray", 600)
    fig.legend(660, 388, [("همین گذر", "blue")])
    fig.legend(380, 388, [("گذرهای قبل", "teal")])
    return fig


@figure("ch11-capacity")
def capacity() -> Fig:
    """The reader sees that a fixed state fails soon after its width is full."""
    data = results.load("ch11_beyond_autoregressive")["capacity"]
    counts = data["counts"]
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 80, 620, 370, (16, 1_024), (0, 1.08), xlog=True)
    ax.frame(counts, [0, 0.25, 0.5, 0.75, 1], "تعداد جفت ذخیره‌شده", "سهم جواب‌های درست")
    widths = (("128", RAMP[5]), ("64", RAMP[4]), ("32", RAMP[3]))
    for width, color in widths:
        rows = data[width]
        ax.band(counts, [r[0] for r in rows], [r[2] for r in rows])
        ax.plot(counts, [r[1] for r in rows], color, width=4)
    ax.plot(counts, [r[1] for r in data["attention"]], "amber", dash=DASH["amber"])
    ax.end_label(1, "Attention", "amber")
    ax.end_label(data["128"][-1][1], "پهنای ۱۲۸", RAMP[5])
    fig.text(ax.px(385), ax.py(0.62), "پهنای ۶۴", 22, RAMP[4], 700, "left", halo=True)
    fig.text(ax.px(118), ax.py(0.62), "پهنای ۳۲", 22, RAMP[3], 700, "left", halo=True)
    return fig


@figure("ch11-diffusion-batch")
def diffusion_batch() -> Fig:
    """The reader sees that parallel filling wins alone and loses in a crowd."""
    data = results.load("ch11_beyond_autoregressive")
    batches = data["batches"]
    fig = Fig(900, 600)
    ax = Axes(fig, 70, 90, 790, 390, (1, 128), (0, 9), xlog=True)
    ax.frame(
        batches, range(0, 9, 2), "تعداد درخواست هم‌زمان", "شتاب نسبت به تولید تک‌توکنی"
    )
    y = ax.py(1)
    fig.line(ax.x, y, ax.x + ax.w, y, "red", 2.5, "8 7")
    fig.text(ax.x + 12, y + 24, "زیر این خط ضرره", 22, "red", 600, "left")
    for passes, color in zip(
        ("4", "8", "16"), (RAMP[5], RAMP[4], RAMP[3]), strict=True
    ):
        gains = data["curves"][passes]
        ax.plot(batches, gains, color, width=4)
        fig.text(
            ax.px(1.15),
            ax.py(gains[0]) - 22,
            f"{fa(int(passes))} گذر برای ۳۲ توکن",
            22,
            "main",
            700,
            "left",
            halo=True,
        )
    return fig
