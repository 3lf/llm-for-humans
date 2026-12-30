from ch21_speculative_decoding import speedup, speedup_at
from figlib import COLORS, DASH, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import H100, max_sequences
from llmeng.specs import REF_8B

# Measured by the SGLang team, Llama 3.1 8B on one H100: arXiv 2503.01840, table 3.
EAGLE_3 = {
    2: 1.81, 4: 1.82, 8: 1.62, 16: 1.48, 24: 1.39,
    32: 1.32, 48: 1.38, 56: 1.34, 64: 1.38,
}  # fmt: skip


@figure("ch21-cycle")
def cycle() -> Fig:
    """The reader sees five guesses, three kept, one replaced and one thrown away."""
    fig = Fig(900, 436)
    words = ["بسته", "شما", "فردا", "به", "دست"]
    right, w = 690, 104
    for y, label in ((60, "حدس"), (180, "بررسی"), (300, "نتیجه")):
        fig.text(860, y + 28, label, 24, "gray", 700, "right")
    fig.cells(right, 60, words, "teal", w, 56, 12)
    marks = ["قبول", "قبول", "قبول", "رد", ""]
    colors = ["teal", "teal", "teal", "red", "gray"]
    centers = fig.cells(right, 180, marks, colors, w, 56, 12)
    fig.rect(centers[4] - w / 2, 180, w, 56, "gray", r=6, hatch=True)
    for center in centers:
        fig.arrow(center, 122, center, 174, "gray", 2)
    kept = ["بسته", "شما", "فردا", "می‌رسه"]
    fig.cells(right, 300, kept, ["teal"] * 3 + ["main"], w, 56, 12)
    for center in centers[:4]:
        fig.arrow(center, 242, center, 294, "gray", 2)
    fig.text(centers[4], 270, "دور ریخته", 22, "gray", 600)
    fig.brace(
        centers[3] - w / 2, centers[0] + w / 2, 366, "چهار توکن با یک گذر مدل اصلی"
    )
    return fig


@figure("ch21-acceptance")
def acceptance() -> Fig:
    """The reader sees that the accepted part is the common area of p and q."""
    data = results.load("ch21_speculative_decoding")["exact"]
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 80, 560, 370, (0.4, 6.6), (0, 0.55))
    ax.frame([], [0, 0.1, 0.2, 0.3, 0.4, 0.5], "توکن بعدی", "احتمال")
    for i, (p, q) in enumerate(zip(data["p"], data["q"], strict=True), 1):
        common = min(p, q)
        ax.bar(i, common, 0.62, "teal", base=0)
        left, right = ax.px(i - 0.31), ax.px(i + 0.31)
        top, low = ax.py(max(p, q)), ax.py(common)
        color = "blue" if p > q else "red"
        fig.rect(left, top, right - left, low - top, color, r=0, hatch=q > p)
        fig.text(ax.px(i), ax.y + ax.h + 26, fa(i - 1), 22, "gray")  # from 0
    notes = (
        ("جایگزین از اینجا", "blue"),
        ("سهم مشترک: قبول", "teal"),
        ("حدس اضافه: رد", "red"),
    )
    for row, (label, color) in enumerate(notes):
        y = 150 + row * 56
        fig.rect(
            852,
            y - 11,
            22,
            22,
            color,
            COLORS[color][0] if row == 1 else None,
            r=4,
            hatch=color == "red",
        )
        fig.text(842, y, label, 22, color, 600, "right")
    return fig


@figure("ch21-batch")
def batch() -> Fig:
    """The reader sees that load removes the gain with short context, not with long."""
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 80, 600, 370, (1, 512), (0, 2.4), xlog=True)
    ax.frame(
        [1, 4, 16, 64, 256],
        [0, 0.5, 1, 1.5, 2],
        "تعداد درخواست هم‌زمان",
        "شتاب نسبت به Decode ساده",
    )
    y = ax.py(1)
    fig.line(ax.x, y, ax.x + ax.w, y, "red", 2.5, "8 7")
    fig.text(ax.x + 12, y + 24, "زیر این خط ضرره", 22, "red", 600, "left")
    batches = [2 ** (i / 4) for i in range(35)]
    lines = (
        (1_100, 0.7, "پذیرش ۰٫۷", "blue"),
        (1_100, 0.5, "پذیرش ۰٫۵", "teal"),
        (8_192, 0.7, "سند بلند، پذیرش ۰٫۷", "amber"),
    )
    for context, accept, name, color in lines:
        fits = [b for b in batches if b <= max_sequences(REF_8B, H100, context)]
        gains = [speedup_at(b, context, accept, 4) for b in fits]
        ax.plot(fits, gains, color, dash=DASH[color])
        if color == "amber":
            fig.text(ax.px(5), ax.py(gains[-1]) - 6, name, 22, color, 700, halo=True)
            fig.dot(ax.px(fits[-1]), ax.py(gains[-1]), 7, color)
        else:
            ax.end_label(gains[-1], name, color)
    for count, gain in EAGLE_3.items():
        fig.dot(ax.px(count), ax.py(gain), 5, "gray", hollow=True)
    fig.text(ax.px(2.2), ax.py(1.66), "EAGLE-3", 22, "gray", 700, halo=True)
    return fig


@figure("ch21-speedup")
def speedup_plot() -> Fig:
    """The reader sees that the best draft length grows with the acceptance rate."""
    cost = 0.1
    fig = Fig(900, 540)
    ax = Axes(fig, 80, 80, 640, 350, (0, 12), (0, 4))
    ax.frame(
        range(0, 13, 2), range(5), "تعداد حدس در هر دور (k)", "شتاب نسبت به Decode ساده"
    )
    y = ax.py(1)
    fig.line(ax.x, y, ax.x + ax.w, y, "red", 2.5, "8 7")
    fig.text(ax.x + 12, y + 24, "زیر این خط ضرره", 22, "red", 600, "left")
    lengths = range(13)
    for accept, color in ((0.9, "main"), (0.7, "teal"), (0.5, "amber")):
        gains = [speedup(accept, cost, k) for k in lengths]
        ax.plot(lengths, gains, color, dash=DASH[color])
        best = max(lengths, key=gains.__getitem__)
        ax.point(best, gains[best], color=color)
        ax.end_label(gains[-1], f"پذیرش {fa(accept, 1)}", color)
    return fig
