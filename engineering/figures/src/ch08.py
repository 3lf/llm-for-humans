import torch

from ch08_attention_variants import DESIGNS, top_k_mask, window_mask
from figlib import COLORS, DASH, FAINT, MIN_SIZE, PAPER, Axes, Fig, fa, figure
from llmeng import results
from llmeng.specs import GIB


@figure("ch08-sharing")
def sharing() -> Fig:
    """The reader sees that the Query row stays and only the KV row gets shorter."""
    fig = Fig(900, 330)
    width, dot_gap = 240, 30
    # The starting design is on the right.
    for left, kv_heads, name in ((630, 8, "MHA"), (330, 4, "GQA"), (30, 1, "MQA")):
        middle, group = left + width / 2 - 10, 8 // kv_heads
        centers = [left + 5 + i * dot_gap for i in range(8)]
        fig.text(middle, 36, name, 26, weight=700)
        fig.text(middle, 80, "۸ سر Query", MIN_SIZE, "main", 600)
        for j in range(kv_heads):
            members = centers[j * group : (j + 1) * group]
            center = sum(members) / group
            fig.rect(center - 11, 220, 22, 46, "amber", COLORS["amber"][0], r=4)
            for x in members:
                fig.line(x, 118, center, 218, "gray", 2)
                fig.dot(x, 118, 10, "main")
        fig.text(middle, 300, f"{fa(kv_heads)} سر KV", MIN_SIZE, "amber", 700)
    return fig


@figure("ch08-kv-growth")
def kv_growth() -> Fig:
    """The reader sees that only the window mix bends away from a straight line."""
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 620, 390, (512, 131_072), (0.01, 100), True, True)
    ax.frame(
        [1_024, 8_192, 65_536],
        [0.01, 0.1, 1, 10, 100],
        "طول متن (توکن)",
        "حافظه KV یک متن (GiB)",
    )
    lengths = [512 * 2 ** (i / 4) for i in range(33)]
    names = {
        "MHA, 32 KV heads": ("MHA", "gray", None, 1),
        "GQA, 8 KV heads": ("GQA-8", "main", None, 1),
        "GQA, 5:1 window": ("ترکیب پنجره", "amber", DASH["amber"], 0.85),
        "MLA, 512 + 64": ("MLA", "teal", DASH["teal"], 1.15),
    }
    for key, (label, color, dash, nudge) in names.items():
        ys = [DESIGNS[key].bytes_at(t) / GIB for t in lengths]
        ax.plot(lengths, ys, color, width=4, dash=dash)
        ax.end_label(ys[-1] * nudge, label, color)
    return fig


@figure("ch08-quality")
def quality() -> Fig:
    """The reader sees that one KV head loses answers and four lose almost none."""
    rows = results.load("ch08_recall")["rows"]
    fig = Fig(900, 590)
    ax = Axes(fig, 90, 90, 640, 380, (6, 85), (60, 102), xlog=True)
    ax.frame(
        [8, 16, 32, 64],
        range(60, 101, 10),
        "عددی که برای هر توکن می‌مونه",
        "جواب درست (درصد)",
    )
    families = (
        ("main", "GQA", [row for row in rows if "MLA" not in row[0]], 1),
        ("teal", "MLA", [row for row in rows if "MLA" in row[0]], 1.04),
    )
    for color, name, points, shift in families:
        points = sorted(points, key=lambda row: row[1])
        xs = [row[1] * shift for row in points]  # the shift keeps the ranges apart
        ax.plot(xs, [100 * row[2] for row in points], color, 3, DASH[color])
        for x, (label, _, middle, low, high) in zip(xs, points, strict=True):
            px = ax.px(x)
            fig.line(px, ax.py(100 * low), px, ax.py(100 * high), color, 6)
            ax.point(x, 100 * middle, "", color)
            if label in ("MHA", "MQA"):
                fig.text(
                    px + 16, ax.py(100 * middle) + 26, label, 22, color, 700, "left"
                )
        first = points[0]
        if name == "MLA":
            y = ax.py(100 * first[2]) - 24
            fig.text(ax.px(xs[0]), y - 6, name, 24, color, 700, halo=True)
        else:
            fig.text(ax.px(13), ax.py(81), name, 24, color, 700, halo=True)
    return fig


@figure("ch08-masks")
def masks() -> Fig:
    """The reader sees which old tokens a new token reads in three designs."""
    fig = Fig(900, 400)
    time, cell = 9, 28
    scores = torch.randn(time, time, generator=torch.Generator().manual_seed(5))
    panels = (
        (618, window_mask(time, time), "کامل", "همه گذشته"),
        (324, window_mask(time, 3), "پنجره", "سه توکن آخر"),
        (30, top_k_mask(scores, 3), "تنک", "سه توکن مرتبط"),
    )
    for left, mask, title, note in panels:
        for i in range(time):
            for j in range(i + 1):
                color = COLORS["main"][0] if mask[i, j] else PAPER
                fig.rect(left + j * cell, 90 + i * cell, cell, cell, FAINT, color, 3, 1)
        middle = left + time * cell / 2
        fig.text(middle, 36, title, 26, weight=700)
        fig.text(middle, 90 + time * cell + 30, note, MIN_SIZE, "gray")
    return fig
