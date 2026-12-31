from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import checkpoint_gib
from llmeng.specs import GIB, REF_8B

SCALE = (-1, 0, 1)  # the numbers below the last line of the outlier figure


@figure("ch19-outlier")
def outlier() -> Fig:
    """The reader sees that one large weight leaves only three levels for the rest."""
    data = results.load("ch19_quantization")["eight"]
    fig = Fig(900, 470)
    left, right, limit = 60, 840, 1.15

    def px(value: float) -> float:
        return left + (value + limit) / (2 * limit) * (right - left)

    rows = (
        ("normal", 130, "بدون عدد پرت", "main"),
        ("outlier", 335, "با یه وزن ۷٫۵", "red"),
    )
    for name, y, title, color in rows:
        step, weights = data[name]["step"], data[name]["weights"]
        levels = [k * step for k in range(-7, 8) if abs(k * step) <= limit]
        fig.line(left, y + 60, right, y + 60, "gray", 2)
        for value in SCALE if name == "outlier" else ():
            fig.line(px(value), y + 60, px(value), y + 86, "gray", 2)
        for level in levels:
            fig.line(px(level), y + 42, px(level), y + 78, color, 4)
        for weight in weights:
            if abs(weight) > limit:
                continue
            level = round(weight / step) * step
            fig.arrow(px(weight), y - 16, px(level), y + 38, "gray", 2)
            fig.dot(px(weight), y - 22, 8, "main")
        head = f"{title}: فاصله پله‌ها {fa(step, 2)}"
        fig.text(right, y - 74, head, 24, color, 700, "right")
    for value in SCALE:
        fig.text(px(value), 440, fa(value), 22, "gray")
    return fig


@figure("ch19-loss-bits")
def loss_bits() -> Fig:
    """The reader sees that the damage starts below 4 bits and small groups delay it."""
    data = results.load("ch19_quantization")
    bits, runs = data["bits"], data["rises"]  # runs: [seed][bits][method]
    fig = Fig(900, 590)
    ax = Axes(fig, 80, 80, 560, 390, (8, 2), (0, 1.5))
    ticks = [0, 0.5, 1, 1.5]
    ax.frame(bits, ticks, "بیت برای هر وزن", "افزایش Loss نخودی")
    lines = (
        (0, "یه مقیاس برای کل", "red", 0),
        (1, "هر سطر یه مقیاس", "amber", 0),
        (2, "هر ۳۲ وزن یه مقیاس", "main", 0.05),
        (3, "همون، با GPTQ", "teal", -0.05),
    )
    for method, name, color, nudge in lines:
        columns = [[run[i][method] for run in runs] for i in range(len(bits))]
        ax.band(bits, [min(c) for c in columns], [max(c) for c in columns], color)
        means = [sum(c) / len(c) for c in columns]
        ax.plot(bits, means, color, dash=DASH[color], dots=True)
        ax.end_label(means[-1] + nudge, name, color)
    return fig


@figure("ch19-real-size")
def real_size() -> Fig:
    """The reader sees that the tables keep an INT4 file far above 3.7 GiB."""
    fig = Fig(900, 440)
    x, width, total = 40, 640, 15.5
    paper = REF_8B.params / 2 / GIB
    tables = 2 * REF_8B.vocab * REF_8B.d_model * 2 / GIB
    bars = [("BF16", [tables, REF_8B.params * 2 / GIB - tables, 0])]
    for bits, group in ((8, 128), (4, 32)):
        name = f"INT{bits}، گروه {fa(group)}"
        bars.append((name, list(checkpoint_gib(REF_8B, bits, group).values())))
    for i, (name, (table, codes, scales)) in enumerate(bars):
        y = 30 + i * 90
        parts = [(table, "gray", ""), (codes, "main", ""), (scales, "amber", "")]
        end = fig.stack(x, y, width, 58, [p for p in parts if p[0]], total)
        size = fa(table + codes + scales, 1)
        fig.text(end + 14, y + 29, f"{size} GiB", 24, "gray", 700, "left")
        fig.text(870, y + 29, name, 24, "main", 700, "right")
    y = 30 + 3 * 90
    end = x + width * paper / total
    fig.rect(x, y, end - x, 58, "gray", "none", 3, 2, dash="8 6")
    fig.text(end + 14, y + 29, f"{fa(paper, 1)} GiB", 24, "gray", 700, "left")
    fig.text(870, y + 29, "چهار بیت روی کاغذ", 24, "gray", 700, "right")
    for right, label, color in (
        (860, "دو جدول توکن (BF16)", "gray"),
        (560, "وزن لایه‌ها", "main"),
        (340, "مقیاس‌ها", "amber"),
    ):
        fig.legend(right, 400, [(label, color)])
    return fig


@figure("ch19-formats")
def formats() -> Fig:
    """The reader sees that a large value hurts its neighbours less in NVFP4."""
    data = results.load("ch19_formats")
    rows = [row for row in data["sweep"] if row[0]]
    fig = Fig(900, 570)
    ax = Axes(fig, 90, 80, 660, 370, (5.5, 47), (0, 1.05), xlog=True)
    centers = [row[0] * 2**0.5 for row in rows]
    ax.frame(
        centers,
        [0, 0.25, 0.5, 0.75, 1],
        "بزرگی عدد پرت (برحسب انحراف معیار بقیه)",
        "خطای عددهای معمولی",
        xfmt=lambda value: fa(round(value)),
    )
    looks = {
        "INT4": ("gray", None),
        "MXFP4": ("main", None),
        "NVFP4": ("teal", DASH["teal"]),
        "NF4": ("amber", DASH["amber"]),
    }
    for column, name in enumerate(data["formats"], 1):
        color, dash = looks[name]
        ys = [row[column] for row in rows]
        ax.plot(centers, ys, color, dash=dash, dots=True)
        ax.end_label(ys[-1], name, color)
    return fig
