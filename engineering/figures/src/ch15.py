from figlib import COLORS, DASH, INK, MIN_SIZE, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import RTX_4090
from llmeng.specs import GIB, REF_8B


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


@figure("ch15-lora-shapes")
def lora_shapes() -> Fig:
    """The reader sees that two thin strips replace an update of full size."""
    rank, side = 16, REF_8B.d_model
    fig = Fig(900, 430)
    size, top, strip, middle = 250, 90, 14, 215
    fig.rect(70, top, size, size, "gray", r=4)
    fig.text(195, middle - 18, "W ثابت", 26, "gray", 700)
    fig.text(195, middle + 24, f"{fa(side)}×{fa(side)}", 22, "gray")
    fig.text(385, middle, "+", 40, "gray", 700)
    fig.rect(470, top, strip, size, "teal", COLORS["teal"][0], r=2)
    fig.text(477, top + size + 28, "B", 26, "teal", 700)
    fig.text(477, top + size + 62, f"{fa(side)}×{fa(rank)}", 22, "gray")
    fig.text(535, middle, "×", 34, "gray", 700)
    fig.rect(580, middle - strip / 2, size, strip, "teal", COLORS["teal"][0], r=2)
    fig.text(705, middle + 36, "A", 26, "teal", 700)
    fig.text(705, middle + 70, f"{fa(rank)}×{fa(side)}", 22, "gray")
    fig.text(195, top - 36, f"{fa(side * side)} عدد", 24, "gray", 700)
    fig.text(650, top - 36, f"{fa(2 * rank * side)} عدد", 24, "teal", 700)
    return fig


@figure("ch15-rates")
def rates() -> Fig:
    """The reader sees that LoRA needs about ten times the rate of full tuning."""
    data = results.load("ch15_rates")
    counter = results.load("ch15_lora")["counter"]
    fig = Fig(900, 570)
    ax = Axes(fig, 90, 90, 640, 370, (7e-5, 1.5e-2), (0, 1.15), xlog=True)
    ticks = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    ax.frame(
        ticks,
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        "نرخ یادگیری",
        "Macro F1 روی تیکت‌های تازه",
        xfmt=lambda x: fa(f"{x:.4f}".rstrip("0")),
    )
    styles = {
        "full tuning": ("main", "همه وزن‌ها", 3e-4, 1.06),
        "LoRA r=16": ("teal", "LoRA رتبه ۱۶", 1.1e-3, 0.36),
    }
    for name, (color, *_) in styles.items():  # a band must not cover a line
        xs = [row[0] for row in data[name]]
        runs = [row[1] for row in data[name]]
        ax.band(xs, [min(r) for r in runs], [max(r) for r in runs], color)
    level = ax.py(counter)
    fig.line(ax.x, level, ax.x + ax.w, level, "gray", 2.5, "8 7")
    ax.end_label(counter, "شمارنده کلمه", "gray")
    for name, (color, label, x, y) in styles.items():
        xs = [row[0] for row in data[name]]
        means = [mean(row[1]) for row in data[name]]
        ax.plot(xs, means, color, dash=DASH[color], dots=True)
        fig.text(ax.px(x), ax.py(y), label, 24, color, 700, halo=True)
    return fig


@figure("ch15-memory")
def memory() -> Fig:
    """Only QLoRA stays below 24 GiB in this estimate for four tickets."""
    data, batch = results.load("ch15_memory"), 4
    rows = [
        ("full tuning, recompute", "همه وزن‌ها"),
        ("LoRA on BF16, recompute", "LoRA با پایه BF16"),
        ("QLoRA, recompute", "پایه چهاربیتی (QLoRA)"),
    ]
    fig = Fig(900, 480)
    weights = 2 * REF_8B.params / GIB  # the rest of a full tuning state is extra
    ax = Axes(fig, 24, 60, 780, 330, (0, 136), (0, 3))
    ax.frame(range(0, 121, 24), (), f"تخمین حافظه یک گام با دسته {fa(batch)} (GiB)")
    limit = ax.px(RTX_4090.memory_gib)
    for index, (key, name) in enumerate(rows):
        base, adapter, one = data[key]
        y, x = 82 + index * 108, ax.px(0)
        extra = max(0, base - weights)
        parts = [(base - extra, "main"), (extra + adapter, "gray")]
        parts += [(batch * one, "amber")]
        for value, color in parts:
            if value:
                width = ax.px(value) - ax.px(0)
                fill = COLORS[color][0]
                fig.rect(x, y + 26, max(3, width - 3), 46, color, fill, 4, 0)
                x += width
        total = base + adapter + batch * one
        x = max(x, limit)  # keep the label clear of the limit
        fig.text(x + 14, y + 49, fa(total, 1), 24, weight=700, align="left", halo=True)
        fig.text(ax.px(26), y + 4, name, 24, INK, 700, "left", halo=True)
    fig.line(limit, 50, limit, ax.y + ax.h, "red", 2.5, "8 7")
    fig.text(limit, 30, "RTX 4090", 22, "red", 700)
    legend = [("وزن پایه", "main"), ("وضعیت آموزش", "gray")]
    legend += [("مقدارهای میانی", "amber")]
    fig.legend(876, 218, legend)
    return fig


@figure("ch15-dial")
def dial() -> Fig:
    """The reader sees that the last quarter of the update adds only forgetting."""
    data = results.load("ch15_forgetting")
    fig = Fig(900, 600)
    ax = Axes(fig, 80, 90, 780, 390, (4.6, 7.6), (0, 1.2))
    ax.frame(
        [5, 5.5, 6, 6.5, 7, 7.5],
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        "Loss روی متن کتاب (بیشتر یعنی فراموشی بیشتر)",
        "Macro F1 تیکت",
    )
    places = {0.25: (-14, 0, "right"), 0.5: (-14, 4, "right")}
    for key, color in (("LoRA r=16", "teal"), ("full tuning", "main")):
        points = [(mean(books), mean(f1)) for _, f1, books in data[key]]
        ax.plot(*zip(*points, strict=True), color, dash=DASH[color], dots=True)
        for (strength, _, _), (x, y) in zip(data[key], points, strict=True):
            if color == "main" and strength:
                dx, dy, side = places.get(strength, (0, -28, "center"))
                label = f"{fa(round(100 * strength))} درصد"
                px, py = ax.px(x) + dx, ax.py(y) + dy
                fig.text(px, py, label, MIN_SIZE, color, 600, side, halo=True)
        _, f1, books = data[f"{key}, replay"][0]
        ax.point(mean(books), mean(f1), "", "amber")
    fig.text(ax.px(4.9), ax.py(0.09), "قبل از آموزش", 22, "gray", 600, "left")
    fig.text(ax.px(5.46), ax.py(0.6), "LoRA", 24, "teal", 700, "left", halo=True)
    fig.text(ax.px(5.08), ax.py(0.7), "همه وزن‌ها", 24, "main", 700, "right", halo=True)
    fig.text(ax.px(5.37), ax.py(1.08), "با مرور متن قدیمی", 22, "amber", 700)
    return fig
