from figlib import Axes, Fig, fa, figure
from llmeng import results


@figure("ch23-open-closed")
def open_closed() -> Fig:
    """The reader sees that both loads agree at p50 and differ 50 times at p99."""
    loops = results.load("ch23_benchmarking")["loops"]
    fig = Fig(900, 580)
    ax = Axes(fig, 110, 80, 590, 390, (0, 3), (20, 8_000), ylog=True)
    names = [f"p{level:g}" for level in loops["levels"]]
    ax.frame(
        range(4),
        [100, 1_000],
        "صدک",
        "زمان تا اولین توکن (میلی‌ثانیه)",
        xfmt=lambda i: names[i],
    )
    for key, label, color in (
        ("open", "بار باز", "red"),
        ("closed", "بار بسته", "main"),
    ):
        ax.plot(range(4), loops[key], color, dots=True)
        ax.end_label(loops[key][-1], label, color)
    for key, color, dy in (("open", "red", -26), ("closed", "main", 28)):
        value = loops[key][2]
        label = fa(value, 0)
        fig.text(ax.px(2) - 14, ax.py(value) + dy, label, 22, color, 600, halo=True)
    return fig


@figure("ch23-goodput")
def goodput() -> Fig:
    """The reader sees that total output still grows while good requests vanish."""
    rows = results.load("ch23_benchmarking")["curve"]
    rates = [row["rate"] for row in rows]
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 80, 660, 410, (0, 26), (0, 24))
    ax.frame(
        range(0, 27, 4),
        range(0, 25, 4),
        "درخواست تازه در ثانیه",
        "درخواست تموم‌شده در ثانیه",
    )
    ax.plot(rates, [row["finished"] for row in rows], "gray", dash="14 7", dots=True)
    ax.end_label(rows[-1]["finished"], "همه", "gray")
    ax.plot(rates, [row["goodput"] for row in rows], "teal", dots=True)
    ax.end_label(rows[-1]["goodput"] + 0.6, "Goodput", "teal")
    best = max(rows, key=lambda row: row["goodput"])
    label = f"اوج: {fa(best['goodput'], 1)}"
    fig.text(
        ax.px(best["rate"]) - 16,
        ax.py(best["goodput"]) - 34,
        label,
        22,
        "teal",
        700,
        "right",
        halo=True,
    )
    return fig


@figure("ch23-p99-error")
def p99_error() -> Fig:
    """The reader sees that a p99 from few requests can land almost anywhere."""
    p99 = results.load("ch23_benchmarking")["p99"]
    sizes = [row["requests"] for row in p99["rows"]]
    low, high = ([row[key] for row in p99["rows"]] for key in ("low", "high"))
    fig = Fig(900, 560)
    ax = Axes(fig, 100, 80, 740, 370, (sizes[0], sizes[-1]), (0, 500), xlog=True)
    ax.band(sizes, low, high, "main")
    ax.frame(
        sizes,
        range(0, 501, 100),
        "تعداد درخواست‌های هر آزمایش",
        "برآورد p99 (میلی‌ثانیه)",
    )
    ax.plot(sizes, low, "main", 2.5, dots=True)
    ax.plot(sizes, high, "main", 2.5, dots=True)
    ax.limit(p99["truth"], "", "amber")
    fig.text(
        ax.px(260),
        ax.py(p99["truth"]) - 22,
        f"عدد مرجع، {fa(p99['truth'], 0)} میلی‌ثانیه",
        22,
        "amber",
        700,
        "left",
        halo=True,
    )
    fig.text(
        ax.px(460),
        ax.py(72),
        "۹۰ درصد آزمایش‌ها\nتوی این نوار می‌افتن",
        22,
        "main",
        600,
        "left",
    )
    return fig
