from ch13_packing import WINDOW
from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results


@figure("ch13-spike")
def spike() -> Fig:
    """The reader sees one step with a gradient 40 times larger, and a run that
    loses time after it, while the run cut at norm 5 follows it up to that step."""
    data = results.load("ch13_pretraining_recipe")
    plain, cut = data["seed2"], data["seed2_cut"]
    steps = list(range(len(plain)))
    fig = Fig(900, 760)
    top = Axes(fig, 80, 70, 640, 300, (0, 120), (4.5, 8))
    top.frame((), (5, 6, 7, 8), "", "خطای آموزش (loss)")
    top.plot(steps, [row[0] for row in plain], "main", 2.5)
    top.plot(steps, [row[0] for row in cut], "teal", 2.5, DASH["teal"])
    top.end_label(plain[-1][0] + 0.12, "بدون سقف", "main")
    top.end_label(cut[-1][0] - 0.18, "سقف ۵", "teal")
    low = Axes(fig, 80, 450, 640, 220, (0, 120), (0.1, 40), ylog=True)
    low.frame(range(0, 121, 20), (0.1, 1, 10), "گام آموزش", "اندازه گرادیان")
    low.plot(steps, [row[1] for row in plain], "main", 2.5)
    peak = max(steps, key=lambda s: plain[s][1])
    label = f"گام {fa(peak)}: {fa(plain[peak][1], 1)}"
    low.point(peak, plain[peak][1], label, "amber", 16, 4)
    fig.line(low.px(peak), top.py(8), low.px(peak), low.py(0.1), "amber", 2, "6 6")
    return fig


@figure("ch13-collapse")
def collapse() -> Fig:
    """The reader sees the attention scores grow a hundred times with the high
    rate, and stay small when every Query and Key is normalized."""
    traces = results.load("ch13_qknorm")["traces"]
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 80, 600, 380, (0, 120), (0.3, 3_000), ylog=True)
    ax.frame(
        range(0, 121, 30), (1, 10, 100, 1_000), "گام آموزش", "بیشترین قدرمطلق امتیاز"
    )
    lines = [
        ("1e-2", "red", "نرخ ۰٫۰۱"),
        ("1e-3", "gray", "نرخ ۰٫۰۰۱"),
        ("1e-2 QK-norm", "teal", "نرخ ۰٫۰۱ با\nQK-norm"),
    ]
    for key, color, name in lines:
        steps = [s for s, _, _ in traces[key]]
        sizes = [big for _, big, _ in traces[key]]
        ax.plot(steps, sizes, color, 3.5, DASH.get(color))
        shift = {"gray": -30, "teal": 14, "red": 0}[color]
        fig.text(
            ax.x + ax.w + 12, ax.py(sizes[-1]) + shift, name, 22, color, 700, "left"
        )
    return fig


def failure_panel(fig: Fig, x: float, y: float, healthy, broken, label: str, start=0):
    """One small plot: the healthy run in gray, one broken run in color."""
    ax = Axes(fig, x, y, 330, 190, (0, 150), (4, 8))
    ax.frame((0, 50, 100, 150), (4, 6, 8))
    ax.plot(range(len(healthy)), healthy, "gray", 2)
    points = [(start + i, v) for i, v in enumerate(broken) if v is not None]
    ax.plot([p[0] for p in points], [p[1] for p in points], "red", 2.5, DASH["red"])
    fig.text(x + 330, y - 26, label, 24, "red", 700, "right")
    return ax


@figure("ch13-failures")
def failures() -> Fig:
    """The reader sees that four bugs leave four different shapes in the log."""
    data = results.load("ch13_failures")
    healthy, saved = data["healthy"], data["saved"]
    fig = Fig(900, 680)
    failure_panel(fig, 500, 70, healthy, data["high"], "نرخ ۳۰ برابر (B)")
    ax = failure_panel(fig, 70, 70, healthy, data["empty"], "بدون هدف معتبر (C2)")
    last = max(i for i, v in enumerate(data["empty"]) if v is not None)
    ax.point(last + 1, 7.0, "NaN", "red", 0, -30, "center")
    failure_panel(fig, 500, 400, healthy, data["short"], "نرخ زودتر صفر شده (D)")
    failure_panel(fig, 70, 400, healthy, data["bare"], "ادامه بدون وضعیت Adam", saved)
    axes = "خاکستری: اجرای سالم؛ افقی: گام آموزش؛ عمودی: خطای آموزش"
    fig.text(450, 650, axes, 22, "gray")
    return fig


@figure("ch13-packing")
def packing() -> Fig:
    """The reader sees that padding leaves most of each window empty, while
    packing fills every window with several paragraphs."""
    data = results.load("ch13_packing")
    # From here on, the paragraphs look like all of them: four fill 13.5% of their
    # windows, and a packed window holds about seven.
    lengths, shares = data["lengths"][175:], data["shares"]
    window, rows, width, height = WINDOW, 4, 380, 46
    fig = Fig(900, 430)
    right, left = 860, 40
    for i in range(rows):
        y = 60 + i * (height + 18)
        used = width * min(lengths[i], window) / window
        fig.rect(right - width, y, width - used, height, "red", hatch=True, r=4)
        fig.rect(right - used, y, used, height, "main", r=4)
    stream = iter(lengths)  # the same four, and then the next ones
    colors = ("teal", "main")
    count = rest = 0
    for i in range(rows):
        y, free = 60 + i * (height + 18), window
        while free:
            if not rest:  # the next paragraph and its separator
                rest, count = next(stream) + 1, count + 1
            size = min(free, rest)  # a cut paragraph goes on in the next window
            free, rest = free - size, rest - size
            x, w = left + width * free / window, width * size / window
            fig.rect(x, y, w, height, colors[count % 2], r=4)
    bottom = 60 + rows * (height + 18) + 20
    share = fa(100 * shares["one paragraph per row"], 1)
    packed = "بسته‌بندی\nبدون توکن پرکننده"
    one = f"یک پاراگراف در هر پنجره\nمیانگین کل: {share} درصد متن"
    fig.text(right - width / 2, bottom + 20, one, 24, "red", 700)
    fig.text(left + width / 2, bottom + 20, packed, 24, "teal", 700)
    return fig
