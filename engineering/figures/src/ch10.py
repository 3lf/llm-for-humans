import math

from ch10_mixture_of_experts import coverage
from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results


@figure("ch10-router")
def router() -> Fig:
    """The reader sees that all eight experts stay in memory, but two of them work."""
    fig = Fig(900, 430)
    first = math.exp(1.2) / (math.exp(1.2) + math.exp(0.4))  # scores of the text
    chosen = {2: fa(first, 1), 5: fa(1 - first, 1)}
    fig.box(730, 150, 140, 70, "توکن", color="gray")
    fig.box(540, 150, 130, 70, "مسیریاب", color="amber")
    fig.arrow(728, 185, 674, 185)
    for i in range(8):
        y = 20 + i * 46
        color = "blue" if i in chosen else "gray"
        fig.rect(260, y, 170, 38, color, r=6)
        fig.text(345, y + 19, f"متخصص {fa(i + 1)}", 22, color, 700)
        if i in chosen:
            fig.arrow(538, 185, 436, y + 19, "blue", 3)
            below = i > 3
            fig.arrow(258, y + 19, 114, 200 if below else 170, "blue", 3)
            fig.text(184, 272 if below else 98, chosen[i], 24, "blue", 700)
    fig.box(20, 150, 90, 70, "جمع", color="blue")
    fig.text(345, 408, "همه توی حافظه", 22, "gray", 600)
    return fig


@figure("ch10-facts")
def facts() -> Fig:
    """The reader sees that the MoE keeps almost as much as the large dense layer."""
    data = results.load("ch10_facts")
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 90, 560, 360, (1_500, 8_500), (0, 105))
    ax.frame(
        data["facts"],
        [0, 25, 50, 75, 100],
        "تعداد سوالی که باید حفظ کنه",
        "درصد جواب درست",
    )
    looks = (
        ("dense, width 128", "gray", "چگال بزرگ"),
        ("MoE, 2 of 8 x 16", "teal", "مدل MoE"),
        ("dense, width 32", "blue", "چگال کوچیک"),
    )
    for name, color, label in looks:
        runs = [[100 * v for v in row] for row in data["share"][name]]
        means = [sum(row) / len(row) for row in runs]
        lows, highs = [min(r) for r in runs], [max(r) for r in runs]
        ax.band(data["facts"], lows, highs, color)
        ax.plot(data["facts"], means, color, dash=DASH.get(color), dots=True)
        nudge = {"gray": 1.5, "teal": -1.5}.get(color, 0)
        ax.end_label(means[-1] + nudge, label, color)
    return fig


@figure("ch10-balance")
def balance() -> Fig:
    """The reader sees one expert with most of the work, and then an even load."""
    loads = results.load("ch10_router")["loads"]
    fig = Fig(900, 520)
    panels = (("none", "بدون توازن", "red", 500), ("bias", "با بایاس", "teal", 70))
    high = max(max(max(layer) for layer in loads[m]) for m, *_ in panels)
    for method, name, color, x in panels:
        layer = max(loads[method], key=max)
        ax = Axes(fig, x, 140, 360, 270, (0.3, 8.7), (0, math.ceil(high)))
        ax.frame(
            range(1, 9),
            range(0, math.ceil(high) + 1),
            "متخصص‌ها، از پربار به کم‌بار",
            "بار، چند برابر سهم برابر",
        )
        fig.text(x + 180, 36, name, 24, color, 700)
        for i, value in enumerate(sorted(layer, reverse=True), 1):
            ax.bar(i, value, 0.7, color)
        y = ax.py(1)
        fig.line(ax.x, y, ax.x + ax.w, y, "gray", 2.5, "8 7")
        fig.text(ax.x + ax.w, y - 20, "سهم برابر", 22, "gray", 600, "right", halo=True)
    return fig


@figure("ch10-coverage")
def expert_coverage() -> Fig:
    """The reader sees that a batch of 32 already reads most of the experts."""
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 90, 760, 370, (1, 512), (0, 105), xlog=True)
    ax.frame(
        [1, 4, 16, 64, 256],
        [0, 25, 50, 75, 100],
        "تعداد توکن توی یک گام",
        "درصد متخصص‌هایی که خونده می‌شن",
    )
    tokens = [2 ** (i / 6) for i in range(55)]
    for experts, top_k, color, place in ((64, 8, "blue", 5), (256, 8, "amber", 20)):
        ys = [100 * coverage(experts, top_k, n) for n in tokens]
        ax.plot(tokens, ys, color, dash=DASH[color])
        label = f"{fa(top_k)} از {fa(experts)}"
        px, py = ax.px(place), ax.py(100 * coverage(experts, top_k, place))
        side = (-14, -16, "right") if color == "blue" else (16, 18, "left")
        fig.text(px + side[0], py + side[1], label, 24, color, 700, side[2], halo=True)
    return fig
