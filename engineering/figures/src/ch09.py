import math

from ch09_needle import LENGTHS as NOLIMA_LENGTHS
from ch09_needle import NOLIMA
from ch09_position_long_context import frequencies, interpolate, ntk, wavelengths, yarn
from figlib import DASH, FAINT, INK, MIN_SIZE, RAMP, Axes, Fig, fa, figure


@figure("ch09-clock")
def clock() -> Fig:
    """The reader sees that both hands turn, and the angle between them stays."""
    fig = Fig(900, 390)
    speed, radius = 0.5, 118
    content = {"main": -1.1, "amber": -0.5}  # angle of the vector before rotation
    for cx, places in (
        (680, {"main": 5, "amber": 3}),
        (220, {"main": 12, "amber": 10}),
    ):
        cy = 165
        fig.dot(cx, cy, radius, FAINT, hollow=True)
        tips = {}
        for color, place in places.items():
            angle = content[color] + speed * place
            tips[color] = angle
            x, y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
            fig.arrow(cx, cy, x, y, color, 5)
        low, high = sorted(tips.values())
        arc = [low + (high - low) * i / 20 for i in range(21)]
        points = [(cx + 48 * math.cos(a), cy + 48 * math.sin(a)) for a in arc]
        fig.path(points, "teal", 6)
        fig.dot(cx, cy, 7, INK)
        fig.text(cx, 318, f"Query در جای {fa(places['main'])}", 22, "main", 700)
        fig.text(cx, 354, f"Key در جای {fa(places['amber'])}", 22, "amber", 700)
    fig.arrow(505, 165, 395, 165, "gray", 3)
    fig.text(450, 128, "هفت جا جلوتر", 22, "gray")
    return fig


@figure("ch09-frequencies")
def speeds() -> Fig:
    """The reader sees that the first pairs flicker and the last ones hardly move."""
    fig = Fig(900, 396)
    freq = frequencies(128)
    pairs, positions = (0, 8, 16, 24, 32, 63), 48
    left, top, cell, height = 40, 60, 14, 38
    for row, pair in enumerate(pairs):
        y = top + row * (height + 4)
        for t in range(positions):
            level = (1 + math.cos(freq[pair].item() * t)) / 2
            color = RAMP[round(level * (len(RAMP) - 1))]
            fig.rect(left + t * cell, y, cell, height, color, color, 0, 0.5)
        turn = wavelengths(freq)[pair].item()
        name = f"{fa(turn, 1)}" if turn < 100 else fa(round(turn))
        fig.text(left + positions * cell + 14, y + height / 2, name, 22, align="left")
    fig.text(
        left + positions * cell + 14, 28, "توکن در هر دور", 22, "gray", align="left"
    )
    bottom = top + len(pairs) * (height + 4) + 14
    for t in (0, 12, 24, 36, 47):
        fig.text(left + (t + 0.5) * cell, bottom + 8, fa(t), 22, "gray")
    fig.text(left + positions * cell / 2, bottom + 44, "جای توکن", 22, weight=600)
    return fig


@figure("ch09-extension")
def extension() -> Fig:
    """The reader sees that YaRN keeps the fast pairs and slows only the others."""
    fig = Fig(900, 570)
    trained, factor = 4_096, 8
    freq = frequencies(128)
    ax = Axes(fig, 70, 90, 650, 370, (0, 63), (0, 8.6))
    ax.frame(
        [0, 16, 32, 48, 63],
        [0, 1, 2, 4, 6, 8],
        "شماره جفت، از تند به کند",
        "چند برابر کندتر از مدل اصلی",
    )
    curves = (
        ("مدل اصلی", freq, "gray"),
        ("درون‌یابی", interpolate(freq, factor), "main"),
        ("NTK", ntk(freq, factor), "amber"),
        ("YaRN", yarn(freq, factor, trained), "teal"),
    )
    for name, speed, color in curves:
        slower = (freq / speed).tolist()
        width = 5 if name == "YaRN" else 3.5
        ax.plot(range(64), slower, color, width, DASH.get(color))
        if name == "YaRN":
            same = sum(value < 1.001 for value in slower)
            full = sum(value > factor - 0.001 for value in slower)
    fig.text(ax.x + ax.w + 14, ax.py(8), "درون‌یابی", 22, "main", 700, "left")
    fig.text(ax.x + ax.w + 14, ax.py(1), "مدل اصلی", 22, "gray", 700, "left")
    fig.text(ax.px(33), ax.py(6), "YaRN", 24, "teal", 700, "right", halo=True)
    fig.text(ax.px(52), ax.py(4.6), "NTK", 24, "amber", 700, "left", halo=True)
    kept, slowed = ax.px((same - 1) / 2), ax.px(63 - (full - 1) / 2)
    fig.text(kept, ax.py(0.45), f"{fa(same)} جفت دست‌نخورده", 22, "teal", 600)
    fig.text(
        slowed,
        ax.py(8) - 26,
        f"{fa(full)} جفت، {fa(factor)} برابر کند",
        22,
        "teal",
        600,
    )
    return fig


@figure("ch09-effective")
def effective() -> Fig:
    """The reader sees that scores fall long before the advertised window ends."""
    fig = Fig(900, 600)
    ax = Axes(fig, 90, 90, 600, 390, (1, 128), (0, 100), xlog=True)
    ax.frame(
        [1, 2, 4, 8, 16, 32, 64, 128],
        range(0, 101, 20),
        "طول متن (هزار توکن)",
        "جواب درست (درصد)",
    )
    colors = ("main", "gray", "amber", "red")
    for (name, (_, scores)), color in zip(NOLIMA.items(), colors, strict=True):
        lengths = NOLIMA_LENGTHS[: len(scores)]
        ax.plot(lengths, scores, color, 3.5, DASH.get(color), dots=True)
        x, y = ax.px(lengths[-1]), ax.py(scores[-1])
        fig.text(x + 14, y, name, MIN_SIZE, color, 700, "left", halo=True)
    return fig
