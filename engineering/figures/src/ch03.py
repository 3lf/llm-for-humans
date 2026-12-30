import math

from ch03_numbers import BF16, E4M3, FORMATS, FP16, FP32, LINKS, FloatFormat, round_to
from ch03_transfer import predict
from figlib import DASH, GRID, INK, MIN_SIZE, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import weight_bytes
from llmeng.specs import GIB, KIB, MIB, REF_8B


@figure("ch03-bit-layout")
def bit_layout() -> Fig:
    """The reader sees which bits of 0.1 each smaller format gives up."""
    fig = Fig(900, 480)
    left, cell, height = 100, 24, 46
    for row, fmt in enumerate(FORMATS):
        y = 92 + row * 96
        sign, exponent, fraction = fmt.encode(0.1)
        parts = (
            (f"{sign}", "gray"),
            (f"{exponent:0{fmt.exponent}b}", "amber"),
            (f"{fraction:0{fmt.fraction}b}", "main"),
        )
        name = fmt.name.split()[0]
        fig.text(left - 14, y + height / 2, name, 24, INK, 700, "right")
        x = left
        for digits, color in parts:
            for digit in digits:
                fig.rect(x, y, cell, height, color, r=0, width=1.5)
                fig.text(x + cell / 2, y + height / 2, digit, 22, color, 600, mono=True)
                x += cell
            if row == 0:
                label = {"gray": "علامت", "amber": "توان", "main": "کسر"}[color]
                middle = x - len(digits) * cell / 2
                fig.text(middle, y - 34, label, 24, color, 700)
        if fmt is not FP32:
            value = fa(f"{round_to(fmt, 0.1):.7f}".rstrip("0"))
            fig.text(x + 24, y + height / 2, value, 24, INK, 600, "left")
    return fig


def relative_step(fmt: FloatFormat, value: float) -> float:
    """Largest distance to the next number, as a share of the value."""
    smallest = 2.0 ** (1 - fmt.bias)
    return 2.0**-fmt.fraction * max(1.0, smallest / value)


@figure("ch03-number-lines")
def number_lines() -> Fig:
    """The reader sees that BF16 reaches as far as FP32, with coarse steps."""
    fig = Fig(900, 600)
    ax = Axes(fig, 120, 90, 650, 400, (1e-9, 1e9), (3e-8, 1), True, True)
    ax.frame(
        [1e-9, 1e-6, 1e-3, 1, 1e3, 1e6, 1e9],
        [1e-7, 1e-5, 1e-3, 1e-1],
        "اندازه خود عدد",
        "پله تا عدد بعدی، نسبت به خود عدد",
        xfmt=power,
        yfmt=power,
    )
    rows = (
        (FP32, "gray", None, 1e9),
        (BF16, "main", None, 1e9),
        (FP16, "teal", DASH["teal"], 65_504),
        (E4M3, "amber", DASH["amber"], 448),
    )
    for fmt, color, dash, largest in rows:
        xs = [10 ** (i / 20) for i in range(-180, 181) if 10 ** (i / 20) <= largest]
        points = [(x, relative_step(fmt, x)) for x in [*xs, largest]]
        points = [(x, y) for x, y in points if y <= 1]
        ax.plot(*zip(*points, strict=True), color=color, dash=dash)
        if largest < 1e9:
            ax.point(largest, 2.0**-fmt.fraction, "", color)
        else:
            ax.end_label(2.0**-fmt.fraction, fmt.name, color)
    x, y = ax.px(65_504), ax.py(2.0**-10)
    fig.text(x + 16, y, f"FP16\n{fa(65_504)}", 22, "teal", 700, "left", halo=True)
    x, y = ax.px(448), ax.py(2.0**-3)
    fig.text(x + 16, y, f"FP8: {fa(448)}", 22, "amber", 700, "left", halo=True)
    return fig


def power(value: float) -> str:
    """10⁻⁶ with Persian digits is hard to read: use the usual notation."""
    exponent = round(math.log10(value))
    digits = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return "1" if exponent == 0 else f"10{digits}"


@figure("ch03-transfer")
def transfer() -> Fig:
    """The reader sees that small copies cost the same and large ones do not."""
    data = results.load("ch03_transfer")
    sizes, times = data["sizes"], [t * 1e6 for t in data["times"]]
    fig = Fig(900, 590)
    limits = ((700, 2 * GIB), (min(times) / 2.5, max(times) * 2.5))
    ax = Axes(fig, 120, 90, 740, 390, *limits, True, True)
    names = {KIB: "۱ KiB", 32 * KIB: "۳۲ KiB", MIB: "۱ MiB", 32 * MIB: "۳۲ MiB"}
    names[GIB] = "۱ GiB"
    ticks = [t for t in (10, 100, 1_000, 10_000, 100_000) if t < limits[1][1]]
    ticks = [t for t in ticks if t > limits[1][0]]
    ax.frame(list(names), ticks, "اندازه پیام", "زمان یک کپی (میکروثانیه)", names.get)
    fine = [2 ** (10 + i / 4) for i in range(81)]
    start, bandwidth = data["start"], data["bandwidth"]
    line = [predict(s, start, bandwidth) * 1e6 for s in fine]
    ax.plot(fine, line, "gray", 3, "10 8")
    for size, micros in zip(sizes, times, strict=True):
        ax.point(size, micros)
    y = ax.py(start * 1e6)
    fig.text(ax.px(24 * KIB), y - 34, "فقط زمان شروع", 24, "amber", 700, halo=True)
    x, y = ax.px(64 * MIB), ax.py(predict(64 * MIB, start, bandwidth) * 1e6)
    fig.text(x - 26, y - 22, "بایت تقسیم بر پهنای باند", 24, "main", 700, "right")
    return fig


@figure("ch03-distances")
def distances() -> Fig:
    """The reader sees that each road away from the chip is several times slower."""
    fig = Fig(900, 470)
    ax = Axes(fig, 60, 40, 560, 330, (2, 5_000), (0, 5), xlog=True)
    ax.frame([10, 100, 1_000], (), "زمان خوندن وزن‌های مدل 8B (میلی‌ثانیه)")
    labels = ("حافظه HBM", "لینک NVLink", "گذرگاه PCIe 5", "شبکه ۴۰۰ Gb/s", "دیسک SSD")
    for row, (label, bandwidth) in enumerate(zip(labels, LINKS.values(), strict=True)):
        y = ax.py(4.5 - row)
        millis = 1e3 * weight_bytes(REF_8B) / bandwidth
        color = "main" if row == 0 else "gray"
        fig.line(ax.x, y, ax.x + ax.w, y, GRID, 1.5)
        fig.dot(ax.px(millis), y, 9, color)
        value = fa(round(millis))
        fig.text(ax.px(millis), y - 26, value, MIN_SIZE, color, 700, halo=True)
        fig.text(880, y, label, 24, color, 700, "right")
    return fig
