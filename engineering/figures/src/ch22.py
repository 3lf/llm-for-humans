import re

from ch22_hardware import (
    DISCRETE,
    M4_PRO,
    PURCHASES,
    RTX_4090,
    UNIFIED,
    offload_ms,
)
from figlib import DASH, Axes, Fig, fa, figure
from llmeng import results
from llmeng.specs import GIB


@figure("ch22-devices")
def devices() -> Fig:
    """The reader sees that large memory and fast memory are two purchases."""
    fig = Fig(900, 640)
    ax = Axes(fig, 110, 90, 610, 440, (16, 900), (150, 45_000), True, True)
    ax.frame(
        [24, 48, 128, 288, 512],
        [273, 1_000, 3_350, 8_000, 19_200],
        "ظرفیت حافظه (GiB)",
        "پهنای باند (GB/s)",
    )
    for millis in (25, 100, 400):
        ends = []
        for gib in (16, 900):
            speed = gib * GIB / millis * 1e3 / 1e9
            speed = min(45_000, max(150, speed))
            ends.append((speed * 1e9 * millis / 1e3 / GIB, speed))
        ax.plot(*zip(*ends, strict=True), color="gray", width=2, dash="8 7")
        ax.end_label(ends[1][1], f"{fa(millis)} میلی‌ثانیه", "gray")
    places = {  # dx, dy, side
        "RTX 4090": (-2, 28, "left"),
        "RTX 5090": (0, -28, "center"),
        "H100 SXM": (16, 14, "left"),
        "H200 SXM": (16, 14, "left"),
        "B200 SXM": (-16, -14, "right"),
        "MI355X": (16, 10, "left"),
        "Rubin": (-16, -10, "right"),
        "DGX Spark": (16, 8, "left"),
        "M4 Pro 48": (-4, -24, "left"),
        "M5 Max 128": (0, -26, "center"),
        "M5 Ultra 512": (18, 30, "center"),
    }
    for group, color in ((DISCRETE, "blue"), (UNIFIED, "amber")):
        for device in group:
            dx, dy, side = places[device.name]
            x, y = ax.px(device.memory_gib), ax.py(device.bandwidth / 1e9)
            fig.dot(x, y, 8, color, hollow=color == "amber")
            name = (
                re.sub(r" SXM| \d+$", "", device.name)
                if "RTX" not in device.name
                else device.name
            )
            fig.text(x + dx, y + dy, name, 22, color, 700, side, halo=True)
    return fig


@figure("ch22-local-speed")
def local_speed() -> Fig:
    """The reader sees that the time of a step is a line in the bytes it reads."""
    data = results.load("ch22_local_speed")
    sizes = [s / 1e9 for s in data["sizes"]]
    steps = [s * 1e3 for s in data["steps"]]
    top = max(steps) * 1.25
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 90, 620, 360, (0, 4), (0, top))
    tick = 5 if top < 45 else 20
    ax.frame(
        range(5),
        range(0, int(top) + 1, tick),
        "وزنی که هر گام می‌خونه (GB)",
        "زمان یک گام Decode (میلی‌ثانیه)",
    )
    start, bandwidth = data["start"] * 1e3, data["bandwidth"] / 1e9
    ax.plot([0, 4], [start, start + 4e3 / bandwidth], "gray", 3, "10 8")
    datasheet = 4e3 / (M4_PRO.bandwidth / 1e9)
    ax.plot([0, 4], [0, datasheet], "red", 3, DASH["red"])
    for size, step in zip(sizes, steps, strict=True):
        ax.point(size, step)
    ax.end_label(start + 4e3 / bandwidth, "اندازه‌گیری ما", "main")
    ax.end_label(datasheet, "برگه مشخصات", "red")
    return fig


@figure("ch22-offload")
def offload() -> Fig:
    """The reader sees that a small part outside the card destroys the speed."""
    fig = Fig(900, 580)
    ax = Axes(fig, 90, 90, 610, 380, (10, 40), (0, 100))
    ax.frame(
        range(10, 41, 5),
        range(0, 101, 20),
        "حجم وزن‌ها (GiB)",
        "سقف سرعت یک کاربر (توکن در ثانیه)",
    )
    sizes = [10 + i / 5 for i in range(151)]
    for mode, name, color in (
        ("compute on CPU", "حساب روی CPU", "teal"),
        ("copy over PCIe", "کپی از PCIe", "red"),
    ):
        speed = [1e3 / offload_ms(s * GIB, RTX_4090, mode) for s in sizes]
        ax.plot(sizes, speed, color, dash=DASH[color])
        ax.end_label(speed[-1] + (3 if color == "teal" else -3), name, color)
    inside = [s for s in sizes if s <= 22]
    speed = [1e3 / offload_ms(s * GIB, RTX_4090, "copy over PCIe") for s in inside]
    ax.plot(inside, speed, "main", 5)
    x = ax.px(22)
    fig.line(x, ax.y, x, ax.y + ax.h, "gray", 2.5, "8 7")
    fig.text(
        x + 14, ax.py(88), "جای وزن‌ها روی RTX 4090", 22, "gray", 600, "left", halo=True
    )
    fig.text(ax.px(14.6), ax.py(74), "همه روی GPU", 24, "main", 700, "left", halo=True)
    return fig


@figure("ch22-buy-rent")
def buy_rent() -> Fig:
    """The reader sees after how many hours per day a purchase is cheaper."""
    item = PURCHASES[1]
    fig = Fig(900, 560)
    ax = Axes(fig, 110, 90, 640, 360, (0, 24), (0, 3_500))
    ax.frame(
        range(0, 25, 4),
        range(0, 3_001, 1_000),
        "ساعت کار در روز",
        "هزینه ماهانه یک H100 (دلار)",
    )
    hours = [0, 24]
    owned = [item.owned(h) for h in hours]
    rented = [30 * h * item.rent for h in hours]
    ax.plot(hours, owned, "main")
    ax.plot(hours, rented, "amber", dash=DASH["amber"])
    ax.end_label(owned[-1], "خرید", "main")
    ax.end_label(rented[-1], "اجاره", "amber")
    equal = item.break_even()
    label = f"{fa(equal, 1)} ساعت"
    ax.point(equal, item.owned(equal), label, "gray", 14, 34)
    return fig
