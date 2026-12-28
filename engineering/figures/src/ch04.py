from ch04_roofline import decode_intensity
from figlib import DASH, MIN_SIZE, RAMP, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import H100, RTX_4090
from llmeng.specs import REF_8B

INTENSITY = "شدت محاسباتی (FLOP به ازای هر بایت)"


def roof(ax: Axes, bandwidth: float, peak: float, color: str, **style) -> None:
    """Draw the slanted memory roof and the flat compute roof, in TFLOP/s."""
    low, high = ax.xlim
    ax.plot(
        [low, peak / bandwidth, high], [bandwidth * low, peak, peak], color, **style
    )


@figure("ch04-roofline")
def roofline() -> Fig:
    fig = Fig(900, 600)
    ax = Axes(fig, 80, 90, 790, 400, (0.1, 4_000), (0.1, 3_000), True, True)
    ticks = [0.1, 1, 10, 100, 1_000]
    ax.frame(ticks, ticks, INTENSITY, "سقف سرعت (TFLOP/s)")
    for device, color, dash in ((RTX_4090, "teal", DASH["teal"]), (H100, "main", None)):
        bandwidth, peak = device.bandwidth / 1e12, device.flops / 1e12
        roof(ax, bandwidth, peak, color, dash=dash)
        ax.point(device.ridge, peak, color=color)
        right, y = ax.px(4_000), ax.py(peak)
        fig.text(right, y - 26, device.name, 24, color, 700, "right", halo=True)
        label = f"نقطه تلاقی: {fa(round(device.ridge))}"
        place = (right - 130, y - 26) if device is H100 else (right, y + 28)
        fig.text(*place, label, 22, color, 500, "right", halo=True)
        for batch, name in ((1, "یک کاربر"), (32, "۳۲ کاربر")):
            x = decode_intensity(REF_8B, batch, 512)
            ax.point(x, x * bandwidth, "", "amber")
            if device is H100:
                px, py = ax.px(x) - 16, ax.py(x * bandwidth) - 18
                fig.text(px, py, name, 22, "amber", 700, "right", halo=True)
    fig.text(ax.px(6), ax.py(0.4), "منتظر حافظه", 26, "gray", 700, halo=True)
    fig.text(ax.px(900), ax.py(4), "منتظر محاسبه", 26, "gray", 700, halo=True)
    return fig


@figure("ch04-laptop")
def laptop() -> Fig:
    data = results.load("ch04_roofline")
    bandwidth = data["bandwidth"] / 1e12
    points = [(x, y / 1e12) for x, y in data["points"]]
    peak = max(y for _, y in points)
    fig = Fig(900, 560)
    ax = Axes(fig, 80, 90, 780, 360, (0.7, 1_000), (0.05, 12), True, True)
    ax.frame([1, 10, 100, 1_000], [0.1, 1, 10], INTENSITY, "سرعت (TFLOP/s)")
    roof(ax, bandwidth, peak, "gray", dash="10 8", width=3)
    ax.plot(*zip(*points, strict=True), color="main", width=2, dots=True)
    slope = f"سقف حافظه: {fa(round(bandwidth * 1_000))} GB/s"
    fig.text(ax.px(7), ax.py(2.3), slope, 22, "gray", 600, "right", halo=True)
    top = f"سقف محاسبه: {fa(peak, 1)} تریلیون در ثانیه"
    fig.text(ax.px(1_000), ax.py(peak) - 24, top, 22, "gray", 600, "right", halo=True)
    for index, label in ((0, "یک ردیف"), (5, "۳۲ ردیف"), (8, "۲۵۶ ردیف")):
        ax.point(*points[index], label, dx=18, dy=14)
    return fig


@figure("ch04-batch-limit")
def batch_limit() -> Fig:
    fig = Fig(900, 590)
    ax = Axes(fig, 80, 90, 640, 390, (1, 10_000), (0.7, 1_000), True, True)
    ax.frame(
        [1, 10, 100, 1_000, 10_000],
        [1, 10, 100, 1_000],
        "تعداد درخواست هم‌زمان",
        "شدت محاسباتی Decode (FLOP به ازای هر بایت)",
    )
    for device in (RTX_4090, H100):
        y = ax.py(device.ridge)
        fig.line(ax.x, y, ax.x + ax.w, y, "red", 2.5, "8 8")
        label = f"نقطه تلاقی {device.name}"
        side = -22 if device is H100 else 24
        fig.text(ax.px(1.15), y + side, label, MIN_SIZE, "red", 600, "left", halo=True)
    batches = [10 ** (i / 12) for i in range(49)]
    # Orange is the only curve that crosses the limits. The others are ordered.
    colors = ("amber", *RAMP[3:])
    for context, color in zip((128, 2_048, 8_192, 32_768), colors, strict=True):
        ys = [decode_intensity(REF_8B, b, context) for b in batches]
        ax.plot(batches, ys, color, width=4)
        fig.text(
            ax.x + ax.w + 12,
            ax.py(ys[-1]),
            f"{fa(context)} توکن",
            MIN_SIZE,
            color,
            700,
            "left",
        )
    return fig
