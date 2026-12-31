from ch20_serving_engine import BLOCK
from figlib import COLORS, PAPER, Axes, Fig, fa, figure
from llmeng import results
from llmeng.cost import H100, max_sequences
from llmeng.serving import OUTPUT, PROMPT, SHARED_PREFIX, make_requests
from llmeng.specs import REF_8B

MAX_LEN = 8_192


@figure("ch20-batching")
def batching() -> Fig:
    """The reader sees that a static batch waits for its longest answer."""
    plans = results.load("ch20_serving_engine")["plans"]
    longest = max(end for plan in plans.values() for *_, end in plan)
    fig = Fig(900, 610)
    left, width, row = 40, 820, 22
    for top, key, name in ((60, "static", "دسته ثابت"), (330, "refill", "دسته پیوسته")):
        plan = plans[key]
        last = max(end for *_, end in plan)
        busy = sum(end - start for _, start, end in plan) / (8 * last)
        fig.rect(
            left, top, width * last / longest, 8 * row, "red", r=0, width=1, hatch=True
        )
        for slot, start, end in plan:
            x, y = left + width * start / longest, top + slot * row
            fig.rect(x, y, width * (end - start) / longest, row, "main", r=2, width=1.5)
        label = f"{name}: {fa(round(100 * busy))} درصد جاها پر، {fa(last)} گام"
        fig.text(860, top - 26, label, 24, "main", 700, "right")
    fig.arrow(left, 555, left + width - 80, 555, "gray", 1.5)
    fig.text(left + width - 66, 555, "زمان", 22, "gray", align="left")
    fig.rect(620, 440, 34, 24, "red", r=2, width=1, hatch=True)
    fig.text(666, 452, "جای خالی", 22, "red", 600, "left")
    return fig


@figure("ch20-paged-kv")
def paged_kv() -> Fig:
    """The reader sees that a reservation is mostly empty and that blocks are not."""
    requests = make_requests(1.0, 6)
    fig = Fig(900, 560)
    width, right = 390, 480
    for i, request in enumerate(requests):
        y, used = 110 + i * 58, width * (request.prompt + request.output) / MAX_LEN
        fig.rect(right, y, width, 42, "red", r=3, width=1.5, hatch=True)
        fig.rect(right, y, used, 42, "amber", COLORS["amber"][0], r=3, width=0)
    slots = max_sequences(REF_8B, H100, MAX_LEN)
    fig.text(right + width / 2, 40, f"رزرو {fa(MAX_LEN)} توکن", 24, "red", 700)
    fig.text(right + width / 2, 76, "رنگ پر: توکن واقعی", 22, "gray")
    fig.text(right + width / 2, 500, f"{fa(slots)} تیکت روی H100", 24, "red", 700)

    # Not "main": on the screen it is white, and a white square reads as empty.
    colors = ("blue", "teal", "amber")
    owners = [c for c in colors for _ in range(-(-PROMPT // BLOCK))]
    left_over = [r.output // BLOCK for r in requests[:3]]
    while any(left_over):  # the answers grow together, so their blocks alternate
        for i, color in enumerate(colors):
            if left_over[i]:
                owners.append(color)
                left_over[i] -= 1
    columns, cell = 20, 19
    for i in range(columns * 18):
        x, y = 30 + i % columns * cell, 110 + i // columns * cell
        if i < len(owners):
            color = COLORS[owners[i]][0]
            fig.rect(x, y, cell, cell, PAPER, color, r=2, width=1.5)
        else:
            fig.rect(x, y, cell, cell, "gray", r=2, width=1)
    middle = 30 + columns * cell / 2
    fig.text(middle, 40, f"صفحه‌های {fa(BLOCK)} توکنی", 24, "main", 700)
    fig.text(middle, 76, "هر رنگ: یک تیکت، بی‌رنگ: آزاد", 22, "gray")
    fits = max_sequences(REF_8B, H100, PROMPT + OUTPUT)
    fig.text(middle, 500, f"{fa(fits)} تیکت روی H100", 24, "main", 700)
    return fig


@figure("ch20-prefix-tree")
def prefix_tree() -> Fig:
    """The reader sees that a clock at the start stores the rules three times."""
    fig = Fig(900, 610)
    scale, right, ticket = 0.62, 860, PROMPT - SHARED_PREFIX
    long, short = SHARED_PREFIX * scale, ticket * scale
    heading = "اگه متن با قوانین شروع بشه، یک بار ذخیره می‌شن"
    fig.text(right, 58, heading, 24, "teal", 700, "right")
    rules = f"قوانین، {fa(SHARED_PREFIX)} توکن"
    fig.box(right - long, 142, long, 48, rules, "", "teal", 22)
    for i in range(3):
        y = 94 + i * 60
        x = right - long - 90 - short
        fig.arrow(right - long - 4, 166, x + short + 6, y + 24, "gray", 2)
        fig.box(x, y, short, 48, f"تیکت {fa(i + 1)}", "", "main", 22)
    heading = "اگه متن با ساعت شروع بشه، قوانین سه بار ذخیره می‌شن"
    fig.text(right, 354, heading, 24, "red", 700, "right")
    for i in range(3):
        y = 394 + i * 62
        clock = 90
        fig.box(right - clock, y, clock, 48, fa(f"9:0{i}"), "", "amber", 22)
        fig.rect(right - clock - long, y, long, 48, "red", hatch=True)
        fig.rect(right - clock - long / 2 - 60, y + 6, 120, 36, PAPER, PAPER, 4)
        fig.text(right - clock - long / 2, y + 24, "قوانین", 22, "red", 700)
        fig.box(
            right - clock - long - short,
            y,
            short,
            48,
            f"تیکت {fa(i + 1)}",
            "",
            "main",
            22,
        )
    return fig


@figure("ch20-chunked-prefill")
def chunked_prefill() -> Fig:
    """The reader sees that a token budget removes the pauses of all other users."""
    saved = results.load("ch20_serving_engine")["budgets"]
    fig = Fig(900, 570)
    ax = Axes(fig, 90, 90, 620, 360, (0, 10), (0, 350))
    ax.frame(
        range(0, 11, 2),
        range(0, 301, 100),
        "زمان (ثانیه)",
        "فاصله تا توکن بعدی (میلی‌ثانیه)",
    )
    peaks = {}
    for name, color, width in (("no limit", "red", 2), ("512", "main", 3.5)):
        steps = [(end - 20, seconds) for end, seconds in saved[name]["steps"]]
        points = [  # the whole step waits, so its line is flat from start to end
            (time, 1e3 * seconds)
            for end, seconds in steps
            for time in (max(0, end - seconds), end)
        ]
        ax.plot(*zip(*points, strict=True), color, width)
        peaks[name] = max(points, key=lambda point: point[1])
    x, y = peaks["no limit"]
    label = f"بدون سقف: تا {fa(round(y))}"
    fig.text(ax.px(x) + 24, ax.py(y) - 14, label, 22, "red", 700, "left", halo=True)
    top = fa(round(peaks["512"][1]))
    ax.end_label(42, f"بودجه ۵۱۲:\nحداکثر {top}", "main")
    return fig
