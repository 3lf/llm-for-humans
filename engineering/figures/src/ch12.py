from ch12_data import catch_rate
from figlib import DASH, MIN_SIZE, Axes, Fig, fa, figure, on
from llmeng import results
from llmeng.data import LABELS


def percent(share: float) -> str:
    return fa(round(100 * share))


@figure("ch12-tokenizer")
def tokenizer() -> Fig:
    """The reader sees that a few percent of Persian text removes most of the cost."""
    rows = results.load("ch12_tokenizer")["rows"]
    shares = [100 * row[0] for row in rows]
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 90, 620, 360, (0, 100), (0, 10))
    ax.frame(
        range(0, 101, 20),
        range(0, 11, 2),
        "سهم فارسی توی متن آموزش توکنایزر (درصد)",
        "توکن برای هر کلمه",
    )
    ax.plot(shares, [row[2] for row in rows], "gray", dash="10 8", dots=True)
    ax.plot(shares, [row[1] for row in rows], "main", dots=True)
    ax.end_label(rows[-1][2], "راهنمای انگلیسی", "gray")
    ax.end_label(rows[-1][1], "تیکت فارسی", "main")
    for row, share in list(zip(rows, shares, strict=True))[:3]:
        label = f"{fa(round(share))} درصد: {fa(row[1], 1)}"
        x, y = ax.px(share) + 16, ax.py(row[1]) - 14
        fig.text(x, y, label, MIN_SIZE, "main", 600, "left", halo=True)
    return fig


@figure("ch12-minhash")
def minhash() -> Fig:
    """The reader sees that the shape of the bands moves the hill."""
    curve = results.load("ch12_data")["curve"]
    fig = Fig(900, 560)
    ax = Axes(fig, 90, 90, 770, 360, (0, 1), (0, 1))
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
    ax.frame(ticks, ticks, "شباهت Jaccard", "احتمال پیداشدن جفت", yfmt=fa)
    xs = [i / 200 for i in range(201)]
    settings = (
        (20, 5, "main", 2, "۲۰ باند ۵تایی", "right", -18),
        (10, 10, "amber", 4, "۱۰ باند ۱۰تایی", "left", 18),
    )
    for bands, rows, color, column, name, side, shift in settings:
        ys = [catch_rate(x, bands, rows) for x in xs]
        ax.plot(xs, ys, color, dash=DASH[color])
        for row in curve:
            fig.dot(ax.px(row[0]), ax.py(row[column]), 7, color, hollow=True)
        middle = min(xs, key=lambda x: abs(catch_rate(x, bands, rows) - 0.5))
        x, y = ax.px(middle) + shift, ax.py(0.5)
        fig.text(x, y, name, 24, color, 700, side, halo=True)
    fig.dot(ax.px(0.05), ax.py(0.9), 7, "gray", hollow=True)
    fig.text(ax.px(0.05) + 18, ax.py(0.9), "اندازه‌گیری", 22, "gray", align="left")
    return fig


@figure("ch12-ledger")
def ledger() -> Fig:
    """The reader sees that resends remove more rows than junk and exact copies."""
    rows = [count for _, count, _ in results.load("ch12_data")["ledger"]]
    names = ["خروجی خام", "حذف پیام بی‌ربط", "حذف کپی‌های یکسان", "فیلتر ارسال دوباره"]
    fig = Fig(900, 540)
    ax = Axes(fig, 90, 80, 780, 370, (0, 4), (0, 5_000))
    ax.frame((), range(0, 5_001, 1_000), "", "تعداد ردیف")
    for step, (count, name) in enumerate(zip(rows, names, strict=True)):
        center = 3.5 - step  # a process flows from right to left
        last = step == len(rows) - 1
        ax.bar(center, count, 0.5, "teal" if last else "main")
        x = ax.px(center)
        fig.text(x, ax.y + ax.h + 32, name, MIN_SIZE)
        top = count
        if step:
            top, lost = rows[step - 1], rows[step - 1] - count
            left, width = ax.px(center - 0.25), ax.px(0.5) - ax.px(0)
            height = ax.py(count) - ax.py(top)
            fig.rect(left, ax.py(top), width, height, "red", r=3, hatch=True)
            fig.text(x, ax.py(top) - 20, f"{fa(lost)} حذف", 22, "red", 600)
        fig.text(x, ax.py(count) + 28, fa(count), 24, on("main"), 700)
    return fig


@figure("ch12-splits")
def splits() -> Fig:
    """The reader sees four different scores of one model on one dataset."""
    data = results.load("ch12_splits")["splits"]
    names = {
        "by row": "ردیف",
        "by customer": "مشتری",
        "by pattern, naive": "الگو، ساده",
        "by pattern, clean": "الگو، تمیز",
    }
    fig = Fig(900, 540)
    ax = Axes(fig, 90, 80, 780, 370, (0, 4), (0, 1))
    ax.frame((), [0, 0.2, 0.4, 0.6, 0.8, 1], "", "دقت (درصد)", yfmt=percent)
    for index, (key, name) in enumerate(names.items()):
        runs, center = data[key]["accuracy"], 3.5 - index
        mean, x = sum(runs) / len(runs), ax.px(center)
        color = "red" if "naive" in key else "main"
        ax.bar(center, mean, 0.5, color)
        fig.line(x, ax.py(min(runs)), x, ax.py(max(runs)), "amber", 5)
        if mean > 0.1:
            fig.text(x, ax.py(min(runs)) + 28, percent(mean), 26, on(color), 700)
        else:
            label = f"{fa(100 * mean, 2)} درصد"
            fig.text(x, ax.py(max(runs)) - 24, label, 24, color, 700)
        fig.text(x, ax.y + ax.h + 32, name, 24)
    level = ax.py(1 / len(LABELS))
    fig.line(ax.x, level, ax.x + ax.w, level, "gray", 2.5, "8 7")
    label = "قرعه بین پنج موضوع"
    fig.text(ax.px(1.5), level - 24, label, MIN_SIZE, "gray", 600, halo=True)
    return fig
