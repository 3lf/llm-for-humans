from figlib import COLORS, Fig, fa, figure, on
from llmeng import results
from llmeng.specs import NOKHODI


@figure("ch01-pipeline")
def pipeline() -> Fig:
    """The reader sees that only the last two arrays are wide."""
    data = results.load("ch01_text_to_logits")
    tokens = len(data["pieces"])
    steps = [
        ("شماره", 1, f"[1, {tokens}]"),
        ("امبدینگ", NOKHODI.d_model, f"[1, {tokens}, {NOKHODI.d_model}]"),
        ("بعد از بلوک‌ها", NOKHODI.d_model, f"[1, {tokens}, {NOKHODI.d_model}]"),
        ("لاجیت", NOKHODI.vocab, f"[1, {tokens}, {NOKHODI.vocab}]"),
        ("احتمال", NOKHODI.vocab, f"[1, {tokens}, {NOKHODI.vocab}]"),
    ]
    fig = Fig(900, 530)
    base, tall, width, gap = 400, 320, 96, 78
    right = 872
    for i, (name, size, shape) in enumerate(steps):
        x = right - width - i * (width + gap)
        height = max(5, tall * size / NOKHODI.vocab)
        color = "amber" if size == NOKHODI.vocab else "main"
        fig.rect(x, base - height, width, height, color, COLORS[color][0], 4, 0)
        middle = x + width / 2
        fig.text(middle, base - height - 24, fa(size), 24, color, 700)
        fig.text(middle, base + 32, name, 24, weight=700)
        if i in (0, 2, 4):  # two neighbours share one shape
            wide = i and width + gap
            if wide:
                fig.brace(x, x + wide + width, base + 58, "")
            fig.text(middle + wide / 2, base + 96, shape, 22, "gray", mono=True)
        if i:
            start = x + width + gap - 10
            fig.arrow(start, base - 14, x + width + 10, base - 14, "gray")
    return fig


def cell_width(part: str) -> int:
    """A raw byte and a lone space have a fixed width; text needs more room."""
    if part.startswith("\\x") or not part:
        return 50
    return 30 + 13 * len(part.replace("\u200c", ""))


@figure("ch01-tokens")
def tokens() -> Fig:
    """The reader sees that little Persian in training means many small tokens."""
    rows = results.load("ch01_text_to_logits")["mixture"][1:]
    fig = Fig(900, 470)
    for i, row in enumerate(rows):
        y, parts = 30 + i * 150, [part.strip(" ") for part in row["pieces"]]
        share = f"{fa(round(100 * row['share']))} درصد متن آموزشش فارسی بوده"
        fig.text(880, y + 14, share, 24, weight=700, align="right")
        fig.text(20, y + 14, f"{fa(len(parts))} توکن", 24, "main", 700, "left")
        gap, sizes = 5, [cell_width(part) for part in parts]
        scale = min(1.0, (860 - gap * len(parts)) / sum(sizes))
        x = 880
        for part, size in zip(parts, sizes, strict=True):
            w, raw = size * scale, part.startswith("\\x")
            if raw or not part:
                fig.rect(x - w, y + 42, w, 56, "gray", r=7)
            else:
                fig.rect(x - w, y + 42, w, 56, "main", COLORS["main"][0], 7, 0)
            if raw:
                fig.text(x - w / 2, y + 70, part[2:].upper(), 22, "gray", mono=True)
            else:
                fig.text(x - w / 2, y + 70, part.strip("\u200c"), 22, on("main"), 700)
            x -= w + gap
    return fig


@figure("ch01-notes")
def notes() -> Fig:
    """The reader sees that a new token reads old notes and changes none of them."""
    parts = [p.strip() for p in results.load("ch01_text_to_logits")["pieces"]]
    fig = Fig(900, 470)
    parts, last = [*parts, "توکن"], len(parts)
    w, gap, top = 97, 12, 96
    columns = [880 - (i + 1) * w - i * gap for i in range(len(parts))]
    fig.brace(
        columns[last - 1], 880, 70, "یادداشت‌هاشون دیگه عوض نمی‌شه", "amber", up=True
    )
    fig.text(columns[last] + w / 2, 36, "توکن تازه", 22, "main", 600)
    for i, (x, part) in enumerate(zip(columns, parts, strict=True)):
        middle = x + w / 2
        fig.rect(x, top, w, 60, "main", r=8, dash="8 6" if i == last else None)
        fig.text(middle, top + 30, part, 24, "main", 700)
        fig.arrow(middle, top + 64, middle, top + 98, "gray")
        for j, name in enumerate(("Key", "Value")):
            fig.rect(x, top + 102 + j * 50, w, 44, "amber", r=6)
            fig.text(middle, top + 124 + j * 50, name, 22, "amber", 600)
        fig.arrow(middle, top + 202, middle, top + 262, "amber")
    fig.rect(columns[last], top + 266, 880 - columns[last], 80, "main", r=10)
    fig.text(450, top + 306, "Attention برای توکن تازه", 24, "main", 700)
    return fig


@figure("ch01-sampling")
def sampling() -> Fig:
    """The reader sees that most of the probability sits in the long tail."""
    data = results.load("ch01_text_to_logits")
    panels = [("دمای ۱", "T=1"), ("دمای ۰٫۵", "T=0.5"), ("min-p با ۰٫۱", "min-p 0.1")]
    names = [*data["tokens"], "بقیه"]
    fig = Fig(900, 560)
    top, row, width, full = 86, 48, 180, 0.7
    fig.text(880, 34, "احتمال (درصد)", 22, "gray", align="right")
    for i, name in enumerate(names):
        color = "red" if name == "بقیه" else "gray"
        fig.text(880, top + i * row + 14, name, 24, color, 700, align="right")
    for p, (title, key) in enumerate(panels):
        left = 495 - p * 237
        fig.text(left + width / 2, 34, title, 24, weight=700)
        fig.line(left, top - 12, left, top + len(names) * row - 8, "gray", 1.5)
        for i, value in enumerate(data[key]):
            rest = i == len(names) - 1
            y, length = top + i * row, width * value / full
            if value > 0:
                fill = None if rest else COLORS["main"][0]
                color = "red" if rest else "main"
                fig.rect(left, y, max(2, length), 28, color, fill, 3, 1, hatch=rest)
            label = f"{fa(100 * value, 0)}" if value else "۰"
            fig.text(left + length + 10, y + 14, label, 22, "gray", align="left")
    return fig
