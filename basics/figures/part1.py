"""Pictures 1 to 9 of the practical book."""

import random

from figlib import BLACK, COLORS, WHITE, Fig, canvas, fa, figure


@figure("vis-01-tokenization-pipeline")
def tokens() -> Fig:
    fig = canvas(700)
    words = ["هوش", "مصنوع", "ی", "آینده", "رو", "تغییر", "می", "ده"]
    ids = ["15234", "8891", "322", "41205", "987", "33412", "678", "2901"]
    text = fig.node(
        100, 30, 520, 76, "هوش مصنوعی آینده رو تغییر می‌ده", kind="black", size=30
    )
    tokenizer = fig.node(
        250, 152, 220, 68, "توکنایزر", "", "scissors", "amber", size=28
    )
    fig.link(text, tokenizer)
    area = fig.panel(16, 268, 688, 270)
    fig.link(tokenizer, area, "b t")
    fig.text(680, 300, "توکن‌ها", 26, "main", 700, "right")
    fig.text(680, 508, "شناسه‌ها", 26, "gray", 700, "right")
    for i, (word, number) in enumerate(zip(words, ids, strict=True)):
        x = 700 - 6 - (i + 1) * 78 - i * 6.4
        a = fig.node(x, 330, 78, 58, word, size=25, r=10)
        b = fig.node(x, 422, 78, 58, number, color="gray", size=24, r=10)
        fig.link(a, b, gap=4, width=2.2)
    fig.link(area, fig.machine(360, 626, 58, "مدل", 27), "b t")
    return fig


@figure("vis-03-next-token-probability")
def next_token() -> Fig:
    """The text is a row of keys, the screen shows the chances, and the choice is the
    next key."""
    fig = canvas(500)
    words = ["یه", "روز", "خوب", "میاد", "که", "ما", "آزاد"]
    options = [("خوشحال", 20), ("آزاد", 15), ("برنده", 5), ("بقیه گزینه‌ها", 60)]
    fig.text(690, 34, "متن فعلی", 25, "gray", 700, "right")
    fig.text(30, 34, "توکن بعدی", 25, "amber", 750, "left")
    fig.route([(158, 34), (280, 34)], "amber", "9 8", head=False)
    fig.label(360, 34, "تکرار", "loop", "amber", 25)
    fig.route([(440, 34), (572, 34)], "amber", "9 8")
    w = 88
    for i, word in enumerate(words):
        last = i == len(words) - 1
        x = 696 - (i + 1) * w - i * 9.3
        color, kind = ("amber", "solid") if last else ("main", "soft")
        fig.node(x, 60, w, 76, word, color=color, kind=kind, size=29)
    line = COLORS["amber"][0]
    fig.raw(
        f'<path d="M694 146v5a9 9 0 0 1-9 9H130a9 9 0 0 1-9-9v-5" fill="none" '
        f'stroke="{line}" stroke-width="2.8"/>'
    )
    fig.route([(408, 160), (408, 190)], "amber", width=2.8)
    fig.raw(
        f'<rect class="panel" x="66" y="196" width="630" height="282" rx="24" '
        f'fill="{COLORS["main"][0]}"/><rect class="panel" x="74" y="204" width="614" '
        f'height="266" rx="17" fill="{BLACK}"/>'
    )
    fig.text(660, 232, "گزینه‌ها", 24, "#a7abb4", 600, "right")
    fig.text(100, 232, "احتمال", 24, "#a7abb4", 600, "left")
    for i, (word, share) in enumerate(options):
        y, chosen = 282 + i * 50, word == words[-1]
        color = "#ff7d47" if chosen else WHITE
        fig.raw(
            f'<path class="art" d="M96 {y - 25}H666" stroke="{WHITE}" '
            'stroke-opacity="0.12" stroke-width="2"/>'
            f'<rect class="art" x="{478 - share * 4.9:.1f}" y="{y - 9}" '
            f'width="{share * 4.9:.1f}" height="18" rx="3" '
            f'fill="{line if chosen else "#81858f"}"/>'
        )
        fig.text(660, y, word, 27, color, 750, "right")
        fig.text(100, y, "٪" + fa(share), 25, color, 700, "left")
    fig.route([(66, 332), (36, 332), (36, 166), (76, 166), (76, 143)], "amber", r=12)
    return fig


@figure("vis-05-prompt-anatomy")
def anatomy() -> Fig:
    fig = canvas(540)
    parts = [
        ("نقش", "user", "violet"),
        ("هدف", "target", "amber"),
        ("قیدها", "sliders", "red"),
        ("ورودی", "doc", "main"),
    ]
    model = fig.machine(272, 270, 88, "مدل", 38)
    for i, (name, icon, color) in enumerate(parts):
        kind = "solid" if name == "هدف" else "soft"
        box = fig.node(
            452, 28 + i * 124, 240, 102, name, "", icon, color, kind, 36, icon_size=48
        )
        fig.route(
            [(box.x - 8, box.cy), (410, box.cy), (410, 270), model.side("r", 10)],
            "gray",
            head=i == 3,
        )
    fig.link(
        model,
        fig.node(
            22,
            206,
            124,
            128,
            "خروجی",
            "",
            "ok",
            "teal",
            size=28,
            stack=True,
            icon_size=46,
        ),
    )
    return fig


@figure("vis-06-prompt-iteration-loop")
def loop() -> Fig:
    """One change in each round, then the same test again."""
    fig = canvas(396)
    w, h, xs = 194, 112, (502, 263, 24)
    steps = [
        ("نسخه اولیه", "doc", 0, 0, "main", "black"),
        ("اجرا", "send", 1, 0, "main", "soft"),
        ("بررسی خروجی", "search", 2, 0, "main", "soft"),
        ("یک تغییر", "pencil", 2, 1, "amber", "solid"),
        ("نسخه تازه", "doc", 1, 1, "main", "soft"),
    ]
    boxes = []
    for name, icon, column, row, color, kind in steps:
        x, y = xs[column], 32 + row * 212
        boxes.append(
            fig.node(x, y, w, h, name, "", icon, color, kind, 27, True, icon_size=42)
        )
    first, run, look, change, revised = boxes
    fig.link(first, run, "l r")
    fig.link(run, look, "l r")
    fig.link(look, change, "b t")
    fig.link(change, revised, "r l")
    fig.link(revised, run, "t b", color="amber", width=3.4)
    fig.label(599, revised.cy, "تکرار", "loop", "amber", 29, 800)
    return fig


@figure("vis-02-embedding-semantic-map")
def meaning_map() -> Fig:
    """Words with a near meaning stand near each other."""
    fig = canvas(680)
    text = fig.node(500, 26, 196, 74, "متن", "", "docs", "main", size=29)
    vector = fig.node(230, 26, 216, 74, "بردار معنایی", "", "sliders", "amber", size=27)
    fig.link(text, vector)
    area = fig.panel(24, 158, 672, 498, color="gray")
    fig.link(vector, area, "b t.468")
    for k in range(1, 6):  # a quiet coordinate grid
        fig.divide(24 + 112 * k, 166, 24 + 112 * k, 648)
        if k < 5:
            fig.divide(32, 158 + 100 * k, 688, 158 + 100 * k)
    for cx, cy, rx, ry, color, title in (
        (462, 322, 212, 138, "amber", "حیوانات"),
        (222, 536, 176, 100, "violet", "خوراکی‌ها"),
    ):
        fig.raw(
            f'<ellipse class="art" cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" '
            f'fill="{COLORS[color][1]}" '
            f'stroke="{COLORS[color][0]}" stroke-width="2.4"/>'
        )
        fig.text(cx, cy - ry + 40, title, 29, color, 800)
    points = [
        (562, 326, "ببر", "amber"),
        (372, 326, "گربه", "amber"),
        (478, 388, "شیر", "amber"),
        (300, 560, "موز", "violet"),
        (150, 560, "سیب", "violet"),
    ]
    for x, y, name, color in points:
        fig.dot(x, y, 10, color)
        fig.text(x, y + 34, name, 27, color, 700)
    fig.route([(544, 326), (390, 326)], "main", "9 8", both=True)
    fig.text(467, 298, "شباهت بیشتر", 24, "main", 700)
    return fig


@figure("vis-04-llm-architecture-families")
def architectures() -> Fig:
    """MoE wakes only some experts, SSM lets a long text flow, diffusion cleans all of
    it at once."""
    fig = canvas(850)
    fig.panel(20, 20, 680, 284, color="amber")
    fig.text(676, 54, "MoE", 30, "amber", 800, "right")
    fig.diamond(560, 172, 200, 120, "مسیریاب", "amber", 27)
    for k in range(6):
        on = k in (1, 3)
        fig.node(
            330 - (k % 3) * 108,
            58 + (k // 3) * 136,
            80,
            80,
            "",
            "",
            "chip",
            "amber" if on else "gray",
            "solid" if on else "line",
            icon_size=42,
        )
    fig.route([(452, 166), (262, 166), (262, 146)], "amber")
    fig.route([(452, 176), (370, 176), (370, 188)], "amber")
    fig.label(560, 268, "متخصص فعال", "chip", "amber", 25)

    fig.panel(20, 326, 680, 168, color="gray")
    fig.text(676, 360, "SSM / Mamba", 30, "gray", 800, "right")
    fig.rect(20, 396, 680, 68, "gray", r=0, width=0)
    fig.text(360, 430, "متن بلند", 30, "gray", 700)
    for x in (640, 560, 160, 80):
        fig.route([(x + 14, 430), (x - 14, 430)], "gray", width=3)

    fig.panel(20, 516, 680, 314, color="violet")
    fig.text(676, 550, "Diffusion LLM", 30, "violet", 800, "right")
    tiles = [
        fig.node(x, 586, 168, 150, color="violet", kind="soft" if k == 2 else "line")
        for k, x in enumerate((508, 276, 44))
    ]
    noise = random.Random(4)
    for _ in range(46):
        fig.dot(
            592 + noise.uniform(-66, 66), 661 + noise.uniform(-56, 56), 2.6, "violet"
        )
    for k in range(4):  # half clean: broken lines
        y, x = 616 + k * 30, 424
        while x > 304:
            w = min(noise.uniform(9, 34), x - 292)
            fig.raw(
                f'<path class="art" d="M{x} '
                f'{y + noise.uniform(-5, 5):.1f}h{-w:.1f}" '
                f'stroke="{COLORS["violet"][0]}" stroke-width="5" '
                'stroke-linecap="round" stroke-opacity="0.8"/>'
            )
            x -= w + 14
    fig.lines(194, 616, 128, 4, "violet", 30, 0.6, 6)
    fig.link(tiles[0], tiles[1])
    fig.link(tiles[1], tiles[2])
    fig.text(360, 786, "پالایش موازی", 28, "violet", 700)
    return fig


def token_bars(fig, right, top, values, keep, color, scale=170):
    """Candidate tokens with their probability; what is cut stays as an empty
    outline."""
    for i, value in enumerate(values):
        y, on = top + i * 46, i < keep
        fig.rect(
            right - 30,
            y,
            30,
            30,
            color if on else "red",
            COLORS[color][0] if on else "none",
            7,
            2,
            None if on else "5 4",
        )
        fig.rect(
            right - 44 - scale * value,
            y + 4,
            scale * value,
            22,
            color if on else "red",
            COLORS[color][0] if on else "none",
            11,
            0 if on else 2,
            None if on else "5 4",
        )


def bracket(fig, x, top, bottom, color):
    """A vertical bracket; its tip points to the right."""
    fig.path([(x, top), (x + 12, top), (x + 12, bottom), (x, bottom)], color, 2.6)


@figure("vis-07-sampling-controls")
def sampling() -> Fig:
    """Show how temperature changes probabilities and how two filters remove options."""
    fig = canvas(880)
    fig.panel(20, 20, 680, 312, color="amber")
    fig.text(360, 56, "Temperature", 30, "amber", 800)
    fig.text(540, 56, "دمای ۱", 27, "gray", 700)
    fig.text(180, 56, "دمای ۲", 27, "gray", 700)
    # Both sides use the same scale. The percentages match the table in chapter 5.
    rows = [("آدم", 90, 70.3), ("خونه", 9, 22.2), ("اتوبوس", 1, 7.4)]
    for i, (word, before, after) in enumerate(rows):
        y = 116 + i * 56
        fig.text(360, y, word, 26, "main", 700)
        fig.rect(420, y - 11, 2 * before, 22, "amber", COLORS["amber"][0], 5, 0)
        fig.rect(
            300 - 2 * after, y - 11, 2 * after, 22, "amber", COLORS["amber"][0], 5, 0
        )
        fig.text(674, y, "٪" + fa(before), 25, "main", 700, "right")
        fig.text(46, y, "٪" + fa(after), 25, "main", 700, "left")
    fig.label(360, 300, "تنوع خروجی", "sliders", "amber", 27)

    for y, title, note, keep, color in (
        (352, "Top-p", "جمع\nاحتمال", 2, "gray"),
        (616, "Top-k", "تعداد\nثابت", 3, "violet"),
    ):
        fig.panel(20, y, 680, 244, color=color)
        fig.text(360, y + 34, title, 30, color, 800)
        token_bars(fig, 510, y + 52, [1, 0.8, 0.52, 0.34], keep, color, 200)
        last = y + 52 + keep * 46 - 16
        bracket(fig, 524, y + 52, last, color)
        fig.text(612, (y + 52 + last) / 2 - 20, note, 27, color, 700)
        fig.label(130, (y + 52 + last) / 2, "مجاز", "ok", color, 27)
        fig.label(130, (last + 16 + y + 222) / 2, "حذف", "bad", "red", 27)
    return fig


@figure("vis-08-message-stack")
def message_stack() -> Fig:
    """The model gets the whole pile each time, and its answer goes on the pile."""
    fig = canvas(640)
    fig.panel(352, 22, 244, 596)
    items = [
        ("سیستم", "gear", "violet"),
        ("کاربر", "user", "main"),
        ("دستیار", "robot", "main"),
        ("کاربر", "user", "main"),
        ("دستیار", "robot", "main"),
        ("پیام جدید", "chat", "amber"),
    ]
    for i, (name, icon, color) in enumerate(items):
        fig.node(
            368,
            40 + i * 95,
            212,
            78,
            name,
            "",
            icon,
            color,
            "solid" if icon in ("robot", "chat") else "soft",
            28,
        )
    bracket(fig, 606, 135, 498, "gray")
    fig.text(667, 316, "تاریخچه", 26, "gray", 700)
    model = fig.machine(178, 172, 82, "مدل", 34)
    fig.route([(344, 172), model.side("r", 10)], "amber", width=3.4)
    answer = fig.node(74, 392, 208, 84, "جواب تازه", "", "robot", "main", "solid", 29)
    fig.link(model, answer, "b t", gap=10)
    fig.route([(290, 434), (318, 434), (318, 605), (344, 605)], "gray", "9 8")
    return fig


@figure("vis-09-conversation-context-growth")
def growth() -> Fig:
    """The history grows with each turn; below are three ways to keep it small."""
    fig = canvas(960)
    fig.label(596, 44, "نوبت جدید", "chat", "amber", 28)
    fig.label(136, 44, "توکن بیشتر", "trend", "red", 28)
    fig.route([(484, 44), (258, 44)], "red", "4 9")
    for x, count in ((510, 2), (275, 4), (40, 6)):
        fig.route([(x + 85, 78), (x + 85, 418 - count * 50 - 2)], "amber")
        for k in range(count):
            top = k == count - 1
            fig.rect(
                x,
                426 - (k + 1) * 50 + 6,
                170,
                40,
                "amber" if top else "main",
                COLORS["amber"][0] if top else None,
                9,
                2,
            )
    fig.brace(40, 210, 436, "کل تاریخچه", "main")
    fig.divide(20, 516, 700, 516)
    for x, title, color in (
        (484, "پیام‌های اخیر", "main"),
        (252, "خلاصه", "amber"),
        (20, "حافظه خارجی", "violet"),
    ):
        fig.panel(x, 544, 216, 396, title, color, 27)
    for k in range(5):
        old = k > 1  # the newest is on top, as in the piles above
        fig.rect(
            524,
            614 + k * 60,
            140,
            42,
            "gray" if old else "main",
            "none" if old else COLORS["main"][0],
            9,
            2,
            "6 5" if old else None,
        )
    for k in range(3):
        fig.rect(272, 614 + k * 54, 176, 40, "main", r=9)
    fig.route([(360, 778), (360, 826)], "amber")
    fig.rect(300, 838, 120, 50, "amber", COLORS["amber"][0], 10, 0)
    fig.rect(58, 614, 140, 42, "main", r=9)
    fig.route([(128, 664), (128, 706)], "violet")
    fig.cylinder(48, 716, 160, 120, "", "violet")
    fig.route([(128, 844), (128, 892)], "violet")
    fig.icon("search", 128, 784, 44, "violet")
    return fig
