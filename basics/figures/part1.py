"""Pictures 1 to 3 and 5 to 9 of the practical book."""

from figlib import BLACK, COLORS, EDGE, FAINT, WHITE, Axes, Fig, canvas, fa, figure


@figure("vis-01-tokenization-pipeline")
def tokens() -> Fig:
    fig = canvas(700)
    pieces = [
        ("چ", 5350),
        ("ای", 3410),
        (" رو", 15281),
        (" دم", 58899),
        (" کردم", 184643),
    ]
    message = "".join(word for word, _ in pieces)
    text = fig.node(130, 20, 460, 68, message, kind="black", size=30)
    tokenizer = fig.node(
        258, 130, 204, 64, "توکنایزر", "", "scissors", "amber", size=27
    )
    fig.link(text, tokenizer)
    area = fig.panel(20, 236, 680, 264)
    fig.link(tokenizer, area, "b t")
    fig.text(684, 264, "توکن‌ها", 25, "main", 700, "right")
    fig.text(684, 470, "شناسه‌ها", 25, "gray", 700, "right")

    def space(x, y, color=BLACK):
        fig.path([(x - 8, y), (x - 8, y + 6), (x + 8, y + 6), (x + 8, y)], color, 2.6)

    for i, (word, number) in enumerate(pieces):
        x = 564 - i * 132
        token = fig.node(x, 288, 120, 56, r=10)
        cx = token.cx
        if word.startswith(" "):
            space(cx + (30 if word == " کردم" else 16), token.cy)
            cx -= 12
        fig.text(cx, token.cy, word.strip(), 27, BLACK, 750)
        key = fig.node(x, 382, 120, 56, fa(str(number)), color="gray", size=26, r=10)
        fig.link(token, key, gap=5, width=2.2)

    space(674, 530, "gray")
    fig.text(658, 530, "یعنی فاصله", 24, "gray", 600, "right")
    fig.line(20, 588, 236, 588, FAINT)
    fig.text(360, 588, "شماره‌های بغل هم", 25, "main", 750)
    fig.line(484, 588, 700, 588, FAINT)

    word, number = pieces[2]
    first = fig.node(368, 620, 224, 62, color="amber", kind="solid")
    fig.text(510, first.cy, fa(str(number)), 26, BLACK, 750)
    space(452, first.cy)
    fig.text(428, first.cy, word.strip(), 26, BLACK, 750)

    second = fig.node(128, 620, 224, 62)
    fig.text(296, second.cy, fa(str(number + 1)), 26, BLACK, 750)
    space(154, second.cy)
    fig.text(168, second.cy, "Policy", 26, BLACK, 750, "left")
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
    """Each grid square is one step to the right or up."""
    fig = canvas(680)
    axes = Axes(fig, 66, 76, 528, 528, (0, 8), (0, 8))
    left, bottom = axes.spot(0, 0)
    for cx, cy, rx, ry in ((282, 156, 188, 134), (554, 440, 152, 114)):
        fig.raw(
            f'<ellipse class="art" cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" '
            f'fill="{COLORS["violet"][1]}" fill-opacity="0.72" '
            f'stroke="{EDGE["violet"]}" stroke-width="2"/>'
        )

    for i in range(1, 9):
        x, y = axes.spot(i, i)
        fig.divide(x, bottom, x, 46, EDGE["violet"])
        fig.divide(left, y, 646, y, EDGE["violet"])
        fig.line(x, bottom, x, bottom + 8, "main", 2.5)
        fig.line(left - 8, y, left, y, "main", 2.5)
        fig.text(x, bottom + 34, fa(i), 26, BLACK, 650)
        fig.text(left - 32, y, fa(i), 26, BLACK, 650)
    fig.arrow(left, bottom, 666, bottom, "main", 3.5)
    fig.arrow(left, bottom, left, 24, "main", 3.5)
    fig.text(690, bottom, "x", 28, "main", 700)
    fig.text(30, 32, "y", 28, "main", 700)
    fig.text(left - 32, bottom + 34, fa(0), 26, BLACK, 650)
    fig.text(546, 152, "حیوانات", 27, "gray", 700, halo=True)
    fig.text(320, 440, "خوراکی‌ها", 27, "gray", 700, halo=True)

    for x, y, name, offset in (
        (2, 6, "گربه", 58),
        (3, 8, "ببر", -58),
        (4, 7, "شیر", 58),
        (7, 2, "موز", -58),
        (8, 3, "سیب", 58),
    ):
        px, py = axes.spot(x, y)
        fig.dot(px, py, 13, WHITE)
        fig.dot(px, py, 10, "amber" if name == "شیر" else "main")
        fig.text(px + offset, py - 12, name, 28, "main", 750, halo=True)
        coordinates = f"\u2066({fa(x)}، {fa(y)})\u2069"
        fig.text(px + offset, py + 21, coordinates, 25, "main", 650, halo=True)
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
