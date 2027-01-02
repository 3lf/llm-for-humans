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
def prompt_comparison() -> Fig:
    fig = canvas(540)
    fig.text(706, 56, "همکارت می‌پرسه", 26, "main", 800, "right")
    fig.node(274, 20, 240, 78, "جواب اول مدل", color="amber", kind="solid", size=27)
    fig.node(12, 20, 252, 78, "درخواست دوم تو", kind="black", size=27)
    rows = [
        ("چقدر دیر؟", "یک هفته", "پنجشنبه به‌جای\nسه‌شنبه می‌فرستم"),
        ("چرا دیر شد؟", "حجم بالای سفارش‌ها", "دلیل تأخیر رو ننویس"),
        ("چی قول بدم؟", "۱۵ درصد تخفیف", "سه‌شنبه ظهر نسخه\nنیمه‌کاره رو می‌فرستم"),
    ]
    body_size = 26
    for i, (question, answer, request) in enumerate(rows):
        y = 110 + i * 140
        model = fig.key(274, y, 240, 128, COLORS["amber"][1], COLORS["amber"][0])
        user = fig.key(12, y, 252, 128)
        fig.text(706, model.cy, question, body_size, "main", 750, "right")
        fig.text(model.cx, model.cy, answer, body_size, "amber", 550)
        top = user.cy - request.count("\n") * body_size * 0.75
        fig.text(user.cx, top, request, body_size, "main", 550)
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


def bracket(fig, x, top, bottom, color):
    """A vertical bracket; its tip points to the right."""
    fig.path([(x, top), (x + 12, top), (x + 12, bottom), (x, bottom)], color, 2.6)


@figure("vis-07-sampling-controls")
def sampling() -> Fig:
    """The same breakfast with two sets of chances. The top_p line moves up with the
    first option, and the top_k line stays."""
    fig = canvas(560)
    names = ["پنیر", "کره", "مربا", "گردو", "پیتزا"]
    first, step, scale = 124, 92, 2.1
    # First the breakfast table of chapter 5, then the same five options when the
    # first one has 80 percent.
    for right, shares in ((700, [55, 20, 15, 7, 3]), (344, [80, 9, 6, 3, 2])):
        left = right - 324
        title = f"پنیر {fa(shares[0])} درصد"
        fig.panel(left, 20, 324, 520)
        fig.text((left + right) / 2, 60, title, 29, "main", 800)
        for i, (name, share) in enumerate(zip(names, shares, strict=True)):
            y, w = first + i * step, share * scale
            fig.text(right - 16, y, name, 27, "main", 750, "right")
            bar = right - 82 - w, y - 12, w, 24
            fig.rect(*bar, "gray", COLORS["gray"][0], min(4, w / 4), 0)
            fig.text(left + 14, y, "٪" + fa(share), 25, "main", 700, "left")
        # top_p keeps the first options that reach 75 percent together.
        reach = next(n for n in range(1, 6) if sum(shares[:n]) >= 75)
        for kept, label, color, dash in (
            (reach, "top_p=0.75", "amber", None),
            (3, "top_k=3", BLACK, "10 9"),
        ):
            y = first + (kept - 0.5) * step
            fig.text(left + 30, y, label, 24, color, 700, "left", mono=True)
            fig.line(left + 3, y, left + 20, y, color, 4)
            after = left + 42 + 14.4 * len(label)
            fig.line(right - 3, y, after, y, color, 4, dash)
    return fig


def message(fig, x, y, w, sender, words, kind):
    """One message of a chat: who says it, and below that the words."""
    quiet, strong = {
        "soft": ("gray", BLACK),
        "black": ("#c3c7cf", WHITE),
        "solid": (BLACK, BLACK),
    }[kind]
    h = 64 + 36 * len(words.split("\n"))
    color = "amber" if kind == "solid" else "main"
    box = fig.node(x, y, w, h, color=color, kind=kind)
    fig.text(x + w - 14, y + 27, sender, 24, quiet, 500, "right")
    fig.text(x + w - 14, y + 64, words, 25, strong, 550, "right")
    return box


@figure("vis-08-message-stack")
def message_stack() -> Fig:
    """All four messages go to the model each time, and its answer joins them."""
    fig = canvas(600)
    left, right, top = 258, 598, 22
    messages = [
        (
            "سیستم پرامپت",
            "اگه نمی‌دونی چی برای مسافر\nمهمه، اول یه سوال کوتاه بپرس.",
            "soft",
        ),
        ("مسافر", "کِی برم استانبول؟", "soft"),
        ("دستیار", "هوا برات مهم‌تره\nیا خلوت بودن شهر؟", "black"),
        ("مسافر، پیام تازه", "دومی", "solid"),
    ]
    stack, y = [], top
    for sender, words, kind in messages:
        stack.append(message(fig, left, y, right - left, sender, words, kind))
        y += stack[-1].h + 14
    bottom = y - 14
    first, last = stack[1].y, stack[2].y + stack[2].h
    bracket(fig, right + 9, first, last, "gray")
    fig.text(669, (first + last) / 2, "تاریخچه", 24, "gray", 700)

    # The bracket holds the whole column, so the arrow does not start at one message.
    edge, middle = left - 21, (top + bottom) / 2
    around = [(left - 9, top), (edge, top), (edge, bottom), (left - 9, bottom)]
    fig.route(around, "amber", width=3.4, head=False, r=9)
    model = fig.machine(115, middle + 32, 68, "مدل", 31)
    fig.route([(edge, middle), (model.side("r")[0], middle)], "amber", width=3.4)
    fig.text(edge - 9, middle - 62, "هر بار، همه با هم", 25, "amber", 750, "right")
    words = "پس وسط زمستون\nبرو، خلوت‌تره."
    answer = message(fig, 11, model.y + 178, 208, "جواب تازه", words, "black")
    fig.link(model, answer, "b t")
    x, y = answer.side("b", 8)
    end = (left + right) / 2
    fig.route([(x, y), (x, 584), (end, 584), (end, bottom + 8)], "gray", "10 8")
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
