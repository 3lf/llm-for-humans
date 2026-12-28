"""Pictures 43 to 50 of the practical book."""

from shapes import ICONS, Box, _circle

from figlib import BLACK, COLORS, INK, PANEL, WHITE, Fig, canvas, figure

# Icons that only these pictures use.
ICONS.update(
    {
        "attack-shield": (
            "M12 2.5l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10v-6zM8 9l2.8 1.6M16 9l-2.8 "
            "1.6M9.5 15.8c1.5-1.2 3.5-1.2 5 0"
        ),
        "open-lock": "M5 11h14v10H5zM8 11V7.5a4 4 0 0 1 7.8-1.3",
        "award": _circle(12, 8.8, 6) + "M8.4 14L7 21.5l5-2.7 5 2.7-1.4-7.5",
        "barrier": (
            "M2.5 7h19v5.5h-19zM6 7V4.5M18 7V4.5M6 12.5V20M18 12.5V20M6.5 12.5L11 7M13 "
            "12.5L17.5 7"
        ),
        "app-window": "M3 4h18v16H3zM3 9h18M6 6.5v.1M9 6.5v.1",
        "side-window": "M3 4h18v16H3zM3 9h18M9 9v11M6 6.5v.1M9 6.5v.1",
        "calculator": (
            "M5 2.5h14v19H5zM8.5 6h7v3h-7zM8.5 13v.1M12 13v.1M15.5 13v.1M8.5 17v.1M12 "
            "17v.1M15.5 17v.1"
        ),
        "glass": "M5.5 3h13l-1.7 18H7.2zM6.5 12h11",
        "laptop": "M5 4h14v11.5H5zM5 15.5L2 20h20l-3-4.5",
        "round-trip": (
            "M3 12a9 9 0 0 1 15.5-6.2L21 8.2M21 3.2v5h-5M21 12a9 9 0 0 1-15.5 6.2L3 "
            "15.8M3 20.8v-5h5"
        ),
        "new-doc": "M6 2.5h8l5 5v14H6zM14 2.5v5h5M12.5 11v7M9 14.5h7",
        "fog": (
            "M7 15a4.5 4.5 0 0 1-.5-9A6 6 0 0 1 18 7a4 4 0 0 1 0 8zM4 18.5h12M8 22h12"
        ),
    }
)


def deck(fig: Fig, x, y, w, h, color, n=2, step=6) -> None:
    """Cards behind a node: there are many of them."""
    for k in range(n, 0, -1):
        fig.rect(x + k * step, y - k * step, w, h, color, r=14, width=2.2)


def mark(fig: Fig, x, y, good: bool, r=17) -> None:
    """Passed or failed."""
    fig.dot(x, y, r, "teal" if good else "red")
    fig.icon("check" if good else "cross", x, y, r * 1.3, WHITE, 2.6)


def wave(fig: Fig, x, y, color, step=8) -> None:
    """A piece of speech. x is its middle."""
    heights = [8, 22, 36, 18, 10, 28, 42, 24, 12, 32, 20, 8]
    left = x - step * (len(heights) - 1) / 2
    d = "".join(
        f"M{left + i * step:.1f} {y - h / 2}v{h}" for i, h in enumerate(heights)
    )
    fig.raw(
        f'<path class="art" d="{d}" stroke="{COLORS[color][0]}" stroke-width="4" '
        'stroke-linecap="round"/>'
    )


def bubble(fig: Fig, x, y, words) -> None:
    """A message with a tail. x and y are the middle of its text."""
    w, h, turn = 122, 34 * len(words) + 10, "a12 12 0 0 1"
    d = (
        f"M{x - w / 2 + 12} {y - h / 2}h{w - 24}{turn} 12 12v{h - 24}{turn}-12 12"
        f"h-6l-3 11-13-11h{46 - w}{turn}-12-12v{24 - h}{turn} 12-12z"
    )
    line = f'stroke="{COLORS["gray"][0]}" stroke-width="2" stroke-linejoin="round"'
    fig.raw(f'<path class="art" d="{d}" fill="{WHITE}" {line}/>')
    for k, (word, color) in enumerate(words):
        fig.text(x, y + 34 * (k - (len(words) - 1) / 2), word, 24, color, 700)


@figure("vis-43-eval-dataset-regression")
def regression() -> Fig:
    """The locked set tests both versions, and one metric that falls stops the
    release."""
    fig = canvas(714)
    fig.panel(20, 20, 680, 222, color="main")
    fig.text(360, 50, "دیتاست ارزیابی", 30, "main", 800)
    samples = [
        ("نمونه واقعی", "globe"),
        ("نمونه مرزی", "search"),
        ("نمونه خصمانه", "attack-shield"),
        ("جواب مرجع", "book"),
    ]
    centers = []
    for i, (name, icon) in enumerate(samples):
        cell = fig.node(530 - 164 * i, 80, 154, 104, color="main")
        centers.append(cell.cx)
        if icon == "search":  # at the border of the usual cases
            fig.rect(cell.cx - 25, 94, 42, 36, "main", "none", 6, 2, "6 5")
            fig.icon(icon, cell.cx + 5, 115, 34, "main", 2.4)
        else:
            fig.icon(icon, cell.cx, 113, 42, "main")
        fig.text(cell.cx, 158, name, 24, "main", 700)
    real, edge, hostile = centers[:3]
    fig.route([(real, 191), (real, 214), (edge + 62, 214)], "main", head=False)
    fig.route([(hostile, 191), (hostile, 214), (edge - 62, 214)], "main", head=False)
    fig.text(edge, 213, "نمره جدا", 24, "main", 700)

    fig.panel(24, 268, 210, 254, "مقایسه معیارها", size=26)
    for y, name, color in ((348, "نسخه پایه", "gray"), (472, "نسخه جدید", "amber")):
        fig.route([(668, 274), (668, y), (639, y)], "amber")
        version = fig.node(
            482,
            y - 50,
            150,
            100,
            name,
            "",
            "doc",
            color,
            size=26,
            stack=True,
            icon_size=40,
        )
        model = fig.machine(404, y, 42)
        fig.icon("network", 404, fig.screen_y(y, 42), 34, WHITE, 1.9)
        answers = fig.node(270, y - 28, 56, 56, "", "", "docs", "gray", icon_size=36)
        fig.link(version, model)
        fig.link(model, answers)
        fig.link(answers, Box(24, y - 28, 210, 56))
    fig.dot(668, 242, 26, "amber")
    fig.icon("lock", 668, 240, 30, BLACK, 2.4)
    for k in range(4):
        x = 198 - 46 * k
        fig.route(
            [(x, 373), (x, 447)], "red" if k == 3 else "gray", width=2.4, head=False
        )
        mark(fig, x, 348, True)
        mark(fig, x, 472, k < 3)

    gate = fig.diamond(360, 636, 208, 112, "رگرسیون", "amber", 28)
    fig.route([(129, 529), (129, 548), (360, 548), (360, 573)], "gray")
    stop = fig.node(
        504,
        582,
        196,
        108,
        "توقف انتشار",
        "",
        "hand",
        "red",
        "solid",
        28,
        stack=True,
        icon_size=46,
    )
    ready = fig.node(
        20,
        582,
        196,
        108,
        "آماده انتشار",
        "",
        "rocket",
        "teal",
        "solid",
        28,
        stack=True,
        icon_size=46,
    )
    fig.link(gate, stop, "r l", color="red")
    fig.link(gate, ready, "l r", color="teal")
    fig.route([(557, 575), (557, 529)], "red")
    fig.icon("pencil", 590, 553, 30, "red", 2.3)
    return fig


@figure("vis-44-offline-online-evaluation")
def offline_online() -> Fig:
    """A fixed set decides before the release, real users decide after it, and new
    samples come back."""
    fig = canvas(752)
    deck(fig, 524, 36, 164, 118, "main")
    fig.node(
        524,
        36,
        164,
        118,
        "دیتاست ثابت",
        "",
        "table",
        "main",
        size=25,
        stack=True,
        icon_size=42,
    )
    fig.node(
        314,
        24,
        170,
        130,
        "نسخه آزمایشی",
        "",
        "flask",
        "gray",
        size=25,
        stack=True,
        icon_size=46,
    )
    offline = fig.node(20, 24, 254, 130, color="amber")
    head = "M20 76V38a14 14 0 0 1 14-14h226a14 14 0 0 1 14 14v38z"
    fig.raw(f'<path class="art" d="{head}" fill="{COLORS["amber"][0]}"/>')
    fig.text(147, 50, "ارزیابی آفلاین", 30, BLACK, 700)
    fig.machine(226, 115, 30)
    fig.icon("check", 226, fig.screen_y(115, 30), 22, WHITE, 3)
    for x, letter in ((167, "A"), (129, "B")):
        fig.rect(x - 16, 93, 32, 44, "amber", "none", 6, 2.2)
        fig.text(x, 115, letter, 24, "amber", 700)
    fig.icon("list", 68, 115, 44, "amber")
    fig.route([(517, 92), (491, 92)], "gray")
    fig.route([(307, 92), (281, 92)], "gray")

    gate = fig.diamond(147, 262, 218, 112, "دروازه انتشار", "amber", 26)
    fig.link(offline, gate, "b t")
    fig.route([(263, 262), (399, 262), (399, 161)], "red")
    fresh = fig.node(
        524,
        210,
        176,
        100,
        "نمونه تازه",
        "",
        "new-doc",
        "main",
        size=26,
        stack=True,
        icon_size=40,
    )
    fig.route([(612, 203), (612, 161)], "main")

    fig.node(200, 380, 260, 108, "سیستم زنده", "", "server", "main", size=30)
    for x, icon, color in ((540, "user", "main"), (20, "chat", "main")):
        for k in range(3):
            y = 380 + 38 * k
            fig.rect(x, y, 100, 32, color, r=9, width=2)
            fig.icon(icon, x + 80, y + 16, 22, color)
            fig.lines(x + 58, y + 12, 44, 2, color, 9, 0.6, 3)
    fig.route([(533, 434), (467, 434)], "main")
    fig.route([(193, 434), (127, 434)], "main")
    fig.route([(147, 325), (147, 347), (330, 347), (330, 373)], "main")

    online = fig.node(
        20, 652, 620, 76, "ارزیابی آنلاین", "", "chart", "main", "solid", 30
    )
    for x, start, name in (
        (450, 420, "شاخص واقعی"),
        (235, 330, "نمونه‌برداری"),
        (20, 240, "بازخورد کاربر"),
    ):
        sign = fig.node(x, 552, 190, 64, name, color="main", size=26)
        turn = [] if start == sign.cx else [(start, 520), (sign.cx, 520)]
        fig.route([(start, 495), *turn, (sign.cx, 545)], "main")
        fig.route([(sign.cx, 623), (sign.cx, 645)], "main")
    fig.route(
        [online.side("r"), (676, online.cy), (676, fresh.y + fresh.h + 7)], "main"
    )
    return fig


@figure("vis-45-closed-vs-open-weight-models")
def closed_or_open() -> Fig:
    """Each kind of model has two gains and one cost; four questions decide, and a mix
    is fine too."""
    fig = canvas(752)
    closed = [
        ("شروع سریع", "rocket"),
        ("زیرساخت مدیریت‌شده", "server"),
        ("کنترل کمتر", "hand"),
    ]
    weights = [
        ("میزبانی دلخواه", "server"),
        ("کنترل بیشتر", "sliders"),
        ("کار عملیاتی بیشتر", "wrench"),
    ]
    sides = [
        (372, "main", "مدل بسته", "lock", closed),
        (20, "teal", "مدل وزن‌باز", "open-lock", weights),
    ]
    for x, color, name, sign, rows in sides:
        fig.panel(x, 24, 328, 104, color=color)
        fig.machine(x + 266, 76, 46)
        fig.icon(sign, x + 266, fig.screen_y(76, 46), 34, WHITE, 2.2)
        fig.text(x + 118, 76, name, 33, color, 800)
        for i, (text, icon) in enumerate(rows):
            tone, y = "amber" if i == 2 else color, 140 + 70 * i
            fig.rect(x, y, 328, 60, tone, r=14, width=2.2)
            fig.icon(icon, x + 294, y + 30, 36, tone)
            fig.text(x + 262, y + 30, text, 27, tone, 700, "right")
        fig.route(
            [(x + 164, 347), (x + 164, 374)], "gray", head=False
        )  # both go to all four questions
    questions = [
        ("کیفیت", "award"),
        ("تأخیر", "clock"),
        ("هزینه کل", "coins"),
        ("حریم خصوصی", "shield"),
    ]
    for i, (text, icon) in enumerate(questions):
        cell = fig.node(
            536 - 172 * i,
            408,
            164,
            98,
            text,
            "",
            icon,
            "gray",
            size=25,
            stack=True,
            icon_size=40,
        )
        corner = [(360, 374)] if i in (0, 3) else []
        fig.route([*corner, (cell.cx, 374), (cell.cx, 401)], "gray")
        fig.route([(cell.cx, 513), (cell.cx, 537)], "gray")
    fig.node(
        20, 544, 680, 70, "انتخاب برای کار واقعی", "", "scales", "amber", "solid", 31
    )
    fig.route([(360, 621), (360, 645)], "amber")
    fig.rect(20, 658, 254, 64, "teal", r=14, width=2.2)
    fig.rect(446, 658, 254, 64, "main", r=14, width=2.2)
    fig.icon("server", 132, 690, 44, "teal")
    fig.icon("cloud", 588, 690, 52, "main")
    fig.node(250, 652, 220, 76, "ترکیبی", kind="black", size=33)
    return fig


@figure("vis-46-chat-reasoning-realtime")
def three_models() -> Fig:
    """The kind of work points to the kind of model, and a real test decides."""
    fig = canvas(852)
    fig.panel(60, 20, 600, 146, color="amber")
    fig.text(360, 54, "نوع کار", 32, "amber", 800)
    for x, name in ((468, "سرعت پاسخ"), (272, "پیچیدگی"), (76, "تعامل زنده")):
        fig.node(x, 86, 176, 62, name, color="amber", size=26)
    models = [
        (592, "مدل\nچتی", "کار روزمره"),
        (360, "مدل\nاستدلالی", "مسئله پیچیده"),
        (128, "مدل\nبلادرنگ", "گفت‌وگوی صوتی"),
    ]
    for x, name, task in models:
        turn = [] if x == 360 else [(360, 202), (x, 202)]
        fig.route([(360, 173), *turn, (x, 232)], "amber")
        fig.machine(x, 329, 90, name, 27)
        fig.panel(x - 104, 434, 208, 172)
        fig.route([(x, 613), (x, 639)])
        fig.node(x - 104, 646, 208, 66, task, size=26)
        fig.route([(x, 719), (x, 752)], "gray", head=False)
    # chat: short turns
    for k, (icon, color) in enumerate(
        (("user", "main"), ("robot", "gray"), ("user", "main"))
    ):
        y, robot = 448 + 50 * k, icon == "robot"
        fig.rect(538 if robot else 502, y, 144, 42, color, r=13, width=2)
        fig.lines(668 if robot else 632, y + 15, 116, 2, color, 12, 0.6, 3.6)
        fig.icon(icon, 516 if robot else 668, y + 21, 32, color)
    # reasoning: several ways, one checked answer
    fig.icon("maze", 360, 464, 40, "violet", 1.9)
    for way in (-1, 1):
        x = 360 + 62 * way
        fig.route([(360 + 29 * way, 464), (x, 464), (x, 492)], "violet", width=2.4)
        fig.diamond(x, 516, 48, 36, "", "violet")
        fig.route([(x, 541), (x, 570), (360 + 30 * way, 570)], "violet", width=2.4)
    mark(fig, 360, 570, True, 22)
    # realtime: both sides speak at the same time
    for y, icon, color in ((474, "mic", "main"), (566, "speaker", "amber")):
        fig.icon(icon, 206, y, 36, color)
        wave(fig, 137, y, color)
    fig.icon("robot", 55, 520, 38, "amber")
    fig.route([(84, 474), (55, 474), (55, 496)], "main", width=2.4)
    fig.route([(55, 543), (55, 566), (84, 566)], "amber", width=2.4)
    for x, start, end in ((120, 500, 540), (156, 540, 500)):
        fig.route([(x, start), (x, end)], "gray", "5 6", width=2.2)
    fig.node(24, 752, 672, 76, "انتخاب با تست واقعی", "", "flask", "amber", "solid", 32)
    return fig


@figure("vis-47-reasoning-model-prompting")
def reasoning_prompt() -> Fig:
    """Three facts make a short prompt; the model finds the way, and you check the
    answer."""
    fig = canvas(744)
    inputs = [
        (496, "صورت‌مسئله", "doc"),
        (276, "قیدها", "barrier"),
        (56, "معیار تحویل", "list"),
    ]
    for x, name, icon in inputs:
        box = fig.node(
            x, 52, 204, 104, name, "", icon, "main", size=27, stack=True, icon_size=44
        )
        if box.cx == 378:
            fig.route([(378, 163), (378, 217)], "main")
        else:
            fig.route(
                [(box.cx, 163), (box.cx, 188), (378, 188), (378, 202)],
                "main",
                head=False,
            )
    prompt = fig.node(
        276,
        224,
        204,
        122,
        "پرامپت کوتاه",
        "",
        "chat",
        kind="black",
        size=30,
        stack=True,
        icon_size=46,
    )
    deck(fig, 56, 242, 176, 104, "red")
    for x, words, good in (
        (524, "مرحله اجباری\nو مثال مفید", True),
        (56, "دستور تکراری و\nدیکته بی‌دلیل", False),
    ):
        color = "teal" if good else "red"
        note = fig.node(x, 242, 176, 104, color=color)
        fig.text(note.cx, 284, words, 24, color, 700)
        mark(fig, note.cx, note.y, good, 18)
    fig.route([(517, 285), (487, 285)], "teal")

    model = fig.machine(378, 498, 108)
    fig.icon("maze", 378, 436, 34, COLORS["amber"][0], 2)
    fig.text(378, 472, "مدل", 26, WHITE, 800)
    fig.text(378, 506, "استدلالی", 26, WHITE, 800)
    fig.link(prompt, model, "b t")
    effort = fig.node(524, 446, 176, 104, color="amber")
    fig.text(effort.cx, 480, "میزان استدلال", 26, INK, 750)
    fig.rect(effort.cx - 62, 517, 124, 5, "amber", COLORS["amber"][0], 2, 0)
    fig.dot(effort.cx, 519, 12, "amber")
    fig.link(effort, model, color="amber")
    answer = fig.node(
        56,
        438,
        176,
        120,
        "جواب نهایی",
        "",
        "ok",
        "teal",
        "solid",
        28,
        stack=True,
        icon_size=46,
    )
    fig.link(model, answer)
    fig.route([(49, 682), (28, 682), (28, 24), (598, 24), (598, 45)], "red")

    fig.rect(56, 644, 644, 76, "amber", r=14, width=2.2)
    fig.text(598, 682, "بررسی نتیجه", 30, INK, 750)
    for x, icon in ((424, "calculator"), (296, "flask"), (168, "search")):
        fig.icon(icon, x, 682, 46, "amber", 2)
    fig.route([(answer.cx, 565), (answer.cx, 637)], "gray")
    return fig


@figure("vis-48-local-llm-stack")
def local_stack() -> Fig:
    """The file comes from outside once; after that everything stays on your own
    machine."""
    fig = canvas(780)
    line, tint, _ = COLORS["main"]
    cloud = (
        "M368 114a31 31 0 0 1-14-57a57 57 0 0 1 104-13a42 42 0 0 1 74 14a29 29 0 0 1 4 "
        "56z"
    )
    fig.raw(
        f'<path class="art" d="{cloud}" fill="{tint}" stroke="{line}" '
        'stroke-width="2.6"/>'
    )
    fig.text(448, 82, "مخزن مدل", 28, "main", 700)
    line, tint, _ = COLORS["main"]  # the screen and the base of a laptop
    base = (
        "M12 748h696v4a14 14 0 0 1-14 14H26a14 14 0 0 1-14-14zM306 748a8 8 0 0 0 8 "
        "7h92a8 8 0 0 0 8-7"
    )
    fig.raw(
        '<rect class="panel" x="36" y="152" width="648" height="596" rx="20" '
        f'fill="{PANEL}" stroke="{line}" stroke-width="3.2"/>'
        f'<path class="art" d="{base}" fill="{tint}" stroke="{line}" '
        'stroke-width="3" stroke-linejoin="round"/>'
    )
    fig.label(172, 120, "دستگاه خودت", "laptop", "main", 31)

    file = fig.node(232, 176, 432, 84, color="violet")
    fig.machine(622, 218, 32)
    fig.icon("doc", 622, fig.screen_y(218, 32), 24, WHITE, 2.2)
    fig.text(572, 218, "فایل GGUF", 30, INK, 750, "right")
    fig.chip(320, 218, "کوانتیزه", "amber", 25)
    fig.route([(448, 121), (448, 169)], "main")
    run = fig.panel(232, 306, 432, 150, color="amber")
    fig.text(448, 338, "اجرای محلی", 27, "amber", 700)
    fig.node(456, 366, 194, 76, "Ollama", "", "terminal", "amber", size=26)
    fig.node(246, 366, 194, 76, "LM Studio", "", "side-window", "amber", size=26)
    api = fig.node(232, 502, 432, 84, "API محلی", "", "server", kind="black", size=31)
    fig.node(232, 646, 432, 84, "اپلیکیشن", "", "app-window", "main", size=31)
    fig.link(file, run)
    fig.link(run, api)
    fig.route([(424, 593), (424, 639)], "amber")
    fig.route([(472, 639), (472, 593)], "main")

    fig.node(54, 176, 122, 410, color="gray")
    fig.text(115, 212, "توان", 26, "gray", 700)
    fig.text(115, 248, "سخت‌افزار", 25, "gray", 700)
    for y, icon in ((324, "ram"), (424, "gpu"), (524, "gauge")):
        fig.icon(icon, 115, y, 62, "gray", 1.8)
    for y in (218, 381, 544):
        fig.route([(183, y), (225, y)], "gray", "8 7")
    fig.icon("shield", 115, 668, 46, "teal")
    fig.text(115, 714, "داده محلی", 26, "teal", 700)
    return fig


@figure("vis-49-persian-rag-assistant")
def persian_rag() -> Fig:
    """Prepare the pages once, find the near pieces for each question, and test the
    answers."""
    fig = canvas(824)
    deck(fig, 554, 40, 134, 104, "main")
    pages = fig.node(554, 40, 134, 104, "صفحه‌های\nدفترچه", color="main", size=25)
    split = fig.node(
        388,
        40,
        128,
        104,
        "تیکه کردن",
        "",
        "scissors",
        "violet",
        size=25,
        stack=True,
        icon_size=40,
    )
    embed = fig.node(
        222,
        40,
        128,
        104,
        "امبدینگ",
        "",
        "network",
        "violet",
        size=25,
        stack=True,
        icon_size=40,
    )
    store = fig.cylinder(20, 24, 164, 136, "پایگاه\nبرداری", "violet", 26)
    for a, b in ((pages, split), (split, embed), (embed, store)):
        fig.link(a, b, "l r")
    fig.divide(24, 208, 696, 208, COLORS["gray"][0])

    question = fig.node(512, 232, 168, 84, "سوال فارسی", kind="black", size=28)
    search = fig.node(262, 232, 184, 84, "بازیابی", "", "search", "violet", size=29)
    fig.link(question, search)
    fig.route([(354, 225), (354, 188), (162, 188), (162, 162)], "violet")
    fig.panel(20, 366, 660, 100, color="main")
    fig.node(36, 382, 292, 68, "کانتکست + سوال", color="main", size=29)
    for i, name in enumerate(("نقش", "قانون", "مثال")):
        fig.node(564 - 108 * i, 382, 100, 68, name, color="main", kind="line", size=27)
    for x in (56, 116):
        fig.route([(x, 168), (x, 233)], "violet")
        fig.icon("doc", x, 270, 54, "violet", 2)
        fig.route([(x, 305), (x, 359)], "violet")
    fig.route([(596, 323), (596, 341), (262, 341), (262, 359)], "amber")

    model = fig.machine(384, 576, 70, "مدل", 32)
    fig.route([(384, 473), (384, 499)], "gray")
    answer = fig.node(66, 532, 204, 88, "پاسخ فارسی", "", "link", "teal", "solid", 27)
    fig.link(model, answer)
    fig.route([(446, 550), (480, 550), (480, 602), (446, 602)], "gray", "7 6")
    fig.text(562, 576, "تلاش دوباره", 25, "gray", 600)
    fig.divide(24, 668, 696, 668, COLORS["gray"][0])

    tests = fig.panel(264, 690, 212, 114, "تست‌های ارزیابی", "gray", 25)
    for x, icon in ((434, "leaf"), (370, "glass"), (306, "question")):
        fig.icon(icon, x, 768, 40, "gray")
    ask = fig.node(530, 709, 150, 76, "سوال تست", color="main", size=28)
    fig.link(tests, ask, "r l", dash="8 7")
    fig.route([(687, 747), (704, 747), (704, 274), (687, 274)], "main")
    fig.node(20, 709, 206, 76, "نتیجه تست", "", "list", "main", size=26)
    fig.route([(168, 627), (168, 702)], "teal")
    fig.route([(42, 702), (42, 473)], "red")
    return fig


@figure("vis-50-common-prompt-mistakes")
def mistakes() -> Fig:
    """Six mistakes on the right, their fixes on the left, and one good prompt at the
    end."""
    fig = canvas(904)
    right, left, top, step = 396, 44, 70, 118
    fig.icon("bad", right + 152, 38, 42, "red", 2.2)
    fig.icon("ok", left + 152, 38, 42, "teal", 2.2)
    pairs = [
        ("مبهم", "هدف روشن"),
        ("بی‌قالب", "قالب مشخص"),
        ("زبان نامعلوم", "زبان مشخص"),
        ("متن خیلی بلند", "انتخاب متن لازم"),
        ("نسخه اول", "بازبینی و تکرار"),
        ("فاصله نادرست", "نیم‌فاصله درست"),
    ]
    rows = [top + 52 + step * i for i in range(6)]
    for y, (wrong, good) in zip(rows, pairs, strict=True):
        for x, text, color in ((right, wrong, "red"), (left, good, "teal")):
            fig.rect(x, y - 52, 304, 104, color, r=14, width=2.2)
            fig.text(x + 288, y, text, 26, color, 700, "right")
        fig.route([(389, y), (355, y)], "gray")
        fig.route([(37, y), (24, y), (24, y + 14)], "teal", head=False)
    fig.route([(24, rows[0] + 13), (24, 840), (65, 840)], "teal")
    fig.node(72, 800, 628, 80, "پرامپت قابل استفاده", "", "chat", kind="black", size=32)

    a, b = right + 76, left + 70  # the middle of each small picture
    fig.icon("fog", a, rows[0], 76, "red", 1)
    fig.icon("target", b, rows[0], 74, "teal", 1)

    stroke = (
        f'fill="none" stroke="{COLORS["red"][2]}" stroke-width="3.4" '
        'stroke-linecap="round"'
    )
    for k, (shift, turns) in enumerate(((0, 7), (16, 5), (4, 7))):
        start = f"M{a - 50 + shift} {rows[1] - 24 + 24 * k}q6 -9 12 0"
        fig.raw(f'<path class="art" d="{start}{"t12 0" * turns}" {stroke}/>')
    for k in range(3):
        y = rows[1] - 26 + 26 * k
        fig.rect(b + 28, y - 9, 18, 18, "teal", COLORS["teal"][0], 5, 0)
        fig.lines(b + 18, y, 62, 1, "teal", last=1, width=4)

    bubble(fig, a - 1, rows[2] - 4, [("خلاصه کن", INK)])
    bubble(fig, b + 4, rows[2] - 4, [("به فارسی", "amber"), ("خلاصه کن", INK)])

    for x, color in (
        (a, "red"),
        (b, "teal"),
    ):  # the same page: all of it, or only the part that you need
        fig.rect(x - 36, rows[3] - 41, 72, 82, color, WHITE, 8, 2.2)
        fig.lines(x + 25, rows[3] - 30, 50, 7, color, 10, 0.6, 3)
    fig.rect(b - 31, rows[3] - 17, 62, 24, "amber", COLORS["amber"][0], 5, 0)
    lines = f"M{b + 25} {rows[3] - 10}h-50M{b + 25} {rows[3]}h-50"
    fig.raw(
        f'<path class="art" d="{lines}" stroke="{BLACK}" stroke-width="3.4" '
        'stroke-linecap="round"/>'
    )

    fig.icon("doc", a, rows[4], 74, "red", 1.1)
    fig.icon("round-trip", b, rows[4], 86, "teal", 0.95)
    fig.icon("pencil", b, rows[4], 32, "teal", 2.2)

    for x, color, gap in ((a - 9, "red", 32), (b - 12, "teal", 5)):
        edge = x - (81 + gap) / 2
        for n, near in ((2, edge), (3, edge + 34 + gap)):
            fig.rect(near, rows[5] - 14, 8 + 13 * n, 28, color, WHITE, 7, 2)
            for k in range(n):
                fig.rect(
                    near + 6 + 13 * k,
                    rows[5] - 4.5,
                    9,
                    9,
                    color,
                    COLORS[color][0],
                    2,
                    0,
                )
    gap = f'd="M{a - 27} {rows[5]}h24" stroke="{COLORS["red"][0]}"'
    fig.raw(f'<path class="art" {gap} stroke-width="2.6" stroke-dasharray="5 4.5"/>')
    return fig
