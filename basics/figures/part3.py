"""Pictures 19 to 26 of the practical book."""

import math

from shapes import ICONS, Box

from figlib import COLORS, EDGE, INK, WHITE, Fig, canvas, fa, figure

DOTS = "0.1 10"  # round dots: what goes to a log
DASH = "9 8"  # a way back or a second way
# Icons that only these pictures need, in the same 24 x 24 box as the others.
ICONS.update(
    {
        "checked-doc": "M6 2.500h8l5 5v14H6zM14 2.500v5h5M9 14.500l2.500 2.500 4.500-5",
        "pulse-screen": (
            "M3 4h18v13H3zM8.500 21h7M12 17v4M6 10.500h3l1.500-3 3 6 1.500-3h3"
        ),
        "question-mark": (
            "M9.300 9.600a2.700 2.700 0 1 1 4 2.300c-.900.500-1.300 1-1.300 2M12 "
            "17.300v.100"
        ),
    }
)


def disc(fig, cx, cy, r, icon, color, kind="soft") -> Box:
    """A round sign with one icon."""
    return fig.node(
        cx - r, cy - r, 2 * r, 2 * r, "", "", icon, color, kind, r=r, icon_size=r
    )


@figure("vis-19-defense-in-depth-lethal-trifecta")
def defense() -> Fig:
    """A request passes six layers, and all go to the log. Below, the way from the agent
    to the private data is cut."""
    fig = canvas(960)
    layers = [
        ("ورودی", "download"),
        ("بازیابی معتبر", "database"),
        ("حداقل دسترسی", "key"),
        ("تأیید انسانی", "user"),
        ("بررسی جواب", "search"),
        ("خروجی", "send"),
    ]
    log = fig.node(
        24,
        24,
        120,
        488,
        "لاگ",
        "",
        "scroll",
        "violet",
        size=30,
        stack=True,
        icon_size=54,
    )
    walls = [
        fig.node(290, 24 + i * 86, 406, 58, color="main") for i in range(len(layers))
    ]
    for i, (box, (name, icon)) in enumerate(zip(walls, layers, strict=True)):
        fig.dot(662, box.cy, 17, "main")
        fig.text(662, box.cy + 1, fa(i + 1), 24, WHITE, 800)
        fig.text(630, box.cy, name, 28, "main", 700, "right")
        fig.icon(icon, 334, box.cy, 36, "main")
        fig.route(
            [(box.x - 10, box.cy), (log.x + log.w + 16, box.cy)],
            "violet",
            DOTS,
            4,
            head=False,
        )
        fig.dot(log.x + log.w, box.cy, 8, "violet", hollow=True)
    for a, b in zip(walls, walls[1:], strict=False):
        fig.link(a, b, gap=4)
    fig.divide(24, 542, 696, 542)
    lock = disc(fig, 360, 628, 52, "lock", "red", "solid")
    fig.text(286, 628, "داده خصوصی", 28, "red", 700, "right")
    away = fig.node(
        480, 578, 216, 100, "حذف دسترسی به\nداده خصوصی", color="amber", size=26
    )
    fig.link(away, lock, "l r", color="amber")
    agent = disc(fig, 360, 832, 50, "robot", "gray")
    web = disc(fig, 584, 832, 50, "", "gray")
    fig.icon("cloud", 584, 829, 62, "gray", 1.6)
    fig.icon("question-mark", 584, 831, 40, "gray", 2.5)
    out = disc(fig, 136, 832, 50, "upload", "gray")
    fig.link(web, agent, "l r", head=False)
    fig.link(agent, out, "l r", head=False)
    for y in (688, 756):  # the cut way
        fig.route([(360, y), (360, y + 18)], "red", head=False, width=3.4)
    fig.dot(360, 731, 18, "red")
    fig.icon("cross", 360, 731, 24, WHITE, 2.8)
    for x, name in ((584, "محتوای نامطمئن"), (136, "ارسال به بیرون")):
        fig.text(x, 912, name, 28, "gray", 700)
    return fig


@figure("vis-20-llm-evaluation-lifecycle")
def evaluation() -> Fig:
    """The way starts at a goal, and real failures after the release go back into the
    dataset."""
    fig = canvas(636)
    xs, w, h = (528, 244, 24), (168, 232, 168), 116

    def step(column, row, name, icon, color, kind="soft"):
        return fig.node(
            xs[column],
            24 + row * 162,
            w[column],
            h,
            name,
            "",
            icon,
            color,
            kind,
            27,
            stack=True,
            icon_size=44,
        )

    goal = step(0, 0, "هدف", "target", "amber", "black")
    data = step(1, 0, "دیتاست", "docs", "main")
    rubric = step(2, 0, "Rubric", "list", "main")
    base = step(2, 1, "Baseline", "flag", "main")
    score = step(2, 2, "نمره‌دهی", "gauge", "amber")
    compare = step(1, 2, "مقایسه", "scales", "amber")
    release = step(0, 2, "انتشار", "upload", "main")
    watch = step(0, 1, "پایش آنلاین", "pulse-screen", "main")
    fails = step(1, 1, "شکست‌های واقعی", "warn", "red", "solid")
    way = [goal, data, rubric, base, score, compare, release, watch, fails, data]
    for a, b in zip(way, way[1:], strict=False):
        fig.link(a, b, color="red" if fails in (a, b) else "gray", width=3.4)
    judges = fig.panel(24, 514, 672, 98, color="amber")
    fig.link(judges, score, "t.125 b", color="amber", width=3.4)
    fig.label(584, judges.cy, "متریک", "ruler", "amber", 27)
    fig.machine(416, judges.cy, 29)
    fig.icon("check", 416, fig.screen_y(judges.cy, 29), 22, WHITE, 3.4)
    fig.text(376, judges.cy, "داور LLM", 27, "amber", 700, "right")
    fig.label(136, judges.cy, "انسان", "user", "amber", 27)
    return fig


@figure("vis-21-llm-harness-mental-model")
def harness() -> Fig:
    """The model is in the center. The harness around it holds control, memory, tools,
    checks and a view of all parts."""
    fig = canvas(790)
    frame = fig.panel(18, 44, 684, 728, color="amber", r=26)
    fig.raw(
        f'<rect class="panel" x="{frame.x}" y="{frame.y}" width="{frame.w}" '
        f'height="{frame.h}" rx="26" fill="none" stroke="{COLORS["amber"][0]}" '
        'stroke-width="2.8"/>'
    )
    fig.node(504, 18, 160, 54, "هارنس", kind="black", size=30)
    left, right = 78, 642
    memory = fig.node(260, 94, 200, 66, "حافظه", "", "database", "violet", size=28)
    flow = fig.node(
        left, 216, right - left, 70, "ایجنت / گردش‌کار", "", "gear", "main", size=29
    )
    model = fig.machine(360, 420, 82, "LLM", 36)
    tool = fig.node(
        left,
        336,
        146,
        168,
        "ابزار",
        "",
        "wrench",
        "amber",
        size=29,
        stack=True,
        icon_size=52,
    )
    given = fig.panel(right - 146, 336, 146, 168, color="main")
    for y, name in ((346, "پرامپت"), (432, "کانتکست")):
        fig.node(given.x + 10, y, 126, 62, name, color="main", size=27)
    check = fig.node(right - 212, 562, 212, 78, "اعتبارسنجی", "", "ok", "teal", size=28)
    safe = fig.node(230, 562, 156, 78, "ایمنی", "", "shield", "teal", size=28)
    done = fig.node(
        left, 562, 108, 78, "", "", "checked-doc", "teal", "solid", icon_size=50
    )
    view = fig.node(
        left, 688, right - left, 60, "مشاهده‌پذیری", "", "eye", "violet", size=28
    )
    fig.link(memory, flow, "b t", both=True)
    fig.link(flow, given, "b.8706 t")
    fig.link(flow, model, "b t")
    fig.link(flow, tool, "b.1294 t")
    fig.link(given, model, "l r")
    fig.link(model, tool, "l r", both=True)
    fig.link(model, check, "b t")
    fig.link(check, safe)
    fig.link(safe, done)
    for box in (check, safe, done):  # all parts go to the bar at the bottom
        fig.route(
            [(box.cx, box.y + box.h + 10), (box.cx, view.y - 10)],
            "violet",
            DOTS,
            4,
            head=False,
        )
        fig.dot(box.cx, view.y, 7, "violet", hollow=True)
    for edge, start, way in ((left, memory.x, -1), (right, memory.x + memory.w, 1)):
        rail = edge + 34 * way
        fig.route(
            [
                (edge + 13 * way, view.cy),
                (rail, view.cy),
                (rail, memory.cy),
                (start + 10 * way, memory.cy),
            ],
            "violet",
            DOTS,
            4,
            head=False,
        )
        fig.dot(edge, view.cy, 7, "violet", hollow=True)
        for box in (flow, tool):
            fig.route(
                [(rail - 8.5 * way, box.cy), (rail - 26 * way, box.cy)],
                "violet",
                "0.1 8.4",
                4,
                head=False,
            )
    return fig


def growing(fig, start, end, color, thin=4, thick=17, head=40):
    """An arrow that gets thicker on its way: more and more."""
    (x1, y1), (x2, y2) = start, end
    a = math.atan2(y2 - y1, x2 - x1)
    dx, dy = math.cos(a), math.sin(a)
    bx, by = x2 - head * dx, y2 - head * dy
    half = [(x1, y1, thin / 2), (bx, by, thick / 2), (bx, by, head * 0.5)]
    shape = (
        [(x - dy * w, y + dx * w) for x, y, w in half]
        + [(x2, y2)]
        + [(x + dy * w, y - dx * w) for x, y, w in reversed(half)]
    )
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in shape)
    line = COLORS[color][0]
    fig.raw(
        f'<polygon class="art" points="{points}" fill="{line}" stroke="{line}" '
        'stroke-width="3" stroke-linejoin="round"/>'
    )


@figure("vis-22-complexity-ladder")
def ladder() -> Fig:
    """Start at the lowest step: each step up gives more flexibility, but also more cost
    and risk."""
    fig = canvas(600)
    steps = [
        ("تک‌فراخوانی", "send"),
        ("گردش‌کار ثابت", "list"),
        ("مسیریاب", "network"),
        ("حلقه ایجنت", "loop"),
        ("چند ایجنت", "robot"),
    ]
    for i, (name, icon) in enumerate(steps):
        box = fig.node(
            380 - 89 * i,
            384 - 90 * i,
            316,
            66,
            name,
            "",
            icon,
            "main",
            "soft" if i else "black",
            28,
        )
        if not i:
            note = fig.node(
                424, 506, 272, 70, "ساده شروع کن", "", "flag", "amber", size=28
            )
            fig.link(note, box, "t b.57", color="amber")
    growing(fig, (694, 304), (424, 37), "teal")
    fig.icon("sliders", 622, 62, 46, "teal", 2.3)
    fig.text(622, 112, "انعطاف\nبیشتر", 28, "teal", 800)
    growing(fig, (360, 500), (38, 182), "red")
    fig.icon("coins", 152, 398, 46, "red", 2.3)
    fig.icon("warn", 92, 398, 46, "red", 2.3)
    fig.text(122, 450, "هزینه و\nریسک بیشتر", 28, "red", 800)
    return fig


def weights(fig, cx, cy, changed, step=17):
    """The numbers in a model as nine points. Orange points change at this stage."""
    for i in range(9):
        on = i in changed
        x, y = cx + (i % 3 - 1) * step, cy + (i // 3 - 1) * step
        fig.raw(
            f'<circle class="art" cx="{x}" cy="{y}" r="{6.5 if on else 4.5}" '
            f'fill="{COLORS["amber" if on else "gray"][0]}"/>'
        )


@figure("vis-23-llm-lifecycle")
def lifecycle() -> Fig:
    """Pre-training sets all numbers of the model, fine-tuning changes some, and a
    prompt changes none."""
    fig = canvas(580)
    fig.panel(250, 46, 450, 514, color="amber")
    fig.panel(20, 46, 208, 514, color="main")
    fig.node(380, 20, 190, 54, "آموزش", "", "flask", "amber", "solid", 29)
    fig.node(34, 20, 180, 54, "زمان اجرا", "", "clock", "main", "solid", 27)
    stages = [
        (586, "پیش‌آموزش", 5, range(9), "زبان و\nدانش پایه", "main"),
        (364, "Fine-tuning", 3, (1, 5, 6), "رفتار و\nمهارت", "main"),
        (124, "Prompting", 0, (), "دستور\nلحظه‌ای", "main"),
    ]
    stars = []
    for cx, name, docs, changed, result, color in stages:
        fig.text(cx, 116, name, 29, weight=800)
        for k in range(docs):
            fig.icon("doc", cx + (k - (docs - 1) / 2) * 38, 170, 38, "gray")
        if not docs:
            fig.icon("pencil", cx, 170, 42, "main")
        star = fig.machine(cx, 314, 66)
        weights(fig, cx, fig.screen_y(314, 66), changed)
        fig.route([(cx, 200), (cx, 239)], "gray")
        end = fig.node(cx - 92, 436, 184, 98, result, color=color, size=28)
        fig.link(star, end, "b t", gap=9)
        stars.append(star)
    fig.link(stars[0], stars[1], gap=10, color="amber", width=3.4)
    fig.link(stars[1], stars[2], gap=10, color="amber", width=3.4)
    return fig


@figure("vis-24-fine-tuning-roadmap")
def roadmap() -> Fig:
    """Clean data goes into three parts, and each part has one job: train, evaluate, and
    the last comparison."""
    fig = canvas(734)
    raw = fig.node(245, 24, 230, 70, "داده خام", "", "docs", "main", size=28)
    clean = fig.node(24, 136, 672, 70, "پاک‌سازی", "", "funnel", "amber", "solid", 30)
    fig.link(raw, clean)
    train = fig.node(504, 384, 192, 116, color="amber")
    fig.icon("gear", train.cx + 26, 422, 46, "amber")
    fig.icon(
        "puzzle", train.cx - 26, 424, 38, "amber"
    )  # the same sign as LoRA: only the adapter learns
    fig.text(train.cx, 469, "آموزش", 28, INK, 750)
    judge = fig.node(
        264,
        384,
        192,
        116,
        "ارزیابی",
        "",
        "list",
        "amber",
        size=28,
        stack=True,
        icon_size=46,
    )
    compare = fig.node(
        24,
        384,
        192,
        116,
        "مقایسه با پایه",
        "",
        "scales",
        "amber",
        size=28,
        stack=True,
        icon_size=46,
    )
    for name, job, start in (
        ("Train", train, "b.857"),
        ("Validation", judge, "b"),
        ("Test", compare, "b.143"),
    ):
        part = fig.node(
            job.x,
            264,
            192,
            64,
            name,
            color="main",
            kind="solid" if name == "Test" else "soft",
            size=28,
        )
        fig.link(clean, part, f"{start} t")
        fig.link(part, job)
    fig.link(train, judge)
    fig.link(judge, compare)
    fig.route([(432, 376), (432, 356), (480, 356), (480, 214)], "red", DASH)
    fig.route([(424, 508), (424, 538), (544, 538), (544, 508)], "red", DASH)
    fig.panel(264, 570, 432, 140, color="amber")
    fig.machine(360, 640, 60, "مدل\nپایه", 24)
    fig.text(470, 640, "+", 38, INK, 700)
    fig.node(520, 600, 160, 80, "LoRA", "", "puzzle", "amber", size=30)
    fig.route([(600, 562), (600, 508)], "amber")
    fig.route([(360, 562), (360, 538), (176, 538), (176, 508)], "amber", DASH)
    ship = fig.node(
        24,
        570,
        192,
        140,
        "دیپلوی",
        "",
        "rocket",
        "teal",
        "solid",
        29,
        stack=True,
        icon_size=54,
    )
    fig.route([(84, 508), (84, ship.y - 8)], "teal", width=3.4)
    return fig


@figure("vis-25-fine-tuning-vs-rag-decision")
def decision() -> Fig:
    """Try prompting first. New knowledge leads to RAG, behavior and skill lead to fine-
    tuning."""
    fig = canvas(730)
    need = fig.node(210, 24, 300, 72, "نیازت چیه؟", kind="black", size=32)
    prompt = fig.node(210, 140, 300, 76, "Prompting", "", "pencil", "main", size=30)
    fine = fig.node(54, 140, 76, 76, "", "", "check", "teal", "solid", icon_size=50)
    fig.link(need, prompt)
    fig.link(prompt, fine, color="teal")
    groups = [
        (
            372,
            534,
            "main",
            [("اسناد\nاختصاصی", "docs"), ("دانش\nتازه", "globe")],
            "RAG",
            "search",
        ),
        (
            24,
            186,
            "amber",
            [
                ("مهارت\nخاص", "target"),
                ("کار\nتکراری", "loop"),
                ("رفتار\nو لحن", "chat"),
            ],
            "Fine-tuning",
            "sliders",
        ),
    ]
    both = fig.node(230, 630, 260, 76, "ترکیب هر دو", "", "link", "violet", size=30)
    for x, cx, color, items, answer, icon in groups:
        area = fig.panel(x, 292, 324, 156, color=color)
        fig.route([(360, 224), (360, 256), (cx, 256), (cx, 284)], "gray")
        for k, (name, sign) in enumerate(items):
            ix = x + 324 - (k + 0.5) * 324 / len(items)
            fig.icon(sign, ix, 334, 42, color)
            fig.text(ix, 382, name, 26, color, 700)
        end = fig.node(cx - 122, 494, 244, 80, answer, "", icon, color, "solid", 30)
        fig.link(area, end, color=color)
        fig.link(end, both, "b r" if cx > 360 else "b l", color=color, dash=DASH)
    return fig


def piece(fig, cx, cy, w, h, turn, color, icon):
    """One block of the crowd. Its class is panel, because the arrows of the model may
    run over it."""
    tint = COLORS[color][1]
    fig.raw(
        f'<g transform="rotate({turn} {cx} {cy})"><rect class="panel" '
        f'x="{cx - w / 2}" y="{cy - h / 2}" '
        f'width="{w}" height="{h}" rx="12" fill="{tint}" stroke="{EDGE[color]}" '
        'stroke-width="2.2"/>'
    )
    fig.icon(icon, cx, cy, 36, color)
    fig.raw("</g>")


@figure("vis-26-context-window-anatomy")
def window() -> Fig:
    """Six parts share one limited window. When all is mixed, the model must search in a
    crowd."""
    fig = canvas(728)
    fig.text(360, 40, "ظرفیت محدود", 29, "amber", 800)
    fig.path([(20, 84), (20, 70), (700, 70), (700, 84)], "amber", 3)
    area = fig.panel(18, 98, 684, 240, color="gray")
    fig.text(680, 130, "پنجره کانتکست", 28, weight=700, align="right")
    parts = [
        ("سیستم\nپرامپت", "gear", "main"),
        ("تاریخچه", "clock", "violet"),
        ("اسناد\nRAG", "docs", "violet"),
        ("نتیجه\nابزار", "wrench", "amber"),
        ("سوال", "question", "main"),
        ("فضای\nخروجی", "pencil", "gray"),
    ]
    for i, (name, icon, color) in enumerate(parts):
        x, empty = 688 - (i + 1) * 104 - i * 7, name.endswith("خروجی")
        fig.rect(
            x,
            162,
            104,
            160,
            color,
            "none" if empty else None,
            12,
            2.2,
            "8 7" if empty else None,
        )
        fig.icon(icon, x + 52, 202, 44, color)
        fig.text(x + 52, 256 if "\n" in name else 275, name, 26, color, 700)
    crowd = fig.panel(18, 392, 684, 312, color="red")
    fig.link(area, crowd, "b t", color="red")
    pieces = [
        (92, 448, 122, 74, -6, 1),
        (204, 440, 116, 68, 5, 3),
        (312, 450, 112, 76, -4, 0),
        (422, 440, 118, 70, 7, 2),
        (530, 454, 116, 78, -5, 4),
        (92, 550, 112, 76, 6, 2),
        (186, 562, 118, 72, -7, 4),
        (636, 526, 104, 78, 4, 1),
        (554, 564, 116, 72, -6, 3),
        (92, 648, 116, 72, -5, 3),
        (204, 650, 122, 76, 6, 0),
        (314, 654, 110, 70, -3, 2),
        (424, 648, 120, 74, 5, 1),
        (532, 654, 112, 72, -6, 0),
        (630, 634, 108, 80, 7, 2),
    ]
    for x, y, w, h, turn, kind in pieces:
        piece(fig, x, y, w, h, turn, parts[kind][2], parts[kind][1])
    fig.machine(360, 550, 56)
    fig.icon("eye", 360, fig.screen_y(550, 56), 42, WHITE, 2.2)
    for k in range(8):  # the model looks everywhere
        a = math.radians(45 * k)
        far = 158 if k % 4 == 2 else 112
        fig.route(
            [
                (360 + 66 * math.sin(a), 550 - 66 * math.cos(a)),
                (360 + far * math.sin(a), 550 - far * math.cos(a)),
            ],
            COLORS["main"][0],
            DASH,
        )
    fig.text(680, 424, "ازدحام", 28, "red", 800, "right")
    return fig
