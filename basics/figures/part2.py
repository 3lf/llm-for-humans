"""Pictures 10 to 18 of the practical book."""

from shapes import Box

from figlib import COLORS, EDGE, INK, WHITE, Fig, canvas, figure, on

DOTS, DASHES = "0 12", "11 9"


def standby(fig: Fig, cx: float, cy: float, r: float, title: str, size: int) -> Box:
    """The machine of a model that waits: only its outline, and a gray screen."""
    gray = COLORS["gray"][0]
    fig.rect(cx - r, cy - r, 2 * r, 2 * r, gray, "none", round(r * 0.3), 2.4, "7 6")
    fig.raw(
        f'<rect class="art" x="{cx - r * 0.8:.1f}" y="{cy - r * 0.8:.1f}" '
        f'width="{r * 1.6:.1f}" height="{r * 1.16:.1f}" rx="{r * 0.15:.1f}" '
        f'fill="{EDGE["gray"]}"/>'
    )
    fig.text(cx, fig.screen_y(cy, r), title, size, "gray", 800)
    return Box(cx - r, cy - r, 2 * r, 2 * r)


def thought(fig: Fig, cx: float, cy: float, k: float = 1, title: str = "") -> Box:
    """A cloud with three dots: the model thinks. Two layers of the same shapes give one
    outline."""
    line, tint, ink = COLORS["violet"]
    lobes = ((-58, 3, 28), (-14, -9, 34), (34, -4, 30), (64, 11, 25))
    for style in (
        f'fill="{line}" stroke="{line}" stroke-width="4.4"',
        f'fill="{tint}"',
    ):
        fig.raw(
            f'<rect class="art panel" x="{cx - 92 * k:.1f}" y="{cy + k:.1f}" '
            f'width="{184 * k:.1f}" '
            f'height="{42 * k:.1f}" rx="{21 * k:.1f}" {style}/>'
        )
        for dx, dy, r in lobes:
            fig.raw(
                f'<circle class="art" cx="{cx + dx * k:.1f}" '
                f'cy="{cy + dy * k:.1f}" r="{r * k:.1f}" {style}/>'
            )
    gap, low, r = (22, 28 * k, 4) if title else (36, 10, 6)
    fig.text(cx, cy - 6 * k, title, 32, "violet", 700)
    for x in (cx - gap, cx, cx + gap):
        fig.dot(x, cy + low, r, ink)
    return Box(cx - 90 * k, cy - 43 * k, 180 * k, 86 * k)


@figure("vis-10-streaming-vs-buffered")
def streaming() -> Fig:
    """Both answers end at the same line, but the streamed one starts to appear almost
    at once."""
    fig = canvas(672)
    request = fig.node(220, 24, 280, 76, "درخواست", "", "send", kind="black", size=30)
    right, left, width = 540, 180, 312
    for x, name, color in ((right, "پاسخ یک‌جا", INK), (left, "استریمینگ", "amber")):
        fig.route([request.side("b"), (360, 130), (x, 130), (x, 160)])
        fig.text(x, 188, name, 30, color, 800)

    def wait(x, y, count):  # one dot for each moment
        fig.route(
            [(x, y), (x, y + 12 * (count - 1) + 0.1)], "gray", DOTS, 4.5, head=False
        )

    # At the left the seven lines of the answer come one by one.
    first, step, high = 250, 50, 38
    wait(left, 226, 2)
    fig.node(
        left - width / 2,
        first,
        width,
        high,
        "اولین بخش",
        color="amber",
        kind="solid",
        size=26,
        r=10,
    )
    for i, share in enumerate((1, 0.86, 0.94, 0.78, 0.9, 0.5), 1):
        y = first + i * step
        wait(left, y - (step - high) / 2, 1)
        fig.node(left - width / 2, y, width, high, r=10)
        fig.lines(
            left + width / 2 - 22, y + high / 2, (width - 44) * share, 1, "gray", last=1
        )
    # At the right nothing appears for a long time, then the same seven lines come
    # together.
    end = first + 6 * step + high
    wait(right, 226, 6)
    fig.icon("clock", right, 336, 54, "gray")
    wait(right, 386, 5)
    fig.node(right - width / 2, end - 134, width, 134)
    fig.lines(right + width / 2 - 22, end - 109, width - 44, 7, "gray", 14, 0.5)
    fig.route([(24, end + 17), (696, end + 17)], "main", DASHES, 3.2, head=False)
    fig.label(360, end + 54, "پاسخ کامل", "flag", "main", 28)
    return fig


@figure("vis-11-production-llm-architecture")
def gateway() -> Fig:
    """Every request goes through the gateway: it holds the cache, the way to a model
    and the logs."""
    fig = canvas(672)
    fig.panel(24, 24, 112, 624)
    fig.icon("chart", 80, 286, 50, "gray")
    fig.text(80, 340, "لاگ و\nارزیابی", 27, "gray", 700)
    app = fig.node(486, 24, 210, 84, "اپ", "", "screen", "main", size=34)
    cache = fig.node(196, 24, 210, 84, "کش معنایی", "", "database", "violet", size=26)
    gate = fig.node(196, 164, 500, 108, "گیت‌وی", "", "server", "amber", "solid", 40)
    fig.link(app, gate, "b t.79")
    fig.link(cache, gate, "b t.21", both=True)
    fig.link(cache, app, "r l", color="violet", dash=DASHES)
    router = fig.diamond(446, 378, 236, 124, "مسیریاب", "amber", 28)
    fig.link(gate, router)
    main, spare = (
        fig.machine(622, 555, 57, "مدل", 27),
        standby(fig, 446, 555, 57, "مدل", 27),
    )
    engine = fig.node(
        196,
        498,
        148,
        150,
        "موتور سرو",
        "",
        "gpu",
        "amber",
        size=26,
        stack=True,
        icon_size=52,
    )
    for model, name, color in ((main, "اصلی", INK), (spare, "پشتیبان", "gray")):
        fig.text(model.cx, 637, name, 27, color, 700)
    for target in (spare, main, engine):
        fig.route([router.side("b"), (446, 466), (target.cx, 466), (target.cx, 491)])
    fig.link(main, spare, "l r", dash=DASHES)
    for y, target in ((218, gate), (378, router), (573, engine)):
        fig.route([(target.x - 7, y), (143, y)], "gray", DOTS, 3.6)
    return fig


@figure("vis-12-function-calling-sequence")
def sequence() -> Fig:
    """The model only asks for the tool: the program checks the permission and runs the
    function."""
    fig = canvas(800)
    user, model, app = 600, 360, 120
    for x, color in ((user, "main"), (model, "amber"), (app, "main")):
        fig.divide(x, 166, x, 776, COLORS[color][0])
    fig.node(user - 90, 40, 180, 92, "کاربر", "", "user", "main", size=30)
    fig.machine(model, 86, 66, "مدل", 30)
    fig.node(app - 90, 40, 180, 92, "برنامه", "", "code", "main", size=30)

    def badge(x, y, number, color):
        fig.dot(x, y, 18, color)
        fig.text(x, y + 1, number, 25, on(color), 800)

    steps = [
        ("۱", 246, user, model, "", "chat", "main"),
        ("۲", 352, model, app, "فراخوانی ابزار", "wrench", "amber"),
        ("۴", 630, app, model, "نتیجه ابزار", "doc", "main"),
        ("۵", 736, model, user, "جواب نهایی", "ok", "amber"),
    ]
    for number, y, start, end, name, icon, color in steps:
        way = 1 if end > start else -1
        fig.route([(start + 16 * way, y), (end - 12 * way, y)], color, width=3.2)
        if name:
            fig.label((start + end) / 2, y - 36, name, icon, color, 26)
        else:  # any text of the user
            fig.icon(icon, 526, y - 36, 38, color)
            fig.lines(494, y - 43, 84, 2, color, 15)
        badge(start, y, number, color)
    run = fig.node(app - 100, 416, 200, 138, kind="solid")
    fig.icon("shield", app + 48, 464, 50, WHITE)
    fig.route([(app + 14, 464), (app - 14, 464)], WHITE, width=3.2)
    fig.icon("gear", app - 48, 464, 50, WHITE)
    fig.text(app, 520, "اجرای تابع", 29, WHITE, 800)
    badge(run.x + run.w + 32, run.cy, "۳", "main")
    return fig


@figure("vis-13-mcp-architecture")
def protocols() -> Fig:
    """One host holds one client for each server; the talk between two agents is another
    protocol."""
    fig = canvas(590)
    fig.panel(448, 24, 248, 382, color="main")
    fig.label(572, 60, "Host", "screen", "main", 30)
    for y, way, place, dash in (
        (158, "Stdio", "محلی", None),
        (322, "HTTP", "راه دور", DASHES),
    ):
        client = fig.node(
            472, y - 58, 200, 116, "Client", "", "link", "main", "solid", 30
        )
        server = fig.node(24, y - 66, 248, 132, color="amber")
        fig.text(server.cx, y - 28, "Server", 30, INK, 800)
        fig.text(server.cx, y + 28, "ابزار و داده", 26, "gray", 600)
        fig.icon("wrench", server.cx + 84, y + 27, 36, "amber")
        fig.icon("doc", server.cx - 84, y + 27, 36, "amber")
        fig.link(client, server, "l r", both=True, dash=dash, color=INK)
        fig.text(360, y - 28, way, 28, INK, 700)
        fig.text(360, y + 30, place, 26, "gray", 600)
    fig.divide(24, 438, 696, 438, COLORS["gray"][0])
    one = fig.node(448, 470, 248, 96, "ایجنت الف", "", "robot", "violet", size=28)
    two = fig.node(24, 470, 248, 96, "ایجنت ب", "", "robot", "violet", size=28)
    fig.link(one, two, "l r", both=True, color=INK)
    fig.text(360, 490, "A2A", 28, INK, 700)
    return fig


@figure("vis-14-structured-output-validation")
def validation() -> Fig:
    """Only a valid output passes; a broken one goes back to the model, three attempts
    at most."""
    fig = canvas(800)
    schema = fig.node(372, 24, 324, 84, "Schema", "", "list", "amber", size=32)
    text = fig.node(24, 24, 324, 84, color="main")
    fig.icon("chat", 300, 66, 44, "main")
    fig.lines(258, 50, 200, 3, "main", 16)
    model = fig.machine(360, 238, 66, "مدل", 31)
    for source in (schema, text):
        fig.route([source.side("b"), (source.cx, 134), (360, 134), model.side("t")])
    check = fig.diamond(360, 406, 216, 124, "اعتبارسنجی", "amber", 27)
    left = fig.diamond(360, 606, 216, 144, "تلاش\nباقیه؟", "amber", 27)
    small = {"size": 26, "stack": True, "icon_size": 44}
    result = fig.node(
        24, 348, 164, 116, "آبجکت نهایی", "", "ok", "teal", "solid", **small
    )
    error = fig.node(24, 548, 164, 116, "گزارش خطا", "", "warn", "red", **small)
    again = fig.node(
        532,
        348,
        164,
        116,
        "تلاش دوباره",
        "",
        "loop",
        "amber",
        "line",
        dash=DASHES,
        **small,
    )
    limit = fig.node(190, 718, 340, 58, "حداکثر ۳ تلاش در مجموع", color="gray", size=26)
    fig.link(model, check)
    fig.link(check, result, color="teal")
    fig.link(check, left, color="red")
    fig.link(left, error, color="red")
    fig.link(left, again, "r b", color="amber", dash=DASHES)
    fig.link(again, model, "t r", color="amber", dash=DASHES)
    fig.link(limit, left, "t b")
    fig.text(229, 374, "معتبر", 25, "teal", 700)
    fig.text(412, 500, "نامعتبر", 26, "red", 700)
    fig.text(222, 578, "نه", 26, "red", 700)
    fig.text(520, 578, "بله", 26, "amber", 700)
    return fig


@figure("vis-15-agent-loop")
def agent_loop() -> Fig:
    """The agent goes round until it knows enough, or until it has no attempt left."""
    fig = canvas(740)
    ask = fig.node(24, 24, 672, 74, "سوال", "", "question", kind="black", size=32)
    think = thought(fig, 580, 190, 1.22, "فکر")
    act = fig.node(24, 148, 232, 84, "عمل", "", "wrench", "amber", size=32)
    see = fig.node(24, 492, 232, 84, "مشاهده", "", "eye", "amber", size=32)
    more = fig.diamond(580, 358, 232, 140, "تلاش\nمونده؟", "gray", 27)
    enough = fig.diamond(580, 534, 232, 120, "کافیه؟", "gray", 30)
    answer = fig.node(24, 640, 672, 76, "پاسخ نهایی", "", "ok", "teal", "solid", 32)
    stop = fig.node(
        206,
        302,
        176,
        112,
        "گزارش ناتمام",
        "",
        "flag",
        "red",
        size=26,
        stack=True,
        icon_size=42,
    )
    fig.route([(580, ask.y + ask.h + 7), think.side("t")])
    for one, two, sides in (
        (think, act, "l r"),
        (act, see, "b t"),
        (see, enough, "r l"),
        (enough, more, "t b"),
        (more, think, "t b"),
    ):
        fig.link(one, two, sides, color="amber", width=3.4)
    fig.link(more, stop, "l r", color="red", width=3.4)
    fig.route([enough.side("b"), (580, answer.y - 7)], "teal", width=3.4)
    fig.text(610, 266, "آره", 27, "amber", 700)
    fig.text(607, 450, "نه", 27, "amber", 700)
    fig.text(430, 330, "نه", 27, "red", 700)
    fig.text(610, 616, "آره", 27, "teal", 700)
    return fig


@figure("vis-16-agent-architectures")
def architectures() -> Fig:
    """The simple loop goes back to the tool, ReAct goes back to a thought, the third
    one goes back to its plan."""
    fig = canvas(808)
    simple, react, plan = 596, 360, 124
    for x, name in (
        (simple, "حلقه ساده"),
        (react, "ReAct"),
        (plan, "برنامه‌ریزی و اجرا"),
    ):
        fig.panel(x - 106, 18, 212, 772)
        fig.text(x, 54, name, 26, INK, 800)
        fig.dot(x, 106, 21, "main")
        fig.icon("chat", x, 107, 24, WHITE, 2.6)
        fig.dot(x, 748, 21, "teal")
        fig.icon("check", x, 748, 24, WHITE, 3)
    back = {"color": "amber", "width": 3.4}

    fig.route([(simple, 134), (simple, 351)])
    fig.node(simple - 94, 358, 188, 68, "ابزار", "", "wrench", "amber", size=27)
    fig.route([(simple + 68, 433), (simple + 68, 553)])
    fig.node(
        simple - 94,
        560,
        188,
        68,
        "نتیجه ابزار",
        "",
        "doc",
        "amber",
        size=25,
        icon_size=30,
    )
    fig.route([(simple - 68, 553), (simple - 68, 433)], **back)
    fig.text(simple, 474, "هنوز ابزار\nلازمه", 25, "amber", 700)
    fig.route([(simple, 635), (simple, 652)], "teal", head=False)
    fig.text(simple, 672, "جواب آماده‌ست", 25, "teal", 700)
    fig.route([(simple, 692), (simple, 720)], "teal")

    fig.route([(react, 134), (react, 157)])
    thought(fig, react, 207)
    fig.route([(react + 40, 257), (react + 40, 339)])
    fig.node(react - 14, 346, 108, 92, icon="wrench", color="amber", icon_size=54)
    fig.route([(react + 40, 445), (react + 40, 553)])
    fig.node(react - 94, 560, 188, 68, "مشاهده", "", "eye", "amber", size=27)
    fig.route([(react - 68, 553), (react - 68, 257)], **back)
    fig.route([(react, 635), (react, 720)], "teal")

    fig.route([(plan, 134), (plan, 157)])
    fig.node(plan - 94, 164, 188, 68, "نقشه", "", "list", "violet", size=27)
    fig.route([(plan + 49, 239), (plan + 49, 269)])
    fig.panel(plan - 46, 276, 140, 240, color="amber")
    fig.text(plan - 14, 396, "اجرا", 25, "amber", 700)
    steps = [
        fig.node(
            plan + 16, 289 + i * 80, 66, 54, icon=icon, color="amber", icon_size=34
        )
        for i, icon in enumerate(("target", "puzzle", "check"))
    ]
    for one, two in zip(steps, steps[1:], strict=False):
        fig.link(one, two, "b t", gap=4, width=2.2)
    fig.route([(plan + 49, 523), (plan + 49, 553)])
    fig.node(plan - 94, 560, 188, 68, "بازبینی", "", "search", "violet", size=27)
    fig.route([(plan - 68, 553), (plan - 68, 239)], **back)
    fig.route([(plan, 635), (plan, 720)], "teal")
    return fig


@figure("vis-17-multi-agent-team")
def team() -> Fig:
    """Each agent has one job, and the editor sends the text back until it is good."""
    fig = canvas(610)
    boss = fig.node(220, 24, 280, 92, "مدیر پروژه", "", "robot", kind="black", size=32)
    fig.route([boss.side("b"), (360, 150)], head=False)
    split = fig.chip(360, 172, "تقسیم کار", "gray", 26)
    roles = [
        ("محقق", "search", "main"),
        ("نویسنده", "pencil", "amber"),
        ("ویرایشگر", "ok", "violet"),
    ]
    finder, writer, editor = (
        fig.node(
            512 - i * 244,
            244,
            184,
            142,
            name,
            "",
            icon,
            color,
            size=30,
            stack=True,
            icon_size=56,
        )
        for i, (name, icon, color) in enumerate(roles)
    )
    fig.route([(434, 172), (finder.cx, 172), finder.side("t")])
    fig.route([(286, 172), (editor.cx, 172), editor.side("t")])
    fig.link(split, writer)
    fig.link(finder, writer, color=INK, width=3.4)
    fig.link(writer, editor, color=INK, width=3.4)
    fig.route([(152, 393), (152, 446), (360, 446), (360, 393)], "violet", DASHES, 3.4)
    fig.label(456, 432, "بازخورد", "chat", "violet", 28)
    output = fig.node(24, 504, 672, 82, "خروجی نهایی", "", "doc", "teal", "solid", 32)
    fig.route([(80, 393), (80, output.y - 7)], "teal", width=3.4)
    return fig


@figure("vis-18-prompt-injection-paths")
def injection() -> Fig:
    """Foreign text and the valid instruction end up side by side in the same
    context."""
    fig = canvas(746)
    right, middle, left = 592, 360, 128
    fig.node(
        right - 104,
        24,
        208,
        124,
        "کاربر",
        "",
        "user",
        "main",
        size=30,
        stack=True,
        icon_size=50,
    )
    fig.node(middle - 104, 24, 208, 124, color="main")
    for x, icon in ((middle + 60, "globe"), (middle, "doc"), (middle - 60, "mail")):
        fig.icon(icon, x, 66, 44, "main")
    fig.text(middle, 118, "وب / PDF / ایمیل", 25, "main", 700)
    fig.node(
        left - 104,
        24,
        208,
        124,
        "دستور معتبر",
        "",
        "shield",
        "teal",
        size=28,
        stack=True,
        icon_size=50,
    )
    for x, name, end in (
        (right, "تزریق مستقیم", 337),
        (middle, "تزریق غیرمستقیم", 243),
    ):
        fig.route([(x, 155), (x, 172)], "red", head=False, width=3.4)
        fig.chip(x, 194, name, "red", 24)
        fig.route([(x, 218), (x, end)], "red", width=3.4)
    fig.node(
        middle - 104,
        250,
        208,
        54,
        "داده غیرقابل‌اعتماد",
        color="red",
        kind="solid",
        size=24,
        r=12,
    )
    fig.route([(middle, 311), (middle, 337)], "red", width=3.4)
    fig.route([(left, 155), (left, 337)], "teal", width=3.4)
    context = fig.panel(24, 344, 672, 192, color="violet")
    fig.text(context.cx, 382, "کانتکست", 30, "violet", 800)
    for x, color, icon in (
        (right, "red", "warn"),
        (middle, "red", "warn"),
        (left, "teal", "ok"),
    ):
        fig.rect(x - 92, 420, 184, 90, color, r=12, width=2.2, hatch=x == middle)
        fig.icon(icon, x + 56, 465, 40, color)
        fig.lines(x + 22, 452, 88, 3, color, 14)
    fig.link(context, fig.machine(360, 650, 72, "مدل", 34), "b t")
    return fig
