"""Pictures 12 to 18 of the practical book."""

import math

from shapes import ICONS, Box

from figlib import COLORS, INK, WHITE, Fig, canvas, figure

DASHES = "11 9"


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


def lit_lamp(fig: Fig, cx: float, cy: float, size: float) -> None:
    """A lamp that is on: a full orange bulb with rays, so gray print shows it too."""
    k, x, y = size / 24, cx - size / 2, cy - size / 2
    fig.raw(
        f'<path class="art" d="{ICONS["bulb"]}" fill="{COLORS["amber"][0]}" '
        f'stroke="{INK}" stroke-width="1.7" stroke-linecap="round" '
        f'stroke-linejoin="round" transform="translate({x:.1f} {y:.1f}) '
        f'scale({k:.3f})"/>'
    )
    for turn in (-100, -62, -30, 30, 62, 100):
        dx, dy = math.sin(math.radians(turn)), -math.cos(math.radians(turn))
        start, end, middle = 9.6 * k, 13 * k, y + 9 * k
        fig.raw(
            f'<path class="art" d="M{cx + start * dx:.1f} {middle + start * dy:.1f}'
            f'L{cx + end * dx:.1f} {middle + end * dy:.1f}" '
            f'stroke="{INK}" stroke-width="3.4" stroke-linecap="round"/>'
        )


@figure("vis-12-function-calling-sequence")
def sequence() -> Fig:
    """The model only asks. The lamp hangs behind the program, and only the program has
    arrows to it and from it. The numbers are the four steps of the text."""
    fig = canvas(800)
    you, model, app = 636, 470, 172
    ask, call, run, lamp, tell, answer = 252, 332, 372, 566, 682, 752
    fig.node(you - 64, 42, 128, 80, "تو", size=32)
    fig.machine(model, 82, 58, "مدل", 29)
    fig.node(app - 88, 42, 176, 80, "برنامه", size=32)
    box = fig.node(
        app - 148, run, 296, 112, "اجازه داری؟\nفرمان به لامپ", "", None, "amber",
        "solid", 29,
    )  # fmt: skip

    for x, top, bottom in (
        (you, ask, answer - 92),  # the words of the messages interrupt this line
        (you, answer - 12, 778),
        (model, 152, 778),
        (app, 134, run - 8),
        (app, box.y + box.h + 8, 778),
    ):
        fig.divide(x, top, x, bottom, COLORS["main"][0])

    def badge(x, y, number):
        fig.dot(x, y, 18, "main")
        fig.text(x, y + 1, number, 25, WHITE, 800)

    def message(y, start, end, words, size=26, number=""):
        way = 1 if end > start else -1
        first = start + (22 * way if number else 0)
        fig.route([(first, y), (end - 12 * way, y)], "main", width=3.2)
        if number:
            badge(start, y, number)
        lines = words.count("\n")
        middle = 594 if you in (start, end) else (start + end) / 2
        fig.text(middle, y - 34 - lines * size * 1.5, words, size, INK, 700)

    message(ask, you, model, "لامپ اتاق خواب\nرو روشن کن.")
    message(call, model, app, 'turn_on_light("bedroom")', 24, "۱")
    message(tell, app, model, "لامپ روشنه", number="۴")
    message(answer, model, you, "لامپ اتاق خواب\nروشن شد.")
    fig.route([(68, box.y + box.h + 6), (68, lamp - 46)], "main", width=3.2)
    lit_lamp(fig, 68, lamp, 62)
    fig.route([(112, lamp), (app - 10, lamp)], "main", width=3.2)
    fig.text(74, lamp + 56, "روشنم.", 26, INK, 700)
    badge(box.x + box.w + 32, box.cy, "۲")
    badge(140, lamp + 56, "۳")
    return fig


@figure("vis-13-mcp-architecture")
def protocols() -> Fig:
    """You make the calendar server once, and two programs ask the same one."""
    fig = canvas(400)
    chat = fig.node(510, 24, 166, 96, "برنامه چت", size=27)
    mail = fig.node(510, 280, 166, 96, "دستیار ایمیل", size=27)
    middle = (chat.cy + mail.cy) / 2
    fig.path(
        [(686, chat.y), (698, chat.y), (698, mail.y + 96), (686, mail.y + 96)],
        "gray",
        2,
    )
    fig.path([(698, middle), (680, middle)], "gray", 2)
    fig.text(593, middle, "میزبان (Host)", 26, "gray", 700)
    fig.node(20, 24, 228, 352, color="amber", kind="solid")
    fig.text(134, 76, "سرور تقویم", 34, INK, 800)
    fig.text(134, 122, "(Server)", 28, INK, 700)
    fig.text(134, 176, "ساعت‌های پر\nو خالی رو\nمی‌خونه", 26, INK, 600)
    fig.rect(38, 302, 192, 50, INK, INK, 25, 0)
    fig.text(134, 327, "یه بار ساختیش", 26, WHITE, 700)
    for app in (chat, mail):
        fig.route([(503, app.cy), (255, app.cy)], "main", width=3.2, both=True)
    fig.text(379, chat.cy - 32, "پنجشنبه ۳ تا ۵ خالیه؟", 25, INK, 700)
    fig.text(379, chat.cy + 34, "۴ تا ۵ قرار داری.", 25, INK, 700)
    return fig


@figure("vis-14-structured-output-validation")
def validation() -> Fig:
    """The wall is the list of the schema. Two answers stop at it, and the wrong one of
    the list goes through. Your own words stay far from the wall."""
    fig = canvas(652)
    fig.node(
        24, 24, 672, 72, "تو گفتی: پرداخت اجاره، اولویت بالا", kind="black", size=30
    )
    wall, rows, hole = 352, (322, 438, 554), 28
    fig.rect(wall - 140, 142, 280, 112, INK, INK, 13, 0)
    fig.text(wall, 178, "توی فهرست هست؟", 28, WHITE, 800)
    fig.text(wall, 219, "high، medium، low", 26, WHITE, 600)
    for top, bottom in ((250, rows[2] - hole), (rows[2] + hole, 628)):
        fig.rect(wall - 13, top, 26, bottom - top, INK, INK, 0, 0)
    fig.text(594, 219, "جواب مدل", 27, "gray", 700)
    for y, title, sub, result in zip(
        rows,
        ("super_high", "(بدون اولویت)", "low"),
        ("(خیلی بالا)", "", "(پایین)"),
        ("توی فهرست نیست", "جاش خالیه", "قبول شد!"),
        strict=True,
    ):
        passes = y == rows[2]
        fig.node(492, y - 46, 204, 92, title, sub, size=28, dash=None if sub else "8 7")
        fig.route(
            [(485, y), (291 if passes else wall + 14, y)],
            "amber" if passes else "main",
            width=3.6,
        )
        if passes:
            fig.node(24, y - 46, 260, 92, color="amber", kind="solid")
        fig.icon("check" if passes else "cross", 252, y - 3 * passes, 38, INK, 2.6)
        size = 30 if passes else 26
        fig.text(227, y - 3 * passes, result, size, INK, 700, "right")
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
