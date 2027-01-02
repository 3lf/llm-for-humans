"""Pictures 12 to 15 and 18 of the practical book."""

import math

from shapes import ICONS

from figlib import COLORS, INK, WHITE, Fig, canvas, figure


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
    """One round of the trip: the train comes too late, so the thick arrow goes back for
    the bus. The three questions are the three steps of the text."""
    fig = canvas(760)
    right, left, w = 392, 24, 304
    goal = fig.node(
        24, 24, 672, 72, "هدف: فردا تا ساعت ده مشهد باشم", kind="black", size=30
    )

    def step(x, y, question, answer, h=112):
        box = fig.node(x, y, w, h)
        fig.text(box.cx, y + 36, question, 28, INK, 800)
        fig.text(box.cx, y + 77, answer, 24, INK, 500)
        return box

    need = step(right, 138, "۱. چی کم داریم؟", "پرواز لغو شده، راه دیگه چیه؟")
    act = step(left, 138, "۲. چه کاری انجام بدیم؟", "قطارهای امشب رو بگرد")
    learn = step(left, 476, "۳. چی فهمیدیم؟", "یازده صبح می‌رسه،", 148)
    fig.text(learn.cx, 589, "یه ساعت دیر", 24, INK, 800)
    late = fig.diamond(need.cx, 550, w - 8, 116, "تا ده می‌رسیم؟", size=29, kind="solid")
    more = fig.diamond(need.cx, 386, w - 8, 108, "هنوز فرصت داریم؟", "gray", 26)
    done = fig.node(
        24,
        664,
        672,
        72,
        "با این می‌رسی. رزروش کنم؟",
        color="teal",
        kind="solid",
        size=30,
    )
    stop = fig.node(
        104, 338, 216, 96, "اتوبوس رو هنوز\nچک نکردم.", color="red", size=26
    )
    x = need.cx
    fig.route([(x, goal.y + goal.h + 7), (x, need.y - 7)], "main", width=3.4)
    fig.link(need, act, "l r", "main", width=3.4)
    fig.route([(58, act.y + act.h + 7), (58, learn.y - 7)], "main", width=3.4)
    fig.link(learn, late, "r l", "main", width=3.4)
    fig.route([(x, late.y - 15), (x, more.y + more.h + 7)], "main", width=3.4)
    fig.route([(x, late.y + late.h + 9), (x, done.y - 7)], "teal", width=3.4)
    fig.link(more, stop, "l r", "red", width=3.4)
    fig.route([(x, more.y - 17), (x, need.y + need.h + 7)], "main", width=8)
    fig.text(x + 26, 292, "آره", 27, INK, 750, "left")
    fig.text(x - 26, 292, "دور بعد: اتوبوس", 29, INK, 800, "right")
    fig.text(x + 22, 466, "نه", 27, INK, 750, "left")
    fig.text(x + 22, 636, "آره", 27, "teal", 750, "left")
    fig.text(358, 356, "نه", 27, "red", 750)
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
