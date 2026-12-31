"""Pictures 35 to 42 of the practical book."""

from shapes import ICONS, Box

from figlib import BLACK, COLORS, EDGE, INK, PANEL, WHITE, Fig, canvas, figure, on

DASH = "10 8"
# Icons that only these pictures need, in the same 24 x 24 box as the others.
ICONS.update(
    {
        "cap": "M4 4h16M12 20.500V8.500M7 13.500l5-5 5 5",
        "field": "M2.500 7h19v10h-19zM6 10v4",
        "button": "M5 7h14a5 5 0 0 1 0 10H5a5 5 0 0 1 0-10zM8.500 12h7",
        "plane": (
            "M2.500 12c0-1 1-1.800 2.300-1.800h5L15 3h2.200l-2.600 "
            "7.200H19l1.800-2.400h1.700L21.200 12l1.300 4.200h-1.700L19 13.800h-4.400"
            "L17.200 21H15l-5.200-7.200h-5c-1.300 0-2.300-.800-2.300-1.800z"
        ),
        "map": (
            "M3 6l6-2.500 6 2.500 6-2.500v14l-6 2.500-6-2.500-6 2.500zM9 3.500v14M15 "
            "6v14"
        ),
        "bug": (
            "M8.500 8a3.500 3.500 0 0 1 7 0M7 8.500h10v6a5 5 0 0 1-10 0zM12 8.500v11M7 "
            "12.500H2.500M17 12.500h4.500M7.500 16.500L4 19.500M16.500 16.500l3.500 "
            "3M7 9L4 6M17 9l3-3"
        ),
        "diff": "M3 4h18v16H3zM12 4v16M5.500 12h4M14.500 12h4M16.500 10v4",
        "phone": "M7 2.500h10v19H7zM11 18h2",
        "tilt": (
            "M12 4v16M7.500 20h9M5 9l14-4M5 9l-3 6.500a3 3 0 0 0 6 0zM19 5l-3 6.500a3 "
            "3 0 0 0 6 0z"
        ),
        "consent": (
            "M5.400 8a3.600 3.600 0 1 0 7.200 0a3.600 3.600 0 1 0-7.200 0M2.500 20c0-4 "
            "2.800-6.500 6.500-6.500 1.300 0 2.500.300 3.500.900M14 18l3 3 5-6"
        ),
    }
)


def border(fig: Fig, x, y, w, h, color="gray", dash=DASH, foot=True, r=22) -> None:
    """A dashed outline around other shapes: a limit, not a box. Without a foot it ends
    on the box below it."""
    line = COLORS[color][0]
    way = (
        f"M{x} {y + h - r * foot}V{y + r}a{r} {r} 0 0 1 {r} {-r}H{x + w - r}a{r} {r} 0 "
        f"0 1 {r} {r}V{y + h - r * foot}"
    )
    if foot:
        way += f"a{r} {r} 0 0 1 {-r} {r}H{x + r}a{r} {r} 0 0 1 {-r} {-r}z"
    fig.raw(
        f'<path class="art" d="{way}" fill="{PANEL}" '
        f'stroke="{line}" stroke-width="2.4" '
        f'stroke-dasharray="{dash}" stroke-linecap="round"/>'
    )


def gate(fig: Fig, cx, cy, w, h, title, color="amber", size=27) -> Box:
    """A decision in the strong color: the most important one of the picture."""
    points = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
    fig.raw(
        f'<polygon class="art" points="{points}" fill="{COLORS[color][0]}" '
        f'stroke="{COLORS[color][0]}" '
        f'stroke-width="6" stroke-linejoin="round"/>'
    )
    for i, line in enumerate(rows := title.split("\n")):
        y = cy + (i - (len(rows) - 1) / 2) * size * 1.36
        fig.text(cx, y, line, size, on(color), 750)
    return Box(cx - w / 2, cy - h / 2, w, h)


def tile(fig: Fig, x, y, w, h, title, icon, color, size=27) -> Box:
    """A box with its icon at a fixed height, so that one and two lines of text stay
    aligned in a row."""
    box = fig.node(x, y, w, h, color=color)
    fig.icon(icon, box.cx, y + 37, 42, color)
    for i, line in enumerate(rows := title.split("\n")):
        fig.text(
            box.cx,
            y + h - 47 + (i - (len(rows) - 1) / 2) * size * 1.36,
            line,
            size,
            color,
            700,
        )
    return box


def stop(fig: Fig, x, y) -> None:
    """The way ends here."""
    fig.dot(x, y, 21, "red")
    fig.icon("cross", x, y, 26, WHITE, 3.2)


@figure("vis-35-cost-optimization-flow")
def cost() -> Fig:
    """Five golden levers cut the cost together, and the monitor corrects the
    routing."""
    fig = canvas(880)
    border(fig, 18, 18, 684, 767, "violet", "2 9", foot=False)
    request = fig.node(
        492, 40, 192, 104, "درخواست", "", "send", kind="black", size=27, stack=True
    )
    short = fig.node(
        264,
        40,
        192,
        104,
        "پرامپت کوتاه",
        "",
        "scissors",
        "amber",
        "solid",
        27,
        stack=True,
    )
    cache = fig.node(
        36, 40, 192, 104, "کش", "", "database", "amber", "solid", 27, stack=True
    )
    fig.link(request, short)
    fig.link(short, cache)
    router = gate(fig, 388, 266, 204, 116, "مسیریابی")
    batch = fig.node(532, 230, 152, 72, "Batch", "", "layers", "amber", "solid", 27)
    fig.link(cache, router, "b t", at=0.42)
    fig.link(batch, router)
    fig.node(92, 384, 592, 62, "سقف خروجی", "", "cap", "amber", "solid", 28)
    strong, light = (
        fig.machine(172, 566, 78, "مدل\nقوی", 29),
        fig.machine(604, 566, 60, "مدل\nسبک", 25),
    )
    enough = fig.diamond(388, 566, 178, 126, "کیفیت\nکافی", "main", 26)
    for model in (strong, light):
        fig.route([(388, 331), (388, 350), (model.cx, 350), (model.cx, 377)])
        fig.route([(model.cx, 453), (model.cx, model.y - 7)])
    fig.link(light, enough)
    fig.link(enough, strong, color="red")
    fig.icon("cross", 276, 540, 24, "red", 3)
    output = fig.node(281, 692, 403, 72, color="teal")
    fig.icon("doc", 644, 728, 42, "teal")
    fig.lines(606, 716, 290, 2, "teal", 24, 0.6, 5)
    fig.route([(388, 636), (388, 685)], "teal")
    fig.icon("check", 416, 656, 26, "teal", 3)
    fig.link(strong, output, "b l", color="teal")
    fig.node(18, 790, 684, 72, "پایش هزینه", "", "coins", "violet", size=29)
    fig.route([(54, 783), (54, 266), (279, 266)], "violet")
    fig.route([(54, 566), (87, 566)], "violet")
    fig.label(164, 238, "بازبینی", "search", "violet", 26)
    return fig


@figure("vis-36-safe-generative-ui")
def interface() -> Fig:
    """The model gives only a definition: two safe ways lead to the interface, free code
    is blocked."""
    fig = canvas(876)
    request = fig.node(
        486, 32, 214, 104, "درخواست کاربر", "", "user", "main", size=27, stack=True
    )
    model = fig.machine(360, 84, 62, "مدل", 28)
    definition = fig.node(
        20, 32, 214, 104, "تعریف رابط", "", "layout", kind="black", size=27, stack=True
    )
    fig.link(request, model)
    fig.link(model, definition)
    # way 1: only the allowed components
    describe = fig.node(
        410, 222, 290, 82, "توصیف ساختاریافته", "", "list", "teal", size=26
    )
    allowed = fig.node(410, 344, 290, 132, color="teal", kind="solid")
    fig.text(555, 374, "اجزای مجاز", 27, WHITE, 700)
    for i, icon in enumerate(("doc", "table", "button", "field")):
        x = 627 - i * 67
        fig.rect(x, 402, 57, 56, WHITE, WHITE, 9, 0)
        fig.icon(icon, x + 28.5, 430, 36, INK)
    client = fig.node(410, 516, 290, 82, "رندر کلاینت", "", "screen", "teal", size=27)
    # way 2: a finished app behind a fence with two gates
    app = fig.node(20, 222, 214, 168, color="violet")
    pale = COLORS["violet"][2]
    fig.rect(79, 244, 96, 78, pale, "none", 9, 2.6)
    fig.path([(79, 264), (175, 264)], pale, 2.6)
    for x in (91, 101, 111):
        fig.dot(x, 254, 1.6, pale)
    fig.rect(90, 275, 28, 36, pale, "none", 4, 2.6)
    fig.lines(164, 280, 34, 3, "violet", 13, 0.6, 3.4)
    fig.text(127, 356, "اپ آماده", 27, INK, 750)
    frame = fig.node(20, 430, 214, 168, color="violet")
    fig.rect(38, 450, 178, 128, "violet", "none", 10, 2.4, "7 7")
    for y in (450, 578):
        fig.dot(127, y, 7, "violet")
    fig.icon("lock", 127, 490, 42, "violet")
    fig.text(127, 543, "iframe ایزوله", 26, INK, 750)
    for a, b in ((describe, allowed), (allowed, client), (app, frame)):
        fig.link(a, b)
    # free code is not a way
    fig.route([(127, 143), (127, 215)])
    fig.route([(127, 178), (555, 178), (555, 215)])
    fig.route([(322, 180), (322, 322)], "red")
    fig.node(
        258,
        350,
        128,
        132,
        "کد دلخواه",
        "",
        "code",
        "red",
        size=25,
        stack=True,
        icon_size=46,
    )
    stop(fig, 322, 350)
    # the interface has the allowed components, and the user decides about the action
    ui = fig.node(330, 660, 370, 192, color="teal")
    fig.label(515, 692, "رابط تعاملی", "mouse", "teal", 27)
    fig.rect(350, 722, 330, 56, WHITE, WHITE, 10, 0)
    for x in (654, 376):
        fig.icon("pin", x, 750, 34, INK)
    for x in (400, 542):
        fig.divide(x, 750, x + 88, 750, COLORS["gray"][0])
    fig.icon("plane", 515, 750, 38, INK)
    fig.rect(484, 790, 196, 42, WHITE, WHITE, 10, 0)
    fig.path([(500, 806), (508, 815), (516, 806)], INK, 3)
    fig.lines(662, 811, 84, 1)
    fig.rect(350, 790, 122, 42, "teal", COLORS["teal"][0], 10, 0)
    fig.icon("check", 411, 811, 28, WHITE, 3)
    fig.link(client, ui, "b t.608")
    fig.link(frame, ui, "b t.2", at=0.42)
    confirm = fig.node(
        136,
        697,
        156,
        118,
        "تأیید کاربر",
        "",
        "ok",
        "main",
        size=26,
        stack=True,
        icon_size=46,
    )
    fig.link(ui, confirm)
    fig.dot(60, 756, 38, "teal")
    fig.icon("send", 58, 758, 42, WHITE)
    fig.route([(129, 756), (105, 756)])
    return fig


@figure("vis-37-safe-coding-agent-workflow")
def coding_agent() -> Fig:
    """Two lines of work, each with a check that can send it back; the end is always a
    report."""
    fig = canvas(876)

    def line(y, steps, question):
        """Three steps and one decision, from right to left."""
        shapes = [
            tile(fig, 568 - i * 176.7, y, 132, 148, *step, "main")
            for i, step in enumerate(steps)
        ]
        shapes.append(fig.diamond(94, y + 74, 152, 132, question, "amber", 27))
        for a, b in zip(shapes, shapes[1:], strict=False):
            fig.link(a, b)
        return shapes

    first = ("دستور\nپروژه", "folder"), ("کاوش\nریپو", "map"), ("برنامه‌ریزی", "list")
    *_, plan, _ = line(66, first, "بازبینی\nنقشه")
    fig.route([(94, 67), (94, 30), (plan.cx, 30), (plan.cx, 59)], "red")
    second = (
        ("بازتولید\nمشکل", "bug"),
        ("پیاده‌سازی", "diff"),
        ("لینت\nو تست", "terminal"),
    )
    bug, build, test, _ = line(350, second, "همه\nسبز")
    fig.route([(94, 213), (94, 244), (bug.cx, 244), (bug.cx, 343)])
    fig.route([(94, 351), (94, 308), (build.cx, 308), (build.cx, 343)], "red")
    fig.text(276, 279, "تا سقف تلاش", 26, "red", 700)
    # a second pair of eyes
    review = fig.node(
        500,
        592,
        200,
        152,
        "بازبین مستقل",
        "",
        "search",
        "gray",
        size=26,
        stack=True,
        dash=DASH,
        icon_size=50,
    )
    fig.route(
        [(test.cx, 505), (test.cx, 546), (review.cx, 546), (review.cx, 585)],
        "gray",
        DASH,
    )
    fig.route([(build.cx, 505), (build.cx, 542)], "gray", DASH, head=False)
    # two ways to an end
    report = fig.node(94, 592, 354, 152, color="teal", kind="solid")
    fig.text(report.cx, 627, "گزارش با شواهد", 29, WHITE, 800)
    for x, icon in ((374, "check"), (306, "terminal")):
        fig.rect(x, 661, 58, 62, WHITE, WHITE, 10, 0)
        fig.icon(icon, x + 29, 692, 36, INK)
    fig.node(110, 661, 186, 62, "بررسی‌نشده", "", "question", "red", size=24, r=10)
    fig.link(review, report, dash=DASH)
    fig.route([(132, 466), (132, 585)], "teal")
    fig.text(166, 542, "آره", 26, "teal", 700)
    fig.node(324, 786, 376, 66, "گزارش ناتمام", "", "warn", "red", size=28)
    fig.route([(56, 466), (56, 819), (317, 819)], "red")
    fig.text(186, 790, "سقف تلاش تموم شد", 25, "red", 700)
    return fig


@figure("vis-38-claim-verification")
def claims() -> Fig:
    """Every claim of the draft meets a source, and the scales decide where the claim
    goes."""
    fig = canvas(816)
    question = fig.node(
        560, 24, 140, 124, "سوال", "", "chat", "gray", size=28, stack=True, icon_size=44
    )
    draft = fig.node(274, 24, 246, 124, kind="black")
    fig.machine(397, 67, 33)
    fig.text(397, 122, "پیش‌نویس مدل", 28, WHITE, 700)
    extract = fig.node(
        20,
        24,
        214,
        124,
        "استخراج ادعا",
        "",
        "funnel",
        "gray",
        size=28,
        stack=True,
        icon_size=44,
    )
    fig.link(question, draft)
    fig.link(draft, extract)
    fig.text(244, 178, "ادعاها", 26, "gray", 700)
    fig.route([(127, 155), (127, 237)])
    fig.route([(127, 204), (593, 204), (593, 237)])
    fig.route([(360, 204), (360, 237)])
    # one bar: a search in the sources for each claim
    fig.node(20, 352, 680, 80, color="violet")
    fig.label(545, 392, "بازیابی منبع", "search", "violet", 28)
    fig.arrow(424, 392, 300, 392, "violet", 3)
    fig.label(170, 392, "منابع معتبر", "database", "violet", 28)
    verdicts = (
        ("پشتیبانی‌شده", "ok", "teal"),
        ("نامشخص", "question", "amber"),
        ("متناقض", "bad", "red"),
    )
    for i, (name, icon, color) in enumerate(verdicts):
        x = 486 - i * 233
        card = fig.node(x + 32, 244, 150, 66, color="gray")
        fig.dot(card.x + 122, card.cy, 10, color)
        fig.lines(card.x + 98, card.cy - 9, 74, 2, "gray", 18)
        fig.route([(card.cx, 317), (card.cx, 345)])
        fig.route([(card.cx, 439), (card.cx, 487)], "violet")
        fig.icon("doc", card.cx + 27, 460, 32, "violet")
        fig.node(x, 522, 214, 98, color=color)
        fig.label(card.cx, 584, name, icon, color, 26)
        fig.dot(card.cx, 522, 28, color)
        fig.icon("scales", card.cx, 522, 36, on(color))
        fig.route([(card.cx, 627), (card.cx, 667)], color)
    # the answer names its sources and its open points
    fig.node(253, 674, 447, 118, color="teal", kind="solid")
    fig.text(593, 711, "پاسخ با منبع", 28, WHITE, 800)
    for x in (572, 614):
        fig.icon("link", x, 757, 32, WHITE)
    fig.node(268, 689, 186, 88, "بیان عدم\nقطعیت", color="amber", size=26, r=10)
    fig.node(
        20,
        674,
        214,
        118,
        icon="trash",
        color="red",
        kind="line",
        dash=DASH,
        icon_size=52,
    )
    return fig


@figure("vis-39-lost-in-the-middle")
def middle() -> Fig:
    """The model sees both ends of a long context well and its middle badly; four ways
    help."""
    fig = canvas(784)
    gold = COLORS["amber"][0]

    def cells(right, y, w, h, gap, levels, r=8):
        """A context of equal parts. The level is the light on each part, the first part
        is at the right."""
        for i, level in enumerate(levels):
            fig.raw(
                f'<rect class="art" x="{right - (i + 1) * w - i * gap:.1f}" '
                f'y="{y}" width="{w}" height="{h}" rx="{r}" '
                f'fill="{gold}" fill-opacity="{level}" stroke="{gold}" '
                f'stroke-opacity="{min(1, level + 0.25):.2f}" stroke-width="2"/>'
            )

    model = fig.machine(360, 86, 62)
    fig.icon("eye", 360, fig.screen_y(86, 62), 48, WHITE, 1.9)
    for side, x in (("r", 666), ("l", 54)):
        fig.route([model.side(side), (x, 86), (x, 207)], "amber", width=5)
    fig.route([(360, 155), (360, 207)], "gray", "7 8", 2.4)
    for x in (283, 437):
        fig.route([(360, 180), (x, 180), (x, 207)], "gray", "7 8", 2.4)
    fig.text(552, 168, "کانتکست بلند", 28, INK, 700)
    cells(700, 214, 68, 74, 8.5, (1, 0.5, 0.26, 0.12, 0.05, 0.12, 0.26, 0.5, 1))
    for x, color in ((666, BLACK), (360, COLORS["gray"][0]), (54, BLACK)):
        fig.icon("star", x, 251, 42, color)
    for x in (589.5, 130.5):
        fig.icon("doc", x, 251, 38, "amber")
    for x, name, color in (
        (666, "ابتدا", "amber"),
        (360, "میانه", "gray"),
        (54, "انتها", "amber"),
    ):
        fig.text(x, 312, name, 26, color, 700)
    fig.node(
        150,
        392,
        420,
        74,
        "استفاده بهتر از کانتکست",
        color="teal",
        kind="solid",
        size=28,
    )
    fig.route([(666, 334), (666, 429), (577, 429)], "amber", width=5)
    fig.route([(54, 334), (54, 429), (143, 429)], "amber", width=5)
    fig.route([(360, 334), (360, 385)], "gray", width=2.4)
    fig.icon("doc", 389, 357, 30, COLORS["gray"][0])
    # four ways
    names = "اطلاعات مهم اول", "اطلاعات مهم آخر", "خلاصه", "بازیابی"
    for i, name in enumerate(names):
        x, y = 384 - i % 2 * 364, 520 + i // 2 * 124
        way = fig.node(x, y, 316, 108, color="main")
        fig.text(way.cx, y + 30, name, 27, "main", 700)
        fig.route(
            [
                (way.x - 5 if i % 2 == 0 else way.x + 321, way.cy),
                (360, way.cy),
                (360, 473),
            ],
            "teal",
            width=4,
        )
        if i < 2:
            lights = [0.12] * 5
            lights[-i] = 1
            cells(way.cx + 105, y + 58, 38, 32, 5, lights, 5)
            fig.icon("star", way.cx + 86 - 172 * i, y + 74, 24, BLACK)
    for x, name, size in ((594, "docs", 42), (490, "doc", 36)):
        fig.icon(name, x, 720, size, "main")
    fig.arrow(566, 720, 516, 720, "main", 2.8)
    fig.icon("docs", 202, 720, 42, "main")
    fig.icon("search", 154, 721, 40, "amber")
    return fig


def bubble(fig: Fig, x, y, w, h, color="gray", r=12) -> Box:
    """A message of the user: the tail points to the right."""
    line, tint, _ = COLORS[color]
    fig.raw(
        f'<path class="art" d="M{x + r} {y}H{x + w - r}a{r} {r} 0 0 1 {r} '
        f"{r}V{y + h - r}a{r} {r} 0 0 1 {-r} {r}"
        f"l3 12l-24 -12H{x + r}a{r} {r} 0 0 1 {-r} {-r}V{y + r}a{r} {r} 0 0 1 {r} "
        f'{-r}z" '
        f'fill="{tint}" stroke="{line}" stroke-width="2.2" stroke-linejoin="round"/>'
    )
    return Box(x, y, w, h)


@figure("vis-40-phrasing-sensitivity")
def phrasing() -> Fig:
    """Above: many wordings give many answers. Below: a template and an example give one
    form, and a test checks it."""
    fig = canvas(830)
    goal = fig.node(
        586,
        122,
        114,
        164,
        "یک\nمنظور",
        "",
        "target",
        "main",
        "solid",
        28,
        stack=True,
        icon_size=50,
    )
    fig.machine(304, 392, 74, "مدل", 34)
    middle = goal.cy
    # above: four wordings, four different answers
    fig.text(472, 38, "بیان‌های متفاوت", 26, "gray", 700)
    fig.text(102, 38, "خروجی ناپایدار", 26, "red", 700)
    fig.route([(579, middle), (564, middle)], head=False)
    fig.route([(390, middle), (304, middle), (304, 311)])
    wordings = (0.95, 0.5), (0.45, 0.95), (0.7, 0.35), (0.95, 0.75)
    forms = "image", "chart", "table", "layout"
    for i, (one, two) in enumerate(wordings):
        y = 66 + i * 73
        said = bubble(fig, 412, y, 116, 56)
        for k, part in enumerate((one, two)):
            fig.lines(512, y + 20 + 17 * k, 84 * part, 1, last=1)
        fig.route([(564, middle), (564, said.cy), (535, said.cy)])
        fig.route([(405, said.cy), (390, said.cy), (390, middle)], head=False)
        got = fig.node(20, y, 164, 56, color="red", r=12)
        left = i % 2
        fig.icon(forms[i], 48 if left else 156, got.cy, 34, "red")
        for k, part in enumerate((two, one)):
            fig.lines(
                166 if left else 126, y + 20 + 17 * k, 86 * part, 1, "red", last=1
            )
        fig.route([(223, 341), (210, 341), (210, got.cy), (191, got.cy)], "red")
    # below: the same form each time
    guide = fig.node(400, 482, 300, 202, color="teal")
    for x, name, icon in ((625, "مثال", "chats"), (475, "قالب ثابت", "layout")):
        fig.icon(icon, x, 556, 64, "teal", 1.7)
        fig.text(x, 628, name, 28, "teal", 700)
    fig.divide(550, 510, 550, 660, COLORS["teal"][0])
    fig.route([guide.side("l"), (304, guide.cy), (304, 473)], "teal")
    fig.text(110, 454, "خروجی یکدست‌تر", 26, "teal", 700)
    for i in range(3):
        same = fig.node(20, 482 + i * 73, 164, 56, color="teal", r=12)
        fig.icon("ok", 156, same.cy, 34, "teal")
        fig.lines(126, same.y + 20, 86, 2, "teal", 17)
        fig.route([(223, 443), (210, 443), (210, same.cy), (191, same.cy)], "teal")
    test = fig.node(20, 728, 680, 78, color="amber", kind="solid")
    fig.label(540, test.cy, "تست چند بیان", "search", BLACK, 28, 800)
    fig.label(180, test.cy, "سنجش پایداری", "chart", BLACK, 28)
    fig.divide(360, 744, 360, 790, BLACK)
    fig.route([(102, 691), (102, 721)], "teal")
    return fig


@figure("vis-41-data-privacy-boundary")
def privacy() -> Fig:
    """Raw data stops at the border of the service; only clean and encrypted data goes
    in."""
    fig = canvas(898)

    def rows(x, clean):
        """The same four kinds of data before and after the cleaning, x is the
        center."""
        pen = WHITE if clean else "main"
        for i, icon in enumerate(("user", "phone", "key", "doc")):
            y = 186 + i * 36
            fig.icon(icon, x + 66, y, 29, pen)
            if clean and i < 3:
                fig.rect(
                    x - 78, y - 10, 118, 20, COLORS["gray"][0], COLORS["gray"][0], 4, 0
                )
            else:
                fig.raw(
                    f'<path class="art" d="M{x + 38} {y}h-114" '
                    f'stroke="{WHITE if clean else COLORS["main"][0]}" '
                    'stroke-width="4" stroke-linecap="round"/>'
                )

    consent = fig.node(500, 24, 200, 62, "رضایت", "", "consent", "amber", size=27)
    raw = fig.node(500, 122, 200, 206, color="main")
    fig.text(600, 149, "داده خام", 27, "main", 700)
    rows(600, False)
    least = fig.diamond(360, 225, 176, 124, "حداقل\nداده", "amber", 27)
    clean = fig.node(20, 82, 200, 246, kind="black")
    fig.text(120, 113, "حذف اطلاعات\nشخصی و حساس", 24, WHITE, 800)
    rows(120, True)
    fig.link(consent, raw)
    fig.link(raw, least)
    fig.link(least, clean, "l r.5813")
    # what is not needed never leaves
    fig.route([(360, 294), (360, 361)], "red")
    fig.icon("user", 328, 322, 30, "red")
    fig.icon("phone", 392, 322, 30, "red")
    fig.node(
        290,
        368,
        140,
        72,
        icon="trash",
        color="red",
        kind="line",
        dash=DASH,
        icon_size=42,
    )
    lock = fig.node(20, 368, 200, 72, "رمزنگاری", "", "lock", "amber", size=27)
    fig.link(clean, lock, color="teal")
    # the border
    border(fig, 20, 496, 680, 246)
    fig.route([(600, 335), (600, 468)], "red")
    stop(fig, 600, 496)
    fig.label(360, 530, "مرز سرویس", "server", "gray", 27)
    model = fig.machine(360, 636, 76, "مدل", 33)
    fig.route([(120, 447), (120, 636), (277, 636)], "teal")
    fig.node(480, 556, 200, 84, "نگهداری\nمحدود", "", "clock", "amber", size=26)
    fig.route([(580, 647), (580, 680)])
    fig.icon("trash", 580, 706, 40, "gray")
    # the way out has a filter too
    out = fig.node(250, 792, 220, 82, "فیلتر خروجی", "", "funnel", "amber", size=26)
    fig.link(model, out, color="teal")
    fig.link(
        out,
        fig.node(20, 792, 180, 82, "پاسخ", "", "doc", "teal", "solid", 28),
        color="teal",
    )
    fig.node(546, 792, 154, 82, color="red")
    fig.icon("user", 660, 833, 38, "red")
    fig.lines(630, 826, 52, 2, "red", 15)
    fig.route([(477, 833), (518, 833)], "red")
    stop(fig, 546, 833)
    return fig


@figure("vis-42-evaluation-methods-map")
def evaluation() -> Fig:
    """Four ways to judge the same outputs, each with its own kind of result, lead to
    one better decision."""
    fig = canvas(632)
    middle = 316
    for d in (12, 6):  # a pile of outputs
        fig.raw(
            f'<rect class="panel" x="{580 + d}" y="{241 - d}" width="108" '
            f'height="150" rx="14" fill="{WHITE}" '
            f'stroke="{EDGE["main"]}" stroke-width="2.2"/>'
        )
    fig.node(
        580,
        241,
        108,
        150,
        "خروجی‌ها",
        "",
        "docs",
        kind="black",
        size=24,
        stack=True,
        icon_size=48,
    )
    fig.node(
        20,
        236,
        94,
        160,
        "تصمیم\nبهتر",
        "",
        "ok",
        "teal",
        "solid",
        27,
        stack=True,
        icon_size=46,
    )
    lanes = (
        (24, "ارزیابی انسانی", "main", "کند و گرون"),
        (214, "مدل داور", "violet", "سوگیری داره"),
        (354, "متریک خودکار", "main", "فقط شباهت"),
        (494, "مقایسه جفتی", "amber", "نسبی، نه مطلق"),
    )
    for i, (y, name, color, limit) in enumerate(lanes):
        way = fig.node(288, y, 248, 114, color=color)
        fig.route([(573, middle), (560, middle), (560, way.cy), (543, way.cy)])
        if i == 1:
            fig.machine(490, way.cy, 33)  # this judge is a model
        elif i == 3:
            for x, letter in ((511, "A"), (479, "B")):
                fig.rect(x - 14, way.cy - 22, 28, 44, color, "none", 7, 2.4)
                fig.text(x, way.cy, letter, 24, color, 800)
        else:
            fig.icon("ruler" if i else "user", 490, way.cy, 54, color, 1.8)
        fig.text(374, y + 37, name, 26, INK, 750)
        fig.text(374, y + 80, limit, 24, color, 600)
        result = fig.node(176, y, 76, 114, color=color)
        fig.link(way, result)
        if i < 2:
            for k in (-1, 0, 1):
                fig.icon("star", 231, result.cy + 28 * k, 23, color)
                fig.lines(213, result.cy + 28 * k, 24, 1, color, last=1)
        else:
            fig.icon(
                "tilt" if i == 3 else "gauge", result.cx, result.cy, 52, color, 1.9
            )
        fig.route(
            [
                (169, result.cy),
                (156, result.cy),
                (156, middle),
                (138 - 17 * (i == 3), middle),
            ],
            head=i == 3,
        )
    fig.route([(302, 145), (302, 207)], "amber", DASH, 3.6)
    fig.text(433, 176, "سنجش با ارزیابی انسان", 24, "amber", 750)
    return fig
