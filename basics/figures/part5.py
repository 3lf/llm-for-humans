"""Pictures 35, 36 and 38 to 42 of the practical book."""

from shapes import ICONS, Box

from figlib import BLACK, COLORS, EDGE, INK, PANEL, WHITE, Fig, canvas, fa, figure, on

DASH = "10 8"
# Icons that only these pictures need, in the same 24 x 24 box as the others.
ICONS.update(
    {
        "cap": "M4 4h16M12 20.500V8.500M7 13.500l5-5 5 5",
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
    """Two cards of the same form. Nothing in the drawing tells that the cheap one goes
    the wrong way: the reader must find it in the words."""
    fig = canvas(372)
    cards = (
        (372, "تهران به یزد", "جمعه، ۷:۳۰", 2_400_000),
        (24, "یزد به تهران", "جمعه، ۷:۱۰", 2_100_000),
    )
    for x, way, time, price in cards:
        card = fig.node(x, 24, 324, 324)
        fig.text(card.cx, 66, way, 27, INK, 600)
        fig.text(card.cx, 110, time, 25, "gray", 500)
        fig.text(card.cx, 178, f"{fa(price)} تومن", 42, INK, 850)
        fig.node(x + 24, 244, 276, 68, "رزرو", color="amber", kind="solid", size=28)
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
    fig.machine(300, 392, 76, "مدل", 34)
    middle = goal.cy
    # above: four wordings, four different answers
    fig.text(472, 38, "بیان‌های متفاوت", 26, "gray", 700)
    fig.text(102, 38, "خروجی ناپایدار", 26, "red", 700)
    fig.route([(579, middle), (564, middle)], head=False)
    fig.route([(390, middle), (300, middle), (300, 309)])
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
        fig.route([(240, 341), (214, 341), (214, got.cy), (191, got.cy)], "red")
    # below: the same form each time
    guide = fig.node(400, 482, 300, 202, color="teal")
    for x, name, icon in ((625, "مثال", "chats"), (475, "قالب ثابت", "layout")):
        fig.icon(icon, x, 556, 64, "teal", 1.7)
        fig.text(x, 628, name, 28, "teal", 700)
    fig.divide(550, 510, 550, 660, COLORS["teal"][0])
    fig.route([guide.side("l"), (300, guide.cy), (300, 475)], "teal")
    fig.text(110, 454, "خروجی یکدست‌تر", 26, "teal", 700)
    for i in range(3):
        same = fig.node(20, 482 + i * 73, 164, 56, color="teal", r=12)
        fig.icon("ok", 156, same.cy, 34, "teal")
        fig.lines(126, same.y + 20, 86, 2, "teal", 17)
        fig.route([(240, 443), (214, 443), (214, same.cy), (191, same.cy)], "teal")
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
            for x, letter in ((508, "A"), (472, "B")):
                fig.rect(x - 16, way.cy - 22, 32, 44, color, "none", 7, 2.4)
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
    fig.text(425, 176, "سنجش با ارزیابی انسان", 24, "amber", 750)
    return fig
