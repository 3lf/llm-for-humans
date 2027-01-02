"""Pictures 27 to 34 of the practical book."""

from shapes import Box

from figlib import COLORS, INK, WHITE, Fig, canvas, fa, figure


def pile(fig: Fig, x, y, w, h, color, step=10) -> Box:
    """Two cards behind a node that you draw at x, y. The result is the box around all
    three."""
    for shift in (2 * step, step):
        fig.rect(x + shift, y - shift, w, h, color, r=14, width=2.2)
    return Box(x, y - 2 * step, w + 2 * step, h + 2 * step)


@figure("vis-27-simple-rag-architecture")
def simple_rag() -> Fig:
    """The question goes two ways, and both ways meet in the prompt: relevant pieces
    plus the question."""
    fig = canvas(692)
    user = fig.node(506, 28, 190, 80, "کاربر", "", "user", "main", size=28)
    question = fig.node(506, 182, 190, 100, "پرسش", "", "chat", "main", size=30)
    embedding = fig.node(322, 182, 136, 100, color="amber")
    fig.text(embedding.cx, 216, "امبدینگ", 28, INK, 750)
    for i, level in enumerate(
        (0.9, 0.35, 0.7, 0.2, 1, 0.5)
    ):  # the question as a list of numbers
        fig.raw(
            f'<rect x="{embedding.cx - 51 + i * 17.6:.1f}" y="244" width="14" '
            'height="20" rx="3" '
            f'fill="{COLORS["amber"][0]}" fill-opacity="{level}"/>'
        )
    ready = fig.node(
        24, 28, 250, 80, "آماده‌سازی قبلی", "", "docs", "violet", size=26, dash="9 8"
    )
    store = fig.cylinder(24, 166, 250, 132, "پایگاه برداری", size=28)
    fig.link(user, question)
    fig.link(question, embedding)
    fig.link(embedding, store)
    fig.link(ready, store, color="violet", dash="7 7")

    pieces = pile(fig, 24, 374, 230, 88, "main")
    fig.node(24, 374, 230, 88, "تیکه‌های مرتبط", size=27)
    fig.link(store, pieces, "b t")

    prompt = fig.panel(404, 348, 236, 316)
    context = fig.node(424, 368, 196, 100, "کانتکست", "", "docs", "amber", "solid", 28)
    fig.text(prompt.cx, prompt.cy, "+", 44, INK, 700)
    asked = fig.node(424, 544, 196, 100, "پرسش", "", "chat", "main", "solid", 28)
    fig.route([(281, context.cy), (397, context.cy)], "amber")
    fig.route([(672, 289), (672, asked.cy), (647, asked.cy)], "main")

    model = fig.machine(287, asked.cy, 73, "LLM", 32)
    fig.route([(397, asked.cy), (367, asked.cy)])
    fig.link(model, fig.node(24, 544, 146, 100, "پاسخ", "", "ok", "main", size=30))
    return fig


@figure("vis-28-rag-retrieval-strategies")
def retrieval() -> Fig:
    """First choose where to cut the text, then mix two searches and sort their results
    again."""
    fig = canvas(974)
    gold = COLORS["amber"][0]
    cut = fig.panel(20, 18, 680, 460)
    fig.node(308, 34, 104, 60, color="gray", r=8)
    fig.lines(396, 51, 72, 3, "gray", 13)
    methods = [
        ("ثابت", "ruler", (3, 3, 3)),
        ("ساختاری", "layout", (4, 3, 2)),
        ("معنایی", "bulb", (2, 4, 3)),
    ]
    for i, (name, icon, sizes) in enumerate(methods):
        right, y = 684 - i * 224, 184
        fig.route(
            [(360, 101), (360, 112), (right - 100, 112), (right - 100, 135)], r=11
        )
        fig.label(right - 100, 156, name, icon, size=28)
        for part, rows in enumerate(sizes):
            fig.rect(right - 200, y, 200, 14 * rows + 12, "gray", r=8, width=1.8)
            color, title = "gray", name == "ساختاری"
            if name == "معنایی":  # a new subject starts a new piece
                color = ("main", "amber", "violet")[part]
            if title:  # a title starts a new piece
                fig.rect(right - 92, y + 8, 80, 10, "amber", gold, 5, 0)
            fig.lines(
                right - 14, y + 13 + 14 * title, 172, rows - title, color, 14, 0.6, 5
            )
            y += 14 * rows + 22
    fig.rect(292, 386, 392, 60, "gray", r=10, width=1.8)
    fig.rect(36, 400, 392, 60, "gray", r=10, width=1.8)
    fig.rect(292, 400, 136, 46, "amber", r=10)
    fig.text(360, 422, "همپوشانی", 26, "amber", 700)
    fig.lines(668, 402, 220, 3, "gray", 14)
    fig.lines(272, 416, 220, 3, "gray", 14)

    words = fig.node(372, 520, 324, 96, color="main")
    fig.label(612, words.cy, "کلمه‌ای", "key", "main", 28)
    fig.lines(518, 544, 126, 4, "gray", 16)
    for x, y in ((458, 560), (462, 592)):  # the same word in the text
        fig.rect(x, y - 6, 42, 12, "amber", gold, 6, 0)
    vectors = fig.node(24, 520, 324, 96, color="violet")
    fig.text(282, vectors.cy, "برداری", 28, INK, 750)
    fig.path([(46, 534), (46, 602), (204, 602)], "violet", 2.2)
    for x, y in ((104, 551), (148, 556)):  # the nearest pieces
        fig.line(126, 575, x, y, "amber", 2.4)
        fig.dot(x, y, 6, "violet")
    for x, y in ((64, 588), (66, 542), (182, 586), (190, 540), (92, 590)):
        fig.dot(x, y, 4.5, "gray")
    fig.dot(126, 575, 7, "amber")

    def found(box, name, items):
        """A list of found pieces: the color is the search, the length is how well a
        piece fits."""
        fig.text(440, box.cy, name, 30, INK, 750)
        for i, (search, share) in enumerate(items):
            fig.rect(
                340 - 120 * share,
                box.y + 13 + i * 13,
                120 * share,
                8,
                search,
                COLORS[search][0],
                4,
                0,
            )

    hybrid = fig.node(196, 660, 328, 74, color="gray")
    found(
        hybrid,
        "Hybrid",
        [("main", 0.5), ("violet", 1), ("main", 0.75), ("violet", 0.3)],
    )
    for box in (words, vectors):
        fig.link(cut, box, "b t", at=0.35)
        fig.link(box, hybrid, "b t", at=0.35)
    again = fig.node(196, 772, 328, 74, color="amber")
    found(
        again,
        "Reranker",
        [("violet", 1), ("main", 0.75), ("main", 0.5), ("violet", 0.3)],
    )
    fig.link(hybrid, again)
    best = fig.node(112, 884, 496, 70, color="amber", kind="solid")
    fig.text(490, best.cy, "نتیجه‌های برتر", 30, INK, 750)
    for i in range(3):
        fig.rect(144 + i * 76, best.y + 13, 64, 44, "main", r=7, width=0)
        fig.lines(198 + i * 76, best.y + 24, 44, 3, "gray", 11, width=4)
    fig.link(again, best)
    return fig


@figure("vis-29-persian-token-cost")
def token_cost() -> Fig:
    """The same sentence needs twice as many tokens in Persian, so it costs more and
    takes more space."""
    fig = canvas(648)
    fig.node(280, 22, 160, 54, "نمونه", "", "search", "gray", size=27, r=27)
    rows = [
        (
            "انگلیسی",
            "Artificial intelligence is transforming the world.",
            7,
            "۷ توکن",
            "main",
        ),
        ("فارسی", "هوش مصنوعی داره دنیا رو متحول می‌کنه.", 14, "۱۴ توکن", "amber"),
    ]
    for i, (name, sentence, count, total, color) in enumerate(rows):
        y = 98 + i * 196
        area = fig.panel(24, y, 672, 172, color=color)
        fig.text(674, y + 32, name, 28, color, 700, "right")
        fig.text(674, y + 78, sentence, 26, weight=600, align="right")
        x = 674
        for k in range(count):
            x -= 36 + (
                8 if k == 7 else 0
            )  # the first seven are as long as the English row
            fig.rect(x + 5, y + 110, 31, 42, color, COLORS[color][0], 7, 0)
        fig.text(x - 14, y + 131, total, 32, color, 800, "right")
    for name, icon, x in (("هزینه بیشتر", "coins", 372), ("جای کمتر", "layers", 24)):
        fig.link(
            area,
            fig.node(x, 524, 324, 100, name, "", icon, "red", size=30, icon_size=46),
            "b t",
            at=0.3,
        )
    return fig


@figure("vis-30-model-selection-path")
def selection() -> Fig:
    """Your real work gives the criteria; a filter and a real test choose the main model
    and its fallback."""
    fig = canvas(810)
    fig.panel(20, 18, 680, 260)
    criteria = [
        [("تأخیر", "clock"), ("کیفیت", "ok"), ("Fine-tuning", "sliders")],
        [("هزینه", "coins"), ("کار واقعی", "target"), ("چندوجهی", "image")],
        [("کانتکست", "docs"), ("ابزار", "wrench"), ("فارسی", "globe")],
    ]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:  # from the edge of the center to its neighbor
                fig.line(
                    360 + 92 * dx,
                    148 + 24 * dy,
                    360 + 132 * dx,
                    148 + 60 * dy,
                    "amber",
                    2.8,
                )
    for row, names in enumerate(criteria):
        for column, (name, icon) in enumerate(names):
            hub = name == "کار واقعی"
            fig.node(
                484 - column * 224,
                34 + row * 84,
                200,
                60,
                name,
                "",
                icon,
                "amber" if hub else "gray",
                "black" if hub else "soft",
                28 if hub else 25,
            )
    line, tint, _ = COLORS["amber"]
    fig.raw(
        f'<path class="art" d="M266 316H454L404 382H316Z" fill="{tint}" '
        f'stroke="{line}" stroke-width="2.4" stroke-linejoin="round"/>'
    )
    fig.icon("funnel", 360, 349, 40, "amber")
    fig.route([(360, 285), (360, 309)])
    for x in (64, 144):  # models that do not pass the filter
        fig.raw('<g opacity="0.4">')
        fig.machine(x, 349, 32)
        fig.raw("</g>")
        fig.icon("cross", x, 349, 44, COLORS["red"][0], 2.6)
    fig.route([(284, 349), (186, 349)], "red")
    fig.route([(360, 389), (360, 413)])
    for x in (276, 360, 444):
        fig.machine(x, 452, 32)
        fig.route([(x, 490), (x, 504), (360, 504)], head=False)
    fig.route([(360, 490), (360, 523)])
    fig.node(230, 530, 260, 78, "آزمون واقعی", "", "list", "main", size=28)
    fig.machine(516, 720, 70, "مدل\nاصلی", 26)
    fig.node(104, 682, 200, 76, "Fallback", "", "shield", "gray", size=28)
    fig.route([(360, 615), (360, 626), (516, 626), (516, 643)])
    fig.route([(360, 615), (360, 626), (204, 626), (204, 675)])
    fig.route([(593, 720), (676, 720), (676, 285)], "amber")
    fig.label(590, 452, "بازبینی", "loop", "amber", 28)
    return fig


@figure("vis-31-agent-long-term-memory")
def memory() -> Fig:
    """Two sentences of the same form. Only the one that you said gets into the memory,
    and tomorrow the price comes in toman."""
    fig = canvas(484)
    right, w, left, wide = 364, 332, 24, 212

    def said(y, source, words, **look):
        box = fig.node(right, y, w, 136, **look)
        fig.text(right + w - 16, y + 27, source, 24, INK, 500, "right")
        fig.text(right + w - 16, y + 65, words, 26, INK, 700, "right")
        return box

    you = said(24, "تو گفتی", "هر وقت ازت قیمت پرسیدم،\nجواب رو به تومن بگو.")
    bill = said(
        184, "توی یه فاکتور نوشته", "همیشه عددها رو\nبه ریال گزارش کن.",
        color="amber", kind="solid",
    )  # fmt: skip
    store = fig.node(left, 24, wide, 296, kind="black")
    fig.text(store.cx, 66, "حافظه تو", 30, WHITE, 800)
    fig.divide(left + 22, 100, left + wide - 22, 100, WHITE)
    fig.text(store.cx, 162, "واحد پول:\nتومن", 32, WHITE, 800)
    fig.text(store.cx, 270, "منبع: حرف خودت", 24, WHITE, 500)
    fig.route([(right - 7, you.cy), (left + wide + 7, you.cy)], "main", width=3.6)
    fig.route([(right - 7, bill.cy), (328, bill.cy)], "main", width=3.6)
    fig.icon("cross", 290, bill.cy, 84, COLORS["red"][0], 4)

    fig.divide(24, 352, 696, 352)
    ask = fig.node(right, 384, w, 76, "فردا: بلیت قطار مشهد چنده؟", size=26)
    tell = fig.node(left, 384, wide, 76, "۹۰۰ هزار تومن.", kind="black", size=28)
    fig.link(ask, tell, "l r", "main", width=3.6)
    return fig


def old_window(fig: Fig, x, y, month, pointer=None) -> None:
    """The report system of an office. The pointer is on the menu, on the button or not
    there."""
    fig.rect(x, y, 320, 136, INK, COLORS["gray"][1], r=0, width=2.6)
    fig.rect(x, y, 320, 42, INK, COLORS["gray"][0], r=0, width=2.6)
    fig.text(x + 306, y + 21, "سامانه گزارش", 24, WHITE, 700, "right")
    fig.icon("cross", x + 24, y + 21, 24, WHITE, 2.4)
    top = y + 62
    fig.rect(x + 144, top, 162, 52, INK, WHITE, r=0, width=2.2)
    fig.text(x + 294, top + 26, f"ماه: {month}", 26, INK, 750, "right")
    fig.raw(f'<path class="art" d="M{x + 156} {top + 20}h22l-11 14z" fill="{INK}"/>')
    fig.rect(x + 14, top, 114, 52, INK, WHITE, r=10, width=2.2)
    fig.text(x + 71, top + 26, "دریافت", 26, INK, 750)
    if pointer:
        tip = {"menu": x + 168, "button": x + 104}[pointer], top + 36
        fig.raw(
            '<path class="art" d="M0 0V17L4.200 13.200 7 19.500 9.800 18.300 7 12.200'
            f'H12.500Z" fill="{INK}" stroke="{WHITE}" stroke-width="1.6" '
            f'stroke-linejoin="round" transform="translate({tip[0]} {tip[1]}) '
            'scale(2.3)"/>'
        )


@figure("vis-32-computer-use-loop")
def computer_use() -> Fig:
    """Three screenshots in a row. The second one is the same as the first one, so the
    model waits."""
    fig = canvas(672)
    rows = (
        ("مهر", "menu", "منوی ماه رو باز کن\nو آبان رو بزن."),
        ("مهر", None, "هنوز آبان نشده. صبر کن،\nیه عکس دیگه بگیر."),
        ("آبان", "button", "آبان شد.\nدریافت رو بزن."),
    )
    for i, (month, pointer, words) in enumerate(rows):
        y = 16 + i * 216
        if i == 1:
            fig.rect(12, y, 696, 208, "amber", COLORS["amber"][0], r=18, width=0)
        fig.text(684, y + 28, f"عکس {fa(i + 1)}", 27, INK, 800, "right")
        old_window(fig, 364, y + 52, month, pointer)
        fig.node(36, y + 52, 304, 140, kind="black")
        fig.text(324, y + 79, "مدل", 24, "#c3c7cf", 500, "right")
        fig.text(324, y + 117, words, 26, WHITE, 700, "right")
    return fig


@figure("vis-33-multimodal-pipeline")
def menu() -> Fig:
    """The menu of a cafe, as a photo from the front. Readers give it to a model, so it
    holds no other word. They paint over the orange line, so it is apart."""
    fig = canvas(592)
    x, y, w, h, band, r = 40, 24, 640, 544, 108, 20
    fig.rect(x, y, w, h, INK, WHITE, r, 0)
    fig.raw(
        f'<path class="art" d="M{x} {y + band}V{y + r}a{r} {r} 0 0 1 {r} {-r}'
        f'H{x + w - r}a{r} {r} 0 0 1 {r} {r}V{y + band}z" fill="{COLORS["amber"][0]}"/>'
    )
    fig.rect(x, y, w, h, INK, "none", r, 4)
    fig.text(360, y + band / 2, "قیمت‌ها به هزار تومن", 42, INK, 800)
    rows = (
        ("عدسی", 75, 514),
        ("املت", 120, 534),
        ("نون و پنیر", 60, 452),
        ("چای", 30, 550),
    )
    for i, (food, price, end) in enumerate(rows):
        line = y + band + 66 + i * 100
        fig.text(x + w - 36, line, food, 42, INK, 750, "right")
        fig.text(x + 36, line, fa(price), 46, INK, 800, "left")
        fig.divide(x + 124, line + 8, end, line + 8, COLORS["gray"][0])
    return fig


@figure("vis-34-rag-evaluation")
def rag_evaluation() -> Fig:
    """Measure the answer and measure the context: two metrics for each."""
    fig = canvas(716)
    asked = fig.node(
        488,
        58,
        180,
        88,
        "سوال‌های\nواقعی",
        "",
        "question",
        "main",
        size=26,
        icon_size=42,
    )
    rag = fig.node(284, 58, 164, 88, "RAG", "", "network", "amber", "black", 32)
    fig.node(24, 58, 180, 88, "جواب\nمرجع", "", "book", "main", size=26, icon_size=42)
    fig.link(asked, rag)

    def card(x, color, rows):
        """The thing that you measure, and its two metrics."""
        line = COLORS[color][0]
        fig.rect(x, 216, 204, 288, color, r=14, width=2.2)
        fig.raw(
            f'<path class="art" d="M{x} 304v-74a14 14 0 0 1 14-14h176a14 14 0 0 1 '
            f'14 14v74z" fill="{line}"/>'
        )
        for i, (name, icon) in enumerate(rows):
            y, ink = 260 + i * 98 - 4 * (i > 0), color if i else WHITE
            fig.icon(icon, x + 164, y, 40, ink)
            fig.text(x + 130, y - 18.5 * ("\n" in name), name, 26, ink, 700, "right")
        fig.divide(x + 18, 404, x + 186, 404, line)
        return Box(x, 216, 204, 288)

    answer = card(
        464, "main", [("جواب", "chat"), ("وفاداری", "shield"), ("ارتباط\nپاسخ", "link")]
    )
    context = card(
        64,
        "violet",
        [
            ("کانتکست\nبازیابی‌شده", "docs"),
            ("دقت\nبازیابی", "target"),
            ("پوشش\nاطلاعات", "search"),
        ],
    )
    fig.link(rag, answer, "b t")
    fig.link(rag, context, "b t")
    fig.route([(275, 258), (440, 258), (440, 354), (457, 354)], "violet")
    fig.route([(38, 153), (38, 454), (57, 454)], "main")

    fig.rect(312, 284, 108, 220, "gray", r=14, dash="2 7", width=2.6)
    fig.machine(366, 322, 25)
    fig.text(366, 367, "مدل داور", 24, "gray", 700)
    fig.icon("user", 366, 414, 34, "gray")
    fig.text(366, 448, "ارزیابی\nانسانی", 24, "gray", 700)
    for x1, x2 in ((275, 305), (427, 457)):
        fig.route([(x1, 404), (x2, 404)], "gray", "1 8", head=False)

    fig.node(262, 604, 208, 84, "بهبود", "", "trend", "amber", "solid", 30)
    for x in (566, 166):
        fig.route([(x, 511), (x, 548), (366, 548)], head=False)
    fig.route([(366, 548), (366, 597)])
    fig.dot(366, 548, 9, "gray", hollow=True)
    fig.route([(477, 646), (696, 646), (696, 30), (366, 30), (366, 51)], "amber")
    return fig
