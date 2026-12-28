"""Pictures 27 to 34 of the practical book."""

from shapes import Box

from figlib import COLORS, INK, WHITE, Fig, canvas, figure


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
    """Only lasting points go into a memory outside the chat, and only the related ones
    come back."""
    fig = canvas(720)
    violet = COLORS["violet"][0]
    lengths = (0.85, 0.55, 0.7)

    def fact(x, y, w, h, length, color="main"):
        fig.rect(x, y, w, h, color, r=8, width=2)
        fig.lines(x + w - 14, y + h / 2, (w - 28) * length, 1, color, last=1, width=6)

    pile(fig, 520, 48, 156, 150, "main")
    chat = fig.node(520, 48, 156, 150, color="main")
    fig.icon("chats", chat.cx, 102, 62, "main", 1.6)
    fig.text(chat.cx, 162, "مکالمه", 28, "main", 700)
    fig.node(290, 48, 182, 80, "استخراج", "", "funnel", "amber", size=28)
    fig.panel(24, 28, 218, 170, "نکته‌های ماندنی", "main")
    for i, length in enumerate(lengths):
        fact(42, 82 + i * 38, 182, 28, length)
    fig.route([(513, 88), (479, 88)])
    fig.route([(283, 88), (249, 88)])
    fig.route([(381, 135), (381, 173)], "red", "5 7")
    for x in (358, 404):  # the rest of the chat goes away
        fig.icon("chat", x, 198, 32, "red")
    fig.path([(316, 196), (327, 224), (435, 224), (446, 196)], "red", 2.8)

    store = fig.cylinder(24, 256, 420, 256)
    fig.raw(
        f'<ellipse class="art" cx="{store.cx}" cy="278" rx="210" ry="22" '
        f'fill="{violet}"/>'
    )
    fig.text(store.cx, 277, "حافظه بلندمدت", 28, WHITE, 800)
    fig.text(376, 322, "قابل‌حذف", 24, "red", 700)
    fig.text(82, 322, "منبع", 24, "main", 700)
    for i, length in enumerate(lengths):
        y = 344 + i * 48
        for x, icon, color in ((356, "trash", "red"), (62, "link", "main")):
            fig.rect(x, y, 40, 40, color, r=8, width=2)
            fig.icon(icon, x + 20, y + 20, 26, color)
        fact(114, y, 230, 40, length)
    fig.route([(133, 205), (133, 250)])

    recall = fig.node(
        314,
        574,
        130,
        112,
        "فراخوانی",
        "",
        "search",
        "amber",
        size=27,
        stack=True,
        icon_size=44,
    )
    later = fig.panel(24, 560, 250, 140, "کانتکست جلسه بعد", "main", 27)
    fact(42, 612, 214, 32, lengths[0])
    fact(42, 654, 214, 32, lengths[2])
    fig.route([(379, 518), (379, 567)])
    fig.link(recall, later)

    fig.line(482, 258, 482, 698, "violet", 2.5, "10 9")
    fig.dot(482, 428, 27, "violet", hollow=True)
    fig.icon("lock", 482, 428, 32, "violet")
    fig.cylinder(526, 306, 168, 206, color="gray")
    for i, length in enumerate(lengths):
        y = 362 + i * 42
        fig.icon("trash", 671, y + 15, 22, "gray")
        fig.icon("link", 549, y + 15, 22, "gray")
        fact(566, y, 88, 30, length, "gray")
    fig.text(610, 560, "ایزوله\nبرای هر کاربر", 27, "violet", 700)
    return fig


@figure("vis-32-computer-use-loop")
def computer_use() -> Fig:
    """See the page, decide, act, see again. A sensitive action first needs a human."""
    fig = canvas(736)
    goal = fig.node(280, 22, 160, 66, "هدف", "", "target", "main", size=28)
    model = fig.machine(360, 202, 78, "مدل", 36)
    shot = fig.node(
        506,
        147,
        190,
        110,
        "اسکرین‌شات",
        "",
        "image",
        "main",
        size=27,
        stack=True,
        icon_size=44,
    )
    act = fig.node(
        24,
        147,
        190,
        110,
        "اقدام",
        "",
        "send",
        "amber",
        size=28,
        stack=True,
        icon_size=42,
    )
    fig.link(goal, model)
    fig.link(shot, model, color="amber")
    fig.link(model, act, color="amber")

    hands = fig.node(24, 606, 244, 104, color="amber")
    fig.icon("mouse", 180, 640, 42, "amber")
    fig.icon("keyboard", 114, 640, 48, "amber")
    fig.text(hands.cx, 684, "ماوس / کیبورد", 26, INK, 750)
    page = fig.node(506, 510, 190, 200, color="main")
    fig.text(page.cx, 682, "صفحه", 28, "main", 700)
    fig.rect(526, 530, 150, 122, "main", WHITE, 10, 2.4)  # a small browser window
    fig.line(526, 554, 676, 554, "main", 2)
    for i in range(3):
        fig.dot(540 + i * 13, 542, 3, "main")
    fig.rect(538, 566, 78, 46, "main", r=5, width=1.8)
    fig.lines(616, 626, 78, 2, "main", 13, 0.7)
    fig.lines(664, 570, 34, 6, "main", 14.4, 0.7)
    fig.route([(46, 264), (46, 599)], "amber")
    fig.route([(275, 658), (499, 658)], "amber")
    fig.link(page, shot, "t b", color="amber")

    risk = fig.node(74, 414, 160, 118, color="red")
    fig.text(risk.cx, 446, "کار حساس", 26, "red", 700)
    for i, name in enumerate(("mail", "trash", "card")):
        fig.icon(name, risk.cx + 46 - 46 * i, 496, 34, "red")
    human = fig.node(
        276,
        414,
        168,
        118,
        "تأیید انسانی",
        "",
        "user",
        "amber",
        "black",
        26,
        stack=True,
        icon_size=46,
    )
    review = fig.node(286, 320, 148, 54, "بازبینی", color="red", size=26)
    fig.route([(risk.cx, 264), (risk.cx, 407)], "red")
    fig.link(risk, human, color="red")
    fig.link(human, review, color="red")
    fig.link(review, model, "t b", color="red")
    fig.route([(360, 539), (360, 569), (190, 569), (190, 599)], "teal")
    fig.dot(278, 569, 17, "teal")
    fig.icon("check", 278, 569, 22, WHITE, 3.2)
    return fig


@figure("vis-33-multimodal-pipeline")
def multimodal() -> Fig:
    """Many kinds of input go into one model, and it gives a few kinds of output."""
    fig = canvas(744)
    fig.node(24, 190, 672, 62, "ترکیب ورودی‌ها", color="amber", size=28)
    inputs = [
        ("متن", "scroll"),
        ("تصویر", "image"),
        ("صوت", "mic"),
        ("ویدیو", "video"),
        ("PDF", "doc"),
    ]
    for i, (name, icon) in enumerate(inputs):
        x = 581 - i * 139.25
        fig.node(
            x, 24, 115, 116, name, "", icon, "main", size=27, stack=True, icon_size=46
        )
        fig.route([(x + 57.5, 147), (x + 57.5, 183)], "main")
    model = fig.machine(468, 412, 122)
    fig.text(468, 346, "مدل", 32, WHITE, 800)
    fig.text(468, 386, "چندوجهی", 30, WHITE, 800)
    for i, name in enumerate(("scroll", "ear", "eye")):
        fig.icon(name, 468 + 40 - 40 * i, 428, 30, WHITE)
    fig.route([(468, 259), (468, 283)], "amber")
    outputs = [
        ("پاسخ متنی", "chat"),
        ("پاسخ صوتی", "speaker"),
        ("خروجی\nساختاریافته", "table"),
    ]
    for i, (name, icon) in enumerate(outputs):
        box = fig.node(488 - i * 232, 610, 208, 110, name, "", icon, "main", size=26)
        fig.link(model, box, "b t", color="main", at=0.4)
    fig.node(24, 354, 272, 116, "قابلیت‌ها به مدل\nبستگی دارن", color="amber", size=28)
    fig.route([(160, 347), (160, 259)], "amber")
    fig.route([(160, 477), (160, 564)], "amber")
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
