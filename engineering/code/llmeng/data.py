"""Datasets of the book. Everything is local: no download is necessary.

The language-model corpus is the plain text of two books: the beginner book and
the first draft of this one. A part of the draft is held out for validation.
The support tickets come from templates, so they contain no real data. They are
built to be hard in the ways that real tickets are hard: classes are unbalanced,
customers have habits, and many tickets also mention a problem that is solved.
"""

import random
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from llmeng.bpe import BPE

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "book_v1_fa.txt"
BEGINNER_CORPUS = ROOT / "data" / "book_base_fa.txt"
MERGES = ROOT / "data" / "merges_2048.txt"


def load_corpus() -> str:
    return CORPUS.read_text(encoding="utf-8")


def load_beginner_corpus() -> str:
    return BEGINNER_CORPUS.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_tokenizer() -> BPE:
    """The 2,048-token tokenizer of the small model, trained on the corpus."""
    if not MERGES.exists():
        merges = BPE.train(load_corpus(), vocab_size=2_048).merges
        MERGES.write_text("\n".join(f"{a} {b}" for a, b in merges) + "\n")
    lines = MERGES.read_text().split("\n")
    return BPE([tuple(map(int, line.split())) for line in lines if line])


@dataclass(frozen=True)
class Topic:
    """One class of tickets, with the rule of the shop that answers it."""

    share: float
    rule: str
    limit: str  # the number in the rule: a program can check it in an answer
    problems: tuple[str, ...]


TOPICS = {
    "مالی": Topic(
        0.34,
        "مبلغ تا سه روز کاری به کارتت برمی‌گرده.",
        "سه",
        (
            "پول {p} دو بار از حسابم کم شده",
            "فاکتور {p} رو اشتباه حساب کردید",
            "مبلغ {p} هنوز به کارتم برنگشته",
            "برای {p} رسید پرداخت ندارم",
            "کد تخفیف روی {p} اعمال نشد",
            "هزینه ارسال {p} رو دو بار گرفتید",
            "قیمت {p} توی فاکتور با سایت فرق داره",
            "پرداختم موفق بود ولی {p} ثبت نشد",
        ),
    ),
    "ارسال": Topic(
        0.27,
        "اگه بسته تا پنج روز کاری نرسید، دوباره می‌فرستیم.",
        "پنج",
        (
            "بسته {p} هنوز نرسیده",
            "سفارش {p} رو به آدرس اشتباه فرستادید",
            "کد رهگیری {p} کار نمی‌کنه",
            "{p} قرار بود {d} روز پیش برسه",
            "پیک {p} رو تحویل همسایه داده",
            "جعبه {p} باز شده به دستم رسید",
            "به‌جای {p} یه چیز دیگه فرستادید",
            "{p} توی انبار شهرمون مونده",
        ),
    ),
    "فنی": Topic(
        0.21,
        "تا ده روز بعد از خرید، دستگاه خراب رو عوض می‌کنیم.",
        "ده",
        (
            "{p} روشن نمی‌شه",
            "صدای {p} قطع و وصل می‌شه",
            "{p} بعد از {d} روز خراب شد",
            "برنامه با {p} وصل نمی‌شه",
            "{p} خیلی داغ می‌کنه",
            "باتری {p} زود تموم می‌شه",
            "دکمه {p} گیر می‌کنه",
            "{p} بعد از به‌روزرسانی کند شده",
        ),
    ),
    "حساب": Topic(
        0.12,
        "لینک ورود تازه تا دو ساعت برات فرستاده می‌شه.",
        "دو",
        (
            "رمز عبورم رو فراموش کردم",
            "نمی‌تونم وارد حسابم بشم",
            "شماره موبایل حسابم رو عوض کنید",
            "کد ورود برام پیامک نمی‌شه",
            "ایمیل حسابم اشتباه ثبت شده",
            "یکی دیگه وارد حسابم شده",
            "حسابم مسدود شده",
            "اسمم توی حساب اشتباهه",
        ),
    ),
    "لغو": Topic(
        0.06,
        "تا هفت روز بعد از خرید می‌تونی سفارش رو لغو کنی.",
        "هفت",
        (
            "می‌خوام سفارش {p} رو لغو کنم",
            "از خرید {p} پشیمون شدم",
            "اشتراکم رو از ماه بعد تمدید نکنید",
            "{p} رو نمی‌خوام چطور پسش بدم",
            "{p} رو اشتباهی سفارش دادم",
            "تا {p} نفرستادید سفارشم رو ببندید",
            "دیگه به {p} نیازی ندارم",
            "اشتراک {p} رو قطع کنید",
        ),
    ),
}
LABELS = list(TOPICS)
PRODUCTS = ["هدفون", "گوشی", "لپ‌تاپ", "کیبورد", "مانیتور", "شارژر", "ساعت", "دوربین"]
DAYS = ["دو", "سه", "چهار", "پنج", "شش", "هشت", "ده"]
OPENERS = ["سلام", "سلام وقت بخیر", "درود", "سلام خسته نباشید", ""]
CLOSERS = ["ممنون", "لطفاً پیگیری کنید", "منتظر جوابم", "مرسی", ""]
# The solved problem comes first or last, so its position gives nothing away.
WITH_SOLVED = [
    "قبلاً گفته بودم {old}، اون حل شد. الان {new}",
    "{new}. اون مشکل قبلی که {old} حل شد",
    "مشکل اینکه {old} رو حل کردید، ولی {new}",
    "{new}، البته {old} که دیگه حل شده",
]


@dataclass(frozen=True)
class Ticket:
    text: str
    label: str
    customer: int
    template: str  # the sentence pattern of the open problem
    solved_template: str | None  # the pattern of an old, solved problem
    day: int

    @property
    def prompt(self) -> str:
        return f"تیکت: {self.text}\nموضوع:"

    @property
    def answer(self) -> str:
        """The target of the topic task."""
        return f" {self.label}\n"

    @property
    def reply(self) -> str:
        """The target of the reply task: topic, then the rule of the shop."""
        return f" {self.label}\nجواب: {TOPICS[self.label].rule}\n"


# region make-tickets
def make_tickets(
    n: int, seed: int = 0, solved_share: float = 0.6, label_noise: float = 0.0
) -> list[Ticket]:
    """Generate n tickets from about n / 4 customers.

    solved_share: share of tickets that also mention an old, solved problem.
    label_noise: share of tickets whose label is wrong. The texts stay the same.
    """
    rng, noise = random.Random(seed), random.Random(f"noise-{seed}")
    shares = [TOPICS[label].share for label in LABELS]

    def problem(label: str) -> tuple[str, str]:
        template = rng.choice(TOPICS[label].problems)
        filled = template.format(p=rng.choice(PRODUCTS), d=rng.choice(DAYS))
        return template, filled

    customers = [
        (rng.choice(OPENERS), rng.choice(CLOSERS), rng.choices(LABELS, shares)[0])
        for _ in range(max(1, n // 4))
    ]
    tickets = []
    for _ in range(n):
        customer = rng.randrange(len(customers))
        opener, closer, habit = customers[customer]
        label = habit if rng.random() < 0.5 else rng.choices(LABELS, shares)[0]
        template, body = problem(label)
        solved_template = None
        if rng.random() < solved_share:
            other = rng.choice([x for x in LABELS if x != label])
            solved_template, old = problem(other)
            body = rng.choice(WITH_SOLVED).format(new=body, old=old)
        text = "، ".join(part for part in (opener, body, closer) if part)
        if rng.random() < 0.1:  # an Arabic keyboard and lost half-spaces
            text = text.replace("ی", "ي").replace("ک", "ك").replace("\u200c", " ")
        if noise.random() < label_noise:
            label = noise.choice([x for x in LABELS if x != label])
        day = rng.randrange(90)
        tickets.append(Ticket(text, label, customer, template, solved_template, day))
    return tickets


# endregion


# region split
def split_by(
    tickets: list[Ticket],
    key: Callable[[Ticket], Hashable],
    test_share: float = 0.2,
    seed: int = 0,
) -> tuple[list[Ticket], list[Ticket]]:
    """Split whole groups: tickets with the same key stay on the same side."""
    groups = sorted({key(t) for t in tickets}, key=str)
    random.Random(seed).shuffle(groups)
    held_out = set(groups[: max(1, round(len(groups) * test_share))])
    train = [t for t in tickets if key(t) not in held_out]
    return train, [t for t in tickets if key(t) in held_out]


# endregion


# region unseen
def split_unseen(
    tickets: list[Ticket], test_share: float = 0.2, seed: int = 0
) -> tuple[list[Ticket], list[Ticket]]:
    """Test only on sentence patterns that never occur in training.

    A pattern can also hide in the solved part of a training ticket, where it has
    another label. Those tickets leave the training set too.
    """
    train, test = split_by(tickets, lambda t: t.template, test_share, seed)
    held_out = {t.template for t in test}
    return [t for t in train if t.solved_template not in held_out], test


# endregion


@dataclass(frozen=True)
class Preference:
    prompt: str
    chosen: str
    rejected: str
    flaw: str  # "number": invented limit; "topic": wrong rule; "wordy": too long


def make_preferences(n: int, seed: int = 0) -> list[Preference]:
    """Pairs of replies to one ticket. The better one follows the shop's rule."""
    rng = random.Random(seed)
    pairs = []
    for ticket in make_tickets(n, seed):
        topic, flaw = TOPICS[ticket.label], rng.choice(["number", "topic", "wordy"])
        head = f" {ticket.label}\nجواب: "
        if flaw == "number":
            wrong = rng.choice([d for d in DAYS if d != topic.limit])
            worse = head + topic.rule.replace(topic.limit, wrong, 1) + "\n"
        elif flaw == "topic":
            other = rng.choice([x for x in LABELS if x != ticket.label])
            worse = f" {other}\nجواب: {TOPICS[other].rule}\n"
        else:
            filler = "از صبر و همراهی شما خیلی ممنونیم. "
            worse = head + filler * 2 + topic.rule + "\n"
        pairs.append(Preference(ticket.prompt, ticket.reply, worse, flaw))
    return pairs
