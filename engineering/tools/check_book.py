"""Check the book text against its code, its figures and its writing rules.

    cd code
    uv run python ../tools/check_book.py          # the book, and all links
    uv run python ../tools/check_book.py 4 7      # what it says about these chapters

Code blocks: a block after `<!-- src: file.py#region -->` must be identical to
the lines between `# region region` and `# endregion` in code/file.py. A block
after `<!-- out: ch04_name -->` must contain only recorded lines of that script
(code/outputs/ch04.json), in order. A line with only "..." marks a cut.
"""

import json
import re
import sys
import textwrap
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from llmeng.book import CODE, FENCE, BookHTML, chapters, line_of, read_book

ROOT = Path(__file__).resolve().parent.parent
ZWNJ = "\u200c"
FA = "\u0621-\u064a\u066e-\u06d3"  # letters only: no digits, no punctuation
# The book shows only some rows of these runs, without a "..." for every gap.
SOME_ROWS = {
    "ch13_failures",
    "ch13_qknorm",
    "ch16_dpo",
    "ch19_formats",
    "ch21_speculative_decoding",
    "ch21_verify_cost",
}
FIXED_HEADINGS = {"تمرین", "خلاصه فصل", "برای عمیق‌تر شدن", "کجا می‌شکنه؟"}


# (pattern, message). All of them are errors in prose.
def word(options: str) -> str:
    """A pattern for whole Persian words."""
    return rf"(?<![{FA}{ZWNJ}])(?:{options})(?![{FA}{ZWNJ}])"


RULES = [
    (r"[\u2014\u2013]", "em dash or en dash"),
    (r"(?<!-)--(?!-)", "double hyphen"),
    (r"٪|(?<=[۰-۹])%", "write the word درصد"),
    (r"سؤال", "write سوال"),
    (r"[كيى]", "Arabic letter, use ک or ی"),
    (rf"(?<![{FA}{ZWNJ}])(ن?می) (?=[{FA}])", "half-space missing after می"),
    (rf"[{FA}] (ها|های|هاش|هاشون|هایی|تر|ترین)(?![{FA}{ZWNJ}])", "half-space missing"),
    (r"[۰-۹]+[BKMT](?![A-Za-z])", "Latin digits inside a Latin token: 8B"),
    (r"[ۀ]|ه[\u0654]", "no hamze on ه"),
    (r"[\u064c-\u064f\u0652]|(?<!ک)\u0650", "vowel mark"),
    (r"[A-Za-z][\w./-]*[)\]»*]*[ ،؛:(«*]+[۰-۹]", "Persian number directly after Latin"),
    (r"(?<![۰-۹\w])[-−+][۰-۹]", "signed number in prose: use a formula"),
    (
        word("آن|آن‌ها|همان|خواندن|نشان|اگر|می‌شود|می‌کند|دارد|ندارد|کوچک|دیگر|را"),
        "formal form",
    ),
    (
        word(
            "گیبی‌بایت|مبی‌بایت|کیبی‌بایت|ترافلاپس|پیش‌پُر|رمزگشایی|حدس‌زننده|سنجه"
            "|معامله|لزوماً|الزاماً|نقطه شکست|مسیر باقی‌مانده|زیان توازن|کش پیشوند"
        ),
        "not in the term table",
    ),
    (
        word(
            "تیکه|تیکه‌های?|گفتگو|جستجوی?|کتابخانه|شانزده|پانزده|زوجی|پایتورچ"
            "|هر کدوم|هر چی"
        )
        + r"|\bSeeds?\b",
        "one spelling in the whole book, see the word list in RULES",
    ),
    (
        rf"(?<![{FA}])ن?(می‌)?(کنین|بپرسین|ببینین|بگیرین|بذارین|دارین)(?![{FA}])",
        "no -ین verbs",
    ),
    (r" ،| ؛| \.(?= |$)| :(?= |$)", "space before punctuation"),
    (rf"(?<=[{FA}])[,;?]", "Latin punctuation after a Persian word: ، ؛ ؟"),
    (rf"{ZWNJ}(?=[\s{ZWNJ}])", "half-space before a space or before another one"),
]
# A wrong spelling is fine inside « »: the text then talks about it.
SPELLING = {
    "Arabic letter, use ک or ی",
    "half-space missing after می",
    "half-space missing",
    "formal form",
    "vowel mark",
    "one spelling in the whole book, see the word list in RULES",
}
# These rules belong to the specialised book. The practical book does not follow them.
ONLY_HERE = {
    "Latin digits inside a Latin token: 8B",
    "Persian number directly after Latin",
    "vowel mark",
    "formal form",
    "not in the term table",
    "one spelling in the whole book, see the word list in RULES",
}
HEDGES = re.compile(
    r"لزوماً|به‌تنهایی|تضمین نمی|بستگی داره|ممکنه|شماتیک|در همین تقریب|فرضی|تعیین نمی‌کنه"
)
# GitHub shows such an expression in the wrong order inside Persian text.
NUMERIC_CODE = re.compile(
    r"`[^`A-Za-z\n]*[0-9][^`A-Za-z\n]*[ ^×÷=+*/\]][^`A-Za-z\n]*`|`[-+−][0-9][^`\n]*`"
)
EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\ufe0f]")


def region(path: Path, name: str) -> str | None:
    """Source lines of one region, without region markers and common indent."""
    lines, inside = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == f"# region {name}":
            inside = True
        elif stripped == "# endregion" and inside:
            return textwrap.dedent("\n".join(lines)).strip("\n")
        elif inside and not stripped.startswith("# region "):
            lines.append(line)
    return None


def check_blocks(text: str) -> list[tuple[int, str]]:
    """Errors with their line number inside the text."""
    errors = []
    for match in FENCE.finditer(text):
        kind, target, language, body = match.groups(default="")
        line_number = line_of(text, match.start())

        def add(message: str, line: int = line_number) -> None:
            errors.append((line, message))

        if language == "text" and not text.endswith(
            '<div dir="ltr">\n\n', 0, match.start()
        ):
            add(f'text block outside <div dir="ltr">: {body.strip()[:40]}')
        if not kind:
            first = body.strip().split("\n")[0]
            if language in ("python", "py"):
                add(f"python block without a src marker: {first}")
            elif language == "text":
                add(f"text block without an out marker: {first}")
            continue
        if kind == "src":
            file, _, name = target.partition("#")
            path = ROOT / "code" / file
            expected = region(path, name) if path.exists() else None
            if expected is None:
                add(f"no region {target}")
            elif expected != body.strip("\n"):
                add(f"block differs from code/{target}: run tools/fill.py")
            continue
        path = ROOT / "code" / "outputs" / f"{target[:4]}.json"
        runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if target not in runs:
            add(f"no recorded output of {target}")
            continue
        recorded, here, cut = [x.rstrip() for x in runs[target]["text"]], None, False
        for line in body.strip("\n").splitlines():
            if line.strip() == "...":
                cut = True
                continue
            start = 0 if here is None else here + 1
            if line.rstrip() not in recorded[start:]:
                add(f"line not in the output of {target}: {line.strip()}")
                break
            found = recorded.index(line.rstrip(), start)
            gap = here is not None and any(recorded[start:found])
            if gap and not cut and target not in SOME_ROWS:
                add(f'lines of {target} are left out without "...": {line.strip()}')
            here, cut = found, False
    return errors


def prose_of(text: str) -> str:
    """Text without code, formulas, comments, links targets and HTML tags.

    Every line keeps its number.
    """

    def empty(match: re.Match) -> str:
        return "\n" * match[0].count("\n")

    text = re.sub(r"^```.*?^```$", empty, text, flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"^\$\$.*?^\$\$$", empty, text, flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"<!--.*?-->", empty, text, flags=re.DOTALL)
    text = re.sub(r'<div dir="ltr">.*?</div>', empty, text, flags=re.DOTALL)
    text = re.sub(
        r"\$`[^`]*`\$|\$[^$\n]+\$|`[^`\n]*`|<code[^>]*>.*?</code>", "‹x›", text
    )
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"<[^>]+>", empty, text)


def anchor(heading: str) -> str:
    """The id that GitHub makes from a heading."""
    heading = re.sub(r"<[^>]+>|[*`]", "", heading).strip().lower()
    kept = [
        c
        for c in heading  # GitHub also keeps the joiners and the emojis of letters: 🅰
        if c in " -_\u200c\u200d"
        or unicodedata.category(c)[0] in "LNM"
        or "\U0001f130" <= c <= "\U0001f189"
    ]
    return "".join(kept).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    """GitHub gives a repeated heading a number: name, name-1, name-2."""
    text, seen, names = CODE.sub("", path.read_text("utf-8")), Counter(), set()
    for name in map(anchor, re.findall(r"^#+ (.+)$", text, re.MULTILINE)):
        names.add(f"{name}-{seen[name]}" if seen[name] else name)
        seen[name] += 1
    return names | set(re.findall(r'<a id="([^"]+)"', text))


def check_links(path: Path, text: str) -> list[tuple[int, str]]:
    errors, known = [], {}
    text = CODE.sub(lambda match: "\n" * match[0].count("\n"), text)
    html = BookHTML(text)
    links = [
        (line_of(text, m.start()), m[1]) for m in re.finditer(r"\]\(([^)\s]+)\)", text)
    ]
    for line, target in links + html.links:
        if re.match(r"[a-z]+:", target):
            continue
        file, _, name = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        if not dest.exists():
            errors.append((line, f"broken link: {target}"))
        elif name and dest.suffix == ".md":
            if dest not in known:
                known[dest] = anchors(dest)
            if name not in known[dest]:
                errors.append((line, f"no such heading: {target}"))
    for line, file, alt in html.figures:
        if len(alt) < 15:
            errors.append((line, f"alt text of {file} is too short: {alt!r}"))
    if "![" in text:
        errors.append((0, "picture without a size: use <img> with width and height"))
    return errors


def check_words(
    number: int, line: str, skip: set[str] = frozenset()
) -> list[tuple[int, str]]:
    errors = []
    unquoted = re.sub("«[^»]*»", lambda m: "«" + "·" * (len(m[0]) - 2) + "»", line)
    for pattern, message in RULES:
        seen = unquoted if message in SPELLING else line
        for found in re.finditer(pattern, seen) if message not in skip else ():
            near = seen[max(0, found.start() - 18) : found.end() + 12]
            errors.append((number, f"{message}: …{near.strip()}…"))
    return errors


def check_style(text: str) -> list[tuple[int, str]]:
    errors, prose = [], prose_of(text)
    for number, line in enumerate(prose.split("\n"), 1):
        errors += check_words(number, line)
        block = re.sub(r"^[\s>#*\-\d.۰-۹|\[\]!«(]+", "", line)
        letter = next((c for c in block if c.isalpha()), "")
        starts_block = not line.startswith("|") and (
            line.startswith((">", "#", "-", "*"))
            or number == 1
            or not prose.split("\n")[number - 2].strip()
        )
        if letter and starts_block and letter.isascii() and "[!" not in line:
            message = f"block starts with a Latin letter: {line.strip()[:60]}"
            errors.append((number, message))
    raw = re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL)
    raw = re.sub(r"\$`[^`]*`\$", "", raw)  # formulas are not inline code
    for found in NUMERIC_CODE.findall(raw):
        errors.append((0, f"numeric expression in inline code, use a formula: {found}"))
    for heading in re.findall(r"^#+ (.+)$", prose, re.MULTILINE):
        if EMOJI.search(heading):
            errors.append((0, f"emoji in heading: {heading}"))
    for answers in re.findall(r"<details>.*?</details>", text, re.DOTALL):
        if "$$" in answers or "```math" in answers:
            message = "block formula inside <details>: GitHub does not render it"
            errors.append((0, message))
    if text.count("<details") != text.count("</details>"):
        errors.append((0, "unbalanced <details>"))
    return errors


def stats(text: str) -> str:
    prose = prose_of(text)
    words = len(prose.split())
    bold = len(re.findall(r"\*\*[^*]+\*\*", prose))
    hedges = len(HEDGES.findall(prose))
    code = len(re.findall(r"^```python", text, re.MULTILINE))
    can = len(re.findall("می‌تونه|می‌تونن", prose))
    tail = len(re.findall("، نه ", prose))
    now = len(re.findall(word("حالا"), prose))
    return (
        f"{words:>6} words  {1000 * bold / max(1, words):>4.1f} bold/1k  "
        f"{1000 * hedges / max(1, words):>4.1f} hedge/1k  "
        f"{can} می‌تونه  {tail} ،نه  {now} حالا  {code} python  "
        f"{len(BookHTML(text).figures)} figures"
    )


def main(numbers: list[str]) -> int:
    digits = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
    asked = {f"فصل {number.translate(digits)}" for number in numbers}
    total, seen, printed = 0, {}, set()
    guide, code = ROOT / "CONTRIBUTING.md", ROOT / "code/README.md"
    book, basics = read_book(ROOT), read_book(ROOT.parent / "basics")
    # The formula appendix repeats titles from earlier parts.
    titles = {
        title
        for page in book.values()
        for title in re.findall(r"^# (.+)$", CODE.sub("", page), re.MULTILINE)
    }
    others = ["README.md", "CONTRIBUTING.md", "press/README.md"]
    docs = [guide, code, *(ROOT.parent / name for name in others)]
    pages = book | basics | {path: path.read_text("utf-8") for path in docs}
    for path, page in pages.items():
        file = str(path.relative_to(ROOT.parent))
        errors = check_links(path, page)
        if page.count("<div") != page.count("</div>"):
            errors.append((0, "unbalanced <div>"))
        if sum(line.startswith("```") for line in page.splitlines()) % 2:
            errors.append((0, "a code block has no end"))
        if path in basics:
            for number, line in enumerate(prose_of(page).split("\n"), 1):
                errors += check_words(number, line, skip=ONLY_HERE)
        parts = [(file, "", 0, errors)]
        sections = chapters(page) if path in book or path == guide else []
        for name, text, before in sections:
            errors = check_blocks(text) + check_style(text)
            for heading in re.findall(r"^##+ (.+)$", prose_of(text), re.MULTILINE):
                if heading in FIXED_HEADINGS:
                    continue
                if re.match("فصل [۰-۹]", heading) and heading not in titles:
                    # Links to the chapter would go to this heading in silence.
                    errors.append((0, f"not the title of a chapter: {heading}"))
                if heading in seen:
                    errors.append((0, f"heading also in {seen[heading]}: {heading}"))
                seen[heading] = name
            for title in re.findall(r"^\*\*[۰-۹]+\. (.+?)\*\*", text, re.MULTILINE):
                title = title.strip(" .؟")
                if title in seen:
                    message = f"exercise title also in {seen[title]}: {title}"
                    errors.append((0, message))
                seen[title] = name
            parts.append((name, stats(text), before, errors))
        for name, numbers_of, before, errors in parts:
            if asked and name not in asked and name != file:  # links: always
                continue
            printed.add(name)
            total += len(errors)
            print(f"{name:<28} {numbers_of}")
            for line, error in errors:
                print(
                    f"    {file}:{before + line}: {error}" if line else f"    {error}"
                )
    if missing := asked - printed:
        sys.exit(f"no such chapter: {', '.join(sorted(missing))}")
    print(f"\n{total} problem(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
