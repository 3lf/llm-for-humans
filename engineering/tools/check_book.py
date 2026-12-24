"""Check the book text against its code, its figures and its writing rules.

    cd code
    uv run python ../tools/check_book.py                    # whole book
    uv run python ../tools/check_book.py ../chapters/04*    # some files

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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FENCE = re.compile(
    r"^(?:<!-- (src|out): (\S+) -->\n+)?```(\w*)\n(.*?)^```$", re.M | re.S
)
ZWNJ = "\u200c"
FA = "\u0621-\u064a\u066e-\u06d3"  # letters only: no digits, no punctuation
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


def check_blocks(text: str) -> list[str]:
    errors = []
    for match in FENCE.finditer(text):
        kind, target, language, body = match.groups(default="")
        if language == "text" and not text[: match.start()].endswith(
            '<div dir="ltr">\n\n'
        ):
            errors.append(f'text block outside <div dir="ltr">: {body.strip()[:40]}')
        if not kind:
            if language == "python":
                first = body.strip().split("\n")[0]
                errors.append(f"python block without a src marker: {first}")
            continue
        if kind == "src":
            file, _, name = target.partition("#")
            path = ROOT / "code" / file
            expected = region(path, name) if path.exists() else None
            if expected is None:
                errors.append(f"no region {target}")
            elif expected != body.strip("\n"):
                errors.append(f"block differs from code/{target}")
            continue
        path = ROOT / "code" / "outputs" / f"{target[:4]}.json"
        runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if target not in runs:
            errors.append(f"no recorded output of {target}")
            continue
        recorded = iter(runs[target]["text"])
        for line in body.strip("\n").splitlines():
            if line.strip() == "...":
                continue
            if not any(line.rstrip() == old.rstrip() for old in recorded):
                errors.append(f"line not in the output of {target}: {line.strip()}")
                break
    return errors


def prose_of(text: str) -> str:
    """Text without code, formulas, comments, links targets and HTML tags."""
    text = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)
    text = re.sub(r"^\$\$.*?^\$\$$", "", text, flags=re.M | re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r'<div dir="ltr">.*?</div>', "", text, flags=re.S)
    text = re.sub(r"\$`[^`]*`\$|\$[^$\n]+\$|`[^`\n]*`", "‹x›", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"<[^>]+>", "", text)


def anchor(heading: str) -> str:
    """The id that GitHub makes from a heading."""
    heading = re.sub(r"[*`]", "", heading).strip().lower()
    kept = [
        c for c in heading if c in " -_\u200c" or unicodedata.category(c)[0] in "LNM"
    ]
    return "".join(kept).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = re.sub(r"^```.*?^```$", "", path.read_text("utf-8"), flags=re.M | re.S)
    return {anchor(h) for h in re.findall(r"^#+ (.+)$", text, re.M)}


def check_links(path: Path, text: str) -> list[str]:
    errors = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, name = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        if not dest.exists():
            errors.append(f"broken link: {target}")
        elif name and name not in anchors(dest):
            errors.append(f"no such heading: {target}")
    for alt, _ in re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", text):
        if len(alt) < 15:
            errors.append(f"alt text is too short: {alt!r}")
    return errors


def check_style(text: str) -> list[str]:
    errors, prose = [], prose_of(text)
    for number, line in enumerate(prose.split("\n"), 1):
        unquoted = re.sub("«[^»]*»", lambda m: "«" + "·" * (len(m[0]) - 2) + "»", line)
        for pattern, message in RULES:
            seen = unquoted if message in SPELLING else line
            for found in re.finditer(pattern, seen):
                near = seen[max(0, found.start() - 18) : found.end() + 12]
                errors.append(f"{message}: …{near.strip()}…")
        block = re.sub(r"^[\s>#*\-\d.۰-۹|\[\]!«(]+", "", line)
        letter = next((c for c in block if c.isalpha()), "")
        starts_block = not line.startswith("|") and (
            line.startswith((">", "#", "-", "*"))
            or number == 1
            or not prose.split("\n")[number - 2].strip()
        )
        if letter and starts_block and letter.isascii() and "[!" not in line:
            errors.append(f"block starts with a Latin letter: {line.strip()[:60]}")
    raw = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)
    raw = re.sub(r"\$`[^`]*`\$", "", raw)  # formulas are not inline code
    for found in NUMERIC_CODE.findall(raw):
        errors.append(f"numeric expression in inline code, use a formula: {found}")
    for heading in re.findall(r"^#+ (.+)$", prose, re.M):
        if EMOJI.search(heading):
            errors.append(f"emoji in heading: {heading}")
    for answers in re.findall(r"<details>.*?</details>", text, re.S):
        if "$$" in answers or "```math" in answers:
            errors.append("block formula inside <details>: GitHub does not render it")
    if text.count("<div") != text.count("</div>"):
        errors.append("unbalanced <div>")
    if text.count("<details") != text.count("</details>"):
        errors.append("unbalanced <details>")
    return errors


def stats(text: str) -> str:
    prose = prose_of(text)
    words = len(prose.split())
    bold = len(re.findall(r"\*\*[^*]+\*\*", prose))
    hedges = len(HEDGES.findall(prose))
    code = len(re.findall(r"^```python", text, re.M))
    can = len(re.findall("می‌تونه|می‌تونن", prose))
    tail = len(re.findall("، نه ", prose))
    now = len(re.findall(word("حالا"), prose))
    return (
        f"{words:>6} words  {1000 * bold / max(1, words):>4.1f} bold/1k  "
        f"{1000 * hedges / max(1, words):>4.1f} hedge/1k  "
        f"{can} می‌تونه  {tail} ،نه  {now} حالا  {code} python  "
        f"{text.count('![')} figures"
    )


def main(patterns: list[str]) -> int:
    files = [Path(p).resolve() for p in patterns] or sorted(
        [
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            *(ROOT / "chapters").glob("*.md"),
            *(ROOT / "appendix").glob("*.md"),
        ]
    )
    total, seen = 0, {}
    for path in files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        errors = check_blocks(text) + check_links(path, text) + check_style(text)
        for heading in re.findall(r"^##+ (.+)$", prose_of(text), re.M):
            if heading in FIXED_HEADINGS:
                continue
            if heading in seen and len(files) > 1:
                errors.append(f"heading also in {seen[heading]}: {heading}")
            seen[heading] = path.name
        for title in re.findall(r"^\*\*[۰-۹]+\. (.+?)\*\*", text, re.M):
            title = title.strip(" .؟")
            if title in seen and len(files) > 1:
                errors.append(f"exercise title also in {seen[title]}: {title}")
            seen[title] = path.name
        total += len(errors)
        print(f"{path.name:<34} {stats(text)}")
        for error in errors:
            print("    -", error)
    print(f"\n{total} problem(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
