"""Facts that get old: prices, models, versions, dates. No package is necessary.

    python3 engineering/tools/facts.py          # no web: does watch.toml fit the text?
    python3 engineering/tools/facts.py --month  # asks the web, prints a list of work

The second command never changes a page. A person opens the source, corrects the page
and moves the date of the tables.
"""

import html
import json
import re
import sys
import tomllib
import urllib.error
import urllib.request
from collections import Counter
from datetime import date, timedelta
from http.client import HTTPException
from multiprocessing import TimeoutError as PoolTimeout
from multiprocessing.pool import ThreadPool
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from llmeng.book import PRICE_HEADER, read_book, review_age, table_rows

ROOT = Path(__file__).resolve().parents[2]
WATCH = tomllib.loads((Path(__file__).parent / "watch.toml").read_text("utf-8"))
FILES = {name: read_book(ROOT / name) for name in ("basics", "engineering")}
PAGES = {name: "\n".join(files.values()) for name, files in FILES.items()}
LITELLM = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
CODE_MODEL = re.compile(
    r"""(?:\bmodel\s*=|["']model["']\s*:)\s*["']([^"']+)["']"""
    r"|ollama (?:run|pull) ([^\s`]+)"
)
SOON = timedelta(days=45)
WEB_SECONDS = 480  # The job has ten minutes to check the books and open an issue.
HOST_RETRIES = 3
VERSION = re.compile(
    r"(?:\d+!)?(\d+)(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
)


def price_rows() -> list[list[str]]:
    """Read the model names and prices without links, date notes or HTML tags."""
    rows = table_rows(PAGES["basics"], PRICE_HEADER)
    for row in rows:
        row[0] = row[0].partition("<br>")[0]
    return [
        [re.sub(r"<[^>]+>|\]\([^)]*\)|\[", " ", cell).strip() for cell in row]
        for row in rows
    ]


def code_models() -> set[str]:
    """Find model IDs in the book and in the optional programs."""
    examples = (ROOT / "basics/examples").glob("*.py")
    sources = [PAGES["basics"], *(file.read_text("utf-8") for file in examples)]
    names = {m[1] or m[2] for source in sources for m in CODE_MODEL.finditer(source)}
    aliases = {key: key.split("/")[-1] for key in WATCH["models"].values()}
    return {aliases.get(name, name) for name in names}


def line_of(page: str, text: str) -> str:
    for file, source in FILES[page].items():
        if text in source:
            line = source.count("\n", 0, source.index(text)) + 1
            return f"{file.relative_to(ROOT).as_posix()}:{line}"
    raise ValueError(f"{page}: cannot find {text!r}")


def offline() -> list[str]:
    errors = []
    for fact in WATCH["watch"]:
        count = PAGES[fact["page"]].count(fact["text"])
        if count != 1:
            errors.append(
                f"watch.toml: {count} times in {fact['page']}: {fact['text']}"
            )
        if ("until" in fact) == ("months" in fact):
            errors.append(f"watch.toml: give `until` or `months`: {fact['text']}")
    names = [row[0] for row in price_rows()]
    if len(set(names)) != len(names) or set(names) != set(WATCH["models"]):
        errors.append("List each model in watch.toml once in the price table.")
    used = code_models()
    known = {name.split("/")[-1] for name in WATCH["models"].values()}
    known.update(WATCH["code"]["others"])
    for name in sorted(known - used):
        errors.append(f"No example uses this model from watch.toml: {name}")
    for name in sorted(used - known):
        errors.append(f"Add this model from an example to watch.toml: {name}")
    return errors


def get(url: str, *, status_only: bool = False, timeout: float = 30) -> tuple[int, str]:
    agent = {"User-Agent": "Mozilla/5.0 (book link check)", "Accept": "text/html,*/*"}
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=agent), timeout=timeout
        ) as answer:
            if status_only:
                return answer.status, ""
            return answer.status, answer.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        with error:
            return error.code, ""
    except (HTTPException, OSError, ValueError):
        return 0, ""


def answers(urls, deadline: float | None, *, status_only: bool = False):
    """Stop at the same deadline even if a server still sends data."""
    if not urls:
        return
    if deadline is None:
        deadline = monotonic() + WEB_SECONDS

    expired = ("time limit", "")

    def read(url):
        remaining = deadline - monotonic()
        if remaining <= 0:
            return url, expired
        try:
            reply = get(url, status_only=status_only, timeout=min(30, remaining))
        except (KeyboardInterrupt, SystemExit) as error:
            # ThreadPool does not pass these exceptions to the caller.
            return url, error
        return url, reply

    # Read errors at once, then report the URLs in book order.
    replies = dict.fromkeys(urls, expired)
    with ThreadPool(12 if status_only else 1) as pool:
        results = pool.imap_unordered(read, replies)
        for _ in replies:
            try:
                url, reply = results.next(max(0, deadline - monotonic()))
            except PoolTimeout:
                break
            if isinstance(reply, BaseException):
                raise reply
            replies[url] = reply
    for url, (status, text) in replies.items():
        yield url, status, text


def prices(deadline: float | None = None) -> list[str]:
    """Compare prices and context limits in the web table with the LiteLLM list."""
    ((_, status, text),) = answers([LITELLM], deadline)
    if status != 200:
        return [f"the price list did not answer ({status}): look at the prices by hand"]
    try:
        listed = json.loads(text)
    except (ValueError, RecursionError):
        listed = None
    if not isinstance(listed, dict):
        return ["Check the prices. The source did not return a valid price list."]
    work = []
    for name, read, write, context in price_rows():
        entry = listed.get(WATCH["models"].get(name, ""))
        if not entry:
            work.append(f"{name}: not in the price list any more")
            continue
        expected = [float(cell.strip("$ ")) for cell in (read, write)]
        window = float(context[:-1]) * {"M": 1e6, "K": 1e3}[context[-1]]
        try:
            now = [
                round(entry[f"{side}_cost_per_token"] * 1e6, 4)
                for side in ("input", "output")
            ]
            ratio = entry["max_input_tokens"] / window
        except (KeyError, TypeError, OverflowError):
            work.append(f"{name} has invalid data in the price list.")
            continue
        if now != expected:
            work.append(f"{name}: the page says {expected}, the list says {now}")
        if end := entry.get("deprecation_date"):
            work.append(f"{name}: the list says that it ends on {end}")
        if not 0.8 < ratio < 1.25:
            work.append(
                f"{name}: window {context}, the list says {entry['max_input_tokens']:,}"
            )
    return work


def ends(name: str, text: str) -> str:
    """What a page of retired models says about this name.

    The page also names models as a replacement for old ones: that is fine.
    """
    day = r"[A-Z][a-z]{2,8} \d{1,2}, \d{4}"
    # OpenAI and Anthropic: names, then the state. Google: name, first day, last day.
    state = rf"(?:(?: , [\w.-]+)* (?:Deprecated|Retired)|` {day} (?={day}))"
    found = re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w.-]){state}.{{0,90}}", text)
    return found[0] if found else ""


def endings(deadline: float | None = None) -> list[str]:
    """Models of volume 1 that a provider will switch off."""
    names = code_models()
    work = []
    for url, status, text in answers(WATCH["code"]["retired"], deadline):
        if status != 200:
            work.append(f"{url} gave {status}: look by hand")
        text = html.unescape(re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL))
        text = " ".join(re.sub(r"<[^>]+>", " ", text).split())
        work += [
            f"a model ends: {said}, {url}"
            for name in sorted(names)
            if (said := ends(name, text))
        ]
    return work


def packages(deadline: float | None = None) -> list[str]:
    work = []
    names = {f"https://pypi.org/pypi/{name}/json": name for name in WATCH["packages"]}
    for url, status, text in answers(names, deadline):
        name = names[url]
        major = WATCH["packages"][name]
        if status != 200:
            work.append(f"Check {name} on PyPI ({status}).")
            continue
        try:
            newest = json.loads(text)["info"]["version"]
            version = VERSION.fullmatch(newest)
        except (ValueError, KeyError, TypeError, RecursionError):
            version = None
        if not version:
            work.append(f"Check {name} on PyPI. The response has no valid version.")
        elif version[1] != str(major):
            work.append(f"{name} {newest} is there, the book ran with version {major}")
    return work


def links(deadline: float | None = None, refused: Counter | None = None) -> list[str]:
    if deadline is None:
        deadline = monotonic() + WEB_SECONDS
    where = {}
    for path, text in (FILES["basics"] | FILES["engineering"]).items():
        page = path.relative_to(ROOT).as_posix()
        prose = re.sub(
            r"^```.*?^```$",
            lambda m: "\n" * m[0].count("\n"),
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
        for number, line in enumerate(prose.split("\n"), 1):
            for url in re.findall(
                r"\]\((https?://[^\s)]+(?:\([^\s)]*\)[^\s)]*)?)\)|href=\"(https?://[^\"]+)\"",
                line,
            ):
                where.setdefault((url[0] or url[1]).split("#")[0], f"{page}:{number}")
    work, again = [], []
    retries = Counter()

    def check(url: str, state: int | str, *, retry: bool) -> None:
        if isinstance(state, str):
            work.append(f"Check {url} ({state}) in {where[url]}")
            return
        host = (urlsplit(url).hostname or "").rstrip(".")
        if state in (403, 429):
            if refused is not None:
                refused[host, state, retry] += 1
            return
        server_error = 500 <= state < 600
        if not server_error and state not in (0, 404, 410):
            return
        if not retry:
            if retries[host] >= HOST_RETRIES:
                work.append(f"Check {url} ({state}, retry limit) in {where[url]}")
                return
            retries[host] += 1
            again.append(url)
        elif server_error:
            work.append(f"Check {url} ({state}, server error) in {where[url]}")
        else:
            work.append(f"dead link {url} ({state}) in {where[url]}")

    for url, state, _ in answers(where, deadline, status_only=True):
        check(url, state, retry=False)
    for url, state, _ in answers(again, deadline, status_only=True):
        check(url, state, retry=True)
    return work


def dates(today: date) -> list[str]:
    work = []
    for page, text in PAGES.items():
        age = review_age(text, today)
        if age > 2:
            work.append(f"{page}: a person last read all tables {age} months ago")
    for fact in WATCH["watch"]:
        if fact["text"] not in PAGES[fact["page"]]:
            continue  # offline() reports the missing text.
        place = line_of(fact["page"], fact["text"])
        if "until" in fact and today + SOON >= fact["until"]:
            work.append(
                f"{place} is wrong after {fact['until']}: "
                f"«{fact['text']}», {fact['source']}"
            )
        if "months" in fact and today.month % fact["months"] == 0:
            work.append(f"{place}, read again: «{fact['text']}», {fact['source']}")
    return work


def monthly(refused: Counter | None = None):
    deadline = monotonic() + WEB_SECONDS
    for check, args in (
        (offline, ()),
        (dates, (date.today(),)),
        (prices, (deadline,)),
        (endings, (deadline,)),
        (packages, (deadline,)),
        (links, (deadline, refused)),
    ):
        try:
            yield from check(*args)
        except (KeyError, OSError, ValueError, SystemExit) as error:
            yield f"{check.__name__} failed ({type(error).__name__}): {error}"


def main(arguments: list[str]) -> int:
    refused = Counter()
    work = monthly(refused) if arguments == ["--month"] else offline()
    result = 0
    for item in work:
        print(f"- [ ] {item}", flush=True)
        result = 1
    if refused:
        print("\n### Links that the check could not verify\n")
        print("Host | HTTP status | Attempt | Responses")
        print("--- | --- | --- | ---:")
        for (host, state, retry), count in sorted(refused.items()):
            attempt = "Retry" if retry else "First"
            print(f"{host} | {state} | {attempt} | {count}")
    elif not result:
        print("Nothing to do.")
    return result


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
