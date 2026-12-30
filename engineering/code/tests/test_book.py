"""The text, the figures and the scripts agree with the code and the recordings."""

import importlib
import sys
from collections import Counter
from datetime import date
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from llmeng.book import BookHTML, read_book, snippet_ranges

CODE = Path(__file__).resolve().parent.parent
FIGURES = CODE.parent / "figures"
sys.path[:0] = [str(CODE.parent / "tools"), str(FIGURES), str(FIGURES / "src")]
SCRIPTS = sorted(path.stem for path in CODE.glob("ch*.py"))
CHAPTERS = sorted(path.stem for path in (FIGURES / "src").glob("ch*.py"))


def test_the_book_follows_its_rules(capsys):
    import check_book

    assert check_book.main([]) == 0, capsys.readouterr().out


def test_only_seven_examples_need_the_shared_row_exceptions(monkeypatch):
    import check_book

    runs = check_book.SOME_ROWS
    assert len(runs) == 6
    blocks = [
        (match[2], '<div dir="ltr">\n\n' + match.group())
        for text in read_book(CODE.parent).values()
        for match in check_book.FENCE.finditer(text)
        if match[1] == "out" and match[2] in runs
    ]
    assert all(not check_book.check_blocks(text) for _, text in blocks)
    monkeypatch.setattr(check_book, "SOME_ROWS", set())
    gaps = [name for name, text in blocks if check_book.check_blocks(text)]
    assert set(gaps) == runs
    assert len(gaps) == 7


def test_book_order_and_missing_parts(tmp_path):
    intro = tmp_path / "README.md"
    first, last = tmp_path / "part-01.md", tmp_path / "part-02.md"
    intro.write_text('<a href="part-02.md#last">آخر</a>', encoding="utf-8")
    last.write_text("# Last")
    with pytest.raises(ValueError, match=r"part-01\.md"):
        read_book(tmp_path)
    first.write_text("# First")
    assert list(read_book(tmp_path)) == [intro, first, last]
    last.unlink()
    with pytest.raises(FileNotFoundError, match=r"part-02\.md"):
        read_book(tmp_path)


def test_pdf_links_distinguish_source_files_from_snippets():
    marker = "<!-- src: ch01_text_to_logits.py#path -->\n"
    block = "```python\nx = 1\nprint(x)\n```\n"
    for gap in ("", "\n", "\n\n", " \t\n"):
        assert list(snippet_ranges(marker + gap + block)) == []
    assert list(snippet_ranges(block)) == [(2, 3)]
    assert list(snippet_ranges("<!-- src: typo -->\n" + block)) == [(3, 4)]
    assert list(snippet_ranges(marker + "Text\n" + block)) == [(4, 5)]


def test_fill_checks_the_last_part_before_it_writes(tmp_path, monkeypatch):
    import fill

    monkeypatch.setattr(fill, "ROOT", tmp_path)
    (tmp_path / "code").mkdir()
    (tmp_path / "code/demo.py").write_text("# region now\nnew = 1\n# endregion\n")
    (tmp_path / "README.md").write_text("# Book\n")
    first, last = tmp_path / "part-01.md", tmp_path / "part-02.md"
    block = "<!-- src: demo.py#now -->\n```python\nold = 1\n```\n"
    first.write_text(block)
    last.write_text(block.replace("#now", "#missing"))
    with pytest.raises(SystemExit, match="demo.py#missing"):
        fill.main()
    assert first.read_text() == block
    last.write_text(block)
    fill.main()
    assert first.read_text() == last.read_text() == block.replace("old", "new")


def test_link_retries_share_a_limit_per_host(monkeypatch):
    import facts

    urls = [f"https://down.example/{i}" for i in range(100)]
    urls.append("https://other.example/item")
    file = facts.ROOT / "basics/part-02.md"
    sample = "\n".join(f"[x]({u})" for u in urls)
    monkeypatch.setattr(facts, "FILES", {"basics": {file: sample}, "engineering": {}})
    calls = []

    def get(url, *, status_only, timeout):
        assert status_only and 0 < timeout <= 30
        calls.append(url)
        if url == urls[-1] and calls.count(url) == 2:
            return 200, ""
        return 0, ""

    monkeypatch.setattr(facts, "get", get)
    report = facts.links()
    assert set(calls) == set(urls)
    assert len(calls) == len(urls) + 3 + 1
    assert len(report) == 100
    for number, url in enumerate(urls[:-1], 1):
        location = f"basics/part-02.md:{number}"
        assert any(f"{url} (" in item and item.endswith(location) for item in report)
    assert facts.line_of("basics", urls[-1]) == "basics/part-02.md:101"
    assert sum("retry limit" in line for line in report) == 97
    assert all(urls[-1] not in line for line in report)


def test_server_errors_get_one_retry_before_a_warning(monkeypatch):
    import facts

    codes = {500: 200, 503: 503, 599: 502, 403: 403, 429: 429}
    urls = {f"https://book.example/{code}": code for code in codes}
    page = facts.ROOT / "basics/part-01.md"
    sample = "\n".join(f"[link]({url})" for url in urls)
    monkeypatch.setattr(facts, "FILES", {"basics": {page: sample}, "engineering": {}})
    calls = Counter()

    def get(url, *, status_only, timeout):
        assert status_only
        code = urls[url]
        calls[code] += 1
        return (code if calls[code] == 1 else codes[code]), ""

    monkeypatch.setattr(facts, "get", get)
    assert facts.links() == [
        "Check https://book.example/503 (503, server error) in basics/part-01.md:2",
        "Check https://book.example/599 (502, server error) in basics/part-01.md:3",
    ]
    assert calls == {500: 2, 503: 2, 599: 2, 403: 1, 429: 1}


@pytest.mark.parametrize("broken", [False, True])
def test_monthly_link_refusals_are_counts_not_failures(monkeypatch, capsys, broken):
    import facts

    replies = {
        "https://book.example/one?key=private": [403],
        "https://BOOK.example./two": [403],
        "https://book.example/three": [429],
        "https://book.example/four": [503, 403],
        "https://book.example/five": [404, 429],
        "https://other.example/six": [429],
    }
    if broken:
        replies["https://other.example/missing"] = [410, 410]
    page = facts.ROOT / "basics/part-01.md"
    sample = "\n".join(f"[link]({url})" for url in replies)
    sample += "\n[duplicate](https://book.example/three#part)"
    monkeypatch.setattr(facts, "FILES", {"basics": {page: sample}, "engineering": {}})
    for check in ("offline", "dates", "prices", "endings", "packages"):
        monkeypatch.setattr(facts, check, lambda *args: [])

    def get(url, *, status_only, timeout):
        assert status_only
        return replies[url].pop(0), ""

    monkeypatch.setattr(facts, "get", get)
    assert facts.main([]) == 0
    assert capsys.readouterr().out == "Nothing to do.\n"
    assert facts.main(["--month"]) == int(broken)
    assert not any(replies.values())
    report = capsys.readouterr().out
    assert report.count("- [ ]") == report.count("dead link") == int(broken)
    assert "private" not in report and "https://book.example" not in report
    assert report.splitlines()[-5:] == [
        "book.example | 403 | First | 2",
        "book.example | 403 | Retry | 1",
        "book.example | 429 | First | 1",
        "book.example | 429 | Retry | 1",
        "other.example | 429 | First | 1",
    ]


def test_link_retry_uses_only_the_time_left(monkeypatch):
    import facts

    page = facts.ROOT / "basics/part-01.md"
    url = "https://book.example/guide"
    sample = {page: f"[guide]({url})"}
    monkeypatch.setattr(facts, "FILES", {"basics": sample, "engineering": {}})
    timeouts = []
    monkeypatch.setattr(facts, "monotonic", lambda: len(timeouts) * 4)

    def get(url, *, status_only, timeout):
        timeouts.append(timeout)
        return 503, ""

    monkeypatch.setattr(facts, "get", get)
    assert len(facts.links(deadline=7)) == 1
    assert timeouts == [7, 3]
    timeouts.clear()
    assert len(facts.links(deadline=4)) == 1
    assert timeouts == [4]


@pytest.mark.parametrize("code", [200, 503])
def test_link_check_closes_the_response_without_a_body_read(monkeypatch, code):
    import facts

    class Body(BytesIO):
        def read(self, *args):
            pytest.fail("The status check read the body.")

    body = Body()
    body.status = code
    url = "https://book.example/sample.pdf"

    def urlopen(request, timeout):
        if code == 503:
            raise HTTPError(url, code, "unavailable", {}, body)
        return body

    monkeypatch.setattr(facts.urllib.request, "urlopen", urlopen)
    assert list(facts.answers([url], None, status_only=True)) == [(url, code, "")]
    assert body.closed


def test_monthly_table_warning_starts_after_two_months(monkeypatch):
    import facts

    monkeypatch.setattr(
        facts, "PAGES", {"basics": "<!-- volatile-data-reviewed: 2026-12 -->"}
    )
    monkeypatch.setitem(facts.WATCH, "watch", [])
    assert facts.dates(date(2027, 2, 1)) == []
    assert facts.dates(date(2027, 3, 1)) == [
        "basics: a person last read all tables 3 months ago"
    ]


def test_monthly_checks_share_one_deadline(monkeypatch, capsys):
    import facts

    calls = []
    monkeypatch.setattr(facts, "monotonic", lambda: len(calls) * facts.WEB_SECONDS)

    def get(url, *, status_only, timeout):
        assert not status_only and 0 < timeout <= 30
        calls.append(url)
        return 503, ""

    monkeypatch.setattr(facts, "get", get)
    assert facts.main(["--month"]) == 1
    report = capsys.readouterr().out
    assert calls == [facts.LITELLM]
    assert "time limit" in report


def test_bad_package_keeps_price_warnings_and_later_versions(monkeypatch, capsys):
    import facts

    versions = {
        "bad": "<html>maintenance</html>",
        "missing": '{"info":{"version":null}}',
        "partial": "",
        "same": '{"info":{"version":"1.2.3"}}',
        "new": '{"info":{"version":"2.0.0"}}',
    }
    monkeypatch.setitem(facts.WATCH, "packages", dict.fromkeys(versions, 1))

    def urlopen(request, timeout):
        url = request.full_url
        body = "{}"
        if url.startswith("https://pypi.org/pypi/"):
            body = versions[url.split("/")[-2]]
            if not body:
                raise IncompleteRead(b'{"info":')
        response = BytesIO(body.encode())
        response.status = 200
        return response

    monkeypatch.setattr(facts.urllib.request, "urlopen", urlopen)
    assert facts.main(["--month"]) == 1
    report = capsys.readouterr().out
    assert report.count("not in the price list") == len(facts.WATCH["models"])
    assert "bad on PyPI" in report and "missing on PyPI" in report
    assert "partial on PyPI" in report
    assert "same on PyPI" not in report and "same 1.2.3" not in report
    assert "new 2.0.0" in report


def test_worker_error_leaves_earlier_warnings_on_stdout(monkeypatch, capsys):
    import facts

    def get(url, *, status_only, timeout):
        if url.startswith("https://pypi.org/pypi/"):
            raise RuntimeError("worker failed")
        return 200, "{}"

    monkeypatch.setattr(facts, "get", get)
    with pytest.raises(RuntimeError, match="worker failed"):
        facts.main(["--month"])
    report = capsys.readouterr().out
    assert "not in the price list" in report and "Nothing to do." not in report


def test_every_figure_is_in_the_book_once():
    used = Counter(
        name
        for text in read_book(CODE.parent).values()
        for _, name, _ in BookHTML(text).figures
    )
    assert used == Counter(path.name for path in FIGURES.glob("*.webp"))


@pytest.mark.parametrize("quote", ['"', "'"])
def test_figure_links_and_alt_text(tmp_path, quote):
    import check_book

    book = tmp_path / "README.md"
    picture = tmp_path / "figures" / "example.webp"
    picture.parent.mkdir()
    picture.write_bytes(b"\xff")
    alt = "دو ستون برای مقایسه زمان اجرا"
    src = f"{quote}./figures/example.webp#view{quote}"
    tag = f"<img alt={quote}{alt}{quote} src = {src}>"
    assert check_book.check_links(book, tag) == []
    assert check_book.stats(tag).endswith("1 figures")

    short = tag.replace(alt, "شکل")
    assert check_book.check_links(book, short) == [
        (1, "alt text of example.webp is too short: 'شکل'")
    ]
    broken = tag.replace("#view", "?v=1")
    assert check_book.check_links(book, broken) == [
        (1, "broken link: ./figures/example.webp?v=1")
    ]


def test_only_local_figure_tags_count():
    import check_book

    text = """<img src="figures/chart.webp" alt="مقایسه دو مدل روی یه نمونه">
<img src='https://example.org/figures/chart.webp'>
<img data-src="figures/chart.webp">
```html
<img src="figures/chart.webp">
```"""
    assert check_book.stats(text).endswith("1 figures")


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_script_can_be_imported(script):
    """A script that nobody imports can lose a function that it needs."""
    importlib.import_module(script)


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_every_figure_can_read_its_numbers(chapter):
    importlib.import_module(chapter)
    from figlib import FIGURES as registered

    for name, draw in registered.items():
        if name.startswith(chapter):
            assert draw().svg().startswith("<svg"), name
            assert (FIGURES / f"{name}.webp").exists()
