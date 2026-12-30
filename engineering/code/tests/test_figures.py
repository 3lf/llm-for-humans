import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep

import pytest

from llmeng.data import ROOT


@pytest.fixture
def record(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent / "figures"))
    import drawn

    monkeypatch.setattr(drawn, "RECORD", tmp_path / "drawn.json")
    return drawn


def test_parallel_writers_keep_both_figures(record, monkeypatch):
    start = Barrier(2, timeout=5)
    read = record.read

    def slow_read():
        saved = read()
        sleep(0.05)
        return saved

    def draw(name):
        start.wait()
        record.write(name, name, name.encode())

    monkeypatch.setattr(record, "read", slow_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(draw, ["a", "b"]))
    assert read() == {name: [record.fingerprint(name.encode())] * 2 for name in "ab"}


def test_failed_figure_replace_keeps_the_previous_record(record, monkeypatch):
    record.write("a", "a", b"a")
    before = record.read()

    def blocked(source, target):
        assert target == record.RECORD and source != target
        raise PermissionError("locked")

    monkeypatch.setattr(record.Path, "replace", blocked)
    with pytest.raises(PermissionError, match="locked"):
        record.write("b", "b", b"b")
    assert record.read() == before


@pytest.mark.parametrize("book", [[], ["--basics"]], ids=["engineering", "basics"])
def test_every_picture_is_up_to_date(book):
    """When this fails, draw the figures of the list again with render.py."""
    script = ROOT.parent / "figures/drawn.py"
    run = subprocess.run(
        [sys.executable, script, *book], capture_output=True, encoding="utf-8"
    )
    assert run.returncode == 0, run.stdout + run.stderr
