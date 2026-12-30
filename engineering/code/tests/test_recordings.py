"""Scripts without a clock or a training must print their recording again."""

import importlib
import json
import tomllib
from importlib.metadata import version

import pytest

from llmeng import results

EXACT = [
    "ch05_request_cost",
    "ch06_fit",
    "ch06_scaling_laws",
    "ch10_mixture_of_experts",
    "ch11_beyond_autoregressive",
    "ch12_data",
    "ch12_splits",
    "ch14_distributed_training",
    "ch14_memory",
    "ch18_choice",
    "ch18_distillation",
    "ch20_kernels",
    "ch20_serving_engine",
    "ch23_engines",
    "ch24_evaluation_release",
]
LOCK = tomllib.loads((results.ROOT / "uv.lock").read_text(encoding="utf-8"))
LOCKED = {package["name"]: package["version"] for package in LOCK["package"]}
SLOW = ["ch03_numbers", "ch22_hardware", "ch23_benchmarking"]


def match_lock(torch: str, numpy: str) -> bool:
    return (
        torch in (LOCKED["torch"], LOCKED["torch"] + "+cpu")
        and numpy == LOCKED["numpy"]
    )


def test_only_the_cpu_build_of_the_locked_torch_version_is_equivalent():
    torch, numpy = LOCKED["torch"], LOCKED["numpy"]
    assert match_lock(torch, numpy)
    assert match_lock(torch + "+cpu", numpy)
    assert not match_lock("0.0.0+cpu", numpy)
    assert not match_lock(torch + "+cu130", numpy)
    assert not match_lock(torch + "+cpu", numpy + "+cpu")
    assert not match_lock(torch, "0.0.0")


@pytest.mark.skipif(
    not match_lock(version("torch"), version("numpy")),
    reason="another version of torch or numpy draws other random numbers",
)
@pytest.mark.parametrize(
    "script", EXACT + [pytest.param(name, marks=pytest.mark.slow) for name in SLOW]
)
def test_the_recording_is_what_the_script_prints_today(script, capsys, monkeypatch):
    saved = {}
    monkeypatch.setattr(results, "save", saved.__setitem__)
    importlib.import_module(script).main()
    recorded = results.read(script)[script]
    assert capsys.readouterr().out.splitlines() == recorded["text"]
    assert json.loads(json.dumps(saved.get(script))) == recorded["data"]


def test_a_script_that_crashes_is_not_recorded(tmp_path, monkeypatch, capsys):
    (tmp_path / "ch99_broken.py").write_text("print('half')\nraise SystemExit(3)\n")
    monkeypatch.setattr(results, "ROOT", tmp_path)
    monkeypatch.setattr(results, "OUTPUTS", tmp_path)
    with pytest.raises(results.subprocess.CalledProcessError):
        results.record("ch99_broken")
    assert capsys.readouterr().out == "half\n"
    assert not (tmp_path / "ch99.json").exists()


def test_record_only_flags_old_values_that_the_same_chapter_quotes(
    tmp_path, monkeypatch, capsys
):
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setattr(results, "ROOT", code)
    monkeypatch.setattr(results, "OUTPUTS", code)
    results.write("ch05_demo", text=["1326 1.38 888 123 99"])
    (code / "ch05_demo.py").write_text("print('1391 1.52 123 99')\n")
    (tmp_path / "README.md").write_text(
        "# فصل ۵: مثال\n<!-- out: ch05_demo -->\n```text\n1326 1.38 123 99\n```\n"
        "۱٬۳۲۶ و ۱٫۳۸\n۱۲۳ و ۸۸۸ و ۱٫۳۸۵ و ۱۱۳۲۶ و `۱٫۳۸`\n"
        "```python\n# ۱٫۳۸\n```\n# فصل ۶: بعدی\n۱٬۳۲۶\n",
        encoding="utf-8",
    )
    results.record("ch05_demo")
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 2
    assert all("README.md:6:" in w for w in warnings)
    assert any("۱٫۳۸" in w for w in warnings)
    assert any("۱٬۳۲۶" in w for w in warnings)
    assert results.read("ch05_demo")["ch05_demo"]["text"] == ["1391 1.52 123 99"]
    assert b"\r" not in (code / "ch05.json").read_bytes()
    results.record("ch05_demo")
    assert capsys.readouterr().err == ""


def test_changed_ratios_and_grouped_numbers_in_the_same_chapter(
    tmp_path, monkeypatch, capsys
):
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setattr(results, "ROOT", code)
    (tmp_path / "README.md").write_text("# مقدمه\n", encoding="utf-8")
    (tmp_path / "part-01.md").write_text("# فصل ۱: اول\n", encoding="utf-8")
    (tmp_path / "part-02.md").write_text(
        "# فصل ۶: مثال\n"
        "<!-- out: ch06_demo -->\n```text\n"
        "1750.0 1.66x 3.40x H100 8.00x_ 950\n```\n"
        "۱٬۷۵۰ و ۱٫۶۶ برابر، ۳٫۴۰ و ۱۰۰ و ۸٫۰۰ و ۹۵۰ و ۱\n"
        "```python\n# فصل ۷: داخل کد\nprint('۱٫۶۶')\n```\n"
        "۱٫۶۶۰ برابر\n# فصل ۷: بعدی\n۱٫۶۶\n",
        encoding="utf-8",
    )
    old = ["1,750.0 1.66x 3.40x H100 8.00x_ 950"]
    results.warn_old_numbers("ch06_demo", old, ["1760.0 1.72x 3.4x 950.0"])
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 3
    assert any("part-02.md:6: check ۱٬۷۵۰." in w for w in warnings)
    assert any("part-02.md:6: check ۱٫۶۶." in w for w in warnings)
    assert any("part-02.md:11: check ۱٫۶۶۰." in w for w in warnings)


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(results.ROOT))
    monkeypatch.setattr(results, "ROOT", code)
    monkeypatch.setattr(results, "OUTPUTS", code)
    results.write("ch05_demo", text=["1326"], data={"n": 1326})
    results.write("ch05_other", text=["other"], data={"n": 1})
    script = code / "ch05_demo.py"
    script.write_text(
        "from pathlib import Path\n"
        "from llmeng import results\n"
        "results.OUTPUTS = Path(__file__).parent\n"
        "results.save('ch05_demo', {'n': 1391})\n"
        "print('1391')\n",
        encoding="utf-8",
    )
    return script, code / "ch05.json"


def test_failed_script_after_save_keeps_both_parts(saved_run):
    script, chapter = saved_run
    before = chapter.read_bytes()
    with script.open("a", encoding="utf-8") as file:
        file.write("raise SystemExit(3)\n")
    with pytest.raises(results.subprocess.CalledProcessError) as error:
        results.record("ch05_demo")
    assert error.value.returncode == 3
    assert chapter.read_bytes() == before


def test_book_read_error_after_save_keeps_both_parts(saved_run, tmp_path):
    _, chapter = saved_run
    before = chapter.read_bytes()
    (tmp_path / "README.md").write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        results.record("ch05_demo")
    assert chapter.read_bytes() == before


@pytest.mark.parametrize("arguments", [(), ("200",)])
def test_success_replaces_text_and_data_together(saved_run, arguments):
    results.record("ch05_demo", *arguments)
    assert results.read("ch05_demo") == {
        "ch05_demo": {"text": ["1391"], "data": {"n": 1391}},
        "ch05_other": {"text": ["other"], "data": {"n": 1}},
    }


def test_record_refuses_data_for_another_run(saved_run):
    script, chapter = saved_run
    before = chapter.read_bytes()
    script.write_text(
        script.read_text(encoding="utf-8").replace("ch05_demo", "ch05_other"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ch05_other"):
        results.record("ch05_demo")
    assert chapter.read_bytes() == before


def test_failed_chapter_replace_preserves_the_file(saved_run, monkeypatch):
    _, chapter = saved_run
    before = chapter.read_bytes()
    contents = set(chapter.parent.iterdir())

    def blocked(source, target):
        assert target == chapter and source != chapter
        raise PermissionError("locked")

    monkeypatch.setattr(results.Path, "replace", blocked)
    with pytest.raises(PermissionError, match="locked"):
        results.record("ch05_demo")
    assert chapter.read_bytes() == before
    assert set(chapter.parent.iterdir()) == contents
