"""Scripts without a clock or a training must print their recording again."""

import importlib
import json
import math
import re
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
CPU_BUILD = LOCKED["torch"] + "+cpu"
SLOW = ["ch03_numbers", "ch22_hardware", "ch23_benchmarking"]


def match_lock(torch: str, numpy: str) -> bool:
    return torch in (LOCKED["torch"], CPU_BUILD) and numpy == LOCKED["numpy"]


def test_only_the_cpu_build_of_the_locked_torch_version_is_equivalent():
    torch, numpy = LOCKED["torch"], LOCKED["numpy"]
    assert match_lock(torch, numpy)
    assert match_lock(torch + "+cpu", numpy)
    assert not match_lock("0.0.0+cpu", numpy)
    assert not match_lock(torch + "+cu130", numpy)
    assert not match_lock(torch + "+cpu", numpy + "+cpu")
    assert not match_lock(torch, "0.0.0")


def check_data(path, actual, expected):
    """Check types, structure and every value. Limit roundoff to named results."""
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, item in expected.items():
            check_data((*path, key), actual[key], item)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, item in enumerate(expected):
            check_data((*path, i), actual[i], item)
    elif isinstance(expected, float):
        assert math.isfinite(actual) and math.isfinite(expected), path
        match path:
            case ("ch06_fit", "axis", _):
                limit = 4 * math.ulp(expected)
            case (
                ("ch06_fit", "bottoms", _, 1)
                | ("ch06_fit", "law" | "target_tokens", _)
                | ("ch06_fit", "band", _, _)
                | ("ch06_fit", "table", _, 4 | 5)
            ):
                # The largest relative error in the FP64 fits was 3e-13.
                limit = 1e-12 * abs(expected)
            case ("ch12_data", "curve", _, 1 | 3):
                # The FP32 formula subtracts similar values. The gap reached 2**-26.
                assert 0 <= actual <= 1, path
                limit = 2**-25
            case ("ch18_distillation", "forward", _):
                # The largest relative error in the FP32 curve was 8.7e-8.
                assert 0 <= actual <= 1, path
                limit = 2e-7 * abs(expected)
            case _:
                limit = 0
        assert abs(actual - expected) <= limit, path
    else:
        assert actual == expected, path


def check_cpu_residuals(text, lines):
    """Bound each FP64 residual on both sides. Match all other text exactly."""
    assert len(text) == len(lines)
    heading = "3 steps of a tiny model, 4 devices against 1 device (FP64)"
    assert heading in lines
    first = lines.index(heading) + 2
    assert lines[first - 1] == "          max diff  sent/step  weights   Adam"
    ffn = lines.index("tensor parallel FFN on 4 devices against 1 device") + 1
    actual, expected = text.copy(), lines.copy()
    number = r"([0-9]e[+-][0-9]{2})"

    def check(i, pattern, limit):
        for rows in (actual, expected):
            line = rows[i]
            match = re.fullmatch(pattern, line)
            assert match, line
            gap = float(match[1])
            assert 0 <= gap <= limit and f"{gap:.0e}" == match[1], line
            rows[i] = line[: match.start(1)] + line[match.end(1) :]

    # The three-step residual reached 3e-13 on Linux.
    for i, name in enumerate(("DDP", "ZeRO-1", "ZeRO-3"), first):
        check(i, f"{name:<13}" + number + r" .+", 1e-12)
    check(ffn, "max diff " + number + r", each device sent 1\.50 times x", 1e-15)
    assert actual == expected


def check_recording(script, text, data, recorded, torch):
    cpu = torch == CPU_BUILD
    lines = recorded["text"]
    if cpu and script == "ch14_distributed_training":
        check_cpu_residuals(text, lines)
    else:
        assert text == lines
    # Only paths on the CPU build can match the roundoff rules.
    path = (script,) if cpu else ("strict", script)
    check_data(path, data, recorded["data"])


@pytest.mark.parametrize(
    ("script", "path", "linux"),
    [
        ("ch06_fit", ("band", 1, 56), 418490037310.2275),
        ("ch12_data", ("curve", 1, 3), 0.0002602864697109908),
        ("ch18_distillation", ("forward", 19), 0.011875838041305542),
    ],
)
def test_only_the_cpu_build_allows_roundoff_in_the_recorded_curves(script, path, linux):
    recorded, data = results.read(script)[script], results.load(script)
    row = data
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = linux
    check_recording(script, recorded["text"], data, recorded, CPU_BUILD)
    with pytest.raises(AssertionError):
        check_recording(script, recorded["text"], data, recorded, LOCKED["torch"])
    for bad in (linux * 1.001, math.nan, math.inf, 0):
        row[path[-1]] = bad
        with pytest.raises(AssertionError):
            check_recording(script, recorded["text"], data, recorded, CPU_BUILD)


def test_cpu_checks_the_grid_inputs_observations_and_structure_exactly():
    for path in (
        ("ch06_fit", "bottoms", 0, 0),
        ("ch06_fit", "table", 0, 0),
        ("ch12_data", "curve", 1, 2),
        ("ch18_distillation", "teacher", 0),
        ("ch14_distributed_training", "scaling", "speedup", "NVLink 4", 0),
    ):
        with pytest.raises(AssertionError):
            check_data(path, math.nextafter(1.0, 0.0), 1.0)
    with pytest.raises(AssertionError):
        check_data(("ch12_data", "curve", 7, 1), math.nextafter(1.0, 2.0), 1.0)
    path = ("ch18_distillation",)
    for wrong in ({}, {"forward": []}, {"forward": [1]}, {"forward": [True]}):
        with pytest.raises(AssertionError):
            check_data(path, wrong, {"forward": [1.0]})


@pytest.mark.parametrize("torch", [LOCKED["torch"], CPU_BUILD])
def test_a_boolean_cannot_replace_a_gpu_count(torch):
    script = "ch14_distributed_training"
    recorded, data = results.read(script)[script], results.load(script)
    data["scaling"]["gpus"][0] = True
    with pytest.raises(AssertionError):
        check_recording(script, recorded["text"], data, recorded, torch)


def test_cpu_strategy_residuals():
    script = "ch14_distributed_training"
    recorded = results.read(script)[script]
    text = [line.replace("1e-13", "3e-13") for line in recorded["text"]]
    check_recording(script, text, recorded["data"], recorded, CPU_BUILD)
    with pytest.raises(AssertionError):
        check_recording(script, text, recorded["data"], recorded, LOCKED["torch"])
    for source, bad in (
        ("3 steps", "2 steps"),
        ("FP64", "FP32"),
        ("sent/step", "sent"),
        ("3e-13", "2e-12"),
        ("3e-13", "-3e-13"),
        ("3e-13", "nan"),
        ("3e-13", "inf"),
        ("3e-13", "3e-013"),
        ("DDP ", "DDP"),
        ("ZeRO-3", "ZeRO-2"),
        ("1.50x", "1.51x"),
        ("0.25", "0.50"),
    ):
        changed = [line.replace(source, bad) for line in text]
        with pytest.raises(AssertionError):
            check_cpu_residuals(changed, text)
        with pytest.raises(AssertionError):
            check_cpu_residuals(text, changed)


def test_cpu_ffn_residual():
    script = "ch14_distributed_training"
    recorded = results.read(script)[script]
    text = [
        line.replace("max diff 9e-16,", "max diff 5e-16,") for line in recorded["text"]
    ]
    check_recording(script, text, recorded["data"], recorded, CPU_BUILD)
    with pytest.raises(AssertionError):
        check_recording(script, text, recorded["data"], recorded, LOCKED["torch"])
    for source, bad in (
        ("5e-16", "2e-15"),
        ("5e-16", "-5e-16"),
        ("5e-16", "nan"),
        ("1.50 times x", "1.51 times x"),
        ("FFN on 4", "FFN on 3"),
    ):
        changed = [line.replace(source, bad) for line in text]
        with pytest.raises(AssertionError):
            check_recording(script, changed, recorded["data"], recorded, CPU_BUILD)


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
    text = capsys.readouterr().out.splitlines()
    data = json.loads(json.dumps(saved.get(script)))
    check_recording(script, text, data, recorded, version("torch"))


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
