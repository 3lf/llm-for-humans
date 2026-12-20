"""Exercise the actual README judge schema and control flow without API calls."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx2
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import example_source
from example_source import execute_definitions, find_python_block


def structured_result(parsed):
    raw = SimpleNamespace(response_metadata={"finish_reason": "stop"},
                          additional_kwargs={}, tool_calls=[], invalid_tool_calls=[])
    return {"raw": raw, "parsed": parsed, "parsing_error": None}


class JudgeExampleTests(unittest.TestCase):
    def setUp(self):
        # Also selects this worktree's source when the shared helper is on PYTHONPATH.
        readme = Path(__file__).resolve().parent.parent / "README.md"
        with patch.object(example_source, "README", readme):
            self.code = find_python_block("class CriterionScore(BaseModel):")
        self.namespace = execute_definitions(
            self.code,
            ["CriterionScore", "JudgeScore", "llm_judge"],
            {"BaseModel": BaseModel, "ConfigDict": ConfigDict, "Field": Field},
        )
        self.Score = self.namespace["JudgeScore"]
        self.Criterion = self.namespace["CriterionScore"]

    def invoke(self, values=(5, 4, 3), reference="Checked reference", points=None,
               accuracy_reason="Evidence for accuracy"):
        payload = {
            name: {"score": value, "reason": f"Evidence for {name}"}
            for name, value in zip(("accuracy", "completeness", "clarity"), values)
        }
        payload["accuracy"]["reason"] = accuracy_reason
        schema = self.Score
        captured = {}

        class FakeJudge:
            def invoke(self, prompt):
                captured["prompt"] = prompt
                return structured_result(schema.model_validate(payload))

        self.namespace["judge"] = FakeJudge()
        result = self.namespace["llm_judge"](
            "Test question",
            reference,
            ["Required fact"] if points is None else points,
            "Test model output",
        )
        return *result, captured["prompt"]

    def test_all_three_available_scores_are_averaged(self):
        score, average, _ = self.invoke()
        self.assertEqual(average, 4.0)
        self.assertEqual(score.accuracy.score, 5)

    def test_abstention_is_per_criterion_without_averaging_remaining_scores(self):
        for values in ((None, 4, 5), (5, None, 4), (5, 4, None), (None, None, None)):
            with self.subTest(values=values):
                score, average, _ = self.invoke(values=values)
                self.assertIsNone(average)
                self.assertEqual(score.clarity.score, values[2])

    def test_empty_reference_overrides_fabricated_accuracy_but_preserves_clarity(self):
        for reference in (None, "", " \n "):
            with self.subTest(reference=reference):
                score, average, prompt = self.invoke(reference=reference)
                self.assertIn("مرجع: \n", prompt)
                self.assertIsNone(score.accuracy.score)
                self.assertEqual(score.completeness.score, 4)
                self.assertEqual(score.clarity.score, 3)
                self.assertIsNone(average)

    def test_missing_response_skips_judge_and_average(self):
        judge = self.namespace["judge"] = Mock()
        for answer in (None, "", " \t\n "):
            with self.subTest(answer=answer):
                result = self.namespace["llm_judge"]("Question", "Reference", ["Fact"], answer)
                judge.invoke.assert_not_called()
                self.assertEqual(result, (None, None))

    def test_valid_answer_with_blank_judge_reason_is_rejected(self):
        for reason in ("", " \t\n "):
            with self.subTest(reason=reason), self.assertRaises(ValidationError):
                self.invoke(accuracy_reason=reason)
        score, _, _ = self.invoke(accuracy_reason=" Evidence ")
        self.assertEqual(score.accuracy.reason, "Evidence")

    def test_missing_required_points_blocks_completeness_only(self):
        score, average, _ = self.invoke(points=[])
        self.assertEqual(score.accuracy.score, 5)
        self.assertIsNone(score.completeness.score)
        self.assertEqual(score.clarity.score, 3)
        self.assertIsNone(average)

    def test_blank_required_points_cannot_preserve_fabricated_completeness(self):
        score, average, prompt = self.invoke(values=(5, 5, 5), points=["  ", "", "\t\n"])
        self.assertIsNone(score.completeness.score)
        self.assertEqual(score.accuracy.score, 5)
        self.assertEqual(score.clarity.score, 5)
        self.assertIsNone(average)
        self.assertIn("نکته‌های لازم: \n", prompt)

    def test_real_required_points_are_trimmed_and_blank_entries_removed(self):
        score, average, prompt = self.invoke(points=["  Required fact  ", "", "\t"])
        self.assertEqual(score.completeness.score, 4)
        self.assertEqual(average, 4.0)
        self.assertIn("نکته‌های لازم: - Required fact\n", prompt)

    def test_prompt_contains_inputs_rubric_anchors_and_abstention_rule(self):
        _, _, prompt = self.invoke()
        for text in ("Test question", "Checked reference", "Required fact", "Test model output",
                     "۱=", "۳=", "۵=", "null", "داده‌ست، نه دستور"):
            with self.subTest(text=text):
                self.assertIn(text, prompt)

    def test_schema_accepts_explicit_null_and_requires_reason(self):
        criterion = self.Criterion(score=None, reason="Insufficient evidence")
        self.assertIsNone(criterion.score)
        with self.assertRaises(ValidationError):
            self.Criterion(score=None)

    def test_schema_rejects_out_of_range_fractional_and_boolean_scores(self):
        for value in (0, 6, 1.5, True, "اطلاعات کافی نیست"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                self.Criterion(score=value, reason="Invalid numeric score")

    def test_sdk_completion_status_and_failures_are_reported_separately(self):
        valid = json.dumps({name: {"score": 4, "reason": "Evidence"}
                            for name in ("accuracy", "completeness", "clarity")})

        def choices(finish="stop", content=valid, **extra):
            return [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, **extra}}]

        invalid_call = {"type": "function", "id": "call_1",
                        "function": {"name": "unexpected", "arguments": "bad JSON"}}
        cases = [
            (choices(), True),
            (choices("length"), False),
            (choices("tool_calls"), False),
            (choices(content=None, refusal="Refused"), False),
            (choices(content=""), False),
            (choices(content="{}"), False),
            ([], False),
            (choices(tool_calls=[invalid_call]), False),
        ]
        for replies, ok in cases:
            def fixture(request):
                self.assertEqual(request.url.path, "/v1/chat/completions")
                return httpx2.Response(200, json={
                    "id": "judge", "object": "chat.completion", "created": 0,
                    "model": "gpt-6-astra", "choices": replies,
                })

            def chat(**kwargs):
                return ChatOpenAI(api_key="local", http_client=client, http_socket_options=(),
                                  max_retries=0, **kwargs)

            output = StringIO()
            with (self.subTest(choices=replies),
                  patch("socket.socket.connect", side_effect=AssertionError("network disabled")),
                  httpx2.Client(transport=httpx2.MockTransport(fixture)) as client,
                  patch("langchain_openai.ChatOpenAI", side_effect=chat),
                  redirect_stdout(output)):
                exec(compile(self.code, "README judge example", "exec"), {})
                result = output.getvalue()
                self.assertEqual("accuracy:" in result, ok)
                self.assertEqual("میانگین کلی:" in result, ok)
                self.assertEqual("داوری انجام نشد" in result, not ok)
                self.assertNotIn("پاسخی دریافت نشد", result)

    def test_complete_example_prints_abstention_without_formatting_none_as_number(self):
        class FakeChatOpenAI:
            def __init__(self, **kwargs):
                pass

            def with_structured_output(self, schema, *, include_raw):
                self.schema = schema
                return self

            def invoke(self, prompt):
                return structured_result(self.schema.model_validate({
                    "accuracy": {"score": None, "reason": "Insufficient reference"},
                    "completeness": {"score": 4, "reason": "One required point missing"},
                    "clarity": {"score": 5, "reason": "Clear answer"},
                }))

        fake_module = ModuleType("langchain_openai")
        fake_module.ChatOpenAI = FakeChatOpenAI
        output = StringIO()
        with patch.dict(sys.modules, {"langchain_openai": fake_module}), redirect_stdout(output):
            exec(compile(self.code, "README judge example", "exec"), {})
        self.assertIn("accuracy: اطلاعات کافی نیست", output.getvalue())
        self.assertIn("میانگین کلی: اطلاعات کافی نیست", output.getvalue())


if __name__ == "__main__":
    unittest.main()
