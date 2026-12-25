"""Check README example boundaries and the first runnable request."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import example_source
from example_source import execute_definitions, find_python_block


class ExampleSourceTests(unittest.TestCase):
    def find(self, source, marker):
        reader = SimpleNamespace(read_text=lambda **kwargs: source)
        with patch.object(example_source, "README", reader):
            return find_python_block(marker)

    def test_python_fence_displayed_in_nonpython_outer_fence_is_not_executable(self):
        for opening, closing in [("````text", "````"), ("~~~~markdown", "~~~~")]:
            source = (f"{opening}\n```python\ndef displayed_only():\n    return 1\n"
                      f"```\n{closing}\n```python\ndef real_example():\n    return 2\n```\n")
            with self.subTest(opening=opening):
                with self.assertRaisesRegex(ValueError, "found 0"):
                    self.find(source, "displayed_only")
                self.assertEqual(self.find(source, "real_example"),
                                 "def real_example():\n    return 2\n")

    def test_shorter_and_wrong_character_closers_do_not_end_outer_fence(self):
        source = ("````text\n```\n~~~~\n```python\ndisplayed_only = True\n```\n"
                  "````\n```python\nreal_example = True\n```\n")
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.find(source, "displayed_only")
        self.assertEqual(self.find(source, "real_example"), "real_example = True\n")

    def test_quoted_outer_fence_needs_matching_quote_depth_to_close(self):
        source = ("> ````text\n````\n> ```python\n> displayed_only = True\n> ```\n"
                  "> ````\n> ```python\n> real_example = True\n> ```\n")
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.find(source, "displayed_only")
        self.assertEqual(self.find(source, "real_example"), "real_example = True\n")

    def test_tilde_python_fence_and_longer_closer_are_supported(self):
        source = "~~~python\ndef real_example():\n    return 3\n~~~~~\n"
        self.assertEqual(self.find(source, "real_example"),
                         "def real_example():\n    return 3\n")

    def test_nested_quote_prefix_and_fence_indentation_are_removed(self):
        source = "> >   ```python\n> >   def real_example():\n> >       return 4\n> >   ```\n"
        code = self.find(source, "real_example")
        namespace = execute_definitions(code, ["real_example"], {})
        self.assertEqual(namespace["real_example"](), 4)

    def test_all_python_snippets_parse_including_quoted_examples(self):
        # README Press currently checks only fences beginning at column zero.
        source = example_source.README.read_text(encoding="utf-8")
        blocks = example_source._python_blocks(source)
        self.assertIn(find_python_block("client.responses.create("), blocks)
        for index, code in enumerate(blocks, 1):
            with self.subTest(block=index):
                ast.parse(code, filename=f"README.md (example {index})")

    def test_duplicate_markers_fail_instead_of_picking_an_arbitrary_example(self):
        source = "```python\nmarker = 1\n```\n```python\nmarker = 2\n```\n"
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.find(source, "marker")

    def test_definition_selection_does_not_run_imports_or_sample_api_calls(self):
        code = ("import nonexistent_example_dependency\n"
                "raise RuntimeError('sample API calls must not run')\n"
                "def example():\n    return 5\n")
        namespace = execute_definitions(code, ["example"], {})
        self.assertEqual(namespace["example"](), 5)
        with self.assertRaises(ValueError):
            execute_definitions(code, ["missing"], {})


class ReaderSetupTests(unittest.TestCase):
    def test_travel_examples_run_independently_and_match_printed_conversations(self):
        source = example_source.README.read_text(encoding="utf-8")
        # Prompts also contain lines starting with '# '. Real chapter titles are centered.
        chapters = source.split('\n<div align="center">\n\n# ')
        chapter, = (part for part in chapters if "(System Prompt)" in part.split("\n", 1)[0])
        examples = [(section, code) for section in chapter.split("\n### ")
                    for code in example_source._python_blocks(section)
                    if re.search(r"(?m)^messages\s*=\s*\[", code)]
        expected_roles = [["system", "user"], ["system", "user", "assistant", "user"]]
        self.assertEqual(len(examples), len(expected_roles))
        for (section, code), roles in zip(examples, expected_roles):
            with self.subTest(roles=roles):
                expected = re.search(r"```text\n(.*?)\n```", section.split(code, 1)[1], re.DOTALL)
                self.assertIsNotNone(expected)
                namespace = {}
                with redirect_stdout(StringIO()) as output:
                    exec(code, namespace)
                messages = namespace["messages"]
                self.assertEqual([message["role"] for message in messages], roles)
                lines = output.getvalue().splitlines()
                self.assertEqual(lines, [f"{m['role']} {m['content']}" for m in messages])
                self.assertEqual(lines, expected.group(1).splitlines())

    def test_copied_few_shot_prompts_end_with_unanswered_fields(self):
        source = example_source.README.read_text(encoding="utf-8")
        prompts = re.findall(r"^```text\n(.*?)^```$", source, re.MULTILINE | re.DOTALL)
        for label, fields, solved in [
            ("متن", ["رنگ", "مزه"], 2),
            ("تیکت", ["بخش", "اولویت", "حس"], 3),
        ]:
            with self.subTest(label=label):
                marker = f"\n{label}: "
                prompt, = (p for p in prompts if marker in p and f"\n{fields[0]}: " in p)
                inputs = prompt.split(marker)[1:]
                self.assertEqual(len(inputs), solved + 1)
                for example in inputs[:-1]:
                    for field in fields:
                        self.assertRegex(example, rf"(?m)^{field}: [^؟\s]")
                self.assertEqual(inputs[-1].splitlines()[1:], [f"{field}: ؟" for field in fields])

    def test_litellm_example_matches_the_price_table_and_sample_costs(self):
        source = example_source.README.read_text(encoding="utf-8")
        example = find_python_block("from litellm import cost_per_token")
        row, = (line for line in source.splitlines()
                if line.startswith("| مدل GPT-6 Astra ") and "$" in line)
        input_rate, output_rate = map(float, re.findall(r"\$([0-9]+\.[0-9]+)", row))
        costs = (1000 * input_rate / 1_000_000, 500 * output_rate / 1_000_000)
        sdk = SimpleNamespace(cost_per_token=Mock(return_value=costs))
        with patch.dict("sys.modules", litellm=sdk), redirect_stdout(StringIO()) as output:
            exec(example, {})
        sdk.cost_per_token.assert_called_once_with(
            model="gpt-6-astra", prompt_tokens=1000, completion_tokens=500,
        )
        amounts = [f"${cost:.4f}" for cost in (*costs, sum(costs))]
        self.assertEqual(output.getvalue().splitlines(), [
            f"ورودی: {amounts[0]}", f"خروجی: {amounts[1]}", f"کل: {amounts[2]}",
        ])
        note = source.split(example, 1)[1].split("\n### ", 1)[0]
        self.assertEqual(re.findall(r'<code dir="ltr">(\$[0-9]+\.[0-9]+)</code>', note), amounts)

    def test_todo_schema_distinguishes_invalid_shape_from_valid_but_wrong_priority(self):
        definition = find_python_block("class AddTodoItem(BaseModel)")
        validation = find_python_block("item = AddTodoItem.model_validate(data)")
        namespace = {}
        with redirect_stdout(StringIO()):
            exec(definition, namespace)
        schema = namespace["AddTodoItem"].model_json_schema()
        self.assertEqual(set(schema["required"]), {"title", "priority"})
        with redirect_stdout(StringIO()) as output:
            exec(validation, namespace)
        self.assertEqual(output.getvalue().splitlines(), ["enum", "missing", "low"])

    def test_token_limit_example_sends_only_one_request_and_shows_why_it_ended(self):
        setup = "from openai import OpenAI\nclient = OpenAI()\n"
        example = find_python_block("max_completion_tokens=50,")
        for reason, text, shown in [("stop", "پایان داستان.", "پایان داستان."), ("length", "گربه رفت تا", "گربه رفت تا"),
                                    ("length", None, "[متنی نرسید]")]:
            with self.subTest(reason=reason):
                client = Mock()
                create = client.chat.completions.create
                message = SimpleNamespace(content=text, refusal=None)
                choice = SimpleNamespace(message=message, finish_reason=reason)
                create.return_value = SimpleNamespace(choices=[choice])
                sdk = SimpleNamespace(OpenAI=Mock(return_value=client))
                namespace = {}
                output = StringIO()
                with patch.dict("sys.modules", openai=sdk), redirect_stdout(output):
                    exec(setup, namespace)
                    sdk.OpenAI.assert_called_once_with()
                    self.assertFalse(client.mock_calls)
                    exec(example, namespace)
                create.assert_called_once()
                self.assertEqual(output.getvalue(), f"{shown}\nدلیل پایان: {reason}\n")


if __name__ == "__main__":
    unittest.main()
