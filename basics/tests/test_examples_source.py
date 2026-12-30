"""Check example boundaries in the book and the first runnable request."""

import ast
import re
import unittest
from contextlib import redirect_stdout
from io import StringIO
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import example_source
from example_source import execute_definitions, find_python_block, find_python_with_output


class ExampleSourceTests(unittest.TestCase):
    def find(self, source, marker):
        with patch.object(example_source, "read_book", return_value={"part-01.md": source}):
            return find_python_block(marker)

    def test_python_fence_displayed_in_nonpython_outer_fence_is_not_executable(self):
        for opening, closing in [("````text", "````"), ("~~~~markdown", "~~~~")]:
            source = (
                f"{opening}\n```python\ndef displayed_only():\n    return 1\n"
                f"```\n{closing}\n```python\ndef real_example():\n    return 2\n```\n"
            )
            with self.subTest(opening=opening):
                with self.assertRaisesRegex(ValueError, "found 0"):
                    self.find(source, "displayed_only")
                self.assertEqual(self.find(source, "real_example"), "def real_example():\n    return 2\n")

    def test_shorter_and_wrong_character_closers_do_not_end_outer_fence(self):
        source = (
            "````text\n```\n~~~~\n```python\ndisplayed_only = True\n```\n````\n```python\nreal_example = True\n```\n"
        )
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.find(source, "displayed_only")
        self.assertEqual(self.find(source, "real_example"), "real_example = True\n")

    def test_quoted_outer_fence_needs_matching_quote_depth_to_close(self):
        source = (
            "> ````text\n````\n> ```python\n> displayed_only = True\n> ```\n"
            "> ````\n> ```python\n> real_example = True\n> ```\n"
        )
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.find(source, "displayed_only")
        self.assertEqual(self.find(source, "real_example"), "real_example = True\n")

    def test_tilde_python_fence_and_longer_closer_are_supported(self):
        source = "~~~python\ndef real_example():\n    return 3\n~~~~~\n"
        self.assertEqual(self.find(source, "real_example"), "def real_example():\n    return 3\n")

    def test_nested_quote_prefix_and_fence_indentation_are_removed(self):
        source = "> >   ```python\n> >   def real_example():\n> >       return 4\n> >   ```\n"
        code = self.find(source, "real_example")
        namespace = execute_definitions(code, ["real_example"], {})
        self.assertEqual(namespace["real_example"](), 4)

    def test_code_and_output_keep_their_own_fence_limits(self):
        source = (
            "````markdown\n```python\nprint(7)\n```\n```text\nignored\n```\n````\n"
            ">   ~~~python\n>   print(7)\n>   ~~~\n>\n>   ````text\n>   7\n>   ```\n>   ````\n"
        )
        with patch.object(example_source, "read_book", return_value={"part-01.md": source}):
            self.assertEqual(find_python_with_output("print(7)"), ("print(7)\n", ["7", "```"]))

    def test_missing_output_does_not_use_the_next_examples_result(self):
        first = "```python\nprint(1)\n```\n"
        for second in ("", "~~~python\nprint(2)\n~~~\n~~~text\n2\n~~~\n"):
            files = {"part-01.md": first + second, "part-02.md": "~~~text\n1\n~~~\n"}
            with (
                patch.object(example_source, "read_book", return_value=files),
                self.assertRaisesRegex(ValueError, "text block"),
            ):
                find_python_with_output("print(1)")

    def test_all_python_snippets_parse_including_quoted_examples(self):
        samples = []
        for file, source in example_source.read_book(example_source.BASICS).items():
            for index, code in enumerate(example_source._python_blocks(source), 1):
                with self.subTest(file=file.name, block=index):
                    ast.parse(code, filename=f"{file.name} (example {index})")
                    samples.append(code)
        self.assertIn(find_python_block("client.responses.create("), samples)

    def test_duplicate_markers_fail_instead_of_picking_an_arbitrary_example(self):
        source = "```python\nmarker = 1\n```\n```python\nmarker = 2\n```\n"
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.find(source, "marker")

    def test_definition_selection_does_not_run_imports_or_sample_api_calls(self):
        code = (
            "import nonexistent_example_dependency\n"
            "raise RuntimeError('sample API calls must not run')\n"
            "def example():\n    return 5\n"
        )
        namespace = execute_definitions(code, ["example"], {})
        self.assertEqual(namespace["example"](), 5)
        with self.assertRaises(ValueError):
            execute_definitions(code, ["missing"], {})


class ReaderSetupTests(unittest.TestCase):
    def test_examples_import_without_model_clients_or_output(self):
        for path in example_source.EXAMPLES.glob("*.py"):
            with (
                self.subTest(example=path.name),
                patch("langchain_openai.ChatOpenAI", side_effect=AssertionError("Model on import")),
                patch("langchain_openai.OpenAIEmbeddings", side_effect=AssertionError("Embeddings on import")),
                redirect_stdout(StringIO()) as output,
            ):
                run_path(str(path))
                self.assertEqual(output.getvalue(), "")

    def test_travel_example_runs_and_matches_the_printed_conversation(self):
        code = find_python_block('"content": "دومی"')
        source = example_source.book_text()
        shown = source.split(code, 1)[1].split("</table>", 1)[0]
        expected = [
            f"{role} {text}"
            for role, text in re.findall(r"<b>(?:&nbsp;)*(\w+)(?:&nbsp;)*</b></sub></td><td[^>]*>(.*?)</td>", shown)
        ]
        namespace = {}
        with redirect_stdout(StringIO()) as output:
            exec(code, namespace)
        messages = namespace["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[-2]["content"], "هوا برات مهم‌تره یا خلوت بودن شهر؟")
        self.assertEqual(output.getvalue().splitlines(), [f"{m['role']} {m['content']}" for m in messages])
        self.assertEqual(output.getvalue().splitlines(), expected)

    def test_copied_few_shot_prompts_end_with_unanswered_fields(self):
        source = example_source.book_text()
        prompts = [body for language, body in example_source._fenced_blocks(source) if language == "text"]
        # A conversation table holds one example in each row, with <br> between its lines.
        prompts += [
            "".join(f"\n{cell}" for cell in re.findall(r'<td width="1000">(.*?)</td>', table)).replace("<br>", "\n")
            for table in re.findall(r"^<table>\n.*?^</table>$", source, re.M | re.S)
        ]
        for label, fields, solved in [
            ("متن", ["رنگ", "مزه"], 2),
            ("تیکت", ["بخش", "اولویت", "حس"], 3),
        ]:
            with self.subTest(label=label):
                marker = f"\n{label}: "
                (prompt,) = (p for p in prompts if marker in p and f"\n{fields[0]}: " in p)
                inputs = prompt.split(marker)[1:]
                self.assertEqual(len(inputs), solved + 1)
                for example in inputs[:-1]:
                    for field in fields:
                        self.assertRegex(example, rf"(?m)^{field}: [^؟\s]")
                self.assertEqual(inputs[-1].splitlines()[1:], [f"{field}: ؟" for field in fields])

    def test_cost_example_matches_rates_and_reverses_the_choice_in_the_exercise(self):
        code, shown = find_python_with_output("request_count = 1_000")
        self.assertEqual(shown, ["A: $1.00 + $2.00 = $3.00", "B: $2.00 + $0.50 = $2.50"])
        for length, expected in [(500, shown), (250, ["A: $1.00 + $1.00 = $2.00", "B: $2.00 + $0.25 = $2.25"])]:
            with self.subTest(length=length), redirect_stdout(StringIO()) as output:
                exec(code.replace("output_tokens = 500", f"output_tokens = {length}"), {})
                self.assertEqual(output.getvalue().splitlines(), expected)

    def test_the_persian_order_code_keeps_its_leading_zeroes(self):
        code = find_python_block("digits = str.maketrans")
        namespace = {}
        with redirect_stdout(StringIO()) as output:
            exec(code, namespace)
        self.assertEqual(namespace["saved"], "0072")
        self.assertEqual("٠٠٧٢".translate(namespace["digits"]), "0072")
        self.assertEqual(output.getvalue().splitlines(), ["False True", "False True", "True True"])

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
        example = find_python_block("max_completion_tokens=50,")
        for reason, text, shown in [
            ("stop", "پایان داستان.", "پایان داستان."),
            ("length", "گربه رفت تا", "گربه رفت تا"),
            ("length", None, "[متنی نرسید]"),
        ]:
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
                    exec(example, namespace)
                sdk.OpenAI.assert_called_once_with()
                create.assert_called_once()
                self.assertEqual(create.call_args.kwargs["max_completion_tokens"], 50)
                self.assertEqual(output.getvalue(), f"{shown}\nدلیل پایان: {reason}\n")


if __name__ == "__main__":
    unittest.main()
