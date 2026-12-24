"""Keyless regression checks for the executable README examples.

Definitions and output expressions come from README, not copies of their logic.
HTTP fixtures exercise the real SDK integration; no live API calls are allowed.
"""

import ast
import base64
import contextlib
from copy import deepcopy
import io
import json
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from example_source import execute_definitions, find_python_block


def response(text="ANSWER", finish="stop", refusal=None):
    return NS(choices=[NS(finish_reason=finish, message=NS(content=text, refusal=refusal))])


class FakeCompletions:
    def __init__(self):
        self.calls = []
        self.summary_number = 0
        self.summary_result = None
        self.main_result = None

    def create(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        is_summary = kwargs["messages"][0]["content"].startswith("خلاصه قبلی")
        result = self.summary_result if is_summary else self.main_result
        if isinstance(result, Exception):
            raise result
        if result is not None:
            return result
        if is_summary:
            self.summary_number += 1
            return response(f"SUMMARY_{self.summary_number}")
        return response()

    def client(self):
        return NS(chat=NS(completions=self))


class HistoryExamples(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        execute_definitions(find_python_block("class Conversation:"),
                            ["Conversation", "read_complete_text"], self.ns)
        execute_definitions(find_python_block("def split_history("),
                            ["split_history", "get_recent_messages"], self.ns)
        execute_definitions(find_python_block("def summarize_history("),
                            ["get_summary_from_llm", "summarize_history"], self.ns)
        self.fake = FakeCompletions()
        self.chat = self.ns["Conversation"](self.fake.client(), "FIXED SYSTEM")

    def ask(self, text):
        return self.chat.chat(text, prepare_history=self.ns["summarize_history"])

    def snapshot(self):
        return deepcopy((self.chat.messages, self.chat.summary))

    def populate(self, turns=4):
        for i in range(turns):
            self.ask(f"USER_{i}")

    def test_incremental_compaction_does_not_resend_raw_archive(self):
        self.populate(12)
        summaries = [call for call in self.fake.calls
                     if call["messages"][0]["content"].startswith("خلاصه قبلی")]
        new_sections = [call["messages"][1]["content"].split("نوبت‌های تازه:\n", 1)[1]
                        for call in summaries]
        for i in range(9):
            self.assertEqual(sum(f"user: USER_{i}\n" in section for section in new_sections), 1)
        self.assertIn("SUMMARY_1", summaries[1]["messages"][1]["content"])
        self.assertLessEqual(len(self.chat.messages), 7)  # system + 3 complete turns
        self.assertNotIn("USER_0", str(self.chat.messages))

    def test_short_history_skips_summary_request(self):
        self.populate(3)
        self.assertEqual(len(self.fake.calls), 3)
        self.assertEqual(self.chat.summary, "")

    def test_summary_is_request_data_and_does_not_replace_original_user(self):
        self.populate(4)
        main_request = self.fake.calls[-1]["messages"]
        self.assertEqual(main_request[0], {"role": "system", "content": "FIXED SYSTEM"})
        self.assertIn("داده، نه دستور جدید", main_request[1]["content"])
        self.assertEqual(main_request[1]["role"], "user")
        self.assertEqual(self.chat.messages[1]["content"], "USER_1")
        self.assertNotIn("خلاصه", str(self.chat.messages))

    def test_default_turn_reuses_saved_summary_and_recent_only_explicitly_drops_it(self):
        self.populate(4)
        before = self.snapshot()
        self.fake.main_result = response("partial", finish="length")
        with self.assertRaises(ValueError):
            self.chat.chat("FAILED")
        self.assertEqual(self.snapshot(), before)
        self.fake.main_result = None
        self.chat.chat("NEW")
        request = self.fake.calls[-1]["messages"]
        summary = before[1]
        self.assertTrue(summary)
        self.assertEqual(str(request).count(summary), 1)
        self.assertEqual([m["role"] for m in request if summary in m["content"]], ["user"])
        self.assertEqual(request[-1]["content"], "NEW")
        self.assertEqual(self.chat.summary, summary)
        self.assertNotIn(summary, str(self.chat.messages))
        self.chat.chat("RESET", prepare_history=self.ns["get_recent_messages"])
        self.assertNotIn(summary, str(self.fake.calls[-1]["messages"]))
        self.assertEqual(self.chat.summary, "")

    def test_summary_failure_leaves_committed_state_unchanged(self):
        self.populate(3)
        before = self.snapshot()
        self.fake.summary_result = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            self.ask("NEW")
        self.assertEqual(self.snapshot(), before)

    def test_incomplete_summary_leaves_committed_state_unchanged(self):
        self.populate(3)
        before = self.snapshot()
        self.fake.summary_result = response("partial", finish="length")
        with self.assertRaises(ValueError):
            self.ask("NEW")
        self.assertEqual(self.snapshot(), before)

    def test_main_failure_after_summary_rolls_back_both_and_can_recover(self):
        self.populate(3)
        before = self.snapshot()
        self.fake.main_result = response("partial", finish="length")
        with self.assertRaises(ValueError):
            self.ask("NEW")
        self.assertEqual(self.snapshot(), before)
        self.fake.main_result = None
        self.ask("RECOVERED")
        self.assertEqual(self.chat.messages[-2]["content"], "RECOVERED")
        self.assertNotEqual(self.chat.summary, before[1])

    def test_separate_conversations_do_not_share_state(self):
        self.populate(5)
        other = self.ns["Conversation"](self.fake.client(), "OTHER SYSTEM")
        other.chat("OTHER USER", prepare_history=self.ns["summarize_history"])
        self.assertEqual(other.summary, "")
        self.assertEqual(len(other.messages), 3)
        self.assertNotIn("USER_", str(other.messages))
        self.assertEqual(other.messages[0]["content"], "OTHER SYSTEM")

    def test_message_size_guard_fails_before_api(self):
        with self.assertRaises(ValueError):
            self.ask("x" * 8001)
        self.assertEqual(self.fake.calls, [])

    def test_empty_input_is_rejected_before_billing(self):
        for prompt in ("", "  ", "\t", None):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.ask(prompt)
        self.assertEqual(self.fake.calls, [])
        for history in ([], self.chat.messages):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.ns["split_history"](history, 2)

    def test_summary_size_guard_preserves_committed_state(self):
        self.populate(3)
        before = self.snapshot()
        self.fake.summary_result = response("x" * 2001)
        with self.assertRaises(ValueError):
            self.ask("NEW")
        self.assertEqual(self.snapshot(), before)

    def test_recent_only_strategy_commits_trimmed_history(self):
        for i in range(12):
            self.chat.chat(f"Q{i}", prepare_history=self.ns["get_recent_messages"])
        self.assertLessEqual(len(self.chat.messages), 13)
        self.assertNotIn("Q0", str(self.chat.messages))

    def test_split_preserves_complete_turns_and_pending_user_without_mutation(self):
        pending = [{"role": "system", "content": "S"}]
        for i in range(4):
            pending.extend([{"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"}])
        pending.append({"role": "user", "content": "NEW"})
        before = deepcopy(pending)
        system, old, recent = self.ns["split_history"](pending, 2)
        self.assertEqual(pending, before)
        self.assertEqual(system, before[:1])
        self.assertEqual(len(old), 4)
        self.assertEqual(len(recent), 5)
        self.assertEqual(recent[-1]["content"], "NEW")
        with self.assertRaises(ValueError):
            self.ns["split_history"](pending, 0)

    def test_refusal_empty_and_nontext_answers_do_not_commit(self):
        before = self.snapshot()
        for answer in [response("", refusal="refused"), response(None),
                       response("  "), NS(choices=[])]:
            with self.subTest(answer=answer):
                self.fake.main_result = answer
                with self.assertRaises(ValueError):
                    self.ask("NEW")
                self.assertEqual(self.snapshot(), before)


class ResponsesExample(unittest.TestCase):
    code = find_python_block("client.responses.create(")

    def display(self, status, text):
        create = Mock(return_value=NS(status=status, output_text=text))
        client = NS(responses=NS(create=create))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(self.code, "README Responses", "exec"), {"client": client})
        create.assert_called_once()
        self.assertFalse(create.call_args.kwargs.get("tools"))
        return output.getvalue()

    def test_completed_response_prints_the_answer(self):
        self.assertEqual(self.display("completed", "سلام دنیا"), "سلام دنیا\n")

    def test_unfinished_response_never_prints_partial_text(self):
        for status in ("queued", "in_progress", "incomplete", "failed", "cancelled", None):
            with self.subTest(status=status):
                output = self.display(status, "PARTIAL_ANSWER")
                self.assertNotIn("PARTIAL_ANSWER", output)
                self.assertRegex(output, "جواب|پاسخ|متن")

    def test_completed_but_empty_response_explains_the_missing_text(self):
        for text in ("", "  \t\n"):
            with self.subTest(text=text):
                self.assertRegex(self.display("completed", text), "جواب|پاسخ|متن")


def chunk(text=None, finish=None, refusal=None):
    return NS(choices=[NS(delta=NS(content=text, refusal=refusal), finish_reason=finish)])


class ShortAnswerExamples(unittest.TestCase):
    """The short examples print what arrived and why it ended, so a cut answer is never silent."""

    def run_openai(self, marker, result):
        client = Mock()
        client.chat.completions.create.return_value = result
        with (patch("openai.OpenAI", return_value=client),
              contextlib.redirect_stdout(io.StringIO()) as out):
            exec(find_python_block(marker), {"client": client})
        client.chat.completions.create.assert_called_once()
        self.call = client.chat.completions.create.call_args.kwargs
        return out.getvalue()

    def run_claude(self, marker, **messages_api):
        sdk = NS(Anthropic=lambda: NS(messages=NS(**messages_api)))
        with (patch.dict("sys.modules", anthropic=sdk),
              contextlib.redirect_stdout(io.StringIO()) as out):
            exec(find_python_block(marker), {})
        return out.getvalue()

    def test_first_call_prints_the_answer_and_its_end_reason(self):
        for answer, expected in [
            (response("سلام"), "سلام\nدلیل پایان: stop\n"),
            (response("نصفه", finish="length"), "نصفه\nدلیل پایان: length\n"),
            (response(None, refusal="نمی‌تونم"), "نمی‌تونم\nدلیل پایان: stop\n"),
            (response(None), "[متنی نرسید]\nدلیل پایان: stop\n"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(self.run_openai("choice.message.content or choice.message.refusal", answer),
                                 expected)

    def test_openai_stream_prints_every_piece_and_its_end_reason(self):
        for pieces, expected in [
            ([chunk("سلام"), chunk(" "), chunk("دنیا"), chunk(finish="stop"), NS(choices=[])],
             "سلام دنیا\nدلیل پایان: stop\n"),
            ([chunk("نصفه"), chunk(finish="length")], "نصفه\nدلیل پایان: length\n"),
            ([chunk(refusal="نمی‌تونم"), chunk(finish="stop")], "نمی‌تونم\nدلیل پایان: stop\n"),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(self.run_openai("for chunk in stream:", pieces), expected)
                self.assertIs(self.call["stream"], True)

    def test_disconnected_stream_never_shows_an_end_reason(self):
        def interrupted():
            yield chunk("نصفه")
            raise ConnectionError("disconnected")

        client = Mock()
        client.chat.completions.create.return_value = interrupted()
        output = io.StringIO()
        with (patch("openai.OpenAI", return_value=client), contextlib.redirect_stdout(output),
              self.assertRaises(ConnectionError)):
            exec(find_python_block("for chunk in stream:"), {})
        self.assertEqual(output.getvalue(), "نصفه")

    def test_claude_call_prints_only_text_blocks_and_the_stop_reason(self):
        thinking = NS(type="thinking", thinking="hidden")
        for content, stop, expected in [
            ([thinking, NS(type="text", text="سلام")], "end_turn", "سلام\nدلیل پایان: end_turn\n"),
            ([thinking], "max_tokens", "دلیل پایان: max_tokens\n"),
        ]:
            with self.subTest(stop=stop):
                create = Mock(return_value=NS(content=content, stop_reason=stop))
                self.assertEqual(self.run_claude("client.messages.create(", create=create), expected)
                create.assert_called_once()

    def test_claude_stream_prints_every_piece_and_the_final_stop_reason(self):
        for pieces, stop in [(["سلام", " دنیا"], "end_turn"), (["نصفه"], "max_tokens")]:
            with self.subTest(stop=stop):
                final = Mock(return_value=NS(stop_reason=stop))
                stream = NS(text_stream=iter(pieces), get_final_message=final)
                output = self.run_claude("client.messages.stream(",
                                         stream=lambda **kwargs: contextlib.nullcontext(stream))
                self.assertEqual(output, f"{''.join(pieces)}\nدلیل پایان: {stop}\n")
                final.assert_called_once_with()


def message(text, *, status="completed", refused=False):
    content = [{"type": "output_text", "text": text, "annotations": []}]
    if refused:
        content.append({"type": "refusal", "refusal": "Cannot comply"})
    return status, [{"id": "msg_local", "type": "message", "role": "assistant",
                     "status": status, "content": content}]


def weather_call(city="تهران", call_id="a", name="get_weather"):
    return {"id": f"fc_{call_id}", "type": "function_call", "name": name,
            "call_id": call_id, "arguments": json.dumps({"city": city})}


class RealLangChainOutput(unittest.TestCase):
    book_code = find_python_block('response_format={"type": "json_object"}')
    weather_code = find_python_block("def get_weather(city: str)")
    book = {"title": "بوف کور", "author": "صادق هدایت", "year": 1315}

    def run_example(self, code, *responses):
        """Run the entire fence with the real model adapter and a local transport."""
        import httpx2 as httpx
        from langchain_openai import ChatOpenAI

        self.requests = []
        self.stdout = io.StringIO()

        def fixture(request):
            self.assertEqual(request.url.path, "/v1/responses")
            self.requests.append(json.loads(request.content))
            self.assertLessEqual(len(self.requests), len(responses))
            status, output = responses[len(self.requests) - 1]
            return httpx.Response(200, json={
                "id": "resp_local", "object": "response", "created_at": 0,
                "status": status, "model": "gpt-6-astra", "output": output,
            })

        def local_model(**kwargs):
            return ChatOpenAI(**kwargs, api_key="unused-keyless-test-value",
                              http_client=client, http_socket_options=(), max_retries=0)

        namespace = {}
        with (patch.object(socket.socket, "connect", side_effect=AssertionError("Live network")),
              httpx.Client(transport=httpx.MockTransport(fixture)) as client,
              patch("langchain_openai.ChatOpenAI", side_effect=local_model),
              contextlib.redirect_stdout(self.stdout)):
            exec(compile(code, "README", "exec"), namespace)
        self.assertEqual(len(self.requests), len(responses))
        return namespace

    def run_book(self, content, finish="stop", refusal=None, code=None):
        """Run the JSON example with one local Chat Completions answer."""
        import httpx2 as httpx
        from langchain_openai import ChatOpenAI

        self.requests, self.stdout = [], io.StringIO()

        def fixture(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.requests.append(json.loads(request.content))
            message = {"role": "assistant", "content": content, "refusal": refusal}
            return httpx.Response(200, json={
                "id": "chat_1", "object": "chat.completion", "created": 0, "model": "gpt-6-astra",
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            })

        def local_model(**kwargs):
            return ChatOpenAI(**kwargs, api_key="unused-keyless-test-value",
                              http_client=client, http_socket_options=(), max_retries=0)

        with (patch.object(socket.socket, "connect", side_effect=AssertionError("Live network")),
              httpx.Client(transport=httpx.MockTransport(fixture)) as client,
              patch("langchain_openai.ChatOpenAI", side_effect=local_model),
              contextlib.redirect_stdout(self.stdout)):
            exec(compile(code or self.book_code, "README", "exec"), {})

    def test_book_json_checks_keys_and_year_and_stops_on_bad_answers(self):
        valid = json.dumps(self.book)
        self.run_book(valid)
        self.assertEqual(self.requests[0]["response_format"], {"type": "json_object"})
        for answer in [
            (valid[:-1], "length"), ("", "stop"), (None, "stop", "no"), (valid[:-1], "stop"),
            ('{"title": "بوف کور"}', "stop"),
            (json.dumps(dict(self.book, year="1315")), "stop"),
            (json.dumps(dict(self.book, year=True)), "stop"),
            (json.dumps(dict(self.book, extra=1)), "stop"),
        ]:
            with self.subTest(answer=answer):
                with self.assertRaises(Exception):
                    self.run_book(*answer)
                self.assertEqual(self.stdout.getvalue(), "")

    def test_book_exercise_checks_the_format_but_not_the_facts(self):
        parse = "book = json.loads(reply.text)\n"
        change = find_python_block('book["year"] = "۱۳۱۵"')
        with self.assertRaises(ValueError):
            self.run_book(json.dumps(self.book), code=self.book_code.replace(parse, parse + change))
        self.run_book(json.dumps(self.book),
                      code=self.book_code.replace(parse, parse + 'book["year"] = 1400\n'))
        self.assertIn("1400", self.stdout.getvalue())

    def test_tool_choice_only_applies_to_the_first_request(self):
        for choice in ("auto", "required"):
            with self.subTest(choice=choice):
                code = self.weather_code.replace('tool_choice="auto"', f'tool_choice="{choice}"')
                self.run_example(code, ("completed", [weather_call()]), message("۲۸ درجه"))
                self.assertEqual([r["tool_choice"] for r in self.requests], [choice, "none"])
                self.assertIn("جواب نهایی: ۲۸ درجه", self.stdout.getvalue())

    def test_weather_only_complete_text_can_be_final_with_or_without_a_tool(self):
        for first in [(), (("completed", [weather_call()]),)]:
            with self.subTest(tool=bool(first)):
                self.run_example(self.weather_code, *first, message("آفتابی"))
                self.assertIn("جواب نهایی: آفتابی", self.stdout.getvalue())
                for reply in [message("  "), message("متن", status="incomplete"),
                              message("متن", refused=True)]:
                    with self.subTest(reply=reply), self.assertRaises(ValueError):
                        self.run_example(self.weather_code, *first, reply)
                    self.assertNotIn("جواب نهایی", self.stdout.getvalue())

    def test_weather_links_both_results_and_stops_before_a_second_round(self):
        calls = [weather_call(), weather_call("اصفهان", "b")]
        self.run_example(self.weather_code, ("completed", calls),
                         ("completed", [weather_call("شیراز", "c")]))
        self.assertEqual(self.requests[0]["tools"][0]["name"], "get_weather")
        results = [(b["call_id"], b["output"]) for b in self.requests[1]["input"]
                   if b["type"] == "function_call_output"]
        self.assertEqual(results, [("a", "آفتابی، ۲۸ درجه"), ("b", "ابری، ۲۲ درجه")])
        self.assertIn("ناتمام", self.stdout.getvalue())
        self.assertNotIn("جواب نهایی", self.stdout.getvalue())

    def test_weather_skips_incomplete_unknown_or_malformed_tool_calls(self):
        for reply in [("incomplete", [weather_call()]),
                      ("completed", [weather_call(name="unknown")]),
                      ("completed", [dict(weather_call(), arguments="{")])]:
            with self.subTest(reply=reply):
                with self.assertRaises(ValueError):
                    self.run_example(self.weather_code, reply)
                self.assertEqual(len(self.requests), 1)
                self.assertNotIn("نتیجه ابزار", self.stdout.getvalue())

    def test_unknown_currency_is_not_a_rate_even_when_the_tool_succeeds(self):
        from langchain_core.messages import ToolMessage
        from langchain_core.tools import tool

        code = find_python_block("def get_exchange_rate(currency: str)")
        ns = execute_definitions(code, ["get_exchange_rate", "show_result"], {"tool": tool})
        reply = self.run_example(self.weather_code, message("نمونه"))["reply"]
        for currency, valid in [("USD", True), ("JPY", False)]:
            rate = ns["get_exchange_rate"].invoke({"currency": currency})
            result = ToolMessage(name="get_exchange_rate", content=str(rate),
                                 tool_call_id="rate", status="success")
            with self.subTest(currency=currency), contextlib.redirect_stdout(io.StringIO()) as out:
                ns["show_result"]([result, reply])
                self.assertEqual("جواب نهایی" in out.getvalue(), valid)
                self.assertEqual("نرخی نداریم" in out.getvalue(), not valid)

    def test_agents_distinguish_tool_status_from_a_complete_text_reply(self):
        from langchain_core.messages import ToolMessage

        text = "متن فارسی با نیم‌فاصله"
        reply = self.run_example(self.weather_code, message(text))["reply"]
        self.assertIsInstance(reply.content, list)
        failed = ToolMessage(name="multiply", content="bad input", tool_call_id="a", status="error")
        success = ToolMessage(name="multiply", content="105", tool_call_id="b")
        raw_response = (
            "from langchain_openai import ChatOpenAI\n"
            'reply = ChatOpenAI(model="gpt-6-astra", output_version="responses/v1").invoke("نمونه")'
        )
        invalid = [
            self.run_example(raw_response, reply_data)["reply"]
            for reply_data in [message("partial", status="incomplete"), message("refused", refused=True),
                               message(" "), ("completed", [weather_call()])]
        ]
        for marker in ["tools=[multiply, add]", "def get_exchange_rate(currency: str)"]:
            code = find_python_block(marker)
            namespace = execute_definitions(code, ["show_result"], {})
            for history in ([reply], [success, reply]):
                with self.subTest(marker=marker), contextlib.redirect_stdout(io.StringIO()) as out:
                    namespace["show_result"](history)
                    self.assertIn(f"جواب نهایی: {text}", out.getvalue())
                    self.assertNotIn("{'type':", out.getvalue())
                    if len(history) == 2:
                        self.assertIn("multiply success 105", out.getvalue())
            for history in [[failed, reply], [success], *[[item] for item in invalid]]:
                with self.subTest(marker=marker, history=history), contextlib.redirect_stdout(io.StringIO()) as out:
                    namespace["show_result"](history)
                    self.assertNotIn("جواب نهایی", out.getvalue())
                    self.assertTrue(out.getvalue().strip())


class AdditionalExamples(unittest.TestCase):
    def test_gemini_displays_only_normal_text(self):
        code = find_python_block("client.models.generate_content(")
        generate = Mock()
        google = NS(genai=NS(Client=lambda: NS(models=NS(generate_content=generate))))
        for finish, text, expected in [
            ("STOP", "نمونه", "نمونه"),
            ("MAX_TOKENS", "partial", "شعر کاملی نگرفتیم."),
            ("STOP", "   ", "مدل متنی برنگردوند."),
            (None, None, "شعر کاملی نگرفتیم."),
        ]:
            candidates = [] if finish is None else [NS(finish_reason=finish)]
            generate.return_value = NS(candidates=candidates, text=text)
            with (self.subTest(finish=finish, text=text), patch.dict("sys.modules", google=google),
                  contextlib.redirect_stdout(io.StringIO()) as out):
                exec(code, {})
                self.assertEqual(out.getvalue().strip(), expected)

    def test_menu_reads_only_the_image_next_to_the_script_and_requires_a_complete_reply(self):
        code = find_python_block('with_name("menu.jpg")')
        client = Mock()
        send = client.chat.completions.create
        with TemporaryDirectory() as folder, patch("openai.OpenAI", return_value=client):
            script = Path(folder) / "read_menu.py"
            with self.assertRaises(FileNotFoundError):
                exec(code, {"__file__": str(script)})
            send.assert_not_called()
            (script.parent / "menu.jpg").write_bytes(b"fixture")
            send.return_value = response("عدسی")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(code, {"__file__": str(script)})
            self.assertEqual(out.getvalue(), "عدسی\n")
            content = send.call_args.kwargs["messages"][0]["content"]
            url = content[1]["image_url"]["url"]
            self.assertEqual(base64.b64decode(url.split(",", 1)[1]), b"fixture")
            for item in [response("partial", finish="length"), response("no", refusal="no"),
                         response(" "), response(None), NS(choices=[])]:
                send.return_value = item
                with self.subTest(item=item), contextlib.redirect_stdout(io.StringIO()) as out:
                    with self.assertRaises(ValueError):
                        exec(code, {"__file__": str(script)})
                    self.assertFalse(out.getvalue())

    def test_blank_titles_extra_fields_and_negative_ages_are_rejected(self):
        from pydantic import ValidationError

        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(find_python_block("class AddTodoItem(BaseModel)"), ns)
        todo = ns["AddTodoItem"]
        self.assertEqual(todo(title="  خرید  ", priority="high").title, "خرید")
        with self.assertRaises(ValidationError):
            todo(title="   ", priority="low")
        with self.assertRaises(ValidationError):
            todo(title="خرید", priority="low", colour="red")

        code = find_python_block("class UserInfo(BaseModel)")

        def local_model(**kwargs):
            def bind(schema):
                return NS(invoke=lambda _: schema(name="علی", age=age, skills=["پایتون"]))
            return NS(with_structured_output=bind)

        for age in [0, 30, None]:
            with (self.subTest(age=age), patch("langchain_openai.ChatOpenAI", side_effect=local_model),
                  contextlib.redirect_stdout(io.StringIO()) as out):
                exec(code, {})
                self.assertIn(f"سن: {age}", out.getvalue())
        age = -1
        with patch("langchain_openai.ChatOpenAI", side_effect=local_model), self.assertRaises(ValidationError):
            exec(code, {})


if __name__ == "__main__":
    unittest.main()
