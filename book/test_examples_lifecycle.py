"""Keyless regression checks for the executable README examples.

Definitions and output expressions come from README, not copies of their logic.
HTTP fixtures exercise the real SDK integration; no live API calls are allowed.
"""

import ast
import contextlib
from copy import deepcopy
import io
import json
import socket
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


class StreamingExamples(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        for name in ("print_openai_stream", "print_anthropic_stream", "print_anthropic_message", "print_openai_message"):
            execute_definitions(find_python_block(f"def {name}("), [name], self.ns)

    def capture(self, function, arg):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            function(arg)
        return output.getvalue()

    def test_openai_simple_marks_incomplete_refused_and_no_text(self):
        for item in [response("partial", finish="length"), response(None),
                     response("", refusal="no"), NS(choices=[])]:
            with self.subTest(response=item):
                output = self.capture(self.ns["print_openai_message"], item)
                self.assertIn("پاسخ متنی", output)
        output = self.capture(self.ns["print_openai_message"], response("سلام"))
        self.assertEqual(output, "سلام\n")

    def test_openai_usage_only_chunk_and_success(self):
        text = self.capture(self.ns["print_openai_stream"],
                            [chunk("سلام"), chunk(finish="stop"), NS(choices=[])])
        self.assertEqual(text, "سلام")

    def test_openai_whitespace_is_preserved_but_does_not_count_as_text(self):
        display = self.ns["print_openai_stream"]
        stop = chunk(finish="stop")
        self.assertIn("کامل نشد", self.capture(display, [chunk("   "), stop]))
        self.assertEqual(self.capture(display, [chunk("سلام"), chunk(" "), stop]), "سلام ")

    def test_openai_incomplete_missing_refusal_and_nontext_endings(self):
        cases = [[chunk("partial"), chunk(finish="length")],
                 [chunk("partial")], [chunk(refusal="no", finish="stop")],
                 [chunk(finish="tool_calls")]]
        for stream in cases:
            with self.subTest(stream=stream):
                text = self.capture(self.ns["print_openai_stream"], stream)
                self.assertIn("کامل نشد", text)

    def test_disconnected_stream_keeps_partial_visible_and_reports_incomplete(self):
        def interrupted():
            yield chunk("partial")
            raise ConnectionError("disconnected")
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(ConnectionError):
            self.ns["print_openai_stream"](interrupted())
        self.assertIn("partial", output.getvalue())
        self.assertIn("ناتمام", output.getvalue())

    def test_anthropic_final_reason_and_no_text_are_checked(self):
        for stop, texts, warning in [("end_turn", ["سلام"], False),
                                     ("max_tokens", ["partial"], True),
                                     ("end_turn", [], True)]:
            with self.subTest(stop=stop, texts=texts):
                final_reads = []
                stream = NS(text_stream=iter(texts), get_final_message=lambda: (
                    final_reads.append(True) or NS(stop_reason=stop)))
                output = self.capture(self.ns["print_anthropic_stream"], stream)
                self.assertEqual(final_reads, [True])
                self.assertEqual("کامل نشد" in output, warning)

    def test_anthropic_simple_does_not_silently_print_thinking_only(self):
        message = NS(content=[NS(type="thinking", thinking="hidden")],
                     stop_reason="max_tokens")
        output = self.capture(self.ns["print_anthropic_message"], message)
        self.assertIn("کامل نشد", output)
        self.assertNotIn("hidden", output)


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

    def test_book_json_validates_message_before_parsing_and_checks_fields(self):
        valid = json.dumps(self.book)
        self.run_example(self.book_code, message(valid))
        self.assertEqual(self.requests[0]["text"]["format"]["type"], "json_object")
        self.assertEqual(ast.literal_eval(self.stdout.getvalue()), self.book)
        for reply in [
            message(valid, status="incomplete"), message(valid, refused=True),
            message("  "), message('{"title": "بوف کور", "author":'),
            message(valid[:-1]), message('{"title": "بوف کور"}'), message("[]"),
            message(json.dumps(dict(self.book, author=" "))),
            message(json.dumps(dict(self.book, year=True))),
            message(json.dumps(dict(self.book, extra=1))),
        ]:
            with self.subTest(reply=reply):
                with self.assertRaises(ValueError):
                    self.run_example(self.book_code, reply)
                self.assertEqual(self.stdout.getvalue(), "")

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

    def test_actual_sdk_responses_blocks_print_as_clean_text_in_both_agents(self):
        text = "متن فارسی با نیم‌فاصله"
        reply = self.run_example(self.weather_code, message(text))["reply"]
        self.assertIsInstance(reply.content, list)
        self.assertEqual(reply.text, text)
        markers = ['print(f"ابزارهای اجراشده: {tools_used}")',
                   "def get_exchange_rate(currency: str)"]
        for marker in markers:
            code = find_python_block(marker)
            expressions = [node for node in ast.parse(code).body
                           if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                           and isinstance(node.value.func, ast.Name) and node.value.func.id == "print"
                           and any(isinstance(child, ast.Attribute) and child.attr == "text"
                                   for child in ast.walk(node))]
            self.assertEqual(len(expressions), 1)
            module = ast.Module(body=expressions, type_ignores=[])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(module, "README-print", "exec"), {"result": {"messages": [reply]}})
            self.assertIn(text, output.getvalue())
            self.assertNotIn("{'type':", output.getvalue())


if __name__ == "__main__":
    unittest.main()
