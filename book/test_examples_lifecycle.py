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
import re
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from example_source import README, execute_definitions, find_python_block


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
    setup = find_python_block("from openai import OpenAI\nclient = OpenAI()")
    code = find_python_block("client.responses.create(")

    def first_call(self, code, path, payload):
        import httpx2
        from openai import OpenAI

        requests = []

        def fixture(request):
            requests.append(request)
            return httpx2.Response(200, json={"id": "local", "model": "gpt-6-astra", **payload})

        namespace = {}
        with (patch.object(socket.socket, "connect", side_effect=AssertionError("Live network")),
              httpx2.Client(transport=httpx2.MockTransport(fixture)) as http,
              patch("openai.OpenAI", return_value=OpenAI(api_key="local", http_client=http,
                                                         max_retries=0)) as factory,
              contextlib.redirect_stdout(io.StringIO()) as output):
            exec(self.setup, namespace)
            factory.assert_called_once_with()
            self.assertEqual(requests, [])
            exec(compile(code, "first_call.py", "exec"), namespace)
        self.assertEqual([r.url.path for r in requests], [path])
        self.assertFalse(json.loads(requests[0].content).get("tools"))
        return output.getvalue()

    def test_chat_completions_alternative_sends_only_one_request(self):
        code = find_python_block("def print_openai_message(")
        payload = {"object": "chat.completion", "created": 0, "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "سلام دنیا"},
        }]}
        self.assertEqual(self.first_call(code, "/v1/chat/completions", payload), "سلام دنیا\n")

    def display(self, status, text, *, refused=False):
        _, output = message(text, refused=refused)
        if text is None:
            output[0]["content"].pop(0)
        return self.first_call(self.code, "/v1/responses", {
            "object": "response", "created_at": 0, "status": status, "output": output,
        })

    def test_completed_response_prints_the_answer(self):
        self.assertEqual(self.display("completed", "سلام دنیا"), "سلام دنیا\n")

    def test_refusal_is_reported_even_alongside_text(self):
        for text in (None, "PARTIAL_ANSWER"):
            with self.subTest(text=text):
                output = self.display("completed", text, refused=True)
                self.assertIn("رد کرد", output)
                self.assertNotIn("PARTIAL_ANSWER", output)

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
    math_code = find_python_block("tools=[multiply, add]")
    currency_code = find_python_block("def get_exchange_rate(currency: str)")
    raw_response = (
        "from langchain_openai import ChatOpenAI\n"
        'reply = ChatOpenAI(model="gpt-6-astra", output_version="responses/v1").invoke("نمونه")'
    )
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
                "id": f"resp_{len(self.requests)}", "object": "response", "created_at": 0,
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

    def test_book_sample_keeps_python_order_when_copied(self):
        source = README.read_text(encoding="utf-8")
        section = source.split(self.book_code, 1)[1].split("\n---", 1)[0]
        self.assertIn("**خروجی نمونه**", section)
        sample = re.search(r'<pre\b[^>]*\sdir="ltr"[^>]*>(.*?)</pre>', section, re.DOTALL)
        self.assertIsNotNone(sample)
        self.assertEqual(list(ast.literal_eval(sample[1]).items()), list(self.book.items()))
        # PDF viewers can reorder keys and commas on lines containing Persian.
        lines = [line.strip() for line in sample[1].splitlines()]
        for key in ("title", "author"):
            self.assertIn(repr(self.book[key]), lines)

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

    def test_tool_choice_only_applies_to_the_first_request(self):
        for choice in ("auto", "required"):
            with self.subTest(choice=choice):
                code = self.weather_code.replace('tool_choice="auto"', f'tool_choice="{choice}"')
                self.run_example(code, ("completed", [weather_call()]), message("۲۸ درجه"))
                self.assertEqual([r["tool_choice"] for r in self.requests], [choice, "none"])
                self.assertIn("جواب نهایی طبق جدول برای تهران: آفتابی، ۲۸ درجه", self.stdout.getvalue())

    def test_weather_requires_a_result_for_the_requested_city(self):
        for calls in [[], [weather_call("رشت")], [weather_call("شیراز")]]:
            with self.subTest(calls=calls):
                first = [("completed", calls)] if calls else []
                self.run_example(self.weather_code, *first, message("تهران ۱۱ درجه است"))
                output = self.stdout.getvalue()
                self.assertNotIn("۱۱ درجه", output)
                self.assertNotIn("جواب نهایی", output)
                self.assertIn("برای تهران نگرفتیم", output)
                if calls:
                    city = json.loads(calls[0]["arguments"])["city"]
                    self.assertIn(f"نتیجه ابزار برای {city}", output)

    def test_weather_does_not_confirm_a_missing_row_even_for_the_right_city(self):
        code = self.weather_code.replace('city = "تهران"', 'city = "رشت"')
        self.run_example(code, ("completed", [weather_call("رشت")]), message("رشت ۱۱ درجه است"))
        self.assertIn("رشت", self.requests[0]["input"][0]["content"])
        self.assertNotIn("جواب نهایی", self.stdout.getvalue())
        self.assertIn("برای رشت نگرفتیم", self.stdout.getvalue())

    def test_weather_uses_the_matching_row_even_if_the_model_disagrees(self):
        calls = [weather_call(), weather_call("شیراز", "b")]
        for temperature in ("۲۸", "۳۱"):
            with self.subTest(temperature=temperature):
                code = self.weather_code.replace("آفتابی، ۲۸ درجه", f"آفتابی، {temperature} درجه")
                self.run_example(code, ("completed", calls), message("تهران ۱۱ درجه است"))
                output = self.stdout.getvalue()
                self.assertNotIn("۱۱ درجه", output)
                self.assertIn(f"جواب نهایی طبق جدول برای تهران: آفتابی، {temperature} درجه", output)

    def test_weather_rejects_incomplete_text_with_or_without_tools(self):
        for first in [(), (("completed", [weather_call()]),)]:
            with self.subTest(tool=bool(first)):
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

    def run_agent(self, code, reply=None):
        """Stub only the graph runner. Use the README tools and real LangChain messages."""
        class GraphRecursionError(Exception):
            pass

        invoke = Mock(return_value={"messages": [reply]})
        if reply is None:
            invoke.side_effect = GraphRecursionError
        modules = {
            "langchain.agents": NS(create_agent=Mock(return_value=NS(invoke=invoke))),
            "langgraph.errors": NS(GraphRecursionError=GraphRecursionError),
        }
        with patch.dict("sys.modules", modules):
            ns = self.run_example(code)
        invoke.assert_called_once()
        self.assertEqual(invoke.call_args.kwargs["config"]["recursion_limit"], 6)
        return ns

    def test_both_agents_report_an_unfinished_run_at_the_step_limit(self):
        for code in (self.math_code, self.currency_code):
            with self.subTest(code=code[:100]):
                self.run_agent(code)
                self.assertIn("ناتمام", self.stdout.getvalue())
                self.assertNotIn("جواب نهایی", self.stdout.getvalue())

    def tool_turn(self, ns, **calls):
        from langchain_core.messages import AIMessage

        request = AIMessage(content="", tool_calls=[
            {"id": str(i), "name": name, "args": args}
            for i, (name, args) in enumerate(calls.items())
        ])
        results = [ns[c["name"]].invoke(c) for c in reversed(request.tool_calls)]
        return [request, *results]

    def display_agent(self, ns, history):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ns["show_result"](history)
        return out.getvalue()

    def test_conversion_uses_the_matching_rate_and_local_product(self):
        reply = self.run_example(self.raw_response, message("۷۵ هزار تومان"))["reply"]
        for amount, rate in [(150, 68500), (150, 70000), (2, 68500)]:
            with self.subTest(amount=amount, rate=rate):
                code = self.currency_code.replace('"USD": 68500', f'"USD": {rate}')
                code = code.replace('150, "USD"', f'{amount}, "USD"')
                ns = self.run_agent(code, reply)
                self.assertIn(f"{amount} USD", ns["question"])
                turn = self.tool_turn(ns, get_exchange_rate={"currency": "usd"},
                                      multiply={"a": 150, "b": 500})
                output = self.display_agent(ns, [*turn, reply])
                self.assertIn(f"جواب نهایی: {amount * rate:,} تومان", output)
                self.assertNotIn(reply.text, output)

    def test_conversion_rejects_missing_wrong_or_unmatched_rate(self):
        reply = self.run_example(self.raw_response, message("۷۵ هزار تومان"))["reply"]
        ns = self.run_agent(self.currency_code, reply)
        self.assertNotIn("جواب نهایی", self.stdout.getvalue())
        request, rate = self.tool_turn(ns, get_exchange_rate={"currency": "USD"})
        euros, euro_rate = self.tool_turn(ns, get_exchange_rate={"currency": "EUR"})
        for turn in [
            self.tool_turn(ns, multiply={"a": 150, "b": 68500}),
            [euros, euro_rate], [euros, rate],
            [request], [rate], [request, rate.model_copy(update={"content": "75000"})],
            [request, rate.model_copy(update={"tool_call_id": "other"})],
            [request, rate.model_copy(update={"name": "multiply"})],
        ]:
            with self.subTest(turn=turn):
                self.assertNotIn("جواب نهایی", self.display_agent(ns, [*turn, reply]))

    def test_yen_has_no_rate_even_when_the_tool_succeeds_or_returns_dollars(self):
        reply = self.run_example(self.raw_response, message("۷۵ هزار تومان"))["reply"]
        ns = self.run_agent(self.currency_code.replace('150, "USD"', '150, "JPY"'), reply)
        self.assertIn("150 JPY", ns["question"])
        for code in ("JPY", "USD"):
            with self.subTest(code=code):
                turn = self.tool_turn(ns, get_exchange_rate={"currency": code})
                output = self.display_agent(ns, [*turn, reply])
                self.assertIn("get_exchange_rate success", output)
                if code == "JPY":
                    self.assertIn("ارز پیدا نشد", output)
                self.assertNotIn("جواب نهایی", output)

    def test_agents_require_successful_tools_and_a_complete_text_reply(self):
        text = "متن فارسی با نیم‌فاصله"
        reply = self.run_example(self.raw_response, message(text))["reply"]
        self.assertIsInstance(reply.content, list)
        invalid = [
            self.run_example(self.raw_response, data)["reply"]
            for data in [message("partial", status="incomplete"), message("refused", refused=True),
                         message(" "), ("completed", [weather_call()])]
        ]
        for code in (self.math_code, self.currency_code):
            ns = self.run_agent(code, reply)
            if code == self.math_code:
                self.assertIn(f"جواب نهایی: {text}", self.stdout.getvalue())
                turn = self.tool_turn(ns, multiply={"a": 15, "b": 7})
                output = self.display_agent(ns, [*turn, reply])
                self.assertIn(f"جواب نهایی: {text}", output)
                self.assertNotIn("{'type':", output)
                self.assertIn("multiply success 105", output)
            else:
                turn = self.tool_turn(ns, get_exchange_rate={"currency": "USD"})
                self.assertIn("جواب نهایی: 10,275,000 تومان", self.display_agent(ns, [*turn, reply]))
            failed = turn[-1].model_copy(update={"status": "error"})
            for history in [[turn[0], failed, reply], turn, *[[*turn, item] for item in invalid]]:
                with self.subTest(history=history):
                    output = self.display_agent(ns, history)
                    self.assertNotIn("جواب نهایی", output)
                    self.assertTrue(output.strip())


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
