"""Run both local chat examples offline, with the response shape of each API."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from example_source import find_python_block


class LocalChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compatible = find_python_block('base_url="http://localhost:11434/v1"')
        cls.native = find_python_block("def chat_with_ollama(")

    def setUp(self):
        self.output = StringIO()
        self.client = Mock()
        self.openai = SimpleNamespace(OpenAI=Mock(return_value=self.client))
        self.requests = SimpleNamespace(post=Mock())
        self.http = self.requests.post.return_value

    def execute(self, block):
        with patch.dict("sys.modules", openai=self.openai, requests=self.requests):
            with redirect_stdout(self.output):
                exec(block, {})

    def compatible_response(self, reason="stop", text="جواب", role="assistant"):
        message = SimpleNamespace(content=text, role=role)
        choice = SimpleNamespace(message=message, finish_reason=reason)
        self.client.chat.completions.create.return_value.choices = [choice]

    def native_response(self, **overrides):
        self.http.json.return_value = {
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": "جواب"},
            **overrides,
        }

    def test_same_question_sent_locally_and_answer_printed_with_its_end_reason(self):
        self.compatible_response()
        self.native_response()
        self.execute(self.compatible)
        self.execute(self.native)
        self.assertEqual(self.output.getvalue(), "جواب\nدلیل پایان: stop\n" * 2)
        self.openai.OpenAI.assert_called_once()
        self.assertEqual(self.openai.OpenAI.call_args.kwargs["base_url"], "http://localhost:11434/v1")
        create = self.client.chat.completions.create
        create.assert_called_once()
        self.requests.post.assert_called_once()
        call = self.requests.post.call_args
        self.assertEqual(call.args[0], "http://localhost:11434/api/chat")
        self.assertIs(call.kwargs["json"]["stream"], False)
        self.assertGreater(call.kwargs["timeout"], 0)
        for key in ["messages", "model"]:
            self.assertEqual(call.kwargs["json"][key], create.call_args.kwargs[key])

    def test_cut_answer_is_printed_with_its_end_reason(self):
        self.compatible_response(reason="length", text="نصفه")
        self.native_response(done_reason="length", message={"role": "assistant", "content": "نصفه"})
        self.execute(self.compatible)
        self.execute(self.native)
        self.assertEqual(self.output.getvalue(), "نصفه\nدلیل پایان: length\n" * 2)

    def test_native_checks_http_status_before_reading_message(self):
        self.http.raise_for_status.side_effect = RuntimeError("model not found")
        with self.assertRaisesRegex(RuntimeError, "model not found"):
            self.execute(self.native)
        self.http.json.assert_not_called()
        self.assertEqual(self.output.getvalue(), "")
