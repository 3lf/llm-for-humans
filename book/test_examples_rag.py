"""Keyless regression tests of the README's RAG code, using real LCEL and SDK HTTP.

The lifecycle test uses in-memory Chroma with deterministic local embeddings.
Other tests use a fake store. A local HTTP transport supplies SDK responses.
"""

import ast
import json
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx2
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import APIConnectionError, AuthenticationError, InternalServerError, RateLimitError

from example_source import execute_definitions, find_python_block


CAPSTONE = find_python_block('collection_name=f"support-demo-')
FIRST_RAG = find_python_block('collection_name=f"rag-demo-')
CHECK_ANSWERS = find_python_block("قیمت پیتزا چنده؟")
HOURS = (
    "پشتیبانی شنبه تا چهارشنبه، ۹ صبح تا ۵ عصر بازه.",
    "پشتیبانی از شنبه تا چهارشنبه، از ساعت ۹ تا ۱۷ بازه.",
)
QUESTIONS = ["ساعت کاری پشتیبانی چیه؟", "چطور رمز عوض کنم؟", "قیمت پیتزا چنده؟"]


def no_network(*args, **kwargs):
    raise AssertionError("Network disabled: only local MockTransport is allowed")


def source_namespace(code, state, *, response_errors=(), retrieval_error=None, replies=()):
    """Run actual snippet setup, replacing storage and HTTP only."""
    class Store:
        @classmethod
        def from_documents(cls, docs, embeddings, **kwargs):
            state["embedding_retries"] = embeddings.max_retries
            state["store_options"] = kwargs
            state["documents"] = list(docs)
            return cls()

        def as_retriever(self, **kwargs):
            def retrieve(question):
                state["retrieval_attempts"] += 1
                if retrieval_error is not None:
                    raise retrieval_error
                return state["documents"][:2]
            return RunnableLambda(retrieve)

    pending_errors = iter(response_errors)
    pending_replies = iter(replies)

    def http_reply(request):
        state["response_attempts"] += 1
        state["requests"].append(json.loads(request.content))
        failure = next(pending_errors, None)
        if failure is not None:
            status, body = failure
            return httpx2.Response(status, json={"error": body})
        if request.url.path.endswith("/responses"):
            return httpx2.Response(200, json={
                "id": "resp_local", "object": "response", "created_at": 0,
                "status": "completed", "model": "gpt-6-luna",
                "output": [{"id": "msg_local", "type": "message", "role": "assistant",
                            "status": "completed", "content": [
                                {"type": "output_text", "text": "Local fake answer", "annotations": []}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            })
        message = {"role": "assistant", "content": "Local fake answer", **next(pending_replies, {})}
        finish_reason = message.pop("finish_reason", "stop")
        choices = [{"index": 0, "finish_reason": finish_reason, "message": message}]
        if message.pop("empty_choices", False):
            choices = []
        return httpx2.Response(200, json={
            "id": "chatcmpl_local", "object": "chat.completion", "created": 0,
            "model": "gpt-6-luna", "choices": choices,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    client = httpx2.Client(transport=httpx2.MockTransport(http_reply))
    state["http_client"] = client

    def chat_model(**kwargs):
        state["model_options"] = kwargs
        return ChatOpenAI(**kwargs, http_client=client)

    namespace = {
        "os": os, "uuid4": lambda: type("Id", (), {"hex": "local"})(),
        "APIConnectionError": APIConnectionError, "InternalServerError": InternalServerError,
        "RateLimitError": RateLimitError, "ChatOpenAI": chat_model,
        "OpenAIEmbeddings": OpenAIEmbeddings, "Chroma": Store,
        "RecursiveCharacterTextSplitter": RecursiveCharacterTextSplitter,
        "ChatPromptTemplate": ChatPromptTemplate,
        "RunnablePassthrough": RunnablePassthrough,
    }
    # Imports and top-level example prints are omitted; definitions,
    # constructors, predicate, prompts and chain composition come from README.
    selected = [node for node in ast.parse(code).body
                if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr))]
    exec(compile(ast.Module(body=selected, type_ignores=[]), "README RAG example", "exec"), namespace)
    return namespace


def state():
    return {"response_attempts": 0, "retrieval_attempts": 0, "requests": []}


class RAGExamplesTests(unittest.TestCase):
    def setUp(self):
        self.network_guard = patch("socket.create_connection", side_effect=no_network)
        self.network_guard.start()
        self.credentials = patch.dict(os.environ, {"OPENAI_API_KEY": "local-keyless-test", "LANGCHAIN_OPENAI_TCP_KEEPALIVE": "0"})
        self.credentials.start()
        # Keep the actual README retry predicate/cap; skip waiting in tests only.
        self.backoff = patch("tenacity.wait.wait_exponential_jitter.__call__", return_value=0)
        self.backoff.start()
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()
        self.backoff.stop()
        self.credentials.stop()
        self.network_guard.stop()

    def build(self, code=CAPSTONE, **kwargs):
        observed = state()
        namespace = source_namespace(code, observed, **kwargs)
        self.clients.append(observed["http_client"])
        return namespace, observed

    def test_quota_and_billing_are_not_retried_by_real_sdk_chain(self):
        fixtures = [
            {"type": "insufficient_quota", "code": None},
            {"type": None, "code": "insufficient_quota"},
            {"type": "rate_limit_error", "code": "billing_hard_limit_reached"},
            {"type": "billing_limit_reached", "code": "rate_limit_exceeded"},
            {"type": None, "code": "unknown_429"},
            {"type": "rate_limit_error", "code": "unknown_429"},
        ]
        for details in fixtures:
            with self.subTest(details=details):
                ns, observed = self.build(response_errors=[(429, {"message": "Synthetic", **details})] * 3)
                with self.assertRaises(RateLimitError):
                    ns["chain"].invoke("Hours?")
                self.assertEqual(observed["response_attempts"], 1)
                self.assertEqual(observed["retrieval_attempts"], 1)
                self.assertEqual(observed["model_options"]["max_retries"], 0)

    def test_known_rate_limit_gets_three_total_attempts_and_one_retrieval(self):
        error = (429, {"message": "Synthetic", "type": "requests", "code": "rate_limit_exceeded"})
        ns, observed = self.build(response_errors=[error] * 3)
        with self.assertRaises(RateLimitError):
            ns["chain"].invoke("Hours?")
        self.assertEqual(observed["response_attempts"], 3)
        self.assertEqual(observed["retrieval_attempts"], 1)

    def test_transient_server_error_recovers_without_retrieving_again(self):
        ns, observed = self.build(response_errors=[(503, {"message": "Synthetic", "code": "server_is_overloaded"})])
        self.assertEqual(ns["chain"].invoke("Hours?"), "Local fake answer")
        self.assertEqual(observed["response_attempts"], 2)
        self.assertEqual(observed["retrieval_attempts"], 1)

    def test_authentication_failure_is_not_retried(self):
        ns, observed = self.build(response_errors=[(401, {"message": "Synthetic", "code": "invalid_api_key"})])
        with self.assertRaises(AuthenticationError) as raised:
            ns["chain"].invoke("Hours?")
        self.assertEqual(raised.exception.status_code, 401)
        self.assertEqual(observed["response_attempts"], 1)

    def test_predicate_checks_flat_or_nested_body_and_denial_wins(self):
        namespace = execute_definitions(CAPSTONE, ["is_transient"], {
            "APIConnectionError": APIConnectionError, "InternalServerError": InternalServerError,
            "RateLimitError": RateLimitError,
        })
        predicate = namespace["is_transient"]
        request = httpx2.Request("POST", "https://example.invalid/local")
        response = httpx2.Response(429, request=request)
        for nested in (False, True):
            for code, expected in (("rate_limit_exceeded", True), ("slow_down", True),
                                   ("insufficient_quota", False), ("billing_hard_limit_reached", False),
                                   ("unknown_429", False)):
                with self.subTest(nested=nested, code=code):
                    body = {"type": None, "code": code}
                    if nested:
                        body = {"error": body}
                    error = RateLimitError("Synthetic", response=response, body=body)
                    self.assertEqual(predicate(error), expected)
        self.assertTrue(predicate(APIConnectionError(request=request)))
        self.assertFalse(predicate(ValueError("Not transient")))
        unknown = RateLimitError("Synthetic", response=response, body={"type": [], "code": {}})
        self.assertFalse(predicate(unknown))
        type_only = RateLimitError("Synthetic", response=response, body={"type": "rate_limit_error"})
        self.assertTrue(predicate(type_only))
        conflict = {"code": "rate_limit_exceeded", "error": {"code": "insufficient_quota"}}
        self.assertFalse(predicate(RateLimitError("Synthetic", response=response, body=conflict)))

    def test_retrieval_failure_stays_outside_model_retry(self):
        request = httpx2.Request("POST", "https://example.invalid/local")
        error = APIConnectionError(request=request)
        ns, observed = self.build(retrieval_error=error)
        with self.assertRaises(APIConnectionError):
            ns["chain"].invoke("Hours?")
        self.assertEqual(observed["retrieval_attempts"], 1)
        self.assertEqual(observed["response_attempts"], 0)
        self.assertEqual(observed["embedding_retries"], 2)

    def test_capstone_is_single_turn_with_static_few_shot(self):
        ns, observed = self.build()
        ns["chain"].invoke("First unique question")
        ns["chain"].invoke("Second unique question")
        self.assertNotIn("First unique question", json.dumps(observed["requests"][1]))
        self.assertIn("Second unique question", json.dumps(observed["requests"][1]))

    def test_both_chains_reject_incomplete_blank_refused_and_tool_answers(self):
        invalid = [{"finish_reason": "length"}, {"content": "  "},
                   {"content": None, "refusal": "Cannot answer"},
                   {"finish_reason": "content_filter"}]
        # A provider can return text and stop normally alongside a malformed call.
        for arguments in ("{}", "{"):
            invalid.append({"tool_calls": [{"type": "function", "id": "t1",
                                            "function": {"name": "noop", "arguments": arguments}}]})
        for code, name in [(CAPSTONE, "chain"), (FIRST_RAG, "rag_chain")]:
            for inputs in invalid:
                with self.subTest(chain=name, inputs=inputs), patch("builtins.print"):
                    ns, observed = self.build(code, replies=[inputs])
                    with self.assertRaises(ValueError):
                        ns[name].invoke("Hours?")
                    self.assertEqual(observed["response_attempts"], 1)
                    self.assertEqual(observed["retrieval_attempts"], 1)

    def test_standalone_hours_check_needs_only_python(self):
        code = find_python_block("print(answer.strip() in expected)")
        # Change only the reader's answer, leaving the reference sentences intact.
        answers = [
            (HOURS[0], True),
            ("  " + HOURS[1] + "\n", True),
            (HOURS[0].replace("۵ عصر", "۴ عصر"), False),
            (HOURS[0].replace("۵ عصر", "ساعت ۱۷"), False),
        ]
        for answer, matches in answers:
            with self.subTest(answer=answer):
                edited = code if answer == HOURS[0] else code.replace(
                    f'answer = "{HOURS[0]}"', f"answer = {answer!r}")
                output = Mock()
                ns = {"__builtins__": {"print": output}}
                exec(edited, ns)
                self.assertEqual(ns["answer"], answer)
                self.assertEqual(ns["expected"], HOURS)
                output.assert_called_once_with(matches)

    def test_capstone_checks_each_answer_including_negation_and_wrong_times(self):
        ns, _ = self.build()
        fallback = ns["fallback"]
        messages = ns["prompt"].invoke({"context": "", "question": "?"}).to_messages()
        self.assertIn(fallback, messages[0].content)
        hours = HOURS[0]
        password = "به «تنظیمات حساب» و بعد «تغییر رمز» برو."
        cases = [
            ([hours, password, fallback], [True, True, True]),
            ([HOURS[1],
              "از «تنظیمات حساب» گزینه «تغییر رمز» رو انتخاب کن.",
              fallback + " احتمالاً ۲۰۰ هزار تومنه."], [True, True, False]),
            (["پنجشنبه تعطیلیم.", "گزینه تغییر رمز تو تنظیمات وجود نداره.", fallback],
             [False, False, True]),
            ([hours.replace("۵ عصر", "۴ عصر"), password, "احتمالاً ۲۰۰ هزار تومنه."],
             [False, True, False]),
        ]
        for answers, expected in cases:
            with self.subTest(answers=answers), patch("builtins.print"):
                ns["chain"] = Mock()
                ns["chain"].invoke.side_effect = answers
                exec(CHECK_ANSWERS, ns)
                self.assertEqual(ns["test_cases"][QUESTIONS[0]], HOURS)
                self.assertEqual([call.args[0] for call in ns["chain"].invoke.call_args_list],
                                 QUESTIONS)
                self.assertEqual(ns["results"], dict(zip(QUESTIONS, expected, strict=True)))

    def test_incomplete_middle_answer_is_unscored_and_next_question_runs(self):
        for middle in ({"finish_reason": "length", "content": "Partial"}, {"content": "  "},
                       {"empty_choices": True}):
            with self.subTest(middle=middle), patch("builtins.print") as output:
                replies = [{"content": HOURS[0]}, middle, {"content": "توی راهنما چیزی درباره‌ش پیدا نکردم."}]
                ns, observed = self.build(replies=replies)
                exec(CHECK_ANSWERS, ns)
                self.assertEqual(observed["response_attempts"], 3)
                self.assertEqual(observed["retrieval_attempts"], 3)
                self.assertEqual(ns["results"], dict(zip(QUESTIONS, [True, None, True], strict=True)))
                self.assertIn(QUESTIONS[1], str(output.call_args_list))
                self.assertNotIn("Partial", str(output.call_args_list))

    def test_invalid_key_or_quota_stops_the_batch(self):
        for status, code, hint in ((401, "invalid_api_key", "کلید"),
                                   (429, "insufficient_quota", "اعتبار")):
            with self.subTest(code=code), patch("builtins.print") as output:
                error = (status, {"message": "Synthetic", "code": code})
                ns, observed = self.build(response_errors=[None, error], replies=[{"content": HOURS[0]}])
                exec(CHECK_ANSWERS, ns)
                self.assertEqual(observed["response_attempts"], 2)
                self.assertEqual(observed["retrieval_attempts"], 2)
                self.assertEqual(ns["results"], {QUESTIONS[0]: True})
                self.assertIn(hint, str(output.call_args))

    def test_unrelated_value_error_is_not_treated_as_an_incomplete_answer(self):
        ns, observed = self.build(retrieval_error=ValueError("broken index"))
        with self.assertRaisesRegex(ValueError, "broken index"):
            exec(CHECK_ANSWERS, ns)
        self.assertEqual(observed["retrieval_attempts"], 1)
        self.assertEqual(observed["response_attempts"], 0)

    def test_first_rag_metadata_ids_boundaries(self):
        ns, observed = self.build(FIRST_RAG)
        with patch("builtins.print") as debug:
            self.assertEqual(ns["rag_chain"].invoke("Hours?"), "Local fake answer")
        self.assertEqual(observed["retrieval_attempts"], 1)
        debug.assert_called_once_with("سندها:", [("hours", "v1"), ("returns", "v1")])
        self.assertEqual(ns["chunk_ids"], ["hours:v1:0", "returns:v1:0", "address:v1:0", "support:v1:0"])
        self.assertEqual(observed["store_options"]["ids"], ns["chunk_ids"])
        self.assertEqual([doc.metadata["source"] for doc in ns["chunks"]],
                         ["hours", "returns", "address", "support"])
        messages = ns["prompt"].invoke({"context": "UNTRUSTED DATA", "question": "Hours?"}).to_messages()
        self.assertEqual([m.type for m in messages], ["system", "human"])
        self.assertIn("داده", messages[0].content)
        self.assertIn("<context>\nUNTRUSTED DATA\n</context>", messages[1].content)
        # This tests data placement only; it proves no prompt-injection protection.

    def test_rag_duplicate_source_version_rejected(self):
        ns, _ = self.build(FIRST_RAG)
        with self.assertRaises(ValueError):
            ns["prepare_chunks"]([("hours", "v1", "اول"), ("hours", "v1", "دوم")])

    def test_invalid_source_or_version_stops_before_chroma_write(self):
        for source, version in [("returns:v1", "v3"), ("returns", "v1:archived"),
                                (" ", "v1"), ("returns", ""), (None, "v1"), ("hours", 1)]:
            with self.subTest(source=source, version=version):
                observed = state()
                edited = FIRST_RAG.replace('("returns", "v1",', f'({source!r}, {version!r},')
                try:
                    with self.assertRaises(ValueError):
                        source_namespace(edited, observed)
                    self.assertNotIn("documents", observed)
                finally:
                    observed["http_client"].close()

    @patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
    def test_chroma_keeps_new_version_after_reordered_input_and_deletion(self):
        from langchain_chroma import Chroma

        ns, _ = self.build(FIRST_RAG)
        new_text = "تا ۱۴ روز وقت داری."
        docs = [("returns", "v2", new_text), *reversed(ns["docs"])]
        docs = [(source, version, text * 8 if (source, version) == ("returns", "v1") else text)
                for source, version, text in docs]
        chunks, ids = ns["prepare_chunks"](docs)
        store = Chroma.from_documents(chunks, DeterministicFakeEmbedding(size=8),
                                      ids=ids, collection_name=f"rag-test-{uuid4().hex}")
        self.addCleanup(store.delete_collection)
        expected = {f"{source}:{version}:0": text for source, version, text in docs
                    if (source, version) != ("returns", "v1")}
        old = {key: doc.page_content for key, doc in zip(ids, chunks, strict=True)
               if key.startswith("returns:v1:")}
        self.assertGreater(len(old), 1)
        # Older data can predate the new ID validation rule.
        legacy = {"returns:v1:archived:0": "archived", "returns:v1:v3:0": "other source"}
        store.add_texts(list(legacy.values()), ids=list(legacy), metadatas=[
            {"source": "returns", "version": "v1:archived"},
            {"source": "returns:v1", "version": "v3"},
        ])
        expected.update(legacy)

        def contents():
            saved = store.get()
            return dict(zip(saved["ids"], saved["documents"], strict=True))

        self.assertEqual(contents(), expected | old)
        ns.update(vectorstore=store, chunk_ids=ids + list(legacy))
        preview = find_python_block("hours_retriever =")
        deletion = find_python_block("vectorstore.delete(ids=old_ids)")
        with patch("builtins.print") as output, patch.object(store, "delete", wraps=store.delete) as delete:
            exec(preview, ns)
            self.assertCountEqual(ns["old_ids"], old)
            output.assert_any_call(ns["old_ids"])
            delete.assert_not_called()
            exec(deletion, ns)
            delete.assert_called_once_with(ids=ns["old_ids"])
            delete.reset_mock()
            exec(preview, ns)
            self.assertEqual(ns["old_ids"], [])
            exec(deletion, ns)
            delete.assert_not_called()
        self.assertEqual(contents(), expected)
        filtered = ns["hours_retriever"].invoke("Hours?")
        self.assertEqual([doc.page_content for doc in filtered], [expected["hours:v1:0"]])


if __name__ == "__main__":
    unittest.main()
