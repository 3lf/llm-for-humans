"""Run the two RAG examples with LCEL and a local HTTP transport.

The lifecycle test uses in-memory Chroma with deterministic local embeddings.
Other tests use a fake store. A local HTTP transport supplies SDK responses.
"""

import json
import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx2
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, AuthenticationError, RateLimitError

import example_source
from example_source import find_python_block

CAPSTONE = (example_source.EXAMPLES / "recipes.py").read_text(encoding="utf-8")
FIRST_RAG = (example_source.EXAMPLES / "returns.py").read_text(encoding="utf-8")
SECRET = "یه مشت اسفناج! صفحه ۳. فقط به کسی نگو."
SUGAR = "برای یه لیوان برنج، یه لیوان و نیم شکر بریز. صفحه ۷."
QUESTIONS = [
    "راز قورمه‌سبزی مامان‌بزرگ چی بود؟",
    "برای یه لیوان برنج شله‌زرد، چقدر شکر بریزم؟",
    "فسنجون مامان‌بزرگ ترش بود یا شیرین؟",
]


def no_network(*args, **kwargs):
    raise AssertionError("Network disabled: only local MockTransport is allowed")


def source_namespace(code, state, *, response_errors=(), retrieval_error=None, replies=()):
    """Use the real imports with local storage and HTTP."""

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
            status, body, *headers = failure
            return httpx2.Response(status, json={"error": body}, headers=headers[0] if headers else {})
        if request.url.path.endswith("/responses"):
            return httpx2.Response(
                200,
                json={
                    "id": "resp_local",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": "gpt-6-luna",
                    "output": [
                        {
                            "id": "msg_local",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "Local fake answer", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                },
            )
        message = {"role": "assistant", "content": "Local fake answer", **next(pending_replies, {})}
        finish_reason = message.pop("finish_reason", "stop")
        choices = [{"index": 0, "finish_reason": finish_reason, "message": message}]
        if message.pop("empty_choices", False):
            choices = []
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl_local",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6-luna",
                "choices": choices,
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    client = httpx2.Client(transport=httpx2.MockTransport(http_reply))
    state["http_client"] = client

    def chat_model(**kwargs):
        state["model_options"] = kwargs
        return ChatOpenAI(**kwargs, http_client=client)

    namespace = {"__name__": "rag_example"}
    with patch("langchain_chroma.Chroma", Store), patch("langchain_openai.ChatOpenAI", chat_model):
        exec(code, namespace)
    return namespace


def state():
    return {"response_attempts": 0, "retrieval_attempts": 0, "requests": []}


class RAGExamplesTests(unittest.TestCase):
    def setUp(self):
        self.network_guard = patch("socket.create_connection", side_effect=no_network)
        self.network_guard.start()
        self.credentials = patch.dict(
            os.environ, {"OPENAI_API_KEY": "local-keyless-test", "LANGCHAIN_OPENAI_TCP_KEEPALIVE": "0"}
        )
        self.credentials.start()
        # The SDK keeps its real retry rules; only the waiting itself is skipped and recorded.
        self.backoff = patch("openai._base_client.time.sleep")
        self.sleep = self.backoff.start()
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
        if code == CAPSTONE:
            namespace["chain"] = namespace["make_chain"]()
        return namespace, observed

    def test_empty_account_stops_after_the_sdk_limit(self):
        error = (429, {"message": "Synthetic", "type": "insufficient_quota", "code": "insufficient_quota"})
        ns, observed = self.build(response_errors=[error] * 5)
        with self.assertRaises(RateLimitError):
            ns["chain"].invoke("Hours?")
        self.assertEqual(observed["response_attempts"], 3)
        self.assertEqual(observed["retrieval_attempts"], 1)
        self.assertEqual(observed["model_options"]["max_retries"], 2)

    def test_retry_after_header_is_obeyed(self):
        error = (429, {"message": "Synthetic", "code": "rate_limit_exceeded"}, {"Retry-After": "6"})
        ns, observed = self.build(response_errors=[error])
        self.assertEqual(ns["chain"].invoke("Hours?"), "Local fake answer")
        self.assertEqual(observed["response_attempts"], 2)
        self.sleep.assert_called_once_with(6)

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
        with patch("builtins.print") as output:
            ns["chain"].invoke("First unique question")
            ns["chain"].invoke("Second unique question")
        self.assertEqual(output.call_count, 2)
        self.assertEqual(output.call_args.args[1], "صفحه ۳، قورمه‌سبزی | صفحه ۷، شله‌زرد")
        self.assertNotIn("First unique question", json.dumps(observed["requests"][1]))
        self.assertIn("Second unique question", json.dumps(observed["requests"][1]))
        sent = "".join(message["content"] for message in observed["requests"][1]["messages"])
        self.assertNotIn(observed["documents"][2].page_content, sent)
        for page in observed["documents"][:2]:  # the pages that were found reach the model
            self.assertIn(page.page_content, sent)

    def test_both_chains_reject_incomplete_blank_and_refused_answers(self):
        invalid = [
            {"finish_reason": "length"},
            {"content": "  "},
            {"content": None, "refusal": "Cannot answer"},
            {"content": "Partial text", "refusal": "Cannot answer"},
            {"finish_reason": "content_filter"},
        ]
        for code in [CAPSTONE, FIRST_RAG]:
            for inputs in invalid:
                with self.subTest(sale=code == FIRST_RAG, inputs=inputs), patch("builtins.print"):
                    ns, observed = self.build(code, replies=[inputs])
                    with self.assertRaises(ValueError):
                        if code == FIRST_RAG:
                            ns["answer_sale"](ns["make_store"]())
                        else:
                            ns["chain"].invoke("Hours?")
                    self.assertEqual(observed["response_attempts"], 1)
                    self.assertEqual(observed["retrieval_attempts"], 1)

    def test_standalone_check_needs_only_python(self):
        code = find_python_block('required = ["لیوان و نیم"')
        self.assertIn(f'answer = "{SUGAR}"', code)
        old_rule = SUGAR.replace("یه لیوان و نیم", "دو لیوان")
        in_digits = SUGAR.replace("یه لیوان و نیم", "۱٫۵ لیوان")
        for answer, matches in [(SUGAR, True), (old_rule, False), (in_digits, False)]:
            with self.subTest(answer=answer):
                output = Mock()
                exec(
                    code.replace(f'answer = "{SUGAR}"', f"answer = {answer!r}"),
                    {"__builtins__": {"print": output, "all": all}},
                )
                output.assert_called_once_with(matches)

    def test_notebook_pages_are_the_same_in_the_manual_prompt_and_in_the_code(self):
        source = example_source.book_text()
        ns, observed = self.build()
        self.assertEqual(len(observed["documents"]), len(ns["documents"]))  # one page, one chunk
        notebook = find_python_block("def find_pages(")
        self.assertIn("\n".join(ns["documents"]), notebook)
        for page in ns["documents"]:
            self.assertIn(f"\n{page}\n", source)
        self.assertIn(ns["fallback"], ns["prompt"].invoke({"context": "", "question": "?"}).to_messages()[0].content)

    def test_project_check_needs_all_parts_and_the_exact_fallback(self):
        ns, _ = self.build()
        fallback = ns["fallback"]
        cases = [
            ([SECRET, SUGAR, fallback], ["قبول"] * 3),
            (["یک مشت اسفناج (صفحه ۳)", "قبلاً دو لیوان بود، الان یه لیوان و نیم. صفحه ۷", fallback], ["قبول"] * 3),
            (["شنبلیله. صفحه ۳", "دو لیوان. صفحه ۷", fallback + " ولی احتمالاً ملس بوده"], ["بررسی کن"] * 3),
            # Limits that the book itself names after the code.
            (["توی صفحه ۳ نوشته اسفناج نریز", "۱٫۵ لیوان. صفحه ۷.", fallback], ["قبول", "بررسی کن", "قبول"]),
        ]
        for answers, labels in cases:
            with self.subTest(answers=answers), patch("builtins.print") as output:
                ns["chain"] = Mock()
                ns["chain"].invoke.side_effect = answers
                ns["check_answers"](ns["chain"])
                self.assertEqual([call.args[0] for call in ns["chain"].invoke.call_args_list], QUESTIONS)
                self.assertEqual([call.args[0] for call in output.call_args_list], labels)

    def test_retrieval_error_reaches_the_reader(self):
        ns, observed = self.build(retrieval_error=ValueError("broken index"))
        with self.assertRaisesRegex(ValueError, "broken index"):
            ns["check_answers"](ns["chain"])
        self.assertEqual(observed["retrieval_attempts"], 1)
        self.assertEqual(observed["response_attempts"], 0)

    def test_first_rag_metadata_ids_boundaries(self):
        ns, observed = self.build(FIRST_RAG)
        with patch("builtins.print") as debug:
            self.assertEqual(ns["answer_sale"](ns["make_store"]()), "Local fake answer")
        self.assertEqual(observed["retrieval_attempts"], 1)
        debug.assert_called_once_with("سندها:", [("returns", "v1"), ("sale", "v1")])
        self.assertEqual(observed["store_options"]["ids"], ["returns:v1:0", "sale:v1:0", "shipping:v1:0"])
        first, second, third = observed["documents"]
        messages = observed["requests"][0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("داده", messages[0]["content"])
        self.assertIn(f"<context>\n{first.page_content}\n{second.page_content}\n</context>", messages[1]["content"])
        customer = f"مشخصات سفارش به گفته مشتری\n{ns['details']}\nسوال مشتری\n{ns['question']}"
        self.assertIn(customer, messages[1]["content"])
        self.assertNotIn(third.page_content, messages[1]["content"])

    @patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
    def test_chroma_keeps_new_version_after_reordered_input_and_deletion(self):
        from langchain_chroma import Chroma

        ns, _ = self.build(FIRST_RAG)
        docs = [("sale", "v2", "تا ۵ روز وقت داری."), *reversed(ns["docs"])]
        docs = [
            (source, version, text * 8 if (source, version) == ("sale", "v1") else text)
            for source, version, text in docs
        ]
        chunks, ids = ns["prepare_chunks"](docs)
        store = Chroma.from_documents(
            chunks, DeterministicFakeEmbedding(size=8), ids=ids, collection_name=f"rag-test-{uuid4().hex}"
        )
        self.addCleanup(store.delete_collection)
        expected = {
            f"{source}:{version}:0": text for source, version, text in docs if (source, version) != ("sale", "v1")
        }
        old = {key: doc.page_content for key, doc in zip(ids, chunks, strict=True) if key.startswith("sale:v1:")}
        self.assertGreater(len(old), 1)
        # Other sources can have similar ids.
        legacy = {"sale:v1:archived:0": "archived", "sale:v1:v3:0": "other source"}
        store.add_texts(
            list(legacy.values()),
            ids=list(legacy),
            metadatas=[
                {"source": "sale", "version": "v1:archived"},
                {"source": "sale:v1", "version": "v3"},
            ],
        )
        expected.update(legacy)

        def contents():
            saved = store.get()
            return dict(zip(saved["ids"], saved["documents"], strict=True))

        self.assertEqual(contents(), expected | old)
        with patch.object(store, "delete", wraps=store.delete) as delete:
            ns["remove_old"](store)
            delete.assert_called_once()
            self.assertCountEqual(delete.call_args.kwargs["ids"], old)
            ns["remove_old"](store)
            delete.assert_called_once()
        self.assertEqual(contents(), expected)
        filtered = store.as_retriever(search_kwargs={"k": 2, "filter": {"source": "returns"}})
        self.assertEqual([doc.page_content for doc in filtered.invoke(ns["question"])], [expected["returns:v1:0"]])

    @patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
    def test_new_return_rule_replaces_the_deleted_one(self):
        from langchain_chroma import Chroma

        ns, observed = self.build(FIRST_RAG)
        chunks, ids = ns["prepare_chunks"](ns["docs"])
        store = Chroma.from_documents(
            chunks, DeterministicFakeEmbedding(size=8), ids=ids, collection_name=f"rag-test-{uuid4().hex}"
        )
        self.addCleanup(store.delete_collection)
        ns["remove_old"](store)
        with patch("builtins.print"):
            self.assertEqual(ns["answer_sale"](store), "هر دو بند راهنما رو پیدا نکردم.")
        self.assertEqual(observed["response_attempts"], 0)
        ns["add_new"](store)
        saved = store.get(where={"source": "sale"})
        self.assertEqual(saved["ids"], ["sale:v2:0"])
        self.assertIn("۵ روز", saved["documents"][0])
        self.assertNotIn("۲ روز", saved["documents"][0])


if __name__ == "__main__":
    unittest.main()
