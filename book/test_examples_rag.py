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


def no_network(*args, **kwargs):
    raise AssertionError("Network disabled: only local MockTransport is allowed")


def source_namespace(code, state, *, response_errors=(), retrieval_error=None,
                     answer="Local fake answer", finish_reason="stop", refusal=None):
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
        return httpx2.Response(200, json={
            "id": "chatcmpl_local", "object": "chat.completion", "created": 0,
            "model": "gpt-6-luna", "choices": [{"index": 0, "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": answer, "refusal": refusal}}],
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
    # Imports and top-level example invoke/print are omitted; definitions,
    # constructors, predicate, prompts and chain composition come from README.
    selected = [node for node in ast.parse(code).body
                if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr))
                and not (isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "answer"
                                 for target in node.targets))]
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

    def test_both_chains_reject_incomplete_blank_and_refused_answers(self):
        for code, name in [(CAPSTONE, "chain"), (FIRST_RAG, "rag_chain")]:
            for inputs in [{"finish_reason": "length"}, {"answer": "  "},
                           {"answer": None, "refusal": "Cannot answer"},
                           {"finish_reason": "content_filter"}]:
                with self.subTest(chain=name, inputs=inputs), patch("builtins.print"):
                    ns, observed = self.build(code, **inputs)
                    with self.assertRaises(ValueError):
                        ns[name].invoke("Hours?")
                    self.assertEqual(observed["response_attempts"], 1)
                    self.assertEqual(observed["retrieval_attempts"], 1)

    def test_capstone_checks_each_answer_including_negation_and_wrong_times(self):
        ns, _ = self.build()
        fallback = ns["fallback"]
        messages = ns["prompt"].invoke({"context": "", "question": "?"}).to_messages()
        self.assertIn(fallback, messages[0].content)
        code = find_python_block("قیمت پیتزا چنده؟")
        hours = "پشتیبانی شنبه تا چهارشنبه، ۹ صبح تا ۵ عصر بازه."
        password = "به «تنظیمات حساب» و بعد «تغییر رمز» برو."
        questions = ["ساعت کاری پشتیبانی چیه؟", "چطور رمز عوض کنم؟", "قیمت پیتزا چنده؟"]
        cases = [
            ([hours, password, fallback], [True, True, True]),
            (["پشتیبانی از شنبه تا چهارشنبه، از ساعت ۹ تا ۱۷ بازه.",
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
                exec(code, ns)
                self.assertEqual([call.args[0] for call in ns["chain"].invoke.call_args_list],
                                 questions)
                self.assertEqual(ns["results"], dict(zip(questions, expected, strict=True)))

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

    @patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
    def test_chroma_keeps_new_version_after_reordered_input_and_deletion(self):
        from langchain_chroma import Chroma

        ns, _ = self.build(FIRST_RAG)
        new_text = "تا ۱۴ روز وقت داری."
        docs = [("returns", "v2", new_text), *reversed(ns["docs"])]
        chunks, ids = ns["prepare_chunks"](docs)
        store = Chroma.from_documents(chunks, DeterministicFakeEmbedding(size=8),
                                      ids=ids, collection_name=f"rag-test-{uuid4().hex}")
        self.addCleanup(store.delete_collection)
        expected = {f"{source}:{version}:0": text for source, version, text in docs}

        def contents():
            saved = store.get()
            return dict(zip(saved["ids"], saved["documents"], strict=True))

        self.assertEqual(contents(), expected)
        ns.update(vectorstore=store, chunk_ids=ids)
        with patch("builtins.print"):
            exec(find_python_block('old_ids = [chunk_id'), ns)
        del expected["returns:v1:0"]
        self.assertEqual(contents(), expected)
        filtered = ns["hours_retriever"].invoke("Hours?")
        self.assertEqual([doc.page_content for doc in filtered], [expected["hours:v1:0"]])


class ReadmeImports(unittest.TestCase):
    """The other tests replace the imports, so check here that the real import lines work."""

    def test_both_rag_programs_import_every_name_they_use(self):
        for example, code in (("capstone", CAPSTONE), ("first RAG", FIRST_RAG)):
            with self.subTest(example=example):
                tree, ns = ast.parse(code), {}
                imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
                exec(compile(ast.Module(body=imports, type_ignores=[]), "README imports", "exec"), ns)
                nodes = list(ast.walk(tree))
                names = [node for node in nodes if isinstance(node, ast.Name)]
                used = {node.id for node in names if isinstance(node.ctx, ast.Load)}
                known = {node.id for node in names if isinstance(node.ctx, ast.Store)}
                known |= {node.arg for node in nodes if isinstance(node, ast.arg)}
                known |= {node.name for node in nodes
                          if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler))}
                self.assertEqual(used - known - set(ns) - set(ns["__builtins__"]), set())


if __name__ == "__main__":
    unittest.main()
