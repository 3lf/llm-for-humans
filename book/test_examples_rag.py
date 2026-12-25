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

import example_source
from example_source import find_python_block


CAPSTONE = find_python_block('collection_name=f"recipes-demo-')
FIRST_RAG = find_python_block('collection_name=f"rag-demo-')
CHECK_ANSWERS = find_python_block("for question, required in test_cases.items()")
SECRET = "یه مشت اسفناج! صفحه ۳. فقط به کسی نگو."
SUGAR = "برای یه لیوان برنج، یه لیوان و نیم شکر بریز. صفحه ۷."
QUESTIONS = ["راز قورمه‌سبزی مامان‌بزرگ چی بود؟", "برای یه لیوان برنج شله‌زرد، چقدر شکر بریزم؟",
             "فسنجون مامان‌بزرگ ترش بود یا شیرین؟"]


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
            status, body, *headers = failure
            return httpx2.Response(status, json={"error": body}, headers=headers[0] if headers else {})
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
        ns["chain"].invoke("First unique question")
        ns["chain"].invoke("Second unique question")
        self.assertNotIn("First unique question", json.dumps(observed["requests"][1]))
        self.assertIn("Second unique question", json.dumps(observed["requests"][1]))
        sent = "".join(message["content"] for message in observed["requests"][1]["messages"])
        for page in observed["documents"][:2]:  # the pages that were found reach the model
            self.assertIn(page.page_content, sent)

    def test_both_chains_reject_incomplete_blank_and_refused_answers(self):
        invalid = [{"finish_reason": "length"}, {"content": "  "},
                   {"content": None, "refusal": "Cannot answer"},
                   {"finish_reason": "content_filter"}]
        for code, name in [(CAPSTONE, "chain"), (FIRST_RAG, "rag_chain")]:
            for inputs in invalid:
                with self.subTest(chain=name, inputs=inputs), patch("builtins.print"):
                    ns, observed = self.build(code, replies=[inputs])
                    with self.assertRaises(ValueError):
                        ns[name].invoke("Hours?")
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
                exec(code.replace(f'answer = "{SUGAR}"', f"answer = {answer!r}"),
                     {"__builtins__": {"print": output, "all": all}})
                output.assert_called_once_with(matches)

    def test_notebook_pages_are_the_same_in_the_manual_prompt_and_in_the_code(self):
        source = example_source.README.read_text(encoding="utf-8")
        ns, observed = self.build()
        self.assertEqual(len(observed["documents"]), len(ns["documents"]))  # one page, one chunk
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
                exec(CHECK_ANSWERS, ns)
                self.assertEqual([call.args[0] for call in ns["chain"].invoke.call_args_list], QUESTIONS)
                self.assertEqual([call.args[0] for call in output.call_args_list], labels)

    def test_retrieval_error_reaches_the_reader(self):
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
        self.assertIn(ns["chunks"][0].page_content, observed["requests"][0]["messages"][-1]["content"])
        self.assertEqual([doc.metadata["source"] for doc in ns["chunks"]],
                         ["hours", "returns", "address", "support"])
        messages = ns["prompt"].invoke({"context": "UNTRUSTED DATA", "question": "Hours?"}).to_messages()
        self.assertEqual([m.type for m in messages], ["system", "human"])
        self.assertIn("داده", messages[0].content)
        self.assertIn("<context>\nUNTRUSTED DATA\n</context>", messages[1].content)
        # This tests data placement only; it proves no prompt-injection protection.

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
        # Other sources can have similar ids.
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

    @patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
    def test_new_return_rule_replaces_the_deleted_one(self):
        from langchain_chroma import Chroma

        ns, _ = self.build(FIRST_RAG)
        store = Chroma.from_documents(ns["chunks"], DeterministicFakeEmbedding(size=8),
                                      ids=ns["chunk_ids"], collection_name=f"rag-test-{uuid4().hex}")
        self.addCleanup(store.delete_collection)
        ns.update(vectorstore=store, rag_chain=Mock())
        with patch("builtins.print"):
            for marker in ("hours_retriever =", "vectorstore.delete(ids=old_ids)",
                           "new_chunks, new_ids = prepare_chunks"):
                exec(find_python_block(marker), ns)
        saved = store.get(where={"source": "returns"})
        self.assertEqual(saved["ids"], ["returns:v2:0"])
        self.assertIn("۱۴ روز", saved["documents"][0])
        ns["rag_chain"].invoke.assert_called_once()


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
