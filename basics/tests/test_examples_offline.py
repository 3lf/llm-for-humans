"""Check the book examples without an API key, a model or network access."""

import re
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tiktoken_ext import openai_public

from example_source import book_text, find_python_block, find_python_with_output

SOURCE = book_text()


def run(code, namespace=None):
    """Run one block. Return its namespace and the printed lines."""
    namespace = {} if namespace is None else namespace
    with redirect_stdout(StringIO()) as output:
        exec(compile(code, "<example>", "exec"), namespace)
    return namespace, output.getvalue().splitlines()


def example_encoding():
    """Use the o200k_base pattern and only the ranks for the five example texts."""
    # Source: https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
    # To rebuild, use openai_public.o200k_base()["mergeable_ranks"] from the locked version.
    # Keep each single byte and every entry that occurs in any UTF-8 input of these two examples.
    # Write the original Base64 token and rank on each line in rank order.
    path = Path(__file__).with_name("o200k_examples.tiktoken")
    with patch.dict("os.environ", TIKTOKEN_CACHE_DIR=""):
        ranks = load_tiktoken_bpe(str(path))
    with patch.object(openai_public, "load_tiktoken_bpe", return_value=ranks):
        return tiktoken.Encoding(**openai_public.o200k_base())


class OfflineExamples(unittest.TestCase):
    def run_token_example(self, code):
        with patch("tiktoken.get_encoding", return_value=example_encoding()) as get_encoding:
            namespace, lines = run(code)
        get_encoding.assert_called_once_with("o200k_base")
        return namespace, lines

    def test_token_pieces_match_the_printed_output(self):
        code, printed = find_python_with_output('["ماهی‌تابه", "ماهی تابه", "ماهیتابه"]')
        self.assertEqual(self.run_token_example(code)[1], printed)

    def test_hand_made_vectors_match_the_printed_output(self):
        code, printed = find_python_with_output("hat = [5, 5, 0]")
        self.assertEqual(run(code)[1], printed)

    def test_persian_token_counts_match_the_comments(self):
        code = find_python_block("tokens_fa = enc.encode(text_fa)")
        ns, lines = self.run_token_example(code)
        self.assertEqual(ns["tokens_en"], [186671, 22990, 382, 64779, 290, 2375, 13])
        self.assertEqual(
            ns["tokens_fa"], [14271, 1030, 120330, 541, 1342, 16346, 63441, 15281, 10476, 111879, 3622, 77076, 539, 13]
        )
        self.assertEqual([re.search(r"\d+(\.\d)?", line)[0] for line in lines], ["7", "14", "2.0"])
        for line in lines[:2]:
            self.assertIn(f"# خروجی: {line}", code)

    def test_temperature_table_matches_the_code(self):
        code, printed = find_python_with_output("probs = {")
        lines = run(code)[1]
        self.assertEqual(lines, printed)
        self.assertEqual(lines[0], "0.5 {'آدم': 99.0, 'خونه': 1.0, 'اتوبوس': 0.0}")
        self.assertEqual(lines[2], "1 {'آدم': 90.0, 'خونه': 9.0, 'اتوبوس': 1.0}")
        self.assertEqual(lines[4], "2 {'آدم': 70.3, 'خونه': 22.2, 'اتوبوس': 7.4}")
        for number in ("۷۰٫۳ درصد", "۲۲٫۲ درصد", "۷٫۴ درصد"):
            self.assertIn(number, SOURCE)

    def test_chunks_match_the_output_and_the_exercise(self):
        code, shown = find_python_with_output("cut, overlap = 6, 2")
        self.assertEqual(run(code)[1], shown)
        without = code.replace("cut, overlap = 6, 2", "cut, overlap = 6, 0")
        self.assertEqual(run(without)[1], [shown[0], "دو روزه."])

    def test_sale_prompt_requires_the_exception_and_keeps_the_current_version(self):
        code, shown = find_python_with_output("def make_prompt(question, details, guide):")
        ns, lines = run(code)
        self.assertEqual(lines, shown)
        self.assertNotIn(ns["guide"]["ارسال"], lines)
        self.assertEqual(lines[1:4], ["راهنمای فروشگاه", ns["guide"]["کفش"], ns["guide"]["حراج"]])
        self.assertIn("۲ روز", lines[3])
        self.assertEqual(lines[4:], ["مشخصات سفارش به گفته مشتری", ns["details"], "سوال مشتری", ns["question"]])
        self.assertIn("سه روز", ns["details"])
        self.assertEqual(run(find_python_block('del guide["حراج"]'), ns)[1], ["None"])
        _, updated = run(find_python_block('guide["حراج"] = "نسخه ۲'), ns)
        self.assertIn("۵ روز", updated[3])
        self.assertNotIn("۲ روز", updated[3])
        self.assertEqual(updated[4:], lines[4:])
        ns["tags"].reverse()
        prompt = ns["make_prompt"](ns["question"], ns["details"], ns["guide"])
        self.assertEqual(prompt.splitlines(), [*shown[:2], updated[3], shown[2], *shown[4:]])

    def test_sale_exercise_restores_the_original_question_before_the_swap(self):
        code = find_python_block("def make_prompt(question, details, guide):")
        delete = find_python_block('del guide["حراج"]')
        update = find_python_block('guide["حراج"] = "نسخه ۲')
        synonym = "کفش تخفیف‌خورده رو می‌تونم پس بدم؟"
        self.assertIn(synonym, SOURCE)
        ns, _ = run(code)
        original = ns["question"]
        for swapped in (False, True):
            for question in (synonym, original):
                with self.subTest(swapped=swapped, question=question):
                    ns, _ = run(code.replace(original, question))
                    if swapped:
                        ns["tags"][:2] = ["حراج", "کفش"]
                    run(delete, ns)
                    _, prompt = run(update, ns)
                    self.assertEqual(prompt[-1], question)
                    days = re.findall(r"(\d+) روز", "\n".join(prompt))
                    expected = ["۵", "۷"] if swapped else ["۷", "۵"]
                    self.assertEqual(days, ["۷"] if question == synonym else expected)

    def test_weekday_accepts_and_then_refuses_a_persian_year(self):
        first = find_python_block('print(get_weekday("1406-01-01"))')
        fixed = find_python_block("if parsed.year < 1900:")
        namespace, lines = run(first)
        self.assertEqual(lines, ["چهارشنبه", "یکشنبه"])
        run(fixed, namespace)
        self.assertTrue(namespace["get_weekday"]("1406-01-01").startswith("خطا"))
        self.assertEqual(namespace["get_weekday"]("2027-03-21"), "یکشنبه")

    def test_examples_keep_the_faults_that_the_reader_must_find(self):
        code = find_python_block("def total(prices):")
        with self.assertRaises(TypeError) as caught:
            run(code)
        self.assertIn(f"# TypeError: {caught.exception}", code)
        last_orders = run(find_python_block("def last_orders("))[0]["last_orders"]
        orders = [{"date": 2}, {"date": 1}]
        self.assertEqual(len(last_orders(orders, count=0)), 2)
        self.assertEqual(orders, [{"date": 1}, {"date": 2}])

    def test_order_checks_reject_partial_fixes(self):
        original = run(find_python_block("def last_orders("))[0]["last_orders"]
        checks = find_python_block("assert last_orders(")

        def zero_only(orders, count):
            return [] if count == 0 else original(orders, count)

        def oldest(orders, count):
            return sorted(orders, key=lambda order: order["date"])[:count]

        def first(orders, count):
            return orders[:count]

        def last(orders, count):
            return orders[-count:] if count else []

        def fixed(orders, count):
            return sorted(orders, key=lambda order: order["date"])[-count:] if count else []

        def sort_on_zero(orders, count):
            if not count:
                orders.sort(key=lambda order: order["date"])
            return fixed(orders, count)

        for candidate in (original, zero_only, oldest, first, last, sort_on_zero):
            with self.subTest(candidate=candidate), self.assertRaises(AssertionError):
                run(checks, {"last_orders": candidate})
        run(checks, {"last_orders": fixed})

    def test_isolates_surround_only_the_latin_part(self):
        self.assertEqual(
            run(find_python_block('latin = "C++"'))[1], ["زبان برنامه: C++", "زبان برنامه: \u2068C++\u2069"]
        )


class ExamplesWithAFakeModel(unittest.TestCase):
    def test_embedding_example_sends_three_texts_and_prints_two_scores(self):
        vectors = {
            "دلم برات تنگ شده": [2.0, 0.0],
            "جات خیلی خالیه": [3.0, 4.0],
            "شلوارم برام تنگ شده": [0.0, 1.0],
        }
        rows = [NS(index=i, embedding=vector) for i, vector in enumerate(vectors.values())]
        create = Mock(return_value=NS(data=rows[::-1]))
        with patch("openai.OpenAI", return_value=NS(embeddings=NS(create=create))):
            lines = run(find_python_block("def cosine_similarity("))[1]
        create.assert_called_once_with(input=list(vectors), model="text-embedding-3-small")
        self.assertEqual(lines, ["شباهت متن ۱ و ۲: 0.600", "شباهت متن ۱ و ۳: 0.000"])

    def test_weather_distinguishes_missing_data_from_a_report(self):
        code = find_python_block("def get_weather(city)")
        ns, lines = run(code)
        self.assertEqual(lines, ["آفتابی، ۲۸ درجه"])
        self.assertEqual(ns["get_weather"]("رشت"), "برای رشت داده نداریم")
        self.assertEqual(run(code.replace("آفتابی، ۲۸ درجه", "گزارش نرسیده"))[1], ["گزارش نرسیده"])

    def test_exchange_rate_example_keeps_the_table_when_the_currency_changes(self):
        code = find_python_block('amount, currency = 150, "USD"')
        self.assertEqual(run(code)[1], ["10,275,000 تومان"])
        self.assertEqual(run(code.replace('150, "USD"', '150, "JPY"'))[1], ["نرخ نداریم."])

    def test_checked_total_counts_persian_digits_and_rejects_unreadable_prices(self):
        code = find_python_block("def checked_total(")
        ns, lines = run(code)
        self.assertEqual(lines, ["150"])
        self.assertEqual(ns["checked_total"](["۰", "٣٠", 120]), 150)
        for value in ("سی", "", None, True, -1, 3.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ردیف 2"):
                ns["checked_total"]([120, value])
        for change in ("continue", 'raise ValueError("ردیف 1")'):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                run(code.replace('raise ValueError(f"قیمت ردیف {row} رو چک کن")', change))

    def test_recipe_pages_match_the_question_and_printed_result(self):
        code, expected = find_python_with_output("def find_pages(")
        ns, lines = run(code)
        self.assertEqual(lines, expected)
        self.assertIn("اسفناج", lines[0])
        self.assertIn("یه لیوان و نیم", lines[1])
        self.assertEqual(lines[2], ns["missing"])
        self.assertEqual(ns["find_pages"]("شله زرد؟"), lines[1])
        self.assertEqual(ns["find_pages"]("شله‌زرد چقدر زعفرون می‌خواد؟"), lines[1])
        self.assertIn("صفحه ۹", ns["find_pages"]("کتلت؟"))
        self.assertFalse(ns["find_pages"]("فسنجون؟"))

    def test_local_recipe_answer_requires_evidence_and_a_complete_reply(self):
        ns, _ = run(find_python_block("def find_pages("))
        local = find_python_block("data = chat_with_ollama(recipe_prompt)")
        ask = ns["chat_with_ollama"] = Mock()
        ask.return_value = {"done": True, "done_reason": "stop", "message": {"content": "یه لیوان و نیم. صفحه ۷."}}
        self.assertEqual(run(local, ns)[1], ["یه لیوان و نیم. صفحه ۷."])
        ask.assert_called_once()
        prompt = ask.call_args.args[0]
        self.assertIn("صفحه ۷", prompt)
        self.assertIn(ns["questions"][1], prompt)
        self.assertNotIn("صفحه ۳", prompt)
        for done, reason, text in [
            (False, "stop", "یه لیوان"),
            (True, "length", "یه لیوان"),
            (True, "stop", " "),
            (True, "stop", None),
        ]:
            ask.return_value = {"done": done, "done_reason": reason, "message": {"content": text}}
            with self.subTest(done=done, reason=reason, text=text), self.assertRaises(ValueError):
                run(local, ns)
        ask.reset_mock()
        self.assertEqual(run(local.replace("questions[1]", "questions[2]"), ns)[1], [ns["missing"]])
        ask.assert_not_called()

    def test_recipe_exercise_restores_the_rice_pudding_question_after_the_stew(self):
        search, pages = find_python_with_output("def find_pages(")
        local = find_python_block("data = chat_with_ollama(recipe_prompt)")
        ns, _ = run(search)
        ask = ns["chat_with_ollama"] = Mock()
        stew = local.replace("questions[1]", "questions[2]")
        self.assertEqual(run(stew, ns)[1], [ns["missing"]])
        ask.assert_not_called()

        restored = stew.replace("questions[2]", "questions[1]")
        saffron = "برای شله‌زرد چقدر زعفرون بریزم؟"
        self.assertIn(saffron, SOURCE)
        _, lines = run(search.replace(ns["questions"][1], saffron), ns)
        self.assertEqual(lines, pages)
        self.assertIn("صفحه ۷", lines[1])
        self.assertNotIn("زعفرون", lines[1])
        ask.return_value = {"done": True, "done_reason": "stop", "message": {"content": "پیدا نکردم."}}
        self.assertEqual(run(restored, ns)[1], ["پیدا نکردم."])
        ask.assert_called_once()
        self.assertEqual(ask.call_args.args[0].splitlines()[-2:], [lines[1], saffron])


if __name__ == "__main__":
    unittest.main()
