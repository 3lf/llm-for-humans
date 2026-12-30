"""Check the review date, the online rates and the price bars in the example.

uv run --directory basics/tests python -m unittest
python3 basics/tests/test_tables.py --age      # both books, once a month and before a release
"""

import re
import sys
import tomllib
import unittest
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from example_source import book_text

# isort: split
# example_source adds the code folder to the import path.
from llmeng.book import PRICE_HEADER, review_age, review_month, table_rows

ROOT = Path(__file__).resolve().parents[2]
MONTHS = "ژانویه فوریه مارس آوریل مه ژوئن ژوئیه اوت سپتامبر اکتبر نوامبر دسامبر".split()
LABEL = re.compile(rf"آخرین بررسی، [۰-۹]+ \w+ [۰-۹]{{4}} \([۰-۹]+ ({'|'.join(MONTHS)}) ([۰-۹]{{4}})\)")
BAR = re.compile(r'^(.*?)<br><a id="ico[1-9]\d*"><img src="[^"]*bar(?:-2)?\.svg" width="(\d+)"[^>]*></a>$')
MAX_AGE = 4  # months
PRICE = 15  # Each dollar in the example adds 15 pixels.


class TableTests(unittest.TestCase):
    def setUp(self):
        self.text = book_text()
        self.example = table_rows(self.text, "| مدل فرضی | ورودی | خروجی |")
        self.rates = table_rows(self.text, PRICE_HEADER)

    def test_the_price_table_date_matches_the_review_marker(self):
        year, month = review_month(self.text)
        label = MONTHS[month - 1], str(year).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
        self.assertEqual(LABEL.findall(self.text), [label])

    def test_age_check_accepts_four_months_and_rejects_five(self):
        text = "<!-- volatile-data-reviewed: 2026-12 -->"
        with patch(f"{__name__}.book_text", return_value=text), redirect_stdout(StringIO()):
            self.assertEqual(check_age(date(2027, 4, 1)), 0)
            self.assertEqual(check_age(date(2027, 5, 1)), 1)
            self.assertEqual(check_age(date(2026, 11, 1)), 1)

    def test_price_table_requires_one_header(self):
        for text in ("", self.text + self.text):
            with self.assertRaisesRegex(ValueError, "tables with the header"):
                table_rows(text, PRICE_HEADER)

    def test_each_example_bar_has_the_length_of_its_number(self):
        self.assertEqual([name for name, _, _ in self.example], ["مدل الف", "مدل ب"])
        prices = []
        for _, read, write in self.example:
            for cell in (read, write):
                price, width = BAR.fullmatch(cell).groups()
                prices.append(price)
                self.assertEqual(int(width), round(PRICE * float(price.strip("$"))))
                self.assertLessEqual(int(width), 60)
        self.assertEqual(prices, ["$1.00", "$4.00", "$2.00", "$1.00"])

    def test_the_web_table_has_one_link_and_one_window_per_model(self):
        config = tomllib.loads((ROOT / "engineering/tools/watch.toml").read_text("utf-8"))
        names = []
        for model, read, write, window in self.rates:
            link, separator, note = model.partition("<br>")
            self.assertRegex(link, r"^\[.+?\]\(https://[^)]+\)$")
            name = re.search(r"\[(.*?)\]", link)[1]
            expected = "<br>از ۱ ژانویه ۲۰۲۷" if name == "Gemini 3.8 Flash" else ""
            self.assertEqual(separator + note, expected)
            names.append(name)
            self.assertRegex(window, r"^[1-9]\d*(?:\.\d+)?[MK]$")
            for cell in (read, write):
                self.assertRegex(cell, r'^<code dir="ltr">\$[0-9]+\.[0-9]{2}</code>$')
        self.assertCountEqual(names, list(config["models"]))

    def test_only_the_web_version_has_the_price_list(self):
        pdf = re.sub(r"<!-- web-only:start -->.*?<!-- web-only:end -->", "", self.text, flags=re.DOTALL)
        self.assertIn("| مدل فرضی |", pdf)
        self.assertNotIn(PRICE_HEADER, pdf)


def check_age(today: date) -> int:
    old = 0
    for book in ("basics", "engineering"):
        age = review_age(book_text(ROOT / book), today)
        print(f"{book}: the last full check of the tables is {age} months old")
        old += not 0 <= age <= MAX_AGE
    return 1 if old else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--age"]:
        sys.exit(check_age(date.today()))
    unittest.main()
