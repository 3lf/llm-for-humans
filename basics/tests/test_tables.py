"""Check the review date, the online rates and the price bars in the example.

uv run --directory basics/tests python -m unittest
python3 basics/tests/test_tables.py --age      # both books, once a month and before a release
"""

import re
import sys
import tomllib
import unittest
from datetime import date
from pathlib import Path

from example_source import book_text

ROOT = Path(__file__).resolve().parents[2]
MARKER = re.compile(r"<!-- volatile-data-reviewed: (\d{4})-(\d{2}) -->")
MONTHS = "ژانویه فوریه مارس آوریل مه ژوئن ژوئیه اوت سپتامبر اکتبر نوامبر دسامبر".split()
LABEL = re.compile(rf"آخرین بررسی، [۰-۹]+ \w+ [۰-۹]{{4}} \([۰-۹]+ ({'|'.join(MONTHS)}) ([۰-۹]{{4}})\)")
BAR = re.compile(r'^(.*?)<br><a id="ico[1-9]\d*"><img src="[^"]*bar(?:-2)?\.svg" width="(\d+)"[^>]*></a>$')
MAX_AGE = 4  # months
PRICE = 15  # Each dollar in the example adds 15 pixels.


def reviewed(book: str) -> tuple[int, int]:
    """The month in the marker of a book. It is the last full check of all its tables."""
    ((year, month),) = MARKER.findall(book_text(ROOT / book))
    return int(year), int(month)


def table(text: str, header: str) -> list[list[str]]:
    """The cells of each row of the only table with this header."""
    after = text.split(f"\n{header}\n")
    if len(after) != 2:
        raise ValueError(f"{len(after) - 1} tables with the header {header}")
    rows = after[1].split("\n\n", 1)[0].splitlines()[1:]
    return [[cell.strip() for cell in row.strip("| ").split(" | ")] for row in rows]


class TableTests(unittest.TestCase):
    def setUp(self):
        self.text = book_text()
        self.example = table(self.text, "| مدل فرضی | ورودی | خروجی |")
        self.rates = table(self.text, "| مدل | ورودی | خروجی | پنجره |")

    def test_the_price_table_date_matches_the_review_marker(self):
        year, month = reviewed("basics")
        label = MONTHS[month - 1], str(year).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
        self.assertEqual(LABEL.findall(self.text), [label])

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
            self.assertRegex(model, r"^\[.+?\]\(https://[^)]+\)$")
            names.append(re.search(r"\[(.*?)\]", model)[1])
            self.assertRegex(window, r"^[1-9]\d*(?:\.\d+)?[MK]$")
            for cell in (read, write):
                self.assertRegex(cell, r'^<code dir="ltr">\$[0-9]+\.[0-9]{2}</code>$')
        self.assertCountEqual(names, list(config["models"]))

    def test_only_the_web_version_has_the_price_list(self):
        pdf = re.sub(r"<!-- web-only:start -->.*?<!-- web-only:end -->", "", self.text, flags=re.DOTALL)
        self.assertIn("| مدل فرضی |", pdf)
        self.assertNotIn("| مدل | ورودی | خروجی | پنجره |", pdf)


def check_age(today: date) -> int:
    old = 0
    for book in ("basics", "engineering"):
        year, month = reviewed(book)
        age = (today.year - year) * 12 + today.month - month
        print(f"{book}: the last full check of the tables is {age} months old")
        old += not 0 <= age <= MAX_AGE
    return 1 if old else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--age"]:
        sys.exit(check_age(date.today()))
    unittest.main()
