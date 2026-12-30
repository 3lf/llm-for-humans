"""The device numbers of the code are the numbers of the hardware appendix."""

import re
from pathlib import Path

import pytest

from ch22_hardware import DISCRETE, UNIFIED, UNKNOWN
from llmeng.book import read_book

BOOK = "\n".join(read_book(Path(__file__).resolve().parents[2]).values())
LATIN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٫", "0123456789.", "٬")


def appendix(header: str) -> dict[str, list[float]]:
    """Name of the device: its numbers. A text cell like «چاپ نشده» gives nothing."""
    rows = BOOK.split(header)[1].split("\n\n")[0].splitlines()[2:]
    cells = [
        re.sub(r"<[^>]+>|\]\([^)]*\)|\[", "", row).strip("| ").split("|")
        for row in rows
    ]
    return {
        name.strip(): [float(n[0]) for c in rest if (n := re.search(r"[\d.]+", c))]
        for name, *rest in ([c.translate(LATIN) for c in row] for row in cells)
    }


CARDS = appendix("| دستگاه و منبع | ظرفیت (GB) | پهنای باند (GB/s) | اوج BF16 چگال")
COMPUTERS = appendix("| دستگاه و منبع | ظرفیت (GB) | پهنای باند (GB/s) | محاسبه |")


@pytest.mark.parametrize("device", DISCRETE + UNIFIED, ids=lambda device: device.name)
def test_device_has_the_numbers_of_the_appendix(device):
    table = CARDS if device in DISCRETE else COMPUTERS
    name = next(name for name in table if device.name.startswith(name))
    memory, bandwidth, *flops = table[name]
    assert device.memory_gib == memory or device.name.startswith("M4 Pro")
    assert device.bandwidth == bandwidth * 1e9
    if device in DISCRETE and device.flops != UNKNOWN:
        assert device.flops / 1e12 == pytest.approx(flops[0], abs=0.51)
