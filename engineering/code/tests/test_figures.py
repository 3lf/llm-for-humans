import subprocess
import sys

import pytest

from llmeng.data import ROOT


@pytest.mark.parametrize("book", [[], ["--basics"]], ids=["engineering", "basics"])
def test_every_picture_is_up_to_date(book):
    """When this fails, draw the figures of the list again with render.py."""
    script = ROOT.parent / "figures/drawn.py"
    run = subprocess.run(
        [sys.executable, script, *book], capture_output=True, encoding="utf-8"
    )
    assert run.returncode == 0, run.stdout + run.stderr
