"""GitHub's ordinary test job has no PyTorch. A test file that needs it says so, with pytest's ``importorskip``
before anything that imports it; one that does not fails there as a whole, and an environment with PyTorch never shows it
(14 files on 2027-01-02). So this environment collects every test once more as if PyTorch were not installed.

The PyTorch job runs the files that hold that call for torch, word for word; this file must not be one of them."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: pytest in a process in which Python finds no torch
WITHOUT = """
import sys


class NotInstalled:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, NotInstalled())
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
"""


def collected(*where: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", WITHOUT, "--collect-only", "-q", "-p", "no:cacheprovider", *where],
                          cwd=ROOT, capture_output=True, text=True)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="there is no PyTorch here: the whole run is that test")
def test_every_test_file_can_be_collected_without_torch():
    run = collected("tests", f"--ignore=tests/{Path(__file__).name}")
    assert run.returncode == 0, "pytest's importorskip for torch must stand before the import:\n" + run.stdout[-4000:]


@pytest.mark.parametrize(("first", "code"), [("import torch", 2), ("import pytest\npytest.importorskip('torch')\nimport torch", 5)])
def test_the_check_sees_a_file_that_does_not_say_it(tmp_path, first, code):
    (tmp_path / "test_x.py").write_text(f"{first}\n\n\ndef test_it():\n    assert torch\n", encoding="utf-8")
    assert collected(str(tmp_path)).returncode == code
