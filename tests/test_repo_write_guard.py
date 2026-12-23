"""The suite cannot write inside the repository tree (tests/repo_write_guard.py)."""

from __future__ import annotations

import os
import shutil

import pytest

from tests import repo_write_guard as guard


@pytest.mark.parametrize(
    "write",
    [
        lambda p: p.write_text("x"),
        lambda p: p.mkdir(parents=True),
        lambda p: os.close(os.open(p, os.O_CREAT | os.O_WRONLY)),
        lambda p: shutil.copy(guard.REPO / "README.md", p),
    ],
)
def test_a_write_under_runtime_is_refused_before_it_happens(write):
    target = guard.REPO / "runtime" / "guard_probe"
    recorded = len(guard.violations)
    with pytest.raises(PermissionError, match="inside the repository"):
        write(target)
    assert not target.exists()
    assert "guard_probe" in guard.violations[recorded]
    del guard.violations[recorded:]


def test_a_cwd_relative_write_is_refused(monkeypatch):
    monkeypatch.chdir(guard.REPO)
    recorded = len(guard.violations)
    with pytest.raises(PermissionError):
        open("guard_probe.txt", "w")
    del guard.violations[recorded:]


def test_reads_and_temporary_writes_are_untouched(tmp_path):
    recorded = len(guard.violations)
    assert (guard.REPO / "README.md").read_text(encoding="utf-8")
    for name in ("runtime", "src"):  # names that also exist in the repository
        (tmp_path / "tree" / name).mkdir(parents=True)
    shutil.rmtree(tmp_path / "tree")
    assert len(guard.violations) == recorded


def test_the_listing_reports_what_the_hook_cannot_see():
    before = {"a.py": (1, 1), "b.py": (1, 1)}
    after = {"a.py": (2, 1), "runtime/new/": (0, 0)}
    assert guard.differences(before, after) == [
        "changed on disk: a.py",
        "changed on disk: runtime/new/",
        "removed from disk: b.py",
    ]
