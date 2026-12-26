"""The second fetch of holder-count reports: which pages are kept and when it stops. No network."""
from __future__ import annotations

import hashlib

import pytest

from quantagent.data.ashare import holder_pages
from quantagent.data.ashare.fetch_window import HostRefused


def test_the_pages_with_the_words_and_the_page_after_each_are_kept():
    pages = ["目录", "报告期末普通股股东总\n数", "39,975", "风险", "二、股东数量及持股情况", "表", "附注"]
    assert holder_pages.pick_pages(pages) == [2, 3, 5, 6]
    assert holder_pages.pick_pages(["股东大会决议"]) == []


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class _Now:
    """Stands in for the process pool: the job runs at once."""

    def __init__(self, *_): pass
    def __enter__(self): return self
    def __exit__(self, *_): return False

    def submit(self, fn, arg):
        result = fn(arg)
        return type("Done", (), {"done": lambda self: True, "result": lambda self: result})()


@pytest.fixture()
def reader(monkeypatch):
    monkeypatch.setattr(holder_pages, "ProcessPoolExecutor", _Now)
    monkeypatch.setattr(holder_pages, "read_pages",
                        lambda content: (9, [(2, 1, content.decode(), "layout")] if b"words" in content else []))


def _run(tmp_path, jobs, answers, **kwargs):
    def download(url):
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer
    return holder_pages.fetch_pages(jobs, tmp_path / "pages.sqlite", download, sleep=lambda _: None,
                                    log=lambda _: None, **kwargs)


def test_another_file_is_named_and_not_read(tmp_path, reader):
    jobs = [("a", "ua", _sha(b"words a")), ("b", "ub", _sha(b"first file")), ("c", "uc", _sha(b"none"))]
    counts = _run(tmp_path, jobs, {"ua": b"words a", "ub": b"words, changed", "uc": b"none"})
    assert (counts["stored"], counts["other_document"], counts["words_not_found"]) == (1, 1, 1)
    assert holder_pages.stored_pages(tmp_path / "pages.sqlite") == {"a": [("words a", "layout")]}
    # nothing settled is asked for again
    assert _run(tmp_path, jobs, {})["asked"] == 0


def test_five_failures_in_a_row_or_a_refusal_end_the_run(tmp_path, reader):
    jobs = [("ok", "ok", _sha(b"words"))] + [(str(i), str(i), "x") for i in range(9)]
    answers = {"ok": b"words", **{str(i): OSError("reset") for i in range(9)}}
    with pytest.raises(HostRefused, match="5 failures in a row"):
        _run(tmp_path, jobs, answers)
    assert holder_pages.stored_pages(tmp_path / "pages.sqlite") == {"ok": [("words", "layout")]}
    with pytest.raises(HostRefused, match="HTTP 429"):
        _run(tmp_path, [("z", "z", "x")], {"z": HostRefused("HTTP 429")})
