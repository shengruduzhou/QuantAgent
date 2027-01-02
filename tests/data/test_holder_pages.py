"""The second fetch of holder-count reports: which pages are kept and when it stops. No network."""
from __future__ import annotations

import hashlib

import pytest

from quantagent.data.ashare import holder_pages
from quantagent.data.ashare.cninfo_door import NotNow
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


def _stored(tmp_path) -> dict:
    db = holder_pages.open_store(tmp_path / "pages.sqlite")
    ids = [r[0] for r in db.execute("SELECT announcement_id FROM documents")]
    found = {aid: pages for aid in ids if (pages := holder_pages.stored_pages(db, aid))}
    db.close()
    return found


def _statuses(tmp_path) -> dict:
    db = holder_pages.open_store(tmp_path / "pages.sqlite")
    found = dict(db.execute("SELECT announcement_id, status FROM documents"))
    db.close()
    return found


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
    counts = _run(tmp_path, jobs, {"ua": b"words a", "ub": b"%PDF words, changed", "uc": b"none"})
    assert (counts["stored"], counts["other_document"], counts["words_not_found"]) == (1, 1, 1)
    assert _stored(tmp_path) == {"a": [("words a", "layout")]}
    # nothing settled is asked for again
    assert _run(tmp_path, jobs, {})["asked"] == 0


def test_five_failures_in_a_row_or_a_refusal_end_the_run(tmp_path, reader):
    jobs = [("ok", "ok", _sha(b"words"))] + [(str(i), str(i), "x") for i in range(9)]
    answers = {"ok": b"words", **{str(i): OSError("reset") for i in range(9)}}
    with pytest.raises(HostRefused, match="5 failures in a row"):
        _run(tmp_path, jobs, answers)
    assert _stored(tmp_path) == {"ok": [("words", "layout")]}
    with pytest.raises(HostRefused, match="HTTP 429"):
        _run(tmp_path, [("z", "z", "x")], {"z": HostRefused("HTTP 429")})


def test_a_page_served_in_the_place_of_a_file_is_a_refusal_and_settles_nothing(tmp_path, reader):
    asked = []
    jobs = [(str(i), str(i), "x") for i in range(40)]

    def download(url):
        asked.append(url)
        return b"<html>you have been blocked</html>"

    with pytest.raises(HostRefused, match="nor a PDF"):
        holder_pages.fetch_pages(jobs, tmp_path / "pages.sqlite", download, sleep=lambda _: None, log=lambda _: None)
    assert asked == ["0"]
    assert _statuses(tmp_path) == {}


def test_a_failed_download_is_asked_again_and_a_success_resets_the_count(tmp_path, reader):
    jobs = [(str(i), str(i), _sha(b"words")) for i in range(9)]
    answers = {str(i): OSError("reset") for i in range(9)} | {"4": b"words"}
    # four failures, one file, four failures: never five in a row
    counts = _run(tmp_path, jobs, answers)
    assert (counts["download_failed"], counts["stored"]) == (8, 1)
    assert _run(tmp_path, jobs, {str(i): b"words" for i in range(9)})["asked"] == 8


def test_it_waits_while_paused(tmp_path, reader):
    events, reasons = [], iter(["morning run", None, None])
    holder_pages.fetch_pages([("a", "ua", _sha(b"words")), ("b", "ub", _sha(b"words"))], tmp_path / "pages.sqlite",
                             lambda url: events.append(url) or b"words", sleep=events.append,
                             paused=lambda: next(reasons), log=lambda _: None)
    assert events == [60, "ua", "ub"]                # the pace between the two is cninfo_door's


def test_a_closed_door_ends_the_run_and_records_no_failure(tmp_path, reader):
    jobs = [("ok", "ok", _sha(b"words"))] + [(str(i), str(i), "x") for i in range(9)]
    with pytest.raises(NotNow, match="used up"):
        _run(tmp_path, jobs, {"ok": b"words", "0": NotNow("used up", refused=False)})
    assert _stored(tmp_path) == {"ok": [("words", "layout")]} and _statuses(tmp_path) == {"ok": "stored"}


class _Answer:
    def __init__(self, status, blocks=()):
        self.status_code, self.blocks = status, list(blocks)

    def __enter__(self): return self
    def __exit__(self, *_): return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")

    def iter_content(self, size):
        return iter(self.blocks)


class _Session:
    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def get(self, url, **kwargs):
        self.asked.append((url, kwargs))
        return self.answer


@pytest.mark.parametrize("status", [403, 429, 555, 301, 302])
def test_a_refusal_or_a_redirect_is_not_followed(status):
    session = _Session(_Answer(status))
    with pytest.raises(HostRefused, match=str(status)):
        holder_pages.download(session, "/finalpage/a.PDF")
    assert session.asked[0][0] == "http://static.cninfo.com.cn/finalpage/a.PDF"
    assert session.asked[0][1]["allow_redirects"] is False


def test_a_download_stops_at_the_byte_cap():
    assert holder_pages.download(_Session(_Answer(200, [b"ab", b"cd"])), "u", max_bytes=4) == b"abcd"
    with pytest.raises(ValueError, match="more than 3 bytes"):
        holder_pages.download(_Session(_Answer(200, [b"ab", b"cd"])), "u", max_bytes=3)
    with pytest.raises(OSError, match="HTTP 500"):
        holder_pages.download(_Session(_Answer(500)), "u")
