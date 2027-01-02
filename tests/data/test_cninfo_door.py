"""cninfo refused this machine from 2026-12-30 to 2027-01-02, after two days in which several programs, each pacing itself
alone, sent it 158,000 requests. Every request now passes one door. Nothing here touches the network."""
from __future__ import annotations

import ast
import datetime as dt
import email.message
import io
import json
import os
import signal
import subprocess
import sys
import threading
import urllib.request
import urllib.response
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from quantagent.data.ashare import cninfo_door as door
from quantagent.data.ashare import filing_store, holder_pages
from quantagent.data.ashare.fetch_window import JST, HostRefused
from quantagent.data.ashare.fundamental_sources import CninfoDisclosureSource
from quantagent.data.ashare.http import HttpClient
from quantagent.data.crawler.config import CrawlerConfig
from quantagent.data.crawler.http_client import CrawlerHttpClient, HttpResponse
from scripts import u0_fundamentals as crawl
from scripts import u0_fundamentals_build as build
from scripts import u0_notice_index as notice_index
from scripts import u0_quality_features as quality
from scripts import u0_st_announcements as st30
from services.quant_api.services import operations_health

REPO = Path(__file__).resolve().parents[2]
REAL_FOLDER = door.folder                      # conftest gives every test a folder of its own
MORNING = dt.datetime(2026, 12, 30, 6, 0, tzinfo=JST)


def response(status: int, body: bytes = b"{}") -> requests.Response:
    answer = requests.Response()
    answer.status_code, answer.raw = status, io.BytesIO(body)
    return answer


class Site:
    """Answers with the given statuses, the last one for ever; an exception is raised."""

    def __init__(self, *statuses) -> None:
        self.statuses, self.asked = list(statuses), 0

    def __call__(self, *args, **how):
        self.asked += 1
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(status, Exception):
            raise status
        return response(status)


class Clock:
    def __init__(self) -> None:
        self.now, self.slept = MORNING.timestamp(), []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert 0 < seconds <= door.MORNING_GOES_FIRST
        self.slept.append(round(seconds, 3))
        self.now += seconds

    def until(self, day: int, hour: int) -> None:
        self.now = dt.datetime(2026, 12, day, hour, tzinfo=JST).timestamp()


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(door, "time", clock)
    monkeypatch.setattr(door, "SECONDS", 1.0)
    return clock


@pytest.fixture
def as_morning(monkeypatch):
    def switch(on: bool) -> None:
        monkeypatch.setenv(door.CALLER, "morning" if on else "")
    return switch


def state() -> dict:
    return json.loads((door.folder() / "cninfo_door.json").read_text())


# -- the pace ----------------------------------------------------------------------------------------------------------
def test_two_requests_start_a_second_apart(clock):
    for _ in range(3):
        door.ask(Site(200))
    clock.now += 0.4
    door.ask(Site(200))
    clock.now += 5
    door.ask(Site(200))
    assert clock.slept == [1.0, 1.0, 0.6]


ONE_PROGRAM = """
import sys, time
from types import SimpleNamespace
from quantagent.data.ashare import cninfo_door
for _ in range(2):
    cninfo_door.ask(lambda: print(time.time(), flush=True) or SimpleNamespace(status_code=200))
"""


def program(code: str, home: Path) -> subprocess.Popen:
    env = {**os.environ, "QUANTAGENT_HOME": str(home), "PYTHONPATH": f"{REPO / 'src'}:{REPO}"}
    return subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)


def test_several_processes_together_keep_one_pace_and_one_count(tmp_path):
    running = [program(ONE_PROGRAM, tmp_path) for _ in range(3)]
    sent = sorted(float(line) for one in running for line in one.communicate(timeout=60)[0].split())
    assert len(sent) == 6 and min(b - a for a, b in zip(sent, sent[1:])) > 0.9 and sent[-1] - sent[0] > 4.9
    (day, counted), = json.loads((tmp_path / "data/u0/cninfo_door.json").read_text())["days"].items()
    assert counted == {"morning": 0, "other": 6}


def test_a_program_that_is_killed_does_not_leave_the_door_locked(tmp_path):
    killed = program("import os, signal\nfrom quantagent.data.ashare import cninfo_door\n"
                     "with cninfo_door._state():\n    os.kill(os.getpid(), signal.SIGKILL)\n", tmp_path)
    assert killed.wait(timeout=60) == -signal.SIGKILL
    assert len(program(ONE_PROGRAM, tmp_path).communicate(timeout=60)[0].split()) == 2


@pytest.mark.parametrize("hours", [-5, 5, 24 * 400])
def test_a_clock_that_jumps_costs_one_interval_at_most(clock, as_morning, hours):
    as_morning(True)
    door.ask(Site(200))
    as_morning(False)
    clock.now += hours * 3600
    door.ask(Site(200))
    door.ask(Site(200))
    assert sum(clock.slept) <= door.MORNING_GOES_FIRST + 2


def test_a_state_file_that_cannot_be_read_is_put_aside(clock):
    door.ask(Site(200))
    (door.folder() / "cninfo_door.json").write_text('{"last": 17')
    door.ask(Site(200))
    assert state()["days"]["2026-12-30"]["other"] == 1 and len(list(door.folder().glob("*.unreadable-*"))) == 1


# -- the count ---------------------------------------------------------------------------------------------------------
def test_the_others_stop_at_their_limit_and_the_morning_chain_goes_on(clock, as_morning, monkeypatch):
    monkeypatch.setattr(door, "LIMITS", {"morning": 2, "other": 3})
    site = Site(200)
    for _ in range(3):
        door.ask(site)
    with pytest.raises(door.NotNow, match="today's 3 requests.*go on on 2026-12-31.* allow --requests") as stopped:
        door.ask(site)
    assert site.asked == 3 and not stopped.value.refused and "used up" in door.why_not()
    as_morning(True)
    door.ask(site)
    door.ask(site)
    with pytest.raises(door.NotNow, match="today's 2 requests") as stopped:
        door.ask(site)
    assert site.asked == 5 and "allow" not in str(stopped.value)
    as_morning(False)
    clock.until(31, 0)
    door.ask(site)
    assert site.asked == 6 and state()["days"]["2026-12-31"] == {"morning": 0, "other": 1}


def test_a_request_without_an_answer_counts_too(clock):
    with pytest.raises(requests.ConnectionError):
        door.ask(Site(requests.ConnectionError("reset")))
    assert state()["days"]["2026-12-30"]["other"] == 1


def test_a_larger_amount_needs_a_reason_which_is_kept_and_holds_for_the_day(clock, monkeypatch, capsys):
    monkeypatch.setattr(door, "LIMITS", {"morning": 1, "other": 1})
    with pytest.raises(SystemExit):
        door.main(["allow", "--requests", "3"])
    with pytest.raises(SystemExit, match="reason"):
        door.main(["allow", "--requests", "3", "--reason", " "])
    door.ask(Site(200))
    assert door.main(["allow", "--requests", "3", "--reason", "annual reports"]) == 0
    door.ask(Site(200))
    door.ask(Site(200))
    assert "today's 3 requests" in door.why_not()
    assert state()["days"]["2026-12-30"]["allowed"] == {"requests": 3, "reasons": ["2026-12-30T06:00:00+09:00 3: annual reports"]}
    clock.until(31, 9)
    door.ask(Site(200))
    assert "today's 1 requests" in door.why_not() and "allow" in capsys.readouterr().err


def test_the_others_wait_while_the_morning_chain_asks(clock, as_morning):
    as_morning(True)
    door.ask(Site(200))
    as_morning(False)
    door.ask(Site(200))
    assert clock.slept == [door.MORNING_GOES_FIRST]
    as_morning(True)
    door.ask(Site(200))                                # the chain itself waits for the pace only
    assert clock.slept[1:] == [1.0]


# -- a refusal ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("status", [403, 429, 555])
def test_a_refusal_closes_the_door_for_every_program_of_the_day(clock, as_morning, status):
    as_morning(True)
    site = Site(200, status, 200)
    door.ask(site)
    with pytest.raises(HostRefused, match=f"^HTTP {status}$"):
        door.ask(site)
    for morning in (True, False):
        as_morning(morning)
        with pytest.raises(door.NotNow, match=f"{status}; nobody asks again before 2026-12-31") as stopped:
            door.ask(site)
        assert stopped.value.refused
    door.allow(10**6, "a limit is not the trouble")
    assert door.why_not() and site.asked == 2
    assert json.loads(door.marker().read_text())["at"] and state()["refused"]["since"].startswith("2026-12-30T06:00:01")


def test_the_next_day_one_request_finds_out_and_the_others_wait_for_its_answer(clock, as_morning):
    as_morning(True)
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    clock.until(31, 6)
    second = Site(200)

    def first():
        with pytest.raises(door.NotNow, match="is finding out"):
            door.ask(second)
        return response(555)

    with pytest.raises(door.Refused):
        door.ask(first)
    assert second.asked == 0 and state()["refused"]["since"].startswith("2026-12-30") and state()["refused"]["at"].startswith("2026-12-31")
    with pytest.raises(door.NotNow, match="before 2027-01-01"):
        door.ask(second)
    clock.now += 86400
    door.ask(second)
    door.ask(second)
    assert second.asked == 2 and state()["refused"] is None


@pytest.mark.parametrize("trouble", [requests.ConnectionError("reset"), 502])
def test_no_answer_says_nothing_about_the_refusal(clock, as_morning, trouble):
    as_morning(True)
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    clock.until(31, 6)
    try:
        door.ask(Site(trouble))
    except requests.ConnectionError:
        pass
    assert state()["refused"]["status"] == 555            # still not known, and the next one may ask
    door.ask(Site(200))
    assert state()["refused"] is None


def test_a_request_that_never_comes_back_is_forgotten(clock, as_morning):
    as_morning(True)
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    clock.until(31, 6)
    assert door._take_turn("morning") is True             # and its process is killed
    with pytest.raises(door.NotNow, match="finding out") as stopped:
        door.ask(Site(200))
    assert not stopped.value.refused and not operations_health._REFUSAL.search(str(stopped.value))     # 75, and the chain tries again
    clock.now += door.ANSWER_WITHIN
    door.ask(Site(200))


def test_an_older_answer_that_arrives_late_does_not_open_the_door(clock):
    def slow():
        with pytest.raises(door.Refused):
            door.ask(Site(555))
        return response(200)

    door.ask(slow)
    assert state()["refused"]["status"] == 555 and "nobody asks again" in door.why_not()


def test_bulk_goes_on_only_after_a_person_has_looked(clock, as_morning):
    with pytest.raises(door.Refused):
        door.ask(Site(403))
    clock.until(31, 6)
    with pytest.raises(door.NotNow, match="removed by hand") as stopped:
        door.ask(Site(200))
    assert stopped.value.refused
    as_morning(True)
    door.ask(Site(200))                                   # the chain finds out by itself
    as_morning(False)
    assert state()["refused"] is None and "removed by hand" in door.why_not()
    door.marker().unlink()
    door.ask(Site(200))


@pytest.mark.parametrize("left", ["", "[]", "null", None])
def test_a_lost_state_is_said_and_shown(clock, as_morning, capsys, left):
    as_morning(True)
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    path = door.folder() / "cninfo_door.json"
    path.write_text(left) if left is not None else path.unlink()
    capsys.readouterr()
    door.ask(Site(200))
    assert "begins anew" in capsys.readouterr().err
    door.ask(Site(200))
    door.main(["status"])
    said = capsys.readouterr()
    assert said.err == "" and json.loads(said.out)["begun_anew"] == "2026-12-30T06:00:00+09:00"


def test_a_clock_set_back_does_not_end_a_refusal_and_does_not_hold_it_for_weeks(clock, as_morning):
    as_morning(True)
    clock.now += 40 * 86400
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    clock.now -= 40 * 86400
    assert "refused this machine" in door.why_not()       # what a status page says, before anybody has asked
    with pytest.raises(door.NotNow, match="nobody asks again before 2026-12-31"):
        door.ask(Site(200))
    clock.until(31, 6)
    door.ask(Site(200))


def test_a_refusal_that_cannot_be_written_down_is_a_refusal_all_the_same(clock, monkeypatch, capsys):
    real = door._told

    def full(status, finding_out):
        monkeypatch.setattr(door.os, "replace", lambda *_: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        real(status, finding_out)

    monkeypatch.setattr(door, "_told", full)
    with pytest.raises(door.Refused, match="HTTP 555"):
        door.ask(Site(555))
    assert "could not be written down" in capsys.readouterr().err


def test_closing_and_opening_by_hand(clock, as_morning, capsys):
    """For the day on which the site is known to refuse and the door has not seen it: the chain is to ask first."""
    def who() -> list[bool]:
        shown = json.loads(capsys.readouterr().out)
        return [shown["may_ask"][name] == "yes" for name in ("morning", "other")] + [shown["marker"]["says"] is not None]

    with pytest.raises(SystemExit):
        door.main(["close"])
    with pytest.raises(SystemExit, match="reason"):
        door.main(["close", "--reason", " "])
    capsys.readouterr()
    door.main(["close", "--reason", "HTTP 555 since 2026-12-30"])
    assert who() == [True, False, True]
    door.main(["close", "--reason", "something else"])
    assert who() == [True, False, True] and json.loads(door.marker().read_text())["reason"] == "HTTP 555 since 2026-12-30"
    with pytest.raises(door.NotNow, match="HTTP 555 since 2026-12-30.*cninfo_door open"):
        door.ask(Site(200))
    door.main(["open"])
    assert who() == [True, True, False]
    assert state()["days"] == {}                          # none of it has asked anything
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    door.main(["open"])
    assert who() == [False, False, False]                 # refused today: opening does not change that


@pytest.mark.parametrize("left", ["", '{"at": ', "null", "[]"])
def test_a_marker_that_cannot_be_read_keeps_the_door_closed_and_can_be_dealt_with(clock, as_morning, capsys, left):
    def leave() -> None:
        door.marker().parent.mkdir(parents=True, exist_ok=True)
        door.marker().write_text(left)

    def shown(*command: str) -> dict:
        capsys.readouterr()
        assert door.main([*command]) == 0
        return json.loads(capsys.readouterr().out)

    leave()
    assert "cannot be read and still keeps the door closed" in (now := shown("status"))["marker"]["says"]["reason"]
    assert now["may_ask"]["morning"] == "yes" and "cannot be read" in now["may_ask"]["other"]
    with pytest.raises(door.NotNow, match="cannot be read") as stopped:
        door.ask(Site(200))
    assert stopped.value.refused
    assert shown("close", "--reason", "looked at")["marker"]["says"]["reason"] == "looked at"
    leave()
    assert shown("open")["marker"]["says"] is None and not door.marker().exists()
    door.ask(Site(200))


def test_a_record_that_is_there_is_not_written_over(clock):
    door.marker().parent.mkdir(parents=True)
    door.marker().write_text('{"at": "x", "reason": "five failures"}')
    door._told(555, False)
    assert json.loads(door.marker().read_text())["reason"] == "five failures"


# -- who goes through it -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("status", [403, 429, 555])
@pytest.mark.parametrize("url", ["http://www.cninfo.com.cn/x", "https://static.cninfo.com.cn/x"])
def test_the_shared_client_asks_a_refusing_cninfo_once(monkeypatch, status, url):
    """Before, it asked up to five times after a 429 or a 555."""
    site, client = Site(status), HttpClient(max_attempts=5)
    monkeypatch.setattr(client._session, "request", site)
    with pytest.raises(door.Refused):
        client.get(url)
    with pytest.raises(door.NotNow):
        client.post(url, {})
    assert site.asked == 1


def test_the_shared_client_still_tries_again_after_other_trouble(monkeypatch):
    monkeypatch.setattr("quantagent.data.ashare.http.time.sleep", lambda seconds: None)
    client = HttpClient(max_attempts=3)
    monkeypatch.setattr(client._session, "request", Site(502, requests.ConnectionError("reset"), 200))
    outcome = client.get("http://www.cninfo.com.cn/x")
    assert outcome.ok and outcome.attempts == 3 and sum(v["other"] for v in state()["days"].values()) == 3
    monkeypatch.setattr(client._session, "request", Site(200))
    client.get("https://quotes.sina.cn/x")
    assert sum(v["other"] for v in state()["days"].values()) == 3


def test_a_refused_window_is_no_empty_window(monkeypatch):
    client = HttpClient()
    monkeypatch.setattr(client._session, "request", Site(555))
    with pytest.raises(HostRefused):
        CninfoDisclosureSource(client).query_window(start="2026-12-01", end="2026-12-31")


def test_the_crawler_takes_no_proxy_round_a_refusal():
    """It changes its proxy after a 403 and asks again: round the refusal."""
    asked = []

    def transport(url, headers, timeout, proxy):
        asked.append(proxy)
        return HttpResponse(url=url, status_code=403, body="", headers={})

    crawler = CrawlerHttpClient(CrawlerConfig(), transport=transport, robots_policy=SimpleNamespace(allowed=lambda url: True))
    with pytest.raises(door.Refused):
        crawler.fetch("http://www.cninfo.com.cn/new/disclosure/")
    assert asked == [None]


@pytest.fixture
def elsewhere(monkeypatch):
    """cninfo answers every address with 302; the list holds what was sent, whatever the client."""
    sent = []

    def by_requests(self, request, **_):
        sent.append(request.url)
        answer = response(302, b"busy")
        answer.request, answer.url, answer.connection = request, request.url, self
        answer.headers["Location"] = "https://www.cninfo.com.cn/busy"
        return answer

    def by_urllib(self, request):
        sent.append(request.full_url)
        headers = email.message.Message()
        headers["Location"] = "http://www.cninfo.com.cn/busy"
        answer = urllib.response.addinfourl(io.BytesIO(b"busy"), headers, request.full_url, 302)
        answer.msg = "Found"
        return answer

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", by_requests)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", by_urllib)
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", by_urllib)
    return sent


PAGE = "http://static.cninfo.com.cn/finalpage/a.PDF"
SENDERS = {
    "shared client": lambda: HttpClient().get(PAGE),
    "crawler": lambda: CrawlerHttpClient(CrawlerConfig(), robots_policy=SimpleNamespace(allowed=lambda url: True)).fetch(PAGE),
    "reports": lambda: filing_store._download("finalpage/a.PDF"),
    "holder pages": lambda: holder_pages.download(requests.Session(), "finalpage/a.PDF"),
    "morning chain": lambda: st30.ask(requests.get, PAGE),
    "quality figures": lambda: quality.cninfo(requests.get, PAGE),
    "notice index": lambda: notice_index.OneTry(requests.Session(), per_second=1.0, marker=door.folder() / "x", gate=lambda: None).call("GET", PAGE, "x"),
}


@pytest.mark.parametrize("sender", SENDERS)
def test_a_redirect_is_told_and_not_followed(elsewhere, monkeypatch, sender):
    """requests and urllib follow by themselves: six requests were sent where three were counted."""
    monkeypatch.setattr(quality, "tokyo_time", lambda: pd.Timestamp("2026-12-26 10:00", tz="Asia/Tokyo"))
    try:
        outcome = SENDERS[sender]()
        assert outcome.status_code == 302 and not getattr(outcome, "ok", False)
    except Exception as told:  # noqa: BLE001 - each program has its own
        assert "302" in str(told)
    assert elsewhere == [PAGE] and sum(v["other"] for v in state()["days"].values()) == 1


@pytest.mark.parametrize("status", [302, 404])
def test_only_a_document_ends_a_refusal(clock, as_morning, status):
    as_morning(True)
    with pytest.raises(door.Refused):
        door.ask(Site(555))
    clock.until(31, 6)
    door.ask(Site(status))
    assert state()["refused"]["status"] == 555
    door.ask(Site(200))
    assert state()["refused"] is None


def test_threads_of_one_process_share_the_door_too():
    site = Site(200)
    workers = [threading.Thread(target=door.ask, args=(site,)) for _ in range(20)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sum(v["other"] for v in state()["days"].values()) == site.asked == 20


def test_every_worktree_uses_the_one_state_of_the_machine(monkeypatch, tmp_path):
    for name in ("QUANTAGENT_HOME", "QUANTAGENT_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(door, "MACHINE", tmp_path)
    assert REAL_FOLDER() == tmp_path / "u0"
    monkeypatch.setenv("QUANTAGENT_DATA_ROOT", str(tmp_path / "other"))
    assert REAL_FOLDER() == tmp_path / "other/u0"


def test_the_limits_are_those_that_were_agreed():
    """Measured needs, docs/DATA.md; whoever changes one changes the sentence there as well."""
    assert door.LIMITS == {"morning": 1000, "other": 2500}
    told = (REPO / "docs/DATA.md").read_text(encoding="utf-8")
    assert "晨链 1,000 次" in told and "其余程序合计 2,500 次" in told


@pytest.mark.parametrize("closed_by", ["refusal", "limit"])
def test_the_announcement_crawl_stops_at_a_closed_door(monkeypatch, tmp_path, closed_by):
    """Otherwise every month and category after it is one more failure, and the run ends as if it had asked for all."""
    site = Site(555 if closed_by == "refusal" else 200)
    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **k: site())
    monkeypatch.setattr(door, "LIMITS", {"morning": 0, "other": 1})
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "crawl-announcements", "--start", "2026-01-01", "--end", "2026-06-30"])
    monkeypatch.setattr(crawl, "paused_reason", lambda now: None)
    monkeypatch.setattr(crawl, "_announcement_window", lambda source, *job: source.client.get("https://www.cninfo.com.cn/x"))
    with pytest.raises(SystemExit, match="HTTP 555" if closed_by == "refusal" else "used up"):
        crawl.main()
    assert site.asked == 1


def test_a_download_of_reports_ends_at_the_limit_without_a_marker_for_a_person(monkeypatch, tmp_path):
    (tmp_path / "_raw").mkdir()
    monkeypatch.setattr(build, "paused_reason", lambda *a, **k: None)
    monkeypatch.setattr(door, "LIMITS", {"morning": 0, "other": 1})
    site = Site(404)
    monkeypatch.setattr("requests.get", site)
    args = SimpleNamespace(root=tmp_path, threads=1, workers=1, stop_at=dt.time(5, 45))
    with pytest.raises(SystemExit, match="what has arrived is stored.*used up"):
        build.guarded_fetch(args, [(str(i), f"{i}.PDF", "annual") for i in range(5)], tmp_path / "_raw/filings.sqlite")
    assert site.asked == 1 and not (tmp_path / "_raw/HOST_REFUSED.json").exists()
    assert filing_store.check_store(tmp_path / "_raw/filings.sqlite") == {"stored": 0, "with_error": 1}


def test_the_notice_index_ends_with_75_at_the_limit(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(door, "LIMITS", {"morning": 0, "other": 0})
    monkeypatch.setattr(notice_index, "quiet_reason", lambda now: None)
    ended = notice_index.main(["fetch", "--allow-network", "--root", str(tmp_path), "--start", "2012-01-01", "--end", "2012-01-31",
                               "--refusal-marker", str(tmp_path / "m")])
    assert ended == 75 and "STOPPED today's 0 requests" in capsys.readouterr().out and not (tmp_path / "m").exists()


#: files that name a host of cninfo and send it nothing themselves
NAMES_ONLY = {
    "src/quantagent/data/ingestion/source_registry.py": "the list of sources",
    "src/quantagent/data/ashare/notice_index.py": "where a row came from",
    "src/quantagent/data/ashare/cninfo_halts.py": "the address, asked by scripts/u0_cninfo_halts.py",
    "src/quantagent/data/ashare/fundamental_sources.py": "asks through HttpClient",
}
#: direct requests in files that speak of cninfo: none goes to it
ELSEWHERE = {
    ("src/quantagent/data/ashare/http.py", "_send"): "behind the door for cninfo's hosts",
    ("src/quantagent/data/crawler/http_client.py", "_request_once"): "behind the door for cninfo's hosts",
    ("scripts/u0_st_announcements.py", "_sse_get"): "Shanghai's exchange",
    ("scripts/u0_quality_features.py", "fetch"): "huggingface.co",
    ("scripts/u0_quality_features.py", "filings"): "Eastmoney's archive",
    ("scripts/u0_second_source.py", "_open"): "GitHub",
    ("scripts/hybrid_later_tables.py", "evening_flows"): "no request: a dictionary called sessions",
    ("scripts/hybrid_later_tables.py", "answers_of_earlier_evenings"): "no request: a dictionary called sessions",
    ("scripts/hybrid_later_tables.py", "_counted"): "no request: a dictionary called session",
}
#: cninfo through the package akshare: no pace, no count, no answer to a refusal of ours
THROUGH_AKSHARE = {
    ("src/quantagent/concept/announcements.py", "_titles_cninfo"): "the 17:30 job, which has stopped before the network since 2026-07-02; "
                                                                   "it must pass the door before it is repaired (docs/ROADMAP.md, P2-6)",
}
SENDS = {"get", "post", "put", "head", "request", "send", "open", "stream", "urlopen", "urlretrieve"}
CLIENTS = ("requests", "httpx", "aiohttp", "urllib", "akshare")
COMMANDS = {"curl", "wget"}


def sends(source: str) -> tuple[set[str], set[str]]:
    """The functions that send a request themselves, and those that ask cninfo through akshare. Names are followed
    within the file: what was imported from a client, under whatever name, and what was made by its Session or Client."""
    tree, named = ast.parse(source), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            named |= {one.asname or one.name.split(".")[0]: one.name if one.asname else one.name.split(".")[0]
                      for one in node.names if one.name.split(".")[0] in CLIENTS}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in CLIENTS:
            named |= {one.asname or one.name: f"{node.module}.{one.name}" for one in node.names}

    def full(node) -> str:
        """``rq.Session().get`` as ``requests.Session().get``."""
        first, dot, rest = ast.unparse(node).partition(".")
        first, bracket, more = first.partition("(")
        return named.get(first, first) + bracket + more + dot + rest

    makes = ("Session(", "Client(", "build_opener(")
    for node in ast.walk(tree):
        made = [(node.value, node.targets[0])] if isinstance(node, ast.Assign) else \
            [(one.context_expr, one.optional_vars) for one in node.items if one.optional_vars] if isinstance(node, (ast.With, ast.AsyncWith)) else []
        for value, name in made:
            if isinstance(name, ast.Name) and full(value).startswith(CLIENTS) and any(word in full(value) for word in makes):
                named[name.id] = "requests"
    direct, akshare = set(), set()

    def walk(node, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            name, _, last = full(node.func).rpartition(".")
            holder = name.lower().rpartition(".")[2]
            if last == "urlopen" or last in SENDS and (name.startswith(CLIENTS) and "headers" not in name or any(x in holder for x in ("requests", "session", "httpx", "opener", "urllib"))):
                direct.add(function)
            words = {word for inner in ast.walk(node) if isinstance(inner, ast.Constant) and isinstance(inner.value, str) for word in inner.value.split()[:1]}
            if "subprocess" in name and words & COMMANDS:
                direct.add(function)
            if last.endswith("_cninfo") and name or last == "getattr" and named.get(ast.unparse(node.args[0])) == "akshare":
                akshare.add(function)
        for child in ast.iter_child_nodes(node):
            walk(child, function)

    walk(tree, "")
    return direct, akshare


def test_no_program_asks_cninfo_beside_the_door():
    naming, direct, akshare = set(), set(), set()
    for path in (p for folder in ("src", "scripts", "services") for p in (REPO / folder).rglob("*")):
        if path.suffix not in (".py", ".sh", ".js", ".ts", ".json", ".yml", ".yaml") or "__pycache__" in path.parts:
            continue
        text, name = path.read_text(encoding="utf-8"), path.relative_to(REPO).as_posix()
        if "cninfo.com.cn" in text and "cninfo_door" not in text:
            naming.add(name)
        if path.suffix == ".py" and "cninfo" in text.lower():
            sent, through = sends(text)
            direct |= {(name, function) for function in sent}
            akshare |= {(name, function) for function in through}
    assert naming == set(NAMES_ONLY), "a program names cninfo and does not use quantagent.data.ashare.cninfo_door"
    assert direct == set(ELSEWHERE), "send it with cninfo_door.ask(requests.get, url, ...), not with requests.get(url, ...)"
    assert akshare == set(THROUGH_AKSHARE)


@pytest.mark.parametrize("program", [
    "import requests\ndef f():\n    requests.get(URL)",
    "def f(self):\n    return self.session.request('GET', URL)",
    "from requests import get\ndef f():\n    get(URL)",
    "from requests import post as ask\ndef f():\n    ask(URL)",
    "import requests as rq\ndef f():\n    rq.get(URL)",
    "import requests\ndef f():\n    s = requests.Session()\n    s.get(URL)",
    "import requests\ndef f():\n    with requests.Session() as http:\n        http.get(URL)",
    "import requests\ndef f():\n    requests.Session().get(URL)",
    "import requests\ndef f():\n    requests.api.request('GET', URL)",
    "import httpx\ndef f():\n    client = httpx.Client()\n    client.get(URL)",
    "import urllib.request\ndef f():\n    return urllib.request.urlopen(URL)",
    "from urllib.request import urlopen as u\ndef f():\n    return u(URL)",
    "import subprocess\ndef f():\n    subprocess.run(['curl', '-s', URL])",
    "import subprocess\ndef f():\n    subprocess.run('curl -s x', shell=True)"])
def test_the_walk_sees_a_program_that_goes_past_the_door(program):
    assert sends(program)[0] == {"f"}


@pytest.mark.parametrize("program", [
    "def f():\n    ak.stock_profile_cninfo(symbol='1')", "from akshare import stock_profile_cninfo as s\ndef f():\n    s('1')",
    "import akshare as ak\ndef f():\n    getattr(ak, 'stock_profile_cninfo')()"])
def test_the_walk_sees_akshare(program):
    assert sends(program)[1] == {"f"}


def test_the_walk_lets_the_door_and_dictionaries_pass():
    assert sends("import requests\ndef f():\n    cninfo_door.ask(requests.get, URL)\n    session.headers.get('x')\n    {}.get('requests')") == (set(), set())
