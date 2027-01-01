"""cninfo has refused this machine since 2026-12-30, after two days in which several programs, each pacing itself
alone, sent it 158,000 requests. Every request now passes one door. Nothing here touches the network."""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from quantagent.data.ashare import cninfo_door as door
from quantagent.data.ashare.fetch_window import JST, HostRefused
from quantagent.data.ashare.fundamental_sources import CninfoDisclosureSource
from quantagent.data.ashare.http import HttpClient
from quantagent.data.crawler.config import CrawlerConfig
from quantagent.data.crawler.http_client import CrawlerHttpClient, HttpResponse

REPO = Path(__file__).resolve().parents[2]
REAL_FOLDER = door.folder                      # conftest gives every test a folder of its own
MORNING = dt.datetime(2026, 12, 30, 6, 0, tzinfo=JST)


def response(status: int, body: bytes = b"{}") -> requests.Response:
    answer = requests.Response()
    answer.status_code, answer._content = status, body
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
        with pytest.raises(door.NotNow, match="another request is finding out"):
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
    assert "finding out" in door.why_not()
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
