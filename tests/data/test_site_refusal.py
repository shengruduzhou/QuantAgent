"""cninfo answered HTTP 555 to this machine from 2026-12-30 to 2027-01-02. The 06:00 chain asked it twenty times a morning;
a refusal is now asked about once, by every program of that chain, and the log says how each refresh ended."""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import u0_st_announcements as st30  # noqa: E402
import u0_st_forward as st31  # noqa: E402

from services.quant_api.services import operations_health  # noqa: E402
from tests.data.test_fresh_health_record import _supervise  # noqa: E402


class Site:
    """Answers with the given statuses, the last one for ever, and counts the questions."""

    def __init__(self, *statuses, body=None):
        self.statuses, self.body, self.asked = list(statuses), body or {"totalAnnouncement": 0, "announcements": []}, []

    def __call__(self, url, **kwargs):
        self.asked.append(url)
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if isinstance(status, Exception):
            raise status
        answer = requests.Response()
        answer.status_code, answer.url, answer._content = status, url, json.dumps(self.body).encode()
        return answer


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(st30.time, "sleep", lambda seconds: None)


@pytest.mark.parametrize("status", [403, 429, 555])
def test_a_refusal_is_asked_about_once(monkeypatch, status):
    site = Site(status)
    monkeypatch.setattr(st30.requests, "post", site)
    # the workstation's page reads these words in the log
    with pytest.raises(st30.SiteRefused, match=rf"cninfo .*HTTPError: {status} for {st30.QUERY_URL}$"):
        st30._post({}, 1.0)
    assert len(site.asked) == 1


@pytest.mark.parametrize("trouble", [500, 502, requests.ConnectionError("reset"), requests.Timeout("slow")])
def test_other_trouble_is_asked_about_again(monkeypatch, trouble):
    site = Site(trouble)
    monkeypatch.setattr(st30.requests, "post", site)
    with pytest.raises(RuntimeError, match="after 4 attempts") as raised:
        st30._post({}, 1.0)
    assert len(site.asked) == 4 and not isinstance(raised.value, st30.SiteRefused)
    site = Site(trouble, 200)
    monkeypatch.setattr(st30.requests, "post", site)
    assert st30._post({}, 1.0)["totalAnnouncement"] == 0 and len(site.asked) == 2


def test_a_refused_crawl_ends_at_the_first_answer_and_records_nothing(monkeypatch, tmp_path, capsys):
    site = Site(200, 555)
    monkeypatch.setattr(st30.requests, "post", site)
    monkeypatch.setattr(sys, "argv", ["x", "crawl", "--cache", str(tmp_path), "--start", "2026-11-01",
                                      "--bj-start", "2026-11-01", "--end", "2026-12-31"])
    assert st30.main() == st30.REFUSED_EXIT == 77
    assert len(site.asked) == 2 and "HTTPError: 555" in capsys.readouterr().err
    assert [p.name for p in sorted((tmp_path / "query").glob("*.done.json"))] == ["sh_202611.done.json"]


def test_a_refused_document_is_not_recorded_as_a_document_without_text(monkeypatch, tmp_path):
    """A recorded failure is never asked again: right for a 404, wrong for a refusal."""
    rows = [{"announcementId": str(i), "secCode": "600000", "secName": "x", "announcementTime": 1_700_000_000_000,
             "announcementTitle": "关于公司股票被实施退市风险警示的公告", "adjunctUrl": f"{i}.PDF", "adjunctType": "PDF",
             "orgId": "o"} for i in range(3)]
    (tmp_path / "query").mkdir()
    (tmp_path / "query/sh_202311_p1.json").write_text(json.dumps({"announcements": rows}))
    site = Site(404, 555)
    monkeypatch.setattr(st30.requests, "get", site)
    monkeypatch.setattr(sys, "argv", ["x", "pdf", "--cache", str(tmp_path)])
    assert st30.main() == 77 and len(site.asked) == 2
    records = [json.loads(p.read_text()) for p in (tmp_path / "pdf_text").glob("*.json")]
    assert len(records) == 1 and "404" in records[0]["error"]


def test_a_document_that_was_not_asked_for_is_not_recorded(monkeypatch, tmp_path, capsys):
    """The day's limit, or a redirect: a record would say "without text", and the notice would never be asked for again."""
    rows = [{"announcementId": str(i), "secCode": "600000", "secName": "x", "announcementTime": 1_700_000_000_000,
             "announcementTitle": "关于公司股票被实施退市风险警示的公告", "adjunctUrl": f"{i}.PDF", "adjunctType": "HTML",
             "orgId": "o"} for i in range(3)]
    (tmp_path / "query").mkdir()
    (tmp_path / "query/sh_202311_p1.json").write_text(json.dumps({"announcements": rows}))
    monkeypatch.setattr(sys, "argv", ["x", "pdf", "--cache", str(tmp_path)])
    monkeypatch.setattr(st30.cninfo_door, "LIMITS", {"morning": 0, "other": 1})
    site = Site(200)
    monkeypatch.setattr(st30.requests, "get", site)
    assert st30.main() == st30.NOT_NOW_EXIT == 75 and len(site.asked) == 1 and "used up" in capsys.readouterr().err
    monkeypatch.setattr(st30.cninfo_door, "LIMITS", {"morning": 0, "other": 9})
    monkeypatch.setattr(st30.requests, "get", Site(302))
    with pytest.raises(st30.cninfo_door.Redirected, match=rf"notice 1 at {st30.STATIC_URL}1.PDF: HTTP 302"):      # the log has to say which
        st30.main()
    assert len(list((tmp_path / "pdf_text").glob("*.json"))) == 1
    for number in (1, 2):                                  # what OPERATIONS tells a person to write
        (tmp_path / f"pdf_text/{number}.json").write_text(json.dumps({"announcementId": str(number), "error": "HTTP 302, looked at"}))
    assert st30.main() == 0


def _companies(monkeypatch, tmp_path, count=4):
    monkeypatch.setattr(st31, "CACHE", tmp_path)
    monkeypatch.setattr(st31, "_calendar", lambda: None)
    import pandas as pd

    day = pd.Timestamp("2026-12-29")
    monkeypatch.setattr(st31, "_company_targets", lambda mode, calendar: [
        ("prod", f"60000{i}.SH", day, day) for i in range(count)])
    monkeypatch.setattr(sys, "argv", ["x", "company-names", "--mode", "production"])


def test_the_name_lists_stop_at_the_first_refusal(monkeypatch, tmp_path, capsys):
    _companies(monkeypatch, tmp_path)
    monkeypatch.setattr(st31, "_org_ids", lambda: {f"60000{i}": "o" for i in range(4)})
    site = Site(200, 555)
    monkeypatch.setattr(st30.requests, "post", site)
    assert st31.main() == 77 and len(site.asked) == 2 and "HTTPError: 555" in capsys.readouterr().err
    assert [p.name for p in (tmp_path / "company_names/prod").glob("*.json")] == ["600000.SH.json"]


def test_the_name_lists_stop_at_the_limit_of_the_day(monkeypatch, tmp_path, capsys):
    _companies(monkeypatch, tmp_path)
    monkeypatch.setattr(st31, "_org_ids", lambda: {f"60000{i}": "o" for i in range(4)})
    monkeypatch.setattr(st30.cninfo_door, "LIMITS", {"morning": 0, "other": 1})
    site = Site(200)
    monkeypatch.setattr(st30.requests, "post", site)
    assert st31.main() == 75 and len(site.asked) == 1
    said = capsys.readouterr()
    assert "used up" in said.err and "used up" not in said.out       # once, and not as the failure of each company


def test_a_refused_list_of_companies_keeps_the_old_one(monkeypatch, tmp_path):
    _companies(monkeypatch, tmp_path)
    folder = tmp_path / "cninfo_stock_lists"
    folder.mkdir()
    first = folder / st31.STOCK_LISTS[0]
    first.write_text('{"stockList": []}')
    os.utime(first, (0, 0))
    site = Site(403)
    monkeypatch.setattr(requests, "get", site)
    assert st31.main() == 77 and len(site.asked) == 1 and first.read_text() == '{"stockList": []}'


def _refresh(tmp_path, python: str):
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/u0_st_register_refresh.sh"
    script.write_text((SCRIPTS / "u0_st_register_refresh.sh").read_text())
    stub = tmp_path / "python"
    stub.write_text("#!/bin/bash\n" + python)
    stub.chmod(0o755)
    return ["bash", str(script)], {"PATH": os.environ["PATH"], "PY": str(stub)}


@pytest.mark.parametrize(("step", "code", "ends_with"), [
    ("crawl", 77, 77), ("keyword-crawl", 77, 77), ("pdf", 77, 77), ("crawl", 1, 75), ("pdf", 3, 75),
    ("refresh-szse", 1, 75), ("build", 3, 3), ("company-names", 77, 0), ("nothing", 1, 0)])
def test_the_log_says_how_every_refresh_ended(tmp_path, step, code, ends_with):
    command, env = _refresh(tmp_path, f'case " $* " in *" {step} "*) exit {code} ;; esac\n')
    done = subprocess.run(command, env=env, timeout=60, check=False, capture_output=True, text=True)
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == ends_with
    assert last.startswith("=== ST register refresh end " if ends_with == 0 else "=== ST register refresh stopped ")
    assert done.stdout.count("=== ST register refresh ") == 2
    assert ends_with == 0 or last.endswith(f" rc={ends_with} ===")


@pytest.mark.parametrize(("step", "code", "answers", "asked"), [
    ("crawl", 77, 0, ["refresh-szse --alone"]), ("crawl", 1, 0, ["refresh-szse --alone"]),
    ("pdf", 77, 1, ["refresh-szse --alone"]), ("nothing", 0, 0, ["refresh-szse --cache"])])
def test_an_attempt_that_ends_at_cninfo_still_asks_shenzhen_once(tmp_path, step, code, answers, asked):
    """cninfo's refusal is not the exchange's (ENG_ST36 §3.3); the exit code stays cninfo's."""
    command, env = _refresh(tmp_path, f'echo "$2 $3" >> {tmp_path}/asked\n'
                                      f'case " $* " in *" refresh-szse "*) exit {answers} ;; *" {step} "*) exit {code} ;; esac\n')
    done = subprocess.run(command, env=env, timeout=60, check=False, capture_output=True, text=True)
    assert [line for line in (tmp_path / "asked").read_text().splitlines() if "szse" in line] == asked
    assert done.returncode == {77: 77, 1: 75, 0: 0}[code]
    assert ("WARN: the Shenzhen register was not read either" in done.stdout) == bool(answers)


def test_the_question_to_shenzhen_has_five_minutes_and_ends_with_the_attempt(tmp_path):
    """A silent exchange must not use up the morning; without --foreground the download would outlive the script."""
    command, env = _refresh(tmp_path, 'case " $* " in *" crawl "*) exit 77 ;; esac\n')
    (tmp_path / "bin").mkdir()
    cap = tmp_path / "bin/timeout"
    cap.write_text(f'#!/bin/bash\necho "$*" >> {tmp_path}/capped\nexit 124\n')
    cap.chmod(0o755)
    done = subprocess.run(command, env=env | {"PATH": f"{tmp_path}/bin:{env['PATH']}"}, timeout=60, check=False,
                          capture_output=True, text=True)
    capped, = (tmp_path / "capped").read_text().splitlines()
    assert capped.startswith("--foreground 300 ") and " refresh-szse --alone " in capped
    assert done.returncode == 77 and "WARN: the Shenzhen register was not read either" in done.stdout


def test_an_attempt_ended_from_outside_is_on_record_too(tmp_path):
    command, env = _refresh(tmp_path, 'case "$*" in *crawl*) echo asking; sleep 30 ;; esac\n')
    with (tmp_path / "log").open("w") as log:
        running = subprocess.Popen(command, env=env, stdout=log, start_new_session=True)
        until = time.monotonic() + 30
        while "asking" not in (tmp_path / "log").read_text() and time.monotonic() < until:
            select.select([], [], [], 0.05)                # time.sleep is switched off in this file
        os.killpg(running.pid, signal.SIGTERM)             # `timeout` ends the whole group
        assert running.wait(timeout=20) == 143
    assert (tmp_path / "log").read_text().strip().splitlines()[-1].endswith(" rc=143 ===")


def test_the_morning_chain_does_not_ask_a_refusing_site_again(tmp_path):
    done, log, calls = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", "echo x >> refreshes\nexit 77\n",
                                  ST_RETRY_WAIT="0", ST_DEADLINE="2200", BACKUP_OFF="0")
    assert done.returncode == 0 and (tmp_path / "refreshes").read_text().split() == ["x"]
    assert "FAILED rc=77" in log and "asking again" not in log and "backup allowed" not in log
    # the exchanges are still read, and the catch-up still decides on its own evidence
    assert [c.split()[1] for c in calls if "u0_pit_intervals" in c] == ["calendar", "delistings", "halts"]


def test_the_stand_in_answers_like_the_real_client():
    answer = st30.ask(Site(200), "http://x")
    assert isinstance(answer, requests.Response) and answer.json()["announcements"] == []
    with pytest.raises(requests.HTTPError):
        st30.ask(Site(404), "http://x")


def test_a_second_run_of_the_day_ends_with_the_same_code_and_asks_nothing(monkeypatch, tmp_path, capsys):
    site = Site(555)
    monkeypatch.setattr(st30.requests, "post", site)
    monkeypatch.setattr(sys, "argv", ["x", "crawl", "--cache", str(tmp_path), "--start", "2026-12-01", "--end", "2026-12-31"])
    monkeypatch.setenv("CNINFO_CALLER", "morning")
    assert [st30.main(), st30.main()] == [77, 77] and len(site.asked) == 1
    said = [line for line in capsys.readouterr().err.splitlines() if "begins anew" not in line]      # the door's first state
    assert len(said) == 2 and all(operations_health._REFUSAL.search(line) for line in said)      # the workstation counts both


def test_the_limit_of_the_day_is_no_refusal(monkeypatch, tmp_path, capsys):
    """77 would tell the workstation that the site refused; 75 is "not now"."""
    site = Site(200)
    monkeypatch.setattr(st30.requests, "post", site)
    monkeypatch.setattr(st30.cninfo_door, "LIMITS", {"morning": 2, "other": 0})
    monkeypatch.setattr(sys, "argv", ["x", "crawl", "--cache", str(tmp_path), "--start", "2026-12-01", "--end", "2026-12-31"])
    monkeypatch.setenv("CNINFO_CALLER", "morning")
    assert st30.main() == 75 and len(site.asked) == 2
    said = capsys.readouterr().err
    assert "2 requests to cninfo are used up" in said and not operations_health._REFUSAL.search(said)


def test_the_morning_refresh_says_that_it_is_the_morning_chain(tmp_path):
    command, env = _refresh(tmp_path, 'echo "$2 as $CNINFO_CALLER"\n')
    done = subprocess.run(command, env=env, timeout=60, check=True, capture_output=True, text=True)
    asks = [line for line in done.stdout.splitlines() if line.split(" ")[0] in ("crawl", "keyword-crawl", "pdf", "company-names")]
    assert asks == [f"{step} as morning" for step in ("crawl", "keyword-crawl", "pdf", "company-names")]
