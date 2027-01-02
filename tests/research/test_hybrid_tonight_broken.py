"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: files of its own that are broken, a calendar that cannot be read, and everything else that it does not know. The closing capture comes first all the same."""
from __future__ import annotations

import json
import os

import pandas as pd
import pytest

pytest.importorskip("torch")

from hybrid_tonight_world import english, LIST_DAY, QUIET, tonight, world  # noqa: E402, F401

COUNTS, REFUSED, TIMES, RUNNING, STEP = f"counts/{LIST_DAY}.json", "refused.json", "times.json", "running/day_1.json", f"{LIST_DAY}/steps/ask_1.json"


def broken(world, name: str, text: str) -> None:
    (world.work / name).parent.mkdir(parents=True, exist_ok=True)
    (world.work / name).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("text", ["", "{half", "[]", '{"a": {"b": "c"}}', "\0" * 64])
@pytest.mark.parametrize("name", [RUNNING, TIMES, STEP])
def test_a_broken_file_of_its_own_stops_nothing(world, name, text):
    """As a power cut may leave one. What it said is done or measured again."""
    if name == STEP and not text:
        world.run()                                        # also of an evening that is done: the ledger says the rest
        (world.at / "calls.jsonl").unlink()
    broken(world, name, text)
    seen = world.watch()
    code = world.run()
    assert code == 0 and world.status["state"] == "listed" and world.steps == ([] if name == STEP and not text else QUIET)
    if name != STEP or text:
        assert f"The file {name} of this command was broken and has been moved to aside" in english(world.status)
        assert [path.name.split("_", 1)[1] for path in (world.work / "aside").iterdir()] == [name.rsplit("/", 1)[-1]]
    if name == RUNNING:
        assert all("whether a program of an earlier start still lives can no longer be looked up" in english(one) for one in seen)


@pytest.mark.parametrize("text", ["", "{half", '{"www.szse.cn": {"step": "register"}}', "null"])
def test_nobody_knows_who_has_refused(world, text):
    """Then everybody has, until the morning; but the closing prices are taken."""
    broken(world, REFUSED, text)
    world.write(world.work / TIMES, {step: {"2026-12-31": much} for step, much in {"day": 900, "inputs": 1700, "ask": 60, "list": 300, "again": 300, "minutes": 3600}.items()})
    world.plan(minutes=[{"minutes": 5}])
    seen = world.watch()
    world.run()
    assert world.calls[0]["at"].startswith("2027-01-07T16:30") and {at for step in set(world.steps) - {"capture"} for at in world.at_hour(step)} and all(one["at"] >= "2027-01-08T07:30" for one in world.calls[1:])
    assert any("Nobody knows which sites have refused this computer, so none is asked before 07:30 on 01-08." in english(one) for one in seen)
    before = len(world.calls)
    world.run()
    assert [one for one in world.calls[before:] if one["at"] < "2027-01-08T07:30"] == []


@pytest.mark.parametrize("text", ["", "{half", '{"www.szse.cn": "three"}'])
def test_nobody_knows_how_often_somebody_was_asked(world, text):
    """Then as often as it may be; but the closing prices are taken."""
    broken(world, COUNTS, text)
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] and "Nobody knows how often www.szse.cn was asked tonight, so it is not asked again." in english(world.status)


def test_an_empty_file_of_every_kind_at_once(world):
    for name in (COUNTS, REFUSED, TIMES, RUNNING):
        broken(world, name, "")
    world.run()
    assert world.steps[0] == "capture" and world.calls[0]["at"].startswith("2027-01-07T16:30") and len(list((world.work / "aside").iterdir())) >= 3


def test_a_file_is_on_the_disk_before_it_gets_its_name(tmp_path, monkeypatch):
    done, sync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda handle: (done.append(f"sync {os.path.basename(os.readlink(f'/proc/self/fd/{handle}'))}"), sync(handle)))
    monkeypatch.setattr(os, "replace", lambda a, b: (done.append("name"), replace(a, b)))
    tonight.put(tmp_path / "some/refused.json", json.dumps({}))
    assert done == ["sync .refused.json.tmp", "name", "sync some"]


# -- a calendar that cannot be read, and what the command does not know ------------------------------------------------

def calendar(world, how: str) -> None:
    path = world.data / "u0/pit/trading_calendar.parquet"
    if how == "broken":
        path.write_bytes(b"PAR1")
    elif how == "gone":
        path.unlink()
    else:
        table = pd.read_parquet(path)
        table[table["trade_date"] >= "2027-01-01"].to_parquet(path)


@pytest.mark.parametrize("how", ["broken", "gone", "cut off"])
@pytest.mark.parametrize("now, steps", [("2027-01-07T16:00:00+08:00", ["capture"]), ("2027-01-08T01:00:00+08:00", []), ("2027-01-09T17:00:00+08:00", []), ("2027-01-07T12:00:00+08:00", [])])
def test_a_calendar_that_cannot_be_read(world, how, now, steps):
    """On the afternoon of a weekday the closing prices are taken first, for it may be a session; then the status says what is wrong."""
    world.clock(now)
    calendar(world, how)
    seen = world.watch()
    for _ in range(2):
        assert world.run() == 4 and world.steps == steps and world.status["state"] == "stopped" and "The trading calendar cannot be read" in english(world.status) and "u0_pit_intervals.py calendar" in world.status["why"][0]["zh"]
    assert all("The trading calendar cannot be read" in english(one) for one in seen) and world.status["day"] in ("2027-01-06", LIST_DAY, "2027-01-08")


def test_a_closing_capture_without_a_calendar_that_does_not_end_well(world):
    calendar(world, "broken")
    world.plan(capture=[{"code": 1}, {"code": 1}, {}])
    assert world.run() == 4 and world.at_hour("capture") == ["01-07 16:30", "01-07 17:01", "01-07 17:32"] and "The trading calendar cannot be read" in english(world.status)


def test_a_table_that_the_rules_do_not_name(world):
    world.write(world.data / "u0/hybrid_evening/monthly/2027-01-06/manifest.json", {"tables": {"shares": {"complete": True, "retrieved_at": "2027-01-06T02:00:00+00:00"}, "moons": {"complete": True, "retrieved_at": "2027-01-06T02:00:00+00:00"}}})
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] and "monthly/2027-01-06 holds tables that this command does not know: moons." in english(world.status)


def test_an_error_before_the_evening_could_be_looked_at(world):
    """Here there is nobody yet who could write the status of an evening."""
    world.monkeypatch.setattr(tonight.Evening, "__init__", lambda *args: (_ for _ in ()).throw(PermissionError("/home/somebody/x is closed")))
    assert world.run() == 4 and world.status["state"] == "stopped" and world.status["day"] == LIST_DAY and "PermissionError: x is closed" in english(world.status)


def test_what_an_earlier_start_has_left_cannot_be_looked_up(world):
    """Whatever goes wrong there: the closing prices first."""
    world.write(world.work / RUNNING, {"session": 1, "started": 1, "boot": "x", "program": "hybrid_evening.py", "folders": []})
    world.monkeypatch.setattr(tonight.Evening, "end_what_was_left", lambda self, path: (_ for _ in ()).throw(OSError("no list of the processes")) if path.name == "day_1.json" else None)
    assert world.run() == 4 and world.steps == ["capture"] and "no list of the processes" in english(world.status)


def test_a_model_that_cannot_be_read(world):
    world.monkeypatch.setattr(tonight, "hash_file", lambda path: (_ for _ in ()).throw(PermissionError("closed")))
    assert world.run() == 0 and world.steps == QUIET[:5] and "cannot be read" in english(world.status)


@pytest.mark.parametrize("what", ["a kind of folder", "whether it goes on", "a flow table", "a word about a flow table", "a verdict", "a verdict of a try", "a code"])
def test_what_it_does_not_know_is_a_refusal_with_its_reason(world, what):
    """Never taken for the nearest thing that it does know. Only a code in a file of its own means that the file is broken, and that the step is done again."""
    chain, flows = world.data / "u0/hybrid_evening", world.data / f"u0/flows/evenings/{LIST_DAY}/{LIST_DAY}_status_220500.json"
    if what == "a kind of folder":
        world.write(chain / "2027-01-07_x/manifest.json", {"kind": "sketch", "day": LIST_DAY})
    elif what == "whether it goes on":
        about = json.loads((chain / "base_2027-01-06/manifest.json").read_text())
        world.write(chain / "base_2027-01-06/manifest.json", {**about, "the next evening can stand on it": "perhaps"})
    elif what.endswith("a flow table"):
        said = {"settled": "nearly"} if "word" in what else {"settled": True}
        world.write(flows, {"retrieved_at": "2027-01-07T22:05:00+08:00", "tables": {"margin" if "word" in what else "moons": said}})
    elif "verdict" in what:
        ledger = tonight.TrialLedger(world.book / "ledger.jsonl")
        ledger.record_trial(tonight.lists.TRIES if "try" in what else tonight.lists.FAMILY, "x", "list", "abc", "def", {"signal": LIST_DAY}, {"sha256": {}}, "PERHAPS", trials=0)
    else:
        world.write(world.work / STEP, {"step": "ask", "code": 9, "began": "2027-01-07T23:00:00+08:00", "ended": "2027-01-07T23:01:00+08:00"})
    code = world.run()
    if what == "a code":
        assert code == 0 and world.steps == QUIET and f"The file {STEP} of this command was broken" in english(world.status)
        return
    assert code == 4 and world.status["state"] == "stopped" and world.steps[0] == "capture" and "list" not in world.steps
    assert any(x in english(world.status) for x in ("does not know", "PERHAPS"))


@pytest.mark.parametrize("first", [[{}], [{"code": 1, "words": "KeyError"}, {}], [{"lines": ["qt.gtimg.cn: 503 Server Error"], "code": 4}, {"code": 137}, {}]])
@pytest.mark.parametrize("closed", ["paper/hybrid_evening", f"data/u0/hybrid_evening/tonight/{LIST_DAY}", "data/u0/hybrid_evening/tonight", "data/u0/hybrid_evening", "the logs", "the running programs"])
def test_what_cannot_be_written_does_not_keep_the_closing_prices_back(world, closed, first, capsys):
    """Status, log, counts, who has refused, the running programs, the lock: this start remembers them, tries the capture as often as ever, and stops afterwards, when something still cannot be written."""
    place = world.at / closed if "/" in closed else world.work / LIST_DAY / "logs" if "logs" in closed else world.work / "running"
    for path in (world.book, world.work / LIST_DAY):
        path.mkdir(parents=True, exist_ok=True)
    if "/" in closed:
        place.chmod(0o555)
    else:
        place.write_text("a file where a folder should be")
    world.plan(capture=first)
    try:
        code = world.run()
    finally:
        if "/" in closed:
            place.chmod(0o755)
    hours = ["01-07 16:30", "01-07 17:01", "01-07 17:32"][:len(first)]
    assert (world.data / f"u0/eod_snapshots/published/{LIST_DAY}/manifest.json").is_file() and world.at_hour("capture") == hours
    assert code == 4 and world.steps == ["capture"] * len(first) and "cannot be written" in capsys.readouterr().err
    place.is_file() and place.unlink()
    (world.at / "calls.jsonl").unlink()
    assert world.run() == 0 and world.status["state"] == "listed" and "capture" not in world.steps


@pytest.mark.parametrize("closed", ["status", "count"])
def test_what_can_be_written_again_is_written_when_the_closing_prices_are_there(world, closed):
    """The evening goes on, and its status says what happened."""
    real, name = tonight.put, "status.json" if closed == "status" else f"{LIST_DAY}.json"

    def full(path, text):
        if path.name == name and world.steps.count("capture") < 2:
            raise OSError(28, "No space left on device", str(path))
        real(path, text)
    world.monkeypatch.setattr(tonight, "put", full)
    world.plan(capture=[{"code": 1}, {}])
    assert world.run() == 0 and world.status["state"] == "listed" and world.at_hour("capture") == ["01-07 16:30", "01-07 17:01"]
    assert f"{name} could not be written before the closing prices were taken" in english(world.status)
    assert json.loads((world.work / COUNTS).read_text())[tonight.CAPTURE_TRIED] == 1 if closed == "count" else True


@pytest.mark.parametrize("text", ["null", "5", "[]", "{half", "", '"2027-01-07"', '{"day": null, "state": "stopped", "why": []}', '{"day": 20270107, "state": "stopped", "why": []}', '{"day": "soon", "state": null, "why": [1]}',
                                  '{"day": "zzz", "state": "stopped", "why": []}'])
def test_a_status_that_is_not_ours_is_replaced(world, text):
    world.book.mkdir(parents=True, exist_ok=True)
    (world.book / "status.json").write_text(text)
    assert world.run() == 0 and world.steps == QUIET and world.status["state"] == "listed" and world.status["day"] == LIST_DAY


@pytest.mark.parametrize("later", ["2027-01-08", "2027-01-11", "2031-01-01"])
def test_a_status_of_a_day_that_is_still_to_come_is_replaced(world, later):
    """A wrong clock has written it. It would otherwise stay until that day, whatever happens before; and a command that fails at once replaces it too."""
    wrong = {"day": later, "state": "listed", "step": None, "why": [], "next try": None, "next list day": None, "at": f"{later}T20:00:00+08:00"}
    world.write(world.book / "status.json", wrong)
    assert world.run() == 0 and world.status["day"] == LIST_DAY and world.status["state"] == "listed" and world.status["data"]
    world.write(world.book / "status.json", wrong)
    world.monkeypatch.setattr(tonight, "named_model", lambda *_: 1 / 0)
    assert world.run() == 4 and world.status["day"] == LIST_DAY and "ZeroDivisionError" in english(world.status)


def test_the_status_of_a_later_evening_is_still_left_alone(world):
    world.clock("2027-01-11T17:00:00+08:00")
    world.write(world.book / "status.json", {"day": "2027-01-11", "state": "collecting", "step": None, "why": [], "next try": None, "next list day": None, "at": "2027-01-11T17:00:00+08:00"})
    assert world.run("--day", LIST_DAY) == 75 and world.status["day"] == "2027-01-11"
    world.monkeypatch.setattr(tonight, "named_model", lambda *_: 1 / 0)
    assert world.run("--day", LIST_DAY) == 4 and world.status["day"] == "2027-01-11"


@pytest.mark.parametrize("now", ["2027-01-07T16:30:00+08:00", "2027-01-08T10:00:00+08:00"])
def test_without_a_lock_the_lock_is_what_is_said(world, now):
    """Not that a file below the same closed folder cannot be written, which comes of the same thing. After 09:15 too."""
    world.book.mkdir(parents=True, exist_ok=True)
    place = world.work.parent
    place.mkdir(parents=True, exist_ok=True)
    world.clock(now)
    place.chmod(0o555)
    try:
        assert world.run(*(["--day", LIST_DAY] if "10:00" in now else [])) == 4
    finally:
        place.chmod(0o755)
    assert world.steps == (["capture"] if "16:30" in now else []) and world.status["state"] == "stopped"
    assert world.status["why"][0]["en"].startswith("The lock tonight.lock cannot be written, so nobody knows whether another command is running") and "itself has failed" not in english(world.status)
