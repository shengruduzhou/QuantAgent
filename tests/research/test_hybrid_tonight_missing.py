"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: what is missing or due: a whole reading, minute bars, a model, a longer calendar."""
from __future__ import annotations

import hashlib
import os

import pandas as pd
import pytest

pytest.importorskip("torch")

from hybrid_tonight_world import BEFORE, ended, english, LIST_DAY, QUIET, SECRET, tonight, World, world  # noqa: E402, F401

# -- what is read whole once a month -----------------------------------------------------------------------------------

@pytest.mark.parametrize("last, words", [
    ("2026-12-28", "2026-12-28, 10 days ago; due again by 2027-02-01, in 25 days."),
    ("2026-12-10", "2026-12-10, 28 days ago; due again by 2027-01-14, in 7 days, by {how}."),
    ("2026-12-03", "2026-12-03, 35 days ago; due again by 2027-01-07, in 0 days, by {how}."),
    ("2026-12-02", "2026-12-02, 36 days ago, 1 day too long: a list carries a mark, and after 2027-02-10, in 34 days, nothing is scored, by {how}."),
    ("2026-10-29", "2026-10-29, 70 days ago, 35 days too long: a list carries a mark, and after 2027-01-07, in 0 days, nothing is scored, by {how}."),
    ("2026-10-28", "2026-10-28, 71 days ago, more than 70: nothing is scored until it is read again, by {how}.")])
def test_every_status_says_when_the_tables_were_last_read_whole(world, last, words):
    """The limits are those of rule 3. What is due is not started here."""
    about = {"shares": {"fetched up to": f"{last}T10:00:00+08:00"}, "industry": {"fetched up to": "2027-01-04T10:00:00+08:00"}, "margin": {"checked whole": f"{last}T23:00:00+08:00"}}
    world.write(world.data / f"u0/hybrid_evening/base_{BEFORE}/more.json", about)
    world.plan(more=about)
    seen = world.watch()
    assert world.run() == 0 and world.steps == QUIET
    for said in map(english, seen):
        assert "The table of share capital: last read whole on " + words.format(how="hybrid_later_tables.py monthly") in said
        assert "The margin trading: last read whole on " + words.format(how="u0_flow_tables.py margin") in said
        assert "The table of industries: last read whole on 2027-01-04, 3 days ago; due again by 2027-02-08, in 32 days." in said
    reason = pd.Timestamp(LIST_DAY) - pd.Timestamp(last)
    assert ("carries a mark" in words) is (tonight.rules.WHOLE_MARK < reason <= tonight.rules.WHOLE_STOP) and ("more than 70" in words) is (reason > tonight.rules.WHOLE_STOP)


def test_a_whole_reading_that_was_made_after_the_evening(world):
    """As when an evening that is over is rehearsed on a base that was made days later."""
    world.write(world.data / f"u0/hybrid_evening/base_{BEFORE}/more.json", {"margin": {"checked whole": "2027-01-09T12:00:00+08:00"}, "shares": {"fetched up to": "2027-01-07T12:00:00+08:00"}})
    world.plan(ask=[{"code": 9}])
    seen = world.watch()
    world.run()
    assert "The margin trading: read whole on 2027-01-09, after this evening; due again by 2027-02-13, in 37 days." in english(seen[0]) and "2027-01-07, 0 days ago" in english(seen[0])
    assert "已在 2027-01-09 整张重读，在这一晚之后，最迟 2027-02-13 再读（还有 37 天）" in "".join(x["zh"] for x in seen[0]["why"])


def test_a_newer_monthly_reading_counts_from_the_same_evening_on(world):
    world.write(world.data / f"u0/hybrid_evening/base_{BEFORE}/more.json", {"shares": {"fetched up to": "2026-11-01T10:00:00+08:00"}, "industry": {"fetched up to": "2026-11-01T10:00:00+08:00"}})
    world.write(world.data / "u0/hybrid_evening/monthly/2027-01-06/manifest.json", {"tables": {"shares": {"complete": True, "retrieved_at": "2027-01-06T02:00:00+00:00"}, "industry": {"complete": False, "why not": "not read"}}})
    world.plan(lacking={"SZ": 9})
    seen = world.watch()
    world.run()
    assert "table of share capital: last read whole on 2027-01-06, 1 day ago" in english(seen[0]) and "table of industries: last read whole on 2026-11-01, 67 days ago" in english(seen[0])


def test_what_cannot_be_read_does_not_cost_the_closing_capture(world):
    (world.data / f"u0/hybrid_evening/base_{BEFORE}/more.json").write_text("{half")
    seen = world.watch()
    world.run()
    assert world.steps[0] == "capture" and "It cannot be read when the tables were last read whole." in english(seen[0])


# -- the end of the calendar, and the model ----------------------------------------------------------------------------

def test_the_last_session_of_the_calendar(tmp_path, monkeypatch):
    """The prices and the minute bars of the day are taken, then somebody has to do something; after it, every start says so."""
    world = World(tmp_path, monkeypatch, list_day="2027-03-31", newest="2027-03-30", now="2027-03-31T16:30:00+08:00")
    for now in (None, "2027-04-01T12:00:00+08:00", "2027-04-03T17:00:00+08:00"):
        if now:
            world.clock(now)
        assert world.run() == 4 and world.steps == QUIET[:2] and world.status["state"] == "stopped" and "nobody knows when this evening is over" in english(world.status)


@pytest.mark.parametrize("refuses", [False, True])
def test_a_calendar_that_ended_days_ago(tmp_path, monkeypatch, refuses):
    """A weekday after its last session may be one: the closing prices are tried as on any, and when their own program refuses, its words are shown."""
    world = World(tmp_path, monkeypatch, list_day="2027-03-31", newest="2027-03-30", now="2027-04-05T16:30:00+08:00")
    if refuses:
        world.plan(capture=[{"code": 4, "words": "  - beyond the trading calendar (2027-03-31); extend it"}])
    assert world.run() == 4 and set(world.steps) == {"capture"} and world.status["state"] == "stopped" and world.status["day"] == "2027-04-05"
    assert "The trading calendar ended on 2027-03-31" in english(world.status) and ("beyond the trading calendar (2027-03-31); extend it" in english(world.status)) is refuses
    assert (world.data / "u0/eod_snapshots/published/2027-04-05").is_dir() is not refuses
    world.clock("2027-04-06T01:00:00+08:00")
    tries = len(world.steps)
    assert world.run() == 4 and len(world.steps) == tries and world.status["day"] == "2027-04-05"


@pytest.mark.parametrize("day, before, warns", [("2027-03-01", "2027-02-26", True), ("2027-02-26", "2027-02-25", False)])
def test_thirty_days_before_the_calendar_ends(tmp_path, monkeypatch, day, before, warns):
    world = World(tmp_path, monkeypatch, newest=before, now=f"{day}T16:30:00+08:00")
    seen = world.watch()
    assert world.run() == 0 and all(("The trading calendar ends on 2027-03-31" in english(one)) is warns for one in seen)


@pytest.mark.parametrize("what", ["nobody has named", "is not where it should be", "is not the one", "cannot be read"])
def test_without_a_model_everything_is_collected_and_the_reason_is_said_from_the_start(world, what):
    more = []
    if what == "nobody has named":
        world.name_the_model(None)
    elif what == "is not where it should be":
        more = ["--model", str(world.at / "nowhere")]
    elif what == "is not the one":
        world.write(world.at / "other/manifest.json", {"another": 1})
        more = ["--model", str(world.at / "other")]
    else:
        (world.at / "checkout/configs/hybrid_evening_model.json").unlink()
    seen = world.watch()
    assert world.run(*more) == 0 and world.steps == QUIET[:5] and world.status["state"] == "no list"
    assert all("There will be no list on a list day" in english(one) and what in english(one) for one in seen)


def test_a_model_that_is_named_in_the_evening_is_used(world):
    digest = hashlib.sha256(b"{}").hexdigest()
    world.name_the_model(None)
    real = tonight.Evening.first_reading
    world.monkeypatch.setattr(tonight.Evening, "first_reading", lambda self: (world.name_the_model(digest), real(self))[1])
    assert world.run() == 0 and world.steps == QUIET and world.status["state"] == "listed" and world.status["why"] == []


def test_the_closing_prices_come_before_everything_that_can_fail(world):
    world.write(world.at / "checkout/configs/hybrid_evening.json", {"decision": "no"})
    world.name_the_model(None)
    world.monkeypatch.setattr(tonight, "free_disk", lambda path: 2e9)
    assert world.run() == 4 and world.steps == ["capture"] and "owner" in english(world.status)


@pytest.mark.parametrize("step, code", [("capture", 4), ("capture", 73), ("register", 3), ("flows", 73), ("day", 2), ("minutes", 1)])
def test_what_may_be_tried_again_is(world, step, code):
    words = "refused: u0_flow_tables.py evening ended with 73" if step == "day" else "stock_info_sz_delist failed: ConnectTimeout: not now" if step == "register" else "not now"
    world.plan(**{step: [{"code": code, "words": words}, {}]})
    assert world.run() == 0 and world.steps == [x for one in QUIET for x in ([one, one] if one == step else [one])]


def test_a_capture_that_is_always_refused_ends_before_midnight(world):
    world.plan(capture=[{"code": 4, "words": "sixty names newly halted"}])
    assert world.run() == 4 and set(world.steps) == {"capture"} and len(world.steps) > 5
    assert (world.at / "clock").read_text() < "2027-01-08" and "newly halted" in english(world.status)


def test_minute_bars_that_never_come_are_said_and_rule_3_is_asked_all_the_same(world):
    world.plan(minutes=[{"code": 1, "minutes": 20}])
    seen = world.watch()
    assert world.run() == 0 and world.steps == [*QUIET[:1], *["minutes"] * 4, *QUIET[2:]]
    words = "The minute bars of the day were not fetched completely: 0.0% of the stocks in Shanghai and 0.0% in Shenzhen, and each has to be 98%."
    assert english(world.status) == words and all(words in english(one) for one in seen if one["step"] and one["step"]["en"] == tonight.STEPS["ask"].en)


@pytest.mark.parametrize("now, fetched", [("2027-01-07T23:05:00+08:00", True), ("2027-01-08T04:40:00+08:00", True), ("2027-01-08T04:50:00+08:00", False)])
def test_minute_bars_late_in_the_night(world, now, fetched):
    """As long as their 150 minutes and a whole try still fit in before 09:15: 45, 45, 10 and 22 and a half for what nobody has measured."""
    world.publish(LIST_DAY)
    world.clock(now)
    world.run()
    assert ("minutes" in world.steps) is fetched
    assert ("would not be ready by 09:15" in english(world.status)) is not fetched


@pytest.mark.parametrize("lacking, enough", [({"SZ": 1}, True), ({"SZ": 2}, False), ({"SH": 1}, False)])
def test_how_many_stocks_the_minute_bars_need(world, lacking, enough):
    """98 in a hundred on each exchange: of 50 one may be missing, of 10 none. What was fetched is not fetched once more the same evening, and the shares are said."""
    world.plan(lacking=lacking)
    for _ in range(2):
        assert world.run() == 0 and world.steps == QUIET and ("were not fetched completely" in english(world.status)) is not enough
    if "SH" in lacking:
        assert "90.0% of the stocks in Shanghai and 100.0% in Shenzhen" in english(world.status)


@pytest.mark.parametrize("folder", ["2027-01-07", "2027-01-06"])
def test_minute_bars_taken_by_hand_during_the_session_do_not_count(world, folder):
    """Every stock has an answer, and the check names the day; the answers are of 15:34. The next capture finds no such answer in its folder."""
    world.minutes(folder, [LIST_DAY], given="2027-01-07T07:34:59+00:00")
    assert world.run() == 0 and world.steps == QUIET and world.status["why"] == []
    place = world.data / "u0/minute_1m/live"
    assert (place / "2027-01-07_before1").is_dir() is (folder == "2027-01-07") and (place / "2027-01-07/checks.json").is_file()


def test_minute_bars_that_say_nothing_of_the_day(world):
    world.minutes("2027-01-07", [LIST_DAY], given="2027-01-07T08:00:00+00:00", others=[[x, LIST_DAY, "absent"] for x in world.stocks])
    assert world.run() == 0 and world.steps == QUIET


def test_too_little_disk_stops_before_the_step(world):
    world.monkeypatch.setattr(tonight, "free_disk", lambda path: 7.9e9 if path == world.data else 20e9)
    assert world.run() == 4 and world.steps == ["capture"] and "at least 8 GB" in english(world.status)


def test_too_little_memory_waits_before_the_inputs(world):
    left = [25e9, 27.9e9, 31.9e9, 32e9]
    world.monkeypatch.setattr(tonight, "available_memory", lambda: left.pop(0) if len(left) > 1 else left[0])
    seen = world.watch()
    assert world.run() == 0 and world.steps == QUIET and world.at_hour("inputs") == ["01-07 22:58"]                   # 22:43 and three times five minutes
    assert any("waits for memory: it needs 32 GB available, and 29 GB are enough from 07:25 on 01-08 on; it has waited since 22:43 on 01-07, and now there are only 28 GB." in english(one) and one["next try"] for one in seen)
    assert "memory" not in english(world.status)


def test_memory_that_never_comes(world):
    world.monkeypatch.setattr(tonight, "available_memory", lambda: 1e9)
    assert world.run() == 75 and "inputs" not in world.steps and world.status["state"] == "no list"
    why = "hybrid_evening.py, which computes what the model is given, has waited for memory in vain, since 22:43 on 01-07: it needs 32 GB available, 29 GB at the last moment, and in the end there were only 1 GB; what follows no longer fits in before 09:15."
    assert english(world.status) == why
    for now in ("2027-01-08T08:50:00+08:00", "2027-01-08T10:00:00+08:00"):                # a later start, also one that finds memory, does not say instead that the tables were not ready
        world.clock(now)
        world.monkeypatch.setattr(tonight, "available_memory", lambda: 50e9)
        assert world.run("--day", LIST_DAY) == 75 and english(world.status) == why


@pytest.mark.parametrize("free, inputs", [(30e9, "01-08 07:28"), (29e9, "01-08 07:28"), (28.9e9, None)])
def test_a_little_less_memory_is_enough_at_the_last_moment(world, free, inputs):
    """The inputs of a real evening needed 27.9 GB. They wait for 32 as long as they can; in the last ten minutes 29 are enough."""
    world.monkeypatch.setattr(tonight, "available_memory", lambda: free)
    assert world.run() == (0 if inputs else 75) and world.status["state"] == ("listed" if inputs else "no list") and world.at_hour("inputs") == ([inputs] if inputs else [])
    assert "tables were not ready" not in english(world.status) and ("memory in vain" in english(world.status)) is (inputs is None)


@pytest.mark.parametrize("code", [137, 143])
def test_the_memory_is_asked_before_every_try_of_the_inputs(world, code):
    """One of its builders was killed, as another program took the memory: the same inputs again, but not beside that program."""
    world.monkeypatch.setattr(tonight, "available_memory", lambda: 12e9 if "inputs" in world.steps and (world.at / "clock").read_text() < "2027-01-08T02:00" else 50e9)
    world.plan(inputs=[{"code": code, "words": "the builder of library was ended by a signal"}, {}])
    seen = world.watch()
    assert world.run() == 0 and world.status["state"] == "listed" and world.at_hour("inputs") == ["01-07 22:43", "01-08 02:01"]
    assert any(f"The program ended with exit code {code}." in english(one) for one in seen) and any("it has waited since 23:21 on 01-07, and now there are only 12 GB." in english(one) for one in seen)
    first, second = ([x for x in one["argv"] if "answers" not in x] for one in world.calls if one["step"] == "inputs")
    assert first == second


def test_inputs_that_ended_by_themselves_with_1_are_not_begun_again(world):
    world.plan(inputs=[{"code": 1, "words": "the builder of library ended with 1"}, {}])
    assert world.run() == 4 and world.steps.count("inputs") == 1 and world.status["state"] == "stopped" and "the builder of library ended with 1" in english(world.status)


def test_what_the_programs_get(world):
    """The environment as it is and where the data lie, the long ones at nice 10, no handle on the lock; and no credential in any file."""
    own = tonight.ENVIRONMENT
    world.monkeypatch.setenv("ADDED_MEANWHILE", "by an import")
    world.run()
    assert [(set(one["env"]) ^ set(own), one["secret"], one["free lock"]) for one in world.calls] == [({"QUANTAGENT_DATA_ROOT"}, SECRET, [])] * len(QUIET)
    here = os.nice(0)
    assert {one["step"]: one["nice"] - here for one in world.calls} == {name: min(10, 19 - here) if name in ("minutes", "day", "inputs", "list") else 0 for name in QUIET}
    written = [path for path in world.at.rglob("*") if path.is_file() and path.name != "calls.jsonl"]
    assert len(written) > 20 and not any(SECRET.encode() in path.read_bytes() for path in written)
    assert {path.name for path in (world.work / LIST_DAY / "logs").iterdir()} == {f"{name}.log" for name in [*QUIET, "again"]}
