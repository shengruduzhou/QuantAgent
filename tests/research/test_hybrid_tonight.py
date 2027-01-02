"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: whole evenings, the chain, the calendar, rehearsals, and wrong calls."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

from hybrid_tonight_world import BEFORE, ended, english, gone, HEARTBEAT, LIST_DAY, NOTHING_AGAINST, PLAIN, QUIET, sessions_with, tonight, with_a_list, World, world  # noqa: F401

from quantagent.research import hybrid_evening_list as lists

OF_THE_TRIAL = dict(tonight.MEASURED)            # the world of a test begins without it

# -- whole evenings ------------------------------------------------------------------------------------------------

def test_a_quiet_list_day_from_half_past_four_to_the_list_made_twice(world):
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    seen = world.watch()
    assert world.run() == 0
    waits = [pd.Timestamp(one["at"]) for one in seen if one["next try"] == "2027-01-07T22:00:00+08:00"]
    assert len(waits) > 20 and all(b - a <= pd.Timedelta(minutes=5) for a, b in zip(waits, waits[1:]))      # somebody is at work, also while it waits
    assert world.steps == QUIET
    last = world.status
    assert last["state"] == "listed" and last["day"] == LIST_DAY and last["next list day"] == "2027-01-14" and last["next try"] is None and last["step"] is None and last["why"] == []
    assert world.at_hour("flows") == ["01-07 22:00"] and world.at_hour("day") == ["01-07 22:35"]          # half an hour after the first reading had ended
    for one in seen:
        assert set(one) == {"day", "state", "step", "why", "next try", "next list day", "at", "data", "file"}
        assert one["state"] in ("waiting", "collecting", "refused for now", "no list", "kept", "listed", "stopped")
        assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+08:00", x) for x in (one["at"], one["next try"]) if x is not None)
        assert all(set(x) == {"zh", "en"} and x["zh"] and x["en"] and "/" not in x["en"] for x in [*one["why"], *([one["step"]] if one["step"] else [])])
    assert any(one["next try"] == "2027-01-07T22:00:00+08:00" for one in seen)
    argv = {one["step"]: one["argv"] for one in world.calls}
    chain = world.data / "u0/hybrid_evening"
    assert argv["capture"] == ["--allow-network"] and argv["minutes"] == ["--allow-network", "--data", str(world.data), "--raw", str(world.data / "u0/minute_1m/raw")]
    assert argv["flows"][-10:-8] == ["--allow-quarantined", "the owner's decision of 2027-01-02 that the hybrid may be given days up to 2027-12-31"]
    assert argv["day"] == ["--day", LIST_DAY, "--on", str(chain / f"base_{BEFORE}"), "--out", str(chain / LIST_DAY), "--present", str(world.at / "checkout"), "--allow-network", "--data", str(world.data)]
    inputs, book = str(world.work / LIST_DAY / "inputs_1"), ["--book", str(world.book)]
    assert argv["inputs"][:10] == ["--day", LIST_DAY, "--model", str(world.model), "--out", inputs, "--more", str(chain / LIST_DAY / "more.json"), *book] and argv["inputs"][10] == "--say"
    assert argv["ask"][:4] == ["--inputs", inputs, *book] and "--rehearse" not in argv["ask"]
    assert argv["list"][:6] == ["--model", str(world.model), "--inputs", inputs, *book] and argv["list"][6] == "--say"


@pytest.mark.parametrize("step", ["capture", "register", "flows", "day"])
def test_a_program_that_ends_well_but_does_not_deliver(world, step):
    """An exit code alone proves nothing."""
    world.plan(**{step: [{"nothing": True}]})
    assert world.run() == 4 and world.steps == QUIET[:QUIET.index(step) + 1] and world.status["state"] == "stopped" and "exit code" not in english(world.status)


def test_words_of_an_older_run_are_not_those_of_this_one(world):
    world.plan(register=[{"code": 5, "words": "the first time"}, {"code": 5}])
    assert world.run() == 4 and "the first time" in english(world.status)
    assert world.run() == 4 and english(world.status) == "The program ended with exit code 5."


def test_a_status_is_there_as_a_whole(tmp_path):
    """A reader that has the file open keeps the old one: it is never written over."""
    file = tmp_path / "status.json"
    tonight.put(file, "old")
    with file.open() as reader:
        tonight.put(file, "newer")
        assert reader.read() == "old" and file.read_text() == "newer" and os.listdir(tmp_path) == ["status.json"]


def test_what_was_done_is_not_done_again(world):
    world.run()
    assert world.run() == 0 and world.steps == QUIET and world.status["state"] == "listed"


def test_a_session_without_a_list(world):
    """No minute bars, unless a session would fall out of the vendor's five; the rules are asked once, as a rehearsal, and nothing goes into the book."""
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.minutes("2027-01-07", [LIST_DAY])
    world.clock("2027-01-08T15:31:00+08:00")
    assert world.run() == 0
    assert world.steps == ["capture", "register", "flows", "day", "inputs", "ask"] and not any("--book" in one["argv"] for one in world.calls) and "--rehearse" in world.calls[-1]["argv"]
    assert world.at_hour("capture") == ["01-08 16:20"]
    assert world.status["state"] == "waiting" and world.status["day"] == "2027-01-08" and world.status["next list day"] == "2027-01-14" and english(world.status) == NOTHING_AGAINST
    assert sorted(path.name for path in world.book.iterdir()) == ["status.json"]
    for now in ("2027-01-08T23:50:00+08:00", "2027-01-11T12:00:00+08:00"):                         # a new start asks nothing again, and when the evening is over the answer still stands there
        world.clock(now)
        assert world.run() == 0 and len(world.steps) == 6 and english(world.status) == NOTHING_AGAINST


@pytest.mark.parametrize("step, code, words", [("ask", 3, "no block trades of today"), ("inputs", 4, "the tables do not reach the day")])
def test_what_would_stand_against_a_list_is_said_on_a_session_without_one(world, step, code, words):
    """Once: what is missing tonight is not asked for again until the morning."""
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.clock("2027-01-08T16:30:00+08:00")
    world.plan(**{step: [{"code": code}]})
    for _ in range(2):
        assert world.run() == 0 and world.steps.count(step) == 1 and world.status["state"] == "waiting"
        assert english(world.status) == f"Today is no list day. The rules were asked as on one, without a score; this would stand against a list: {words} The minute bars are as a rule not fetched on such a day; what is said of them means no more than that."


def test_a_session_without_a_list_and_without_time_for_the_rules(world):
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.clock("2027-01-11T08:30:00+08:00")
    world.publish("2027-01-08")
    assert world.run() == 0 and world.steps == ["register", "flows", "day"] and "Today the rules of a list day were not asked." in english(world.status)


@pytest.mark.parametrize("oldest_is_there", [True, False])
def test_minute_bars_before_a_session_falls_out_of_the_vendors_five(tmp_path, monkeypatch, oldest_is_there):
    world = World(tmp_path, monkeypatch, newest="2027-01-12", now="2027-01-13T16:30:00+08:00")
    covered = ["2027-01-07"] if oldest_is_there else ["2027-01-06", "2027-01-08", "2027-01-11"]
    world.minutes("2027-01-02", covered)
    assert world.run() == 0
    assert ("minutes" in world.steps) is not oldest_is_there


def test_shanghai_without_rows_until_the_next_morning(world):
    world.plan(no_rows_until="2027-01-08T07:30:00+08:00")
    seen = world.watch()
    assert world.run() == 0
    assert world.steps == [*QUIET[:7], "day", "inputs", "ask", "list", "list"]
    assert world.at_hour("day") == ["01-07 22:35", "01-08 07:30"]
    (wait,) = {json.dumps({**one, "at": None}): one for one in seen if one["state"] == "refused for now"}.values()
    assert wait["next try"] == "2027-01-08T07:30:00+08:00"
    assert wait["why"][0]["en"] == "The money-flow tables are not all published yet; next try at 07:30 on 01-08." and wait["why"][1]["en"] == "no block trades of today"
    inputs = [one["argv"] for one in world.calls if one["step"] == "inputs"]
    assert inputs[1][inputs[1].index("--more") + 1] == str(world.data / f"u0/hybrid_evening/{LIST_DAY}_2/more.json") and inputs[1][inputs[1].index("--out") + 1].endswith("inputs_2")
    days = [one["argv"] for one in world.calls if one["step"] == "day"]
    assert days[1][days[1].index("--on") + 1] == str(world.data / f"u0/hybrid_evening/base_{BEFORE}")                # not on today's own first folder
    assert world.status["state"] == "listed"


@pytest.mark.parametrize("step", ["ask", "inputs"])
def test_refused_until_the_end(world, step):
    """Nobody names an hour: every 45 minutes, six times at most, the last time so early that everything can end by 09:15. Only when rule 3 itself has said no is the evening finished."""
    world.plan(**{step: [{"code": 3 if step == "ask" else 4}]})
    assert world.run() == (0 if step == "ask" else 75)
    assert "list" not in world.steps and world.status["state"] == "no list"
    assert english(world.status) == ("no block trades of today" if step == "ask" else "the tables do not reach the day")
    tries = [pd.Timestamp(one["at"]) for one in world.calls if one["step"] == "day"]
    ends = pd.Timestamp("2027-01-08T09:15:00+08:00")
    needs = 8 + (35 + 1 if step == "ask" else 45 + 10) + 45                # what was measured, else half the limit, as for the two computations of the list
    assert len(tries) == 6 and tries[-1] == ends - pd.Timedelta(minutes=needs)
    assert all(b - a >= pd.Timedelta(minutes=45) for a, b in zip(tries, tries[1:]))
    n = len(world.calls)
    world.clock("2027-01-08T09:14:00+08:00")
    assert world.run() == (0 if step == "ask" else 75) and len(world.calls) == n                                       # once more on the same morning: nothing else


def test_the_last_try_counts_with_the_time_that_the_inputs_took(world):
    """After the fifth refusal, at 08:10, one of 35 minutes might still fit in, but one of 70 does not."""
    world.plan(ask=[{"code": 3}], inputs=[{"minutes": 70}])
    assert world.run() == 0 and world.steps.count("day") == 5 and world.at_hour("inputs")[-1] == "01-08 06:59"


def test_a_try_without_time_for_the_question_and_the_list_is_not_begun(world):
    """Begun at 08:10, the inputs alone would have been ready by 09:15."""
    world.publish(LIST_DAY)
    world.minutes("2027-01-07", [LIST_DAY])
    world.folder(LIST_DAY)
    world.clock("2027-01-08T08:10:00+08:00")
    world.plan(flows=[{"minutes": 0}], register=[{"minutes": 0}])
    assert world.run() == 75 and "inputs" not in world.steps and world.status["state"] == "no list"


def test_how_long_a_step_is_taken_to_last(world):
    """The longest of the last five evenings that have a time, or tonight's when that is longer; half the limit only where nobody has ever measured it; the inputs 35 minutes at least."""
    evening = tonight.Evening(pd.Timestamp(LIST_DAY), world.sessions, tonight.argparse.Namespace(data=world.data, book=world.book, work=world.work, rehearse=False, model=None), tonight.Clock(world.at / "clock"), 0)
    minutes = lambda *steps: evening.need(*steps) / tonight.MINUTE
    assert minutes("day") == 45 and minutes("day", "inputs", "ask") == 45 + 45 + 10
    world.write(world.work / "times.json", {"day": {"2026-12-28": 4800, "2026-12-29": 60, "2026-12-30": 600, "2026-12-31": 1200, "2027-01-05": 60, BEFORE: 60, "2027-01-08": 5000}, "inputs": {BEFORE: 600}})
    assert minutes("day") == 20 and minutes("inputs") == 35
    evening.took("day", 1100)
    assert minutes("day") == 20
    evening.took("day", 1500)
    evening.took("day", 1300)
    assert minutes("day") == 25


def test_every_line_of_the_trial_times_is_a_step():
    assert set(tonight.MEASURED) <= set(tonight.STEPS) and all(0 < much < tonight.STEPS[step].limit / tonight.MINUTE for step, much in tonight.MEASURED.items())


def test_before_the_first_evening_the_times_of_the_trial_count(world):
    """Half the limits of the list and its second computation would forbid the try of half past seven."""
    world.write(world.work / "times.json", {"day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}})
    world.plan(no_rows_until="2027-01-08T07:30:00+08:00")
    world.monkeypatch.setattr(tonight, "MEASURED", {"list": 6.5, "again": 6})
    assert world.run() == 0 and world.at_hour("day")[-1] == "01-08 07:30" and world.status["state"] == "listed"


def test_the_times_of_an_evening_are_kept(world):
    world.plan(inputs=[{"code": 4, "minutes": 80}, {}], ask=[{"minutes": 2}])
    assert world.run() == 0
    kept = {step: one[LIST_DAY] / 60 for step, one in json.loads((world.work / "times.json").read_text()).items()}
    assert kept == {"capture": 1, "minutes": 95, "register": 1, "flows": 5, "day": 8, "inputs": 28, "ask": 2, "list": 2, "again": 2}              # inputs that were refused were ended early and say nothing


def test_an_hour_that_is_named_too_late_is_not_waited_for(world):
    world.plan(no_rows_until="2027-01-08T09:00:00+08:00")
    assert world.run() == 0 and world.status["state"] == "no list" and world.steps == QUIET[:7]
    assert (world.at / "clock").read_text() < "2027-01-08"


def test_memory_that_comes_too_late_for_the_inputs(world):
    world.monkeypatch.setattr(tonight, "available_memory", lambda: 50e9 if (world.at / "clock").read_text() >= "2027-01-08T08:45" else 1e9)
    assert world.run() == 75 and "inputs" not in world.steps and world.status["state"] == "no list"


def test_no_list_within_the_limits(world):
    world.plan(list=[{"code": 7}])
    assert world.run() == 0 and world.steps == QUIET
    assert world.status["state"] == "kept" and english(world.status) == "no list is within the limits"


def test_begun_too_late_for_a_try(world):
    world.clock("2027-01-08T08:40:00+08:00")
    world.publish(LIST_DAY)
    assert world.run() == 75 and "inputs" not in world.steps and world.status["state"] == "no list"


@pytest.mark.parametrize("step, steps, words", [("inputs", QUIET[:6], "on 01-07 the program for “computing what the model is given” ended with exit code 5"), ("ask", QUIET[:7], "on 01-07 the program for “asking whether tonight may be scored” ended with exit code 5"), ("list", QUIET[:8], "on 01-07 the program for “making the list” ended with exit code 5")])
def test_a_program_that_says_that_the_evening_is_over(world, step, steps, words):
    world.plan(**{step: [{"code": 5}]})
    assert world.run() == 75 and world.status["state"] == "no list" and world.steps == steps and words in english(world.status) and "09:15" not in english(world.status)


def test_a_list_without_time_for_the_second_one(world):
    world.plan(list=[{}, {"code": 5}])
    assert world.run() == 75 and world.status["state"] == "stopped" and "has not been computed a second time yet" in english(world.status)


def test_a_step_that_goes_on_past_the_end_is_ended(world):
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.clock("2027-01-11T09:05:00+08:00")
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    world.publish("2027-01-08")
    world.minutes("2027-01-08", [LIST_DAY, "2027-01-08"])
    world.plan(day=[{"crawl": 99, "status": str(world.book / "status.json")}], register=[{"minutes": 0}], flows=[{"minutes": 0}])
    world.monkeypatch.setattr(tonight, "APART", pd.Timedelta(0))
    assert world.run() == 75
    assert world.status["state"] == "stopped" and "09:15" in english(world.status) and gone(world.calls[-1]["pid"])


# -- the chain -----------------------------------------------------------------------------------------------------

def test_two_missing_sessions_are_made_up_first_in_order(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-04")
    for day in ("2027-01-05", "2027-01-06"):
        world.publish(day)
    world.plan(day=[{"code": 4}])                          # too late for a list of their own, which is right for them
    assert world.run() == 0
    days = [one["argv"] for one in world.calls if one["step"] == "day"]
    assert [one[one.index("--day") + 1] for one in days] == ["2027-01-05", "2027-01-06", LIST_DAY]
    assert [Path(one[one.index("--on") + 1]).name for one in days] == ["base_2027-01-04", "2027-01-05", "2027-01-06"]
    assert world.steps == [*QUIET[:3], "day", "day", *QUIET[3:]] and world.status["state"] == "listed"


def test_a_day_made_up_or_stopped_by_lost_rows_carries_the_next_one(tmp_path, monkeypatch):
    """Its own evening's program refuses it, and it ends with 4; that is no reason to make it again, neither for a day that is over nor for today, and not only tonight."""
    world = World(tmp_path, monkeypatch, newest="2027-01-04", now="2027-01-06T16:30:00+08:00")
    world.publish("2027-01-05")
    world.plan(day=[{"code": 4}], rows_gone=["2027-01-05", "2027-01-06"])
    assert world.run() == 0 and world.steps.count("day") == 2 and world.status["state"] == "waiting"
    world.clock("2027-01-07T16:30:00+08:00")
    assert world.run() == 0 and [Path(one["argv"][one["argv"].index("--on") + 1]).name for one in world.calls if one["step"] == "day"] == ["base_2027-01-04", "2027-01-05", "2027-01-06"]


def test_a_chain_that_does_not_say_whether_it_goes_on(world):
    """A folder of an earlier version of that program, which no later one takes."""
    about = world.data / f"u0/hybrid_evening/base_{BEFORE}/manifest.json"
    world.write(about, {name: one for name, one in json.loads(about.read_text()).items() if name != "the next evening can stand on it"})
    assert world.run() == 4 and "day" not in world.steps and f"base --to {BEFORE}" in english(world.status)


def test_a_missing_capture_stops_the_chain_and_names_what_helps(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-04")
    world.publish("2027-01-06")
    assert world.run() == 4
    assert world.steps == QUIET[:3]                        # what cannot be made up later is done first
    assert world.status["state"] == "stopped" and world.status["step"]["en"] == "putting the day's tables together"
    assert "2027-01-05" in english(world.status) and "hybrid_later_tables.py base --to 2027-01-05" in english(world.status)


def test_todays_capture_is_missing_after_midnight(world):
    world.clock("2027-01-08T00:01:00+08:00")
    assert world.run() == 4 and world.steps == [] and "cannot be made up" in english(world.status) and f"base --to {LIST_DAY}" in english(world.status)


def test_no_chain_at_all(world):
    for path in (world.data / "u0/hybrid_evening").glob("base_*/*"):
        path.unlink()
    assert world.run() == 4 and "day" not in world.steps and f"base --to {BEFORE}" in english(world.status)


def test_a_folder_that_the_next_day_cannot_stand_on_is_made_again(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-07", now="2027-01-08T16:30:00+08:00")
    world.plan(cannot_stand=["2027-01-08"])
    assert world.run() == 0
    assert world.at_hour("day") == ["01-08 22:35", "01-08 23:28"] and world.status["state"] == "waiting"
    world.clock("2027-01-11T22:31:00+08:00")
    world.publish("2027-01-11")
    assert world.run() == 0
    last = [one["argv"] for one in world.calls if one["step"] == "day"][-1]
    assert Path(last[last.index("--on") + 1]).name == "2027-01-08_2"


@pytest.mark.parametrize("day, most", [("2027-01-08", 12), ("2027-01-06", 6)])
def test_a_folder_that_never_becomes_good(tmp_path, monkeypatch, day, most):
    """A day without a list: as often as on a list day, over a weekend every six hours after the first morning, the last time as late as it can, and a new start does not begin to count anew."""
    world = World(tmp_path, monkeypatch, newest=str((pd.Timestamp(day) - pd.Timedelta(days=1)).date()), now=f"{day}T16:30:00+08:00")
    world.plan(cannot_stand=[day, *(f"{day}_{n}" for n in range(2, 99))])
    assert world.run() == 4 and world.status["state"] == "stopped" and f"not complete after {most} times" in english(world.status)
    tries = [pd.Timestamp(one["at"]) for one in world.calls if one["step"] == "day"]
    ends = pd.Timestamp("2027-01-11T09:15:00+08:00" if most == 12 else "2027-01-07T09:15:00+08:00")
    assert len(tries) == most and ends - tries[-1] == pd.Timedelta(minutes=18)
    assert sum(x < pd.Timestamp(f"{day}T00:00:00+08:00") + pd.Timedelta(hours=33) for x in tries) == 6
    later = [x for x in tries if x > tries[0] + pd.Timedelta(hours=12)]
    assert all(b - a >= pd.Timedelta(hours=6) for a, b in zip(later, later[1:]))
    world.clock(f"{ends - pd.Timedelta(hours=1):%Y-%m-%dT%H:%M:%S}+08:00")
    assert world.run() == 4 and world.steps.count("day") == most


def test_a_session_made_up_that_is_still_not_complete_stops_the_evening(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-05")
    world.publish("2027-01-06")
    world.plan(cannot_stand=["2027-01-06"])
    assert world.run() == 4 and "still not complete" in english(world.status) and world.steps.count("day") == 1


# -- the calendar -----------------------------------------------------------------------------------------------------------

def test_the_turn_of_the_year_and_a_holiday(tmp_path, monkeypatch):
    """A list day on 31 December: its evening lasts until Monday 4 January. After the first morning it is asked every six hours only."""
    world = World(tmp_path, monkeypatch, list_day="2026-12-31", newest="2026-12-30", now="2026-12-31T16:30:00+08:00")
    monkeypatch.setattr(tonight, "ANOTHER_TRY", pd.Timedelta(hours=3))                                       # fewer on the first night, which others look at
    world.plan(ask=[{"code": 3}])
    assert world.run() == 0 and world.status["state"] == "no list" and world.status["day"] == "2026-12-31" and world.status["next list day"] == "2027-01-08"
    tries = [pd.Timestamp(one["at"]) for one in world.calls if one["step"] == "day"]
    late = [x for x in tries if x > pd.Timestamp("2027-01-01T10:00:00+08:00")]
    assert all(b - a >= pd.Timedelta(hours=6) for a, b in zip(late, late[1:-1])) and len(late) >= 8 and len(tries) <= 12
    assert tries[-1] == pd.Timestamp("2027-01-04T07:46:00+08:00")                                            # 8 minutes, 35, 1, and 45 for the two computations of the list


def test_the_list_of_a_holiday_evening_is_made_after_midnight(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, list_day="2026-12-31", newest="2026-12-30", now="2026-12-31T16:30:00+08:00")
    world.plan(no_rows_until="2027-01-01T07:30:00+08:00")
    assert world.run() == 0 and world.status["state"] == "listed" and world.at_hour("list")[0].startswith("01-01 08:")


@pytest.mark.parametrize("now, day", [("2027-01-07T15:29:00", None), ("2027-01-07T15:30:00", "2027-01-07"), ("2027-01-08T00:10:00", "2027-01-07"), ("2027-01-08T09:14:00", "2027-01-07"), ("2027-01-08T09:15:00", None),
                                      ("2027-01-10T12:00:00", "2027-01-08"), ("2027-01-03T12:00:00", "2026-12-31"), ("2027-01-04T09:15:00", None), ("2027-04-20T12:00:00", "2027-03-31")])
def test_whose_evening_it_is(now, day):
    assert tonight.evening_of(pd.Timestamp(now), sessions_with(LIST_DAY, {"2027-01-01"})) == (None if day is None else pd.Timestamp(day))


def test_during_a_session_there_is_nothing_to_do(world, capsys):
    world.clock("2027-01-07T11:00:00+08:00")
    assert world.run() == 0 and world.steps == [] and "nothing to do" in capsys.readouterr().out and not world.book.exists()


def test_an_evening_that_is_over(world):
    world.clock("2027-01-08T09:15:00+08:00")
    assert world.run("--day", LIST_DAY) == 75 and world.steps == [] and world.status["state"] == "no list"
    world.clock("2027-01-07T16:30:00+08:00")
    world.run()
    world.clock("2027-01-08T09:15:00+08:00")
    assert world.run("--day", LIST_DAY) == 0 and world.status["state"] == "listed"


# -- after a list, and the rehearsal ------------------------------------------------------------------------------------------

def test_late_entries_are_looked_at_once(world):
    with_a_list(world)
    assert world.run() == 0 and world.steps == PLAIN and world.status["state"] == "waiting"
    last = world.calls[PLAIN.index("late")]["argv"]
    assert last == ["--inputs", str(world.work / LIST_DAY / "inputs_1"), "--more", str(world.data / "u0/hybrid_evening/2027-01-08/more.json"), "--book", str(world.book)]
    assert world.run() == 0 and world.steps.count("late") == 1
    world.clock("2027-01-11T16:30:00+08:00")
    assert world.run() == 0 and world.steps.count("late") == 1


def test_late_entries_wait_for_a_complete_reading(world):
    with_a_list(world)
    world.plan(holders="2027-01-07T22:31:00+08:00")
    assert world.run() == 0 and "late" not in world.steps and "looked at next time" in english(world.status)
    world.plan()
    world.clock("2027-01-11T16:30:00+08:00")
    assert world.run() == 0 and world.steps[-7:] == PLAIN


def test_late_entries_that_were_never_looked_at_are_named_on_the_next_list_day(world):
    with_a_list(world)
    world.plan(holders="2027-01-07T22:31:00+08:00")
    for day in ("08", "11", "12", "13"):
        world.clock(f"2027-01-{day}T16:30:00+08:00")
        world.run()
    world.plan()
    world.clock("2027-01-14T16:30:00+08:00")
    assert world.run() == 0 and "late" not in world.steps and world.status["state"] == "listed" and "entered late after the list of 2027-01-07 were never looked at" in english(world.status)


def test_a_rehearsal_writes_nothing_into_the_book(world):
    assert world.run("--rehearse") == 0 and world.steps == QUIET[:7] and not world.book.exists()
    argv = {one["step"]: one["argv"] for one in world.calls}
    assert "--rehearse" in argv["ask"] and not any("--book" in x for x in argv.values())
    said = json.loads((world.work / f"{LIST_DAY}_rehearsal_1/status.json").read_text())
    assert said["state"] == "waiting" and said["why"][0]["en"] == "This is a rehearsal, number 1 of this day; nothing goes into the book." and "could be scored" in english(said)
    assert world.run() == 0 and world.steps[7:] == ["inputs", "ask", "list", "list"]                          # the evening itself has inputs and an answer of its own


def test_every_rehearsal_asks_anew_and_says_with_what(world):
    """The tables are there already; the inputs and the answer are its own, for another model and another program."""
    world.plan(lacking={"SZ": 9})                                             # also what the minute bars lack is not fetched once more
    world.write(world.at / "checkout/src/quantagent/research/hybrid_evening_rules.py", {})
    assert world.run("--rehearse") == 0
    world.write(world.at / "other/manifest.json", {"another": 1})
    digest = hashlib.sha256((world.at / "other/manifest.json").read_bytes()).hexdigest()
    world.name_the_model(digest)
    with (world.at / "checkout/scripts/hybrid_evening.py").open("a") as file:
        file.write("# changed\n")
    world.plan(ask=[{}, {"code": 3}])
    assert world.run("--rehearse", "--model", str(world.at / "other")) == 0 and world.steps == [*QUIET[:7], "inputs", "ask"]
    first, second = (json.loads((world.work / f"{LIST_DAY}_rehearsal_{n}/rehearsal.json").read_text()) for n in (1, 2))
    assert (first["could be scored"], second["could be scored"]) == (True, False) and second["sha256"]["model"] == digest != first["sha256"]["model"]
    programs = [one["sha256"]["programs"] for one in (first, second)]
    assert {name for name in programs[0] if programs[0][name] != programs[1][name]} == {"scripts/hybrid_evening.py"} and len(programs[0]) == 7
    assert "src/quantagent/research/hybrid_evening_rules.py" in programs[0]
    assert "number 2 of this day" in english(json.loads((world.work / f"{LIST_DAY}_rehearsal_2/status.json").read_text()))


def test_rehearsals_and_the_evening_count_together(world):
    """A site does not care who asks."""
    world.plan(register=[{"code": 3, "slowly": ["the connection was cut, asked again in 3 s", "the connection was cut, asked again in 8 s", "stock_info_sz_delist failed: ConnectionError"]}])
    assert world.run("--rehearse") == 4 and world.run("--rehearse") == 4 and world.run() == 4 and world.steps.count("register") == 3
    assert json.loads((world.work / f"counts/{LIST_DAY}.json").read_text())["www.szse.cn"] == 6


def test_a_rehearsal_of_any_session_even_one_that_is_over(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-07", now="2027-01-11T12:00:00+08:00")
    world.publish("2027-01-08")
    world.plan(ask=[{"code": 3}])
    assert world.run("--rehearse", "--day", "2027-01-08") == 0
    assert world.steps == ["register", "flows", "day", "inputs", "ask"]                                       # one question and no second try
    said = json.loads((world.work / "2027-01-08_rehearsal_1/status.json").read_text())
    assert "could not be scored" in english(said) and "no block trades of today" in english(said) and not world.book.exists()


# -- wrong calls -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, words", [(lambda a: [x for x in a if x != "--allow-network"], "--allow-network"), (lambda a: [*a, "--day", "2027-01-09"], "no session"), (lambda a: [*a, "--day", "tonight"], "is no day"),
                                           (lambda a: [*a, "--day", "2027-01-08"], "still to come"), (lambda a: [*a, "--day", "2027-03-31"], "still to come")])
def test_wrong_calls(world, capsys, change, words):
    with pytest.raises(SystemExit) as no:
        tonight.main(change(world.argv()))
    assert no.value.code == 2 and words in capsys.readouterr().err and world.steps == []


@pytest.mark.parametrize("option", ["--book", "--work", "--data"])
def test_the_clock_of_the_tests_never_goes_with_the_real_folders(world, capsys, option):
    """A folder of the test plays the real one, so that nothing happens to that even if the check is gone."""
    world.monkeypatch.setattr(lists, "RUNTIME", world.at / "real")
    with pytest.raises(SystemExit) as no:
        world.run(option, str(world.at / "real/x"))
    assert no.value.code == 2 and "--now is for tests" in capsys.readouterr().err


def test_without_the_owners_decision_nothing_is_read(world):
    world.write(world.at / "checkout/configs/hybrid_evening.json", {"decision": "no"})
    assert world.run() == 4 and world.steps == ["capture"] and "owner" in english(world.status)


def test_a_program_that_is_not_there(world):
    (world.at / "checkout/scripts/hybrid_later_tables.py").unlink()
    assert world.run() == 4 and "hybrid_later_tables.py is not in this checkout" in english(world.status)


def test_words_without_folders():
    say = tonight.without_paths
    assert say("no /home/me/a b.csv, '/x/y/z.json': HTTPS https://host/a/b ../c 1/2 (~/d/e)") == "no a b.csv, 'z.json': HTTPS https://host/a/b ../c 1/2 (e)"


def test_the_first_evening_monday_4_january(tmp_path, monkeypatch):
    """The command as it is started at 17:30 in Tokyo, on the base of 31 December: no list day, and the minute bars of the last five sessions are there but for the one of today. Shanghai's rows come the next morning: that is said, and nobody waits."""
    world = World(tmp_path, monkeypatch, newest="2026-12-31", now="2027-01-04T16:30:00+08:00")
    world.plan(no_rows_until="2027-01-05T07:30:00+08:00", flows=[{"minutes": 4, "code": 4}], day=[{"minutes": 12, "code": 4}])
    seen = world.watch()
    assert world.run() == 0 and not (world.book / "ledger.jsonl").exists()
    assert [(one["step"], f"{pd.Timestamp(one['at']):%m-%d %H:%M}") for one in world.calls] == [
        ("capture", "01-04 16:30"), ("register", "01-04 16:31"), ("flows", "01-04 22:00"), ("day", "01-04 22:34"), ("inputs", "01-04 22:46"), ("ask", "01-04 23:14")]
    assert (world.at / "clock").read_text().startswith("2027-01-04T23:15") and world.status["next list day"] == LIST_DAY and "no block trades of today" in english(world.status)
    assert next(one for one in seen if one["next try"])["next try"] == "2027-01-04T22:00:00+08:00"


def test_every_status_of_a_rehearsal_begins_with_that(world):
    """From the first one on, also while it waits, refuses or stops; the evening itself never says it."""
    seen = world.watch()
    world.plan(flows=[{"code": 9}])
    assert world.run("--rehearse") == 4 and len(seen) > 3
    assert all(one["why"][0] == {"zh": "这是一次演练（这一天的第 1 次），不写入任何账本。", "en": "This is a rehearsal, number 1 of this day; nothing goes into the book."} for one in seen) and seen[-1]["state"] == "stopped"
    seen.clear()
    world.plan()
    assert world.run() == 0 and len(seen) > 3 and not any("rehearsal" in english(one) for one in seen)


def test_a_step_says_since_when_it_runs_and_how_long_it_usually_takes(world):
    """In China time, by the last evenings or else by the trial; what nobody has measured is said to be so. A status of a program that has ended says the name of the step alone."""
    world.write(world.work / "times.json", {"flows": {"2027-01-05": 274, "2027-01-06": 60}, "ask": {"2027-01-06": 5}})
    world.monkeypatch.setattr(tonight, "MEASURED", {"inputs": 36, "flows": 1})
    world.plan(ask=[{"code": 9}])
    seen = world.watch()
    assert world.run() == 4
    said = {one["step"]["en"]: one["step"]["zh"] for one in seen if one["step"]}
    assert said["reading the money-flow tables for the first time (since 22:00 on 01-07, China time; usually not more than 5 minutes)"] == "第一次读资金流各表（中国时间 01-07 22:00 开始，通常不超过 5 分钟）"
    assert said["computing what the model is given (since 22:43 on 01-07, China time; usually not more than 36 minutes)"]
    assert said["asking whether tonight may be scored (since 23:11 on 01-07, China time; usually not more than 1 minute)"]
    assert said["fetching the minute bars (since 16:31 on 01-07, China time; how long it takes was never measured, at most 150 minutes)"] == "取分钟线（中国时间 01-07 16:31 开始；要多久还没有量过，最多 150 分钟）"
    assert said["reading the money-flow tables for the first time"] and world.status["step"] == tonight.pair("问今晚能不能打分", "asking whether tonight may be scored")     # while it waits, and when it has stopped


@pytest.mark.parametrize("step", ["capture", "minutes", "register", "flows", "day", "inputs", "ask", "list", "again", "late"])
def test_a_line_for_every_step_is_taken_from_the_trial(world, step):
    """Until an evening has been measured here; then that counts. The inputs are never expected to take less than 35 minutes."""
    evening = tonight.Evening(pd.Timestamp(LIST_DAY), world.sessions, tonight.argparse.Namespace(data=world.data, book=world.book, work=world.work, rehearse=False, model=None), tonight.Clock(world.at / "clock"), 0)
    assert evening.need(step) == tonight.STEPS[step].limit / 2
    world.monkeypatch.setattr(tonight, "MEASURED", {step: 36.5})
    assert evening.need(step) == 36.5 * tonight.MINUTE and set(tonight.STEPS) >= {step}
    evening.took(step, 40 * 60)
    assert evening.need(step) == 40 * tonight.MINUTE


def test_the_first_evening_goes_by_the_minutes_of_the_trial(world):
    """The table as it is in the program. Nothing is measured here yet; a table that is published at 07:00 still gives a list, which it would not by half the limits."""
    world.monkeypatch.setattr(tonight, "MEASURED", OF_THE_TRIAL)
    assert set(OF_THE_TRIAL) == set(tonight.STEPS)
    world.plan(no_rows_until="2027-01-08T07:00:00+08:00", inputs=[{"minutes": 36}])
    assert world.run() == 0 and world.at_hour("day")[-1] == "01-08 07:00" and world.status["state"] == "listed"


def test_the_clock_of_a_log_has_a_name(world):
    world.run()
    assert (world.work / LIST_DAY / "logs/flows.log").read_text().startswith("== 2027-01-07T22:00:00+08:00, China time: ")
