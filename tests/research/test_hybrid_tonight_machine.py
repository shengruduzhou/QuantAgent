"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: what the machine has ended, by a signal, a limit or the card, is begun again with the same inputs; the closing capture after any end but a refusal."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from hybrid_tonight_world import english, gone, HEARTBEAT, LIST_DAY, NOTHING_AGAINST, PLAIN, QUIET, tonight, with_a_list, world  # noqa: F401


@pytest.mark.parametrize("step, limit", [("minutes", 150), ("register", 30), ("flows", 60), ("day", 90), ("inputs", 90), ("ask", 20), ("list", 45), ("late", 60)])
def test_a_program_that_hangs_is_ended_at_its_limit_and_begun_again(world, step, limit):
    """Meanwhile the status file says every five minutes that somebody is at work: the stand-in looks. Then, after ten minutes, the same with the same inputs; it says what has happened."""
    if step == "late":
        with_a_list(world)
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    world.plan(**{step: [{"crawl": 99, "status": str(world.book / "status.json")}, {}]})
    seen = world.watch()
    assert world.run() == 0
    first, second = [one for one in world.calls if one["step"] == step][:2]
    assert gone(first["pid"]) and world.status["state"] == ("waiting" if step == "late" else "listed") and english(world.status) == (NOTHING_AGAINST if step == "late" else "")
    assert any(one["next try"] and f"This step took longer than {limit} minutes and was ended." in english(one) for one in seen)
    assert pd.Timedelta(minutes=limit + 10) < pd.Timestamp(second["at"]) - pd.Timestamp(first["at"]) <= pd.Timedelta(minutes=limit + 25)
    same = [[x for x in one["argv"] if "answers" not in x] for one in (first, second)]
    assert same[0] == same[1]


@pytest.mark.parametrize("step", ["minutes", "register", "flows", "day", "inputs", "ask", "list", "again", "late"])
@pytest.mark.parametrize("code", [137, 139])
def test_a_program_that_the_machine_has_ended_is_begun_again(world, step, code):
    """Out of memory, or a signal from elsewhere: nobody has said no."""
    if step == "late":
        with_a_list(world)
    world.plan(**{"list" if step == "again" else step: [*[{}] * (step == "again"), *[{"code": code}] * 2, {}]})
    seen = world.watch()
    name = "list" if step == "again" else step
    if step == "register":                                                    # three questions at most in a run that was killed, and six on an evening
        assert world.run() == 4 and world.steps.count("register") == 2 and "www.szse.cn was asked 6 times tonight" in english(world.status) and f"exit code {code}" in english(world.status)
        return
    assert world.run() == 0 and world.status["state"] == ("waiting" if step == "late" else "listed") and english(world.status) == (NOTHING_AGAINST if step == "late" else "")
    assert world.steps.count(name) == {"list": 4}.get(name, 3) and any(f"The program ended with exit code {code}." in english(one) and one["next try"] for one in seen)
    asked = [pd.Timestamp(f"2027-{x}") for x in world.at_hour(name)][step == "again":][:3]
    assert all(pd.Timedelta(minutes=10) <= b - a < pd.Timedelta(minutes=110) for a, b in zip(asked, asked[1:]))


def test_a_new_start_takes_the_same_inputs(world):
    """The computer went out while the list was computed: nobody is left who could wait ten minutes."""
    world.plan(list=[{"code": 137}, {}])
    with world.monkeypatch.context() as some, pytest.raises(KeyboardInterrupt):
        some.setattr(tonight.Evening, "in_ten_minutes", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt))
        world.run()
    assert world.run() == 0 and world.steps == [*QUIET, "list"] and len({one["argv"][one["argv"].index("--inputs") + 1] for one in world.calls if one["step"] == "list"}) == 1


def test_a_list_whose_program_was_ended_after_it_had_written_it(world):
    """Once a score is written nothing is begun again but the second computation."""
    world.plan(list=[{"void": False, "after": 137}, {}])
    assert world.run() == 0 and world.steps == QUIET and world.status["state"] == "listed"


def test_a_folder_of_the_day_whose_program_was_ended_after_it_had_made_it(world):
    world.plan(day=[{"after": 137}])
    assert world.run() == 0 and world.steps == QUIET


def test_a_vendor_is_not_asked_every_ten_minutes_all_night(world):
    world.plan(flows=[{"code": 139}])
    assert world.run() == 4 and world.steps.count("flows") == 7 and "exit code 139" in english(world.status)


def test_without_time_for_another_try_the_evening_ends_with_the_reason(world):
    world.plan(ask=[{"code": 137, "minutes": 1}])
    assert world.run() == 75 and world.status["state"] == "no list" and "exit code 137" in english(world.status) and world.at_hour("ask")[-1] < "01-08 08:25"


@pytest.mark.parametrize("how, words", [({"code": 1, "words": "MemoryError"}, "The program ended with exit code 1. In the program's words: MemoryError"), ({"code": 5}, "exit code 5"), ({"code": 137}, "exit code 137"), ({"minutes": 16, "hang": True}, "")])
def test_a_closing_capture_that_fails_in_any_way_is_begun_again(world, how, words):
    """Only a plain refusal ends its evening: it cannot be made up."""
    if "hang" in how:
        how = {"crawl": 99, "status": str(world.book / "status.json")}
        words = "This step took longer than 15 minutes and was ended."
        world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    world.plan(capture=[how, {}])
    seen = world.watch()
    assert world.run() == 0 and world.steps == ["capture", *QUIET]
    first, second = map(pd.Timestamp, (one["at"] for one in world.calls[:2]))
    assert pd.Timedelta(minutes=30) <= second - first <= pd.Timedelta(minutes=55)
    assert any("The closing prices have not been taken yet; next try at" in english(one) and words in english(one) and one["next try"] for one in seen)
    assert world.status["why"] == []


def test_a_closing_capture_that_never_ends_well(world):
    """Every half hour, six times; then every hour until half past eleven."""
    world.plan(capture=[{"code": 1, "words": "MemoryError"}])
    for _ in range(2):
        assert world.run() == 4 and world.at_hour("capture") == [f"01-07 {x}" for x in ("16:30", "17:01", "17:32", "18:03", "18:34", "19:05", "19:36", "20:37", "21:38", "22:39")]
        assert all(x in english(world.status) for x in ("tried 10 times without success", "MemoryError", "cannot be made up", f"base --to {LIST_DAY}"))


def test_no_room_on_the_disk_for_the_closing_capture(world):
    world.monkeypatch.setattr(tonight, "free_disk", lambda path: 20e9 if (world.at / "clock").read_text() >= "2027-01-07T17:45" else 0.5e9)
    assert world.run() == 0 and world.at_hour("capture") == ["01-07 18:00"]


def test_a_computer_that_slept_during_a_step(world):
    """Three hours go by on the wall, one minute for the program, and its limit counts that one."""
    world.plan(register=[{"asleep": 180}])
    assert world.run() == 0 and world.steps == QUIET and world.at_hour("flows") == ["01-07 22:00"]
    assert json.loads((world.work / "times.json").read_text())["register"] == {LIST_DAY: 60.0}


def test_a_computer_that_slept_until_the_evening_was_over(world):
    """The evening ends by the clock on the wall."""
    world.plan(inputs=[{"asleep": 660}])
    assert world.run() == 75 and world.steps == QUIET[:6] and world.status["state"] == "no list"


def test_a_card_that_cannot_be_opened_just_now(world):
    """Nothing was computed, so the same inputs are given again after ten minutes, for the list and for the second computation; the short runs say nothing of how long a list takes."""
    world.plan(list=[{"code": 4}, {"code": 4}, {"minutes": 9}, {"code": 4}, {"minutes": 9}])
    seen = world.watch()
    assert world.run() == 0 and world.steps == [*QUIET[:7], *["list"] * 5] and world.status["state"] == "listed" and world.status["why"] == []
    assert len({tuple(one["argv"][:6]) for one in world.calls if one["step"] == "list"}) == 1
    assert any(one["state"] == "refused for now" and "tried again in 10 minutes. the card could not be opened just now" in english(one) for one in seen)
    times = json.loads((world.work / "times.json").read_text())
    assert times["list"] == times["again"] == {LIST_DAY: 540.0}


@pytest.mark.parametrize("before, state, last", [(0, "no list", "01-08 08:24"), (1, "stopped", "01-08 09:14")])
def test_a_card_that_stays_shut(world, before, state, last):
    """Every ten minutes as long as the list and its second computation can still end by 09:15, or the second one alone; then the status names the card."""
    world.plan(list=[*[{}] * before, {"code": 4}])
    assert world.run() == 75 and world.status["state"] == state and "the card could not be opened just now" in english(world.status)
    hours = [pd.Timestamp(f"2027-{x}") for x in world.at_hour("list")][before:]
    assert f"{hours[-1]:%m-%d %H:%M}" == last and len(hours) > 45 and {b - a for a, b in zip(hours, hours[1:])} == {pd.Timedelta(minutes=12)}
    calls = len(world.steps)
    assert world.run() == 75 and world.steps[calls:] in (["list"], []) and world.status["state"] == state


def test_a_card_that_is_free_again_late_in_the_night(world):
    """Another program held it for nine hours."""
    world.plan(list=[*[{"code": 4}] * 45, {}])
    assert world.run() == 0 and world.status["state"] == "listed" and world.status["why"] == [] and world.at_hour("list")[-1] > "01-08 08:00"


def test_late_entries_wait_for_the_card(world):
    with_a_list(world)
    world.plan(late=[{"code": 4, "words": "the card could not be opened"}, {}])
    seen = world.watch()
    assert world.run() == 0 and world.steps == [*PLAIN[:5], *PLAIN[4:]] and world.status["state"] == "waiting"
    assert any("In the program's words: the card could not be opened" in english(one) for one in seen)
