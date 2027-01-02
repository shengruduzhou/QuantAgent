"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: nights on which the source of the money-flow tables gives no answer, refuses or is slow, and the tries that are kept for the morning."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from hybrid_tonight_world import english, FAST, LIST_DAY, OF_THE_TRIAL, QUIET, tonight, World, world  # noqa: E402, F401

# -- the source of the money-flow tables breaks off ----------------------------------------------------------------------

@pytest.mark.parametrize("until, readings", [("2027-01-07T22:20:00+08:00", 3), ("2027-01-07T23:00:00+08:00", 4)])
def test_a_table_that_was_not_asked_needs_more_than_two_readings(world, until, readings):
    """No step counts on two: the folder of the day is made until the last one is settled, and the status says that the source gave no answer, not that something is not published."""
    world.plan(no_answer_until=until)
    seen = world.watch()
    assert world.run() == 0 and world.status["state"] == "listed"
    assert len(list(world.data.glob("u0/flows/evenings/*/*_status_*.json"))) == readings
    said = [english(one) for one in seen if "did not answer to the end; not read yet: " in english(one)]
    assert said and all("datacenter-web.eastmoney.com" in one and "It is asked again at " in one and "not all published yet" not in one for one in said)
    assert [one["next try"] for one in seen if one["next try"] and "did not answer" in english(one)][0] == "2027-01-07T22:35:00+08:00"


@pytest.mark.parametrize("until", ["2027-01-08T06:00:00+08:00", "2027-01-08T12:00:00+08:00"])
def test_when_the_source_gives_nothing_all_night(world, until):
    """The tries are not used up before the morning, and two are left then, for a table that was never read needs two readings."""
    world.write(world.work / "times.json", FAST)
    world.plan(no_answer_until=until)
    assert world.run() == 0 and world.at_hour("day") == ["01-07 22:35", "01-07 23:13", "01-07 23:51", "01-08 00:29", "01-08 07:21", "01-08 07:59" if "06:00" in until else "01-08 08:17"]
    assert world.status["state"] == ("listed" if "06:00" in until else "no list")


@pytest.mark.parametrize("inputs", [35, 40, 42, 45])
@pytest.mark.parametrize("until", ["2027-01-07T23:40:00+08:00", "2027-01-08T01:30:00+08:00", "2027-01-08T06:00:00+08:00", "2027-01-08T07:00:00+08:00"])
def test_a_list_is_still_possible_when_the_source_comes_back(world, until, inputs):
    """However long the inputs take: the first of the two kept tries is refused, and the second one still ends by 09:15."""
    usual = {"flows": 5, "day": 6, "inputs": inputs, "ask": 1, "list": 7}
    world.write(world.work / "times.json", {step: {"2027-01-06": 60 * much} for step, much in {**usual, "again": 7}.items()})
    world.plan(no_answer_until=until, **{step: [{"minutes": much}] for step, much in usual.items()})
    assert world.run() == 0 and world.status["state"] == "listed"
    assert len(world.at_hour("day")) <= 6 and (world.at / "clock").read_text() < "2027-01-08T09:15"


@pytest.mark.parametrize("until", ["2027-01-10T20:00:00+08:00", "2027-01-11T06:00:00+08:00"])
def test_two_tries_are_kept_on_a_long_evening_too(tmp_path, monkeypatch, until):
    """A list day on a Friday, whose source gives nothing until Sunday evening or Monday morning: twelve tries, and two of them for Monday."""
    world = World(tmp_path, monkeypatch, list_day="2027-01-08", newest="2027-01-07", now="2027-01-08T16:30:00+08:00")
    world.write(world.work / "times.json", {step: {"2027-01-07": 60 * much} for step, much in {"flows": 5, "day": 6, "inputs": 42, "ask": 1, "list": 7, "again": 7}.items()})
    world.plan(no_answer_until=until, day=[{"minutes": 6}], inputs=[{"minutes": 42}], list=[{"minutes": 7}])
    assert world.run() == 0 and world.status["state"] == "listed" and world.status["day"] == "2027-01-08"
    days = world.at_hour("day")
    assert len(days) <= 12 and (world.at / "clock").read_text() <= "2027-01-11T09:15:00+08:00" and (days[-2] >= "01-11 06:00" if "01-11" in until else days[-1] >= "01-10 20:30")


@pytest.mark.parametrize("step", ["flows", "day"])
@pytest.mark.parametrize("code", ["451", "words-instead-of-data"])
def test_a_source_of_the_flow_tables_that_refuses_is_not_one_that_did_not_answer(world, step, code):
    """The status of the flow tables says "not asked, the source failed before" of both. The host is left alone until 07:30, and that is what the status says."""
    line = f"REFUSED BY datacenter-web.eastmoney.com: {code}"
    world.plan(no_answer_until="2027-01-08T07:00:00+08:00", **{step: [{"code": 4, "lines": [line]}, {}]})
    seen = world.watch()
    world.run()
    said = json.loads((world.work / "refused.json").read_text())["datacenter-web.eastmoney.com"]
    assert said["refused"] is True and said["words"] == line and said["not before"] == "2027-01-08T07:30:00+08:00"
    assert world.at_hour("day")[step == "day"] == "01-08 07:30" and not any("2027-01-07T23:00" < one < "2027-01-08T07:30" for one in (x["at"] for x in world.calls if x["step"] in ("flows", "day")))
    waits = [english(one) for one in seen if one["next try"] == "2027-01-08T07:30:00+08:00"]
    assert waits and all("datacenter-web.eastmoney.com has refused" in one and "did not answer" not in one for one in waits)


@pytest.mark.parametrize("first, second", [(24, 24), (54, 60)])
def test_a_slow_reading_has_room_and_its_second_one_comes_half_an_hour_after_its_end(world, first, second):
    """The program of the flow tables asks for no page that could end after 24 minutes, and the last one may trickle in."""
    world.plan(flows=[{"minutes": first}], day=[{"minutes": 6 + second}])
    assert world.run() == 0 and world.status["state"] == "listed" and world.steps == QUIET
    assert world.at_hour("day") == [f"01-07 {22 + (first + 30) // 60}:{(first + 30) % 60:02d}"]


@pytest.mark.parametrize("flows, broken_off, whole, inputs, back", [
    *((5, 6, [much], 36, "06:00") for much in (6, 9, 11, 12, 13, 16, 18, 21)),
    *((24, 6, whole, 36, "06:00") for whole in ([6], [28], [28, 6])), (5, 28, [28], 36, "06:00"), (5, 6, [6], 38, "06:00"), (5, 6, [16], 41, "06:00"), (5, 6, [16], 45, "01:30"), (5, 6, [16], 36, "07:00")])
def test_the_kept_tries_reckon_with_a_whole_reading(world, flows, broken_off, whole, inputs, back):
    """On the first evening, by the table of the trial. All night the readings break off after a few minutes, and so say nothing of how long the folder of the day takes once the source answers."""
    world.monkeypatch.setattr(tonight, "MEASURED", OF_THE_TRIAL)
    world.plan(no_answer_until=f"2027-01-08T{back}:00+08:00", whole_readings=whole, flows=[{"minutes": flows}], day=[{"minutes": broken_off}], inputs=[{"minutes": inputs}], list=[{"minutes": 1}])
    assert world.run() == 0 and world.status["state"] == "listed" and (world.at / "clock").read_text() <= "2027-01-08T09:15:00+08:00"
    first, last = world.at_hour("day")[-2:]
    assert "01-08 06:50" <= first < last and first >= f"01-08 {back}" and last <= "01-08 08:30"


def test_the_last_try_has_five_minutes_to_spare(world):
    """The source comes back after the first of the two kept tries: the last one begins five minutes before it must, so that inputs that take three minutes longer than ever still end in time."""
    world.monkeypatch.setattr(tonight, "MEASURED", OF_THE_TRIAL)
    # every table was read at 22:00, so that one more reading is enough
    world.write(world.data / "u0/flows/evenings/2027-01-07/2027-01-07_status_220000.json", {"day": LIST_DAY, "retrieved_at": "2027-01-07T22:00:00+08:00", "tables": {"margin": {"settled": True}, "block_trades": {"settled": False, "ask again from": None}}})
    world.plan(no_answer_until="2027-01-08T07:50:00+08:00", day=[{"minutes": 6}], inputs=[*[{"minutes": 36}] * 5, {"minutes": 39}], list=[{"minutes": 1}])
    assert world.run() == 0 and world.at_hour("day")[-1] == "01-08 08:25" and world.status["state"] == "listed"
