"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: who refuses, what is void, and what is missing: minute bars, a model, a longer calendar."""
from __future__ import annotations

import hashlib
import json
import os
import signal

import pytest

from hybrid_tonight_world import ended, english, HEARTBEAT, LIST_DAY, QUIET, SECRET, tonight, World, world  # noqa: F401

# -- void, and computed twice ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("scored_only", [False, True])
def test_a_void_evening_stays_void(world, scored_only):
    """The ledger's own sentence, no third computation at any later start, never exit code 0."""
    world.plan(list=[{"code": 8, "void": True}] if scored_only else [{}, {"code": 8, "void": True}])
    whole = QUIET[:8] if scored_only else QUIET
    for now in (None, "2027-01-08T01:00:00+08:00", "2027-01-08T09:15:00+08:00", "2027-01-08T11:00:00+08:00"):
        if now:
            world.clock(now)
        assert world.run() == 75 and world.steps == whole and world.status["state"] == "no list" and english(world.status) == "the evening is void"


def test_no_late_entries_of_a_void_list(world):
    world.plan(list=[{}, {"code": 8, "void": True}])
    world.run()
    world.plan()
    world.clock("2027-01-08T16:30:00+08:00")
    assert world.run() == 0 and "late" not in world.steps and world.status["state"] == "waiting"


def test_another_refusal_of_the_second_list_stops_the_evening(world):
    world.plan(list=[{}, {"code": 8, "words": "REFUSED: another card"}, {}])
    assert world.run() == 4 and world.steps == QUIET and world.status["state"] == "stopped" and world.status["step"]["en"] == "computing the list again to check it"
    assert world.run() == 0 and world.status["state"] == "listed"


def test_only_the_ledger_proves_the_second_computation(world):
    """That the program has ended well, and a note of this command about it, are not enough."""
    world.plan(list=[{}, {"nothing": True}, {}])
    assert world.run() == 4 and (world.work / LIST_DAY / "steps/again.json").is_file() and "does not say what came of the second computation" in english(world.status)
    assert world.run() == 0 and world.steps == [*QUIET, "list"]


@pytest.mark.parametrize("now", ["2027-01-08T09:20:00+08:00", "2027-01-08T16:00:00+08:00"])
def test_killed_during_the_second_computation_and_started_after_the_end(world, now):
    """What the code says and what the status says are decided in one place: not finished until it has been computed twice."""
    world.plan(list=[{}, {"hang": True}, {"code": 5}])
    pid = world.start()
    world.until("list", 2)
    assert world.status["state"] == "collecting" and "has not been computed a second time yet" in english(world.status)
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    world.clock(now)
    for _ in range(2):
        assert world.run("--day", LIST_DAY) == 75 and world.status["state"] == "listed" and "has not been computed a second time yet" in english(world.status)
    assert world.steps == [*QUIET, "list"]                 # once it was begun after the end, and the program has said no


@pytest.mark.parametrize("may", [True, False])
def test_whether_the_second_computation_may_end_after_the_evening_stands_in_one_place(world, may):
    world.monkeypatch.setattr(tonight, "SECOND_AFTER_THE_END", may)
    world.publish(LIST_DAY)
    world.minutes("2027-01-07", [LIST_DAY])
    world.folder(LIST_DAY)
    world.clock("2027-01-08T07:00:00+08:00")
    world.plan(inputs=[{"minutes": 80}], list=[{"minutes": 44}, {"minutes": 20, "crawl": 4, "status": str(world.book / "status.json")}])
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    assert world.run() == (0 if may else 75) and world.status["state"] == "listed" and ("second time yet" in english(world.status)) is not may


def test_a_hard_stop_before_the_list_and_a_start_after_the_end(world):
    """The status does not go on saying that somebody is at work; also without --day, at eleven in the morning."""
    world.plan(inputs=[{"hang": True}])
    pid = world.start()
    world.until("inputs")
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    assert world.status["state"] == "collecting"
    world.clock("2027-01-08T11:00:00+08:00")
    assert world.run() == 75 and world.status["state"] == "no list" and world.steps == QUIET[:6]


def test_a_past_evening_does_not_take_the_status_of_a_later_one(world):
    world.run()
    world.clock("2027-01-08T16:30:00+08:00")
    world.run()
    assert world.status["day"] == "2027-01-08"
    before = world.status
    assert world.run("--day", LIST_DAY) == 0 and world.status == before


# -- who has refused ---------------------------------------------------------------------------------------------------

def test_a_site_that_has_refused_is_left_alone_until_the_morning(world):
    """Over starts of the command; and then everything still goes on."""
    world.plan(day=[{"lines": ["finance.sina.com.cn is not asked any more after HTTP 456"]}, {}], ask=[{"code": 3}, {}])
    world.monkeypatch.setattr(tonight.Evening, "wait", until_refused := stop_at_a_refusal(tonight.Evening.wait))
    with pytest.raises(KeyboardInterrupt):
        world.run()
    world.monkeypatch.setattr(tonight.Evening, "wait", until_refused.real)
    assert json.loads((world.work / "refused.json").read_text())["finance.sina.com.cn"]["not before"] == "2027-01-08T07:30:00+08:00"
    world.clock("2027-01-08T01:00:00+08:00")
    seen = world.watch()
    assert world.run() == 0 and world.at_hour("day") == ["01-07 22:35", "01-08 07:30"] and world.status["state"] == "listed"
    assert any("finance.sina.com.cn has refused this computer and is not asked again before 07:30 on 01-08." in english(one) for one in seen)


def stop_at_a_refusal(real):
    def wait(self, until, state="collecting", **how):
        if state == "refused for now":
            raise KeyboardInterrupt
        real(self, until, state, **how)
    wait.real = real
    return wait


def test_who_refused_one_command_is_not_asked_by_another(world):
    """The flow tables and the folder of the day ask the same site."""
    world.plan(flows=[{"code": 4, "lines": ["margin 2027-01-06: stopped after 1 failures in a row, the last one: HTTP 403"]}])
    assert world.run() == 75 and world.at_hour("day") == ["01-08 07:30"] and world.status["state"] == "no list"                 # too late for what nobody has measured, but the next evening can go on from it


def test_a_refusal_in_the_evening_need_not_cost_the_list(world):
    """The same, when earlier evenings say that a whole try fits in between 07:30 and 09:15."""
    world.write(world.work / "times.json", {"day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}, "list": {"2026-12-31": 300}, "again": {"2026-12-31": 300}})
    world.plan(flows=[{"code": 4, "lines": ["margin 2027-01-06: stopped after 1 failures in a row, the last one: HTTP 403"]}])
    assert world.run() == 0 and world.at_hour("day") == ["01-08 07:30"] and world.status["state"] == "listed"


@pytest.mark.parametrize("step, line", [("register", "stock_info_sz_delist failed: HTTPError: 403 Client Error: Forbidden for url"), ("capture", "  - 60 codes from sh600000: HTTP 501")])
def test_a_refused_step_is_not_repeated_the_same_evening(world, step, line):
    world.plan(**{step: [{"code": {"register": 3, "capture": 4}[step], "lines": [line]}, {}]})
    if step == "register":
        assert world.run() == 75 and world.at_hour("register") == ["01-07 18:06", "01-08 07:30"]
        assert "www.szse.cn" in json.loads((world.work / "refused.json").read_text())
    else:
        assert world.run() == 4 and world.run() == 4 and world.steps == ["capture"] and "qt.gtimg.cn has refused" in english(world.status)


def test_minute_bars_whose_site_refuses(world):
    world.plan(minutes=[{"code": 1, "lines": ["600000.SH HTTP 501"]}])
    assert world.run() == 0 and world.steps == QUIET and "web.ifzq.gtimg.cn has refused" in english(world.status)


# -- the end of the calendar, and the model ----------------------------------------------------------------------------

def test_the_last_session_of_the_calendar(tmp_path, monkeypatch):
    """The prices and the minute bars of the day are taken, then somebody has to do something; after it, every start says so."""
    world = World(tmp_path, monkeypatch, list_day="2027-03-31", newest="2027-03-30", now="2027-03-31T16:30:00+08:00")
    for now in (None, "2027-04-01T12:00:00+08:00", "2027-04-05T16:30:00+08:00"):
        if now:
            world.clock(now)
        assert world.run() == 4 and world.steps == QUIET[:2] and world.status["state"] == "stopped" and "nobody knows when this evening is over" in english(world.status)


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
    words = "refused: u0_flow_tables.py evening ended with 73" if step == "day" else "not now"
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
    left = [25e9, 25e9, 25.9e9, 30e9]
    world.monkeypatch.setattr(tonight, "available_memory", lambda: left.pop(0) if len(left) > 1 else left[0])
    seen = world.watch()
    assert world.run() == 0 and world.steps == QUIET and world.at_hour("inputs") == ["01-07 22:58"]                   # 22:43 and three times five minutes
    assert any("it waits until there are 26 GB" in english(one) and one["next try"] for one in seen)


def test_memory_that_never_comes(world):
    world.monkeypatch.setattr(tonight, "available_memory", lambda: 1e9)
    assert world.run() == 75 and "inputs" not in world.steps and world.status["state"] == "no list"


def test_what_the_programs_get(world):
    """The environment as it is, the long ones at nice 10, no handle on the lock; and no credential in any file."""
    own = tonight.ENVIRONMENT
    world.monkeypatch.setenv("ADDED_MEANWHILE", "by an import")
    world.run()
    assert [(set(one["env"]) ^ set(own), one["secret"], one["free lock"]) for one in world.calls] == [(set(), SECRET, [])] * len(QUIET)
    here = os.nice(0)
    assert {one["step"]: one["nice"] - here for one in world.calls} == {name: min(10, 19 - here) if name in ("minutes", "day", "inputs", "list") else 0 for name in QUIET}
    written = [path for path in world.at.rglob("*") if path.is_file() and path.name != "calls.jsonl"]
    assert len(written) > 20 and not any(SECRET.encode() in path.read_bytes() for path in written)
    assert {path.name for path in (world.work / LIST_DAY / "logs").iterdir()} == {f"{name}.log" for name in [*QUIET, "again"]}
