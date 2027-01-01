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


NOT_NOW = ["RATE_LIMITED HTTP 429", "PERMANENT HTTP 456", "RATE_LIMITED HTTP 501", "TRANSIENT HTTP 503", "TRANSIENT no complete answer after 60 s", "TRANSIENT ConnectionError: ('Connection aborted.', RemoteDisconnected('closed'))"]


def captures(words: str) -> dict:
    return {"code": 4, "lines": ["REFUSED 2027-01-07:", f"  - 60 codes from sh600000: {words}", "raw payloads kept as evidence"]}


@pytest.mark.parametrize("words", NOT_NOW)
def test_a_closing_capture_that_is_not_answered_is_asked_for_again_the_same_evening(world, words):
    """It cannot be made up. The minute bars, which come from the same vendor, wait behind it."""
    world.plan(capture=[captures(words), captures(words), {}])
    seen = world.watch()
    assert world.run() == 0 and world.at_hour("capture") == ["01-07 16:30", "01-07 17:01", "01-07 17:32"] and world.steps == ["capture", "capture", *QUIET]
    assert any("qt.gtimg.cn did not answer as it should; it is asked again at 17:01 on 01-07." in english(one) for one in seen) and world.status["why"] == []


def test_a_closing_capture_that_is_never_answered(world):
    """Once, and six times more; a new start begins no new count, and nothing else is asked."""
    world.plan(capture=[captures("RATE_LIMITED HTTP 501")])
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] * 7 and world.at_hour("capture")[-1] == "01-07 19:36" and world.status["state"] == "stopped"
        assert all(x in english(world.status) for x in ("was asked 7 times", "HTTP 501", "cannot be made up", "needs a new base", f"base --to {LIST_DAY}"))


def test_after_half_past_eleven_the_closing_capture_is_not_asked_for_again(world):
    world.clock("2027-01-07T22:10:00+08:00")
    world.plan(capture=[captures("TRANSIENT HTTP 503")])
    assert world.run() == 4 and world.at_hour("capture") == ["01-07 22:10", "01-07 22:41", "01-07 23:12"]
    world.clock("2027-01-07T23:45:00+08:00")
    assert world.run() == 4 and len(world.steps) == 3


def test_a_new_start_does_not_shorten_the_half_hour(world):
    world.plan(capture=[captures("RATE_LIMITED HTTP 501"), {}])
    with world.monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(tonight.Evening, "let_rest", lambda self, step: (_ for _ in ()).throw(KeyboardInterrupt))
        world.run()
    world.clock("2027-01-07T16:35:00+08:00")
    assert world.run() == 0 and world.at_hour("capture") == ["01-07 16:30", "01-07 17:01"]


@pytest.mark.parametrize("words", ["ENTITLEMENT HTTP 401", "ENTITLEMENT HTTP 403", "PERMANENT HTTP 451"])
def test_a_closing_capture_that_is_plainly_refused_is_left_alone(world, words):
    """Also when another question of the same run was only not answered."""
    world.plan(capture=[{"code": 4, "lines": ["  - 60 codes from sh600000: RATE_LIMITED HTTP 501", f"  - 60 codes from sh600060: {words}", "  - 60 codes from sh600120: TRANSIENT HTTP 502"]}])
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] and world.status["state"] == "stopped"
        assert all(x in english(world.status) for x in ("qt.gtimg.cn has refused this computer", "The chain of daily tables ends here; it needs a new base", f"base --to {LIST_DAY}"))


def test_a_capture_whose_first_questions_failed_and_were_answered_later(world):
    world.plan(capture=[{"lines": ['"healed_requests": ["60 codes from sh600000: ENTITLEMENT HTTP 403"]']}])
    assert world.run() == 0 and world.steps == QUIET and not (world.work / "refused.json").exists()


@pytest.mark.parametrize("code, host", [(0, "finance.sina.com.cn"), (4, "datacenter-web.eastmoney.com"), (4, "api.tickflow.org"), (2, "vip.stock.finance.sina.com.cn")])
def test_the_fixed_line_about_who_has_refused(world, code, host):
    """It counts whatever the end of the program is, and for a site that this command does not know."""
    line = f"REFUSED BY {host}: 456"
    world.plan(day=[{"code": code, "lines": ["reading", line, "the last line"]}, {}], ask=[{"code": 3}, {}])
    world.write(world.work / "times.json", {"day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}, "list": {"2026-12-31": 300}, "again": {"2026-12-31": 300}})
    assert world.run() == 0 and world.status["state"] == "listed"
    assert world.at_hour("day") == ["01-07 22:35", "01-08 07:30", *(["01-08 08:14"] if code == 2 else [])]         # there the question of rule 3 was first put in the morning, and said no once
    said = json.loads((world.work / "refused.json").read_text())
    assert list(said) == [host] and said[host]["words"] == line and said[host]["not before"] == "2027-01-08T07:30:00+08:00"


# -- www.szse.cn: how often it is asked --------------------------------------------------------------------------------

CUT = ["the connection was cut, asked again in 5 s: ('Connection aborted.', ConnectionResetError(104))", "the connection was cut, asked again in 20 s: ('Connection aborted.', ConnectionResetError(104))"]
NO_LIST = "stock_info_sz_delist failed: ConnectionError: ('Connection aborted.', ConnectionResetError(104))"
BLOCKED = "stock_info_sz_delist failed: HTTPError: 403 Client Error: Forbidden for url"


def asked(world) -> int:
    return json.loads((world.work / f"counts/{LIST_DAY}.json").read_text())["www.szse.cn"]


@pytest.mark.parametrize("lines, code, much", [([], 0, 1), (CUT[:1], 0, 2), (CUT, 0, 3)])
def test_the_questions_to_the_exchange_are_those_that_the_log_shows(world, lines, code, much):
    world.plan(register=[{"lines": lines, "code": code}])
    assert world.run() == 0 and asked(world) == much


def test_cut_three_times_and_again_three_times(world):
    """Six questions, half an hour apart; then no more, however often this is started."""
    world.plan(register=[{"lines": [*CUT, NO_LIST], "code": 3}])
    for _ in range(2):
        assert world.run() == 4 and asked(world) == 6 and world.at_hour("register") == ["01-07 18:06", "01-07 18:37"]
        assert "www.szse.cn was asked 6 times tonight" in english(world.status)


def test_a_new_start_waits_for_the_exchange_too(world):
    world.plan(register=[{"lines": [*CUT, NO_LIST], "code": 3}, {}])
    with world.monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        real = tonight.Evening.let_rest
        m.setattr(tonight.Evening, "let_rest", lambda self, step: (_ for _ in ()).throw(KeyboardInterrupt) if self.rests(step)[0] else real(self, step))
        world.run()
    assert world.run() == 0 and world.at_hour("register") == ["01-07 18:06", "01-07 18:37"] and asked(world) == 4


def test_the_exchange_refuses_in_the_evening_and_answers_in_the_morning(world):
    """One question was put, so the run of the morning may put its three."""
    world.write(world.work / "times.json", {"flows": {"2026-12-31": 60}, "day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}, "list": {"2026-12-31": 60}, "again": {"2026-12-31": 60}})
    world.plan(register=[{"lines": [BLOCKED], "code": 3}, {"lines": CUT}])
    world.run()
    assert world.at_hour("register") == ["01-07 18:06", "01-08 07:30"] and asked(world) == 4 and world.steps[3:6] == ["register", "flows", "day"]
    assert json.loads((world.work / "refused.json").read_text())["www.szse.cn"]["refused"] is True


def test_a_run_that_was_killed_has_asked_as_often_as_it_may(world):
    world.plan(register=[{"hang": True}, {}])
    pid = world.start()
    world.until("register")
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    assert asked(world) == 3 and world.run() == 0 and asked(world) == 4


def test_a_log_that_cannot_be_read(world):
    def unreadable(log, since):
        raise PermissionError(log)
    world.plan(register=[{"lines": CUT[:1]}])
    real = tonight.Evening.asked_szse

    def asked_szse(self, *args):
        with world.monkeypatch.context() as m:
            m.setattr(tonight, "printed", unreadable)
            real(self, *args)
    world.monkeypatch.setattr(tonight.Evening, "asked_szse", asked_szse)
    assert world.run() == 0 and asked(world) == 3


@pytest.mark.parametrize("most, a_run, runs", [(6, 3, 2), (5, 3, 1), (2, 3, 0), (9, 3, 3), (6, 4, 1)])
def test_how_often_the_exchange_may_be_asked_stands_in_two_places(world, most, a_run, runs):
    """No run begins that could go beyond."""
    world.monkeypatch.setattr(tonight, "SZSE_QUESTIONS", most)
    world.monkeypatch.setattr(tonight, "SZSE_A_RUN", a_run)
    world.plan(register=[{"lines": [*CUT, NO_LIST], "code": 3}])
    assert world.run() == 4 and world.steps.count("register") == runs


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
