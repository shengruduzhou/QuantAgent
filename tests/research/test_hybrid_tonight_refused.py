"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: who refuses, and what is void."""
from __future__ import annotations

import json
import os
import signal
import time

import pytest

from hybrid_tonight_world import ended, english, HEARTBEAT, LIST_DAY, QUIET, tonight, World, world  # noqa: F401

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


ONCE = "The list has not been computed a second time yet; until both agree it is not shown."


@pytest.mark.parametrize("how, words", [({"code": 8, "words": "REFUSED: another card"}, "another card"), ({"code": 1, "words": "ValueError: no"}, "ValueError: no"), ({"nothing": True}, "does not say what came of the second computation")])
def test_a_second_computation_that_has_ended_by_itself_without_an_answer(world, how, words):
    """Nobody foresaw that. It is not begun again, neither tonight nor by the next evening, which goes on all the same; only the ledger proves it, and not that the program has ended well."""
    world.plan(list=[{}, how, {}])
    assert world.run() == 4 and world.steps == QUIET and world.status["state"] == "stopped" and world.status["step"]["en"] == "computing the list again to check it" and words in english(world.status)
    code = how.get("code", 0)
    last = f"The program of the second computation has ended by itself with exit code {code} and is not begun again, until 22:00 on 01-14; what is not done by then is void."
    for now in (None, "2027-01-08T09:20:00+08:00"):
        if now:
            world.clock(now)
        assert world.run() == 75 and world.steps == QUIET and world.status["state"] == "stopped" and english(world.status) == f"{ONCE} {last}"
    world.clock("2027-01-08T16:30:00+08:00")
    assert world.run() == 0 and world.steps.count("list") == 2 and "late" not in world.steps and f"{LIST_DAY}: {last}" in english(world.status)


def cut_short(world) -> None:
    """The computer goes out during the second computation."""
    pid = world.start()
    world.until("list", 2)
    assert world.status["state"] == "collecting" and ONCE in english(world.status)
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    assert json.loads((world.work / LIST_DAY / "steps/again.json").read_text())["code"] is None                 # written down before it began


@pytest.mark.parametrize("now, first", [("2027-01-07T23:30:00+08:00", "list"), ("2027-01-08T09:20:00+08:00", "list"), ("2027-01-08T12:00:00+08:00", "list"), ("2027-01-08T16:30:00+08:00", "capture"), ("2027-01-14T16:30:00+08:00", "capture")])
def test_a_second_computation_that_was_cut_short_is_made_by_the_next_start(world, now, first):
    """With the same inputs, and before anything else but the closing capture, until 22:00 of the next signal day; nobody is asked. Cut short once more it is begun once more."""
    world.plan(list=[{}, {"hang": True}, {"code": 137}, {}])
    for day in ("2027-01-08", "2027-01-11", "2027-01-12", "2027-01-13") if now > "2027-01-14" else ():
        world.publish(day)
    cut_short(world)
    world.clock(now)
    before, seen = len(world.steps), world.watch()
    world.run()
    if world.steps[before:].count("list") < 2:               # started after 09:15 nobody waits ten minutes: the start after that one makes it
        assert now.startswith("2027-01-08") and world.status["state"] == "stopped" and "The next start makes it by itself before anything else, until 22:00 on 01-14" in english(world.status)
        world.run()
    after = world.steps[before:]
    assert after[:2 + (first == "capture")] == ([first] if first == "capture" else []) + ["list", "list"] and {one["argv"][one["argv"].index("--inputs") + 1] for one in world.calls if one["step"] == "list"} >= {str(world.work / LIST_DAY / "inputs_1")}
    told = [english(one) for one in seen]
    if first == "capture":
        assert any("First the second computation of the list of 2027-01-07, which was not finished." in one for one in told) and "The list of 2027-01-07 has now been computed a second time, and both agree." in english(world.status)
        assert ("late" in after) is (now < "2027-01-14")     # it counts now; on a list day nobody looks at late entries
    else:
        assert world.status["state"] == "listed" and world.status["why"] == []


def test_a_second_computation_that_nobody_made_in_time(world):
    """From 22:00 of the next signal day on the evening is void; the program of that day's list writes the line."""
    world.plan(list=[{}, {"hang": True}, {}])
    cut_short(world)
    world.clock("2027-01-14T22:00:00+08:00")
    assert world.run("--day", LIST_DAY) == 75 and world.steps == QUIET and world.status["state"] == "no list" and "was not made by 22:00 of the next signal day. That evening is void" in english(world.status)


def test_a_late_second_computation_that_gives_another_result(world):
    world.plan(list=[{}, {"hang": True}, {"code": 8, "void": True}])
    cut_short(world)
    world.clock("2027-01-08T16:30:00+08:00")
    assert world.run() == 0 and "late" not in world.steps and "The second computation of the list of 2027-01-07 gave another result. That evening is void" in english(world.status)


@pytest.mark.parametrize("code", [0, 7])
def test_nobody_is_told_of_a_list_before_both_computations_agree(world, code):
    """Not even whether there is one; also when the evening ends in between."""
    world.plan(list=[{"code": code}, {"code": code, "minutes": 9}])
    seen = world.watch()
    assert world.run() == 0 and world.status["state"] == ("kept" if code else "listed")
    whole = [(one["state"], english(one)) for one in seen]
    assert all(state == "collecting" and "within the limits" not in words for state, words in whole[:-1]) and [words for _, words in whole[:-1]][-1] == ONCE


def test_a_second_computation_that_ends_after_the_evening(world):
    world.publish(LIST_DAY)
    world.minutes("2027-01-07", [LIST_DAY])
    world.folder(LIST_DAY)
    world.clock("2027-01-08T07:00:00+08:00")
    world.plan(inputs=[{"minutes": 80}], list=[{"minutes": 44}, {"minutes": 20, "crawl": 4, "status": str(world.book / "status.json")}])
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    assert world.run() == 0 and world.status["state"] == "listed" and world.status["at"] > "2027-01-08T09:15"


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
    world.plan(day=[{"lines": ["REFUSED BY finance.sina.com.cn: 456", "finance.sina.com.cn is not asked any more after HTTP 456"]}, {}], ask=[{"code": 3}, {}])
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
    """Every half hour, six times, then every hour until half past eleven; a new start begins no new count, and nothing else is asked."""
    world.plan(capture=[captures("RATE_LIMITED HTTP 501")])
    for _ in range(2):
        assert world.run() == 4 and world.steps == ["capture"] * 10 and world.at_hour("capture")[-4:] == ["01-07 19:36", "01-07 20:37", "01-07 21:38", "01-07 22:39"] and world.status["state"] == "stopped"
        assert all(x in english(world.status) for x in ("was asked 10 times", "HTTP 501", "cannot be made up", "needs a new base", f"base --to {LIST_DAY}"))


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


FAST = {"flows": {"2026-12-31": 60}, "day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}, "list": {"2026-12-31": 60}, "again": {"2026-12-31": 60}}


def test_a_cut_connection_costs_four_questions_in_the_evening_and_two_in_the_morning(world):
    """A run of three, then one more, which is ended before it asks a second time; the last two are kept for 07:30. Then no more, however often this is started. What needs no register goes on meanwhile."""
    world.plan(register=[{"slowly": [*CUT, NO_LIST], "code": 3}])
    for _ in range(2):
        world.run()
        assert asked(world) == 6 and world.at_hour("register") == ["01-07 18:06", "01-07 18:37", "01-08 07:30"] and world.status["state"] == "stopped"
        assert "www.szse.cn was asked 6 times tonight; 6 times is the most on one evening" in english(world.status) and world.at_hour("flows") == ["01-07 22:00"]


def test_the_two_questions_of_the_morning_can_still_make_the_list(world):
    world.write(world.work / "times.json", FAST)
    world.plan(register=[{"slowly": [*CUT, NO_LIST], "code": 3}, {"slowly": [*CUT, NO_LIST], "code": 3}, {"lines": CUT[:1]}])
    seen = world.watch()
    assert world.run() == 0 and world.status["state"] == "listed" and asked(world) == 6 and world.at_hour("register")[-1] == "01-08 07:30"
    assert any("www.szse.cn was asked 4 times tonight; the last 2 questions are kept for 07:30." in english(one) and one["next try"] == "2027-01-08T07:30:00+08:00" for one in seen)


@pytest.mark.parametrize("line", ["stock_info_sz_delist failed: BadZipFile: File is not a zip file", "stock_info_sz_delist failed: ValueError: Excel file format cannot be determined, you must specify an engine manually.", "stock_info_sz_delist failed: StopIteration: "])
def test_a_page_of_words_from_the_exchange_is_a_refusal_for_now(world, line):
    """An answer that is no list. One question, and the next one in the morning, as after 403; the list can still be made."""
    world.write(world.work / "times.json", FAST)
    world.plan(register=[{"lines": [line], "code": 3}, {}])
    assert world.run() == 0 and world.status["state"] == "listed" and world.at_hour("register") == ["01-07 18:06", "01-08 07:30"] and asked(world) == 2 and world.at_hour("flows") == ["01-07 22:00"]


@pytest.mark.parametrize("code", [3, 75])
def test_when_shanghai_gives_nothing_the_other_exchange_was_asked_once(world, code):
    """The lines before that were about Shanghai. 75: one exchange gave nothing, as 3 said before."""
    world.plan(register=[{"lines": [CUT[0], "stock_info_sh_delist failed: ConnectionError: closed"], "code": code}, {}])
    assert world.run() == 0 and world.status["state"] == "listed" and asked(world) == 2 and world.at_hour("register") == ["01-07 18:06", "01-07 18:37"]


def test_a_new_start_waits_for_the_exchange_too(world):
    world.plan(register=[{"lines": [*CUT, NO_LIST], "code": 3}, {}])
    with world.monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        real = tonight.Evening.let_rest
        m.setattr(tonight.Evening, "let_rest", lambda self, step: (_ for _ in ()).throw(KeyboardInterrupt) if self.rests(step)[0] else real(self, step))
        world.run()
    assert world.run() == 0 and world.at_hour("register") == ["01-07 18:06", "01-07 18:37"] and asked(world) == 4


def test_the_exchange_refuses_in_the_evening_and_answers_in_the_morning(world):
    """One question was put, so the run of the morning may put its three."""
    world.write(world.work / "times.json", FAST)
    world.plan(register=[{"lines": [BLOCKED], "code": 3}, {"lines": CUT}])
    world.run()
    assert world.at_hour("register") == ["01-07 18:06", "01-08 07:30"] and asked(world) == 4 and world.steps[2:6] == ["register", "flows", "register", "day"]
    assert json.loads((world.work / "refused.json").read_text())["www.szse.cn"]["refused"] is True


def test_a_run_that_was_killed_has_asked_what_its_log_shows(world):
    """It was counted before it began, and each line when it came."""
    world.plan(register=[{"lines": CUT[:1], "first": True, "hang": True}, {}])
    pid = world.start()
    world.until("register")
    for _ in range(1000):
        if asked(world) == 2:
            break
        time.sleep(0.005)
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    assert asked(world) == 2 and world.run() == 0 and asked(world) == 3


def test_a_log_that_cannot_be_read(world):
    """Nobody knows then how often the exchange was asked: it is not asked again by this start."""
    real = tonight.printed
    world.monkeypatch.setattr(tonight, "printed", lambda log, since: (_ for _ in ()).throw(PermissionError(log)) if log.name == "register.log" else real(log, since))
    world.plan(register=[{"lines": CUT[:1]}])
    assert world.run() == 4 and asked(world) == 1 and world.steps.count("register") <= 1 and "PermissionError" in english(world.status)


@pytest.mark.parametrize("most, kept, runs", [(6, 2, 3), (4, 1, 2), (1, 0, 1), (9, 3, 3), (3, 3, 1)])
def test_how_often_the_exchange_may_be_asked_stands_in_two_places(world, most, kept, runs):
    """It is never asked once more than that."""
    world.monkeypatch.setattr(tonight, "SZSE_QUESTIONS", most)
    world.monkeypatch.setattr(tonight, "SZSE_KEPT", kept)
    world.plan(register=[{"slowly": [*CUT, NO_LIST], "code": 3}])
    assert world.run() == 4 and world.steps.count("register") == runs and asked(world) == most


@pytest.mark.parametrize("step, line", [("day", "rate limited to 1 question a second"), ("day", "the folder 2027-01-06 was made after HTTP 429 and is whole"), ("minutes", "600000.SH: the rate limit of 1 a second was kept"), ("flows", "rate-limit: 3 s")])
def test_words_that_are_no_refusal(world, step, line):
    """The folder of the day says who has refused in one fixed line, the others by a code; a pause between two questions is nothing of the kind."""
    world.plan(**{step: [{"lines": [line]}]}, ask=[{"code": 3}, {}])
    assert world.run() == 0 and not (world.work / "refused.json").exists() and world.at_hour("day") == ["01-07 22:35", "01-07 23:57"]


@pytest.mark.parametrize("step, line, again", [("minutes", "600000.SH HTTP 451", []), ("flows", "margin 2027-01-06: stopped after 1 failures in a row, the last one: HTTP 451", []),
                                               ("register", "stock_info_sz_delist failed: HTTPError: 451 Client Error: Unavailable For Legal Reasons for url", ["01-08 07:30"])])
def test_451_is_a_refusal_like_any_other(world, step, line, again):
    """Nobody asks that site again before the morning: neither the same step nor, for the flow tables, the folder of the day, which asks the same one."""
    world.plan(**{step: [{"code": {"minutes": 1, "flows": 4, "register": 3}[step], "lines": [line]}, {}]})
    world.run()
    assert world.at_hour(step)[1:] == again and [one["refused"] for one in json.loads((world.work / "refused.json").read_text()).values()] == [True]
    assert step != "flows" or world.at_hour("day") == ["01-08 07:30"]


def test_minute_bars_whose_site_refuses(world):
    world.plan(minutes=[{"code": 1, "lines": ["600000.SH HTTP 501"]}])
    assert world.run() == 0 and world.steps == QUIET and "web.ifzq.gtimg.cn has refused" in english(world.status)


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
    assert world.run() == 0 and world.at_hour("day") == ["01-07 22:35", "01-07 23:13", "01-07 23:51", "01-08 00:29", "01-08 07:21", "01-08 07:59" if "06:00" in until else "01-08 08:22"]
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
