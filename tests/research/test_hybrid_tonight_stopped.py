"""scripts/hybrid_tonight.py with the stand-ins of hybrid_tonight_world.py: a program that fails or hangs, and a command that is stopped, killed and started again."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pandas as pd
import pytest

from hybrid_tonight_world import ended, english, gone, HEARTBEAT, LIST_DAY, QUIET, SECRET, tonight, with_a_list, world  # noqa: F401

# -- a program does not do what it should -------------------------------------------------------------------------------

@pytest.mark.parametrize("step", ["register", "flows", "day", "inputs", "ask", "list"])
def test_a_program_that_fails_stops_the_evening_with_its_last_words(world, step):
    """Nothing after it runs; the words have no folder of this computer and no credential. Later it goes on there."""
    code = {"day": 1}.get(step, 8)
    world.plan(**{step: [{"code": code, "words": f"REFUSED: /home/somebody/runtime/data/x.parquet and ~/y.csv of 2027/01 with {SECRET}"}, {}]})
    assert world.run() == 4
    assert world.steps == QUIET[:QUIET.index(step) + 1]
    last = world.status
    assert last["state"] == "stopped" and last["step"] == tonight.pair(tonight.STEPS[step].zh, tonight.STEPS[step].en)
    assert last["why"][0]["en"] == f"The program ended with exit code {code}."
    words = "the tables do not reach the day" if step == "inputs" else "no block trades of today" if step == "ask" else "In the program's words: REFUSED: x.parquet and y.csv of 2027/01 with [SOME_API_KEY]"
    assert last["why"][1]["en"] == words                   # where the program has told its reason in both languages, that one
    assert world.run() == 0 and sorted(world.steps) == sorted([*QUIET, step])


@pytest.mark.parametrize("step, limit", [("minutes", 150), ("register", 30), ("flows", 60), ("day", 90), ("inputs", 90), ("ask", 20), ("list", 45), ("late", 60)])
def test_a_program_that_hangs_is_ended_at_its_limit(world, step, limit):
    """Meanwhile the status file says every five minutes that somebody is at work: the stand-in looks."""
    if step == "late":
        with_a_list(world)
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    world.plan(**{step: [{"crawl": 99, "status": str(world.book / "status.json")}]})
    assert world.run() == 4
    last = world.calls[-1]
    assert last["step"] == step and gone(last["pid"]) and world.status["state"] == "stopped"
    assert english(world.status) == f"This step took longer than {limit} minutes and was ended."
    took = pd.Timestamp((world.at / "clock").read_text()) - pd.Timestamp(last["at"])
    assert pd.Timedelta(minutes=limit) < took <= pd.Timedelta(minutes=limit + 10)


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


@pytest.mark.parametrize("before, state, last", [(0, "no list", "01-08 08:24"), (1, "listed", "01-08 09:14")])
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
    assert world.run() == 0 and world.steps == ["capture", "register", "flows", "day", "late", "late"] and world.status["state"] == "waiting"
    assert any("In the program's words: the card could not be opened" in english(one) for one in seen)


# -- stopped, killed, started again --------------------------------------------------------------------------------------

def test_started_again_after_every_single_step(world):
    """Each step runs exactly once, whenever the command was stopped in between."""
    run, starts = tonight.Evening.run, 0

    def one_step_only(self, *args, **how):
        run(self, *args, **how)
        raise KeyboardInterrupt
    world.monkeypatch.setattr(tonight.Evening, "run", one_step_only)
    while (n := len(world.calls)) < len(QUIET):
        with pytest.raises(KeyboardInterrupt):
            world.run()
        starts += 1
        assert len(world.calls) == n + 1
    assert world.run() == 0 and world.steps == QUIET and starts == len(QUIET) and world.status["state"] == "listed"


def test_started_again_while_it_waits_for_another_try(world):
    world.plan(no_rows_until="2027-01-08T07:30:00+08:00")
    wait = tonight.Evening.wait

    def not_now(self, until, state="collecting", **how):
        if state == "refused for now":
            raise KeyboardInterrupt
        wait(self, until, state, **how)
    with world.monkeypatch.context() as some:
        some.setattr(tonight.Evening, "wait", not_now)
        with pytest.raises(KeyboardInterrupt):
            world.run()
    world.clock("2027-01-08T01:00:00+08:00")
    assert world.run() == 0 and world.steps == [*QUIET[:7], "day", "inputs", "ask", "list", "list"] and world.at_hour("day")[1] == "01-08 07:30"


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
@pytest.mark.parametrize("step", ["capture", "minutes", "register", "flows", "day", "inputs", "ask", "list", "again", "late"])
def test_killed_during_every_step(world, step, how):
    """Nothing lives on, neither the program nor what it has started; the next start goes on with that step."""
    if step == "late":
        with_a_list(world)
    whole, name, number = ["capture", "register", "flows", "day", "late"] if step == "late" else QUIET, {"again": "list"}.get(step, step), 1 + (step == "again")
    world.plan(**{name: [*[{}] * (number - 1), {"hang": True, "stubborn": step == "day"}, {}]})
    pid = world.start()
    try:
        one = world.until(name, number)
        time.sleep(0.05)
    finally:
        os.kill(pid, how)
    assert ended(pid) == (4 if how == signal.SIGTERM else -9)
    assert all(gone(x) for x in (one["pid"], one["below"], one["keeper"]))
    if how == signal.SIGTERM:
        assert world.status["state"] == "stopped" and "run again, it goes on where it stopped" in english(world.status)
    assert world.run() == 0 and world.status["state"] == ("waiting" if step == "late" else "listed")
    assert sorted(world.steps) == sorted([*whole, name])
    aside = sorted(path.name for path in (world.work / "aside").glob("*"))
    assert [x.split("_", 1)[1] for x in aside] == {"day": [f"{LIST_DAY}.abcd"]}.get(step, [])             # the program of the inputs goes on with what it has finished


def killed_with_its_keeper(world, **how) -> dict:
    """The command and the keeper are killed at the same moment, in the middle of the inputs: the kernel ends the program, and what it has started lives on."""
    world.plan(inputs=[{"hang": True, **how}, {}])
    pid = world.start()
    one = world.until("inputs")
    os.kill(one["keeper"], signal.SIGSTOP)
    os.kill(pid, signal.SIGKILL)
    ended(pid)
    os.kill(one["keeper"], signal.SIGKILL)
    assert gone(one["pid"]) and gone(one["keeper"]) and tonight.process(one["below"]) is not None
    return one


def test_the_next_start_ends_what_was_left(world):
    one = killed_with_its_keeper(world, named=True)
    assert world.run() == 0 and gone(one["below"]) and world.status["state"] == "listed" and not list((world.work / "running").iterdir())


def test_what_is_not_certainly_ours_is_named_and_left_alone(world):
    """Nothing begins beside it; once somebody has ended it the evening goes on."""
    one = killed_with_its_keeper(world)
    for _ in range(2):
        assert world.run() == 4 and world.steps == QUIET[:6] and tonight.process(one["below"]) is not None
        assert f"{one['below']} (sleep 600)" in english(world.status) and "hybrid_evening.py" in english(world.status)
    os.kill(one["below"], signal.SIGKILL)
    assert gone(one["below"]) and world.run() == 0 and world.status["state"] == "listed"


def test_a_keeper_that_is_killed_alone(world):
    """The command itself then ends what its program has started."""
    world.plan(inputs=[{"hang": True, "named": True}, {}])
    pid = world.start()
    one = world.until("inputs")
    os.kill(one["keeper"], signal.SIGKILL)
    assert ended(pid) == 4 and gone(one["pid"]) and gone(one["below"]) and not list((world.work / "running").iterdir())
    assert world.run() == 0


@pytest.mark.parametrize("what", ["started", "folder", "boot", "ours"])
def test_when_a_process_is_ours(world, what):
    """A process of this test stands for one whose number was written down. One that began at another moment, or before the computer was started again, has the number by chance: it is nobody's business, and nothing waits for it."""
    other = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time; time.sleep(600)", str(world.data)], start_new_session=True)
    try:
        now = tonight.process(other.pid)
        assert now.session == other.pid and now.mine
        world.write(world.work / "running/day_1.json", {"session": other.pid, "started": now.started + (what == "started"), "boot": "another" if what == "boot" else tonight.BOOT.read_text().strip(), "program": "hybrid_evening.py",
                                                  "folders": [str(world.data) if what != "folder" else "/nowhere"]})
        code = world.run()
        if what == "ours":
            assert code == 0 and other.wait(5) == -signal.SIGTERM
        else:
            by_chance = what != "folder"
            assert code == (0 if by_chance else 4) and other.poll() is None and world.steps == (QUIET if by_chance else ["capture"])                       # that one cannot be made up
            assert (str(other.pid) in english(world.status)) is not by_chance and (list((world.work / "running").iterdir()) == []) is by_chance
    finally:
        other.kill()
        other.wait()


def test_a_hangup_that_was_closed_off_stays_closed_off(world):
    """As under nohup. What the command finds open it takes, and gives back at its end."""
    real, during = tonight.Evening.capture, []
    world.monkeypatch.setattr(tonight.Evening, "capture", lambda self: (during.append(signal.getsignal(signal.SIGHUP)), real(self))[1])
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        world.run()
        assert during == [signal.SIG_IGN] and signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        world.run()
        assert callable(during[1]) and signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before)


def test_reasons_of_a_refusal_are_told_without_folders(world):
    long = "x" * 900
    world.plan(ask=[{"code": 3, "says": [{"zh": f"缺 {world.at}/a/b.parquet", "en": f"{long} lacks {world.at}/a/b.parquet"}]}])
    assert world.run() == 0 and english(world.status) == f"{long} lacks b.parquet" and world.status["why"][0]["zh"] == "缺 b.parquet"


def test_ended_while_it_waits(world):
    """Here the clock is the real one, as far as waiting goes."""
    world.monkeypatch.setattr(tonight.Clock, "sleep", lambda self, much, stop: [time.sleep(0.01) for _ in range(500) if not stop()])
    pid = world.start()
    world.until("register")
    time.sleep(0.3)
    os.kill(pid, signal.SIGTERM)
    assert ended(pid) == 4 and world.status["state"] == "stopped" and "flows" not in world.steps


def test_waiting_by_the_real_clock_ends_at_a_signal():
    clock, asked = tonight.Clock(), []
    threading.Timer(0.1, lambda: asked.append(1)).start()
    began = time.monotonic()
    clock.sleep(pd.Timedelta(minutes=5), lambda: bool(asked))
    assert time.monotonic() - began < 3 and abs(clock.now() - pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)) < pd.Timedelta(seconds=5)


def test_a_second_start_says_so_and_does_nothing(world, capsys):
    world.plan(register=[{"hang": True}])
    pid = world.start()
    world.until("register")
    world.monkeypatch.setattr(tonight, "LOCK_WAIT", 0.1)
    before = world.status
    assert world.run() == 0 and "another evening command is running" in capsys.readouterr().out
    assert world.steps == QUIET[:3] and world.status == before
    os.kill(pid, signal.SIGTERM)
    assert ended(pid) == 4


def test_an_error_of_its_own_is_said(world):
    (world.data / "u0/pit/delisting_fresh").mkdir()
    (world.data / "u0/pit/delisting_fresh/delisting_manifest.json").write_text("{half")
    assert world.run() == 4 and world.status["state"] == "stopped" and "This command itself has failed" in english(world.status)
