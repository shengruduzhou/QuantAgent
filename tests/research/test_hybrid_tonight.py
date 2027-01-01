"""scripts/hybrid_tonight.py with small stand-ins for the programs it calls, and a clock in a file that they move. No network, no card, nothing of the real runtime."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from quantagent.research import hybrid_evening_list as lists
from quantagent.research.trial_ledger import TrialLedger

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hybrid_tonight", REPO / "scripts/hybrid_tonight.py")
tonight = importlib.util.module_from_spec(spec)
sys.modules["hybrid_tonight"] = tonight
spec.loader.exec_module(tonight)

LIST_DAY, BEFORE = "2027-01-07", "2027-01-06"
QUIET = ["capture", "minutes", "register", "flows", "day", "inputs", "ask", "list", "list"]
SECRET = "not-for-anybodys-eyes-4711"

HEARTBEAT = tonight.HEARTBEAT

#: What the programs do as far as this command can see it. plan.json: for each step what its calls do, one after the other, the last one for all that follow: {"code", "minutes", "words", "hang", "stubborn", "crawl", "nothing"};
#: "no rows until": the hour until which one flow table is not published and rule 3 therefore says no; "cannot stand": days whose first folder the evening's program refuses.
STAND_IN = r'''
import datetime as dt, json, os, sys, time                # few and early: this starts some hundred times
from pathlib import Path
world = Path(os.environ["TONIGHT_WORLD"])
data, plan = world / "data", json.loads((world / "plan.json").read_text())
name, argv = Path(sys.argv[0]).stem, sys.argv[2:]
step = {"u0_eod_snapshot": "capture", "u0_minute_bars": "minutes", "u0_pit_intervals": "register", "u0_flow_tables": "flows"}.get(name) or sys.argv[1]
def given(option):
    return argv[argv.index("--" + option) + 1] if "--" + option in argv else None
def now():
    return dt.datetime.fromisoformat((world / "clock").read_text())
def write(path, what):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("." + path.name + ".new")
    partial.write_text(what if isinstance(what, str) else json.dumps(what, ensure_ascii=False))
    os.replace(partial, path)
def pass_(minutes):
    write(world / "clock", (now() + dt.timedelta(minutes=minutes)).isoformat())
calls = [json.loads(x) for x in (world / "calls.jsonl").read_text().splitlines()] if (world / "calls.jsonl").exists() else []
before = len([x for x in calls if x["step"] == step])
mine = plan.get(step, [{}])
do = mine[min(before, len(mine) - 1)]
below = None
if do.get("hang"):
    import signal, subprocess
    below = subprocess.Popen(["/bin/sleep", "600"])
with (world / "calls.jsonl").open("a") as log:
    log.write(json.dumps({"step": step, "at": now().isoformat(), "argv": argv, "pid": os.getpid(), "keeper": os.getppid(), "below": below and below.pid, "nice": os.nice(0), "secret": os.environ.get("SOME_API_KEY"),
                          "env": sorted(os.environ), "free lock": [x for x in os.listdir("/proc/self/fd") if os.path.realpath("/proc/self/fd/" + x).endswith("tonight.lock")]}) + "\n")
day = given("day") or now().date().isoformat()
half = None
if step in ("day", "inputs"):
    out = Path(given("out"))
    if out.exists():
        sys.exit(f"{out} is there")
    half = out.with_name(f".{out.name}.abcd" if step == "day" else f"{out.name}.unfinished")
    half.mkdir(parents=True)
    (half / "part").write_text("x")
if do.get("stubborn"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
while do.get("hang"):
    time.sleep(0.01)
for _ in range(do.get("crawl", 0)):
    status, was = Path(do["status"]), now()
    pass_(5)
    for _ in range(400):
        if dt.datetime.fromisoformat(json.loads(status.read_text())["at"]) > was:
            break
        time.sleep(0.005)
    else:
        sys.exit("nobody has said for five minutes that somebody is at work")
pass_(do.get("minutes", {"capture": 1, "minutes": 95, "register": 1, "flows": 5, "day": 8, "inputs": 28, "ask": 1, "list": 2, "late": 3}[step]))
code = do.get("code", 0)
closed = plan.get("no rows until")
closed = bool(closed) and now() < dt.datetime.fromisoformat(closed)
def status():
    folder, half_an_hour = data / "u0/flows/evenings", now() + dt.timedelta(minutes=30)
    first = not list(folder.glob(f"*/{day}_status_*.json"))
    open_ = {"settled": False, "ask again from": plan["no rows until"] if closed else half_an_hour.isoformat()}
    settled = {"settled": True}
    write(folder / now().date().isoformat() / f"{day}_status_{now():%H%M%S}.json", {"day": day, "retrieved_at": now().isoformat(), "tables": {"margin": settled, "block_trades": open_ if closed or first or plan.get("never settled") else settled}})
def say(answer):
    target = Path(given("say"))
    if target.exists():
        sys.exit("refusing to write")
    write(target, {"day": day, "rehearsal": "--rehearse" in argv, "score": not answer, "against": answer, "marks": [], "told": []})
if "words" in do:
    print("first something else")
    print(do["words"], file=sys.stderr)
if code == 1 or (code == 2 and step == "day"):
    if half:
        __import__("shutil").rmtree(half)              # as the real ones do, unless they are killed
    sys.exit(code)
if do.get("nothing"):
    sys.exit(0)
if step == "capture" and not code:
    write(data / f"u0/eod_snapshots/published/{now().date()}/manifest.json", {})
if step == "minutes":
    five = sorted(p.parent.name for p in (data / "u0/eod_snapshots/published").glob("*/manifest.json"))[-5:]
    write(data / f"u0/minute_1m/live/{(now() + dt.timedelta(hours=1)).date()}/checks.json", {"covered": dict.fromkeys(five, 1.0)})
if step == "register" and not code:
    write(data / "u0/pit/delisting_fresh/delisting_manifest.json", {"accepted_at": now().astimezone(dt.timezone.utc).isoformat()})
if step == "flows" and code in (0, 4):
    status()
if step == "day":
    on = json.loads((Path(given("on")) / "manifest.json").read_text())
    if on["the evening's program refuses"]:
        sys.exit(2)
    status()
    write(half / "more.json", {"holders": {"fetched up to": plan.get("holders", now().isoformat())}})
    refuses = "panel does not reach it" if day in plan.get("cannot stand", []) and out.name == day else None
    write(half / "manifest.json", {"kind": "day", "day": day, "made at": now().astimezone(dt.timezone.utc).isoformat(), "the evening's program refuses": refuses})
    os.rename(half, out)
if step == "inputs":
    if code:
        say([{"zh": "表没有到当天", "en": "the tables do not reach the day"}])
    else:
        write(half / "manifest.json", {"day": day, "files": {"inputs.npz": f"of {out}"}})
        os.rename(half, out)
if step == "ask":
    code = code or (3 if closed else 0)
    say([{"zh": "大宗交易缺当天", "en": "no block trades of today"}] if code else [])
if step in ("list", "late"):
    book = Path(given("book"))
    day = json.loads((Path(given("inputs")) / "manifest.json").read_text())["day"]
if step == "list" and code in (0, 7):
    kept = {"zh": "没有名单能满足限制", "en": "no list is within the limits"}
    write(book / f"lists/{day}/list.json", {"verdict": "NO LIST WITHIN THE LIMITS" if code else "LIST", "why there is no list": kept if code else None})
if step == "late":
    import importlib.util
    spec = importlib.util.spec_from_file_location("trial_ledger", os.environ["TONIGHT_LEDGER"])
    sys.modules["trial_ledger"] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TrialLedger(book / "ledger.jsonl").record_trial("hybrid_evening_tries", "late", "late", "abc", "def", {"signal": day}, {}, "LATE ENTRIES", trials=0)
sys.exit(code)
'''


def sessions_with(list_day: str, closed: set[str] = frozenset()) -> pd.DatetimeIndex:
    """Weekdays since the study's first signal day, without the ``closed`` ones, and some others left out long ago so that ``list_day`` is one of every fifth."""
    days = pd.bdate_range(lists.FIRST_SIGNAL_DAY, "2027-03-31")
    days = days[~days.strftime("%Y-%m-%d").isin(closed)]
    extra = days.get_loc(pd.Timestamp(list_day)) % 5
    return days.delete(range(100, 100 + extra))


class World:
    """A data folder, a book and the stand-ins, on the afternoon of a session."""

    def __init__(self, at: Path, monkeypatch, list_day: str = LIST_DAY, closed: set[str] = frozenset({"2027-01-01"}), newest: str = BEFORE, now: str = "2027-01-07T16:30:00+08:00"):
        self.at, self.data, self.book, self.work = at, at / "data", at / "paper/hybrid_evening", at / "data/u0/hybrid_evening/tonight"
        self.sessions = sessions_with(list_day, closed)
        scripts, pit = at / "checkout/scripts", self.data / "u0/pit"
        scripts.mkdir(parents=True)
        pit.mkdir(parents=True)
        for name in ("u0_eod_snapshot", "u0_minute_bars", "u0_pit_intervals", "u0_flow_tables", "hybrid_later_tables", "hybrid_evening"):
            (scripts / f"{name}.py").write_text(STAND_IN, encoding="utf-8")
        self.write(at / "checkout/configs/hybrid_evening.json", {"decision": "yes", "decided_by": "the owner", "decided_on": "2027-01-02", "up_to": "2027-12-31"})
        self.write(at / "model/manifest.json", {})
        everyday = pd.date_range(self.sessions[0], self.sessions[-1])
        pd.DataFrame({"trade_date": everyday, "is_open": everyday.isin(self.sessions)}).to_parquet(pit / "trading_calendar.parquet")
        past = [str(d.date()) for d in self.sessions[self.sessions <= newest][-8:]]
        for day in past:
            self.publish(day)
        self.write(self.data / "u0/minute_1m/live/2027-01-02/checks.json", {"covered": dict.fromkeys(past, 1.0)})
        self.folder(newest)
        self.clock(now)
        self.plan()
        monkeypatch.setenv("TONIGHT_WORLD", str(at))
        monkeypatch.setenv("TONIGHT_LEDGER", str(REPO / "src/quantagent/research/trial_ledger.py"))
        monkeypatch.setenv("SOME_API_KEY", SECRET)
        for name, value in {"PROGRAMS": at / "checkout", "available_memory": lambda: 50e9, "free_disk": lambda path: 20e9, "GRACE": 0.3, "LOCK_WAIT": 2.0, "HEARTBEAT": pd.Timedelta(hours=1), "ENVIRONMENT": dict(os.environ)}.items():
            monkeypatch.setattr(tonight, name, value)
        self.monkeypatch = monkeypatch

    @staticmethod
    def write(path: Path, what: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(what), encoding="utf-8")

    def publish(self, day: str) -> None:
        self.write(self.data / f"u0/eod_snapshots/published/{day}/manifest.json", {})

    def folder(self, day: str, kind: str = "base") -> None:
        place = self.data / f"u0/hybrid_evening/{'base_' if kind == 'base' else ''}{day}"
        self.write(place / "more.json", {})
        self.write(place / "manifest.json", {"kind": kind, "day": day, "made at": f"{day}T15:00:00+00:00", "the evening's program refuses": None})

    def clock(self, at: str) -> None:
        (self.at / "clock").write_text(at, encoding="utf-8")

    def plan(self, **what) -> None:
        self.write(self.at / "plan.json", {name.replace("_", " "): one for name, one in what.items()})

    def argv(self, *more: str) -> list[str]:
        return ["--model", str(self.at / "model"), "--allow-network", "--data", str(self.data), "--book", str(self.book), "--work", str(self.work), "--now", str(self.at / "clock"), *more]

    def run(self, *more: str) -> int:
        return tonight.main(self.argv(*more))

    @property
    def calls(self) -> list[dict]:
        path = self.at / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    @property
    def steps(self) -> list[str]:
        return [one["step"] for one in self.calls]

    def at_hour(self, step: str) -> list[str]:
        return [f"{pd.Timestamp(one['at']):%m-%d %H:%M}" for one in self.calls if one["step"] == step]

    @property
    def status(self) -> dict:
        return json.loads((self.book / "status.json").read_text(encoding="utf-8"))

    def watch(self) -> list[dict]:
        """Every status that is written from now on."""
        seen, put = [], tonight.put

        def and_keep(path, text):
            put(path, text)
            if path.name == "status.json":
                seen.append({**json.loads(text), "file": str(path)})
        self.monkeypatch.setattr(tonight, "put", and_keep)
        return seen

    def start(self, *more: str) -> int:
        """The command in a process of its own, which can be killed."""
        pid = os.fork()
        if pid == 0:
            code = 99
            try:
                quiet = os.open(os.devnull, os.O_WRONLY)
                os.dup2(quiet, 1)
                os.dup2(quiet, 2)
                code = self.run(*more)
            finally:
                os._exit(code)
        return pid

    def until(self, step: str, number: int = 1) -> dict:
        """Waits for the beginning of a step, or for its second one; its line in the calls."""
        for _ in range(3000):
            if len(found := [one for one in self.calls if one["step"] == step]) >= number:
                return found[-1]
            time.sleep(0.005)
        raise AssertionError(f"{step} has not begun: {self.steps}")


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def gone(pid: int) -> bool:
    for _ in range(600):
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            return True
        time.sleep(0.005)
    return False


def ended(pid: int) -> int:
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def english(one: dict) -> str:
    return " ".join(x["en"] for x in one["why"])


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
        assert set(one) == {"day", "state", "step", "why", "next try", "next list day", "at", "file"}
        assert one["state"] in ("waiting", "collecting", "refused for now", "no list", "kept", "listed", "stopped")
        assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+08:00", x) for x in (one["at"], one["next try"]) if x is not None)
        assert all(set(x) == {"zh", "en"} and x["zh"] and x["en"] and "/" not in x["en"] for x in [*one["why"], *([one["step"]] if one["step"] else [])])
    assert any(one["next try"] == "2027-01-07T22:00:00+08:00" for one in seen)
    argv = {one["step"]: one["argv"] for one in world.calls}
    chain = world.data / "u0/hybrid_evening"
    assert argv["capture"] == ["--allow-network"] and argv["minutes"] == ["--allow-network"]
    assert argv["flows"][-2:] == ["--allow-quarantined", "the owner's decision of 2027-01-02 that the hybrid may be given days up to 2027-12-31"]
    assert argv["day"] == ["--day", LIST_DAY, "--on", str(chain / f"base_{BEFORE}"), "--out", str(chain / LIST_DAY), "--data", str(world.data), "--present", str(world.at / "checkout"), "--allow-network"]
    inputs, book = str(world.work / LIST_DAY / "inputs_1"), ["--book", str(world.book)]
    assert argv["inputs"][:10] == ["--day", LIST_DAY, "--model", str(world.at / "model"), "--out", inputs, "--more", str(chain / LIST_DAY / "more.json"), *book] and argv["inputs"][10] == "--say"
    assert argv["ask"][:4] == ["--inputs", inputs, *book] and "--rehearse" not in argv["ask"]
    assert argv["list"] == ["--model", str(world.at / "model"), "--inputs", inputs, *book]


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
    """No minute bars, unless a session would fall out of the vendor's five; no inputs, no question."""
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.write(world.data / "u0/minute_1m/live/2027-01-07/checks.json", {"covered": {LIST_DAY: 1.0}})
    world.clock("2027-01-08T15:31:00+08:00")
    assert world.run() == 0
    assert world.steps == ["capture", "register", "flows", "day"]
    assert world.at_hour("capture") == ["01-08 16:20"]
    assert world.status["state"] == "waiting" and world.status["day"] == "2027-01-08" and world.status["next list day"] == "2027-01-14"


@pytest.mark.parametrize("oldest_is_there", [True, False])
def test_minute_bars_before_a_session_falls_out_of_the_vendors_five(tmp_path, monkeypatch, oldest_is_there):
    world = World(tmp_path, monkeypatch, newest="2027-01-12", now="2027-01-13T16:30:00+08:00")
    covered = ["2027-01-07"] if oldest_is_there else ["2027-01-06", "2027-01-08", "2027-01-11"]
    world.write(world.data / "u0/minute_1m/live/2027-01-02/checks.json", {"covered": dict.fromkeys(covered, 1.0)})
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
    """Nobody names an hour: every 45 minutes, the last try so early that it can end by 09:15. Only when rule 3 itself has said no is the evening finished."""
    world.plan(**{step: [{"code": 3 if step == "ask" else 4}]})
    assert world.run() == (0 if step == "ask" else 75)
    assert "list" not in world.steps and world.status["state"] == "no list"
    assert english(world.status) == ("no block trades of today" if step == "ask" else "the tables do not reach the day")
    tries = [pd.Timestamp(one["at"]) for one in world.calls if one["step"] == "day"]
    latest, ends = pd.Timestamp("2027-01-08T08:32:00+08:00"), pd.Timestamp("2027-01-08T09:15:00+08:00")      # the day's tables took 8 minutes, the inputs need 35
    assert len(tries) > 5 and tries[-1] <= latest
    assert all(pd.Timestamp(one["at"]) + pd.Timedelta(minutes=35) <= ends for one in world.calls if one["step"] == "inputs")
    assert latest < pd.Timestamp((world.at / "clock").read_text()) < ends                                              # no other one would have fitted in
    n = len(world.calls)
    assert world.run() == (0 if step == "ask" else 75) and len(world.calls) == n                                       # asked once more on the same morning: nothing else


def test_the_last_try_counts_with_the_time_that_the_inputs_took(world):
    """After the fifth refusal, at 08:10, one of 35 minutes would still fit in, but one of 70 does not."""
    world.plan(ask=[{"code": 3}], inputs=[{"minutes": 70}])
    assert world.run() == 0 and world.at_hour("inputs")[-1] == "01-08 06:59" and world.steps.count("inputs") == 5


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


@pytest.mark.parametrize("step, steps, words", [("inputs", QUIET[:6], "the tables were not ready yet"), ("ask", QUIET[:7], "the tables were not ready yet"), ("list", QUIET[:8], "could be scored, but at 09:15 the list was not finished")])
def test_a_program_that_says_that_the_evening_is_over(world, step, steps, words):
    world.plan(**{step: [{"code": 5}]})
    assert world.run() == 75 and world.status["state"] == "no list" and world.steps == steps and words in english(world.status)


def test_a_list_without_time_for_the_second_one(world):
    world.plan(list=[{}, {"code": 5}])
    assert world.run() == 75 and world.status["state"] == "listed" and "no time to compute the list a second time" in english(world.status)


def test_a_step_that_goes_on_past_the_end_is_ended(world):
    world.publish(LIST_DAY)
    world.folder(LIST_DAY)
    world.clock("2027-01-11T09:05:00+08:00")
    world.monkeypatch.setattr(tonight, "HEARTBEAT", HEARTBEAT)
    world.publish("2027-01-08")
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
    last = world.calls[-1]["argv"]
    assert Path(last[last.index("--on") + 1]).name == "2027-01-08_2"


def test_a_session_made_up_that_is_still_not_complete_stops_the_evening(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-05")
    world.publish("2027-01-06")
    world.plan(cannot_stand=["2027-01-06"])
    assert world.run() == 4 and "still not complete" in english(world.status) and world.steps.count("day") == 1


# -- a program does not do what it should -------------------------------------------------------------------------------

@pytest.mark.parametrize("step", ["capture", "register", "flows", "day", "inputs", "ask", "list"])
def test_a_program_that_fails_stops_the_evening_with_its_last_words(world, step):
    """Nothing after it runs; the words have no folder of this computer and no credential. Later it goes on there."""
    code = {"capture": 5, "day": 1}.get(step, 8)
    world.plan(**{step: [{"code": code, "words": f"REFUSED: /home/somebody/runtime/data/x.parquet and ~/y.csv of 2027/01 with {SECRET}"}, {}]})
    assert world.run() == 4
    assert world.steps == QUIET[:QUIET.index(step) + 1]
    last = world.status
    assert last["state"] == "stopped" and last["step"] == tonight.pair(tonight.STEPS[step].zh, tonight.STEPS[step].en)
    assert last["why"][0]["en"] == f"The program ended with exit code {code}."
    assert last["why"][1]["en"] == "In the program's words: REFUSED: x.parquet and y.csv of 2027/01 with [SOME_API_KEY]"
    if step == "capture":
        return                                             # that one has an end in the evening of its own, and is tested above
    assert world.run() == 0 and sorted(world.steps) == sorted([*QUIET, step])


@pytest.mark.parametrize("step, limit", [("capture", 15), ("minutes", 150), ("register", 30), ("flows", 60), ("day", 90), ("inputs", 90), ("ask", 20), ("list", 45), ("late", 60)])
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


def test_the_second_list_is_another_one(world):
    world.plan(list=[{}, {"code": 8, "words": "REFUSED: the same inputs gave another one"}])
    assert world.run() == 4 and world.steps == QUIET
    assert world.status["state"] == "stopped" and world.status["step"]["en"] == "computing the list again to check it"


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
    words = "The minute bars of the day were not fetched completely."
    assert english(world.status) == words and all(words in english(one) for one in seen if one["step"] and one["step"]["en"] == tonight.STEPS["ask"].en)


def test_no_new_minute_capture_after_midnight_in_tokyo(world):
    world.publish(LIST_DAY)
    world.clock("2027-01-07T23:05:00+08:00")
    assert world.run() == 0 and "minutes" not in world.steps and "too late to begin anew" in english(world.status)


def test_too_little_disk_stops_before_the_step(world):
    world.monkeypatch.setattr(tonight, "free_disk", lambda path: 7.9e9 if path == world.data else 20e9)
    assert world.run() == 4 and world.steps == [] and "at least 8 GB" in english(world.status)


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
    assert [x.split("_", 1)[1] for x in aside] == {"day": [f"{LIST_DAY}.abcd"], "inputs": ["inputs_1.unfinished"]}.get(step, [])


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


# -- the calendar -----------------------------------------------------------------------------------------------------------

def test_the_turn_of_the_year_and_a_holiday(tmp_path, monkeypatch):
    """A list day on 31 December: its evening lasts until Monday 4 January. After the first morning it is asked every six hours only."""
    world = World(tmp_path, monkeypatch, list_day="2026-12-31", newest="2026-12-30", now="2026-12-31T16:30:00+08:00")
    monkeypatch.setattr(tonight, "ANOTHER_TRY", pd.Timedelta(hours=3))                                       # fewer on the first night, which others look at
    world.plan(ask=[{"code": 3}])
    assert world.run() == 0 and world.status["state"] == "no list" and world.status["day"] == "2026-12-31" and world.status["next list day"] == "2027-01-08"
    tries = [pd.Timestamp(one["at"]) for one in world.calls if one["step"] == "day"]
    late = [x for x in tries if x > pd.Timestamp("2027-01-01T10:00:00+08:00")]
    assert all(b - a >= pd.Timedelta(hours=6) for a, b in zip(late, late[1:-1])) and len(late) > 8
    assert pd.Timestamp("2027-01-04T08:20:00+08:00") < tries[-1] <= pd.Timestamp("2027-01-04T08:32:00+08:00")


def test_the_list_of_a_holiday_evening_is_made_after_midnight(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, list_day="2026-12-31", newest="2026-12-30", now="2026-12-31T16:30:00+08:00")
    world.plan(no_rows_until="2027-01-01T07:30:00+08:00")
    assert world.run() == 0 and world.status["state"] == "listed" and world.at_hour("list")[0].startswith("01-01 08:")


@pytest.mark.parametrize("now, day", [("2027-01-07T15:29:00", None), ("2027-01-07T15:30:00", "2027-01-07"), ("2027-01-08T00:10:00", "2027-01-07"), ("2027-01-08T09:14:00", "2027-01-07"), ("2027-01-08T09:15:00", None),
                                      ("2027-01-10T12:00:00", "2027-01-08"), ("2027-01-03T12:00:00", "2026-12-31"), ("2027-01-04T09:15:00", None)])
def test_whose_evening_it_is(now, day):
    assert tonight.evening_of(pd.Timestamp(now), sessions_with(LIST_DAY, {"2027-01-01"})) == (None if day is None else pd.Timestamp(day))


def test_during_a_session_there_is_nothing_to_do(world, capsys):
    world.clock("2027-01-07T11:00:00+08:00")
    assert world.run() == 0 and world.steps == [] and "nothing to do" in capsys.readouterr().out and not world.book.exists()


def test_an_evening_that_is_over(world, capsys):
    world.clock("2027-01-08T09:15:00+08:00")
    assert world.run("--day", LIST_DAY) == 75 and world.steps == [] and "it was not finished" in capsys.readouterr().out
    world.clock("2027-01-07T16:30:00+08:00")
    world.run()
    world.clock("2027-01-08T09:15:00+08:00")
    assert world.run("--day", LIST_DAY) == 0


# -- after a list, and the rehearsal ------------------------------------------------------------------------------------------

def with_a_list(world: World) -> None:
    """The evening of the list day is done, and the book says what the real program would have written."""
    world.run()
    inputs = json.loads((world.work / LIST_DAY / "inputs_1/manifest.json").read_text())["files"]["inputs.npz"]
    TrialLedger(world.book / "ledger.jsonl").record_trial(lists.FAMILY, "one", "list", "abc", "def", {"signal": LIST_DAY}, {"inputs": inputs}, lists.MADE, trials=0)
    world.clock("2027-01-08T16:30:00+08:00")
    (world.at / "calls.jsonl").unlink()


def test_late_entries_are_looked_at_once(world):
    with_a_list(world)
    assert world.run() == 0 and world.steps == ["capture", "register", "flows", "day", "late"] and world.status["state"] == "waiting"
    last = world.calls[-1]["argv"]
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
    assert world.run() == 0 and world.steps[-1] == "late"


def test_a_rehearsal_writes_nothing_into_the_book(world):
    assert world.run("--rehearse") == 0 and world.steps == QUIET[:7] and not world.book.exists()
    argv = {one["step"]: one["argv"] for one in world.calls}
    assert "--rehearse" in argv["ask"] and not any("--book" in x for x in argv.values())
    said = json.loads((world.work / f"{LIST_DAY}_rehearsal/status.json").read_text())
    assert said["state"] == "waiting" and "This was a rehearsal" in english(said) and "could be scored" in english(said)
    assert world.run() == 0 and world.steps[7:] == ["inputs", "ask", "list", "list"]                          # the evening itself has inputs and an answer of its own


def test_a_rehearsal_of_any_session_even_one_that_is_over(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, newest="2027-01-07", now="2027-01-11T12:00:00+08:00")
    world.publish("2027-01-08")
    world.plan(ask=[{"code": 3}])
    assert world.run("--rehearse", "--day", "2027-01-08") == 0
    assert world.steps == ["register", "flows", "day", "inputs", "ask"]                                       # one question and no second try
    said = json.loads((world.work / "2027-01-08_rehearsal/status.json").read_text())
    assert "could not be scored" in english(said) and "no block trades of today" in english(said) and not world.book.exists()


# -- wrong calls -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, words", [(lambda a: [x for x in a if x != "--allow-network"], "--allow-network"), (lambda a: [*a, "--day", "2027-01-09"], "no session"), (lambda a: [*a, "--day", "tonight"], "is no day"),
                                           (lambda a: [*a, "--day", "2027-01-08"], "still to come"), (lambda a: [*a, "--model", "/nowhere"], "no kept model"), (lambda a: [*a, "--day", "2027-03-31"], "last one of the calendar")])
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
    assert world.run() == 4 and world.steps == [] and "owner" in english(world.status)


def test_a_program_that_is_not_there(world):
    (world.at / "checkout/scripts/hybrid_later_tables.py").unlink()
    assert world.run() == 4 and "hybrid_later_tables.py is not in this checkout" in english(world.status)


def test_words_without_folders():
    say = tonight.without_paths
    assert say("no /home/me/a b.csv, '/x/y/z.json': HTTPS https://host/a/b ../c 1/2 (~/d/e)") == "no a b.csv, 'z.json': HTTPS https://host/a/b ../c 1/2 (e)"
