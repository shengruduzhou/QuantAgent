"""For the tests of scripts/hybrid_tonight.py: small stand-ins for the programs it calls, and a clock in a file that they move. No network, no card, nothing of the real runtime."""
from __future__ import annotations

import ctypes
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from quantagent.research import hybrid_evening_list as lists

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hybrid_tonight", REPO / "scripts/hybrid_tonight.py")
tonight = importlib.util.module_from_spec(spec)
sys.modules["hybrid_tonight"] = tonight
spec.loader.exec_module(tonight)
OF_THE_TRIAL = dict(tonight.MEASURED)            # the world of a test begins without it
#: times.json of an earlier evening, in seconds
FAST = {"flows": {"2026-12-31": 60}, "day": {"2026-12-31": 900}, "inputs": {"2026-12-31": 1700}, "ask": {"2026-12-31": 60}, "list": {"2026-12-31": 60}, "again": {"2026-12-31": 60}}

LIST_DAY, BEFORE = "2027-01-07", "2027-01-06"
QUIET = ["capture", "minutes", "register", "flows", "day", "inputs", "ask", "list", "list"]
PLAIN = ["capture", "register", "flows", "day", "late", "inputs", "ask"]     # a session without a list after one with a list
NOTHING_AGAINST = "Today is no list day. The rules were asked as on one, without a score: nothing would stand against a list."
SECRET = "not-for-anybodys-eyes-4711"

HEARTBEAT = tonight.HEARTBEAT

#: What the programs do as far as this command can see it. plan.json: for each step what its calls do, one after the other, the last one for all that follow: {"code", "minutes", "words", "hang", "stubborn", "crawl", "nothing"};
#: "named": what it starts while it hangs has a folder of ours in its command line; "asleep": so many minutes pass while the computer sleeps;
#: a step may also print "lines"; "slowly": lines with a pause after each; "after": it has done everything and then ends with that code; "void": the second computation gives something else. "lacking": {"SZ": 2}: so many stocks of whose day the minute capture has only a part.
#: "no answer until": the hour until which the source of one flow table breaks off before it is asked for that;
#: "whole readings": [28, 6]: so many minutes take the first and every later folder of the day that reads the tables after that hour;
#: "no rows until": the hour until which one flow table is not published and rule 3 therefore says no; "cannot stand": days whose first folder the evening's program refuses; "rows gone": days
#: that it refuses too, but on whose folder the next one can stand.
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
calls = [json.loads(x) for x in (world / "calls.jsonl").read_text().split("\n")[:-1]] if (world / "calls.jsonl").exists() else []       # the last piece is empty, or half a line of another one
before = len([x for x in calls if x["step"] == step])
mine = plan.get(step, [{}])
do = mine[min(before, len(mine) - 1)]
below = None
if do.get("hang"):
    import signal, subprocess
    below = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time; time.sleep(600)", str(data)] if do.get("named") else ["/bin/sleep", "600"])
with (world / "calls.jsonl").open("ab", buffering=0) as log:                                  # the whole line at once
    log.write((json.dumps({"step": step, "at": now().isoformat(), "argv": argv, "pid": os.getpid(), "keeper": os.getppid(), "below": below and below.pid, "nice": os.nice(0), "secret": os.environ.get("SOME_API_KEY"),
                          "env": sorted(os.environ), "free lock": [x for x in os.listdir("/proc/self/fd") if os.path.realpath("/proc/self/fd/" + x).endswith("tonight.lock")]}) + "\n").encode())
day = given("day") or now().date().isoformat()
half = None
if step in ("day", "inputs"):
    out = Path(given("out"))
    if out.exists():
        sys.exit(f"{out} is there")
    half = out.with_name(f".{out.name}.abcd" if step == "day" else f"{out.name}.unfinished")
    half.mkdir(parents=True, exist_ok=step == "inputs")          # that one goes on with its finished parts
    (half / "part").write_text("x")
if do.get("first"):
    print(*do.pop("lines"), sep="\n", flush=True)         # before it hangs
for line in do.get("slowly", []):                         # as the real one, which waits before it asks again
    print(line, flush=True)
    time.sleep(0.1)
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
if "asleep" in do:
    write(world / "clock.asleep", str(do["asleep"]))
    pass_(do["asleep"])
whole = plan.get("whole readings")                        # minutes of the folders of the day whose source gives an answer
if whole and step == "day" and now() >= dt.datetime.fromisoformat(plan["no answer until"]):
    read = [path for path in (data / "u0/flows/evenings").glob(f"*/{day}_status_*.json") if not json.loads(path.read_text())["tables"]["block_trades"].get("failed")]
    do = {**do, "minutes": whole[min(len(read), len(whole) - 1)]}
pass_(do.get("minutes", {"capture": 1, "minutes": 95, "register": 1, "flows": 5, "day": 8, "inputs": 28, "ask": 1, "list": 2, "late": 3}[step]))
code = do.get("code", 0)
closed = plan.get("no rows until")
closed = bool(closed) and now() < dt.datetime.fromisoformat(closed)
def status():
    folder, half_an_hour = data / "u0/flows/evenings", now() + dt.timedelta(minutes=30)
    first = not list(folder.glob(f"*/{day}_status_*.json"))
    open_ = {"settled": False, "ask again from": plan["no rows until"] if closed else half_an_hour.isoformat()}
    settled = {"settled": True}
    if "no answer until" in plan:                       # a table that was not asked at all still needs two readings
        before = [json.loads(path.read_text())["tables"]["block_trades"] for path in sorted(folder.glob(f"*/{day}_status_*.json"))]
        silent = now() < dt.datetime.fromisoformat(plan["no answer until"])
        open_ = {"settled": False, "failed": ["2027-01-07: not asked, the source failed before"] if silent else None, "ask again from": half_an_hour.isoformat()}
        first = silent or all(one.get("failed") for one in before)
    write(folder / now().date().isoformat() / f"{day}_status_{now():%H%M%S}.json", {"day": day, "retrieved_at": now().isoformat(), "tables": {"margin": settled, "block_trades": open_ if closed or first or plan.get("never settled") else settled}})
def say(answer):
    target = Path(given("say"))
    if target.exists():
        sys.exit("refusing to write")
    write(target, {"day": day, "rehearsal": "--rehearse" in argv, "score": not answer, "against": answer, "marks": [], "told": []})
print(*do.get("lines", []), sep="\n")
if "words" in do:
    print("first something else")
    print(do["words"], file=sys.stderr)
if code > 128:
    sys.exit(code)                                         # killed: what was half done stays
if code == 1 or (code == 2 and step == "day"):
    if half:
        __import__("shutil").rmtree(half)              # as the real ones do, unless they are killed
    sys.exit(code)
if do.get("nothing"):
    sys.exit(0)
if step == "capture" and not code:
    folder = data / f"u0/eod_snapshots/published/{now().date()}"
    folder.mkdir(parents=True)
    (folder / "daily_bars.parquet").write_bytes((world / "bars.parquet").read_bytes())
    write(folder / "manifest.json", {})
if step == "minutes":
    import gzip
    five = sorted(p.parent.name for p in (data / "u0/eod_snapshots/published").glob("*/manifest.json"))[-5:]
    folder, lacking = data / f"u0/minute_1m/live/{(now() + dt.timedelta(hours=1)).date()}", plan.get("lacking", {})
    for symbol in json.loads((world / "stocks.json").read_text()):
        path = folder / symbol[-2:] / f"{symbol[:6]}.json.gz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(json.dumps({"retrieved_at": now().astimezone(dt.timezone.utc).isoformat(), "data": []}).encode(), 1))
    others = [[x, five[-1], "INCOMPLETE"] for place, n in lacking.items() for x in [y for y in json.loads((world / "stocks.json").read_text()) if y.endswith(place)][:n]]
    write(folder / "checks.json", {"covered": dict.fromkeys(five, 1.0), "others": others})
if step == "register" and not code:
    write(data / "u0/pit/delisting_fresh/delisting_manifest.json", {"accepted_at": now().astimezone(dt.timezone.utc).isoformat()})
if step == "flows" and code in (0, 4):
    status()
if step == "day":
    on = json.loads((Path(given("on")) / "manifest.json").read_text())
    if not on["the next evening can stand on it"]:
        sys.exit(2)
    status()
    write(half / "more.json", {**plan.get("more", {}), "holders": {"fetched up to": plan.get("holders", now().isoformat())}})
    refuses = "panel does not reach it" if out.name in plan.get("cannot stand", []) else None
    lost = "rows gone" if day in plan.get("rows gone", []) else None
    write(half / "manifest.json", {"kind": "day", "day": day, "made at": now().astimezone(dt.timezone.utc).isoformat(), "the evening's program refuses": refuses or lost, "the next evening can stand on it": not refuses})
    os.rename(half, out)
if step == "inputs":
    if code:
        say([{"zh": "表没有到当天", "en": "the tables do not reach the day"}])
    else:
        write(half / "manifest.json", {"day": day, "files": {"inputs.npz": f"of {out}"}})
        os.rename(half, out)
if step == "ask":
    if "no answer until" in plan:
        closed = not json.loads(sorted((data / "u0/flows/evenings").glob("*/*_status_*.json"))[-1].read_text())["tables"]["block_trades"]["settled"]
    code = code or (3 if closed else 0)
    say(do.get("says", [{"zh": "大宗交易缺当天", "en": "no block trades of today"}]) if code else [])
if step in ("list", "late"):
    book = Path(given("book"))
    day = json.loads((Path(given("inputs")) / "manifest.json").read_text())["day"]
if step in ("list", "late") and code == 4 and step == "list":
    say([{"zh": "显卡现在打不开", "en": "the card could not be opened just now"}])
if step in ("list", "late") and (code in (0, 7) or do.get("void")):
    import hashlib, importlib.util
    spec = importlib.util.spec_from_file_location("trial_ledger", os.environ["TONIGHT_LEDGER"])
    sys.modules["trial_ledger"] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ledger = module.TrialLedger(book / "ledger.jsonl")
    inputs = json.loads((Path(given("inputs")) / "manifest.json").read_text())["files"]["inputs.npz"]
    def line(family, verdict, **said):
        ledger.record_trial("hybrid_evening_" + family, f"{family} {before}", step, "abc", "def", {"signal": day}, {"inputs": inputs, **said}, verdict, trials=0)
    file = book / f"lists/{day}/list.json"
    if step == "late":
        line("tries", "LATE ENTRIES")
    elif do.get("void"):
        why = {"zh": "这一晚作废", "en": "the evening is void"}
        line("lists" if file.exists() else "tries", "VOID", why=why, **({"sha256": {one.name: hashlib.sha256(one.read_bytes()).hexdigest() for one in file.parent.iterdir()}} if file.exists() else {}))
        say([why])
    elif file.exists():
        line("tries", "THE SAME AGAIN", sha256={} if code else {"list.parquet": hashlib.sha256(b"names").hexdigest()})
    else:
        write(file, {"verdict": "NO LIST WITHIN THE LIMITS" if code else "LIST", "why there is no list": {"zh": "没有名单能满足限制", "en": "no list is within the limits"} if code else None})
        if not code:
            write(file.with_name("list.parquet"), "names")
        line("lists", "NO LIST WITHIN THE LIMITS" if code else "LIST", sha256={"list.json": hashlib.sha256(file.read_bytes()).hexdigest(), **({} if code else {"list.parquet": hashlib.sha256(b"names").hexdigest()})})
sys.exit(do.get("after", code))
'''


GRAFTED = r'''
import datetime as _dt, json, os, sys, time, types
from pathlib import Path
WORLD = Path(os.environ["TONIGHT_WORLD"])
def china_hour():
    return _dt.datetime.fromisoformat((WORLD / "clock").read_text())
time.sleep = lambda seconds: None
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
        (at / "main/runtime").mkdir(parents=True)                            # the checkout is a worktree of this one, which holds the data
        (at / "main/runtime/data").symlink_to(self.data)
        (at / "checkout/.git").write_text(f"gitdir: {at}/main/.git/worktrees/checkout\n")
        self.started: list[int] = []
        self.stocks = [*(f"60{n:04d}.SH" for n in range(10)), *(f"00{n:04d}.SZ" for n in range(50))]
        self.write(at / "stocks.json", self.stocks)
        pd.DataFrame({"symbol": [*self.stocks, "000999.SZ", "920001.BJ"], "volume": [*[1.0] * len(self.stocks), 0.0, 1.0]}).to_parquet(at / "bars.parquet")
        digest = hashlib.sha256(b"{}").hexdigest()
        self.model = self.data / f"u0/hybrid_evening/kept/{digest[:12]}"
        self.write(self.model / "manifest.json", {})
        self.name_the_model(digest)
        everyday = pd.date_range(self.sessions[0], self.sessions[-1])
        pd.DataFrame({"trade_date": everyday, "is_open": everyday.isin(self.sessions)}).to_parquet(pit / "trading_calendar.parquet")
        past = [str(d.date()) for d in self.sessions[self.sessions <= newest][-8:]]
        for day in past:
            self.publish(day)
        self.minutes("2027-01-02", past)
        self.folder(newest)
        self.clock(now)
        self.plan()
        monkeypatch.setenv("TONIGHT_WORLD", str(at))
        monkeypatch.setenv("TONIGHT_LEDGER", str(REPO / "src/quantagent/research/trial_ledger.py"))
        monkeypatch.setenv("SOME_API_KEY", SECRET)
        for name, value in {"PROGRAMS": at / "checkout", "available_memory": lambda: 50e9, "free_disk": lambda path: 20e9, "GRACE": 0.3, "LOCK_WAIT": 2.0, "HEARTBEAT": pd.Timedelta(hours=1), "ENVIRONMENT": dict(os.environ), "REGISTERED": self.data, "MEASURED": {}}.items():
            monkeypatch.setattr(tonight, name, value)
        monkeypatch.setattr(os, "fsync", lambda handle: None)                # a test folder need not survive a power cut, and on a busy disk this takes longer than all the rest
        self.monkeypatch = monkeypatch

    @staticmethod
    def write(path: Path, what: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_name(f".{path.name}.world")                         # whole or not at all: a command that the test has started may be reading it
        half.write_text(json.dumps(what), encoding="utf-8")
        os.replace(half, path)

    def name_the_model(self, digest: str | None) -> None:
        self.write(self.at / "checkout/configs/hybrid_evening_model.json", {"sha256 of its manifest.json": digest})

    def minutes(self, folder: str, covered: list[str], given: str = "2027-02-01T00:00:00+00:00", others: Sequence[list] = ()) -> None:
        """A finished minute capture, all of whose answers were given at one moment."""
        place = self.data / "u0/minute_1m/live" / folder
        for symbol in self.stocks:
            path = place / symbol[-2:] / f"{symbol[:6]}.json.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(json.dumps({"retrieved_at": given, "data": []}).encode(), 1))
        self.write(place / "checks.json", {"covered": dict.fromkeys(covered, 1.0), "others": list(others)})

    def publish(self, day: str) -> None:
        self.write(self.data / f"u0/eod_snapshots/published/{day}/manifest.json", {})
        (self.data / f"u0/eod_snapshots/published/{day}/daily_bars.parquet").write_bytes((self.at / "bars.parquet").read_bytes())

    def folder(self, day: str, kind: str = "base") -> None:
        place = self.data / f"u0/hybrid_evening/{'base_' if kind == 'base' else ''}{day}"
        self.write(place / "more.json", {})
        self.write(place / "manifest.json", {"kind": kind, "day": day, "made at": f"{day}T15:00:00+00:00", "the evening's program refuses": None, "the next evening can stand on it": True})

    def clock(self, at: str) -> None:
        (self.at / ".clock").write_text(at, encoding="utf-8")
        os.replace(self.at / ".clock", self.at / "clock")

    def plan(self, **what) -> None:
        self.write(self.at / "plan.json", {name.replace("_", " "): one for name, one in what.items()})

    def real(self, name: str, graft: str) -> None:
        """One of the called programs as it is, in place of its stand-in: its own parser, paths and files. ``graft`` is put in front of its last lines, for its vendor, its clock and what is too much for a test;
        ``WORLD`` and ``china_hour()`` are there for it."""
        checkout = self.at / "checkout"
        if not (checkout / "src").is_dir():
            shutil.copytree(REPO / "src", checkout / "src", ignore=shutil.ignore_patterns("__pycache__"))
            for path in (*(REPO / "scripts").glob("*.py"), *(REPO / "configs").glob("*.json")):
                if not (to := checkout / path.relative_to(REPO)).exists():
                    shutil.copyfile(path, to)
        body, last = (REPO / f"scripts/{name}.py").read_text(encoding="utf-8").rsplit('\nif __name__ == "__main__":', 1)
        (checkout / f"scripts/{name}.py").write_text(f"{body}\n{GRAFTED}\n{graft}\n\nif __name__ == \"__main__\":{last}", encoding="utf-8")

    def argv(self, *more: str) -> list[str]:
        return ["--allow-network", "--data", str(self.data), "--book", str(self.book), "--work", str(self.work), "--now", str(self.at / "clock"), *more]

    def run(self, *more: str) -> int:
        return tonight.main(self.argv(*more))

    @property
    def calls(self) -> list[dict]:
        """Whole lines only: a stand-in may be writing the last one."""
        path = self.at / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().split("\n")[:-1]] if path.exists() else []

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
        """The command in a process of its own, which can be killed. It never outlives its test, nor pytest when that is killed."""
        pid = os.fork()
        if pid == 0:
            code = 99
            try:
                ctypes.CDLL(None).prctl(1, signal.SIGKILL)               # PR_SET_PDEATHSIG
                quiet = os.open(os.devnull, os.O_WRONLY)
                os.dup2(quiet, 1)
                os.dup2(quiet, 2)
                code = self.run(*more)
            finally:
                os._exit(code)
        self.started.append(pid)
        return pid

    def end_all(self) -> None:
        for pid in self.started:
            try:
                if os.waitpid(pid, os.WNOHANG) == (0, 0):                 # not waited for yet, so the number is still that of this child
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        for pid in {one[x] for one in self.calls for x in ("pid", "below") if one[x]}:      # what a failed test has left: only with this world in its environment
            try:
                if f"TONIGHT_WORLD={self.at}".encode() in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    os.kill(pid, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass

    def until(self, step: str, number: int = 1) -> dict:
        """Waits for the beginning of a step, or for its second one; its line in the calls."""
        for _ in range(3000):
            if len(found := [one for one in self.calls if one["step"] == step]) >= number:
                return found[-1]
            time.sleep(0.005)
        raise AssertionError(f"{step} has not begun: {self.steps}")


@pytest.fixture
def world(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    yield world
    world.end_all()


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


def with_a_list(world: World) -> None:
    """The evening of the list day is done, and the book says what the real program would have written."""
    world.run()
    world.clock("2027-01-08T16:30:00+08:00")
    (world.at / "calls.jsonl").unlink()
