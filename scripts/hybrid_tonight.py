#!/usr/bin/env python3
"""One whole evening of the hybrid model of ALPHA_C37: calls the programs that make it, one after the other, and says in one small file where the evening stands.

  hybrid_tonight.py --model KEPT --allow-network [--day D] [--rehearse] [--data FOLDER] [--book FOLDER] [--work FOLDER]

It computes nothing and judges nothing: whether an evening may be scored, and everything about the score and the list, is said by scripts/hybrid_evening.py, by its exit codes. No option skips a check, and an evening
that may be scored is never tried with other inputs. All hours are China time. An evening lasts from 15:30 of its session to 09:15 of the next one; without --day it is the one that is going on.

Every session: the closing capture (from 16:20, when that program allows it; what was missed cannot be made up), the minute bars (on a list day, or when a session would otherwise fall out of the last five, the only ones that
the vendor keeps; begun before 23:00, midnight in Tokyo, where its folder changes), the register of delistings, the sessions that the chain of day folders still lacks, from 22:00 the first reading of the money-flow tables, and half an hour after it ended the folder of the day, whose
program reads them again by itself. On a list day then the inputs, the question of rule 3, and the list, which is made twice: the second time it is held against the first, bit for bit. When the answer is no,
everything from the folder of the day on is made anew at the hour that the flow tables' own status names, or else after 45 minutes, as long as a try can still end by 09:15. On the sessions after a list day: how the trades
of large shareholders that were entered late change the columns of the last list, once.

--rehearse does the same on any session as on a list day, asks with `ask --rehearse`, once, and ends. It writes its status beside its own work and nothing into the book. An evening that is over can be rehearsed too.

What is finished is not done again after a stop; what was left half done is moved to <work>/aside and made anew. This proves that a step is finished (<data> is runtime/data, <work> <data>/u0/hybrid_evening/tonight, <book>
runtime/paper/hybrid_evening, <chain> <data>/u0/hybrid_evening, D the session, n the number of the try):

  step      program                             proof                                                                       ends well with                      at most
  capture   u0_eod_snapshot.py capture          <data>/u0/eod_snapshots/published/D/manifest.json                           0; 4 and 73 again, until midnight   15 minutes
  minutes   u0_minute_bars.py capture           D among "covered" in a <data>/u0/minute_1m/live/*/checks.json               0, 4; 1 again, three times          150 minutes
  register  u0_pit_intervals.py delistings      "accepted_at" in <data>/u0/pit/delisting_fresh/delisting_manifest.json      0; 3 again, three times             30 minutes
                                                on the session or later
  flows     u0_flow_tables.py evening           a <data>/u0/flows/evenings/*/D_status_*.json written from 22:00 on          0, 4; 73 again, twelve times        60 minutes
  day       hybrid_later_tables.py day          <chain>/D or <chain>/D_2, _3 ... with a manifest.json of that day, for      0, 4 with the folder                90 minutes
                                                which the evening's program does not refuse the tables
  inputs    hybrid_evening.py inputs            <work>/D/inputs_n/manifest.json                                             0; 4 is a refusal for now           90 minutes
  ask       hybrid_evening.py ask               <work>/D/steps/ask_n.json, written here when it has ended                   0; 3, 4 are refusals for now        20 minutes
  list      hybrid_evening.py list              <book>/lists/D/list.json                                                    0, 7                                45 minutes
  again     hybrid_evening.py list              <work>/D/steps/again.json, written here when it has ended                   0, 7                                45 minutes
  late      hybrid_evening.py late              a line LATE ENTRIES of that list's day in <book>/ledger.jsonl               0                                   60 minutes

Any other end of a program, or one that takes longer, stops the evening; the same command goes on where it stopped. What a program prints is in <work>/D/logs/<step>.log. Before each step 8 GB of the disk have to be free, or the
evening stops; before the inputs 26 GB of memory, or it waits.

Exit codes: 0 finished (also: no list because rule 3 said no to the end, no list within the limits, nothing to do, another one is running); 2 wrong call; 4 stopped, status.json says at which step and why;
75 the evening is over and something could not be read or done in time.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

#: as this command was started: what its own imports add to the environment (numexpr and bottleneck off) is not for the programs that it calls
ENVIRONMENT = dict(os.environ)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from quantagent.config.paths import quant_paths  # noqa: E402
from quantagent.data.ashare.env import redact  # noqa: E402
from quantagent.research import hybrid_evening_list as lists, hybrid_evening_tables as tables  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger  # noqa: E402

#: the checkout whose programs are called; the flow tables and the minute bars lie in the same one
PROGRAMS = REPO
MINUTE, HOUR = pd.Timedelta(minutes=1), pd.Timedelta(hours=1)
BEGINS, CAPTURE_FROM, FLOWS_FROM, ENDS = 15.5 * HOUR, 16 * HOUR + 20 * MINUTE, 22 * HOUR, 9 * HOUR + 15 * MINUTE
MIDNIGHT_IN_TOKYO = 23 * HOUR                    # from then on the minute capture begins a new folder, and with nothing
APART = 30 * MINUTE                              # between the end of the first reading of the flow tables and the folder of the day, which reads them again
ANOTHER_TRY = 45 * MINUTE                        # when the flow tables name no hour
INPUTS_TAKE, DAY_TAKES = 35 * MINUTE, 10 * MINUTE     # the first at least, the second until it has been measured tonight: what the last try needs before 09:15
LONG_EVENING = 6 * HOUR                          # between two tries after the first morning, when the market is closed for days
VENDOR_KEEPS = 5                                 # sessions of minute bars
FREE_DISK, FREE_MEMORY = 8e9, 26e9               # bytes
HEARTBEAT = 4 * MINUTE                           # the status file says at least every five minutes that somebody is at work
GRACE = 20.0                                     # seconds from SIGTERM to SIGKILL
LOCK_WAIT = 5.0                                  # seconds: the keeper of a command that was killed needs a moment to end its child


@dataclass(frozen=True)
class Step:
    zh: str
    en: str
    limit: pd.Timedelta
    long: bool = False                           # runs at nice 10


STEPS = {
    "capture": Step("取收盘快照", "taking the closing prices", 15 * MINUTE),
    "minutes": Step("取分钟线", "fetching the minute bars", 150 * MINUTE, True),
    "register": Step("取退市名单", "reading the register of delisted stocks", 30 * MINUTE),
    "flows": Step("第一次读资金流各表", "reading the money-flow tables for the first time", 60 * MINUTE),
    "day": Step("整理当天的数据", "putting the day's tables together", 90 * MINUTE, True),
    "inputs": Step("计算模型要的指标", "computing what the model is given", 90 * MINUTE, True),
    "ask": Step("问今晚能不能打分", "asking whether tonight may be scored", 20 * MINUTE),
    "list": Step("生成名单", "making the list", 45 * MINUTE, True),
    "again": Step("把名单重算一遍核对", "computing the list again to check it", 45 * MINUTE, True),
    "late": Step("查晚录入的股东增减持", "looking at the shareholder trades that were entered late", 60 * MINUTE, True),
}


def pair(zh: str, en: str) -> dict[str, str]:
    return {"zh": zh, "en": en}


class Stop(Exception):
    """The evening cannot go on by itself. ``why``: sentences in both languages."""

    def __init__(self, *why: dict[str, str], step: str | None = None):
        super().__init__(why[0]["en"])
        self.why, self.step = list(why), step


class Failed(Stop):
    """A program ended with a code that is not one of its good ones."""

    def __init__(self, code: int, words: str, step: str):
        said = [pair(f"程序的原话：{words}", f"In the program's words: {words}")] if words else []
        super().__init__(pair(f"程序以退出码 {code} 结束。", f"The program ended with exit code {code}."), *said, step=step)
        self.code, self.words, self.said = code, words, said


class Over(Exception):
    """It is 09:15 of the next session, or what is left does not fit in before."""


# -- the clock, and the child processes -----------------------------------------------------------------------

def china(x: str | pd.Timestamp) -> pd.Timestamp:
    """A time with its zone as one in China without it, whole seconds."""
    at = pd.Timestamp(x)
    return (at if at.tzinfo is None else at.tz_convert("Asia/Shanghai").tz_localize(None)).floor("s")


def told(at: pd.Timestamp) -> str:
    return f"{at:%Y-%m-%dT%H:%M:%S}+08:00"


class Clock:
    """The hour in China. For the tests it stands in a file, which they and their stand-ins move, and waiting moves it."""

    def __init__(self, file: Path | None = None):
        self.file, self.poll = file, 0.005 if file else 0.5

    def now(self) -> pd.Timestamp:
        return china(self.file.read_text().strip() if self.file else pd.Timestamp.now(tz="Asia/Shanghai"))

    def sleep(self, much: pd.Timedelta, stop: Callable[[], bool]) -> None:
        if self.file:
            put(self.file, told(self.now() + much))
            return
        until = time.monotonic() + much.total_seconds()
        while (rest := until - time.monotonic()) > 0 and not stop():
            time.sleep(min(1.0, rest))


def put(path: Path, text: str) -> None:
    """A file that is there as a whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


#: Runs one program in a session of its own and ends everything that it has started: when it is told to (SIGTERM), when the program has ended, and at once when this command dies, however that happens, because then the
#: pipe on its standard input closes. It holds this command's lock meanwhile, so that no other one begins beside a child that still lives. If the keeper itself is killed, the kernel ends the program.
KEEPER = r"""
import ctypes, os, select, signal, sys, time
nice, grace, lock, argv = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
os.set_inheritable(lock, False)
libc, me = ctypes.CDLL(None), os.getpid()
libc.prctl(36, 1, 0, 0, 0)                     # orphans below it become its own children
woken, wake = os.pipe()
os.set_blocking(wake, False)
signal.set_wakeup_fd(wake)
asked, ended = [], {}
ends = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
for one in ends:
    signal.signal(one, lambda number, frame: asked.append(number))
signal.signal(signal.SIGCHLD, lambda number, frame: None)
child = os.fork()
if child == 0:
    try:
        os.setsid()
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
        if os.getppid() != me:
            os._exit(1)
        signal.set_wakeup_fd(-1)
        for one in (*ends, signal.SIGCHLD):
            signal.signal(one, signal.SIG_DFL)
        os.nice(nice)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.execvp(argv[0], argv)
    except BaseException as why:
        print(f"the program could not be started: {why}", file=sys.stderr, flush=True)
    os._exit(127)


def reap():
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return ended
        if pid == 0:
            return ended
        ended[pid] = os.waitstatus_to_exitcode(status)


def to_all(number):
    try:
        os.killpg(child, number)
    except (ProcessLookupError, PermissionError):
        pass


def nothing_left():
    to_all(signal.SIGKILL)
    while True:
        reap()
        mine = open(f"/proc/{me}/task/{me}/children").read().split()
        if not mine:
            return
        for pid in mine:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.005)


code = None
while code is None:
    ready = select.select([0, woken], [], [])[0]
    if woken in ready:
        os.read(woken, 1000)
    if 0 in ready and not os.read(0, 1):
        nothing_left()
        os._exit(137)
    code = reap().get(child)
    if code is None and asked:
        to_all(signal.SIGTERM)
        until = time.monotonic() + grace
        while child not in reap() and time.monotonic() < until:
            time.sleep(0.01)
        code = 143
nothing_left()
os._exit(code if code >= 0 else 128 - code)
"""

PATH = re.compile(r"(?<![\w:/.~-])~?(?:/[^\s/:'\",;()\[\]]+)+/?")


def without_paths(text: str) -> str:
    """Words of a program without the folders of this computer, and without the value of any credential."""
    return PATH.sub(lambda path: Path(path[0]).name, redact(text))[:300]


def last_words(log: Path, since: int) -> str:
    """The last line that a program has printed."""
    with log.open("rb") as file:
        file.seek(since)
        lines = [x.strip() for x in file.read().decode("utf-8", "replace").splitlines() if x.strip()]
    return without_paths(lines[-1]) if lines else ""


def available_memory() -> float:
    said = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    return int(said[1]) * 1024.0


def free_disk(path: Path) -> float:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# -- the evening ------------------------------------------------------------------------------------------------

class Evening:
    """The evening of one session. What is on the disk says which steps are done; each method makes sure that one of them is."""

    def __init__(self, day: pd.Timestamp, sessions: pd.DatetimeIndex, args: argparse.Namespace, clock: Clock, lock: int):
        self.day, self.sessions, self.args, self.clock, self.lock = day, sessions, args, clock, lock
        self.data, self.book, self.chain = args.data, args.book, args.data / "u0/hybrid_evening"
        self.place = args.work / (f"{day.date()}_rehearsal" if args.rehearse else f"{day.date()}")
        self.status_file = (self.place if args.rehearse else self.book) / "status.json"
        days = lists.list_days(sessions)
        self.is_list_day, self.next_list_day = day in days, next(iter(days[days > day]), None)
        self.over = sessions[sessions > day][0] + ENDS
        #: a rehearsal of an evening that is over has no end of its own
        self.end = None if args.rehearse and clock.now() >= self.over else self.over
        self.asked_to_end, self.said, self.notes = False, None, []

    # what it says of itself

    def say(self, state: str, step: str | dict | None = None, why: Sequence[dict] = (), next_try: pd.Timestamp | None = None) -> None:
        if isinstance(step, str):
            step = pair(STEPS[step].zh, STEPS[step].en)
        self.said = {"day": str(self.day.date()), "state": state, "step": step, "why": [*why, *self.notes], "next try": told(next_try) if next_try is not None else None,
                     "next list day": None if self.next_list_day is None else str(self.next_list_day.date()), "at": told(self.clock.now())}
        put(self.status_file, json.dumps(self.said, ensure_ascii=False, indent=1))

    def still_there(self) -> None:
        """Says so once more, when the last time is a while ago."""
        if self.clock.now() - china(self.said["at"]) >= HEARTBEAT:
            self.said["at"] = told(self.clock.now())
            put(self.status_file, json.dumps(self.said, ensure_ascii=False, indent=1))

    def check_end(self) -> None:
        if self.asked_to_end:
            raise Stop(pair("有人停止了这个命令；再运行一次就从停下的地方接着做。", "Somebody has ended this command; run again, it goes on where it stopped."))
        if self.end is not None and self.clock.now() >= self.end:
            raise Over

    def wait(self, until: pd.Timestamp, state: str = "collecting", step: str | None = None, why: Sequence[dict] = ()) -> None:
        self.check_end()
        if until <= self.clock.now():
            return
        self.say(state, step, why, until)
        while (now := self.clock.now()) < until:
            self.clock.sleep(min(until - now, HEARTBEAT, *([self.end - now] if self.end is not None else [])), lambda: self.asked_to_end)
            self.check_end()
            self.still_there()

    # one child process

    def run(self, step: str, program: str, *args: object, label: str | None = None, good: Sequence[int] = (0,), about: pd.Timestamp | None = None) -> int:
        """Starts one program, waits for its end and gives its exit code, which is one of ``good``; anything else stops the evening."""
        self.check_end()
        what, log, script = STEPS[step], self.place / "logs" / f"{step}.log", PROGRAMS / "scripts" / program
        if not script.is_file():
            raise Stop(pair(f"程序 {program} 不在这个文件夹里。", f"The program {program} is not in this checkout."), step=step)
        if (free := min(map(free_disk, (self.data, self.book, self.place)))) < FREE_DISK:
            raise Stop(pair(f"磁盘只剩 {free / 1e9:.1f} GB，至少要有 {FREE_DISK / 1e9:.0f} GB 才能继续。", f"Only {free / 1e9:.1f} GB of the disk are free; at least {FREE_DISK / 1e9:.0f} GB are needed to go on."), step=step)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.say("collecting", step, [pair(f"现在补做 {about.date()} 的。", f"Now that of {about.date()} is made up.")] if about is not None and about != self.day else [])
        began, argv = self.clock.now(), [sys.executable, "-u", str(script), *map(str, args)]      # unbuffered: the last line is the last thing it said
        with log.open("ab") as out:
            out.write(f"== {told(began)} {' '.join(argv[2:])}\n".encode())
            out.flush()
            since = out.tell()
            keeper = subprocess.Popen([sys.executable, "-I", "-S", "-c", KEEPER, "10" if what.long else "0", str(GRACE), str(self.lock), *argv], stdin=subprocess.PIPE, stdout=out, stderr=out, pass_fds=(self.lock,),
                                      start_new_session=True, env=ENVIRONMENT)
            try:
                while (code := keeper.poll()) is None:
                    self.check_end()
                    if self.clock.now() - began > what.limit:
                        minutes = int(what.limit / MINUTE)
                        raise Stop(pair(f"这一步超过了 {minutes} 分钟，已经结束它。", f"This step took longer than {minutes} minutes and was ended."), step=step)
                    self.still_there()
                    time.sleep(self.clock.poll)
            finally:
                end_of(keeper)
        if code not in good:
            raise Failed(code, last_words(log, since), step)
        if label:
            put(self.place / "steps" / f"{label}.json", json.dumps({"step": step, "code": code, "began": told(began), "ended": told(self.clock.now())}))
        return code

    def insist(self, step: str, program: str, *args: object, again: Mapping[int, tuple[pd.Timedelta, int]], until: pd.Timestamp | None = None, **how) -> int:
        """``run``, and once more after a while for the ends that ``again`` names with the pause and how often; no longer after ``until``."""
        tried: dict[int, int] = {}
        while True:
            try:
                return self.run(step, program, *args, **how)
            except Failed as no:
                # the folder of the day calls the flow tables itself, and ends with 2 and these words when somebody else is asking that vendor
                code = 73 if no.code == 2 and no.words.endswith("ended with 73") else no.code
                tried[code] = tried.get(code, 0) + 1
                pause, most = again.get(code, (0 * MINUTE, 0))
                if tried[code] > most or (until is not None and self.clock.now() + pause >= until):
                    raise
                self.wait(self.clock.now() + pause, step=step, why=[pair(f"还没有成功，{int(pause / MINUTE)} 分钟后再试。", f"Not done yet; next try in {int(pause / MINUTE)} minutes."), *no.said])

    def record(self, label: str) -> dict | None:
        path = self.place / "steps" / f"{label}.json"
        return read(path) if path.is_file() else None

    def aside(self, *paths: Path) -> None:
        """What a stopped run has left half done is kept, and not used."""
        for path in paths:
            name = f"{self.clock.now():%Y%m%dT%H%M%S}_{path.name.lstrip('.')}"
            target = next(x for n in range(1000) if not (x := self.args.work / "aside" / (f"{name}~{n}" if n else name)).exists())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)

    # every session

    def captured(self, day: pd.Timestamp) -> bool:
        return (self.data / f"u0/eod_snapshots/published/{day.date()}/manifest.json").is_file()

    def capture(self) -> None:
        if self.captured(self.day):
            return
        midnight = self.day + pd.Timedelta(days=1)
        if self.clock.now() >= midnight:
            raise Stop(pair("当天的收盘快照没有取到，过了午夜不能再补。", "The closing prices of the day were not taken, and after midnight they cannot be made up."), new_chain(self.day), step="capture")
        self.wait(self.day + CAPTURE_FROM, step="capture", why=[pair("收盘快照从 16:20 起取。", "The closing prices are taken from 16:20 on.")])
        self.insist("capture", "u0_eod_snapshot.py", "capture", "--allow-network", again={4: (30 * MINUTE, 99), 73: (10 * MINUTE, 99)}, until=midnight)
        if not self.captured(self.day):
            raise Stop(pair("程序说收盘快照已经取好，但没有当天的文件夹。", "The program says that it has taken the closing prices, but there is no folder of the day."), step="capture")

    def with_minutes(self) -> set[str]:
        """The sessions of which a finished capture holds the minute bars."""
        return {day for path in (self.data / "u0/minute_1m/live").glob("*/checks.json") for day in read(path)["covered"]}

    def minutes(self) -> None:
        """What is missing afterwards is for rule 3 to judge; here it is only said."""
        oldest, have = self.sessions[self.sessions <= self.day][-VENDOR_KEEPS], self.with_minutes()
        if str(self.day.date()) in have or self.end is None or not (self.is_list_day or self.args.rehearse or (self.captured(oldest) and str(oldest.date()) not in have)):
            return
        for left in (3, 2, 1, 0):
            if self.clock.now() >= self.day + MIDNIGHT_IN_TOKYO:
                self.notes.append(pair("分钟线没有取：太晚了，来不及重新开始。", "The minute bars were not fetched: it is too late to begin anew."))
                return
            try:
                self.run("minutes", "u0_minute_bars.py", "capture", "--allow-network", good=(0, 4))
                break
            except Failed as no:
                if no.code != 1:
                    raise
                if left:
                    self.wait(self.clock.now() + 30 * MINUTE, step="minutes", why=[pair("有些股票还没有取到，30 分钟后接着取。", "Some stocks are still missing; it goes on in 30 minutes."), *no.said])
        if str(self.day.date()) not in self.with_minutes():
            self.notes.append(pair("当天的分钟线没有取全。", "The minute bars of the day were not fetched completely."))

    def registered(self) -> bool:
        path = self.data / "u0/pit/delisting_fresh/delisting_manifest.json"
        return path.is_file() and china(read(path)["accepted_at"]) >= self.day

    def register(self) -> None:
        if self.registered():
            return
        self.insist("register", "u0_pit_intervals.py", "delistings", "--allow-network", again={3: (30 * MINUTE, 3)})
        if not self.registered():
            raise Stop(pair("退市名单没有更新到当天。", "The register of delisted stocks was not brought up to the day."), step="register")

    # the chain of day folders

    def folders(self) -> list[tuple[pd.Timestamp, pd.Timestamp, Path, bool]]:
        """Every finished folder of the chain: its session, when it was made, where it is, and whether the next one can stand on it; in this order."""
        found = []
        for path in self.chain.glob("[!.]*/manifest.json"):
            said = read(path)
            if said.get("kind") in ("base", "day") and (path.parent / "more.json").is_file():
                found.append((pd.Timestamp(said["day"]), china(said["made at"]), path.parent, said["the evening's program refuses"] is None))
        return sorted(found)

    def newest(self, day: pd.Timestamp) -> Path | None:
        return next((path for d, _, path, good in reversed(self.folders()) if d == day and good), None)

    def make_up(self) -> None:
        """A folder for each session between the newest one of the chain and today's, in order."""
        if not (good := [d for d, _, _, fine in self.folders() if fine and d < self.day]):
            raise Stop(pair("还没有可以接着做的数据文件夹。", "There is no folder of earlier tables to go on from."), new_chain(self.sessions[self.sessions < self.day][-1]), step="day")
        missing = self.sessions[(self.sessions > max(good)) & (self.sessions < self.day)]
        if absent := [d for d in missing if not self.captured(d)]:
            first = absent[0].date()
            raise Stop(pair(f"{first} 的收盘快照没有取到，那天以后的数据接不上。", f"The closing prices of {first} were never taken, so the tables cannot go on after that day."), new_chain(absent[-1]), step="day")
        for day in missing:
            self.make_folder(day)
            if self.newest(day) is None:
                raise Stop(pair(f"{day.date()} 的数据补做了，但仍不完整，后面的日子接不上。", f"The tables of {day.date()} were made up but are still not complete, so the next day cannot stand on them."), step="day")

    def make_folder(self, day: pd.Timestamp) -> Path:
        on = self.newest(self.sessions[self.sessions < day][-1])              # make_up has seen to it
        self.aside(*self.chain.glob(f".{day.date()}*"), *(p for p in self.chain.glob(f"{day.date()}*") if not (p / "manifest.json").is_file()))
        out = next(x for n in range(1, 1000) if not (x := self.chain / (f"{day.date()}_{n}" if n > 1 else f"{day.date()}")).exists())
        self.insist("day", "hybrid_later_tables.py", "day", "--day", day.date(), "--on", on, "--out", out, "--data", self.data, "--present", PROGRAMS, "--allow-network",
                    label=f"day_{out.name}", good=(0, 4), again={73: (10 * MINUTE, 6)}, about=day)
        if not (out / "manifest.json").is_file() or not (out / "more.json").is_file():
            raise Stop(pair("程序结束了，但当天的数据文件夹不在。", "The program has ended, but the folder of the day is not there."), step="day")
        return out

    # the money-flow tables

    def readings(self) -> list[dict]:
        """What the flow tables said of this evening from 22:00 on, oldest first."""
        found = [read(path) for path in (self.data / "u0/flows/evenings").glob(f"*/{self.day.date()}_status_*.json")]
        return sorted((one for one in found if china(one["retrieved_at"]) >= self.day + FLOWS_FROM), key=lambda one: china(one["retrieved_at"]))

    def first_reading(self) -> None:
        if not self.readings():
            self.wait(self.day + FLOWS_FROM, step="flows", why=[pair("当晚的各表从 22:00 起读。", "The tables of the evening are read from 22:00 on.")])
            decision = read(PROGRAMS / "configs/hybrid_evening.json")
            reason = [] if self.day <= tables.END else ["--allow-quarantined", f"the owner's decision of {decision.get('decided_on')} that the hybrid may be given days up to {decision.get('up_to')}"]
            self.insist("flows", "u0_flow_tables.py", "evening", "--allow-network", "--day", self.day.date(), "--out", self.data / "u0/flows/evenings", *reason, good=(0, 4), again={73: (10 * MINUTE, 12)})
            if not self.readings():
                raise Stop(pair("程序结束了，但没有说资金流各表读到了什么。", "The program has ended, but did not say what it read of the money-flow tables."), step="flows")
        if not any(d == self.day for d, *_ in self.folders()):
            self.wait(china(self.readings()[0]["retrieved_at"]) + APART, step="day", why=[pair("资金流各表要隔半小时再读一次。", "The money-flow tables are read a second time half an hour later.")])

    def named_hours(self) -> list[pd.Timestamp]:
        """From when on the flow tables that are not settled want another reading."""
        return [china(one["ask again from"]) for one in self.readings()[-1]["tables"].values() if not one.get("settled") and one.get("ask again from")]

    # the tries of a list day

    def took(self, step: str) -> pd.Timedelta | None:
        """How long the last one of this step took tonight."""
        found = [one for path in (self.place / "steps").glob(f"{step}_*.json") if (one := read(path))["code"] != 4 or step == "day"]
        last = max(found, key=lambda one: one["ended"], default=None)
        return None if last is None else china(last["ended"]) - china(last["began"])

    def inputs_take(self) -> pd.Timedelta:
        return max(INPUTS_TAKE, self.took("inputs") or INPUTS_TAKE)

    def latest(self) -> pd.Timestamp:
        """When a try has to begin at the latest."""
        return self.over - self.inputs_take() - (self.took("day") or DAY_TAKES)

    def refusal(self, n: int) -> dict | None:
        """How the try ``n`` was refused, if it was."""
        return next((one for label in (f"ask_{n}", f"inputs_{n}") if (one := self.record(label)) and one["code"] in (3, 4)), None)

    def why_not(self, n: int) -> list[dict]:
        """Why the try ``n`` was refused, in the words of the program that did."""
        for label in (f"ask_{n}", f"inputs_{n}"):
            if found := sorted((self.place / "answers").glob(f"{label}_*.json")):
                return read(found[-1])["against"]
        return []

    def next_try(self, since: pd.Timestamp) -> tuple[pd.Timestamp | None, list[dict]]:
        """When, after a refusal at ``since``, and what has to be said of it. None when no other try can end by 09:15."""
        now, named, latest = self.clock.now(), self.named_hours(), self.latest()
        when, free = (min(named), False) if named else (since + ANOTHER_TRY, True)
        if now >= self.day + pd.Timedelta(days=1) + ENDS:                     # days without a session: what was not there on the first morning is not asked for every hour
            when, free = max(when, since + LONG_EVENING), True
        when = max(now, min(when, latest) if free else when)                  # where nobody has named an hour, the last try may come earlier
        if when > latest:
            return None, []
        zh, en = ("资金流各表还没有公布齐", "The money-flow tables are not all published yet") if named else ("今晚的数据还不够打分", "Tonight's tables do not allow a score yet")
        return when, [pair(f"{zh}，{when:%m-%d %H:%M} 再试。", f"{en}; next try at {when:%H:%M} on {when:%m-%d}.")]

    def enough_memory(self) -> None:
        while (free := available_memory()) < FREE_MEMORY:
            self.wait(self.clock.now() + 5 * MINUTE, step="inputs", why=[pair(f"可用内存只有 {free / 1e9:.0f} GB，要等到有 {FREE_MEMORY / 1e9:.0f} GB。",
                                                                              f"Only {free / 1e9:.0f} GB of memory are available; it waits until there are {FREE_MEMORY / 1e9:.0f} GB.")])

    def answer_file(self, label: str) -> Path:
        """A new file for the answer: the program refuses one that is there."""
        folder = self.place / "answers"
        folder.mkdir(parents=True, exist_ok=True)
        return next(path for n in range(1, 1000) if not (path := folder / f"{label}_{n:03d}.json").exists())

    def one_try(self, n: int, folder: Path) -> int:
        """The inputs and the question: 0 when the evening may be scored, otherwise the code of the refusal."""
        out, model, about = self.place / f"inputs_{n}", self.args.model, self.place / f"inputs_{n}/manifest.json"
        if not about.is_file():
            self.enough_memory()
            if self.end is not None and self.clock.now() + self.inputs_take() > self.end:
                raise Over
            self.aside(*(p for p in (out, out.with_name(f"{out.name}.unfinished")) if p.exists()))
            code = self.run("inputs", "hybrid_evening.py", "inputs", "--day", self.day.date(), "--model", model, "--out", out, "--more", folder / "more.json",
                            *([] if self.args.rehearse else ["--book", self.book]), "--say", self.answer_file(f"inputs_{n}"), label=f"inputs_{n}", good=(0, 4, 5))
            if code:
                return code
        if not (one := self.record(f"ask_{n}")):
            return self.run("ask", "hybrid_evening.py", "ask", "--inputs", out, *(["--rehearse"] if self.args.rehearse else ["--book", self.book]), "--say", self.answer_file(f"ask_{n}"),
                            label=f"ask_{n}", good=(0, 3, 4, 5))
        return one["code"]

    def folder_since(self, n: int) -> Path | None:
        """Today's newest folder, if it was made after the try ``n`` was refused; the first try takes any."""
        after = china(self.refusal(n)["ended"]) if n else self.day
        return next((path for d, made, path, _ in reversed(self.folders()) if d == self.day and made >= after), None)

    def list_day(self) -> int:
        n = 1
        while True:
            if (one := self.record(f"ask_{n}")) and one["code"] == 0:
                return self.make_list(n)
            if self.written():                                                # its own notes of the evening are gone, but the list is there
                return self.say_list()
            if before := self.refusal(n):
                n += 1
                if not self.refusal(n) and not self.record(f"ask_{n}") and self.folder_since(n - 1) is None:
                    when, why = self.next_try(china(before["ended"]))
                    if when is None:
                        return self.no_list()
                    self.wait(when, "refused for now", why=[*why, *self.why_not(n - 1)])
                continue
            folder = self.folder_since(n - 1)
            if folder is None:
                if self.clock.now() > self.latest():
                    raise Over
                folder = self.make_folder(self.day)
            if self.one_try(n, folder) == 5:
                raise Over

    def no_list(self) -> int:
        """The evening ends without a score, and the last list stays. 0 when rule 3 has said so, 75 when it could not be asked, or when it said yes too late."""
        if self.written():                                                    # only the second list was not finished
            self.notes.append(pair("名单没有来得及重算核对。", "There was no time to compute the list a second time and check it."))
            self.say_list()
            return 75
        refused = [n for n in range(1, 1000) if self.refusal(n)]
        if any((one := self.record(f"ask_{n}")) and one["code"] == 0 for n in range(1, len(refused) + 2)):
            self.say("no list", why=[pair("今晚可以打分，但到 09:15 名单还没有算完。", "Tonight could be scored, but at 09:15 the list was not finished.")])
            return 75
        self.say("no list", why=self.why_not(refused[-1]) if refused else [pair("到 09:15 时各项数据还没有准备好。", "At 09:15 the tables were not ready yet.")])
        return 0 if any(self.record(f"ask_{n}") for n in refused) else 75

    def written(self) -> bool:
        return (self.book / f"lists/{self.day.date()}/list.json").is_file()

    def make_list(self, n: int) -> int:
        for step, done in (("list", self.written()), ("again", self.record("again"))):
            if not done and self.run(step, "hybrid_evening.py", "list", "--model", self.args.model, "--inputs", self.place / f"inputs_{n}", "--book", self.book, label=step, good=(0, 5, 7)) == 5:
                raise Over
        return self.say_list()

    def say_list(self) -> int:
        one = read(self.book / f"lists/{self.day.date()}/list.json")
        kept = one["verdict"] == lists.KEPT
        self.say("kept" if kept else "listed", why=[one["why there is no list"]] if kept and one.get("why there is no list") else [])
        return 0

    # the sessions without a list, and the rehearsal

    def usable_folder(self) -> Path:
        """Today's folder, one that tomorrow's can stand on."""
        while (folder := self.newest(self.day)) is None:
            if made := [at for d, at, *_ in self.folders() if d == self.day]:
                self.wait(max(made) + ANOTHER_TRY, step="day", why=[pair("当天的数据还不完整，过 45 分钟再试。", "The tables of the day are not complete yet; next try 45 minutes later.")])
            self.make_folder(self.day)
        return folder

    def late(self, folder: Path) -> None:
        """Once after each list, as soon as the trades of large shareholders have been read completely again."""
        ledger = TrialLedger(self.book / lists.LEDGER)
        made = [one for one in ledger.read(lists.FAMILY) if one["verdict"] == lists.MADE]
        last = made[-1]["window"]["signal"] if made else None
        if last is None or last >= str(self.day.date()) or any(one["verdict"] == lists.LATE and one["window"]["signal"] == last for one in ledger.read(lists.TRIES)):
            return
        if china(read(folder / "more.json")["holders"]["fetched up to"]) < self.sessions[self.sessions > last][0] + FLOWS_FROM:
            self.notes.append(pair("股东增减持今晚没有取全，晚录入的下次再查。", "The shareholder trades were not read completely tonight; the late entries are looked at next time."))
            return
        inputs = next((path.parent for path in sorted((self.args.work / last).glob("inputs_*/manifest.json")) if made[-1]["metrics"]["inputs"] in read(path)["files"].values()), None)
        if inputs is None:
            self.notes.append(pair(f"{last} 名单的输入不在了，晚录入的增减持没有查。", f"The inputs of the list of {last} are gone; the late entries were not looked at."))
            return
        self.run("late", "hybrid_evening.py", "late", "--inputs", inputs, "--more", folder / "more.json", "--book", self.book)

    def rehearsal(self) -> int:
        code = self.one_try(1, self.usable_folder())
        self.say("waiting", why=[pair("这是一次演练，没有写入任何账本。", "This was a rehearsal; nothing was written into the book."),
                                 pair("今天的数据可以打分。", "These tables could be scored.") if code == 0 else pair("今天的数据不能打分，原因如下。", "These tables could not be scored, for these reasons."),
                                 *([] if code == 0 else self.why_not(1))])
        return 0

    def go(self) -> int:
        """The whole evening; gives the exit code."""
        try:
            tables.may_read(self.day, read(PROGRAMS / "configs/hybrid_evening.json"))
        except tables.Refused as no:
            raise Stop(pair(f"所有者没有同意读这一天。程序的原话：{no}", f"The owner has not agreed to this day. In the program's words: {no}")) from None
        try:
            self.capture()
            self.minutes()
            self.register()
            self.make_up()
            self.first_reading()
            if self.args.rehearse:
                return self.rehearsal()
            if self.is_list_day:
                return self.list_day()
            self.late(self.usable_folder())
            self.say("waiting")
            return 0
        except Over:
            if self.is_list_day and not self.args.rehearse:
                return self.no_list()
            self.say("stopped", self.said and self.said["step"], [pair("到 09:15 这一晚已经结束，这一步没有做完，下一晚先补上。", "The evening ended at 09:15 before this step was done; the next evening makes it up first.")])
            return 75


def new_chain(day: pd.Timestamp) -> dict[str, str]:
    command = f"hybrid_later_tables.py base --to {day.date()} --present <checkout> --out <data>/u0/hybrid_evening/base_{day.date()}"
    return pair(f"从已有的数据重新开始可以补救：{command}", f"A new beginning from the stored tables would help: {command}")


def end_of(keeper: subprocess.Popen) -> None:
    """Afterwards neither the keeper nor anything below it lives."""
    if keeper.poll() is None:
        keeper.terminate()
        try:
            keeper.wait(GRACE + 15)
        except subprocess.TimeoutExpired:
            keeper.kill()
            keeper.wait()
    keeper.stdin.close()


# -- the command --------------------------------------------------------------------------------------------------

def calendar(data: Path) -> pd.DatetimeIndex:
    table = pd.read_parquet(data / "u0/pit/trading_calendar.parquet", columns=["trade_date", "is_open"])
    return pd.DatetimeIndex(pd.to_datetime(table.loc[table["is_open"].astype(bool), "trade_date"])).sort_values().unique().as_unit("ns")


def evening_of(now: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The session whose evening it is, from 15:30 to 09:15 of the next one; none during a session."""
    begun = sessions[sessions + BEGINS <= now]
    after = sessions[sessions > begun[-1]] if len(begun) else []
    return begun[-1] if len(after) and now < after[0] + ENDS else None


@contextmanager
def alone(work: Path) -> Iterator[int | None]:
    """The lock beside the work folder, or None when another one has it. It goes with the process, and with the keeper of its child."""
    path = work.with_name(f"{work.name}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        until = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    yield None
                    return
                time.sleep(0.05)
        yield lock.fileno()


def main(argv: Sequence[str] | None = None) -> int:
    parser, paths = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), quant_paths()
    parser.add_argument("--day", help="the session, as 2027-01-07; default: the one whose evening it is now")
    parser.add_argument("--model", type=Path, required=True, help="folder that `hybrid_evening.py keep` has written")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--rehearse", action="store_true", help="any session, up to the answer of rule 3; nothing goes into the book")
    parser.add_argument("--data", type=Path, default=paths.data_root)
    parser.add_argument("--book", type=Path, default=paths.home / lists.PLACE_OF_THE_BOOK)
    parser.add_argument("--work", type=Path, help="folder of this command; default: <data>/u0/hybrid_evening/tonight")
    parser.add_argument("--now", type=Path, help="tests only: a file that holds the hour")
    args = parser.parse_args(argv)
    args.work = args.work or args.data / "u0/hybrid_evening/tonight"
    args.model, args.data, args.book, args.work = (x.resolve() for x in (args.model, args.data, args.book, args.work))
    if not args.allow_network:
        parser.error("the evening reads its sources from the network: --allow-network")
    if not (args.model / "manifest.json").is_file():
        parser.error("--model: this folder has no manifest.json, so it holds no kept model")
    if args.now and any(x.is_relative_to(lists.RUNTIME.resolve()) for x in (args.data, args.book, args.work)):
        parser.error("--now is for tests, and never goes with the real folders")
    clock, sessions = Clock(args.now), calendar(args.data)
    now = clock.now()
    try:
        day = pd.Timestamp(args.day) if args.day else evening_of(now, sessions)
    except ValueError:
        parser.error(f"--day: {args.day} is no day")
    if day is None:
        print(f"{now:%Y-%m-%d %H:%M} in China: no evening is going on; nothing to do")
        return 0
    if day not in sessions or not (sessions > day).any():
        parser.error(f"{day.date()} is no session, or the last one of the calendar")
    if now < day:
        parser.error(f"the evening of {day.date()} is still to come")
    with alone(args.work) as lock:
        if lock is None:
            print("another evening command is running; nothing to do")
            return 0
        evening = Evening(day, sessions, args, clock, lock)
        if now >= evening.over and not args.rehearse:
            done = evening.newest(day) is not None and (not evening.is_list_day or evening.written())
            print(f"the evening of {day.date()} is over" + ("" if done else ", and it was not finished"))
            return 0 if done else 75
        return guarded(evening)


def guarded(evening: Evening) -> int:
    """The evening with somebody who listens to signals, and who writes down how it ended."""
    def end(number, frame):
        evening.asked_to_end = True

    before = {one: signal.signal(one, end) for one in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        code = evening.go()
    except Stop as no:
        evening.say("stopped", no.step or (evening.said and evening.said["step"]), no.why)
        code = 4
    except Exception as no:  # noqa: BLE001 - whatever it was, the page has to say that nothing goes on
        traceback.print_exc()
        words = without_paths(f"{type(no).__name__}: {no}")
        evening.say("stopped", evening.said and evening.said["step"], [pair(f"这个命令自己出错了。原话：{words}", f"This command itself has failed. In its words: {words}")])
        code = 4
    finally:
        for one, handler in before.items():
            signal.signal(one, handler)
    print(json.dumps(evening.said, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
