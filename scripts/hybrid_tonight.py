#!/usr/bin/env python3
"""One whole evening of the hybrid model of ALPHA_C37: calls the programs that make it, one after the other, and says in one small file where the evening stands.

  hybrid_tonight.py --allow-network [--day D] [--model KEPT] [--rehearse] [--data FOLDER] [--book FOLDER] [--work FOLDER]

It computes nothing and judges nothing: whether an evening may be scored, and everything about the score and the list, is said by scripts/hybrid_evening.py, by its exit codes and its ledger. No option skips a check, and an
evening that may be scored is never tried with other inputs. All hours are China time. An evening lasts from 15:30 of its session to 09:15 of the next one; without --day it is the one that is going on.

Every session: first the closing capture (from 16:20, when that program allows it; what was missed cannot be made up), the minute bars (on a list day, or when a session would otherwise fall out of the last five, the only ones
that the vendor keeps; begun as long as their 150 minutes and everything behind them fit in before 09:15), the register of delistings, the sessions that the chain of day folders still lacks, from 22:00 the first reading of
the money-flow tables, and half an hour after it ended the folder of the day, whose program reads them again by itself. On a list day then the inputs, the question of rule 3, and the list, which is computed twice: the second
time confirms it, bit for bit, or makes the evening void, and that is final. When the answer is no, everything from the folder of the day on is made anew at the hour that the flow tables' own status names, or else after 45
minutes, or after six hours once the first morning is over, as long as a try with everything behind it can still end by 09:15, by the longest times of the last five evenings: six times on one evening at most, twelve when days without a session follow. On the sessions after
a list day: how the trades of large shareholders that were entered late change the columns of the last list, once; and on every session without a list the inputs and the question of rule 3 all the same, once, with
`ask --rehearse`: nothing is scored and nothing goes into the book, and the status says what would stand against a list.

Until both computations agree the status does not even say whether there is a list. A second one that the machine has cut short is made by the next start of this command, before anything else but the closing capture, with the same
inputs, also after 09:15, until 22:00 of the next signal day; what is not done by then is void. One that has ended by itself without confirming the list is not begun again.

What the machine has ended before there is a score is begun again with the same inputs after ten minutes, as long as it can still be ready by 09:15, also by a new start: when `list` or `late` ends with 4 (the card cannot be opened,
or is full), when a signal has ended a program (exit codes from 128 on, as when the memory was full), and when it has reached its limit; what asks a vendor then six times in one start at most. After the score is written nothing is
begun again but the second computation.

A site that has refused a question is asked nothing more before 07:30 of the next morning, by no step and by no later start: <work>/refused.json names it. Only the closing capture, which cannot wait for the morning, is asked
for again after every end that is no plain refusal ("not now", an error of its own, a signal, its limit, too little disk): every half hour for the first six times, then every hour until 23:30; after a plain refusal (401, 403, 451)
the chain ends there. www.szse.cn is asked
six questions on one evening at most, the last two of them from 07:30 of the next morning on; they are counted over all starts in <work>/counts, as the log of the register shows them, and a program that is about to put one more is
ended. An answer that is no list, such as a page of words, counts as a refusal. While the register waits for the morning the flow tables are read for the first time. Without the one model that configs/hybrid_evening_model.json names,
everything is collected and the status says from the start that there will be no list.

Every status also says when the tables that are read whole once a month were last read so, and by when they have to be again. This command does not start those readings (hybrid_later_tables.py monthly, u0_flow_tables.py margin).
While a program runs, its step says since when, in China time, and how long it usually takes. Every status of a rehearsal begins with the sentence that it is one. A status of a day that is still to come counts for nothing.

A file of this command that is broken (in <work>: running/, refused.json, counts/, times.json, D/steps/) is moved to <work>/aside, every status says so, and nothing stops for it; but when nobody knows who has refused, everybody has
until 07:30, and when nobody knows how often somebody was asked, all questions of the evening are used. Neither holds for the closing capture. Until that is
taken, a status, log, count or lock that cannot be written is named on the screen and passed over; afterwards it stops the evening. When the calendar cannot be read or ended days ago, the closing prices of a weekday are tried first and
then the command stops. However it ends, the status says so. An exit code, a verdict of the book, a table, or a word in the status of the flow tables or in a folder's manifest that this command does not know stops it with that as the
reason; it is never taken for something that it knows.

--rehearse does the same on any session as on a list day, asks with `ask --rehearse`, once, and ends. Each rehearsal has a number and a folder of its own, <work>/D_rehearsal_n, whose rehearsal.json names the sha256 of the model and
of the programs; its status lies there too, and nothing goes into the book. An evening that is over can be rehearsed too.

Limits are measured by a clock that stands still while the computer sleeps, the end of the evening by the one on the wall. If this command and the keeper of its child are both killed, the next start ends what still lives in the
session that was written down in <work>/running, if it is certainly of this command; anything else it names, and stops after the closing capture.

What is finished is not done again after a stop; what was left half done is moved to <work>/aside and made anew, but for the inputs, whose program proves and uses its own finished parts. This proves that a step is finished
(<data> is runtime/data, <work> <data>/u0/hybrid_evening/tonight, <book> runtime/paper/hybrid_evening, <chain> <data>/u0/hybrid_evening, D the session, n the number of the try):

  step      program                             proof                                                                       ends well with                      at most
  capture   u0_eod_snapshot.py capture          <data>/u0/eod_snapshots/published/D/manifest.json                           0; the others again, see above       15 minutes
  minutes   u0_minute_bars.py capture           in finished folders <data>/u0/minute_1m/live/* whole answers of D, given    0, 4; 1 again, three times          150 minutes
                                                after 15:35, for 98% of the stocks that traded, in Shanghai and in Shenzhen;
                                                or it has ended well once tonight: what is missing then is said
  register  u0_pit_intervals.py delistings      "accepted_at" in <data>/u0/pit/delisting_fresh/delisting_manifest.json      0; 3, 75 again, see above           30 minutes
                                                on the session or later
  flows     u0_flow_tables.py evening           a <data>/u0/flows/evenings/*/D_status_*.json written from 22:00 on          0, 4; 73 again, twelve times        60 minutes
  day       hybrid_later_tables.py day          <chain>/D or <chain>/D_2, _3 ... with a manifest.json of that day, for      0, 4 with the folder                90 minutes
                                                on which the next evening can stand, as it says itself
  inputs    hybrid_evening.py inputs            <work>/D/inputs_n/manifest.json                                             0; 4 is a refusal for now           90 minutes
  ask       hybrid_evening.py ask               <work>/D/steps/ask_n.json, written here when it has ended                   0; 3, 4 are refusals for now        20 minutes
  list      hybrid_evening.py list              a line LIST or NO LIST WITHIN THE LIMITS of D in <book>/ledger.jsonl        0, 7; 4 again, see above            45 minutes
  again     hybrid_evening.py list              a line THE SAME AGAIN of D there                                            0, 7; 4 again, see above            45 minutes
  late      hybrid_evening.py late              a line LATE ENTRIES of that list's day there                                0; 4 again, see above               60 minutes

Any other end of a program, or one that takes longer, stops the evening; the same command goes on where it stopped. What a program prints is in <work>/D/logs/<step>.log. Before each step 8 GB of the disk have to be free (1 GB
for the closing capture), or the evening stops; before every try of the inputs 32 GB of memory have to be available, 29 GB in the last ten minutes in which it can still begin, or it waits for them and says so. On the last session of the trading calendar it stops after the minute bars.

Every program is told to read and write below the one folder --data; the status ("data") and the logs name it. hybrid_evening.py, and u0_flow_tables.py when the program of the day calls it, each take a part of it from a place
of their own: when that is another folder, the evening stops after the closing capture and says so.

Exit codes: 0 finished (also: no list because rule 3 said no to the end, no list within the limits, no model named and everything collected, nothing to do, another one is running); 2 wrong call; 4 stopped, status.json says at
which step and why; 75 the evening is over and something could not be read or done in time, or the evening is void.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

#: as this command was started: what its own imports add to the environment (numexpr and bottleneck off) is not for the programs that it calls
ENVIRONMENT = dict(os.environ)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from quantagent.config.paths import quant_paths  # noqa: E402
from quantagent.data.ashare.env import redact  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import hybrid_evening_list as lists, hybrid_evening_rules as rules, hybrid_evening_tables as tables  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger  # noqa: E402

#: the checkout whose programs are called; the flow tables and the minute bars lie in the same one
PROGRAMS = REPO
MINUTE, HOUR = pd.Timedelta(minutes=1), pd.Timedelta(hours=1)
BEGINS, CAPTURE_FROM, FLOWS_FROM, ENDS, MORNING = 15.5 * HOUR, 16 * HOUR + 20 * MINUTE, 22 * HOUR, 9 * HOUR + 15 * MINUTE, 7.5 * HOUR
MINUTES_FINAL = 15 * HOUR + 35 * MINUTE          # an answer given earlier does not hold the whole session
APART = 30 * MINUTE                              # between the end of the first reading of the flow tables and the folder of the day, which reads them again
ANOTHER_TRY = 45 * MINUTE                        # when the flow tables name no hour
INPUTS_TAKE = 35 * MINUTE                        # at least
EVENINGS_MEASURED = 5                            # a step is taken to last as long as the longest time on so many earlier evenings, or tonight; where there is none, half its limit
#: minutes that a step has taken in a trial with the real programs, one line for each, as ``"list": 6.5,``; the names are those of ``STEPS``. They count until an evening has been measured here; without a line, half the limit
MEASURED: dict[str, float] = {                   # trials of 2027-01-02 on a busy machine, with the evening of 2026-12-31
    "capture": 1.0,
    "minutes": 90.0,
    "register": 0.5,
    "flows": 13.0,                               # slow answers included: 65 questions took 206 seconds when none failed; usually 5 to 13 minutes, 24 at most
    "day": 6.0,                                  # with a reading of the flow tables in it that broke off after 202 seconds
    "inputs": 36.0,
    "ask": 0.5,
    "list": 1.0,                                 # scoring took 6.5 seconds and choosing 0.2; the rest is for the start and the checks
    "again": 1.0,
    "late": 5.0,                                 # the fields alone: about 4 minutes
}
LONG_EVENING = 6 * HOUR                          # between two tries after the first morning, when the market is closed for days
DAY_RUNS, DAY_RUNS_WHEN_LONG = 6, 12             # how often the folder of a day is made on its evening, and when days without a session follow
VENDORS_AGAIN = 6                                # how often in one start a program that asks a vendor is begun again after it was killed or has reached its limit
IN_VAIN = ("计算指标的程序 hybrid_evening.py 等内存没有等到", "hybrid_evening.py, which computes what the model is given, has waited for memory in vain")      # the sentence begins so, and a later start knows it by that
CARD_SHUT = 10 * MINUTE                          # when the card could not be opened, or was full, nothing is written: the same is asked for once more after that time, as long as it can still be ready in time
SAY_HOW = 7                                      # days before a whole reading is due the status names the commands
SPARE = 10 * MINUTE                              # what the last folder of a day without a list may take longer than the one before
BESIDE_A_READING = 3 * MINUTE                    # what the folder of a day needs beside the reading of the flow tables in it
RESERVE = 5 * MINUTE                             # how much earlier than it must the last try begins when the source of the flow tables gives no answer
CAPTURE_AGAIN, CAPTURE_AGAIN_UNTIL = 6, 23.5 * HOUR     # the closing capture cannot be made up, so after every end that is no plain refusal it is begun again: so often every half hour, then every hour, until then
SZSE_QUESTIONS, SZSE_KEPT = 6, 2                 # to www.szse.cn on one evening at most, and how many of them are kept for 07:30 of the next morning. A cut connection makes one run ask up to three times
VENDOR_KEEPS = 5                                 # sessions of minute bars
WARN_OF_THE_CALENDAR = pd.Timedelta(days=30)     # before its last session; the flow tables want 15 more days than the evening
FREE_DISK, FREE_MEMORY = 8e9, 32e9               # bytes; on 2027-01-02 the inputs of a real evening reached 27.9 GB in one process
LAST_START, FREE_AT_THE_LAST = 10 * MINUTE, 29e9     # so shortly before the inputs have to begin at the latest, so much is enough
FREE_FOR_THE_CAPTURE = 1e9                       # it takes a few megabytes, and cannot be made up
HEARTBEAT = 4 * MINUTE                           # the status file says at least every five minutes that somebody is at work
GRACE = 20.0                                     # seconds from SIGTERM to SIGKILL
AFTER_THE_TABLES = ("inputs", "ask", "list", "again")     # what a try still has before it once the folder of the day is there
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


#: whom each step asks. One that refuses is not asked again by any step before 07:30 of the next morning
SINA, EASTMONEY, TENCENT, TENCENT_MINUTES, SZSE, SSE, TICKFLOW = "finance.sina.com.cn", "datacenter-web.eastmoney.com", "qt.gtimg.cn", "web.ifzq.gtimg.cn", "www.szse.cn", "query.sse.com.cn", "api.tickflow.org"
HOSTS = {"capture": (TENCENT,), "minutes": (TENCENT_MINUTES,), "register": (SZSE, SSE), "flows": (EASTMONEY,), "day": (EASTMONEY, SINA, "vip.stock.finance.sina.com.cn", TICKFLOW)}
#: the fixed line of hybrid_later_tables.py, for each site that has refused, whatever the end. It passes on what its flow tables and minute bars were told, so for the folder of the day nothing else counts
REFUSED_BY = re.compile(r"^REFUSED BY ([^\s:]+): *\S")
#: what the closing capture says of its questions: a plain refusal, and everything else that is no answer: too fast, a server that is not well, a connection that is cut or silent
PLAIN = re.compile(r"ENTITLEMENT|HTTP (?:401|403|451)\b")
NOT_NOW = re.compile(r"HTTP \d{3}\b|RATE_LIMITED|TRANSIENT|\bnot asked\b|no complete answer|Timeout|timed out|Connection")
CAPTURE_TRIED = "capture, not now"               # the name under which its tries are counted
CUT = "the connection was cut, asked again in"   # a line of u0_pit_intervals.py for each question that it puts once more
#: how the others write that somebody has refused, and what tells in such a line who it was; otherwise it was the first one of the step
REFUSAL = re.compile(r"HTTP (?:3\d\d|401|403|429|451|456|501|555)\b|\b(?:401|403|429|451|456|501|555) (?:Client|Server) Error")
WHO = re.compile(r"(stock_info_sh)|(stock_info_sz)")


def pair(zh: str, en: str) -> dict[str, str]:
    return {"zh": zh, "en": en}


#: every verdict that a line of the book may have; another one is no reason to go on as if it were not there
VERDICTS = {lists.FAMILY: {lists.MADE, lists.KEPT, lists.VOID}, lists.TRIES: {lists.ALLOWED, lists.REFUSED, lists.SCORED, lists.SAME, lists.LATE, lists.VOID}}


UNCHECKED = pair("名单还没有重算核对；两遍相同以前不展示。", "The list has not been computed a second time yet; until both agree it is not shown.")


class Stop(Exception):
    """The evening cannot go on by itself. ``why``: sentences in both languages."""

    def __init__(self, *why: dict[str, str], step: str | None = None):
        super().__init__(why[0]["en"])
        self.why, self.step = list(why), step


class CalendarEnded(Exception):
    def __init__(self, last: pd.Timestamp):
        super().__init__(f"the trading calendar ended on {last.date()}")
        self.said = pair(f"交易日历只到 {last.date()}，不知道今天是否开市；要接上新的一年：u0_pit_intervals.py calendar --allow-network。",
                         f"The trading calendar ended on {last.date()}, so nobody knows whether today is a session; it has to be continued: u0_pit_intervals.py calendar --allow-network.")


class Failed(Stop):
    """A program ended with a code that is not one of its good ones."""

    def __init__(self, code: int, words: str, step: str, answer: Sequence[dict] = ()):
        said = [*answer] or ([pair(f"程序的原话：{words}", f"In the program's words: {words}")] if words else [])
        super().__init__(pair(f"程序以退出码 {code} 结束。", f"The program ended with exit code {code}."), *said, step=step)
        self.code, self.words, self.said = code, words, said

    @property
    def of_the_machine(self) -> bool:
        """It did not end by itself: a signal has ended it, as when the memory was full."""
        return self.code >= 128


class TooLong(Stop):
    """A program was ended at its limit, which is a reason of the machine as well."""
    of_the_machine, code = True, None

    @property
    def said(self) -> list[dict[str, str]]:
        return self.why


class NoRoom(Stop):
    """Too little of the disk is free to begin a step."""


class Enough(Stop):
    """A program was ended because it was about to ask once more than it may."""


class Spent(Stop):
    """The folder of a day has been made as often as it may be on one evening."""


class Over(Exception):
    """It is 09:15 of the next session, or what is left does not fit in before."""


# -- the clock, and the child processes -----------------------------------------------------------------------

def china(x: str | pd.Timestamp) -> pd.Timestamp:
    """A time with its zone as one in China without it, whole seconds."""
    at = pd.Timestamp(x)
    return (at if at.tzinfo is None else at.tz_convert("Asia/Shanghai").tz_localize(None)).floor("s")


def told(at: pd.Timestamp) -> str:
    return f"{at:%Y-%m-%dT%H:%M:%S}+08:00"


def day_of(status: Mapping, now: pd.Timestamp) -> str:
    """Whose evening a status is of. One of a day that is still to come was written by a wrong clock: it counts for nothing, or no evening before that day could be told."""
    day = pd.Timestamp(status["day"] + "")
    if str(day.date()) != status["day"] or day > now:
        raise ValueError(f"a status of {status['day']}")
    return status["day"]


class Clock:
    """The hour in China. For the tests it stands in a file, which they and their stand-ins move, and waiting moves it."""

    def __init__(self, file: Path | None = None):
        self.file, self.poll = file, 0.005 if file else 0.5

    def now(self) -> pd.Timestamp:
        return china(self.file.read_text().strip() if self.file else pd.Timestamp.now(tz="Asia/Shanghai"))

    def steady(self) -> float:
        """Seconds that only grow, and stand still while the computer sleeps: for limits. For the tests the file beside the clock's says how many minutes of its time the computer has slept."""
        if not self.file:
            return time.monotonic()
        slept = self.file.with_name(f"{self.file.name}.asleep")
        return self.now().timestamp() - 60 * (float(slept.read_text()) if slept.exists() else 0)

    def sleep(self, much: pd.Timedelta, stop: Callable[[], bool]) -> None:
        if self.file:
            self.file.write_text(told(self.now() + much), encoding="utf-8")
            return
        until = time.monotonic() + much.total_seconds()
        while (rest := until - time.monotonic()) > 0 and not stop():
            time.sleep(min(1.0, rest))


def put(path: Path, text: str) -> None:
    """A file that is there as a whole or not at all, also when the power fails at any moment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f".{path.name}.tmp")
    with half.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(half, path)
    on_the_disk(path.parent)


def on_the_disk(folder: Path) -> None:
    """That a name has changed in it is written down too."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


#: Runs one program in a session of its own and ends everything that it has started: when it is told to (SIGTERM), when the program has ended, and at once when this command dies, however that happens, because then the
#: pipe on its standard input closes. It holds this command's lock meanwhile, so that no other one begins beside a child that still lives. If the keeper itself is killed, the kernel ends the program,
#: but not what that has started: therefore its session is written down before it begins, and the line is taken away when nothing of it lives any more (``end_what_was_left``).
KEEPER = r"""
import ctypes, os, select, signal, sys, time
nice, grace, lock, record, about, argv = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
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
        started = open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19]
        if record:                                 # none when it cannot be written and the closing prices cannot wait
            with open(record + ".new", "w") as file:
                file.write(about.replace('"SESSION"', str(os.getpid())).replace('"STARTED"', started))
                file.flush()
                os.fsync(file.fileno())
            os.replace(record + ".new", record)
            folder = os.open(os.path.dirname(record), os.O_RDONLY)
            os.fsync(folder)
            os.close(folder)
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
            try:
                os.unlink(record)
            except OSError:
                pass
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

#: the same boot of the computer, without which the number of a process says nothing
BOOT = Path("/proc/sys/kernel/random/boot_id")


@dataclass(frozen=True)
class Process:
    pid: int
    session: int
    started: int                                 # in ticks since the computer began
    mine: bool                                   # of the same user
    words: str                                   # its command line


def process(pid: int) -> Process | None:
    """A process that lives; None when there is none, or when it has ended and nobody has asked for its code."""
    try:
        said = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if said[0] in "ZX" else Process(pid, int(said[3]), int(said[19]), os.stat(f"/proc/{pid}").st_uid == os.getuid(), Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip())
    except (FileNotFoundError, ProcessLookupError):
        return None


PATH = re.compile(r"(?<![\w:/.~-])~?(?:/[^\s/:'\",;()\[\]]+)+/?")


#: the folder that hybrid_evening.py reads the registered tables and the calendar from, whatever it is told (``DATA`` of alpha_c33.py)
REGISTERED = lists.RUNTIME / "data"


def told_where(program: str, data: Path) -> tuple[list[object], dict[str, str]]:
    """What a program is given so that it reads and writes below ``data``: its options, where it has some, and its environment, which goes on to what it starts itself. Without them a program takes the ``runtime`` of
    the checkout that it lies in. Every one that this command calls stands here."""
    u0 = data / "u0"
    return {"u0_eod_snapshot.py": [], "u0_minute_bars.py": ["--data", data, "--raw", u0 / "minute_1m/raw"], "u0_pit_intervals.py": ["--out-dir", u0 / "pit/delisting_fresh"],
            "u0_flow_tables.py": ["--data", data, "--raw", u0 / "flows/_raw_present", "--calendar", u0 / "pit/trading_calendar.parquet", "--out", u0 / "flows/evenings"],
            "hybrid_later_tables.py": ["--data", data], "hybrid_evening.py": []}[program], {**ENVIRONMENT, "QUANTAGENT_DATA_ROOT": str(data)}


def same_folder(one: Path, other: Path) -> bool:
    try:
        return one.samefile(other)
    except OSError:
        return False


def cannot_be_told(data: Path) -> dict[str, str] | None:
    """Two programs look in a folder of their own for a part of what they read: why the evening cannot go on with another one. hybrid_evening.py does always, and u0_flow_tables.py when hybrid_later_tables.py calls it, which
    does not say where the stored answers lie; it also keeps its lock there."""
    mark = PROGRAMS / ".git"                                                  # of a worktree a file that names the checkout it belongs to, as u0_flow_tables.py reads it
    checkout = Path(mark.read_text(encoding="utf-8").partition("gitdir:")[2].strip()).parents[2] if mark.is_file() else PROGRAMS
    for program, place in (("hybrid_evening.py", REGISTERED), ("u0_flow_tables.py", checkout / "runtime/data")):
        if not same_folder(data, place):
            return pair(f"{program} 总是读 {place}，不能让它读 {data}；这一晚只能用 --data {place} 做。", f"{program} always reads {place} and cannot be told to read {data}; an evening can only be made with --data {place}.")
    return None


def without_paths(text: str) -> str:
    """Words of a program without the folders of this computer, and without the value of any credential."""
    return PATH.sub(lambda path: Path(path[0]).name, redact(text))


def days(n: int) -> str:
    return f"{n} day" if n == 1 else f"{n} days"


def of_a_program(pairs: Sequence[Mapping]) -> list[dict[str, str]]:
    return [pair(*(without_paths(one[x])[:2000] for x in ("zh", "en"))) for one in pairs]


def in_memory() -> int:
    """A file without a name that needs no disk. (The Python that runs this has no os.memfd_create.)"""
    handle, path = tempfile.mkstemp(dir="/dev/shm")
    os.unlink(path)
    return handle


def printed(log: Path, since: int) -> list[str]:
    with log.open("rb") as file:
        file.seek(since)
        return [x.strip() for x in file.read().decode("utf-8", "replace").splitlines() if x.strip()]


def available_memory() -> float:
    said = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    return int(said[1]) * 1024.0


def answered(path: Path) -> pd.Timestamp | None:
    """When the vendor gave a stored answer about minute bars, in China; the time stands at its beginning."""
    try:
        with gzip.open(path, "rb") as file:
            said = re.match(rb'\{"retrieved_at": "([^"]+)"', file.read(200))
    except (OSError, EOFError):
        return None
    return china(said[1].decode()) if said else None


def free_disk(path: Path) -> float:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def named_model(given: Path | None, data: Path) -> tuple[Path | None, dict | None]:
    """The folder of the one model that the evenings may use, or why there is none."""
    def without(zh: str, en: str) -> tuple[None, dict]:
        return None, pair(f"名单日不会有名单：{zh}", f"There will be no list on a list day: {en}")
    try:
        digest = read(PROGRAMS / "configs/hybrid_evening_model.json")["sha256 of its manifest.json"]
    except (OSError, ValueError, KeyError, TypeError):
        return without("写明用哪个模型的文件读不出来。", "the file that names the model cannot be read.")
    if not isinstance(digest, str):
        return without("还没有指定用哪个模型。", "nobody has named the model yet.")
    about = (given or data / "u0/hybrid_evening/kept" / digest[:12]) / "manifest.json"
    if not about.is_file():
        return without(f"指定的模型（{digest[:12]}）不在该在的地方。", f"the model that is named ({digest[:12]}) is not where it should be.")
    try:
        here = hash_file(about)
    except OSError:
        return without(f"指定的模型（{digest[:12]}）读不出来。", f"the model that is named ({digest[:12]}) cannot be read.")
    if here != digest:
        return without(f"这里的模型不是指定的那一个（{digest[:12]}）。", f"the model here is not the one that is named ({digest[:12]}).")
    return about.parent, None


#: the files in which this command keeps something for its next start, and what has to be right in each; one that is not so is set aside (``Evening.kept``)
FORMS: dict[str, Callable[[dict], object]] = {
    "running": lambda said: (said["session"] + said["started"], said["boot"] + said["program"], [folder + "" for folder in said["folders"]]),
    "refused": lambda said: [(china(one["not before"]) > china(one["at"]), one["refused"] is True, one["step"] + one["words"], [x["zh"] + x["en"] for x in one.get("why", [])]) for one in said.values()],
    "counts": lambda said: [much + 0 for much in said.values()],
    "times": lambda said: [(pd.Timestamp(day), 0.0 + much) for of_a_step in said.values() for day, much in of_a_step.items()],
    "steps": lambda said: (china(said["ended"]), said["step"] + "", said["step"] == "again" or (0, 3, 4, 5, 7).index(said["code"]), said["code"] is None or said["code"] + 0),
}
#: a name that stands for every site, for when nobody knows who has refused; and the mark of a count that nobody knows
EVERYBODY, ALL_USED = "*", "all questions of this evening count as asked"


# -- the evening ------------------------------------------------------------------------------------------------

class Evening:
    """The evening of one session. What is on the disk says which steps are done; each method makes sure that one of them is."""

    def __init__(self, day: pd.Timestamp, sessions: pd.DatetimeIndex, args: argparse.Namespace, clock: Clock, lock: int, no_lock: dict | None = None):
        self.day, self.sessions, self.args, self.clock, self.lock, self.no_lock = day, sessions, args, clock, lock, no_lock
        self.data, self.book, self.chain = args.data, args.book, args.data / "u0/hybrid_evening"
        self.place = args.work / f"{day.date()}"
        self.number = 0
        if args.rehearse:                                                     # each has its own inputs and its own answer: the model or a program may be another one than last time
            self.number = next(n for n in range(1, 1000) if not (args.work / f"{day.date()}_rehearsal_{n}").exists())
            self.place = args.work / f"{day.date()}_rehearsal_{self.number}"
        self.status_file = (self.place if args.rehearse else self.book) / "status.json"
        days = lists.list_days(sessions) if len(sessions) else sessions       # none when the calendar cannot be read: then there is the closing capture and nothing else
        self.is_list_day, self.next_list_day = day in days, next(iter(days[days > day]), None)
        after = sessions[sessions > day]
        self.last_session = not len(after)
        self.over = (day + pd.Timedelta(days=1) if self.last_session else after[0]) + ENDS
        self.long = self.over > day + pd.Timedelta(days=1) + ENDS
        #: a rehearsal of an evening that is over has no end of its own
        self.end = None if args.rehearse and clock.now() >= self.over else self.over
        self.asked_to_end, self.said, self.step, self.notes = False, None, None, []
        self.taken = False                                                    # whether the closing prices are: until then nothing that cannot be written down keeps them back
        self.unwritten: dict[Path, str] = {}                                  # what a file would say that could not be written before that
        self.lines_of_it: list[str] = []                                      # what the last program has printed
        self.model, self.no_model = named_model(args.model, self.data)
        try:
            self.before = read(self.status_file)                              # what the status said when this command began
            day_of(self.before, clock.now())
            self.before["state"], [one["zh"] + one["en"] for one in self.before["why"]]
        except (OSError, ValueError, KeyError, TypeError):
            self.before = {"day": "", "state": None, "why": []}

    # what is kept for the next start

    def put(self, path: Path, text: str) -> None:
        """Before the closing prices are taken nothing stops for a file that cannot be written: this start remembers what it would say, and it is written when they are there."""
        try:
            put(path, text)
            self.unwritten.pop(path, None)
        except OSError as no:
            if self.taken:
                raise
            self.passed_over(path, no)
            self.unwritten[path] = text

    def passed_over(self, path: Path, no: OSError) -> None:
        words = f"{type(no).__name__}: {without_paths(str(no))}"
        note = pair(f"取收盘快照以前 {path.name} 写不下来（{words}）。", f"{path.name} could not be written before the closing prices were taken ({words}).")
        if note not in self.notes:
            self.notes.append(note)
            print(f"{path} cannot be written, and the closing prices are taken all the same: {words}", file=sys.stderr, flush=True)

    def they_are_taken(self) -> None:
        """The closing prices are there; from here on a file that cannot be written stops the evening. Without a lock the evening ends here in any case, for that reason and not for the file."""
        self.taken = self.no_lock is None
        for path, text in list(self.unwritten.items()):
            self.put(path, text)

    def kept(self, path: Path, form: str) -> dict | None:
        """What such a file says; None when there is none, or when it is broken: then it is set aside, every status of this start says so, and nothing stops for it. Of who has refused and how often somebody was asked
        the worst is taken to be true, and written down in its place: every site has refused until 07:30, and every question of the evening has been asked. Neither keeps the closing capture back, which cannot be made up."""
        if path in self.unwritten:
            return json.loads(self.unwritten[path])
        if not path.is_file():
            return None
        try:
            said = read(path)
            FORMS[form](said)
            return said
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as why:
            words = f"{type(why).__name__}: {without_paths(str(why))[:200]}"
        try:
            self.aside(path)
        except OSError:
            try:
                path.unlink(missing_ok=True)
            except OSError as no:
                if self.taken:
                    raise
                self.passed_over(path, no)
        name, said = str(path.relative_to(self.args.work)), None
        then = {"running": ("，上次留下的进程不能再查", ", and whether a program of an earlier start still lives can no longer be looked up"), "refused": ("；到下一个 07:30 为止当作各个网站都拒绝了", "; until the next 07:30 every site counts as one that has refused"),
                "counts": ("；今晚的提问次数当作已经用完", "; tonight's questions all count as asked")}.get(form, ("", ""))
        self.notes.append(pair(f"记录文件 {name} 已损坏，移到了 aside{then[0]}（{words}）。", f"The file {name} of this command was broken and has been moved to aside{then[1]} ({words})."))
        if form == "refused":
            self.put(path, json.dumps(said := {EVERYBODY: self.no_more_before_the_morning("", "the file that names who has refused was broken")}, ensure_ascii=False, indent=1))
        elif form == "counts":
            self.put(path, json.dumps(said := {ALL_USED: 1}))
        return said

    # what it says of itself

    def say(self, state: str, step: str | dict | None = None, why: Sequence[dict] = (), next_try: pd.Timestamp | None = None, runs: tuple[str, str] = ("", "")) -> None:
        """``runs``: what stands behind the name of a step while its program is running."""
        self.step = pair(STEPS[step].zh, STEPS[step].en) if isinstance(step, str) else step
        practice = [pair(f"这是一次演练（这一天的第 {self.number} 次），不写入任何账本。", f"This is a rehearsal, number {self.number} of this day; nothing goes into the book.")] if self.args.rehearse else []
        self.said = {"day": str(self.day.date()), "state": state, "step": self.step and pair(self.step["zh"] + runs[0], self.step["en"] + runs[1]), "why": [*practice, *why, *self.notes, *self.always()], "next try": told(next_try) if next_try is not None else None,
                     "next list day": None if self.next_list_day is None else str(self.next_list_day.date()), "at": told(self.clock.now()), "data": str(self.data)}
        if self.before["day"] <= self.said["day"]:                            # of a past evening nothing is written over the status of a later one
            self.put(self.status_file, json.dumps(self.said, ensure_ascii=False, indent=1))

    def since_now(self, step: str) -> tuple[str, str]:
        """That a program begins now, and how long the step usually takes: the longest of the last evenings. What nobody has measured is said to be so."""
        at, most = f"{self.clock.now():%m-%d %H:%M}", int(STEPS[step].limit / MINUTE)
        if (takes := self.known(step)) is None:
            return f"（中国时间 {at} 开始；要多久还没有量过，最多 {most} 分钟）", f" (since {at[6:]} on {at[:5]}, China time; how long it takes was never measured, at most {most} minutes)"
        much = max(1, -(-takes // MINUTE))
        return f"（中国时间 {at} 开始，通常不超过 {much} 分钟）", f" (since {at[6:]} on {at[:5]}, China time; usually not more than {much} minute{'s' if much > 1 else ''})"

    def always(self) -> list[dict]:
        """What stands in every status of the evening."""
        if not len(self.sessions):
            return [*([self.no_model] if self.no_model else []), *self.whole_readings()]
        end = self.sessions[-1]
        calendar = pair(f"交易日历只到 {end.date()}，在那以前要接上新的一年：u0_pit_intervals.py calendar --allow-network。", f"The trading calendar ends on {end.date()} and has to be continued before: u0_pit_intervals.py calendar --allow-network.")
        return [*([self.no_model] if self.no_model else []), *self.whole_readings(), *([calendar] if end - self.day <= WARN_OF_THE_CALENDAR else [])]

    def whole_readings(self) -> list[dict]:
        """When the tables that are read whole once a month were last read so, and by when they have to be again. Somebody has to start those readings; this command does not."""
        try:
            good = [path for d, _, path, fine in self.folders() if fine and d <= self.day]
            more, last = read(good[-1] / "more.json") if good else {}, {}
            for name, when in (("shares", "fetched up to"), ("industry", "fetched up to"), ("margin", "checked whole")):
                if when in more.get(name, {}):
                    last[name] = china(more[name][when]).normalize()
            for path in (self.chain / "monthly").glob("[!.]*/manifest.json"):                  # one that the next folder of a day will take
                for name, one in read(path)["tables"].items():
                    if one["complete"] and china(one["retrieved_at"]) < self.day + pd.Timedelta(days=1):
                        last[name] = max(china(one["retrieved_at"]).normalize(), last.get(name, self.day - pd.Timedelta(days=9999)))
        except (Stop, OSError, ValueError, KeyError, TypeError, AttributeError):
            return [pair("读不出各表上次整张重读是哪天。", "It cannot be read when the tables were last read whole.")]
        said = []
        for name, day in last.items():
            if name not in rules.NAMED:
                continue                                                      # ``unknown_tables`` stops the evening for it
            (zh, en), ago, due, stop = rules.NAMED[name], (self.day - day).days, day + rules.WHOLE_MARK, day + rules.WHOLE_STOP
            left, rest = (due - self.day).days, (stop - self.day).days
            before_zh, before_en = (f"上次整张重读是 {day.date()}（{ago} 天前）", f"last read whole on {day.date()}, {days(ago)} ago") if ago >= 0 else (f"已在 {day.date()} 整张重读，在这一晚之后", f"read whole on {day.date()}, after this evening")
            how = (("，命令 u0_flow_tables.py margin", ", by u0_flow_tables.py margin") if name == "margin" else ("，命令 hybrid_later_tables.py monthly", ", by hybrid_later_tables.py monthly")) if left <= SAY_HOW else ("", "")
            if left >= 0:
                said.append(pair(f"{zh}{before_zh}，最迟 {due.date()} 再读（还有 {left} 天）{how[0]}。", f"The {en}: {before_en}; due again by {due.date()}, in {days(left)}{how[1]}."))
            elif rest >= 0:
                said.append(pair(f"{zh}{before_zh}，已过期 {-left} 天，名单会带标记；{stop.date()}（{rest} 天后）以后不再打分{how[0]}。",
                                 f"The {en}: {before_en}, {days(-left)} too long: a list carries a mark, and after {stop.date()}, in {days(rest)}, nothing is scored{how[1]}."))
            else:
                said.append(pair(f"{zh}{before_zh}，超过 {rules.WHOLE_STOP.days} 天，重读以前不打分{how[0]}。", f"The {en}: {before_en}, more than {rules.WHOLE_STOP.days}: nothing is scored until it is read again{how[1]}."))
        return said

    def unknown_tables(self) -> None:
        """Nothing goes on beside a table that the rules of an evening do not name."""
        for path in sorted((self.chain / "monthly").glob("[!.]*/manifest.json")):
            if strange := sorted(set(read(path)["tables"]) - set(rules.NAMED)):
                raise Stop(pair(f"monthly/{path.parent.name} 里有这个命令不认识的表：{'、'.join(strange)}。", f"monthly/{path.parent.name} holds tables that this command does not know: {', '.join(strange)}."))

    def still_there(self) -> None:
        """Says so once more, when the last time is a while ago."""
        if self.clock.now() - china(self.said["at"]) >= HEARTBEAT and self.before["day"] <= self.said["day"]:
            self.said["at"] = told(self.clock.now())
            self.put(self.status_file, json.dumps(self.said, ensure_ascii=False, indent=1))

    def check_end(self, goes_on: bool = False) -> None:
        """``goes_on``: this step may end after 09:15."""
        if self.asked_to_end:
            raise Stop(pair("有人停止了这个命令；再运行一次就从停下的地方接着做。", "Somebody has ended this command; run again, it goes on where it stopped."))
        if not goes_on and self.end is not None and self.clock.now() >= self.end:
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

    def run(self, step: str, program: str, *args: object, label: str | None = None, good: Sequence[int] = (0,), why: Sequence[dict] = (), count: str | None = None, answer: Path | None = None, goes_on: bool = False, watch: Callable[[list[str]], None] | None = None) -> int:
        """Starts one program, waits for its end and gives its exit code, which is one of ``good``; anything else stops the evening. ``count``: the name under which its runs are
        counted on the disk; ``answer``: where the program writes, in both languages, why it refused; ``goes_on``: it may end after 09:15; ``watch`` gets what it has printed
        so far, and ends it when it raises."""
        self.check_end(goes_on)
        what, log, script = STEPS[step], self.place / "logs" / f"{step}.log", PROGRAMS / "scripts" / program
        if not script.is_file():
            raise Stop(pair(f"程序 {program} 不在这个文件夹里。", f"The program {program} is not in this checkout."), step=step)
        if (free := min(map(free_disk, (self.data, self.book, self.place)))) < (least := FREE_FOR_THE_CAPTURE if step == "capture" else FREE_DISK):
            raise NoRoom(pair(f"磁盘只剩 {free / 1e9:.1f} GB，至少要有 {least / 1e9:.0f} GB 才能继续。", f"Only {free / 1e9:.1f} GB of the disk are free; at least {least / 1e9:.0f} GB are needed to go on."), step=step)
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.open("ab").close()
        except OSError as no:
            if self.taken:
                raise
            self.passed_over(log, no)
            log = Path(f"/proc/self/fd/{in_memory()}")          # its words are needed now, if only in memory
        if answer:
            args = (*args, "--say", answer)
        if count:
            self.count(count)
        self.say("collecting", step, why, runs=self.since_now(step))
        where, environment = told_where(program, self.data)
        began, since_then, argv = self.clock.now(), self.clock.steady(), [sys.executable, "-u", str(script), *map(str, (*args, *where))]      # unbuffered: the last line is the last thing it said
        record = next(x for n in range(1, 1000) if not (x := self.args.work / f"running/{step}_{n}.json").exists())
        try:
            put(record.with_suffix(".try"), "")                               # the keeper writes what stands in it; here only whether that can be done
            record.with_suffix(".try").unlink()
        except OSError as no:
            if self.taken:
                raise
            self.passed_over(record, no)
            record = None
        with log.open("ab") as out:
            out.write(f"== {told(began)}, China time: {' '.join(argv[2:])}  (data: {self.data})\n".encode())
            out.flush()
            since, code = out.tell(), None
            keeper = subprocess.Popen([sys.executable, "-I", "-S", "-c", KEEPER, "10" if what.long else "0", str(GRACE), str(self.lock), str(record or ""), self.to_be_written_down(program), *argv], stdin=subprocess.PIPE, stdout=out, stderr=out, pass_fds=(self.lock,),
                                      start_new_session=True, env=environment)
            try:
                while (code := keeper.poll()) is None:
                    self.check_end(goes_on)
                    if watch:
                        watch(printed(log, since))
                    if self.clock.steady() - since_then > what.limit.total_seconds():
                        minutes = int(what.limit / MINUTE)
                        raise TooLong(pair(f"这一步超过了 {minutes} 分钟，已经结束它。", f"This step took longer than {minutes} minutes and was ended."), step=step)
                    self.still_there()
                    time.sleep(self.clock.poll)
            finally:
                end_of(keeper)
                self.refused_by(step, lines := printed(log, since), code)
                self.lines_of_it = lines
                if record:
                    self.end_what_was_left(record)
        if code not in good:
            raise Failed(code, without_paths(lines[-1])[:300] if lines else "", step, of_a_program(read(answer)["against"]) if answer and answer.is_file() else ())
        if code != 5 and not (code == 4 and step in (*AFTER_THE_TABLES, "late")):              # refused ones are ended long before they are done
            self.took(step, self.clock.steady() - since_then)
        if label:
            self.put(self.place / "steps" / f"{label}.json", json.dumps({"step": step, "code": code, "began": told(began), "ended": told(self.clock.now())}))
        return code

    def to_be_written_down(self, program: str) -> str:
        """What the keeper writes down of a program that it starts; it puts in the number of the session and when its first process began."""
        return json.dumps({"session": "SESSION", "started": "STARTED", "boot": BOOT.read_text().strip(), "program": program, "folders": [str(PROGRAMS), str(self.data), str(self.args.work)]})

    def begin(self, what: Callable[[], int]) -> int:
        try:
            for path in sorted((self.args.work / "running").glob("*.json")):
                self.end_what_was_left(path)
        except Exception:
            if what == self.go:
                self.capture()                                                # nothing else goes on beside a stranger, but this cannot be made up
            elif what != self.after_the_end:
                what()
            raise
        return what()

    def without_a_calendar(self, why: Exception) -> int:
        """Nobody knows which day is a session, nor when the evening ends; but the prices of today can be taken today only, and on a weekday it may be one."""
        words = without_paths(f"{type(why).__name__}: {why}")[:300]
        said = why.said if isinstance(why, CalendarEnded) else pair(f"交易日历读不出来，不知道哪天开市；要重做：u0_pit_intervals.py calendar --allow-network。原话：{words}",
                    f"The trading calendar cannot be read, so nobody knows which day is a session; it has to be made again: u0_pit_intervals.py calendar --allow-network. In its words: {words}")
        now = self.clock.now()
        if now.normalize() == self.day and now >= self.day + BEGINS and self.day.weekday() < 5:
            self.notes.append(said)
            self.capture()
            self.notes.remove(said)
        raise Stop(said, *([self.no_lock] if self.no_lock else []))

    def end_what_was_left(self, path: Path) -> None:
        """Ends what a program has started and what still lives because its keeper was killed. Only what is really ours: in the session that was written down, its first process begun at that moment and no other one
        earlier, of this user, and with one of our folders in its command line. Anything else there is named, and left alone. The computer does not give a number again while anybody lives in the session that it stands for:
        when the process of that number began at another moment, the session is somebody else's and ours is gone."""
        if (one := self.kept(path, "running")) is None:
            return
        began = time.monotonic()
        while one["boot"] == BOOT.read_text().strip():
            alive = [x for pid in os.listdir("/proc") if pid.isdigit() and (x := process(int(pid))) is not None and x.session == one["session"]]
            if not alive or any(x.pid == one["session"] and x.started != one["started"] for x in alive):
                break
            waited = time.monotonic() - began
            if strange := [x for x in alive if not self.is_ours(x, one)] or (alive if waited > GRACE + 15 else []):
                zh, en = ("；".join(f"{x.pid}（{without_paths(x.words)[:200]}）" for x in strange), "; ".join(f"{x.pid} ({without_paths(x.words)[:200]})" for x in strange))
                raise Stop(pair(f"上次的 {one['program']} 留下的会话 {one['session']} 里还有进程，不能确定是这个命令起的，或者结束不了：{zh}。请先查看并结束它，再运行。",
                                f"In session {one['session']}, which an earlier {one['program']} has left, a process still lives that is not certainly of this command, or that cannot be ended: {en}. Look at it and end it, then run again."))
            for x in alive:
                if (now := process(x.pid)) is not None and now.started == x.started:          # still the same one, at the last moment before
                    try:
                        os.kill(x.pid, signal.SIGKILL if waited > GRACE else signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            time.sleep(0.05)
        path.unlink(missing_ok=True)

    @staticmethod
    def is_ours(x: Process, one: Mapping) -> bool:
        return x.started >= one["started"] and x.mine and any(folder in x.words for folder in one["folders"])

    def times(self) -> dict[str, dict[str, float]]:
        """For each step the longest time, in seconds, that it has taken on each evening."""
        return self.kept(self.args.work / "times.json", "times") or {}

    def took(self, step: str, seconds: float) -> None:
        times, day = self.times(), str(self.day.date())
        mine = times.setdefault(step, {})
        mine[day] = round(max(seconds, mine.get(day, 0)), 1)
        self.put(self.args.work / "times.json", json.dumps(times, indent=1))

    def known(self, step: str) -> pd.Timedelta | None:
        """The longest time that a step has taken on the last evenings that have one, or tonight; else what a trial has taken. None when nobody has measured it."""
        mine, today = self.times().get(step, {}), str(self.day.date())
        known = [mine[day] for day in sorted(day for day in mine if day < today)[-EVENINGS_MEASURED:]] + [mine[day] for day in mine if day == today]
        return pd.Timedelta(seconds=max(known)) if known else MEASURED[step] * MINUTE if step in MEASURED else None

    def need(self, *steps: str) -> pd.Timedelta:
        """How long these steps take; half the limit of one that nobody has measured."""
        out = 0 * MINUTE
        for step in steps:
            takes = STEPS[step].limit / 2 if (known := self.known(step)) is None else known
            out += max(takes, INPUTS_TAKE) if step == "inputs" else takes
        return out

    def runs(self) -> dict[str, int]:
        """What is counted on one evening over all starts of this command, its rehearsals included."""
        return self.kept(self.args.work / "counts" / f"{self.day.date()}.json", "counts") or {}

    def asked(self, what: str) -> int:
        """How often that was done on this evening; when nobody knows, as often as it may be."""
        runs = self.runs()
        return runs.get(what, 0) + (1000 if ALL_USED in runs and what != CAPTURE_TRIED else 0)

    def count(self, what: str, much: int = 1) -> None:
        self.put(self.args.work / "counts" / f"{self.day.date()}.json", json.dumps({**self.runs(), what: self.runs().get(what, 0) + much}))

    # who has refused

    def refused_by(self, step: str, lines: Sequence[str], code: int | None) -> None:
        """Writes down, for every later step and start, which site has refused a question of this step."""
        for line in lines:
            if named := REFUSED_BY.search(line):
                self.leave_alone(named[1].lower(), step, line)
            elif step == "capture":
                continue
            elif step != "day" and step in HOSTS and REFUSAL.search(line):
                self.leave_alone(self.who(step, line), step, line)
        if step == "capture" and code != 0 and (plain := [x for x in lines if PLAIN.search(x)]):           # of one that has published, what failed first was answered afterwards
            self.leave_alone(TENCENT, step, plain[-1])

    def who(self, step: str, line: str) -> str:
        who = WHO.search(line)
        return HOSTS[step][0] if who is None else SSE if who[1] else SZSE

    def leave_alone(self, host: str, step: str, line: str, much: pd.Timedelta | None = None, why: Sequence[dict] = ()) -> None:
        """After a refusal until 07:30 of the next morning; with ``much`` it was none, and the site is asked again after that time. ``why``: what a later start can say of it in both languages."""
        now = self.clock.now()
        entry = {**self.no_more_before_the_morning(step, line), **({"not before": told(now + much), "refused": False} if much else {}), **({"why": list(why)} if why else {})}
        self.put(self.args.work / "refused.json", json.dumps({**self.refusals(), host: entry}, ensure_ascii=False, indent=1))

    def no_more_before_the_morning(self, step: str, line: str) -> dict:
        now = self.clock.now()
        return {"step": step, "at": told(now), "not before": told(now.normalize() + MORNING + pd.Timedelta(days=int(now >= now.normalize() + MORNING))), "refused": True, "words": without_paths(line)[:300]}

    def refusals(self) -> dict[str, dict]:
        return self.kept(self.args.work / "refused.json", "refused") or {}

    def resting(self, step: str) -> tuple[pd.Timestamp, str, bool, str] | None:
        """Of the sites that this step asks the one that is to be left alone longest: until when, its name, whether it has refused, and the words."""
        found = [(china(one["not before"]), host, one["refused"], one["words"]) for host, one in self.refusals().items() if host in HOSTS.get(step, ()) or one["step"] == step or (host == EVERYBODY and step in HOSTS and step != "capture")]
        return max((one for one in found if one[0] > self.clock.now()), default=None)

    def rests(self, step: str) -> tuple[pd.Timestamp | None, dict | None]:
        """Until when nobody whom this step asks may be asked, and why."""
        if (found := self.resting(step)) is None:
            return None, None
        until, host, refused, words = found
        if host == EVERYBODY:
            return until, pair(f"不知道哪些网站拒绝过这台计算机，{until:%m-%d %H:%M} 以前谁也不问。", f"Nobody knows which sites have refused this computer, so none is asked before {until:%H:%M} on {until:%m-%d}.")
        return until, (pair(f"{host} 拒绝了这台计算机，{until:%m-%d %H:%M} 以前不再问它。", f"{host} has refused this computer and is not asked again before {until:%H:%M} on {until:%m-%d}.") if refused else
                       pair(f"收盘快照还没有取成，{until:%m-%d %H:%M} 再取。", f"The closing prices have not been taken yet; next try at {until:%H:%M} on {until:%m-%d}.") if step == "capture" and not NOT_NOW.search(words) else
                       pair(f"{host} 没有正常回答，{until:%m-%d %H:%M} 再问。", f"{host} did not answer as it should; it is asked again at {until:%H:%M} on {until:%m-%d}."))

    def let_rest(self, step: str) -> None:
        """Waits as long as somebody whom the step asks is to be left alone."""
        if (found := self.resting(step)) is None:
            return
        when, why = self.rests(step)
        if self.args.rehearse and found[2]:
            raise Stop(why, step=step)
        if self.end is not None and when >= self.end:
            self.notes.append(why)
            raise Over
        self.wait(when, step=step, why=[why])

    def time_for(self, *steps: str) -> bool:
        """Would these steps still end by 09:15, begun again after ten minutes? A rehearsal of an evening that is over has nobody to wait for."""
        return self.end is not None and self.clock.now() + CARD_SHUT + self.need(*steps) < self.end

    def in_ten_minutes(self, step: str, why: Sequence[dict], *needs: str) -> None:
        """Fourth supplement, point (10): what was ended by the machine before there is a score, by the card, a signal or a limit, is begun again with the same inputs, as long as ``needs`` can still end by 09:15."""
        if not self.time_for(*needs):
            self.notes += [one for one in why if one not in self.notes]
            raise Over
        self.wait(self.clock.now() + CARD_SHUT, "refused for now", step, [pair("10 分钟后用同样的输入再试。", "The same inputs are tried again in 10 minutes."), *why])

    def insist(self, step: str, program: str, *args: object, again: Mapping[int, tuple[pd.Timedelta, int]], most: int | None = None, clean: Callable[[], None] = lambda: None, done: Callable[[], bool] = lambda: False, **how) -> int:
        """``run``, and once more after a while for the ends that ``again`` names with the pause and how often, and after an end that the machine has made; no more than ``most`` runs in all starts of an evening.
        ``clean``: before each run; ``done``: whether it was ended only after it had written what it should."""
        tried: dict[int | None, int] = {}
        while True:
            self.let_rest(step)
            clean()
            if most is not None and self.asked(how["count"]) >= most:
                raise Spent(pair(f"今晚已经做了 {most} 次，不再重试。", f"This has been done {most} times tonight and is not tried again."), step=step)
            try:
                return self.run(step, program, *args, **how)
            except (Failed, TooLong) as no:
                # the folder of the day calls the flow tables itself, and ends with 2 and these words when somebody else is asking that vendor
                code = 73 if no.code == 2 and no.words.endswith("ended with 73") else None if no.of_the_machine else no.code
                if self.rests(step)[0] is not None:                           # whatever its end: somebody has refused, and is asked again when that time is over
                    continue
                tried[code] = tried.get(code, 0) + 1
                if code is None and done():
                    return 0
                if code is None and tried[code] <= VENDORS_AGAIN and self.end is not None:
                    self.in_ten_minutes(step, no.why, step)
                    continue
                pause, times = again.get(code, (0 * MINUTE, 0))
                if tried[code] > times:
                    raise
                self.wait(self.clock.now() + pause, step=step, why=[pair(f"还没有成功，{int(pause / MINUTE)} 分钟后再试。", f"Not done yet; next try in {int(pause / MINUTE)} minutes."), *no.said])

    def record(self, label: str) -> dict | None:
        return self.kept(self.place / "steps" / f"{label}.json", "steps")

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
        midnight, last = self.day + pd.Timedelta(days=1), self.day + CAPTURE_AGAIN_UNTIL
        lost = [pair("当天的收盘快照没有取到，过了午夜不能再补。", "The closing prices of the day were not taken, and after midnight they cannot be made up."), new_chain(self.day)]
        self.wait(self.day + CAPTURE_FROM, step="capture", why=[pair("收盘快照从 16:20 起取。", "The closing prices are taken from 16:20 on.")])
        while not self.captured(self.day):
            if self.clock.now() >= midnight:
                raise Stop(*lost, step="capture")
            when, why = self.rests("capture")
            if when is not None and self.resting("capture")[2]:
                raise Stop(why, *lost, step="capture")
            if again := self.runs().get(CAPTURE_TRIED, 0):
                if (when or self.clock.now()) > last:
                    one = self.refusals().get(TENCENT, {"words": "", "why": []})
                    raise Stop(pair(f"{TENCENT} 已经问了 {again} 次，都没有正常回答；23:30 以后不再试。", f"{TENCENT} was asked {again} times and never answered as it should; after 23:30 it is not tried again.") if NOT_NOW.search(one["words"]) else
                               pair(f"收盘快照试了 {again} 次都没有取成；23:30 以后不再试。", f"Taking the closing prices was tried {again} times without success; after 23:30 it is not tried again."), *one.get("why", []), *lost, step="capture")
                self.let_rest("capture")
            try:
                self.run("capture", "u0_eod_snapshot.py", "capture", "--allow-network")
            except (Failed, TooLong, NoRoom) as no:
                if self.rests("capture")[0] is not None:                      # a plain refusal
                    continue
                if isinstance(no, Failed) and no.code == 73:                  # another one is running
                    if self.clock.now() + 10 * MINUTE >= midnight:
                        raise Stop(*no.why, *lost, step="capture") from None
                    self.wait(self.clock.now() + 10 * MINUTE, step="capture", why=[pair("还没有成功，10 分钟后再试。", "Not done yet; next try in 10 minutes."), *no.said])
                    continue
                self.count(CAPTURE_TRIED)
                words = without_paths(next((x for x in reversed(self.lines_of_it) if NOT_NOW.search(x)), ""))[:300]
                why = [pair(f"程序的原话：{words}", f"In the program's words: {words}")] if words else no.why
                self.leave_alone(TENCENT, "capture", words, 30 * MINUTE if self.runs()[CAPTURE_TRIED] <= CAPTURE_AGAIN else HOUR, why)
                if (rests := self.rests("capture"))[0] <= last:
                    self.wait(rests[0], step="capture", why=[rests[1], *why])
                continue
            if not self.captured(self.day):
                raise Stop(pair("程序说收盘快照已经取好，但没有当天的文件夹。", "The program says that it has taken the closing prices, but there is no folder of the day."), step="capture")

    def minute_shares(self, day: pd.Timestamp) -> dict[str, float]:
        """Of the stocks that traded on a session, on each exchange, the share of which a finished capture holds the whole session: the same volume as at the close, and an answer that was given after 15:35."""
        bars, name = self.data / f"u0/eod_snapshots/published/{day.date()}/daily_bars.parquet", str(day.date())
        if not bars.is_file():
            return {}
        traded, held = pd.read_parquet(bars, columns=["symbol", "volume"]), set()
        traded = traded.loc[traded["volume"].gt(0) & traded["symbol"].str.fullmatch(r"(?:60|68)\d{4}\.SH|(?:00|30)\d{4}\.SZ"), "symbol"].tolist()
        for path in (self.data / "u0/minute_1m/live").glob("*/checks.json"):
            if name in (said := read(path))["covered"]:
                other = {symbol for symbol, when, _ in said["others"] if when == name}
                held |= {x for x in traded if x not in held and x not in other and (at := answered(path.parent / x[-2:] / f"{x[:6]}.json.gz")) is not None and at >= day + MINUTES_FINAL}
        return {place: sum(x in held for x in some) / len(some) for place in ("SH", "SZ") if (some := [x for x in traded if x.endswith(place)])}

    def has_minutes(self, day: pd.Timestamp) -> bool:
        return len(shares := self.minute_shares(day)) == 2 and min(shares.values()) >= rules.MINUTES_OF

    def minutes(self) -> None:
        """What is missing afterwards is for rule 3 to judge; here it is only said."""
        oldest = self.sessions[self.sessions <= self.day][-VENDOR_KEEPS]
        if self.end is None or self.has_minutes(self.day) or not (self.is_list_day or self.args.rehearse or (self.captured(oldest) and not self.has_minutes(oldest))):
            return
        behind = ("day", "inputs", "ask", "list") if self.is_list_day else ("day", "inputs", "ask") if self.args.rehearse else ("day",)
        left = {1: 3, None: VENDORS_AGAIN}                          # some stocks without an answer, and an end that the machine has made
        while min(left.values()) >= 0:
            if self.asked("minutes finished"):                 # once finished it is not done again tonight: the same answers would come
                break
            latest = self.end - STEPS["minutes"].limit - self.need(*behind)
            when, why = self.rests("minutes")
            if max(self.clock.now(), when or self.day) > latest:
                self.notes.append(why or pair("分钟线没有取：取完它再做其余各步，到 09:15 已经来不及。", "The minute bars were not fetched: with the steps that follow they would not be ready by 09:15."))
                return
            self.let_rest("minutes")
            self.set_aside_early_answers()
            try:
                self.run("minutes", "u0_minute_bars.py", "capture", "--allow-network", good=(0, 4))
                self.count("minutes finished")
            except (Failed, TooLong) as no:
                kind = None if no.of_the_machine else no.code
                if kind not in left:
                    raise
                left[kind] -= 1
                if left[kind] >= 0 and self.rests("minutes")[0] is None:
                    self.wait(self.clock.now() + (30 * MINUTE if kind else CARD_SHUT), step="minutes", why=[pair("有些股票还没有取到，30 分钟后接着取。", "Some stocks are still missing; it goes on in 30 minutes.") if kind else
                                                                                                          pair("取到的都留着，10 分钟后接着取。", "What was fetched is kept; it goes on in 10 minutes."), *(no.said if kind else no.why)])
        if not self.has_minutes(self.day):
            share = self.minute_shares(self.day)
            sh, sz = (f"{100 * share.get(x, 0):.1f}%" for x in ("SH", "SZ"))
            self.notes.append(pair(f"当天的分钟线没有取全：沪 {sh}、深 {sz}，各要 98%。", f"The minute bars of the day were not fetched completely: {sh} of the stocks in Shanghai and {sz} in Shenzhen, and each has to be 98%."))

    def set_aside_early_answers(self) -> None:
        """The capture never asks twice for a stock whose answer lies in its folder. One that holds an answer given before the session was final gets another name; what it holds of earlier sessions is still read there."""
        for folder in sorted((self.data / "u0/minute_1m/live").glob("????-??-??")):
            if folder.name >= str(self.day.date()) and any(at < self.day + MINUTES_FINAL for path in folder.glob("S?/*.json.gz") if (at := answered(path)) is not None):
                folder.rename(next(x for n in range(1, 1000) if not (x := folder.with_name(f"{folder.name}_before{n}")).exists()))

    def registered(self) -> bool:
        path = self.data / "u0/pit/delisting_fresh/delisting_manifest.json"
        return path.is_file() and china(read(path)["accepted_at"]) >= self.day

    def register(self) -> None:
        """www.szse.cn shuts out a computer that asks too often: every question is counted when the log shows it, over all starts, and the last ones are kept for the morning."""
        said: Sequence[dict] = ()
        morning = self.day + pd.Timedelta(days=1) + MORNING
        while not self.registered():
            self.let_rest("register")
            much = SZSE_QUESTIONS if self.clock.now() >= morning else SZSE_QUESTIONS - SZSE_KEPT
            if self.asked(SZSE) >= much:
                if ALL_USED in self.runs():
                    raise Stop(pair(f"不知道今晚已经问了 {SZSE} 几次，所以不再问。", f"Nobody knows how often {SZSE} was asked tonight, so it is not asked again."), *said, step="register")
                if self.clock.now() < morning and self.end is not None:
                    self.before_the_morning()
                    self.wait(morning, step="register", why=[pair(f"今晚已经问了 {SZSE} {self.asked(SZSE)} 次，余下的 {SZSE_KEPT} 次留到 07:30。", f"{SZSE} was asked {self.asked(SZSE)} times tonight; the last {SZSE_KEPT} questions are kept for 07:30."), *said])
                    continue
                raise Stop(pair(f"今晚已经问了 {SZSE} {self.asked(SZSE)} 次，每晚最多 {SZSE_QUESTIONS} 次，不再问。", f"{SZSE} was asked {self.asked(SZSE)} times tonight; {SZSE_QUESTIONS} times is the most on one evening, so it is not asked again."), *said, step="register")
            before, log = self.asked(SZSE), self.place / "logs/register.log"
            since = log.stat().st_size if log.is_file() else 0

            def count(lines: Sequence[str], ended: bool = False) -> None:
                """One question, and one more for each line that says that it is put again; those before the line that the other exchange, which is asked first, gave nothing were about that one."""
                first = max((n + 1 for n, line in enumerate(lines) if "stock_info_sh_delist failed" in line), default=0)
                seen = before + 1 + sum(CUT in line for line in lines[first:])
                if over := seen > much and not ended:
                    seen -= 1                                                 # it says so before it asks, and waits a few seconds in between
                if seen != self.asked(SZSE):
                    self.count(SZSE, seen - self.asked(SZSE))
                if over:
                    raise Enough(pair(f"程序正要第 {seen + 1} 次问 {SZSE}，已经结束它。", f"The program was about to ask {SZSE} a question more than the {seen} that it may be asked now, and was ended."), step="register")

            count([])                                                         # before it begins, so that a power cut does not lose it
            try:
                code = self.run("register", "u0_pit_intervals.py", "delistings", "--allow-network", good=(0, 3, 75), watch=count)      # 3, 75: an exchange gave nothing
            except (Failed, TooLong, Enough) as no:
                if isinstance(no, Enough):
                    said = no.why
                    continue
                count(self.lines_of_it, ended=True)
                if not no.of_the_machine or self.end is None:
                    raise
                said = no.why
                self.in_ten_minutes("register", no.why, "register")
                continue
            count(self.lines_of_it, ended=True)
            if code == 0 and not self.registered():
                raise Stop(pair("退市名单没有更新到当天。", "The register of delisted stocks was not brought up to the day."), step="register")
            if code:
                line = next((x for x in reversed(self.lines_of_it) if " failed: " in x), "")
                said = [pair(f"程序的原话：{without_paths(line)[:300]}", f"In the program's words: {without_paths(line)[:300]}")] if line else []
                if self.rests("register")[0] is None:                         # an answer that is no list, such as a page of words, is a refusal too
                    self.leave_alone(self.who("register", line), "register", line, 30 * MINUTE if NOT_NOW.search(line) or re.search(r"\b5\d\d Server Error", line) else None)
                if self.rests("register")[0] >= min(morning, self.day + FLOWS_FROM) and self.end is not None:
                    self.before_the_morning()

    def before_the_morning(self) -> None:
        """While the exchange is left alone until 07:30, what does not need its register: the first reading of the flow tables. In the morning half an hour is dear."""
        if self.rests("flows")[0] is None and self.clock.now() < self.day + pd.Timedelta(days=1) + MORNING - HOUR:
            self.first_reading()

    # the chain of day folders

    def folders(self) -> list[tuple[pd.Timestamp, pd.Timestamp, Path, bool]]:
        """Every finished folder of the chain: its session, when it was made, where it is, and whether the next one can stand on it; in this order. That is another question than whether its own evening may be scored: one
        that was stopped only because rows are gone, and one that was made up later, end with 4 and carry the evenings after them. A folder that says nothing of it, no program takes."""
        found = []
        for path in self.chain.glob("[!.]*/manifest.json"):
            said = read(path)
            if said.get("kind") not in ("base", "day") or said.get("the next evening can stand on it") not in (True, False, None):
                raise Stop(pair(f"数据文件夹 {path.parent.name} 的 manifest.json 写着这个命令不认识的内容。", f"The manifest.json of the folder {path.parent.name} says what this command does not know."), step="day")
            if (path.parent / "more.json").is_file():
                found.append((pd.Timestamp(said["day"]), china(said["made at"]), path.parent, said.get("the next evening can stand on it") is True))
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
            self.make_folder(day, why=[pair(f"现在补做 {day.date()} 的。", f"Now that of {day.date()} is made up.")])
            if self.newest(day) is None:
                raise Stop(pair(f"{day.date()} 的数据补做了，但仍不完整，后面的日子接不上。", f"The tables of {day.date()} were made up but are still not complete, so the next day cannot stand on them."), step="day")

    def make_folder(self, day: pd.Timestamp, why: Sequence[dict] = ()) -> Path:
        on = self.newest(self.sessions[self.sessions < day][-1])              # make_up has seen to it
        def clean() -> None:
            self.aside(*self.chain.glob(f".{day.date()}*"), *(p for p in self.chain.glob(f"{day.date()}*") if not (p / "manifest.json").is_file()))

        clean()
        out = next(x for n in range(1, 1000) if not (x := self.chain / (f"{day.date()}_{n}" if n > 1 else f"{day.date()}")).exists())
        self.insist("day", "hybrid_later_tables.py", "day", "--day", day.date(), "--on", on, "--out", out, "--present", PROGRAMS, "--allow-network",
                    label=f"day_{out.name}", good=(0, 4), again={73: (10 * MINUTE, 6)}, why=why, count=f"day {day.date()}", most=self.most_runs() if day == self.day else DAY_RUNS, clean=clean,
                    done=lambda: (out / "manifest.json").is_file())
        if not (out / "manifest.json").is_file() or not (out / "more.json").is_file():
            raise Stop(pair("程序结束了，但当天的数据文件夹不在。", "The program has ended, but the folder of the day is not there."), step="day")
        return out

    def most_runs(self) -> int:
        return DAY_RUNS_WHEN_LONG if self.long else DAY_RUNS

    def another(self, since: pd.Timestamp, latest: pd.Timestamp, named: Sequence[pd.Timestamp] = (), silent: bool = False) -> pd.Timestamp | None:
        """When the folder of the day is made once more, after what came to nothing at ``since``: not after ``latest``, as often as it may be, and after a whole night without success only every six hours.
        ``named``: the hours that the flow tables have named; an earlier try would be in vain. ``silent``: because their source gave no answer, and nobody knows when it will: the last
        two tries are kept for the morning, as a table that was never read needs two readings."""
        now, runs, first_morning = self.clock.now(), self.asked(f"day {self.day.date()}"), self.day + pd.Timedelta(days=1) + ENDS
        when, free = (min(named), silent) if named else (since + ANOTHER_TRY, True)
        if now >= first_morning:                                              # days without a session: what was not there on the first morning is not asked for every hour
            when, free = max(when, since + LONG_EVENING), True
        elif self.long and runs >= DAY_RUNS:
            when, free = first_morning, True
        if silent and runs == self.most_runs() - 2:
            when = max(when, self.first_kept(latest))
        if free:                                                              # nobody has named an hour: the last one comes as late as it can
            when = latest - (RESERVE if silent else 0 * MINUTE) if runs == self.most_runs() - 1 else min(when, latest)
        when = max(now, when, self.rests("day")[0] or now)
        return when if when <= latest and runs < self.most_runs() else None

    def first_kept(self, latest: pd.Timestamp) -> pd.Timestamp:
        """When the first of the two tries begins that are kept for a source without an answer, so that the last one still ends by 09:15 when this one reads everything and is refused for want of a second reading. What
        tonight's folders have taken says little, as their readings broke off: both are reckoned with a whole one, which takes no less than in the trial. The last one begins when this one has been refused, and
        half an hour after it has read the tables."""
        reading = max(self.need("flows"), MEASURED.get("flows", 0) * MINUTE)
        whole = max(self.need("day"), reading + BESIDE_A_READING)
        return latest + self.need("day") - 2 * whole - max(APART, self.need("inputs", "ask")) - SPARE

    # the money-flow tables

    def readings(self) -> list[dict]:
        """What the flow tables said of this evening from 22:00 on, oldest first."""
        found = [read(path) for path in (self.data / "u0/flows/evenings").glob(f"*/{self.day.date()}_status_*.json")]
        for name, one in (x for said in found for x in said["tables"].items()):
            if name not in rules.NAMED or not isinstance(one.get("settled"), bool):
                raise Stop(pair(f"资金流的状态里有这个命令不认识的表或写法：{name}。", f"The status of the money-flow tables holds a table, or says something of it, that this command does not know: {name}."), step="flows")
        return sorted((one for one in found if china(one["retrieved_at"]) >= self.day + FLOWS_FROM), key=lambda one: china(one["retrieved_at"]))

    def first_reading(self) -> None:
        if not self.readings():
            self.wait(self.day + FLOWS_FROM, step="flows", why=[pair("当晚的各表从 22:00 起读。", "The tables of the evening are read from 22:00 on.")])
            decision = read(PROGRAMS / "configs/hybrid_evening.json")
            reason = [] if self.day <= tables.END else ["--allow-quarantined", f"the owner's decision of {decision.get('decided_on')} that the hybrid may be given days up to {decision.get('up_to')}"]
            self.insist("flows", "u0_flow_tables.py", "evening", "--allow-network", "--day", self.day.date(), *reason, good=(0, 4), again={73: (10 * MINUTE, 12)})
            if not self.readings():
                raise Stop(pair("程序结束了，但没有说资金流各表读到了什么。", "The program has ended, but did not say what it read of the money-flow tables."), step="flows")
        if not any(d == self.day for d, *_ in self.folders()):
            again = china(self.readings()[0]["retrieved_at"]) + APART
            self.wait(again, step="day", why=[*self.unanswered(again), pair("资金流各表要隔半小时再读一次。", "The money-flow tables are read a second time half an hour later.")])

    def not_answered(self) -> list[dict]:
        """The names of the flow tables for which the source gave no answer, or broke off, in the newest reading."""
        found = self.readings()
        return [rules.NAMED[name] for name, one in found[-1]["tables"].items() if not one["settled"] and one.get("failed")] if found else []

    def unanswered(self, when: pd.Timestamp) -> list[dict]:
        """That the source of the flow tables gave no answer, or broke off, in the newest reading, for which tables, and when it is asked again. It is another thing than a table that is not published yet: one that
        was not asked at all still needs two readings, half an hour apart."""
        if self.rests("flows")[0] is not None:                                # it has refused, which is said elsewhere
            return []
        names = self.not_answered()
        return [pair(f"资金流各表的来源 {EASTMONEY} 没有答完，还没有读到：{'、'.join(zh for zh, _ in names)}；{when:%m-%d %H:%M} 再问。",
                     f"{EASTMONEY}, the source of the money-flow tables, did not answer to the end; not read yet: {', '.join(en for _, en in names)}. It is asked again at {when:%H:%M} on {when:%m-%d}.")] if names else []

    def named_hours(self) -> list[pd.Timestamp]:
        """From when on the flow tables that are not settled want another reading."""
        return [china(one["ask again from"]) for one in self.readings()[-1]["tables"].values() if not one.get("settled") and one.get("ask again from")]

    # the tries of a list day

    def latest(self) -> pd.Timestamp:
        """When a try has to begin at the latest."""
        return self.over - self.need("day", *AFTER_THE_TABLES)

    def refusal(self, n: int) -> dict | None:
        """How the try ``n`` was refused, if it was."""
        return next((one for label in (f"ask_{n}", f"inputs_{n}") if (one := self.record(label)) and one["code"] in (3, 4)), None)

    def why_not(self, n: int) -> list[dict]:
        """Why the try ``n`` was refused, in the words of the program that did."""
        for label in (f"ask_{n}", f"inputs_{n}"):
            if found := sorted((self.place / "answers").glob(f"{label}_*.json")):
                return of_a_program(read(found[-1])["against"])
        return []

    def next_try(self, since: pd.Timestamp) -> tuple[pd.Timestamp | None, list[dict]]:
        """When, after a refusal at ``since``, and what has to be said of it. None when no other try can end by 09:15."""
        named = self.named_hours()
        if (when := self.another(since, self.latest(), named, bool(self.not_answered()))) is None:
            return None, []
        if silent := self.unanswered(when):
            return when, silent
        zh, en = ("资金流各表还没有公布齐", "The money-flow tables are not all published yet") if named else ("今晚的数据还不够打分", "Tonight's tables do not allow a score yet")
        return when, [*([self.rests("day")[1]] if self.rests("day")[0] else []), pair(f"{zh}，{when:%m-%d %H:%M} 再试。", f"{en}; next try at {when:%H:%M} on {when:%m-%d}.")]

    def enough_memory(self, *needs: str) -> None:
        """Waits until the inputs have room, as long as ``needs`` can still end by 09:15; shortly before that moment less is enough. When the evening ends over it, that is what the status says."""
        began, last, short = f"{self.clock.now():%m-%d %H:%M}", None if self.end is None else self.end - self.need(*needs), []
        try:
            while True:
                if last is not None and (now := self.clock.now()) > last:
                    raise Over
                if (free := available_memory()) >= (FREE_AT_THE_LAST if last is not None and last - now <= LAST_START else FREE_MEMORY):
                    return
                much, little, there = (f"{x / 1e9:.0f}" for x in (FREE_MEMORY, FREE_AT_THE_LAST, free))
                then = ("", "") if last is None else (f"，{last - LAST_START:%m-%d %H:%M} 起 {little} GB 就够", f", and {little} GB are enough from {last - LAST_START:%H:%M} on {last - LAST_START:%m-%d} on")
                short = [pair(f"计算指标的程序 hybrid_evening.py 在等内存：要有 {much} GB 可用{then[0]}；从 {began} 等起，现在只有 {there} GB。",
                              f"hybrid_evening.py, which computes what the model is given, waits for memory: it needs {much} GB available{then[1]}; it has waited since {began[6:]} on {began[:5]}, and now there are only {there} GB.")]
                over = pair(f"{IN_VAIN[0]}，从 {began} 等起：要有 {much} GB 可用（最后时刻 {little} GB），最后只有 {there} GB，到 09:15 已经来不及算完。",
                            f"{IN_VAIN[1]}, since {began[6:]} on {began[:5]}: it needs {much} GB available, {little} GB at the last moment, and in the end there were only {there} GB; what follows no longer fits in before 09:15.")
                self.wait(last if last is not None and now < last < now + 5 * MINUTE else self.clock.now() + 5 * MINUTE, step="inputs", why=short)
        except Over:
            if short:
                self.notes.append(over)
            raise

    def answer_file(self, label: str) -> Path:
        """A new file for the answer: the program refuses one that is there."""
        folder = self.place / "answers"
        folder.mkdir(parents=True, exist_ok=True)
        return next(path for n in range(1, 1000) if not (path := folder / f"{label}_{n:03d}.json").exists())

    def one_try(self, n: int, folder: Path) -> int:
        """The inputs and the question: 0 when the evening may be scored, otherwise the code of the refusal. In a rehearsal, and on a session without a list, nothing of it goes into the book and nothing is scored."""
        practice = self.args.rehearse or not self.is_list_day
        needs = AFTER_THE_TABLES[:2] if practice else AFTER_THE_TABLES
        out, about = self.place / f"inputs_{n}", self.place / f"inputs_{n}/manifest.json"
        if not about.is_file():
            code = self.in_spite_of_the_machine(needs, "inputs", "hybrid_evening.py", "inputs", "--day", self.day.date(), "--model", self.model, "--out", out, "--more", folder / "more.json",
                                                *([] if practice else ["--book", self.book]), answers=f"inputs_{n}", before=partial(self.enough_memory, *needs), label=f"inputs_{n}", good=(0, 4, 5))
            if code:
                return code
        if not (one := self.record(f"ask_{n}")):
            return self.in_spite_of_the_machine(needs[1:], "ask", "hybrid_evening.py", "ask", "--inputs", out, *(["--rehearse"] if practice else ["--book", self.book]), answers=f"ask_{n}",
                                                label=f"ask_{n}", good=(0, 3, 4, 5))
        return one["code"]

    def folder_since(self, n: int) -> Path | None:
        """Today's newest folder, if it was made after the try ``n`` was refused; the first try takes any."""
        after = china(self.refusal(n)["ended"]) if n else self.day
        return next((path for d, made, path, _ in reversed(self.folders()) if d == self.day and made >= after), None)

    def list_day(self) -> int:
        if self.void() or self.line():
            return self.ended()
        self.model, self.no_model = named_model(self.args.model, self.data)   # somebody may have named it meanwhile
        if self.model is None:
            self.usable_folder()
            return self.ended()
        self.say_what_was_dropped()
        n = 1
        while True:
            if (one := self.record(f"ask_{n}")) and one["code"] == 0:
                return self.make_list(n)
            if before := self.refusal(n):
                n += 1
                if not self.refusal(n) and not self.record(f"ask_{n}") and self.folder_since(n - 1) is None:
                    when, why = self.next_try(china(before["ended"]))
                    if when is None:
                        return self.ended()
                    self.wait(when, "refused for now", why=[*why, *self.why_not(n - 1)])
                continue
            folder = self.folder_since(n - 1)
            if folder is None:
                if self.clock.now() > self.latest():
                    raise Over
                folder = self.make_folder(self.day)
            if self.one_try(n, folder) == 5:
                raise Over

    # the list, as the ledger has it

    def lines(self, family: str) -> list[dict]:
        return self.lines_of(self.day, family)

    def lines_of(self, day: pd.Timestamp, family: str) -> list[dict]:
        found = [one for one in TrialLedger(self.book / lists.LEDGER).read(family) if one["window"]["signal"] == str(day.date())]
        if strange := sorted({str(one["verdict"]) for one in found} - VERDICTS[family]):
            raise Stop(pair(f"账本里 {day.date()} 有这个命令不认识的结论：{'、'.join(strange)}。", f"The book says of {day.date()} what this command does not know: {', '.join(strange)}."))
        return found

    def line(self) -> dict | None:
        """That there is a list of this day, or that none was within the limits."""
        return next((one for one in self.lines(lists.FAMILY) if one["verdict"] in (lists.MADE, lists.KEPT)), None)

    def void(self) -> list[dict]:
        """Why this evening is void; nothing takes that back, and nothing is computed a third time."""
        return [one["metrics"]["why"] for family in (lists.FAMILY, lists.TRIES) for one in self.lines(family) if one["verdict"] == lists.VOID][:1]

    def computed_twice(self) -> bool:
        return any(one["verdict"] == lists.SAME for one in self.lines(lists.TRIES))

    def inputs_of(self, day: pd.Timestamp | str, line: Mapping | None) -> Path | None:
        """The folder of the inputs that a list was made from, by their sha256."""
        place = self.args.work / str(pd.Timestamp(day).date())
        return None if line is None else next((path.parent for path in sorted(place.glob("inputs_*/manifest.json")) if line["metrics"]["inputs"] in read(path)["files"].values()), None)

    def in_spite_of_the_machine(self, needs: Sequence[str], step: str, *args: object, answers: str | None, done: Callable[[], bool] = lambda: False, before: Callable[[], None] = lambda: None, **how) -> int:
        """``run`` for what asks nobody and can be begun again with the same inputs. ``needs``: what has to end by 09:15 when it is. ``answers``: the name of the files for what it says. ``done``: whether it was ended
        only after it had written what it should. ``before``: what every try waits for, also one after another program has taken its memory."""
        while True:
            before()
            try:
                return self.run(step, *args, answer=self.answer_file(answers) if answers else None, **how)
            except (Failed, TooLong) as no:
                if not no.of_the_machine or self.end is None:
                    raise
                if done():
                    return 0
                self.in_ten_minutes(step, no.why, *needs)

    def until_the_card_opens(self, step: str, *args: object, needs: Sequence[str] = (), **how) -> int:
        """The same for what computes on the card, which ends with 4 and has written nothing when the card cannot be opened or is full."""
        while (code := self.in_spite_of_the_machine(needs, step, "hybrid_evening.py", *args, answers=None if step == "late" else step, **how)) == 4:          # `late` has no --say
            written = sorted((self.place / "answers").glob(f"{step}_*.json")) if step != "late" else []
            self.in_ten_minutes(step, of_a_program(read(written[-1])["against"]) if written else [pair(f"程序的原话：{words}", f"In the program's words: {words}") for words in [without_paths((self.lines_of_it or [""])[-1])[:300]]], *needs)
        return code

    def compute(self, step: str, inputs: Path, **how) -> int:
        try:
            return self.until_the_card_opens(step, "list", "--model", self.model, "--inputs", inputs, "--book", self.book, label=step, good=(0, 4, 5, 7), needs=("list", "again") if step == "list" else (),
                                             done=(lambda: bool(self.line() or self.void())) if step == "list" else lambda: bool(self.computed_twice() or self.void()), **how)
        except Failed as no:
            if no.code == 8 and self.void():
                return no.code
            raise

    def make_list(self, n: int) -> int:
        inputs = self.place / f"inputs_{n}"
        if self.compute("list", inputs) == 5:
            raise Over
        if not self.void() and not self.line():
            raise Stop(pair("程序结束了，但账本里没有当天的名单。", "The program has ended, but the ledger has no list of the day."), step="list")
        return self.second(inputs)

    def second(self, inputs: Path | None) -> int:
        self.confirm(inputs)
        return self.ended()

    def second_until(self) -> pd.Timestamp | None:
        """After that hour an evening that was computed only once is void; the list of the next signal day writes that down."""
        return None if self.next_list_day is None else lists.second_until(self.day, self.sessions)

    def cut_short(self) -> bool:
        """Was the second computation never begun, or ended by the machine and not by itself? That one is made by the next start, whoever starts it and whatever for. One that has ended by itself without confirming the list
        or making it void has met something that nobody foresaw: it is not begun again."""
        one = self.record("again")
        return one is None or one["code"] is None or one["code"] == 4 or one["code"] >= 128

    def confirm(self, inputs: Path | None) -> None:
        """The same inputs computed once more (fourth supplement, point (8)), which confirms the list or makes the evening void. Nobody decides whether. It is written down before it begins, so that a power cut shows; it may end
        after 09:15, for it writes nothing but one of those two lines."""
        if self.void() or self.computed_twice() or self.model is None or not self.cut_short():
            return
        if inputs is None:
            self.notes.append(pair(f"{self.day.date()} 名单的输入不在了，不能重算核对。", f"The inputs of the list of {self.day.date()} are gone, so it cannot be computed a second time."))
            return
        def write(code: int | None) -> None:
            self.put(self.place / "steps/again.json", json.dumps({"step": "again", "code": code, "began": told(began), "ended": told(self.clock.now())}))

        began = self.clock.now()
        write(None)
        try:
            code = self.compute("again", inputs, why=[UNCHECKED], goes_on=True)
        except Over:
            return
        except Failed as no:
            write(no.code)
            raise
        if code in (0, 7) and not self.computed_twice():
            raise Stop(pair("程序结束了，但账本里没有重算的结果。", "The program has ended, but the ledger does not say what came of the second computation."), step="again")

    def not_confirmed(self) -> list[dict]:
        """Of a list that was computed only once: what will become of it, without a word about what is on it."""
        until = self.second_until()
        if until is not None and self.clock.now() >= until:
            return [pair(f"{self.day.date()} 的第二遍到下一个信号日 22:00 还没有做成，这一晚作废，算没有名单。", f"The second computation of {self.day.date()} was not made by 22:00 of the next signal day. That evening is void and counts as one without a list.")]
        zh, en = ("", "") if until is None else (f"，最迟到 {until:%m-%d %H:%M}，到时没有做成的按作废处理", f", until {until:%H:%M} on {until:%m-%d}; what is not done by then is void")
        if self.cut_short():
            return [UNCHECKED, pair(f"下一次启动先自动补做{zh}。", f"The next start makes it by itself before anything else{en}.")]
        return [UNCHECKED, pair(f"重算的程序自己以退出码 {self.record('again')['code']} 结束，不再重做{zh}。", f"The program of the second computation has ended by itself with exit code {self.record('again')['code']} and is not begun again{en}.")]

    def owed(self) -> None:
        """Before anything else of an evening but its closing capture: the second computation of an earlier list, if the machine has cut it short. Whatever comes of it, the evening goes on."""
        try:
            open_ = [pd.Timestamp(line["window"]["signal"]) for line in lists.Book(self.book).without_an_end()]
        except tables.Refused:
            return                                                            # said when the book is needed
        for day in (day for day in open_ if day < self.day):
            one = Owed(self, day)
            until = one.second_until()
            if until is None or self.clock.now() < until:
                try:
                    one.confirm(one.inputs_of(day, one.line()))
                except Stop as no:
                    if self.asked_to_end:
                        raise
                    self.notes += [pair(f"补做 {day.date()} 名单的重算核对没有成功。", f"The second computation of the list of {day.date()} did not succeed."), *no.why]
            if one.computed_twice():
                self.notes.append(pair(f"{day.date()} 的名单已补做重算核对，两遍相同。", f"The list of {day.date()} has now been computed a second time, and both agree."))
            elif one.void():
                self.notes.append(pair(f"{day.date()} 的名单重算的结果不同，那一晚作废，算没有名单。", f"The second computation of the list of {day.date()} gave another result. That evening is void and counts as one without a list."))
            else:
                self.notes += [pair(f"{day.date()}：{said['zh']}", f"{day.date()}: {said['en']}") for said in one.not_confirmed()]

    def after_the_end(self) -> int:
        """Started when the evening was over already."""
        self.taken = self.no_lock is None
        if self.no_lock:
            raise Stop(self.no_lock)
        until = self.second_until()
        if self.is_list_day and self.line() and (until is None or self.clock.now() < until):
            self.one_place()
            return self.second(self.inputs_of(self.day, self.line()))
        return self.ended()

    def said_to_be_over(self, n: int) -> list[dict]:
        """A program said before 09:15 that the evening is over, and what it says of it."""
        for label in ("list", f"ask_{n}", f"inputs_{n}"):
            if (one := self.record(label)) and one["code"] == 5 and (at := china(one["ended"])) < self.over:
                answers = sorted((self.place / "answers").glob(f"{label}_*.json"))
                return [pair(f"{at:%m-%d %H:%M} “{STEPS[one['step']].zh}”的程序以退出码 5 结束：它认为这一晚已经结束，不再有名单。", f"At {at:%H:%M} on {at:%m-%d} the program for “{STEPS[one['step']].en}” ended with exit code 5: to it the evening is over and gets no list any more."),
                        *(of_a_program(read(answers[-1])["against"]) if answers else [])]
        return []

    def ended(self) -> int:
        """What this evening has come to, by the ledger and the disk alone: writes the status and gives the exit code. The one place that decides it, whether the end comes by itself, at 09:15, or is found by a later start."""
        if self.last_session:
            raise Stop(pair("交易日历到今天为止，没有人知道这一晚到什么时候结束；接上新的一年以后再运行。", "The trading calendar ends today, so nobody knows when this evening is over; run again once it has been continued."))
        earlier = [one for one in self.before["why"] if self.before["day"] == str(self.day.date()) and self.before["state"] == "stopped"]
        late, here = pair("到 09:15 这一晚已经结束，还有步骤没有做完。", "The evening ended at 09:15 before every step was done."), self.newest(self.day) is not None
        refused = [n for n in range(1, 1000) if self.refusal(n)]
        if self.args.rehearse or not self.is_list_day:
            state, why, code = ("waiting", self.against_a_list(), 0) if here and not self.args.rehearse else ("stopped", [late, pair("当天的数据下一晚先补上。", "The next evening makes up the tables of this day first."), *earlier], 75)
        elif void := self.void():
            state, why, code = "no list", void, 75
        elif line := self.line():
            file = self.book / f"lists/{self.day.date()}/list.json"
            if not self.computed_twice():                                     # until both agree nobody is shown the list, nor told whether there is one
                why, code = self.not_confirmed(), 75
                state = "stopped" if UNCHECKED in why else "no list"
            elif line["verdict"] == lists.KEPT:
                reason = read(file).get("why there is no list") if file.is_file() else None
                state, why, code = "kept", of_a_program([reason]) if reason else [], 0
            else:
                state, why, code = "listed", [], 0
        elif early := self.said_to_be_over(len(refused) + 1):
            state, why, code = "no list", early, 75
        elif any((one := self.record(f"ask_{n}")) and one["code"] == 0 for n in range(1, len(refused) + 2)):
            state, why, code = "no list", [pair("今晚可以打分，但到 09:15 名单还没有算完。", "Tonight could be scored, but at 09:15 the list was not finished."), *earlier], 75
        elif refused:                                                         # 0 only when rule 3 itself was asked and has said no
            state, why, code = "no list", self.why_not(refused[-1]), 0 if any(self.record(f"ask_{n}") for n in refused) else 75
        elif self.model is None and here:
            state, why, code = "no list", [], 0                               # the reason stands in every status
        else:
            memory = [one for one in [*self.notes, *(self.before["why"] if self.before["day"] == str(self.day.date()) else [])] if one["en"].startswith(IN_VAIN[1])]
            state, why, code = "no list", [*(memory[:1] or [pair("到 09:15 时各项数据还没有准备好。", "At 09:15 the tables were not ready yet.")]), *earlier], 75
        self.say(state, self.step if state == "stopped" else None, list({one["en"]: one for one in why if one not in [*self.notes, *self.always()]}.values()))
        return code

    # the sessions without a list, and the rehearsal

    def usable_folder(self) -> Path:
        """Today's folder, one that tomorrow's can stand on."""
        while (folder := self.newest(self.day)) is None:
            if made := [at for d, at, *_ in self.folders() if d == self.day]:
                if (when := self.another(max(made), self.over - self.need("day") - SPARE)) is None:
                    if self.asked(f"day {self.day.date()}") < self.most_runs():
                        raise Over
                    raise Spent(pair(f"当天的数据做了 {self.most_runs()} 次仍不完整，今晚不再重试，下一晚先补上。", f"The tables of the day are not complete after {self.most_runs()} times. Tonight it is not tried again; the next evening makes them up first."), step="day")
                self.wait(when, step="day", why=[*([self.rests("day")[1]] if self.rests("day")[0] else []), *self.unanswered(when), pair(f"当天的数据还不完整，{when:%m-%d %H:%M} 再试。", f"The tables of the day are not complete yet; next try at {when:%H:%M} on {when:%m-%d}.")])
            self.make_folder(self.day)
        return folder

    def practise(self, folder: Path) -> None:
        """A session without a list: the rules are asked all the same, once and without a score, so that what would stand against a list is known before the day of one."""
        if self.model is not None and self.refusal(1) is None:
            self.one_try(1, folder)

    def against_a_list(self) -> list[dict]:
        """What came of that."""
        one = self.refusal(1) or self.record("ask_1")
        if one is None:
            return [pair("今天没有按名单日的规则问过。", "Today the rules of a list day were not asked.")] if self.model is not None else []
        if one["code"] == 0:
            return [pair("今天不是名单日。按名单日的规则问过一次，没有打分：没有什么反对出名单。", "Today is no list day. The rules were asked as on one, without a score: nothing would stand against a list.")]
        bars = [] if self.has_minutes(self.day) else [pair("分钟线在这样的日子一般不取，关于它的那一条只说明这一点。", "The minute bars are as a rule not fetched on such a day; what is said of them means no more than that.")]
        return [pair("今天不是名单日。按名单日的规则问过一次，没有打分；反对出名单的有：", "Today is no list day. The rules were asked as on one, without a score; this would stand against a list:"), *self.why_not(1), *bars]

    def last_list(self) -> tuple[pd.Timestamp | None, dict | None]:
        """The newest list before this evening that counts, and its line; the book is checked on the way."""
        made = [one for one in lists.Book(self.book).standing() if one["window"]["signal"] < str(self.day.date())]
        return (pd.Timestamp(made[-1]["window"]["signal"]), made[-1]) if made else (None, None)

    def tries_of(self, day: pd.Timestamp) -> set[str]:
        return {one["verdict"] for one in self.lines_of(day, lists.TRIES)}

    def say_what_was_dropped(self) -> None:
        last, _ = self.last_list()
        if last is not None and lists.LATE not in self.tries_of(last):
            self.notes.append(pair(f"{last.date()} 名单晚录入的股东增减持一直没有查成，这项核对不再做。", f"The shareholder trades entered late after the list of {last.date()} were never looked at; that check is dropped."))

    def late(self, folder: Path) -> None:
        """Once after each list, as soon as the trades of large shareholders have been read completely again."""
        last, line = self.last_list()
        if last is None:
            return
        if lists.LATE in self.tries_of(last):
            return
        if china(read(folder / "more.json")["holders"]["fetched up to"]) < self.sessions[self.sessions > last][0] + FLOWS_FROM:
            self.notes.append(pair("股东增减持今晚没有取全，晚录入的下次再查。", "The shareholder trades were not read completely tonight; the late entries are looked at next time."))
            return
        if (inputs := self.inputs_of(last, line)) is None:
            self.notes.append(pair(f"{last.date()} 名单的输入不在了，晚录入的增减持没有查。", f"The inputs of the list of {last.date()} are gone; the late entries were not looked at."))
            return
        self.until_the_card_opens("late", "late", "--inputs", inputs, "--more", folder / "more.json", "--book", self.book, good=(0, 4), needs=("late",), done=lambda: lists.LATE in self.tries_of(last))

    def rehearsal(self) -> int:
        folder = self.folder_since(0) or self.make_folder(self.day)           # once, also when tomorrow's could not stand on it
        if self.model is None:
            raise Stop(pair("没有模型，演练到这里为止。", "Without a model the rehearsal ends here."), step="inputs")
        about = {"day": str(self.day.date()), "number": self.number, "sha256": self.what_was_rehearsed()}
        code = self.one_try(1, folder)
        self.put(self.place / "rehearsal.json", json.dumps({**about, "could be scored": code == 0, "at": told(self.clock.now())}, ensure_ascii=False, indent=1))
        self.say("waiting", why=[pair("今天的数据可以打分。", "These tables could be scored.") if code == 0 else pair("今天的数据不能打分，原因如下。", "These tables could not be scored, for these reasons."),
                                 *([] if code == 0 else self.why_not(1))])
        return 0

    def what_was_rehearsed(self) -> dict:
        """The sha256 of the model and of every program of the evening."""
        files = [*(PROGRAMS / "scripts" / f"{name}.py" for name in ("hybrid_tonight", "hybrid_evening", "hybrid_later_tables", "u0_eod_snapshot", "u0_flow_tables", "u0_minute_bars", "u0_pit_intervals")), *sorted((PROGRAMS / "src/quantagent/research").glob("hybrid_*.py"))]
        return {"model": hash_file(self.model / "manifest.json"), "programs": {str(path.relative_to(PROGRAMS)): hash_file(path) for path in files if path.is_file()}}

    def one_place(self) -> None:
        if why := cannot_be_told(self.data):
            raise Stop(why)

    def go(self) -> int:
        """The whole evening; gives the exit code."""
        try:
            self.capture()                                                    # before anything else that can fail: it cannot be made up
            self.they_are_taken()
            if self.no_lock:
                raise Stop(self.no_lock)
            self.one_place()
            if not self.args.rehearse:
                self.owed()
                if self.is_list_day and self.line() and not self.void() and not self.computed_twice():
                    return self.second(self.inputs_of(self.day, self.line()))
            self.unknown_tables()
            try:
                tables.may_read(self.day, read(PROGRAMS / "configs/hybrid_evening.json"))
            except tables.Refused as no:
                raise Stop(pair(f"所有者没有同意读这一天。程序的原话：{no}", f"The owner has not agreed to this day. In the program's words: {no}")) from None
            self.minutes()
            if self.last_session:
                return self.ended()
            self.register()
            self.make_up()
            self.first_reading()
            if self.args.rehearse:
                return self.rehearsal()
            if self.is_list_day:
                return self.list_day()
            folder = self.usable_folder()
            self.late(folder)
            self.practise(folder)
            return self.ended()
        except Over:
            return self.ended()
        except Spent:
            if self.is_list_day and not self.args.rehearse and self.refusal(1):
                return self.ended()
            raise


class Owed(Evening):
    """An earlier evening whose list was computed only once, looked at from a later one: that one's status, signals and end count."""

    def __init__(self, of: Evening, day: pd.Timestamp):
        super().__init__(day, of.sessions, of.args, of.clock, of.lock)
        self.of, self.notes, self.taken = of, of.notes, True
        self.end = min(x for x in (of.end, self.second_until()) if x is not None)

    def say(self, state: str, step: str | dict | None = None, why: Sequence[dict] = (), next_try: pd.Timestamp | None = None, runs: tuple[str, str] = ("", "")) -> None:
        self.of.say(state, step, [pair(f"先补做 {self.day.date()} 名单的重算核对，上次没有做成。", f"First the second computation of the list of {self.day.date()}, which was not finished."), *why], next_try, runs)

    def still_there(self) -> None:
        self.of.still_there()

    def check_end(self, goes_on: bool = False) -> None:
        self.of.check_end(goes_on)


def new_chain(day: pd.Timestamp) -> dict[str, str]:
    command = f"hybrid_later_tables.py base --to {day.date()} --present <checkout> --out <data>/u0/hybrid_evening/base_{day.date()}"
    return pair(f"每日数据到此接不下去，要从已有的数据重做一个起点：{command}", f"The chain of daily tables ends here; it needs a new base from the stored tables: {command}")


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
    sessions = pd.DatetimeIndex(pd.to_datetime(table.loc[table["is_open"].astype(bool), "trade_date"])).sort_values().unique().as_unit("ns")
    if lists.FIRST_SIGNAL_DAY not in sessions:
        raise ValueError(f"the calendar does not hold {lists.FIRST_SIGNAL_DAY.date()}, from which the list days are counted")
    return sessions


def evening_of(now: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The session whose evening it is, from 15:30 to 09:15 of the next one; none during a session. After the last one of the calendar it stays that one."""
    begun = sessions[sessions + BEGINS <= now]
    after = sessions[sessions > begun[-1]] if len(begun) else []
    return begun[-1] if len(begun) and (not len(after) or now < after[0] + ENDS) else None


@contextmanager
def alone(work: Path) -> Iterator[tuple[int | None, dict | None]]:
    """The lock beside the work folder, or None when another one has it, and why there can be none. It goes with the process, and with the keeper of its child."""
    path = work.with_name(f"{work.name}.lock")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        file = path.open("a")
    except OSError as no:                                                     # the program of the closing prices has a lock of its own: that much may be done beside another one
        words = f"{type(no).__name__}: {without_paths(str(no))}"
        print(f"{path} cannot be written: {words}", file=sys.stderr, flush=True)
        with open(in_memory(), "a") as nothing:
            yield nothing.fileno(), pair(f"锁文件 {path.name} 写不下来，不知道有没有别的命令在运行，所以只取收盘快照。原话：{words}", f"The lock {path.name} cannot be written, so nobody knows whether another command is running, and only the closing prices are taken. In its words: {words}")
        return
    with file as lock:
        until = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    yield None, None
                    return
                time.sleep(0.05)
        yield lock.fileno(), None


def main(argv: Sequence[str] | None = None) -> int:
    parser, paths = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), quant_paths()
    parser.add_argument("--day", help="the session, as 2027-01-07; default: the one whose evening it is now")
    parser.add_argument("--model", type=Path, help="folder that `hybrid_evening.py keep` has written; default: <data>/u0/hybrid_evening/kept/<first 12 characters of the sha256 in configs/hybrid_evening_model.json>")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--rehearse", action="store_true", help="any session, up to the answer of rule 3; nothing goes into the book")
    parser.add_argument("--data", type=Path, default=paths.data_root)
    parser.add_argument("--book", type=Path, default=paths.home / lists.PLACE_OF_THE_BOOK)
    parser.add_argument("--work", type=Path, help="folder of this command; default: <data>/u0/hybrid_evening/tonight")
    parser.add_argument("--now", type=Path, help="tests only: a file that holds the hour")
    args = parser.parse_args(argv)
    args.work = args.work or args.data / "u0/hybrid_evening/tonight"
    args.model = args.model and args.model.resolve()
    args.data, args.book, args.work = (x.resolve() for x in (args.data, args.book, args.work))
    if not args.allow_network:
        parser.error("the evening reads its sources from the network: --allow-network")
    if args.now and any(x.is_relative_to(lists.RUNTIME.resolve()) for x in (args.data, args.book, args.work)):
        parser.error("--now is for tests, and never goes with the real folders")
    clock = Clock(args.now)
    now = clock.now()
    try:
        given = pd.Timestamp(args.day) if args.day else None
    except ValueError:
        parser.error(f"--day: {args.day} is no day")
    try:
        sessions = calendar(args.data)
    except Exception as why:  # noqa: BLE001 - whatever is wrong with that file, the prices of the day cannot wait for it
        traceback.print_exc()
        last = (now - BEGINS).normalize()
        return whole(args, given if given is not None else last - pd.Timedelta(days=max(0, last.weekday() - 4)), pd.DatetimeIndex([]), clock, why)
    newest = (now - BEGINS).normalize()                                       # whose evening it is, if it is a session
    if given is None and not args.rehearse and newest > sessions[-1] and newest.weekday() < 5:
        return whole(args, newest, pd.DatetimeIndex([]), clock, CalendarEnded(sessions[-1]))
    day = given if given is not None else evening_of(now, sessions)
    if day is None:                                                           # the one that has just ended, if somebody has begun it: its status must not stay as it was
        day = sessions[sessions + BEGINS <= now][-1] if (sessions + BEGINS <= now).any() else None
        if day is None or args.rehearse or not (args.work / str(day.date())).is_dir():
            print(f"{now:%Y-%m-%d %H:%M} in China: no evening is going on; nothing to do")
            return 0
    if day not in sessions:
        parser.error(f"{day.date()} is no session")
    if now < day:
        parser.error(f"the evening of {day.date()} is still to come")
    return whole(args, day, sessions, clock)


def whole(args: argparse.Namespace, day: pd.Timestamp, sessions: pd.DatetimeIndex, clock: Clock, no_calendar: Exception | None = None) -> int:
    """One evening, alone, and never without a status, whatever happens. ``no_calendar``: why there are no sessions."""
    try:
        with alone(args.work) as (lock, no_lock):
            if lock is None:
                print("another evening command is running; nothing to do")
                return 0
            evening = Evening(day, sessions, args, clock, lock, no_lock)
            return guarded(evening, partial(evening.without_a_calendar, no_calendar) if no_calendar is not None else evening.after_the_end if clock.now() >= evening.over and not args.rehearse else evening.go)
    except Exception as no:  # noqa: BLE001 - not even the evening could be looked at, or its status not be made up
        traceback.print_exc()
        words = without_paths(f"{type(no).__name__}: {no}")
        said = {"day": str(day.date()), "state": "stopped", "step": None, "why": [pair(f"这个命令自己出错了。原话：{words}", f"This command itself has failed. In its words: {words}")], "next try": None, "next list day": None, "at": told(clock.now()), "data": str(args.data)}
        try:
            newer = day_of(read(args.book / "status.json"), clock.now()) > said["day"]
        except (OSError, ValueError, KeyError, TypeError):
            newer = False
        if not args.rehearse and not newer:
            try:
                put(args.book / "status.json", json.dumps(said, ensure_ascii=False, indent=1))
            except OSError:
                traceback.print_exc()
        print(json.dumps(said, ensure_ascii=False))
        return 4


def guarded(evening: Evening, what: Callable[[], int]) -> int:
    """The evening with somebody who listens to signals, and who writes down how it ended."""
    def end(number, frame):
        evening.asked_to_end = True

    before = {one: signal.signal(one, end) for one in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP) if signal.getsignal(one) is not signal.SIG_IGN}      # one that nohup has closed stays closed
    try:
        code = evening.begin(what)
    except Stop as no:
        evening.say("stopped", no.step or evening.step, no.why)
        code = 4
    except tables.Refused as no:                                              # the book is not as its ledger says
        evening.say("stopped", evening.step, of_a_program([pair(f"程序的原话：{no}", f"In the program's words: {no}")]))
        code = 4
    except Exception as no:  # noqa: BLE001 - whatever it was, the page has to say that nothing goes on
        traceback.print_exc()
        words = without_paths(f"{type(no).__name__}: {no}")
        evening.say("stopped", evening.step, [pair(f"这个命令自己出错了。原话：{words}", f"This command itself has failed. In its words: {words}")])
        code = 4
    finally:
        for one, handler in before.items():
            signal.signal(one, handler)
    print(json.dumps(evening.said, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
