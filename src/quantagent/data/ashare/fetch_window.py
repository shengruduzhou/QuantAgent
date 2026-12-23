"""When a long cninfo download may run without endangering the morning paper job.

The weekday 06:00 JST supervisor needs cninfo for its dated risk-warning evidence.
A bulk download therefore stops before it and stays stopped until that day's run is
done with cninfo. The chain uses cninfo only in its first phase (calendar, ST register
with its retries, delistings, halts); from its first ``--- iter`` line on it reads
TickFlow, Eastmoney and local files.

The check only READS: the supervisor's lock is looked up in
``/proc/locks``, never taken, because holding it for an instant would make the
supervisor skip its day. Anything that cannot be read counts as "not allowed".

A refusal by the host (HTTP 403/429, or repeated failures) leaves a marker file. No
download starts while the marker exists; a person removes it after looking.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
SUPERVISOR = Path("/home/shanhefu/QuantAgent/runtime/paper/fresh_blind")
DEFAULT_STOP_AT = time(5, 45)


class HostRefused(RuntimeError):
    """The host refused a request (403/429) or failed repeatedly."""


def lock_is_held(lock: Path, table: Path = Path("/proc/locks")) -> bool:
    """True when any process holds a flock on ``lock``; does not touch the lock."""
    info = os.stat(lock)
    wanted = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}"
    return any(wanted in line.split() for line in table.read_text().splitlines())


_START = re.compile(r"^=== catchup supervisor start (\S+)", re.M)
_ENDED = re.compile(r"^=== catchup supervisor (end|end-incomplete|ABORT) ", re.M)


def newest_run(log: str) -> tuple[datetime, bool, str | None] | None:
    """(start, reached its first iteration, how it ended or None) of the newest run logged."""
    starts = list(_START.finditer(log))
    if not starts:
        return None
    block = log[starts[-1].start():]
    ended = _ENDED.search(block)
    return (datetime.fromisoformat(starts[-1].group(1)).astimezone(JST),
            bool(re.search(r"^--- iter ", block, re.M)), ended.group(1) if ended else None)


def paused_reason(now: datetime, *, stop_at: time = DEFAULT_STOP_AT, folder: Path = SUPERVISOR,
                  locks: Path = Path("/proc/locks")) -> str | None:
    """Why downloading is not allowed at ``now``; None when it is."""
    now = now.astimezone(JST)
    try:
        held = lock_is_held(folder / ".catchup_supervisor.lock", locks)
        after_stop = now.weekday() < 5 and now.time() >= stop_at
        if not held and not after_stop:
            return None
        run = newest_run((folder / "catchup_supervisor.log").read_text(errors="replace"))
        if run is None:
            return "no supervisor run in its log"
        started, iterating, ended = run
        if held and ended:         # the holder has not logged its own start yet
            return "supervisor lock is held by a run that is not in the log yet"
        if held and not iterating:
            return "supervisor lock is held and the run still needs cninfo"
        # a run started before the stop time is not the one due this morning
        if after_stop and (started.date() != now.date() or started.time() < stop_at):
            return f"no supervisor run for {now:%Y-%m-%d} yet"
        if ended in ("end-incomplete", "ABORT"):
            return f"today's supervisor run ended with {ended}; it may be started again"
        if ended != "end" and not iterating:
            return "today's supervisor run stopped before its first iteration"
    except (OSError, ValueError) as exc:
        return f"cannot read supervisor state: {exc}"
    return None


def refusal(marker: Path) -> dict | None:
    return json.loads(marker.read_text()) if marker.exists() else None


def record_refusal(marker: Path, reason: str) -> None:
    marker.write_text(json.dumps({"at": datetime.now(JST).isoformat(timespec="seconds"), "reason": reason}))
