"""When a long cninfo download may run without endangering the morning paper job.

The weekday 06:00 JST supervisor needs cninfo for its dated risk-warning evidence.
A bulk download therefore stops before it and stays stopped until that day's run
has logged its end line. The check only READS: the supervisor's lock is looked up in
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


def paused_reason(now: datetime, *, stop_at: time = DEFAULT_STOP_AT, folder: Path = SUPERVISOR,
                  locks: Path = Path("/proc/locks")) -> str | None:
    """Why downloading is not allowed at ``now``; None when it is."""
    now = now.astimezone(JST)
    try:
        if lock_is_held(folder / ".catchup_supervisor.lock", locks):
            return "supervisor lock is held"
        if now.weekday() < 5 and now.time() >= stop_at:
            log = (folder / "catchup_supervisor.log").read_text(errors="replace")
            # "end-incomplete" and ABORT are not a finished run: someone may start it again
            if not re.search(rf"^=== catchup supervisor end {now:%Y-%m-%d}T", log, re.M):
                return f"no supervisor end line for {now:%Y-%m-%d} yet"
    except OSError as exc:
        return f"cannot read supervisor state: {exc}"
    return None


def refusal(marker: Path) -> dict | None:
    return json.loads(marker.read_text()) if marker.exists() else None


def record_refusal(marker: Path, reason: str) -> None:
    marker.write_text(json.dumps({"at": datetime.now(JST).isoformat(timespec="seconds"), "reason": reason}))
