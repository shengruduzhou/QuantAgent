"""The jobs that run by themselves, and whether each one really ran: the file it writes is the evidence, not the plan."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from services.quant_api.config import ApiSettings
from services.quant_api.services.jobs import _PRICE_UPDATE_LOCK, _is_locked

BEIJING = ZoneInfo("Asia/Shanghai")
#: A job may need this long before it writes anything.
GRACE = timedelta(minutes=10)
#: How many sessions the source of the minute bars keeps.
KEPT = 5
_BLIND = Path("paper/fresh_blind")


@dataclass(frozen=True)
class ScheduledJob:
    id: str
    title: str
    purpose: str
    at: time
    #: The file every run writes: its log, or its result where the job is silent. None: the job produces nothing.
    trace: Path | None = None


#: Weekdays, Beijing time; `crontab -l` holds the same times one hour later (Japan). See docs/OPERATIONS.md.
JOBS = (
    ScheduledJob("price_update", "行情更新", "刷新 ST 和停牌证据，补行情，重新打分。12:00 左右写完", time(5), _BLIND / "catchup_supervisor.log"),
    ScheduledJob("coverage_guard", "覆盖检查", "行情还缺时再启动一次更新", time(7), _BLIND / "coverage_guard.log"),
    ScheduledJob("blind_test", "盲测记录", "三个候选策略各自选股，写入防篡改的记录", time(15, 30), _BLIND / "daily/cron.log"),
    ScheduledJob("money_flow", "资金流监控", "为日内做 T 读资金流，从未运行成功", time(15, 40)),
    ScheduledJob("concepts", "概念板块", "更新概念强度", time(16, 30), Path("stage10_concept/cron.log")),
    ScheduledJob("health_check", "健康检查", "检查当天每一步并写健康记录", time(17, 30), _BLIND / "healthcheck.log"),
    ScheduledJob("day_registry", "盲测日登记", "登记当天是否算作盲测日", time(17, 45), _BLIND / "shadow_day_registry.json"),
    ScheduledJob("backfill", "历史回补", "补抓缺失股票的历史，已由别的程序接手", time(21)),
)

#: The job that would take the closing snapshot of every session. There is none until the owner agrees to one: as long as
#: `JOBS` has no job of this name, the pages say that somebody has to start it (docs/OPERATIONS.md §1).
CLOSING_SNAPSHOT = "closing_snapshot"


def scheduled(job_id: str) -> bool:
    return any(job.id == job_id for job in JOBS)


class ScheduleService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings

    def view(self, now: datetime | None = None) -> list[dict[str, Any]]:
        now = (now or datetime.now(BEIJING)).astimezone(BEIJING)
        updating = _is_locked(self.settings.runtime_root / _PRICE_UPDATE_LOCK)
        return [self._row(job, now, running=updating is True and job.id == "price_update") for job in JOBS]

    def _row(self, job: ScheduledJob, now: datetime, *, running: bool) -> dict[str, Any]:
        row = {"id": job.id, "title": job.title, "purpose": job.purpose, "at": job.at.strftime("%H:%M"),
               "nextRunAt": _neighbour(job.at, now, 1).isoformat(timespec="minutes")}
        if job.trace is None:
            return {**row, "state": "useless", "lastRunAt": None, "tracePath": "docs/OPERATIONS.md"}
        due = _neighbour(job.at, now, -1)
        try:
            ran = datetime.fromtimestamp((self.settings.runtime_root / job.trace).stat().st_mtime, BEIJING)
        except OSError:
            ran = None
        if running:
            state = "running"
        elif ran is not None and ran >= due - timedelta(minutes=1):
            state = "ran"
        else:
            state = "starting" if now - due < GRACE else "missed"
        return {**row, "state": state, "lastRunAt": ran.isoformat(timespec="minutes") if ran else None,
                "tracePath": f"runtime/{job.trace.as_posix()}"}


def snapshot_due(sessions: list[str], last: str | None, today: str) -> str | None:
    """The first session that still can and has to get a closing snapshot after the last one: it is taken on its day."""
    return next((day for day in sessions if day >= today and day > (last or "")), None)


def minutes_due(sessions: list[str], last: str | None, today: str) -> tuple[str | None, str | None]:
    """The Saturday on which the minute bars after the last ones are due, and the session from whose opening on the first of
    them is gone: the source keeps the last five sessions."""
    at = max(bisect_right(sessions, last or ""), bisect_right(sessions, today) - KEPT)
    if at + KEPT >= len(sessions):
        return None, None
    first = date.fromisoformat(sessions[at])
    return max((first + timedelta(days=5 - first.weekday())).isoformat(), today), sessions[at + KEPT]


def month_due(sessions: list[str], last: str | None, today: str) -> str | None:
    """The first session of the next month after the last day that is here: the value of a month takes the session after its end."""
    return next((day for before, day in zip(sessions, sessions[1:]) if day > (last or today) and day[:7] != before[:7]), None)


def levels_due(sessions: list[str], last: str | None, today: str) -> str | None:
    """The first session after the last one that is here, however long ago it was: whoever asks later still gets every day."""
    return next((day for day in sessions if (day > last if last else day >= today)), None)


def _day_after(day: str | None) -> str | None:
    return day and (date.fromisoformat(day) + timedelta(days=1)).isoformat()


#: When a source that is renewed by hand is due again: the day, and the session before whose opening at the latest.
DUE: dict[str, Callable[[list[str], str | None, str], tuple[str | None, str | None]]] = {
    "session": lambda *known: (snapshot_due(*known), None),
    "session or later": lambda *known: (levels_due(*known), None),
    "week": minutes_due,
    "month": lambda *known: (month_due(*known), None),
    "day after": lambda *known: (_day_after(month_due(*known)), None),
}


def _minutes_from(sessions: list[str], now: datetime) -> str | None:
    """The first of the last five sessions; today's counts from its opening on."""
    opened = (now - timedelta(hours=9, minutes=30)).date().isoformat()
    return next(iter(sessions[max(bisect_right(sessions, opened) - KEPT, 0):]), None)


#: What cannot be made up: the first session that a source renewed like this can still get, at a moment in Beijing time.
KEPT_FROM: dict[str, Callable[[list[str], datetime], str | None]] = {
    "session": lambda sessions, now: now.date().isoformat(),
    "week": _minutes_from,
}


def next_start(job_id: str, now: datetime) -> datetime:
    """When a job starts next, Beijing time."""
    return _neighbour(next(job.at for job in JOBS if job.id == job_id), now.astimezone(BEIJING), 1)


def prices_on(session: str) -> str:
    """The day around whose noon the daily prices of a session are here: the next one from Monday to Friday. The price
    update asks no calendar and runs on holidays too: it brought 2026-09-30 on October 1."""
    return next_start("price_update", datetime.combine(date.fromisoformat(session), time(15), BEIJING)).date().isoformat()


def _neighbour(at: time, now: datetime, step: int) -> datetime:
    """The last start up to now (step -1) or the next one after it (step 1), weekdays only."""
    start = datetime.combine(now.date(), at, BEIJING)
    while start.weekday() > 4 or (start > now if step < 0 else start <= now):
        start += timedelta(days=step)
    return start
