"""Reader for the daily paper pipeline's own health records.

This is the only module that knows how `runtime/paper/fresh_blind` lays them out:
`daily/<date>_health.json` (one run, `scripts/fresh_blind_daily.py`) and
`health.json` (the verdict on all checks, `scripts/fresh_blind_healthcheck.py`,
schema in docs/OPERATIONS.md section 1).

Blinding: these records hold run status, never candidate performance. Holdings
counts and weight hashes are present in them and are deliberately not returned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

#: Pipeline order. A cause is attributed to the first stage that is not ok.
STAGES: tuple[tuple[str, str], ...] = (
    ("data", "行情数据"),
    ("panel", "行情完整性"),
    ("scoring", "模型打分"),
    ("orders", "目标委托"),
    ("fills", "模拟成交"),
)
_STAGE_FIELDS = {
    "data": "data_status",
    "panel": "panel_integrity_status",
    "scoring": "prediction_status",
    "orders": "order_generation_status",
    "fills": "fill_status",
}
#: The runner's words; a test reads them from its source, so a new one is noticed.
_STATES = {
    "OK": "ok",
    "COMPLETE": "ok",
    "PARTIAL": "partial",
    "PARTIAL_STAGED": "partial",
    "SKIPPED_LOCKED": "partial",  # the morning chain is still fetching
    "INCOMPLETE": "incomplete",
    "BLOCKED_UPSTREAM": "blocked",
    "NO_SLEEVE_SCORES": "blocked",
    "NO_FRESH_SCORES": "blocked",
    "STALE": "failed",
}
#: Steps a run counts as failed although no stage shows them.
_OTHER_STEPS = {"suspension_evidence": "停牌证据没有刷新完", "freshness": "行情没有跟上最近的交易日"}
_FILE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_health\.json$")
#: A record may be written while the page is being answered.
_CLOCK_SLACK = timedelta(minutes=1)


@dataclass(frozen=True)
class PipelineRun:
    run_date: date
    path: Path
    recorded_at: datetime
    #: Producer values by stage id, verbatim; None when the record has no value.
    raw: dict[str, str | None] = field(default_factory=dict)
    #: ok | partial | incomplete | blocked | failed | unknown
    states: dict[str, str] = field(default_factory=dict)
    error_stage: str | None = None
    error: str | None = None
    #: Names the strict simulator refused, merged over candidates.
    blocking: tuple[dict[str, Any], ...] = ()
    #: What else went wrong, in words: a step without a stage of its own.
    other_failures: tuple[str, ...] = ()
    #: Why the record could not be read; None when it was.
    unreadable: str | None = None

    @property
    def completed(self) -> bool:
        """Orders and simulated fills for every candidate, and no stage that failed on the way."""
        return (self.states.get("orders") == "ok" and self.states.get("fills") == "ok"
                and not {"failed", "blocked"} & set(self.states.values()))


def stage_state(value: object) -> str:
    """Normalise one producer status. Anything unrecognised is unknown, not ok."""
    if not isinstance(value, str) or not value:
        return "unknown"
    if value in _STATES:
        return _STATES[value]
    return "failed" if "FAILED" in value else "unknown"


class PipelineRunReader:
    def __init__(self, records_dir: Path) -> None:
        self.records_dir = records_dir
        self._cache: dict[Path, tuple[tuple[int, int], PipelineRun]] = {}

    def runs(self, now: datetime) -> list[PipelineRun]:
        """Every run up to today, ``now`` in China time, oldest first. Raises OSError if the directory is unreadable.

        A file named after a day that does not exist or has not come yet is no run.
        """
        found: list[PipelineRun] = []
        for path in self.records_dir.iterdir():
            run_date = _run_date(path.name)
            if run_date is None or run_date > now.date():
                continue
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            cached = self._cache.get(path)
            if cached is None or cached[0] != signature:
                recorded_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                cached = (signature, _parse(path, run_date, recorded_at))
                self._cache[path] = cached
            run = cached[1]
            if run.recorded_at > now + _CLOCK_SLACK:
                run = _unreadable(path, run_date, run.recorded_at, "文件时间在将来")
            found.append(run)
        return sorted(found, key=lambda run: run.run_date)


def _run_date(name: str) -> date | None:
    match = _FILE_NAME.match(name)
    try:
        return date.fromisoformat(match.group(1)) if match else None
    except ValueError:
        return None


HEALTH_SCHEMA = "fresh_health/1"
_CHECK_STATES = {"OK": "ok", "WARN": "warning", "FAIL": "failed"}


@dataclass(frozen=True)
class Healthcheck:
    """The healthcheck's own verdict, or the reason there is none to rely on."""

    #: ok | warning | failed | unknown
    status: str
    #: Why the status is unknown; None otherwise.
    reason: str | None = None
    generated_at: datetime | None = None
    last_without_failures: str | None = None
    checks: tuple[dict[str, Any], ...] = ()
    deadlines: tuple[dict[str, Any], ...] = ()
    #: What still forbids the first read of the blinded test; None = the record does not say.
    first_read_refusals: tuple[str, ...] | None = None


def read_healthcheck(path: Path, now: datetime) -> Healthcheck:
    """A missing, unreadable, unrecognised, overdue or future-dated record is unknown, never ok."""
    try:
        record = _mapping(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Healthcheck("unknown", "健康检查没有写出记录")
    except (OSError, ValueError) as exc:
        return Healthcheck("unknown", f"健康检查记录不可读（{type(exc).__name__}）")
    if record.get("schema_version") != HEALTH_SCHEMA:
        return Healthcheck("unknown", f"不认识健康检查记录的版本（{record.get('schema_version')}）")
    try:
        generated_at = datetime.fromisoformat(record["generated_at"])
        reason = ("健康检查记录的时间在将来" if generated_at > now + _CLOCK_SLACK
                  else "健康检查没有按时更新" if now > datetime.fromisoformat(record["stale_after"]) else None)
        checks = tuple({
            "id": str(row["id"]), "title": str(row["title"]), "state": _CHECK_STATES[row["status"]],
            "since": date.fromisoformat(row["since"]), "detail": [str(text) for text in row["detail"]],
        } for row in record["checks"])
        deadlines = tuple({"id": row["id"], "date": date.fromisoformat(row["date"]), "action": row["action"]}
                          for row in record["deadlines"])
        states = {_CHECK_STATES[record["overall"]], *(row["state"] for row in checks)}
        refusals = record.get("first_read_refusals")
        refusals = None if refusals is None else tuple(str(text) for text in refusals)
    except (KeyError, TypeError, ValueError) as exc:
        return Healthcheck("unknown", f"健康检查记录的字段缺失或无法识别（{type(exc).__name__}: {exc}）")
    if not checks:
        return Healthcheck("unknown", "健康检查记录里没有任何检查")
    status = next(state for state in ("failed", "warning", "ok") if state in states)
    return Healthcheck("unknown" if reason else status, reason, generated_at,
                       record.get("last_without_failures"), checks, deadlines, refusals)


def _parse(path: Path, run_date: date, recorded_at: datetime) -> PipelineRun:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _unreadable(path, run_date, recorded_at, f"{type(exc).__name__}: {exc}")
    if not isinstance(record, dict) or record.get("run_date") != run_date.isoformat():
        return _unreadable(path, run_date, recorded_at, "record has no matching run_date")

    raw = {stage: _text(record.get(name)) for stage, name in _STAGE_FIELDS.items()}
    states = {stage: stage_state(value) for stage, value in raw.items()}
    steps = record.get("steps") if isinstance(record.get("steps"), dict) else {}
    error_stage, error = _first_error(steps, states, raw)
    return PipelineRun(
        run_date=run_date,
        path=path,
        recorded_at=recorded_at,
        raw=raw,
        states=states,
        error_stage=error_stage,
        error=error,
        blocking=_blocking(steps),
        other_failures=tuple(text for step, text in _OTHER_STEPS.items()
                             if stage_state(_mapping(steps.get(step)).get("status")) in {"failed", "partial"}),
    )


def _unreadable(path: Path, run_date: date, recorded_at: datetime, reason: str) -> PipelineRun:
    return PipelineRun(
        run_date=run_date,
        path=path,
        recorded_at=recorded_at,
        raw={stage: None for stage in _STAGE_FIELDS},
        states={stage: "unknown" for stage in _STAGE_FIELDS},
        unreadable=reason,
    )


def _first_error(
    steps: dict[str, Any], states: dict[str, str], raw: dict[str, str | None],
) -> tuple[str | None, str | None]:
    """The first stage that stopped the run, with the text it left behind, or else its status word."""
    for stage, step_name in (("data", "data"), ("scoring", "scoring"), ("orders", "weights"), ("fills", "fills")):
        if states[stage] in {"ok", "unknown"}:
            continue
        step = _mapping(steps.get(step_name))
        text = _text(step.get("error"))
        if text is None:
            candidates = _mapping(step.get("books")).values()
            text = next((found for book in candidates if (found := _text(_mapping(book).get("error")))), None)
        if text is None:
            text = _last_line(_text(step.get("tail")) or _text(step.get("note")))
        return stage, text or raw[stage]
    return None, None


def _blocking(steps: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for book in _mapping(_mapping(steps.get("weights")).get("books")).values():
        rows = _mapping(book).get("blocking")
        for row in rows if isinstance(rows, list) else []:
            symbol, reason = _text(_mapping(row).get("symbol")), _text(_mapping(row).get("reason"))
            if symbol and reason:
                merged.setdefault((symbol, reason), {
                    "symbol": symbol,
                    "reason": reason,
                    "sessions": row.get("sessions"),
                    "first": row.get("first"),
                    "last": row.get("last"),
                })
    return tuple(merged[key] for key in sorted(merged))


def _last_line(text: str | None) -> str | None:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else None


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None
