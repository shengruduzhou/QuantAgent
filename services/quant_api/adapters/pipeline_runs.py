"""Reader for the daily paper pipeline's own health records.

This is the only module that knows how `scripts/fresh_blind_daily.py` lays out
`runtime/paper/fresh_blind/daily/<date>_health.json`. A new producer schema is a
change here and nowhere else.

Blinding: these records hold run status, never candidate performance. Holdings
counts and weight hashes are present in them and are deliberately not returned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

#: Pipeline order. A cause is attributed to the first stage that is not ok.
STAGES: tuple[tuple[str, str], ...] = (
    ("data", "行情数据"),
    ("panel", "面板完整性"),
    ("scoring", "模型打分"),
    ("orders", "目标下单"),
    ("fills", "模拟成交"),
)
_STAGE_FIELDS = {
    "data": "data_status",
    "panel": "panel_integrity_status",
    "scoring": "prediction_status",
    "orders": "order_generation_status",
    "fills": "fill_status",
}
_STATES = {
    "OK": "ok",
    "PARTIAL": "partial",
    "PARTIAL_STAGED": "partial",
    "INCOMPLETE": "incomplete",
    "BLOCKED_UPSTREAM": "blocked",
}
_FILE_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_health\.json$")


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
    panel_problems: tuple[str, ...] = ()
    panel_window: tuple[str, str] | None = None
    #: Why the record could not be read; None when it was.
    unreadable: str | None = None

    @property
    def completed(self) -> bool:
        """Orders and simulated fills were both produced for every candidate."""
        return self.states.get("orders") == "ok" and self.states.get("fills") == "ok"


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

    def runs(self) -> list[PipelineRun]:
        """Every recorded run, oldest first. Raises OSError if the directory is unreadable."""
        found: list[PipelineRun] = []
        for path in self.records_dir.iterdir():
            match = _FILE_NAME.match(path.name)
            if match is None:
                continue
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
            cached = self._cache.get(path)
            if cached is None or cached[0] != signature:
                recorded_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                cached = (signature, _parse(path, date.fromisoformat(match.group(1)), recorded_at))
                self._cache[path] = cached
            found.append(cached[1])
        return sorted(found, key=lambda run: run.run_date)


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
    error_stage, error = _first_error(steps, states)
    integrity = _mapping(_mapping(steps.get("freshness")).get("integrity"))
    window = integrity.get("window")
    problems = record.get("panel_integrity_problems") or integrity.get("problems") or []
    return PipelineRun(
        run_date=run_date,
        path=path,
        recorded_at=recorded_at,
        raw=raw,
        states=states,
        error_stage=error_stage,
        error=error,
        blocking=_blocking(steps),
        panel_problems=tuple(str(item) for item in problems if item),
        panel_window=(str(window[0]), str(window[1])) if isinstance(window, list) and len(window) == 2 else None,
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


def _first_error(steps: dict[str, Any], states: dict[str, str]) -> tuple[str | None, str | None]:
    """The first stage that stopped the run, with the text it left behind."""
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
        return stage, text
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
