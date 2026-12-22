"""Operations health: is the daily paper pipeline working, and what expires next.

Everything is derived from artifacts on disk at request time. Whatever cannot be
read is ``unknown``; no branch turns missing evidence into ``healthy``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pyarrow.parquet as pq

from services.quant_api.adapters.pipeline_runs import STAGES, PipelineRun, PipelineRunReader
from services.quant_api.config import ApiSettings, project_relative

CHINA = ZoneInfo("Asia/Shanghai")
#: docs/OPERATIONS.md section 1: the daily run starts 16:30 JST, the healthcheck
#: that judges it runs at 18:30 JST.
RUN_START = time(15, 30)
RUN_JUDGED = time(17, 30)
RUNBOOK = "docs/OPERATIONS.md"

_PIPELINE = Path("paper/fresh_blind")
_CALENDAR = Path("data/u0/pit/trading_calendar.parquet")
#: Sessions left at which a dated deadline is shown as urgent / upcoming.
_URGENT_SESSIONS = 10
_SOON_SESSIONS = 40
#: A hand-refreshed reference table older than about a month is shown as stale.
_REFERENCE_MAX_SESSIONS = 20


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    label: str
    feeds: str
    #: Candidate artifacts; the one covering the latest date wins.
    paths: tuple[str, ...]
    #: Parquet column, or a dotted key into a JSON manifest.
    date_field: str
    #: daily = the scheduled run needs it; reference = refreshed by hand, so only
    #: its age is judged; snapshot = certified as of a fixed date, never moves.
    cadence: str


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("market_panel", "日行情面板", "打分、下单、成交",
                ("data/v7/silver/market_panel/market_panel.parquet",), "trade_date", "daily"),
    DatasetSpec("forward_scores", "前向打分", "下单",
                ("paper/fresh_blind/daily/composite_forward.parquet",), "trade_date", "daily"),
    DatasetSpec("st_evidence", "ST 证据", "可买性、涨跌停幅度",
                ("data/u0/pit/st_manifest_v2.json",), "as_of", "daily"),
    DatasetSpec("halt_evidence", "停牌证据", "成交模拟",
                ("data/u0/pit/suspension_fresh/suspension_manifest.json",), "snapshot_date_range.1", "daily"),
    DatasetSpec("corporate_actions", "分红送转", "研究集的复权与分红",
                ("data/u0/pit/corporate_actions_manifest.json",), "generated", "reference"),
    DatasetSpec("security_master", "证券主表", "应有股票清单、上市与退市",
                ("data/u0/security_master_manifest.json",), "generated", "reference"),
    DatasetSpec("research_gold", "认证研究集 r29", "训练与回测",
                ("data/gold/full_universe_r29/dataset.parquet",), "trade_date", "snapshot"),
)

#: (pattern, code, what it means, next action, workstation path or None).
_CAUSES: tuple[tuple[str, str, str, str, str | None], ...] = (
    (r"missing_execution_bar", "missing_execution_bar",
     "有目标股票在执行日既没有行情也没有停牌证据。严格成交模拟不猜价格，所以整批下单和成交都没有产生。",
     "补齐这些股票的 K 线，或取得交易所停牌证据，然后重跑当日流水线。", "/runtime?view=data"),
    (r"historical ST PIT evidence is required", "st_evidence_missing",
     "缺少带日期的 ST 证据，行情更新按设计拒绝写入。",
     "先运行 ST 证据刷新，再补行情。", "/runtime?view=data"),
    (r"TIMEOUT|top-up exceeded", "data_backlog",
     "行情补数超过每日时间窗，数据没有补到最新。",
     "单独运行补数任务直到面板追上最新交易日。", "/runtime?view=data"),
    (r"has no attribute|Column not found|ImportError|ModuleNotFoundError|NameError|TypeError", "code_error",
     "流水线代码出错，不是数据问题。",
     "查看当日日志，修复代码后重跑。", None),
)

_PANEL_PROBLEMS: tuple[tuple[str, str], ...] = (
    (r"INTERIOR_HOLES_UNEXPLAINED (\d+) \((\d+) symbols\)", "{1} 只股票共有 {0} 个无法解释的缺失交易日"),
    (r"SYMBOLS_STOPPED_WITHOUT_EVIDENCE (\d+)", "{0} 只股票停止更新，且没有停牌或退市证据"),
    (r"VENDOR_EMPTY_NO_EVIDENCE (\d+)", "{0} 只股票供应商返回空，且没有停牌证据"),
    (r"EXPECTED_SYMBOLS_NEVER_IN_WINDOW (\d+)", "{0} 只应有股票在窗口内从未出现"),
    (r"DATE_COVERAGE_BELOW_([\d.]+) on (\d+) sessions \(min ([\d.]+)\)", "{1} 个交易日覆盖率低于 {0}（最低 {2}）"),
    (r"ST_PROVENANCE_UNVERIFIED (\d+) rows", "{0} 行 ST 状态没有带日期的出处"),
)


class OperationsHealthService:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.runs = PipelineRunReader(settings.runtime_root / _PIPELINE / "daily")

    def view(self, now: datetime | None = None) -> dict[str, Any]:
        moment = (now or datetime.now(timezone.utc)).astimezone(CHINA)
        sessions, calendar_error = self._sessions()
        return {
            "generatedAt": moment.isoformat(),
            "pipeline": self._pipeline(moment, sessions),
            "datasets": [self._dataset(spec, moment, sessions) for spec in DATASETS],
            "deadlines": [self._calendar_deadline(moment, sessions, calendar_error)],
        }

    # -- pipeline ---------------------------------------------------------

    def _pipeline(self, moment: datetime, sessions: list[date]) -> dict[str, Any]:
        records_dir = self._relative(self.runs.records_dir)
        try:
            runs = self.runs.runs()
        except OSError as exc:
            runs, reason = [], f"运行记录目录不可读：{type(exc).__name__}"
        else:
            reason = "没有任何运行记录"
        expected = _expected_run(moment, sessions)
        base = {
            "expectedRunDate": expected.isoformat(), "runbook": RUNBOOK, "sourcePath": records_dir,
            "latestRun": None, "outage": None, "cause": None, "panel": None, "alert": None,
        }
        if not runs:
            return {**base, "status": "unknown", "reason": reason,
                    "nextAction": _action("确认定时任务是否运行，并检查运行记录目录。", None)}

        latest = runs[-1]
        alert = self._alert(latest)
        status, reason = _judge(latest, expected, alert)
        cause = _cause(runs)
        action = _action(cause["action"], cause["path"]) if cause else None
        if action is None and status != "healthy":
            action = _action("按运维手册第 1 节检查定时任务与日志。", None)
        return {
            **base,
            "status": status,
            "reason": reason,
            "sourcePath": self._relative(latest.path),
            "latestRun": {
                "runDate": latest.run_date.isoformat(),
                "recordedAt": latest.recorded_at.isoformat(),
                "completed": latest.completed,
                "stages": [{"id": stage, "label": label, "state": latest.states[stage], "raw": latest.raw[stage]}
                           for stage, label in STAGES],
            },
            "outage": _outage(runs),
            "cause": None if cause is None else {key: cause[key] for key in
                                                 ("code", "stage", "summary", "detail", "since", "runs", "blocking")},
            "panel": _panel(latest),
            "alert": alert,
            "nextAction": action,
        }

    def _alert(self, latest: PipelineRun) -> dict[str, Any] | None:
        """The healthcheck's alert file, unless a later run has superseded it."""
        path = self.settings.runtime_root / _PIPELINE / "ALERT.txt"
        try:
            lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            return {"writtenAt": None, "problems": [f"告警文件不可读：{type(exc).__name__}"],
                    "sourcePath": self._relative(path)}
        if written < latest.recorded_at:
            return None
        return {"writtenAt": written.isoformat(), "problems": lines[1:] or lines,
                "sourcePath": self._relative(path)}

    # -- datasets ---------------------------------------------------------

    def _dataset(self, spec: DatasetSpec, moment: datetime, sessions: list[date]) -> dict[str, Any]:
        covered: date | None = None
        source = self.settings.runtime_root / spec.paths[0]
        error = "产物不存在"
        for relative in spec.paths:
            path = self.settings.runtime_root / relative
            if not path.exists():
                continue
            try:
                found = _covered_through(path, spec.date_field)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                error = f"无法读取日期：{type(exc).__name__}"
                continue
            if covered is None or found > covered:
                covered, source = found, path
        due = _due_data_date(moment, sessions)
        behind = None if covered is None or due is None else sum(covered < day <= due for day in sessions)
        row = {
            "id": spec.id, "label": spec.label, "feeds": spec.feeds, "cadence": spec.cadence,
            "coveredThrough": covered.isoformat() if covered else None,
            "dueThrough": due.isoformat() if due and spec.cadence == "daily" else None,
            "sessionsBehind": behind,
            "sourcePath": self._relative(source),
        }
        if covered is None:
            return {**row, "status": "unknown", "detail": error}
        if spec.cadence == "snapshot":
            return {**row, "status": "snapshot", "detail": "认证快照，不日更"}
        if behind is None:
            return {**row, "status": "unknown", "detail": "交易日历不覆盖今天，无法判断应到日期"}
        if spec.cadence == "reference":
            return {**row, "status": "stale" if behind > _REFERENCE_MAX_SESSIONS else "current",
                    "detail": f"已有 {behind} 个交易日没有刷新" if behind else "已刷新"}
        return {**row, "status": "late" if behind else "current",
                "detail": f"落后 {behind} 个交易日" if behind else "覆盖到最近一次运行所需的日期"}

    # -- calendar and deadlines -------------------------------------------

    def _sessions(self) -> tuple[list[date], str | None]:
        path = self.settings.runtime_root / _CALENDAR
        try:
            frame = pl.read_parquet(path)
            if "is_open" in frame.columns:
                frame = frame.filter(pl.col("is_open"))
            return sorted({_as_date(value) for value in frame["trade_date"].to_list()}), None
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            return [], f"交易日历不可读：{type(exc).__name__}"

    def _calendar_deadline(self, moment: datetime, sessions: list[date], error: str | None) -> dict[str, Any]:
        today = moment.date()
        row = {
            "id": "trading_calendar",
            "label": "交易日历最后一天",
            "consequence": "之后行情补数拒绝运行，每日流水线停止。",
            "action": "用交易所休市公告延长日历。",
            "sourcePath": self._relative(self.settings.runtime_root / _CALENDAR),
        }
        if not sessions:
            return {**row, "status": "unknown", "date": None, "daysLeft": None, "sessionsLeft": None,
                    "consequence": error or "交易日历为空"}
        last = sessions[-1]
        left = sum(day > today for day in sessions)
        status = ("expired" if last < today else "urgent" if left <= _URGENT_SESSIONS
                  else "soon" if left <= _SOON_SESSIONS else "ok")
        return {**row, "status": status, "date": last.isoformat(),
                "daysLeft": (last - today).days, "sessionsLeft": left}

    def _relative(self, path: Path) -> str:
        return project_relative(self.settings, path)


def _judge(latest: PipelineRun, expected: date, alert: dict[str, Any] | None) -> tuple[str, str]:
    """failed > unknown > degraded > healthy, so nothing unmeasured reads as healthy."""
    if latest.run_date < expected:
        return "unknown", f"{expected.isoformat()} 没有运行记录，最后一次记录是 {latest.run_date.isoformat()}"
    if latest.unreadable:
        return "unknown", f"最新运行记录不可读（{latest.unreadable}）"
    labels = dict(STAGES)
    states = latest.states
    # Partly staged data that still produced orders and fills is a degradation;
    # anything short of ok in the producing stages is a failed run.
    producing = ("scoring", "orders", "fills")
    broken = [stage for stage, state in states.items()
              if state in {"failed", "blocked"} or (stage in producing and state == "partial")]
    if broken:
        return "failed", "、".join(labels[stage] for stage in broken) + "未完成"
    unknown = [stage for stage, state in states.items() if state == "unknown"]
    if unknown:
        return "unknown", "、".join(labels[stage] for stage in unknown) + "没有可识别的状态"
    degraded = [stage for stage, state in states.items() if state != "ok"]
    if degraded:
        return "degraded", "、".join(labels[stage] for stage in degraded) + "不完整"
    if alert:
        return "degraded", "健康检查在本次运行后仍有告警"
    return "healthy", "所有阶段都已完成"


def _outage(runs: list[PipelineRun]) -> dict[str, Any] | None:
    """The unbroken tail of runs that did not produce both orders and fills."""
    tail: list[PipelineRun] = []
    for run in reversed(runs):
        if run.completed:
            break
        tail.append(run)
    if not tail:
        return None
    return {
        "since": tail[-1].run_date.isoformat(),
        "runs": len(tail),
        "unreadableRuns": sum(run.unreadable is not None for run in tail),
        "lastCompletedRun": runs[-len(tail) - 1].run_date.isoformat() if len(tail) < len(runs) else None,
    }


def _signature(run: PipelineRun) -> tuple[str, str] | None:
    if run.error_stage is None:
        return None
    return run.error_stage, re.sub(r"\d+", "#", run.error or "")[:160]


def _cause(runs: list[PipelineRun]) -> dict[str, Any] | None:
    latest = runs[-1]
    signature = _signature(latest)
    if signature is None:
        return None
    first, count = latest, 0
    for run in reversed(runs):
        if _signature(run) != signature:
            break
        first, count = run, count + 1
    known = next((entry for entry in _CAUSES if re.search(entry[0], latest.error or "")), None)
    code, summary, action, path = known[1:] if known else (
        "unclassified", "原因没有归类，请看下面的原始错误。", "查看当日日志并定位原因。", None)
    return {
        "code": code, "stage": latest.error_stage, "summary": summary,
        "detail": latest.error or "记录里没有错误文字",
        "since": first.run_date.isoformat(), "runs": count,
        "blocking": list(latest.blocking), "action": action, "path": path,
    }


def _panel(latest: PipelineRun) -> dict[str, Any]:
    return {
        "state": latest.states["panel"],
        "window": list(latest.panel_window) if latest.panel_window else None,
        "problems": [_panel_problem(text) for text in latest.panel_problems],
    }


def _panel_problem(text: str) -> dict[str, str]:
    for pattern, wording in _PANEL_PROBLEMS:
        match = re.search(pattern, text)
        if match:
            values = [f"{int(value):,}" if value.isdigit() else value for value in match.groups()]
            return {"text": wording.format(*values), "raw": text}
    return {"text": text, "raw": text}


def _action(text: str, path: str | None) -> dict[str, Any]:
    return {"text": text, "path": path}


def _expected_run(moment: datetime, sessions: list[date]) -> date:
    """The last session whose run should already have been judged by the healthcheck."""
    today = moment.date()
    judged_through = today if moment.time() >= RUN_JUDGED else today - timedelta(days=1)
    if sessions and sessions[-1] >= today:
        past = [day for day in sessions if day <= judged_through]
        if past:
            return past[-1]
    # No usable calendar: the cron entry fires every weekday.
    while judged_through.weekday() >= 5:
        judged_through -= timedelta(days=1)
    return judged_through


def _due_data_date(moment: datetime, sessions: list[date]) -> date | None:
    """The session whose data the most recent scheduled run needed (T-1 cadence)."""
    today = moment.date()
    if not sessions or sessions[-1] < today:
        return None
    started = [day for day in sessions if day < today or (day == today and moment.time() >= RUN_START)]
    return started[-2] if len(started) > 1 else None


def _covered_through(path: Path, date_field: str) -> date:
    if path.suffix == ".json":
        value: Any = json.loads(path.read_text(encoding="utf-8"))
        for key in date_field.split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return _as_date(value)
    metadata = pq.ParquetFile(path).metadata
    column = metadata.schema.names.index(date_field)
    latest: date | None = None
    for group in range(metadata.num_row_groups):
        statistics = metadata.row_group(group).column(column).statistics
        if statistics is None or not statistics.has_min_max:
            raise ValueError("parquet has no date statistics")
        value = _as_date(statistics.max)
        latest = value if latest is None or value > latest else latest
    if latest is None:
        raise ValueError("parquet has no rows")
    return latest


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        # A timezone-aware stamp is read on the China calendar like every session.
        return (value.astimezone(CHINA) if value.tzinfo else value).date()
    if isinstance(value, date):
        return value
    text = str(value)
    if re.fullmatch(r"\d{8}", text):
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return _as_date(datetime.fromisoformat(text))
