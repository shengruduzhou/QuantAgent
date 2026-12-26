"""Evidence behind a go-live decision: the blind paper test and the research dataset.

Only records that are kept current are shown. One-off audits (provider matrices,
branch lineage, capability probes) stay on disk: an old verdict is not today's
state. Existence- and gate-level fields only; a missing or unreadable record is
``unknown``, and a field the record lacks is None, never 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from quantagent.safety.readiness_tiers import FULL_UNIVERSE_RESEARCH_READY
from services.quant_api.adapters.pipeline_runs import STAGES, Healthcheck, PipelineRun, PipelineRunReader, read_healthcheck
from services.quant_api.adapters.standing import REGISTER
from services.quant_api.adapters.trading_calendar import read_sessions
from services.quant_api.adapters.utils import in_words
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, project_relative
from services.quant_api.services.market_day import MarketDayService
from services.quant_api.services.schedule import next_start

CHINA = ZoneInfo("Asia/Shanghai")
_BLIND = Path("paper/fresh_blind")
_REGISTRY = _BLIND / "shadow_day_registry.json"
_CERTIFICATE = _BLIND / "shadow_test_certificate.json"
_HEALTH = _BLIND / "health.json"
_EVALS = Path("configs/preregistered_evals.json")
_FIRST_DAY = Path("reports/h028/fresh_first_read_eligibility.json")
#: First day of the blinded window (scripts/fresh_blind_status.py).
BLIND_START = "2026-05-19"

#: Who takes the next step: a scheduled job, the agents, or the owner.
AUTOMATIC, AGENTS, OWNER = "自动", "Claude", "你"


@dataclass(frozen=True)
class Condition:
    """One registered condition of the first read."""

    id: str
    label: str
    #: (pattern, wording) of what scripts/fresh_blind_status.py::first_read_refusals says while it does not hold.
    refusals: tuple[tuple[str, str], ...]
    #: Who has to do what while it does not hold.
    who: str
    todo: str


CONDITIONS: tuple[Condition, ...] = (
    Condition("date", "到了登记的最早日期", (
        (r"^the first eligible date is unknown", "没有登记日期"),
        (r"^the first eligible date is (\S+)", "登记的日期是 {0}")), AUTOMATIC, "等到登记的日期。"),
    Condition("sessions", "窗口里有足够的交易日", ((r"^the panel holds (\d+) of (\d+) sessions", "只有 {0} 个，要求 {1} 个"),),
              AUTOMATIC, "每个交易日增加一个。"),
    Condition("panel", "窗口内的行情和 ST 证据完整", ((r"^the panel integrity of the last run is", "最近一次运行时还不完整"),),
              AGENTS, "补齐行情和 ST 证据。补不齐时，要由你在看到任何业绩之前决定是否登记例外。"),
    Condition("decisions", "每天选股的三个候选策略都有结果", ((r"^no decisions of (.+) in the last run", "最近一次运行没有 {0} 的结果"),),
              AUTOMATIC, "每个工作日 15:30（北京时间）选股。没有结果时，原因写在首页的每日流水线里。"),
    Condition("last_run", "最近 4 天内运行过", (
        (r"^the last run was never", "还没有任何一次运行"),
        (r"^the last run was (\S+)", "最近一次是 {0}，已经太旧")), AUTOMATIC, "每个工作日 15:30（北京时间）运行。没有运行时，原因写在首页的每日流水线里。"),
    # S4 is computed in one batch at the first read (H-030 Track F2); the page names it by its place in the list.
    Condition("s4_current", "第四个候选策略在最近一次运行之后算过一遍", ((r"^S4 was not replayed", "还没有算"),),
              AGENTS, "揭盲之前，在最近一次运行之后重算一遍，约 4 分钟。"),
    Condition("s4_ready", "第四个候选策略可以算出来", ((r"^S4 cannot be replayed", "还不能"),),
              AGENTS, "把盈利能力数据续到最近一个打分日，并核对有没有更正（约 80 分钟），再重算一遍。做不到时，要由你在看到任何业绩之前决定。"),
    Condition("s4_delisting", "计算第四个候选策略时排除了退市整理期的股票", ((r"^the replay of S4 does not exclude", "还没有排除"),),
              AGENTS, "用已经带上这条规则的程序重算一遍。"),
    Condition("frozen", "冻结的预测文件没有被改动", ((r"^frozen predictions missing or changed", "文件缺失，或者被改动过"),),
              AGENTS, "从归档里找回原文件并核对哈希。找不回来就不能揭盲。"),
    Condition("segments", "每天的分数只用到那一天为止有过行情的股票", (
        (r"^unknown sessions have no scores", "读不到分数文件"),
        (r"^(\d+) sessions have no scores made by segments", "还有 {0} 个交易日没有这样打的分数")),
              AGENTS, "揭盲之前把整个窗口分段重新打一遍分，约 40 分钟。"),
    Condition("rescore", "行情改动之后已经重新打过分", ((r"^a rescore of the whole window is due", "还没有"),),
              AUTOMATIC, "下一次每日运行会重新打整个窗口的分，约 40 分钟。一直没有成功时，原因写在首页的每日流水线里。"),
    Condition("ledger", "每日记录没有被改动", ((r"^the ledger chain is broken", "记录的哈希链断开"),),
              AGENTS, "查清哪一条被改动过。查清之前不能揭盲。"),
    Condition("access", "没有登记过提前揭盲", (
        (r"^(\d+) ledger records are not daily runs", "有 {0} 条不是每日运行的记录，结果可能已经被看过"),),
              OWNER, "决定这次盲测还算不算数。看过的结果不能当作没有看过。"),
    Condition("evaluations", "登记在案的评估都没有碰过盲测窗口", (
        (r"^logged evaluations .* unknown$", "评估登记读不到"),
        (r"^logged evaluations .* (\d+)$", "有 {0} 次可能碰过")), AGENTS, "逐次核对这些评估有没有读到盲测窗口。"),
    Condition("st_backup", "深市 ST 后备数据都已核对", ((r"^(\d+) rows of the Shenzhen ST backup", "还有 {0} 行没有与深交所登记核对"),),
              AUTOMATIC, "深交所的登记恢复后逐行核对。"),
)

#: The work is done and waits for the answer to a question of configs/register.json.
_ASKED = "更正已经备好。你在和 Claude 的对话里对首页“等你决定”中的这个问题回答“同意”之后，才会应用。"

#: Why a day did not count (scripts/shadow_day_registry.py).
_DAY_REASONS: tuple[tuple[str, str], ...] = (
    (r"^data_status=", "行情没有更新"),
    (r"^stale_panel_sessions_behind=(\d+)", "行情落后 {0} 个交易日"),
    (r"^stale_panel_lag=(\d+)d", "行情落后 {0} 个自然日"),
    (r"^partial_cross_section_ratio=", "当天只有一部分股票的行情"),
    (r"^partial_intraday_bars", "行情在收盘之前就抓了"),
    (r"^prediction_status=", "没有打分"),
    (r"^order_status=", "没有下单"),
    (r"^fill_status=", "没有模拟成交"),
    (r"^no_health_record", "没有健康记录"),
    (r"^ledger_chain_invalid", "账本哈希链断开"),
    (r"^unblind_or_decrypt_access_detected", "登记过提前揭盲"),
    (r"^schema_hash_drift", "行情表的字段和别的日子不同"),
)
#: What only follows from another reason; it is said when it stands alone.
_DAY_TRACES: tuple[tuple[str, str], ...] = (
    (r"^failed_job_count=(\d+)", "有 {0} 步没有成功"),
    (r"^(?:no_schema_hash|missing_(?:weights_hashes|order_files|fill_files|encrypted_files))", "缺少当天该有的记录文件"),
)

# The records are performance-free by construction; this stops a later change to
# one of them from reaching the UI. Word boundaries keep "unavailable" legal.
_PERFORMANCE = re.compile(r"\b(nav|sharpe|cagr|drawdown|return_pct|pnl|calmar|sortino)\b")


class PerformanceLeakError(RuntimeError):
    """Raised if a governance payload would expose candidate performance."""


class GovernanceService:
    def __init__(self, settings: ApiSettings, market_day: MarketDayService | None = None,
                 runs: PipelineRunReader | None = None) -> None:
        self.settings = settings
        self.market_day = market_day
        self.runtime = settings.runtime_root
        self.runs = runs or PipelineRunReader(self.runtime / _BLIND / "daily")

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        payload = {
            "blindTest": self._blind_test(now or datetime.now(timezone.utc)),
            "dataset": self._dataset(),
        }
        leak = _PERFORMANCE.search(json.dumps(payload).lower())
        if leak:
            raise PerformanceLeakError(f"governance payload leaked performance field: {leak.group(1)}")
        return payload

    def _blind_test(self, now: datetime) -> dict[str, Any]:
        path = self.runtime / _REGISTRY
        source = project_relative(self.settings, path)
        record = _read(path)
        if record is None:
            return {"status": "unknown", "reason": "有效交易日登记缺失或读不出来", "sourcePath": source}
        recorded_at = _host_time(record.get("generated"))
        accesses = record.get("unblind_or_nonroutine_accesses")
        # A ledger line nobody can read may have been the record of an early unblinding.
        unreadable = [row for row in accesses if isinstance(row, dict) and row.get("kind") == "unreadable_ledger_line"] \
            if isinstance(accesses, list) else None
        runs = self._runs(now)
        latest = runs[-1] if runs else None
        days, (sessions, _) = record.get("days"), read_sessions(self.runtime)
        return {
            "status": "ready",
            "recordedAt": recorded_at.isoformat() if recorded_at else None,
            # What the pipeline did after the registry was written is not in it yet.
            "laterRun": latest.run_date.isoformat() if latest and recorded_at and latest.recorded_at > recorded_at else None,
            "certificate": self._certificate(record),
            "validDays": record.get("valid_shadow_days"),
            "requiredDays": record.get("required_days"),
            "recordedSessions": _sessions_among(days, sessions),
            "lastValidDate": max(record.get("valid_dates") or [None], default=None),
            "ledgerChainValid": record.get("ledger_chain_valid"),
            "ledgerRecords": record.get("ledger_records_total"),
            "scoringCertificatePasses": record.get("fidelity_certificate_passes"),
            "nonRoutineAccesses": None if unreadable is None else len(accesses) - len(unreadable),
            "possibleAccesses": _count(unreadable),
            "lastFailedDay": _failed_day(days, runs),
            "firstRead": self._first_read(record, latest, now),
            "sourcePath": source,
        }

    def _runs(self, now: datetime) -> list[PipelineRun]:
        try:
            return self.runs.runs(now.astimezone(CHINA))
        except OSError:
            return []

    def _first_read(self, registry: dict[str, Any], latest: PipelineRun | None, now: datetime) -> dict[str, Any]:
        """Every registered condition: met, unmet or unknown, with what was measured, who goes on and what comes next."""
        rules = (_read(self.settings.project_root / _EVALS) or {}).get("first_read_eligibility") or {}
        needed = rules.get("min_fresh_trading_days")
        sessions = self.market_day.sessions_since(BLIND_START) if self.market_day else None
        health = read_healthcheck(self.runtime / _HEALTH, now)
        refusals = None if health.status == "unknown" else health.first_read_refusals
        measured = self._measured(registry, latest, health, now)
        if needed is not None and sessions is not None:
            measured["sessions"] = sessions >= needed, f"有 {sessions} 个，要求 {needed} 个"
        no_answer = health.reason if health.status == "unknown" else "健康检查还没有核对过这一项"
        next_check = f"最早 {next_start('health_check', now):%Y-%m-%d %H:%M}（北京时间）核对。"
        # What is known to keep a condition from holding stands in the register before any program finds it.
        register = _read(self.settings.project_root / REGISTER) or {}
        blocked = {row["blocks"]: row for row in register.get("deviations") or [] if row.get("blocks")}
        asked = {row["id"] for row in register.get("decisions") or [] if not row.get("answered")}
        rows, answered = [], set()
        for condition in CONDITIONS:
            refused = next((row for text in refusals or () if (row := in_words(text, condition.refusals))["text"] != text), None)
            holds, value = measured.get(condition.id, (None, None))
            known = blocked.get(condition.id)
            if refused:
                answered.add(refused["raw"])
            if known:
                state, value = "unmet", f"{known['title']}（{known['id']}）"
            elif refused:
                state, value = "unmet", refused["text"]
            elif holds is None and refusals is None:
                state, value = "unknown", value or no_answer
            else:
                state = "unmet" if holds is False else "met"
            who, todo = {"unmet": (condition.who, condition.todo), "unknown": (AUTOMATIC, next_check), "met": (None, None)}[state]
            if known and known.get("decision") in asked:
                who, todo = OWNER, _ASKED
            rows.append({"id": condition.id, "label": condition.label, "state": state, "value": value,
                         "who": who, "todo": todo, "raw": refused["raw"] if refused else None})
        # A condition added to the script later has no words here yet; it still counts.
        rows += [{"id": text, "label": text, "state": "unmet", "value": None, "who": None, "todo": None, "raw": text}
                 for text in refusals or () if text not in answered]
        return {"requiredSessions": needed, "sessions": sessions, "since": BLIND_START, "conditions": rows,
                "checkedAt": health.generated_at.isoformat() if health.generated_at else None, "sourcePath": _EVALS.as_posix()}

    def _measured(self, registry: dict[str, Any], latest: PipelineRun | None, health: Healthcheck,
                  now: datetime) -> dict[str, tuple[bool | None, str | None]]:
        """What this service can see for itself, whether or not the health record lists the conditions."""
        found: dict[str, tuple[bool | None, str | None]] = {}
        today = now.astimezone(CHINA).date()
        first = (_read(self.runtime / _FIRST_DAY) or {}).get("first_eligible_unblinding_date")
        if isinstance(first, str) and first:
            found["date"] = first <= today.isoformat(), f"登记的日期是 {first}"
        if latest is not None:
            day, panel, orders = latest.run_date, latest.states["panel"], latest.states["orders"]
            found["last_run"] = today - day <= timedelta(days=4), f"最近一次是 {day.isoformat()}"
            if panel != "unknown":
                found["panel"] = panel == "ok", f"{day.isoformat()} 运行时完整" if panel == "ok" else f"{day.isoformat()} 运行时还不完整"
            if orders != "unknown":
                found["decisions"] = orders == "ok", f"{day.isoformat()} 的运行都有" if orders == "ok" else f"{day.isoformat()} 的运行不全"
        chain = next((row["state"] for row in health.checks if row["id"] == "ledger_chain"), None)
        written = str(registry.get("generated"))[:10]
        if health.status != "unknown" and chain is not None:
            found["ledger"] = chain == "ok", f"{health.generated_at.astimezone(CHINA).date().isoformat()} 检查过"
        elif isinstance(registry.get("ledger_chain_valid"), bool):
            found["ledger"] = registry["ledger_chain_valid"], f"{written} 检查过"
        accesses = registry.get("unblind_or_nonroutine_accesses")
        if isinstance(accesses, list):
            found["access"] = not accesses, f"截至 {written} 登记了 {len(accesses)} 次"
        return found

    def _certificate(self, registry: dict[str, Any]) -> dict[str, Any]:
        """The certificate's own decision. That the file exists decides nothing."""
        path = self.runtime / _CERTIFICATE
        certificate = _read(path)
        decision = (certificate or {}).get("decision")
        reason = None
        if certificate is None:
            reason = "证书缺失或读不出来"
        elif not isinstance(decision, str) or not decision:
            reason = "证书没有写结论"
        elif str(certificate.get("generated")) < str(registry.get("generated")):
            # One run writes the registry first, then the certificate.
            reason = "证书早于最近一次登记"
        return {"decision": None if reason else decision, "reason": reason, "dates": (certificate or {}).get("dates"),
                "sourcePath": project_relative(self.settings, path)}

    def _dataset(self) -> dict[str, Any]:
        path = self.runtime / CERTIFIED_DATASET / "quality_certificate.json"
        source = project_relative(self.settings, path)
        certificate = _read(path)
        checks = ((certificate or {}).get("quality") or {}).get("checks")
        if certificate is None or not isinstance(checks, list) or not checks:
            return {"status": "unknown", "reason": "认证数据集没有质量证书，或证书读不出来", "sourcePath": source}
        manifest = _read(path.with_name("manifest.json")) or {}
        coverage = manifest.get("st_coverage_basis") or {}
        return {
            "status": "ready",
            "certificate": certificate.get("certificate"),
            "generatedAt": certificate.get("generated"),
            "rows": certificate.get("rows"),
            "symbols": certificate.get("symbols"),
            "dateRange": certificate.get("date_range"),
            "checks": len(checks),
            "failedChecks": [check.get("check") for check in checks if check.get("verdict") != "PASS"],
            "trainingPermitted": certificate.get("granted") is True,
            "researchClaimsPermitted": certificate.get("granted") is True
            and certificate.get("certificate") == FULL_UNIVERSE_RESEARCH_READY,
            "stUncoveredExchanges": coverage.get("uncovered"),
            "sourcePath": source,
        }


def _failed_day(days: object, runs: list[PipelineRun]) -> dict[str, Any] | None:
    """The last recorded day when it did not count, with the reasons in words.

    The registry may say no more than that a step failed; the record of that day's run names the step.
    """
    last = days[-1] if isinstance(days, list) and days and isinstance(days[-1], dict) else {}
    if last.get("valid_shadow_day") is not False:
        return None
    codes = [code for code in str(last.get("invalid_reason") or "").split(";") if code]
    known = _in_words(codes, _DAY_REASONS)
    if not known:
        run = next((run for run in runs if run.run_date.isoformat() == last.get("trade_date")), None)
        steps = [label for stage, label in STAGES if run and run.states[stage] in {"failed", "partial", "incomplete"}]
        steps += run.other_failures if run else ()
        known = [f"有 {len(steps)} 步没有成功：{'、'.join(steps)}"] if steps else _in_words(codes, _DAY_TRACES)
    return {"date": last.get("trade_date"), "reason": "，".join(known) or ("登记的原因没有归类" if codes else "登记没有写原因")}


def _in_words(codes: list[str], wordings: tuple[tuple[str, str], ...]) -> list[str]:
    """What the wordings know, once each; a code without words is dropped and never shown."""
    told = (in_words(code, wordings) for code in codes)
    return list(dict.fromkeys(reason["text"] for reason in told if reason["text"] != reason["raw"]))


def _read(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _host_time(value: object) -> datetime | None:
    """The producer writes this host's local time without an offset; add it."""
    try:
        return datetime.fromisoformat(str(value)).astimezone()
    except ValueError:
        return None


def _sessions_among(days: object, sessions: list[date]) -> int | None:
    """The registry has a row for every weekday; holidays are not days of the test."""
    if not isinstance(days, list) or not sessions:
        return None
    trading = {day.isoformat() for day in sessions}
    return sum(isinstance(row, dict) and row.get("trade_date") in trading for row in days)


def _count(rows: object) -> int | None:
    return len(rows) if isinstance(rows, list) else None
