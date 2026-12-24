"""Evidence behind a go-live decision: the blind paper test and the research dataset.

Only records that are kept current are shown. One-off audits (provider matrices,
branch lineage, capability probes) stay on disk: an old verdict is not today's
state. Existence- and gate-level fields only; a missing or unreadable record is
``unknown``, and a field the record lacks is None, never 0.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from quantagent.safety.readiness_tiers import FULL_UNIVERSE_RESEARCH_READY
from services.quant_api.adapters.pipeline_runs import read_healthcheck
from services.quant_api.adapters.utils import in_words
from services.quant_api.config import CERTIFIED_DATASET, ApiSettings, project_relative
from services.quant_api.services.market_day import MarketDayService

_REGISTRY = Path("paper/fresh_blind/shadow_day_registry.json")
_CERTIFICATE = Path("paper/fresh_blind/shadow_test_certificate.json")
_HEALTH = Path("paper/fresh_blind/health.json")
_EVALS = Path("configs/preregistered_evals.json")
#: First day of the blinded window (scripts/fresh_blind_status.py).
BLIND_START = "2026-05-19"

#: What scripts/fresh_blind_status.py::first_read_refusals may say, in the reader's words.
_REFUSALS: tuple[tuple[str, str], ...] = (
    (r"^the first eligible date is unknown", "不知道登记的最早可读日期"),
    (r"^the first eligible date is (\S+)", "登记的最早可读日期是 {0}"),
    (r"^the panel holds (\d+) of (\d+) sessions", "窗口里只有 {0} 个交易日，要求 {1} 个"),
    (r"^the panel integrity of the last run is", "最近一次运行时，窗口内的数据还不完整"),
    (r"^no decisions of (.+) in the last run", "最近一次运行没有 {0} 的选股结果"),
    (r"^the last run was never", "还没有任何一次运行"),
    (r"^the last run was (\S+)", "最近一次运行是 {0}，已经太旧"),
    (r"^S4 was not replayed", "最近一次运行之后，S4 还没有重放"),
    (r"^S4 cannot be replayed", "S4 还不能重放"),
    (r"^the replay of S4 does not exclude", "S4 的重放没有排除退市整理期股票"),
    (r"^frozen predictions missing or changed", "冻结的预测文件缺失，或者被改动过"),
    (r"^the ledger chain is broken", "账本哈希链断开"),
    (r"^(\d+) ledger records are not daily runs", "账本里有 {0} 条不是每日运行的记录，结果可能已经被看过"),
    (r"^logged evaluations .* unknown$", "评估登记读不到，不知道盲测窗口有没有被看过"),
    (r"^logged evaluations .* (\d+)$", "有 {0} 次登记在案的评估可能碰过盲测窗口"),
    (r"^(\d+) rows of the Shenzhen ST backup", "还有 {0} 行深市 ST 后备数据没有与深交所登记核对"),
)

#: Why a day did not count (scripts/shadow_day_registry.py). A code that only repeats another is left out.
_DAY_REASONS: tuple[tuple[str, str], ...] = (
    (r"^data_status=", "行情没有更新"),
    (r"^stale_panel_sessions_behind=(\d+)", "行情落后 {0} 个交易日"),
    (r"^prediction_status=", "没有打分"),
    (r"^order_status=", "没有下单"),
    (r"^fill_status=", "没有模拟成交"),
    (r"^no_health_record", "没有健康记录"),
    (r"^ledger_chain_invalid", "账本哈希链断开"),
)

# The records are performance-free by construction; this stops a later change to
# one of them from reaching the UI. Word boundaries keep "unavailable" legal.
_PERFORMANCE = re.compile(r"\b(nav|sharpe|cagr|drawdown|return_pct|pnl|calmar|sortino)\b")


class PerformanceLeakError(RuntimeError):
    """Raised if a governance payload would expose candidate performance."""


class GovernanceService:
    def __init__(self, settings: ApiSettings, market_day: MarketDayService | None = None) -> None:
        self.settings = settings
        self.market_day = market_day
        self.runtime = settings.runtime_root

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
        health = read_healthcheck(self.runtime / _HEALTH, now)
        refusals = None if health.status == "unknown" else health.first_read_refusals
        rules = (_read(self.settings.project_root / _EVALS) or {}).get("first_read_eligibility") or {}
        accesses = record.get("unblind_or_nonroutine_accesses")
        # A ledger line nobody can read may have been the record of an early unblinding.
        unreadable = [row for row in accesses if isinstance(row, dict) and row.get("kind") == "unreadable_ledger_line"] \
            if isinstance(accesses, list) else None
        return {
            "status": "ready",
            "recordedAt": _host_time(record.get("generated")),
            "certificate": self._certificate(record),
            "validDays": record.get("valid_shadow_days"),
            "requiredDays": record.get("required_days"),
            "recordedDays": _count(record.get("days")),
            "lastValidDate": max(record.get("valid_dates") or [None], default=None),
            "ledgerChainValid": record.get("ledger_chain_valid"),
            "ledgerRecords": record.get("ledger_records_total"),
            "scoringCertificatePasses": record.get("fidelity_certificate_passes"),
            "nonRoutineAccesses": None if unreadable is None else len(accesses) - len(unreadable),
            "possibleAccesses": _count(unreadable),
            "lastFailedDay": _failed_day(record.get("days")),
            "firstRead": {"requiredSessions": rules.get("min_fresh_trading_days"),
                          "sessions": self.market_day.sessions_since(BLIND_START) if self.market_day else None, "since": BLIND_START,
                          "refusals": None if refusals is None else [in_words(text, _REFUSALS) for text in refusals],
                          "checkedAt": health.generated_at.isoformat() if health.generated_at else None,
                          "sourcePath": _EVALS.as_posix()},
            "sourcePath": source,
        }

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


def _failed_day(days: object) -> dict[str, Any] | None:
    """The last recorded day when it did not count, with the reasons in words."""
    last = days[-1] if isinstance(days, list) and days and isinstance(days[-1], dict) else {}
    if last.get("valid_shadow_day") is not False:
        return None
    told = [in_words(code, _DAY_REASONS) for code in str(last.get("invalid_reason") or "").split(";") if code]
    known = [reason["text"] for reason in told if reason["text"] != reason["raw"]]
    return {"date": last.get("trade_date"), "reason": "，".join(known) or "原因没有归类"}


def _read(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _host_time(value: object) -> str | None:
    """The producer writes this host's local time without an offset; add it."""
    try:
        return datetime.fromisoformat(str(value)).astimezone().isoformat()
    except ValueError:
        return None


def _count(rows: object) -> int | None:
    return len(rows) if isinstance(rows, list) else None
