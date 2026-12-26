"""The ATLAS decision council: role-scoped structural review of research runs.

The council is not a chat layer and it does not generate prose. Each agent owns
one domain, reads only structured evidence (artifact fields, counts, hashes),
and returns a verdict plus the evidence it used. An agent may only block inside
its own veto scope, which keeps a data-quality objection from silently vetoing a
portfolio decision.

Three rules make the council trustworthy rather than decorative:

1. **A verdict always names its evidence.** Every finding carries the fields it
   was computed from, so an operator can check the reasoning rather than trust
   the badge.
2. **Absence of evidence is not a pass.** A check whose inputs are missing
   returns ``unknown``, never ``pass``. Research may continue, but ``unknown``
   blocks promotion clearance until the evidence exists.
3. **Overrides are recorded, not hidden.** A human can overrule any agent, but
   the override is appended to a durable log with author, timestamp, and the
   verdict it replaced. Nothing in this module can delete that log.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from services.quant_api.adapters.fusion import EQUAL_WEIGHT, round_trip_cost_bps
from services.quant_api.adapters.utils import minus

Verdict = Literal["pass", "warn", "blocked", "unknown"]

COUNCIL_PROTOCOL_VERSION = 2
COUNCIL_PROTOCOL_EFFECTIVE_AT = "2026-08-27"

# Ordered: the council is read top to bottom, data first and governance last.
# ``domain`` names what the checks below read, ``vetoScope`` what they can block, and nothing else: the page shows both.
COUNCIL_ROLES: tuple[dict[str, Any], ...] = (
    {
        "id": "data_acquisition",
        "label": "输入文件",
        "domain": "输入文件是否存在、有内容，声明的方案是否都有记录",
        "vetoScope": "数据来源",
        "veto": True,
        "phase": "data_admission",
        "introducedInProtocol": 2,
    },
    {
        "id": "data_quality",
        "label": "数据质量",
        "domain": "数据在决策时是否可见，有没有合成数据，样本够不够，基准是不是指数",
        "vetoScope": "数据不可信时，后面的全部结论",
        "veto": True,
        "phase": "data_admission",
        "introducedInProtocol": 1,
    },
    {
        "id": "microstructure",
        "label": "市场微观结构",
        "domain": "数据频率和交易时点，日内结论是否成立",
        "vetoScope": "日内结论（只限因子融合）",
        "veto": True,
        "phase": "data_admission",
        "introducedInProtocol": 2,
    },
    {
        "id": "factor_integrity",
        "label": "因子完整性",
        "domain": "结论是否靠单一因子，融合有没有增量",
        "vetoScope": "因子入池",
        "veto": True,
        "phase": "research_validation",
        "introducedInProtocol": 1,
    },
    {
        "id": "model_validation",
        "label": "模型验证",
        "domain": "折数够不够，训练段和测试段是否分开，行情不利时是否达标",
        "vetoScope": "模型与权重晋级",
        "veto": True,
        "phase": "research_validation",
        "introducedInProtocol": 1,
    },
    {
        "id": "fusion_search",
        "label": "搜索统计",
        "domain": "试验次数、过拟合概率、校正后的显著性",
        "vetoScope": "融合候选晋级",
        "veto": True,
        "phase": "research_validation",
        "introducedInProtocol": 1,
    },
    {
        "id": "portfolio_risk",
        "label": "组合风险",
        "domain": "最大回撤和换手",
        "vetoScope": "目标权重发布",
        "veto": True,
        "phase": "portfolio_delivery",
        "introducedInProtocol": 1,
    },
    {
        "id": "execution_realism",
        "label": "执行可实现性",
        "domain": "交易成本，多少委托被 T+1、涨跌停、停牌、整手或成交量上限拦下",
        "vetoScope": "回测收益能否实现（只限因子融合）",
        "veto": True,
        "phase": "portfolio_delivery",
        "introducedInProtocol": 1,
    },
    {
        "id": "challenger",
        "label": "独立挑战者",
        "domain": "有没有随机对照、单因子基准和落选方案，选中的是不是对照",
        "vetoScope": "没有对照的候选晋级",
        "veto": True,
        "phase": "independent_decision",
        "introducedInProtocol": 2,
    },
    {
        "id": "compliance",
        "label": "合规与模型风险",
        "domain": "研究和实盘的边界，有没有越权声明",
        "vetoScope": "越权或实盘声明",
        "veto": True,
        "phase": "independent_decision",
        "introducedInProtocol": 2,
    },
    {
        "id": "governance",
        "label": "决策主席",
        "domain": "汇总前面的裁决，决定能否交人工复核",
        "vetoScope": "晋级结论和任何实盘意图",
        "veto": True,
        "phase": "independent_decision",
        "introducedInProtocol": 1,
    },
)

ROLE_IDS = tuple(role["id"] for role in COUNCIL_ROLES)
_ROLE_LABELS = {role["id"]: role["label"] for role in COUNCIL_ROLES}


@dataclass(frozen=True)
class CouncilThresholds:
    """Promotion bars. Operator-visible, and every one of them is checked."""

    max_pbo: float = 0.25
    min_deflated_sharpe: float = 0.95
    max_spa_pvalue: float = 0.05
    min_observations: int = 60
    min_folds: int = 3
    max_drawdown: float = 0.25
    max_turnover: float = 1.00
    min_transaction_cost_bps: float = 1.0
    min_factor_count: int = 2

    def as_dict(self) -> dict[str, float | int]:
        return {
            "maxPbo": self.max_pbo,
            "minDeflatedSharpe": self.min_deflated_sharpe,
            "maxSpaPValue": self.max_spa_pvalue,
            "minObservations": self.min_observations,
            "minFolds": self.min_folds,
            "maxDrawdown": self.max_drawdown,
            "maxTurnover": self.max_turnover,
            "minTransactionCostBps": self.min_transaction_cost_bps,
            "minFactorCount": self.min_factor_count,
        }


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _policy_fingerprint(thresholds: CouncilThresholds) -> str:
    return _canonical_hash({
        "protocolVersion": COUNCIL_PROTOCOL_VERSION,
        "roles": COUNCIL_ROLES,
        "thresholds": thresholds.as_dict(),
    })


COUNCIL_POLICY_FINGERPRINT = _policy_fingerprint(CouncilThresholds())


def _finding(
    role_id: str,
    verdict: Verdict,
    headline: str,
    detail: str,
    evidence: dict[str, Any],
    next_action: str,
) -> dict[str, Any]:
    finding = {
        "roleId": role_id,
        "verdict": verdict,
        "headline": headline,
        "detail": minus(detail),
        "evidence": evidence,
        "nextAction": next_action,
    }
    finding["findingHash"] = _canonical_hash(finding)
    return finding


class CouncilService:
    """Assembles council reviews and owns the override audit log."""

    def __init__(self, settings, fusion_adapter, *, thresholds: CouncilThresholds | None = None) -> None:
        self.settings = settings
        self.fusion = fusion_adapter
        self.thresholds = thresholds or CouncilThresholds()
        self._log_path = Path(settings.jobs_root) / "council_overrides.jsonl"

    @property
    def policy_fingerprint(self) -> str:
        return _policy_fingerprint(self.thresholds)

    def _protocol_envelope(self) -> dict[str, Any]:
        return {
            "protocolVersion": COUNCIL_PROTOCOL_VERSION,
            "policyFingerprint": self.policy_fingerprint,
            "protocolEffectiveAt": COUNCIL_PROTOCOL_EFFECTIVE_AT,
        }

    def _apply_overrides(
        self,
        *,
        findings: list[dict[str, Any]],
        records: list[dict[str, Any]],
        subject_content_hash: str,
        candidate_id: str | None,
    ) -> list[dict[str, Any]]:
        """Classify every audit row and apply only an exact v2 scope match.

        Historical rows remain visible, but a change to the candidate, artifact,
        role finding, thresholds, or protocol makes them stale. This prevents an
        override written for candidate A (or yesterday's bytes) from clearing a
        different decision merely because the run id is unchanged.
        """
        by_role = {item["roleId"]: item for item in findings}
        annotated: list[dict[str, Any]] = []
        for source in records:
            record = dict(source)
            status = "effective"
            if record.get("protocolVersion") != COUNCIL_PROTOCOL_VERSION:
                status = "historical_protocol"
            elif record.get("policyFingerprint") != self.policy_fingerprint:
                status = "stale_policy"
            elif record.get("subjectContentHash") != subject_content_hash:
                status = "stale_subject"
            elif record.get("candidateId") != candidate_id:
                status = "stale_candidate"
            else:
                finding = by_role.get(str(record.get("roleId")))
                if finding is None:
                    status = "stale_role"
                elif record.get("findingHash") != finding.get("findingHash"):
                    status = "stale_finding"
                elif record.get("originalVerdict") != finding.get("verdict"):
                    status = "stale_original_verdict"
                elif finding.get("verdict") == "unknown" and record.get("verdict") in {"pass", "warn"}:
                    status = "inadmissible_missing_evidence"
            record["scopeStatus"] = status
            record["effective"] = status == "effective"
            annotated.append(record)

        latest: dict[str, dict[str, Any]] = {}
        for record in sorted(annotated, key=lambda row: str(row.get("recordedAt") or "")):
            if record["effective"]:
                latest[str(record["roleId"])] = record
        for finding in findings:
            override = latest.get(finding["roleId"])
            if override:
                finding["override"] = {
                    "verdict": override["verdict"],
                    "reason": override["reason"],
                    "author": override["author"],
                    "recordedAt": override["recordedAt"],
                    "replacedVerdict": override["originalVerdict"],
                    "findingHash": override["findingHash"],
                }
        return annotated

    # ------------------------------------------------------------- roster --

    def roster(self) -> dict[str, Any]:
        return {
            **self._protocol_envelope(),
            "roles": [dict(role) for role in COUNCIL_ROLES],
            "thresholds": self.thresholds.as_dict(),
        }

    # ------------------------------------------------------------- review --

    def review_fusion_run(self, run_id: str, candidate_id: str | None = None) -> dict[str, Any]:
        """Review one fusion search, for one candidate: the asked one, else the search's own choice."""
        search = self.fusion.detail(run_id)
        candidates = search["candidates"]
        chosen = candidate_id or (search["preferred"] or {}).get("id")
        subject = next((item for item in candidates if str(item.get("id")) == chosen), None)
        if candidate_id and subject is None:
            raise KeyError(candidate_id)
        subject = subject or {}

        void = search["standingReasons"] if search["standing"] == "withdrawn" else None
        findings = [
            _run_void(role_id, void) if reads_numbers and void is not None else check(search, subject, self.thresholds)
            for role_id, check, reads_numbers in _SEARCH_CHECKS
        ]
        findings.append(_search_governance(search, subject, findings))
        subject_content_hash = _canonical_hash(search)
        overrides = self._apply_overrides(
            findings=findings,
            records=self.overrides(subject_type="fusion_run", subject_id=run_id),
            subject_content_hash=subject_content_hash,
            candidate_id=subject.get("id"),
        )

        return {
            **self._protocol_envelope(),
            "subject": {
                "type": "fusion_run",
                "id": run_id,
                "path": search["path"],
                "contentHash": subject_content_hash,
                "candidateId": subject.get("id"),
                "candidateLabel": subject.get("label"),
            },
            "roles": [dict(role) for role in COUNCIL_ROLES],
            "thresholds": self.thresholds.as_dict(),
            "findings": findings,
            "decision": _aggregate_decision(findings),
            "overrides": overrides,
        }

    def review_strategy_run(self, run_id: str, resolver, runs_service) -> dict[str, Any]:
        """Review one strategy-pipeline run from its own artifacts.

        Missing evidence yields ``unknown``, which never counts as clearance.
        For a withdrawn run the data role blocks with the reason, and no role
        vouches for a number that is void.
        """
        record = runs_service.run(run_id)
        if record is None:
            raise KeyError(run_id)
        result = resolver.resolve(record["outputDir"])

        void = list(result.get("standingReasons") or []) if result.get("standing") == "withdrawn" else None
        findings = [
            _run_void(role_id, void) if reads_numbers and void is not None else check(result, self.thresholds)
            for role_id, check, reads_numbers in _RUN_CHECKS
        ]
        findings.append(_run_governance(result, self.thresholds, findings))
        subject_content_hash = _canonical_hash({"record": record, "result": result})
        overrides = self._apply_overrides(
            findings=findings,
            records=self.overrides(subject_type="strategy_run", subject_id=run_id),
            subject_content_hash=subject_content_hash,
            candidate_id=None,
        )

        return {
            **self._protocol_envelope(),
            "subject": {
                "type": "strategy_run",
                "id": run_id,
                "path": record["outputDir"],
                "contentHash": subject_content_hash,
                "candidateId": None,
                "candidateLabel": None,
                "strategyId": record.get("strategyId"),
                "strategyName": record.get("strategyName"),
                "outcome": (result.get("conclusion") or {}).get("outcome"),
            },
            "roles": [dict(role) for role in COUNCIL_ROLES],
            "thresholds": self.thresholds.as_dict(),
            "findings": findings,
            "decision": _aggregate_decision(findings),
            "overrides": overrides,
        }

    # ---------------------------------------------------------- overrides --

    def overrides(
        self,
        *,
        subject_type: str | None = None,
        subject_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self._log_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self._log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if subject_type and record.get("subjectType") != subject_type:
                    continue
                if subject_id and record.get("subjectId") != subject_id:
                    continue
                records.append(record)
        return records

    def record_override(
        self,
        *,
        subject_type: str,
        subject_id: str,
        subject_content_hash: str,
        candidate_id: str | None,
        role_id: str,
        finding_hash: str,
        original_verdict: str,
        verdict: str,
        reason: str,
        author: str,
        protocol_version: int,
        policy_fingerprint: str,
    ) -> dict[str, Any]:
        """Append a human override. The log is append-only by construction."""
        if role_id not in ROLE_IDS:
            raise ValueError(f"unknown council role: {role_id}")
        if protocol_version != COUNCIL_PROTOCOL_VERSION:
            raise ValueError("override protocolVersion does not match Council v2")
        if policy_fingerprint != self.policy_fingerprint:
            raise ValueError("override policyFingerprint is stale")
        if len(subject_content_hash) != 64 or len(finding_hash) != 64:
            raise ValueError("override hashes must be complete SHA-256 values")
        if original_verdict not in {"pass", "warn", "blocked", "unknown"}:
            raise ValueError("originalVerdict is invalid")
        if verdict not in {"pass", "warn", "blocked"}:
            raise ValueError("override verdict must be pass, warn or blocked")
        if original_verdict == "unknown" and verdict in {"pass", "warn"}:
            raise ValueError("missing evidence cannot be overridden into clearance")
        reason = reason.strip()
        if len(reason) < 8:
            raise ValueError("override reason must explain the decision (>= 8 characters)")
        author = author.strip()
        if not author:
            raise ValueError("override author is required")

        record = {
            "subjectType": subject_type,
            "subjectId": subject_id,
            "subjectContentHash": subject_content_hash,
            "candidateId": candidate_id,
            "roleId": role_id,
            "findingHash": finding_hash,
            "originalVerdict": original_verdict,
            "verdict": verdict,
            "reason": reason,
            "author": author,
            "protocolVersion": protocol_version,
            "policyFingerprint": policy_fingerprint,
            "recordedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


# --------------------------------------------------------------------------- #
# Checks of one fusion search. Each reads only what it declares in `evidence`. #
# --------------------------------------------------------------------------- #

Review = Callable[[dict[str, Any], dict[str, Any], CouncilThresholds], dict[str, Any]]


def _metric(candidate: dict[str, Any], key: str) -> float | None:
    value = (candidate.get("metrics") or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _search_data_acquisition(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    declared, evaluated, saved = search["declaredCandidates"], search["evaluatedCandidates"], len(search["candidates"])
    evidence = {
        "generatedAt": search["generatedAt"], "contentHash": search["contentHash"], "factorCount": len(search["factors"]),
        "declaredCandidates": declared, "savedCandidates": saved, "evaluatedCandidates": evaluated,
    }
    if not all((search["generatedAt"], search["contentHash"], search["factors"])) or None in (declared, evaluated):
        return _finding(
            "data_acquisition", "unknown", "搜索记录不完整",
            "缺少生成时间、内容指纹、因子清单或方案数量，不能确认结果完整。",
            evidence, "重新运行搜索",
        )
    if declared != saved or not 0 < evaluated <= declared:
        return _finding(
            "data_acquisition", "blocked", "方案数量对不上",
            f"声明 {declared} 个方案，保存了 {saved} 个，评估了 {evaluated} 个。结果可能被截断，或者混进了别的运行。",
            evidence, "换一个新目录重新运行",
        )
    return _finding(
        "data_acquisition", "pass", "方案都有记录",
        f"{len(search['factors'])} 个因子，{evaluated} / {declared} 个方案有样本外结果。",
        evidence, "",
    )


def _search_data_quality(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    visible, observations = _gate(search, "point_in_time"), _metric(subject, "observations")
    evidence = {"pointInTime": _actual(visible), "observations": observations, "benchmark": search["benchmark"]}
    if search["standing"] == "withdrawn":
        reasons = search["standingReasons"]
        return _finding(
            "data_quality", "blocked", "这次搜索已经作废",
            f"{'；'.join(reasons)}。它的数字都不能引用。",
            {**evidence, "standingReasons": reasons}, "重新运行搜索",
        )
    if not _judged(visible) or observations is None:
        return _finding(
            "data_quality", "unknown", "不能确认因子在决策时已经可见",
            "数据没有记录每个值何时可知，或者方案没有样本外结果。",
            evidence, "请数据工程师给每一行补上何时可知的时间",
        )
    if visible["outcome"] == "failed":
        return _finding(
            "data_quality", "blocked", "用到了决策之后才有的数据",
            "有因子在决策日之后才可知，结果不成立。",
            evidence, "修复数据时点后重新运行",
        )
    if observations < thresholds.min_observations:
        return _finding(
            "data_quality", "blocked", "样本外观测太少",
            f"只有 {observations:.0f} 个观测，至少要 {thresholds.min_observations} 个。",
            evidence, "延长数据区间后重新运行",
        )
    if search["benchmark"] == EQUAL_WEIGHT:
        return _finding(
            "data_quality", "warn", "基准不是指数",
            "基准是股票池等权，包含实际不能买的股票，也不扣成本，超额只作参考。",
            evidence, "提供指数收益后重新运行",
        )
    return _finding(
        "data_quality", "pass", "数据时点和基准可以核对",
        f"基准 {search['benchmark']}，样本外观测 {observations:.0f} 个。",
        evidence, "",
    )


def _search_microstructure(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    horizon = search["horizonDays"]
    evidence = {"horizonDays": horizon}
    if not isinstance(horizon, int):
        return _finding(
            "microstructure", "unknown", "没有记录持有周期", "不能判断要核对哪种交易约束。",
            evidence, "重新运行搜索",
        )
    if horizon < 1:
        return _finding(
            "microstructure", "blocked", "持有周期不到一个交易日", "日线数据不能支持日内结论。",
            evidence, "把持有周期改为至少 1 个交易日",
        )
    return _finding(
        "microstructure", "warn", "只核对了日频约束",
        "没有盘口数据，排队、延迟和日内冲击都不在核对范围内。",
        evidence, "不要用它支持日内结论",
    )


def _search_factor_integrity(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    factors, excess = len(search["factors"]), _metric(subject, "excessReturn")
    singles = [
        value for item in search["candidates"]
        if item.get("scheme") == "single_factor" and item.get("id") != subject.get("id")
        and _metric(item, "observations") and (value := _metric(item, "excessReturn")) is not None
    ]
    best = max(singles, default=None)
    is_single = subject.get("scheme") == "single_factor"
    evidence = {
        "factorCount": factors, "subjectIsSingleFactor": is_single, "singleFactorBaselines": len(singles),
        "candidateExcessReturn": excess, "bestSingleFactorExcessReturn": best,
    }
    if is_single:
        return _finding(
            "factor_integrity", "blocked", "这个方案只有一个因子，不构成融合",
            "它可以作为基准保留，不能作为融合方案晋级。",
            evidence, "改选融合方案，或者接受单因子更好这个结论",
        )
    if factors < thresholds.min_factor_count:
        return _finding(
            "factor_integrity", "blocked", "因子太少",
            f"只有 {factors} 个因子，至少要 {thresholds.min_factor_count} 个。",
            evidence, "增加因子后重新运行",
        )
    if excess is None or best is None:
        return _finding(
            "factor_integrity", "unknown", "没有单因子可以对照",
            "不能判断融合有没有带来增量。",
            evidence, "保留单因子基准后重新运行",
        )
    if excess <= max(best, 0.0):
        return _finding(
            "factor_integrity", "blocked", "融合没有跑赢最好的单因子" if excess <= best else "融合没有跑赢基准",
            f"年化超额 {excess:.2%}，最好的单因子是 {best:.2%}。融合没有增量。",
            evidence, "改用单因子，或者换一组更互补的因子",
        )
    return _finding(
        "factor_integrity", "pass", "融合跑赢了最好的单因子",
        f"年化超额 {excess:.2%}，最好的单因子是 {best:.2%}。",
        evidence, "",
    )


def _search_model_validation(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    folds = [fold for fold in search["folds"] if isinstance(fold, dict)]
    complete = folds and all(fold.get(key) for fold in folds for key in ("trainStart", "trainEnd", "testStart", "testEnd"))
    overlapping = [fold.get("foldIndex") for fold in folds if complete and fold["testStart"] <= fold["trainEnd"]]
    evidence = {"foldCount": len(folds), "horizonDays": search["horizonDays"], "overlappingFolds": overlapping}
    if not complete:
        return _finding(
            "model_validation", "unknown", "没有完整的折窗口",
            "不能确认训练段和测试段是分开的。",
            evidence, "重新运行搜索",
        )
    if len(folds) < thresholds.min_folds:
        return _finding(
            "model_validation", "blocked", "折数不够",
            f"只有 {len(folds)} 折，至少要 {thresholds.min_folds} 折。",
            evidence, "增加折数后重新运行",
        )
    if overlapping:
        return _finding(
            "model_validation", "blocked", "训练段和测试段重叠",
            f"{len(overlapping)} 折的测试段在训练段结束之前就开始了，样本外结果无效。",
            evidence, "检查折的切分后重新运行",
        )
    return _finding(
        "model_validation", "pass", "训练段和测试段分开",
        f"{len(folds)} 折，每一折的测试段都在训练段之后。",
        evidence, "",
    )


def _search_statistics(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    trials = search["trials"]
    evidence = {
        "nTrials": trials["run"], "cumulativeTrials": trials["cumulative"],
        **{key: _actual(_gate(search, name)) for key, name in (
            ("pbo", "pbo"), ("dsrProbability", "dsr_probability"), ("spaPValue", "spa_p_value"),
        )},
    }
    return _overfitting_finding(
        evidence, trials["run"] and (trials["cumulative"] or trials["run"]), thresholds, evidence,
        missing_next="提供指数收益（SPA 检验要用），延长样本外区间后重新运行",
    )


def _search_portfolio_risk(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    drawdown, turnover = _metric(subject, "maxDrawdown"), _metric(subject, "averageTurnover")
    evidence = {"maxDrawdown": drawdown, "averageTurnover": turnover, "topK": search["topK"]}
    if None in evidence.values():
        return _finding(
            "portfolio_risk", "unknown", "没有完整的风险数据",
            "回撤、换手和持仓数缺一不可。",
            evidence, "确认这个方案有样本外结果",
        )
    measured = f"回撤 {drawdown:.2%}，每次调仓换手 {turnover:.0%}。回撤按调仓频率计算，日频回撤只会更深。"
    if drawdown > thresholds.max_drawdown:
        return _finding(
            "portfolio_risk", "blocked", "回撤超过上限", f"{measured}上限 {thresholds.max_drawdown:.0%}。",
            evidence, "收紧风险约束后重新运行",
        )
    if turnover > thresholds.max_turnover:
        return _finding(
            "portfolio_risk", "warn", "换手偏高", f"{measured}结论对成本很敏感。",
            evidence, "用更高的成本复核",
        )
    return _finding("portfolio_risk", "pass", "回撤在上限以内", measured, evidence, "")


def _search_execution_realism(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    cost, horizon, drag = search["transactionCostBps"], search["horizonDays"], _metric(subject, "costDrag")
    evidence = {"transactionCostBps": cost, "horizonDays": horizon, "costDrag": drag}
    if None in evidence.values() or not search["evaluation"]:
        return _finding(
            "execution_realism", "unknown", "没有完整的成本记录",
            "成本假设、持有周期和实际成本缺一不可。",
            evidence, "重新运行搜索",
        )
    standard = round_trip_cost_bps(search["evaluation"]["end"])
    evidence["standardCostBps"] = round(standard, 1)
    if cost < thresholds.min_transaction_cost_bps:
        return _finding(
            "execution_realism", "blocked", "没有计入交易成本",
            f"每次换仓只按 {cost:g} bps 计。按标准费率至少要 {standard:.0f} bps。",
            evidence, "用标准费率重新运行",
        )
    if cost < math.floor(standard):
        return _finding(
            "execution_realism", "warn", "成本低于标准费率",
            f"每次换仓只按 {cost:g} bps 计。按标准费率至少要 {standard:.0f} bps，收益偏高。",
            evidence, "用标准费率重新运行",
        )
    return _finding(
        "execution_realism", "warn", "没有模拟成交",
        f"每次换仓按 {cost:g} bps 计。整手、跌停卖不出和成交量上限都没有模拟。",
        evidence, "用 A 股回测复核后再引用收益",
    )


def _search_challenger(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    controls = [item for item in search["candidates"] if item.get("isControl") is True]
    random = sum(str(item.get("scheme")).startswith("random") for item in controls)
    singles = sum(item.get("scheme") == "single_factor" for item in controls)
    evidence = {"controls": len(controls), "randomControls": random, "singleFactorBaselines": singles, "subjectIsControl": subject.get("isControl")}
    if subject.get("isControl") is True:
        return _finding(
            "challenger", "blocked", "选中的是对照方案",
            "拟合的方案没有赢过对照。这是有效的研究结论，但对照方案不能晋级。",
            evidence, "记录这个结论",
        )
    if not random or not singles:
        return _finding(
            "challenger", "blocked", "对照不齐",
            "随机对照和单因子基准都要有，否则不能排除运气。",
            evidence, "补齐对照后重新运行",
        )
    if any(_metric(item, key) is None for item in controls for key in ("observations", "excessReturn")):
        return _finding(
            "challenger", "unknown", "对照的结果不完整",
            "有对照方案没有样本外结果，不能比较。",
            evidence, "重新运行搜索",
        )
    return _finding(
        "challenger", "pass", "和对照比较过",
        f"{random} 个随机对照，{singles} 个单因子基准。",
        evidence, "",
    )


def _search_compliance(search: dict[str, Any], subject: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    evidence = dict(search["boundary"])
    if None in evidence.values():
        return _finding(
            "compliance", "unknown", "没有写明使用范围",
            "结果里没有研究和实盘的边界声明。",
            evidence, "重新运行搜索",
        )
    if evidence["researchOnly"] is not True or evidence["productionEligible"] is not False:
        return _finding(
            "compliance", "blocked", "结果声称可以实盘",
            "融合搜索只能给出研究结论，无权授予实盘资格。",
            evidence, "删除这项声明",
        )
    return _finding(
        "compliance", "pass", "只能用于研究",
        "没有越权声明。进入纸面之前还要独立验证。",
        evidence, "保持实盘禁用",
    )


def _search_governance(
    search: dict[str, Any], subject: dict[str, Any], prior_findings: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence = {
        "generatedAt": search["generatedAt"],
        "candidateIsControl": subject.get("isControl") is True,
        "researchChecks": search["standing"],
        "upstreamVerdicts": {item["roleId"]: item["verdict"] for item in prior_findings},
    }
    if evidence["candidateIsControl"]:
        return _finding(
            "governance", "blocked", "选中的是对照方案",
            "拟合的方案没有赢过对照。这是有效的研究结论，但不能据此晋级。",
            evidence, "记录结论，或者换一组因子",
        )
    if not search["generatedAt"] or search["acceptance"] is None:
        return _finding(
            "governance", "unknown", "没有完整的结论",
            "缺少生成时间或研究检查。",
            evidence, "重新运行搜索",
        )
    if search["standing"] in {"failed", "withdrawn"}:
        return _finding(
            "governance", "blocked", "没有达到晋级条件",
            f"{'；'.join(search['standingReasons'])}。",
            evidence, "记录结论，修改研究设计",
        )
    if search["standing"] == "unverified":
        return _finding(
            "governance", "unknown", "研究检查不完整",
            f"{'；'.join(search['standingReasons'])}。",
            evidence, "补齐后重新运行",
        )
    return _closing_finding(prior_findings, evidence)


# Order follows the protocol. The flag marks roles whose verdict rests on the search's numbers.
_SEARCH_CHECKS: tuple[tuple[str, Review, bool], ...] = (
    ("data_acquisition", _search_data_acquisition, False),
    ("data_quality", _search_data_quality, False),
    ("microstructure", _search_microstructure, True),
    ("factor_integrity", _search_factor_integrity, True),
    ("model_validation", _search_model_validation, True),
    ("fusion_search", _search_statistics, True),
    ("portfolio_risk", _search_portfolio_risk, True),
    ("execution_realism", _search_execution_realism, True),
    ("challenger", _search_challenger, True),
    ("compliance", _search_compliance, False),
)


def _aggregate_decision(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Council-level outcome. An override replaces the verdict it names."""
    effective = []
    for item in findings:
        override = item.get("override")
        # A reason can change a judgment, but it cannot manufacture evidence.
        # Keep this defense even though v2 write validation also rejects it.
        if item["verdict"] == "unknown" and override and override["verdict"] in {"pass", "warn"}:
            effective.append("unknown")
        else:
            effective.append(override["verdict"] if override else item["verdict"])
    blocked = [
        item["roleId"]
        for item, verdict in zip(findings, effective)
        if verdict == "blocked"
    ]
    unknown = [
        item["roleId"]
        for item, verdict in zip(findings, effective)
        if verdict == "unknown"
    ]
    warned = [
        item["roleId"]
        for item, verdict in zip(findings, effective)
        if verdict == "warn"
    ]
    if blocked:
        state = "BLOCKED"
        summary = f"{len(blocked)} 个智能体否决：{'、'.join(_ROLE_LABELS.get(role, role) for role in blocked)}"
    elif unknown:
        state = "INSUFFICIENT_EVIDENCE"
        summary = f"{len(unknown)} 个智能体证据不足：{'、'.join(_ROLE_LABELS.get(role, role) for role in unknown)}"
    elif warned:
        state = "PROMOTABLE_WITH_WARNINGS"
        summary = f"{len(warned)} 个智能体有保留意见：{'、'.join(_ROLE_LABELS.get(role, role) for role in warned)}"
    else:
        state = "PROMOTABLE"
        summary = "全部智能体通过。进入下一层还要人工复核。"
    return {
        "state": state,
        "summary": summary,
        "researchMayContinue": True,
        "eligibleForHumanGate": state in {"PROMOTABLE", "PROMOTABLE_WITH_WARNINGS"},
        "liveEligible": False,
        "blockedRoles": blocked,
        "unknownRoles": unknown,
        "warnedRoles": warned,
        "overriddenRoles": [
            item["roleId"] for item in findings if item.get("override")
        ],
    }


__all__ = [
    "COUNCIL_POLICY_FINGERPRINT",
    "COUNCIL_PROTOCOL_EFFECTIVE_AT",
    "COUNCIL_PROTOCOL_VERSION",
    "COUNCIL_ROLES",
    "ROLE_IDS",
    "CouncilService",
    "CouncilThresholds",
]


# --------------------------------------------------------------------------- #
# Strategy-run checks. Same roles, same rules, read from the artifacts of the  #
# full v7 pipeline instead of a fusion search.                                 #
# --------------------------------------------------------------------------- #

RERUN = "用认证 r29 数据重新运行"


def _overfitting_finding(
    measured: dict[str, Any], trials: int | None, thresholds: CouncilThresholds, evidence: dict[str, Any], *, missing_next: str,
) -> dict[str, Any]:
    """PBO, DSR and SPA against the council's bars. One measured miss decides, whatever else is absent."""
    pbo, dsr, spa = (
        value if isinstance(value, (int, float)) else None
        for value in (measured.get("pbo"), measured.get("dsrProbability"), measured.get("spaPValue"))
    )
    missed = []
    if pbo is not None and pbo > thresholds.max_pbo:
        missed.append(f"PBO {pbo:.3f}，上限 {thresholds.max_pbo}")
    if dsr is not None and dsr < thresholds.min_deflated_sharpe:
        missed.append(f"DSR {dsr:.3f}，下限 {thresholds.min_deflated_sharpe}")
    if spa is not None and spa > thresholds.max_spa_pvalue:
        missed.append(f"SPA 检验 p 值 {spa:.3f}，上限 {thresholds.max_spa_pvalue}")
    if missed:
        return _finding(
            "fusion_search", "blocked", "没有达到议事会的标准",
            f"{'；'.join(missed)}。",
            evidence, "减少试验次数或延长样本外区间，再重新预登记",
        )
    if None in (pbo, dsr, spa) or not isinstance(trials, int) or trials <= 0:
        return _finding(
            "fusion_search", "unknown", "过拟合检验不完整",
            "缺少 PBO、DSR、SPA 或试验次数。标记为通过不能代替实测值。",
            evidence, missing_next,
        )
    return _finding(
        "fusion_search", "pass", "通过过拟合检验",
        f"PBO {pbo:.3f}，DSR {dsr:.3f}，SPA 检验 p 值 {spa:.3f}，累计 {trials} 次试验。",
        evidence, "",
    )


def _closing_finding(prior_findings: list[dict[str, Any]], evidence: dict[str, Any]) -> dict[str, Any]:
    """The chair repeats the gravest verdict before it and never overrules one."""
    def named(verdict: str) -> str:
        return "、".join(_ROLE_LABELS[item["roleId"]] for item in prior_findings if item["verdict"] == verdict)

    if named("blocked"):
        return _finding(
            "governance", "blocked", "前面的智能体有否决",
            f"主席不能绕过它们：{named('blocked')}。",
            evidence, "先解决被否决的项目",
        )
    if named("unknown"):
        return _finding(
            "governance", "unknown", "前面的智能体证据不足",
            f"还不能下结论：{named('unknown')}。",
            evidence, "补齐证据后再审查",
        )
    if named("warn"):
        return _finding(
            "governance", "warn", "带保留意见，交人工复核",
            f"有保留意见：{named('warn')}。",
            evidence, "人工逐项确认保留意见",
        )
    return _finding(
        "governance", "pass", "可以记录为研究结论",
        "检查通过，证据齐全。晋级还要人工复核和独立验证，这不是实盘授权。",
        evidence, "人工决定是否进入纸面跟踪",
    )


def _gate(result: dict[str, Any], name: str) -> dict[str, Any] | None:
    gates = (result.get("acceptance") or {}).get("gates") or []
    return next((gate for gate in gates if gate["name"] == name), None)


def _actual(gate: dict[str, Any] | None) -> Any:
    return gate["actual"] if gate else None


def _judged(gate: dict[str, Any] | None) -> bool:
    """Only a check that was asked for and measured says anything."""
    return gate is not None and gate["outcome"] in {"passed", "failed"}


def _run_void(role_id: str, reasons: list[str]) -> dict[str, Any]:
    """A role that judges numbers has nothing to judge once they are void.

    The data role states the reason and the next step, once.
    """
    return _finding(role_id, "unknown", "依据已经作废，没有可以审查的数字", "", {"standingReasons": reasons}, "")


def _run_data_acquisition(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    dataset = next((stage for stage in result.get("stages") or [] if stage.get("id") == "dataset"), {})
    size = dataset.get("sizeBytes")
    evidence = {
        "datasetPath": dataset.get("path"),
        "datasetSizeBytes": size,
        "artifactCount": (result.get("artifacts") or {}).get("count", 0),
    }
    if dataset.get("present") is not True or not dataset.get("path"):
        return _finding(
            "data_acquisition", "unknown", "找不到训练数据集",
            "运行目录里没有训练数据集，后面的结果对不上输入。",
            evidence, "恢复数据集文件，或者重新运行",
        )
    if not isinstance(size, int) or size <= 0:
        return _finding(
            "data_acquisition", "blocked", "训练数据集是空的",
            "文件存在，但没有内容。",
            evidence, "查数据集构建日志后重新运行",
        )
    return _finding(
        "data_acquisition", "pass", "训练数据集已保存",
        "后面的结果都能追溯到这份输入。",
        evidence, "",
    )


def _run_data_quality(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    checks = [_gate(result, name) for name in ("no_pit_violations", "no_mock_or_synthetic", "training_symbols")]
    evidence = {
        "pitViolations": _actual(checks[0]),
        "usesMockOrSynthetic": _actual(checks[1]),
        "trainingSymbols": _actual(checks[2]),
    }
    if result.get("standing") == "withdrawn":
        reasons = list(result.get("standingReasons") or [])
        return _finding(
            "data_quality", "blocked", "这次运行已经作废",
            f"{'；'.join(reasons)}。它的数字都不能引用。",
            {**evidence, "standingReasons": reasons}, RERUN,
        )
    if not all(_judged(gate) for gate in checks):
        return _finding(
            "data_quality", "unknown", "没有检查前视数据或合成数据",
            "验收报告里没有这几项的实测值，不能确认输入可信。",
            evidence, "确认运行走完了验收阶段",
        )
    failed = [f"{gate['label']}：实测 {gate['measured']}，要求{gate['requirement']}" for gate in checks if gate["outcome"] == "failed"]
    if failed:
        return _finding(
            "data_quality", "blocked", "输入数据不可信",
            f"{'；'.join(failed)}。后面的结论都不成立。",
            evidence, "修复数据来源后重新运行",
        )
    return _finding(
        "data_quality", "pass", "没有前视数据，也没有合成数据",
        f"训练覆盖 {checks[2]['measured']} 只股票。",
        evidence, "",
    )


def _run_microstructure(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    backtest = result.get("backtest") or {}
    evidence = {"orderCount": backtest.get("orderCount"), "skippedOrderCount": backtest.get("skippedOrderCount")}
    if None in evidence.values() or not backtest.get("sourcePath"):
        return _finding(
            "microstructure", "unknown", "没有委托记录",
            "不能确认回测是否遵守日频交易时点。",
            evidence, "完成 A 股回测",
        )
    return _finding(
        "microstructure", "warn", "只核对了日频约束",
        "没有盘口数据，排队、延迟和日内冲击都不在核对范围内。",
        evidence, "不要用它支持日内结论",
    )


def _run_factor_integrity(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    dominance = _gate(result, "single_factor_dominance")
    features = (result.get("training") or {}).get("featureCount")
    evidence = {"singleFactorDominance": _actual(dominance), "featureCount": features}
    if not _judged(dominance):
        return _finding(
            "factor_integrity", "unknown", "没有记录单一因子占比",
            "不能判断结论是不是由一个因子撑起来的。",
            evidence, "确认运行走完了验收阶段",
        )
    share = f"最大单一因子占比 {dominance['measured']}，要求{dominance['requirement']}。"
    if dominance["outcome"] == "failed":
        return _finding(
            "factor_integrity", "blocked", "结论主要来自一个因子", share,
            evidence, "扩大因子集合，或者降低这个因子的权重",
        )
    return _finding("factor_integrity", "pass", "没有被单一因子主导", share, evidence, "")


def _run_model_validation(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    training = result.get("training") or {}
    folds, days, adverse = (training.get(key) for key in ("foldCount", "evaluatedDays", "adverseRegimePassed"))
    evidence = {"foldCount": folds, "evaluatedDays": days, "adverseRegimePassed": adverse}
    if folds is None or days is None or adverse is None or not training.get("sourcePath"):
        return _finding(
            "model_validation", "unknown", "训练评估结果不完整",
            "不能核对折数、评估区间和逆境检验。",
            evidence, "确认训练阶段写出了结果",
        )
    if folds < thresholds.min_folds:
        return _finding(
            "model_validation", "blocked", "折数不够",
            f"只有 {folds} 折，至少要 {thresholds.min_folds} 折。",
            evidence, "增加折数后重新运行",
        )
    if adverse is not True:
        return _finding(
            "model_validation", "blocked", "逆境时段没有通过",
            "行情不利时，模型没有达到预先登记的标准。",
            evidence, "修改研究设计后重新检验",
        )
    return _finding(
        "model_validation", "pass", "滚动验证和逆境检验通过",
        f"{folds} 折。{training.get('sampleWarning') or f'{days} 个评估交易日。'}",
        evidence, "",
    )


def _run_search_statistics(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    governance = result.get("governance") or {}
    trials = governance.get("cumulativeTrials")
    evidence = {key: governance.get(key) for key in ("pbo", "dsrProbability", "spaPValue", "cumulativeTrials", "observedDays")}
    if governance.get("accepted") is False:
        return _finding(
            "fusion_search", "blocked", "没有通过过拟合检验",
            f"{'；'.join(governance.get('rejectionReasons') or ['检验没有写明原因'])}。",
            evidence, "减少候选数量或延长观测区间，再重新预登记",
        )
    complete = governance.get("accepted") is True and bool(governance.get("sourcePath"))
    return _overfitting_finding(
        evidence, trials if complete else None, thresholds, evidence,
        missing_next="确认组合选择阶段写出了检验结果",
    )


def _run_portfolio_risk(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    gate = _gate(result, "max_drawdown")
    measured = (result.get("backtest") or {}).get("maxDrawdown")
    evidence = {"gateDrawdown": _actual(gate), "backtestMaxDrawdown": measured, "councilLimit": thresholds.max_drawdown}
    if not _judged(gate) and measured is None:
        return _finding(
            "portfolio_risk", "unknown", "没有回撤数据",
            "验收报告和回测都没有给出回撤。",
            evidence, "确认组合和回测阶段写出了结果",
        )
    if _judged(gate) and gate["outcome"] == "failed":
        return _finding(
            "portfolio_risk", "blocked", "回撤超过上限",
            f"实测 {gate['measured']}，要求{gate['requirement']}。",
            evidence, "降低集中度或换手后重新运行",
        )
    if measured is not None and abs(measured) > thresholds.max_drawdown:
        return _finding(
            "portfolio_risk", "warn", "回撤高于议事会的上限",
            f"回测最大回撤 {measured:.2%}，议事会上限 {thresholds.max_drawdown:.0%}。",
            evidence, "在结论里写明风险预算",
        )
    return _finding(
        "portfolio_risk", "pass", "回撤在上限以内",
        f"最大回撤 {measured:.2%}。" if measured is not None else f"最大回撤 {gate['measured']}。",
        evidence, "",
    )


def _run_execution_realism(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    backtest = result.get("backtest") or {}
    orders, skipped, failed = (backtest.get(key) for key in ("orderCount", "skippedOrderCount", "failedOrderCount"))
    evidence = {"orderCount": orders, "skippedOrderCount": skipped, "failedOrderCount": failed}
    if None in evidence.values() or not backtest.get("sourcePath"):
        return _finding(
            "execution_realism", "unknown", "没有成交记录",
            "不能判断这些委托在 A 股规则下能不能成交。",
            evidence, "确认回测阶段写出了结果",
        )
    if orders + skipped and skipped / (orders + skipped) > 0.5:
        return _finding(
            "execution_realism", "warn", "大半委托没有成交",
            f"{orders + skipped} 笔委托里有 {skipped} 笔被 T+1、涨跌停、停牌、整手或成交量上限拦下，"
            "实际持仓和目标权重差得很远。",
            evidence, "降低换手或换股票池",
        )
    return _finding(
        "execution_realism", "pass", "委托大多能成交",
        f"成交 {orders} 笔，被交易规则拦下 {skipped} 笔。",
        evidence, "",
    )


def _run_challenger(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    candidates = result.get("candidates") or []
    selected = sum(1 for item in candidates if item.get("selected") is True)
    trials = (result.get("governance") or {}).get("cumulativeTrials")
    evidence = {"candidateCount": len(candidates), "selectedCount": selected, "cumulativeTrials": trials}
    if not candidates or trials is None or not all(
        item.get("sourcePath") and isinstance(item.get("netReturnAfterCosts"), (int, float)) for item in candidates
    ):
        return _finding(
            "challenger", "unknown", "落选方案的记录不完整",
            "每个候选都要有扣成本后的结果，并计入试验次数，否则不能复核为什么选中这一个。",
            evidence, "保留每个候选的结果后重新运行",
        )
    if len(candidates) < 2 or selected != 1:
        return _finding(
            "challenger", "blocked", "没有可以对照的方案",
            "至少要有一个落选方案，并且只能选中一个。",
            evidence, "补上对照方案后重新运行",
        )
    return _finding(
        "challenger", "pass", "落选方案都有记录",
        f"共 {len(candidates)} 个候选，都有扣成本后的结果。",
        evidence, "",
    )


def _run_compliance(result: dict[str, Any], thresholds: CouncilThresholds) -> dict[str, Any]:
    conclusion = result.get("conclusion") or {}
    pipeline = result.get("pipeline") or {}
    claims = pipeline.get("liveClaims") or {}
    evidence = {
        "outcome": conclusion.get("outcome"),
        "acceptanceStatus": pipeline.get("acceptanceStatus"),
        "liveOrProductionClaims": claims,
    }
    if claims:
        return _finding(
            "compliance", "blocked", "报告声称可以实盘",
            "研究流水线只能给出研究结论，无权授予实盘资格。",
            evidence, "删除这项声明",
        )
    if conclusion.get("outcome") is None or pipeline.get("acceptanceStatus") not in {"passed", "failed"}:
        return _finding(
            "compliance", "unknown", "没有完整的研究结论",
            "不能确认这份结论的使用范围。",
            evidence, "走完全部阶段后再审查",
        )
    return _finding(
        "compliance", "warn", "只能用于研究和纸面验证",
        "没有越权声明。研究流水线本身也不能授予实盘资格。",
        evidence, "保持实盘禁用",
    )


def _run_governance(
    result: dict[str, Any],
    thresholds: CouncilThresholds,
    prior_findings: list[dict[str, Any]],
) -> dict[str, Any]:
    conclusion = result.get("conclusion") or {}
    outcome, promotable = conclusion.get("outcome"), conclusion.get("promotable")
    evidence = {
        "outcome": outcome,
        "promotable": promotable,
        "upstreamVerdicts": {item["roleId"]: item["verdict"] for item in prior_findings},
    }
    if result.get("standing") == "withdrawn":
        return _finding("governance", "blocked", "这次运行已经作废", "它的结论不能引用，也不能晋级。", evidence, RERUN)
    if outcome == "blocked":
        return _finding(
            "governance", "unknown", "这次运行没有跑成",
            "按当时的设置没法执行，什么都没有检验。这不是研究结论。",
            evidence, "按运行页写的办法改设置，再重新运行",
        )
    if outcome in {None, "no_evidence", "incomplete"} or not isinstance(promotable, bool):
        return _finding(
            "governance", "unknown", "没有完整的结论",
            "运行没有留下足够判定的文件。",
            evidence, "走完全部阶段后再审查",
        )
    if outcome in {"rejected", "not_accepted"} or not promotable:
        return _finding(
            "governance", "blocked", "没有达到晋级条件",
            "检查没有通过。这是有效的研究结论，但不能据此晋级。",
            evidence, "记录结论，修改研究设计",
        )
    return _closing_finding(prior_findings, evidence)


# Roles whose verdict rests on the run's own numbers, in protocol order.
_RUN_CHECKS = (
    ("data_acquisition", _run_data_acquisition, False),
    ("data_quality", _run_data_quality, False),
    ("microstructure", _run_microstructure, True),
    ("factor_integrity", _run_factor_integrity, True),
    ("model_validation", _run_model_validation, True),
    ("fusion_search", _run_search_statistics, True),
    ("portfolio_risk", _run_portfolio_risk, True),
    ("execution_realism", _run_execution_realism, True),
    ("challenger", _run_challenger, True),
    ("compliance", _run_compliance, False),
)
