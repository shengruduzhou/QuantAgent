"""Read factor-fusion searches.

A search is a directory under ``runtime/reports/fusion`` whose manifest names it;
the directory name is its id. No metric is computed here: every number comes
from a file the search wrote.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from quantagent.execution.cost_model import AShareCostModel
from quantagent.research.trial_ledger import FAMILY_NONLINEAR_FUSION, LEDGER_FILENAME, TrialLedger
from services.quant_api.adapters.certified_panel import FACTOR_LABELS, read_certified_panel
from services.quant_api.adapters.standing import FAILED, PASSED, UNVERIFIED, quarantine_overlap, standing
from services.quant_api.adapters.utils import minus, read_csv_rows, read_json
from services.quant_api.config import ApiSettings, project_relative

MANIFEST_ARTIFACT = "factor_fusion_search"
EQUAL_WEIGHT = "universe_equal_weight"
MAX_NAV_SERIES = 4

#: Slippage per side in the platform's standard evaluation (GOVERNANCE.md R3).
_SLIPPAGE_BPS = 8.0

_GATES = {
    "pbo": "过拟合概率（PBO）",
    "dsr_probability": "按试验次数校正后的 Sharpe 概率（DSR）",
    "spa_p_value": "SPA 检验 p 值",
    "explicit_benchmark": "用指数做基准",
    "point_in_time": "因子在决策时已经可见",
    "untouched_holdout": "最终留出段没有用过",
}
_BOUNDS = {"<=": "不超过", ">=": "至少"}


def round_trip_cost_bps(day: str) -> float:
    """What it costs to replace one holding: both commissions, both slippages, stamp duty.

    The search charges its single cost figure once per replacement, so a one-way
    figure understates the cost of every rebalance.
    """
    model = AShareCostModel()
    rates = 2 * model.commission_rate + 2 * model.transfer_fee_rate + model.stamp_rate(day)
    return rates * 10_000 + 2 * _SLIPPAGE_BPS


def _read_gate(check: dict[str, Any], benchmark: str | None) -> dict[str, Any]:
    """One research check, in the shape the runs page uses."""
    name, observed = str(check.get("name")), check.get("observed")
    bound, _, limit = str(check.get("required") or "").partition(" ")
    outcome = "unmeasured" if observed is None else "passed" if check.get("passed") is True else "failed"
    if name == "explicit_benchmark":
        # The command passes this on a typed symbol even when no index series was read.
        indexed = bool(benchmark) and benchmark != EQUAL_WEIGHT
        outcome, observed = "passed" if indexed else "unmeasured", benchmark
        measured, requirement = (str(benchmark) if indexed else "没有指数收益，用的是股票池等权"), "有指数收益"
    elif name == "untouched_holdout":
        # An assertion by whoever launched the search. Not making it proves nothing either way.
        outcome = "passed" if observed is True else "unmeasured"
        measured, requirement = ("已声明" if observed is True else "没有声明"), "有声明"
    elif name == "point_in_time":
        measured, requirement = {True: "是", False: "否"}.get(observed, "数据没有记录每个值何时可知"), "是"
    else:
        small = isinstance(observed, float) and 0 < observed < 0.001
        measured = "小于 0.001" if small else f"{observed:.3f}" if isinstance(observed, (int, float)) else "没有测量"
        requirement = f"{_BOUNDS[bound]} {limit}" if bound in _BOUNDS else str(check.get("required") or "")
    return {
        "name": name, "label": _GATES.get(name, name), "outcome": outcome,
        "actual": observed, "measured": minus(measured), "requirement": requirement,
    }


def _excess(candidate: dict[str, Any]) -> float | None:
    metrics = candidate.get("metrics") or {}
    return metrics.get("excessReturn") if metrics.get("observations") else None


def _label(candidate: dict[str, Any]) -> str:
    """The producer names a single-factor scheme by its column."""
    factor = max(candidate.get("weights") or {"": 0}, key=lambda name: abs((candidate.get("weights") or {}).get(name) or 0))
    if candidate.get("scheme") == "single_factor" and factor in FACTOR_LABELS:
        return f"单因子：{FACTOR_LABELS[factor]}"
    return str(candidate.get("label") or candidate.get("id"))


def _headline(preferred: dict[str, Any] | None, candidates: list[dict[str, Any]]) -> str:
    """Did combining factors beat using one of them? Nothing else justifies the complexity."""
    excess = _excess(preferred) if preferred else None
    if excess is None:
        return "没有方案产生样本外结果"
    if preferred.get("isControl") is True:
        return f"对照方案胜出：{_label(preferred)}。融合没有带来增量"
    singles = [value for item in candidates if item.get("scheme") == "single_factor" and (value := _excess(item)) is not None]
    if not singles:
        return "没有单因子基准，不能判断融合有没有用"
    if excess <= max(singles):
        return "融合没有跑赢最好的单因子"
    return "融合跑赢了最好的单因子" if excess > 0 else "融合比单因子好，但没有跑赢基准"


class FusionAdapter:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.root = settings.runtime_root / "reports" / "fusion"

    def options(self) -> dict[str, Any] | None:
        """What a new search can use: the certified panel, a realistic cost, the trials so far."""
        panel = read_certified_panel(self.settings)
        if panel is None:
            return None
        ledger = TrialLedger(self.settings.runtime_root / "state" / LEDGER_FILENAME)
        try:
            prior: int | None = ledger.family_count(FAMILY_NONLINEAR_FUSION)
        except (OSError, ValueError, RuntimeError):
            prior = None
        return {
            **panel,
            "roundTripCostBps": round(round_trip_cost_bps(panel["start"])),
            "roundTripCostBpsNow": round(round_trip_cost_bps(panel["end"])),
            "priorTrials": prior,
        }

    def list(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        rows = [
            self._summary(directory, self._files(directory))
            for directory in self.root.iterdir() if self._is_search(directory)
        ]
        return sorted(rows, key=lambda row: (str(row["generatedAt"] or ""), row["id"]), reverse=True)

    def detail(self, run_id: str) -> dict[str, Any]:
        directory = self._directory(run_id)
        files = self._files(directory)
        summary, promotion, gates = files["summary"], files["promotion"], self._gates(files)
        ranked = [str(row.get("id")) for row in files["ranking"]]
        frontier = {str(item) for item in summary.get("frontier") or []}
        ledger = promotion.get("trialLedger") or {}

        def order(candidate: dict[str, Any]) -> tuple[int, float]:
            """The search's own ranking first, then the rest by excess return."""
            identity = str(candidate.get("id"))
            place = ranked.index(identity) if identity in ranked else len(ranked)
            return place, -float((candidate.get("metrics") or {}).get("excessReturn") or 0.0)

        return {
            **self._summary(directory, files),
            "contentHash": files["manifest"].get("contentHash"),
            "acceptance": {
                "passedCount": sum(gate["outcome"] == "passed" for gate in gates),
                "totalCount": len(gates),
                "gates": gates,
            } if gates else None,
            "caveats": self._caveats(summary),
            "trials": {
                "run": summary.get("nTrials"),
                "prior": ledger.get("priorFamilyTrials"),
                "cumulative": summary.get("dsrTrials"),
            },
            "transactionCostBps": summary.get("transactionCostBps"),
            "benchmark": self._benchmark(summary),
            "preference": summary.get("preferenceWeights") or {},
            "folds": summary.get("foldWindows") or [],
            "declaredCandidates": summary.get("candidateCount"),
            "evaluatedCandidates": summary.get("evaluatedCandidateCount"),
            "boundary": {
                key: promotion.get(key)
                for key in ("researchOnly", "productionEligible", "stage4Governed", "productionBlockers")
            },
            "factors": [
                {"name": name, "label": FACTOR_LABELS.get(name, name)} for name in summary.get("factorNames") or []
            ],
            "candidates": [
                {**candidate, "label": _label(candidate), "onFrontier": str(candidate.get("id")) in frontier}
                for candidate in sorted(files["candidates"], key=order)
            ],
        }

    def navs(self, run_id: str, candidates: list[str]) -> dict[str, Any]:
        """The out-of-sample curve of a few candidates."""
        if len(candidates) > MAX_NAV_SERIES:
            raise ValueError(f"at most {MAX_NAV_SERIES} candidates")
        rows = read_csv_rows(self._directory(run_id) / "fusion_nav.csv")
        known = [name for name in candidates if rows and name in rows[0]]
        return {
            "dates": [str(row.get("trade_date"))[:10] for row in rows],
            "series": {name: [row[name] for row in rows] for name in known},
        }

    # ------------------------------------------------------------------ files

    @staticmethod
    def _is_search(directory: Path) -> bool:
        manifest = read_json(directory / "manifest.json", None)
        return isinstance(manifest, dict) and manifest.get("artifact") == MANIFEST_ARTIFACT

    def _directory(self, run_id: str) -> Path:
        directory = self.root / run_id
        if run_id == ".." or directory.name != run_id or not self._is_search(directory):
            raise KeyError(run_id)
        return directory

    @staticmethod
    def _files(directory: Path) -> dict[str, Any]:
        def read(name: str, kind: type) -> Any:
            payload = read_json(directory / name, None)
            return payload if isinstance(payload, kind) else kind()

        return {
            "manifest": read("manifest.json", dict),
            "summary": read("fusion_summary.json", dict),
            "promotion": read("promotion_gate.json", dict),
            "ranking": read("fusion_ranking.json", list),
            "candidates": read("fusion_candidates.json", list),
        }

    def _gates(self, files: dict[str, Any]) -> list[dict[str, Any]]:
        benchmark = self._benchmark(files["summary"])
        return [_read_gate(check, benchmark) for check in files["promotion"].get("checks") or []]

    @staticmethod
    def _benchmark(summary: dict[str, Any]) -> str | None:
        mode = summary.get("benchmarkMode")
        return str(mode).removeprefix("index:") if mode else None

    def _summary(self, directory: Path, files: dict[str, Any]) -> dict[str, Any]:
        summary, folds = files["summary"], files["summary"].get("foldWindows") or []
        start = min((str(fold.get("testStart")) for fold in folds), default=None)
        end = max((str(fold.get("testEnd")) for fold in folds), default=None)
        chosen = files["promotion"].get("preferredCandidate") or next((row.get("id") for row in files["ranking"]), None)
        preferred = next((item for item in files["candidates"] if item.get("id") == chosen), None)
        return {
            "id": directory.name,
            "path": project_relative(self.settings, directory),
            "generatedAt": files["manifest"].get("generatedAt") or summary.get("generatedAt"),
            **self._standing(directory, self._gates(files), quarantine_overlap(start, end)),
            "evaluation": {"start": start, "end": end} if folds else None,
            "horizonDays": summary.get("horizonDays"),
            "topK": summary.get("topK"),
            "nTrials": summary.get("nTrials"),
            "headline": _headline(preferred, files["candidates"]),
            "preferred": {
                "id": str(chosen), "label": _label(preferred), "isControl": preferred.get("isControl") is True,
                "excessReturn": _excess(preferred),
            } if preferred else None,
        }

    @staticmethod
    def _standing(directory: Path, gates: list[dict[str, Any]], overlap: list[str]) -> dict[str, Any]:
        """Withdrawn, failed, passed or unverified. A check that was not measured never passes."""
        record = standing(directory, quarantine_overlap=overlap)
        if record["standing"] != UNVERIFIED:
            return record
        missed = [gate for gate in gates if gate["outcome"] == "failed"]
        absent = [gate["label"] for gate in gates if gate["outcome"] == "unmeasured"]
        if missed:
            reasons = [f"{gate['label']}：{gate['measured']}，要求{gate['requirement']}" for gate in missed]
            return {"standing": FAILED, "standingReasons": reasons}
        if absent or not gates:
            reason = f"没有测量：{'、'.join(absent)}" if absent else "没有写出检查结果"
            return {"standing": UNVERIFIED, "standingReasons": [reason]}
        return {"standing": PASSED, "standingReasons": ["研究检查都通过。这不是实盘或纸面授权"]}

    def _caveats(self, summary: dict[str, Any]) -> list[str]:
        """What the numbers leave out, in the order it matters."""
        horizon, cost = summary.get("horizonDays"), summary.get("transactionCostBps")
        folds = summary.get("foldWindows") or []
        notes = ["没有模拟整手、跌停卖不出和成交量上限，不能当作可以实现的收益。"]
        if cost is not None and folds:
            least = round_trip_cost_bps(str(folds[-1].get("testEnd")))
            if float(cost) < math.floor(least):
                notes.append(f"成本只按每次换仓 {float(cost):g} bps 计。按标准费率至少要 {least:.0f} bps，收益偏高。")
        if self._benchmark(summary) == EQUAL_WEIGHT:
            notes.append("基准是股票池等权，不是指数。它包含实际不能买的股票，也不扣成本，超额只作参考。")
        if horizon:
            notes.append(f"回撤按每 {horizon} 个交易日一期的净值计算，是日频回撤的下限。")
        if summary.get("representsInteraction") is False:
            notes.append("只比较了因子的加权和，不含因子之间的交互。要检验交互，用命令行的 audit-nonlinear-factors。")
        return notes


__all__ = ["EQUAL_WEIGHT", "FusionAdapter", "MANIFEST_ARTIFACT", "round_trip_cost_bps"]
