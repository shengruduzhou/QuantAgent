"""Read a finished run's own artifacts and state what it concluded.

A completed pipeline leaves ~100 files across eight directories. Before this,
answering "did my strategy work, and why or why not" meant knowing which of
those files to open. This module reads the artifacts the run actually wrote and
returns one structure: the verdict, the gates behind it, the measured numbers,
and what is missing.

Nothing here computes performance. Every number is copied from an artifact and
carries the path it came from, so a claim in the UI can always be traced back to
the file that supports it. When an artifact is absent the field is absent — a
missing gate is reported as missing, never as a pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from services.quant_api.adapters.standing import pipeline_inputs, quarantine_overlap, ran_on_fixed_clock, standing
from services.quant_api.adapters.utils import minus
from services.quant_api.config import ApiSettings, project_relative, safe_project_path


# Where each fact lives inside a run directory, relative to its root.
PIPELINE_REPORT = "reports/full_pipeline_report.json"
ACCEPTANCE_REPORT = "reports/acceptance_report.json"
BACKTEST_REPORT = "reports/walk_forward_backtest.json"
GOVERNANCE_REPORT = "portfolio_search/selection_governance.json"
TRAINING_METRICS = "training/metrics.json"
TRAINING_MANIFEST = "training/training_manifest.json"
TRAINING_CONFIG = "training/training_config.json"
RESEARCH_VERDICT = "research_verdict.json"
TARGET_WEIGHTS = "portfolio/target_weights.parquet"
PREDICTIONS = "predictions/predictions.parquet"

# The stages a strategy-pipeline run passes through, with the artifact that
# proves each one actually happened.
STAGE_EVIDENCE: tuple[tuple[str, str, str], ...] = (
    ("dataset", "PIT 数据集", "dataset/training_dataset.parquet"),
    ("training", "滚动样本外训练", TRAINING_METRICS),
    ("prediction", "样本外预测", PREDICTIONS),
    ("portfolio", "目标权重", TARGET_WEIGHTS),
    ("backtest", "A 股回测", BACKTEST_REPORT),
    ("risk", "验收闸门", ACCEPTANCE_REPORT),
    ("evidence", "证据归档", PIPELINE_REPORT),
)


#: Acceptance gates in plain words; an unknown gate keeps its own name.
GATE_LABELS = {
    "rank_ic_mean": "Rank IC 均值",
    "rank_ic_stability": "Rank IC 稳定性",
    "turnover_adjusted_net_return": "扣成本后的净收益",
    "excess_return_after_costs": "扣成本后的超额",
    "max_drawdown": "最大回撤",
    "sharpe": "Sharpe",
    "single_factor_dominance": "最大单一因子占比",
    "adverse_regime": "逆境时段仍然有效",
    "paper_report": "纸面报告",
    "benchmark": "基准对照",
    "selection_pressure": "选股压力（可选股票数 ÷ 持仓数）",
    "training_symbols": "训练股票数",
    "prediction_symbols": "预测股票数",
    "effective_universe_by_date": "每日可选股票数",
    "no_mock_or_synthetic": "合成数据检查",
    "no_pit_violations": "前视数据行数",
    "survivorship": "幸存者偏差检查",
    "label_alignment": "标签晚于特征",
}

_PERCENT_GATES = {"turnover_adjusted_net_return", "excess_return_after_costs", "max_drawdown", "single_factor_dominance"}
_COMPARISONS = {">=": "至少", ">": "大于", "<=": "不超过", "<": "小于"}
#: Checks that ask whether something is there, and the answer they want.
_PRESENCE_GATES = {"paper_report": "有", "benchmark": "有", "no_mock_or_synthetic": "没有"}
_REQUIREMENTS = {"0": "等于 0", "pass": "通过"}
_OUTCOMES = {"pass": "通过", "fail": "不通过"}

_STATISTICS = {
    "pbo": "过拟合概率（PBO）",
    "dsr": "按试验次数校正后的 Sharpe 概率（DSR）",
    "spa_pvalue": "SPA 检验 p 值",
    "losing_fold_rate": "亏损折占比",
    "losing_outer_fold_rate": "亏损折占比",
}
_STATISTIC_REASON = re.compile(r"^(\w+)=(-?[\d.]+) (exceeds|below) (-?[\d.]+)$")
_CANDIDATE_REASON = re.compile(r"^(\w+)_top_(\d+): (.*)$", re.DOTALL)
_PRESSURE_REASON = re.compile(r"selection_pressure=([\d.]+) is below min_selection_pressure=([\d.]+)")

_VERDICTS = {"accepted": "PASS", "not_accepted": "FAIL", "rejected": "FAIL", "blocked": "BLOCKED"}

#: The two ways a run ends itself before its last stage. ``blocked`` means that it
#: could not be carried out as configured: nothing was measured, so nothing failed.
_ENDED_ITSELF = {"rejected": "没有通过预先声明的检查", "blocked": "按现在的设置没法执行"}


def _candidate_name(candidate_id: str) -> str:
    """``none_top_10`` is the ten best names without a fundamental pre-filter."""
    variant, _, top = candidate_id.rpartition("_top_")
    if not variant or not top.isdigit():
        return candidate_id
    return f"持仓 {top} 只" if variant == "none" else f"持仓 {top} 只，基本面预筛 {variant.removeprefix('fundamental_')}"


def _quantity(value: Any, percent: bool) -> str:
    if value is None:
        return "没有测量"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value * 100:.4g}%" if percent else f"{value:.4g}"
    return _OUTCOMES.get(str(value), str(value))


def _requirement(name: str, threshold: Any) -> str:
    """``abs(drawdown) <= 0.15`` as a person would say it."""
    text = str(threshold)
    if name in _PRESENCE_GATES:
        return _PRESENCE_GATES[name]
    if text in _REQUIREMENTS:
        return _REQUIREMENTS[text]
    floor = re.search(r"min_rank_ic=(-?[\d.]+)", text)
    if floor:
        return f"逆境时段 Rank IC 不低于 {floor[1]}"
    match = re.search(r"(>=|<=|>|<)\s*(-?[\d.]+)\s*$", text)
    if not match:
        return text
    return f"{_COMPARISONS[match[1]]} {_quantity(float(match[2]), name in _PERCENT_GATES)}"


def _measured(name: str, actual: Any, absent: bool) -> str:
    if name in _PRESENCE_GATES and (actual is not None or absent):
        return "有" if actual else "没有"
    return _quantity(actual, name in _PERCENT_GATES)


def _read_gate(gate: dict[str, Any]) -> dict[str, Any]:
    """One acceptance check with its outcome: passed, failed, unmeasured or not_required.

    The producer writes ``passed: true`` for a check nobody asked for. Reports
    before 2026-08 mark that only in the threshold, and a missing measurement
    only by an empty ``actual``; later ones have ``required`` and ``status``.
    """
    name, actual, threshold = str(gate.get("name")), gate.get("actual"), gate.get("threshold")
    # A report that is not there is an answer; a flag nobody set is not.
    absent = actual is None and _PRESENCE_GATES.get(name) == "有"
    if gate.get("required") is False or str(threshold).startswith(("required=False", "not required")):
        outcome = "not_required"
    elif gate.get("status") == "unknown" or (actual is None and not absent):
        outcome = "unmeasured"
    else:
        outcome = "passed" if gate.get("passed") is True else "failed"
    return {
        "name": name,
        "label": GATE_LABELS.get(name, name),
        "outcome": outcome,
        "actual": actual,
        "measured": minus(_measured(name, actual, absent)),
        "requirement": "没有要求" if outcome == "not_required" else minus(_requirement(name, threshold)),
    }


def _plain_reason(reason: str) -> str:
    """The pipeline's own reason in plain words; anything unknown stays verbatim."""
    statistic = _STATISTIC_REASON.match(reason)
    if statistic:
        name, value, direction, limit = statistic.groups()
        return f"{_STATISTICS.get(name, name)}为 {value}，{'上限' if direction == 'exceeds' else '下限'} {limit}"
    candidate = _CANDIDATE_REASON.match(reason)
    if candidate:
        _, top, detail = candidate.groups()
        pressure = _PRESSURE_REASON.search(detail)
        if pressure:
            return f"持仓 {top} 只：选股压力只有 {float(pressure[1]):g}，至少要 {float(pressure[2]):g}"
        if "covers the eligible universe" in detail:
            return f"持仓 {top} 只：覆盖了全部可选股票，等于没有挑选"
    return reason


def _per_horizon(total: Any, horizons: int) -> int | None:
    if not isinstance(total, int) or not horizons or total % horizons:
        return None
    return total // horizons


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


@dataclass
class RunResultResolver:
    settings: ApiSettings

    # ------------------------------------------------------------------
    def summary(self, output_dir: str) -> dict[str, Any]:
        """Conclusion and standing only, cheap enough for a polled list."""
        root = self._root(output_dir)
        if root is None:
            return self._absent(output_dir)
        return self._judge(root)

    def resolve(self, output_dir: str) -> dict[str, Any]:
        root = self._root(output_dir)
        if root is None:
            return self._absent(output_dir)
        artifacts = [path for path in root.rglob("*") if path.is_file()]
        return {
            **self._judge(root),
            "outputDir": project_relative(self.settings, root),
            "acceptance": self._acceptance(root),
            "governance": self._governance(root),
            "training": self._training(root),
            "backtest": self._backtest(root),
            "candidates": self._candidates(root),
            "stages": self._stages(root),
            "artifacts": {"count": len(artifacts), "sizeBytes": sum(path.stat().st_size for path in artifacts)},
            "pipeline": self._pipeline(root),
        }

    def _root(self, output_dir: str) -> Path | None:
        try:
            root = safe_project_path(self.settings, output_dir)
        except ValueError:
            return None
        return root if root.exists() else None

    def _absent(self, output_dir: str) -> dict[str, Any]:
        """A cleaned or never-written directory: the run says nothing any more."""
        return {
            "status": "absent",
            "outputDir": output_dir,
            "conclusion": self._conclusion("absent", None, None, None, None),
            "standing": "unverified",
            "standingReasons": ["运行目录不存在：还没有写入产物，或者产物已被清理"],
            "stages": [
                {"id": stage, "label": label, "present": False, "path": None}
                for stage, label, _ in STAGE_EVIDENCE
            ],
        }

    def _judge(self, root: Path) -> dict[str, Any]:
        verdict, pipeline = self._verdict(root), _load_json(root / PIPELINE_REPORT)
        if verdict is not None:
            status = verdict.get("verdict", "partial")
        elif pipeline is not None:
            status = "complete"
        else:
            status = "partial" if any((root / relative).exists() for _, _, relative in STAGE_EVIDENCE) else "empty"
        conclusion = self._conclusion(status, verdict, self._acceptance(root), self._governance(root), pipeline)
        training = _load_json(root / TRAINING_MANIFEST) or {}
        window = training.get("data_range") or {}
        return {
            "status": status,
            "conclusion": conclusion,
            **standing(
                root,
                # Until something is trained there is no result a clock could spoil.
                timing_canonical=ran_on_fixed_clock(training.get("created_at")) if training else None,
                quarantine_overlap=quarantine_overlap(window.get("start"), window.get("end")),
                config=pipeline_inputs(root),
                verdict=_VERDICTS.get(conclusion["outcome"]),
            ),
        }

    @staticmethod
    def _verdict(root: Path) -> dict[str, Any] | None:
        """What a run that ended itself says about why. Empty when the file does not say."""
        path = root / RESEARCH_VERDICT
        if not path.exists():
            return None
        payload = _load_json(path)
        return payload if isinstance(payload, dict) and str(payload.get("verdict")) in _ENDED_ITSELF else {}

    def _pipeline(self, root: Path) -> dict[str, Any] | None:
        """The acceptance status, and any claim beyond research the run made."""
        report = _load_json(root / PIPELINE_REPORT)
        if not isinstance(report, dict):
            return None
        return {
            "acceptanceStatus": report.get("QUANT_ACCEPTANCE_STATUS"),
            "liveClaims": {
                key: value for key, value in report.items()
                if any(token in key.upper() for token in ("LIVE", "PRODUCTION"))
                and value not in (None, False, "", "disabled", "research_only")
            },
        }

    # ------------------------------------------------------------------
    def _conclusion(
        self,
        status: str,
        verdict: dict[str, Any] | None,
        acceptance: dict[str, Any] | None,
        governance: dict[str, Any] | None,
        pipeline: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """One sentence an operator can act on, plus the reasons behind it."""
        if verdict:
            title = verdict.get("title") or _ENDED_ITSELF[status]
            return {
                "outcome": status,
                "headline": f"没有跑成：{title}" if status == "blocked" else title,
                "reasons": [_plain_reason(str(reason)) for reason in verdict.get("reasons") or []],
                "remediation": verdict.get("remediation") or "",
                "promotable": False,
            }
        if status in {"empty", "absent"}:
            return {
                "outcome": "no_evidence",
                "headline": "还没有可评估的产物",
                "reasons": [],
                "remediation": "任务还在运行，或者在写出产物之前就停了。",
                "promotable": False,
            }
        if status == "partial":
            return {
                "outcome": "incomplete",
                "headline": "没有走完全部阶段，没有结论",
                "reasons": ["缺少 full_pipeline_report.json" if verdict is None else f"{RESEARCH_VERDICT} 里读不出结论"],
                "remediation": "先看失败原因，再决定重试还是修改方案。",
                "promotable": False,
            }

        # "Accepted" is a claim about evidence, so it requires the evidence to
        # exist. A run whose acceptance report is missing has not passed those
        # gates — it simply has not been judged by them.
        missing_evidence = [
            name
            for name, present in (
                ("acceptance_report.json", acceptance is not None),
                ("selection_governance.json", governance is not None),
            )
            if not present
        ]
        if missing_evidence:
            return {
                "outcome": "incomplete",
                "headline": "走完全程，但缺少判定所需的文件",
                "reasons": [f"缺少 {name}" for name in missing_evidence],
                "remediation": "缺失不等于通过。查日志，确认这个阶段是被跳过还是写入失败。",
                "promotable": False,
            }

        failures = list(acceptance.get("failures") or [])
        gates = list(acceptance.get("gates") or [])
        accepted = governance.get("accepted") is True
        gate_status = (pipeline or {}).get("QUANT_ACCEPTANCE_STATUS")
        if not gates:
            return {
                "outcome": "incomplete",
                "headline": "验收报告里没有任何检查项",
                "reasons": ["acceptance_report.json 的 gates 为空"],
                "remediation": "没有检查不等于通过，需要重新运行完整验收。",
                "promotable": False,
            }
        if gate_status not in {"passed", "failed"}:
            return {
                "outcome": "incomplete",
                "headline": "没有记录验收结果",
                "reasons": [f"QUANT_ACCEPTANCE_STATUS={gate_status!r}"],
                "remediation": "验收结果必须明确写成 passed 或 failed 才能判定。",
                "promotable": False,
            }
        missed = [gate for gate in gates if gate["outcome"] in {"failed", "unmeasured"}]
        if failures or gate_status == "failed" or not accepted or missed:
            reasons = [
                f"{gate['label']}：{'' if gate['outcome'] == 'unmeasured' else '实测 '}{gate['measured']}，要求{gate['requirement']}"
                for gate in missed
            ]
            reasons.extend(governance.get("rejectionReasons") or [])
            return {
                "outcome": "not_accepted",
                "headline": "走完全程，但没有通过验收",
                "reasons": reasons or failures,
                "remediation": "这是研究结论，不是故障。改假设或约束后重新研究，不能事后放宽标准。",
                "promotable": False,
            }
        return {
            "outcome": "accepted",
            "headline": "走完全程，并通过全部预先声明的检查",
            "reasons": [],
            "remediation": "仍然只是研究结论，晋级还要人工复核和独立验证。",
            "promotable": True,
        }

    # ------------------------------------------------------------------
    def _acceptance(self, root: Path) -> dict[str, Any] | None:
        payload = _load_json(root / ACCEPTANCE_REPORT)
        if not isinstance(payload, dict):
            return None
        gates = [_read_gate(gate) for gate in payload.get("gates", []) if isinstance(gate, dict)]
        required = [gate for gate in gates if gate["outcome"] != "not_required"]
        return {
            "failures": list(payload.get("failures") or []),
            "gates": gates,
            "passedCount": sum(1 for gate in required if gate["outcome"] == "passed"),
            "totalCount": len(required),
            "sourcePath": project_relative(self.settings, root / ACCEPTANCE_REPORT),
        }

    def _governance(self, root: Path) -> dict[str, Any] | None:
        payload = _load_json(root / GOVERNANCE_REPORT)
        if not isinstance(payload, dict):
            return None
        accepted = payload.get("accepted")
        return {
            "accepted": accepted if isinstance(accepted, bool) else None,
            "pbo": _finite(payload.get("pbo")),
            "dsrProbability": _finite(payload.get("dsr_probability")),
            "spaPValue": _finite(payload.get("spa_pvalue")),
            "observedDays": payload.get("observed_days"),
            "cumulativeTrials": payload.get("cumulative_trials"),
            "selectedCandidate": _candidate_name(str(payload["selected_candidate"])) if payload.get("selected_candidate") else None,
            "rejectionReasons": [_plain_reason(str(reason)) for reason in payload.get("rejection_reasons") or []],
            "sourcePath": project_relative(self.settings, root / GOVERNANCE_REPORT),
        }

    def _training(self, root: Path) -> dict[str, Any] | None:
        payload = _load_json(root / TRAINING_METRICS)
        if not isinstance(payload, dict):
            return None
        data_range = payload.get("data_range")
        data_range = data_range if isinstance(data_range, dict) else {}
        config = _load_json(root / TRAINING_CONFIG)
        horizons = (config.get("horizons") if isinstance(config, dict) else None) or []
        # The trainer sums folds and days over horizons: 160 trading days on three
        # horizons were reported as 480, which also silenced the short-sample warning.
        days = _per_horizon(payload.get("evaluated_days"), len(horizons))
        return {
            "rankIcMean": _finite(payload.get("rank_ic_mean")),
            "icir": _finite(payload.get("ICIR")),
            "hitRate": _finite(payload.get("hit_rate")),
            "foldCount": _per_horizon(payload.get("fold_count"), len(horizons)),
            "horizons": horizons,
            "featureCount": payload.get("feature_count"),
            "evaluatedDays": days,
            "dataRange": {"start": data_range.get("start"), "end": data_range.get("end")},
            "adverseRegimePassed": payload.get("adverse_regime_passed"),
            "sampleWarning": (
                f"只有 {days} 个评估交易日，不到一年，年化数字不稳定。" if days is not None and days < 250 else None
            ),
            "sourcePath": project_relative(self.settings, root / TRAINING_METRICS),
        }

    def _backtest(self, root: Path) -> dict[str, Any] | None:
        payload = _load_json(root / BACKTEST_REPORT)
        if not isinstance(payload, dict):
            return None
        # The simulator writes nav as a {date: value} mapping; older/other
        # producers write a list of records. Both are accepted, and anything
        # else yields an empty curve rather than a fabricated one.
        nav = payload.get("nav")
        curve: list[dict[str, Any]] = []
        if isinstance(nav, dict):
            for date, value in nav.items():
                number = _finite(value)
                if number is not None:
                    curve.append({"datetime": str(date)[:10], "nav": number})
            curve.sort(key=lambda item: item["datetime"])
        elif isinstance(nav, list):
            for point in nav:
                if not isinstance(point, dict):
                    continue
                value = _finite(point.get("nav") or point.get("value") or point.get("equity"))
                date = point.get("trade_date") or point.get("date") or point.get("datetime")
                if value is not None and date is not None:
                    curve.append({"datetime": str(date)[:10], "nav": value})
        # One point shape for every equity curve in the workstation.
        peak = float("-inf")
        for point in curve:
            peak = max(peak, point["nav"])
            point["drawdown"] = round(point["nav"] / peak - 1.0, 6) if peak > 0 else None
            point["benchmarkNav"] = None
        orders = payload.get("orders")
        skipped = payload.get("skipped_orders")
        failed = payload.get("failed_orders")
        return {
            "navPoints": len(curve),
            "nav": curve[-2_000:],
            "totalReturn": round(curve[-1]["nav"] / curve[0]["nav"] - 1.0, 6) if curve and curve[0]["nav"] else None,
            "maxDrawdown": min((point["drawdown"] for point in curve if point["drawdown"] is not None), default=None),
            "orderCount": len(orders) if isinstance(orders, list) else orders,
            "skippedOrderCount": len(skipped) if isinstance(skipped, list) else skipped,
            "failedOrderCount": len(failed) if isinstance(failed, list) else failed,
            "sourcePath": project_relative(self.settings, root / BACKTEST_REPORT),
        }

    def _candidates(self, root: Path) -> list[dict[str, Any]]:
        """Every portfolio candidate the run evaluated, with its own numbers.

        The search evaluates a bounded grid of candidates on the same cost model
        and keeps one. Showing only the winner makes the choice look arbitrary;
        the losing candidates are what make it legible — and they are what the
        overfitting gate counts as trials.
        """
        search_root = root / "portfolio_search"
        if not search_root.is_dir():
            return []
        governance = _load_json(root / GOVERNANCE_REPORT)
        selected = (governance or {}).get("selected_candidate") if isinstance(governance, dict) else None

        candidates: list[dict[str, Any]] = []
        for directory in sorted(item for item in search_root.iterdir() if item.is_dir()):
            report = _load_json(directory / "paper_report.json")
            summary = report.get("summary") if isinstance(report, dict) else None
            summary = summary if isinstance(summary, dict) else {}
            candidates.append({
                "id": directory.name,
                "label": _candidate_name(directory.name),
                "selected": directory.name == selected,
                "annualisedReturn": _finite(summary.get("annualized_return")),
                "netReturnAfterCosts": _finite(summary.get("net_return_after_estimated_costs")),
                "maxDrawdown": _finite(summary.get("max_drawdown")),
                "sharpe": _finite(summary.get("sharpe")),
                "tradeCount": summary.get("trade_count"),
                "sourcePath": project_relative(self.settings, directory / "paper_report.json"),
            })
        return candidates

    def _stages(self, root: Path) -> list[dict[str, Any]]:
        stages: list[dict[str, Any]] = []
        for stage_id, label, relative in STAGE_EVIDENCE:
            path = root / relative
            present = path.exists()
            stages.append({
                "id": stage_id,
                "label": label,
                "present": present,
                "path": project_relative(self.settings, path) if present else relative,
                "sizeBytes": path.stat().st_size if present else None,
            })
        return stages


__all__ = ["RunResultResolver", "STAGE_EVIDENCE"]
