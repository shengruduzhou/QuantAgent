"""One rule for what a persisted research result may be used for.

docs/GOVERNANCE.md section 2 withdraws every number produced before the execution
clock was fixed, evaluated on a quarantined window, or built from the legacy v7
panel (today's ST list applied to all history). Pages used to repeat fragments of
that rule and still led with withdrawn returns; they now render this verdict.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from quantagent.backtest.quarantine import load_windows
from services.quant_api.adapters.utils import minus, read_json

WITHDRAWN = "withdrawn"
#: Beside a verdict: the judged book against the big indexes and with its market risk sold.
DESCRIPTION = "against_indexes.json"
FAILED = "failed"
PASSED = "passed"
#: An advantage above zero, but not every condition for the next stage: neither a pass nor a failure.
EFFECTIVE = "effective"
UNVERIFIED = "unverified"
CONTROL = "control"
#: The two criteria of a factor round that are not among its conditions on robustness and risk.
NOT_CONDITIONS = {"lower_end_95_above_0", "growth_10_above"}

#: Kept by hand with the work it describes: every registered question and its answer.
REGISTER = Path("configs/register.json")

REASON_CLOCK = "在执行时钟修复之前生成，成交时点有误"
REASON_LEGACY_PANEL = "使用已被证伪的 v7 数据（把当前 ST 名单套用到全部历史）"
REASON_INVALID_RUN = "这次运行已被标为作废"
REASON_CHANGED = "登记过的文件缺失或读不出来，或内容和清单里的校验码不一致"

#: How a registration measures "more a year", where that is not the difference of the two compounded yearly returns.
_MEASURES = {"FUND_C33": "每月对数收益之差的平均，乘以 12", **dict.fromkeys(("ALPHA_C33", "ALPHA_C34", "ALPHA_C37"), "每日对数收益之差的平均，乘以 252")}

#: A registered criterion in plain words, what it measures (or a sentence with {0} for the value), and the key of each
#: measured value (with what it was measured on, if there are several) where
#: that is not the usual ``point`` with ``ci95``.
_CRITERIA: dict[str, tuple[str, str, tuple[tuple[str, str], ...]]] = {
    "a_excess_cagr_ci_lower_gt_0": ("超额年化的 95% 区间下限高于 0", "超额年化", ()),
    "b_dsr_ge_095": ("扣除“试得越多越容易碰上好成绩”之后，Sharpe 仍好过运气的概率（DSR）不低于 0.95，净收益和相对对照两个都要达到", "DSR",
                     (("absolute_net.dsr", "净收益"), ("active_vs_r0.dsr", "相对等权对照"))),
    "c_ge4_of_6_years_positive": ("6 个完整年份里至少 4 年跑赢对照", "跑赢的年份", (("positive_years", ""),)),
    "lower_end_above_0": ("每年多赚的 90% 区间下限高于 0（裁决用 90% 区间，比 95% 区间窄）", "区间下限", (("pp", ""),)),
    "upper_end_at_least_3": ("每年多赚的 90% 区间上限不低于 3 个百分点", "区间上限", (("pp", ""),)),
    "dsr_of_the_next_gate": ("下一关的条件，不在这次裁决里：扣除“试得越多越容易碰上好成绩”之后，Sharpe 仍好过运气的概率（DSR）不低于 0.95", "DSR",
                             (("family", "同类试验"), ("library", "全部试验"))),
    # the rounds of the factor study: ALPHA_C33, section 7 of its registration
    "lower_end_95_above_0": ("每年多赚的 95% 区间下限高于 0", "区间下限", (("value", ""),)),
    "growth_10_above": ("年化收益至少比对照高 10 个百分点", "比对照高 {0} 个百分点（扣除成本后；这个差没有算区间）", (("value", ""),)),
    "dsr": ("相对对照的 Sharpe，扣除“试得越多越容易碰上好成绩”之后，仍好过运气的概率（DSR）不低于 0.95", "DSR", (("value", ""),)),
    "losing_years": ("输给对照的年份不超过四成（2025 年只到 8 月）", "占 {0}%", (("value", ""),)),
    "other_days": ("换四种调仓日重做，多赚的中位数至少是主结果的六成", "是主结果的 {0}%", (("value", ""),)),
    "both_halves": ("2019 至 2021 年、2022 至 2025 年，两段都跑赢对照", "较弱的一段每年 {0} 个百分点", (("value", ""),)),
    "cost_decay": ("滑点从 0.08% 升到 0.15%，年化收益最多少四成", "少了原来的 {0}%", (("value", ""),)),
    "above_at_15_bps": ("滑点 0.15% 时，年化收益仍高于对照（对照也按 0.15%）", "比对照高 {0} 个百分点", (("value", ""),)),
    "turnover": ("每天的换手不超过净值的 35%", "换手 {0}%", (("value", ""),)),
    "holding": ("1 ÷ 日换手（买卖合计）不少于 3 天", "平均约持有 {0} 个交易日（按登记的算法，1 ÷ 日换手，得 {1}，要求不少于 3）", (("value", ""),)),
    "median_fall": ("单个自然年之内的最大回撤，各年的中位数不超过 20%", "回撤 {0}%", (("value", ""),)),
    "worst_fall": ("单个自然年之内的最大回撤，最差的一年不超过 30%", "回撤 {0}%", (("value", ""),)),
    "industry": ("名单里没有一个行业超过三成", "最大的占 {0}%", (("value", ""),)),
    "name": ("名单里没有一只股票超过 10%", "最大的占 {0}%", (("value", ""),)),
    "names": ("名单不少于 10 只", "最少 {0} 只", (("value", ""),)),
    "capacity": ("九成的信号日能容纳 3,000 万元以上（按名单里成交最少的一只的 20 日均成交额的 10% 估算）", "约 {0} 万元", (("value", ""),)),
}

_INPUT_KEYS = ("dataset_path", "silver_panel_path", "market_panel_path")

#: Until this commit (dcce836) the simulator filled on the signal day, and the
#: labels a run trained on counted returns from that same close.
EXECUTION_CLOCK_FIXED_AT = datetime(2026, 8, 9, 0, 25, 37, tzinfo=timezone.utc)


def uses_legacy_panel(config: Mapping[str, Any]) -> bool:
    """True when the run read the legacy panel, not when its config names it.

    Every training config carries a default ``universe_market_panel_path`` into
    the legacy tree; the file is opened only with the universe filter on.
    """
    keys = (*_INPUT_KEYS, "universe_market_panel_path") if config.get("universe_filter_enabled") else _INPUT_KEYS
    return any("data/v7/" in str(config.get(key) or "") for key in keys)


def ran_on_fixed_clock(created_at: object) -> bool:
    """A missing or unreadable time cannot prove the fixed clock."""
    try:
        created = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    return (created if created.tzinfo else created.replace(tzinfo=timezone.utc)) >= EXECUTION_CLOCK_FIXED_AT


def pipeline_inputs(run: Path) -> dict[str, Any]:
    """What a strategy pipeline run read, from its own dataset manifest."""
    manifest = read_json(run / "dataset" / "training_dataset.manifest.json", None)
    paths = manifest.get("raw_paths") if isinstance(manifest, dict) else None
    return {"market_panel_path": str(paths[0])} if paths else {}


def quarantine_overlap(start: object, end: object) -> list[str]:
    """Every quarantined window an evaluation touches, in the words of the page."""
    if start is None and end is None:
        return []
    try:
        first = pd.Timestamp(str(start)) if start is not None else None
        last = pd.Timestamp(str(end)) if end is not None else None
        return [
            f"{window.start.date()} 至 {window.end.date()}" for window in load_windows()[0]
            if (first is None or first <= window.end) and (last is None or last >= window.start)
        ]
    except (ValueError, TypeError):
        return ["日期无法解析"]


def standing(
    directory: Path,
    *,
    timing_canonical: bool | None = None,
    quarantine_overlap: list[str] | None = None,
    config: Mapping[str, Any] | None = None,
    verdict: str | None = None,
    control: bool = False,
    changed: bool = False,
    criteria: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify a result as withdrawn, failed, passed or unverified, with reasons.

    ``timing_canonical`` is None where no execution clock applies. A withdrawal
    always outranks a verdict: a pass obtained on invalid data is not a pass.
    ``control`` is the comparison book of an experiment: no verdict is open on it.
    ``changed``: a file is not the one that was filed, or nothing proves that it is.
    """
    reasons: list[str] = []
    if any(part.startswith("_invalid") for part in directory.parts):
        reasons.append(REASON_INVALID_RUN)
    if changed:
        reasons.append(REASON_CHANGED)
    if timing_canonical is False:
        reasons.append(REASON_CLOCK)
    if quarantine_overlap:
        reasons.append(f"评估窗口与隔离窗重叠（{'、'.join(quarantine_overlap)}）")
    if uses_legacy_panel(config or {}):
        reasons.append(REASON_LEGACY_PANEL)
    rejected = verdict in {"FAIL", "DO_NOT_ENABLE"}
    if reasons:
        if rejected:
            reasons.append("当时的裁决也是未通过")
        return {"standing": WITHDRAWN, "standingReasons": reasons}
    if control:
        return {"standing": CONTROL, "standingReasons": ["实验的对照组合，不是策略：裁决拿策略跟它比"]}
    if rejected:
        return {"standing": FAILED, "standingReasons": ["没有达到预先登记的标准"]}
    if verdict == "BLOCKED":
        return {"standing": UNVERIFIED, "standingReasons": ["没有跑成，什么都没有检验"]}
    if verdict == "EFFECTIVE":
        return {"standing": EFFECTIVE, "standingReasons": [_effective(criteria)]}
    if verdict == "PASS":
        return {"standing": PASSED, "standingReasons": ["达到预先登记的标准。只表示可以进入下一关和纸面跟踪，不能据此投入资金"]}
    return {"standing": UNVERIFIED, "standingReasons": ["没有预先登记的裁决"]}


def _effective(criteria: list[dict[str, Any]] | None) -> str:
    """Why a verdict that is no better than effective is not the goal, from the conditions it was judged by. A missed condition on
    robustness or risk forbids freezing; where only the goal was missed, the registration says what follows."""
    passed = {item["id"]: item["passed"] for item in criteria or []}
    held = [ok for name, ok in passed.items() if name not in NOT_CONDITIONS]
    if not held:
        return "扣除成本后的优势大于零，但没有达到预先登记的全部标准；不能投入资金"
    if any(ok is not True for ok in held):
        return "扣除成本后的优势大于零，但稳健性与风险条件没有全部达到，所以这个模型不能进入下一步的独立检验；不能投入资金"
    if passed.get("growth_10_above") is False:
        return "扣除成本后的优势大于零，稳健性与风险条件全部达到，只是没有达到目标增幅；能不能进入下一步的独立检验，按事先登记的规则定；不能投入资金"
    return "扣除成本后的优势大于零，但没有达到预先登记的全部标准；不能投入资金"


def registered(project_root: Path, experiment: str) -> dict[str, Any]:
    """What an experiment asked and what came out, with its limits, in the plain words of the register; {} when it is not there."""
    questions = (read_json(project_root / REGISTER, None) or {}).get("questions") or []
    return next((row for row in questions if row["id"] == experiment), {})


def preregistered_verdict(directory: Path) -> dict[str, Any] | None:
    """The experiment verdict this backtest belongs to, from its own run folder.

    A pre-registered experiment writes ``verdict.json`` (experiment, verdict,
    criteria) above the backtests it judged. ``inconclusive`` marks a failure
    where the data cannot tell: a bare FAIL would be read as "no effect". The
    file says so itself, or its interval contains zero.
    """
    for parent in (directory, *directory.parents[:3]):
        path = parent / "verdict.json"
        payload = read_json(path, None)
        if not isinstance(payload, dict) or not payload.get("experiment") or not payload.get("verdict"):
            continue
        criteria, unclear = payload.get("criteria"), payload.get("inconclusive")
        items = {name: item for name, item in criteria.items() if isinstance(item, dict)} \
            if isinstance(criteria, dict) else {}
        return {
            "experiment": str(payload["experiment"]),
            "verdict": str(payload["verdict"]),
            "inconclusive": unclear if isinstance(unclear, bool) else any(item.get("pass") is False and _spans_zero(item.get("ci95")) for item in items.values()),
            "criteria": [_criterion(name, item) for name, item in items.items()],
            "excess": _excess(items.get("a_excess_cagr_ci_lower_gt_0") or payload.get("excess")),
            "measure": _MEASURES.get(str(payload["experiment"])),
            "control": payload.get("control"),
            "path": path,
        }
    return None


def described_beside_indexes(folder: Path, book: str) -> dict[str, Any] | None:
    """What a judged run's folder says of one of its books beside the big indexes and with its market risk sold in index futures: a
    description that decides nothing (scripts/publish_registered_run.py writes it). Growth, falls and shares as fractions, the rest in points a year."""
    said = read_json(folder / DESCRIPTION, None) or {}
    if not (found := (said.get("books") or {}).get(book)):
        return None
    try:
        return {
            "reserve": said["rules"]["reserve"],
            "beside": [{
                "code": code, "annualReturn": row["yearly_growth_pct"]["benchmark"] / 100, "maxDrawdown": row["largest_fall_pct"]["benchmark"] / 100,
                "excess": {name: row["excess_a_year_pp"][key] for name, key in (("point", "estimate"), ("low", "low"), ("high", "high"))},
                "behind": row["largest_fall_of_the_excess_pct"] / 100, "beta": row["beta"],
            } for code, row in found["beside"].items()],
            "sameCash": {"annualReturn": found["same_cash"]["yearly_growth_pct"] / 100, "maxDrawdown": found["same_cash"]["largest_fall_pct"] / 100},
            "hedged": [{
                "id": name, "annualReturn": row["yearly_growth_pct"] / 100, "maxDrawdown": row["largest_fall_pct"] / 100, "beta": row["beta_left"],
                "discount": row["points_a_year"]["discount"], "fees": row["points_a_year"]["fees"] + row["points_a_year"]["stock_trades"],
            } for name, row in found["hedged"].items()],
        }
    except (KeyError, TypeError):
        return None


def _excess(item: dict[str, Any] | None) -> dict[str, float] | None:
    """Yearly return over the control in percentage points, with its 95% interval."""
    try:
        low, high = item["ci95"]
        return {name: round(value * 100, 4) for name, value in (("point", item["point"]), ("low", low), ("high", high))}
    except (KeyError, TypeError, ValueError):
        return None


def _spans_zero(interval: object) -> bool:
    return isinstance(interval, list) and len(interval) == 2 and interval[0] <= 0 <= interval[1]


def _figure(item: dict[str, Any], key: str) -> str | None:
    value: Any = item
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    if not isinstance(value, (int, float)):
        return None
    return f"{value:,}" if isinstance(value, int) else f"{value:.2f}"


#: The same two quantities where the run is below its comparison: never "higher by −3".
_BELOW = {"growth_10_above": "比对照低 {0} 个百分点（扣除成本后；这个差没有算区间）", "above_at_15_bps": "比对照低 {0} 个百分点"}


def _worded(name: str, value: float) -> str | None:
    """The figures whose sentence depends on them: below the comparison is "低", a holding is said in days, money in one unit."""
    if name in _BELOW and value < 0:
        return _BELOW[name].replace("{0}", f"{-value:.2f}")
    if name == "holding":        # the registered figure counts bought and sold together, so a holding lasts about twice as long
        return _CRITERIA[name][1].replace("{0}", str(round(2 * value))).replace("{1}", f"{value:.2f}")
    if name == "capacity":       # the ledger's figure in millions of yuan
        return f"约 {value / 100:.2f} 亿元" if value >= 100 else f"约 {value * 100:,.0f} 万元"
    return None


def _criterion(name: str, item: dict[str, Any]) -> dict[str, Any]:
    label, quantity, keys = _CRITERIA.get(name, (name, "估计", ()))
    measured = None
    if isinstance(item.get("point"), (int, float)):
        measured = f"{quantity} {item['point'] * 100:+.2f} 个百分点"
        if isinstance(item.get("ci95"), list) and len(item["ci95"]) == 2:
            low, high = (value * 100 for value in item["ci95"])
            interval = f"95% 区间 {low:+.2f} 到 {high:+.2f}"
            measured = f"{measured}，{interval}"
    else:
        found = [(_figure(item, key), series) for key, series in keys]
        value = item.get("value")
        if name in _CRITERIA and isinstance(value, (int, float)) and (worded := _worded(name, value)):
            measured = worded
        elif "{0}" in quantity:
            measured = quantity.replace("{0}", found[0][0]) if found[0][0] else None
        elif any(value for value, _ in found):  # one of two missing is said: the other alone would read as the result
            measured = f"{quantity} " + "，".join((value or "没有记录") + (f"（{series}）" if series else "") for value, series in found)
    if measured is None and "value" in item:
        # not met, and the reader sees that no figure stands behind it
        measured = "主结果没有多赚，无从比较" if item.get("no_excess") else "算不出来"
    return {"id": name, "label": label, "passed": item.get("pass"), "measured": measured and minus(measured)}
