"""One rule for what a persisted research result may be used for.

docs/GOVERNANCE.md section 2 withdraws every number produced before the execution
clock was fixed, evaluated on a quarantined window, or built from the legacy v7
panel (today's ST list applied to all history). Pages used to repeat fragments of
that rule and still led with withdrawn returns; they now render this verdict.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from services.quant_api.adapters.utils import read_json

WITHDRAWN = "withdrawn"
FAILED = "failed"
PASSED = "passed"
UNVERIFIED = "unverified"

REASON_CLOCK = "在执行时钟修复之前生成，成交时点有误"
REASON_LEGACY_PANEL = "使用已被证伪的 v7 数据（把当前 ST 名单套用到全部历史）"
REASON_INVALID_RUN = "该运行已被标记为无效"

_INPUT_KEYS = ("dataset_path", "silver_panel_path", "market_panel_path", "universe_market_panel_path")


def uses_legacy_panel(config: Mapping[str, Any]) -> bool:
    return any("data/v7/" in str(config.get(key) or "") for key in _INPUT_KEYS)


def standing(
    directory: Path,
    *,
    timing_canonical: bool | None = None,
    quarantine_overlap: list[str] | None = None,
    config: Mapping[str, Any] | None = None,
    verdict: str | None = None,
) -> dict[str, Any]:
    """Classify a result as withdrawn, failed, passed or unverified, with reasons.

    ``timing_canonical`` is None where no execution clock applies (a model, not a
    backtest). A withdrawal always outranks a verdict: a pass obtained on invalid
    data is not a pass.
    """
    reasons: list[str] = []
    if any(part.startswith("_invalid") for part in directory.parts):
        reasons.append(REASON_INVALID_RUN)
    if timing_canonical is False:
        reasons.append(REASON_CLOCK)
    if quarantine_overlap:
        reasons.append(f"评估窗口与隔离窗重叠（{'、'.join(quarantine_overlap)}）")
    if uses_legacy_panel(config or {}):
        reasons.append(REASON_LEGACY_PANEL)
    if reasons:
        return {"standing": WITHDRAWN, "standingReasons": reasons}
    if verdict in {"FAIL", "DO_NOT_ENABLE"}:
        return {"standing": FAILED, "standingReasons": ["研究裁决为未通过"]}
    if verdict == "PASS":
        return {"standing": PASSED, "standingReasons": ["研究裁决为通过"]}
    return {"standing": UNVERIFIED, "standingReasons": ["没有研究裁决"]}


def preregistered_verdict(directory: Path) -> dict[str, Any] | None:
    """The experiment verdict this backtest belongs to, from its own run folder.

    A pre-registered experiment writes ``verdict.json`` (experiment, verdict,
    criteria) above the backtests it judged.
    """
    for parent in (directory, *directory.parents[:3]):
        path = parent / "verdict.json"
        payload = read_json(path, None)
        if not isinstance(payload, dict) or not payload.get("experiment") or not payload.get("verdict"):
            continue
        criteria = payload.get("criteria")
        checks = [item.get("pass") for item in criteria.values() if isinstance(item, dict)] \
            if isinstance(criteria, dict) else []
        return {
            "experiment": str(payload["experiment"]),
            "verdict": str(payload["verdict"]),
            "criteriaTotal": len(checks) or None,
            "criteriaPassed": sum(check is True for check in checks) if checks else None,
            "path": path,
        }
    return None
