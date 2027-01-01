"""The one real test of the hybrid model (ALPHA_C37), once scripts/publish_registered_run.py has published it.

Everything comes from runtime/research/ALPHA_C37 and only while its checksums hold, the same rule as on the backtest page. Nothing is
computed here. Returns None while nothing is published: that is not a result, and neither is a folder that cannot be read.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.standing import WITHDRAWN
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import project_relative
from quantagent.data.manifest import hash_file
from quantagent.research.alpha_result import LEAST

EXPERIMENT = "ALPHA_C37"
#: The two criteria of a published verdict that are not among the fourteen conditions of the registration.
_NOT_CONDITIONS = {"lower_end_95_above_0", "growth_10_above"}
#: In the order of the page: never sorted by what they came to.
_WITHOUT = ("no_company", "no_published", "no_flows", "no_own", "no_nets")
_STYLES = ("small size", "low volatility", "low turnover", "reversal", "value")
#: The correction for the price steps (section 12 of the registration), and the sentence that names a worse verdict with it.
_STEPS = "known differences of the price steps (section 12)"
_WORSE = re.compile("with this correction the verdict would be (EFFECTIVE|CANNOT TELL|CLOSED \\(this configuration\\)), which is worse than ")
_PARTS = {"small": "chosen among the small third", "middle": "chosen among the middle third", "large": "chosen among the large third",
          "weights": "weights of the three thirds", "rest": "costs and all else"}


def published_result(backtests: BacktestAdapter) -> dict[str, Any] | None:
    folder = backtests.settings.runtime_root / "research" / EXPERIMENT
    if not folder.is_dir():
        return None
    relative = project_relative(backtests.settings, folder)
    unreadable = {"state": "unreadable", "sourcePath": relative}
    # The page's index may be up to a quarter of an hour old, and a run is published by a program outside the server: where it does not
    # yet know these files as they are, it is built anew. The figures are read from them only while their own checksums hold now.
    own = [name for name in ("verdict.json", "where_from.json") if (folder / name).is_file()]
    if not {f"{relative}/{name}" for name in own} <= _verified(backtests):
        backtests.indexer.scan(force=True)
    rows = [row for row in backtests.list()
            if (row["preregistration"] or {}).get("experiment") == EXPERIMENT and row["preregistration"]["sourcePath"] == f"{relative}/verdict.json"]
    verified = {path for path in _verified(backtests) if not path.startswith(f"{relative}/") or _holds(folder, path.removeprefix(f"{relative}/"))}
    if len(rows) != 1 or rows[0]["validationStatus"] != "verified" or rows[0]["standing"] == WITHDRAWN or f"{relative}/verdict.json" not in verified:
        return unreadable
    row, judged = rows[0], rows[0]["preregistration"]
    verdict = read_json(folder / "verdict.json", None)
    try:
        parts = [_interval(name, verdict["contributions"][name], 100) for name in _WITHOUT]
        first = _interval("first", verdict["less_first_round"], 100) if "less_first_round" in verdict else None
        excess = _figures(judged["excess"], ("point", "low", "high"))
    except (KeyError, TypeError, ValueError):
        return unreadable
    return {
        "state": "published", "verdict": judged["verdict"], "inconclusive": judged["inconclusive"], "excess": excess, "measure": judged["measure"], "least": LEAST,
        "conditions": [item for item in judged["criteria"] if item["id"] not in _NOT_CONDITIONS],
        "goal": next((item for item in judged["criteria"] if item["id"] == "growth_10_above"), None),
        "contributions": parts, "lessFirstRound": first, "whereFrom": _where_from(backtests, folder, relative, verified, verdict),
        "priceSteps": _price_steps(folder, relative, verified, verdict),
        "standing": row["standing"], "standingReasons": row["standingReasons"], "trustClass": row["trustClass"],
        "start": row["startDate"], "end": row["endDate"], "backtestId": row["id"], "sourcePath": judged["sourcePath"],
    }


def _verified(backtests: BacktestAdapter) -> set[str]:
    return {item["path"] for item in backtests.indexer.scan() if item["validationStatus"] == "verified"}


def _holds(folder: Path, name: str) -> bool:
    """Whether a file at the top of the run is, now, the one its manifest names; files further down are the index's to judge."""
    if "/" in name:
        return True
    try:
        return read_json(folder / "manifest.json", None)["content_hashes"][name] == hash_file(folder / name)
    except (OSError, KeyError, TypeError):
        return False


def _where_from(backtests: BacktestAdapter, folder, relative: str, verified: set[str], verdict: dict) -> dict[str, Any] | None:
    """None while it is not computed; ``{"state": "unreadable"}`` for a file that is there and does not hold."""
    path = folder / "where_from.json"
    if not path.is_file():
        return None
    unreadable = {"state": "unreadable", "sourcePath": f"{relative}/where_from.json"}
    said = read_json(path, None)
    try:
        if f"{relative}/where_from.json" not in verified or said["verdict"]["record_hash"] != verdict["ledger"]["record_hash"]:
            return unreadable
        styles, size = said["five styles"], said["size"]
        return {
            "state": "published", "sourcePath": unreadable["sourcePath"],
            "left": _interval("left", styles["left without the styles, pp a year"]),
            "explained": _number(styles["share of the variance explained"]),
            "styles": [{"id": name, "explains": _number(styles["styles"][name]["explains, pp a year"])} for name in _STYLES],
            "size": [_interval(name, size["parts, pp a year"][key]) for name, key in _PARTS.items()],
            "shares": {name: _number(size["mean share of the book"][name]) for name in ("small", "middle", "large")},
        }
    except (KeyError, TypeError, ValueError):
        return unreadable


def _price_steps(folder: Path, relative: str, verified: set[str], verdict: dict) -> dict[str, Any] | None:
    """None while the check is still open: ``scripts/alpha_c37.py after`` has not run, or what it wrote is not published."""
    path = folder / "where_from.json"
    if not path.is_file():
        return None
    said = read_json(path, None)
    try:
        if f"{relative}/where_from.json" not in verified or said["verdict"]["record_hash"] != verdict["ledger"]["record_hash"]:
            return {"state": "unreadable"}
        correction, must = said[_STEPS]["correction of the net excess, pp a year"], said[_STEPS]["the conclusion must say"]
        # No number where a book held the stock to which the formula does not apply: then there is a sentence that says so.
        if correction is None:
            if not str(must).startswith("no correction may be quoted"):
                raise ValueError("no number and no reason")
            return {"state": "checked", "correction": None, "worse": None}
        worse = None
        if must is not None:
            if not (found := _WORSE.match(must)):
                raise ValueError(f"a sentence the page does not know: {must!r}")
            worse = found[1]
        return {"state": "checked", "correction": _number(correction), "worse": worse}
    except (KeyError, TypeError, ValueError):
        return {"state": "unreadable"}


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"no figure: {value!r}")
    return float(value)


def _figures(item: dict[str, Any], keys: tuple[str, str, str]) -> dict[str, float]:
    return {name: _number(item[key]) for name, key in zip(("point", "low", "high"), keys)}


def _interval(ident: str, item: dict[str, Any], factor: float = 1) -> dict[str, Any]:
    """In points a year. verdict.json gives fractions with "ci95", where_from.json points with "estimate"."""
    point, low, high = (item["point"], *item["ci95"]) if "ci95" in item else (item["estimate"], item["low"], item["high"])
    return {"id": ident, **{name: round(_number(value) * factor, 4) for name, value in (("point", point), ("low", low), ("high", high))}}
