"""The one real test of the hybrid model (ALPHA_C37), once scripts/publish_registered_run.py has published it.

Everything comes from runtime/research/ALPHA_C37 and only while its checksums hold, the same rule as on the backtest page. Nothing is
computed here. Returns None while nothing is published: that is not a result, and neither is a folder that cannot be read.
"""
from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any

from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.standing import WITHDRAWN
from services.quant_api.adapters.utils import read_json
from services.quant_api.config import project_relative
from quantagent.data.manifest import hash_file
from quantagent.research.alpha_result import LEAST

EXPERIMENT = "ALPHA_C37"
#: In the order of the page: never sorted by what they came to.
_WITHOUT = ("no_company", "no_published", "no_flows", "no_own", "no_nets")
_STYLES = ("small size", "low volatility", "low turnover", "reversal", "value")
#: The correction for the price steps (section 12 of the registration), and the sentence that names a worse verdict with it.
_STEPS = "known differences of the price steps (section 12)"
_WORSE = re.compile("with this correction the verdict would be (EFFECTIVE|CANNOT TELL|CLOSED \\(this configuration\\)), which is worse than ")
#: For which sizes and times of a run's own files the index has been built anew: a changed file stays unverified, and walking the
#: whole of runtime again for every request would not help.
_WALKED: dict[str, tuple] = {}
#: The walk takes a while: whoever asks during it waits for it and is not told that the files cannot be read.
_WALKING = threading.Lock()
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
    seen = tuple((name, (folder / name).stat().st_size, (folder / name).stat().st_mtime_ns) for name in [*own, "manifest.json"] if (folder / name).is_file())
    with _WALKING:
        if not {f"{relative}/{name}" for name in own} <= _verified(backtests) and _WALKED.get(str(folder)) != seen:
            backtests.indexer.scan(force=True)
            _WALKED[str(folder)] = seen                          # only a walk that ended counts
    listed = backtests.list()
    rows = [row for row in listed
            if (row["preregistration"] or {}).get("experiment") == EXPERIMENT and row["preregistration"]["sourcePath"] == f"{relative}/verdict.json"]
    controls = [row for row in listed if row["path"].startswith(f"{relative}/") and row["isReference"]]
    verified = {path for path in _verified(backtests) if not path.startswith(f"{relative}/") or _holds(folder, path.removeprefix(f"{relative}/"))}
    if len(rows) != 1 or rows[0]["validationStatus"] != "verified" or rows[0]["standing"] == WITHDRAWN or f"{relative}/verdict.json" not in verified:
        return unreadable
    row, judged = rows[0], rows[0]["preregistration"]
    verdict = read_json(folder / "verdict.json", None)
    try:
        parts = [_interval(name, verdict["contributions"][name], 100) for name in _WITHOUT]
        first = _interval("first", verdict["less_first_round"], 100) if "less_first_round" in verdict else None
        newest = _interval("newest", verdict["less_newest_round"], 100) if "less_newest_round" in verdict else None
        gap = verdict["criteria"]["growth_10_above"].get("value")
        gap = None if gap is None else round(_number(gap), 4)
        earlier = verdict.get("earlier_verdicts")
        if earlier is not None and not (isinstance(earlier, dict) and all(isinstance(one, str) for one in earlier.values())):
            raise TypeError("an earlier verdict that is no word, or of no named study")
        worst = verdict["criteria"]["worst_fall"]
        worst = {"value": None if worst.get("value") is None else round(_number(worst["value"]), 4), "passed": worst.get("pass")}
        excess = _figures(judged["excess"], ("point", "low", "high"))
    except (KeyError, TypeError, ValueError):
        return unreadable
    gained = _where_from(backtests, folder, relative, verified, verdict)
    if gained and gained["state"] == "published":
        gained["main"], gained["against"] = _main_source(excess, gained)
    return {
        "state": "published",
        # the study's own difference of the two yearly growth rates, which the goal is judged on, and what the record of each book says
        "growthGap": gap,
        "model": _book(row), "comparison": _book(controls[0]) if len(controls) == 1 else _book(None),
        "worstYear": worst,
        "limitsKept": verdict.get("limits_kept", "not recorded"),
        "earlier": None if earlier is None else _earlier(earlier),
        "lessNewestRound": newest, "verdict": judged["verdict"], "inconclusive": judged["inconclusive"], "excess": excess, "measure": judged["measure"], "least": LEAST,
        # all that the goal takes: the interval above zero, the growth of 10 and the fourteen of the governance rules
        "conditions": judged["criteria"],
        "goal": next((item for item in judged["criteria"] if item["id"] == "growth_10_above"), None),
        "contributions": parts, "lessFirstRound": first, "whereFrom": gained,
        "priceSteps": _price_steps(folder, relative, verified, verdict),
        "standing": row["standing"], "standingReasons": row["standingReasons"], "trustClass": row["trustClass"],
        "start": row["startDate"], "end": row["endDate"], "backtestId": row["id"], "sourcePath": judged["sourcePath"],
    }


#: The tests before this one, by the key of the verdict entry: the name the page calls them.
_STUDIES = {"ALPHA_C33": "因子研究第一轮", "ALPHA_C34": "因子研究第二轮", "ALPHA_C35 问题一": "上午成交的检验", "ALPHA_C35 问题二": "按上午重新训练"}


def _earlier(said: dict[str, str]) -> list[dict[str, str]]:
    """Each earlier test with the ledger's own word for what it came to; the page puts it in plain words, and shows one it does not know."""
    found = []
    for study, word in said.items():
        if word.startswith("none: "):
            word = "not run by the rule" if study == "ALPHA_C35 问题二" and _not_by_rule(said) else "no verdict"
        found.append({"title": _STUDIES.get(study, study), "said": word})
    return found


def _not_by_rule(said: dict[str, str]) -> bool:
    """Section 5 of ALPHA_C35: whether its second question runs follows from the last round and from its first question."""
    base = next((said[name] for name in ("ALPHA_C34", "ALPHA_C33") if name in said and not said[name].startswith("none: ")), None)
    one = said.get("ALPHA_C35 问题一")
    if base == "GOAL REACHED IN DEVELOPMENT":
        return True
    if base in ("EFFECTIVE", "CANNOT TELL"):
        return one == "THE MORNING IS WORSE"
    return base == "CLOSED (this configuration)" and one in ("THE MORNING IS WORSE", "CANNOT TELL")


def _book(row: dict[str, Any] | None) -> dict[str, float | None]:
    """The yearly growth and the largest fall the record of a book has; None where it has none."""
    def figure(key: str) -> float | None:
        try:
            return _number((row or {}).get(key))
        except ValueError:
            return None
    return {"growth": figure("annualReturn"), "fall": figure("maxDrawdown")}


def _main_source(excess: dict[str, float], gained: dict[str, Any]) -> tuple[str | None, bool]:
    """The one of the five styles, or "rest" for what they leave, that the record supports as the main source of the gain: the gain itself
    is above zero with its interval, the part is more than half of it and no second part reaches half, and the part's own interval (a style's
    slope, or what is left) does not hold zero. None where no part meets that. True with a style the book leaned against: it then gained
    from the opposite side."""
    if excess["low"] <= 0:
        return None, False
    candidates = [(style["explains"], style["slopeLow"] > 0 or style["slopeHigh"] < 0, style["id"], style["slopeHigh"] < 0) for style in gained["styles"]]
    candidates.append((gained["left"]["point"], gained["left"]["low"] > 0, "rest", False))
    half = excess["point"] / 2
    (part, shown, name, against), (second, *_) = sorted(candidates, reverse=True)[:2]
    return (name, against) if shown and part > half > second else (None, False)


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
            "styles": [{"id": name, "explains": _number(styles["styles"][name]["explains, pp a year"]),
                        "slopeLow": _number(styles["styles"][name]["slope"]["low"]), "slopeHigh": _number(styles["styles"][name]["slope"]["high"])} for name in _STYLES],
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
