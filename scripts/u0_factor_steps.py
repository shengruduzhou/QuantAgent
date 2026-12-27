#!/usr/bin/env python3
"""The days on which the sources differ about a step of the adjustment factor: known defect (1) of ALPHA_C37 section 12, as one list made by a rule.

  build                      <u0>/factor_step_differences_v1/steps.parquet and its manifest.json
  count                      counts.json beside it: in how many label windows and own histories of the scored stock-days the listed days lie
  extremes --causes <file>   whether the causes that ``u0_published_items.py gates`` gets name every listed day behind an extreme value; without the file it
                             prints those days and ends as a failure, because nothing was checked

A row says that the sources differ, not that the panel is wrong. Nothing here reads a label or a return after a signal day: ``count`` looks at dates only.
It is no part of the table of published items, whose proof names other files, and changes nothing there.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantagent.data.ashare import second_source as ss  # noqa: E402
from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED  # noqa: E402
from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso  # noqa: E402
from quantagent.factors import fields  # noqa: E402
from quantagent.factors import published_items as pi  # noqa: E402
from scripts import u0_published_items as table  # noqa: E402
from scripts.u0_cut_days import DATA, aside, code_files, unchanged, write_json  # noqa: E402
from scripts.u0_fundamentals_build import code_state  # noqa: E402

FOLDER, STEPS, MANIFEST, COUNTS = "u0/factor_step_differences_v1", "steps.parquet", "manifest.json", "counts.json"
SECOND = "u0/second_source"
BUNDLE, THIRD, COVERED = "unpacked/inv/qlib_bin", "raw/cry/adj_factor.parquet", "raw/cry/valuation.parquet"
ERRATA = f"{SECOND}/factor_errata.csv"
INPUTS = {**table.INPUTS, ERRATA: "018bdca8f0c02ac6183a50ca7d28079eff1ea939bc806855647c604149f57dff", **{f"{SECOND}/raw/{name}": ss.FILES[name].sha256 for name in ("inv/qlib_bin.tar.gz", "cry/adj_factor.parquet", "cry/valuation.parquet")}}
#: every file of the unpacked second source that is read: sha256 of the lines "path sha256"
BUNDLE_FILES, BUNDLE_SHA256 = ("calendars/day.txt", "features/*/close.day.bin", "features/*/factor.day.bin"), "a23c636f9511ad8b776fab63a6ffb6ba815861bbed04795f76a3fe0c1bda6bf0"
LARGER_THAN, EQUAL = 0.005, 0.003                # a difference; the third source has the step of one of the two
COLUMNS = ["symbol", "trade_date", "step_ours", "step_second", "step_third", "third_supports", "in_errata", "unrecorded_payment", "is_st", "in_universe"]
RULE = (f"Every two neighbouring days with a trade and a factor in both sources, 2012-01-04 to 2025-08-29, are compared: step = factor / factor of the day before. Listed: "
        f"|step_ours / step_second - 1| > {LARGER_THAN}; every row of factor_errata.csv; every day that published_items finds with a cash dividend on record that the panel does not have "
        f"('record only'). A day once. A listed day between two compared days, in a halt or where the second source has no bar, has the steps from the one to the other, and that pair stands under this day alone. third_supports: the nearer of the two when the third source is within {EQUAL} of it, else none; none also where it has no data. A row after "
        f"the panel's last day has the steps of factor_errata.csv and neither is_st nor in_universe. Listed means that the sources differ, not that ours is wrong.")
HORIZONS, BEFORE, OWN, LIMIT_60 = (5, 20, 60), 60, 250, 0.001


# -- the list -----------------------------------------------------------------------------------------------

def differences(ours: np.ndarray, second: np.ndarray, traded: np.ndarray, more: Mapping[int, set[int]] | None = None) -> tuple[list[tuple], dict[str, int]]:
    """Rows ``stock, day, from, to, step_ours, step_second`` where the two differ by more than ``LARGER_THAN``, and the days ``more`` of a stock whatever they show.

    All arrays: stocks x sessions, factors. ``from`` and ``to`` are neighbours among the days with a trade and a factor in both sources, and ``day`` is ``to``. One of the days ``more``
    that lies between the two, in a halt or where the second source has no bar, takes the steps of the pair, and the pair is listed under that day alone.

    A step of ours before the first or after the last of a stock's days in both sources is in no pair: ``compared`` names it as ``stock, day``.
    """
    out, compared = [], {"pairs": 0, "our steps": 0, "pairs with a trade of ours between that the second source lacks": 0, "our steps in no pair": []}
    for i in range(len(ours)):
        own = np.flatnonzero(traded[i] & np.isfinite(ours[i]))
        both, day_of = own[np.isfinite(second[i, own])], {}
        a, b = (x[i, both[1:]] / x[i, both[:-1]] for x in (ours, second))
        compared["pairs"] += len(a)
        compared["our steps"] += int((np.abs(a - 1) > 1e-6).sum())
        moved = own[1:][np.abs(ours[i, own[1:]] / ours[i, own[:-1]] - 1) > 1e-6]
        compared["our steps in no pair"] += [(i, int(day)) for day in moved if not len(both) or not both[0] < day <= both[-1]]
        compared["pairs with a trade of ours between that the second source lacks"] += int((np.diff(np.searchsorted(own, both)) > 1).sum())
        for day in sorted((more or {}).get(i, ())):
            pair = int(np.searchsorted(both, day)) - 1
            if not np.isfinite(ours[i, day]) or not 0 <= pair < len(a) or pair in day_of:
                raise SystemExit(f"stock {i}, session {day}: no row that day, no trade before or after it in both sources, or two listed days between the same two trades")
            day_of[pair] = day
        for k in sorted({*np.flatnonzero(np.abs(a / b - 1) > LARGER_THAN).tolist(), *day_of}):
            out.append((i, day_of.get(k, int(both[k + 1])), int(both[k]), int(both[k + 1]), a[k], b[k]))
    return out, compared


def supported(ours: float, second: float, third: float) -> str:
    gaps = {name: abs(third / x - 1) for name, x in (("ours", ours), ("second", second)) if np.isfinite(x) and np.isfinite(third)}
    nearest = min(gaps, key=gaps.get, default="none")
    return nearest if gaps and gaps[nearest] <= EQUAL else "none"


def third_source(levels: pd.DataFrame, last_day: pd.Series) -> Callable[[str, pd.Timestamp, pd.Timestamp], float]:
    """The step of the third source between two days; missing after the last day on which it has a price of the stock (it has no company that was delisted later)."""
    of = {code: (x["ex_date"].to_numpy(), x["back_factor"].to_numpy(float)) for code, x in levels.sort_values(["stock_code", "ex_date"]).groupby("stock_code")}

    def step(symbol: str, before: pd.Timestamp, day: pd.Timestamp) -> float:
        if not day <= last_day.get(symbol[:6], pd.Timestamp.min):
            return np.nan
        days, factor = of.get(symbol[:6], (np.array([], "datetime64[ns]"), np.array([])))
        a, b = (factor[at - 1] if (at := int(days.searchsorted(np.datetime64(d), side="right"))) else 1.0 for d in (before, day))
        return b / a
    return step


def listed(p: pi.Trading, ours: np.ndarray, second: np.ndarray, st: np.ndarray, third: Callable, errata: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The list. ``st``: 1, 0 or missing."""
    days = pd.to_datetime(errata["ex_date"])
    payments = {(s, pd.Timestamp(d)) for s, d in table.unknown_payments(p)["record only"]}
    inside, later = errata[days <= p.sessions[-1]], errata[days > p.sessions[-1]]
    named, more = set(zip(errata["symbol"], days)), {}
    for symbol, day in {*zip(inside["symbol"], pd.to_datetime(inside["ex_date"])), *payments}:
        i, j = p.symbols.get_indexer([symbol])[0], p.sessions.get_indexer([day])[0]
        if min(i, j) < 0:
            raise SystemExit(f"{symbol} {day.date()} is not in the panels")
        more.setdefault(int(i), set()).add(int(j))
    if lacking := [p.symbols[i] for i in np.flatnonzero((p.traded & np.isfinite(ours)).any(axis=1) & ~np.isfinite(second).any(axis=1))]:
        raise SystemExit(f"the second source has nothing of {lacking}: nothing of these stocks would be compared")
    found, compared = differences(ours, second, p.traded, more)
    compared["our steps in no pair"] = [[p.symbols[i], str(p.sessions[j].date())] for i, j in compared["our steps in no pair"]]
    rows = []
    for i, j, before, after, a, b in found:
        key, c = (p.symbols[i], p.sessions[j]), third(p.symbols[i], p.sessions[before], p.sessions[after])
        rows.append((*key, a, b, c, supported(a, b, c), key in named, key in payments, None if np.isnan(st[i, j]) else bool(st[i, j]), bool(p.universe[i, j])))
    for x in later.itertuples():
        rows.append((x.symbol, pd.Timestamp(x.ex_date), x.step_ours, x.step_tushare, x.step_baostock, supported(x.step_ours, x.step_tushare, x.step_baostock), True, False, None, None))
    out = pd.DataFrame(rows, columns=COLUMNS).astype({"is_st": "boolean", "in_universe": "boolean"}).sort_values(["trade_date", "symbol"], ignore_index=True)
    if out.duplicated(["symbol", "trade_date"]).any() or int(out["in_errata"].sum()) != len(errata) or int(out["unrecorded_payment"].sum()) != len(payments):
        raise SystemExit("a day is listed twice, or one of factor_errata.csv or of the payments is not listed")
    return out, compared


def off(rows: pd.DataFrame) -> pd.Series:
    return (rows["step_ours"] / rows["step_second"] - 1).abs()


def about(rows: pd.DataFrame) -> dict:
    larger = {f"more than {x:.1%}": off(rows) > x for x in (LARGER_THAN, 0.02, 0.05)}
    return {**{name: {"all": int(there.sum()), **{k: int((there & (rows["third_supports"] == k)).sum()) for k in ("ours", "second", "none")}} for name, there in larger.items()},
            "in_errata": int(rows["in_errata"].sum()), "unrecorded_payment": int(rows["unrecorded_payment"].sum()),
            "not among the differences": rows.loc[~larger[f"more than {LARGER_THAN:.1%}"], ["symbol", "trade_date", "third_supports"]].astype(str).to_numpy().tolist()}


# -- the inputs ---------------------------------------------------------------------------------------------

def pinned(data: Path) -> dict[str, str]:
    found = {name: hash_file(data / name) for name in INPUTS}
    if other := [name for name in INPUTS if found[name] != INPUTS[name]]:
        raise SystemExit(f"not the pinned inputs: {other}")
    if (whole := bundle(data / SECOND / BUNDLE)) != BUNDLE_SHA256:
        raise SystemExit(f"{SECOND}/{BUNDLE}: its files have together sha256 {whole}, not {BUNDLE_SHA256}")
    return {**found, f"{SECOND}/{BUNDLE}: {', '.join(BUNDLE_FILES)}, sha256 of the lines 'path sha256'": whole}


def bundle(folder: Path) -> str:
    files = sorted(f for pattern in BUNDLE_FILES for f in folder.glob(pattern))
    return hashlib.sha256("".join(f"{f.relative_to(folder)} {hash_file(f)}\n" for f in files).encode()).hexdigest()


def on_grid(p: pi.Trading, rows: pd.DataFrame, name: str) -> np.ndarray:
    out, i, j = np.full(p.close.shape, np.nan), p.symbols.get_indexer(rows["symbol"]), p.sessions.get_indexer(rows["trade_date"])
    there = (i >= 0) & (j >= 0)
    out[i[there], j[there]] = rows[name].to_numpy(dtype=float, na_value=np.nan)[there]
    return out


def panels(data: Path) -> tuple[pi.Trading, pd.DataFrame]:
    return pi.trading(**table.read(data)), fields.panel_rows(data, table.HISTORY, table.LAST_DAY, ["symbol", "trade_date", "adjust_factor", "is_st", "is_limit_up", "gap_classification"])


def second_factor(p: pi.Trading, data: Path, at_once: int = 600) -> np.ndarray:
    out = np.full(p.close.shape, np.nan)
    for start in range(0, len(p.symbols), at_once):
        some = ss.read_qlib(data / SECOND / BUNDLE, p.sessions[0], p.sessions[-1], p.symbols[start:start + at_once], fields=("close", "factor")).astype({"trade_date": "datetime64[ns]"})
        out[start:start + at_once] = on_grid(p, some, "factor")[start:start + at_once]
    return out


def cmd_build(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    loaded, before, code = code_files(), pinned(args.data), code_state()
    p, panel = panels(args.data)
    source = args.data / SECOND
    last = pd.read_parquet(source / COVERED, columns=["stock_code", "date"]).assign(date=lambda x: pd.to_datetime(x["date"])).groupby("stock_code")["date"].max()
    rows, compared = listed(p, on_grid(p, panel, "adjust_factor"), second_factor(p, args.data), on_grid(p, panel, "is_st"), third_source(pd.read_parquet(source / THIRD), last),
                            pd.read_csv(args.data / ERRATA))
    with aside(args.out) as unfinished:
        rows.to_parquet(unfinished / STEPS, index=False)
        sha = hash_file(unfinished / STEPS)
        DataManifest(dataset_name="factor_step_differences", vendor="derived", fetch_time=utc_now_iso(), start_date=str(p.sessions[0].date()), end_date=str(p.sessions[-1].date()),
                     symbols=tuple(sorted(rows["symbol"].unique())), universe="Shanghai and Shenzhen A shares of the certified panels, delisted ones included", raw_paths=tuple(INPUTS),
                     output_paths=(STEPS,), row_count=len(rows), column_count=len(COLUMNS), content_hashes={STEPS: sha}, warnings=("a_list_of_differences_not_of_errors",),
                     extra={**code, "code_sha256": unchanged(before, lambda: pinned(args.data), loaded), "file_sha256": sha, "inputs": before, "rule": RULE, "compared": compared,
                            "rows": about(rows)}).write(unfinished / MANIFEST)
        os.replace(unfinished, args.out)
    print(args.out / STEPS, len(rows), "rows", sha, json.dumps({**compared, **about(rows)}, indent=1))


# -- where the listed days lie --------------------------------------------------------------------------------

def label_windows(own: np.ndarray, day: int, horizon: int, last: int) -> np.ndarray:
    """The signal days whose label of ``horizon`` holds the step of ``day``. ``own``: the sessions on which the stock has a row, in order. The rule of the labels: bought at the close of
    the stock's next row, sold ``horizon`` of its rows later, and no label when that is after session ``last``. A step on the day of buying is not in it."""
    at = int(np.searchsorted(own, day))
    signal = np.arange(max(at - 1 - horizon, 0), max(at - 1, 0))
    signal = signal[signal + 1 + horizon < len(own)]
    return own[signal][own[signal + 1 + horizon] <= last]


def touched(rows: pd.DataFrame, p: pi.Trading, has_row: np.ndarray, scored: np.ndarray, first: int, every: int = 5) -> dict:
    """``scored``: stocks x sessions from ``first``. A stock-day counts once, however many listed days it holds."""
    whole = np.zeros(p.close.shape, bool)
    whole[:, first:] = scored
    year, last, out = p.sessions.year.to_numpy(), len(p.sessions) - 1, {}
    place = [(p.symbols.get_loc(s), p.sessions.get_loc(d), gap) for s, d, gap in zip(rows["symbol"], rows["trade_date"], off(rows)) if d <= p.sessions[-1]]
    total = {int(y): int(whole[:, year == y].sum()) for y in np.unique(year[first:])}
    for name, more_than in (("more than 0.5%", LARGER_THAN), ("more than 2%", 0.02), ("every listed day", -1.0)):
        chosen = [(i, j) for i, j, gap in place if gap > more_than or more_than < 0]
        here: dict = {"listed days": len(chosen)}
        for kind in (*(f"label of {h} sessions" for h in HORIZONS), "own last 250 sessions"):
            hit = np.zeros_like(whole)
            for i, j in chosen:
                hit[i, label_windows(np.flatnonzero(has_row[i]), j, int(kind.split()[2]), last) if kind.startswith("label") else slice(j, j + OWN)] = True
            hit &= whole
            here[kind] = {"scored stock-days": int(hit.sum()), "share": float(hit.sum() / whole.sum()), "by_year": {int(y): int(hit[:, year == y].sum()) for y in np.unique(year[first:])}}
        before = np.zeros_like(whole)
        for i, j in chosen:
            before[i, max(j - BEFORE, 0):j] = True
        before &= whole
        here[f"scored in the {BEFORE} sessions before"] = {"any session": int(before.sum()), "signal days of the training grid": int(before[:, first::every].sum()),
                                                           "listed days with one": sum(bool(whole[i, max(j - BEFORE, 0):j].any()) for i, j in chosen)}
        out[name] = here
    return {"scored stock-days": int(whole.sum()), "by_year": total, "rows": out}


def cmd_count(args: argparse.Namespace) -> None:
    from quantagent.research.alpha_books import eligible

    if (target := args.out / COUNTS).exists():
        raise SystemExit(f"refusing to overwrite: {target} is there")
    code, sha, made = code_state(), hash_file(args.out / STEPS), json.loads((args.out / MANIFEST).read_text(encoding="utf-8"))["extra"]
    if sha != made["file_sha256"]:
        raise SystemExit("the list is not that of its manifest")
    inputs = pinned(args.data)
    if {name: made["inputs"].get(name) for name in INPUTS} != INPUTS:
        raise SystemExit("the list was made from other inputs")
    rows = pd.read_parquet(args.out / STEPS)
    p, panel = panels(args.data)
    first = table.first_of(p.sessions)
    has_row = on_grid(p, panel.assign(there=panel["gap_classification"].isin([GAP_TRADED, GAP_NO_TRADE]).astype(float)), "there") == 1
    found = touched(rows[rows["third_supports"] != "ours"], p, has_row, table.scored(p, panel, first, eligible), first)
    share = found["rows"][f"more than {LARGER_THAN:.1%}"]["label of 60 sessions"]["share"]
    if pinned(args.data) != inputs:
        raise SystemExit("an input changed during the run")
    write_json(target, {"list": {"file": STEPS, "sha256": sha}, "inputs": inputs, "which": "the listed days on which the third source does not support ours, no third source included", **found,
                        "limit for the label of 60 sessions": {"share": share, "at_most": LIMIT_60, "within": share <= LIMIT_60}, **code})
    print(target, hash_file(target), json.dumps(found, indent=1), share, share <= LIMIT_60)


# -- the extreme values ---------------------------------------------------------------------------------------

_YEAR_LONG = (250, 0)
#: the sessions before the signal day t whose step an item sees: a > d >= b counted back from t. Items that see no factor are not here.
SEES: dict[str, tuple[tuple[int, int], ...]] = {
    **{f"ami_{k}": ((k, 0),) for k in (20, 120, 250)}, **dict.fromkeys(("iv_20", "tv_20", "isc_20", "ts_20", "cs_20", "beta_dm_20", "max5_20", "max1_20", "r_20_0"), ((20, 0),)),
    **dict.fromkeys(("iv_250", "beta_250", "beta_down_250", "high_250"), (_YEAR_LONG,)), **dict.fromkeys(("iv_w3", "beta_w3", "price_delay"), ((750, 0),)), "beta_fp": ((750, 0),),
    **dict.fromkeys(("beta_ret", "beta_lrc", "beta_m36", "beta_tail"), ((740, 0),)), **dict.fromkeys(("beta_lcc", "beta_lcr", "beta_net"), ((780, 0),)),
    **{name: (ends,) for name, ends in pi.PAST.items()}, "momentum_change": ((260, 20),), "season_other_1": ((230, 0),), "season_23": ((500, 480), (750, 730)),
    "season_other_23": ((480, 250), (730, 500)), "industry_250_20": ((250, 20),), "industry_120": ((120, 0),), "industry_leaders_20": ((20, 0),)}
OF_PEERS = {name for name in pi.ITEMS if name.startswith("industry_")}


def behind(extremes: Mapping[str, list[dict]], rows: pd.DataFrame, p: pi.Trading) -> dict[str, list[tuple[str, str]]]:
    """For every item the listed days that lie in the window of one of its extreme values; for an industry's mean those of all its stocks in the universe that day.
    A listed day in a halt counts on the stock's next trade, where its step is in the prices; it keeps its own name."""
    of: dict[int, list[tuple[int, str]]] = {}
    for symbol, day in zip(rows["symbol"], rows["trade_date"]):
        if day <= p.sessions[-1]:
            i, d = p.symbols.get_loc(symbol), p.sessions.get_loc(day)
            if len(trades := np.flatnonzero(p.traded[i, d:])):
                of.setdefault(i, []).append((d + int(trades[0]), str(day.date())))
    out = {}
    for item, cells in extremes.items():
        found = set()
        for cell in cells:
            i, t = p.symbols.get_loc(cell["symbol"]), p.sessions.get_loc(pd.Timestamp(cell["day"]))
            for k in np.flatnonzero((p.industry[:, t] == p.industry[i, t]) & p.universe[:, t]) if item in OF_PEERS else (i,):
                found |= {(p.symbols[k], day) for d, day in of.get(int(k), ()) if any(a > t - d >= b for a, b in SEES.get(item, ()))}
        out[item] = sorted(found)
    return out


def not_named(needed: Mapping[str, list[tuple[str, str]]], causes: Mapping[str, dict], mark: str = "已知缺陷（1）") -> list[str]:
    return [f"{item}: {symbol} {day}" for item, days in needed.items() for symbol, day in days
            if mark not in causes[item]["cause"] or symbol not in causes[item]["cause"] or day not in causes[item]["cause"]]


def cmd_extremes(args: argparse.Namespace) -> None:
    checks = args.data / pi.FOLDER / table.CHECKS
    needed = behind({name: x["extremes"] for name, x in json.loads(checks.read_text(encoding="utf-8"))["P4"].items()}, pd.read_parquet(args.out / STEPS), pi.trading(**table.read(args.data)))
    print(json.dumps({"checks_sha256": hash_file(checks), "list_sha256": hash_file(args.out / STEPS), "behind": {k: v for k, v in needed.items() if v}}, indent=1))
    if args.causes is None:
        raise SystemExit("nothing was checked: --causes is missing")
    causes = json.loads(args.causes.read_text(encoding="utf-8"))["items"]
    if missing := not_named(needed, causes):
        raise SystemExit(f"not named among the causes: {missing}")
    print(f"every one of {sum(map(len, needed.values()))} listed days is named in", args.causes, hash_file(args.causes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "count", "extremes"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--causes", type=Path)
    args = parser.parse_args()
    args.out = args.data / FOLDER
    {"build": cmd_build, "count": cmd_count, "extremes": cmd_extremes}[args.command](args)


if __name__ == "__main__":
    main()
