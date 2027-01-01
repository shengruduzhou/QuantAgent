#!/usr/bin/env python3
"""The data gates of the three items of ALPHA_C37 that are made from the numbers of shareholders: ALPHA_C36 section 3, gates 1, 4, 6, 7 and 8.

    python scripts/alpha_c37_holder_gates.py --out FILE

Reads the table of reports, the security master and, of the first round's store, the universe and the market value. No label, no price after a signal day and no return is
opened. An item that has not passed is switched off in configs/alpha_c37_takes_part.json. The limits are those of the text, written there before any coverage was seen."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import alpha_c37 as runner  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research.alpha_steps import Store  # noqa: E402

files, DATA = runner.files, runner.first.DATA
TABLE, SHA256 = "u0/fundamentals/holders_v5/holders.parquet", "99cd5bba42725edafbc82b9be56ae72ca5ebdc1bc0fdc76cdf2330afc2d3ffff"
YEARS = range(2016, 2026)
IN_A_YEAR, IN_A_THIRD, APART, OF_THE_OTHERS = 0.80, 0.75, 0.05, 0.90          # gate 4: each year, each third of market value, Shanghai against Shenzhen; gate 6
A_YEAR_LISTED = ("holders_number_change", "report_earlier")                  # gate 4 counts these where a stock has been listed for 365 days
PAIRS, SEED = 300, 36                                                        # gate 8
DUE = ((4, 30), (8, 31), (10, 31))


def coverage(there: np.ndarray, could: np.ndarray, cap: np.ndarray, years: np.ndarray, shanghai: np.ndarray, gone: np.ndarray) -> dict:
    """Gates 4 and 6 for one item. ``there``: it has a value; ``could``: the stock-days that count."""
    def share(rows: np.ndarray, days: np.ndarray, among: np.ndarray = could) -> float:
        whole = among[np.ix_(rows, days)]
        return float((there[np.ix_(rows, days)] & whole).sum() / max(whole.sum(), 1))

    third = np.full(could.shape, -1, dtype=np.int8)
    for t in range(could.shape[1]):
        own = np.flatnonzero(could[:, t])
        if len(own):
            third[own, t] = pd.qcut(pd.Series(cap[own, t]).rank(method="first"), 3, labels=False).fillna(-1)          # without a market value it is in no third
    everyone, out = np.ones(len(could), bool), {}
    for year in YEARS:
        days = np.flatnonzero(years == year)
        out[str(year)] = {"all": share(everyone, days), "thirds of market value": [share(everyone, days, could & (third == n)) for n in range(3)], "Shanghai": share(shanghai, days), "Shenzhen": share(~shanghai, days)}
    inside = np.flatnonzero(np.isin(years, YEARS))
    later, others = share(gone, inside), share(~gone, inside)
    return {"by year": out, "companies delisted later": later, "all others": others,
            "gate 4": all(one["all"] >= IN_A_YEAR and min(one["thirds of market value"]) >= IN_A_THIRD and abs(one["Shanghai"] - one["Shenzhen"]) <= APART for one in out.values()),
            "gate 6": later >= OF_THE_OTHERS * others}


def by_hand(reports: pd.DataFrame, listed: pd.Timestamp, cap: float, day: pd.Timestamp) -> dict[str, float]:
    """Gate 8: the three items of one stock on one day from its own rows of the table, written from the text and not from ``holder_items``."""
    nothing = dict.fromkeys(inputs.HOLDERS, np.nan)
    known = reports[reports["available_at"] <= day]
    if known.empty:
        return nothing
    last = known.loc[known["report_period"].idxmax()]
    end_of_due = max(pd.Timestamp(y, {4: 3, 8: 6, 10: 9}[m], {4: 31, 8: 30, 10: 30}[m]) for y in (day.year - 1, day.year) for m, d in DUE if pd.Timestamp(y, m, d) < day)
    if last["report_period"] < end_of_due:                                    # a report that the law wanted by now is not there
        return nothing
    out, number = dict(nothing), last["holders"] if last["quality_status"] == "OK" and pd.notna(last["holders"]) and last["holders"] > 0 else None
    if number:
        out["value_per_holder"] = float(np.log(cap) - np.log(float(number)))
        earlier = reports[(reports["report_period"] < last["report_period"]) & (reports["available_at"] <= last["available_at"]) & (reports["quality_status"] == "OK") & (reports["holders"] > 0)]
        if len(earlier) and day - listed >= pd.Timedelta(days=365):
            before = earlier.loc[earlier["report_period"].idxmax()]
            fresh = pd.isna(last["same_number_quarters_ago"]) and pd.isna(before["same_number_quarters_ago"])
            if fresh and (last["report_period"] - before["report_period"]).days <= 200 and pd.notna(last["ratio_to_previous"]):
                own, printed = float(number) / float(before["holders"]), float(last["ratio_to_previous"])          # the table keeps four decimals of it, and the text names that column
                out["holders_number_change"] = float(np.log(printed if abs(own - printed) <= 5.1e-5 else own))
    year_before = reports[(reports["report_period"] == last["report_period"] - pd.DateOffset(years=1)) & (reports["available_at"] <= last["available_at"])]
    if len(year_before):
        then = year_before.iloc[0]
        out["report_earlier"] = float((then["ann_date"] - then["report_period"]).days - (last["ann_date"] - last["report_period"]).days)
    return out


def gates(store: Store, whole: inputs.Sources, delisted: pd.Series) -> dict:
    """The result for the items of ``whole.holders`` on the universe of ``store``."""
    symbols, sessions = store.symbols, store.sessions
    universe, cap = np.asarray(store["universe"]), np.asarray(store["market_cap"], dtype=float)
    values, _ = inputs.holder_items(whole.holders, cap, whole.listed, symbols, sessions)
    since = whole.listed.reindex(symbols).to_numpy(dtype="datetime64[ns]")
    a_year = (sessions.to_numpy() - since[:, None]) / np.timedelta64(1, "D") >= 365
    shanghai, gone, years = symbols.str.endswith(".SH"), delisted.reindex(symbols).notna().to_numpy(), sessions.year.to_numpy()
    items = {name: coverage(np.isfinite(x), universe & a_year if name in A_YEAR_LISTED else universe, cap, years, shanghai, gone) for name, x in values.items()}

    differ: dict[str, dict[str, int]] = {name: {} for name in values}
    for day in map(pd.Timestamp, runner.KNOWN):                               # gate 7: every day up to it, from what had been published by its evening
        n, known = int(sessions.searchsorted(day, side="right")), files.sources_until(whole, day)
        then, _ = inputs.holder_items(known.holders, cap[:, :n], known.listed, symbols, sessions[:n])
        for name, x in then.items():
            old = values[name][:, :n]
            differ[name][str(day.date())] = int((~((x == old) | np.isnan(x) & np.isnan(old)) & universe[:, :n]).sum())

    row, column = np.nonzero(universe & np.isin(years, YEARS))
    drawn, wrong = np.random.default_rng(SEED).choice(len(row), PAIRS, replace=False), {name: [] for name in values}
    of, filled = dict(tuple(whole.holders.groupby("symbol"))), dict.fromkeys(values, 0)
    for s, t in zip(row[drawn], column[drawn]):
        mine = by_hand(of.get(symbols[s], whole.holders.iloc[:0]), pd.Timestamp(since[s]), cap[s, t], sessions[t])
        for name, value in mine.items():
            stored = values[name][s, t]
            filled[name] += bool(np.isfinite(stored))
            if not (np.isnan(value) and np.isnan(stored) or abs(value - stored) <= 1e-9 * max(1.0, abs(stored))):
                wrong[name].append({"symbol": symbols[s], "day": str(sessions[t].date()), "stored": stored, "by hand": value})
    for name, one in items.items():
        one |= {"gate 7": not any(differ[name].values()), "cells that differ on the cut days": differ[name], "gate 8": not wrong[name] and filled[name] > 0, "stock-days with a value of those drawn": filled[name],
                "differences by hand": wrong[name]}
        one["passed"] = all(one[f"gate {n}"] for n in (4, 6, 7, 8))
    return items


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to write over {args.out}")
    if (digest := hash_file(DATA / TABLE)) != SHA256:                          # gate 1
        raise SystemExit(f"{TABLE} has sha256 {digest}, not the one of the text")
    master = pd.read_parquet(DATA / "u0/security_master.parquet", columns=["symbol", "delisting_date"]).drop_duplicates("symbol").set_index("symbol")["delisting_date"]
    store = Store(runner.earlier.FIRST / "store")
    pinned, read = runner.read_json(runner.earlier.STORE), ("symbols.parquet", "sessions.parquet", "universe.npy", "market_cap.npy")
    if wrong := [name for name in read if hash_file(store.folder / name) != pinned[name]]:
        raise SystemExit(f"not the store of the first round: {wrong}")
    items = gates(store, files.sources(DATA, {"holders": DATA / TABLE}), pd.to_datetime(master))
    said = {"passed": all(one["passed"] for one in items.values()), "table": {"file": TABLE, "sha256": digest}, "made at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "store": {name: pinned[name] for name in read},
            "limits": {"each year": IN_A_YEAR, "each third": IN_A_THIRD, "exchanges apart": APART, "delisted to the others": OF_THE_OTHERS}, "stock-days by hand": PAIRS, "seed": SEED, "items": items}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(said, indent=1, ensure_ascii=False, default=float))
    for name, one in items.items():
        print(name, "PASS" if one["passed"] else "FAIL", {f"gate {n}": one[f"gate {n}"] for n in (4, 6, 7, 8)}, f"least of a year {min(y['all'] for y in one['by year'].values()):.4f}")


if __name__ == "__main__":
    main()
