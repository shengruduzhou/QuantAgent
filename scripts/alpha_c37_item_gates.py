#!/usr/bin/env python3
"""The data gates of the seven items of ALPHA_C37 that ALPHA_C36 defines: its section 3, gates 1, 4, 6, 7 and 8 for the three from the numbers of shareholders, gates 1, 3, 7
and 8 for the four from the company notices.

    python scripts/alpha_c37_item_gates.py holders --out FILE
    python scripts/alpha_c37_item_gates.py notices --table U0/notices.parquet --classes U0/READING.json --out FILE

Reads the table of reports or of notices, the security master and, of the first round's store, the universe and the market value. No label, no price after a signal day and no
return is opened. An item that has not passed is switched off in configs/alpha_c37_takes_part.json. The limits are those of the text, written there before any coverage was seen."""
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
NOT_ZERO = 30                                                                # gate 8 of the notices: as many more stock-days for each item, on which it is not zero
HALF_A_YEAR, A_YEAR = 125, 250                                               # sessions, as the text has them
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


def by_hand_of_notices(own: pd.DataFrame, day: pd.Timestamp, sessions: pd.DatetimeIndex) -> dict[str, float]:
    """Gate 8: the four items of one stock on one day from its own rows of the table, written from the text and not from ``notice_items``."""
    counted = []                                                              # calendar day, sessions after it up to the day, classes, stage
    for row in own.itertuples():
        told = pd.Timestamp(row.available_at).normalize()
        if row.kind == "notice" and told < day:
            counted.append((told, int(((sessions > told) & (sessions <= day)).sum()), f"||{row.classes}||", row.stage))

    def days_of(name: str, within: int, but: str | None = None) -> list[pd.Timestamp]:
        return [told for told, age, classes, stage in counted if f"||{name}||" in classes and 1 <= age <= within and stage != but]

    plans = days_of("reduction_plan", HALF_A_YEAR)
    over = [told for told, _, classes, stage in counted if "||reduction_done||" in classes and stage in ("ended", "result")]
    return {"reduction_running": float(bool(plans) and not any(told > max(plans) for told in over)),
            "company_buying": float(bool(days_of("buyback_plan", HALF_A_YEAR, "ended") + days_of("holding_increase", HALF_A_YEAR, "ended"))),
            "inquiry": float(bool(days_of("exchange_inquiry", A_YEAR))), "investigation": float(bool(days_of("investigation_penalty", A_YEAR)))}


def notice_gates(store: Store, whole: inputs.Sources, against: dict[str, list[str]]) -> dict:
    """The result for the items of ``whole.notices``. ``against``: what ``notices_open`` has against each of them, which are gates 1 and 3.

    Gate 7 compares every stock on every day, in the universe or not; the column of an item is made from its values of the same day alone. That the notices themselves were
    read and sorted without later ones is the gate ``7_cut`` of the table."""
    symbols, sessions, universe = store.symbols, store.sessions, np.asarray(store["universe"])
    values, years = inputs.notice_items(whole.notices, symbols, sessions), sessions.year.to_numpy()

    differ: dict[str, dict[str, int]] = {name: {} for name in values}
    for day in map(pd.Timestamp, runner.KNOWN):
        n = int(sessions.searchsorted(day, side="right"))
        for name, x in inputs.notice_items(files.sources_until(whole, day).notices, symbols, sessions[:n]).items():
            differ[name][str(day.date())] = int((x != values[name][:, :n]).sum())

    row, column = np.nonzero(universe & np.isin(years, YEARS))
    draw = np.random.default_rng(SEED)
    drawn, more = set(draw.choice(len(row), PAIRS, replace=False).tolist()), {}
    for name, x in values.items():                                            # none of the 300 counts among these
        where = np.setdiff1d(np.flatnonzero(x[row, column]), sorted(drawn))
        more[name] = draw.choice(where, min(NOT_ZERO, len(where)), replace=False).tolist()
    wrong, of, nothing = {name: [] for name in values}, dict(tuple(whole.notices.groupby("symbol"))), whole.notices.iloc[:0]
    for at in sorted(drawn.union(*more.values())):
        symbol, t = symbols[row[at]], column[at]
        for name, value in by_hand_of_notices(of.get(symbol, nothing), sessions[t], sessions).items():
            if value != (stored := values[name][row[at], t]):
                wrong[name].append({"symbol": symbol, "day": str(sessions[t].date()), "stored": stored, "by hand": value})

    def share(x: np.ndarray, year: int, exchange: str) -> float:
        cells = universe & (years == year) & symbols.str.endswith(exchange)[:, None]
        return float(x[cells].mean()) if cells.any() else np.nan

    items = {}
    for name, x in values.items():
        one = {"gates 1 and 3": not against[name], "against it": against[name], "gate 7": not any(differ[name].values()), "cells that differ on the cut days": differ[name],
               "gate 8": not wrong[name] and len(more[name]) == NOT_ZERO, "stock-days drawn because it is not zero": len(more[name]), "differences by hand": wrong[name],
               "share of the universe": {str(year): {"Shanghai": share(x, year, ".SH"), "Shenzhen": share(x, year, ".SZ")} for year in YEARS}}
        items[name] = one | {"passed": all(one[gate] for gate in ("gates 1 and 3", "gate 7", "gate 8"))}
    return items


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


def first_store() -> tuple[Store, dict[str, str]]:
    """The first round's store, of which four files are read here, and their sha256."""
    store = Store(runner.earlier.FIRST / "store")
    pinned, read = runner.read_json(runner.earlier.STORE), ("symbols.parquet", "sessions.parquet", "universe.npy", "market_cap.npy")
    if wrong := [name for name in read if hash_file(store.folder / name) != pinned[name]]:
        raise SystemExit(f"not the store of the first round: {wrong}")
    return store, {name: pinned[name] for name in read}


def of_holders() -> dict:
    if (digest := hash_file(DATA / TABLE)) != SHA256:                          # gate 1
        raise SystemExit(f"{TABLE} has sha256 {digest}, not the one of the text")
    master = pd.read_parquet(DATA / "u0/security_master.parquet", columns=["symbol", "delisting_date"]).drop_duplicates("symbol").set_index("symbol")["delisting_date"]
    store, pinned = first_store()
    return {"table": {"file": TABLE, "sha256": digest}, "store": pinned, "limits": {"each year": IN_A_YEAR, "each third": IN_A_THIRD, "exchanges apart": APART, "delisted to the others": OF_THE_OTHERS},
            "items": gates(store, files.sources(DATA, {"holders": DATA / TABLE}), pd.to_datetime(master))}


def of_notices(table: str, classes: str) -> dict:
    """``table``, with the builder's verdict.json beside it, and ``classes``, the reading of the classes: both under the data folder."""
    about = {"table": table, "verdict": str(Path(table).with_name("verdict.json")), "notice classes": classes}
    verdict, read = DATA / about["verdict"], DATA / classes
    store, pinned = first_store()
    items = notice_gates(store, files.sources(DATA, {"notices": DATA / table}), {name: files.notices_open(verdict, read, DATA / table, [name]) for name in inputs.NOTICES})
    return {**{part: {"file": file, "sha256": hash_file(DATA / file) if (DATA / file).is_file() else None} for part, file in about.items()}, "store": pinned,
            "limits": {"stock-days on which an item is not zero": NOT_ZERO}, "items": items}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_subparsers(dest="which", required=True)
    for name in ("holders", "notices"):
        one = which.add_parser(name)
        one.add_argument("--out", type=Path, required=True)
        if name == "notices":
            one.add_argument("--table", required=True, help="notices.parquet, as a path under the data folder")
            one.add_argument("--classes", required=True, help="the result of the blind reading of the classes, likewise")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to write over {args.out}")
    found = of_holders() if args.which == "holders" else of_notices(args.table, args.classes)
    items = found["items"]
    said = {"passed": all(one["passed"] for one in items.values()), "made at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "stock-days by hand": PAIRS, "seed": SEED, **found}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(said, indent=1, ensure_ascii=False, default=float))
    for name, one in items.items():
        print(name, "PASS" if one["passed"] else "FAIL", {gate: one[gate] for gate in one if gate.startswith("gate")})


if __name__ == "__main__":
    main()
