"""Company characteristics of the literature (``factors.company_items``): their event table and its checks.

  build   <data>/u0/fundamentals/company_items_v1/r7/company_events.parquet, from exactly the inputs of ``daily_v4`` and, of the reports
          of 2009-12-31 to 2013-09-30, the readings of the years that passed their check (``u0_older_reports.py judge``)
  check   the gates C1, C2, C4 and C5, and C3 against the plain program of the tests, to checks.json beside it

No return after a signal day is read, nothing is judged. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.factors import company_items as ci
from quantagent.factors.company_fields import AGE, LAST_DAY
from quantagent.research.company_fields_gates import CUTS, with_rests
from scripts.u0_fundamentals_build import code_state, save

DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
DAILY = "u0/fundamentals/daily_v4/company_fields"
DAILY_MANIFEST = "5232c2e702d592f51df23b964ce03d2d9b2cdccc7293231b9cdb98026cc2a5cb"
REPORTS = ("u0/fundamentals/v6_20261226a/periodic_reports.parquet", "u0/fundamentals/addendum_20261226b/periodic_reports.parquet")
READINGS = ("u0/fundamentals/v6_20261226a/first_reported_values.parquet", "u0/fundamentals/addendum_20261226b/first_reported_values.parquet")
RESTS = "u0/fundamentals/rests_20261226b/figures.parquet"
#: the readings of the older reports, their broken figures and the verdict on every report year, with the sha256 they were judged with
OLDER = {f"u0/fundamentals/older_v1/{name}": "" for name in ("readings.parquet", "rests.parquet", "check/judgement.json")}
OLDER_END = pd.Timestamp("2013-09-30")
#: (announcement, figure, as read, as printed): the reader took yuan for ten thousand yuan. The filing says "经营活动产生的现金流量净额 5,879,111.86"
#: under "（元）" and "587.91万元" in its text (300048.SZ, annual report of 2014). Found by C5; ``daily_v4`` does not use this figure
MISREAD = (("1200746265", "operating_cash_flow", 58791118600.0, 5879111.86),)
SHARED = {"roe_q": "roe_q", "ep_q": "earnings_yield_q", "roa_change_4q": "roa_change_4q", "days_since_report": AGE}
FIRST_SCORED = np.datetime64("2016-01-01")       # the first day of the study that asks for a value
QUANTILES, EXTREMES = (0.001, 0.01, 0.5, 0.99, 0.999), 20
PAIRS, SEED, TOLERANCE = 400, 33, 1e-6           # of the value; 1e-12 near zero, where a sum of logarithms leaves its rounding


def inputs(data: Path) -> dict[str, str]:
    """sha256 of every input, which must be the one that ``daily_v4`` was built from."""
    manifest = data / f"{DAILY}.manifest.json"
    if hash_file(manifest) != DAILY_MANIFEST:
        raise SystemExit(f"{manifest} is not the pinned one")
    wanted = json.loads(manifest.read_text(encoding="utf-8"))["extra"]["inputs_sha256"]
    out = {p: hash_file(data / p) for p in (*REPORTS, *READINGS, RESTS, *ci.READ_AGAIN)}
    if other := [p for p, digest in out.items() if wanted.get(p) != digest]:
        raise SystemExit(f"not the inputs of daily_v4: {other}")
    older = {p: hash_file(data / p) for p in OLDER}
    if older != OLDER:
        raise SystemExit(f"not the older readings that were judged: {older}")
    return out | older


def older_readings(readings: pd.DataFrame, rests: pd.DataFrame, judgement: dict) -> pd.DataFrame:
    """The readings of the report years that passed, whole; a year that failed gives none."""
    if judgement["status"] != "JUDGED":
        raise ValueError("the older readings are not judged")
    if readings["report_period"].max() > OLDER_END:
        raise ValueError("an older reading in the time of the others")
    passed = [int(year) for year, verdict in judgement["years"].items() if verdict["passed"]]
    return with_rests(readings, rests)[lambda f: f["report_period"].dt.year.isin(passed)]


def accounts(data: Path) -> dict[str, pd.DataFrame]:
    """What ``ci.events`` takes: the first publications and the figures read in them, as in ``daily_v4`` and before them the older ones, the shares and the ex-days."""
    last = [("available_at", "<=", LAST_DAY)]
    keys = ["symbol", "report_period", "ann_date", "available_at"]
    reports, readings = (pd.concat([pd.read_parquet(data / p, columns=columns, filters=last) for p in paths], ignore_index=True)
                         for paths, columns in ((REPORTS, keys), (READINGS, [*keys, "announcementId", *ci.FIGURES])))
    readings = with_rests(readings, pd.read_parquet(data / RESTS))
    for announcement, figure, read, printed in MISREAD:
        at = readings["announcementId"].astype(str).eq(announcement)
        if readings.loc[at, figure].tolist() != [read]:
            raise SystemExit(f"{announcement} no longer reads {read}")
        readings.loc[at, figure] = printed
    older = older_readings(*(pd.read_parquet(data / p) for p in list(OLDER)[:2]), json.loads((data / list(OLDER)[2]).read_text(encoding="utf-8")))
    readings = pd.concat([older[readings.columns], readings], ignore_index=True)
    shares = pd.read_parquet(data / ci.READ_AGAIN[0], columns=["symbol", "effective_date", "available_at", "notice_date", "total_shares", "listed_a_shares", "quality_status"])
    return {"reports": reports, "readings": readings, "shares": shares, "splits": ci.read_splits(data)}


def cmd_build(args) -> None:
    before, code = inputs(args.data), code_state()
    if args.out.exists():
        raise SystemExit(f"refusing to write into {args.out}")
    table = ci.events(**accounts(args.data))
    if before != inputs(args.data):
        raise SystemExit("an input changed during the build; nothing was written")
    save(table, args.out / "company_events.parquet", vendor="derived", pit_violations=int((table["report_available_at"] > table["available_at"]).sum()
                                                                                         + (table["ann_date"] >= table["available_at"]).sum()),
         warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered",), raw=tuple(args.data / p for p in before),
         extra={**code, "inputs_sha256": before, "units": ci.UNITS, "misread_corrected": MISREAD, "items": {k: vars(v) for k, v in ci.ITEMS.items()}})


def same_as_daily(daily: ci.Daily, data: Path) -> dict:
    """C1: the three items and the age of the report, on every row of ``daily_v4``. It has no readings before the annual reports of 2013: a value
    it lacks may stand here on a day before ``FIRST_SCORED``, on no later one."""
    p, out = daily.prices, {}
    for name, column in SHARED.items():
        theirs = pd.read_parquet(data / f"{DAILY}.parquet", columns=["symbol", "trade_date", column])
        row, column = p.symbols.get_indexer(theirs["symbol"]), p.sessions.get_indexer(theirs["trade_date"])
        ours, value = daily.item(name), theirs.iloc[:, 2].to_numpy(dtype=np.float32)
        found = ours[row, column]
        new = np.isfinite(found) & np.isnan(value)
        late = new & (theirs["trade_date"].to_numpy() >= FIRST_SCORED)
        elsewhere = np.isfinite(ours).sum() - np.isfinite(found).sum()
        out[name] = {"rows": len(theirs), "outside_the_grid": int(((row < 0) | (column < 0)).sum()), "filled": int(np.isfinite(value).sum()),
                     "differences": int((np.isfinite(value) & (found != value)).sum()), "only_here": int(new.sum()), "only_here_from_2016_on": int(late.sum()), "values_without_a_row_there": int(elsewhere)}
    good = all(x["rows"] == int(np.isfinite(p.close).sum()) and x["filled"] > 0 and not (x["differences"] or x["only_here_from_2016_on"] or x["outside_the_grid"] or x["values_without_a_row_there"])
               for x in out.values())
    return {"passed": good, "items": out}


def truncated(daily: ci.Daily, frames: dict[str, pd.DataFrame], membership: pd.DataFrame, cuts=(pd.Timestamp("2013-08-30"), *CUTS)) -> dict:
    """C2: built from what was published by a day, every value up to it is the same."""
    out, shares = {}, frames["shares"]
    for cut in cuts:
        part = daily.prices.until(cut)
        known = shares[shares["available_at"] <= cut]
        total = ci.shares_asof(known, part.sessions, part.symbols, "total_shares").T
        listed = [ci.shares_asof(s, part.sessions, part.symbols, "listed_a_shares").T for s in (known, shares)]
        with np.errstate(divide="ignore", invalid="ignore"):
            part = ci.Prices(part.symbols, part.sessions, part.close, part.factor, part.turnover * (listed[1] / listed[0]), total, part.traded, part.universe, part.split,
                             *ci.industries(membership[membership["available_at"] <= cut], part.sessions, part.symbols))
        same_shares = np.array_equal(*listed, equal_nan=True)
        then = ci.Daily(ci.events(**{k: f[f[of] <= cut] for (k, f), of in zip(frames.items(), ("ann_date", "ann_date", "available_at", "trade_date"))}), part)
        n, cells, unequal = len(part.sessions), {}, {}
        for name in ci.ITEMS:
            one, other = daily.item(name)[:, :n], then.item(name)
            cells[name] = int(np.isfinite(other).sum())
            if differ := int((~((one == other) | np.isnan(one) & np.isnan(other))).sum()):
                unequal[name] = differ
        out[str(cut.date())] = {"sessions": n, "listed_shares_same": same_shares, "differences": unequal, "filled": cells}
    # the readings begin with 2009 and the prices with 2012: at the first cut neither four years of the one nor three of the other are there
    good = all(not c["differences"] and c["listed_shares_same"] and (day == str(cuts[0].date()) or all(c["filled"].values())) for day, c in out.items())
    return {"passed": bool(out) and good, "cuts": out}


def against_the_plain_program(daily: ci.Daily, frames: dict[str, pd.DataFrame], membership: pd.DataFrame) -> dict:
    """C3: 400 random (company, day) pairs of the universe from 2015 on, every item, by the program in tests/factors/test_company_items.py."""
    from tests.factors.test_company_items import Company, industry_on, plain, with_growth_rank, with_industry, yearly_growth

    p, rng = daily.prices, np.random.default_rng(SEED)
    late = p.sessions.searchsorted(pd.Timestamp("2015-01-01"))
    row, column = np.nonzero(p.universe[:, late:])
    pick = rng.choice(len(row), PAIRS, replace=False)
    row, column = row[pick], column[pick] + late
    ours = {name: daily.item(name)[row, column] for name in (*ci.ITEMS, *ci.STEPS)}
    companies, theirs, returns, sessions = {}, [], _universe_returns(p), list(p.sessions)
    of = [dict(tuple(f.groupby("symbol"))) for f in (*(frames[k] for k in ("reports", "readings", "shares")), membership)]

    def company(i: int) -> Company:
        if i not in companies:
            symbol = p.symbols[i]
            companies[i] = Company(*(f.get(symbol) for f in of[:3]), sessions, p.close[i], p.factor[i], p.turnover[i], p.traded[i], returns, p.split[i], of[3].get(symbol))
        return companies[i]

    for i, j in zip(row, column):
        day = sessions[j]
        own, code = plain(company(i), day), industry_on(company(i), day)
        peers = [plain(company(n), day) for n in np.nonzero(p.universe[:, j])[0] if code is not None and industry_on(company(n), day) == code]
        everyone = [yearly_growth(company(n), day) for n in np.nonzero(p.universe[:, j])[0]]
        theirs.append(with_growth_rank(with_industry(own, peers), yearly_growth(company(i), day) if p.universe[i, j] else None, everyone))
    out, worst = {}, []
    for name in ours:
        a, b = ours[name].astype(float), np.array([x[name] for x in theirs], dtype=float)
        gap = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
        near = (gap <= TOLERANCE) | (np.abs(a - b) <= 1e-12)
        bad = ~(near | np.isnan(a) & np.isnan(b))
        out[name] = {"both": int((np.isfinite(a) & np.isfinite(b)).sum()), "disagree": int(bad.sum()), "largest": float(np.nanmax(gap, initial=0))}
        worst += [[name, p.symbols[row[k]], str(p.sessions[column[k]].date()), a[k], b[k]] for k in np.nonzero(bad)[0][:5]]
    return {"passed": all(x["disagree"] == 0 and x["both"] > 0 for x in out.values()), "pairs": len(row), "seed": SEED, "items": out, "disagreements": worst}


def _universe_returns(p: ci.Prices) -> dict:
    """{day: return of the universe weighted by the market value of their last session with a trade}, a session at a time."""
    out, last, size = {}, np.full(len(p.symbols), np.nan), np.full(len(p.symbols), np.nan)
    for j, day in enumerate(p.sessions):
        now = np.where(p.traded[:, j], p.close[:, j] * p.factor[:, j], last)
        there = np.isfinite(p.close[:, j]) & (np.isfinite(p.close[:, j - 1]) if j else False)
        chosen = p.universe[:, j] & there & np.isfinite(last)
        weight = size[chosen]
        weight[np.isnan(weight)] = 0
        out[day] = float(((now / last - 1)[chosen] * weight).sum() / weight.sum()) if weight.sum() > 0 else np.nan
        last, size = now, np.where(p.traded[:, j], p.close[:, j] * p.total_shares[:, j], size)
    return out


def described(daily: ci.Daily, readings: pd.DataFrame) -> tuple[dict, dict]:
    """C4 coverage inside the universe by year and by third of the market value; C5 quantiles by year and the most extreme companies."""
    p = daily.prices
    year, size = p.sessions.year.to_numpy(), np.where(p.universe, p.close * p.total_shares, np.nan)
    third = np.full(size.shape, -1, np.int8)
    for j in range(size.shape[1]):
        x = size[:, j]
        if np.isfinite(x).any():
            third[:, j] = np.where(np.isfinite(x), np.searchsorted(np.nanquantile(x, [1 / 3, 2 / 3]), np.nan_to_num(x)), -1)
    del size
    recent = year >= 2016
    coverage, shape, read = {}, {}, dict(tuple(readings.groupby("symbol")))
    for name in ci.ITEMS:
        x = daily.item(name)
        x[~p.universe] = np.nan
        there = np.isfinite(x)
        coverage[name] = {"by_year": {int(y): round(float(there[:, year == y].sum() / max(p.universe[:, year == y].sum(), 1)), 4) for y in np.unique(year)},
                          "by_third_2016_2025": {k: round(float(there[(third == n) & recent].sum() / ((third == n) & recent).sum()), 4)
                                                 for n, k in enumerate(("small", "middle", "large"))}}
        by_year = {int(y): [float(f"{q:.5g}") for q in np.quantile(x[:, year == y][there[:, year == y]], QUANTILES)] for y in np.unique(year) if there[:, year == y].any()}
        flat = np.abs(np.nan_to_num(x)).max(axis=1)                                    # one cell of each of the most extreme companies
        cells = []
        for i in np.argsort(-flat)[:EXTREMES]:
            j = int(np.nanargmax(np.abs(x[i])))
            about, day = daily.table.iloc[daily.at[i, j]], p.sessions[j]
            known = read[p.symbols[i]][lambda f: (f["available_at"] <= day) & (f["report_period"] <= about["report_period"])].nlargest(9, "report_period")
            cells.append({"symbol": p.symbols[i], "trade_date": str(p.sessions[j].date()), "value": float(x[i, j]), "report_period": str(about["report_period"].date()),
                          "market_value": float(p.close[i, j] * p.total_shares[i, j]),
                          "read_newest_first": {"period": [str(d.date()) for d in known["report_period"]], **{f: known[f].tolist() for f in ci.FIGURES}}})
        shape[name] = {"quantiles": by_year, "extremes": cells}
    return coverage, shape


def cmd_check(args) -> None:
    out = args.out / "checks.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    before, code, started = inputs(args.data), code_state(), perf_counter()
    path = args.out / "company_events.parquet"
    table, frames, membership = pd.read_parquet(path), accounts(args.data), pd.read_parquet(args.data / ci.READ_AGAIN[1])
    pd.testing.assert_frame_equal(ci.events(**frames), table)                          # the file is what the program makes of the inputs
    daily = ci.Daily(table, ci.read_prices(args.data))
    seconds = perf_counter() - started
    result = {"table_sha256": hash_file(path), "inputs_sha256": before, **code, "quantiles": QUANTILES}
    for name, gate in (("C1", lambda: same_as_daily(daily, args.data)), ("C2", lambda: truncated(daily, frames, membership)),
                       ("C3", lambda: against_the_plain_program(daily, frames, membership))):
        result[name] = gate()
        print(name, result[name]["passed"], round(perf_counter() - started), "s", flush=True)
    result["C4"], result["C5"] = described(daily, frames["readings"])
    result["runtime"] = {"seconds_to_read": round(seconds, 1), "seconds": round(perf_counter() - started, 1), "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
    if before != inputs(args.data) or result["table_sha256"] != hash_file(path):
        raise SystemExit("an input changed during the checks; nothing was written")
    unfinished = out.with_name(".checks.unfinished")
    unfinished.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=lambda x: x.item()), encoding="utf-8")
    os.replace(unfinished, out)
    print(json.dumps({k: v["passed"] for k, v in result.items() if k in ("C1", "C2", "C3")}), result["runtime"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA / ci.FOLDER)
    args = parser.parse_args()
    {"build": cmd_build, "check": cmd_check}[args.command](args)


if __name__ == "__main__":
    main()
