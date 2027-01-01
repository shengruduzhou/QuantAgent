"""Company characteristics of the literature (``factors.company_items``): their event table and its checks.

  build   <data>/u0/fundamentals/company_items_v1/r8/company_events.parquet, from exactly the inputs of ``daily_v4`` and, of the reports
          of 2009-12-31 to 2013-09-30, the readings of the years that passed their check (``u0_older_reports.py judge``)
  check   the gates C1, C2, C4 and C5, and C3 against the plain program of the tests, to checks.json beside it; proof.json for control 3 of ALPHA_C37
  gates   gates.json, from these and the causes of the twenty most extreme values in ``EXTREMES_READ``, each looked up in the filings

No return after a signal day is read, nothing is judged. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from quantagent.data.ashare.slow_characteristics import quarter_number
from quantagent.data.manifest import hash_file
from quantagent.factors import company_items as ci
from quantagent.factors.company_fields import AGE, LAST_DAY, company_changes, registered_items
from quantagent.factors.fields import DECISION
from quantagent.research.company_fields_gates import with_rests
from scripts.u0_fundamentals_build import code_state, save

DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
DAILY = "u0/fundamentals/daily_v4/company_fields"
DAILY_MANIFEST = "5232c2e702d592f51df23b964ce03d2d9b2cdccc7293231b9cdb98026cc2a5cb"
REPORTS = ("u0/fundamentals/v6_20261226a/periodic_reports.parquet", "u0/fundamentals/addendum_20261226b/periodic_reports.parquet")
READINGS = ("u0/fundamentals/v6_20261226a/first_reported_values.parquet", "u0/fundamentals/addendum_20261226b/first_reported_values.parquet")
RESTS = "u0/fundamentals/rests_20261226b/figures.parquet"
#: the readings of the older reports, their broken figures and the verdict on every report year, with the sha256 they were judged with
OLDER = {f"u0/fundamentals/older_v1/{name}": digest for name, digest in (
    ("readings.parquet", "41ca58f29e21c5052d4f78b1cf9a1ce97634dc7825d6c88a00bd92dd45835555"),
    ("rests.parquet", "c5c0ccdaabc3844b59cb28321d85018c0edc1ea573f0e413807dfac03dbcc020"),
    ("check/judgement.json", "6ed59d8a0408ad63efb59526833b958d51d60cc7ed34d14f7e56437e425eb238"))}      # every report year failed: none of the readings is used
OLDER_END = pd.Timestamp("2013-09-30")
#: point 7 of revision A5: when the share counts of the end of 2011 fail their check, ``sue`` and ``sur`` begin with those of the next quarter
WITHOUT_2011 = np.datetime64("2012-03-31")
#: the day by which a row of each input was public
PUBLIC = {"reports": "ann_date", "readings": "ann_date", "shares": "available_at", "splits": "trade_date"}
#: (announcement, figure, as read, as printed): the reader took yuan for ten thousand yuan. The filing says "经营活动产生的现金流量净额 5,879,111.86"
#: under "（元）" and "587.91万元" in its text (300048.SZ, annual report of 2014). Found by C5; ``daily_v4`` does not use this figure
MISREAD = (("1200746265", "operating_cash_flow", 58791118600.0, 5879111.86),)
SHARED = {"roe_q": "roe_q", "ep_q": "earnings_yield_q", "roa_change_4q": "roa_change_4q", "days_since_report": AGE}
#: the days of control 3 of ALPHA_C37, and earlier and other ones of this table's own
DAYS, EARLIER_CUTS = ("2016-08-31", "2019-04-26", "2021-10-29", "2024-04-30"), ("2013-08-30", "2015-04-30", "2017-06-30")
REBUILT = "cut_days.parquet"
LEAST_COVERED, YEARS = 0.60, tuple(range(2016, 2026))                           # ALPHA_C37 section 3: an item below it in one of the years drops out
EXTREMES_READ = Path(__file__).resolve().parents[1] / "configs/company_items_extremes.csv"
FIRST_SCORED = np.datetime64("2016-01-01")       # the first day of the study that asks for a value
QUANTILES, EXTREMES = (0.001, 0.01, 0.5, 0.99, 0.999), 20
PAIRS, OF_A_KIND, SEED, TOLERANCE = 400, 50, 33, 1e-6           # of the value; 1e-12 near zero, where a sum of logarithms leaves its rounding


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
    if judgement["status"] not in ("JUDGED", "NOT FINISHED"):
        raise ValueError("the older readings are not judged")
    if readings["report_period"].max() > OLDER_END:
        raise ValueError("an older reading in the time of the others")
    passed = [int(year) for year, verdict in judgement["years"].items() if verdict["passed"]]
    return with_rests(readings, rests)[lambda f: f["report_period"].dt.year.isin(passed)]


def per_share_from(judgement: dict) -> np.datetime64:
    return ci.SPLITS_KNOWN if judgement["shares_at_the_end_of_2011"]["passed"] is True else WITHOUT_2011


def accounts(data: Path) -> dict:
    """What ``ci.events`` takes: the first publications and the figures read in them, as in ``daily_v4`` and before them the older ones, the shares, the ex-days, and since when a share count may be used."""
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
    judgement = json.loads((data / list(OLDER)[2]).read_text(encoding="utf-8"))
    older = older_readings(*(pd.read_parquet(data / p) for p in list(OLDER)[:2]), judgement)
    readings = pd.concat([older[readings.columns], readings], ignore_index=True)
    shares = pd.read_parquet(data / ci.READ_AGAIN[0], columns=["symbol", "effective_date", "available_at", "notice_date", "total_shares", "listed_a_shares", "quality_status"])
    return {"reports": reports, "readings": readings, "shares": shares, "splits": ci.read_splits(data), "per_share_from": per_share_from(judgement)}


def cmd_build(args) -> None:
    before, code = inputs(args.data), code_state()
    if args.out.exists():
        raise SystemExit(f"refusing to write into {args.out}")
    frames = accounts(args.data)
    table = ci.events(**frames)
    if before != inputs(args.data):
        raise SystemExit("an input changed during the build; nothing was written")
    save(table, args.out / "company_events.parquet", vendor="derived", pit_violations=int((table["report_available_at"] > table["available_at"]).sum()
                                                                                         + (table["ann_date"] >= table["available_at"]).sum()),
         warnings=("no_predictive_statistic_was_computed_first_look_must_be_preregistered",), raw=tuple(args.data / p for p in before),
         extra={**code, "inputs_sha256": before, "per_share_from": str(frames["per_share_from"]), "units": ci.UNITS, "misread_corrected": MISREAD, "items": {k: vars(v) for k, v in ci.ITEMS.items()}})


def old_rule(keys: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Why ``daily_v4`` leaves out a value that may stand here, by its own function: {reason: {item: the rows of ``keys``}}. A jump of total assets only
    takes away a quarter that is a difference, so not a first one; an unread total only what needs it: ``roa_change_4q`` needs those of the quarters 1 and 5."""
    base = registered_items(keys.assign(market_value=np.nan), reports, readings)
    if not base[["symbol", "trade_date"]].equals(keys[["symbol", "trade_date"]]):
        raise ValueError("the rows are not in the order of company and day")
    why = company_changes(base, readings)
    quarter = quarter_number(base["report_period"]).to_numpy()                        # a row with a value has a report
    total = readings.loc[readings["total_assets"] > 0, ["symbol", "report_period", "available_at"]]
    since = pd.Series(total["available_at"].to_numpy(), pd.MultiIndex.from_arrays([total["symbol"], quarter_number(total["report_period"])]))

    def there(ago: int) -> np.ndarray:
        return since.reindex(pd.MultiIndex.from_arrays([base["symbol"], quarter - ago])).to_numpy() <= base["trade_date"].to_numpy()

    first = base["report_period"].dt.month.eq(3).to_numpy()
    jump, unknown = (dict(zip(("ep_q", "roe_q", "roa_change_4q"), (why[r][c] for c in ("earnings_yield_q", "roe_q", "roa_change_4q")))) for r in ("asset_jump", "assets_not_known"))
    return {"asset_jump": {name: np.asarray(x) & first for name, x in jump.items()},
            "assets_not_known": {name: np.asarray(x) & (~(there(0) & there(4)) & there(1) & there(5) if name == "roa_change_4q" else True) for name, x in unknown.items()}}


def same_as_daily(daily: ci.Daily, frames: dict, data: Path) -> dict:
    """C1: the three items and the age of the report, on every row of ``daily_v4``. What both have is equal and nothing is missing here. A value it lacks may
    stand here on a day before ``FIRST_SCORED``, as it has no readings before the annual reports of 2013; and later where its rule is the reason (``old_rule``)."""
    p, out = daily.prices, {}
    keys = pd.read_parquet(data / f"{DAILY}.parquet", columns=["symbol", "trade_date"])
    row, column = p.symbols.get_indexer(keys["symbol"]), p.sessions.get_indexer(keys["trade_date"])
    recent, reasons = keys["trade_date"].to_numpy() >= FIRST_SCORED, None
    for name, theirs in SHARED.items():
        value = pd.read_parquet(data / f"{DAILY}.parquet", columns=[theirs]).iloc[:, 0].to_numpy(dtype=np.float32)
        ours = daily.item(name)
        found = ours[row, column]
        new = np.isfinite(found) & np.isnan(value)
        late, explained = np.flatnonzero(new & recent), {}
        left = np.ones(len(late), bool)
        if len(late) and name != "days_since_report":
            some = keys.iloc[late].sort_values(["symbol", "trade_date"], ignore_index=True)
            for reason, items in old_rule(some, frames["reports"], frames["readings"]).items():
                explained[reason] = {int(y): int(n) for y, n in some.loc[items[name], "trade_date"].dt.year.value_counts().sort_index().items()}
                left &= ~items[name]
        elsewhere = np.isfinite(ours).sum() - np.isfinite(found).sum()
        out[name] = {"rows": len(keys), "outside_the_grid": int(((row < 0) | (column < 0)).sum()), "filled": int(np.isfinite(value).sum()),
                     "differences": int((np.isfinite(value) & (found != value)).sum()), "only_here": int(new.sum()), "only_here_from_2016_on_by_reason_and_year": explained,
                     "only_here_from_2016_on_without_a_reason": int(left.sum()), "values_without_a_row_there": int(elsewhere)}
    good = all(x["rows"] == int(np.isfinite(p.close).sum()) and x["filled"] > 0
               and not (x["differences"] or x["only_here_from_2016_on_without_a_reason"] or x["outside_the_grid"] or x["values_without_a_row_there"]) for x in out.values())
    return {"passed": good, "items": out}


def truncated(daily: ci.Daily, frames: dict, prices_on: Callable[[pd.Timestamp], ci.Prices], cuts: tuple[str, ...] = (*EARLIER_CUTS, *DAYS)) -> tuple[dict, pd.DataFrame]:
    """C2: built again from what was known at 22:00 of a day, every value up to it is the same, bit for bit; a stock that had no row by then has none
    in the table either. ``prices_on`` gives the prices of that evening. With it the values of ``DAYS`` themselves."""
    out, days, p = {}, [], daily.prices
    planned = {cut: len(p.symbols) * int((p.sessions <= pd.Timestamp(cut)).sum()) for cut in cuts}
    for cut in cuts:
        day = pd.Timestamp(cut)
        then = ci.Daily(ci.events(**{k: f[f[PUBLIC[k]] <= day + DECISION] if k in PUBLIC else f for k, f in frames.items()}), prices_on(day))
        q = then.prices
        rows, n = p.symbols.get_indexer(q.symbols), len(q.sessions)
        if (rows < 0).any() or not q.sessions.equals(p.sessions[:n]) or q.sessions[-1] != day:
            raise SystemExit(f"{cut} is no session, or its grid is no part of the table's")
        absent, filled, cells, unequal, kept = np.setdiff1d(np.arange(len(p.symbols)), rows), {}, {}, {}, {}
        for name in ci.ITEMS:
            whole, x = daily.item(name)[:, :n], then.item(name)
            one = whole[rows]
            cells[name], filled[name] = one.size + whole[absent].size, int(np.isfinite(x).sum())
            if differ := int((~((one == x) | np.isnan(one) & np.isnan(x))).sum()) + int(np.isfinite(whole[absent]).sum()):
                unequal[name] = differ
            kept[name] = x[:, -1]
        if cut in DAYS:
            days.append(pd.DataFrame({"symbol": q.symbols, "trade_date": day, **kept}))
        out[cut] = {"sessions": n, "stocks": len(rows), "planned_cells_of_each_item": planned[cut], "cells_compared": cells, "differences": unequal, "filled": filled, "filled_on_the_day": {name: int(np.isfinite(x).sum()) for name, x in kept.items()}}
    good = bool(out) and all(not c["differences"] and set(c["cells_compared"].values()) == {c["planned_cells_of_each_item"]} for c in out.values()) and filled_somewhere(out.values())
    return {"passed": good, "cuts": out}, pd.concat(days, ignore_index=True) if days else pd.DataFrame()


def filled_somewhere(cuts: Iterable[dict]) -> bool:
    """Every item has a value up to one of the days: an item that looks back three years may have none yet at the first ones."""
    return all(any(c["filled"].get(name) for c in cuts) for cuts in (list(cuts),) for name in ci.ITEMS)


def write_json(path: Path, content: object) -> None:
    unfinished = path.with_name(f".{path.name}.unfinished")
    unfinished.write_text(json.dumps(content, ensure_ascii=False, indent=1, default=lambda x: x.item()), encoding="utf-8")
    os.replace(unfinished, path)


def code_files() -> dict[str, str]:
    """sha256 of every file of this repository that is loaded."""
    repo = Path(__file__).resolve().parents[1]
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return {str(f.relative_to(repo)): hash_file(f) for f in sorted(files) if f.is_relative_to(repo) and f.suffix == ".py" and f.is_file()}      # torch names modules without a file


def write_proof(folder: Path, found: dict, inputs: dict[str, str], outputs: dict[str, str], code: dict[str, str]) -> bool:
    """``proof.json``, the form in which control 3 of ALPHA_C37 reads a cut-day proof; the values of the days are in ``REBUILT`` beside it."""
    cuts = [found["cuts"][day] for day in DAYS]
    cells = {name: sum(c["cells_compared"].get(name, 0) for c in cuts) for name in ci.ITEMS}
    planned = sum(c["planned_cells_of_each_item"] for c in cuts)
    passed = bool(outputs) and planned > 0 and set(cells.values()) == {planned} and not any(c["differences"] for c in cuts) and filled_somewhere(cuts)
    write_json(folder / "proof.json", {"passed": passed, "days": list(DAYS), "columns": {name: {"cells": n, "filled_on_the_day": {day: c["filled_on_the_day"][name] for day, c in zip(DAYS, cuts)}} for name, n in cells.items()}, "inputs": inputs, "outputs": outputs,
                                       "code": code, "values": {"file": REBUILT, "sha256": hash_file(folder / REBUILT)}})
    return passed


def against_the_plain_program(daily: ci.Daily, frames: dict, membership: pd.DataFrame) -> dict:
    """C3: 400 random (company, day) pairs of the universe from 2015 on, and 50 of each of ``share_starts``; every item, by the program in
    tests/factors/test_company_items.py."""
    from tests.factors.test_company_items import Company, industry_on, plain, with_growth_rank, with_industry, yearly_growth

    p, rng = daily.prices, np.random.default_rng(SEED)
    late = p.sessions.searchsorted(pd.Timestamp("2015-01-01"))
    row, column = np.nonzero(p.universe[:, late:])
    pick = rng.choice(len(row), PAIRS, replace=False)
    row, column, kinds = row[pick], column[pick] + late, {}
    for kind, there in share_starts(p):
        i, j = np.nonzero(there)
        pick = rng.choice(len(i), min(OF_A_KIND, len(i)), replace=False)
        row, column, kinds[kind] = np.append(row, i[pick]), np.append(column, j[pick]), {"stock_days": len(i), "pairs": len(pick)}
    ours = {name: daily.item(name)[row, column] for name in (*ci.ITEMS, *ci.STEPS)}
    companies, theirs, returns, sessions = {}, [], _universe_returns(p), list(p.sessions)
    of = [dict(tuple(f.groupby("symbol"))) for f in (*(frames[k] for k in ("reports", "readings", "shares")), membership)]

    def company(i: int) -> Company:
        if i not in companies:
            symbol = p.symbols[i]
            companies[i] = Company(*(f.get(symbol) for f in of[:3]), sessions, p.close[i], p.factor[i], p.turnover[i], p.traded[i], returns, p.split[i], p.recorded[i], of[3].get(symbol), pd.Timestamp(frames.get("per_share_from", ci.SPLITS_KNOWN)))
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
    return {"passed": all(x["disagree"] == 0 and x["both"] > 0 for x in out.values()), "pairs": PAIRS, "kinds": kinds, "seed": SEED, "items": out, "disagreements": worst}


def share_starts(p: ci.Prices) -> Iterable[tuple[str, np.ndarray]]:
    """The stock-days of the study whose share items begin on a day that is easily read wrongly, one kind at a time."""
    n = len(p.sessions)
    there, scored = np.isfinite(p.close), p.universe & (p.sessions >= FIRST_SCORED)
    last = np.maximum.accumulate(np.where(p.traded, np.arange(n), -1), axis=1)
    halted = there & ~p.traded & (last >= 0) & (np.take_along_axis(p.total_shares, np.maximum(last, 0), axis=1) != p.total_shares)

    def start(on: np.ndarray, sessions: int) -> np.ndarray:
        return scored & np.concatenate([np.zeros((len(on), sessions), bool), on[:, :-sessions]], axis=1)

    for name, sessions in (("share_growth_1y", 250), ("share_growth_20", 20)):
        then = np.concatenate([np.full((len(there), sessions), np.nan), p.total_shares[:, :-sessions]], axis=1)
        now = ci.shares_before(p, sessions)
        yield f"{name}: a change in effect at the start and told inside the window", start(there, sessions) & np.isfinite(now) & (now != then)
        yield f"{name}: a start between the two panels", start(~there & np.logical_or.accumulate(there, axis=1), sessions)
    yield "issuance_3y: a start in a halt in which the shares changed", start(halted, 750)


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
    """C4 coverage inside the universe by year and by third of the market value; C5 quantiles by year and the most extreme companies from 2016 on."""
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
        x[:, ~recent] = np.nan
        flat = np.abs(np.nan_to_num(x)).max(axis=1)                                    # one cell of each of the most extreme companies from 2016 on
        cells = []
        for i in np.argsort(-flat)[:min(EXTREMES, int((flat > 0).sum()))]:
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
    if there := [str(args.out / name) for name in (out.name, "proof.json", REBUILT) if (args.out / name).exists()]:
        raise SystemExit(f"refusing to overwrite {there}")
    before, code, files, started = inputs(args.data), code_state(), code_files(), perf_counter()
    path = args.out / "company_events.parquet"
    table, frames, membership = pd.read_parquet(path), accounts(args.data), pd.read_parquet(args.data / ci.READ_AGAIN[1])
    pd.testing.assert_frame_equal(ci.events(**frames), table)                          # the file is what the program makes of the inputs
    daily = ci.Daily(table, ci.read_prices(args.data))
    seconds = perf_counter() - started
    result = {"table_sha256": hash_file(path), "inputs_sha256": before, **code, "quantiles": QUANTILES}
    for name, gate in (("C1", lambda: same_as_daily(daily, frames, args.data)), ("C2", lambda: truncated(daily, frames, lambda day: ci.read_prices(args.data, day))),
                       ("C3", lambda: against_the_plain_program(daily, frames, membership))):
        result[name] = gate()
        if name == "C2":
            result[name], rebuilt = result[name]
            rebuilt.to_parquet(args.out / REBUILT, index=False)
        print(name, result[name]["passed"], round(perf_counter() - started), "s", flush=True)
    result["C4"], result["C5"] = described(daily, frames["readings"])
    result["runtime"] = {"seconds_to_read": round(seconds, 1), "seconds": round(perf_counter() - started, 1), "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
    if before != inputs(args.data) or result["table_sha256"] != hash_file(path) or files != {p: hash_file(Path(__file__).resolve().parents[1] / p) for p in files}:
        raise SystemExit("an input or the program changed during the checks; nothing was written")
    write_json(out, result)
    write_proof(args.out, result["C2"], before, {f"{ci.FOLDER}/company_events.parquet": result["table_sha256"]}, files | code_files())
    print(json.dumps({k: v["passed"] for k, v in result.items() if k in ("C1", "C2", "C3")}), result["runtime"])


def most_extreme(described_items: dict, number: int = EXTREMES) -> pd.DataFrame:
    """The largest values from 2016 on, measured by the wider of the 0.1 % quantiles of the item in that year, one of each company."""
    rows = []
    for name, x in described_items.items():
        for cell in x["extremes"]:
            year = int(cell["trade_date"][:4])
            if year in YEARS and (ends := x["quantiles"].get(str(year)) or x["quantiles"].get(year)):
                wide = max(abs(ends[0]), abs(ends[-1]))
                rows.append((abs(cell["value"]) / wide if wide else 0.0, name, cell["symbol"], cell["trade_date"], cell["value"]))
    f = pd.DataFrame(rows, columns=["times", "item", "symbol", "trade_date", "value"]).sort_values(["times", "item", "symbol"], ascending=[False, True, True])
    return f.drop_duplicates("symbol").head(number).reset_index(drop=True)


def gates(checks: dict, proof: dict, judgement: dict, read: pd.DataFrame) -> dict:
    """``read``: item, symbol, trade_date, value, right (yes or no), cause."""
    wanted = most_extreme(checks["C5"])
    keys = ["item", "symbol", "trade_date"]
    known = wanted.merge(read, on=keys, how="left", suffixes=("", "_read"))
    looked_up = len(known) == len(wanted) and (known["value_read"].astype(float) - known["value"]).abs().le(1e-6 * known["value"].abs()).all() and known["right"].eq("yes").all() \
        and known["cause"].fillna("").str.strip().ne("").all()
    coverage = {name: {str(y): x["by_year"].get(str(y), x["by_year"].get(y, 0.0)) for y in YEARS} for name, x in checks["C4"].items()}
    below = {name: {y: share for y, share in x.items() if share < LEAST_COVERED} for name, x in coverage.items()}
    empty = {name: days for name, x in proof["columns"].items() if (days := [day for day, n in x["filled_on_the_day"].items() if not n])}
    years = {y: {k: v.get(k) for k in ("passed", "figures", "read", "errors", "right")} for y, v in judgement["years"].items()}
    found = {
        "second program on random stock-days": {"passed": checks["C3"]["passed"] and checks["C3"]["pairs"] == PAIRS and len(checks["C3"]["kinds"]) == 5
                                                and all(k["pairs"] >= OF_A_KIND for k in checks["C3"]["kinds"].values()), "pairs": checks["C3"]["pairs"], "kinds": checks["C3"]["kinds"], "seed": checks["C3"]["seed"], "tolerance": TOLERANCE,
                                                "items": checks["C3"]["items"], "disagreements": checks["C3"]["disagreements"]},
        "twenty most extreme values read": {"passed": bool(looked_up) and len(wanted) == EXTREMES, "values": known[[*keys, "value", "times", "right", "cause"]].astype({"times": float}).to_dict("records")},
        "coverage of the scoring universe by year": {"passed": len(coverage) == len(ci.ITEMS) and all(any(x.values()) for x in coverage.values()), "least": LEAST_COVERED, "by_year": coverage,
                                                     "drop_out": {name: x for name, x in below.items() if x}},
        "older reports by year": {"passed": judgement["status"] in ("JUDGED", "NOT FINISHED") and set(years) == set(map(str, range(2009, 2014))), "status": judgement["status"], "years": years, "left_out": [y for y, v in years.items() if not v["passed"]],
                                  "shares_at_the_end_of_2011": judgement["shares_at_the_end_of_2011"]},
        "same as daily_v4": checks["C1"],
        "cut days": {"passed": proof["passed"] and checks["C2"]["passed"] and set(proof["columns"]) == set(ci.ITEMS) and not any(name in empty and not below[name] for name in below),
                     "days": list(checks["C2"]["cuts"]), "without_a_value_on_a_day": empty}}
    return {"passed": all(g["passed"] for g in found.values()), "table": {"file": "company_events.parquet", "sha256": checks["table_sha256"]}, "gates": found}


def cmd_gates(args) -> None:
    out, table = args.out / "gates.json", args.out / "company_events.parquet"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    checks, proof = (json.loads((args.out / name).read_text(encoding="utf-8")) for name in ("checks.json", "proof.json"))
    judged = args.data / list(OLDER)[2]
    name = f"{ci.FOLDER}/company_events.parquet"
    if not checks["table_sha256"] == proof["outputs"].get(name) == hash_file(table) or not checks["inputs_sha256"] == proof["inputs"] == inputs(args.data):
        raise SystemExit("the checks are those of another table")
    values, repo = args.out / proof["values"]["file"], Path(__file__).resolve().parents[1]
    if not values.exists() or hash_file(values) != proof["values"]["sha256"]:
        raise SystemExit("the values of the cut days are not those of the proof")
    other = [p for p, digest in proof["code"].items() if not (repo / p).exists() or hash_file(repo / p) != digest]
    if other or not proof["code"]:
        raise SystemExit(f"the checks were made with other program files: {other}")
    result = gates(checks, proof, json.loads(judged.read_text(encoding="utf-8")), pd.read_csv(EXTREMES_READ, dtype=str, keep_default_na=False))
    result |= {**code_state(), "checks_sha256": hash_file(args.out / "checks.json"), "proof_sha256": hash_file(args.out / "proof.json"), "judgement_sha256": hash_file(judged)}
    write_json(out, result)
    print(json.dumps({name: g["passed"] for name, g in result["gates"].items()}, indent=1), result["passed"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "check", "gates"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA / ci.FOLDER)
    args = parser.parse_args()
    {"build": cmd_build, "check": cmd_check, "gates": cmd_gates}[args.command](args)


if __name__ == "__main__":
    main()
