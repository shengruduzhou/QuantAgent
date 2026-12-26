"""Gates of the daily table of the company items (``factors.company_fields``).

Written, with their limits, cut-off days and seeds, before the first full table they judged was built. Each function returns
``{"passed": ..., ...}`` with what it measured. None of them sees a return or a later price.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from quantagent.data.ashare.slow_characteristics import ITEMS, item_readings, quarter_number
from quantagent.factors.company_fields import (
    AGE, LAST_DAY, OVERDUE, build, company_changes, overdue)
from quantagent.research.fund_c33 import MIN_ITEMS, Market, build_books, on_grid
from quantagent.research.fund_c33_gates import (
    ANSWER_COLUMNS, MIN_SCORED_DAY, MIN_SCORED_PART, MIN_YEAR_NAMES, _far, draw, gate2_coverage, later_delisted, readings_table)

#: G2: near the end of reporting seasons and between them; each must hold values of every item before it
CUTS = tuple(map(pd.Timestamp, ("2015-04-30", "2016-08-31", "2017-06-30", "2019-04-26", "2021-10-29", "2024-05-10")))
SAME = 1e-9                                      # G4: a profit that went through a multiplication and a division
QUANTILES, EXTREMES = (0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1), 20
#: G5: a reading is distant from the vendor's present value when one is more than this many times the other, or the signs differ
DISTANT, SHEET_ROWS, SHEET_SEEDS = 5.0, 60, (33, 34)
#: two printed figures are the same when they differ by no more yuan than this
TOLERANCE = 0.5
#: G6: the cents of a figure cannot move an item by more than this part of it
REST_MOVES = 1e-4
ANSWERS = ANSWER_COLUMNS[1:]                     # what the reader fills in


def differences(one: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Unequal cells of two tables, exactly; a row that one side lacks counts once. Missing equals missing."""
    a, b = (t.sort_values(["symbol", "trade_date"], ignore_index=True) for t in (one, other))
    if not (len(a) == len(b) and (a["symbol"].eq(b["symbol"]) & a["trade_date"].eq(b["trade_date"])).all()):
        keys = a[["symbol", "trade_date"]].merge(b[["symbol", "trade_date"]], how="outer", indicator=True)
        return {"rows": len(a), "differences": int(keys["_merge"].ne("both").sum())}
    cells = {c: int((~(a[c].eq(b[c]) | a[c].isna() & b[c].isna())).sum()) for c in a if c not in ("symbol", "trade_date")}
    return {"rows": len(a), "cells_filled": {c: int(a[c].notna().sum()) for c in cells}, "differences": sum(cells.values()), "unequal": cells}


def gate_monthly(registered: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """G1, a consistency check: the same functions on the same inputs, once for every session and once for the days of the
    registered test, give the same items. It cannot find an error of the definitions, the reports or the readings.
    ``registered`` is the table before the addendum and the rules of the daily table."""
    columns = ["symbol", "trade_date", "report_period", *ITEMS]
    found = differences(monthly[columns], registered.loc[registered["trade_date"].isin(monthly["trade_date"].unique()), columns])
    return {"passed": found["rows"] > 0 and found["differences"] == 0, "what": "consistency only: same code, same inputs as the stored monthly panel",
            "days": int(monthly["trade_date"].nunique()), **found}


def gate_cuts(table: pd.DataFrame, close: pd.DataFrame, shares: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame,
              cuts=CUTS) -> dict:
    """G2: without the reports published after a day, and the share counts known after it, nothing changes up to that day."""
    out = {}
    for cut in cuts:
        then = build(close[close["trade_date"] <= cut], shares[shares["available_at"] <= cut],
                     *(f[f["ann_date"] <= cut] for f in (reports, readings)))
        out[str(cut.date())] = differences(table[table["trade_date"] <= cut], then)
    good = [c["differences"] == 0 and c["rows"] > 0 and all(c["cells_filled"][name] > 0 for name in ITEMS) for c in out.values()]
    return {"passed": bool(good) and all(good), "cuts": out}


def study_universe(panel: pd.DataFrame) -> pd.Series:
    """Rows of the scoring panel that ALPHA_C33 scores: traded, not halted, known not to be ST, no delisting period, seasoned; no Beijing."""
    masks = panel[["mask_is_suspended", "mask_is_st", "mask_seasoning"]].eq("FALSE").all(axis=1)
    return masks & ~panel["buy_excluded"] & panel["symbol"].str.endswith((".SH", ".SZ"))


def gate_coverage(table: pd.DataFrame, markets: Mapping[str, Market], master: pd.DataFrame, scoring: pd.DataFrame) -> dict:
    """G3: the limits of FUND_C33's data gate 2, decided on the market named "2016-2025" alone; the others are reported with their result.

    The registered gate itself runs on the signal days. Between them a stock counts as eligible if it was so on the last
    signal day: every session needs 85 % with two of the three items, every exchange-year 70 %, and so do the stocks that
    later left the exchange in every year with 200 name-months. Eligibility needs an industry, known from 2014-03 on,
    and the readings begin with the annual reports of 2013: before the first signal the share is of all listed stocks.
    ``scoring`` is the scoring panel; the coverage of the factor study's universe is reported and has no limit here.
    """
    held = table[list(ITEMS)].notna()
    f = table[["symbol", "trade_date"]].assign(scored=held.sum(axis=1) >= MIN_ITEMS, **held)
    f["year"], f["exchange"] = f["trade_date"].dt.year, f["symbol"].str[-2:]
    out: dict = {"limits": {"every_session": MIN_SCORED_DAY, "every_part": MIN_SCORED_PART, "name_months_of_a_year": MIN_YEAR_NAMES}}
    starts = [m.signals[0] for m in markets.values()]
    before = f[f["trade_date"] < starts[0]]
    out["all listed stocks before the first signal"] = before.groupby(["year", "exchange"])["scored"].mean().round(4).unstack().to_dict("index")
    for (name, market), end in zip(markets.items(), [*starts[1:], LAST_DAY + pd.Timedelta(days=1)]):
        items = on_grid(market, table[table["trade_date"].isin(market.signals)], ITEMS)
        monthly = gate2_coverage(market, build_books(market, items), items, master)
        part = f[(f["trade_date"] >= market.signals[0]) & (f["trade_date"] < end) & f["symbol"].isin(market.symbols)]
        signal, column = market.signals.searchsorted(part["trade_date"], side="right") - 1, market.symbols.get_indexer(part["symbol"])
        part = part.assign(gone=later_delisted(market, master)[column])[market.eligible[signal, column]]
        day, exchange = part.groupby("trade_date")["scored"].mean(), part.groupby(["year", "exchange"])["scored"].mean()
        gone = part.groupby(["year", "gone"])["scored"].mean().unstack()
        months = part[part["gone"]].groupby("year").apply(lambda g: len(g[["symbol"]].assign(m=g["trade_date"].dt.month).drop_duplicates()), include_groups=False)
        enough = gone.loc[months.index[months >= MIN_YEAR_NAMES], True]
        checks = {"registered_gate_on_signal_days": monthly["passed"], "every_session": bool((day >= MIN_SCORED_DAY).all()),
                  "every_exchange_year": bool((exchange >= MIN_SCORED_PART).all()), "later_delisted_every_year": bool((enough >= MIN_SCORED_PART).all())}
        years = part.groupby("year")[["scored", *ITEMS]].mean().join(exchange.unstack()).join(gone.rename(columns={True: "later_delisted", False: "still_listed"}))
        years["difference"], years["name_months_later_delisted"] = years["later_delisted"] - years["still_listed"], months
        out[name] = {"passed": all(checks.values()), "checks": checks, "lowest_session": [str(day.idxmin().date()), round(float(day.min()), 4)],
                     "years": years.round(4).to_dict("index"), "signal_days": monthly}
    study = scoring.loc[study_universe(scoring), ["symbol", "trade_date"]].merge(f, how="left", validate="one_to_one", indicator="in_table")
    present = study["in_table"].eq("both")
    study[["scored", *ITEMS]] = study[["scored", *ITEMS]].astype(float).fillna(0)
    by_year = study.groupby(study["trade_date"].dt.year)
    years = by_year[["scored", *ITEMS]].mean().round(4).assign(lowest_session=[round(float(g.groupby("trade_date")["scored"].mean().min()), 4) for _, g in by_year],
                                                              rows=by_year.size(), rows_without_a_row_here=(~present).groupby(study["trade_date"].dt.year).sum())
    out["universe of the factor study (r33 scoring panel), reported"] = years.to_dict("index")
    return {"passed": out["2016-2025"]["passed"], "failed_but_only_reported": [n for n in markets if n != "2016-2025" and not out[n]["passed"]], **out}


def gate_changes(table: pd.DataFrame, reports: pd.DataFrame, keys: pd.DataFrame) -> dict:
    """G4: from one row of a stock to its next, an item moves only if a report became known between them or the newest one
    became overdue. For ``earnings_yield_q`` that is asked of the item times the market value of ``keys``, the quarter's profit."""
    f = table.merge(keys[["symbol", "trade_date", "market_value"]], validate="one_to_one").sort_values(["symbol", "trade_date"], ignore_index=True)
    known = np.zeros(len(f), int)
    dates = {s: np.sort(d.to_numpy()) for s, d in reports.groupby("symbol")["available_at"]}
    for symbol, rows in f.groupby("symbol", sort=False).indices.items():
        known[rows] = np.searchsorted(dates.get(symbol, np.array([], "M8[ns]")), f["trade_date"].to_numpy()[rows], side="right")
    late, same = f[OVERDUE].to_numpy(), f["symbol"].eq(f["symbol"].shift()).to_numpy()
    allowed = (known != np.roll(known, 1)) | (late == 1) & (np.roll(late, 1) == 0)
    value = f["market_value"].where(f["market_value"] > 0).to_numpy()
    out = {}
    for name in ITEMS:
        x = f[name].to_numpy() * value if name == "earnings_yield_q" else f[name].to_numpy()
        last = np.roll(x, 1)
        near = np.abs(x - last) <= SAME * np.abs(last) if name == "earnings_yield_q" else x == last
        moved = same & ~near & ~(np.isnan(x) & np.isnan(last))
        if name == "earnings_yield_q":           # without a market value there is no item, whatever the reports say
            moved &= ~(np.isnan(value) | np.isnan(np.roll(value, 1)))
        out[name] = {"changes": int(moved.sum()), "violations": int((moved & ~allowed).sum())}
    return {"passed": all(v["changes"] > 0 and v["violations"] == 0 for v in out.values()), **out}


def early_cells(table: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame) -> dict:
    """Cells that used something before the session after its publication: counted from the announcement days, not from ``available_at``.
    The total assets at both ends of the quarters behind an item count too: without them nobody could tell that it is one company's."""
    newest = table[["symbol", "report_period", "trade_date"]].merge(reports[["symbol", "report_period", "ann_date"]], how="left", validate="many_to_one")
    out = {"report_period": int((newest["report_period"].notna() & ~(newest["ann_date"] < newest["trade_date"])).sum())}
    out["after_the_last_day"] = int((table["trade_date"] > LAST_DAY).sum())
    day = readings.assign(quarter=quarter_number(readings["report_period"])).set_index(["symbol", "quarter"])
    for name in ITEMS:
        out[name] = 0
        filled, quarter = table.index[table[name].notna()], quarter_number(table.loc[table[name].notna(), "report_period"])
        ends = [(filled, "total_assets", pd.MultiIndex.from_arrays([table.loc[filled, "symbol"], quarter - ago]))
                for ago in ((0, 1, 4, 5) if name == "roa_change_4q" else (0, 1))]
        for rows, field, at in [*_legs(table, name), *ends]:
            read = day[field] > 0 if field == "total_assets" else day[field].notna()
            published = day["ann_date"].where(read).reindex(at).to_numpy()
            out[name] += int((~(published < table.loc[rows, "trade_date"].to_numpy())).sum())
    return out


def _legs(table: pd.DataFrame, name: str):
    """(rows, field, (symbol, quarter) of each) for every reading behind the filled cells of an item."""
    known = table["report_period"].notna()
    quarter, filled = quarter_number(table.loc[known, "report_period"]), table.loc[known, name].notna()
    for number in range(4):                      # first to fourth quarter have different legs
        rows, any_year = quarter.index[filled & (quarter % 4 == number)], 4 * 9999 + number
        for field, q in item_readings(any_year)[name]:
            yield rows, field, pd.MultiIndex.from_arrays([table.loc[rows, "symbol"], quarter[rows] - (any_year - q)])


def with_rests(readings: pd.DataFrame, rests: pd.DataFrame) -> pd.DataFrame:
    """The readings with the figures that ``broken_figures`` completed; each must replace exactly the figure it was read from."""
    out, place = readings.copy(), pd.Index(readings["announcementId"].astype(str))
    if rests.duplicated(["announcementId", "field"]).any() or not place.is_unique:
        raise ValueError("two rests of figures for one reading")
    for field, r in rests[rests["value"].notna()].groupby("field"):
        row = place.get_indexer(r["announcementId"].astype(str))
        if (row < 0).any() or (readings[field].to_numpy()[row] != r["printed"].to_numpy()).any():
            raise ValueError("rests of figures that are not those of the readings")
        values = readings[field].to_numpy(copy=True)
        values[row] = r["value"].to_numpy()
        out[field] = values
    return out


def changed_rests(one: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """(announcementId, field) of the figures that only one of the two completes, or both in another way."""
    a, b = (r.loc[r["value"].notna(), ["announcementId", "field", "value"]].astype({"announcementId": str, "value": float}) for r in (one, other))
    found = a.merge(b, how="outer", indicator=True)
    return found.loc[found["_merge"].ne("both"), ["announcementId", "field"]].drop_duplicates(ignore_index=True)


def gate_previous(table: pd.DataFrame, previous: pd.DataFrame, readings: pd.DataFrame, rests: pd.DataFrame, cause: str) -> dict:
    """G6: a cell differs from the table before only because a figure behind it is one of the ``changed_rests``, or because
    ``cause``, one of the reasons of ``company_changes``, blanks it now."""
    if not (table["symbol"].equals(previous["symbol"]) and table["trade_date"].equals(previous["trade_date"])):
        return {"passed": False, "reason": "other rows"}
    place = readings.assign(id=readings["announcementId"].astype(str), quarter=quarter_number(readings["report_period"])).set_index("id")[["symbol", "quarter"]]
    mended = {field: pd.MultiIndex.from_frame(place.loc[r["announcementId"]]) for field, r in rests.groupby("field")}
    masks, late, cells = company_changes(table, readings)[cause], table[OVERDUE].eq(1).to_numpy(), {}
    for name in ITEMS:
        new, old = table[name].to_numpy(), previous[name].to_numpy()
        differs = (new != old) & ~(np.isnan(new) & np.isnan(old))
        blanked = differs & np.isnan(new) & masks[name] & ~late
        touched = np.zeros(len(table), dtype=bool)
        for rows, field, at in _legs(table, name):
            if field in mended:
                touched[rows] |= at.isin(mended[field])
        with np.errstate(divide="ignore", invalid="ignore"):
            moved = np.abs(new / old - 1)
        cents = differs & touched & (moved <= REST_MOVES)
        cells[name] = {"decimals": int(cents.sum()), cause: int(blanked.sum()), "unexplained": int((differs & ~blanked & ~cents).sum()),
                       "largest_relative_change": float(moved[cents].max()) if cents.any() else 0.0}
    others = [c for c in table if c not in ITEMS]
    other = sum(int((~(table[c].eq(previous[c]) | table[c].isna() & previous[c].isna())).sum()) for c in others)
    return {"passed": other == 0 and all(c["unexplained"] == 0 for c in cells.values()), "cells": cells, "other_columns": other}


def changes_by_rule(old: pd.DataFrame, new: pd.DataFrame, readings: pd.DataFrame) -> dict:
    """Per year: rows the addendum changed, then rows in which each rule blanks at least one item and the items it blanks."""
    def by_year(mask: pd.Series) -> dict:
        n = mask.groupby(new["trade_date"].dt.year).sum()
        return {int(y): int(v) for y, v in n[n > 0].items()}

    assert (old["symbol"].eq(new["symbol"]) & old["trade_date"].eq(new["trade_date"])).all()
    changed = pd.concat([~(old[c].eq(new[c]) | old[c].isna() & new[c].isna()) for c in ("report_period", *ITEMS, AGE)], axis=1)
    late, held = overdue(new).eq(1), new[list(ITEMS)].notna()
    blank = {why: {name: ~late & held[name] & masks[name] for name in ITEMS} for why, masks in company_changes(new, readings).items()}
    out = {"rows": by_year(pd.Series(True, new.index)), "addendum": by_year(changed.any(axis=1)),
           "overdue": by_year(late), "overdue_blanked": by_year(late & held.any(axis=1)),
           **{f"{why}_blanked": by_year(pd.concat(cells, axis=1).any(axis=1)) for why, cells in blank.items()}}
    return out | {
        "cells_blanked": {name: {"overdue": int((late & held[name]).sum()), **{why: int(cells[name].sum()) for why, cells in blank.items()}} for name in ITEMS},
        "company_quarters_blanked": {why: {name: len(new.loc[c, ["symbol", "report_period"]].drop_duplicates()) for name, c in cells.items()}
                                     for why, cells in blank.items()}}


def described(table: pd.DataFrame, readings: pd.DataFrame) -> dict:
    """Quantiles per year, and for each item the 20 reports with the largest cells, one cell each, with every reading behind it."""
    quarter = readings.assign(quarter=quarter_number(readings["report_period"])).set_index(["symbol", "quarter"])
    year, out = table["trade_date"].dt.year, {}
    for name in ITEMS:
        x = table[name].dropna()
        of_year = x.groupby(year[x.index]).quantile(QUANTILES).unstack()
        cells = table.loc[x.abs().sort_values(ascending=False).index].drop_duplicates(["symbol", "report_period"]).head(EXTREMES)
        listed = []
        for r in cells.itertuples():
            legs = item_readings(int(quarter_number(pd.Series([r.report_period])).iloc[0]))[name]
            listed.append({"symbol": r.symbol, "trade_date": str(r.trade_date.date()), "report_period": str(r.report_period.date()), "value": getattr(r, name),
                           "readings": [[field, str(quarter.at[(r.symbol, q), "report_period"].date()), quarter.at[(r.symbol, q), field],
                                         quarter.at[(r.symbol, q), "announcementId"]] for field, q in legs]})
        out[name] = {"quantiles": {int(y): {str(q): float(f"{v:.6g}") for q, v in row.items()} for y, row in of_year.iterrows()}, "largest": listed}
    return out


def reading_sheet(readings: pd.DataFrame, income: pd.DataFrame, balance: pd.DataFrame, already_read: set[str]) -> tuple[pd.DataFrame, int]:
    """(60 rows for each fixed seed, how many there were to draw from): readings distant from the vendor's value that nobody had
    compared with the filing before the first draw. A later draw takes none of the rows of an earlier one. The empty columns are the reader's."""
    table = readings_table(readings, income, balance)
    far = table[_far(table["value"], table["vendor_value"], DISTANT) & ~table["row_id"].isin(already_read)]
    parts: list[pd.DataFrame] = []
    for seed in SHEET_SEEDS:
        rest = far[~far["row_id"].isin([i for part in parts for i in part["row_id"]])]
        parts.append(draw(rest, SHEET_ROWS, seed).assign(draw=seed))
    sheet = pd.concat(parts).rename(columns={"field": "item", "value": "our_value"}).sort_values(["symbol", "report_period", "item"])
    columns = ["row_id", "draw", "symbol", "report_period", "report_type", "item", "our_value", "vendor_value", "announcement_id", "document_url"]
    return sheet[columns].assign(**dict.fromkeys(ANSWERS, "")).reset_index(drop=True), len(far)


def gate_readings(sheet: pd.DataFrame, answers: Mapping[str, pd.DataFrame], builder: str) -> dict:
    """G5: two readers who did not build the table read every row of the sheet in the filings, without each other's answers.
    They must agree with each other, and each with the table, within ``TOLERANCE``."""
    names = [name.strip() for name in answers]
    if len(set(names)) != 2 or "" in names or builder.strip() in names:
        raise ValueError("two readers must be named, and neither may be who built the table")
    f = sheet[["row_id", "symbol", "report_period", "item", "our_value"]].astype({"our_value": float}).set_index("row_id")
    for name, given in zip(names, answers.values()):
        if given["row_id"].duplicated().any() or set(given["row_id"]) - set(f.index):
            raise ValueError("the answers are not those of the sheet")
        f[name] = pd.to_numeric(given.set_index("row_id")["filing_value"], errors="coerce").reindex(f.index)
    one, two = (f[name] for name in names)
    unlike = f[((one - f["our_value"]).abs() > TOLERANCE) | ((two - f["our_value"]).abs() > TOLERANCE)]
    apart = f[(one - two).abs() > TOLERANCE]
    whole = len(f) > 0 and one.notna().all() and two.notna().all()
    return {"status": "FAIL" if len(unlike) or len(apart) else "PASS" if whole else "PARTLY READ", "readers": names, "builder": builder, "rows": len(f),
            "tolerance_yuan": TOLERANCE, "read": {name: int(f[name].notna().sum()) for name in names},
            **{key: g.reset_index().astype(str).to_dict("records") for key, g in (("unlike_the_table", unlike), ("readers_differ", apart))}}


__all__ = ["ANSWERS", "CUTS", "changed_rests", "changes_by_rule", "described", "differences", "early_cells", "gate_changes", "gate_coverage", "gate_cuts",
           "gate_monthly", "gate_previous", "gate_readings", "reading_sheet", "study_universe", "with_rests"]
