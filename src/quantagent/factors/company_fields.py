"""The three first-published company items of FUND_C33 on every session, for the factor engine.

``slow_characteristics`` computes the items, from the same reports and readings as the registered test. A filing has a
day but no hour, so it counts from the first session after the day it was published (``available_at``): one session
later than "known at 22:00" could claim. The market value is the raw close of the day x the total shares known that day.

The gates below were written, with their limits and cut-off days, before the first full table was built.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.ashare.slow_characteristics import ITEMS, MAX_REPORT_AGE_DAYS, item_readings, quarter_number, signal_panel
from quantagent.factors.fields import panel_rows
from quantagent.factors.formula import PURE
from quantagent.research.fund_c33 import LAST_DAY, MIN_ITEMS, Market, build_books, on_grid
from quantagent.research.fund_c33_gates import MIN_SCORED_DAY, MIN_SCORED_PART, MIN_YEAR_NAMES, gate2_coverage, later_delisted

FIRST_DAY = pd.Timestamp("2012-01-04")
AGE = "days_since_report"                        # calendar days since the newest report was published, at least 1
UNITS = {**dict.fromkeys(ITEMS, PURE), AGE: PURE}
COLUMNS = ["symbol", "trade_date", "report_period", *UNITS]
#: G2: near the end of reporting seasons and between them, from the first year with readings to the last
CUTS = tuple(map(pd.Timestamp, ("2012-08-31", "2014-04-30", "2016-08-31", "2019-04-26", "2021-10-29", "2024-05-10")))
QUANTILES, EXTREMES = (0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1), 20


def closes(data: Path) -> pd.DataFrame:
    """(symbol, trade_date, close) of every row of the study's panels."""
    return panel_rows(data, str(FIRST_DAY.date()), str(LAST_DAY.date()), ["symbol", "trade_date", "close"])


def build(close: pd.DataFrame, shares: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """One row per row of ``close``; what was not published, or could not be read, is missing."""
    for frame in (reports, readings):
        if (frame["available_at"] != frame["available_at"].dt.normalize()).any() or (frame["available_at"] <= frame["ann_date"]).any():
            raise ValueError("a report must count from a session after the day it was published")
    sessions, symbols = pd.DatetimeIndex(np.sort(close["trade_date"].unique())), pd.Index(np.sort(close["symbol"].unique()))
    count = shares_asof(shares, sessions, symbols, "total_shares")
    keys = close.assign(market_value=close["close"].to_numpy() * count[
        sessions.get_indexer(close["trade_date"]), symbols.get_indexer(close["symbol"])])
    table = signal_panel(keys, reports, readings)
    published = table[["symbol", "report_period"]].merge(reports[["symbol", "report_period", "ann_date"]], how="left", validate="many_to_one")
    table[AGE] = (table["trade_date"] - published["ann_date"]).dt.days.astype(float)
    return table[COLUMNS]


def arrays(table: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """float32, stocks x sessions, as in ``fields.Fields.values``; a stock or a session the table lacks is missing."""
    row, column = symbols.get_indexer(table["symbol"]), sessions.get_indexer(table["trade_date"])
    ok = (row >= 0) & (column >= 0)
    out = {name: np.full((len(symbols), len(sessions)), np.nan, np.float32) for name in UNITS}
    for name, values in out.items():
        values[row[ok], column[ok]] = table[name].to_numpy()[ok]
    return out


# -- gates ---------------------------------------------------------------------

def differences(one: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Unequal cells of two tables, exactly; a row that one side lacks counts once. Missing equals missing."""
    a, b = (t.sort_values(["symbol", "trade_date"], ignore_index=True) for t in (one, other))
    if not (len(a) == len(b) and (a["symbol"].eq(b["symbol"]) & a["trade_date"].eq(b["trade_date"])).all()):
        keys = a[["symbol", "trade_date"]].merge(b[["symbol", "trade_date"]], how="outer", indicator=True)
        return {"rows": len(a), "differences": int(keys["_merge"].ne("both").sum())}
    cells = {c: int((~(a[c].eq(b[c]) | a[c].isna() & b[c].isna())).sum()) for c in a if c not in ("symbol", "trade_date")}
    return {"rows": len(a), "cells_filled": int(a[list(cells)].notna().sum().sum()), "differences": sum(cells.values()), "unequal": cells}


def gate_monthly(table: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """G1: the stored panel of the registered test, on every one of its days."""
    columns = ["symbol", "trade_date", "report_period", *ITEMS]
    found = differences(monthly[columns], table.loc[table["trade_date"].isin(monthly["trade_date"].unique()), columns])
    return {"passed": found["rows"] > 0 and found["differences"] == 0, "days": int(monthly["trade_date"].nunique()), **found}


def gate_cuts(table: pd.DataFrame, close: pd.DataFrame, shares: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame,
              cuts=CUTS) -> dict:
    """G2: without the reports published after a day, and the share counts known after it, nothing changes up to that day."""
    out = {}
    for cut in cuts:
        then = build(close[close["trade_date"] <= cut], shares[shares["available_at"] <= cut],
                     *(f[f["ann_date"] <= cut] for f in (reports, readings)))
        out[str(cut.date())] = differences(table[table["trade_date"] <= cut], then)
    return {"passed": all(c["rows"] > 0 and c["differences"] == 0 for c in out.values()), "cuts": out}


def gate_coverage(table: pd.DataFrame, markets: Mapping[str, Market], master: pd.DataFrame) -> dict:
    """G3: the limits of FUND_C33's data gate 2, decided on its main sample ("main"); earlier years are reported.

    The registered gate itself runs on the signal days. Between them a stock counts as eligible if it was so on the last
    signal day: every session needs 85 % with two of the three items, every exchange-year 70 %, and so do the stocks that
    later left the exchange in every year with 200 name-months. Eligibility needs an industry, known from 2014-03 on,
    and the readings begin with the annual reports of 2013: before the first signal the share is of all listed stocks.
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
    return {"passed": out["main"]["passed"], **out}


def gate_changes(table: pd.DataFrame, reports: pd.DataFrame) -> dict:
    """G4: from one row of a stock to its next, an item moves only if a report became known between them or the newest one expired."""
    f = table.sort_values(["symbol", "trade_date"], ignore_index=True)
    known = np.zeros(len(f), int)
    dates = {s: np.sort(d.to_numpy()) for s, d in reports.groupby("symbol")["available_at"]}
    for symbol, rows in f.groupby("symbol", sort=False).indices.items():
        known[rows] = np.searchsorted(dates.get(symbol, np.array([], "M8[ns]")), f["trade_date"].to_numpy()[rows], side="right")
    age = (f["trade_date"] - f["report_period"]).dt.days.to_numpy()
    same = f["symbol"].eq(f["symbol"].shift()).to_numpy()
    allowed = (known != np.roll(known, 1)) | (age > MAX_REPORT_AGE_DAYS) & (np.roll(age, 1) <= MAX_REPORT_AGE_DAYS)
    out = {}
    for name in ITEMS[1:]:
        x = f[name].to_numpy()
        moved = same & (x != np.roll(x, 1)) & ~(np.isnan(x) & np.isnan(np.roll(x, 1)))
        out[name] = {"changes": int(moved.sum()), "violations": int((moved & ~allowed).sum())}
    return {"passed": all(v["changes"] > 0 and v["violations"] == 0 for v in out.values()), **out}


def values_to_read(table: pd.DataFrame, readings: pd.DataFrame) -> dict:
    """G5: quantiles per year, and for each item the 20 reports with the largest cells, one cell each, with every reading
    behind it. A person reads them; the program does not pass this gate."""
    quarter = readings.assign(quarter=quarter_number(readings["report_period"])).set_index(["symbol", "quarter"])
    year, out = table["trade_date"].dt.year, {"passed": "TO BE READ"}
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


__all__ = ["AGE", "COLUMNS", "CUTS", "UNITS", "arrays", "build", "closes", "differences", "gate_changes", "gate_coverage", "gate_cuts",
           "gate_monthly", "values_to_read"]
