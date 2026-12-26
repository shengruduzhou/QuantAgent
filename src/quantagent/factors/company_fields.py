"""The three first-published company items of FUND_C33 on every session, for the factor engine.

``slow_characteristics`` computes the items, from the same reports and readings as the registered test. A filing has a
day but no hour, so it counts from the first session after the day it was published (``available_at``): one session
later than "known at 22:00" could claim. The market value is the raw close of the day x the total shares known that day.

Two rules are added here: a company whose newest report is overdue has no items, and a quarter in which the company
became another one has no items either. The gates are in ``research.company_fields_gates``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.ashare.slow_characteristics import ITEMS, quarter_number, signal_panel
from quantagent.factors.fields import panel_rows
from quantagent.factors.formula import PURE

FIRST_DAY, LAST_DAY = pd.Timestamp("2012-01-04"), pd.Timestamp("2025-08-29")
AGE = "days_since_report"                        # calendar days since the newest report was published, at least 1
OVERDUE = "report_overdue"                       # 1 when a newer report was due by law, 0 when not; missing before the first report
UNITS = {**dict.fromkeys(ITEMS, PURE), AGE: PURE, OVERDUE: PURE}
COLUMNS = ["symbol", "trade_date", "report_period", *UNITS]
#: the last day by law (month, day) and the period that is due by then, as quarters after the first quarter of the year.
#: The annual report is due with the one of the first quarter
DUE = (((4, 30), 0), ((8, 31), 1), ((10, 31), 2))
#: total assets that at least double or halve within a quarter: mostly a backdoor listing, whose year to date less that of
#: the shell is no quarter of either company, but also an acquisition, or a listing that has just raised its capital
ASSET_JUMP = 2.0


def closes(data: Path) -> pd.DataFrame:
    """(symbol, trade_date, close) of every row of the study's panels."""
    return panel_rows(data, str(FIRST_DAY.date()), str(LAST_DAY.date()), ["symbol", "trade_date", "close"])


def market_values(close: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``close`` with ``market_value``."""
    sessions, symbols = pd.DatetimeIndex(np.sort(close["trade_date"].unique())), pd.Index(np.sort(close["symbol"].unique()))
    count = shares_asof(shares, sessions, symbols, "total_shares")
    return close.assign(market_value=close["close"].to_numpy() * count[
        sessions.get_indexer(close["trade_date"]), symbols.get_indexer(close["symbol"])])


def registered_items(keys: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """One row per row of ``keys`` (from ``market_values``): the items as the registered test defines them."""
    for frame in (reports, readings):
        if (frame["available_at"] != frame["available_at"].dt.normalize()).any() or (frame["available_at"] <= frame["ann_date"]).any():
            raise ValueError("a report must count from a session after the day it was published")
    table = signal_panel(keys, reports, readings)
    published = table[["symbol", "report_period"]].merge(reports[["symbol", "report_period", "ann_date"]], how="left", validate="many_to_one")
    table[AGE] = (table["trade_date"] - published["ann_date"]).dt.days.astype(float)
    return table[[c for c in COLUMNS if c != OVERDUE]]


def last_due(day: pd.Series) -> pd.Series:
    """Number of the newest quarter whose report was due before each day."""
    monthday = day.dt.month * 100 + day.dt.day
    quarter = pd.Series(-2, index=day.index)                                           # before May: the third quarter of last year
    for (month, last), number in DUE:
        quarter = quarter.mask(monthday > month * 100 + last, number)
    return day.dt.year * 4 + quarter


def overdue(table: pd.DataFrame) -> pd.Series:
    known = table["report_period"].notna()
    quarter = quarter_number(table.loc[known, "report_period"]).reindex(table.index)
    return (quarter < last_due(table["trade_date"])).astype(float).where(known)


def changed_companies(readings: pd.DataFrame) -> pd.MultiIndex:
    """(symbol, quarter) whose total assets are at least ``ASSET_JUMP`` times, or at most a part of, those of the quarter before."""
    assets = readings.assign(quarter=quarter_number(readings["report_period"])).set_index(["symbol", "quarter"])["total_assets"]
    assets = assets[assets > 0]
    before = pd.Series(assets.to_numpy(), pd.MultiIndex.from_arrays([assets.index.get_level_values(0), assets.index.get_level_values(1) + 1]))
    ratio = assets / before.reindex(assets.index)
    return ratio.index[(ratio >= ASSET_JUMP) | (ratio <= 1 / ASSET_JUMP)]


def not_one_quarter(table: pd.DataFrame, readings: pd.DataFrame) -> dict[str, np.ndarray]:
    """The rows in which each item takes a profit or a capital from both sides of such a quarter.

    Both assets were known whenever the item is there, because it needs a reading of each of the two reports.
    """
    known, changed = table["report_period"].notna(), changed_companies(readings)
    quarter = quarter_number(table.loc[known, "report_period"]).reindex(table.index, fill_value=-9)
    now, year_ago = (pd.MultiIndex.from_arrays([table["symbol"], quarter - k]).isin(changed) for k in (0, 4))
    return {"earnings_yield_q": now, "roe_q": now, "roa_change_4q": now | year_ago}


def with_rules(table: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    late = overdue(table)
    out = table.assign(**{OVERDUE: late}, **{name: table[name].mask(mask) for name, mask in not_one_quarter(table, readings).items()})
    out[list(ITEMS)] = out[list(ITEMS)].mask(late.eq(1))
    return out[COLUMNS]


def build(close: pd.DataFrame, shares: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """One row per row of ``close``; what was not published, could not be read, or fails a rule is missing."""
    return with_rules(registered_items(market_values(close, shares), reports, readings), readings)


def arrays(table: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """float32, stocks x sessions, as in ``fields.Fields.values``; a stock or a session the table lacks is missing."""
    table = table[table["symbol"].isin(symbols) & table["trade_date"].isin(sessions)]
    row, column = symbols.get_indexer(table["symbol"]), sessions.get_indexer(table["trade_date"])
    if (row < 0).any() or (column < 0).any():    # -1 would write into the last stock or the last session
        raise ValueError("a row outside the grid")
    out = {name: np.full((len(symbols), len(sessions)), np.nan, np.float32) for name in UNITS}
    for name, values in out.items():
        values[row, column] = table[name].to_numpy()
    return out


__all__ = ["AGE", "ASSET_JUMP", "COLUMNS", "FIRST_DAY", "LAST_DAY", "OVERDUE", "UNITS", "arrays", "build", "changed_companies", "closes", "last_due",
           "market_values", "not_one_quarter", "overdue", "registered_items", "with_rules"]
