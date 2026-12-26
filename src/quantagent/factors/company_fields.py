"""The three first-published company items of FUND_C33 on every session, for the factor engine.

``slow_characteristics`` computes the items, from the same reports and readings as the registered test. A filing has a
day but no hour, so it counts from the first session after the day it was published (``available_at``): one session
later than "known at 22:00" could claim. The market value is the raw close of the day x the total shares known that day.

Two rules are added here: a company whose newest report is overdue has no items, and neither has a quarter in which the
company became another one, or for which its total assets do not show that it did not. The gates are in ``research.company_fields_gates``.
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


def asset_steps(readings: pd.DataFrame) -> pd.DataFrame:
    """By (symbol, quarter): ``ratio`` of the total assets to those of the quarter before, and ``known``, the first session after
    both were published. A quarter without two positive readings has no row."""
    f = readings.assign(quarter=quarter_number(readings["report_period"]))
    f = f.loc[f["total_assets"] > 0, ["symbol", "quarter", "total_assets", "available_at"]]
    both = f.merge(f.assign(quarter=f["quarter"] + 1), on=["symbol", "quarter"], suffixes=("", "_before"), validate="one_to_one")
    return both.assign(ratio=both["total_assets"] / both["total_assets_before"],
                       known=both[["available_at", "available_at_before"]].max(axis=1)).set_index(["symbol", "quarter"])[["ratio", "known"]]


def company_changes(table: pd.DataFrame, readings: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """The rows in which an item may take a profit or a capital from two companies, by the reason, which exclude each other.

    ``asset_jump``: the assets of the quarter changed by ``ASSET_JUMP``. ``assets_not_known``: on that day nobody could tell, because
    one of the two was not read, is not positive or not yet published. ``roa_change_4q`` also needs the quarter a year before.
    """
    has, steps = table["report_period"].notna(), asset_steps(readings)
    quarter, jump, unknown = quarter_number(table.loc[has, "report_period"]).reindex(table.index, fill_value=-9), {}, {}
    for ago in (0, 4):
        step = steps.reindex(pd.MultiIndex.from_arrays([table["symbol"], quarter - ago]))
        ratio, known = step["ratio"].to_numpy(), step["known"].to_numpy() <= table["trade_date"].to_numpy()
        jump[ago] = known & ((ratio >= ASSET_JUMP) | (ratio <= 1 / ASSET_JUMP))
        unknown[ago] = has.to_numpy() & ~known
    changed = jump[0] | jump[4]
    return {"asset_jump": {"earnings_yield_q": jump[0], "roe_q": jump[0], "roa_change_4q": changed},
            "assets_not_known": {"earnings_yield_q": unknown[0], "roe_q": unknown[0], "roa_change_4q": (unknown[0] | unknown[4]) & ~changed}}


def with_rules(table: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    late, masks = overdue(table), company_changes(table, readings)
    out = table.assign(**{OVERDUE: late}, **{name: table[name].mask(np.logical_or.reduce([m[name] for m in masks.values()])) for name in ITEMS})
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


__all__ = ["AGE", "ASSET_JUMP", "COLUMNS", "FIRST_DAY", "LAST_DAY", "OVERDUE", "UNITS", "arrays", "asset_steps", "build", "closes",
           "company_changes", "last_due", "market_values", "overdue", "registered_items", "with_rules"]
