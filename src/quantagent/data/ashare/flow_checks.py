"""Data gates of the flow tables (ALPHA_C33 section 2): complete, in our units, delisted stocks included.

Each function returns ``{"passed": bool, ...}`` with the numbers behind it. None of them looks at a return.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

A_SHARE = r"(60|68)\d{4}\.SH|(00|30)\d{4}\.SZ"
PERIODS = {"2012-2015": (2012, 2015), "2016-2019": (2016, 2019), "2020-2025": (2020, 2025)}
MIN_ADD_UP, MIN_SAME_CLOSE, MIN_EXCHANGE_DAYS = 0.999, 0.99, 20
#: how often a stock that was delisted later appears in a table, relative to the others of its year and size of trading
MIN_DELISTED_RATE, MIN_DELISTED_NAMES = 0.7, 30


def margin_complete(margin: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict:
    """Both exchanges on every session; in Shenzhen balances follow from purchases and repayments where these are known.

    Shanghai's own files do not always add up (80 % of the stocks on 2015-03-03), so its share is only reported.
    """
    exchange = margin["symbol"].str[-2:]
    rows = margin.groupby(["trade_date", exchange]).size().unstack(fill_value=0).reindex(index=sessions, columns=["SH", "SZ"], fill_value=0)
    m = margin.assign(exchange=exchange, place=sessions.get_indexer(margin["trade_date"])).sort_values(["symbol", "place"])
    before = m.groupby("symbol")[["loan_balance", "place"]].shift(1)
    follows = m["place"].sub(before["place"]).eq(1) & m["loan_purchases"].notna()
    left = (before["loan_balance"] + m["loan_purchases"] - m["loan_repayments"] - m["loan_balance"]).abs()
    fits = left.le(1e-3 * m["loan_balance"].clip(lower=1e4))[follows].groupby(m["exchange"][follows]).mean()
    empty = [f"{day.date()}" for day in rows.index[rows.eq(0).any(axis=1)]]
    return {"passed": bool(not empty and fits.get("SZ", 0) >= MIN_ADD_UP), "sessions": len(sessions), "sessions_without_an_exchange": empty[:20],
            "balances_that_add_up": fits.round(5).to_dict()}


def same_as_exchange(margin: pd.DataFrame, files: Mapping[pd.Timestamp, pd.DataFrame]) -> dict:
    """The A shares in Shanghai's own files of some sessions, number by number. The files also list funds, which no other
    gate and no formula sees."""
    wrong = {}
    for day, own in files.items():
        own, numbers = own[own["symbol"].str.fullmatch(A_SHARE)].set_index("symbol"), own.columns.drop("symbol")
        ours = margin[margin["trade_date"].eq(day) & margin["symbol"].str.fullmatch(A_SHARE).fillna(False)
                      & margin["symbol"].str.endswith(".SH")].set_index("symbol")[numbers]
        same = (ours.reindex(own.index.union(ours.index)) - own.reindex(own.index.union(ours.index))).abs().le(1)
        if not same.to_numpy().all():
            wrong[f"{day.date()}"] = int((~same).any(axis=1).sum())
    return {"passed": len(files) >= MIN_EXCHANGE_DAYS and not wrong, "sessions": len(files), "stocks_that_differ": wrong}


def same_prices(events: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """The vendor's close, or the amount traded, of the stock's day equals the execution panel's: right day, right unit."""
    column = "close" if "close" in events else "amount"
    both = events.merge(panel[["symbol", "trade_date", column]], on=["symbol", "trade_date"], suffixes=("", "_panel"))
    ratio = both[column] / both[f"{column}_panel"]
    same = float((ratio - 1).abs().le(1e-3).mean())
    # some lists add up two or three sessions: there most rows, not all, equal the day's amount
    return {"passed": bool(same >= (MIN_SAME_CLOSE if column == "close" else 0.5) and len(both) > 0.99 * len(events)), "compared": column,
            "rows": len(events), "rows_with_a_price": len(both), "share_equal": round(same, 4), "median_ratio": round(float(ratio.median()), 4)}


def delisted_present(events: pd.DataFrame, day: str, panel: pd.DataFrame, delisted: set[str]) -> dict:
    """Stocks that were delisted later appear about as often as others that traded as much in the same year."""
    year = panel.assign(year=panel["trade_date"].dt.year).groupby(["year", "symbol"])["amount"].median().reset_index()
    year["third"] = year.groupby("year")["amount"].transform(lambda x: np.ceil(x.rank(pct=True) * 3))
    year["later"] = year["symbol"].isin(delisted)
    seen = pd.MultiIndex.from_arrays([events[day].dt.year, events["symbol"]]).unique()
    year["seen"] = pd.MultiIndex.from_frame(year[["year", "symbol"]]).isin(seen)
    out, passed = {}, True
    for name, (first, last) in PERIODS.items():
        part = year[year["year"].between(first, last)]
        rate = part.groupby(["year", "third", "later"])["seen"].mean().unstack().dropna().mean()
        names = int(part.loc[part["later"], "symbol"].nunique())
        relative = float(rate[True] / rate[False]) if len(rate) == 2 and rate[False] > 0 else float("nan")
        out[name] = {"delisted_names": names, "relative_rate": round(relative, 3)}
        passed &= names >= MIN_DELISTED_NAMES and relative >= MIN_DELISTED_RATE
    return {"passed": bool(passed), **out}


__all__ = ["A_SHARE", "delisted_present", "margin_complete", "same_as_exchange", "same_prices"]
