"""Dated states of the certified panel: ST, delisting periods, price-limit exceptions.

Every table here holds half-open spells ``[effective_start, effective_end)``: the end is
the first day *out* of the state, and a missing end means the state still holds. The two
ST sources do not agree on that: Shenzhen's register gives the first day out, Shanghai's
evidence (ENG_ST35) the last day in. They are brought to one convention here and nowhere
else (ENG_PANEL33).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from quantagent.data.ashare.gold_bridge import MASK_FALSE, MASK_TRUE, MASK_UNKNOWN, GoldBridgeError
from quantagent.data.ashare.session_gaps import load_delisting_periods

#: No delisting period has been longer than this (30 sessions until 2020, 15 since).
LONGEST_DELISTING_PERIOD = 30

#: Stocks that had not finished the share reform (S shares) trade within 5 % without
#: being ST. Their names stand on the companies' notices on cninfo.
LIMIT_EXCEPTIONS = pd.DataFrame(
    [("600182.SH", "2016-01-04", "2026-07-06", 0.05, True,
      "S佳通 on notices up to 2021-04-23 and after 2023-05-16 (SST/S*ST佳通 between)"),
     ("600182.SH", "2026-07-06", None, 0.05, False,
      "S佳通; whether S shares followed the 10 % limit ST shares have from this day on is not verified"),
     ("600733.SH", "2016-01-04", "2018-09-27", 0.05, True,
      "S前锋, S*ST前锋, SST前锋 on notices up to 2018-08-30; first session after the reform 2018-09-27")],
    columns=["symbol", "effective_start", "effective_end", "ratio", "verified", "source"],
).astype({"effective_start": "datetime64[ns]", "effective_end": "datetime64[ns]"})


def st_spells(shenzhen: pd.DataFrame, shanghai: pd.DataFrame) -> pd.DataFrame:
    """One table ``symbol, effective_start, effective_end, state, source`` of both exchanges.

    ``shenzhen``: the short-name register, ST episodes only, ``effective_end`` = first day
    without ST. ``shanghai``: spells of both states, ``end_date`` = last day in the state.
    """
    if other := sorted(set(shenzhen.loc[~shenzhen["symbol"].str.endswith(".SZ"), "symbol"])):
        raise GoldBridgeError(f"Shenzhen's register holds stocks of another exchange: {other[:5]}")
    sz = shenzhen[["symbol", "effective_start", "effective_end"]].assign(
        state=MASK_TRUE, source="szse_short_name_register")
    sh = pd.DataFrame({
        "symbol": shanghai["symbol"],
        "effective_start": pd.to_datetime(shanghai["start_date"]),
        "effective_end": pd.to_datetime(shanghai["end_date"]) + pd.Timedelta(days=1),
        "state": np.where(shanghai["is_st"].astype(bool), MASK_TRUE, MASK_FALSE),
        "source": shanghai["evidence_id"]})
    out = pd.concat([sz, sh], ignore_index=True)
    return out.sort_values(["symbol", "effective_start"], kind="mergesort").reset_index(drop=True)


def delisting_periods(names: pd.DataFrame, events_path: Any, delisting_dates: pd.Series,
                      bars: pd.DataFrame) -> pd.DataFrame:
    """Announced delisting periods (退市整理期) and where one may be missing.

    TRUE spells: Shenzhen from the first day of the short name with 退 (``names``: ``code,
    change_date, name_before, name_after``), Shanghai and Beijing from the company's notice.
    They end on the dated delisting. A delisted Shanghai stock without such a notice gets
    an UNKNOWN spell over its last 30 rows in ``bars`` (``symbol, trade_date``, traded rows).
    Which stocks these are is known only afterwards, so an UNKNOWN spell may be counted but
    must not reach a table that chooses stocks: use :func:`announced`.
    """
    dates = pd.to_datetime(delisting_dates).dropna()
    first = names[names["name_after"].astype(str).str.contains("退")].groupby("code")["change_date"].min()
    shenzhen = pd.DataFrame({"symbol": first.index.astype(str) + ".SZ",
                             "effective_start": pd.to_datetime(first.to_numpy()),
                             "source": "szse_short_name"})
    shenzhen["effective_end"] = shenzhen["symbol"].map(dates)
    notices = load_delisting_periods(events_path, dates)
    notices = notices[~notices["symbol"].str.endswith(".SZ")]
    notices = notices.sort_values("effective_start").drop_duplicates("symbol")
    others = notices[["symbol", "effective_start", "effective_end"]].assign(
        source="cninfo:" + notices["evidence_id"])
    known = pd.concat([shenzhen, others], ignore_index=True).assign(state=MASK_TRUE)
    silent = [s for s in dates.index if s.endswith(".SH") and s not in set(known["symbol"])]
    rows = bars[bars["symbol"].isin(silent)].sort_values(["symbol", "trade_date"])
    tail = rows.groupby("symbol")["trade_date"].apply(lambda d: d.iloc[-LONGEST_DELISTING_PERIOD:].min())
    unknown = pd.DataFrame({"symbol": tail.index, "effective_start": pd.to_datetime(tail.to_numpy()),
                            "effective_end": dates.reindex(tail.index).to_numpy(),
                            "source": "none: delisted without a notice in the cache", "state": MASK_UNKNOWN})
    return pd.concat([known, unknown], ignore_index=True)[
        ["symbol", "effective_start", "effective_end", "state", "source"]
    ].sort_values(["symbol", "effective_start"], kind="mergesort").reset_index(drop=True)


def announced(periods: pd.DataFrame) -> pd.DataFrame:
    """The part of :func:`delisting_periods` that was public on each day it covers."""
    return periods[periods["state"] == MASK_TRUE].reset_index(drop=True)


def buy_exclusion(st_status: Iterable[str], in_delisting_period: Iterable[bool]) -> pd.DataFrame:
    """``buy_excluded`` and its reason. An ST stock is excluded by ``is_st`` already."""
    unknown = np.asarray(st_status, dtype=object) == MASK_UNKNOWN
    period = np.asarray(in_delisting_period, dtype=bool)
    reason = np.where(period, "delisting_period", np.where(unknown, "st_unknown", ""))
    return pd.DataFrame({"buy_excluded": unknown | period, "buy_excluded_reason": reason.astype(object)})
