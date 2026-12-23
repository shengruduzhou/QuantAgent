"""Dated share-capital history (total and listed-A shares) and its PIT as-of view.

Source: Eastmoney datacenter table ``RPT_F10_EH_EQUITY`` (F10 "股本结构"). Each
row carries the date a new share count took effect (``END_DATE``) *and* the date
it was disclosed (``NOTICE_DATE``), and delisted companies are included, which is
what a point-in-time market capitalisation needs. The security master only holds
today's share count; using it for history would be look-ahead.

As-of rule: a record is usable from ``max(effective_date, notice_date)``. The one
exception is bonus / capitalisation issues and splits (``送``/``转增``/``缩股``...):
their terms are always published before the ex-date and the raw price moves on
that date, so they are usable from ``effective_date`` even when the vendor row
carries a later notice.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quantagent.data.ashare.http import RETRY_OK, HttpClient, utc_now

ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORT = "RPT_F10_EH_EQUITY"
A_SHARE_TYPE = "058001001"
PAGE_SIZE = 500
MAX_PAGE_BYTES = 8 << 20               # 500 short records
_FIELDS = {
    "SECUCODE": "symbol", "END_DATE": "effective_date", "NOTICE_DATE": "notice_date",
    "TOTAL_SHARES": "total_shares", "LISTED_A_SHARES": "listed_a_shares",
    "H_FREE_SHARE": "h_shares", "B_FREE_SHARE": "b_shares", "CHANGE_REASON": "change_reason",
}
COLUMNS = [*_FIELDS.values(), "available_at", "source", "source_endpoint",
           "retrieved_at", "quality_status"]
#: Pure share-count rescalings: the price adjusts on the same date.
_RESCALING_REASON = "送|转增|缩股|拆"


class ShareCapitalError(RuntimeError):
    """The vendor answer cannot be turned into a trustworthy history."""


def fetch_window(client: HttpClient, start: str, end: str) -> pd.DataFrame:
    """Every A-share equity record with ``start <= END_DATE <= end``; raises if incomplete.

    An empty answer is refused as well: every year since 1984 has records.
    """
    rows: list[dict[str, Any]] = []
    page, pages, expected = 1, 1, None
    while page <= pages:
        outcome = client.get_json(ENDPOINT, params={
            "reportName": REPORT, "columns": ",".join(_FIELDS), "source": "WEB", "client": "WEB",
            "filter": (f"(SECURITY_TYPE_CODE=\"{A_SHARE_TYPE}\")(END_DATE>='{start}')"
                       f"(END_DATE<='{end}')"),
            "sortColumns": "SECUCODE,END_DATE", "sortTypes": "1,1",
            "pageSize": str(PAGE_SIZE), "pageNumber": str(page),
        })
        if not outcome.ok:
            raise ShareCapitalError(f"{start}..{end} page {page}: {outcome.retry_class} {outcome.error}")
        result = (outcome.payload or {}).get("result")
        if not result:
            message = str((outcome.payload or {}).get("message"))
            raise ShareCapitalError(f"{start}..{end} page {page}: {message}")
        pages, expected = int(result["pages"]), int(result["count"])
        rows.extend(result["data"])
        page += 1
    if len(rows) != expected:
        raise ShareCapitalError(f"{start}..{end}: vendor declared {expected} rows, got {len(rows)}")
    # two rows for one name and day mean that a page was served twice and another one lost
    keys = [(row["SECUCODE"], row["END_DATE"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ShareCapitalError(f"{start}..{end}: {len(keys) - len(set(keys))} duplicate records")
    return normalise(rows, utc_now())


def normalise(rows: list[dict[str, Any]], retrieved_at: str) -> pd.DataFrame:
    """Vendor rows to the canonical frame, with ``available_at`` attached."""
    raw = pd.DataFrame(rows, columns=list(_FIELDS)).rename(columns=_FIELDS)
    for column in ("effective_date", "notice_date"):
        raw[column] = pd.to_datetime(raw[column], errors="coerce").dt.normalize()
    for column in ("total_shares", "listed_a_shares", "h_shares", "b_shares"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce").astype(float)
    rescaling = raw["change_reason"].astype(str).str.contains(_RESCALING_REASON, regex=True)
    latest = raw[["effective_date", "notice_date"]].max(axis=1)
    raw["available_at"] = raw["effective_date"].where(rescaling, latest)
    # An undated disclosure cannot be placed in time; keep the row, never use it.
    usable = raw["effective_date"].notna() & (raw["notice_date"].notna() | rescaling)
    raw["available_at"] = raw["available_at"].where(usable)
    raw["source"] = "eastmoney"
    raw["source_endpoint"] = f"{ENDPOINT}#{REPORT}"
    raw["retrieved_at"] = retrieved_at
    raw["quality_status"] = np.where(usable & (raw["total_shares"] > 0), RETRY_OK, "UNUSABLE")
    return raw[COLUMNS]


def shares_asof(history: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index,
                column: str) -> np.ndarray:
    """``(len(dates), len(symbols))`` float64 share counts knowable at each date's close.

    Among the records available by date ``t`` the one with the latest
    ``effective_date`` is in force, so a late filing about an old quarter never
    overrides a newer known share count. Unknown stays NaN.
    """
    out = np.full((len(dates), len(symbols)), np.nan)
    usable = history[(history["quality_status"] == RETRY_OK) & (history[column] > 0)]
    position = {symbol: j for j, symbol in enumerate(symbols)}
    for symbol, group in usable.groupby("symbol", sort=False):
        j = position.get(symbol)
        if j is None:
            continue
        group = group.sort_values(["available_at", "effective_date", "notice_date"], kind="mergesort")
        effective = group["effective_date"].to_numpy()
        newest = np.maximum.accumulate(effective)
        keep = effective == newest
        start = np.searchsorted(dates.to_numpy(), group["available_at"].to_numpy()[keep], side="left")
        for row, value in zip(start, group[column].to_numpy()[keep]):
            out[row:, j] = value
    return out


__all__ = ["COLUMNS", "ShareCapitalError", "fetch_window", "normalise", "shares_asof"]
