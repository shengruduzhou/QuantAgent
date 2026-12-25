"""Dated guidance, flash-result and analyst-rating events, with survivorship stated.

Eastmoney's guidance and flash tables hold companies that are listed today; notices
of delisted companies come from cninfo and are read from the original document.
``provenance`` keeps the two apart, because their error rates differ.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from quantagent.data.ashare.disclosures import next_session

NET_PROFIT_PARENT = "004"
GUIDANCE_COLUMNS = ["symbol", "report_period", "ann_date", "available_at", "profit_lower", "profit_upper",
                    "growth_lower", "growth_upper", "is_revision", "provenance", "source_id", "source",
                    "source_endpoint", "retrieved_at", "quality_status"]


def eastmoney_guidance(rows: Iterable[dict], by_code: dict[str, str], sessions) -> pd.DataFrame:
    """Parent net-profit guidance, one row per (symbol, period): the vendor keeps one.

    The vendor writes 0 for both amounts when the notice gave only a percentage;
    those zeros are missing values, not break-even guidance.
    """
    raw = pd.DataFrame([r for r in rows if r["PREDICT_FINANCE_CODE"] == NET_PROFIT_PARENT])
    low, high = (pd.to_numeric(raw[c], errors="coerce") for c in ("PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER"))
    no_amount = low.fillna(0).eq(0) & high.fillna(0).eq(0)
    low, high = low.mask(no_amount), high.mask(no_amount)
    low, high = low.fillna(high), high.fillna(low)
    g_low, g_high = (pd.to_numeric(raw[c], errors="coerce") / 100 for c in ("ADD_AMP_LOWER", "ADD_AMP_UPPER"))
    g_low, g_high = g_low.fillna(g_high), g_high.fillna(g_low)
    out = pd.DataFrame({
        "symbol": raw["SECURITY_CODE"].map(by_code), "report_period": pd.to_datetime(raw["REPORT_DATE"]),
        "ann_date": pd.to_datetime(raw["NOTICE_DATE"]),
        "profit_lower": np.minimum(low, high), "profit_upper": np.maximum(low, high),
        "growth_lower": np.minimum(g_low, g_high), "growth_upper": np.maximum(g_low, g_high),
        "is_revision": pd.NA, "provenance": "vendor_latest_row", "source_id": raw["SECURITY_CODE"],
        "source": "eastmoney", "source_endpoint": "RPT_PUBLIC_OP_NEWPREDICT", "retrieved_at": raw["_retrieved_at"]})
    out["available_at"] = next_session(out["ann_date"], sessions)
    out["quality_status"] = np.where(out["profit_lower"].notna(), "OK",
                                     np.where(out["growth_lower"].notna(), "GROWTH_ONLY", "TEXT_ONLY"))
    return out[GUIDANCE_COLUMNS]


def rating_events(rows: Iterable[dict], by_code: dict[str, str], sessions) -> pd.DataFrame:
    """Analyst reports with the rating change the vendor derived from the same broker.

    ``infoCode`` carries the date the vendor received the report, which can be weeks
    after ``publishDate``. The later of the two dates the event.
    """
    raw = pd.DataFrame(list(rows)).drop_duplicates("infoCode")
    published = pd.to_datetime(raw["publishDate"]).dt.normalize()
    received = pd.to_datetime(raw["infoCode"].str.extract(r"^[A-Z]+(\d{8})")[0], format="%Y%m%d", errors="coerce")
    change = pd.to_numeric(raw["ratingChange"], errors="coerce")
    out = pd.DataFrame({
        "symbol": raw["stockCode"].map(by_code), "report_id": raw["infoCode"],
        "publish_date": published, "vendor_received_date": received,
        "ann_date": np.maximum(published, received.fillna(published)),
        "broker": raw["orgSName"], "rating": raw["emRatingName"], "previous_rating": raw["lastEmRatingName"],
        "rating_direction": change.map({0: 1, 1: -1, 2: 0, 3: 0}), "is_initiation": change.eq(2),
        "source": "eastmoney", "source_endpoint": "reportapi/report/list", "retrieved_at": raw["_retrieved_at"]})
    out["available_at"] = next_session(out["ann_date"], sessions)
    out["quality_status"] = np.where(received.isna(), "NO_RECEIVED_DATE", "OK")
    return out


def date_at_last_notice(vendor: pd.DataFrame, last_notice: pd.Series, sessions) -> tuple[pd.DataFrame, int]:
    """Date each vendor guidance row no earlier than the last notice of its period.

    The vendor keeps one row per period. Where a period had several notices, that row
    may show the revised amounts under the first notice's date; the later date cannot
    make them visible too early. ``last_notice`` is keyed by (symbol, report_period).
    """
    vendor = vendor.reset_index(drop=True)
    last = pd.Series(last_notice.reindex(pd.MultiIndex.from_frame(
        vendor[["symbol", "report_period"]])).to_numpy(), index=vendor.index)
    behind = last > vendor["ann_date"]
    vendor["ann_date"] = vendor["ann_date"].mask(behind, last)
    vendor["available_at"] = next_session(vendor["ann_date"], sessions)
    return vendor, int(behind.sum())
