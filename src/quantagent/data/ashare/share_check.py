"""A day's volume cannot exceed the company's total shares.

This catches a volume in the wrong unit when no turnover is published, where the
usual proof (amount / volume inside [low, high]) has nothing to work with. A name
without a share count is ``UNCHECKED``, never passed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ABOVE = "ABOVE_TOTAL_SHARES"
WITHIN = "WITHIN_TOTAL_SHARES"
UNCHECKED = "UNCHECKED"


def total_shares_on(rows: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Total shares in force and disclosed by each row's trade date; NaN when unknown.

    Same as-of rule as ``share_capital.shares_asof`` on cycle33/risk-model: use that
    once it is merged. A late filing about an older date never replaces a newer count.
    """
    known = history[history["quality_status"].eq("OK") & history["total_shares"].gt(0)]
    known = known.sort_values(["symbol", "available_at", "effective_date", "notice_date"], kind="mergesort")
    known = known[known["effective_date"].eq(known.groupby("symbol")["effective_date"].cummax())]
    known = known.drop_duplicates(["symbol", "available_at"], keep="last")
    left = pd.DataFrame({"symbol": rows["symbol"].astype(str).to_numpy(), "row": np.arange(len(rows)),
                         "day": pd.to_datetime(rows["trade_date"]).astype("datetime64[ns]").to_numpy()})
    right = pd.DataFrame({"symbol": known["symbol"].astype(str), "total": known["total_shares"],
                          "day": known["available_at"].astype("datetime64[ns]")})
    found = pd.merge_asof(left.sort_values("day", kind="mergesort"), right.sort_values("day", kind="mergesort"),
                          on="day", by="symbol")
    return pd.Series(found.sort_values("row")["total"].to_numpy(), index=rows.index)


def check_volume(rows: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """``ABOVE``, ``WITHIN`` or ``UNCHECKED`` per row of (symbol, trade_date, volume)."""
    total = total_shares_on(rows, history)
    return pd.Series(np.select([total.isna(), rows["volume"].gt(total)], [UNCHECKED, ABOVE], WITHIN),
                     index=rows.index)


def history_end(u0: Path) -> pd.Timestamp:
    """Last day the share table claims to cover; NaT (covers nothing) without its manifest."""
    path = Path(u0) / "pit/share_capital/manifest.json"
    return pd.Timestamp(json.loads(path.read_text())["end_date"]) if path.exists() else pd.NaT


def load_history(u0: Path) -> pd.DataFrame:
    """The dated share table; an absent table leaves every name unchecked."""
    path = Path(u0) / "pit/share_capital/share_capital.parquet"
    columns = ["symbol", "effective_date", "notice_date", "available_at", "total_shares", "quality_status"]
    if path.exists():
        return pd.read_parquet(path, columns=columns)
    dates = {c: pd.Series(dtype="datetime64[ns]") for c in ("effective_date", "notice_date", "available_at")}
    return pd.DataFrame({"symbol": pd.Series(dtype=str), **dates, "total_shares": pd.Series(dtype=float),
                         "quality_status": pd.Series(dtype=str)})[columns]
