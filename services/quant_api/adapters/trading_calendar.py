"""The exchange calendar every dated judgement on this machine relies on."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

TRADING_CALENDAR = Path("data/u0/pit/trading_calendar.parquet")


def read_sessions(runtime_root: Path) -> tuple[list[date], str | None]:
    """Open days in order, or no days and the reason they cannot be read."""
    try:
        frame = pl.read_parquet(runtime_root / TRADING_CALENDAR)
        if "is_open" in frame.columns:
            frame = frame.filter(pl.col("is_open"))
        return frame["trade_date"].cast(pl.Date).unique().sort().to_list(), None
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        return [], f"交易日历不可读：{type(exc).__name__}"
