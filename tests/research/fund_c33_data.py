"""Synthetic market data for the FUND_C33 tests: 120 names, 13 months ending before the quarantine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantagent.research import fund_c33 as R

SAMPLE = R.Sample("panel.parquet", "2024-08-01", "2025-08-29", "2024-09-30", "2025-07-31", "2025-08-28")
NAMES = [f"{600000 + i}.SH" for i in range(60)] + [f"{i:06d}.SZ" for i in range(1, 61)]


def panel(seed: int = 0) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    days = pd.bdate_range(SAMPLE.read_from, SAMPLE.read_to)
    price = 10 * np.exp(np.cumsum(g.normal(0, 0.01, (len(days), len(NAMES))), axis=0))
    f = pd.DataFrame({"symbol": np.tile(NAMES, len(days)), "trade_date": np.repeat(days, len(NAMES)),
                      "close": price.round(2).ravel(), "amount": g.uniform(3e7, 9e7, price.size)})
    return f.assign(is_suspended=False, is_st=False, is_limit_up=False)


def master() -> pd.DataFrame:
    return pd.DataFrame({"symbol": NAMES, "listing_date": pd.Timestamp("2010-01-04"), "delisting_date": pd.NaT})


def industry() -> pd.DataFrame:
    return pd.DataFrame({"symbol": NAMES, "industry": [f"SW2021:{'AB'[i % 3 == 0]}" for i in range(len(NAMES))],
                         "start_date": pd.Timestamp("2021-07-31"), "end_date": pd.NaT,
                         "available_at": pd.Timestamp("2021-07-31")})


def shares() -> pd.DataFrame:
    """Market value rises with the symbol, which is the column order of ``Market``."""
    return pd.DataFrame({"symbol": NAMES, "effective_date": pd.Timestamp("2015-01-05"), "notice_date": pd.Timestamp("2015-01-05"),
                         "available_at": pd.Timestamp("2015-01-05"), "quality_status": "OK",
                         "total_shares": [1e8 * (1 + sorted(NAMES).index(name)) for name in NAMES]})


def market(f: pd.DataFrame | None = None, **other) -> R.Market:
    return R.build_market(panel() if f is None else f, other.get("sample", SAMPLE), other.get("master", master()),
                          other.get("industry", industry()), other.get("shares", shares()))
