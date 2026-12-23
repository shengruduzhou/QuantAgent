"""FUND_C33: the universe, cells, score, books and verdict of the pre-registered test.

``docs/research/preregistrations/FUND_C33_preregistration.md`` decides every number here;
section numbers in comments refer to it. This module holds what is decided before any
return exists (lists of names) and the arithmetic applied to two NAV series afterwards.
It never reads a later price: ``Market`` carries the signal days only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from quantagent.backtest.quarantine import QuarantineViolation, check_window, violation_message
from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.ashare.slow_characteristics import ITEMS

LAST_DAY = pd.Timestamp("2025-08-29")          # nothing later is read, sections 3 and 8
A_SHARE = r"(60|68)\d{4}\.SH|(00|30)\d{4}\.SZ"


@dataclass(frozen=True)
class Sample:
    """Section 3. ``extension`` is a signal that only keeps the valuation running to the month's end."""

    panel: str
    read_from: str
    read_to: str
    first: str
    last: str
    extension: str


MAIN = Sample("gold/full_universe_r29/execution_panel.parquet", "2016-01-04", "2025-08-29",
              "2016-01-29", "2025-07-31", "2025-08-28")
EARLY = Sample("gold/risk_model_v1/panel_ext_2012_2016/execution_panel.parquet", "2013-06-03", "2015-12-31",
               "2014-04-30", "2015-11-30", "2015-12-30")

# section 4
MIN_AGE_DAYS, SIZE_CUT, MIN_ADV, MIN_TRADED = 365, 0.30, 2e7, 15
SIZE_GROUPS, MIN_CELL = 3, 15
SELECT, KEEP = 2, 4                            # tenths of a cell
MIN_ITEMS = 2                                  # section 2


@dataclass(frozen=True)
class Market:
    """What was known at the close of each signal day; rows are signals, columns are names."""

    signals: pd.DatetimeIndex                  # the last one is the extension
    executions: pd.DatetimeIndex               # the session after each signal
    symbols: pd.Index
    cap: np.ndarray                            # total market value, CNY
    industry: np.ndarray                       # code into ``industries``, -1 = unknown
    industries: tuple[str, ...]
    eligible: np.ndarray                       # section 4.1 without the score
    listed: np.ndarray                         # the name has a row that day


def guard(start, end) -> None:
    """Refuse a window that touches a quarantined one (section 3)."""
    hit = check_window(start, end)
    if hit is not None or pd.Timestamp(end) > LAST_DAY:
        raise QuarantineViolation(violation_message(start, end, hit) if hit else f"{end} is after {LAST_DAY.date()}", hit)


def signal_days(sessions: pd.DatetimeIndex, sample: Sample) -> pd.DatetimeIndex:
    """The last session of every month from ``first`` to ``last``, then the extension signal."""
    ends = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max()
    days = pd.DatetimeIndex(ends[(ends >= sample.first) & (ends <= sample.last)])
    if days[0] != pd.Timestamp(sample.first) or days[-1] != pd.Timestamp(sample.last):
        raise ValueError(f"the panel does not hold the signals {sample.first} to {sample.last}")
    if pd.Timestamp(sample.extension) not in sessions[:-1]:
        raise ValueError(f"{sample.extension} has no following session in the panel")
    return days.append(pd.DatetimeIndex([sample.extension]))


def build_market(panel: pd.DataFrame, sample: Sample, master: pd.DataFrame, industry: pd.DataFrame,
                 shares: pd.DataFrame) -> Market:
    """Section 4.1 from raw panel rows; every quantity uses the signal day and earlier days only."""
    f = panel[panel["symbol"].str.fullmatch(A_SHARE)]
    sessions = pd.DatetimeIndex(np.sort(f["trade_date"].unique()))
    guard(sessions[0], sessions[-1])
    symbols = pd.Index(np.sort(f["symbol"].unique()))
    signals = signal_days(sessions, sample)
    at = sessions.get_indexer(signals)
    i, j = sessions.get_indexer(f["trade_date"]), symbols.get_indexer(f["symbol"])

    def wide(values, fill, kind) -> np.ndarray:
        out = np.full((len(sessions), len(symbols)), fill, kind)
        out[i, j] = values
        return out

    listed = wide(True, False, bool)
    amount = np.nan_to_num(wide(f["amount"], 0.0, "f8"))
    flags = {c: wide(f[c].fillna(False).astype(bool), False, bool) for c in ("is_suspended", "is_st", "is_limit_up")}
    traded = listed & ~flags["is_suspended"] & (amount > 0)
    adv = pd.DataFrame(amount).rolling(20, min_periods=20).mean().to_numpy()[at]
    days_traded = pd.DataFrame(traded.astype("f4")).rolling(20, min_periods=20).sum().to_numpy()[at]
    listed, traded, close = listed[at], traded[at], wide(f["close"], np.nan, "f8")[at]
    cap = shares_asof(shares, signals, symbols, "total_shares") * close
    code, names = industry_codes(industry, signals, symbols)
    since = pd.to_datetime(master.drop_duplicates("symbol").set_index("symbol")["listing_date"].reindex(symbols))
    age = (signals.to_numpy()[:, None] - since.to_numpy()[None, :]) / np.timedelta64(1, "D")
    cut = pd.DataFrame(np.where(listed, cap, np.nan)).quantile(SIZE_CUT, axis=1).to_numpy()[:, None]
    eligible = (traded & ~flags["is_st"][at] & ~flags["is_limit_up"][at] & (age >= MIN_AGE_DAYS) & (cap >= cut)
                & (adv >= MIN_ADV) & (days_traded >= MIN_TRADED) & (code >= 0))
    return Market(signals, sessions[at + 1], symbols, cap, code, names, eligible, listed)


def load_market(data: Path, sample: Sample = MAIN) -> Market:
    """The market of one sample from the certified files under ``data`` (runtime/data)."""
    guard(sample.read_from, sample.read_to)
    day = ds.field("trade_date")
    columns = ["symbol", "trade_date", "close", "amount", "is_suspended", "is_st", "is_limit_up"]
    panel = ds.dataset(str(data / sample.panel)).to_table(columns=columns, filter=(
        day >= pd.Timestamp(sample.read_from)) & (day <= pd.Timestamp(sample.read_to))).to_pandas()
    return build_market(panel, sample, pd.read_parquet(data / "u0/security_master.parquet"),
                        pd.read_parquet(data / "u0/pit/industry_sw/industry_sw.parquet"),
                        pd.read_parquet(data / "u0/pit/share_capital/share_capital.parquet"))


def panel_keys(market: Market) -> pd.DataFrame:
    """(symbol, trade_date, market_value) of every listed name on the signal days."""
    row, column = np.nonzero(market.listed)
    return pd.DataFrame({"symbol": market.symbols[column], "trade_date": market.signals[row],
                         "market_value": market.cap[row, column]})


__all__ = ["EARLY", "ITEMS", "LAST_DAY", "MAIN", "Market", "Sample", "build_market", "guard", "load_market",
           "panel_keys", "signal_days", "replace"]
