"""Point-in-time wide inputs for the factor risk model.

Turns the certified execution panel plus the dated share-capital history into
``(sessions, names)`` arrays. A session without a trade is *missing*, never a zero
return: suspended, gap and write-off rows only carry the last traded price so that a
holding can be marked, and the first return after a halt is kept apart from ordinary
one-day returns (``gap`` counts the sessions it spans).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quantagent.backtest.quarantine import QuarantineViolation, check_window, violation_message
from quantagent.data.ashare.gold_bridge import exchange_suffix
from quantagent.data.ashare.share_capital import shares_asof

SCORING_EXCHANGES = ("SH", "SZ")
_PANEL_COLUMNS = ["symbol", "trade_date", "close", "volume", "adjust_factor",
                  "gap_classification", "limit_up_status", "limit_down_status"]


class RiskModelInputError(ValueError):
    """A required input is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class RiskInputs:
    """Aligned ``(T, N)`` arrays; every value at row ``t`` was known at the close of ``t``."""

    dates: pd.DatetimeIndex
    symbols: pd.Index
    traded: np.ndarray        # bool, an actual trade print exists
    locked: np.ndarray        # bool, close at (or not provably off) a price limit
    price: np.ndarray         # float64 adjusted close, last traded value carried
    ret: np.ndarray           # float32 return since the previous trade, NaN if no trade
    gap: np.ndarray           # int16 sessions spanned by ``ret`` (1 = ordinary day)
    turnover: np.ndarray      # float32 volume / listed A shares, 0 when not traded
    total_cap: np.ndarray     # float32 CNY, total shares x last raw close
    float_cap: np.ndarray     # float32 CNY, listed A shares x last raw close
    age: np.ndarray           # int32 sessions since listing (0 = listing session)
    in_estimation_market: np.ndarray  # (N,) bool, Shanghai / Shenzhen

    @property
    def clean(self) -> np.ndarray:
        """Traded today and in the previous session, so ``ret`` is a one-day return."""
        return self.traded & (self.gap == 1) & np.isfinite(self.ret)

    def truncate(self, end: object) -> "RiskInputs":
        """The same inputs as they stood at the close of ``end``."""
        stop = int(self.dates.searchsorted(pd.Timestamp(end), side="right"))
        cut = {f.name: getattr(self, f.name)[:stop] for f in fields(self)
               if f.name not in ("symbols", "in_estimation_market")}
        return replace(self, **cut)


def refuse_quarantined(start: object, end: object) -> None:
    """Raise if ``[start, end]`` touches a quarantined window (no override here)."""
    window = check_window(start, end)
    if window is not None:
        raise QuarantineViolation(violation_message(start, end, window), window)


def load_inputs(panel_path: str | Path, shares_path: str | Path, master_path: str | Path,
                *, end: str) -> RiskInputs:
    """Read the panel up to ``end`` and align it with share counts and listing dates."""
    table = pq.read_table(
        panel_path, columns=_PANEL_COLUMNS,
        filters=[("trade_date", "<=", pd.Timestamp(end))],
        read_dictionary=["symbol", "gap_classification", "limit_up_status", "limit_down_status"])
    if table.num_rows == 0:
        raise RiskModelInputError(f"{panel_path} has no rows up to {end}")

    def equals(column: str, value: str) -> np.ndarray:
        return pc.equal(table[column], value).to_numpy()

    codes, names = pd.factorize(table["symbol"].to_pandas(), sort=True)
    trade_date = table["trade_date"].to_pandas()
    frame = {
        "close": table["close"].to_numpy(), "volume": table["volume"].to_numpy(),
        "factor": table["adjust_factor"].to_numpy(),
        "traded": equals("gap_classification", "TRADED"),
        "locked": ~(equals("limit_up_status", "FALSE") & equals("limit_down_status", "FALSE")),
    }
    del table
    dates = pd.DatetimeIndex(np.sort(trade_date.unique()))
    refuse_quarantined(dates[0], dates[-1])
    row = dates.get_indexer(trade_date)
    symbols = pd.Index(np.asarray(names, dtype=object).astype(str), name="symbol")
    if len(np.unique(row.astype(np.int64) * len(symbols) + codes)) != len(row):
        raise RiskModelInputError("duplicate (symbol, trade_date) rows in the panel")

    def wide(key: str, fill: object, dtype: type) -> np.ndarray:
        out = np.full((len(dates), len(symbols)), fill, dtype=dtype)
        out[row, codes] = frame.pop(key)
        return out

    traded = wide("traded", False, bool)
    locked = wide("locked", False, bool)
    close, volume = wide("close", np.nan, np.float64), wide("volume", 0.0, np.float64)
    factor = wide("factor", np.nan, np.float64)
    history = pd.read_parquet(shares_path)
    master = pd.read_parquet(master_path, columns=["symbol", "listing_date"])
    listing = master.drop_duplicates("symbol").set_index("symbol")["listing_date"].reindex(symbols)
    return assemble(dates, symbols, traded=traded, locked=locked, close=close, factor=factor,
                    volume=volume, total_shares=shares_asof(history, dates, symbols, "total_shares"),
                    float_shares=shares_asof(history, dates, symbols, "listed_a_shares"),
                    listing=pd.to_datetime(listing))


def assemble(dates: pd.DatetimeIndex, symbols: pd.Index, *, traded: np.ndarray, locked: np.ndarray,
             close: np.ndarray, factor: np.ndarray, volume: np.ndarray, total_shares: np.ndarray,
             float_shares: np.ndarray, listing: pd.Series) -> RiskInputs:
    """Derive returns, gaps, turnover and capitalisations from aligned raw arrays."""
    shape = (len(dates), len(symbols))
    for name, value in dict(traded=traded, locked=locked, close=close, factor=factor, volume=volume,
                            total_shares=total_shares, float_shares=float_shares).items():
        if value.shape != shape:
            raise RiskModelInputError(f"{name} has shape {value.shape}, expected {shape}")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise RiskModelInputError("dates must be strictly increasing")
    valid = traded & (close > 0) & (factor > 0)
    session = np.arange(shape[0], dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(valid, session, -1), axis=0)   # last trade up to t
    previous = np.vstack([np.full((1, shape[1]), -1, dtype=last.dtype), last[:-1]])
    column = np.arange(shape[1])[None, :]

    def carried(values: np.ndarray, where: np.ndarray) -> np.ndarray:
        return np.where(where >= 0, values[np.maximum(where, 0), column], np.nan)

    adjusted = close * factor
    price = carried(adjusted, last)
    known = valid & (previous >= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.where(known, adjusted / carried(adjusted, previous) - 1.0, np.nan)
        turnover = np.where(valid, volume / float_shares, 0.0)
        raw_close = carried(close, last)
        total_cap, float_cap = total_shares * raw_close, float_shares * raw_close
    gap = np.where(known, session - previous, 0)
    # Listing sessions before the panel's first date count as "old enough".
    listed = dates.searchsorted(listing.to_numpy(dtype="datetime64[ns]"))
    before = (listing < dates[0]).to_numpy()
    first = np.where(before, -10_000, listed)
    age = np.where(listing.isna().to_numpy()[None, :], -1, session - first[None, :])
    exchange = exchange_suffix(pd.Series(symbols.to_numpy())).to_numpy()
    return RiskInputs(
        dates=dates, symbols=symbols, traded=valid, locked=locked & valid, price=price,
        ret=ret.astype(np.float32), gap=np.minimum(gap, 32_000).astype(np.int16),
        turnover=turnover.astype(np.float32), total_cap=total_cap.astype(np.float32),
        float_cap=float_cap.astype(np.float32), age=age.astype(np.int32),
        in_estimation_market=np.isin(exchange, SCORING_EXCHANGES))


def industry_codes(membership: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index,
                   ) -> tuple[np.ndarray, tuple[str, ...]]:
    """Dated industry membership as ``(T, N)`` codes (``-1`` = unknown) plus industry names.

    ``membership`` needs ``symbol, industry, start_date, end_date`` (NaT = still open, else
    inclusive) and ``available_at``. A row applies from the later of start and availability, so
    a snapshot taken at one date says nothing about earlier dates. The old row stays in force until
    an adjoining successor is usable: ending it earlier would announce a change nobody knew of.
    """
    required = ["symbol", "industry", "start_date", "end_date", "available_at"]
    missing = [c for c in required if c not in membership.columns]
    if missing:
        raise RiskModelInputError(f"industry membership lacks {missing}; an undated map is look-ahead")
    table = membership[required].copy()
    for column in required[2:]:
        table[column] = pd.to_datetime(table[column])
    if table[["symbol", "industry", "start_date", "available_at"]].isna().any().any():
        raise RiskModelInputError("industry membership has rows without symbol, industry or dates")
    names = tuple(sorted(table["industry"].astype(str).unique()))
    out = np.full((len(dates), len(symbols)), -1, dtype=np.int16)
    table["code"] = pd.Index(names).get_indexer(table["industry"].astype(str))
    table["column"] = symbols.get_indexer(table["symbol"].astype(str))
    table["start"] = dates.searchsorted(table["start_date"].to_numpy())
    table["usable"] = dates.searchsorted(table[["start_date", "available_at"]].max(axis=1).to_numpy())
    table["stop"] = np.where(table["end_date"].isna(), len(dates),
                             dates.searchsorted(table["end_date"].to_numpy(), side="right"))
    for j, rows in table[table["column"] >= 0].groupby("column", sort=False):
        rows = rows.sort_values("start_date", kind="stable")
        ends, starts = rows["end_date"], rows["start_date"].shift(-1)
        if (starts.notna() & (ends.isna() | (ends > starts) | (rows["start_date"] == starts))).any():
            raise RiskModelInputError(f"{symbols[j]} has overlapping industry intervals")
        superseded = len(dates)                     # first session a later row is usable
        following = len(dates) + 1
        for row in rows.iloc[::-1].itertuples(index=False):
            adjoining = following <= row.stop
            out[row.usable:superseded if adjoining else min(row.stop, superseded), j] = row.code
            superseded, following = min(superseded, row.usable), row.start
    return out, names


def read_industries(path: str | Path, dates: pd.DatetimeIndex, symbols: pd.Index) -> dict:
    """Keyword arguments of :func:`factor_estimation.estimate` for a dated industry table.

    ``industry_detail`` holds each name's vendor code on each date; it links the old and the new
    system at a reclassification.
    """
    table = pd.read_parquet(path)
    missing = [c for c in ("system", "industry_code") if c not in table.columns]
    if missing:
        raise RiskModelInputError(f"{path} lacks {missing}")
    codes, names = industry_codes(table, dates, symbols)
    if not (table["industry"].astype(str).str.split(":").str[0] == table["system"].astype(str)).all():
        raise RiskModelInputError("industry names must carry their classification system")
    fine, labels = industry_codes(table.assign(industry=table["industry_code"].astype(str)), dates, symbols)
    detail = np.append(np.array([int(x) for x in labels], dtype=np.int32), -1)[fine]
    return {"industry": codes, "industry_names": names, "industry_detail": detail}


__all__ = ["RiskInputs", "RiskModelInputError", "assemble", "industry_codes", "load_inputs",
           "read_industries", "refuse_quarantined"]
