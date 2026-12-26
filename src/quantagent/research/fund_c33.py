"""FUND_C33: the universe, cells, score, books and verdict of the pre-registered test.

``docs/research/preregistrations/FUND_C33_preregistration.md`` decides every number here;
section numbers in comments refer to it. This module holds what is decided before any
return exists (lists of names) and the arithmetic applied to two NAV series afterwards.
It never reads a later price: ``Market`` carries the signal days only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from quantagent.backtest.quarantine import QuarantineViolation, check_window, violation_message
from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.ashare.slow_characteristics import ITEMS

TABLES = "v6_20261226a"                        # version of the fundamentals tables, for their builder and for the runner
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

# readings of section 9 that its text leaves open, accepted by the coordinator on 2026-12-24
LEAVE_ONE_OUT_MIN_ITEMS = 2                    # "at least two items" stays: both of the remaining ones are needed
UPPER_HALF_FROM = 0.5                          # quantile of the value of that day's final universe; at it = kept
NOT_MOVED_BY_THE_LATE_RUN = "2025-08-28"       # the extension signal: one session later it would execute in quarantine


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
    sessions: pd.DatetimeIndex                 # trading days of the sample's window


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
    return Market(signals, sessions[at + 1], symbols, cap, code, names, eligible, listed, sessions)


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



def on_grid(market: Market, panel: pd.DataFrame, columns) -> dict[str, np.ndarray]:
    """Panel columns as (signal, name) arrays; a row that is not in the panel is missing."""
    row, column = market.signals.get_indexer(panel["trade_date"]), market.symbols.get_indexer(panel["symbol"])
    ok = (row >= 0) & (column >= 0)
    if panel.loc[ok].duplicated(["trade_date", "symbol"]).any():
        raise ValueError("two panel rows for one name and day")
    out = {}
    for name in columns:
        out[name] = np.full(market.cap.shape, np.nan)
        out[name][row[ok], column[ok]] = panel[name].to_numpy(float)[ok]
    return out


def cells(industry: np.ndarray, cap: np.ndarray, use: np.ndarray, groups: int = SIZE_GROUPS) -> np.ndarray:
    """Section 4.2: industry x market value; min(groups, n // 15) equal groups, at least one. -1 = not used."""
    out, number = np.full(len(industry), -1), 0
    for code in np.unique(industry[use]):
        names = np.flatnonzero(use & (industry == code))
        names = names[np.argsort(cap[names], kind="stable")]
        for part in np.array_split(names, max(1, min(groups, len(names) // MIN_CELL))):
            out[part] = number
            number += 1
    return out


def composite(items: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Section 2: the mean of ``(rank - 0.5) / n - 0.5`` within the cell over the items a name has.

    Rounded to 12 decimals: equal sums of ranks must be equal numbers for the tie rule to apply.
    """
    data = pd.DataFrame(np.where(cell >= 0, items, np.nan).T)
    groups = data.groupby(cell)
    ranks = (groups.rank() - 0.5) / groups.transform("count") - 0.5
    return np.round(ranks.mean(axis=1).to_numpy(), 12)


def select(cell: np.ndarray, score: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Section 4.3: the top fifth of every cell; a held name stays while it is in the top two fifths.

    ``held`` is the list of the previous signal. Equal scores are ordered by symbol, which is
    the order of the columns.
    """
    chosen = []
    for number in range(cell.max() + 1):
        names = np.flatnonzero(cell == number)
        names = names[np.argsort(-score[names], kind="stable")]
        take, zone = max(1, (SELECT * len(names) + 5) // 10), (KEEP * len(names) + 5) // 10
        stays = [n for n in names[:zone] if held[n]]
        chosen += (stays + [n for n in names if n not in stays])[:take]
    return np.sort(np.array(chosen, dtype=int))


@dataclass(frozen=True)
class Books:
    """What the evaluator receives: for each signal the selected names, and every name of the universe."""

    use: np.ndarray                            # eligible and scored
    cell: np.ndarray
    score: np.ndarray
    chosen: np.ndarray
    items_held: np.ndarray                     # number of items behind each score

    def names(self, market: Market, which: str, days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
        row, column = np.nonzero(self.chosen if which == "strategy" else self.use)
        return pd.DataFrame({"trade_date": (market.signals if days is None else days)[row],
                             "symbol": market.symbols[column]})


def build_books(market: Market, items: dict[str, np.ndarray], *, within: np.ndarray | None = None,
                groups: int = SIZE_GROUPS, value_from: float | None = None, min_items: int = MIN_ITEMS) -> Books:
    """Sections 2 and 4. The keyword arguments serve the secondary runs only."""
    stack = np.stack([items[name] for name in items])
    count = np.isfinite(stack).sum(axis=0)
    use = market.eligible & (count >= min_items)
    if within is not None:
        use &= within
    if value_from is not None:
        use &= market.cap >= np.nanquantile(np.where(use, market.cap, np.nan), value_from, axis=1)[:, None]
    cell, score, chosen = np.full(use.shape, -1), np.full(use.shape, np.nan), np.zeros(use.shape, bool)
    held = np.zeros(use.shape[1], bool)
    for t in range(len(use)):
        if not use[t].any():
            raise ValueError(f"no scored name on {market.signals[t].date()}")
        cell[t] = cells(market.industry[t], market.cap[t], use[t], groups)
        score[t] = composite(stack[:, t], cell[t])
        chosen[t, select(cell[t], score[t], held)] = True
        held = chosen[t]
    return Books(use, cell, score, chosen, np.where(use, count, 0))


def placebo_items(market: Market, seed: int, missing: float = 0.045) -> dict[str, np.ndarray]:
    """Random persistent items with whole quarters missing. No characteristic is read."""
    g = np.random.default_rng(seed)
    state = g.standard_normal((len(ITEMS), len(market.symbols)))
    quarter, absent, out = None, None, {name: np.full(market.cap.shape, np.nan) for name in ITEMS}
    for t, day in enumerate(market.signals):
        if quarter != (quarter := day.to_period("Q")):
            state = 0.72 * state + np.sqrt(1 - 0.72 ** 2) * g.standard_normal(state.shape)
            absent = g.random(len(market.symbols)) < missing
        for k, name in enumerate(ITEMS):
            out[name][t] = np.where(absent, np.nan, state[k])
    return out


__all__ = ["Books", "EARLY", "ITEMS", "LAST_DAY", "MAIN", "Market", "Sample", "build_books", "build_market", "cells",
           "composite", "guard", "load_market", "on_grid", "panel_keys", "placebo_items", "select", "signal_days"]
