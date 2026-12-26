"""A small made-up world for the hybrid model: a store of the first round, the tables of the two groups, and what 丁 needs beside them."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.factors.fields import STATES, UNITS
from quantagent.research import hybrid_inputs as inputs
from quantagent.research.alpha_steps import Store

STOCKS = 90
ON = dict.fromkeys(inputs.GATED, True)


class Cut(Store):
    """A store that ends with session ``last``."""

    def __init__(self, store: Store, last: int):
        super().__init__(store.folder)
        self.last = last

    def __getitem__(self, name: str) -> np.ndarray:
        return super().__getitem__(name)[:, :self.last + 1]

    @cached_property
    def sessions(self) -> pd.DatetimeIndex:
        return Store(self.folder).sessions[:self.last + 1]


def store(folder: Path, seed: int = 1, last: str = "2016-12-30", stocks: int = STOCKS) -> Store:
    draw, sessions = np.random.default_rng(seed), pd.bdate_range("2012-01-04", last)
    symbols = pd.Index([f"{600000 + n}.SH" if n % 2 else f"{n + 1:06d}.SZ" for n in range(stocks)]).sort_values()
    shape = (stocks, len(sessions))
    folder.mkdir(parents=True)
    ret = draw.normal(0, 0.02, shape)
    ret[:, 0] = 0
    close = 10 * np.exp(np.cumsum(ret, axis=1))
    x = {name: draw.lognormal(0, 1, shape) for name in UNITS}
    x |= {"close": close, "volume": draw.lognormal(3, 1, shape), "ret1": np.expm1(ret), "twap": close * draw.normal(1, 0.01, shape), "vwap": close * draw.normal(1, 0.01, shape),
          "open": close * draw.normal(1, 0.01, shape), "high": close * 1.02, "low": close * 0.98, "market_cap": close * draw.lognormal(5, 1, (stocks, 1))}
    x["on_margin_list"] = np.repeat((np.arange(stocks) % 3 == 0)[:, None], shape[1], axis=1).astype(float)
    for name in ("loan_balance", "loan_purchases", "loan_repayments", "short_balance", "short_sales"):
        x[name][x["on_margin_list"] == 0] = np.nan
    x["amount"] = x["volume"] * x["vwap"]
    for name in ("limit_up", "limit_down", "unusual_day"):
        x[name] = (draw.random(shape) < 0.05).astype(float)
    block = draw.random(shape) < 0.004           # in 60 sessions one stock in five
    for name in ("block_amount", "block_discount"):
        x[name] = np.where(block, draw.lognormal(0, 1, shape), 0.0)
    halted = draw.random(shape) < 0.02
    for name in ("volume", "amount"):
        x[name][halted] = 0
    for name in STATES:
        x[name] = draw.normal(size=(1, shape[1])).cumsum(1) / 50
    for name, values in x.items():
        np.save(folder / f"{name}.npy", values.astype(np.float32))
    np.save(folder / "universe.npy", ~halted)
    np.save(folder / "industry.npy", np.repeat(draw.integers(0, 5, (stocks, 1)), shape[1], axis=1))
    symbols.to_series().to_frame("symbol").to_parquet(folder / "symbols.parquet", index=False)
    sessions.to_series().to_frame("session").to_parquet(folder / "sessions.parquet", index=False)
    return Store(folder)


def reports(symbols: pd.Index, sessions: pd.DatetimeIndex, seed: int = 2) -> pd.DataFrame:
    """Numbers of shareholders, one report a quarter, in time or nearly so."""
    draw, rows = np.random.default_rng(seed), []
    for symbol in symbols:
        before = None
        for period in pd.date_range("2013-12-31", sessions[-1], freq="QE"):
            due = {3: 30, 6: 62, 9: 31, 12: 120}[period.month]
            told = period + pd.Timedelta(days=int(draw.integers(due // 2, due)))
            holders = int(draw.integers(5_000, 90_000))
            rows.append((symbol, period, told, sessions[min(sessions.searchsorted(told, side="right"), len(sessions) - 1)], holders, holders / before if before else np.nan))
            before = holders
    out = pd.DataFrame(rows, columns=["symbol", "report_period", "ann_date", "available_at", "holders", "ratio_to_previous"])
    return out[out["ann_date"] < sessions[-1]].assign(same_number_quarters_ago=pd.NA, quality_status="OK").reset_index(drop=True)


def notices(symbols: pd.Index, sessions: pd.DatetimeIndex, seed: int = 3, rows: int = 1500) -> pd.DataFrame:
    draw = np.random.default_rng(seed)
    kinds = ["reduction_plan", "reduction_done", "buyback_plan", "holding_increase", "exchange_inquiry", "investigation_penalty", "other", "reduction_plan||exchange_inquiry"]
    return pd.DataFrame({"symbol": draw.choice(symbols, rows), "available_at": sessions[draw.integers(700, len(sessions), rows)] + pd.to_timedelta(draw.integers(0, 24, rows), "h"),
                         "kind": draw.choice(["notice", "opinion"], rows, p=[0.9, 0.1]), "classes": draw.choice(kinds, rows), "stage": draw.choice(["", "ended", "result", "progress"], rows)})


def sources(store: Store) -> inputs.Sources:
    days = store.sessions
    news = pd.DataFrame([(day, code, u) for n, day in enumerate(days) for code, u in enumerate(np.random.default_rng(n).normal(size=5))], columns=["trade_date", "industry", "u28"])
    return inputs.Sources(pd.Series(pd.Timestamp("2005-01-04"), index=store.symbols), reports(store.symbols, days), notices(store.symbols, days), news)


def tables(store: Store, last: int | None = None, seed: int = 4) -> inputs.Tables:
    """Four columns of 甲 (two of them missing in the same cells) and two of 乙, from the first training day on."""
    first, last = int(store.sessions.searchsorted(pd.Timestamp("2016-01-04"))), last or len(store.sessions) - 1
    draw, shape = np.random.default_rng(seed), (len(store.symbols), len(store.sessions) - first)
    lost = draw.random(shape) < 0.1
    company = {name: np.where(gap, np.nan, draw.normal(size=shape)).astype(np.float32) for name, gap in (("ep_ttm", lost), ("bp", lost), ("sue", draw.random(shape) < 0.2), (inputs.AGE, np.zeros(shape, bool)))}
    published = {name: draw.normal(size=shape).astype(np.float32) for name in ("turnover_20", "beta_250")}
    r = reports(store.symbols, store.sessions)
    keep = last + 1 - first
    return inputs.Tables({inputs.COMPANY: {n: x[:, :keep] for n, x in company.items()}, inputs.PUBLISHED: {n: x[:, :keep] for n, x in published.items()}},
                         inputs.quarters(r, store.symbols, store.sessions[first:])[:, :keep])


def known(s: inputs.Sources, day: pd.Timestamp) -> inputs.Sources:
    """The sources as they were on the evening of ``day``."""
    return inputs.Sources(s.listed, s.holders[s.holders["available_at"] <= day], s.notices[s.notices["available_at"].dt.normalize() < day], s.news[s.news["trade_date"] <= day])
