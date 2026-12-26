"""Daily fields of the factor search (ALPHA_C33 section 3): stocks x sessions, each cell known by 22:00 Beijing time.

What was not measured is missing. A source that lists every event of a day has a zero where it lists none. On a
session without a trade the prices stay at the last adjusted close; volume and amount are zero when the stock is known
not to have traded, and missing when nobody says why there is no bar.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.backtest.quarantine import check_window, violation_message
from quantagent.data.ashare.flow_checks import A_SHARE
from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.minute_bars import STATISTICS
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.manifest import hash_file
from quantagent.factors.formula import MONEY, PRICE, PURE, SHARES

DECISION = pd.Timedelta(hours=22)
SEASONING = 60                                   # sessions since listing before a stock is scored
INSTITUTION = "机构专用"
#: Every name a formula may use, with its unit (shares are adjusted shares). Returns after the session have no name.
UNITS = {
    "open": PRICE, "high": PRICE, "low": PRICE, "close": PRICE, "vwap": PRICE, "volume": SHARES, "amount": MONEY,
    "ret1": PURE, "overnight": PURE, "turnover": PURE, "market_cap": MONEY, "limit_up": PURE, "limit_down": PURE,
    "on_margin_list": PURE, "loan_balance": MONEY, "loan_purchases": MONEY, "loan_repayments": MONEY,
    "short_balance": SHARES, "short_sales": SHARES,
    "block_amount": MONEY, "block_discount": MONEY, "block_institutions_bought": MONEY, "block_institutions_sold": MONEY,
    "unusual_day": PURE, "unusual_bought": MONEY, "unusual_sold": MONEY, "institutions_bought": MONEY, "institutions_sold": MONEY,
    "holders_change": PURE,
    **{name: MONEY if name.endswith("_amount") else PRICE if name == "twap" else PURE for name in STATISTICS},
    "market_ret1": PURE, "market_up": PURE, "market_spread": PURE, "market_limit_up": PURE, "market_limit_down": PURE,
    "market_amount": MONEY,
}
#: fields that only the stocks of a list have, and the field that says who is on it
ON_LIST = dict.fromkeys(("loan_balance", "loan_purchases", "loan_repayments", "short_balance", "short_sales"), "on_margin_list")
#: the same number for every stock: useful only together with another field
STATES = frozenset(name for name in UNITS if name.startswith("market_") and name != "market_cap")
PANELS = {"2012-01-04": "gold/risk_model_v1/panel_ext_2012_2016/execution_panel.parquet",
          "2016-01-04": "gold/full_universe_r33/execution_panel.parquet"}
#: what the panel of 2012 to 2015 does not have: unknown ST states and delisting periods are not marked there. Its days
#: hold no training row and no signal of the study; they are only the history that later days look back on
NOT_IN_EARLY_PANEL = {"buy_excluded": False}
MINUTES = "u0/minute_1m/v1/intraday.parquet"
PANEL_COLUMNS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount", "adjust_factor", "is_st",
                 "is_limit_up", "is_limit_down", "is_suspended", "suspension_status", "delisting_writeoff", "buy_excluded"]


@dataclass(frozen=True)
class Fields:
    symbols: pd.Index
    sessions: pd.DatetimeIndex
    values: dict[str, np.ndarray]                # float32, stocks x sessions; a state of the market is 1 x sessions
    universe: np.ndarray                         # traded and not marked as suspended, known not to be ST, not in a delisting period, listed for SEASONING sessions
    industry: np.ndarray                         # code of the Shenwan level-1 industry, -1 when unknown


class _Grid:
    def __init__(self, symbols: pd.Index, sessions: pd.DatetimeIndex):
        self.symbols, self.sessions, self.shape = symbols, sessions, (len(symbols), len(sessions))

    def cells(self, symbol: pd.Series, session: np.ndarray) -> np.ndarray:
        """Flat positions; -1 for a stock or a session outside the grid."""
        row = self.symbols.get_indexer(symbol)
        return np.where((row >= 0) & (session >= 0) & (session < self.shape[1]), row * self.shape[1] + session, -1)

    def known_on(self, rows: pd.DataFrame) -> np.ndarray:
        """Each row at the first session on whose evening it was public."""
        return self.cells(rows["symbol"], (self.sessions + DECISION).searchsorted(rows["available_at"].to_numpy(), side="left"))

    def put(self, cells: np.ndarray, values: pd.Series) -> np.ndarray:
        out = np.full(self.shape, np.nan)
        out.flat[cells[cells >= 0]] = values.to_numpy(dtype=float)[cells >= 0]
        return out

    def total(self, cells: np.ndarray, values: pd.Series) -> np.ndarray:
        """Sum of the rows of a cell, 0 without a row."""
        x = values.to_numpy(dtype=float)[cells >= 0]
        return np.bincount(cells[cells >= 0], weights=x, minlength=self.shape[0] * self.shape[1]).reshape(self.shape)


def _carry(x: np.ndarray) -> np.ndarray:
    """The last value that is not missing."""
    last = np.where(np.isnan(x), 0, np.arange(x.shape[1]))
    return np.take_along_axis(x, np.maximum.accumulate(last, axis=1), axis=1)


def _before(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.full((len(x), 1), np.nan), x[:, :-1]], axis=1)


def _usable(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows["quality_status"].eq("OK")]


def _largest(rows: pd.DataFrame, one: str, other: str) -> pd.DataFrame:
    """A stock listed for several reasons on a day has several rows about the same trades: the fullest one counts."""
    size = rows[one].fillna(0) + rows[other].fillna(0)
    return rows.assign(size=size).sort_values("size", kind="stable").drop_duplicates(["symbol", "trade_date"], keep="last")


def build(panel: pd.DataFrame, shares: pd.DataFrame, membership: pd.DataFrame, listed: pd.Series, calendar: pd.DatetimeIndex,
          flows: Mapping[str, pd.DataFrame]) -> Fields:
    """``listed`` holds listing dates by symbol, ``calendar`` every session of the market since before the first of them."""
    panel = panel[~panel["delisting_writeoff"].fillna(False).astype(bool)]
    if panel["buy_excluded"].isna().any():       # the evaluator would stop on such a row too
        raise ValueError("a row of the panel does not say whether its stock may be bought")
    sessions, symbols = pd.DatetimeIndex(np.sort(panel["trade_date"].unique())), pd.Index(np.sort(panel["symbol"].unique()))
    grid = _Grid(symbols, sessions)
    cells = grid.cells(panel["symbol"], sessions.get_indexer(panel["trade_date"]))
    raw = {name: grid.put(cells, panel[name]) for name in ("open", "high", "low", "close", "volume", "amount", "adjust_factor")}
    flag = {name: grid.put(cells, panel[name].astype(float)) for name in ("is_st", "is_limit_up", "is_limit_down", "is_suspended", "buy_excluded")}
    unexplained = grid.put(cells, panel["suspension_status"].eq("UNKNOWN").astype(float)) == 1
    there, traded, factor = np.isfinite(raw["close"]), raw["volume"] > 0, raw["adjust_factor"]

    def alive(x: np.ndarray) -> np.ndarray:
        return np.where(there, x, np.nan)

    close = alive(_carry(np.where(traded, raw["close"] * factor, np.nan)))
    v = {name: np.where(traded, raw[name] * factor, close) for name in ("open", "high", "low")} | {"close": close}
    measured = traded | there & ~unexplained
    with np.errstate(divide="ignore", invalid="ignore"):
        v["vwap"] = np.where(traded, raw["amount"] / raw["volume"] * factor, close)
        v["volume"] = np.where(measured, raw["volume"] / factor, np.nan)
        v["amount"] = np.where(measured, raw["amount"], np.nan)
        v["ret1"], v["overnight"] = close / _before(close) - 1, v["open"] / _before(close) - 1
        a_shares = shares_asof(shares, sessions, symbols, "listed_a_shares").T
        v["turnover"] = np.where(measured, raw["volume"] / a_shares, np.nan)
        whole = raw["close"] * shares_asof(shares, sessions, symbols, "total_shares").T
    v["market_cap"] = alive(_carry(np.where(traded, whole, np.nan)))
    v["limit_up"], v["limit_down"] = flag["is_limit_up"], flag["is_limit_down"]

    margin = _usable(flows["margin"])
    at, own = grid.known_on(margin), grid.cells(margin["symbol"], sessions.get_indexer(margin["trade_date"]))
    then = np.where(own >= 0, factor.flat[own], np.nan)                               # shares of a day before the ex-date, its factor
    for name, x in (("loan_balance", margin["loan_balance"]), ("loan_purchases", margin["loan_purchases"]), ("loan_repayments", margin["loan_repayments"]),
                    ("short_balance", margin["short_balance_shares"] / then), ("short_sales", margin["short_sales_shares"] / then)):
        v[name] = grid.put(at, x)
    on_list = grid.total(at, pd.Series(1.0, index=margin.index)) > 0
    exchange = symbols.str[-2:].to_numpy()
    published = np.zeros(grid.shape, dtype=bool)
    for name in np.unique(exchange):             # a session of which an exchange has no row says nothing about its stocks
        published[exchange == name] = on_list[exchange == name].any(axis=0)
    v["on_margin_list"] = alive(np.where(published, on_list, np.nan))

    block = _usable(flows["block_trades"])
    at = grid.known_on(block)
    for name, x in (("block_amount", block["amount"]), ("block_discount", block["volume"] * (block["close"] - block["price"])),
                    ("block_institutions_bought", block["amount"].where(block["buyer"].str.contains(INSTITUTION, na=False), 0.0)),
                    ("block_institutions_sold", block["amount"].where(block["seller"].str.contains(INSTITUTION, na=False), 0.0))):
        v[name] = alive(grid.total(at, x))
    unusual = _largest(_usable(flows["unusual"]), "seats_bought", "seats_sold")
    at = grid.known_on(unusual)
    v["unusual_day"] = alive(np.minimum(grid.total(at, pd.Series(1.0, index=unusual.index)), 1.0))
    v["unusual_bought"], v["unusual_sold"] = (alive(grid.total(at, unusual[c])) for c in ("seats_bought", "seats_sold"))
    inside = _largest(_usable(flows["institutions"]), "bought", "sold")
    at = grid.known_on(inside)
    v["institutions_bought"], v["institutions_sold"] = (alive(grid.total(at, inside[c])) for c in ("bought", "sold"))
    holders = _usable(flows["holders"])
    signed = holders["shares"] * holders["direction"].map({"增持": 1.0, "减持": -1.0})
    v["holders_change"] = alive(grid.total(grid.known_on(holders), signed) / a_shares)

    minutes = _usable(flows["intraday"])
    at = grid.known_on(minutes)
    for name in STATISTICS:                      # a session without a trade has no shape; its money is zero, as in "amount"
        x = np.where(traded, grid.put(at, minutes[name]), np.nan)
        v[name] = x if UNITS[name] == PURE else np.where(traded, x * factor, close) if UNITS[name] == PRICE else np.where(measured & ~traded, 0.0, x)

    age = calendar.get_indexer(sessions) - calendar.searchsorted(listed.reindex(symbols).to_numpy(dtype="datetime64[ns]"))[:, None]
    may_be_bought = (flag["is_suspended"] == 0) & (flag["is_st"] == 0) & (flag["buy_excluded"] == 0)      # as in the evaluator: a stock halted after some trades is not
    universe = traded & may_be_bought & (age >= SEASONING) & listed.reindex(symbols).notna().to_numpy()[:, None]
    count = np.maximum(universe.sum(0), 1)
    inner = {name: np.where(universe, v[name], np.nan) for name in ("ret1", "amount", "limit_up", "limit_down")}
    mean = np.nansum(inner["ret1"], 0) / np.maximum(np.isfinite(inner["ret1"]).sum(0), 1)
    v["market_ret1"], v["market_spread"] = mean, np.sqrt(np.nansum((inner["ret1"] - mean) ** 2, 0) / count)
    v["market_up"], v["market_amount"] = (inner["ret1"] > 0).sum(0) / count, np.nansum(inner["amount"], 0)
    v["market_limit_up"], v["market_limit_down"] = np.nansum(inner["limit_up"], 0) / count, np.nansum(inner["limit_down"], 0) / count
    empty = universe.sum(0) == 0
    values = {name: (v[name] if v[name].ndim == 2 else np.where(empty, np.nan, v[name])[None]).astype(np.float32) for name in UNITS}
    return Fields(symbols, sessions, values, universe, industry_codes(membership, sessions, symbols)[0].T.copy())


def panel_hashes(data: Path) -> dict[str, str]:
    """The panels a check was made against; a study accepts it for these only."""
    return {f"panel from {day}": hash_file(data / path) for day, path in PANELS.items()}


def panel_rows(data: Path, first: str, last: str, columns: list[str]) -> pd.DataFrame:
    """Rows of the A shares from the panel that counts for each day; refuses a range that touches a quarantined window."""
    if hit := check_window(first, last):
        raise ValueError(violation_message(first, last, hit))
    parts, days = [], sorted(PANELS)
    for day, after in zip(days, [*days[1:], None]):
        until = pd.Timestamp(last) if after is None else min(pd.Timestamp(last), pd.Timestamp(after) - pd.Timedelta(days=1))
        if pd.Timestamp(max(first, day)) <= until:
            absent = {} if after is None else {k: v for k, v in NOT_IN_EARLY_PANEL.items() if k in columns}
            parts.append(pd.read_parquet(data / PANELS[day], columns=[c for c in columns if c not in absent], filters=[
                ("trade_date", ">=", pd.Timestamp(max(first, day))), ("trade_date", "<=", until)]).assign(**absent)[columns])
    panel = pd.concat(parts, ignore_index=True)
    return panel[panel["symbol"].str.fullmatch(A_SHARE)]


def load(data: Path, flows: Path, first: str, last: str, calendar: Path | None = None) -> Fields:
    """Fields from the certified panels and the built flow tables; refuses a range that touches a quarantined window.

    ``calendar``: a copy of the trading calendar that no job rewrites; without one the file that grows every day.
    """
    panel = panel_rows(data, first, last, PANEL_COLUMNS)
    pit = data / "u0/pit"
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    days = pd.read_parquet(calendar or pit / "trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    return build(panel, pd.read_parquet(pit / "share_capital/share_capital.parquet"), pd.read_parquet(pit / "industry_sw/industry_sw.parquet"),
                 pd.to_datetime(master.set_index("symbol")["listing_date"]), pd.DatetimeIndex(days).sort_values().unique(),
                 {name: pd.read_parquet(flows / f"{name}.parquet") for name in ("margin", "block_trades", "unusual", "institutions", "holders")}
                 | {"intraday": pd.read_parquet(data / MINUTES)})


__all__ = ["DECISION", "Fields", "PANEL_COLUMNS", "ON_LIST", "SEASONING", "STATES", "UNITS", "build", "load", "panel_rows"]
