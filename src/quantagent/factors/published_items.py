"""Published characteristics of the trading of a stock (liquidity, risk, past returns, dividends): the second group of ALPHA_C37.

The catalogues are Hou, Qiao & Zhang 2024 (HQZ, appendix B) and Green, Hand & Zhang 2017 as Leippold, Wang & Zhou 2022 (LWZ,
appendix C) define it for China, and in its own words (GHZ) where they leave an item out. ``ITEMS`` holds every definition with its paper and what the paper does otherwise; an item whose window
is cut to three years is "shortened", not a replication. Nothing here reads a return after the signal day or fits one to anything known
before it, and nothing says whether an item is any good.

The universe is the study's, that of the signal day (for a daily return that of its day), not the smaller one that is scored.
The same everywhere: a month is 20 sessions, a year 250, three years 750 at most; a window ends with the signal day, whose prices
are known by 22:00. ``r(a>b)`` is close[-b] / close[-a] - 1 on adjusted closes. ``m`` is the return of the study's universe on a day,
weighted by the market value of the day before; no risk-free rate is taken off. Only usable days count: the stock traded and the value
is known; a halted day is left out, not zero. Where the table says that a halted day keeps the last close, it does so also when the panels have no row of it
(the halts at the end of 2015, where the two panels join), once the stock has its next row; other items do not see such a day, and the first return after it is unknown. An item is missing when fewer than 75% of the sessions of its window are usable.
A statistic of ``m`` alone uses every session of the window, one of stock and market the usable ones. Deviations divide by n - 1,
skewness and co-skewness are ratios of plain means. A regressor that is a lag may lie before the window. Prices and shares are those of
``factors.fields``, in float64.

Every window is summed anew from its own days in float64: there is no running sum that could lose digits or carry an error on.
"""
from __future__ import annotations

import json
import multiprocessing
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.manifest import hash_file
from quantagent.factors.fields import SEASONING, _before, _carry, _Grid

MONTH, HALF_YEAR, YEAR, THREE_YEARS = 20, 120, 250, 750
QUARTER, OTHER_MONTHS, OTHER_MONTH = 60, 11, 21       # the eleven other months of a year: ten of 21 sessions and, the oldest, one of 20
USABLE = 0.75                                    # of the sessions of a window
BLOCK, BLOCKS, LEAST_BLOCKS, LAGS = 5, 150, 52, 4                    # the weeks of the papers
THREE_DAYS = 3                                   # of the returns of beta_fp, all inside its window
MONTHS = 37                                      # blocks of 20 sessions in three years, for what the papers do with months
FEW_SHARES = 150_000                             # raw shares traded on a day
#: Acharya & Pedersen: the cost of a trade in per cent is 0.25 + 0.30 x illiquidity (per million) x size of the market, 30 at most
COST, PER_ILLIQUIDITY, MOST_COST, MILLION = 0.25, 0.30, 30.0, 1e6
AUTOREGRESSION = 2                               # blocks before each of the 37
TAIL = 0.05
PEERS, LEADERS = 5, (3, 10)                      # stocks that an industry must have; the largest three tenths of them lead
COLUMNS = ["symbol", "trade_date", "high", "low", "close", "volume", "amount", "adjust_factor", "is_st", "is_suspended", "suspension_status",
           "delisting_writeoff", "buy_excluded", "ca_cash_per_share", "ca_basis"]
#: what the panel says of a day on which the adjustment factor moved: a dividend record explains the step, and its cash is that of the record; or none
#: does (there is no record, or one that does not fit)
DIVIDEND, UNEXPLAINED = "corporate_action", "factor_value_equivalent"
#: Why it is not known, or not entered, whether a day paid cash (ALPHA_C37 section 12): the panel marks a step as unexplained; the factor is another than on
#: the stock's row before and the panel says nothing; the dividend table has cash and the panel says nothing; the day is not after the first row of a stock
#: that was listed before it (a first row cannot be marked)
MARKED, MOVED, NOT_ENTERED, NOT_SEEN = 1, 2, 3, 4
A_STEP = 1e-9                                    # that the panel's builder takes for one


@dataclass(frozen=True)
class Item:
    formula: str
    unit: str
    paper: str
    differs: str = ""                            # what the paper does otherwise, beyond what is the same everywhere; "shortened" first when it is


def _three(name: str, formula: str, unit: str, paper: str, differs: str = "") -> dict[str, Item]:
    return {f"{name}_{k}": Item(formula.replace("{k}", str(k)), unit, paper, differs) for k in (MONTH, HALF_YEAR, YEAR)}


_ACHARYA = ("shortened: HQZ take 60 months. r = return of the stock; illiquidity = mean of |ret1| / million CNY in a block, for the market its mean over the stocks in the study "
            "universe on the block's last day, weighted by the market value at the end of the block before; eR, eC, eI = residuals of second-order autoregressions of the market's return, its illiquidity and the stock's (HQZ B2) on the same blocks; the "
            "size of the market = total market value of all listed A shares, halted ones at their last close, at the end of the block before / that of the first block of 2012 "
            "(HQZ: CSI 300, January 1998)")
ITEMS: dict[str, Item] = {
    # liquidity
    **_three("turn", "mean turnover of {k} sessions", "per day", "Datar, Naik & Radcliffe 1998; HQZ B.1.1.2"),
    **_three("vturn", "deviation of turnover over {k} sessions", "per day", "Chordia, Subrahmanyam & Anshuman 2001; HQZ B.1.1.3"),
    **_three("cvturn", "vturn_{k} / turn_{k}", "ratio", "Chordia, Subrahmanyam & Anshuman 2001; HQZ B.1.1.4"),
    **_three("dtv", "mean amount of {k} sessions", "CNY per day", "Brennan, Chordia & Subrahmanyam 1998; HQZ B.1.1.6"),
    **_three("vdtv", "deviation of amount over {k} sessions", "CNY per day", "Chordia, Subrahmanyam & Anshuman 2001; HQZ B.1.1.7"),
    **_three("cvdtv", "vdtv_{k} / dtv_{k}", "ratio", "Chordia, Subrahmanyam & Anshuman 2001; HQZ B.1.1.8"),
    **_three("ami", "mean of |ret1| / amount over {k} sessions", "per CNY", "Amihud 2002; HQZ B.1.1.9"),
    **_three("lm", "(days with fewer than 150,000 raw shares + (1 / sum of turnover) / deflator) x {k} / days with a trade, over {k} sessions; deflator = "
             "largest 1 / sum of turnover of all stocks of the day + 1", "days", "Liu 2006; HQZ B.1.1.10",
             "whether a halted day counts among those with few shares is not said there; here it does not"),
    "turn_60_now": Item("mean volume (raw shares) of 60 sessions / listed A shares of the signal day", "per day", "Datar, Naik & Radcliffe 1998; LWZ 85",
                        "average daily instead of average monthly volume, a constant factor; bonus issues inside the window are not adjusted, LWZ say nothing about them"),
    "abturn": Item("turn_20 / turn_250", "ratio", "Liu, Stambaugh & Yuan 2019; HQZ B.1.1.5"),
    "hl_spread": Item("mean of 2 (high - low) / (high + low) over 20 sessions", "ratio", "Green, Hand & Zhang 2017, baspread", "neither HQZ nor LWZ have it"),
    "size": Item("ln(raw close x total shares)", "ln CNY", "Banz 1981; HQZ B.1.1.1; LWZ 46", "our total shares include H and B shares, valued at the A price; the paper counts A shares only; on a halted day the "
                 "market value is that of the last day with a trade"),
    "size_ia": Item("size less its mean over the universe's stocks of the industry, at least five", "ln CNY", "Asness, Porter & Stevens 2000; LWZ 47"),
    "age": Item("ln(1 + calendar days since listing)", "ln days", "Jiang, Lee & Zhang 2005; HQZ B.2.4.10", "HQZ: months since the IPO, the same order"),
    # risk
    "iv_250": Item("deviation (n - 1) of the residuals of ret1 on m over 250 sessions", "per day", "Ali, Hwang & Trombley 2003; HQZ B.1.2.1", "HQZ: renewed in June only"),
    "iv_20": Item("the same over 20 sessions", "per day", "HQZ B.1.2.2"),
    "iv_w3": Item("the same on returns of blocks of 5 sessions, 150 blocks, at least 52; a block counts with four trading days", "per 5 days",
                  "Ali, Hwang & Trombley 2003; LWZ 35", "value-weighted market instead of equally weighted"),
    "beta_w3": Item("slope of that regression", "ratio", "Fama & MacBeth 1973; LWZ 4"),
    "tv_20": Item("deviation of ret1 over 20 sessions", "per day", "Ang, Hodrick, Xing & Zhang 2006; HQZ B.1.2.5; LWZ 68"),
    "isc_20": Item("skewness of the residuals of iv_20", "ratio", "HQZ B.1.2.6"),
    "ts_20": Item("skewness of ret1 over 20 sessions: mean d^3 / (mean d^2)^1.5, d = ret1 less its mean", "ratio", "HQZ B.1.2.9"),
    "cs_20": Item("E[e m'^2] / (sqrt(E[e^2]) E[m'^2]), e the residuals of iv_20, m' = m less its mean", "ratio", "Harvey & Siddique 2000; HQZ B.1.2.10"),
    "beta_250": Item("slope of ret1 on m over 250 sessions", "ratio", "HQZ B.1.2.12"),
    "beta_down_250": Item("the same on the days with m below its mean over the window", "ratio", "Ang, Chen & Xing 2006; HQZ B.1.2.13"),
    "beta_dm_20": Item("sum of the slopes of ret1 on m of the day before, the day and the day after, over 20 sessions without the last one, at least 15 of the 19 usable", "ratio",
                       "Dimson 1979; HQZ B.1.2.15", "the last day is left out because its day after is not known; HQZ do not say what they do with it"),
    "beta_fp": Item("correlation of the 748 three-day log returns that lie in 750 sessions (all three days usable, at least 563 of them) x deviation of ln(1 + ret1) over 250 / that of ln(1 + m)", "ratio",
                    "Frazzini & Pedersen 2014; HQZ B.1.2.14", "shortened: HQZ take the correlation over five years"),
    "price_delay": Item("1 - R2 on m / R2 on m and its four lags, both on the same blocks, those of iv_w3; plain R2", "ratio", "Hou & Moskowitz 2005; LWZ 61",
                        "the program of Green, Hand & Zhang takes the adjusted R2"),
    **{f"beta_{name}": Item(f"{what} / Var(eR - eC) on 37 blocks of 20 sessions, at least 28", "ratio", "Acharya & Pedersen 2005; HQZ B.1.1.11", _ACHARYA)
       for name, what in (("ret", "Cov(r, eR)"), ("lcc", "Cov(eI, eC)"), ("lrc", "Cov(r, eC)"), ("lcr", "Cov(eI, eR)"), ("net", "Cov(r - eI, eR - eC)"))},
    "beta_m36": Item("slope of the stock's returns on the market's, 37 blocks of 20 sessions, at least 28", "ratio", "HQZ B.1.2.11", "shortened: HQZ take 60 months"),
    "beta_tail": Item("slope of the stock's returns on the tail risk of the block before, 37 blocks of 20 sessions, at least 28; tail risk = mean of ln(r / q) over the daily "
                      "returns r of the universe in the block that lie below their 5% quantile q", "ratio", "Kelly & Jiang 2014; HQZ B.1.2.16", "shortened: HQZ take 120 months"),
    # past returns
    "r_80_20": Item("r(80>20)", "return", "HQZ B.1.3.1 (months t-4 to t-2)"),
    "r_140_20": Item("r(140>20)", "return", "HQZ B.1.3.1 (months t-7 to t-2)"),
    "r_200_20": Item("r(200>20)", "return", "HQZ B.1.3.1 (months t-10 to t-2)"),
    "r_250_20": Item("r(250>20)", "return", "HQZ B.1.3.1 (months t-12 to t-2)"),
    "r_20_0": Item("r(20>0)", "return", "HQZ B.1.3.2"),
    "r_750_250": Item("r(750>250)", "return", "HQZ B.1.3.3 (months t-36 to t-13)", "shortened: HQZ also take months t-60 to t-13, which three years make the same"),
    "momentum_change": Item("r(140>20) - r(260>140)", "return", "Gettleman & Marks 2006; HQZ B.1.3.6", "LWZ 18 take months t-6 to t-1 less t-12 to t-7"),
    "industry_120": Item("mean r(120>0) of the universe's stocks of the industry, at least five, weighted by the market value 120 sessions ago", "return",
                         "HQZ B.1.3.4", "financial industries kept; the paper drops them"),
    "industry_leaders_20": Item("the same with r(20>0) and the value 20 sessions ago, over the ceil(0.3 n) stocks with the largest value of the n that have one", "return",
                                "HQZ B.1.3.5", "financial industries kept; the paper drops them"),
    "industry_250_20": Item("mean r(250>20) of the universe's stocks of the industry, the stock itself included, at least five with a value, equally weighted", "return",
                            "Green, Hand & Zhang 2017, indmom (months t-12 to t-2)", "Shenwan level-1 industry instead of the two-digit SIC code"),
    "high_250": Item("close / highest close of 250 sessions, a halted day having the last one", "ratio", "HQZ B.1.3.8",
                     "adjusted close, which includes dividends; the paper's price is adjusted for splits only"),
    "max5_20": Item("mean of the five highest ret1 of 20 sessions", "return", "Bali, Brown, Murray & Tang 2017; HQZ B.1.3.9"),
    "max1_20": Item("highest ret1 of 20 sessions", "return", "Bali, Cakici & Whitelaw 2011; LWZ 40"),
    "price": Item("raw close", "CNY", "HQZ B.1.3.10", "raw close; the paper adjusts for splits and delisting"),
    "season_1": Item("r(250>230)", "return", "Heston & Sadka 2008; HQZ B.1.3.12"),
    "season_other_1": Item("mean of the returns of 11 consecutive spans that cut the last 230 sessions: ten of 21 sessions and, the oldest, one of 20", "return",
                           "Heston & Sadka 2008; HQZ B.1.3.12"),
    "season_23": Item("mean of r(500>480) and r(750>730)", "return", "Heston & Sadka 2008; HQZ B.1.3.12", "shortened: HQZ take years two to five"),
    "season_other_23": Item("mean of the returns of 22 spans: 11 cut the same way from sessions 480 to 250 ago and 11 from 730 to 500 ago", "return", "Heston & Sadka 2008; HQZ B.1.3.12",
                            "shortened: HQZ take years two to five"),
    # dividends, by the ex-day; missing when it is not known of one of the sessions looked at whether it paid cash (MARKED to NOT_SEEN above), whatever
    # else is on record, and start and stop also when the stock was not listed on every one of them
    "dividend_yield": Item("cash dividends with an ex-day in the last 250 sessions, or since the listing when that is later, each times the total shares of the session before it / (raw close x total shares); "
                           "zero without one; missing when it is not known of one of those sessions whether it paid", "per year",
                           "Litzenberger & Ramaswamy 1982; LWZ 28", "LWZ: over the market value at the end of the year"),
    "dividend_start": Item("1 with a dividend in the last 250 sessions and none in the 250 before, else 0; missing when it is not known of one of the 500 whether it paid", "0 or 1", "Michaely, Thaler & Womack 1995; LWZ 25", "LWZ: calendar years"),
    "dividend_stop": Item("1 with no dividend in the last 250 sessions and one in the 250 before, else 0; missing when it is not known of one of the 500 whether it paid", "0 or 1", "Michaely, Thaler & Womack 1995; LWZ 26", "LWZ: calendar years"),
}
PAST = {"r_80_20": (80, 20), "r_140_20": (140, 20), "r_200_20": (200, 20), "r_250_20": (250, 20), "r_20_0": (20, 0), "r_750_250": (750, 250), "season_1": (250, 230)}


@dataclass(frozen=True)
class Trading:
    """What the items need of the panels: stocks x sessions, as ``fields.Fields`` has it but in float64; NaN or False without a row."""
    symbols: pd.Index
    sessions: pd.DatetimeIndex
    close: np.ndarray                            # adjusted, the last one on a halted day
    high: np.ndarray
    low: np.ndarray
    raw_close: np.ndarray
    ret1: np.ndarray
    volume: np.ndarray                           # raw shares
    tradable: np.ndarray                         # listed A shares known on the day
    turnover: np.ndarray                         # volume / tradable
    amount: np.ndarray
    market_cap: np.ndarray
    age: np.ndarray                              # calendar days since listing
    listed: np.ndarray                           # sessions since listing
    dividends: np.ndarray                        # CNY for all shares, on the ex-day; zero without a record
    not_known: np.ndarray                        # why it is not known whether the day paid cash: MARKED to NOT_SEEN, or 0
    traded: np.ndarray
    universe: np.ndarray
    industry: np.ndarray
    #: for the items that say "a halted day keeps the last close": ``close`` and ``market_cap`` that also have the sessions of a halt of which the panels
    #: have no row, those between two rows of a stock
    kept_close: np.ndarray
    kept_cap: np.ndarray
    next_row: np.ndarray                         # the first session from this one on that has a row of the stock; ``len(sessions)`` when there is none


def _not_known(panel: pd.DataFrame, dividends: pd.DataFrame, sessions: pd.DatetimeIndex, since: np.ndarray, symbols: pd.Index, grid: _Grid, cells: np.ndarray) -> np.ndarray:
    """``Trading.not_known``. A record of the dividend table belongs to the stock's first row on or after its ex-day; one from before the listing to none."""
    factor, cash = (grid.put(cells, panel[name].astype(float)) for name in ("adjust_factor", "ca_cash_per_share"))
    marked, entered = (grid.put(cells, panel["ca_basis"].eq(basis).astype(float)) == 1 for basis in (UNEXPLAINED, DIVIDEND))
    paid, there = np.zeros(factor.shape), np.isfinite(factor)
    row = symbols.get_indexer(dividends["symbol"])
    own = (row >= 0) & (dividends["cash_dividend_per_share"] > 0).to_numpy() & (dividends["ex_date"].to_numpy(dtype="datetime64[ns]") >= since[row])
    for i, records in dividends[own].groupby(row[own]):
        days = np.flatnonzero(there[i])
        place = sessions[days].searchsorted(records["ex_date"])
        np.add.at(paid[i], days[place[place < len(days)]], records["cash_dividend_per_share"].to_numpy()[place < len(days)])
    if (entered & (np.abs(paid - cash) > A_STEP)).any():
        raise ValueError("the panel enters another dividend than the table has: ALPHA_C37 section 12 does not say what that means")
    with np.errstate(invalid="ignore"):
        moved = there & (np.abs(factor / _before(_carry(factor)) - 1) > A_STEP)
    first = np.where(there.any(axis=1), there.argmax(axis=1), -1)
    before = np.arange(len(sessions)) <= np.where(since < sessions.to_numpy()[first], first, -1)[:, None]
    return np.select([before, marked, moved & ~entered, (paid > 0) & ~entered], [NOT_SEEN, MARKED, MOVED, NOT_ENTERED], 0).astype(np.int8)


def trading(panel: pd.DataFrame, shares: pd.DataFrame, membership: pd.DataFrame, listed: pd.Series, calendar: pd.DatetimeIndex, dividends: pd.DataFrame) -> Trading:
    """The arguments of ``fields.build`` without its flows, and the dividend table that the panels were built with; every other rule is the one there, and
    the checks compare the two."""
    panel = panel[~panel["delisting_writeoff"].fillna(False).astype(bool)]
    if panel["buy_excluded"].isna().any():
        raise ValueError("a row of the panel does not say whether its stock may be bought")
    sessions, symbols = pd.DatetimeIndex(np.sort(panel["trade_date"].unique())), pd.Index(np.sort(panel["symbol"].unique()))
    grid = _Grid(symbols, sessions)
    cells = grid.cells(panel["symbol"], sessions.get_indexer(panel["trade_date"]))

    def put(name: str) -> np.ndarray:
        return grid.put(cells, panel[name].astype(float))

    raw, factor, volume = put("close"), put("adjust_factor"), put("volume")
    there, traded = np.isfinite(raw), volume > 0
    marked = np.logical_or.reduce([put(name) != 0 for name in ("is_suspended", "is_st", "buy_excluded")])          # an unknown mark counts as one
    since = listed.reindex(symbols)
    on_list = np.where(since.notna().to_numpy()[:, None], calendar.get_indexer(sessions) - calendar.searchsorted(since.to_numpy(dtype="datetime64[ns]"))[:, None], np.nan)
    kept, count = _carry(np.where(traded, raw * factor, np.nan)), len(sessions)
    close = np.where(there, kept, np.nan)
    next_row = np.minimum.accumulate(np.where(there, np.arange(count, dtype=np.int32), np.int32(count))[:, ::-1], axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        age = (sessions.to_numpy()[None] - since.to_numpy(dtype="datetime64[ns]")[:, None]) / np.timedelta64(1, "D")
        total = shares_asof(shares, sessions, symbols, "total_shares").T
        tradable = shares_asof(shares, sessions, symbols, "listed_a_shares").T
        value, cash = raw * total, grid.put(cells, panel["ca_cash_per_share"].where(panel["ca_basis"].eq(DIVIDEND), 0.0).astype(float))
        kept_cap = _carry(np.where(traded, value, np.nan))
        return Trading(symbols, sessions, kept_close=np.where(next_row < count, kept, np.nan), kept_cap=np.where(next_row < count, kept_cap, np.nan), next_row=next_row, close=close, high=np.where(traded, put("high") * factor, close), low=np.where(traded, put("low") * factor, close),
                       raw_close=raw, ret1=close / _before(close) - 1, volume=volume, tradable=tradable, turnover=volume / tradable,
                       amount=put("amount"), market_cap=np.where(there, kept_cap, np.nan), age=np.where(age >= 0, age, np.nan),
                       listed=on_list, dividends=np.where(cash > 0, cash * _before(total), 0.0), traded=traded, universe=traded & ~marked & (on_list >= SEASONING),
                       industry=industry_codes(membership, sessions, symbols)[0].T.copy(),
                       not_known=_not_known(panel, dividends, sessions, since.to_numpy(dtype="datetime64[ns]"), symbols, grid, cells))


# -- windows: one row for each session, one column for each day of its window ------------------

def _shift(x: np.ndarray, by: int) -> np.ndarray:
    """The value ``by`` sessions earlier."""
    return x if by == 0 else np.concatenate([np.full((*x.shape[:-1], min(by, x.shape[-1])), np.nan), x[..., :-by]], axis=-1)


def _windows(x: np.ndarray, length: int, first: int) -> np.ndarray:
    """The ``length`` values that end with each session from ``first`` on; those before the first session are missing."""
    before = np.full(length - 1, False if x.dtype == bool else np.nan, x.dtype)
    return sliding_window_view(np.concatenate([before, x]), length)[first:]


def _blocks(x: np.ndarray, length: int, count: int, first: int) -> np.ndarray:
    """What ``x`` says of ``count`` blocks of ``length`` sessions, counted back from each session: the value at the end of each block."""
    return _windows(x, length * (count - 1) + 1, first)[:, ::length]


def _enough(usable: np.ndarray, length: int) -> np.ndarray:
    """Number of usable days, or missing, which makes everything divided by it missing."""
    n = usable.sum(axis=1)
    return np.where(n >= USABLE * length, n, np.nan)


def _sum(x: np.ndarray) -> np.ndarray:
    return x.sum(axis=1)


def _centred(x: np.ndarray, usable: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Less the mean of the usable days; zero on the others."""
    return np.where(usable, x - (_sum(np.where(usable, x, 0.0)) / n)[:, None], 0.0)


def _deviation(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.sqrt(_sum(d * d) / (n - 1))


def _skewness(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return _sum(d * d * d) / n / (_sum(d * d) / n) ** 1.5


def _slopes(y: np.ndarray, *x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of ``y`` on several centred regressors, and the part of the squares of ``y`` that they explain."""
    left = np.stack([np.stack([_sum(a * b) for b in x], axis=-1) for a in x], axis=-2)
    right = np.stack([_sum(a * y) for a in x], axis=-1)
    unknown = ~(np.isfinite(left).all(axis=(1, 2)) & np.isfinite(right).all(axis=1) & (np.diagonal(left, axis1=1, axis2=2) > 0).all(axis=1))      # too few days: all is zero
    left[unknown] = np.eye(len(x))
    b = np.linalg.solve(left, right[..., None])[..., 0]
    b[unknown] = np.nan
    return b, _sum(b * right)


def _past(close: np.ndarray, traded: np.ndarray, a: int, b: int) -> np.ndarray:
    """r(a>b) on every session, along the last axis."""
    days = np.cumsum(traded, axis=-1).astype(float)
    known = _shift(days, b) - _shift(days, a) >= USABLE * (a - b)
    return np.where(known, _shift(close, b) / _shift(close, a) - 1, np.nan)


# -- the market ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Market:
    """``m`` and what is made of all stocks together: one value for each session, of the block that ends with it."""
    m: np.ndarray
    mean: np.ndarray                             # over the year
    deviation: np.ndarray                        # of ln(1 + m), over the year
    three_days: np.ndarray                       # its log return
    block: np.ndarray                            # its return over 5 sessions
    month: np.ndarray                            # and over 20
    tail: np.ndarray                             # common tail risk of 20 sessions
    size: np.ndarray                             # market value of all A shares at the end of the block before, over that of the first block of the panels;
                                                 # as known on each session from ``first`` on, x the ends of its 37 blocks and of the two before them
    illiquidity: np.ndarray                      # stocks x sessions, per million CNY, before the cap
    capped: np.ndarray                           # number of stocks of the universe whose illiquidity the cap cuts in the block that ends then, if any signal day uses it,
    counted: np.ndarray                          # out of so many; as the last such day sees it
    of_return: np.ndarray                        # innovations of the market's return, sessions from ``first`` on x blocks
    of_illiquidity: np.ndarray


def _illiquidity(p: Trading, i: int, length: int, first: int) -> np.ndarray:
    """Mean of |ret1| / amount over the usable days of each window."""
    with np.errstate(divide="ignore", invalid="ignore"):
        impact = np.where(p.traded[i] & (p.amount[i] > 0), np.abs(p.ret1[i]) / p.amount[i], np.nan)
        usable = _windows(np.isfinite(impact), length, first)
        return _sum(np.where(usable, _windows(impact, length, first), 0.0)) / _enough(usable, length)


def _ends(x: np.ndarray, first: int) -> np.ndarray:
    """``x`` at the ends of the 37 blocks of 20 sessions and of the two before them."""
    return _blocks(x, MONTH, MONTHS + AUTOREGRESSION, first)


def _innovations(x: np.ndarray, size: np.ndarray | None = None) -> np.ndarray:
    """Residuals of the second-order autoregression of ``x`` over the blocks of each window; ``x`` and ``size`` as ``_ends`` gives them. With ``size``
    it is that of the cost 0.25 + 0.30 x size, all three terms with the size of the market that belongs to the first (HQZ B2)."""
    terms = [x[:, AUTOREGRESSION - lag:AUTOREGRESSION - lag + MONTHS] for lag in range(AUTOREGRESSION + 1)]
    if size is not None:
        terms = [COST + PER_ILLIQUIDITY * one * size[:, AUTOREGRESSION:] for one in terms]
    y, *lags = terms
    usable = np.logical_and.reduce([np.isfinite(one) for one in (y, *lags)])
    n = _enough(usable, MONTHS)
    dy, dx = _centred(y, usable, n), [_centred(one, usable, n) for one in lags]
    b = _slopes(dy, *dx)[0]
    return np.where(usable, dy - b[:, :1] * dx[0] - b[:, 1:] * dx[1], np.nan)


def _most(size: np.ndarray) -> np.ndarray:
    return (MOST_COST - COST) / (PER_ILLIQUIDITY * size)


def _total(p: Trading, j: int, known: int) -> float:
    """Market value of all A shares on session ``j``. A stock without a row that day has its last value when session ``known`` or one before it has its next
    row; on the days until then nobody could tell from the panels that it would come back."""
    now = p.kept_cap[:, j]
    return now[np.isfinite(now) & (p.next_row[:, j] <= known)].sum()


def _sizes(p: Trading, first: int) -> np.ndarray:
    """``Market.size``: the total of the block before each end, as known on the signal day, over that of the first block of the panels."""
    count, missing = len(p.sessions), ~np.isfinite(p.close) & np.isfinite(p.kept_cap)
    last = np.where(missing, p.next_row, 0).max(axis=0)                                # from this session on every such row is known
    total = np.array([_total(p, j, max(int(last[j]), j)) for j in range(count)])
    out = np.full((count - first, MONTHS + AUTOREGRESSION), np.nan, order="F")          # as ``_ends`` lies in memory: a sum depends on it in its last bit
    for n in range(out.shape[1]):
        of = np.arange(first, count) - MONTH * (out.shape[1] - n)                      # one block before the end
        out[of >= 0, n] = total[of[of >= 0]]
        for row in np.flatnonzero((of >= 0) & (last[np.maximum(of, 0)] > np.arange(first, count))):
            out[row, n] = _total(p, int(of[row]), first + int(row))
    return out / _total(p, min(MONTH, count) - 1, first)


def market(p: Trading, first: int) -> Market:
    """Only the stocks that count are summed, in the order of their symbols: who else is in the panel changes no digit."""
    count = len(p.sessions)
    m, tail = np.full(count, np.nan), np.full(count, np.nan)
    capped, counted = np.zeros(count, dtype=int), np.zeros(count, dtype=int)
    illiquidity = np.stack([_illiquidity(p, i, MONTH, 0) for i in range(len(p.symbols))]) * MILLION
    with np.errstate(divide="ignore", invalid="ignore"):
        size, returns = _sizes(p, first), []
        for j in range(count):
            r = p.ret1[:, j]
            returns.append(r[p.universe[:, j] & np.isfinite(r)])
            if j >= 1:
                w = p.market_cap[:, j - 1]
                inside = p.universe[:, j] & np.isfinite(w) & np.isfinite(r)
                m[j] = (w[inside] * r[inside]).sum() / w[inside].sum()
            if j >= MONTH:
                pooled = np.concatenate(returns[-MONTH:])
                low = np.quantile(pooled, TAIL) if len(pooled) else 0.0
                if low < 0:
                    tail[j] = np.log(pooled[pooled < low] / low).mean()

        def average(j: int, most: float) -> tuple[float, int, int]:
            """The market's illiquidity in the block that ends with ``j``, how many stocks the cap cuts and out of how many."""
            w, x = p.market_cap[:, j - MONTH], illiquidity[:, j]
            inside = p.universe[:, j] & np.isfinite(w) & np.isfinite(x)
            return (w[inside] * np.minimum(x[inside], most)).sum() / w[inside].sum(), (x[inside] > most).sum(), inside.sum()

        averages, found = np.full(size.shape, np.nan, order="F"), {}
        for (row, n), one in np.ndenumerate(size):
            j = first + row - MONTH * (size.shape[1] - 1 - n)
            if np.isfinite(one):
                if (j, one) not in found:                                              # nearly always the same on all signal days
                    found[j, one] = average(j, _most(one))
                averages[row, n], capped[j], counted[j] = found[j, one]
    known, log = np.isfinite(m), np.log1p(m)
    year = _windows(known, YEAR, 0)
    n, month = _enough(year, YEAR), np.prod(1 + _windows(m, MONTH, 0), axis=1) - 1
    return Market(m, _sum(np.where(year, _windows(m, YEAR, 0), 0.0)) / n, _deviation(_centred(_windows(log, YEAR, 0), year, n), n), _sum(_windows(log, 3, 0)),
                  np.prod(1 + _windows(m, BLOCK, 0), axis=1) - 1, month, tail, size, illiquidity, capped, counted, _innovations(_ends(month, first)), _innovations(averages, size))


# -- the items of one stock --------------------------------------------------------------------

def of_stock(p: Trading, i: int, first: int, market: Market) -> dict[str, np.ndarray]:
    """float64 values from session ``first`` on; ``_few``, ``_rest`` and ``_least`` are the parts of ``lm``, which needs the other stocks."""
    out: dict[str, np.ndarray] = {}
    close, kept, ret, traded, amount, turnover, m = p.close[i], p.kept_close[i], p.ret1[i], p.traded[i], p.amount[i], p.turnover[i], market.m
    known = traded & np.isfinite(ret)

    def window(x: np.ndarray, length: int) -> np.ndarray:
        return _windows(x, length, first)

    # liquidity
    for k in (MONTH, HALF_YEAR, YEAR):
        for name, x in (("turn", turnover), ("dtv", amount)):
            usable, x = window(traded & np.isfinite(x), k), window(x, k)
            n = _enough(usable, k)
            mean, deviation = _sum(np.where(usable, x, 0.0)) / n, _deviation(_centred(x, usable, n), n)
            out[f"{name}_{k}"], out[f"v{name}_{k}"], out[f"cv{name}_{k}"] = mean, deviation, deviation / mean
        out[f"ami_{k}"] = _illiquidity(p, i, k, first)
        usable = window(traded & np.isfinite(turnover), k)
        n, least = _enough(usable, k), 1 / _sum(np.where(usable, window(turnover, k), 0.0))
        out[f"_few_{k}"], out[f"_rest_{k}"] = _sum(usable & (window(p.volume[i], k) < FEW_SHARES)) * k / n, least * k / n
        out[f"_least_{k}"] = np.where(np.isfinite(n) & np.isfinite(close[first:]), least, np.nan)
    out["abturn"] = out[f"turn_{MONTH}"] / out[f"turn_{YEAR}"]
    usable = window(traded, QUARTER)
    out["turn_60_now"] = _sum(np.where(usable, window(p.volume[i], QUARTER), 0.0)) / _enough(usable, QUARTER) / p.tradable[i, first:]
    usable = window(traded, MONTH)
    out["hl_spread"] = _sum(np.where(usable, window(2 * (p.high[i] - p.low[i]) / (p.high[i] + p.low[i]), MONTH), 0.0)) / _enough(usable, MONTH)
    out["size"], out["age"] = np.log(p.market_cap[i, first:]), np.log1p(p.age[i, first:])

    # risk
    both = known & np.isfinite(m)
    usable, y, x = window(both, MONTH), window(ret, MONTH), window(m, MONTH)
    n = _enough(usable, MONTH)
    dy, dx = _centred(y, usable, n), _centred(x, usable, n)
    e = dy - (_sum(dy * dx) / _sum(dx * dx))[:, None] * dx
    out["iv_20"], out["tv_20"], out["isc_20"], out["ts_20"] = _deviation(e, n), _deviation(dy, n), _skewness(e, n), _skewness(dy, n)
    out["cs_20"] = _sum(e * dx * dx) / n / (np.sqrt(_sum(e * e) / n) * (_sum(dx * dx) / n))
    before, after = window(_shift(m, 1), MONTH)[:, :-1], x[:, 1:]                                          # of the last day nobody knows the day after
    inner = usable[:, :-1] & np.isfinite(before) & np.isfinite(after)
    n = _enough(inner, MONTH)
    out["beta_dm_20"] = _sum(_slopes(_centred(y[:, :-1], inner, n), *(_centred(z, inner, n) for z in (before, x[:, :-1], after)))[0])

    usable, y, x = window(both, YEAR), window(ret, YEAR), window(m, YEAR)
    n = _enough(usable, YEAR)
    dy, dx = _centred(y, usable, n), _centred(x, usable, n)
    slope = _sum(dy * dx) / _sum(dx * dx)
    out["beta_250"], out["iv_250"] = slope, _deviation(dy - slope[:, None] * dx, n)
    low = usable & (x < market.mean[first:, None])
    n = np.where(np.isfinite(n), _sum(low), np.nan)
    dy, dx = _centred(y, low, n), _centred(x, low, n)
    out["beta_down_250"] = _sum(dy * dx) / _sum(dx * dx)

    log = np.log1p(ret)
    usable = window(known, YEAR)
    n = _enough(usable, YEAR)
    own = _deviation(_centred(window(log, YEAR), usable, n), n)
    three = np.log(close / _shift(close, 3))
    whole = known & np.isfinite(three) & np.isfinite(market.three_days) & (_shift(known.astype(float), 1) == 1) & (_shift(known.astype(float), 2) == 1)
    inside = THREE_YEARS - THREE_DAYS + 1                                              # the first of the three days is in the window too
    usable = window(whole, inside)
    n = _enough(usable, THREE_YEARS)
    dy, dx = _centred(window(three, inside), usable, n), _centred(window(market.three_days, inside), usable, n)
    out["beta_fp"] = _sum(dy * dx) / np.sqrt(_sum(dy * dy) * _sum(dx * dx)) * own / market.deviation[first:]

    def blocks(x: np.ndarray) -> np.ndarray:
        return _blocks(x, BLOCK, BLOCKS, first)

    block = close / _shift(close, BLOCK) - 1
    whole = np.isfinite(block) & np.isfinite(market.block) & (_windows(traded, BLOCK, 0).sum(axis=1) >= USABLE * BLOCK)
    usable = blocks(whole)
    n = np.where(_sum(usable) >= LEAST_BLOCKS, _sum(usable), np.nan)
    dy, dx = _centred(blocks(block), usable, n), _centred(blocks(market.block), usable, n)
    slope = _sum(dy * dx) / _sum(dx * dx)
    out["beta_w3"], out["iv_w3"] = slope, _deviation(dy - slope[:, None] * dx, n)
    lags = [blocks(_shift(market.block, BLOCK * lag)) for lag in range(LAGS + 1)]
    usable = np.logical_and.reduce([usable, *map(np.isfinite, lags)])
    n = np.where(_sum(usable) >= LEAST_BLOCKS, _sum(usable), np.nan)
    dy, dx = _centred(blocks(block), usable, n), [_centred(x, usable, n) for x in lags]
    out["price_delay"] = 1 - _slopes(dy, dx[0])[1] / _slopes(dy, *dx)[1]

    # the same with blocks of 20 sessions
    month = np.where(_windows(traded, MONTH, 0).sum(axis=1) >= USABLE * MONTH, close / _shift(close, MONTH) - 1, np.nan)
    y = _blocks(month, MONTH, MONTHS, first)
    for name, x in (("beta_m36", market.month), ("beta_tail", _shift(market.tail, MONTH))):
        x = _blocks(x, MONTH, MONTHS, first)
        usable = np.isfinite(y) & np.isfinite(x)
        n = _enough(usable, MONTHS)
        dy, dx = _centred(y, usable, n), _centred(x, usable, n)
        out[name] = _sum(dy * dx) / _sum(dx * dx)
    own = _innovations(np.minimum(_ends(market.illiquidity[i], first), _most(market.size)), market.size)
    usable = np.logical_and.reduce([np.isfinite(x) for x in (y, own, market.of_return, market.of_illiquidity)])
    n = _enough(usable, MONTHS)
    r, e_i, e_r, e_c = (_centred(x, usable, n) for x in (y, own, market.of_return, market.of_illiquidity))
    variance = _sum((e_r - e_c) ** 2)
    for name, a, b in (("ret", r, e_r), ("lcc", e_i, e_c), ("lrc", r, e_c), ("lcr", e_i, e_r)):
        out[f"beta_{name}"] = _sum(a * b) / variance
    out["beta_net"] = out["beta_ret"] + out["beta_lcc"] - out["beta_lrc"] - out["beta_lcr"]

    # dividends
    paid = np.cumsum(p.dividends[i] != 0).astype(float)
    last, before = (paid - _shift(paid, YEAR))[first:] > 0, (_shift(paid, YEAR) - _shift(paid, 2 * YEAR))[first:] > 0
    on_list = p.listed[i, first:]

    def every_day_known(k: int) -> np.ndarray:
        return ~window(p.not_known[i] > 0, k).any(axis=1)

    out["dividend_yield"] = np.where((on_list >= 0) & every_day_known(YEAR), _sum(window(p.dividends[i], YEAR)) / p.market_cap[i, first:], np.nan)
    out["dividend_start"], out["dividend_stop"] = (np.where((on_list >= 2 * YEAR - 1) & every_day_known(2 * YEAR) & np.isfinite(_shift(paid, 2 * YEAR)[first:]), x, np.nan) for x in (last & ~before, before & ~last))

    # past returns
    def past(a: int, b: int) -> np.ndarray:
        return _past(kept, traded, a, b)[first:]

    def others(b: int) -> np.ndarray:
        """Sum of the returns of the eleven spans that end ``b`` sessions ago; the days with a trade are counted over all of them."""
        ends = [*(b + OTHER_MONTH * n for n in range(OTHER_MONTHS)), b + YEAR - MONTH]
        spans = [_shift(kept, late) / _shift(kept, early) - 1 for late, early in zip(ends, ends[1:])]
        return np.where(np.isfinite(past(ends[-1], b)), np.sum(spans, axis=0)[first:], np.nan)

    out |= {name: past(*ends) for name, ends in PAST.items()}
    out["momentum_change"] = past(140, 20) - past(260, 140)
    out["season_other_1"] = others(0) / OTHER_MONTHS
    out["season_23"] = (past(500, 480) + past(750, 730)) / 2
    out["season_other_23"] = (others(YEAR) + others(2 * YEAR)) / (2 * OTHER_MONTHS)
    out["high_250"] = close[first:] / np.fmax.reduce(window(kept, YEAR), axis=1) * np.where(np.isfinite(_enough(window(traded, YEAR), YEAR)), 1.0, np.nan)
    usable = window(known, MONTH)
    best = np.sort(np.where(usable, window(ret, MONTH), -np.inf), axis=1)
    enough = np.isfinite(_enough(usable, MONTH))
    out["max5_20"], out["max1_20"] = np.where(enough, _sum(best[:, -5:]) / 5, np.nan), np.where(enough, best[:, -1], np.nan)
    out["price"] = p.raw_close[i, first:]
    there = np.isfinite(close[first:])
    return {name: np.where(there, x, np.nan) for name, x in out.items()}


# -- the items that need the other stocks of the day --------------------------------------------

def _of_industry(p: Trading, j: int, value: np.ndarray, weight: np.ndarray | None = None, leaders: bool = False) -> np.ndarray:
    """For every stock the mean of ``value`` over the universe's stocks in its industry on session ``j``."""
    code, there = p.industry[:, j], np.isfinite(value) & p.universe[:, j] & (p.industry[:, j] >= 0)
    if weight is not None:
        there &= np.isfinite(weight)
    of, value = code[there], value[there]
    weight = np.ones(len(of)) if weight is None else weight[there]
    size = max(int(code.max(initial=0)) + 1, 1)
    count = np.bincount(of, minlength=size)
    if leaders:                                  # the largest first; the share of an industry that leads is rounded up
        order = np.lexsort((-weight, of))
        place = np.empty(len(of), dtype=int)
        place[order] = np.arange(len(of)) - (np.cumsum(count) - count)[of[order]]
        lead = place < -(-LEADERS[0] * count[of] // LEADERS[1])
        of, value, weight = of[lead], value[lead], weight[lead]
    found = np.bincount(of, value * weight, minlength=size) / np.bincount(of, weight, minlength=size)
    return np.where((code >= 0) & (count[code] >= PEERS) & np.isfinite(p.close[:, j]), found[code], np.nan)


_SHARED: tuple = ()                              # of the processes that ``compute`` starts


def _share(stocks: range) -> tuple[range, dict[str, np.ndarray]]:
    p, first, m = _SHARED
    with np.errstate(divide="ignore", invalid="ignore"):
        each = [of_stock(p, i, first, m) for i in stocks]
    return stocks, {name: np.stack([x[name] for x in each]).astype(np.float64 if name.startswith("_") else np.float32) for name in each[0]}


def compute(p: Trading, first: int, make: Callable[[str, tuple[int, int]], np.ndarray] | None = None, workers: int = 1, at_once: int = 40) -> dict[str, np.ndarray]:
    """Every item, float32, stocks x sessions from ``first`` on. ``make`` gives the array that an item is written into."""
    global _SHARED
    shape = (len(p.symbols), len(p.sessions) - first)
    out = {name: np.empty(shape, np.float32) if make is None else make(name, shape) for name in ITEMS}
    parts = {f"_{part}_{k}": np.empty(shape) for part in ("few", "rest") for k in (MONTH, HALF_YEAR, YEAR)}
    largest = {k: np.full(shape[1], -np.inf) for k in (MONTH, HALF_YEAR, YEAR)}
    _SHARED = (p, first, market(p, first))
    try:
        stocks = [range(i, min(i + at_once, shape[0])) for i in range(0, shape[0], at_once)]
        pool = multiprocessing.get_context("fork").Pool(workers) if workers > 1 else None
        try:
            for which, found in (pool.imap_unordered(_share, stocks) if pool else map(_share, stocks)):
                for k in largest:
                    largest[k] = np.fmax(largest[k], np.fmax.reduce(found.pop(f"_least_{k}"), axis=0))
                for name, x in found.items():
                    (parts if name.startswith("_") else out)[name][which.start:which.stop] = x
        finally:
            if pool:
                pool.terminate()
                pool.join()
    finally:
        _SHARED = ()
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, most in largest.items():
            out[f"lm_{k}"][:] = parts[f"_few_{k}"] + parts[f"_rest_{k}"] / (most + 1)
        size = np.log(p.market_cap)
        past = {k: _past(p.kept_close, p.traded, k, 0) for k in (HALF_YEAR, MONTH)}
        months = _past(p.kept_close, p.traded, *PAST["r_250_20"])
        for n, j in enumerate(range(first, len(p.sessions))):
            out["size_ia"][:, n] = size[:, j] - _of_industry(p, j, size[:, j])
            out["industry_250_20"][:, n] = _of_industry(p, j, months[:, j])
            for name, k in (("industry_120", HALF_YEAR), ("industry_leaders_20", MONTH)):
                then = p.kept_cap[:, j - k] if j >= k else np.full(shape[0], np.nan)
                out[name][:, n] = _of_industry(p, j, past[k][:, j], then, leaders=k == MONTH)
    return out


# -- the stored table --------------------------------------------------------------------------------

FOLDER = "u0/published_items_v2"                 # under runtime/data; v1 stays on file, it left three rows of the table unfollowed (ALPHA_C37 section 12)
MANIFEST_SHA256 = "not built yet"                # of its manifest.json, which holds the hash of every other file


@dataclass(frozen=True)
class Items:
    symbols: pd.Index
    sessions: pd.DatetimeIndex
    values: Mapping[str, np.ndarray]             # float32, stocks x sessions, read from disk when asked for
    inputs: Mapping[str, str]                    # sha256 of the files that the table was built from; a study must read the same


def load(folder: Path, manifest_sha256: str = MANIFEST_SHA256, name: str = "manifest.json") -> Items:
    """The table, if every file of it is the pinned one. The checks write its manifest once they have passed; ``name`` is for them."""
    path = Path(folder) / name
    if (found := hash_file(path)) != manifest_sha256:
        raise ValueError(f"{path} has sha256 {found}, not {manifest_sha256}")
    folder, manifest = Path(folder), json.loads(path.read_text(encoding="utf-8"))
    wanted = manifest["extra"]["file_sha256"]
    if set(wanted) != {"symbols.parquet", "sessions.parquet", *(f"{item}.npy" for item in ITEMS)}:
        raise ValueError("the manifest does not name the files of this table")
    if changed := [file for file, digest in wanted.items() if hash_file(folder / file) != digest]:
        raise ValueError(f"not the files of the manifest: {changed}")
    symbols, sessions = pd.Index(pd.read_parquet(folder / "symbols.parquet")["symbol"]), pd.DatetimeIndex(pd.read_parquet(folder / "sessions.parquet")["session"])
    values = {item: np.load(folder / f"{item}.npy", mmap_mode="r") for item in ITEMS}
    if any(x.shape != (len(symbols), len(sessions)) or x.dtype != np.float32 for x in values.values()):
        raise ValueError("an array is not one of stocks x sessions in float32")
    return Items(symbols, sessions, values, manifest["extra"]["inputs"])


__all__ = ["COLUMNS", "FOLDER", "ITEMS", "Item", "Items", "MANIFEST_SHA256", "Market", "Trading", "compute", "load", "market", "of_stock", "trading"]
