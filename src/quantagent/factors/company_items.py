"""Company characteristics of the published literature, from figures as they were first reported.

Five figures of each filing (revenue, net profit of the parent, operating cash flow, total assets, equity of the parent), the
shares outstanding and the certified panels; nothing else. ``events`` makes one row per session on which the known accounts of
a company changed; ``Daily`` turns that table into arrays of stocks x sessions and adds what needs a price. A filing counts from
the first session after the day it was published, a price from its close.

``X_k`` is the single quarter k quarters before the newest one (year to date less the year to date of the quarter before; a first
quarter stands alone), ``TTM`` the sum of ``X_0`` to ``X_3``, ``TA_k`` and ``EQ_k`` the balance at the end of that quarter, ``ME`` the raw
close times the total shares known that day.

Every item but ``days_since_report`` is missing when the newest report is overdue by law or ended more than 300 days ago, when a
reading it needs is missing, when a denominator is not positive, and when one of its quarters (``Item.quarters``) is no quarter
of one company: total assets doubled or halved in it, or nobody can tell (``company_fields.ASSET_JUMP``). The statistics over many
quarters use the quarters since the last such one instead, and need a minimum of them.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.data.ashare.slow_characteristics import MAX_REPORT_AGE_DAYS, quarter_number
from quantagent.data.manifest import hash_file
from quantagent.factors.company_fields import ASSET_JUMP, FIRST_DAY, LAST_DAY, last_due
from quantagent.factors.fields import PANELS, SEASONING, panel_rows
from quantagent.factors.formula import PURE

FIGURES = ("revenue", "net_profit_parent", "operating_cash_flow", "total_assets", "equity_parent")
LAGS = 20                                        # the newest quarter and those before it: four years up to the last December, and their opening balance
LONG = 16                                        # quarters of the volatilities
YEAR, THREE_YEARS = 250, 750                     # sessions
WINDOW, BEFORE = 3, 60                           # sessions of an announcement, and those it is compared with
ONE_YEAR = (0, 1, 2, 3)
PEERS = 5                                        # stocks with a value that an industry must have


@dataclass(frozen=True)
class Item:
    formula: str
    quarters: tuple[int, ...]                    # those that must be quarters of one company; empty: no figure of a quarter, or its own rule
    paper: str
    differs: str = ""                            # what the paper does otherwise


ITEMS: dict[str, Item] = {
    # value
    "ep_ttm": Item("NI_TTM / ME", ONE_YEAR, "Basu 1983"),
    "bp": Item("EQ_0 / ME", (0,), "Fama & French 1992", "book equity of the fiscal year, market value of December"),
    "sp_ttm": Item("Rev_TTM / ME", ONE_YEAR, "Barbee, Mukherji & Raines 1996"),
    "cfp_ttm": Item("CFO_TTM / ME", ONE_YEAR, "Desai, Rajgopal & Venkatachalam 2004"),
    "earnings_yield_q": Item("NI_0 / ME", (0,), "FUND_C33"),
    "sp_q": Item("Rev_0 / ME", (0,), "Barbee, Mukherji & Raines 1996", "yearly sales"),
    "cfp_q": Item("CFO_0 / ME", (0,), "Desai, Rajgopal & Venkatachalam 2004", "yearly cash flow; Hou, Qiao & Zhang call this ocfpq, their cfpq is the change of cash"),
    "assets_to_market": Item("TA_0 / ME", (0,), "Fama & French 1992"),
    "bp_ia": Item("bp - mean of bp in the industry", (0,), "Asness, Porter & Stevens 2000"),
    "cfp_ia": Item("cfp_ttm - mean of cfp_ttm in the industry", ONE_YEAR, "Asness, Porter & Stevens 2000"),
    # profitability
    "roe_q": Item("NI_0 / EQ_1", (0,), "Hou, Xue & Zhang 2015"),
    "roe_ttm": Item("NI_TTM / mean(EQ_1..EQ_4)", ONE_YEAR, "Haugen & Baker 1996", "earnings over the book equity of the same date, not over the average before"),
    "roa_q": Item("NI_0 / TA_1", (0,), "Balakrishnan, Bartov & Faurel 2010"),
    "cash_roa_ttm": Item("CFO_TTM / mean(TA_1..TA_4)", ONE_YEAR, "Ball, Gerakos, Linnainmaa & Nikolaev 2016",
                         "operating profit before research expenses less its accruals, over total assets; we read neither costs nor research expenses"),
    "margin_ttm": Item("NI_TTM / Rev_TTM", ONE_YEAR, "Soliman 2008", "operating income over sales"),
    "asset_turnover_q": Item("Rev_0 / TA_1", (0,), "Haugen & Baker 1996; Hou, Xue & Zhang 2020",
                             "this is their capital turnover; their asset turnover divides by net operating assets"),
    "roa_ttm": Item("NI_TTM / mean(TA_1..TA_4)", ONE_YEAR, "Balakrishnan, Bartov & Faurel 2010", "a quarter's income over the assets before it"),
    "asset_turnover_ttm": Item("Rev_TTM / mean(TA_1..TA_4)", ONE_YEAR, "Haugen & Baker 1996", "sales over the assets a year before"),
    "profit_to_liabilities": Item("NI_TTM / (TA_0 - EQ_0)", ONE_YEAR, "Ou & Penman 1989; Leippold, Wang & Zhou", "our equity is the parent's, so minority interests count as liabilities"),
    # growth and surprise
    "sue": Item("(NI_0 - NI_4) / std(NI_k - NI_(k+4), k = 0..7), at least 6", (), "Foster, Olsen & Shevlin 1984; Hou, Xue & Zhang 2020",
                "earnings per share adjusted for splits; here the company's whole profit"),
    "sur": Item("(Rev_0 - Rev_4) / std(Rev_k - Rev_(k+4), k = 0..7), at least 6", (), "Jegadeesh & Livnat 2006", "revenue per share adjusted for splits"),
    "roe_change_4q": Item("NI_0/EQ_1 - NI_4/EQ_5", (0, 4), "Hou, Xue & Zhang 2020"),
    "roa_change_4q": Item("NI_0/TA_1 - NI_4/TA_5", (0, 4), "FUND_C33; Balakrishnan, Bartov & Faurel 2010"),
    "revenue_growth_q": Item("Rev_0 / Rev_4 - 1", (0, 4), "Jegadeesh & Livnat 2006", "no paper of the order names this ratio"),
    "revenue_growth_ttm": Item("Rev_TTM / (Rev_4 + .. + Rev_7) - 1", tuple(range(8)), "Lakonishok, Shleifer & Vishny 1994", "ranks of five years of growth"),
    "sales_growth_rank": Item("3 R(G_1) + 2 R(G_2) + R(G_3); G_n growth of the yearly revenue n-1 years before the newest December, R its rank from 0 to 1 in the universe", (),
                              "Lakonishok, Shleifer & Vishny 1994; Hou, Qiao & Zhang", "five years; shortened to three, because our figures begin with the report of 2013"),
    "profit_acceleration": Item("(NI_0/TA_1 - NI_4/TA_5) - (NI_1/TA_2 - NI_5/TA_6)", (0, 1, 4, 5), "He & Narayanamoorthy 2020",
                                "earnings per share, each yearly change over the share price"),
    "increases": Item("number of k = 0, 1, .. before the first with NI_k <= NI_(k+4), at most 8", (), "Barth, Elliott & Finn 1999", "years of growing yearly earnings"),
    "margin_change_4q": Item("NI_0/Rev_0 - NI_4/Rev_4", (0, 4), "Soliman 2008", "yearly, operating income over sales"),
    "asset_turnover_change_4q": Item("Rev_0/TA_1 - Rev_4/TA_5", (0, 4), "Soliman 2008", "yearly, sales over net operating assets"),
    "margin_change_ia": Item("margin_change_4q - its mean in the industry", (0, 4), "Soliman 2008", "yearly, operating income over sales"),
    "asset_turnover_change_ia": Item("asset_turnover_change_4q - its mean in the industry", (0, 4), "Soliman 2008", "yearly, sales over net operating assets"),
    # investment and financing
    "asset_growth": Item("TA_0 / TA_4 - 1", ONE_YEAR, "Cooper, Gulen & Schill 2008", "from one fiscal year end to the next"),
    "equity_growth": Item("EQ_0 / EQ_4 - 1", ONE_YEAR, "Richardson, Sloan, Soliman & Tuna 2005", "the change of book equity over average total assets"),
    "market_leverage": Item("(TA_0 - EQ_0) / ME", (0,), "Bhandari 1988", "our equity is the parent's, so minority interests count as debt"),
    "leverage_change_4q": Item("TA_0/EQ_0 - TA_4/EQ_4", ONE_YEAR, "(none named)"),
    "issuance_1y": Item("ln(ME_t / ME_(t-250)) - ln(adjusted close_t / adjusted close_(t-250))", (), "Daniel & Titman 2006", "over five years"),
    "issuance_3y": Item("the same over 750 sessions", (), "Daniel & Titman 2006", "over five years"),
    "share_growth_1y": Item("ln(shares_t / shares_(t-250)) - sum of ln(1 + bonus and converted shares per share) between", (), "Pontiff & Woodgate 2008",
                            "Hou, Qiao & Zhang count A shares only; here all shares"),
    "book_leverage": Item("TA_0 / EQ_0", (0,), "Fama & French 1992"),
    "liability_growth": Item("(TA_0 - EQ_0) / (TA_4 - EQ_4) - 1", ONE_YEAR, "Richardson, Sloan, Soliman & Tuna 2005", "the change over average total assets"),
    # quality
    "accruals_ttm": Item("(NI_TTM - CFO_TTM) / mean(TA_1..TA_4)", ONE_YEAR, "Sloan 1996; Hribar & Collins 2002"),
    "percent_accruals": Item("(NI_TTM - CFO_TTM) / (|NI_0| + .. + |NI_3|)", ONE_YEAR, "Hafzalla, Lundholm & Van Winkle 2011", "over the absolute value of the yearly earnings, |NI_TTM|"),
    "roa_volatility": Item("std(NI_k / TA_(k+1), k = 0..15), at least 8", (), "Francis, LaFond, Olsson & Schipper 2004", "yearly figures of ten years"),
    "cash_roa_volatility": Item("std(CFO_k / TA_(k+1), k = 0..15), at least 8", (), "Huang 2009", "cash flow over sales, not over assets"),
    "absolute_accruals": Item("|accruals_ttm|", ONE_YEAR, "Bandyopadhyay, Huang & Wirjanto 2010", "of working capital accruals"),
    "accrual_volatility": Item("std((NI_k - CFO_k) / TA_(k+1), k = 0..15), at least 8", (), "Bandyopadhyay, Huang & Wirjanto 2010", "of working capital accruals"),
    "cash_flow_volatility": Item("std(CFO_k / Rev_k, k = 0..15), at least 8", (), "Huang 2009"),
    "industry_concentration": Item("sum over the industry of (Rev_TTM / sum of Rev_TTM) squared", (), "Hou & Robinson 2006", "the mean of three years"),
    # timing and announcement
    "days_since_report": Item("calendar days since the newest report was published", (), "daily_v4"),
    "report_delay": Item("days from the end of the period to its report, less those of the same quarter a year before", (), "Chambers & Penman 1984"),
    "announcement_return": Item("sum over three sessions from the first after the newest report of the return less that of the universe", (),
                                "Chan, Jegadeesh & Lakonishok 1996", "from two sessions before the announcement to one after it"),
    "announcement_turnover": Item("mean turnover of these three sessions / of the sixty before them", (), "Lerman, Livnat & Mendenhall 2008", "less the volume of the market"),
}
UNITS = dict.fromkeys(ITEMS, PURE)
#: numerators of the items that need the market value of the day
OVER_ME = {"ep_ttm": "net_profit_ttm", "bp": "equity", "sp_ttm": "revenue_ttm", "cfp_ttm": "cash_flow_ttm",
           "earnings_yield_q": "net_profit_q", "market_leverage": "debt", "sp_q": "revenue_q", "cfp_q": "cash_flow_q", "assets_to_market": "assets"}
#: items less their equally weighted mean over the stocks of the universe in the same Shenwan level-1 industry on that day
IN_INDUSTRY = {"bp_ia": "bp", "cfp_ia": "cfp_ttm", "margin_change_ia": "margin_change_4q", "asset_turnover_change_ia": "asset_turnover_change_4q"}
YEARLY_GROWTH = ("sales_growth_1", "sales_growth_2", "sales_growth_3")             # all three or none
FROM_PRICES = ("days_since_report", "issuance_1y", "issuance_3y", "share_growth_1y", "industry_concentration", "sales_growth_rank", "announcement_return",
               "announcement_turnover")
AT_EVENTS = tuple(name for name in ITEMS if name not in {*OVER_ME, *FROM_PRICES, *IN_INDUSTRY})
COLUMNS = ["symbol", "available_at", "report_period", "ann_date", "report_available_at", *OVER_ME.values(), *YEARLY_GROWTH, *AT_EVENTS]


def _positive(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.nan)


def _spread(x: np.ndarray, least: int) -> np.ndarray:
    """Standard deviation (n - 1) of the values of each row that are there; missing with fewer than ``least``, or when it is zero."""
    count = np.isfinite(x).sum(axis=1)
    middle = np.nansum(x, axis=1) / np.maximum(count, 1)
    out = np.sqrt(np.nansum((x - middle[:, None]) ** 2, axis=1) / np.maximum(count - 1, 1))
    return np.where((count >= least) & (out > 0), out, np.nan)


def events(reports: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, session on which its known accounts changed), sorted, with ``COLUMNS``.

    ``reports``   every first publication: symbol, report_period, ann_date, available_at
    ``readings``  the figures of ``FIGURES`` read in these documents, year to date, keyed alike
    ``available_at`` is the session of the change, ``report_available_at`` that from which the newest report was known.
    """
    for frame in (reports, readings):
        if (frame["available_at"] <= frame["ann_date"]).any():
            raise ValueError("a report must count from a session after the day it was published")
        if frame.duplicated(["symbol", "report_period"]).any():
            raise ValueError("one row per company and period")
    reports = reports.sort_values(["symbol", "available_at", "report_period"], ignore_index=True)
    out = reports[["symbol", "available_at", "report_period"]].copy()
    out["report_period"] = out.groupby("symbol", sort=False)["report_period"].cummax()
    out = out.drop_duplicates(["symbol", "available_at"], keep="last", ignore_index=True)
    newest = quarter_number(out["report_period"]).to_numpy()
    day = out["available_at"].to_numpy()

    def place(frame: pd.DataFrame, ago: int) -> np.ndarray:
        """Row of ``frame`` about the quarter ``ago`` before the newest one, -1 when it was not published by that session."""
        at = pd.MultiIndex.from_arrays([frame["symbol"], quarter_number(frame["report_period"])]).get_indexer(
            pd.MultiIndex.from_arrays([out["symbol"], newest - ago]))
        return np.where((at >= 0) & (frame["available_at"].to_numpy()[at] <= day), at, -1)

    at = np.column_stack([place(readings, k) for k in range(LAGS)])
    ytd = {f: np.where(at >= 0, readings[f].to_numpy(dtype=float)[at], np.nan) for f in FIGURES}
    alone = (newest[:, None] - np.arange(LAGS - 1)) % 4 == 0
    ni, rev, cfo = (np.where(alone, ytd[f][:, :-1], ytd[f][:, :-1] - ytd[f][:, 1:]) for f in ("net_profit_parent", "revenue", "operating_cash_flow"))
    ta, eq, book = _positive(ytd["total_assets"]), _positive(ytd["equity_parent"]), ytd["equity_parent"]

    with np.errstate(divide="ignore", invalid="ignore"):
        step = ta[:, :-1] / ta[:, 1:]
        whole = (step < ASSET_JUMP) & (step > 1 / ASSET_JUMP)                          # a quarter of one company; False when not known
        roa, cash_roa, roe, turns = ni / ta[:, 1:], cfo / ta[:, 1:], ni / eq[:, 1:], rev / ta[:, 1:]
        margin, leverage = ni / _positive(rev), ta / eq
        year = {name: x[:, :4].sum(axis=1) for name, x in (("ni", ni), ("rev", rev), ("cfo", cfo))}
        assets, accruals = ta[:, 1:5].mean(axis=1), year["ni"] - year["cfo"]
        yearly_sales, liabilities = (rev[:, 4:8].sum(axis=1), ta - book)
        since = np.logical_and.accumulate(whole, axis=1)                               # no such quarter between this one and today

        def surprise(x: np.ndarray) -> np.ndarray:
            x = np.where(since, x, np.nan)
            change = x[:, :8] - x[:, 4:12]
            return change[:, 0] / _spread(change, 6)

        def volatility(x: np.ndarray) -> np.ndarray:
            x = np.where(since, x, np.nan)
            return np.where(np.isfinite(x[:, 0]), _spread(x[:, :LONG], 8), np.nan)

        december = (newest + 1) % 4                                                    # quarters since the newest yearly report
        yearly = _positive(np.stack([ytd["revenue"][np.arange(len(out)), december + 4 * n] for n in range(4)], axis=1))
        one = np.stack([whole[np.arange(len(out)), december + k] for k in range(16)], axis=1).all(axis=1)
        growth = yearly[:, :3] / yearly[:, 1:] - 1
        growth[~(one & np.isfinite(growth).all(axis=1))] = np.nan

        grew = np.where(whole[:, :8] & whole[:, 4:12], ni[:, :8] - ni[:, 4:12], np.nan)
        stop = np.concatenate([~(grew > 0), np.ones((len(grew), 1), bool)], axis=1).argmax(axis=1)      # 8 when all eight grew
        ended = np.where(stop < 8, np.take_along_axis(grew, np.minimum(stop, 7)[:, None], axis=1)[:, 0], 0.0)
        found = {
            "net_profit_ttm": year["ni"], "equity": book[:, 0], "revenue_ttm": year["rev"], "cash_flow_ttm": year["cfo"], "net_profit_q": ni[:, 0],
            "debt": liabilities[:, 0], "revenue_q": rev[:, 0], "cash_flow_q": cfo[:, 0], "assets": ta[:, 0],
            **dict(zip(YEARLY_GROWTH, growth.T)), "profit_to_liabilities": year["ni"] / _positive(liabilities[:, 0]),
            "roa_ttm": year["ni"] / assets, "asset_turnover_ttm": year["rev"] / assets, "revenue_growth_ttm": year["rev"] / _positive(yearly_sales) - 1,
            "book_leverage": leverage[:, 0], "liability_growth": liabilities[:, 0] / _positive(liabilities[:, 4]) - 1,
            "absolute_accruals": np.abs(accruals / assets), "accrual_volatility": volatility((ni - cfo) / ta[:, 1:]), "cash_flow_volatility": volatility(cfo / _positive(rev)),
            "roe_q": roe[:, 0], "roe_ttm": year["ni"] / _positive(book[:, 1:5].mean(axis=1)), "roa_q": roa[:, 0], "cash_roa_ttm": year["cfo"] / assets,
            "margin_ttm": year["ni"] / _positive(year["rev"]), "asset_turnover_q": turns[:, 0],
            "sue": surprise(ni), "sur": surprise(rev), "roe_change_4q": roe[:, 0] - roe[:, 4], "roa_change_4q": roa[:, 0] - roa[:, 4],
            "revenue_growth_q": rev[:, 0] / _positive(rev[:, 4]) - 1, "profit_acceleration": (roa[:, 0] - roa[:, 4]) - (roa[:, 1] - roa[:, 5]),
            "increases": np.where(np.isfinite(ended), stop, np.nan), "margin_change_4q": margin[:, 0] - margin[:, 4],
            "asset_turnover_change_4q": turns[:, 0] - turns[:, 4], "asset_growth": ta[:, 0] / ta[:, 4] - 1,
            "equity_growth": book[:, 0] / eq[:, 4] - 1,
            "leverage_change_4q": leverage[:, 0] - leverage[:, 4], "accruals_ttm": accruals / assets,
            "percent_accruals": accruals / _positive(np.abs(ni[:, :4]).sum(axis=1)), "roa_volatility": volatility(roa), "cash_roa_volatility": volatility(cash_roa)}
    item_of = {column: name for name, column in OVER_ME.items()}
    for name, x in found.items():
        for k in () if name in YEARLY_GROWTH else ITEMS[item_of.get(name, name)].quarters:
            x = np.where(whole[:, k], x, np.nan)
        out[name] = x
    lag = (reports["ann_date"] - reports["report_period"]).dt.days.to_numpy(dtype=float)
    now, then = place(reports, 0), place(reports, 4)
    out["ann_date"], out["report_available_at"] = (reports[c].to_numpy()[now] for c in ("ann_date", "available_at"))
    out["report_delay"] = lag[now] - np.where(then >= 0, lag[then], np.nan)
    return out[COLUMNS]


@dataclass(frozen=True)
class Prices:
    """What the items need of the panels, stocks x sessions; a row that is not in a panel is missing or False."""
    symbols: pd.Index
    sessions: pd.DatetimeIndex
    close: np.ndarray                            # raw
    factor: np.ndarray
    turnover: np.ndarray                         # volume over the listed A shares; 0 when known not to have traded
    total_shares: np.ndarray                     # known on the day
    traded: np.ndarray
    universe: np.ndarray                         # as ``fields.Fields.universe``
    split: np.ndarray                            # sum of ln(1 + bonus and converted shares per share) of the ex-days so far
    industry: np.ndarray                         # as ``fields.Fields.industry``

    def until(self, day: pd.Timestamp) -> Prices:
        n = int(self.sessions.searchsorted(day, side="right"))
        return Prices(self.symbols, self.sessions[:n], *(getattr(self, f)[:, :n] for f in ("close", "factor", "turnover", "total_shares", "traded", "universe", "split", "industry")))


_PANEL = ["symbol", "trade_date", "close", "volume", "adjust_factor", "is_st", "is_suspended", "suspension_status", "delisting_writeoff", "buy_excluded", "ca_share_ratio"]


def prices(parts: Iterable[pd.DataFrame], shares: pd.DataFrame, membership: pd.DataFrame, listed: pd.Series, calendar: pd.DatetimeIndex) -> Prices:
    """``parts``: rows of the panels, one frame after the other in time; the rest as in ``fields.build``."""
    pieces = []
    for part in parts:
        symbols, sessions = pd.Index(np.sort(part["symbol"].unique())), pd.DatetimeIndex(np.sort(part["trade_date"].unique()))
        row, column = symbols.get_indexer(part["symbol"]), sessions.get_indexer(part["trade_date"])

        def grid(x: np.ndarray, empty, kind=np.float64) -> np.ndarray:
            out = np.full((len(symbols), len(sessions)), empty, kind)
            out[row, column] = x
            return out

        if part["buy_excluded"].isna().any():
            raise ValueError("a row of the panel does not say whether its stock may be bought")
        volume, live = part["volume"].to_numpy(dtype=float), ~part["delisting_writeoff"].fillna(False).to_numpy(dtype=bool)
        traded = live & (volume > 0)
        measured = traded | live & part["suspension_status"].ne("UNKNOWN").to_numpy()
        may = np.logical_and.reduce([part[c].astype(float).eq(0).to_numpy() for c in ("is_suspended", "is_st", "buy_excluded")])
        pieces.append((symbols, sessions, {
            "close": grid(part["close"], np.nan), "factor": grid(part["adjust_factor"], np.nan), "turnover": grid(np.where(measured, volume, np.nan), np.nan),
            "traded": grid(traded, False, bool), "universe": grid(traded & may, False, bool),
            "split": np.log1p(grid(part["ca_share_ratio"].fillna(0), 0.0))}))
    symbols = pd.Index(np.sort(pd.unique(np.concatenate([p[0] for p in pieces]))))
    sessions = pd.DatetimeIndex(np.concatenate([p[1] for p in pieces]))
    if not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("the parts of the panels are not in the order of time")

    def joined(name: str) -> np.ndarray:
        first = pieces[0][2][name]
        out, start = np.full((len(symbols), len(sessions)), {"split": 0.0}.get(name, np.nan) if first.dtype == float else False, first.dtype), 0
        for own, days, grids in pieces:
            out[symbols.get_indexer(own), start:start + len(days)] = grids.pop(name)
            start += len(days)
        return out

    v = {name: joined(name) for name in ("close", "factor", "turnover", "traded", "universe", "split")}
    np.cumsum(v["split"], axis=1, out=v["split"])
    with np.errstate(divide="ignore", invalid="ignore"):
        v["turnover"] /= shares_asof(shares, sessions, symbols, "listed_a_shares").T
    since = listed.reindex(symbols)
    age = calendar.get_indexer(sessions) - calendar.searchsorted(since.to_numpy(dtype="datetime64[ns]"))[:, None]
    v["universe"] &= (age >= SEASONING) & since.notna().to_numpy()[:, None]
    return Prices(symbols, sessions, total_shares=shares_asof(shares, sessions, symbols, "total_shares").T,
                  industry=industry_codes(membership, sessions, symbols)[0].T.copy(), **v)


class Daily:
    """The items on every session of ``prices``: float32 arrays of stocks x sessions, one after the other."""

    def __init__(self, table: pd.DataFrame, prices: Prices):
        self.table = table = table[table["symbol"].isin(prices.symbols)].sort_values(["symbol", "available_at"], ignore_index=True)
        self.prices, self.shape = prices, prices.close.shape
        self.row = prices.symbols.get_indexer(table["symbol"])
        self.at = self._carried(prices.sessions.searchsorted(table["available_at"]), np.arange(len(table)))
        days = pd.Series(prices.sessions)
        ended, newest = table["report_period"].to_numpy(), quarter_number(table["report_period"]).to_numpy()
        self.current = np.zeros(self.shape, bool)
        for j, (day, due) in enumerate(zip(prices.sessions.to_numpy(), last_due(days))):
            at = self.at[:, j]
            old = (day - ended[at]) // np.timedelta64(1, "D")
            self.current[:, j] = (at >= 0) & (old <= MAX_REPORT_AGE_DAYS) & (newest[at] >= due)

    def _carried(self, session: np.ndarray, value: np.ndarray, row: np.ndarray | None = None) -> np.ndarray:
        """``value`` from its session on, until the next one of the same stock; -1 before the first. Values must grow with time."""
        out, inside = np.full(self.shape, -1, np.int32), session < self.shape[1]
        np.maximum.at(out, ((self.row if row is None else row)[inside], session[inside]), value[inside])
        return np.maximum.accumulate(out, axis=1, out=out)

    def _of_event(self, column: str) -> np.ndarray:
        x = self.table[column].to_numpy(dtype=float)
        return np.where(self.at >= 0, x[self.at], np.nan) if len(x) else np.full(self.shape, np.nan)

    def _issuance(self, sessions: int) -> np.ndarray:
        """The price drops out of the two logarithms: what remains is the growth of the shares beyond that of the adjustment factor."""
        p, out = self.prices, np.full(self.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.log(np.where(p.close > 0, p.total_shares / p.factor, np.nan))
        out[:, sessions:] = size[:, sessions:] - size[:, :-sessions]
        return out

    def _share_growth(self) -> np.ndarray:
        """Shares issued or bought back: the growth of the shares without those given to every holder, which are in the table on their ex-day."""
        p, out = self.prices, np.full(self.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.log(np.where(p.close > 0, p.total_shares, np.nan)) - p.split
        out[:, YEAR:] = size[:, YEAR:] - size[:, :-YEAR]
        return out

    def _of_industry(self, x: np.ndarray, statistic: str) -> np.ndarray:
        """For every stock the mean, or the concentration, of the values of the universe's stocks in its industry on that day."""
        p, out = self.prices, np.full(self.shape, np.nan)
        inside = p.universe & (p.industry >= 0) & self.current & np.isfinite(x) & (statistic == "mean" or x > 0)
        for j in range(self.shape[1]):
            of, value, code = p.industry[inside[:, j], j], x[inside[:, j], j], p.industry[:, j]
            count, total = (np.bincount(of, w, minlength=max(int(code.max(initial=0)) + 1, 1)) for w in (None, value))
            if statistic == "mean":
                found = total / count
            else:
                found = np.bincount(of, (value / total[of]) ** 2, minlength=len(total))
            found = np.where(count >= PEERS, found, np.nan)
            out[:, j] = np.where(code >= 0, found[code], np.nan)
        return out

    def _growth_rank(self) -> np.ndarray:
        """The weighted ranks among the stocks of the universe that have all three; any other stock is missing. Equal values share their mean rank."""
        x = [np.where(self.prices.universe & self.current, self._of_event(name), np.nan) for name in YEARLY_GROWTH]
        out = np.full(self.shape, np.nan)
        for j in range(self.shape[1]):
            there = np.isfinite(x[0][:, j])
            if there.any():
                out[there, j] = sum(w * rankdata(of[there, j]) / there.sum() for w, of in zip((3, 2, 1), x))
        return out

    def _announcement(self, returns: bool) -> np.ndarray:
        """Of the newest report whose third session is over. Missing when the stock did not trade on all three sessions."""
        p, t = self.prices, self.table
        first = t["report_available_at"].eq(t["available_at"]).to_numpy()             # an older report that comes later is no announcement
        start, row = p.sessions.searchsorted(t["available_at"])[first], self.row[first]
        inside = (start + WINDOW <= self.shape[1]) & (t["available_at"].to_numpy()[first] >= p.sessions.to_numpy()[0])
        value, r, s = np.full(len(start), np.nan), row[inside][:, None], start[inside][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            days = s + np.arange(WINDOW)
            if returns:
                x = self._returns()[r, days].sum(axis=1)
            else:
                before = np.where(s >= BEFORE, p.turnover[r, np.maximum(s - np.arange(1, BEFORE + 1), 0)], np.nan).mean(axis=1)
                x = p.turnover[r, days].mean(axis=1) / _positive(before)
        value[inside] = np.where(p.traded[r, days].all(axis=1), x, np.nan)
        known = self._carried(start + WINDOW - 1, np.arange(len(start)), row)
        return np.where(known >= 0, value[known], np.nan) if len(value) else np.full(self.shape, np.nan)

    def _returns(self) -> np.ndarray:
        """The return of each stock on the adjusted close less the equally weighted one of the universe."""
        p = self.prices
        close = np.where(p.traded, p.close * p.factor, np.nan)
        last = np.where(p.traded, np.arange(self.shape[1]), 0)
        close = np.take_along_axis(close, np.maximum.accumulate(last, axis=1), axis=1)
        out = np.full(self.shape, np.nan)
        out[:, 1:] = np.where(np.isfinite(p.close[:, 1:]) & np.isfinite(p.close[:, :-1]), close[:, 1:] / close[:, :-1] - 1, np.nan)
        inside = p.universe & np.isfinite(out)
        return out - np.where(inside, out, 0).sum(axis=0) / _positive(inside.sum(axis=0))

    def item(self, name: str) -> np.ndarray:
        return self._item(name).astype(np.float32)

    def _item(self, name: str) -> np.ndarray:
        p = self.prices
        with np.errstate(divide="ignore", invalid="ignore"):
            if name == "days_since_report":
                published = self.table["ann_date"].to_numpy()
                x = (p.sessions.to_numpy()[None] - published[self.at]) / np.timedelta64(1, "D")
                return np.where((self.at >= 0) & np.isfinite(p.close), x, np.nan)
            if name in OVER_ME:
                x = self._of_event(OVER_ME[name]) / _positive(p.close * p.total_shares)
            elif name in AT_EVENTS:
                x = self._of_event(name)
            elif name in ("issuance_1y", "issuance_3y"):
                x = self._issuance(YEAR if name == "issuance_1y" else THREE_YEARS)
            elif name == "share_growth_1y":
                x = self._share_growth()
            elif name in IN_INDUSTRY:
                x = self._item(IN_INDUSTRY[name])
                x -= self._of_industry(x, "mean")
            elif name == "sales_growth_rank":
                x = self._growth_rank()
            elif name == "industry_concentration":
                x = self._of_industry(self._of_event("revenue_ttm"), "concentration")
            else:
                x = self._announcement({"announcement_return": True, "announcement_turnover": False}[name])
        return np.where(self.current & np.isfinite(p.close), x, np.nan)


def read_prices(data: Path, last: pd.Timestamp = LAST_DAY) -> Prices:
    """The certified panels from 2012 to ``last``, a year at a time."""
    pit, last = data / "u0/pit", min(pd.Timestamp(last), LAST_DAY)
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    days = pd.read_parquet(pit / "trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    parts = (panel_rows(data, str(max(FIRST_DAY, pd.Timestamp(year, 1, 1)).date()), str(min(last, pd.Timestamp(year, 12, 31)).date()), _PANEL)
             for year in range(FIRST_DAY.year, last.year + 1))
    return prices(parts, pd.read_parquet(pit / "share_capital/share_capital.parquet"), pd.read_parquet(pit / "industry_sw/industry_sw.parquet"),
                  pd.to_datetime(master.set_index("symbol")["listing_date"]), pd.DatetimeIndex(days).sort_values().unique())


FOLDER = "u0/fundamentals/company_items_v1/r3"   # under runtime/data; the folder above and r2 hold the first two tables, with fewer columns
SHA256 = "17f97b4ba20e212a211b1bab0f2164065542372adca82d6999f0a03c6b1848b1"                         # of company_events.parquet
READ_AGAIN = ("u0/pit/share_capital/share_capital.parquet", "u0/pit/industry_sw/industry_sw.parquet", "u0/security_master.parquet", *PANELS.values())


def load(data: Path, symbols: pd.Index, sessions: pd.DatetimeIndex, items: Iterable[str] = tuple(ITEMS), folder: str = FOLDER,
         sha256: str = SHA256) -> dict[str, np.ndarray]:
    """float32 arrays on the grid of a study; a stock or a session the panels lack is missing.

    Refuses another table than the pinned one, and panels, shares or master other than those the table was built and checked with.
    The panels are read from 2012 to the last session asked for, because an item may look back three years.
    """
    path = Path(data) / folder / "company_events.parquet"
    if (found := hash_file(path)) != sha256:
        raise ValueError(f"{path} has sha256 {found}, not {sha256}")
    inputs: Mapping[str, str] = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))["extra"]["inputs_sha256"]
    if changed := [p for p in READ_AGAIN if hash_file(Path(data) / p) != inputs.get(p)]:
        raise ValueError(f"not the files the table was built with: {changed}")
    if sessions.tz is not None or not sessions.equals(sessions.normalize()) or sessions.max() > LAST_DAY:
        raise ValueError(f"sessions are days without a time zone, up to {LAST_DAY.date()}")
    if symbols.has_duplicates or sessions.has_duplicates:
        raise ValueError("the grid repeats a stock or a session")
    daily, out = Daily(pd.read_parquet(path), read_prices(Path(data), sessions.max())), {}
    row, column = daily.prices.symbols.get_indexer(symbols), daily.prices.sessions.get_indexer(sessions)
    for name in items:
        x = daily.item(name)[np.ix_(row, column)]
        x[row < 0], x[:, column < 0] = np.nan, np.nan
        out[name] = x
    return out


__all__ = ["AT_EVENTS", "COLUMNS", "Daily", "FIGURES", "FOLDER", "IN_INDUSTRY", "ITEMS", "Item", "OVER_ME", "Prices", "SHA256", "UNITS", "events", "load", "prices", "read_prices"]
