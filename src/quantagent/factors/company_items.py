"""Company characteristics of the published literature, from figures as they were first reported.

Five figures of each filing (revenue, net profit of the parent, operating cash flow, total assets, equity of the parent), the
shares outstanding and the certified panels; nothing else. ``events`` makes one row per session on which the known accounts of
a company changed; ``Daily`` turns that table into arrays of stocks x sessions and adds what needs a price. A filing counts from
the first session after the day it was published, a price from its close.

``X_k`` is the single quarter k quarters before the newest one (year to date less the year to date of the quarter before; a first
quarter stands alone), ``TTM`` the sum of ``X_0`` to ``X_3``, ``TA_k`` and ``EQ_k`` the balance at the end of that quarter, ``ME`` the raw
close times the total shares known that day.

The definitions are those of the item-by-item table of ALPHA_C37 (configs/alpha_c37_catalogue.csv, group 甲), which follows Hou, Qiao &
Zhang 2024 (HQZ), then Leippold, Wang & Zhou 2022 (LWZ), then Green, Hand & Zhang 2017 (GHZ).

An item is missing when a reading it needs is missing or a denominator is not positive. Three rules that the table does not name are in
section 12 of the preregistration of ALPHA_C37, 2026-12-27:
a single quarter that is a difference (not a first quarter) and at whose end total assets are twice those of the quarter before or more, or
half of them or less, has no profit, revenue or cash flow: after a backdoor listing it may be the difference of two companies. Balances stay,
the statistics over many quarters leave out that quarter alone, and total assets nobody read are no such change;
what uses the figures of the company itself is missing when its newest report is overdue by law or ended more than 300 days ago, and such a
company does not count in the means, concentrations and ranks of the others (``OF_OTHERS`` do not use its figures);
a year after the end of its quarter an announcement says nothing any more.

The three items of the shares, by the entry of the same section that followed the data audit: ``share_growth_1y`` and ``share_growth_20`` take
the shares at the start of the window from the rows known on the day itself, the one that took effect last by then, so that a change told late
is no issue; a start on a day without a row counts when the stock had one before and has one after it (halted where the two panels meet), unless
its factor changed meanwhile and no record says why; before the first row it is missing. ``issuance_3y`` takes the market value of both days
as the field ``market_cap`` has it: of the last session with a trade, with the shares known on that session.
Known and left: ``sue`` and ``sur`` take the shares of a quarter's end as known when the accounts changed, not on the day itself; the turnover
of an announcement takes the listed shares as known on each of its days, and does not change with what is told afterwards.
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
from quantagent.factors.fields import DECISION, PANELS, SEASONING, panel_rows
from quantagent.factors.formula import PURE

FIGURES = ("revenue", "net_profit_parent", "operating_cash_flow", "total_assets", "equity_parent")
LAGS = 17                                        # the newest quarter and the sixteen before it: X_15 and its opening balance
LONG = 12                                        # quarters of the volatilities
MONTH, YEAR, THREE_YEARS = 20, 250, 750          # sessions
AROUND = (-2, -1, 0, 1)                          # sessions of the return of an announcement; 0 is the first on or after the day it was published
NEAR, EARLIER = (-1, 0, 1), tuple(range(-29, -9))       # those of its turnover, and the month that ends two weeks before
SPLITS_KNOWN = np.datetime64("2011-12-31")       # the end of the first quarter after which every bonus share is in the panels: they begin with 2012
PEERS = 5                                        # stocks with a value that an industry must have


@dataclass(frozen=True)
class Item:
    formula: str
    paper: str
    differs: str = ""                            # what the paper does otherwise


ITEMS: dict[str, Item] = {
    # value
    "ep_ttm": Item("NI_TTM / ME", "HQZ B.2.2.8"),
    "ep_q": Item("NI_0 / ME", "HQZ B.2.2.9; earnings_yield_q of daily_v4"),
    "bp": Item("EQ_0 / ME", "HQZ B.2.2.1"),
    "bp_ia": Item("bp - its mean in the industry", "LWZ 7"),
    "sp_ttm": Item("Rev_TTM / ME", "HQZ B.2.2.15"),
    "sp_q": Item("Rev_0 / ME", "HQZ B.2.2.16"),
    "cfp_ttm": Item("CFO_TTM / ME", "HQZ B.2.2.17"),
    "cfp_q": Item("CFO_0 / ME", "HQZ B.2.2.18"),
    "cfp_ia": Item("cfp_q - its mean in the industry", "LWZ 12"),
    "cfp_ttm_ia": Item("cfp_ttm - its mean in the industry", "GHZ cfp_ia"),
    "assets_to_market": Item("TA_0 / ME", "HQZ B.2.2.6"),
    "market_leverage": Item("(TA_0 - EQ_0) / ME", "HQZ B.2.2.4"),
    # profitability
    "roe_q": Item("NI_0 / EQ_1", "HQZ B.2.1.1"),
    "roe_ttm": Item("NI_TTM / EQ_4", "GHZ roe"),
    "roa_q": Item("NI_0 / TA_1", "HQZ B.2.1.3"),
    "profit_to_liabilities": Item("NI_0 / (TA_0 - EQ_0)", "LWZ 9"),
    "margin_ttm": Item("NI_TTM / Rev_TTM", "HQZ B.2.1.7"),
    "margin_q": Item("NI_0 / Rev_0", "HQZ B.2.1.8"),
    "asset_turnover_ttm": Item("Rev_TTM / TA_4", "HQZ B.2.1.9"),
    "asset_turnover_q": Item("Rev_0 / TA_1", "HQZ B.2.1.10"),
    # growth and surprise
    "sue": Item("(E_0 - E_4) / std(E_k - E_(k+4), k = 0..7), at least 6; E_k = NI_k / shares at the end of quarter k, adjusted for bonus shares since; no quarter that ended before 2011-12-31", "HQZ B.2.1.5", "A shares only"),
    "sur": Item("the same of Rev_k", "HQZ B.2.1.6", "A shares only"),
    "roe_change_4q": Item("NI_0/EQ_1 - NI_4/EQ_5", "HQZ B.2.1.2"),
    "roa_change_4q": Item("NI_0/TA_1 - NI_4/TA_5", "HQZ B.2.1.4"),
    "revenue_growth_q": Item("Rev_0 / Rev_4 - 1", "HQZ B.2.1.25"),
    "revenue_growth_1q": Item("Rev_0 / Rev_1 - 1", "LWZ 77"),
    "revenue_growth_ttm": Item("Rev_TTM / (Rev_4 + .. + Rev_7) - 1", "HQZ B.2.1.24"),
    "revenue_change_q_to_me": Item("(Rev_0 - Rev_1) / ME", "LWZ 73"),
    "earnings_change_q_to_me": Item("(NI_0 - NI_4) / ME", "GHZ sue"),
    "sales_growth_rank": Item("5 R(G_1) + 4 R(G_2) + 3 R(G_3); G_j growth of Rev_TTM j-1 years ago over the year before, R its rank in the universe over their number", "HQZ B.2.2.12", "five years; shortened to three"),
    "increases": Item("number of k = 0, 1, .. before the first with NI_k <= NI_(k+4), at most 8", "LWZ 48"),
    "margin_change_4q": Item("NI_0/Rev_0 - NI_4/Rev_4", "LWZ 19"),
    "margin_change_ia": Item("margin_change_4q - its mean in the industry", "LWZ 20"),
    "asset_turnover_change_4q": Item("Rev_0 / mean(TA_0, TA_1) - Rev_4 / mean(TA_4, TA_5)", "LWZ 13"),
    "asset_turnover_change_ia": Item("asset_turnover_change_4q - its mean in the industry", "LWZ 14"),
    "margin_change_ttm_ia": Item("NI_TTM / Rev_TTM - the same four quarters before; less its mean in the industry", "GHZ chpmia"),
    "asset_turnover_change_ttm_ia": Item("Rev_TTM / mean(TA_0, TA_4) - the same four quarters before; less its mean in the industry", "GHZ chatoia"),
    # investment and financing
    "asset_growth": Item("TA_0 / TA_4 - 1", "HQZ B.2.3.2"),
    "equity_growth": Item("EQ_0 / EQ_4 - 1", "GHZ egr"),
    "equity_growth_q": Item("EQ_0 / EQ_1 - 1", "LWZ 30"),
    "equity_change_to_assets": Item("(EQ_0 - EQ_4) / TA_4", "HQZ B.2.3.16"),
    "liability_growth": Item("(TA_0 - EQ_0) / (TA_4 - EQ_4) - 1", "GHZ lgr"),
    "liability_growth_q": Item("(TA_0 - EQ_0) / (TA_1 - EQ_1) - 1", "LWZ 39"),
    "liability_growth_3y": Item("ln((TA_0 - EQ_0) / (TA_12 - EQ_12))", "HQZ B.2.3.9", "five years; shortened to three"),
    "book_leverage": Item("TA_0 / EQ_0", "HQZ B.2.1.22"),
    "share_growth_1y": Item("ln(shares_t / shares_(t-250)) - sum of ln(1 + bonus and converted shares per share) between", "HQZ B.2.3.7", "A shares only"),
    "share_growth_20": Item("shares_t / (shares_(t-20) x product of (1 + bonus and converted shares per share) between) - 1", "LWZ 15", "does not mention bonus shares"),
    "issuance_3y": Item("ln(ME_t / ME_(t-750)) - ln(adjusted close_t / adjusted close_(t-750))", "HQZ B.2.3.8", "five years; shortened to three"),
    # quality
    "accruals_ttm": Item("(NI_TTM - CFO_TTM) / TA_4", "HQZ B.2.3.12"),
    "absolute_accruals": Item("|accruals_ttm|", "LWZ 1"),
    "percent_accruals": Item("(NI_TTM - CFO_TTM) / |NI_TTM|", "HQZ B.2.3.18"),
    "roa_volatility": Item("std(NI_k / mean(TA_k, TA_(k+1)), k = 0..11), at least 8", "LWZ 70", "sixteen quarters; shortened to twelve"),
    "accrual_volatility": Item("std((NI_k - CFO_k) / TA_(k+1), k = 0..11), at least 8", "LWZ 81", "sixteen quarters; shortened to twelve"),
    "cash_flow_volatility": Item("std(CFO_k / Rev_k, k = 0..11), at least 8", "HQZ B.2.4.19", "sixteen quarters; shortened to twelve"),
    "industry_concentration": Item("sum over the industry of (Rev_TTM / sum of Rev_TTM) squared", "LWZ 33"),
    "industry_concentration_q": Item("the same of Rev_0", "LWZ 33"),
    "sin": Item("1 when the Shenwan class of the company is spirits, beer, wine, another alcoholic drink or gambling, else 0", "GHZ sin", "tobacco too; Shenwan has no class of it"),
    # announcement
    "announcement_return": Item("sum over the sessions -2..+1 around the publication, those with a trade, at least 3, of the return less the one of the universe weighted by market value", "HQZ B.1.3.11"),
    "announcement_turnover": Item("mean turnover of the sessions -1..+1 over that of the sessions with a trade among -29..-10, at least 15, less 1", "GHZ aeavol", "shares traded, not divided by the shares listed"),
    "days_since_report": Item("calendar days since the newest report was published", "daily_v4"),
}
UNITS = dict.fromkeys(ITEMS, PURE)
#: numerators of the items that need the market value of the day
OVER_ME = {"ep_ttm": "net_profit_ttm", "ep_q": "net_profit_q", "bp": "equity", "sp_ttm": "revenue_ttm", "sp_q": "revenue_q", "cfp_ttm": "cash_flow_ttm",
           "cfp_q": "cash_flow_q", "assets_to_market": "assets", "market_leverage": "debt", "revenue_change_q_to_me": "revenue_change",
           "earnings_change_q_to_me": "profit_change"}
#: items less their equally weighted mean over the stocks of the universe in the same Shenwan level-1 industry on that day
IN_INDUSTRY = {"bp_ia": "bp", "cfp_ia": "cfp_q", "cfp_ttm_ia": "cfp_ttm", "margin_change_ia": "margin_change_4q", "margin_change_ttm_ia": "margin_change_ttm",
               "asset_turnover_change_ia": "asset_turnover_change_4q", "asset_turnover_change_ttm_ia": "asset_turnover_change_ttm"}
#: columns of the table that are no items themselves, and the item made of each
STEPS = {IN_INDUSTRY[name]: name for name in ("margin_change_ttm_ia", "asset_turnover_change_ttm_ia")}
YEARLY_GROWTH = ("sales_growth_1", "sales_growth_2", "sales_growth_3")             # all three or none
RANK_WEIGHTS = (5, 4, 3)
#: six-digit classes of alcoholic drinks and gambling (博彩, 461001 of 2021): 白酒 啤酒 其他酒类 葡萄酒 黄酒 of 2014, 白酒 啤酒 其他酒类 of 2021 (SwClassCode_2014.xls, SwClassCode_2021.xls)
SIN_CLASSES = ("340301", "340302", "340303", "340305", "340306", "340501", "340601", "340602", "461001")
FROM_PRICES = ("days_since_report", "issuance_3y", "share_growth_1y", "share_growth_20", "industry_concentration", "industry_concentration_q", "sales_growth_rank", "sin",
               "announcement_return", "announcement_turnover")
AT_EVENTS = tuple(name for name in ITEMS if name not in {*OVER_ME, *FROM_PRICES, *IN_INDUSTRY})
COLUMNS = ["symbol", "available_at", "report_period", "ann_date", "report_available_at", *OVER_ME.values(), *YEARLY_GROWTH, *STEPS, *AT_EVENTS]


#: priced or of the industry: no figure of the company's own reports is in them
OF_OTHERS = ("share_growth_1y", "share_growth_20", "issuance_3y", "industry_concentration", "industry_concentration_q")


def _positive(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.nan)


def _spread(x: np.ndarray, least: int) -> np.ndarray:
    """Standard deviation (n - 1) of the values of each row that are there; missing with fewer than ``least``, or when it is zero."""
    count = np.isfinite(x).sum(axis=1)
    middle = np.nansum(x, axis=1) / np.maximum(count, 1)
    out = np.sqrt(np.nansum((x - middle[:, None]) ** 2, axis=1) / np.maximum(count - 1, 1))
    return np.where((count >= least) & (out > 0), out, np.nan)


def events(reports: pd.DataFrame, readings: pd.DataFrame, shares: pd.DataFrame, splits: pd.DataFrame, per_share_from: np.datetime64 = SPLITS_KNOWN) -> pd.DataFrame:
    """One row per (symbol, session on which its known accounts changed), sorted, with ``COLUMNS``.

    ``reports``   every first publication: symbol, report_period, ann_date, available_at
    ``readings``  the figures of ``FIGURES`` read in these documents, year to date, keyed alike
    ``shares``    the share-capital table; what it says of the end of a quarter is taken as known on the session of the row
    ``splits``    ex-days: symbol, trade_date, ca_share_ratio (bonus and converted shares per share)
    ``per_share_from``  the end of the first quarter whose share count may be used in ``sue`` and ``sur``; not before ``SPLITS_KNOWN``
    ``available_at`` is the session of the change, ``report_available_at`` that from which the newest report was known.
    """
    for frame in (reports, readings):
        if (frame["available_at"] <= frame["ann_date"]).any():
            raise ValueError("a report must count from a session after the day it was published")
        if frame.duplicated(["symbol", "report_period"]).any():
            raise ValueError("one row per company and period")
    if per_share_from < SPLITS_KNOWN:
        raise ValueError("the bonus shares before are not known")
    names = np.sort(reports["symbol"].unique())
    parts = []
    for some in np.array_split(names, max(len(names) // 500, 1)):                      # some companies at a time: the readings of all lags are large
        parts.append(_events(*(f[f["symbol"].isin(some)] for f in (reports, readings, shares, splits)), per_share_from))
    return pd.concat(parts, ignore_index=True)


def _shares_then(shares: pd.DataFrame, splits: pd.DataFrame, symbol: pd.Series, period: np.ndarray, day: np.ndarray, since: np.datetime64 = SPLITS_KNOWN) -> np.ndarray:
    """Shares at the end of a quarter as known on ``day``, over the product of (1 + bonus shares) up to that end: comparable between the quarters of a company.
    Missing for a quarter that ended before ``since``."""
    order = {s: n for n, s in enumerate(np.unique(np.concatenate([symbol, shares["symbol"], splits["symbol"]]).astype(str)))}

    def key(of: pd.Series, when: np.ndarray) -> np.ndarray:
        return of.map(order).to_numpy(dtype=np.int64) * 10 ** 6 + np.asarray(when, dtype="datetime64[D]").astype(np.int64)

    shares = shares[shares["quality_status"].eq("OK") & (shares["total_shares"] > 0)].sort_values(["symbol", "effective_date", "available_at", "notice_date"])
    own, wanted = key(shares["symbol"], shares["effective_date"]), key(symbol, period)
    at = np.searchsorted(own, wanted, side="right") - 1
    known = shares["available_at"].to_numpy()
    while (early := (at >= 0) & (known[at] > day)).any() if len(own) else False:       # not yet published: the record before it
        at = np.where(early, at - 1, at)
    good = (at >= 0) & (own[at] // 10 ** 6 == wanted // 10 ** 6) if len(own) else np.zeros(len(wanted), bool)
    count = np.where(good, shares["total_shares"].to_numpy(dtype=float)[at], np.nan) if len(own) else np.full(len(wanted), np.nan)
    splits = splits.sort_values(["symbol", "trade_date"])
    given = np.concatenate([[0.0], np.cumsum(np.log1p(splits["ca_share_ratio"].to_numpy(dtype=float)))])
    before = np.searchsorted(key(splits["symbol"], splits["trade_date"]), np.stack([wanted, wanted // 10 ** 6 * 10 ** 6 - 10 ** 5]), side="right")
    return np.where(period >= since, count / np.exp(given[before[0]] - given[before[1]]), np.nan)


def _events(reports: pd.DataFrame, readings: pd.DataFrame, shares: pd.DataFrame, splits: pd.DataFrame, per_share_from: np.datetime64) -> pd.DataFrame:
    reports, readings = reports.sort_values(["symbol", "available_at", "report_period"], ignore_index=True), readings.reset_index(drop=True)
    out = reports[["symbol", "available_at", "report_period"]].copy()
    out["report_period"] = out.groupby("symbol", sort=False)["report_period"].cummax()
    out = out.drop_duplicates(["symbol", "available_at"], keep="last", ignore_index=True)
    newest = quarter_number(out["report_period"]).to_numpy()
    day = out["available_at"].to_numpy()

    def place(frame: pd.DataFrame, ago: int) -> np.ndarray:
        """Row of ``frame`` about the quarter ``ago`` before the newest one, -1 when it was not published by that session."""
        at = pd.MultiIndex.from_arrays([frame["symbol"], quarter_number(frame["report_period"])]).get_indexer(
            pd.MultiIndex.from_arrays([out["symbol"], newest - ago]))
        since = np.append(frame["available_at"].to_numpy(dtype="datetime64[ns]"), np.datetime64("NaT"))      # -1 is the last: no such report
        return np.where(since[at] <= day, at, -1)

    at = np.column_stack([place(readings, k) for k in range(LAGS)])
    ytd = {f: np.append(readings[f].to_numpy(dtype=float), np.nan)[at] for f in FIGURES}
    alone = (newest[:, None] - np.arange(LAGS - 1)) % 4 == 0
    ta, eq, book = _positive(ytd["total_assets"]), _positive(ytd["equity_parent"]), ytd["equity_parent"]
    with np.errstate(invalid="ignore"):
        step = ta[:, :-1] / ta[:, 1:]
        of_two = ~alone & ((step >= ASSET_JUMP) | (step <= 1 / ASSET_JUMP))             # perhaps the difference of two companies; False when not known
    ni, rev, cfo = (np.where(of_two, np.nan, np.where(alone, x[:, :-1], x[:, :-1] - x[:, 1:])) for x in (ytd[f] for f in ("net_profit_parent", "revenue", "operating_cash_flow")))

    ends = np.column_stack([(out["report_period"].dt.to_period("Q") - k).dt.end_time.dt.normalize().to_numpy() for k in range(12)])
    per_share = np.column_stack([_shares_then(shares, splits, out["symbol"], ends[:, k], day, per_share_from) for k in range(12)])

    with np.errstate(divide="ignore", invalid="ignore"):
        roa, roe, turns = ni / ta[:, 1:], ni / eq[:, 1:], rev / ta[:, 1:]
        middle = (ta[:, 1:] + ta[:, :-1]) / 2
        margin = ni / _positive(rev)
        year = {name: x[:, :4].sum(axis=1) for name, x in (("ni", ni), ("rev", rev), ("cfo", cfo))}
        accruals = year["ni"] - year["cfo"]
        liabilities = ta - book
        owed = _positive(liabilities)
        yearly_turns, yearly_margin = (np.stack([x[:, 4 * n:4 * n + 4].sum(axis=1) for n in (0, 1)], axis=1) for x in (rev, ni))
        yearly_margin /= _positive(yearly_turns)
        yearly_turns /= (ta[:, [0, 4]] + ta[:, [4, 8]]) / 2
        years = _positive(np.stack([rev[:, 4 * n:4 * n + 4].sum(axis=1) for n in range(4)], axis=1))
        growth = years[:, :3] / years[:, 1:] - 1
        growth[~np.isfinite(growth).all(axis=1)] = np.nan

        def surprise(x: np.ndarray) -> np.ndarray:
            x = x[:, :12] / per_share
            change = x[:, :8] - x[:, 4:]
            return change[:, 0] / _spread(change, 6)

        grew = ni[:, :8] - ni[:, 4:12]
        stop = np.concatenate([~(grew > 0), np.ones((len(grew), 1), bool)], axis=1).argmax(axis=1)      # 8 when all eight grew
        ended = np.where(stop < 8, np.take_along_axis(grew, np.minimum(stop, 7)[:, None], axis=1)[:, 0], 0.0)
        found = {
            "net_profit_ttm": year["ni"], "equity": book[:, 0], "revenue_ttm": year["rev"], "cash_flow_ttm": year["cfo"], "net_profit_q": ni[:, 0],
            "debt": liabilities[:, 0], "revenue_q": rev[:, 0], "cash_flow_q": cfo[:, 0], "assets": ta[:, 0], "revenue_change": rev[:, 0] - rev[:, 1],
            "profit_change": ni[:, 0] - ni[:, 4],
            **dict(zip(YEARLY_GROWTH, growth.T)),
            "roe_q": roe[:, 0], "roe_ttm": year["ni"] / eq[:, 4], "roa_q": roa[:, 0], "profit_to_liabilities": ni[:, 0] / owed[:, 0], "margin_ttm": year["ni"] / _positive(year["rev"]),
            "margin_q": margin[:, 0], "asset_turnover_ttm": year["rev"] / ta[:, 4], "asset_turnover_q": turns[:, 0],
            "sue": surprise(ni), "sur": surprise(rev), "roe_change_4q": roe[:, 0] - roe[:, 4], "roa_change_4q": roa[:, 0] - roa[:, 4],
            "revenue_growth_q": _positive(rev[:, 0]) / _positive(rev[:, 4]) - 1, "revenue_growth_1q": _positive(rev[:, 0]) / _positive(rev[:, 1]) - 1,
            "revenue_growth_ttm": years[:, 0] / years[:, 1] - 1,
            "increases": np.where(np.isfinite(ended), stop, np.nan), "margin_change_4q": margin[:, 0] - margin[:, 4],
            "margin_change_ttm": yearly_margin[:, 0] - yearly_margin[:, 1], "asset_turnover_change_ttm": yearly_turns[:, 0] - yearly_turns[:, 1],
            "asset_turnover_change_4q": (rev / middle)[:, 0] - (rev / middle)[:, 4],
            "asset_growth": ta[:, 0] / ta[:, 4] - 1, "equity_growth": eq[:, 0] / eq[:, 4] - 1, "equity_growth_q": eq[:, 0] / eq[:, 1] - 1,
            "equity_change_to_assets": (book[:, 0] - book[:, 4]) / ta[:, 4], "liability_growth": owed[:, 0] / owed[:, 4] - 1,
            "liability_growth_q": owed[:, 0] / owed[:, 1] - 1, "liability_growth_3y": np.log(owed[:, 0] / owed[:, 12]), "book_leverage": ta[:, 0] / eq[:, 0],
            "accruals_ttm": accruals / ta[:, 4], "absolute_accruals": np.abs(accruals / ta[:, 4]), "percent_accruals": accruals / _positive(np.abs(year["ni"])),
            "roa_volatility": _spread((ni / middle)[:, :LONG], 8), "accrual_volatility": _spread(((ni - cfo) / ta[:, 1:])[:, :LONG], 8), "cash_flow_volatility": _spread((cfo / _positive(rev))[:, :LONG], 8)}
    for name, x in found.items():
        out[name] = x
    now = place(reports, 0)
    out["ann_date"], out["report_available_at"] = (reports[c].to_numpy()[now] for c in ("ann_date", "available_at"))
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
    sin: np.ndarray                              # 1 or 0 by the six-digit Shenwan class of the day, -1 when unknown
    recorded: np.ndarray                         # the panel has a dividend or bonus shares of the day, which explain a change of the factor
    counts: pd.DataFrame                         # the usable rows of the share table: symbol, effective_date, available_at, notice_date, total_shares

    def until(self, day: pd.Timestamp) -> Prices:
        n = int(self.sessions.searchsorted(day, side="right"))
        grids = ("close", "factor", "turnover", "total_shares", "traded", "universe", "split", "industry", "sin", "recorded")
        return Prices(self.symbols, self.sessions[:n], *(getattr(self, f)[:, :n] for f in grids), self.counts[self.counts["available_at"] <= day + DECISION])


_PANEL = ["symbol", "trade_date", "close", "volume", "adjust_factor", "is_st", "is_suspended", "suspension_status", "delisting_writeoff", "buy_excluded", "ca_share_ratio", "ca_basis"]


RECORDED = "corporate_action"
COUNTED = ["symbol", "effective_date", "available_at", "notice_date", "total_shares"]


def industries(membership: pd.DataFrame, sessions: pd.DatetimeIndex, symbols: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """``Prices.industry`` and ``Prices.sin``."""
    codes, classes = industry_codes(membership.assign(industry=membership["industry_code"]), sessions, symbols)
    sinful = np.append(np.isin(classes, SIN_CLASSES), False).astype(np.int8)
    return industry_codes(membership, sessions, symbols)[0].T.copy(), np.where(codes >= 0, sinful[codes], np.int8(-1)).T.copy()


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
            "split": np.log1p(grid(part["ca_share_ratio"].fillna(0), 0.0)), "recorded": grid(part["ca_basis"].eq(RECORDED), False, bool)}))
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

    v = {name: joined(name) for name in ("close", "factor", "turnover", "traded", "universe", "split", "recorded")}
    np.cumsum(v["split"], axis=1, out=v["split"])
    with np.errstate(divide="ignore", invalid="ignore"):
        v["turnover"] /= shares_asof(shares, sessions, symbols, "listed_a_shares").T
    since = listed.reindex(symbols)
    age = calendar.get_indexer(sessions) - calendar.searchsorted(since.to_numpy(dtype="datetime64[ns]"))[:, None]
    v["universe"] &= (age >= SEASONING) & since.notna().to_numpy()[:, None]
    usable = shares.loc[shares["quality_status"].eq("OK") & (shares["total_shares"] > 0), COUNTED]
    return Prices(symbols, sessions, counts=usable, total_shares=shares_asof(shares, sessions, symbols, "total_shares").T,
                  **dict(zip(("industry", "sin"), industries(membership, sessions, symbols))), **v)


def shares_before(p: Prices, sessions: int) -> np.ndarray:
    """The shares so many sessions before each day, by the rows known on the day itself: the one that took effect last by then. Rows are laid over
    each other in the order in which they took effect, each from the first day on which it is known and its effect is that long ago."""
    c = p.counts
    c = c[c["symbol"].isin(p.symbols)].sort_values(["effective_date", "available_at", "notice_date"], kind="stable")
    since = np.maximum(p.sessions.searchsorted(c["available_at"]), p.sessions.searchsorted(c["effective_date"]) + sessions)
    out = np.full(p.close.shape, np.nan)
    for i, j, count in zip(p.symbols.get_indexer(c["symbol"]), since, c["total_shares"].to_numpy(dtype=float)):
        out[i, j:] = count
    return out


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

    def _issuance(self) -> np.ndarray:
        """The price drops out of the two logarithms: what remains is the growth of the shares beyond that of the adjustment factor. Both are of the
        last session with a trade, as the market value is; without a row on the day itself there is none."""
        p, out = self.prices, np.full(self.shape, np.nan)
        last = np.maximum.accumulate(np.where(p.traded, np.arange(self.shape[1], dtype=np.int32), -1), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.take_along_axis(np.log(np.where(p.close > 0, p.total_shares / p.factor, np.nan)), np.maximum(last, 0), axis=1)
        size[(last < 0) | np.isnan(p.close)] = np.nan
        out[:, THREE_YEARS:] = size[:, THREE_YEARS:] - size[:, :-THREE_YEARS]
        return out

    def _share_growth(self, sessions: int) -> np.ndarray:
        """Logarithm of the shares issued or bought back: without those given to every holder, which are in the table on their ex-day."""
        p, out = self.prices, np.full(self.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.log(np.where(p.close > 0, p.total_shares, np.nan)) - p.split
            before = np.log(shares_before(self.prices, sessions)[:, sessions:]) - p.split[:, :-sessions]
        out[:, sessions:] = np.where(((p.close > 0) | self.between_rows())[:, :-sessions], size[:, sessions:] - before, np.nan)
        return out

    def between_rows(self) -> np.ndarray:
        """Days without a row between two rows of a stock: it was halted where the two panels meet. Not when its factor is another after them and the
        panel has no record of the day that says why: then nobody knows whether bonus shares were given."""
        p = self.prices
        there = np.isfinite(p.close)
        out = np.zeros(self.shape, bool)
        for i, j in zip(*np.nonzero(there[:, 1:] & ~there[:, :-1] & np.logical_or.accumulate(there, axis=1)[:, :-1])):
            last = int(np.flatnonzero(there[i, :j + 1])[-1])                             # the row before the days, and j + 1 the one after them
            out[i, last + 1:j + 1] = p.recorded[i, j + 1] or abs(p.factor[i, j + 1] / p.factor[i, last] - 1) <= 1e-9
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
                out[there, j] = sum(w * rankdata(of[there, j]) / there.sum() for w, of in zip(RANK_WEIGHTS, x))
        return out

    def _announcement(self, returns: bool) -> np.ndarray:
        """Of the newest report whose session +1 is over; missing a year after the end of its quarter."""
        p, t = self.prices, self.table
        zero, row = p.sessions.searchsorted(t["ann_date"]), self.row                   # of the newest report, also where an older one or a reading came later
        inside = (zero + AROUND[-1] < self.shape[1]) & (t["ann_date"].to_numpy() >= p.sessions.to_numpy()[0])
        value, r, s = np.full(len(zero), np.nan), row[inside][:, None], zero[inside][:, None]

        def around(x: np.ndarray, days: tuple[int, ...]) -> np.ndarray:
            return np.where(s + np.array(days) >= 0, x[r, np.maximum(s + np.array(days), 0)], np.nan if x.dtype == float else False)

        with np.errstate(divide="ignore", invalid="ignore"):
            if returns:
                there = around(p.traded, AROUND)
                x = np.where(there.sum(axis=1) >= 3, np.where(there, around(self._returns(), AROUND), 0).sum(axis=1), np.nan)
            else:
                there = around(p.traded, EARLIER)
                base = np.where(there, around(p.turnover, EARLIER), 0).sum(axis=1) / there.sum(axis=1)
                x = around(p.turnover, NEAR).mean(axis=1) / _positive(base) - 1
                x = np.where(around(p.traded, NEAR).all(axis=1) & (there.sum(axis=1) >= 15), x, np.nan)
        value[inside] = x
        known = self._carried(zero + AROUND[-1], np.arange(len(zero)), row)
        if not len(value):
            return np.full(self.shape, np.nan)
        year = (t["report_period"] + pd.DateOffset(months=12)).to_numpy()
        return np.where((known >= 0) & (year[known] >= p.sessions.to_numpy()), value[known], np.nan)

    def _returns(self) -> np.ndarray:
        """The return of each stock on the adjusted close (0 on a day without a trade) less that of the universe, weighted by the market value of the session before
        (that of the last session with a trade, as in the field ``market_cap``)."""
        p = self.prices
        last = np.maximum.accumulate(np.where(p.traded, np.arange(self.shape[1], dtype=np.int32), 0), axis=1)
        close = np.take_along_axis(np.where(p.traded, p.close * p.factor, np.nan), last, axis=1)
        out = np.full(self.shape, np.nan)
        out[:, 1:] = np.where(np.isfinite(p.close[:, 1:]) & np.isfinite(p.close[:, :-1]), close[:, 1:] / close[:, :-1] - 1, np.nan)
        weight = np.zeros(self.shape)
        weight[:, 1:] = np.nan_to_num(np.take_along_axis(np.where(p.traded, p.close * p.total_shares, np.nan), last, axis=1)[:, :-1])
        weight[~(p.universe & np.isfinite(out))] = 0
        return out - (weight * np.nan_to_num(out)).sum(axis=0) / _positive(weight.sum(axis=0))

    def item(self, name: str) -> np.ndarray:
        return self._item(name).astype(np.float32)

    def _item(self, name: str) -> np.ndarray:
        p = self.prices
        with np.errstate(divide="ignore", invalid="ignore"):
            if name == "days_since_report":
                published = self.table["ann_date"].to_numpy()
                x = (p.sessions.to_numpy()[None] - published[self.at]) / np.timedelta64(1, "D")
                return np.where((self.at >= 0) & np.isfinite(p.close), x, np.nan)
            if name == "sin":
                return np.where((p.sin >= 0) & np.isfinite(p.close), p.sin, np.nan)
            if name in ("announcement_return", "announcement_turnover"):
                return np.where(np.isfinite(p.close), self._announcement(name == "announcement_return"), np.nan)
            if name in OVER_ME:
                x = self._of_event(OVER_ME[name]) / _positive(p.close * p.total_shares)
            elif name in AT_EVENTS or name in STEPS:
                x = self._of_event(name)
            elif name == "issuance_3y":
                x = self._issuance()
            elif name == "share_growth_1y":
                x = self._share_growth(YEAR)
            elif name == "share_growth_20":
                x = np.expm1(self._share_growth(MONTH))
            elif name in IN_INDUSTRY:
                x = self._item(IN_INDUSTRY[name])
                x -= self._of_industry(x, "mean")
            elif name == "sales_growth_rank":
                x = self._growth_rank()
            else:
                x = self._of_industry(self._of_event({"industry_concentration": "revenue_ttm", "industry_concentration_q": "revenue_q"}[name]), "concentration")
        return np.where((name in OF_OTHERS or self.current) & np.isfinite(p.close), x, np.nan)


def read_splits(data: Path, last: pd.Timestamp = LAST_DAY) -> pd.DataFrame:
    """The ex-days with bonus or converted shares, up to ``last``."""
    parts, starts = [], [*PANELS, str((pd.Timestamp(last) + pd.Timedelta(days=1)).date())]
    for start, stop, panel in zip(starts, starts[1:], PANELS.values()):
        parts.append(pd.read_parquet(data / panel, columns=["symbol", "trade_date", "ca_share_ratio"],
                                     filters=[("ca_share_ratio", ">", 0), ("trade_date", ">=", pd.Timestamp(start)), ("trade_date", "<", pd.Timestamp(stop))]))
    return pd.concat(parts, ignore_index=True)


def members_known(membership: pd.DataFrame, day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """The memberships in force and known by 22:00 of a day. One that ended is still open here when the one that takes over on the next session is
    not known yet: that it ended is known with its successor (``industry_codes``). An end without one, or before a gap, is known when it comes."""
    since = membership[["start_date", "available_at"]].max(axis=1)
    rows, later = membership[since <= day + DECISION], membership[since > day + DECISION]
    following = rows["symbol"].map(later.groupby("symbol")["start_date"].min())
    taken_over = following.notna().to_numpy() & (sessions.searchsorted(following) <= sessions.searchsorted(rows["end_date"], side="right"))
    return rows.assign(end_date=rows["end_date"].where((rows["end_date"] <= day).to_numpy() & ~taken_over))


def read_prices(data: Path, last: pd.Timestamp = LAST_DAY) -> Prices:
    """The certified panels from 2012 to ``last``, a year at a time, with the shares and the industries known at 22:00 of that day."""
    pit, last = data / "u0/pit", min(pd.Timestamp(last), LAST_DAY)
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    days = pd.read_parquet(pit / "trading_calendar.parquet", columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    parts = (panel_rows(data, str(max(FIRST_DAY, pd.Timestamp(year, 1, 1)).date()), str(min(last, pd.Timestamp(year, 12, 31)).date()), _PANEL)
             for year in range(FIRST_DAY.year, last.year + 1))
    calendar = pd.DatetimeIndex(days).sort_values().unique()
    shares = pd.read_parquet(pit / "share_capital/share_capital.parquet", filters=[("available_at", "<=", last + DECISION)])
    return prices(parts, shares, members_known(pd.read_parquet(pit / "industry_sw/industry_sw.parquet"), last, calendar),
                  pd.to_datetime(master.set_index("symbol")["listing_date"]), calendar)


FOLDER = "u0/fundamentals/company_items_v1/r8"   # under runtime/data
SHA256 = "96488a6db544989bac13476f8dadfde558eb90c62d7eb819845b1314b0f9865c"                         # of company_events.parquet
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


__all__ = ["AT_EVENTS", "COLUMNS", "Daily", "FIGURES", "FOLDER", "IN_INDUSTRY", "ITEMS", "Item", "OVER_ME", "Prices", "SHA256", "STEPS", "UNITS", "events", "industries", "load", "members_known", "prices", "read_prices", "read_splits"]
