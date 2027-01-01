"""The company characteristics: against a second, plain program, against figures printed in filings, and against planted faults."""
from __future__ import annotations

import bisect
import dataclasses
import functools
import math
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import check_window
from quantagent.factors import company_items as ci
from scripts import u0_company_items as script
from quantagent.factors import fields
from quantagent.factors.company_fields import LAST_DAY
from quantagent.factors import company_fields
from quantagent.research import older_reports_check as check

NONE = float("nan")


# -- the plain program: one company, one day, no arrays -------------------------------

class Company:
    """What is known of one company, as dictionaries. ``market``: {day: return of the universe weighted by market value}."""

    def __init__(self, reports, readings, shares, days, close, factor, turnover, traded, market, split, recorded, membership, per_share_from=pd.Timestamp("2011-12-31")):
        self.per_share_from = per_share_from
        self.reports = [] if reports is None else [(r.report_period, r.ann_date, r.available_at) for r in reports.itertuples()]
        self.figures = {} if readings is None else {(r.report_period, f): (float(getattr(r, f)), r.available_at) for r in readings.itertuples() for f in ci.FIGURES}
        self.by_month = {(period.year, period.month, f): x for (period, f), x in self.figures.items()}
        self.shares = [] if shares is None else [(r.available_at, r.effective_date, r.notice_date, r.total_shares) for r in shares.itertuples()
                                                 if r.quality_status == "OK" and r.total_shares > 0]
        self.days, self.close, self.factor, self.turnover, self.traded, self.market = days, close, factor, turnover, traded, market
        self.split, self.recorded = split, recorded
        self.industries = [] if membership is None else sorted((r.start_date, r.end_date, r.available_at, r.industry, r.industry_code)
                                                                       for r in membership.itertuples())


def back(period: pd.Timestamp, quarters: int) -> pd.Timestamp:
    months = period.year * 12 + period.month - 1 - 3 * quarters
    return pd.Timestamp(months // 12, months % 12 + 1, 1) + pd.offsets.MonthEnd(0)


def due(day: pd.Timestamp) -> pd.Timestamp:
    """End of the newest period whose report the law wants before this day."""
    if day > pd.Timestamp(day.year, 10, 31):
        return pd.Timestamp(day.year, 9, 30)
    if day > pd.Timestamp(day.year, 8, 31):
        return pd.Timestamp(day.year, 6, 30)
    if day > pd.Timestamp(day.year, 4, 30):
        return pd.Timestamp(day.year, 3, 31)
    return pd.Timestamp(day.year - 1, 9, 30)


def industry_on(c: Company, day: pd.Timestamp, what: int = 3) -> str | None:
    """The newest membership that is in force and known. One that ended stays until an adjoining one is known. ``what``: 3 the industry, 4 the class."""
    known = [n for n, r in enumerate(c.industries) if max(r[0], r[2]) <= day]
    if not known:
        return None
    n = known[-1]
    end = c.industries[n][1]
    if pd.isna(end) or end >= day:
        return c.industries[n][what]
    return c.industries[n][what] if n + 1 < len(c.industries) and not any(end < d < c.industries[n + 1][0] for d in c.days) else None


def with_industry(own: dict[str, float], peers: list[dict[str, float]]) -> dict[str, float]:
    """``peers``: what ``plain`` says of every stock of the universe in the industry on that day, the company among them when it is there."""
    def there(name: str) -> list[float]: return [x[name] for x in peers if not math.isnan(x[name])]
    for name, base in (("bp_ia", "bp"), ("cfp_ia", "cfp_q"), ("cfp_ttm_ia", "cfp_ttm"), ("margin_change_ia", "margin_change_4q"), ("margin_change_ttm_ia", "margin_change_ttm"),
                       ("asset_turnover_change_ia", "asset_turnover_change_4q"), ("asset_turnover_change_ttm_ia", "asset_turnover_change_ttm")):
        own[name] = own[base] - mean(there(base)) if len(there(base)) >= 5 else NONE
    for name, base in (("industry_concentration", "sales"), ("industry_concentration_q", "sales_q")):
        sales = [x for x in there(base) if x > 0]
        own[name] = sum((x / sum(sales)) ** 2 for x in sales) if own["priced"] and len(sales) >= 5 else NONE
    return own


def two_companies(before: float, after: float) -> bool:
    """Total assets of the end of a quarter at least twice, or at most half, those of the quarter before; not when one of them is not known."""
    return before > 0 and after > 0 and (after >= 2 * before or after <= before / 2)


def yearly_growth(c: Company, day: pd.Timestamp) -> tuple[float, float, float] | None:
    """Growth of the revenue of four quarters over the four before them: now, a year ago and two years ago; None when any of it is not there."""
    known = [r[0] for r in c.reports if r[2] <= day]
    if not known or (day - max(known)).days > 300 or max(known) < due(day):
        return None
    year, month = max(known).year, max(known).month
    calendar = []                                # the newest seventeen quarter ends
    while len(calendar) < 17:
        calendar.append((year, month))
        year, month = (year, month - 3) if month > 3 else (year - 1, 12)

    def figure(name: str, when: tuple[int, int]) -> float:
        value, since = c.by_month.get((*when, name), (NONE, day))
        return value if since <= day else NONE

    assets = [figure("total_assets", when) for when in calendar]
    sales = [figure("revenue", when) - (0 if when[1] == 3 else figure("revenue", (when[0], when[1] - 3))) for when in calendar[:16]]
    for n, when in enumerate(calendar[:16]):
        if when[1] != 3 and two_companies(assets[n + 1], assets[n]):
            return None
    years = [sum(sales[4 * n:4 * n + 4]) for n in range(4)]
    return (years[0] / years[1] - 1, years[1] / years[2] - 1, years[2] / years[3] - 1) if all(y > 0 for y in years) else None


def with_growth_rank(own: dict[str, float], growth: tuple | None, universe: list[tuple | None]) -> dict[str, float]:
    """``universe``: ``yearly_growth`` of every stock of the universe on that day; ``growth`` is None for a stock outside it."""
    three = [g for g in universe if g is not None]
    if growth is None:
        return own
    own["sales_growth_rank"] = 0.0
    for n, weight in enumerate((5, 4, 3)):
        below, same = sum(g[n] < growth[n] for g in three), sum(g[n] == growth[n] for g in three)
        own["sales_growth_rank"] += weight * (below + (same + 1) / 2) / len(three)
    return own


def over(a: float, b: float) -> float:
    return a / b if b > 0 else NONE


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def plain(c: Company, day: pd.Timestamp) -> dict[str, float]:
    out = dict.fromkeys([*ci.ITEMS, "margin_change_ttm", "asset_turnover_change_ttm", "sales", "sales_q"], NONE) | {"priced": False}
    j = c.days.index(day)
    known = [r for r in c.reports if r[2] <= day]
    if math.isnan(c.close[j]):
        return out
    out |= {"priced": True} | issued(c, j)
    its_class = industry_on(c, day, 4)
    if its_class is not None:
        out["sin"] = float(its_class in ("340301", "340302", "340303", "340305", "340306", "340501", "340601", "340602", "461001"))
    if not known:
        return out
    newest, published, _ = max(known)
    out["days_since_report"] = float((day - published).days)
    out |= announced(c, j, known)
    if (day - newest).days > 300 or newest < due(day):
        return out

    def figure(name: str, k: int) -> float:
        value, since = c.figures.get((back(newest, k), name), (NONE, day))
        return value if since <= day else NONE

    def single(name: str, k: int) -> float:
        """The first quarter as it is printed; any other is a difference, which says nothing when it may be that of two companies."""
        if back(newest, k).month == 3:
            return figure(name, k)
        return NONE if two_companies(ta(k + 1), ta(k)) else figure(name, k) - figure(name, k + 1)

    def ni(k): return single("net_profit_parent", k)
    def rev(k): return single("revenue", k)
    def cfo(k): return single("operating_cash_flow", k)
    def ta(k): return figure("total_assets", k) if figure("total_assets", k) > 0 else NONE
    def eq(k): return figure("equity_parent", k)

    def ttm(x) -> float: return x(0) + x(1) + x(2) + x(3)
    def tl(k): return ta(k) - eq(k)

    me = c.close[j] * shares_on(c, day)
    changed = max(r[2] for r in known)           # the session on which the known accounts changed last

    def shares_of(k: int) -> float:
        """At the end of quarter k, as known on ``changed``, times the bonus shares of the ex-days between that end and today."""
        end = back(newest, k)
        if end < c.per_share_from:
            return NONE
        seen = [s for s in c.shares if s[0] <= changed and s[1] <= end]
        so_far = c.split[:min(bisect.bisect_right(c.days, end), j + 1)]
        return max(seen, key=lambda s: (s[1], s[0], s[2]))[3] * math.exp(c.split[j] - (so_far[-1] if len(so_far) else 0.0)) if seen else NONE

    out |= {"bp": over(eq(0), me), "ep_q": over(ni(0), me), "sp_q": over(rev(0), me), "sales_q": rev(0), "cfp_q": over(cfo(0), me), "assets_to_market": over(ta(0), me),
            "market_leverage": over(tl(0), me), "roe_q": over(ni(0), eq(1)), "roa_q": over(ni(0), ta(1)), "profit_to_liabilities": over(ni(0), tl(0)),
            "margin_q": over(ni(0), rev(0)), "asset_turnover_q": over(rev(0), ta(1)), "book_leverage": over(ta(0), eq(0)),
            "equity_growth_q": over(eq(0), eq(1)) - 1 if eq(0) > 0 else NONE, "liability_growth_q": over(tl(0), tl(1)) - 1 if tl(0) > 0 else NONE}
    out |= {"revenue_change_q_to_me": over(rev(0) - rev(1), me), "revenue_growth_1q": over(rev(0), rev(1)) - 1 if rev(0) > 0 else NONE}
    cash = ttm(ni) - ttm(cfo)
    out |= {"ep_ttm": over(ttm(ni), me), "sp_ttm": over(ttm(rev), me), "cfp_ttm": over(ttm(cfo), me), "roe_ttm": over(ttm(ni), eq(4)), "margin_ttm": over(ttm(ni), ttm(rev)), "sales": ttm(rev),
            "asset_turnover_ttm": over(ttm(rev), ta(4)), "accruals_ttm": over(cash, ta(4)), "absolute_accruals": abs(over(cash, ta(4))),
            "percent_accruals": over(cash, abs(ttm(ni))), "asset_growth": over(ta(0), ta(4)) - 1, "equity_change_to_assets": over(eq(0) - eq(4), ta(4)),
            "equity_growth": over(eq(0), eq(4)) - 1 if eq(0) > 0 else NONE, "liability_growth": over(tl(0), tl(4)) - 1 if tl(0) > 0 else NONE}
    out |= {"earnings_change_q_to_me": over(ni(0) - ni(4), me), "roe_change_4q": over(ni(0), eq(1)) - over(ni(4), eq(5)), "roa_change_4q": over(ni(0), ta(1)) - over(ni(4), ta(5)),
            "revenue_growth_q": over(rev(0), rev(4)) - 1 if rev(0) > 0 else NONE, "margin_change_4q": over(ni(0), rev(0)) - over(ni(4), rev(4)),
            "asset_turnover_change_4q": over(rev(0), mean([ta(0), ta(1)])) - over(rev(4), mean([ta(4), ta(5)]))}
    sales, profit = (sum(x(k) for k in range(4, 8)) for x in (rev, ni))
    out |= {"margin_change_ttm": over(ttm(ni), ttm(rev)) - over(profit, sales),
            "asset_turnover_change_ttm": over(ttm(rev), mean([ta(0), ta(4)])) - over(sales, mean([ta(4), ta(8)]))}
    if ttm(rev) > 0:
        out["revenue_growth_ttm"] = over(ttm(rev), sales) - 1
    if tl(0) > 0 and tl(12) > 0:
        out["liability_growth_3y"] = math.log(tl(0)) - math.log(tl(12))

    for name, x in (("sue", ni), ("sur", rev)):
        changes = [over(x(k), shares_of(k)) - over(x(k + 4), shares_of(k + 4)) for k in range(8)]
        there = [d for d in changes if not math.isnan(d)]
        if len(there) >= 6 and not math.isnan(changes[0]) and statistics.stdev(there) > 0:
            out[name] = changes[0] / statistics.stdev(there)
    for name, a, b in (("roa_volatility", ni, lambda k: mean([ta(k), ta(k + 1)])), ("accrual_volatility", lambda k: ni(k) - cfo(k), lambda k: ta(k + 1)),
                       ("cash_flow_volatility", cfo, rev)):
        there = [r for r in (over(a(k), b(k)) for k in range(12)) if not math.isnan(r)]
        if len(there) >= 8 and statistics.stdev(there) > 0:
            out[name] = statistics.stdev(there)
    count = 0
    while count < 8 and ni(count) > ni(count + 4):
        count += 1
    if count == 8 or ni(count) <= ni(count + 4):
        out["increases"] = float(count)
    return out


def shares_on(c: Company, when: pd.Timestamp) -> float:
    seen = [s for s in c.shares if s[0] <= when]
    return max(seen, key=lambda s: (s[1], s[0], s[2]))[3] if seen else NONE


def issued(c: Company, j: int) -> dict[str, float]:
    """The three items of the shares; no report is asked."""
    def traded_last(i: int) -> int | None:       # the session whose close and shares make the field market_cap of session i
        return None if math.isnan(c.close[i]) else next((k for k in range(i, -1, -1) if c.traded[k]), None)

    def in_force(then: pd.Timestamp) -> float:   # N of an earlier day: of the rows known today, the one with the latest effective date up to it
        rows = [s for s in c.shares if s[0] <= c.days[j] and s[1] <= then]
        return max(rows, key=lambda s: (s[1], s[0], s[2]))[3] if rows else NONE

    def countable(i: int) -> bool:
        """A day with a row; or one in a halt that began and ended with a row, when a change of the factor in it is on record."""
        if not math.isnan(c.close[i]):
            return True
        earlier, later = [k for k in range(i) if not math.isnan(c.close[k])], [k for k in range(i, j + 1) if not math.isnan(c.close[k])]
        return bool(earlier) and (bool(c.recorded[later[0]]) or math.isclose(c.factor[later[0]], c.factor[earlier[-1]], rel_tol=1e-9))

    out = {}
    then, now = (traded_last(j - 750) if j >= 750 else None), traded_last(j)
    if then is not None and now is not None:
        size, price = ([x(k) for k in (now, then)] for x in (lambda k: c.close[k] * shares_on(c, c.days[k]), lambda k: c.close[k] * c.factor[k]))
        if min(size) > 0:
            out["issuance_3y"] = math.log(size[0] / size[1]) - math.log(price[0] / price[1])
    for name, sessions in (("share_growth_1y", 250), ("share_growth_20", 20)):
        if j >= sessions and countable(j - sessions):
            given = sum(c.split[i] - c.split[i - 1] for i in range(j - sessions + 1, j + 1))               # bonus shares of the ex-days since
            out[name] = math.log(over(in_force(c.days[j]), in_force(c.days[j - sessions]))) - given
    if "share_growth_20" in out:
        out["share_growth_20"] = math.exp(out["share_growth_20"]) - 1
    return out


def announced(c: Company, j: int, known: list[tuple]) -> dict[str, float]:
    """The two items of the newest report of which the session after its announcement is over on the evening of session j."""
    newest_ones = [r for r in known if all(o[0] <= r[0] for o in known if o[2] <= r[2])]                # was the newest on the session it became known
    done = []
    for period, published, _ in newest_ones:
        zero = next((i for i, d in enumerate(c.days) if d >= published), None)
        if zero is not None and published >= c.days[0] and zero + 1 <= j:
            done.append((zero, period))
    if not done:
        return {}
    zero, period = max(done, key=lambda x: (x[1]))
    if c.days[j] > period + pd.DateOffset(months=12):
        return {}

    def adjusted(i: int) -> float:               # the last close at which it traded
        while i >= 0 and not c.traded[i]:
            i -= 1
        return c.close[i] * c.factor[i] if i >= 0 else NONE

    out, days = {}, [i for i in range(zero - 2, zero + 2) if i >= 0 and c.traded[i]]
    if len(days) >= 3 and days[0] >= 1 and not any(math.isnan(c.close[i - 1]) for i in days):
        out["announcement_return"] = sum(adjusted(i) / adjusted(i - 1) - 1 - c.market[c.days[i]] for i in days)
    month = [c.turnover[i] for i in range(max(zero - 29, 0), max(zero - 9, 0)) if c.traded[i]]
    if len(month) >= 15 and all(c.traded[i] for i in range(zero - 1, zero + 2)):
        out["announcement_turnover"] = over(mean(c.turnover[i] for i in range(zero - 1, zero + 2)), mean(month)) - 1
    return out


# -- made-up companies --------------------------------------------------------------------

SESSIONS = pd.bdate_range("2016-01-04", "2020-06-30")
CALENDAR = pd.bdate_range("2013-01-01", "2020-12-31")


def _reports(symbol: str, rng, first="2013-12-31", last="2020-03-31") -> pd.DataFrame:
    ends = pd.date_range(first, last, freq="QE")
    ann = [e + pd.Timedelta(days=int(rng.integers(20, 119 if e.month == 12 else 30))) for e in ends]
    f = pd.DataFrame({"symbol": symbol, "report_period": ends, "ann_date": ann})
    return f.assign(available_at=CALENDAR[CALENDAR.searchsorted(f["ann_date"], side="right")])


def _world(seed=5, missing=0.0):
    """Ten companies: a plain one, one with unread figures, one with two jumps of its assets, one that reports late, one often halted, a young one,
    one that changes its industry, three more plain ones."""
    rng, frames = np.random.default_rng(seed), []
    names = ["000001.SZ", "000002.SZ", "000003.SZ", "600004.SH", "600005.SH", "600006.SH", "600007.SH", "600008.SH", "600009.SH", "600010.SH"]
    for n, symbol in enumerate(names):
        f = _reports(symbol, rng, first="2018-03-31" if n == 5 else "2013-12-31")
        size, month = len(f), f["report_period"].dt.month
        f["total_assets"] = 1000 * np.exp(np.cumsum(rng.normal(0.02, 0.05, size)))
        f["equity_parent"] = f["total_assets"] * rng.uniform(0.2, 0.6, size)
        for name, level in (("revenue", 200), ("net_profit_parent", 5), ("operating_cash_flow", 5)):
            single = pd.Series(rng.normal(level * (1 + 0.1 * np.arange(size) if n == 0 else 1), level if level < 100 else 30, size))
            f[name] = single.groupby((month.eq(3)).cumsum()).cumsum()
        if n == 1:
            for name in ci.FIGURES:
                f.loc[rng.random(size) < 0.06, name] = np.nan
            f.loc[f.index[-9], "equity_parent"] = -50.0
        if n == 2:
            f["total_assets"] *= np.where(f["report_period"] >= "2017-06-30", 2.6, 1) * np.where(f["report_period"] >= "2019-12-31", 0.4, 1)
        if n == 7:
            f["total_assets"] *= np.where(f["report_period"] >= "2018-03-31", 2.3, 1)                          # in a first quarter
        if n == 3:
            late = f["report_period"].isin(pd.to_datetime(["2017-12-31", "2018-09-30"]))                     # after the report of the next quarter
            f.loc[late, "ann_date"] += pd.Timedelta(days=100)
            f["available_at"] = CALENDAR[CALENDAR.searchsorted(f["ann_date"], side="right")]
            f = f[~f["report_period"].isin(pd.to_datetime(["2019-06-30", "2019-09-30"]))]
        frames.append(f)
    readings = pd.concat(frames, ignore_index=True)
    reports = readings[["symbol", "report_period", "ann_date", "available_at"]].copy()
    readings = readings[rng.random(len(readings)) > 0.01]
    panel, shares = [], []
    for n, symbol in enumerate(names):
        days = SESSIONS[600:] if n == 5 else SESSIONS
        close = np.round(10 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days)))), 2)
        volume = rng.uniform(1e4, 1e6, len(days))
        for start in rng.integers(0, len(days) - 30, 25 if n == 4 else 1):
            volume[start:start + int(rng.integers(1, 25))] = 0
        for i in np.nonzero(volume == 0)[0]:     # a halted stock keeps its close
            close[i] = close[i - 1] if i else close[i]
        cuts = np.sort(rng.integers(50, len(days) - 50, 3))
        factor = np.cumprod(np.where(np.isin(np.arange(len(days)), cuts), 1.1, 1.0))
        panel.append(pd.DataFrame({"symbol": symbol, "trade_date": days, "close": close, "volume": volume, "adjust_factor": factor, "is_st": False,
                                   "is_suspended": volume == 0, "suspension_status": np.where(volume == 0, "SUSPENDED", "TRADING"), "delisting_writeoff": False,
                                   "buy_excluded": False, "ca_share_ratio": np.where(np.isin(np.arange(len(days)), cuts), 0.1, 0.0),
                                   "ca_basis": np.where(np.isin(np.arange(len(days)), cuts), "corporate_action", "")}))
        when = [pd.Timestamp("2013-06-03") if n != 5 else days[0] - pd.Timedelta(days=30), *(days[c] for c in cuts)]
        shares.append(pd.DataFrame({"symbol": symbol, "effective_date": when, "notice_date": when, "available_at": when, "quality_status": "OK",
                                    "total_shares": 1e8 * np.cumprod([1, 1.1, 1.25, 1.1]), "listed_a_shares": 5e7 * np.cumprod([1, 1.1, 1.25, 1.1])}))
    panel = pd.concat(panel, ignore_index=True)
    panel.loc[panel["symbol"].eq("600005.SH") & panel["trade_date"].eq(SESSIONS[70]), ["volume", "suspension_status", "is_suspended"]] = [0.0, "UNKNOWN", False]
    panel.loc[panel["symbol"].eq("000002.SZ") & panel["trade_date"].between("2018-01-01", "2018-06-30"), "is_st"] = True
    listed = pd.Series({s: SESSIONS[600] if s == "600006.SH" else pd.Timestamp("2013-06-03") for s in names})
    late = shares[0].tail(1).assign(effective_date=pd.Timestamp("2018-12-28"), notice_date=pd.Timestamp("2019-05-15"), available_at=pd.Timestamp("2019-05-15"),
                                    total_shares=shares[0]["total_shares"].iloc[-1] * 1.05)                 # shares of the end of a year that a notice in May tells
    member = pd.DataFrame([(s, "SW2014:A", "461001" if n == 9 else "340301" if n % 2 else "340801", SESSIONS[0], pd.NaT, SESSIONS[0]) for n, s in enumerate(names)
                           if s not in ("000002.SZ", "600007.SH")]
                          + [("600007.SH", "SW2014:A", "340302", SESSIONS[0], pd.Timestamp("2018-05-31"), SESSIONS[0]),
                             ("600007.SH", "SW2021:B", "410101", pd.Timestamp("2018-06-01"), pd.Timestamp("2019-12-31"), pd.Timestamp("2018-06-20"))],
                          columns=["symbol", "industry", "industry_code", "start_date", "end_date", "available_at"])
    return reports, readings, panel, pd.concat([*shares, late], ignore_index=True), member, listed


def _splits(panel) -> pd.DataFrame:
    return panel.loc[panel["ca_share_ratio"] > 0, ["symbol", "trade_date", "ca_share_ratio"]]


def _prices(panel, shares, member, listed) -> ci.Prices:
    return ci.prices([g for _, g in panel.groupby(panel["trade_date"].dt.year)], shares, member, listed, CALENDAR)


def _market(p: ci.Prices) -> dict:
    """The return of the universe weighted by the market value of their last session with a trade, a day and a stock at a time."""
    out, last, size = {}, {}, {}
    for j, day in enumerate(p.sessions):
        total = weights = 0.0
        for i in range(len(p.symbols)):
            if p.traded[i, j]:
                now = p.close[i, j] * p.factor[i, j]
                if p.universe[i, j] and i in last and np.isfinite(p.close[i, j - 1]):
                    total, weights = total + size[i] * (now / last[i] - 1), weights + size[i]
                last[i], size[i] = now, p.close[i, j] * p.total_shares[i, j]
        out[day] = total / weights if weights else NONE
    return out


@pytest.fixture(scope="module")
def world():
    reports, readings, panel, shares, member, listed = _world()
    p = _prices(panel, shares, member, listed)
    daily, market = ci.Daily(ci.events(reports, readings, shares, _splits(panel)), p), _market(p)
    companies = {s: Company(*(f[f["symbol"].eq(s)] for f in (reports, readings, shares)), list(p.sessions), p.close[i], p.factor[i], p.turnover[i], p.traded[i], market, p.split[i], p.recorded[i],
                            member[member["symbol"].eq(s)])
                 for i, s in enumerate(p.symbols)}
    return daily, companies, (reports, readings, panel, shares, member, listed)


def _same(a: float, b: float) -> bool:
    return math.isnan(a) and math.isnan(b) or abs(a - b) <= max(1e-6 * abs(b), 1e-12)


def test_the_arrays_are_those_of_the_plain_program(world):
    daily, companies, _ = world
    p, ours = daily.prices, {name: daily.item(name) for name in (*ci.ITEMS, *ci.STEPS)}
    changes = {(i, max(j + d, 0)) for i, j in zip(daily.row, p.sessions.searchsorted(daily.table["available_at"])) for d in (-1, 0, 2) if j + d < len(p.sessions)}
    rng = np.random.default_rng(1)
    cells = sorted(changes) + [(int(rng.integers(len(p.symbols))), int(rng.integers(len(p.sessions)))) for _ in range(150)]
    both, said = dict.fromkeys(ours, 0), functools.cache(lambda symbol, day: plain(companies[symbol], day))
    for i, j in cells:
        day, code = p.sessions[j], industry_on(companies[p.symbols[i]], p.sessions[j])
        peers = [said(s, day) for n, (s, c) in enumerate(companies.items()) if p.universe[n, j] and code is not None and industry_on(c, day) == code]
        grown = {s: yearly_growth(c, day) for n, (s, c) in enumerate(companies.items()) if p.universe[n, j]}
        theirs = with_growth_rank(with_industry(dict(said(p.symbols[i], day)), peers), grown.get(p.symbols[i]), list(grown.values()))
        for name in ours:
            assert _same(float(ours[name][i, j]), theirs[name]), (name, p.symbols[i], p.sessions[j], ours[name][i, j], theirs[name])
            both[name] += not math.isnan(theirs[name])
    assert min(both.values()) > 100 and all(x.dtype == np.float32 and x.shape == p.close.shape for x in ours.values())
    assert set(np.unique(ours["increases"][np.isfinite(ours["increases"])])) >= {0, 1, 2}


def test_nothing_before_a_day_depends_on_what_came_after_it(world):
    daily, _, (reports, readings, panel, shares, member, listed) = world
    for cut in map(pd.Timestamp, ("2018-05-02", "2019-04-30", str(daily.prices.sessions[daily.prices.sessions.searchsorted(reports["available_at"].iloc[20]) + 1].date()))):
        then = ci.Daily(ci.events(*(f[f["ann_date"] <= cut] for f in (reports, readings)), shares[shares["available_at"] <= cut], _splits(panel[panel["trade_date"] <= cut])),
                        _prices(panel[panel["trade_date"] <= cut], shares[shares["available_at"] <= cut], member[member["available_at"] <= cut], listed))
        rows = daily.prices.symbols.get_indexer(then.prices.symbols)
        for name in ci.ITEMS:
            np.testing.assert_array_equal(daily.item(name)[rows, :len(then.prices.sessions)], then.item(name), err_msg=f"{name} {cut}")


def _on(world, day: pd.Timestamp) -> ci.Prices:
    *_, panel, shares, member, listed = world[2]
    return _prices(panel[panel["trade_date"] <= day], shares[shares["available_at"] <= day], ci.members_known(member, day, CALENDAR), listed)


def test_the_proof_of_the_cut_days(world, tmp_path, monkeypatch):
    """2018-06-08 lies between the end of one industry and the day the next became known, 2019-05-06 before a notice about the shares of December."""
    daily, _, (reports, readings, panel, shares, *_) = world
    monkeypatch.setattr(script, "DAYS", ("2018-06-08", "2019-05-06"))
    frames = {"reports": reports, "readings": readings, "shares": shares, "splits": _splits(panel)}
    found, rebuilt = script.truncated(daily, frames, lambda day: _on(world, day), ("2016-06-15", "2018-06-08", "2019-05-06"))
    assert not any(c["differences"] for c in found["cuts"].values()) and len(rebuilt) == 20 and list(rebuilt)[2:] == list(ci.ITEMS)
    at = daily.prices.sessions.get_loc(pd.Timestamp("2019-05-06"))
    np.testing.assert_array_equal(rebuilt.iloc[10:]["bp"], daily.item("bp")[:, at])
    rebuilt.to_parquet(tmp_path / script.REBUILT)

    def proof(found: dict) -> dict:
        script.write_proof(tmp_path, found, {"a": "1"}, {"b": "2"}, {"c": "3"})
        return ci.json.loads((tmp_path / "proof.json").read_text())

    cells = sum(10 * int((daily.prices.sessions <= day).sum()) for day in script.DAYS)
    assert found["passed"] and found["cuts"]["2018-06-08"]["filled"]["issuance_3y"] == 0 < found["cuts"]["2019-05-06"]["filled"]["issuance_3y"]      # one day with values is enough
    out = proof(found)
    assert out["passed"] and out["days"] == list(script.DAYS) and all(x["cells"] == cells for x in out["columns"].values()) and list(out["columns"]) == list(ci.ITEMS)
    assert out["columns"]["bp"]["filled_on_the_day"] == {day: int(np.isfinite(rebuilt.loc[rebuilt["trade_date"].eq(day), "bp"]).sum()) for day in script.DAYS}
    assert out["columns"]["issuance_3y"]["filled_on_the_day"]["2018-06-08"] == 0 < out["columns"]["issuance_3y"]["filled_on_the_day"]["2019-05-06"]
    script.write_proof(tmp_path, found, {"a": "1"}, {}, {"c": "3"})
    assert not ci.json.loads((tmp_path / "proof.json").read_text())["passed"]                              # it says of no stored file that it was compared
    assert out["values"] == {"file": script.REBUILT, "sha256": ci.hash_file(tmp_path / script.REBUILT)}
    found["cuts"]["2018-06-08"]["filled"]["bp"] = 0
    for spoil in (lambda c: c["filled"].update(bp=0), lambda c: c["cells_compared"].update(bp=cells - 1), lambda c: c["cells_compared"].pop("bp"), lambda c: c["differences"].update(bp=1)):
        spoiled = {"cuts": {k: {n: dict(v) if isinstance(v, dict) else v for n, v in c.items()} for k, c in found["cuts"].items()}}
        spoil(spoiled["cuts"]["2019-05-06"])
        assert not proof(spoiled)["passed"]
    # a table that knew the shares of December in December, and one that knew the end of an industry before the next was known
    early = ci.Daily(ci.events(reports, readings, shares.assign(available_at=shares["effective_date"]), _splits(panel)), daily.prices)
    assert set(script.truncated(early, frames, lambda day: _on(world, day), ("2019-05-06",))[0]["cuts"]["2019-05-06"]["differences"]) == {"sue", "sur"}
    industry = daily.prices.industry.copy()
    industry[daily.prices.symbols.get_loc("600007.SH"), daily.prices.sessions.get_indexer(pd.bdate_range("2018-06-01", "2018-06-19"))] = -1
    ended = ci.Daily(daily.table, dataclasses.replace(daily.prices, industry=industry))
    assert {"bp_ia", "industry_concentration"} <= set(script.truncated(ended, frames, lambda day: _on(world, day), ("2018-06-08",))[0]["cuts"]["2018-06-08"]["differences"])


def test_reports_without_any_reading_have_no_items(world):
    """As on a day before the first one, when no older year passed its check."""
    daily, _, (reports, readings, panel, shares, *_) = world
    table = ci.events(reports, readings.iloc[:0], shares, _splits(panel))
    assert len(table) > 0 and table[[*ci.OVER_ME.values(), *ci.AT_EVENTS]].isna().all().all()
    found = ci.Daily(table, daily.prices)
    assert np.isfinite(found.item("days_since_report")).any() and np.isnan(found.item("bp")).all()


def test_what_the_table_of_alpha_c34_lacks_has_a_reason(world, tmp_path):
    """Its own program on the made-up companies. The eighth doubled its assets in a first quarter, the second has unread ones."""
    daily, _, (reports, readings, panel, shares, *_) = world
    theirs = company_fields.build(panel[["symbol", "trade_date", "close"]], shares, reports, readings).reset_index(drop=True)
    frames, path = {"reports": reports, "readings": readings}, tmp_path / f"{script.DAILY}.parquet"
    path.parent.mkdir(parents=True)

    def compared(table: pd.DataFrame) -> dict:
        table.to_parquet(path, index=False)
        return script.same_as_daily(daily, frames, tmp_path)

    found = compared(theirs)
    assert found["passed"] and all(x["differences"] == x["only_here_from_2016_on_without_a_reason"] == 0 for x in found["items"].values())
    said = {name: found["items"][name]["only_here_from_2016_on_by_reason_and_year"] for name in ("ep_q", "roe_q", "roa_change_4q")}
    assert all(sum(x["asset_jump"].values()) > 0 and sum(x["assets_not_known"].values()) > 0 for x in said.values())
    assert set(said["ep_q"]["asset_jump"]) == {2018} and set(said["roa_change_4q"]["asset_jump"]) == {2018, 2019}
    assert sum(sum(x.values()) for x in said["ep_q"].values()) == found["items"]["ep_q"]["only_here"]
    # counted again, a company and a day at a time
    row = {s: n for n, s in enumerate(daily.prices.symbols)}
    here = {name: daily.item(name) for name in said}
    known = {(r.symbol, r.report_period): (r.total_assets, r.available_at) for r in readings.itertuples() if r.total_assets > 0}
    count = {name: {"asset_jump": 0, "assets_not_known": 0} for name in said}
    for r in theirs.itertuples():
        j = daily.prices.sessions.get_loc(r.trade_date)
        for name, column in (("ep_q", "earnings_yield_q"), ("roe_q", "roe_q"), ("roa_change_4q", "roa_change_4q")):
            if math.isnan(getattr(r, column)) and np.isfinite(here[name][row[r.symbol], j]):
                total = [known.get((r.symbol, back(r.report_period, k)), (NONE, r.trade_date)) for k in range(6)]
                total = [x if since <= r.trade_date else NONE for x, since in total]
                if name == "roa_change_4q":
                    assert not math.isnan(total[1] + total[5])
                of_two = two_companies(total[1], total[0]) or name == "roa_change_4q" and two_companies(total[5], total[4])
                assert not of_two or r.report_period.month == 3
                count[name]["asset_jump" if of_two else "assets_not_known"] += 1
    assert count == {name: {reason: sum(x.values()) for reason, x in of.items()} for name, of in said.items()}
    # nothing else may differ
    both = theirs.index[theirs["roe_q"].notna() & theirs["trade_date"].ge("2017-01-01")][5]
    lacking = theirs.index[theirs["symbol"].eq("000003.SZ") & theirs["trade_date"].eq("2017-09-29")][0]
    assert math.isnan(theirs.loc[lacking, "roe_q"])                                                        # a jump in a second quarter: neither has it
    for cell, value in ((both, 0.5), (both, NONE), (lacking, 0.5)):
        wrong = theirs.copy()
        wrong.loc[cell, "roe_q"] = value
        found = compared(wrong)
        assert not found["passed"] and all(x["differences"] + x["only_here_from_2016_on_without_a_reason"] == (name == "roe_q") for name, x in found["items"].items())
    with pytest.raises(ValueError, match="not in the order"):
        script.old_rule(theirs[["symbol", "trade_date"]].iloc[[900, 5]].reset_index(drop=True), reports, readings)


def test_what_is_a_reason_for_a_value_more(world):
    """The newest report on 2019-09-30 is that of 2019-06-30, on 2019-05-31 that of 2019-03-31."""
    reports, own = world[2][0], world[2][1][lambda f: f["symbol"].eq("000001.SZ")]
    keys = pd.DataFrame({"symbol": "000001.SZ", "trade_date": pd.to_datetime(["2019-05-31", "2019-09-30"])})

    def reasons(times: dict) -> dict:
        found = script.old_rule(keys, reports, own.assign(total_assets=own["total_assets"] * own["report_period"].map(lambda d: times.get(str(d.date()), 1.0))))
        return {(reason, name): x.tolist() for reason, items in found.items() for name, x in items.items() if x.any()}

    def all_of(reason: str, *days: list) -> dict: return {(reason, name): x for name, x in zip(("ep_q", "roe_q", "roa_change_4q"), days) if any(x)}
    assert reasons({}) == {}
    assert reasons({"2019-03-31": 3.0, "2019-06-30": 3.0}) == all_of("asset_jump", [True, False], [True, False], [True, False])
    assert reasons({"2019-06-30": 3.0}) == {}                                                             # the difference of two companies: not here either
    assert reasons({"2018-03-31": 3.0, "2018-06-30": 3.0, "2018-09-30": 3.0, "2018-12-31": 3.0}) == all_of("asset_jump", [False] * 2, [False] * 2, [True, False]) | {
        ("asset_jump", name): [True, False] for name in ("ep_q", "roe_q")}                                 # and back in the first quarter of 2019
    # not read: of the newest quarter all three may stand here, of the one before only those that do not divide by it
    assert reasons({"2019-06-30": NONE}) == all_of("assets_not_known", [False, True], [False, True], [False, True])
    assert reasons({"2019-03-31": NONE}) == all_of("assets_not_known", [True, True], [True, True], [True, False])
    assert reasons({"2018-06-30": NONE}) == all_of("assets_not_known", [False] * 2, [False] * 2, [False, True])
    assert reasons({"2018-03-31": NONE}) == all_of("assets_not_known", [False] * 2, [False] * 2, [True, False])
    assert reasons({"2017-12-31": NONE}) == {}
    assert reasons({"2017-12-31": NONE, "2018-03-31": NONE}) == {}


def test_what_the_checks_describe(world):
    daily, _, (_, readings, *_) = world
    coverage, shape = script.described(daily, readings)
    x, p = np.where(daily.prices.universe, daily.item("bp"), np.nan), daily.prices
    year = p.sessions.year == 2018
    assert coverage["bp"]["by_year"][2018] == pytest.approx(np.isfinite(x[:, year]).sum() / p.universe[:, year].sum(), abs=1e-4)
    cell = shape["bp"]["extremes"][0]
    assert abs(cell["value"]) == np.nanmax(np.abs(x)) == abs(x[p.symbols.get_loc(cell["symbol"]), p.sessions.get_loc(pd.Timestamp(cell["trade_date"]))])
    assert cell["read_newest_first"]["period"][0] == cell["report_period"] and set(coverage) == set(shape) == set(ci.ITEMS)


def test_what_was_known_of_the_industries_on_every_day():
    """Four companies: a class that begins years after its row was available, a successor told late, a gap of a month before a late one, an end without a successor."""
    d, sessions, symbols = pd.Timestamp, pd.bdate_range("2018-01-01", "2018-12-31"), pd.Index(list("abcd"))
    f = pd.DataFrame([("a", "one", d("2014-03-24"), d("2018-05-31"), d("1991-03-01")), ("a", "two", d("2018-06-01"), pd.NaT, d("1991-03-01")),
                      ("b", "one", d("2017-01-02"), d("2018-06-01"), d("2017-01-02")), ("b", "two", d("2018-06-04"), pd.NaT, d("2018-07-10")),
                      ("c", "one", d("2017-01-02"), d("2018-06-01"), d("2017-01-02")), ("c", "two", d("2018-07-02"), pd.NaT, d("2018-07-10")),
                      ("d", "one", d("2017-01-02"), d("2018-09-14"), d("2017-01-02"))], columns=["symbol", "industry", "start_date", "end_date", "available_at"])

    def named(rows, days):
        codes, names = ci.industry_codes(rows, days, symbols)
        return np.append(names, "")[codes]                                                                  # the numbers depend on the names there are

    whole = named(f, sessions)
    assert [len(set(whole[:, n])) for n in range(4)] == [2, 2, 3, 2]
    for n, day in enumerate(sessions):
        np.testing.assert_array_equal(named(ci.members_known(f, day, sessions), sessions[:n + 1]), whole[:n + 1], err_msg=str(day))


def test_share_counts_that_failed_their_check_are_not_used(world):
    """The world is of later years: the quarter that ends on 2017-03-31 stands for the one that ends on 2011-12-31."""
    daily, companies, (reports, readings, panel, shares, *_) = world
    first = pd.Timestamp("2017-06-30")
    found = ci.Daily(ci.events(reports, readings, shares, _splits(panel), np.datetime64(first)), daily.prices)
    changed = {name for name in ci.ITEMS if not np.array_equal(found.item(name), daily.item(name), equal_nan=True)}
    assert changed == {"sue", "sur"}
    c, i = companies["000001.SZ"], daily.prices.symbols.get_loc("000001.SZ")
    later = Company.__new__(Company)
    later.__dict__.update(c.__dict__, per_share_from=first)
    days = daily.prices.sessions[520::60]
    for name in ("sue", "sur"):
        said = [plain(later, day)[name] for day in days]
        assert all(_same(float(found.item(name)[i, daily.prices.sessions.get_loc(day)]), x) for day, x in zip(days, said))
        assert any(math.isnan(x) for x in said) and any(not math.isnan(x) and not _same(x, plain(c, day)[name]) for day, x in zip(days, said))
    with pytest.raises(ValueError, match="bonus shares before"):
        ci.events(reports, readings, shares, _splits(panel), np.datetime64("2011-09-30"))
    # and the verdict decides
    assert script.per_share_from({"shares_at_the_end_of_2011": {"passed": True}}) == np.datetime64("2011-12-31")
    for failed in ({"shares_at_the_end_of_2011": {"passed": False}}, check.not_finished({})):
        assert script.per_share_from(failed) == np.datetime64("2012-03-31")


def test_a_report_is_too_old_after_three_hundred_days(world, monkeypatch):
    """The law wants a newer one before that; here it wants none."""
    daily, *_ = world
    monkeypatch.setattr(ci, "last_due", lambda days: pd.Series(0, index=days.index))
    table = daily.table[daily.table["symbol"].eq("000001.SZ") & daily.table["report_period"].le("2018-06-30")]
    x = ci.Daily(table, daily.prices).item("bp")[daily.prices.symbols.get_loc("000001.SZ")]
    last = pd.Timestamp("2018-06-30") + pd.Timedelta(days=300)
    until = daily.prices.sessions.searchsorted(last, side="right")
    assert np.isfinite(x[until - 5:until]).all() and np.isnan(x[until:]).all()


@pytest.fixture
def commands(world, tmp_path, monkeypatch):
    """The commands on the made-up companies; the daily table and the filings behind it are not there."""
    daily, _, (reports, readings, panel, shares, member, _) = world
    frames = {"reports": reports, "readings": readings, "shares": shares, "splits": _splits(panel), "per_share_from": ci.SPLITS_KNOWN}
    monkeypatch.setattr(script, "accounts", lambda data: frames)
    monkeypatch.setattr(script, "code_state", lambda: {"commit": "c"})
    monkeypatch.setattr(script, "code_files", lambda: {"scripts/u0_company_items.py": ci.hash_file(Path(script.__file__))})
    monkeypatch.setattr(script, "inputs", lambda data: {"an/input": "1"})
    monkeypatch.setattr(ci, "read_prices", lambda data, last=None: daily.prices if last is None else _on(world, last))
    monkeypatch.setattr(script, "same_as_daily", lambda *a: {"passed": True})
    monkeypatch.setattr(script, "against_the_plain_program", lambda *a: {"passed": True, "pairs": 400, "kinds": dict.fromkeys("abcde", {"pairs": 50}), "seed": 1, "items": {}, "disagreements": []})
    monkeypatch.setattr(script, "DAYS", ("2018-06-08", "2019-05-06"))
    whole = script.truncated
    monkeypatch.setattr(script, "truncated", lambda *a: whole(*a, cuts=("2018-06-08", "2019-05-06")))
    (tmp_path / ci.READ_AGAIN[1]).parent.mkdir(parents=True)
    member.to_parquet(tmp_path / ci.READ_AGAIN[1])
    (tmp_path / "an").mkdir()
    (tmp_path / "an/input").write_text("x")
    return script.argparse.Namespace(data=tmp_path, out=tmp_path / ci.FOLDER)


def test_the_commands_write_once_and_about_one_table(commands, monkeypatch):
    args = commands
    script.cmd_build(args)
    table = args.out / "company_events.parquet"
    before = ci.hash_file(table)
    with pytest.raises(SystemExit, match="refusing to write into"):
        script.cmd_build(args)
    assert ci.hash_file(table) == before
    asked = iter([{"an/input": "1"}, {"an/input": "2"}])
    with monkeypatch.context() as m, pytest.raises(SystemExit, match="changed during the checks"):
        m.setattr(script, "inputs", lambda data: next(asked))
        script.cmd_check(args)
    assert not (args.out / "checks.json").exists() and not (args.out / "proof.json").exists()
    (args.out / script.REBUILT).unlink()
    script.cmd_check(args)
    proof = ci.json.loads((args.out / "proof.json").read_text())
    assert proof["outputs"] == {f"{ci.FOLDER}/company_events.parquet": before} and proof["inputs"] == {"an/input": "1"}
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        script.cmd_check(args)
    judged = args.data / list(script.OLDER)[2]
    judged.parent.mkdir(parents=True)
    judged.write_text(ci.json.dumps(check.not_finished({}), default=str))
    monkeypatch.setattr(script, "EXTREMES_READ", args.data / "extremes.csv")
    pd.DataFrame(columns=["item", "symbol", "trade_date", "value", "right", "cause"]).to_csv(script.EXTREMES_READ, index=False)
    for name, change in (("proof.json", lambda x: x["outputs"].update({f"{ci.FOLDER}/company_events.parquet": "0"})), ("proof.json", lambda x: x.update(outputs={})),
                         ("proof.json", lambda x: x["inputs"].update({"an/input": "2"})), ("checks.json", lambda x: x.update(table_sha256="0")), ("checks.json", lambda x: x.update(inputs_sha256={}))):
        right = (args.out / name).read_text()
        wrong = ci.json.loads(right)
        change(wrong)
        (args.out / name).write_text(ci.json.dumps(wrong))
        with pytest.raises(SystemExit, match="those of another table"):
            script.cmd_gates(args)
        (args.out / name).write_text(right)
    whole = table.read_bytes()
    pd.read_parquet(table).iloc[1:].to_parquet(table)
    with pytest.raises(SystemExit, match="those of another table"):
        script.cmd_gates(args)
    table.write_bytes(whole)
    right = (args.out / "proof.json").read_text()
    for code in ({}, {"scripts/u0_company_items.py": "0"}, {**proof["code"], "scripts/no_such_file.py": "0"}):
        (args.out / "proof.json").write_text(ci.json.dumps(proof | {"code": code}))
        with pytest.raises(SystemExit, match="other program files"):
            script.cmd_gates(args)
    (args.out / "proof.json").write_text(right)
    values = (args.out / script.REBUILT).read_bytes()
    pd.read_parquet(args.out / script.REBUILT).assign(bp=0.0).to_parquet(args.out / script.REBUILT)
    for _ in range(2):                                                                                      # another one, then none
        with pytest.raises(SystemExit, match="not those of the proof"):
            script.cmd_gates(args)
        (args.out / script.REBUILT).unlink(missing_ok=True)
    (args.out / script.REBUILT).write_bytes(values)
    script.cmd_gates(args)
    assert ci.json.loads((args.out / "gates.json").read_text())["table"] == {"file": "company_events.parquet", "sha256": before}


def test_a_report_year_that_failed_its_check_gives_nothing():
    columns = ["symbol", "report_period", "ann_date", "available_at", "announcementId", *ci.FIGURES]
    older = pd.DataFrame([("000001.SZ", pd.Timestamp(d), pd.Timestamp(d) + pd.Timedelta(days=30), pd.Timestamp(d) + pd.Timedelta(days=31), str(n), *[1.0 + n] * 5)
                          for n, d in enumerate(("2009-12-31", "2010-03-31", "2010-12-31", "2012-06-30", "2013-09-30"))], columns=columns)
    rests = pd.DataFrame(columns=["announcementId", "field", "printed", "value", "how", "quality_status"])

    def used(*passed: int, status: str = "JUDGED") -> list[str]:
        judgement = {"status": status, "years": {str(y): {"passed": y in passed} for y in range(2009, 2014)}}
        out = script.older_readings(older, rests, judgement)
        assert out.columns.tolist() == columns and out.equals(older.loc[out.index])
        return out["announcementId"].tolist()

    assert used() == used(status="NOT FINISHED") == [] and used(*range(2009, 2014)) == list("01234")
    assert used(2010) == ["1", "2"] and used(2009, 2012, 2013) == ["0", "3", "4"]
    with pytest.raises(ValueError, match="not judged"):
        used(status="READ AGAIN")
    with pytest.raises(ValueError, match="in the time of the others"):
        script.older_readings(older.assign(report_period=pd.Timestamp("2013-12-31")), rests, {"status": "JUDGED", "years": {}})


def test_other_older_readings_than_the_judged_ones_are_refused(tmp_path, monkeypatch):
    for name in (*script.REPORTS, *script.READINGS, script.RESTS, *ci.READ_AGAIN, *script.OLDER):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    known = {n: ci.hash_file(tmp_path / n) for n in (*script.REPORTS, *script.READINGS, script.RESTS, *ci.READ_AGAIN)}
    manifest = tmp_path / f"{script.DAILY}.manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(ci.json.dumps({"extra": {"inputs_sha256": known}}))
    monkeypatch.setattr(script, "DAILY_MANIFEST", ci.hash_file(manifest))
    monkeypatch.setattr(script, "OLDER", {n: ci.hash_file(tmp_path / n) for n in script.OLDER})
    assert script.inputs(tmp_path) == known | script.OLDER
    for name in script.OLDER:
        (tmp_path / name).write_text("another")
        with pytest.raises(SystemExit, match="not the older readings that were judged"):
            script.inputs(tmp_path)
        (tmp_path / name).write_text(name)


def test_the_gates_need_every_part():
    names = list(ci.ITEMS)

    def cell(symbol: str, value: float) -> dict:
        return {"symbol": symbol, "trade_date": "2017-03-01", "value": value}

    checks = {"table_sha256": "t", "C1": {"passed": True}, "C2": {"passed": True, "cuts": {"2016-08-31": {}}}, "C3": {"passed": True, "pairs": 400, "kinds": dict.fromkeys("abcde", {"pairs": 50}), "seed": 1, "items": {}, "disagreements": []},
              "C4": {name: {"by_year": {str(y): 0.9 for y in range(2012, 2026)}} for name in names},
              "C5": {name: {"quantiles": {"2017": [-1.0, 0, 0, 0, 2.0]}, "extremes": [cell(f"{n:06d}.SZ", -10.0 - n), {**cell("000099.SZ", 1e9), "trade_date": "2015-03-02"}, cell("000001.SZ", 5.0)]}
                     for n, name in enumerate(names)}}
    judged = {"status": "JUDGED", "shares_at_the_end_of_2011": {}, "years": {y: {"passed": y != "2010", "figures": 1, "read": 1, "errors": 0, "right": 1} for y in map(str, range(2009, 2014))}}
    extremes = script.most_extreme(checks["C5"])
    assert extremes["symbol"].tolist() == [f"{n:06d}.SZ" for n in range(len(names) - 1, len(names) - 21, -1)] and extremes["times"][0] == (10 + len(names) - 1) / 2
    read = extremes.assign(right="yes", cause="a loss").drop(columns="times").astype({"value": str})
    proof = {"passed": True, "columns": {name: {"cells": 9, "filled_on_the_day": {day: 5 for day in script.DAYS}} for name in names}}
    good = script.gates(checks, proof, judged, read)
    assert good["passed"] and good["gates"]["older reports by year"]["left_out"] == ["2010"] and good["gates"]["coverage of the scoring universe by year"]["drop_out"] == {}
    nothing = check.not_finished({"status": "READ AGAIN"})                                                 # the present readings alone are a table too
    none = script.gates(checks, proof, ci.json.loads(ci.json.dumps(nothing)), read)["gates"]["older reports by year"]
    assert none["passed"] and none["left_out"] == ["2009", "2010", "2011", "2012", "2013"]
    low = {**checks, "C4": {**checks["C4"], "sue": {"by_year": {**checks["C4"]["sue"]["by_year"], "2016": 0.59}}}}
    assert script.gates(low, proof, judged, read)["gates"]["coverage of the scoring universe by year"]["drop_out"] == {"sue": {"2016": 0.59}}
    for wrong in ((checks | {"C3": checks["C3"] | {"pairs": 399}}, proof, judged, read), (checks | {"C3": checks["C3"] | {"kinds": {**checks["C3"]["kinds"], "e": {"pairs": 49}}}}, proof, judged, read),
                  (checks | {"C3": checks["C3"] | {"kinds": dict.fromkeys("abcd", {"pairs": 50})}}, proof, judged, read),
                  (checks, proof | {"passed": False}, judged, read), (checks, proof, judged | {"status": "READ AGAIN"}, read),
                  (checks, proof, judged, read.iloc[1:]), (checks, proof, judged, read.assign(cause=" ")), (checks, proof, judged, read.assign(value="3")),
                  (checks, proof, judged, read.assign(right="no")), (checks | {"C1": {"passed": False}}, proof, judged, read)):
        assert not script.gates(*wrong)["passed"]
    # an item that takes part must have a value on each of the four days, one that drops out need not
    lacking = {**proof, "columns": {**proof["columns"], "sue": {"cells": 9, "filled_on_the_day": {**proof["columns"]["sue"]["filled_on_the_day"], "2019-04-26": 0}}}}
    found = script.gates(checks, lacking, judged, read)
    assert not found["passed"] and found["gates"]["cut days"]["without_a_value_on_a_day"] == {"sue": ["2019-04-26"]} and script.gates(low, lacking, judged, read)["passed"]
    assert not script.gates(checks, proof | {"columns": {k: v for k, v in proof["columns"].items() if k != "sue"}}, judged, read)["passed"]


def test_the_universe_and_its_return_are_those_of_the_fields(world):
    """The heavy tables of the study are not needed for the return of the universe: this shows that it is the same number."""
    daily, _, (_, _, panel, shares, member, listed) = world
    full = panel.assign(open=panel["close"], high=panel["close"], low=panel["close"], amount=panel["close"] * panel["volume"], is_limit_up=False, is_limit_down=False)
    flows = {"margin": ["symbol", "trade_date", "available_at", "loan_balance", "loan_purchases", "loan_repayments", "short_balance_shares", "short_sales_shares"],
             "block_trades": ["symbol", "trade_date", "available_at", "amount", "volume", "close", "price", "buyer", "seller"],
             "unusual": ["symbol", "trade_date", "available_at", "seats_bought", "seats_sold"], "institutions": ["symbol", "trade_date", "available_at", "bought", "sold"],
             "holders": ["symbol", "available_at", "shares", "direction"], "intraday": ["symbol", "available_at", *fields.STATISTICS]}
    text = {"symbol", "buyer", "seller", "direction"}
    empty = {k: pd.DataFrame({c: pd.Series(dtype=object if c in text else "datetime64[ns]" if c in ("trade_date", "available_at") else float) for c in v}).assign(
        quality_status=pd.Series(dtype=object)) for k, v in flows.items()}
    found = fields.build(full, shares, member, listed, CALENDAR, empty)
    p = daily.prices
    np.testing.assert_array_equal(found.universe, p.universe)
    np.testing.assert_array_equal(found.industry, p.industry)
    np.testing.assert_allclose(found.values["turnover"], p.turnover, rtol=1e-6)
    own, held = found.values["ret1"].astype(float), np.nan_to_num(found.values["market_cap"].astype(float))
    before = np.concatenate([np.zeros((len(held), 1)), held[:, :-1]], axis=1) * (p.universe & np.isfinite(own))
    np.testing.assert_allclose(daily._returns()[0], own[0] - np.nansum(before * own, axis=0) / np.where(before.sum(axis=0) > 0, before.sum(axis=0), NONE), atol=1e-6)


# -- the rules, one at a time ----------------------------------------------------------------

def _values(daily: ci.Daily, symbol: str, day: str) -> dict:
    p = daily.prices
    return {n: float(daily.item(n)[p.symbols.get_loc(symbol), p.sessions.get_loc(pd.Timestamp(day))]) for n in ci.ITEMS}


def _changed(world, symbol="000001.SZ", drop=None, late=None, **figures) -> ci.Daily:
    """The world with figures of one company changed, given as {name: {period: value}}, or a period without a report."""
    daily, _, (reports, readings, panel, shares, *_) = world
    readings = readings.copy()
    for name, values in figures.items():
        for period, value in values.items():
            at = readings["symbol"].eq(symbol) & readings["report_period"].eq(period)
            assert at.sum() == 1
            readings.loc[at, name] = value
    if late:                                     # (period, day of its publication, first session from which it counts)
        reports = reports.copy()
        for f in (reports, readings):
            f.loc[f["symbol"].eq(symbol) & f["report_period"].eq(late[0]), ["ann_date", "available_at"]] = late[1:]
    keep = reports["report_period"].ne(drop) | reports["symbol"].ne(symbol)
    return ci.Daily(ci.events(reports[keep], readings, shares, _splits(panel)), daily.prices)


def _missing(world, day="2019-09-30", **change) -> set[str]:
    """The items that a change takes away on a day on which 000001.SZ has all of them."""
    whole, now = (_values(d, "000001.SZ", day) for d in (world[0], _changed(world, **change)))
    assert not any(math.isnan(x) for x in whole.values()), whole
    return {n for n, x in now.items() if math.isnan(x)}


TTM = {"ep_ttm", "sp_ttm", "cfp_ttm", "cfp_ttm_ia", "margin_ttm", "margin_change_ttm_ia", "asset_turnover_change_ttm_ia",
       "asset_turnover_ttm", "accruals_ttm", "absolute_accruals", "percent_accruals"}


def test_an_unread_figure_takes_away_what_needs_it_and_nothing_else(world):
    """The newest report on 2019-09-30 is that of 2019-06-30."""
    of_profit = {"ep_ttm", "margin_ttm", "margin_change_ttm_ia", "accruals_ttm", "absolute_accruals", "percent_accruals"}
    assert _missing(world, net_profit_parent={"2018-09-30": NONE}) >= of_profit and "sp_ttm" not in _missing(world, net_profit_parent={"2018-09-30": NONE})
    of_liabilities = {"profit_to_liabilities", "liability_growth", "liability_growth_q", "liability_growth_3y"}
    assert _missing(world, equity_parent={"2019-06-30": NONE}) == of_liabilities | {"bp", "bp_ia", "market_leverage", "book_leverage", "equity_growth", "equity_growth_q",
                                                                                    "equity_change_to_assets"}
    assert _missing(world, equity_parent={"2019-06-30": 1e9}) == of_liabilities                            # more equity than assets, as 000035.SZ printed for 2013
    assert _missing(world, equity_parent={"2019-03-31": -5.0}) == {"roe_q", "roe_change_4q", "equity_growth_q"}
    assert _missing(world, operating_cash_flow={"2019-06-30": NONE}) == {"cfp_ttm", "cfp_ttm_ia", "cfp_q", "cfp_ia", "accruals_ttm", "absolute_accruals", "percent_accruals"}


def _larger(world, since: str, times=2.5) -> dict:
    """The balances of 000001.SZ before a quarter divided: they jump in it."""
    own = world[2][1][lambda f: f["symbol"].eq("000001.SZ")].set_index("report_period")
    return {name: {str(p.date()): x / times for p, x in own[name].items() if p < pd.Timestamp(since)} for name in ("total_assets", "equity_parent")}


FLOWS_NOW = {"ep_q", "sp_q", "cfp_q", "cfp_ia", "roe_q", "roa_q", "profit_to_liabilities", "margin_q", "asset_turnover_q", "roe_change_4q", "roa_change_4q", "revenue_growth_q",
             "revenue_growth_1q", "revenue_change_q_to_me", "earnings_change_q_to_me", "increases", "margin_change_4q", "margin_change_ia", "asset_turnover_change_4q",
             "asset_turnover_change_ia", "sue", "sur"}


def test_a_jump_of_the_assets_takes_away_the_difference_of_its_quarter_alone(world):
    """Section 12 of the preregistration. The newest report on 2019-11-29 is that of the third quarter, on 2019-05-31 that of the first."""
    balances = {"bp", "bp_ia", "assets_to_market", "market_leverage", "book_leverage", "asset_growth", "equity_growth", "equity_growth_q", "equity_change_to_assets", "liability_growth",
                "liability_growth_q", "liability_growth_3y"}
    late = _larger(world, "2019-09-30")
    lost, now = _missing(world, "2019-11-29", **late), _values(_changed(world, **late), "000001.SZ", "2019-11-29")
    assert lost == TTM | FLOWS_NOW | {"roe_ttm", "revenue_growth_ttm", "sales_growth_rank"} and not lost & balances
    was = _values(world[0], "000001.SZ", "2019-11-29")
    assert now["asset_growth"] == pytest.approx(2.5 * (1 + was["asset_growth"]) - 1, rel=1e-5)               # what a jump does to a growth is not taken away
    assert _missing(world, "2019-05-31", **_larger(world, "2019-03-31")) == set()                          # a first quarter is printed, not a difference
    # in the middle: sums and differences with that quarter, the change against a year ago too
    assert _missing(world, "2019-11-29", **_larger(world, "2018-09-30")) == {"roe_change_4q", "roa_change_4q", "revenue_growth_q", "earnings_change_q_to_me", "margin_change_4q", "margin_change_ia",
                                                                             "asset_turnover_change_4q", "asset_turnover_change_ia", "sue", "sur", "margin_change_ttm_ia", "increases",
                                                                             "asset_turnover_change_ttm_ia", "revenue_growth_ttm", "sales_growth_rank"}
    assert _missing(world, "2019-11-29", **_larger(world, "2016-12-31")) == {"sales_growth_rank"}
    for times, gone in ((2.0, True), (1.999, False), (0.5, True), (0.501, False)):                            # twice and a half are jumps
        own = world[2][1][lambda f: f["symbol"].eq("000001.SZ")].set_index("report_period")["total_assets"]
        changed = {"2019-09-30": times * own[pd.Timestamp("2019-06-30")]}
        assert math.isnan(_values(_changed(world, total_assets=changed), "000001.SZ", "2019-11-29")["ep_q"]) is gone


def _by_hand(world, day: str, of, among, **change) -> tuple[float, float]:
    """(the item of the program, the deviation of the ratios of the quarters ``among`` before the newest, from the figures of 000001.SZ as they are changed)."""
    name, top, bottom = of
    daily = _changed(world, **change)
    f = world[2][1][lambda f: f["symbol"].eq("000001.SZ")].set_index("report_period").copy()
    for figure, values in change.items():
        for period, value in values.items():
            f.loc[pd.Timestamp(period), figure] = value
    p = daily.prices
    newest = daily.table.iloc[daily.at[p.symbols.get_loc("000001.SZ"), p.sessions.get_loc(pd.Timestamp(day))]]["report_period"]

    def single(figure: str, k: int) -> float:
        end = back(newest, k)
        return f[figure].get(end, NONE) - (0 if end.month == 3 else f[figure].get(back(newest, k + 1), NONE))

    return _values(daily, "000001.SZ", day)[name], statistics.stdev(top(single, k) / bottom(single, lambda k: f["total_assets"].get(back(newest, k), NONE), k) for k in among)


ROA = ("roa_volatility", lambda x, k: x("net_profit_parent", k), lambda x, ta, k: (ta(k) + ta(k + 1)) / 2)
ACCRUALS = ("accrual_volatility", lambda x, k: x("net_profit_parent", k) - x("operating_cash_flow", k), lambda x, ta, k: ta(k + 1))
CASH = ("cash_flow_volatility", lambda x, k: x("operating_cash_flow", k), lambda x, ta, k: x("revenue", k))


def test_the_volatilities_leave_out_one_quarter_and_count_those_on_both_sides(world):
    day = "2019-11-29"
    for of in (ROA, ACCRUALS, CASH):
        for since, k in (("2019-09-30", 0), ("2018-09-30", 4)):                                              # eleven of the twelve
            ours, by_hand = _by_hand(world, day, of, [n for n in range(12) if n != k], **_larger(world, since))
            assert ours == pytest.approx(by_hand, rel=1e-5)
    # a total that nobody read, six quarters before the newest: only what needs it
    unread = {"total_assets": {"2018-03-31": NONE}}
    before, now = _values(world[0], "000001.SZ", day), _values(_changed(world, **unread), "000001.SZ", day)
    assert [now[n] for n in ("sue", "sur", "cash_flow_volatility")] == [before[n] for n in ("sue", "sur", "cash_flow_volatility")]
    assert _missing(world, day, **unread) == set()
    for of, left_out in ((ROA, (5, 6)), (ACCRUALS, (5,))):
        ours, by_hand = _by_hand(world, day, of, [n for n in range(12) if n not in left_out], **unread)
        assert ours == pytest.approx(by_hand, rel=1e-5) and ours != before[of[0]]


def test_a_report_year_that_failed_its_check_leaves_the_others(world):
    """No reading of 2017 at all. On 2019-11-29 the twelve quarters are those from the fourth of 2016 to the third of 2019: eight are left, and seven of those whose total
    assets at both ends are known (not the first of 2018)."""
    year = {name: {f"2017-{end}": NONE for end in ("03-31", "06-30", "09-30", "12-31")} for name in ci.FIGURES}
    always = {"sue", "sur", "sales_growth_rank", "revenue_growth_ttm", "margin_change_ttm_ia", "asset_turnover_change_ttm_ia"}
    assert _missing(world, "2019-11-29", **year) == always | {"roa_volatility", "accrual_volatility"}
    assert _missing(world, "2019-11-29", **{name: {k: v for k, v in x.items() if k != "2017-12-31"} for name, x in year.items()}) == always


def test_an_overdue_report_takes_away_what_needs_the_accounts_of_the_company(world):
    late = _changed(world, drop=pd.Timestamp("2019-06-30"))
    assert not any(math.isnan(x) for x in _values(late, "000001.SZ", "2019-08-30").values())
    for day in ("2019-09-02", "2019-09-30"):
        own = _values(late, "000001.SZ", day)
        assert {n for n, x in own.items() if not math.isnan(x)} == {"days_since_report", "sin", "announcement_return", "announcement_turnover", *ci.OF_OTHERS}
        before = _values(world[0], "000001.SZ", day)
        assert all(own[n] == before[n] for n in ("share_growth_1y", "share_growth_20", "issuance_3y"))


def test_an_overdue_company_does_not_count_in_its_industry(world):
    """Its revenue changes nobody's concentration, its own one is that of the others, and with four of them there is none."""
    day, names = "2019-09-30", ("industry_concentration", "industry_concentration_q")
    late, other = (_changed(world, drop=pd.Timestamp("2019-06-30"), **x) for x in ({}, {"revenue": {"2019-03-31": 9e9}}))
    p = late.prices
    j, i = p.sessions.get_loc(pd.Timestamp(day)), p.symbols.get_loc("000001.SZ")
    peers = np.flatnonzero((p.industry[:, j] == p.industry[i, j]) & np.isfinite(p.close[:, j]))
    for name in names:
        x, y, was = (d.item(name)[peers, j] for d in (late, other, world[0]))
        assert np.isfinite(x).all() and len(set(x.tolist())) == 1 and x.tolist() == y.tolist() and x[0] != was[0]
        sales = [s for s in late._of_event({"industry_concentration": "revenue_ttm"}.get(name, "revenue_q"))[[n for n in peers if n != i and p.universe[n, j] and late.current[n, j]], j] if s > 0]
        assert x[0] == pytest.approx(sum((s / sum(sales)) ** 2 for s in sales), rel=1e-6)
    counted = [n for n in peers if n != i and p.universe[n, j] and late.current[n, j]]
    universe = p.universe.copy()
    universe[counted[4:], j] = False
    few = ci.Daily(late.table, dataclasses.replace(p, universe=universe))
    enough = ci.Daily(world[0].table, dataclasses.replace(p, universe=universe))
    assert all(np.isnan(few.item(n)[peers, j]).all() and np.isfinite(enough.item(n)[peers, j]).all() for n in names)


def test_an_older_report_counts_from_the_session_after_its_day_too(world):
    """That of the first quarter comes out on the session from which that of the second counts."""
    reports = world[2][0]
    first = reports.loc[reports["symbol"].eq("000001.SZ") & reports["report_period"].eq("2019-06-30"), "available_at"].iloc[0]
    then = SESSIONS[SESSIONS.searchsorted(first) + 1]
    late = _changed(world, late=("2019-03-31", first, then))
    on, after = (_values(late, "000001.SZ", str(d.date())) for d in (first, then))
    assert math.isnan(on["roa_q"]) and math.isnan(on["ep_ttm"]) and after["roa_q"] == _values(world[0], "000001.SZ", str(then.date()))["roa_q"]


def test_a_quarter_that_earned_the_same_did_not_earn_more(world):
    own = {"2018-03-31": 3.0, "2018-06-30": 7.0, "2019-03-31": 2.0, "2019-06-30": 6.0}
    assert _values(_changed(world, net_profit_parent=own), "000001.SZ", "2019-09-30")["increases"] == 0
    own["2019-06-30"] = 7.0
    assert _values(_changed(world, net_profit_parent=own), "000001.SZ", "2019-09-30")["increases"] == 1


def test_an_industry_by_hand():
    """Six stocks on one day: five in one industry, of which one is not in the universe; then a sixth with them."""
    n, day = 7, pd.Timestamp("2019-09-30")
    names = [f"00000{k}.SZ" for k in range(n)]
    one = np.ones((n, 1))
    industry = np.array([0, 0, 0, 0, 0, 0, -1])[:, None]
    p = ci.Prices(pd.Index(names), pd.DatetimeIndex([day]), one * 10, one, one, one * 10, one > 0, np.array([1, 1, 1, 1, 1, 0, 1], bool)[:, None], one * 0, industry, np.array([1, 0, 0, 0, 0, 0, -1])[:, None], one > 0, None)
    table = pd.DataFrame(np.nan, index=range(n), columns=ci.COLUMNS).assign(symbol=names, available_at=day, report_period=pd.Timestamp("2019-06-30"),
        ann_date=day - pd.Timedelta(days=30), report_available_at=day, equity=[10.0, 20, 30, 40, 100, 500, 7], revenue_ttm=[10.0, 20, 30, 40, 100, 500, 7],
        revenue_q=[10.0, 10, 10, 10, 10, 90, 7])
    daily = ci.Daily(table, p)
    np.testing.assert_allclose(daily.item("bp_ia")[:, 0], [-0.3, -0.2, -0.1, 0, 0.6, 4.6, NONE], atol=1e-7)                                   # mean 0.4 of a value of 100
    np.testing.assert_allclose(daily.item("industry_concentration")[:, 0], [0.325] * 6 + [NONE], rtol=1e-6)                                  # (1 + 4 + 9 + 16 + 100) / 400
    np.testing.assert_allclose(daily.item("industry_concentration_q")[:, 0], [0.2] * 6 + [NONE], rtol=1e-6)
    np.testing.assert_array_equal(daily.item("sin")[:, 0], [1, 0, 0, 0, 0, 0, NONE])
    fewer = ci.Daily(table.assign(equity=table["equity"].where(table.index != 2), revenue_ttm=table["revenue_ttm"].where(table.index != 2, -1.0)), p)
    assert np.isnan(fewer.item("bp_ia")).all() and np.isnan(fewer.item("industry_concentration")).all()


def test_the_growth_ranks_by_hand():
    """Three stocks of the universe with three growths each, two of them equal; one without, one outside the universe."""
    names, day, one = [f"00000{k}.SZ" for k in range(5)], pd.Timestamp("2019-09-30"), np.ones((5, 1))
    p = ci.Prices(pd.Index(names), pd.DatetimeIndex([day]), one, one, one, one, one > 0, np.array([1, 1, 1, 1, 0], bool)[:, None], one * 0, one.astype(int), one.astype(int), one > 0, None)
    table = pd.DataFrame(np.nan, index=range(5), columns=ci.COLUMNS).assign(symbol=names, available_at=day, report_period=pd.Timestamp("2019-06-30"),
        ann_date=day - pd.Timedelta(days=30), report_available_at=day, sales_growth_1=[0.1, 0.2, 0.3, NONE, 9], sales_growth_2=[0.5, 0.1, 0.1, NONE, 9],
        sales_growth_3=[-0.2, 0.4, 0.0, NONE, 9])
    x = ci.Daily(table, p).item("sales_growth_rank")[:, 0]
    np.testing.assert_allclose(x, [(5 * 1 + 4 * 3 + 3 * 1) / 3, (5 * 2 + 4 * 1.5 + 3 * 3) / 3, (5 * 3 + 4 * 1.5 + 3 * 2) / 3, NONE, NONE], rtol=1e-6)


def test_the_three_growths_are_of_four_quarters_each(world):
    """On 2019-09-30 the newest quarter is the second of 2019: the years end in June."""
    daily, _, (_, readings, *_) = world
    sales = readings[readings["symbol"].eq("000001.SZ")].set_index("report_period")["revenue"]
    y = [sales[pd.Timestamp(f"{year}-06-30")] + sales[pd.Timestamp(f"{year - 1}-12-31")] - sales[pd.Timestamp(f"{year - 1}-06-30")] for year in (2019, 2018, 2017, 2016)]
    p, row = daily.prices, daily.prices.symbols.get_loc("000001.SZ")
    at = daily.table.iloc[daily.at[row, p.sessions.get_loc(pd.Timestamp("2019-09-30"))]]
    assert [at[n] for n in ci.YEARLY_GROWTH] == pytest.approx([y[0] / y[1] - 1, y[1] / y[2] - 1, y[2] / y[3] - 1])
    assert _missing(world, revenue={"2016-03-31": NONE}) == {"sales_growth_rank"} and _missing(world, total_assets={"2015-06-30": NONE}) == set()


def test_the_shares_of_a_quarter_are_those_known_when_the_accounts_changed():
    """1,000 shares, 1 for 1 given on 10 April, 100 more issued on 28 June, told on 20 August."""
    d = pd.Timestamp
    shares = pd.DataFrame({"symbol": "a", "effective_date": [d("2018-01-01"), d("2018-04-10"), d("2018-06-28")], "available_at": [d("2018-01-01"), d("2018-04-10"), d("2018-08-20")],
                           "notice_date": d("2018-01-01"), "total_shares": [1000.0, 2000, 2100], "quality_status": "OK"})
    splits = pd.DataFrame({"symbol": ["a"], "trade_date": [d("2018-04-10")], "ca_share_ratio": [1.0]})
    ends, days = [d("2018-03-31"), d("2018-06-30"), d("2018-06-30"), d("2017-12-31")], [d("2018-08-15"), d("2018-08-15"), d("2018-08-20"), d("2018-08-20")]
    found = ci._shares_then(shares, splits, pd.Series(["a"] * 4), np.array(ends, "datetime64[ns]"), np.array(days, "datetime64[ns]"))
    np.testing.assert_allclose(found, [1000, 1000, 1050, NONE])                                             # in shares of before the bonus
    # what was given before 2012 is in no panel: a quarter that ended before it has no number of shares
    old = shares.head(1).assign(effective_date=d("2010-01-01"), available_at=d("2010-01-01"))
    found = ci._shares_then(old, splits, pd.Series(["a"] * 2), np.array(["2011-09-30", "2011-12-31"], "datetime64[ns]"), np.array(["2013-05-02"] * 2, "datetime64[ns]"))
    np.testing.assert_allclose(found, [NONE, 1000])


def test_the_long_statistics_need_their_minimum(world):
    """The newest quarter on 2019-09-30 is the second of 2019, the last of the twelve the third of 2016. A profit to 30 September that is not read takes away two quarters,
    one to 31 December one."""
    def without(*ends: str) -> set[str]:
        return _missing(world, net_profit_parent=dict.fromkeys(ends, NONE))

    assert "roa_volatility" not in without("2016-09-30", "2017-09-30") and "roa_volatility" in without("2016-09-30", "2017-09-30", "2018-12-31")          # eight, then seven
    assert "sue" not in without("2016-09-30") and "sue" in without("2016-09-30", "2017-12-31")               # six changes, then five


def test_the_answer_to_an_announcement_is_known_at_the_close_of_the_session_after_it(world):
    """Not on the evening of the announcement: until the close after it the two items are those of the report before."""
    daily, *_ = world
    table, p = daily.table, daily.prices
    i, seen = p.symbols.get_loc("000001.SZ"), 0
    own = table[table["symbol"].eq("000001.SZ") & (table["available_at"] >= "2017-01-01") & table["report_period"].dt.month.isin((6, 9))]
    for published in own["ann_date"]:
        zero = int(p.sessions.searchsorted(published))
        for name in ("announcement_return", "announcement_turnover"):
            x = daily.item(name)[i]
            if p.traded[i, zero - 29:zero + 3].all():
                assert x[zero - 1] == x[zero] != x[zero + 1] == x[zero + 2]
                seen += 1
    assert seen >= 8


def test_the_month_before_an_announcement_needs_fifteen_sessions_with_a_trade(world):
    daily, *_ = world
    p = daily.prices
    i, first = p.symbols.get_loc("000001.SZ"), pd.Timestamp("2019-04-01")
    published = daily.table.loc[daily.table["symbol"].eq("000001.SZ") & (daily.table["ann_date"] >= first), "ann_date"].min()
    zero = int(p.sessions.searchsorted(published))
    turnover = np.full(p.close.shape, 0.01)
    turnover[i, zero - 29:zero - 9] = np.arange(1, 21) / 100
    turnover[i, zero - 1:zero + 2] = 0.3
    for halted, expected in ((0, 0.3 / 0.105 - 1), (5, 0.3 / 0.13 - 1), (6, NONE)):
        traded = np.ones(p.close.shape, bool)
        traded[i, zero - 29:zero - 29 + halted] = False
        x = ci.Daily(daily.table, dataclasses.replace(p, turnover=np.where(traded, turnover, 0), traded=traded)).item("announcement_turnover")
        assert x[i, zero + 1] == pytest.approx(expected, nan_ok=True)
    traded = np.ones(p.close.shape, bool)
    traded[i, zero] = False                      # and no session without one around it
    assert np.isnan(ci.Daily(daily.table, dataclasses.replace(p, turnover=turnover, traded=traded)).item("announcement_turnover")[i, zero + 1])


def test_the_return_of_an_announcement_needs_three_sessions_with_a_trade(world):
    daily, *_ = world
    p = daily.prices
    i = p.symbols.get_loc("000001.SZ")
    published = daily.table.loc[daily.table["symbol"].eq("000001.SZ") & (daily.table["ann_date"] >= "2019-04-01"), "ann_date"].min()
    zero = int(p.sessions.searchsorted(published))
    for halted, there in ((0, True), (1, True), (2, False)):
        traded = np.ones(p.close.shape, bool)
        traded[i, zero - 2:zero - 2 + halted] = False
        assert np.isfinite(ci.Daily(daily.table, dataclasses.replace(p, traded=traded)).item("announcement_return")[i, zero + 1]) == there


def test_a_session_without_a_trade_has_no_part_in_the_return_of_an_announcement(world):
    """The stock is halted while the others double: only its own three sessions count, the last after the halt with all that came in between."""
    daily, *_ = world
    p = daily.prices
    i = p.symbols.get_loc("000001.SZ")
    published = daily.table.loc[daily.table["symbol"].eq("000001.SZ") & (daily.table["ann_date"] >= "2019-04-01"), "ann_date"].min()
    zero = int(p.sessions.searchsorted(published))
    close, traded = np.full(p.close.shape, 10.0), np.ones(p.close.shape, bool)
    close[:, zero:] = 20.0
    close[i, zero - 1:] = 10.1, *[10.1] * (close.shape[1] - zero)
    close[i, zero + 1:] = 11.11
    traded[i, zero] = False
    x = ci.Daily(daily.table, dataclasses.replace(p, close=close, factor=np.ones(close.shape), traded=traded, total_shares=np.ones(close.shape),
                                                  universe=np.arange(len(close))[:, None].repeat(close.shape[1], 1) != i)).item("announcement_return")
    assert x[i, zero + 1] == pytest.approx(0.01 + 0.10)


def test_a_year_with_negative_sales_has_no_margin(world):
    lost = _missing(world, revenue={"2018-06-30": -1e6})                         # the year to June 2018, not the one after it
    assert {"margin_change_ttm_ia", "revenue_growth_ttm"} <= lost and lost.isdisjoint({"margin_ttm", "asset_turnover_change_ttm_ia"})


def test_a_year_with_a_loss_has_its_accruals(world):
    """Over the size of the loss, not over the loss."""
    daily = _changed(world, net_profit_parent={"2019-06-30": -5e8})
    at = _values(daily, "000001.SZ", "2019-09-30")
    assert at["ep_ttm"] < 0 and at["percent_accruals"] == pytest.approx(-at["accruals_ttm"] / at["margin_ttm"] / at["asset_turnover_ttm"])


CATALOGUE = Path(__file__).parents[2] / "configs/alpha_c37_catalogue.csv"


@pytest.mark.skipif(not CATALOGUE.exists(), reason="the item-by-item table is not on this branch")
def test_the_items_are_those_of_the_item_by_item_table():
    rows = pd.read_csv(CATALOGUE, dtype=str, keep_default_na=False)
    wanted = rows.loc[rows["group"].eq("甲") & rows["verdict"].eq("in"), "columns"].str.split(r"[,;\s]+", regex=True).explode()
    assert sorted(wanted) == sorted(set(ci.ITEMS) - {"days_since_report"})


def test_an_announcement_says_nothing_a_year_after_its_quarter(world):
    late = _changed(world, drop=pd.Timestamp("2019-06-30"))
    p, reports = late.prices, late.table
    gone = ci.Daily(reports[~(reports["symbol"].eq("000001.SZ") & (reports["report_period"] > "2019-03-31"))], p)
    x = gone.item("announcement_return")[p.symbols.get_loc("000001.SZ")]
    assert np.isfinite(x[p.sessions.get_loc(pd.Timestamp("2020-03-31"))]) and np.isnan(x[p.sessions.get_loc(pd.Timestamp("2020-04-01"))])


def test_two_reports_of_one_period_or_known_on_their_own_day_are_refused(world):
    reports, readings, panel, shares, *_ = world[2]
    with pytest.raises(ValueError, match="one row"):
        ci.events(pd.concat([reports, reports.head(1)]), readings, shares, _splits(panel))
    with pytest.raises(ValueError, match="after the day"):
        ci.events(reports.assign(available_at=reports["ann_date"]), readings, shares, _splits(panel))


def test_every_item_has_a_unit_a_paper_and_a_place():
    assert set(ci.UNITS) == set(ci.ITEMS) and all(i.paper and i.formula for i in ci.ITEMS.values())
    assert {*ci.OVER_ME, *ci.FROM_PRICES, *ci.IN_INDUSTRY, *ci.AT_EVENTS} == set(ci.ITEMS) and not set(ci.STEPS) & set(ci.ITEMS) and set(ci.COLUMNS) >= {*ci.OVER_ME.values(), *ci.AT_EVENTS}
    assert not check_window("2012-01-04", str(LAST_DAY.date()))


# -- the loader --------------------------------------------------------------------------------

@pytest.fixture
def stored(tmp_path, monkeypatch, world):
    daily, *_ = world
    folder = tmp_path / ci.FOLDER
    folder.mkdir(parents=True)
    daily.table.to_parquet(folder / "company_events.parquet", index=False)
    for name in ci.READ_AGAIN:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    (folder / "company_events.manifest.json").write_text(ci.json.dumps({"extra": {"inputs_sha256": {n: ci.hash_file(tmp_path / n) for n in ci.READ_AGAIN}}}))
    monkeypatch.setattr(ci, "read_prices", lambda data, last: daily.prices.until(last))
    return tmp_path, ci.hash_file(folder / "company_events.parquet")


def test_the_loader_gives_the_grid_of_the_study(stored, world):
    data, sha = stored
    symbols, sessions = pd.Index(["600005.SH", "688001.SH", "000001.SZ"]), pd.DatetimeIndex(["2019-09-30", "2019-10-05", "2020-05-06"])         # a stock and a Saturday nobody has
    found = ci.load(data, symbols, sessions, ("bp", "announcement_return"), sha256=sha)
    assert list(found) == ["bp", "announcement_return"]
    for name, x in found.items():
        assert x.dtype == np.float32 and np.isnan(x[1]).all() and np.isnan(x[:, 1]).all()
        for i in (0, 2):
            np.testing.assert_array_equal(x[i, [0, 2]], [np.float32(_values(world[0], symbols[i], str(d.date()))[name]) for d in sessions[[0, 2]]])


def test_the_loader_refuses_what_was_not_checked(stored):
    data, sha = stored
    symbols, sessions = pd.Index(["000001.SZ"]), pd.DatetimeIndex(["2019-09-30"])
    with pytest.raises(ValueError, match="sha256"):
        ci.load(data, symbols, sessions)
    for wrong, message in (({"sessions": pd.DatetimeIndex(["2025-09-01"])}, "up to"), ({"sessions": sessions.tz_localize("UTC")}, "time zone"),
                           ({"symbols": symbols.repeat(2)}, "repeats"), ({"sessions": sessions.repeat(2)}, "repeats")):
        with pytest.raises(ValueError, match=message):
            ci.load(data, **{"symbols": symbols, "sessions": sessions, "sha256": sha, **wrong})
    (data / ci.READ_AGAIN[0]).write_text("another")
    with pytest.raises(ValueError, match="not the files"):
        ci.load(data, symbols, sessions, sha256=sha)


# -- the shares at the start of a window, by hand ------------------------------------------------
# Rows of the share table (in effect, known, shares) and of the panel; the days between are quiet. The first four are those of the data audit.

def _one_stock(day: str, starts: dict[int, str], known: list[tuple[str, str, float]], factor: list[tuple[int, float]], bonus=(), quiet=(), without=(), recorded=()):
    """Both programs on one stock whose day j - n is ``starts[n]``: the days from the last start on are real ones in number only. ``factor``, ``bonus``,
    ``quiet`` (no trade), ``without`` (no row) and ``recorded`` are given in sessions before the day."""
    longest = max(starts)
    dates = {0: pd.Timestamp(day), **{n: pd.Timestamp(d) for n, d in starts.items()}}
    sessions = []
    for older, newer in zip(sorted(dates, reverse=True), sorted(dates, reverse=True)[1:]):                # evenly spread between the days that matter
        sessions += list(pd.date_range(dates[older], dates[newer], periods=older - newer + 1).normalize()[:-1])
    sessions = pd.DatetimeIndex([*pd.bdate_range(end=dates[longest] - pd.Timedelta(days=1), periods=5), *sessions, dates[0]])
    n, at = len(sessions), lambda ago: len(sessions) - 1 - ago
    assert sessions.is_unique
    close, factors, traded, split, row = np.full((1, n), 10.0), np.ones((1, n)), np.ones((1, n), bool), np.zeros((1, n)), np.zeros((1, n), bool)
    for ago, x in factor:
        factors[0, max(at(ago), 0):] = x
    for ago, x in bonus:
        split[0, at(ago):] += math.log(1 + x)
    for ago in recorded:
        row[0, at(ago)] = True
    for first, last in quiet:
        traded[0, at(first):at(last) + 1] = False
    for first, last in without:
        for x in (close, factors):
            x[0, max(at(first), 0):at(last) + 1] = NONE
        traded[0, max(at(first), 0):at(last) + 1] = False
    shares = pd.DataFrame(known, columns=["effective_date", "available_at", "total_shares"]).assign(symbol="000001.SZ", quality_status="OK", notice_date=lambda x: x["available_at"])
    shares = shares.astype({"effective_date": "datetime64[ns]", "available_at": "datetime64[ns]"})
    table = pd.DataFrame(np.nan, index=[0], columns=ci.COLUMNS).assign(symbol="000001.SZ", report_period=pd.Timestamp("2014-12-31"), **dict.fromkeys(("available_at", "ann_date", "report_available_at"), sessions[0]))
    names = pd.Index(["000001.SZ"])
    p = ci.Prices(names, sessions, close, factors, close, ci.shares_asof(shares, sessions, names, "total_shares").T, traded, traded, split, *[np.zeros((1, n), int)] * 2, row, shares)
    second = issued(Company(None, None, shares, list(sessions), close[0], factors[0], close[0], traded[0], {}, split[0], row[0], None), n - 1)
    return {name: (float(ci.Daily(table, p).item(name)[0, -1]), second.get(name, NONE)) for name in ("share_growth_1y", "share_growth_20", "issuance_3y")}


@pytest.mark.parametrize("name, given, value", [
    ("share_growth_20", dict(day="2017-02-22", starts={20: "2017-01-18"}, factor=[(99, 3.413642)],                                       # 002352.SZ, was 16.92
                             known=[("2016-06-30", "2016-08-19", 233492300), ("2017-01-18", "2017-01-20", 4183678000)]), 0),
    ("share_growth_20", dict(day="2023-09-22", starts={20: "2023-08-25"}, factor=[(99, 4.185887)],                                       # 300140.SZ, was 5.1
                             known=[("2022-12-31", "2023-04-28", 427251000), ("2023-06-30", "2023-08-30", 2606198000)]), 0),
    ("share_growth_1y", dict(day="2016-12-20", starts={250: "2015-12-11"}, factor=[(999, 2.049454)],                                     # 002517.SZ, was 1.40
                             known=[("2015-06-30", "2015-08-20", 176799996), ("2015-12-01", "2015-12-16", 676799996), ("2016-11-03", "2016-11-03", 717505878)]), math.log(717505878 / 676799996)),
    ("issuance_3y", dict(day="2022-02-21", starts={750: "2019-01-15"}, factor=[(999, 1.707928), (250, 1.746677), (100, 1.773695)],       # 002755.SZ: known three days later
                         known=[("2018-05-31", "2018-05-31", 172278000), ("2019-01-09", "2019-01-18", 928160351)]), math.log(928160351 / 172278000 * 1.707928 / 1.773695)),
    # an older quarter told late, inside the window, does not take the place of the newer count; a count told after the day says nothing
    ("share_growth_1y", dict(day="2017-01-20", starts={250: "2016-01-12"}, factor=[(999, 1.0)],
                             known=[("2015-11-02", "2015-11-02", 130), ("2015-09-30", "2016-02-20", 100), ("2016-06-30", "2016-08-20", 143), ("2016-01-05", "2017-01-21", 143)]), math.log(1.1)),
    # halted at the start: the field is that of the last trade, before the shares and the factor changed
    ("issuance_3y", dict(day="2022-02-21", starts={750: "2019-01-15"}, factor=[(999, 1.0), (752, 2.0)], quiet=[(753, 740)],
                         known=[("2018-05-31", "2018-05-31", 100), ("2019-01-14", "2019-01-14", 300)]), math.log(3 / 2)),
    # the start in the halt between the two panels, the ratio of a bonus at its end taken off; then no row before it, no row at all, another factor and a record of it
    ("share_growth_1y", dict(day="2017-01-20", starts={250: "2016-01-12"}, factor=[(999, 1.0), (240, 1.5)], bonus=[(240, 0.5)], recorded=[240], without=[(252, 241)],
                             known=[("2015-06-30", "2015-08-20", 100), ("2016-02-01", "2016-02-01", 165)]), math.log(1.1)),
    ("share_growth_1y", dict(day="2017-01-20", starts={250: "2016-01-12"}, factor=[(999, 1.0)], without=[(252, 241)], known=[("2015-06-30", "2015-08-20", 100), ("2016-06-30", "2016-08-20", 110)]), math.log(1.1)),
    ("share_growth_1y", dict(day="2017-01-20", starts={250: "2016-01-12"}, factor=[(999, 1.0), (240, 1.5)], without=[(252, 241)], known=[("2015-06-30", "2015-08-20", 100)]), NONE),
    ("share_growth_1y", dict(day="2017-01-20", starts={250: "2016-01-12"}, factor=[(999, 1.0)], without=[(255, 241)], known=[("2015-06-30", "2015-08-20", 100)]), NONE),
    ("issuance_3y", dict(day="2019-01-20", starts={750: "2016-01-12"}, factor=[(999, 1.0)], without=[(752, 741)], known=[("2015-06-30", "2015-08-20", 100)]), NONE)])
def test_the_shares_at_the_start_of_a_window(name, given, value):
    first, second = _one_stock(**given)[name]
    assert first == pytest.approx(value, abs=1e-7, rel=1e-6, nan_ok=True) and second == pytest.approx(value, abs=1e-12, rel=1e-9, nan_ok=True)


def test_a_share_row_that_cannot_be_used_counts_nowhere(world):
    daily, _, (_, _, panel, shares, member, listed) = world
    row = shares.sort_values("effective_date").groupby("symbol").head(1).assign(notice_date=lambda x: x["available_at"], total_shares=7e8)
    found = _prices(panel, pd.concat([shares, row.assign(quality_status="REVIEW"), row.assign(total_shares=0.0), row.assign(total_shares=NONE)]), member, listed)
    assert (found.counts["total_shares"] != 7e8).all()
    np.testing.assert_array_equal(ci.shares_before(found, 20), ci.shares_before(daily.prices, 20))
    np.testing.assert_array_equal(found.total_shares, daily.prices.total_shares)
    np.testing.assert_array_equal(found.recorded, np.diff(found.split, prepend=0.0, axis=1) > 1e-9)        # the made-up panel has bonus shares and no other record
    assert found.recorded.any()


# -- three companies by hand, on 2023-06-15 ------------------------------------------------------
# Printed in the first filing of each period: end, day of the filing, session from which it counts, revenue, profit, cash flow (since January),
# assets, equity. Then close, adjustment factor and shares on the day and 20, 250 and 750 sessions before; the shares at the twelve quarter ends and
# the ex-days with bonus shares since; close and factor on the sessions -3..+1 of the announcement, the return of the universe on -2..+1, the
# turnover (%) of the sessions -29..+1.
# The expected values were worked out quarter by quarter in decimal arithmetic, without either program.

BY_HAND = [
    # a bank; million yuan. The reports of the third quarters print revenue and profit in a table our reader refuses
    ("601398.SH", 1000000, """
2023-03-31 2023-04-29 2023-05-04 227,596 90,164 1,105,614 42,033,895 3,581,383
2022-12-31 2023-03-31 2023-04-03 917,989 360,483 1,404,657 39,609,657 3,495,171
2022-09-30 2022-10-29 2022-10-31 711,392 265,822 1,842,551 39,550,661 3,409,851
2022-06-30 2022-08-31 2022-09-01 487,270 171,506 1,410,405 38,744,376 3,314,198
2022-03-31 2022-04-30 2022-05-05 249,467 90,633 1,207,219 37,296,465 3,336,786
2021-12-31 2022-03-31 2022-04-01 942,762 348,338 360,882 35,171,383 3,257,755
2021-09-30 2021-10-30 2021-11-01 712,093 251,821 966,450 35,398,066 3,146,096
2021-06-30 2021-08-28 2021-08-30 467,793 163,473 377,546 35,136,284 3,029,890
2021-03-31 2021-04-30 2021-05-06 234,191 85,730 612,669 34,367,549 2,977,677
2020-12-31 2021-03-27 2021-03-29 882,665 315,906 1,557,616 33,345,058 2,893,502
2020-09-30 2020-10-31 2020-11-02 - - 2,020,442 33,471,851 2,806,279
2020-06-30 2020-08-31 2020-09-01 448,456 148,790 1,873,733 33,112,010 2,730,866
2020-03-31 2020-04-29 2020-04-30 226,979 84,494 1,948,937 32,094,478 2,763,853
2019-12-31 2020-03-28 2020-03-30 855,164 312,224 694,521 30,109,436 2,676,186
2019-09-30 2019-10-26 2019-10-28 - - 1,375,207 30,426,381 2,654,896
2019-06-30 2019-08-30 2019-09-02 442,915 167,931 1,004,798 29,990,476 2,413,376
2019-03-31 2019-04-30 2019-05-06 235,501 82,005 1,044,774 29,246,572 2,413,627""",
     [(4.91, 2.1060131522893, 356406257089), (5.12, 2.1060131522893, 356406257089), (4.64, 1.9770583177243, 356406257089), (5.09, 1.7820207759997, 356406257089)],
     [356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089, 356406257089], [],
     [(4.75, 2.1060131522893), (4.75, 2.1060131522893), (4.72, 2.1060131522893), (4.95, 2.1060131522893), (4.99, 2.1060131522893)], [0.0051833049, 0.0131504136, 0.0058687414, -0.0056977253],
     """0.12560 0.10145 0.08227 0.07041 0.06007 0.07889 0.06374 0.07987 0.06714 0.08700 0.07437 0.11356 0.07263 0.04626 0.08914 0.06870
0.11863 0.08113 0.05619 0.13190 0.14660 0.10011 0.11795 0.11715 0.11357 0.14523 0.14872 0.09855 0.09285 0.27038 0.25328""",
     {"ep_ttm": 0.20572760849800073, "roe_ttm": 0.10789244500546334, "ep_q": 0.05152361878319659, "bp": 2.046557521944689, "sp_ttm": 0.5120806776181243, "sp_q": 0.130058222135003, "cfp_ttm": 0.7446204083967202, "cfp_q": 0.6317957750029404, "assets_to_market": 24.019990039848643, "market_leverage": 21.973432517903955, "roe_q": 0.02579673498092082, "roa_q": 0.002276313576762354, "profit_to_liabilities": 0.0023448142997783863, "margin_ttm": 0.40174843045223957, "margin_q": 0.39615810471185786, "asset_turnover_ttm": 0.02402688833914957, "asset_turnover_q": 0.005745972503624558, "sue": -0.0859875760869043, "sur": -1.198746573644871, "roe_change_4q": -0.002023957489814396, "roa_change_4q": -0.00030058253221351455, "revenue_growth_q": -0.08767091438947837, "revenue_growth_1q": 0.10164232781695764, "revenue_growth_ttm": -0.06463209183769329, "revenue_change_q_to_me": 0.01199973904028598, "earnings_change_q_to_me": -0.00026800693413467906, "margin_change_ttm": 0.03303549839735237, "asset_turnover_change_ttm": -0.004144877014130553, "increases": 0, "margin_change_4q": 0.032851535105457005, "asset_turnover_change_4q": -0.0013095439406651526, "asset_growth": 0.12702088522330468, "equity_growth": 0.07330317257384801, "equity_growth_q": 0.024666032076828288, "equity_change_to_assets": 0.006558181854500152, "liability_growth": 0.13229904204924905, "liability_growth_q": 0.0647392849506428, "liability_growth_3y": 0.27079183341510943, "book_leverage": 11.73677738460254, "share_growth_1y": 0.0, "share_growth_20": 0.0, "issuance_3y": -0.16704867105308602, "accruals_ttm": -0.025284916412319506, "absolute_accruals": 0.025284916412319506, "percent_accruals": -2.619448132572622, "roa_volatility": 0.00022550968080560353, "accrual_volatility": 0.017008111273437713, "cash_flow_volatility": 2.658332027560312, "announcement_return": 0.031989097566445905, "announcement_turnover": 1.462666147378092, "days_since_report": 47}),
    # an ordinary company; yuan
    ("600519.SH", 1, """
2023-03-31 2023-04-26 2023-04-27 38,755,812,096.89 20,794,882,754.55 5,244,796,293.93 258,390,782,822.05 218,275,691,302.62
2022-12-31 2023-03-31 2023-04-03 124,099,843,771.99 62,716,443,738.27 36,698,595,830.03 254,364,804,995.25 197,506,672,396.00
2022-09-30 2022-10-17 2022-10-18 87,160,232,759.05 44,399,815,583.54 9,405,337,008.75 247,756,923,862.35 206,708,774,990.38
2022-06-30 2022-08-03 2022-08-04 57,616,866,647.29 29,793,908,077.83 -11,163,941.30 239,849,179,963.43 192,103,061,138.03
2022-03-31 2022-04-27 2022-04-28 32,295,763,804.41 17,244,968,587.32 -6,876,059,093.79 251,301,891,385.48 206,782,990,983.25
2021-12-31 2022-03-31 2022-04-01 106,190,154,843.76 52,460,144,378.16 64,028,676,147.37 255,168,195,159.90 189,539,368,797.29
2021-09-30 2021-10-23 2021-10-25 74,642,203,802.55 37,266,174,159.97 36,752,297,355.92 224,702,253,941.13 174,348,400,992.47
2021-06-30 2021-07-31 2021-08-02 49,087,277,796.01 24,653,985,551.58 21,719,470,732.97 212,868,536,822.67 161,737,770,202.27
2021-03-31 2021-04-28 2021-04-29 27,270,884,813.14 13,954,462,085.61 -1,484,892,858.66 215,218,185,984.61 175,274,251,801.85
2020-12-31 2021-03-31 2021-04-01 94,915,380,916.72 46,697,285,429.81 51,669,068,693.03 213,395,810,527.46 161,322,735,087.56
2020-09-30 2020-10-26 2020-10-27 67,214,944,638.48 33,827,103,961.22 25,111,002,819.99 184,579,196,650.80 148,452,257,425.56
2020-06-30 2020-07-29 2020-07-30 43,952,804,663.50 22,601,655,085.51 12,620,963,440.03 172,197,875,165.58 137,226,533,893.55
2020-03-31 2020-04-28 2020-04-29 24,405,394,535.33 13,093,770,211.16 2,303,109,387.50 181,624,733,882.27 149,104,063,826.74
2019-12-31 2020-04-22 2020-04-23 85,429,573,467.25 41,206,471,014.43 45,210,612,632.56 183,042,372,042.50 136,010,349,875.11
2019-09-30 2019-10-16 2019-10-17 60,934,658,070.86 30,454,855,385.44 27,315,401,962.03 162,550,409,174.43 125,258,216,613.35
2019-06-30 2019-07-18 2019-07-19 39,487,788,339.74 19,951,025,609.22 24,086,920,146.43 165,121,648,977.73 114,754,893,638.01
2019-03-31 2019-04-25 2019-04-26 21,644,002,712.86 11,221,431,345.08 1,189,210,084.58 159,888,176,447.28 124,057,848,042.03""",
     [(1755.0, 7.8591118863223, 1256197800), (1691.0, 7.8591118863223, 1256197800), (1865.6, 7.677408321601699, 1256197800), (1313.0, 7.517966602024701, 1256197800)],
     [1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800, 1256197800], [],
     [(1725.47, 7.8591118863223), (1705.0, 7.8591118863223), (1730.38, 7.8591118863223), (1743.91, 7.8591118863223), (1757.92, 7.8591118863223)], [-0.0074393237, -0.0073861006, -0.0001692146, 0.0051833049],
     """0.15295 0.14047 0.21512 0.16312 0.24791 0.12203 0.13816 0.10166 0.12176 0.13741 0.12254 0.15330 0.21848 0.17049 0.15974 0.11840
0.10767 0.23418 0.23252 0.40682 0.23518 0.16902 0.24253 0.14579 0.11623 0.15830 0.14741 0.16105 0.16385 0.22204 0.20383""",
     {"ep_ttm": 0.030057852746726982, "roe_ttm": 0.32046329144580254, "ep_q": 0.009432380826075823, "bp": 0.0990079852693948, "sp_ttm": 0.05922084952818409, "sp_q": 0.017579304641268865, "cfp_ttm": 0.022144085207938646, "cfp_q": 0.002378994706700832, "assets_to_market": 0.11720384742213318, "market_leverage": 0.01819586215273838, "roe_q": 0.10528698854718363, "roa_q": 0.08175220135088392, "profit_to_liabilities": 0.5183805387675077, "margin_ttm": 0.5075552442458968, "margin_q": 0.5365616569345145, "asset_turnover_ttm": 0.519534060586118, "asset_turnover_q": 0.15236310737884404, "sue": 3.9802502008551683, "sur": 4.392200079475051, "roe_change_4q": 0.014303417710439519, "roa_change_4q": 0.014169450387294903, "revenue_growth_q": 0.20002772907318198, "revenue_growth_1q": 0.04916676256590201, "revenue_growth_ttm": 0.17394103622838486, "revenue_change_q_to_me": 0.0008238132661171055, "earnings_change_q_to_me": 0.0016102106811767775, "margin_change_ttm": 0.006268242323411106, "asset_turnover_change_ttm": 0.03552266633596664, "increases": 8, "margin_change_4q": 0.002591669670575206, "asset_turnover_change_4q": 0.023634046224911744, "asset_growth": 0.028208667262659488, "equity_growth": 0.05557855733067011, "equity_growth_q": 0.10515603677924465, "equity_change_to_assets": 0.04573264552848502, "liability_growth": -0.09891998326579082, "liability_growth_q": -0.29447047087932066, "liability_growth_3y": 0.2098767217487318, "book_leverage": 1.1837817636954082, "share_growth_1y": 0.0, "share_growth_20": 0.0, "issuance_3y": -0.04437790576452997, "accruals_ttm": 0.06942608585857252, "absolute_accruals": 0.06942608585857252, "percent_accruals": 0.26328452685796294, "roa_volatility": 0.009009640315851167, "accrual_volatility": 0.054028551327967606, "cash_flow_volatility": 0.39956238276339107, "announcement_return": 0.028686293410476987, "announcement_turnover": 0.1347108336484132, "days_since_report": 50}),
    # a year with a loss; yuan
    ("300498.SZ", 1, """
2023-03-31 2023-04-26 2023-04-27 19,970,495,410.54 -2,749,104,585.54 -537,737,542.13 97,524,279,919.88 35,947,475,361.10
2022-12-31 2023-04-26 2023-04-27 83,708,187,230.99 5,289,005,087.07 11,074,527,590.93 98,084,496,887.78 39,703,317,497.37
2022-09-30 2022-10-26 2022-10-27 55,860,830,413.20 685,536,125.98 6,216,423,335.30 98,349,847,899.59 36,030,739,510.40
2022-06-30 2022-08-19 2022-08-22 31,535,463,185.46 -3,523,526,009.23 696,392,870.33 95,165,990,846.28 30,249,174,419.10
2022-03-31 2022-04-27 2022-04-28 14,585,587,089.70 -3,763,303,216.06 -406,810,344.95 93,372,702,475.35 28,948,974,574.41
2021-12-31 2022-04-16 2022-04-18 64,954,064,169.73 -13,404,359,150.48 766,161,193.39 96,788,366,471.74 32,447,675,324.92
2021-09-30 2021-10-28 2021-10-29 46,569,216,451.02 -9,701,319,910.97 -1,467,185,866.33 99,440,422,153.88 36,058,172,047.12
2021-06-30 2021-08-19 2021-08-20 30,629,895,909.85 -2,497,667,942.51 -2,711,570,476.82 103,454,231,519.02 42,864,061,761.26
2021-03-31 2021-04-22 2021-04-23 16,816,122,517.17 543,520,551.33 -1,705,958,626.52 90,726,167,150.72 46,059,540,400.40
2020-12-31 2021-04-22 2021-04-23 74,923,760,203.84 7,425,874,792.56 8,465,248,850.62 80,500,122,647.49 45,787,966,276.50
2020-09-30 2020-10-30 2020-11-02 55,442,473,085.86 8,241,484,078.37 5,909,661,973.58 77,644,944,065.68 46,783,665,313.52
2020-06-30 2020-08-20 2020-08-21 35,956,892,340.06 4,153,337,538.35 3,971,893,791.19 65,683,598,622.56 44,460,574,299.20
2020-03-31 2020-04-24 2020-04-27 17,449,486,838.33 1,892,158,223.03 1,108,504,769.60 68,525,239,322.36 47,009,899,623.45
2019-12-31 2020-04-24 2020-04-27 73,120,412,619.72 13,967,204,890.30 18,302,933,001.02 65,578,924,453.61 45,111,890,788.78
2019-09-30 2019-10-23 2019-10-24 48,288,664,097.14 6,085,005,458.30 8,890,168,474.01 58,132,070,668.13 37,188,954,703.17
2019-06-30 2019-08-21 2019-08-22 30,434,985,788.86 1,382,933,353.24 2,805,255,600.56 53,485,586,597.73 34,151,708,375.58
2019-03-31 2019-04-25 2019-04-26 13,972,281,224.20 -460,457,980.32 -436,357,843.09 53,090,022,645.70 34,456,591,486.18""",
     [(16.81, 2.0743165850919, 6554141757), (18.35, 2.049954060721, 6554141099), (18.26, 2.0381862417731, 6351828223), (28.08, 1.587456029972, 5311509547)],
     [6554141099, 6554141037, 6546257327, 6457177904, 6351828223, 6351814344, 6351792072, 6373463840, 6373463840, 6373463840, 6373463840, 6373811456], [('2020-06-11', 0.2)],
     [(20.95, 2.049954060721), (20.41, 2.049954060721), (20.69, 2.049954060721), (20.2, 2.049954060721), (20.07, 2.049954060721)], [-0.0074393237, -0.0073861006, -0.0001692146, 0.0051833049],
     """0.94600 1.19876 0.70292 0.47495 0.34186 0.57479 0.50467 0.43324 1.07586 1.10498 0.64041 0.35982 1.58642 1.27179 2.17043 0.79593
0.78699 0.61500 0.66015 0.70927 0.54056 0.59488 0.52797 0.51672 0.53466 0.69943 0.55340 0.59756 0.39176 0.56661 0.40218""",
     {"ep_ttm": 0.05721077090423556, "roe_ttm": 0.2177349564278466, "ep_q": -0.024952135403176694, "bp": 0.3262757907903807, "sp_ttm": 0.8086498401663211, "sp_q": 0.18126138531555055, "cfp_ttm": 0.09932914166285531, "cfp_q": -0.004880752821545924, "assets_to_market": 0.8851751404649296, "market_leverage": 0.558899349674549, "roe_q": -0.06924118080868442, "roa_q": -0.02802792156527339, "profit_to_liabilities": -0.044645132290288936, "margin_ttm": 0.07074850950625129, "margin_q": -0.13765830686849567, "asset_turnover_ttm": 0.9541664018490865, "asset_turnover_q": 0.2036050144946816, "sue": 0.14763209344933387, "sur": 0.9303114760521535, "roe_change_4q": 0.04673949202459438, "roa_change_4q": 0.010853850627449778, "revenue_growth_q": 0.36919379986032214, "revenue_growth_1q": -0.28285849385238415, "revenue_growth_ttm": 0.4204094912760145, "revenue_change_q_to_me": -0.07149401060242026, "earnings_change_q_to_me": 0.009205332415347354, "margin_change_ttm": 0.3531175546320094, "asset_turnover_change_ttm": 0.2520041012830364, "increases": 4, "margin_change_4q": 0.12035689628486634, "asset_turnover_change_4q": 0.050785680797546, "asset_growth": 0.044462432107777956, "equity_growth": 0.2417529770770001, "equity_growth_q": -0.09459769039498506, "equity_change_to_assets": 0.07495232119406177, "liability_growth": -0.044190602359079886, "liability_growth_q": 0.05473724925973199, "liability_growth_3y": 1.0515190951568172, "book_leverage": 2.712966041153877, "share_growth_1y": 0.031354498523617366, "share_growth_20": 1.0039454294024805e-07, "issuance_3y": -0.05727788863777622, "accruals_ttm": -0.04969757277171072, "absolute_accruals": 0.04969757277171072, "percent_accruals": -0.7361965254605849, "roa_volatility": 0.040866583407976324, "accrual_volatility": 0.03277610780541606, "cash_flow_volatility": 0.1039227693771265, "announcement_return": -0.03236413919550648, "announcement_turnover": -0.46501091565688973, "days_since_report": 50}),
]


@pytest.mark.parametrize("symbol, unit, filings, size, ends, bonus, around, market, turnover, expected", BY_HAND, ids=[x[0] for x in BY_HAND])
def test_three_companies_by_hand(symbol, unit, filings, size, ends, bonus, around, market, turnover, expected):
    rows = [line.split() for line in filings.strip().splitlines()]
    f = pd.DataFrame([[NONE if x == "-" else float(x.replace(",", "")) * unit for x in r[3:]] for r in rows], columns=ci.FIGURES)
    f = f.assign(symbol=symbol, **{c: pd.to_datetime([r[i] for r in rows]) for i, c in enumerate(("report_period", "ann_date", "available_at"))})
    day = pd.Timestamp("2023-06-15")
    calendar = pd.bdate_range("2019-12-02", day)
    sessions = calendar[~calendar.isin(pd.bdate_range("2022-10-03", "2022-10-07"))]
    zero, n, j = int(sessions.searchsorted(f["ann_date"].iloc[0])), len(sessions), len(sessions) - 1
    close, factor, shares, traded = np.full((2, n), 10.0), np.ones((2, n)), np.full((2, n), 1e9), np.ones((2, n), bool)
    for ago, (c, a, s) in zip((0, 20, 250, 750), size):
        close[0, j - ago], factor[0, j - ago], shares[0, j - ago] = c, a, s
    for k, (c, a) in enumerate(around):
        close[0, zero - 3 + k], factor[0, zero - 3 + k] = c, a
    for k, r in enumerate(market):               # the other stock is the universe
        close[1, zero - 2 + k:] = close[1, zero - 3 + k] * (1 + r)
    turns = np.full((2, n), 0.01)
    turns[0, zero - 29:zero + 2] = [float(x) / 100 for x in turnover.split()]
    splits = pd.DataFrame(bonus, columns=["trade_date", "ca_share_ratio"]).assign(symbol=symbol, trade_date=lambda x: pd.to_datetime(x["trade_date"]))
    given = np.zeros((2, n))
    for when, ratio in zip(splits["trade_date"], splits["ca_share_ratio"]):
        given[0, sessions.get_loc(when):] += math.log(1 + ratio)
    outside = np.full((2, n), -1)
    quarters = [pd.Timestamp("2023-03-31") - pd.offsets.QuarterEnd(k) for k in range(12)]
    known = pd.DataFrame([(d, c) for d, c in zip(quarters, ends)] + [(sessions[j - ago], x[2]) for ago, x in zip((0, 20, 250, 750), size)],
                         columns=["effective_date", "total_shares"]).assign(symbol=symbol, quality_status="OK", available_at=lambda x: x["effective_date"], notice_date=day)
    p = ci.Prices(pd.Index([symbol, "other"]), sessions, close, factor, turns, shares, traded, np.array([[False], [True]]).repeat(n, 1), given, outside, outside, outside == 0, known)
    daily = ci.Daily(ci.events(f[["symbol", "report_period", "ann_date", "available_at"]], f, known, splits), p)
    company = Company(f, f, known, list(sessions), close[0], factor[0], turns[0], traded[0], dict(zip(sessions[zero - 2:zero + 2], market)), given[0], np.zeros(n, bool), None)
    second = plain(company, day)
    for name, value in expected.items():
        assert float(daily.item(name)[0, j]) == pytest.approx(value, rel=1e-6, abs=1e-12, nan_ok=True), name
        assert second[name] == pytest.approx(value, rel=1e-6, abs=1e-12, nan_ok=True), name
