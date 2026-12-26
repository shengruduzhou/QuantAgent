"""The company characteristics: against a second, plain program, against figures printed in filings, and against planted faults."""
from __future__ import annotations

import functools
import math
import statistics

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import check_window
from quantagent.factors import company_items as ci
from quantagent.factors import fields
from quantagent.factors.company_fields import LAST_DAY

NONE = float("nan")


# -- the plain program: one company, one day, no arrays -------------------------------

class Company:
    """What is known of one company, as dictionaries. ``market``: {day: equally weighted return of the universe}."""

    def __init__(self, reports, readings, shares, days, close, factor, turnover, traded, market, split, membership):
        self.reports = [] if reports is None else [(r.report_period, r.ann_date, r.available_at) for r in reports.itertuples()]
        self.figures = {} if readings is None else {(r.report_period, f): (float(getattr(r, f)), r.available_at) for r in readings.itertuples() for f in ci.FIGURES}
        self.by_month = {(period.year, period.month, f): x for (period, f), x in self.figures.items()}
        self.shares = [] if shares is None else [(r.available_at, r.effective_date, r.notice_date, r.total_shares) for r in shares.itertuples()
                                                 if r.quality_status == "OK" and r.total_shares > 0]
        self.days, self.close, self.factor, self.turnover, self.traded, self.market = days, close, factor, turnover, traded, market
        self.split = split
        self.industries = [] if membership is None else sorted((r.start_date, r.end_date, r.available_at, r.industry) for r in membership.itertuples())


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


def industry_on(c: Company, day: pd.Timestamp) -> str | None:
    """The newest membership that is in force and known. One that ended stays until an adjoining one is known."""
    known = [n for n, r in enumerate(c.industries) if max(r[0], r[2]) <= day]
    if not known:
        return None
    n = known[-1]
    _, end, _, name = c.industries[n]
    if pd.isna(end) or end >= day:
        return name
    return name if n + 1 < len(c.industries) and not any(end < d < c.industries[n + 1][0] for d in c.days) else None


def with_industry(own: dict[str, float], peers: list[dict[str, float]]) -> dict[str, float]:
    """``peers``: what ``plain`` says of every stock of the universe in the industry on that day, the company among them when it is there."""
    def there(name: str) -> list[float]: return [x[name] for x in peers if not math.isnan(x[name])]
    for name, base in (("bp_ia", "bp"), ("cfp_ia", "cfp_ttm"), ("margin_change_ia", "margin_change_4q"), ("asset_turnover_change_ia", "asset_turnover_change_4q")):
        own[name] = own[base] - mean(there(base)) if len(there(base)) >= 5 else NONE
    sales = [x for x in there("sales") if x > 0]
    own["industry_concentration"] = sum((x / sum(sales)) ** 2 for x in sales) if own["current"] and len(sales) >= 5 else NONE
    return own


def yearly_growth(c: Company, day: pd.Timestamp) -> tuple[float, float, float] | None:
    """Growth of the yearly revenue of the newest three years with a December that is over at the newest report, or None."""
    known = [r[0] for r in c.reports if r[2] <= day]
    if not known or (day - max(known)).days > 300 or max(known) < due(day):
        return None
    last = max(known).year if max(known).month == 12 else max(known).year - 1

    def figure(name: str, year: int, month: int) -> float:
        value, since = c.by_month.get((year, month, name), (NONE, day))
        return value if since <= day else NONE

    sales = [figure("revenue", last - n, 12) for n in range(4)]
    if not all(x > 0 for x in sales):
        return None
    assets = [figure("total_assets", last - 4, 12)] + [figure("total_assets", year, month) for year in range(last - 3, last + 1) for month in (3, 6, 9, 12)]
    for before, after in zip(assets, assets[1:]):
        if not (before > 0 and after > 0 and after < 2 * before and before < 2 * after):
            return None
    return sales[0] / sales[1] - 1, sales[1] / sales[2] - 1, sales[2] / sales[3] - 1


def with_growth_rank(own: dict[str, float], growth: tuple | None, universe: list[tuple | None]) -> dict[str, float]:
    """``universe``: ``yearly_growth`` of every stock of the universe on that day; ``growth`` is None for a stock outside it."""
    three = [g for g in universe if g is not None]
    if growth is None:
        return own
    own["sales_growth_rank"] = 0.0
    for n, weight in enumerate((3, 2, 1)):
        below, same = sum(g[n] < growth[n] for g in three), sum(g[n] == growth[n] for g in three)
        own["sales_growth_rank"] += weight * (below + (same + 1) / 2) / len(three)
    return own


def over(a: float, b: float) -> float:
    return a / b if b > 0 else NONE


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def plain(c: Company, day: pd.Timestamp) -> dict[str, float]:
    out = dict.fromkeys(ci.ITEMS, NONE) | {"sales": NONE, "current": False}
    j = c.days.index(day)
    known = [r for r in c.reports if r[2] <= day]
    if not known or math.isnan(c.close[j]):
        return out
    newest, published, _ = max(known)
    out["days_since_report"] = float((day - published).days)
    if (day - newest).days > 300 or newest < due(day):
        return out
    out["current"] = True

    def figure(name: str, k: int) -> float:
        value, since = c.figures.get((back(newest, k), name), (NONE, day))
        return value if since <= day else NONE

    def single(name: str, k: int) -> float:
        return figure(name, k) if back(newest, k).month == 3 else figure(name, k) - figure(name, k + 1)

    def ni(k): return single("net_profit_parent", k)
    def rev(k): return single("revenue", k)
    def cfo(k): return single("operating_cash_flow", k)
    def ta(k): return figure("total_assets", k) if figure("total_assets", k) > 0 else NONE
    def eq(k): return figure("equity_parent", k)

    def one_company(*quarters: int) -> bool:
        return all(ta(k) / ta(k + 1) < 2 and ta(k) / ta(k + 1) > 0.5 for k in quarters)

    def ttm(x) -> float: return x(0) + x(1) + x(2) + x(3)

    def shares_on(when: pd.Timestamp) -> float:
        seen = [s for s in c.shares if s[0] <= when]
        return max(seen, key=lambda s: (s[1], s[0], s[2]))[3] if seen else NONE

    def value_on(i: int) -> float: return c.close[i] * shares_on(c.days[i])
    me = value_on(j)

    if one_company(0):
        out |= {"bp": over(eq(0), me), "earnings_yield_q": over(ni(0), me), "roe_q": over(ni(0), eq(1)), "roa_q": over(ni(0), ta(1)),
                "asset_turnover_q": over(rev(0), ta(1)), "market_leverage": over(ta(0) - eq(0), me),
                "sp_q": over(rev(0), me), "cfp_q": over(cfo(0), me), "assets_to_market": over(ta(0), me), "book_leverage": over(ta(0), eq(0))}
    if one_company(0, 1, 2, 3):
        assets = mean(ta(k) for k in (1, 2, 3, 4))
        out |= {"ep_ttm": over(ttm(ni), me), "sp_ttm": over(ttm(rev), me), "cfp_ttm": over(ttm(cfo), me), "roe_ttm": over(ttm(ni), mean(eq(k) for k in (1, 2, 3, 4))),
                "cash_roa_ttm": over(ttm(cfo), assets), "margin_ttm": over(ttm(ni), ttm(rev)), "asset_growth": over(ta(0), ta(4)) - 1,
                "equity_growth": over(eq(0), eq(4)) - 1, "leverage_change_4q": over(ta(0), eq(0)) - over(ta(4), eq(4)),
                "accruals_ttm": over(ttm(ni) - ttm(cfo), assets), "percent_accruals": over(ttm(ni) - ttm(cfo), sum(abs(ni(k)) for k in range(4))),
                "sales": ttm(rev), "profit_to_liabilities": over(ttm(ni), ta(0) - eq(0)), "roa_ttm": over(ttm(ni), assets), "asset_turnover_ttm": over(ttm(rev), assets), "absolute_accruals": abs(over(ttm(ni) - ttm(cfo), assets)),
                "liability_growth": over(ta(0) - eq(0), ta(4) - eq(4)) - 1}
    if one_company(*range(8)):
        out["revenue_growth_ttm"] = over(ttm(rev), rev(4) + rev(5) + rev(6) + rev(7)) - 1
    if one_company(0, 4):
        out |= {"roe_change_4q": over(ni(0), eq(1)) - over(ni(4), eq(5)), "roa_change_4q": over(ni(0), ta(1)) - over(ni(4), ta(5)),
                "revenue_growth_q": over(rev(0), rev(4)) - 1, "margin_change_4q": over(ni(0), rev(0)) - over(ni(4), rev(4)),
                "asset_turnover_change_4q": over(rev(0), ta(1)) - over(rev(4), ta(5))}
    if one_company(0, 1, 4, 5):
        out["profit_acceleration"] = (over(ni(0), ta(1)) - over(ni(4), ta(5))) - (over(ni(1), ta(2)) - over(ni(5), ta(6)))

    clean = 0                                    # quarters since the last one that was not of one company
    while clean < 16 and one_company(clean):
        clean += 1
    for name, x in (("sue", ni), ("sur", rev)):
        changes = [x(k) - x(k + 4) for k in range(8) if k + 4 < clean]
        there = [d for d in changes if not math.isnan(d)]
        if len(there) >= 6 and not math.isnan(changes[0]) and statistics.stdev(there) > 0:
            out[name] = changes[0] / statistics.stdev(there)
    for name, a, b in (("roa_volatility", ni, lambda k: ta(k + 1)), ("cash_roa_volatility", cfo, lambda k: ta(k + 1)),
                       ("accrual_volatility", lambda k: ni(k) - cfo(k), lambda k: ta(k + 1)), ("cash_flow_volatility", cfo, rev)):
        ratios = [over(a(k), b(k)) for k in range(clean)]
        there = [r for r in ratios if not math.isnan(r)]
        if len(there) >= 8 and not math.isnan(ratios[0]) and statistics.stdev(there) > 0:
            out[name] = statistics.stdev(there)
    count = 0
    while count < 8 and one_company(count, count + 4) and ni(count) > ni(count + 4):
        count += 1
    if count == 8 or one_company(count, count + 4) and ni(count) <= ni(count + 4):
        out["increases"] = float(count)

    for name, sessions in (("issuance_1y", 250), ("issuance_3y", 750)):
        i = j - sessions
        if i >= 0 and value_on(i) > 0 and me > 0:
            out[name] = math.log(me / value_on(i)) - math.log(c.close[j] * c.factor[j] / (c.close[i] * c.factor[i]))

    if j >= 250 and not math.isnan(c.close[j - 250]):
        given = sum(c.split[i] - c.split[i - 1] for i in range(j - 249, j + 1))                             # bonus shares of the ex-days since
        out["share_growth_1y"] = math.log(over(shares_on(day), shares_on(c.days[j - 250]))) - given

    before = [r for r in known if r[0] == back(newest, 4)]
    if before:
        out["report_delay"] = float((published - newest).days - (before[0][1] - before[0][0]).days)

    newest_ones = [r for r in known if all(o[0] <= r[0] for o in known if o[2] <= r[2])]                # was the newest on the session it became known
    done = [r for r in newest_ones if r[2] >= c.days[0] and c.days.index(r[2]) + 2 <= j]
    if done:
        start = c.days.index(max(done)[2])
        three = range(start, start + 3)
        if all(c.traded[i] for i in three):
            def adjusted(i: int) -> float:       # the last close at which it traded
                while i >= 0 and not c.traded[i]:
                    i -= 1
                return c.close[i] * c.factor[i] if i >= 0 else NONE
            if start and not any(math.isnan(c.close[i - 1]) for i in three):
                out["announcement_return"] = sum(adjusted(i) / adjusted(i - 1) - 1 - c.market[c.days[i]] for i in three)
            if start >= 60:
                out["announcement_turnover"] = over(mean(c.turnover[i] for i in three), mean(c.turnover[i] for i in range(start - 60, start)))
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
    """Nine companies: a plain one, one with unread figures, one with two jumps of its assets, one that reports late, one often halted, a young one,
    one that changes its industry, two more plain ones."""
    rng, frames = np.random.default_rng(seed), []
    names = ["000001.SZ", "000002.SZ", "000003.SZ", "600004.SH", "600005.SH", "600006.SH", "600007.SH", "600008.SH", "600009.SH"]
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
                                   "buy_excluded": False, "ca_share_ratio": np.where(np.isin(np.arange(len(days)), cuts), 0.1, 0.0)}))
        when = [days[0] - pd.Timedelta(days=30), *(days[c] for c in cuts)]
        shares.append(pd.DataFrame({"symbol": symbol, "effective_date": when, "notice_date": when, "available_at": when, "quality_status": "OK",
                                    "total_shares": 1e8 * np.cumprod([1, 1.1, 1.25, 1.1]), "listed_a_shares": 5e7 * np.cumprod([1, 1.1, 1.25, 1.1])}))
    panel = pd.concat(panel, ignore_index=True)
    panel.loc[panel["symbol"].eq("600005.SH") & panel["trade_date"].eq(SESSIONS[70]), ["volume", "suspension_status", "is_suspended"]] = [0.0, "UNKNOWN", False]
    panel.loc[panel["symbol"].eq("000002.SZ") & panel["trade_date"].between("2018-01-01", "2018-06-30"), "is_st"] = True
    listed = pd.Series({s: SESSIONS[600] if s == "600006.SH" else pd.Timestamp("2013-06-03") for s in names})
    member = pd.DataFrame([(s, "SW2014:A", SESSIONS[0], pd.NaT, SESSIONS[0]) for s in names if s not in ("000002.SZ", "600007.SH")]
                          + [("600007.SH", "SW2014:A", SESSIONS[0], pd.Timestamp("2018-05-31"), SESSIONS[0]),
                             ("600007.SH", "SW2021:B", pd.Timestamp("2018-06-01"), pd.Timestamp("2019-12-31"), pd.Timestamp("2018-06-20"))],
                          columns=["symbol", "industry", "start_date", "end_date", "available_at"])
    return reports, readings, panel, pd.concat(shares, ignore_index=True), member, listed


def _prices(panel, shares, member, listed) -> ci.Prices:
    return ci.prices([g for _, g in panel.groupby(panel["trade_date"].dt.year)], shares, member, listed, CALENDAR)


def _market(p: ci.Prices) -> dict:
    """The return of the universe, a day and a stock at a time."""
    out, last = {}, {}
    for j, day in enumerate(p.sessions):
        returns = []
        for i in range(len(p.symbols)):
            if p.traded[i, j]:
                now = p.close[i, j] * p.factor[i, j]
                if p.universe[i, j] and i in last and np.isfinite(p.close[i, j - 1]):
                    returns.append(now / last[i] - 1)
                last[i] = now
        out[day] = mean(returns) if returns else NONE
    return out


@pytest.fixture(scope="module")
def world():
    reports, readings, panel, shares, member, listed = _world()
    p = _prices(panel, shares, member, listed)
    daily, market = ci.Daily(ci.events(reports, readings), p), _market(p)
    companies = {s: Company(*(f[f["symbol"].eq(s)] for f in (reports, readings, shares)), list(p.sessions), p.close[i], p.factor[i], p.turnover[i], p.traded[i], market, p.split[i],
                            member[member["symbol"].eq(s)])
                 for i, s in enumerate(p.symbols)}
    return daily, companies, (reports, readings, panel, shares, member, listed)


def _same(a: float, b: float) -> bool:
    return math.isnan(a) and math.isnan(b) or abs(a - b) <= max(1e-6 * abs(b), 1e-12)


def test_the_arrays_are_those_of_the_plain_program(world):
    daily, companies, _ = world
    p, ours = daily.prices, {name: daily.item(name) for name in ci.ITEMS}
    changes = {(i, max(j + d, 0)) for i, j in zip(daily.row, p.sessions.searchsorted(daily.table["available_at"])) for d in (-1, 0, 2) if j + d < len(p.sessions)}
    rng = np.random.default_rng(1)
    cells = sorted(changes) + [(int(rng.integers(9)), int(rng.integers(len(p.sessions)))) for _ in range(150)]
    both, said = dict.fromkeys(ci.ITEMS, 0), functools.cache(lambda symbol, day: plain(companies[symbol], day))
    for i, j in cells:
        day, code = p.sessions[j], industry_on(companies[p.symbols[i]], p.sessions[j])
        peers = [said(s, day) for n, (s, c) in enumerate(companies.items()) if p.universe[n, j] and code is not None and industry_on(c, day) == code]
        grown = {s: yearly_growth(c, day) for n, (s, c) in enumerate(companies.items()) if p.universe[n, j]}
        theirs = with_growth_rank(with_industry(dict(said(p.symbols[i], day)), peers), grown.get(p.symbols[i]), list(grown.values()))
        for name in ci.ITEMS:
            assert _same(float(ours[name][i, j]), theirs[name]), (name, p.symbols[i], p.sessions[j], ours[name][i, j], theirs[name])
            both[name] += not math.isnan(theirs[name])
    assert min(both.values()) > 100 and all(x.dtype == np.float32 and x.shape == p.close.shape for x in ours.values())
    assert set(np.unique(ours["increases"][np.isfinite(ours["increases"])])) >= {0, 1, 2}


def test_nothing_before_a_day_depends_on_what_came_after_it(world):
    daily, _, (reports, readings, panel, shares, member, listed) = world
    for cut in map(pd.Timestamp, ("2018-05-02", "2019-04-30", str(daily.prices.sessions[daily.prices.sessions.searchsorted(reports["available_at"].iloc[20]) + 1].date()))):
        then = ci.Daily(ci.events(*(f[f["ann_date"] <= cut] for f in (reports, readings))),
                        _prices(panel[panel["trade_date"] <= cut], shares[shares["available_at"] <= cut], member[member["available_at"] <= cut], listed))
        rows = daily.prices.symbols.get_indexer(then.prices.symbols)
        for name in ci.ITEMS:
            np.testing.assert_array_equal(daily.item(name)[rows, :len(then.prices.sessions)], then.item(name), err_msg=f"{name} {cut}")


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
    ours = daily._returns()
    i = p.symbols.get_loc("000001.SZ")
    np.testing.assert_allclose(ours[i], found.values["ret1"][i].astype(float) - found.values["market_ret1"][0], atol=1e-6)


# -- the rules, one at a time ----------------------------------------------------------------

def _values(daily: ci.Daily, symbol: str, day: str) -> dict:
    p = daily.prices
    return {n: float(daily.item(n)[p.symbols.get_loc(symbol), p.sessions.get_loc(pd.Timestamp(day))]) for n in ci.ITEMS}


def _changed(world, symbol="000001.SZ", drop=None, late=None, **figures) -> ci.Daily:
    """The world with figures of one company changed, given as {name: {period: value}}, or a period without a report."""
    daily, _, (reports, readings, *_) = world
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
    return ci.Daily(ci.events(reports[keep], readings), daily.prices)


def _missing(world, day="2019-09-30", **change) -> set[str]:
    """The items that a change takes away on a day on which 000001.SZ has all of them."""
    whole, now = (_values(d, "000001.SZ", day) for d in (world[0], _changed(world, **change)))
    assert not any(math.isnan(x) for x in whole.values()), whole
    return {n for n, x in now.items() if math.isnan(x)}


TTM = {"ep_ttm", "sp_ttm", "cfp_ttm", "roe_ttm", "cash_roa_ttm", "margin_ttm", "accruals_ttm", "percent_accruals", "cfp_ia", "absolute_accruals",
       "roa_ttm", "asset_turnover_ttm", "profit_to_liabilities"}


def test_an_unread_figure_takes_away_what_needs_it_and_nothing_else(world):
    """The newest report on 2019-09-30 is that of 2019-06-30."""
    of_profit = {"ep_ttm", "roe_ttm", "margin_ttm", "accruals_ttm", "percent_accruals", "absolute_accruals", "roa_ttm", "profit_to_liabilities"}
    assert _missing(world, net_profit_parent={"2018-09-30": NONE}) >= of_profit and "sp_ttm" not in _missing(world, net_profit_parent={"2018-09-30": NONE})
    assert _missing(world, equity_parent={"2019-06-30": NONE}) == {"bp", "bp_ia", "market_leverage", "equity_growth", "leverage_change_4q", "book_leverage", "liability_growth",
                                                                                    "profit_to_liabilities"}
    assert _missing(world, equity_parent={"2019-06-30": 1e9}) == {"profit_to_liabilities"}                 # more equity than assets, as 000035.SZ printed for 2013
    assert _missing(world, equity_parent={"2019-03-31": -5.0}) == {"roe_q", "roe_change_4q"}
    assert _missing(world, operating_cash_flow={"2019-06-30": NONE}) == {"cfp_ttm", "cash_roa_ttm", "accruals_ttm", "percent_accruals", "cash_roa_volatility", "cfp_q", "cfp_ia", "absolute_accruals",
                                                                                          "accrual_volatility", "cash_flow_volatility"}


def test_a_jump_of_the_assets_takes_away_the_items_with_its_quarter(world):
    readings = world[2][1]
    own = readings[readings["symbol"].eq("000001.SZ")].set_index("report_period")["total_assets"]
    before = {str(p.date()): x / 2.5 for p, x in own.items() if p <= pd.Timestamp("2018-12-31")}           # a jump in the first quarter of 2019
    long = {"sue", "sur", "roa_volatility", "cash_roa_volatility", "accrual_volatility", "cash_flow_volatility"}
    lost = _missing(world, total_assets=before)
    assert lost == TTM | long | {"profit_acceleration", "asset_growth", "equity_growth", "leverage_change_4q", "liability_growth", "revenue_growth_ttm"}
    before = {str(p.date()): x / 2.5 for p, x in own.items() if p <= pd.Timestamp("2016-03-31")}           # one long ago: thirteen quarters are left
    assert _missing(world, total_assets=before) == {"sales_growth_rank"}                                   # which looks back to the first quarter of 2015
    unread = _missing(world, total_assets={"2019-03-31": NONE})                                            # not known is not a quarter of one company
    assert unread >= TTM | {"bp", "earnings_yield_q", "roe_q", "roa_change_4q"} and unread.isdisjoint({"issuance_1y", "report_delay", "announcement_return"})


def test_an_overdue_report_takes_away_all_but_its_age(world):
    late = _changed(world, drop=pd.Timestamp("2019-06-30"))
    assert not any(math.isnan(x) for x in _values(late, "000001.SZ", "2019-08-30").values())
    for day in ("2019-09-02", "2019-09-30"):
        assert {n for n, x in _values(late, "000001.SZ", day).items() if not math.isnan(x)} == {"days_since_report"}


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
    p = ci.Prices(pd.Index(names), pd.DatetimeIndex([day]), one * 10, one, one, one * 10, one > 0, np.array([1, 1, 1, 1, 1, 0, 1], bool)[:, None], one * 0, industry)
    table = pd.DataFrame(np.nan, index=range(n), columns=ci.COLUMNS).assign(symbol=names, available_at=day, report_period=pd.Timestamp("2019-06-30"),
        ann_date=day - pd.Timedelta(days=30), report_available_at=day, equity=[10.0, 20, 30, 40, 100, 500, 7], revenue_ttm=[10.0, 20, 30, 40, 100, 500, 7])
    daily = ci.Daily(table, p)
    np.testing.assert_allclose(daily.item("bp_ia")[:, 0], [-0.3, -0.2, -0.1, 0, 0.6, 4.6, NONE], atol=1e-7)                                   # mean 0.4 of a value of 100
    np.testing.assert_allclose(daily.item("industry_concentration")[:, 0], [0.325] * 6 + [NONE], rtol=1e-6)                                  # (1 + 4 + 9 + 16 + 100) / 400
    fewer = ci.Daily(table.assign(equity=table["equity"].where(table.index != 2), revenue_ttm=table["revenue_ttm"].where(table.index != 2, -1.0)), p)
    assert np.isnan(fewer.item("bp_ia")).all() and np.isnan(fewer.item("industry_concentration")).all()


def test_the_growth_ranks_by_hand():
    """Three stocks of the universe with three growths each, two of them equal; one without, one outside the universe."""
    names, day, one = [f"00000{k}.SZ" for k in range(5)], pd.Timestamp("2019-09-30"), np.ones((5, 1))
    p = ci.Prices(pd.Index(names), pd.DatetimeIndex([day]), one, one, one, one, one > 0, np.array([1, 1, 1, 1, 0], bool)[:, None], one * 0, one.astype(int))
    table = pd.DataFrame(np.nan, index=range(5), columns=ci.COLUMNS).assign(symbol=names, available_at=day, report_period=pd.Timestamp("2019-06-30"),
        ann_date=day - pd.Timedelta(days=30), report_available_at=day, sales_growth_1=[0.1, 0.2, 0.3, NONE, 9], sales_growth_2=[0.5, 0.1, 0.1, NONE, 9],
        sales_growth_3=[-0.2, 0.4, 0.0, NONE, 9])
    x = ci.Daily(table, p).item("sales_growth_rank")[:, 0]
    np.testing.assert_allclose(x, [(3 * 1 + 2 * 3 + 1) / 3, (3 * 2 + 2 * 1.5 + 3) / 3, (3 * 3 + 2 * 1.5 + 2) / 3, NONE, NONE], rtol=1e-6)


def test_the_yearly_growth_is_that_of_the_yearly_reports(world):
    """On 2019-09-30 the newest is that of 2018, although two quarters have been published since."""
    daily, _, (_, readings, *_) = world
    sales = readings[readings["symbol"].eq("000001.SZ")].set_index("report_period")["revenue"]
    y = [sales[pd.Timestamp(f"{year}-12-31")] for year in (2018, 2017, 2016, 2015)]
    p, row = daily.prices, daily.prices.symbols.get_loc("000001.SZ")
    at = daily.table.iloc[daily.at[row, p.sessions.get_loc(pd.Timestamp("2019-09-30"))]]
    assert [at[n] for n in ci.YEARLY_GROWTH] == pytest.approx([y[0] / y[1] - 1, y[1] / y[2] - 1, y[2] / y[3] - 1])
    assert _missing(world, revenue={"2016-12-31": NONE}) == {"sales_growth_rank"} == _missing(world, total_assets={"2015-06-30": NONE})


def test_the_long_statistics_need_their_minimum(world):
    own = world[2][1][lambda f: f["symbol"].eq("000001.SZ")].set_index("report_period")["total_assets"]

    def since(period: str) -> set[str]:
        return _missing(world, total_assets={str(p.date()): x / 2.5 for p, x in own.items() if p < pd.Timestamp(period)})

    assert "sue" not in since("2016-12-31") and "sue" in since("2017-03-31")                               # ten quarters after the jump, then nine
    assert "roa_volatility" not in since("2017-06-30") and "roa_volatility" in since("2017-09-30")         # eight, then seven


def test_the_answer_to_an_announcement_is_known_at_the_close_of_the_third_session(world):
    """Not on the evening of the announcement, nor on the next two: until then the items are those of the report before."""
    daily, companies, _ = world
    table, p = daily.table, daily.prices
    i = p.symbols.get_loc("000001.SZ")
    for day in table.loc[table["symbol"].eq("000001.SZ") & (table["available_at"] >= "2017-01-01"), "available_at"].iloc[:8]:
        j = p.sessions.get_loc(day)
        assert p.sessions[j] > table.loc[table["symbol"].eq("000001.SZ") & table["available_at"].eq(day), "ann_date"].iloc[0]
        for name in ("announcement_return", "announcement_turnover"):
            x = daily.item(name)[i]
            if p.traded[i, j:j + 3].all() and p.traded[i, j - 60:j].all():
                assert x[j - 1] == x[j] == x[j + 1] != x[j + 2] == x[j + 3]


def test_two_reports_of_one_period_or_known_on_their_own_day_are_refused(world):
    reports, readings = world[2][:2]
    with pytest.raises(ValueError, match="one row"):
        ci.events(pd.concat([reports, reports.head(1)]), readings)
    with pytest.raises(ValueError, match="after the day"):
        ci.events(reports.assign(available_at=reports["ann_date"]), readings)


def test_every_item_has_a_unit_a_paper_and_a_place():
    assert set(ci.UNITS) == set(ci.ITEMS) and all(i.paper and i.formula for i in ci.ITEMS.values())
    assert {*ci.OVER_ME, *ci.FROM_PRICES, *ci.IN_INDUSTRY, *ci.AT_EVENTS} == set(ci.ITEMS) and set(ci.COLUMNS) >= {*ci.OVER_ME.values(), *ci.AT_EVENTS}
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


# -- three companies by hand, on 2023-06-15 ------------------------------------------------------
# Printed in the first filing of each period: end, day of the filing, session from which it counts, revenue, profit, cash flow (since January),
# assets, equity. Then close, adjustment factor and shares on the day and 250 and 750 sessions before; close and factor on the session before the
# announcement counted and on the three after; the return of the universe on these three; turnover (%) of the sixty sessions before and of the three.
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
     [(4.91, 2.1060131522893, 356406257089), (4.64, 1.9770583177243, 356406257089), (5.09, 1.7820207759997, 356406257089)],
     [(4.72, 2.1060131522893), (4.95, 2.1060131522893), (4.99, 2.1060131522893), (5.3, 2.1060131522893)], [0.0053326042, -0.0079739344, 0.0059650766],
     """0.07322 0.08019 0.05873 0.04803 0.04850 0.04460 0.07057 0.03948 0.07568 0.07026 0.06626 0.08679 0.06227 0.03477 0.04509 0.05160
0.04458 0.05862 0.09553 0.08194 0.11952 0.11938 0.25114 0.09324 0.08942 0.08239 0.09243 0.09431 0.10744 0.21787 0.12717 0.12560
0.10145 0.08227 0.07041 0.06007 0.07889 0.06374 0.07987 0.06714 0.08700 0.07437 0.11356 0.07263 0.04626 0.08914 0.06870 0.11863
0.08113 0.05619 0.13190 0.14660 0.10011 0.11795 0.11715 0.11357 0.14523 0.14872 0.09855 0.09285 0.27038 0.25328 0.38903""",
     {"ep_ttm": 0.20572760849800073, "bp": 2.046557521944689, "sp_ttm": 0.5120806776181243, "cfp_ttm": 0.7446204083967202, "earnings_yield_q": 0.05152361878319659, "roe_q": 0.02579673498092082, "roe_ttm": 0.10623010936997225, "roa_q": 0.002276313576762354, "cash_roa_ttm": 0.03358356363820711, "margin_ttm": 0.40174843045223957, "asset_turnover_q": 0.005745972503624558, "sue": -0.0859875760869043, "sur": -1.198746573644871, "roe_change_4q": -0.002023957489814396, "roa_change_4q": -0.00030058253221351455, "revenue_growth_q": -0.08767091438947837, "profit_acceleration": 3.2624030725017784e-05, "increases": 0, "margin_change_4q": 0.032851535105457005, "asset_turnover_change_4q": -0.0013469245826230882, "asset_growth": 0.12702088522330468, "equity_growth": 0.07330317257384801, "market_leverage": 21.973432517903955, "leverage_change_4q": 0.5594153961501793, "issuance_1y": -0.06318661700029041, "issuance_3y": -0.16704867105308602, "accruals_ttm": -0.02430492158889097, "percent_accruals": -2.619448132572622, "roa_volatility": 0.00027270666753458674, "cash_roa_volatility": 0.022127761759110503, "days_since_report": 47, "report_delay": -1, "announcement_return": 0.11561012373712411, "announcement_turnover": 3.392458230341777, "sp_q": 0.130058222135003, "cfp_q": 0.6317957750029404, "assets_to_market": 24.019990039848643, "roa_ttm": 0.00927864204931614, "profit_to_liabilities": 0.009362561280781865, "asset_turnover_ttm": 0.023095652268936985, "revenue_growth_ttm": -0.06463209183769329, "share_growth_1y": 0.0, "book_leverage": 11.73677738460254, "liability_growth": 0.13229904204924905, "absolute_accruals": 0.02430492158889097, "accrual_volatility": 0.02280367989503896, "cash_flow_volatility": 3.271022706903162}),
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
     [(1755.0, 7.8591118863223, 1256197800), (1865.6, 7.677408321601699, 1256197800), (1313.0, 7.517966602024701, 1256197800)],
     [(1743.91, 7.8591118863223), (1757.92, 7.8591118863223), (1760.52, 7.8591118863223), (1749.9, 7.8591118863223)], [0.0009809917, 0.0195102197, 0.0053326042],
     """0.27045 0.23690 0.27818 0.33960 0.19362 0.13275 0.23686 0.14317 0.30367 0.15576 0.14470 0.26466 0.21050 0.23618 0.14927 0.17409
0.17418 0.19611 0.17565 0.19067 0.19470 0.10463 0.12894 0.16435 0.18138 0.18121 0.21981 0.16845 0.16367 0.18870 0.15295 0.14047
0.21512 0.16312 0.24791 0.12203 0.13816 0.10166 0.12176 0.13741 0.12254 0.15330 0.21848 0.17049 0.15974 0.11840 0.10767 0.23418
0.23252 0.40682 0.23518 0.16902 0.24253 0.14579 0.11623 0.15830 0.14741 0.16105 0.16385 0.22204 0.20383 0.20876 0.21864""",
     {"ep_ttm": 0.030057852746726982, "bp": 0.0990079852693948, "sp_ttm": 0.05922084952818409, "cfp_ttm": 0.022144085207938646, "earnings_yield_q": 0.009432380826075823, "roe_q": 0.10528698854718363, "roe_ttm": 0.33005221853588607, "roa_q": 0.08175220135088392, "cash_roa_ttm": 0.19660037487224058, "margin_ttm": 0.5075552442458968, "asset_turnover_q": 0.15236310737884404, "sue": 3.9802502008551683, "sur": 4.392200079475051, "roe_change_4q": 0.014303417710439519, "roa_change_4q": 0.014169450387294903, "revenue_growth_q": 0.20002772907318198, "profit_acceleration": 0.007857853593515806, "increases": 8, "margin_change_4q": 0.002591669670575206, "asset_turnover_change_4q": 0.0257965351452943, "asset_growth": 0.028208667262659488, "equity_growth": 0.05557855733067011, "market_leverage": 0.01819586215273838, "leverage_change_4q": -0.03151109085971395, "issuance_1y": -0.02339157641204328, "issuance_3y": -0.04437790576452997, "accruals_ttm": 0.07026028170356678, "percent_accruals": 0.26328452685796294, "roa_volatility": 0.008922345209668909, "cash_roa_volatility": 0.05419599178463126, "days_since_report": 50, "report_delay": -1, "announcement_return": -0.02234343211290042, "announcement_turnover": 1.1343937517858844, "sp_q": 0.017579304641268865, "cfp_q": 0.002378994706700832, "assets_to_market": 0.11720384742213318, "roa_ttm": 0.2668606565758074, "profit_to_liabilities": 1.6519059385269872, "asset_turnover_ttm": 0.5257765723065223, "revenue_growth_ttm": 0.17394103622838486, "share_growth_1y": 0.0, "book_leverage": 1.1837817636954082, "liability_growth": -0.09891998326579082, "absolute_accruals": 0.07026028170356678, "accrual_volatility": 0.05619586510836636, "cash_flow_volatility": 0.42545697461324317}),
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
     [(16.81, 2.0743165850919, 6554141757), (18.26, 2.0381862417731, 6351828223), (28.08, 1.587456029972, 5311509547)],
     [(20.2, 2.049954060721), (20.07, 2.049954060721), (19.78, 2.049954060721), (19.49, 2.049954060721)], [0.0009809917, 0.0195102197, 0.0053326042],
     """0.56498 0.58938 0.48806 0.55818 0.47937 0.39393 0.37172 0.38024 0.77368 0.68531 0.41413 0.68565 0.47972 0.65221 0.91304 0.57347
0.35678 0.37188 0.46363 0.47615 0.51667 0.39468 0.27147 0.66233 0.75252 0.49113 0.49027 0.76856 0.58883 1.65006 0.94600 1.19876
0.70292 0.47495 0.34186 0.57479 0.50467 0.43324 1.07586 1.10498 0.64041 0.35982 1.58642 1.27179 2.17043 0.79593 0.78699 0.61500
0.66015 0.70927 0.54056 0.59488 0.52797 0.51672 0.53466 0.69943 0.55340 0.59756 0.39176 0.56661 0.40218 0.51923 0.39568""",
     {"ep_ttm": 0.05721077090423556, "bp": 0.3262757907903807, "sp_ttm": 0.8086498401663211, "cfp_ttm": 0.09932914166285531, "earnings_yield_q": -0.024952135403176694, "roe_q": -0.06924118080868442, "roe_ttm": 0.18685542627325624, "roa_q": -0.02802792156527339, "cash_roa_ttm": 0.11370770740211127, "margin_ttm": 0.07074850950625129, "asset_turnover_q": 0.2036050144946816, "sue": 0.1352624086068765, "sur": 0.9782871752398234, "roe_change_4q": 0.04673949202459438, "roa_change_4q": 0.010853850627449778, "revenue_growth_q": 0.36919379986032214, "profit_acceleration": -0.07319199927249904, "increases": 4, "margin_change_4q": 0.12035689628486634, "asset_turnover_change_4q": 0.052909351148005955, "asset_growth": 0.044462432107777956, "equity_growth": 0.2417529770770001, "market_leverage": 0.558899349674549, "leverage_change_4q": -0.5124574444119498, "issuance_1y": 0.013783070877719263, "issuance_3y": -0.05727788863777622, "accruals_ttm": -0.04821529007801459, "percent_accruals": -0.39320687445950087, "roa_volatility": 0.05335140383501077, "cash_roa_volatility": 0.047476617944842314, "days_since_report": 50, "report_delay": -1, "announcement_return": -0.06137016018399297, "announcement_turnover": 0.6629232767815034, "sp_q": 0.18126138531555055, "cfp_q": -0.004880752821545924, "assets_to_market": 0.8851751404649296, "roa_ttm": 0.06549241732409668, "profit_to_liabilities": 0.10236328050399378, "asset_turnover_ttm": 0.9257073792955285, "revenue_growth_ttm": 0.4204094912760145, "share_growth_1y": 0.031354498523617366, "book_leverage": 2.712966041153877, "liability_growth": -0.044190602359079886, "absolute_accruals": 0.04821529007801459, "accrual_volatility": 0.02936889701486994, "cash_flow_volatility": 0.13533013177410833}),
]


@pytest.mark.parametrize("symbol, unit, filings, size, around, market, turnover, expected", BY_HAND, ids=[x[0] for x in BY_HAND])
def test_three_companies_by_hand(symbol, unit, filings, size, around, market, turnover, expected):
    rows = [line.split() for line in filings.strip().splitlines()]
    f = pd.DataFrame([[NONE if x == "-" else float(x.replace(",", "")) * unit for x in r[3:]] for r in rows], columns=ci.FIGURES)
    f = f.assign(symbol=symbol, **{c: pd.to_datetime([r[i] for r in rows]) for i, c in enumerate(("report_period", "ann_date", "available_at"))})
    day = pd.Timestamp("2023-06-15")
    calendar = pd.bdate_range("2019-12-02", "2023-06-30")
    start = calendar.get_loc(f["available_at"].iloc[0])
    sessions = calendar[:calendar.get_loc(day) + 1]
    n, j = len(sessions), len(sessions) - 1
    close, factor, shares, traded = np.full((2, n), 10.0), np.ones((2, n)), np.full((2, n), 1e9), np.ones((2, n), bool)
    for ago, (c, a, s) in zip((0, 250, 750), size):
        close[0, j - ago], factor[0, j - ago], shares[0, j - ago] = c, a, s
    for k, (c, a) in enumerate(around):
        close[0, start - 1 + k], factor[0, start - 1 + k] = c, a
    for k, r in enumerate(market):               # the other stock is the universe
        close[1, start + k:] = close[1, start + k - 1] * (1 + r)
    turns = np.full((2, n), 0.01)
    turns[0, start - 60:start + 3] = [float(x) / 100 for x in turnover.split()]
    p = ci.Prices(pd.Index([symbol, "other"]), sessions, close, factor, turns, shares, traded, np.array([[False], [True]]).repeat(n, 1), np.zeros((2, n)), np.zeros((2, n), int))
    daily = ci.Daily(ci.events(f[["symbol", "report_period", "ann_date", "available_at"]], f), p)
    known = pd.DataFrame({"available_at": sessions[[0, j - 250, j]], "effective_date": sessions[[0, j - 250, j]], "notice_date": sessions[[0, j - 250, j]],
                          "total_shares": [size[2][2], size[1][2], size[0][2]], "quality_status": "OK"})
    company = Company(f, f, known, list(sessions), close[0], factor[0], turns[0], traded[0], dict(zip(sessions[start:start + 3], market)), np.zeros(n), None)
    second = plain(company, day)
    for name, value in expected.items():
        assert float(daily.item(name)[0, j]) == pytest.approx(value, rel=1e-6, abs=1e-12, nan_ok=True), name
        assert second[name] == pytest.approx(value, rel=1e-6, abs=1e-12, nan_ok=True), name
