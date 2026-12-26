"""The published trading characteristics: against a second, plain program, against truncated files, and against planted faults."""
from __future__ import annotations

import dataclasses
import functools
import math
import sys
import types
from math import fsum, isnan, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.minute_bars import STATISTICS
from quantagent.factors import fields
from quantagent.factors import published_items as pi
from scripts import u0_published_items as table
from scripts.u0_published_items import until

NONE = float("nan")


# -- the plain program: one stock, one day, lists. Written from the definitions, not from the module ---------------

class Stock:
    """One stock's rows as lists over all sessions, nan where nothing is known."""

    def __init__(self, rows: pd.DataFrame, shares: pd.DataFrame | None, members: pd.DataFrame | None, listed, place: dict, calendar: dict):
        size = len(place)
        (self.close, self.high, self.low, self.raw, self.ret, self.volume, self.turnover, self.amount, self.cap, self.age,
         self.listed, self.tradable) = (np.full(size, NONE) for _ in range(12))
        self.traded, self.universe, self.dividend = np.zeros(size, dtype=bool), np.zeros(size, dtype=bool), {}
        self.industries = [] if members is None else sorted(zip(*(members[c] for c in ("start_date", "end_date", "available_at", "industry"))), key=lambda r: r[0])
        total, tradable = (self._shares(shares, c) for c in ("total_shares", "listed_a_shares"))
        opened = None if pd.isna(listed) else min((n for d, n in calendar.items() if d >= listed), default=None)
        last_close, last_cap, days = NONE, NONE, list(place)
        before = None                            # the session of the row before
        columns = ("trade_date", "high", "low", "close", "volume", "amount", "adjust_factor", "is_st", "is_suspended", "buy_excluded", "delisting_writeoff",
                   "ca_cash_per_share", "ca_basis")
        for day, high, low, close, volume, amount, factor, st, halted, barred, gone, cash, basis in sorted(zip(*(rows[c].tolist() for c in columns)), key=lambda r: r[0]):
            if gone is True:
                continue
            j = place[day]
            shares_before = total(days[j - 1]) if j else NONE                          # in the order of time
            shares_now, tradable_now = total(day), tradable(day)
            if volume > 0:
                self.traded[j] = True
                last_close = close * factor
                if not isnan(close * shares_now):
                    last_cap = close * shares_now
                self.high[j], self.low[j] = high * factor, low * factor
            self.raw[j], self.close[j], self.cap[j], self.volume[j], self.amount[j], self.turnover[j] = close, last_close, last_cap, volume, amount, volume / tradable_now
            self.tradable[j] = tradable_now
            if before == j - 1 and before is not None:
                self.ret[j] = last_close / self.close[j - 1] - 1
            if basis == "corporate_action" and cash > 0:
                self.dividend[j] = cash * shares_before
            if opened is not None:
                if day >= listed:
                    self.age[j] = (day - listed).days
                self.listed[j] = calendar[day] - opened
                self.universe[j] = volume > 0 and st is False and halted is False and barred is False and self.listed[j] >= 60
            before = j

    @staticmethod
    def _shares(rows, column):
        """Of the records public by a day the one that took effect last."""
        known = [] if rows is None else sorted(r for r in zip(*(rows[c].tolist() for c in ("available_at", "effective_date", "notice_date", column, "quality_status")))
                                               if r[4] == "OK" and r[3] > 0 and not pd.isna(r[0]))
        state = {"next": 0, "effective": None, "value": NONE}

        def on(day):
            while state["next"] < len(known) and known[state["next"]][0] <= day:
                _, effective, _, value, _ = known[state["next"]]
                if state["effective"] is None or effective >= state["effective"]:
                    state["effective"], state["value"] = effective, value
                state["next"] += 1
            return state["value"]
        return on

    def industry(self, day, sessions) -> str | None:
        """The one in force and known; one that ended stays until the next one is known, if that follows without a gap."""
        known = [n for n, (start, _, available, _) in enumerate(self.industries) if start <= day and available <= day]
        if not known:
            return None
        _, end, _, name = self.industries[known[-1]]
        if pd.isna(end) or end >= day:
            return name
        if known[-1] + 1 == len(self.industries):
            return None
        return None if any(end < d < self.industries[known[-1] + 1][0] for d in sessions) else name


def mean(x):
    return fsum(x) / len(x)


def deviation(x):
    a = mean(x)
    return sqrt(fsum((v - a) ** 2 for v in x) / (len(x) - 1))


def covariance(x, y):
    a, b = mean(x), mean(y)
    return fsum((v - a) * (w - b) for v, w in zip(x, y)) / (len(x) - 1)


def skewness(x):
    a = mean(x)
    return mean([(v - a) ** 3 for v in x]) / mean([(v - a) ** 2 for v in x]) ** 1.5


def regression(y, columns):
    """Slopes by elimination, and the residuals."""
    y = [v - a for a in [mean(y)] for v in y]
    x = [[v - a for v in c] for c in columns for a in [mean(c)]]
    q = len(x)
    a = [[fsum(v * w for v, w in zip(x[i], other)) for other in (*x, y)] for i in range(q)]
    for i in range(q):
        pivot = max(range(i, q), key=lambda n: abs(a[n][i]))
        a[i], a[pivot] = a[pivot], a[i]
        for n in range(q):
            if n != i:
                times = a[n][i] / a[i][i]
                a[n] = [u - times * v for u, v in zip(a[n], a[i])]
    b = [a[i][q] / a[i][i] for i in range(q)]
    return b, [v - fsum(c * w for c, w in zip(b, row)) for v, *row in zip(y, *x)]


def r_squared(y, columns):
    a = mean(y)
    return 1 - fsum(e * e for e in regression(y, columns)[1]) / fsum((v - a) ** 2 for v in y)


def trades(s: Stock, first: int, last: int) -> int:
    return sum(s.traded[max(first, 0):last + 1].tolist())


def illiquidity(s: Stock, j: int) -> float:
    """Of the 20 sessions that end with j, per million CNY."""
    if j < 19:
        return NONE
    v = [abs(r) / (a / 1e6) for t, r, a in zip(s.traded[j - 19:j + 1].tolist(), s.ret[j - 19:j + 1].tolist(), s.amount[j - 19:j + 1].tolist()) if t and r == r and a > 0]
    return mean(v) if len(v) >= 15 else NONE


class Everyone:
    """What is made of all stocks together, a day at a time."""

    def __init__(self, panel, shares, membership, listed, calendar):
        self.sessions = sorted(panel["trade_date"].unique())
        place, days = {d: n for n, d in enumerate(self.sessions)}, {d: n for n, d in enumerate(calendar)}
        by = [dict(tuple(f.groupby("symbol"))) for f in (shares, membership)]
        self.stocks = [Stock(rows, by[0].get(symbol), by[1].get(symbol), listed.get(symbol, pd.NaT), place, days) for symbol, rows in panel.groupby("symbol", sort=True)]
        size = len(self.sessions)
        self.returns, weights = [[] for _ in range(size)], [[] for _ in range(size)]
        weighted = [[] for _ in range(size)]
        for s in self.stocks:
            for j in np.nonzero(s.universe & ~np.isnan(s.ret))[0].tolist():
                self.returns[j].append(float(s.ret[j]))
                if s.cap[j - 1] == s.cap[j - 1]:
                    weighted[j].append(s.cap[j - 1] * s.ret[j])
                    weights[j].append(s.cap[j - 1])
        self.m = [fsum(a) / fsum(b) if b else NONE for a, b in zip(weighted, weights)]
        for name in ("value", "tail", "cost", "industries", "month"):              # each day once
            setattr(self, name, functools.cache(getattr(self, name)))

    def month(self, j: int) -> float:
        return math.prod(1 + self.m[d] for d in range(j - 19, j + 1)) - 1

    def value(self, j: int) -> float:
        """The market value of every stock on the list over that at the end of the first twenty sessions."""
        then, now = (fsum(s.cap[d] for s in self.stocks if s.cap[d] == s.cap[d]) for d in (19, j))
        return now / then

    def cost(self, j: int) -> float:
        """The market's illiquidity in the block that ends with j; each stock's is cut at a cost of 30%."""
        top, bottom, most = [], [], 29.75 / (0.3 * self.value(j - 20))
        for s in self.stocks:
            if s.universe[j] and s.cap[j - 20] == s.cap[j - 20]:
                x = illiquidity(s, j)
                if x == x:
                    top.append(s.cap[j - 20] * min(x, most))
                    bottom.append(s.cap[j - 20])
        return fsum(top) / fsum(bottom)

    def tail(self, j: int) -> float:
        r = sorted(v for d in range(j - 19, j + 1) for v in self.returns[d])
        at = 0.05 * (len(r) - 1)
        q = r[int(at)] + (at - int(at)) * (r[int(at) + 1] - r[int(at)])
        return mean([log(v / q) for v in r if v < q])

    def industries(self, j: int) -> list:
        return [s.industry(self.sessions[j], self.sessions) for s in self.stocks]

    def items(self, i: int, j: int) -> dict[str, float]:
        s, out = self.stocks[i], dict.fromkeys(pi.ITEMS, NONE)
        if not isnan(s.close[j]):
            _own(out, s, j, self.m)
            _months(out, s, j, self)
            _dividends(out, s, j)
            _others(out, s, j, self.stocks, self.industries(j))
        return out


def _own(out: dict[str, float], s: Stock, j: int, m: list[float]) -> None:
    """The items that need this stock and the market's return only, on session j."""
    def days(k):                                 # the k sessions that end with this one
        return range(max(j - k + 1, 0), j + 1)

    def of(x, k):                                # usable values of a window, or None when they are too few
        found = [float(x[d]) for d in days(k) if s.traded[d] and not isnan(x[d])]
        return found if len(found) >= 0.75 * k else None

    def r(a, b):
        if j - a < 0 or isnan(s.close[j - a]) or isnan(s.close[j - b]) or trades(s, j - a + 1, j - b) < 0.75 * (a - b):
            return NONE
        return s.close[j - b] / s.close[j - a] - 1

    for k in (20, 120, 250):
        for name, x in (("turn", s.turnover), ("dtv", s.amount)):
            if v := of(x, k):
                out[f"{name}_{k}"], out[f"v{name}_{k}"], out[f"cv{name}_{k}"] = mean(v), deviation(v), deviation(v) / mean(v)
        v = [abs(s.ret[d]) / s.amount[d] for d in days(k) if s.traded[d] and not isnan(s.ret[d]) and s.amount[d] > 0]
        if len(v) >= 0.75 * k:
            out[f"ami_{k}"] = mean(v)
    out["abturn"] = out["turn_20"] / out["turn_250"]
    v = [float(s.volume[d]) for d in days(60) if s.traded[d]]
    out["turn_60_now"] = mean(v) / s.tradable[j] if len(v) >= 45 else NONE
    v = [2 * (s.high[d] - s.low[d]) / (s.high[d] + s.low[d]) for d in days(20) if s.traded[d]]
    out["hl_spread"] = mean(v) if len(v) >= 15 else NONE
    out["size"], out["age"], out["price"] = log(s.cap[j]), log(1 + s.age[j]), float(s.raw[j])

    def pairs(k):
        return [(float(s.ret[d]), m[d]) for d in days(k) if s.traded[d] and not isnan(s.ret[d]) and not isnan(m[d])]
    if len(both := pairs(20)) >= 15:
        y, x = zip(*both)
        _, e = regression(y, [x])
        centre = mean(x)
        out["iv_20"], out["tv_20"], out["isc_20"], out["ts_20"] = deviation(e), deviation(y), skewness(e), skewness(y)
        out["cs_20"] = mean([a * (b - centre) ** 2 for a, b in zip(e, x)]) / (sqrt(mean([a * a for a in e])) * mean([(b - centre) ** 2 for b in x]))
    three = [(float(s.ret[d]), m[d - 1], m[d], m[d + 1]) for d in range(j - 19, j) if s.traded[d] and not isnan(s.ret[d] + m[d - 1] + m[d] + m[d + 1])]
    if len(three) >= 15:
        y, *x = zip(*three)
        out["beta_dm_20"] = fsum(regression(y, x)[0])
    if len(both := pairs(250)) >= 187.5:
        y, x = zip(*both)
        b, e = regression(y, [x])
        out["beta_250"], out["iv_250"] = b[0], deviation(e)
        normal = mean([m[d] for d in days(250)])
        y, x = zip(*[(a, b) for a, b in both if b < normal])
        out["beta_down_250"] = regression(y, [x])[0][0]
    own = [log(1 + s.ret[d]) for d in days(250) if s.traded[d] and not isnan(s.ret[d])]
    both = [(log(s.close[d] / s.close[d - 3]), fsum(log(1 + m[n]) for n in (d - 2, d - 1, d))) for d in days(750)
            if d >= 3 and all(s.traded[n] and not isnan(s.ret[n]) for n in (d - 2, d - 1, d))]
    if len(own) >= 187.5 and len(both) >= 562.5:
        y, x = zip(*both)
        out["beta_fp"] = covariance(x, y) / deviation(x) / deviation(y) * deviation(own) / deviation([log(1 + m[d]) for d in days(250)])

    def of_market(end):
        return math.prod(1 + m[d] for d in range(end - 4, end + 1)) - 1
    weeks = []
    for week in range(150):
        end = j - 5 * week
        if end >= 5 and trades(s, end - 4, end) >= 4 and not isnan(s.close[end] + s.close[end - 5]):
            weeks.append((s.close[end] / s.close[end - 5] - 1, *(of_market(end - 5 * lag) for lag in range(5))))
    if len(weeks) >= 52:
        y, *x = zip(*weeks)
        b, e = regression(y, x[:1])
        out["beta_w3"], out["iv_w3"] = b[0], deviation(e)
        out["price_delay"] = 1 - r_squared(y, x[:1]) / r_squared(y, x)

    out |= {"r_80_20": r(80, 20), "r_140_20": r(140, 20), "r_200_20": r(200, 20), "r_250_20": r(250, 20), "r_20_0": r(20, 0), "r_750_250": r(750, 250),
            "momentum_change": r(140, 20) - r(260, 140), "season_1": r(250, 230), "season_23": mean([r(500, 480), r(750, 730)])}
    spans = {}
    for start, stop in ((230, 0), (480, 250), (730, 500)):                             # sessions ago; the oldest span has 20 sessions, the others 21
        spans[start], early = [], start
        while not isnan(r(start, stop)) and early > stop:
            late = early - (20 if early == start else 21)
            spans[start].append(s.close[j - late] / s.close[j - early] - 1)
            early = late
    if spans[230]:
        out["season_other_1"] = mean(spans[230])
    if spans[480] and spans[730]:
        out["season_other_23"] = mean(spans[480] + spans[730])
    v = [s.close[d] for d in days(250) if not isnan(s.close[d])]                      # also on a halted day, which has the last one
    out["high_250"] = s.close[j] / max(v) if trades(s, j - 249, j) >= 187.5 else NONE
    if v := of(s.ret, 20):
        best = sorted(v, reverse=True)
        out["max5_20"], out["max1_20"] = mean(best[:5]), best[0]


def _months(out: dict[str, float], s: Stock, j: int, market: Everyone) -> None:
    """The items on 37 blocks of 20 sessions."""
    ends = [j - 20 * n for n in range(37)]
    returns = {e: s.close[e] / s.close[e - 20] - 1 for e in ends if trades(s, e - 19, e) >= 15 and not isnan(s.close[e] + s.close[e - 20])}
    if len(returns) >= 27.75:
        out["beta_m36"] = regression(list(returns.values()), [[market.month(e) for e in returns]])[0][0]
        out["beta_tail"] = regression(list(returns.values()), [[market.tail(e - 20) for e in returns]])[0][0]

    def residuals(rows: dict[int, tuple]) -> dict[int, float]:
        y, *x = zip(*rows.values())
        return dict(zip(rows, regression(y, x)[1]))

    def cut(e):
        return min(illiquidity(s, e), 29.75 / (0.3 * market.value(e - 20)))
    e_r = residuals({e: tuple(market.month(e - 20 * lag) for lag in range(3)) for e in ends})
    e_c = residuals({e: tuple(0.25 + 0.3 * market.cost(e - 20 * lag) * market.value(e - 20) for lag in range(3)) for e in ends})
    rows = {e: tuple(0.25 + 0.3 * cut(e - 20 * lag) * market.value(e - 20) for lag in range(3)) for e in ends
            if all(not isnan(illiquidity(s, e - 20 * lag)) for lag in range(3))}
    if len(rows) < 27.75:
        return
    e_i = residuals(rows)
    both = [e for e in ends if e in e_i and e in returns]
    if len(both) >= 27.75:
        r, i, m, c = ([x[e] for e in both] for x in (returns, e_i, e_r, e_c))
        variance = deviation([a - b for a, b in zip(m, c)]) ** 2
        out["beta_ret"], out["beta_lcc"], out["beta_lrc"], out["beta_lcr"] = (covariance(*z) / variance for z in ((r, m), (i, c), (r, c), (i, m)))
        out["beta_net"] = covariance([a - b for a, b in zip(r, i)], [a - b for a, b in zip(m, c)]) / variance


def _dividends(out: dict[str, float], s: Stock, j: int) -> None:
    if s.listed[j] >= 249:                       # it was on the list on the first of the 250 sessions
        out["dividend_yield"] = fsum(cash for d, cash in s.dividend.items() if j - 250 < d <= j) / s.cap[j]
    if s.listed[j] >= 499:
        last, before = any(j - 250 < d <= j for d in s.dividend), any(j - 500 < d <= j - 250 for d in s.dividend)
        out["dividend_start"], out["dividend_stop"] = float(last and not before), float(before and not last)


def _others(out: dict[str, float], s: Stock, j: int, stocks: list[Stock], industries: list) -> None:
    """What needs the other stocks of the day; ``industries`` names that of each stock on it."""
    def turned(x: Stock, k: int) -> list[float]:
        first = max(j - k + 1, 0)
        v = x.turnover[first:j + 1][x.traded[first:j + 1]].tolist()
        return [a for a in v if a == a]
    for k in (20, 120, 250):
        rest = [1 / fsum(v) for x in stocks if not isnan(x.close[j]) and len(v := turned(x, k)) >= 0.75 * k]
        if len(v := turned(s, k)) >= 0.75 * k:
            few = sum(1 for d in range(max(j - k + 1, 0), j + 1) if s.traded[d] and not isnan(s.turnover[d]) and s.volume[d] < 150_000)
            out[f"lm_{k}"] = (few + 1 / fsum(v) / (max(rest) + 1)) * k / len(v)
    mine = next(name for x, name in zip(stocks, industries) if x is s)
    peers = [x for x, name in zip(stocks, industries) if mine is not None and name == mine and x.universe[j]]
    sizes = [log(x.cap[j]) for x in peers if not isnan(x.cap[j])]
    out["size_ia"] = log(s.cap[j]) - mean(sizes) if len(sizes) >= 5 else NONE
    year = [x.close[j - 20] / x.close[j - 250] - 1 for x in peers if j >= 250 and not isnan(x.close[j - 250]) and trades(x, j - 249, j - 20) >= 172.5]
    out["industry_250_20"] = mean(year) if len(year) >= 5 else NONE
    for name, k in (("industry_120", 120), ("industry_leaders_20", 20)):
        found = [(x.cap[j - k], x.close[j] / x.close[j - k] - 1) for x in peers if j >= k and not isnan(x.cap[j - k] + x.close[j - k]) and trades(x, j - k + 1, j) >= 0.75 * k]
        if len(found) >= 5:
            found.sort(key=lambda f: -f[0])
            if k == 20:
                found = found[:math.ceil(len(found) * 3 / 10)]
            out[name] = fsum(w * v for w, v in found) / fsum(w for w, _ in found)


#: how far two values near zero may differ; these items are themselves that small, so for them it is less
NEAR_ZERO, SMALL_ITEMS = 1e-9, {**dict.fromkeys(("ami_20", "ami_120", "ami_250"), 0.0), **dict.fromkeys(("beta_lcc", "beta_lrc", "beta_lcr"), 1e-13)}


def same(name: str, a: float, b: float) -> bool:
    return isnan(a) and isnan(b) or abs(a - b) <= max(1e-6 * abs(b), SMALL_ITEMS.get(name, NEAR_ZERO))


# -- a made-up market ------------------------------------------------------------------------------

CALENDAR = pd.bdate_range("2009-01-01", "2016-12-30").drop("2016-01-01")
SESSIONS = CALENDAR[CALENDAR >= "2012-01-04"]
FIRST = int(SESSIONS.searchsorted(pd.Timestamp("2016-01-04")))
NAMES = [f"{n:06d}.SZ" for n in range(1, 10)] + [f"{n}.SH" for n in range(600010, 600018)]
PLAIN, SPLIT, OFTEN, LONG, YOUNG, WARNED, SMALL, HOLES, GONE, LATE, MOVED = NAMES[:11]              # what each of these is, see below


def _world() -> dict:
    """Seventeen stocks. ``SPLIT`` gives ten for ten and pays inside a halt, ``OFTEN`` is halted again and again, ``LONG`` for four months, ``YOUNG`` is listed late in
    2015, ``WARNED`` is ST for a while, ``SMALL`` trades few shares and on some days almost none, ``HOLES`` lacks rows and has a day nobody explains, ``GONE`` is
    delisted, of ``LATE`` the share capital is known late, ``MOVED`` changes its industry. Dividends: ``PLAIN`` every year, two begin, two stop."""
    g, size = np.random.default_rng(7), len(SESSIONS)
    common = g.normal(0.0004, 0.012, size) * np.where(g.random(size) < 0.05, 2.5, 1)
    cash = {PLAIN: {t: 0.3 for t in range(110, size, 250)}, SPLIT: {1105: 0.5}, WARNED: {600: 0.1, 1210: 0.2}, MOVED: {840: 0.4}, NAMES[12]: {900: 0.2, 1000: 0.1}, HOLES: {1120: 0.1}}
    panel, shares = [], []
    for n, symbol in enumerate(NAMES):
        slow = np.r_[0.0, common[:-1]]
        r = (0.5 + 0.08 * n) * common + 0.2 * (n % 3) * slow + g.standard_t(5, size) * 0.013
        volume = np.exp(g.normal(np.log(3e6 if symbol != SMALL else 1.6e5), 0.5, size)).round()
        if symbol == SMALL:
            volume[1005:1018] = 1
        start, stop = (int(SESSIONS.searchsorted(pd.Timestamp("2015-10-12"))) if symbol == YOUNG else 0), size
        halts = {SPLIT: [(1100, 1110)], LONG: [(1090, 1175)], OFTEN: [(a, a + int(g.integers(1, 9))) for a in g.integers(5, size - 10, 50)]}.get(symbol, [(int(g.integers(300, 1200)), 0)])
        for a, b in halts:
            volume[a:max(b, a + 3)] = 0
        volume[start] = 2e6
        factor, moved = np.ones(size), 0.0
        price, close = 10.0 + n, np.zeros(size)
        ex = {SPLIT: {1105: 2.0}, OFTEN: {700: 1.3}, PLAIN: {1150: 1.5, 400: 1.1}, SMALL: {1130: 1.6}}.get(symbol, {})
        for t in range(size):                    # what a halt holds back comes on the first day after it
            moved += r[t]
            if t in ex:
                price, factor[t:] = price / ex[t], factor[t:] * ex[t]
            if volume[t] > 0:
                price, moved = max(price * math.exp(moved), 0.5), 0.0
            close[t] = round(price, 2)
        wide = np.abs(g.normal(0, 0.01, (2, size)))
        f = pd.DataFrame({"symbol": symbol, "trade_date": SESSIONS, "open": close, "high": (close * (1 + wide[0])).round(2), "low": (close * (1 - wide[1])).round(2), "close": close,
                          "volume": volume, "adjust_factor": factor, "is_st": False, "is_limit_up": False, "is_limit_down": False, "is_suspended": volume == 0,
                          "suspension_status": np.where(volume == 0, "TRUE", "FALSE"), "delisting_writeoff": False, "buy_excluded": False, "ca_cash_per_share": 0.0, "ca_basis": ""})
        f["amount"] = f["volume"] * (f["high"] + f["low"]) / 2
        for t, paid in cash.get(symbol, {}).items():
            f.loc[t, ["ca_cash_per_share", "ca_basis"]] = [paid, "corporate_action"]
        if symbol == LATE:
            f.loc[1100, ["ca_cash_per_share", "ca_basis"]] = [1.7, "factor_value_equivalent"]
        if symbol == OFTEN:
            f.loc[700, "ca_basis"] = "corporate_action"                                # new shares, no cash
        if symbol == WARNED:
            f.loc[1080:1200, "is_st"] = True
        if symbol == HOLES:
            f.loc[1120, ["volume", "amount", "is_suspended", "suspension_status"]] = [0.0, 0.0, True, "UNKNOWN"]
            f = f.drop(range(900, 905))
        if symbol == GONE:
            f.loc[1130:1159, "buy_excluded"], f.loc[1160:1170, "delisting_writeoff"] = True, True
            stop = 1171
        panel.append(f.iloc[start:stop] if symbol != HOLES else f)
        count, tradable = 1e8 * (1 + n % 4), 4e7 * (1 + n % 3)
        steps = [(SESSIONS[1060] if symbol == LATE else CALENDAR[0], 1.0), *((SESSIONS[t], factor[t]) for t in ex)]
        shares.append(pd.DataFrame({"symbol": symbol, "effective_date": [d for d, _ in steps], "notice_date": [d for d, _ in steps], "available_at": [d for d, _ in steps],
                                    "total_shares": [count * x for _, x in steps], "listed_a_shares": [tradable * x for _, x in steps], "quality_status": "OK"}))
    industry = {s: "SW:A" if n < 9 else "SW:B" if n < 15 else "SW:C" for n, s in enumerate(NAMES)}
    rows = [(s, name, SESSIONS[0], pd.NaT, SESSIONS[0]) for s, name in industry.items() if s != MOVED]
    rows += [(MOVED, "SW:B", SESSIONS[0], SESSIONS[1149], SESSIONS[0]), (MOVED, "SW:A", SESSIONS[1150], pd.NaT, SESSIONS[1160])]
    listed = pd.Series({s: SESSIONS[0] - pd.Timedelta(days=40 * n + 200) for n, s in enumerate(NAMES)})
    listed[YOUNG] = pd.Timestamp("2015-10-12")
    panel = pd.concat(panel, ignore_index=True)
    return dict(panel=panel.assign(available_at=panel["trade_date"] + pd.Timedelta(hours=15)), shares=pd.concat(shares, ignore_index=True),
                membership=pd.DataFrame(rows, columns=["symbol", "industry", "start_date", "end_date", "available_at"]), listed=listed, calendar=CALENDAR)


@pytest.fixture(scope="module")
def world():
    return _world()


def _built(world, module=pi):
    p = module.trading(**world)
    return p, module.compute(p, FIRST)


@pytest.fixture(scope="module")
def built(world):
    return _built(world)


@pytest.fixture(scope="module")
def truth(world):
    """{(stock, session): its items} by the plain program, for the sessions that matter and some drawn at random."""
    everyone, g, of = Everyone(**world), np.random.default_rng(3), {s: n for n, s in enumerate(NAMES)}
    cells = {(i, j) for i in range(len(NAMES)) for j in (FIRST, len(SESSIONS) - 1)}
    cells |= {(of[s], j) for s, days in {SPLIT: (1099, 1104, 1105, 1110, 1118), LONG: (1089, 1100, 1174, 1175, 1200, 1250), YOUNG: (1050, 1100, 1180), WARNED: (1100, 1209, 1210),
                                         HOLES: (1120, 1125), GONE: (1159, 1165), LATE: (1059, 1070, 1080, 1101), MOVED: (1089, 1090, 1155, 1160), PLAIN: (1109, 1110, 1111, 1155), SMALL: (1140, 1160)}.items() for j in days}
    cells |= {(int(g.integers(len(NAMES))), int(g.integers(FIRST, len(SESSIONS)))) for _ in range(70)}
    return {cell: everyone.items(*cell) for cell in sorted(cells)}


def _wrong(out, truth) -> set[str]:
    return {name for (i, j), items in truth.items() for name, x in items.items() if not same(name, float(out[name][i, j - FIRST]), x)}


# -- the tests ----------------------------------------------------------------------------------------

def test_there_are_71_items_each_with_its_paper_and_its_unit(built):
    assert len(pi.ITEMS) == 71 and set(built[1]) == set(pi.ITEMS) and all(x.formula and x.unit and x.paper for x in pi.ITEMS.values())
    assert all(x.dtype == np.float32 and x.shape == (17, len(SESSIONS) - FIRST) and not np.isinf(x).any() for x in built[1].values())


def test_the_arrays_are_those_of_the_plain_program(built, truth):
    assert _wrong(built[1], truth) == set()
    values = {name: [x[name] for x in truth.values()] for name in pi.ITEMS}
    assert {name for name, x in values.items() if sum(not isnan(v) for v in x) < 60 or not any(map(isnan, x))} == set()
    assert all({0.0, 1.0} <= set(values[name]) for name in ("dividend_start", "dividend_stop")) and max(values["lm_20"]) > 5


def test_the_highest_close_is_also_that_of_a_halted_day(built):
    """The halt at the start of the window carries a price from before it."""
    i, j = NAMES.index(PLAIN), 1200
    close, traded = built[0].close.copy(), built[0].traded.copy()
    close[i, j - 249:j - 239], traded[i, j - 249:j - 239] = 1000.0, False
    p = dataclasses.replace(built[0], close=close, traded=traded)
    assert pi.of_stock(p, i, FIRST, pi.market(built[0], FIRST))["high_250"][j - FIRST] == close[i, j] / 1000.0


def test_the_cost_of_a_stock_that_hardly_trades_is_cut(built):
    market = pi.market(built[0], FIRST)
    assert 0 < market.capped.sum() < market.counted.sum() / 50


def test_the_prices_and_the_universe_are_those_of_the_fields(built, world):
    p, found = built[0], fields.build(**world, flows=no_flows())
    np.testing.assert_array_equal(found.universe, p.universe)
    np.testing.assert_array_equal(found.industry, p.industry)
    for name in ("close", "high", "low", "ret1", "market_cap"):
        np.testing.assert_array_equal(found.values[name], getattr(p, name).astype(np.float32), err_msg=name)
    for name in ("turnover", "amount"):          # on a day without a trade they are not used
        np.testing.assert_array_equal(found.values[name][p.traded], getattr(p, name).astype(np.float32)[p.traded], err_msg=name)


def no_flows() -> dict[str, pd.DataFrame]:
    """The flow tables that ``fields.build`` wants, without a row."""
    text, days = {"symbol", "buyer", "seller", "direction", "quality_status"}, {"trade_date", "available_at"}
    columns = {"margin": ("loan_balance", "loan_purchases", "loan_repayments", "short_balance_shares", "short_sales_shares"), "block_trades": ("amount", "volume", "close", "price", "buyer", "seller"),
               "unusual": ("seats_bought", "seats_sold"), "institutions": ("bought", "sold"), "holders": ("shares", "direction"), "intraday": STATISTICS}
    return {name: pd.DataFrame({c: pd.Series(dtype=object if c in text else "datetime64[ns]" if c in days else float)
                                for c in ("symbol", "trade_date", "available_at", "quality_status", *more)}) for name, more in columns.items()}


def _changed_by_the_future(world, module, whole, cuts=("2016-08-31",)) -> set[str]:
    (p, out), found = whole, set()
    for day in map(pd.Timestamp, cuts):
        then, items = _built(until(world, day), module)
        rows, n = p.symbols.get_indexer(then.symbols), len(then.sessions) - FIRST
        found |= {name for name in out if not np.array_equal(out[name][rows, :n], items[name], equal_nan=True)}
    return found


def test_nothing_changes_when_the_later_days_are_not_on_file(world, built):
    assert _changed_by_the_future(world, pi, built, ("2016-01-29", "2016-06-08", "2016-08-31")) == set()


def test_several_processes_give_the_same_arrays(built):
    again = pi.compute(built[0], FIRST, workers=3, at_once=4)
    assert all(np.array_equal(again[name], x, equal_nan=True) for name, x in built[1].items())


#: name -> (text of the module, what a careless hand writes instead, items that must come out wrong, whether later days change earlier values too)
FAULTS = {
    "windows one session too long": ("return sliding_window_view(np.concatenate([before, x]), length)[first:]",
                                     "return sliding_window_view(np.concatenate([before, before[:1], x]), length + 1)[first:]", {"turn_20", "beta_250", "iv_20", "beta_fp", "high_250"}, False),
    "windows end one session later": ("length)[first:]\n\n\ndef _blocks", "length)[np.minimum(np.arange(first, len(x)) + 1, len(x) - 1)]\n\n\ndef _blocks",
                                      {"turn_20", "ami_250", "max5_20", "iv_w3", "beta_m36"}, True),
    "past returns end one session later": ("    known = _shift(days, b)", "    close = np.concatenate([close[..., 1:], close[..., -1:]], axis=-1)\n    known = _shift(days, b)",
                                           {"r_20_0", "r_750_250", "industry_120"}, True),
    "a halted day is a return of zero": ("known = traded & np.isfinite(ret)", "known = np.isfinite(ret)", {"iv_20", "tv_20", "beta_250", "ts_20", "beta_fp"}, False),
    "a halted day is a turnover of zero": ("usable, x = window(traded & np.isfinite(x), k), window(x, k)", "usable, x = window(np.isfinite(x), k), window(x, k)",
                                           {"turn_20", "vturn_120", "cvdtv_250", "dtv_20"}, False),
    "raw instead of adjusted prices": ("_carry(np.where(traded, raw * factor, np.nan))", "_carry(np.where(traded, raw, np.nan))", {"r_20_0", "r_250_20", "high_250", "iv_250"}, False),
    "the adjusted price for the raw one": ('out["price"] = p.raw_close[i, first:]', 'out["price"] = p.close[i, first:]', {"price"}, False),
    "the market weighted by the value of the same day": ("w = p.market_cap[:, j - 1]", "w = p.market_cap[:, j]", {"beta_250", "iv_20", "cs_20", "price_delay", "beta_m36"}, False),
    "the market weighted equally": ("w = p.market_cap[:, j - 1]", "w = np.ones(len(r))", {"beta_250", "iv_20", "beta_w3", "beta_ret"}, False),
    "the market of all stocks": ("w = p.market_cap[:, j - 1]\n                inside = p.universe[:, j] & ", "w = p.market_cap[:, j - 1]\n                inside = ", {"beta_250", "iv_20"}, False),
    "deviations divide by n": ("return np.sqrt(_sum(d * d) / (n - 1))", "return np.sqrt(_sum(d * d) / n)", {"vturn_20", "tv_20", "iv_250", "cvdtv_120"}, False),
    "no least number of days": ("return np.where(n >= USABLE * length, n, np.nan)", "return np.where(n >= 8, n, np.nan)", {"turn_250", "iv_20", "beta_250", "max5_20", "lm_120", "beta_m36"}, False),
    "no least number of days in past returns": ("return np.where(known, _shift(close, b)", "return np.where(days >= 0, _shift(close, b)", {"r_20_0", "r_80_20", "industry_leaders_20"}, False),
    "no least number of weeks": ("LEAST_BLOCKS, LAGS = 5, 150, 52, 4", "LEAST_BLOCKS, LAGS = 5, 150, 8, 4", {"beta_w3", "iv_w3", "price_delay"}, False),
    "a week of one trading day counts": (">= USABLE * BLOCK)", ">= 1)", {"beta_w3", "price_delay"}, False),
    "industry means over all stocks": ("np.isfinite(value) & p.universe[:, j] & (p.industry[:, j] >= 0)", "np.isfinite(value) & (p.industry[:, j] >= 0)", {"size_ia", "industry_120"}, False),
    "industries of a few stocks": ("PEERS, LEADERS = 5,", "PEERS, LEADERS = 1,", {"size_ia", "industry_120", "industry_leaders_20"}, False),
    "industries weighted by the value of today": ("then = p.market_cap[:, j - k] if j >= k", "then = p.market_cap[:, j] if j >= k", {"industry_120", "industry_leaders_20"}, False),
    "the smallest stocks lead": ("np.lexsort((-weight, of))", "np.lexsort((weight, of))", {"industry_leaders_20"}, False),
    "the lead of Dimson's beta reaches past the signal day": (
        "inner = usable[:, :-1] &", "before, after = window(_shift(m, 1), MONTH)[:, 1:], window(np.r_[m[1:], np.nan], MONTH)[:, 1:]\n"
        "    x, y, usable = (np.c_[z[:, 1:], z[:, -1:]] for z in (x, y, usable))\n    inner = usable[:, :-1] &", {"beta_dm_20"}, True),
    "Dimson's beta without its lead": ("for z in (before, x[:, :-1], after)))[0])", "for z in (before, x[:, :-1])))[0])", {"beta_dm_20"}, False),
    "running sums in float32": ("def _sum(x: np.ndarray) -> np.ndarray:\n    return x.sum(axis=1)",
                                "def _sum(x: np.ndarray) -> np.ndarray:\n    whole = np.cumsum(x.ravel(), dtype=np.float32).reshape(x.shape)[:, -1].astype(float)\n    return np.diff(whole, prepend=0.0)",
                                {"dtv_250", "vturn_120", "beta_250", "ts_20"}, False),
    "adjusted shares are counted as few": ("volume=volume, tradable", "volume=volume / factor, tradable", {"lm_20"}, False),
    "a halted day counts as one with few shares": ("_sum(usable & (window(p.volume[i], k) < FEW_SHARES))", "_sum(window(p.volume[i], k) < FEW_SHARES)", {"lm_20", "lm_250"}, False),
    "the deflator is that of the stock itself": ('parts[f"_rest_{k}"] / (most + 1)', 'parts[f"_rest_{k}"] / (parts[f"_rest_{k}"] + 1)', {"lm_20", "lm_120"}, False),
    "the lower half of all days": ("low = usable & (x < market.mean[first:, None])", "low = usable & (x < 0)", {"beta_down_250"}, False),
    "skewness of the return for that of the residual": ("_skewness(e, n), _skewness(dy, n)", "_skewness(dy, n), _skewness(dy, n)", {"isc_20"}, False),
    "the tail risk of the same block": ("_shift(market.tail, MONTH)", "market.tail", {"beta_tail"}, False),
    "the tail of all stocks": ("returns.append(r[p.universe[:, j] & ", "returns.append(r[", {"beta_tail"}, False),
    "innovations of the first order": ("- b[:, :1] * dx[0] - b[:, 1:] * dx[1], np.nan)", "- b[:, :1] * dx[0], np.nan)", {"beta_ret", "beta_lcc", "beta_lrc", "beta_lcr", "beta_net"}, False),
    "innovations fitted to the whole sample": ("    b = _slopes(dy, *dx)[0]\n    return", "    b = _slopes(dy, *dx)[0][-1:]\n    return", {"beta_ret", "beta_lcc", "beta_net"}, True),
    "costs without the size of the market": ("size = _shift(value, MONTH) / value[min(MONTH, count) - 1]", "size = _shift(value, MONTH) * 0 + 1", {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "no cap on the cost": ("MOST_COST, MILLION = 0.25, 0.30, 30.0,", "MOST_COST, MILLION = 0.25, 0.30, 3e9,", {"beta_lcc", "beta_lcr", "beta_net"}, False),
    "the market's illiquidity over the stocks of another day": ("inside = p.universe[:, j] & np.isfinite(w) & np.isfinite(x)", "inside = p.universe[:, j - MONTH] & np.isfinite(w) & np.isfinite(x)",
                                                               {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "a step of the factor is a dividend": ('.where(panel["ca_basis"].eq(DIVIDEND), 0.0)', "", {"dividend_yield", "dividend_start"}, False),
    "dividends on the shares after the ex-day": ("cash * _before(total)", "cash * total", {"dividend_yield"}, False),
    "the size of the universe for that of the market": ("value[j] = now[np.isfinite(now)].sum()", "value[j] = now[p.universe[:, j] & np.isfinite(now)].sum()", {"beta_lcc", "beta_lrc", "beta_net"}, False),
    "the median of the industry": (
        "= _of_industry(p, j, months[:, j])", "= [np.median(v) if c >= 0 and len(v := months[(p.industry[:, j] == c) & p.universe[:, j] & np.isfinite(months[:, j]), j]) >= 5 else np.nan "
        "for c in p.industry[:, j]]", {"industry_250_20"}, False),
    "the year of an industry weighted by value": ("_of_industry(p, j, months[:, j])", "_of_industry(p, j, months[:, j], p.market_cap[:, j - 250])", {"industry_250_20"}, False),
    "the year of an industry with the newest month": ('_past(p.close, p.traded, *PAST["r_250_20"])', "_past(p.close, p.traded, 250, 0)", {"industry_250_20"}, False),
    "twelve months of 240 sessions": ('"r_250_20": (250, 20)', '"r_250_20": (240, 20)', {"r_250_20", "industry_250_20"}, False),
    "three years of 720 sessions": ('"r_750_250": (750, 250)', '"r_750_250": (720, 240)', {"r_750_250"}, False),
    "the share of an industry that leads is rounded down": ("lead = place < -(-LEADERS[0] * count[of] // LEADERS[1])", "lead = place < LEADERS[0] * count[of] // LEADERS[1]", {"industry_leaders_20"}, False),
    "the leaders are a share of the stocks without a value too": ("lead = place < -(-LEADERS[0] * count[of]", "lead = place < -(-LEADERS[0] * np.bincount(code[p.universe[:, j] & (code >= 0)], minlength=size)[of]",
                                                                  {"industry_leaders_20"}, False),
    "a three-day return with a day that is not usable": (" & (_shift(known.astype(float), 1) == 1) & (_shift(known.astype(float), 2) == 1)", "", {"beta_fp"}, False),
    "Dimson's beta on fourteen days": ("    n = _enough(inner, MONTH)\n", "    n = np.where(_sum(inner) >= 14, _sum(inner), np.nan)\n", {"beta_dm_20"}, False),
    "the delay by adjusted R2": ("1 - _slopes(dy, dx[0])[1] / _slopes(dy, *dx)[1]", "1 - ((1 - (1 - _slopes(dy, dx[0])[1] / _sum(dy * dy)) * (n - 1) / (n - 2)) / "
                                 "(1 - (1 - _slopes(dy, *dx)[1] / _sum(dy * dy)) * (n - 1) / (n - 6)))", {"price_delay"}, False),
    "skewness with the variance of n - 1": ("(_sum(d * d) / n) ** 1.5", "(_sum(d * d) / (n - 1)) ** 1.5", {"ts_20", "isc_20"}, False),
    "the shares of the start of the window": ("/ p.tradable[i, first:]", "/ _shift(p.tradable[i], QUARTER - 1)[first:]", {"turn_60_now"}, False),
    "mean turnover for volume over the shares of today": ("window(p.volume[i], QUARTER), 0.0)) / _enough(usable, QUARTER) / p.tradable[i, first:]",
                                                          "window(turnover, QUARTER), 0.0)) / _enough(usable, QUARTER)", {"turn_60_now"}, False),
    "the return of the other months together over their number": ("np.sum(spans, axis=0)[first:]", "past(ends[-1], b)", {"season_other_1", "season_other_23"}, False),
    "the short month is the newest": ("*(b + OTHER_MONTH * n for n in range(OTHER_MONTHS)), b + YEAR - MONTH]", "b, *(b + MONTH + OTHER_MONTH * n for n in range(OTHER_MONTHS))]",
                                      {"season_other_1", "season_other_23"}, False),
    "a young stock paid nothing": ("np.where(on_list >= YEAR - 1, _sum", "np.where(on_list >= 0, _sum", {"dividend_yield"}, False),
}


def _module(old: str, new: str) -> types.ModuleType:
    text = Path(pi.__file__).read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{text.count(old)} times in the module: {old}"
    module = types.ModuleType("published_items_with_a_fault")
    module.__file__ = pi.__file__
    sys.modules[module.__name__] = module        # dataclasses look their module up
    exec(compile(text.replace(old, new), "published_items_with_a_fault", "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_planted_fault_is_seen(fault, world, truth):
    old, new, items, ahead = FAULTS[fault]
    module = _module(old, new)
    found = _built(world, module)
    assert items <= _wrong(found[1], truth)
    assert bool(_changed_by_the_future(world, module, found)) == ahead


# -- the program that writes and checks the table --------------------------------------------------------

@pytest.fixture
def files(tmp_path, world, monkeypatch):
    """The made-up market as the files that the program reads."""
    data, panel = tmp_path / "data", world["panel"]
    early = panel["trade_date"] < "2016-01-01"
    master = world["listed"].rename_axis("symbol").rename("listing_date").reset_index()
    for name, frame in {fields.PANELS["2012-01-04"]: panel[early].drop(columns="buy_excluded"), fields.PANELS["2016-01-04"]: panel[~early], table.SHARES: world["shares"],
                        table.INDUSTRIES: world["membership"], table.CALENDAR: pd.DataFrame({"trade_date": CALENDAR, "is_open": True}), table.MASTER: master}.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(data / name, index=False)
    monkeypatch.setattr(table, "INPUTS", {name: table.hash_file(data / name) for name in table.INPUTS})
    monkeypatch.setattr(table, "LAST_DAY", str(SESSIONS[-1].date()))
    monkeypatch.setattr(table.read, "__defaults__", (table.LAST_DAY, pi.COLUMNS))
    monkeypatch.setattr(table, "CUTS", ("2016-08-31",))
    monkeypatch.setattr(table, "code_state", lambda: {"commit": "none"})
    return types.SimpleNamespace(data=data, out=data / pi.FOLDER, workers=1, cuts=("2016-08-31",), pairs=25, catalogue=_catalogue(tmp_path / "table.csv", pi.ITEMS))


def _catalogue(path: Path, names) -> Path:
    path.write_text("\n".join(["verdict,group,columns,formula,changed", f"in,乙,{' '.join(names)},f,c", "out,乙,no_item,,", "in,甲,another_group,,"]), encoding="utf-8")
    return path


def test_the_table_is_written_checked_and_loaded(files, built, monkeypatch):
    table.cmd_build(files)
    with pytest.raises(ValueError, match="manifest.json"):                             # not checked, so there is nothing to load
        pi.load(files.out)
    table.cmd_check(files)
    items = pi.load(files.out, table.hash_file(files.out / "manifest.json"))
    assert items.sessions.equals(SESSIONS[FIRST:]) and items.symbols.tolist() == NAMES and dict(items.inputs) == table.INPUTS
    assert all(np.array_equal(items.values[name], x, equal_nan=True) for name, x in built[1].items())
    checks = table.json.loads((files.out / "checks.json").read_text())
    kept, last = pd.read_parquet(files.out / table.REBUILT), SESSIONS[FIRST:].get_loc("2016-08-31")
    assert checks["P2"]["rebuilt_values"] == {"file": table.REBUILT, "sha256": table.hash_file(files.out / table.REBUILT), "rows": 17} and kept.columns.tolist() == ["symbol", "trade_date", *pi.ITEMS]
    assert (kept["trade_date"] == "2016-08-31").all() and all(np.array_equal(kept[name], x[:, last], equal_nan=True) for name, x in built[1].items())
    proof = table.json.loads((files.out / table.PROOF).read_text())
    assert list(proof) == ["passed", "days", "columns", "inputs", "outputs", "code", "values"] and proof["passed"] is True and proof["days"] == ["2016-08-31"]
    assert proof["columns"] == {name: {"cells": 17 * (last + 1)} for name in pi.ITEMS} and proof["inputs"] == table.INPUTS and proof["code"] == checks["code_sha256"]
    assert len(proof["outputs"]) == 71 and all(table.hash_file(files.data / path) == sha for path, sha in proof["outputs"].items())
    assert proof["values"] == {"file": table.REBUILT, "sha256": table.hash_file(files.out / table.REBUILT)}
    assert list(checks)[-1] == "limit" and {"scripts/u0_published_items.py", "src/quantagent/factors/published_items.py"} <= set(checks["code_sha256"])
    assert checks["P0"]["different_cells"]["close"] == 0 and checks["P1"]["pairs"] == 25 and checks["P2"]["cuts"]["2016-08-31"]["sessions"] > 100
    assert checks["P3"]["turn_20"]["by_year"]["2016"] > 0.9 and len(checks["P4"]["price"]["extremes"]) == 17 and checks["cost_cap"]["cut"] > 0
    for again in (table.cmd_build, table.cmd_check):
        with pytest.raises(SystemExit, match="refusing"):
            again(files)
    with (files.out / "turn_20.npy").open("r+b") as f:
        f.seek(-4, 2)
        f.write(b"\x00\x00\x80\x3f")
    with pytest.raises(ValueError, match="turn_20"):
        pi.load(files.out, table.hash_file(files.out / "manifest.json"))
    (files.data / table.SHARES).write_bytes(b"another")
    with pytest.raises(SystemExit, match="share_capital"):
        table.pinned(files.data)


def test_a_program_with_other_items_than_the_table_builds_nothing(files, tmp_path):
    files.catalogue = _catalogue(tmp_path / "other.csv", [*list(pi.ITEMS)[1:], "industry_240_20"])
    with pytest.raises(SystemExit, match="industry_240_20"):
        table.cmd_build(files)
    assert not files.out.parent.exists() or not files.out.exists()


def test_what_was_not_known_at_22_o_clock_of_the_day_is_cut_off(world):
    day, hours = pd.Timestamp("2016-08-31"), pd.to_timedelta([15, 22, 23], unit="h")
    some = world["panel"][world["panel"]["trade_date"] == day].iloc[:3]
    late = {**world, "panel": some.assign(available_at=day + hours), "shares": world["shares"].iloc[:3].assign(available_at=day + hours),
            "membership": world["membership"].iloc[:3].assign(available_at=day + hours)}
    assert [len(until(late, day)[name]) for name in ("panel", "shares", "membership")] == [2, 2, 2]


def test_a_table_that_fails_a_check_gets_no_manifest(files, monkeypatch):
    table.cmd_build(files)
    path = files.out / "beta_250.npy"
    x = np.load(path)
    x[0, 3] += 1e-3
    np.save(path, x)
    unchecked = files.out / table.UNCHECKED
    about = table.json.loads(unchecked.read_text())
    about["extra"]["file_sha256"]["beta_250.npy"] = table.hash_file(path)
    unchecked.write_text(table.json.dumps(about))
    with pytest.raises(SystemExit) as stopped:
        table.cmd_check(files)
    assert table.json.loads((files.out / table.PROOF).read_text())["passed"] is False
    assert stopped.value.code == 3 and not (files.out / "manifest.json").exists()
    assert table.json.loads((files.out / "checks.json").read_text())["P2"]["cuts"]["2016-08-31"]["different_cells"] == {"beta_250": 1}


# -- three real companies by hand ------------------------------------------------------------------------
# The figures are those of the certified panel and of the share capital, typed in; the returns are worked out from the raw closes and what the companies paid.

#: Zhongjin Lingnan, 24 April to 22 May 2018: raw volume, high, low. On 16 May ten shares became fifteen and paid CNY 2.50.
LINGNAN = [(12574200, 9.47, 9.35), (19478500, 9.59, 9.35), (10746000, 9.58, 9.50), (15445000, 9.55, 9.32), (11422300, 9.47, 9.34), (10924900, 9.52, 9.36), (17848900, 9.43, 9.18),
           (10897900, 9.35, 9.23), (12290900, 9.42, 9.28), (15752000, 9.53, 9.36), (18752600, 9.64, 9.51), (17464800, 9.65, 9.55), (18127700, 9.72, 9.61), (15651900, 9.70, 9.61),
           (17772200, 9.71, 9.58), (23754800, 6.27, 6.18), (13897300, 6.22, 6.16), (18185500, 6.26, 6.16), (23714400, 6.33, 6.26), (17413600, 6.33, 6.22)]
#: Bohai Leasing, the first twenty sessions after a halt from 17 January to 16 July 2018: raw volume. It paid CNY 0.06 on 19 July.
BOHAI = [7650900, 131788700, 108482600, 68370000, 43496100, 44723700, 28210500, 38154800, 26116800, 19410900, 12792500, 20750600, 50729000, 21626300, 26510000, 25293600, 26991100, 32331300,
         24074400, 22918300]
#: CATL, listed on 11 June 2018: raw volume of its third to its sixty-second session, 5 September.
CATL = [45000, 74200, 256500, 1117400, 1310300, 1231600, 128170500, 69981900, 62553500, 44138800, 53080900, 45698500, 32470100, 33910000, 26282100, 34337700, 49213400, 31068900, 36484400,
        49120800, 43085200, 48202000, 29515100, 28615300, 27113800, 25074400, 42695600, 25014300, 26501000, 45719300, 39286900, 22809500, 18041800, 28128300, 17933600, 19853500, 17288800,
        15706900, 19964900, 14770800, 18474800, 11673800, 10949500, 11735600, 12916700, 10715200, 8224800, 10922900, 10208800, 8999900, 12193100, 13360900, 12915000, 18813900, 10333800,
        13681800, 15901200, 15910800, 8067500, 9689200]
BY_HAND = {
    ("000060.SZ", "2018-05-22"): {
        "price": 6.27, "size": log(6.27 * 3569685327), "r_20_0": 6.27 / ((9.67 - 0.25) / 1.5) * 9.67 / 9.43 - 1,
        "turn_20": (sum(v for v, _, _ in LINGNAN[:15]) / 2211664868 + sum(v for v, _, _ in LINGNAN[15:]) / 3317497299) / 20,       # the shares grew on the ex-day too
        "hl_spread": sum(2 * (h - low) / (h + low) for _, h, low in LINGNAN) / 20,
        "dividend_yield": (0.03 + 0.25) * 2379790218 / (6.27 * 3569685327), "dividend_start": 0.0, "dividend_stop": 0.0},           # also CNY 0.03 on 24 November 2017
    ("000415.SZ", "2018-08-13"): {
        "price": 3.65, "size": log(3.65 * 6184521282), "r_20_0": 3.65 / (4.79 - 0.06) * 4.79 / 5.84 - 1, "turn_20": sum(BOHAI) / 3547903027 / 20, "max1_20": 3.73 / 3.64 - 1,
        "dividend_yield": 0.06 / 3.65, "dividend_start": 0.0, "turn_120": NONE, "ami_250": NONE, "high_250": NONE, "r_80_20": NONE, "beta_250": NONE},
    ("000415.SZ", "2018-07-24"): {"turn_20": NONE, "r_20_0": NONE, "tv_20": NONE, "price": 4.30},
    ("300750.SZ", "2018-09-05"): {
        "price": 61.39, "size": log(61.39 * 2172437000), "age": log(1 + 19 + 31 + 31 + 5), "r_20_0": 61.39 / 71.52 - 1, "turn_60_now": sum(CATL) / 60 / 217243733,
        "r_80_20": NONE, "turn_120": NONE, "beta_w3": NONE, "dividend_yield": NONE, "dividend_stop": NONE, "season_1": NONE},
}


@pytest.fixture(scope="module")
def items():
    if not (table.DATA / pi.FOLDER / "manifest.json").exists() or len(pi.MANIFEST_SHA256) != 64:
        pytest.skip("the table is not on this computer")
    return pi.load(table.DATA / pi.FOLDER)


@pytest.mark.parametrize("symbol,day", BY_HAND)
def test_three_companies_by_hand(items, symbol, day):
    i, j = items.symbols.get_loc(symbol), items.sessions.get_loc(day)
    for name, x in BY_HAND[symbol, day].items():
        assert float(items.values[name][i, j]) == pytest.approx(x, rel=1e-6, abs=1e-8, nan_ok=True), name
