"""The published trading characteristics once more, by a plain program: one stock, one day, lists.

It was written from the definitions, not from ``factors.published_items``, and takes nothing but the names from it: the check of the table (gate P1) and the tests
compare the two. ``no_flows`` is for gate P0; ``BY_HAND``, three companies worked out by hand, is gate P5.
"""
from __future__ import annotations

import functools
import math
from math import fsum, isnan, log, sqrt

import numpy as np
import pandas as pd

from quantagent.data.ashare.minute_bars import STATISTICS
from quantagent.factors import published_items as pi

NONE = float("nan")


class Stock:
    """One stock's rows as lists over all sessions, nan where nothing is known."""

    def __init__(self, rows: pd.DataFrame, shares: pd.DataFrame | None, members: pd.DataFrame | None, listed, place: dict, calendar: dict, records: pd.DataFrame | None):
        size = len(place)
        (self.close, self.high, self.low, self.raw, self.ret, self.volume, self.turnover, self.amount, self.cap, self.age,
         self.listed, self.tradable) = (np.full(size, NONE) for _ in range(12))
        self.traded, self.universe, self.dividend = np.zeros(size, dtype=bool), np.zeros(size, dtype=bool), {}
        #: a halt of which the panels have no row: session -> (the last adjusted close, the last market value, the session on which a row came again)
        self.halt = {}
        #: sessions of which nobody knows whether they paid, or which paid without the panel saying so, each with the reason
        self.unknown_payment = {}
        cash_records = [] if records is None or pd.isna(listed) else sorted((day, paid) for day, paid in zip(records["ex_date"], records["cash_dividend_per_share"]) if paid > 0 and day >= listed)
        row_before = factor_before = None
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
            for silent in range(j if before is None else before + 1, j):               # nothing between the row before and this one: the halt went on
                self.halt[silent] = (last_close, last_cap, j)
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
            since_row_before = [paid for ex_day, paid in cash_records if ex_day <= day and (row_before is None or ex_day > row_before)]
            if basis == "corporate_action":
                if abs(sum(since_row_before) - cash) > 1e-9:
                    raise ValueError(f"the panel and the dividend table have another cash on {day}: the text does not know this case")
            elif basis == "factor_value_equivalent":
                self.unknown_payment[j] = "marked"
            elif row_before is None:
                if day > listed:                 # listed before: neither this day nor one before it was seen
                    self.unknown_payment[j] = "first row"
                elif since_row_before:
                    self.unknown_payment[j] = "record only"
            elif abs(factor / factor_before - 1) > 1e-9:
                self.unknown_payment[j] = "moved"
            elif since_row_before:
                self.unknown_payment[j] = "record only"
            row_before, factor_before = day, factor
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


def last_close(s: Stock, j: int) -> float:
    """The adjusted close of session j; a halted day keeps the last one, also when no row says so."""
    return s.halt[j][0] if j in s.halt else float(s.close[j])


def last_value(s: Stock, j: int) -> float:
    return s.halt[j][1] if j in s.halt else float(s.cap[j])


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

    def __init__(self, panel, shares, membership, listed, calendar, dividends):
        self.sessions = sorted(panel["trade_date"].unique())
        place, days = {d: n for n, d in enumerate(self.sessions)}, {d: n for n, d in enumerate(calendar)}
        by = [dict(tuple(f.groupby("symbol"))) for f in (shares, membership, dividends)]
        self.stocks = [Stock(rows, by[0].get(symbol), by[1].get(symbol), listed.get(symbol, pd.NaT), place, days, by[2].get(symbol)) for symbol, rows in panel.groupby("symbol", sort=True)]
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
        #: of a session the first one on which every halt without a row is over, so that the later signal days all see the same
        self.settled = [max([s.halt[j][2] for s in self.stocks if j in s.halt], default=j) for j in range(size)]
        for name in ("_value", "tail", "_cost", "industries", "month"):            # each day once
            setattr(self, name, functools.cache(getattr(self, name)))

    def month(self, j: int) -> float:
        return math.prod(1 + self.m[d] for d in range(j - 19, j + 1)) - 1

    def value(self, j: int, today: int) -> float:
        """The market value of every stock on the list over that at the end of the first twenty sessions. A halted one counts with its last value; where no row
        says that it was halted, that is seen on the day ``today`` if a row has come again by then."""
        return self._value(j, min(today, self.settled[j]))

    def _value(self, j: int, today: int) -> float:
        def total(d):
            return fsum(v for s in self.stocks if d not in s.halt or s.halt[d][2] <= today for v in [last_value(s, d)] if v == v)
        return total(j) / total(19)

    def cost(self, j: int, today: int) -> float:
        """The market's illiquidity in the block that ends with j; each stock's is cut at a cost of 30%."""
        return self._cost(j, min(today, self.settled[j - 20]))

    def _cost(self, j: int, today: int) -> float:
        top, bottom, most = [], [], 29.75 / (0.3 * self.value(j - 20, today))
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
        if j - a < 0 or isnan(last_close(s, j - a)) or isnan(last_close(s, j - b)) or trades(s, j - a + 1, j - b) < 0.75 * (a - b):
            return NONE
        return last_close(s, j - b) / last_close(s, j - a) - 1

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
            if d - 2 >= max(j - 749, 1) and all(s.traded[n] and not isnan(s.ret[n]) for n in (d - 2, d - 1, d))]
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
            spans[start].append(last_close(s, j - late) / last_close(s, j - early) - 1)
            early = late
    if spans[230]:
        out["season_other_1"] = mean(spans[230])
    if spans[480] and spans[730]:
        out["season_other_23"] = mean(spans[480] + spans[730])
    v = [last_close(s, d) for d in days(250) if not isnan(last_close(s, d))]           # also on a halted day, which has the last one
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
        return min(illiquidity(s, e), 29.75 / (0.3 * market.value(e - 20, j)))
    e_r = residuals({e: tuple(market.month(e - 20 * lag) for lag in range(3)) for e in ends})
    e_c = residuals({e: tuple(0.25 + 0.3 * market.cost(e - 20 * lag, j) * market.value(e - 20, j) for lag in range(3)) for e in ends})
    rows = {e: tuple(0.25 + 0.3 * cut(e - 20 * lag) * market.value(e - 20, j) for lag in range(3)) for e in ends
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
    """A day of ``unknown_payment`` in (t-250, t] leaves no yield, one in (t-500, t] no start and no stop; so does a first row of a stock listed before it
    that lies after the window's first day, since the days before that row were not seen either. Without a dividend the yield is 0, however short the time
    since the listing; start and stop need 500 sessions on the list."""
    if s.listed[j] >= 0 and not any(j - 250 < d <= j for d in s.unknown_payment):
        out["dividend_yield"] = fsum(cash for d, cash in s.dividend.items() if j - 250 < d <= j) / s.cap[j]
    if s.listed[j] >= 499 and not any(j - 500 < d <= j for d in s.unknown_payment):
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
    year = [last_close(x, j - 20) / last_close(x, j - 250) - 1 for x in peers if j >= 250 and not isnan(last_close(x, j - 250) + last_close(x, j - 20)) and trades(x, j - 249, j - 20) >= 172.5]
    out["industry_250_20"] = mean(year) if len(year) >= 5 else NONE
    for name, k in (("industry_120", 120), ("industry_leaders_20", 20)):
        found = [(last_value(x, j - k), x.close[j] / last_close(x, j - k) - 1) for x in peers if j >= k and not isnan(last_value(x, j - k) + last_close(x, j - k)) and trades(x, j - k + 1, j) >= 0.75 * k]
        if len(found) >= 5:
            found.sort(key=lambda f: -f[0])
            if k == 20:
                found = found[:math.ceil(len(found) * 3 / 10)]
            out[name] = fsum(w * v for w, v in found) / fsum(w for w, _ in found)


#: how far two values near zero may differ; these items are themselves that small, so for them it is less
NEAR_ZERO, SMALL_ITEMS = 1e-9, {**dict.fromkeys(("ami_20", "ami_120", "ami_250"), 0.0), **dict.fromkeys(("beta_lcc", "beta_lrc", "beta_lcr"), 1e-13)}


def same(name: str, a: float, b: float) -> bool:
    return isnan(a) and isnan(b) or abs(a - b) <= max(1e-6 * abs(b), SMALL_ITEMS.get(name, NEAR_ZERO))


def no_flows() -> dict[str, pd.DataFrame]:
    """The flow tables that ``fields.build`` wants, without a row."""
    text, days = {"symbol", "buyer", "seller", "direction", "quality_status"}, {"trade_date", "available_at"}
    columns = {"margin": ("loan_balance", "loan_purchases", "loan_repayments", "short_balance_shares", "short_sales_shares"), "block_trades": ("amount", "volume", "close", "price", "buyer", "seller"),
               "unusual": ("seats_bought", "seats_sold"), "institutions": ("bought", "sold"), "holders": ("shares", "direction"), "intraday": STATISTICS}
    return {name: pd.DataFrame({c: pd.Series(dtype=object if c in text else "datetime64[ns]" if c in days else float)
                                for c in ("symbol", "trade_date", "available_at", "quality_status", *more)}) for name, more in columns.items()}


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
        "r_80_20": NONE, "turn_120": NONE, "beta_w3": NONE, "dividend_yield": 0.0, "dividend_stop": NONE, "season_1": NONE},        # its first dividend had its ex-day on 22 July 2019
}
