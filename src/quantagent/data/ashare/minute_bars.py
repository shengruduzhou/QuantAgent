"""What the minute bars of a session say about it: one row of statistics per stock and day (ALPHA_C33 section 2).

A session has 241 bars: the opening auction (labelled 09:30), 09:31 to 11:30 and 13:01 to 15:00. Only the last price,
the volume and the turnover of a minute are used, because a live source serves these too. A minute without a trade keeps
the price before it. "Continuous trading" is 09:31 to 14:57: Shenzhen closes with an auction, Shanghai since 2018-08-20.
Returns inside the day start at the end of the first minute with a trade, mostly the opening auction: the step from
yesterday's close is not part of them.

The four hourly bars of ALPHA_C38 also use open, high and low. In each, the open is that of the first minute with a
trade, the close that of the last, high and low are over the minutes with a trade; a bar without one has volume and
amount 0 and no price. The source keeps prices in single precision: they are rounded to the third decimal here.
A day on which any of these opens, highs, lows or closes is more than one fen outside the daily panel's low and high
is not used at all (``outside_range``): the source has wrong numbers there. The panel's price never replaces one.
Wrong numbers inside the panel's range cannot be found this way, nor can minutes that fall short of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MINUTES = 241
#: number of a bar on that grid
FIRST_HALF_HOUR, BEFORE_LAST_HALF_HOUR, LAST_CONTINUOUS = 30, 210, 237
BUSIEST = 24                                     # a tenth of the minutes
#: places of the four hourly bars on that grid: 09:30-10:30 with the opening auction, 10:31-11:30, 13:01-14:00, 14:01-15:00
HOURS = ((0, 61), (61, 121), (121, 181), (181, MINUTES))
BAR = ("open", "high", "low", "close", "volume", "amount")
HOURLY = tuple(f"h{number}_{name}" for number in range(1, len(HOURS) + 1) for name in BAR)
HOURLY_PRICES = tuple(name for name in HOURLY if name.split("_")[1] in ("open", "high", "low", "close"))
RANGE_TOL = 0.0101                               # yuan, unadjusted: one fen and what a float adds to it
SMART_SHARE = 0.2
STATISTICS = {
    "auction_amount": "turnover of the opening auction",
    "first_half_hour_amount": "turnover 09:31-10:00",
    "last_half_hour_amount": "turnover 14:31-15:00",
    "closing_amount": "turnover 14:58-15:00, where there is one the closing auction",
    "rising_amount": "turnover of the minutes of continuous trading that end higher than the one before",
    "falling_amount": "the same for minutes that end lower",
    "busiest_amount": "turnover of the 24 busiest minutes of continuous trading",
    "first_half_hour_ret": "return from the first minute with a trade to 10:00",
    "last_half_hour_ret": "return 14:30-15:00",
    "intraday_vol": "square root of the sum of the squared five-minute returns",
    "downside_share": "share of the falling ones in that sum",
    "intraday_skew": "skewness of the five-minute returns around zero",
    "intraday_kurt": "kurtosis of the five-minute returns around zero",
    "path_efficiency": "size of the day's move over the sum of the sizes of its five-minute moves",
    "largest_rise": "largest five-minute return",
    "largest_fall": "smallest five-minute return",
    "intraday_drawdown": "largest fall from an earlier high of the day",
    "intraday_runup": "largest rise from an earlier low of the day",
    "return_autocorr": "correlation of successive five-minute returns",
    "minutes_at_high": "share of the minutes that end at the day's highest price",
    "minutes_at_low": "share of the minutes that end at the day's lowest price",
    "quiet_minutes": "share of the minutes of continuous trading without a trade",
    "price_volume_corr": "correlation of price and volume over the minutes of continuous trading",
    "move_volume_corr": "correlation of the size of the return and volume over these minutes",
    "smart_price": "average price of the minutes that moved most for their volume (a fifth of the volume) over that of all, minus 1",
    "twap": "average price of the day's minutes",
    "comovement": "correlation of the five-minute returns with the average of all stocks'",
}
#: tolerances against the daily panel: volume; the range of prices, one tick; the close, which in Shanghai was the average
#: of the last minute before 2018-08-20 and up to 3 % from the last price
SAME_VOLUME, TICK, SAME_CLOSE = 0.01, 0.011, 0.05


def place(timestamp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Day of each label and its place on the grid, -1 outside the hours of trading."""
    minute = timestamp.astype("datetime64[m]")
    day = minute.astype("datetime64[D]")
    m = (minute - day).astype(int)
    return day, np.select([(m >= 570) & (m <= 690), (m >= 781) & (m <= 900)], [m - 570, m - 660], -1)


def _grid(timestamp: np.ndarray):
    """The days of the labels, the day of each, whether it is inside the hours, its cell, and how to fill days x MINUTES."""
    day, at = place(timestamp)
    days, row = np.unique(day, return_inverse=True)
    inside, shape = at >= 0, (len(days), MINUTES)
    cell = row[inside] * MINUTES + at[inside]

    def put(values: pd.Series, empty: float) -> np.ndarray:
        out = np.full(shape, empty)
        out.flat[cell] = values.to_numpy(dtype=float)[inside]
        return out
    return days, row, inside, cell, put


def sessions(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    """``bars`` (timestamp, close, volume, turnover) of one stock as matrices, sessions x 241.

    A session without any trade is left out. ``complete``: every label once, one may be absent; no impossible number.
    """
    days, row, inside, cell, put = _grid(bars["timestamp"].to_numpy())
    seen = np.bincount(cell, minlength=len(days) * MINUTES).reshape((len(days), MINUTES))
    volume, turnover, close = put(bars["volume"], 0.0), put(bars["turnover"], 0.0), put(bars["close"], np.nan)
    traded = volume > 0
    possible = (volume >= 0).all(1) & (turnover >= 0).all(1) & (np.where(traded, close, 1.0) > 0).all(1)
    complete = possible & (np.bincount(row[~inside], minlength=len(days)) == 0) & (seen <= 1).all(1) & ((seen == 0).sum(1) <= 1)
    last = np.maximum.accumulate(np.where(traded, np.arange(MINUTES), traded.argmax(1)[:, None]), axis=1)
    price, some = np.take_along_axis(close, last, 1), traded.any(1)
    return {"day": days[some], "price": price[some].round(3), "volume": volume[some], "turnover": turnover[some], "complete": complete[some]}


def hour_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """``bars`` (timestamp, open, high, low, close, volume, turnover) of one stock as one row per day: trade_date and ``HOURLY``.

    Days without any trade are left out, as in ``sessions``. Whether a day may be used is not decided here.
    """
    days, _, _, _, put = _grid(bars["timestamp"].to_numpy())
    volume, turnover = put(bars["volume"], 0.0), put(bars["turnover"], 0.0)
    price = {name: put(bars[name], np.nan).round(3) for name in ("open", "high", "low", "close")}
    traded, row = volume > 0, np.arange(len(days))
    out = {"trade_date": days.astype("datetime64[ns]")}
    for number, (start, stop) in enumerate(HOURS, 1):
        mine = traded[:, start:stop]
        some, first, last = mine.any(1), start + mine.argmax(1), stop - 1 - mine[:, ::-1].argmax(1)
        values = (price["open"][row, first], np.where(mine, price["high"][:, start:stop], -np.inf).max(1),
                  np.where(mine, price["low"][:, start:stop], np.inf).min(1), price["close"][row, last])
        out |= {f"h{number}_{name}": np.where(some, value, np.nan) for name, value in zip(BAR, values)}
        out |= {f"h{number}_volume": volume[:, start:stop].sum(1), f"h{number}_amount": turnover[:, start:stop].sum(1)}
    return pd.DataFrame(out)[traded.any(1)].reset_index(drop=True)


def outside_range(hours: pd.DataFrame, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Which rows of hourly bars have an open, high, low or close more than one fen outside ``low`` to ``high``."""
    prices = hours[list(HOURLY_PRICES)].to_numpy(dtype=float)
    return (np.fmax.reduce(prices, axis=1) > high + RANGE_TOL) | (np.fmin.reduce(prices, axis=1) < low - RANGE_TOL)


def live_bars(days: list[dict]) -> pd.DataFrame:
    """Tencent's sessions of one stock as the bars ``sessions`` takes.

    A line is "HHMM price volume turnover", the last two since the opening; the first one is the opening auction. The
    volume comes in lots, for STAR stocks in shares, so its unit is taken from each session's average price. 13:00 only
    repeats 11:30, and what follows 15:00 is trading at the closing price, which the daily panel does not count either.
    """
    out = []
    for one in days:
        lines = pd.DataFrame([line.split()[:4] for line in one["data"]], columns=["label", "close", "volume", "turnover"])
        lines = lines[lines["label"].le("1500") & lines["label"].ne("1300")]
        close, volume, turnover = (lines[name].astype(float).to_numpy() for name in ("close", "volume", "turnover"))
        if not len(lines) or volume[-1] <= 0:
            continue
        lots = turnover[-1] / volume[-1] / close[-1]
        unit = 1 if 0.5 < lots < 2 else 100 if 50 < lots < 200 else None
        if unit is None:
            raise ValueError(f"{one['date']}: average price {lots:.3g} times the last price, so the unit of the volume is unknown")
        out.append(pd.DataFrame({"timestamp": pd.to_datetime(one["date"] + lines["label"], format="%Y%m%d%H%M"), "close": close,
                                 "volume": np.diff(volume, prepend=0.0) * unit, "turnover": np.diff(turnover, prepend=0.0)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["timestamp", "close", "volume", "turnover"])


def second_bars(rows: pd.DataFrame) -> pd.DataFrame:
    """Lines of the second collection (date, minute, close in fen, shares, value_fen) as the bars ``sessions`` takes.

    Its publisher withholds turnover that is estimated or does not fit. Such a minute stays without a number, so that the
    session is incomplete: price times volume would be our estimate, not the source's turnover.
    """
    return pd.DataFrame({"timestamp": pd.to_datetime(rows["date"]) + pd.to_timedelta(rows["minute"].astype(int), unit="min"),
                         "close": rows["close"] / 100, "volume": rows["shares"].astype(float), "turnover": rows["value_fen"] / 100})


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row by row; missing where one of the two does not move."""
    moves = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    return np.where(moves, (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1)), np.nan)


def statistics(price: np.ndarray, volume: np.ndarray, turnover: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """All of ``STATISTICS`` but the last, and the 48 five-minute returns that it needs. No sum of moves, no shape: missing."""
    with np.errstate(divide="ignore"):           # a price of zero makes a session incomplete
        log = np.log(price)
    five = np.diff(log[:, ::5], axis=1)
    every = slice(1, LAST_CONTINUOUS + 1)
    step, p, q, money = np.diff(log, axis=1)[:, :LAST_CONTINUOUS], price[:, every], volume[:, every], turnover[:, every]
    squares = (five ** 2).sum(1)
    some = np.where(squares > 0, squares, np.nan)
    centred = five - five.mean(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        order = np.argsort(-np.where(q > 0, np.abs(step) / np.sqrt(q), -1.0), axis=1, kind="stable")
        ranked, at_price = np.take_along_axis(q, order, 1), np.take_along_axis(p, order, 1)
        ranked = ranked * (ranked.cumsum(1) - ranked < SMART_SHARE * q.sum(1, keepdims=True))
        out = {
            "auction_amount": turnover[:, 0],
            "first_half_hour_amount": turnover[:, 1:FIRST_HALF_HOUR + 1].sum(1),
            "last_half_hour_amount": turnover[:, BEFORE_LAST_HALF_HOUR + 1:].sum(1),
            "closing_amount": turnover[:, LAST_CONTINUOUS + 1:].sum(1),
            "rising_amount": (money * (step > 0)).sum(1),
            "falling_amount": (money * (step < 0)).sum(1),
            "busiest_amount": np.partition(money, -BUSIEST, axis=1)[:, -BUSIEST:].sum(1),
            "first_half_hour_ret": price[:, FIRST_HALF_HOUR] / price[:, 0] - 1,
            "last_half_hour_ret": price[:, -1] / price[:, BEFORE_LAST_HALF_HOUR] - 1,
            "intraday_vol": np.sqrt(squares),
            "downside_share": (five ** 2 * (five < 0)).sum(1) / some,
            "intraday_skew": np.sqrt(five.shape[1]) * (five ** 3).sum(1) / some ** 1.5,
            "intraday_kurt": five.shape[1] * (five ** 4).sum(1) / some ** 2,
            "path_efficiency": np.abs(five.sum(1)) / np.where(squares > 0, np.abs(five).sum(1), np.nan),
            "largest_rise": five.max(1),
            "largest_fall": five.min(1),
            "intraday_drawdown": (1 - price / np.maximum.accumulate(price, axis=1)).max(1),
            "intraday_runup": (price / np.minimum.accumulate(price, axis=1) - 1).max(1),
            "return_autocorr": (centred[:, 1:] * centred[:, :-1]).sum(1) / np.where(squares > 0, (centred ** 2).sum(1), np.nan),
            "minutes_at_high": (price == price.max(1, keepdims=True)).mean(1),
            "minutes_at_low": (price == price.min(1, keepdims=True)).mean(1),
            "quiet_minutes": (q == 0).mean(1),
            "price_volume_corr": _corr(p, q),
            "move_volume_corr": _corr(np.abs(step), q),
            "smart_price": (at_price * ranked).sum(1) / ranked.sum(1) / ((p * q).sum(1) / q.sum(1)) - 1,
            "twap": price.mean(1),
        }
    return out, five


def comovement(day: np.ndarray, five: np.ndarray) -> np.ndarray:
    """Correlation of every row's five-minute returns with the average of all rows of its day."""
    order = np.argsort(day, kind="stable")
    starts = np.flatnonzero(np.r_[True, day[order][1:] != day[order][:-1]])
    out = np.full(len(day), np.nan)
    for rows in np.split(order, starts[1:]):
        mine = five[rows].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[rows] = _corr(mine, np.broadcast_to(mine.mean(0), mine.shape))
    return out


def stock_days(bars: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One stock's rows (statistics, and what they are compared with the daily panel by) and its five-minute returns."""
    s = sessions(bars)
    found, five = statistics(s["price"], s["volume"], s["turnover"])
    traded = np.where(s["volume"] > 0, s["price"], np.nan)
    return pd.DataFrame({"trade_date": s["day"].astype("datetime64[ns]"), **found, "volume": s["volume"].sum(1), "amount": s["turnover"].sum(1),
                         "low": np.nanmin(traded, axis=1), "high": np.nanmax(traded, axis=1), "close": s["price"][:, -1],
                         "complete": s["complete"]}), five


def compare(rows: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """OK, or why a row may not be used: the session is incomplete, or not the one the daily panel holds."""
    names = ["low", "high", "close", "volume"]
    keys = pd.MultiIndex.from_frame(panel[["symbol", "trade_date"]])
    held = panel[names].set_axis(keys).reindex(pd.MultiIndex.from_frame(rows[["symbol", "trade_date"]])).set_axis(rows.index)
    average = rows["amount"] / rows["volume"]
    return pd.Series(np.select([
        ~held["volume"].gt(0),
        ~rows["complete"],
        ~(rows["volume"] / held["volume"] - 1).abs().le(SAME_VOLUME),
        ~(rows["low"].ge(held["low"] - TICK) & rows["high"].le(held["high"] + TICK)
          & (rows["close"] - held["close"]).abs().le(SAME_CLOSE * held["close"])),
        ~average.between(held["low"] * 0.999, held["high"] * 1.001)],
        ["NOT_IN_PANEL", "INCOMPLETE", "OTHER_VOLUME", "OTHER_PRICE", "OTHER_TURNOVER"], "OK"), index=rows.index)


#: largest share of a source's traded stocks, per session and exchange, that the daily table may lack: with more it is cut,
#: and a share of it says nothing about the market
MAX_UNLISTED = 0.02


def covered(rows: pd.DataFrame, daily: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Two tables of sessions x exchanges, SH and SZ always: ``accepted``, the share of the daily table's traded stock-days that
    have an accepted row, and ``unlisted``, the share of the source's that the daily table lacks. Missing: nothing traded."""
    traded = daily[daily["volume"].gt(0)]
    accepted = pd.MultiIndex.from_frame(rows.loc[rows["quality_status"].eq("OK"), ["symbol", "trade_date"]])
    have = pd.Series(pd.MultiIndex.from_frame(traded[["symbol", "trade_date"]]).isin(accepted), index=traded.index)
    unlisted = rows["quality_status"].eq("NOT_IN_PANEL")
    return {name: what.groupby([of["trade_date"], of["symbol"].str[-2:]]).mean().unstack().reindex(index=days, columns=["SH", "SZ"])
            for name, what, of in (("accepted", have, traded), ("unlisted", unlisted, rows))}


def sessions_held(shares: dict[str, pd.DataFrame], lowest: float) -> pd.Series:
    """Which sessions have both exchanges: accepted rows for ``lowest`` of the traded stocks, measured by a daily table that is whole."""
    return shares["accepted"].ge(lowest).all(axis=1) & shares["unlisted"].le(MAX_UNLISTED).all(axis=1)


def look_back(held: pd.Series) -> dict:
    """The rule of an evening for its last five sessions: scored only with the last one; with one other missing it is marked,
    with two it is not scored."""
    missing = [f"{day.date()}" for day in held.index[~held.to_numpy()]]
    score = len(missing) < 2 and bool(held.iloc[-1])
    return {"sessions": [f"{day.date()}" for day in held.index], "missing": missing, "score": score, "mark": score and len(missing) == 1,
            "last_session_held": bool(held.iloc[-1])}


#: two sources may stand in for each other when, in every statistic, this share of the stock-days agrees within a hundredth
#: (or a thousandth of the day's spread, for what passes through zero) and every day's ranks correlate this well (docs/DATA.md)
MIN_WITHIN, MIN_RANK = 0.99, 0.999
#: other limits for one statistic, in comparisons from 2027-01-02 on: the live source counts whole lots, so a minute with an odd lot alone looks
#: quiet (ALPHA_C37 section 12, supplement 4, point 6). The two comparisons made before keep their files and verdicts
OTHER_LIMITS = {"quiet_minutes": (0.985, 0.998)}
#: a value missing on both sides is no agreement: with more of them than this a statistic was not compared
MAX_MISSING = 0.02
#: stocks a day whose average both sources are measured against: fewer are no market (ALPHA_C37 section 12, supplement 2, point 4)
MIN_SHARED = 200


def among_shared(one: tuple[pd.DataFrame, np.ndarray], other: tuple[pd.DataFrame, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows that both sources accepted, each with its correlation to the average, in its own source, of just these stocks."""
    tables = [(rows[good].reset_index(drop=True), five[good]) for rows, five in (one, other) for good in [rows["quality_status"].eq("OK").to_numpy()]]
    keys = [pd.MultiIndex.from_frame(rows[["symbol", "trade_date"]]) for rows, _ in tables]
    both, out = keys[0].intersection(keys[1]), []
    for (rows, five), key in zip(tables, keys):
        here = key.isin(both)
        rows = rows[here].reset_index(drop=True)
        out.append(rows.assign(comovement=comovement(rows["trade_date"].to_numpy(), five[here]).astype(np.float32)))
    return out[0], out[1]


def difference(one: pd.DataFrame, other: pd.DataFrame) -> tuple[dict[str, dict], pd.DataFrame, pd.DataFrame]:
    """Statistic by statistic, two tables of the accepted rows of the same stock-days; how far apart each value is in units of
    its day's spread (5th to 95th percentile of ``one``), missing where a side is; and where only one side has a value.
    Differences only, no value."""
    keys = ["symbol", "trade_date"]
    both = one.merge(other, on=keys, suffixes=("", "_other"), validate="one_to_one")
    day, out, apart, lone = both["trade_date"], {}, both[keys].copy(), both[keys].copy()
    for name in STATISTICS:
        x, y = both[name].astype(float), both[f"{name}_other"].astype(float)
        by_day = x.groupby(day)
        spread = day.map(by_day.quantile(0.95) - by_day.quantile(0.05))
        gap, neither, either = (x - y).abs(), x.isna() & y.isna(), x.isna() ^ y.isna()
        relative = (gap / x.abs()).where(gap.ne(0), 0.0)
        close = neither | relative.le(0.01)
        within = close | gap.le(1e-3 * spread)
        ranks = [1.0 if a.equals(b) else float(np.nan_to_num(a.corr(b))) for _, rows in both[~neither & ~either].groupby("trade_date")
                 for a, b in [(rows[name].rank(), rows[f"{name}_other"].rank())]]     # all alike on one side only: no correlation, 0
        apart[name], lone[name] = (gap / spread).where(gap.ne(0), 0.0), either
        measured, zero = ~neither & ~either, x.eq(0) & gap.gt(0)
        least, rank = OTHER_LIMITS.get(name, (MIN_WITHIN, MIN_RANK))
        out[name] = {"passed": bool(len(both) and within.mean() >= least and min(ranks, default=0.0) >= rank and neither.mean() <= MAX_MISSING),
                     "within": float(within.mean()), "within 1 %": float(close.mean()), "missing on one side": int(either.sum()), "missing on both sides": int(neither.sum()),
                     "equal": float((neither | gap.eq(0)).mean()), "median relative": float(relative[measured].median()),
                     "largest relative": float(relative[measured & ~zero].max()), "zero in one only": int((zero | (y.eq(0) & gap.gt(0))).sum()), "largest in spreads": float(apart[name].max()),
                     "largest at": [str(part)[:10] for part in both.loc[apart[name].idxmax(), keys]] if measured.any() else None,
                     "lowest rank correlation of a day": min(ranks, default=None)}
    return out, apart, lone


def minute_difference(one: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Where the bars of one stock and day differ between two sources, in counts, labels and ratios."""
    a, b = (bars.assign(at=bars["timestamp"].dt.strftime("%H:%M")).drop_duplicates("at").set_index("at")[["close", "volume", "turnover"]] for bars in (one, other))
    a, b = a.align(b, join="outer")
    lone = a["volume"].isna() ^ b["volume"].isna()
    volume, money = (a["volume"].fillna(0) - b["volume"].fillna(0)), (a["turnover"].fillna(0) - b["turnover"].fillna(0))
    traded = a["volume"].gt(0) & b["volume"].gt(0)
    price = (a["close"] - b["close"]).abs().gt(0.0051) & traded
    other_volume, other_money = volume.abs().gt(100), money.abs().gt(0.01 * a["turnover"].fillna(0).clip(lower=1e4))
    said = {"minutes in one only": int(lone.sum()), "minutes with a trade in one only": int((a["volume"].gt(0) ^ b["volume"].gt(0)).sum()),
            "minutes with another price": int(price.sum()), "minutes with another volume": int(other_volume.sum()),
            "minutes with another turnover": int(other_money.sum()), "volume of the day, ratio": float(b["volume"].sum() / a["volume"].sum()),
            "turnover of the day, ratio": float(b["turnover"].sum() / a["turnover"].sum())}
    for name, where in (("price", price), ("volume", other_volume), ("turnover", other_money), ("one only", lone)):
        if where.any():
            said[f"labels, {name}"] = list(where.index[where][:6])
    return said


__all__ = ["BAR", "MIN_SHARED", "among_shared", "HOURLY", "HOURLY_PRICES", "HOURS", "MINUTES", "RANGE_TOL", "STATISTICS", "comovement", "compare", "covered",
           "difference", "hour_bars", "live_bars", "look_back", "minute_difference", "outside_range", "place", "second_bars", "sessions",
           "sessions_held", "statistics", "stock_days"]
