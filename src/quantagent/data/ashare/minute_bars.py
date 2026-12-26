"""What the minute bars of a session say about it: one row of statistics per stock and day (ALPHA_C33 section 2).

A session has 241 bars: the opening auction (labelled 09:30), 09:31 to 11:30 and 13:01 to 15:00. Only the last price,
the volume and the turnover of a minute are used, because a live source serves these too. A minute without a trade keeps
the price before it. "Continuous trading" is 09:31 to 14:57: Shenzhen closes with an auction, Shanghai since 2018-08-20.
Returns inside the day start at the end of the first minute with a trade, mostly the opening auction: the step from
yesterday's close is not part of them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MINUTES = 241
#: number of a bar on that grid
FIRST_HALF_HOUR, BEFORE_LAST_HALF_HOUR, LAST_CONTINUOUS = 30, 210, 237
BUSIEST = 24                                     # a tenth of the minutes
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


def sessions(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    """``bars`` (timestamp, close, volume, turnover) of one stock as matrices, sessions x 241.

    A session without any trade is left out. ``complete``: every label once, one may be absent; no impossible number.
    """
    day, at = place(bars["timestamp"].to_numpy())
    days, row = np.unique(day, return_inverse=True)
    inside, shape = at >= 0, (len(days), MINUTES)
    cell = row[inside] * MINUTES + at[inside]
    seen = np.bincount(cell, minlength=len(days) * MINUTES).reshape(shape)

    def put(name: str, empty: float) -> np.ndarray:
        out = np.full(shape, empty)
        out.flat[cell] = bars[name].to_numpy(dtype=float)[inside]
        return out
    volume, turnover, close = put("volume", 0.0), put("turnover", 0.0), put("close", np.nan)
    traded = volume > 0
    possible = (volume >= 0).all(1) & (turnover >= 0).all(1) & (np.where(traded, close, 1.0) > 0).all(1)
    complete = possible & (np.bincount(row[~inside], minlength=len(days)) == 0) & (seen <= 1).all(1) & ((seen == 0).sum(1) <= 1)
    last = np.maximum.accumulate(np.where(traded, np.arange(MINUTES), traded.argmax(1)[:, None]), axis=1)
    price, some = np.take_along_axis(close, last, 1), traded.any(1)
    return {"day": days[some], "price": price[some].round(3), "volume": volume[some], "turnover": turnover[some], "complete": complete[some]}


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


__all__ = ["MINUTES", "STATISTICS", "comovement", "compare", "live_bars", "place", "sessions", "statistics", "stock_days"]
