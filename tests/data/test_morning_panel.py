"""The morning panel on made-up mornings: which trades count, when one cannot trade, and what a row is worth then."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import u0_morning_panel as P

from quantagent.data.ashare.execution_panel import verify_execution_panel

LABELS = np.r_[570:691, 781:901]                                                   # 09:30-11:30, 13:01-15:00
NO_ERRATA = pd.DataFrame({"symbol": ["999999.SH"], "trade_date": [pd.Timestamp("2020-01-01")]})


def at(clock: str) -> int:
    """Place of the bar with this label."""
    hours, minutes = map(int, clock.split(":"))
    return int(np.flatnonzero(LABELS == hours * 60 + minutes)[0])


def session(day, price=10.0, volume=100.0, **changes):
    """A day of 241 bars at one price; ``changes``: what else, as (first label, last label, price, volume)."""
    close, many = np.full(241, float(price)), np.full(241, float(volume))
    for first, last, p, v in changes.values():
        close[at(first):at(last) + 1], many[at(first):at(last) + 1] = p, v
    return pd.DataFrame({"timestamp": pd.Timestamp(day) + pd.to_timedelta(LABELS, unit="min"), "high": close, "low": close, "close": close, "volume": many, "turnover": many * close})


def daily(bars, symbol="600001.SH", **more):
    """The daily row that fits the bars."""
    traded = bars[bars["volume"] > 0]
    row = {"symbol": symbol, "trade_date": bars["timestamp"].iloc[0].normalize(), "low": traded["low"].min(), "high": traded["high"].max(), "open": traded["close"].iloc[0],
           "close": traded["close"].iloc[-1], "volume": traded["volume"].sum(), "adjust_factor": 1.0, "is_suspended": False, "is_st": False, "st_status": "FALSE", "buy_excluded": False,
           "gap_classification": "TRADED", "ca_cash_per_share": 0.0, "ca_share_ratio": 0.0, "ca_basis": "NONE", "delisting_writeoff": False}
    return row | more


def run(*days, symbol="600001.SH", listed="2001-01-01", states=()):
    """Rows of one stock: each day a frame of bars, or a whole daily row for a day without bars."""
    panel, minutes = [], []
    for n, day in enumerate(days):
        more = dict(states).get(n, {})
        if isinstance(day, pd.DataFrame):
            panel.append(daily(day, symbol, **more))
            minutes.append(P.mornings(day).assign(symbol=symbol))
        else:
            panel.append(day | {"symbol": symbol} | more)
    master = pd.DataFrame({"symbol": [symbol], "listing_date": [pd.Timestamp(listed)], "board": [None]})
    return P.morning_rows(pd.DataFrame(panel), pd.concat(minutes, ignore_index=True), master, NO_ERRATA).set_index("trade_date", drop=False)


DAYS = [str(d.date()) for d in pd.bdate_range("2021-03-01", periods=12)]


def flat(n, **more):
    return [session(d, **more) for d in DAYS[:n]]


def test_the_hour_holds_the_trades_after_ten_until_eleven_and_no_others():
    b = session(DAYS[0], a=("10:01", "10:30", 10.0, 100.0), b=("10:31", "11:00", 10.4, 300.0), c=("09:30", "10:00", 9.5, 9e5), d=("11:01", "11:30", 10.9, 9e5))
    row = P.mornings(b).iloc[0]
    assert (row["hour_volume"], row["hour_low"], row["hour_high"]) == (30 * 100 + 30 * 300, 10.0, 10.4)
    assert row["hour_price"] == pytest.approx((3000 * 10 + 9000 * 10.4) / 12000)
    out = run(session(DAYS[0]), b.assign(timestamp=b["timestamp"] + pd.Timedelta(days=1)))
    assert out["close"].iloc[1] == pytest.approx(10.3) and out["volume"].iloc[1] == 12000 and out["amount"].iloc[1] == pytest.approx(123600)
    assert out["available_at"].iloc[1] == pd.Timestamp(DAYS[1]) + pd.Timedelta(hours=11)


@pytest.mark.parametrize("name, changes, up, down", [
    ("locked from the open", {"a": ("09:30", "15:00", 11.0, 100.0)}, True, False),
    ("locked, opened before ten and not back", {"a": ("09:30", "09:50", 11.0, 100.0), "b": ("09:51", "15:00", 10.8, 100.0)}, False, False),
    ("opened within the hour", {"a": ("09:30", "10:20", 11.0, 100.0), "b": ("10:21", "15:00", 10.8, 100.0)}, True, False),
    ("reached the limit within the hour", {"a": ("09:30", "10:58", 10.9, 100.0), "b": ("10:59", "15:00", 11.0, 100.0)}, True, False),
    ("reached the limit after the hour", {"a": ("09:30", "11:00", 10.9, 100.0), "b": ("11:01", "15:00", 11.0, 100.0)}, False, False),
    ("one cent below the limit", {"a": ("09:30", "15:00", 10.99, 100.0)}, False, False),
    ("locked at the lower limit", {"a": ("09:30", "15:00", 9.0, 100.0)}, False, True),
    ("touched the lower limit within the hour", {"a": ("10:30", "10:30", 9.0, 100.0)}, False, True),
])
def test_a_ten_percent_board(name, changes, up, down):
    row = run(*flat(6), session(DAYS[6], **changes)).iloc[-1]
    assert (row["is_limit_up"], row["is_limit_down"], row["morning_status"]) == (up, down, "OK"), name
    assert not row["is_suspended"]


def test_a_minute_that_only_touched_the_limit_counts_though_it_closed_below():
    b = session(DAYS[6])
    b.loc[at("10:40"), "high"] = 11.0
    row = run(*flat(6), b).iloc[-1]
    assert row["is_limit_up"] and row["high"] == 11.0 and row["close"] == 10.0


@pytest.mark.parametrize("symbol, day, status, factor, limit", [
    ("300001.SZ", "2021-03-02", "FALSE", 1.2, True), ("300001.SZ", "2021-03-02", "FALSE", 1.1, False), ("300001.SZ", "2020-08-21", "FALSE", 1.1, True),
    ("688001.SH", "2021-03-02", "FALSE", 1.2, True), ("600001.SH", "2021-03-02", "TRUE", 1.05, True), ("600001.SH", "2021-03-02", "FALSE", 1.05, False),
    ("600182.SH", "2021-03-02", "FALSE", 1.05, True),                              # a share-reform stock with 5 % whatever its ST state
])
def test_other_boards_and_st(symbol, day, status, factor, limit):
    days = [str(d.date()) for d in pd.bdate_range(end=day, periods=8)]
    b = [session(d) for d in days[:-1]] + [session(days[-1], price=round(10 * factor, 2))]
    row = run(*b, symbol=symbol, states={n: {"st_status": status} for n in range(8)}.items()).iloc[-1]
    assert row["is_limit_up"] == limit and row["morning_status"] == "OK"


def test_the_first_days_have_no_limit_and_the_sixth_has():
    b = [session(d, price=p) for d, p in zip(DAYS, (30, 60, 30, 60, 30, 36, 43.2))]
    out = run(*b, symbol="688001.SH", listed=DAYS[0])
    assert out["is_limit_up"].tolist()[1:] == [False, False, False, False, True, True]


def test_an_ex_day_has_its_limit_from_the_price_after_the_bonus():
    b = [*flat(6, price=20.0), session(DAYS[6], price=10.2)]
    fits = run(*b, states={6: {"adjust_factor": 2.0, "ca_share_ratio": 1.0, "ca_basis": "CORPORATE_ACTION"}}.items()).iloc[-1]
    assert (fits["morning_status"], fits["is_limit_down"], fits["close"], fits["ca_share_ratio"]) == ("OK", False, 10.2, 1.0) and fits["limit_down_status"] == "FALSE"
    wrong = run(*b).iloc[-1]                                                        # the same fall without a factor lies outside every limit
    assert wrong["limit_down_status"] == "UNKNOWN" and wrong["is_limit_down"] and wrong["is_limit_up"]


def test_what_a_row_is_worth_when_one_cannot_trade():
    halted = daily(session(DAYS[2]), volume=0.0, is_suspended=True, gap_classification="SUSPENDED", close=5.0, adjust_factor=2.0)
    out = run(session(DAYS[0]), session(DAYS[1], a=("13:01", "15:00", 10.5, 100.0)), halted,
              session(DAYS[3], price=5.25, a=("10:01", "15:00", 5.25, 0.0)), session(DAYS[4], price=5.3, a=("09:30", "13:30", 5.3, 0.0)),
              states={3: {"adjust_factor": 2.0}, 4: {"adjust_factor": 2.0}}.items())
    assert out["morning_status"].tolist() == ["OK", "OK", P.SEALED_DAY, P.NOTHING, P.NOTHING]
    assert out["close"].iloc[2] == 5.25                                             # yesterday's close of 10.5 after the bonus, not the panel's 5.0 of today
    assert out["close"].iloc[3] == 5.25                                             # the last price of that morning
    assert out["close"].iloc[4] == 5.25                                             # nothing until 13:31: yesterday's close, not the 5.3 of the afternoon
    blocked = out.iloc[2:]
    assert blocked["is_suspended"].all() and blocked["volume"].eq(0).all() and not blocked["gap_classification"].eq("TRADED").any()
    assert out["close"].gt(0).all() and not out[["is_limit_up", "is_limit_down"]].iloc[2:].any(axis=None)


@pytest.mark.parametrize("change, status", [
    ({"volume": 30000.0}, "OTHER_VOLUME"), ({"high": 9.9}, "OTHER_PRICE"), ({"close": 12.0}, "OTHER_PRICE"), ({"is_suspended": True}, P.SEALED_DAY)])
def test_a_day_that_is_not_the_panels_cannot_be_traded(change, status):
    row = run(*flat(3), states={2: change}.items()).iloc[-1]
    assert row["morning_status"] == status and row["is_suspended"] and row["volume"] == 0 and row["close"] == 10.0


def test_a_high_beyond_the_days_high_is_not_the_same_day():
    b = session(DAYS[2])
    b.loc[at("14:00"), "high"] = 10.5
    rows = run(*flat(2), b, states={2: {"high": 10.0}}.items())
    assert rows["morning_status"].iloc[-1] == "OTHER_RANGE"


def test_a_stock_without_minutes_and_a_write_off():
    gone = daily(session(DAYS[3]), volume=0.0, delisting_writeoff=True, is_suspended=True, gap_classification="DELISTED", close=0.77)
    out = run(session(DAYS[0]), session(DAYS[1]), daily(session(DAYS[2])), gone)
    assert out["morning_status"].tolist() == ["OK", "OK", P.NO_MINUTES, P.GONE]
    assert out["close"].iloc[-1] == 0.77 and out["gap_classification"].iloc[-1] == "DELISTED" and out["delisting_writeoff"].iloc[-1]


def test_nothing_of_the_afternoon_moves_a_morning_that_counts():
    base = [*flat(6), session(DAYS[6], a=("09:30", "09:31", 9.6, 100.0), b=("09:32", "09:33", 10.6, 100.0))]
    other = [*base[:-1], session(DAYS[6], a=("09:30", "09:31", 9.6, 100.0), b=("09:32", "09:33", 10.6, 100.0), c=("13:01", "15:00", 10.3, 700.0))]
    columns = ["close", "volume", "amount", "high", "low", "is_limit_up", "is_limit_down", "is_suspended", "morning_status"]
    assert run(*base)[columns].equals(run(*other)[columns])


def test_the_evaluators_check_of_a_panel_takes_it():
    out = run(*flat(4), daily(session(DAYS[4]), volume=0.0, is_suspended=True, gap_classification="MISSING_UNEXPLAINED"))
    verify_execution_panel(out.reset_index(drop=True))


def test_a_quarantined_window_and_a_later_day_are_refused(tmp_path):
    for end in ("2025-09-30", "2026-06-01"):
        with pytest.raises((SystemExit, ValueError)):
            P.build(tmp_path, tmp_path, tmp_path / "out", "2025-08-01", end, 1)
    assert not (tmp_path / "out").exists()
