"""The list of factor steps on which the sources differ, on a made-up market."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from scripts import u0_factor_steps as steps

SESSIONS = pd.bdate_range("2015-12-01", periods=120)
NAMES = pd.Index(["000001.SZ", "000002.SZ", "600001.SH", "600002.SH"])
ABOVE, BELOW, LISTED, PAID = range(4)
FIRST = 20


@pytest.fixture
def market(monkeypatch):
    """Ours and the second source. ABOVE: 0.6 % apart on session 50. BELOW: 0.4 % apart. LISTED: equal, but among the errata on 60. PAID: a payment on 70, a day the second source lacks."""
    shape = (4, len(SESSIONS))
    ours, second = np.ones(shape), np.ones(shape)
    ours[ABOVE, 50:], second[ABOVE, 50:] = 1.1 * 1.006, 1.1
    ours[BELOW, 50:], second[BELOW, 50:] = 1.1 * 1.004, 1.1
    ours[LISTED, 60:], second[LISTED, 60:] = 1.2, 1.2
    second[PAID, 70] = np.nan
    traded = np.ones(shape, bool)
    p = types.SimpleNamespace(symbols=NAMES, sessions=SESSIONS, close=ours, traded=traded, universe=np.ones(shape, bool), industry=np.zeros(shape, np.int16))
    monkeypatch.setattr(steps.table, "unknown_payments", lambda p: {"record only": [[NAMES[PAID], str(SESSIONS[70].date())]]})
    errata = pd.DataFrame({"symbol": [NAMES[LISTED], NAMES[ABOVE], NAMES[PAID]], "ex_date": [str(SESSIONS[60].date()), str(SESSIONS[50].date()), "2025-10-31"],
                           "step_ours": [1.2, 1.1066, np.nan], "step_tushare": [1.2, 1.1, 1.007], "step_baostock": [1.2, 1.1, 1.007]})
    third = steps.third_source(pd.DataFrame({"stock_code": ["000001", "600001"], "ex_date": SESSIONS[[50, 60]], "back_factor": [1.1, 1.2]}),
                               pd.Series({"000001": SESSIONS[-1], "600001": SESSIONS[55]}))
    return p, ours, second, np.where(np.arange(4)[:, None] == ABOVE, 1.0, 0.0) * np.ones(shape), third, errata


def test_a_difference_above_half_a_percent_is_listed_and_one_below_is_not(market):
    rows, compared = steps.listed(*market)
    assert rows.columns.tolist() == steps.COLUMNS and NAMES[BELOW] not in set(rows["symbol"])
    assert compared == {"pairs": 4 * 119 - 1, "our steps": 3, "pairs with a trade of ours between that the second source lacks": 1}
    above, listed, paid, later = (rows.iloc[k] for k in range(4))
    assert (above["symbol"], above["trade_date"], above["third_supports"], above["in_errata"], above["is_st"], above["in_universe"]) == (NAMES[ABOVE], SESSIONS[50], "second", True, True, True)
    assert above["step_ours"] == pytest.approx(1.1066) and above["step_second"] == pytest.approx(1.1)
    assert (listed["symbol"], listed["in_errata"], listed["third_supports"]) == (NAMES[LISTED], True, "none") and np.isnan(listed["step_third"])    # the third source ends before
    assert (paid["unrecorded_payment"], paid["in_errata"], paid["step_ours"]) == (True, False, 1.0) and paid["step_second"] == 1.0
    assert later["trade_date"] == pd.Timestamp("2025-10-31") and later["third_supports"] == "second" and pd.isna(later["is_st"]) and pd.isna(later["in_universe"])
    said = steps.about(rows)
    assert said["more than 0.5%"] == {"all": 1, "ours": 0, "second": 1, "none": 0} and said["more than 2.0%"]["all"] == 0 and len(said["not among the differences"]) == 3


def test_a_step_during_a_halt_falls_on_the_next_trade(market):
    p, ours, second, *_ = market
    p.traded[ABOVE, 48:53] = False
    rows, _ = steps.differences(ours, second, p.traded)
    assert [row[:4] for row in rows] == [(ABOVE, 53, 47, 53)]


def test_a_payment_that_shows_up_after_a_gap_of_the_second_source_is_listed_once_on_its_day(market):
    p, ours, second, *_ = market
    second[PAID, 68:75], second[PAID, 75:] = np.nan, 1.007
    rows = steps.listed(*market)[0].query("symbol == @NAMES[@PAID]")
    assert rows["trade_date"].tolist() == [SESSIONS[70], pd.Timestamp("2025-10-31")] and rows["step_second"].tolist() == [1.007, 1.007] and rows["unrecorded_payment"].tolist() == [True, False]
    with pytest.raises(SystemExit, match="between the same two"):
        steps.differences(ours, second, p.traded, {PAID: {70, 71}})


def test_a_listed_day_inside_a_halt_is_listed_and_one_without_a_row_stops_the_run(market):
    p, ours, second, *_ = market
    p.traded[LISTED, 58:62] = False
    second[LISTED, 58:62] = np.nan
    row = steps.listed(*market)[0].iloc[1]
    assert (row["trade_date"], row["step_ours"], row["third_supports"]) == (SESSIONS[60], 1.2, "none") and row["step_second"] == 1.2
    ours[LISTED, 60] = np.nan
    with pytest.raises(SystemExit, match="no row"):
        steps.listed(*market)


@pytest.mark.parametrize("ours, second, third, said", [(1.1, 1.0, 1.1, "ours"), (1.1, 1.0, 1.001, "second"), (1.1, 1.0, 1.05, "none"), (1.1, 1.0, np.nan, "none"), (1.0051, 1.0, 1.0025, "second"),
                                                      (np.nan, 1.007, 1.007, "second")])
def test_whom_the_third_source_supports(ours, second, third, said):
    assert steps.supported(ours, second, third) == said


def test_a_label_holds_the_days_after_its_buying_up_to_its_sale():
    own = np.r_[0:30, 40:100]                                                               # no row on sessions 30 to 39
    for day in (25, 40, 41, 98, 99):
        for horizon in (5, 20, 60):
            by_hand = [int(own[k]) for k in range(len(own)) if k + 1 + horizon < len(own) and own[k + 1 + horizon] <= 98 and own[k + 1] < day <= own[k + 1 + horizon]]
            assert steps.label_windows(own, day, horizon, 98).tolist() == by_hand


def test_the_counts(market):
    p, *_ = market
    rows = pd.DataFrame({"symbol": [NAMES[ABOVE], NAMES[ABOVE], NAMES[PAID]], "trade_date": [SESSIONS[50], SESSIONS[52], pd.Timestamp("2025-10-31")], "step_ours": [1.006, 1.03, np.nan],
                         "step_second": [1.0, 1.0, 1.007]})
    scored = np.ones((4, len(SESSIONS) - FIRST), bool)
    scored[ABOVE, 45 - FIRST] = False
    found = steps.touched(rows, p, np.ones(p.close.shape, bool), scored, FIRST)
    small, large = found["rows"]["more than 0.5%"], found["rows"]["more than 2%"]
    assert found["scored stock-days"] == 4 * 100 - 1 and small["listed days"] == 2 and large["listed days"] == 1
    assert small["label of 5 sessions"]["scored stock-days"] == 6 and large["label of 5 sessions"]["scored stock-days"] == 5       # 44 to 50 and 46 to 50, without 45
    assert small["label of 60 sessions"]["scored stock-days"] == 30 and sum(small["label of 60 sessions"]["by_year"].values()) == 30
    assert small["own last 250 sessions"]["scored stock-days"] == 70 and small["scored in the 60 sessions before"]["any session"] == 31
    assert small["scored in the 60 sessions before"]["signal days of the training grid"] == 6                                        # 20, 25, 30, 35, 40 and 50


def test_the_listed_days_behind_the_extremes(market):
    p, *_ = market
    rows = pd.DataFrame({"symbol": [NAMES[ABOVE], NAMES[PAID]], "trade_date": [SESSIONS[50], pd.Timestamp("2025-10-31")]})
    cell = lambda stock, session: [{"symbol": NAMES[stock], "day": str(SESSIONS[session].date())}]
    day = (NAMES[ABOVE], str(SESSIONS[50].date()))
    needed = steps.behind({"iv_20": cell(ABOVE, 69), "tv_20": cell(ABOVE, 70), "ts_20": cell(ABOVE, 49), "r_80_20": cell(ABOVE, 69), "r_250_20": cell(ABOVE, 70), "turn_20": cell(ABOVE, 50),
                           "max1_20": cell(BELOW, 60), "industry_120": cell(BELOW, 60)}, rows, p)
    assert {item for item, days in needed.items() if days == [day]} == {"iv_20", "r_250_20", "industry_120"} and not needed["tv_20"] and not needed["r_80_20"]
    good = {name: {"cause": f"已知缺陷（1）: {day[0]}, {day[1]}"} for name in needed}
    assert steps.not_named(needed, good) == []
    assert steps.not_named(needed, {**good, "iv_20": {"cause": f"{day[0]}, {day[1]}"}}) == [f"iv_20: {day[0]} {day[1]}"]


def test_every_item_that_sees_the_factor_is_known():
    assert set(steps.SEES) <= set(steps.pi.ITEMS)
    without = {"turn", "vturn", "cvturn", "dtv", "vdtv", "cvdtv", "lm", "hl_spread", "abturn", "size", "size_ia", "age", "price", "turn_60_now", "dividend_yield", "dividend_start", "dividend_stop"}
    assert {name for name in steps.pi.ITEMS if name not in steps.SEES and name not in without} == {f"{x}_{k}" for x in ("turn", "vturn", "cvturn", "dtv", "vdtv", "cvdtv", "lm") for k in (20, 120, 250)}
