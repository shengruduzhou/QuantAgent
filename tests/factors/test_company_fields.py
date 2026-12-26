"""The three company items on every session: known when, from which report, and never from a later or an older one."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.slow_characteristics import ITEMS
from quantagent.factors import company_fields as C
from quantagent.research import fund_c33
from quantagent.research.fund_c33 import Market

DAYS = pd.bdate_range("2016-01-04", "2018-12-28")
#: period, published (2017-04-22 is a Saturday), profit since January, equity, assets
FILED = [("2015-12-31", "2016-03-30", 70, 90, 900), ("2016-03-31", "2016-04-28", 10, 100, 1000), ("2016-06-30", "2016-08-29", 25, 110, 1100),
         ("2016-09-30", "2016-10-28", 45, 120, 1200), ("2016-12-31", "2017-04-22", 80, 130, 1300), ("2017-03-31", "2017-04-27", 15, 140, 1400),
         ("2017-06-30", "2017-08-29", 40, 150, 1500)]
CORRECTED = pd.Timestamp("2017-06-15")           # the profit of 2017-03-31 is restated from 15 to 5 on this day


def _filed(symbol="000001.SZ", times=1.0) -> pd.DataFrame:
    f = pd.DataFrame(FILED, columns=["report_period", "ann_date", "net_profit_parent", "equity_parent", "total_assets"])
    f["report_period"], f["ann_date"] = pd.to_datetime(f["report_period"]), pd.to_datetime(f["ann_date"])
    f["available_at"] = DAYS[DAYS.searchsorted(f["ann_date"], side="right")]
    f[["net_profit_parent", "equity_parent", "total_assets"]] *= times
    return f.assign(symbol=symbol, announcementId=[f"{symbol}{i}" for i in range(len(f))])


def _world():
    reports = pd.concat([_filed(), _filed("600002.SH", 2.0)], ignore_index=True)
    close = pd.concat([pd.DataFrame({"symbol": s, "trade_date": DAYS, "close": 10.0 + np.arange(len(DAYS)) % 7}) for s in ("000001.SZ", "600002.SH")])
    shares = pd.DataFrame({"symbol": ["000001.SZ", "000001.SZ", "600002.SH"], "total_shares": [100.0, 200.0, 100.0],
                           "effective_date": pd.to_datetime(["2010-01-01", "2017-05-31", "2010-01-01"]), "quality_status": "OK"})
    shares["notice_date"] = shares["available_at"] = shares["effective_date"] + pd.Timedelta(days=5)
    return close.reset_index(drop=True), shares, reports[["symbol", "report_period", "ann_date", "available_at"]], reports


def _row(table: pd.DataFrame, day: str, symbol="000001.SZ") -> pd.Series:
    return table[table["symbol"].eq(symbol) & table["trade_date"].eq(day)].iloc[0]


def test_a_report_counts_from_the_session_after_the_day_it_was_published():
    table = C.build(*_world())
    for filed, before, now in (("2017-08-29", 15 / 130, 25 / 140), ("2017-04-22", 20 / 110, 35 / 120)):
        after = DAYS[DAYS.searchsorted(pd.Timestamp(filed), side="right")]
        last = DAYS[DAYS.get_loc(after) - 1]
        assert last <= pd.Timestamp(filed) < after
        assert _row(table, last)["roe_q"] == before and _row(table, after)["roe_q"] == now
        assert _row(table, after)[C.AGE] == (after - pd.Timestamp(filed)).days
    assert table[C.AGE].min() == 1


def test_the_market_value_is_the_close_of_the_day_times_the_shares_known_that_day():
    table, (close, *_) = C.build(*_world()), _world()
    for day, shares in (("2017-06-02", 100), ("2017-06-05", 200), ("2017-06-06", 200)):       # announced on Monday the 5th
        assert _row(table, day)["earnings_yield_q"] == 15 / (shares * _row(close, day)["close"])


def test_an_unread_report_leaves_a_gap_that_no_older_report_fills():
    close, shares, reports, readings = _world()
    unread = readings.assign(net_profit_parent=readings["net_profit_parent"].where(readings["report_period"].ne("2017-06-30")))
    for given in (unread, readings[readings["report_period"].ne("2017-06-30")]):
        table = C.build(close, shares, reports, given)
        assert _row(table, "2017-08-29")[list(ITEMS)].notna().all() and _row(table, "2017-08-30")[list(ITEMS)].isna().all()
        assert _row(table, "2017-08-30")["report_period"] == pd.Timestamp("2017-06-30")
    old = C.build(close, shares, reports, readings)
    assert _row(old, "2018-04-26")["roe_q"] == 25 / 140 and np.isnan(_row(old, "2018-04-27")["roe_q"])      # 301 days after its period


def test_a_restated_value_never_replaces_the_first_one():
    close, shares, reports, readings = _world()
    later = readings[readings["report_period"].eq("2017-03-31")].assign(net_profit_parent=5.0, ann_date=CORRECTED, available_at=CORRECTED + pd.Timedelta(days=1))
    table = C.build(close, shares, reports, readings)
    assert table.loc[table["symbol"].eq("000001.SZ") & table["trade_date"].between(CORRECTED, "2017-08-29"), "roe_q"].eq(15 / 130).all()
    assert _row(table, "2017-08-30")["roe_q"] == (40 - 15) / 140                # the second quarter alone, from first readings
    with pytest.raises(ValueError, match="one row per company and period"):     # nor can it be handed in beside the first one
        C.build(close, shares, reports, pd.concat([readings, later]))


def test_a_time_that_is_not_the_start_of_a_later_session_is_refused():
    close, shares, reports, readings = _world()
    for wrong in (reports["available_at"] + pd.Timedelta(hours=18), reports["ann_date"]):
        with pytest.raises(ValueError, match="after the day"):
            C.build(close, shares, reports.assign(available_at=wrong), readings)


def test_arrays_have_the_order_of_the_grid_and_leave_the_rest_missing():
    table = C.build(*_world())
    symbols, sessions = pd.Index(["600002.SH", "688006.SH", "000001.SZ"]), DAYS[300:420]
    fields = C.arrays(table.sample(frac=1, random_state=1), symbols, sessions)
    assert set(fields) == set(C.UNITS) and all(x.dtype == np.float32 and x.shape == (3, 120) for x in fields.values())
    for name, x in fields.items():
        assert np.isnan(x[1]).all()
        for i, symbol in ((0, "600002.SH"), (2, "000001.SZ")):
            expected = [np.float32(_row(table, d, symbol)[name]) for d in sessions]
            np.testing.assert_array_equal(x[i], expected)


def test_the_gate_against_the_stored_panel_sees_one_cell():
    table = C.build(*_world())
    monthly = table[table["trade_date"].isin(pd.to_datetime(["2016-04-29", "2017-08-31"]))].drop(columns=C.AGE)
    assert C.gate_monthly(table, monthly) == {"passed": True, "days": 2, "rows": 4, "cells_filled": 14, "differences": 0,
                                              "unequal": dict.fromkeys(["report_period", *ITEMS], 0)}
    for change in (lambda v: np.nextafter(v, 1), lambda v: np.nan):
        wrong = monthly.copy()
        wrong.loc[wrong.index[1], "roe_q"] = change(wrong["roe_q"].iloc[1])
        assert C.gate_monthly(table, wrong)["differences"] == 1
    assert not C.gate_monthly(table, monthly.iloc[1:])["passed"] and not C.gate_monthly(table.drop(monthly.index[0]), monthly)["passed"]
    late = table.assign(**{c: table.groupby("symbol")[c].shift(1) for c in ITEMS})
    assert not C.gate_monthly(late, monthly)["passed"]


def test_the_cut_off_gate_sees_a_value_that_came_early():
    world, cuts = _world(), tuple(map(pd.Timestamp, ("2016-08-29", "2017-08-29")))
    table = C.build(*world)
    found = C.gate_cuts(table, *world, cuts=cuts)
    assert found["passed"] and [c["differences"] for c in found["cuts"].values()] == [0, 0]
    early = table.assign(roe_q=table.groupby("symbol")["roe_q"].shift(-1))
    assert not C.gate_cuts(early, *world, cuts=cuts)["passed"]
    close, shares, reports, readings = world
    assert not C.gate_cuts(C.build(close, shares.assign(available_at=pd.Timestamp("2010-01-01")), reports, readings), *world, cuts=cuts)["passed"]


def test_the_cut_off_gate_sees_a_program_that_looks_ahead(monkeypatch):
    world, panel, week = _world(), C.signal_panel, pd.Timedelta(days=7)
    monkeypatch.setattr(C, "signal_panel", lambda keys, reports, readings: panel(
        keys, *(f.assign(available_at=f["available_at"] - week) for f in (reports, readings))))
    found = C.gate_cuts(C.build(*world), *world, cuts=(pd.Timestamp("2017-08-28"), pd.Timestamp("2017-10-31")))["cuts"]
    assert found["2017-08-28"]["differences"] > 0 and found["2017-10-31"]["differences"] == 0     # nothing is published after the second


def test_an_item_may_move_only_with_a_report():
    table, reports = C.build(*_world()), _world()[2]
    found = C.gate_changes(table, reports)
    assert found["passed"] and found["roe_q"] == {"changes": 14, "violations": 0}       # six reports and the end after 300 days, twice
    late = table.assign(roe_q=table.groupby("symbol")["roe_q"].shift(1))
    assert C.gate_changes(late, reports)["roe_q"]["violations"] == 14
    gap = table.assign(roa_change_4q=table["roa_change_4q"].mask(table["trade_date"].eq("2017-06-20")))
    assert C.gate_changes(gap, reports)["roa_change_4q"]["violations"] == 4             # away and back, twice


def test_coverage_follows_the_registered_limits():
    table, names = C.build(*_world()), pd.Index(["000001.SZ", "600002.SH"])
    signals = pd.DatetimeIndex(["2017-05-31", "2017-06-30", "2017-07-31", "2017-08-28"])
    shape = (4, 2)
    market = Market(signals, signals, names, np.ones(shape), np.zeros(shape, int), ("x",), np.ones(shape, bool), np.ones(shape, bool), DAYS)
    master = pd.DataFrame({"symbol": names, "delisting_date": pd.to_datetime([None, "2019-06-28"])})
    table = table[table["trade_date"] <= "2017-08-29"]
    good = C.gate_coverage(table, {"main": market}, master)
    assert good["passed"] and good["main"]["years"][2017]["SZ"] == 1 and good["main"]["lowest_session"][1] == 1
    assert good["limits"] == {"every_session": 0.85, "every_part": 0.70, "name_months_of_a_year": 200}
    assert good["all listed stocks before the first signal"][2016]["SH"] < 1
    one = table["symbol"].eq("600002.SH") & table["trade_date"].eq("2017-06-20")        # not a signal day
    bad = C.gate_coverage(table.assign(**{c: table[c].mask(one) for c in ITEMS}), {"main": market}, master)
    assert not bad["passed"] and bad["main"]["checks"] == {"registered_gate_on_signal_days": True, "every_session": False,
                                                          "every_exchange_year": True, "later_delisted_every_year": True}


def test_the_largest_cells_come_with_their_readings():
    _, _, _, readings = _world()
    found = C.values_to_read(C.build(*_world()), readings)
    top = found["roe_q"]["largest"][0]
    assert found["passed"] == "TO BE READ" and top["value"] == 35 / 120 and top["report_period"] == "2016-12-31"
    assert [(f, p, v) for f, p, v, _ in top["readings"]] == [
        ("net_profit_parent", "2016-12-31", 80 * (1 + (top["symbol"] > "6"))), ("net_profit_parent", "2016-09-30", 45 * (1 + (top["symbol"] > "6"))),
        ("equity_parent", "2016-09-30", 120 * (1 + (top["symbol"] > "6")))]


def test_the_definitions_and_the_last_day_are_those_of_the_registered_test():
    assert C.LAST_DAY == fund_c33.LAST_DAY == pd.Timestamp("2025-08-29") and C.build.__globals__["signal_panel"].__module__.endswith("slow_characteristics")
    assert set(C.UNITS) == {*ITEMS, C.AGE} and len(C.CUTS) == 6 and max(C.CUTS) < C.LAST_DAY
