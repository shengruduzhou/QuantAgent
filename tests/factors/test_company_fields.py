"""The three company items on every session: known when, from which report, and never from a later or an older one."""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.slow_characteristics import ITEMS
from quantagent.factors import company_fields as C
from quantagent.factors import company_fields_loader as L
from quantagent.factors.fields import PANELS
from quantagent.research import company_fields_gates as G
from quantagent.research.fund_c33 import Market
import scripts.u0_fundamentals_build as script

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
    old = C.registered_items(C.market_values(close, shares), reports, readings)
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


def test_a_stock_outside_the_grid_writes_nowhere():
    table = C.build(*_world())
    symbols, sessions = pd.Index(["600002.SH", "688006.SH"]), DAYS[300:420]                 # the table also has 000001.SZ and earlier days
    fields = C.arrays(table, symbols, sessions)
    assert np.isfinite(fields["roe_q"][0]).all() and all(np.isnan(x[1]).all() for x in fields.values())


# -- the two rules ----------------------------------------------------------------

def test_a_report_is_due_from_the_session_after_the_last_day_by_law():
    days = pd.Series(pd.to_datetime(["2017-01-03", "2017-04-30", "2017-05-01", "2017-08-31", "2017-09-01", "2017-10-31", "2017-11-01", "2017-12-29"]))
    due = [f"{(q // 4)}Q{q % 4 + 1}" for q in C.last_due(days)]
    assert due == ["2016Q3", "2016Q3", "2017Q1", "2017Q1", "2017Q2", "2017Q2", "2017Q3", "2017Q3"]


def test_an_overdue_company_has_no_items_until_it_reports():
    close, shares, reports, readings = _world()
    late, after = pd.Timestamp("2017-09-15"), pd.Timestamp("2017-09-18")
    delay = {"ann_date": late, "available_at": after}
    half = reports["report_period"].eq("2017-06-30")
    table = C.build(close, shares, *(f.assign(**{c: f[c].mask(half, d) for c, d in delay.items()}) for f in (reports, readings)))
    assert _row(table, "2017-08-31")[C.OVERDUE] == 0 and _row(table, "2017-08-31")[list(ITEMS)].notna().all()
    for day in ("2017-09-01", "2017-09-15"):
        assert _row(table, day)[C.OVERDUE] == 1 and _row(table, day)[list(ITEMS)].isna().all()
        assert _row(table, day)["report_period"] == pd.Timestamp("2017-03-31")               # what is known stays visible
    assert _row(table, "2017-09-18")[C.OVERDUE] == 0 and _row(table, "2017-09-18")["roe_q"] == 25 / 140
    assert _row(table, "2017-11-01")[C.OVERDUE] == 1                                          # nothing after the half year
    assert np.isnan(_row(table, "2016-03-30")[C.OVERDUE]) and _row(table, "2016-04-29")[C.OVERDUE] == 0
    assert C.arrays(table, pd.Index(["000001.SZ"]), pd.DatetimeIndex(["2017-08-31", "2017-09-01"]))[C.OVERDUE].tolist() == [[0, 1]]


@pytest.mark.parametrize("times, blank", [(1.99, False), (2.0, True), (0.51, False), (0.5, True)])
def test_a_quarter_in_which_the_assets_double_or_halve_has_no_return_on_capital(times, blank):
    close, shares, reports, readings = _world()
    change = readings["report_period"].ge("2017-03-31") & readings["symbol"].eq("000001.SZ")
    readings["total_assets"] = readings["total_assets"].mask(change, readings["total_assets"] * times * 13 / 14)
    first = readings[readings["report_period"].eq("2017-03-31") & readings["symbol"].eq("000001.SZ")]["total_assets"].iloc[0]
    assert np.isclose(first / 1300, times)
    table = C.build(close, shares, reports, readings)
    row = _row(table, "2017-05-02")
    assert [bool(np.isnan(row[name])) for name in ITEMS] == [blank] * 3
    assert _row(table, "2017-08-30")[list(ITEMS)].notna().all() and _row(table, "2017-05-02", "600002.SH")[list(ITEMS)].notna().all()


def test_the_change_of_return_also_needs_a_whole_quarter_a_year_ago():
    close, shares, reports, readings = _world()
    readings["total_assets"] = readings["total_assets"].mask(readings["report_period"].le("2015-12-31"), 100.0)     # 2016-03-31 is ten times it
    table = C.build(close, shares, reports, readings)
    assert np.isfinite(_row(table, "2017-05-02")[["earnings_yield_q", "roe_q"]].astype(float)).all() and np.isnan(_row(table, "2017-05-02")["roa_change_4q"])
    assert np.isnan(_row(table, "2016-04-29")["roe_q"]) and np.isfinite(_row(table, "2017-08-30")["roa_change_4q"])


def _assets(value, period="2017-03-31") -> tuple:
    close, shares, reports, readings = _world()
    at = readings["report_period"].eq(period) & readings["symbol"].eq("000001.SZ")
    return close, shares, reports, readings.assign(total_assets=readings["total_assets"].mask(at, value))


@pytest.mark.parametrize("value", [np.nan, 0.0, -1.0])
def test_a_quarter_whose_assets_are_not_known_at_both_ends_has_no_items(value):
    world = _assets(value)
    table = C.build(*world)
    for day, blank in (("2017-04-27", ("roa_change_4q",)), ("2017-05-02", ITEMS), ("2017-08-30", ITEMS)):                          # the quarter itself, and the one after it
        assert [n for n in ITEMS if np.isnan(_row(table, day)[n])] == list(blank)
    assert _row(table, "2017-08-30", "600002.SH")[list(ITEMS)].notna().all()
    masks = C.company_changes(table, world[3])
    assert not any(m.any() for m in masks["asset_jump"].values()) and masks["assets_not_known"]["roe_q"][table["trade_date"].eq("2017-05-02")].tolist() == [True, False]
    assert not masks["assets_not_known"]["roe_q"][table["report_period"].isna()].any()                            # without a report there is nothing to tell
    year_ago = C.build(*_assets(value, "2016-03-31"))                                                             # only the change of return looks a year back
    assert [n for n in ITEMS if np.isnan(_row(year_ago, "2017-05-02")[n])] == ["roa_change_4q"]


def test_a_cell_is_counted_for_one_reason_only():
    close, shares, reports, readings = _assets(np.nan, "2016-03-31")
    readings["total_assets"] = readings["total_assets"].mask(readings["report_period"].eq("2017-03-31"), 1e6)
    table = C.build(close, shares, reports, readings)
    masks = {why: m["roa_change_4q"][table["symbol"].eq("000001.SZ") & table["trade_date"].eq("2017-05-02")].tolist() for why, m in C.company_changes(table, readings).items()}
    assert masks == {"asset_jump": [True], "assets_not_known": [False]}


def test_a_first_report_without_an_earlier_one_has_no_items():
    close, shares, reports, readings = _world()
    young = reports["report_period"].ge("2017-03-31")
    table = C.build(close, shares, reports[young], readings[young])
    assert np.isfinite(_row(C.registered_items(C.market_values(close, shares), reports[young], readings[young]), "2017-05-02")["earnings_yield_q"])
    assert np.isnan(_row(table, "2017-05-02")["earnings_yield_q"]) and np.isfinite(_row(table, "2017-08-30")["earnings_yield_q"])


@pytest.mark.parametrize("times", [1, 10])
def test_the_assets_of_the_quarter_before_count_from_their_own_publication(times):
    """The annual report comes two weeks after that of the first quarter: until then nobody can compare the two."""
    close, shares, reports, readings = _world()
    late, first = pd.Timestamp("2017-05-12"), pd.Timestamp("2017-05-15")
    reports, readings = (f.assign(ann_date=f["ann_date"].mask(f["report_period"].eq("2016-12-31"), late),
                                  available_at=f["available_at"].mask(f["report_period"].eq("2016-12-31"), first)) for f in (reports, readings))
    readings["total_assets"] = readings["total_assets"].mask(readings["report_period"].le("2016-12-31"), readings["total_assets"] / times)
    table, day = C.build(close, shares, reports, readings), lambda d: _row(table, d)["earnings_yield_q"]
    masks = {k: m["earnings_yield_q"] & table["symbol"].eq("000001.SZ") & table["report_period"].eq("2017-03-31") for k, m in C.company_changes(table, readings).items()}
    assert np.isnan(day("2017-05-12")) and np.isfinite(day("2017-05-15")) == (times == 1)
    assert table.loc[masks["assets_not_known"], "trade_date"].max() == late and masks["asset_jump"].any() == (times == 10)
    assert not masks["asset_jump"][table["trade_date"].le(late)].any()
    assert G.gate_cuts(table, close, shares, reports, readings, cuts=(pd.Timestamp("2017-05-08"),))["cuts"]["2017-05-08"]["differences"] == 0


# -- gates --------------------------------------------------------------------------

def _registered(world):
    close, shares, reports, readings = world
    return C.registered_items(C.market_values(close, shares), reports, readings)


def test_the_consistency_check_sees_one_cell_and_an_empty_panel():
    table = _registered(_world())
    monthly = table[table["trade_date"].isin(pd.to_datetime(["2016-04-29", "2017-08-31"]))].drop(columns=C.AGE)
    good = G.gate_monthly(table, monthly)
    assert good["passed"] and good["days"] == 2 and good["rows"] == 4 and good["differences"] == 0 and "consistency" in good["what"]
    for change in (lambda v: np.nextafter(v, 1), lambda v: np.nan):
        wrong = monthly.copy()
        wrong.loc[wrong.index[1], "roe_q"] = change(wrong["roe_q"].iloc[1])
        assert G.gate_monthly(table, wrong)["differences"] == 1
    assert not G.gate_monthly(table, monthly.iloc[1:])["passed"] and not G.gate_monthly(table.drop(monthly.index[0]), monthly)["passed"]
    assert not G.gate_monthly(table, monthly.iloc[:0])["passed"]                       # nothing compared is not a pass


CUTS = tuple(map(pd.Timestamp, ("2017-05-31", "2017-08-29")))


def test_the_cut_off_gate_sees_a_value_that_came_early():
    world = _world()
    table = C.build(*world)
    found = G.gate_cuts(table, *world, cuts=CUTS)
    assert found["passed"] and [c["differences"] for c in found["cuts"].values()] == [0, 0]
    early = table.assign(roe_q=table.groupby("symbol")["roe_q"].shift(-1))
    assert not G.gate_cuts(early, *world, cuts=CUTS)["passed"]
    assert not G.gate_cuts(table, *world, cuts=())["passed"]
    for empty in ("2015-12-31", "2016-04-01"):                                          # no row, and rows without an item
        found = G.gate_cuts(table, *world, cuts=(pd.Timestamp(empty),))
        assert not found["passed"] and found["cuts"][empty]["differences"] == 0


@pytest.mark.parametrize("which", ["shares", "reports", "readings"])
def test_the_cut_off_gate_takes_each_input_only_as_far_as_it_was_public(which, monkeypatch):
    """A builder that ignores the dates of one input is seen, because the gate hands it less of that input."""
    world, real = dict(zip(("close", "shares", "reports", "readings"), _world())), C.build
    given = {}

    def spy(close, shares, reports, readings):
        given.update(close=close, shares=shares, reports=reports, readings=readings)
        return real(close, shares, reports, readings)

    monkeypatch.setattr(G, "build", spy)
    G.gate_cuts(real(**world), **world, cuts=(pd.Timestamp("2017-05-31"),))
    day = "available_at" if which == "shares" else "ann_date"
    assert len(given[which]) < len(world[which]) and given[which][day].max() <= pd.Timestamp("2017-05-31")


def test_the_cut_off_gate_sees_a_program_that_looks_ahead(monkeypatch):
    world, panel, week = _world(), C.signal_panel, pd.Timedelta(days=7)
    monkeypatch.setattr(C, "signal_panel", lambda keys, reports, readings: panel(
        keys, *(f.assign(available_at=f["available_at"] - week) for f in (reports, readings))))
    found = G.gate_cuts(C.build(*world), *world, cuts=(pd.Timestamp("2017-08-28"), pd.Timestamp("2017-10-31")))["cuts"]
    assert found["2017-08-28"]["differences"] > 0 and found["2017-10-31"]["differences"] == 0     # nothing is published after the second


def test_an_item_may_move_only_with_a_report_or_when_one_is_overdue():
    world = _world()
    table, reports, keys = C.build(*world), world[2], C.market_values(*world[:2])
    found = G.gate_changes(table, reports, keys)
    assert found["passed"] and all(found[name]["changes"] > 0 and found[name]["violations"] == 0 for name in ITEMS)
    assert found["roe_q"]["changes"] == 14                                                # six reports and the end when the third quarter is due, twice
    for name in ITEMS[1:]:
        late = table.assign(**{name: table.groupby("symbol")[name].shift(1)})
        assert G.gate_changes(late, reports, keys)[name]["violations"] > 0
    gap = table.assign(roa_change_4q=table["roa_change_4q"].mask(table["trade_date"].eq("2017-06-20")))
    assert G.gate_changes(gap, reports, keys)["roa_change_4q"]["violations"] == 4         # away and back, twice
    one = table["trade_date"].eq("2017-06-20")
    price = table.assign(earnings_yield_q=table["earnings_yield_q"].mask(one, table["earnings_yield_q"] * 1.001))
    assert G.gate_changes(price, reports, keys)["earnings_yield_q"]["violations"] == 4
    back = table.assign(roe_q=table["roe_q"].mask(table["trade_date"].eq("2017-11-15"), 0.1))
    assert G.gate_changes(back, reports, keys)["roe_q"]["violations"] == 4                # a value while the next report is overdue
    frozen = table.assign(**{name: 1.0 for name in ITEMS[1:]})
    assert not G.gate_changes(frozen, reports, keys)["passed"]                            # nothing moves at all


def test_cells_from_before_their_publication_are_counted():
    world = _world()
    table = C.build(*world)
    assert set(G.early_cells(table, *world[2:]).values()) == {0}
    first = {name: int(table[name].first_valid_index()) for name in ITEMS}
    for name, at in first.items():
        early = table.copy()
        early.loc[at - 1, ["report_period", name]] = early.loc[at, ["report_period", name]]
        found = G.early_cells(early, *world[2:])
        assert found[name] >= 1 and found["report_period"] == 1
    for assets in (np.nan, 0.0):                                                          # an item whose quarter nobody could check
        assert G.early_cells(table, world[2], world[3].assign(total_assets=assets))["earnings_yield_q"] == 2 * table["earnings_yield_q"].notna().sum()
    unread = world[3].assign(equity_parent=np.nan)
    assert G.early_cells(table, world[2], unread)["roe_q"] == table["roe_q"].notna().sum()
    later = pd.concat([table, table.tail(1).assign(trade_date=pd.Timestamp("2025-09-01"))])
    assert G.early_cells(later, *world[2:])["after_the_last_day"] == 1


def _coverage(broken=lambda table: table, gone="2019-06-28", signals=("2017-05-31", "2017-06-30", "2017-07-31", "2017-08-28")):
    table, names, shape = C.build(*_world()), pd.Index(["000001.SZ", "600002.SH"]), (len(signals), 2)
    signals = pd.DatetimeIndex(signals)
    market = Market(signals, signals, names, np.ones(shape), np.zeros(shape, int), ("x",), np.ones(shape, bool), np.ones(shape, bool), DAYS)
    master = pd.DataFrame({"symbol": names, "delisting_date": pd.to_datetime([None, gone])})
    table = broken(table[table["trade_date"].between("2016-01-04", "2017-08-29")])
    scoring = table[["symbol", "trade_date"]].assign(mask_is_suspended="FALSE", mask_is_st="FALSE", mask_seasoning="FALSE", buy_excluded=False)
    return G.gate_coverage(table, {"2016-2025": market}, master, scoring), market, master, scoring, table


def _without(table, rows):
    return table.assign(**{c: table[c].mask(rows) for c in ITEMS})


def test_coverage_follows_the_registered_limits(monkeypatch):
    good, *_ = _coverage()
    main, study = good["2016-2025"], good["universe of the factor study (r33 scoring panel), reported"]
    assert good["passed"] and main["years"][2017]["SZ"] == 1 and main["lowest_session"][1] == 1 and good["failed_but_only_reported"] == []
    assert good["limits"] == {"every_session": 0.85, "every_part": 0.70, "name_months_of_a_year": 200}
    assert good["all listed stocks before the first signal"][2016]["SH"] < 1
    assert study[2017]["rows"] == 2 * len(DAYS[(DAYS >= "2017-01-01") & (DAYS <= "2017-08-29")]) and study[2016]["scored"] < study[2017]["scored"] <= 1
    all_passed = dict.fromkeys(main["checks"], True)

    def failing(rows) -> dict:
        return {k: v for k, v in _coverage(lambda t: _without(t, rows(t)))[0]["2016-2025"]["checks"].items() if v != all_passed[k]}

    assert failing(lambda t: t["symbol"].eq("600002.SH") & t["trade_date"].eq("2017-06-20")) == {"every_session": False}            # not a signal day
    assert failing(lambda t: t["symbol"].eq("600002.SH") & t["trade_date"].eq("2017-06-30")) == {"registered_gate_on_signal_days": False, "every_session": False}
    assert "every_exchange_year" in failing(lambda t: t["symbol"].eq("600002.SH") & t["trade_date"].ge("2017-05-31"))
    assert "later_delisted_every_year" not in failing(lambda t: t["symbol"].eq("600002.SH") & t["trade_date"].ge("2017-05-31"))     # four name-months
    monkeypatch.setattr(G, "MIN_YEAR_NAMES", 3)
    assert "later_delisted_every_year" in failing(lambda t: t["symbol"].eq("600002.SH") & t["trade_date"].ge("2017-05-31"))


def test_only_the_main_years_decide_and_a_failed_other_one_is_named():
    _, market, master, scoring, table = _coverage(lambda t: _without(t, t["symbol"].eq("600002.SH") & t["trade_date"].lt("2017-05-31")))
    signals = pd.DatetimeIndex(["2016-09-30", "2016-10-31"])
    early = Market(signals, signals, market.symbols, *(x[:2] for x in (market.cap, market.industry)),
                   market.industries, *(x[:2] for x in (market.eligible, market.eligible)), market.sessions)
    found = G.gate_coverage(table, {"2014-2015": early, "2016-2025": market}, master, scoring)
    assert found["passed"] and found["failed_but_only_reported"] == ["2014-2015"] and not found["2014-2015"]["passed"]


def test_the_studys_universe_leaves_out_what_the_study_does_not_score():
    row = {"symbol": "000001.SZ", "mask_is_suspended": "FALSE", "mask_is_st": "FALSE", "mask_seasoning": "FALSE", "buy_excluded": False}
    others = [{"symbol": "430001.BJ"}, {"mask_is_suspended": "TRUE"}, {"mask_is_st": "UNKNOWN"}, {"mask_is_st": "TRUE"}, {"mask_seasoning": "TRUE"}, {"buy_excluded": True}]
    assert G.study_universe(pd.DataFrame([row, *(row | o for o in others)])).tolist() == [True] + [False] * len(others)


def test_the_changes_are_counted_by_their_cause():
    close, shares, reports, readings = _world()
    keys, listed = C.market_values(close, shares), ~reports["report_period"].eq("2017-06-30")
    old = C.registered_items(keys, reports[listed], readings[listed])
    found = G.changes_by_rule(old, C.registered_items(keys, reports, readings), readings)
    after = int(((DAYS >= "2017-08-30") & (DAYS.year == 2017)).sum())
    late = int(((DAYS >= "2017-11-01") & (DAYS.year == 2017)).sum())
    assert found["addendum"][2017] == 2 * after and found["overdue_blanked"][2017] == 2 * late and found["asset_jump_blanked"] == {}
    assert found["cells_blanked"]["roe_q"]["asset_jump"] == 0 == found["company_quarters_blanked"]["asset_jump"]["roe_q"]
    unread = readings.assign(total_assets=readings["total_assets"].mask(readings["report_period"].eq("2017-03-31") & readings["symbol"].eq("000001.SZ")))
    found = G.changes_by_rule(C.registered_items(keys, reports, unread), C.registered_items(keys, reports, unread), unread)
    days = int(((DAYS >= "2017-04-28") & (DAYS <= "2017-10-31")).sum())
    assert found["cells_blanked"]["roe_q"]["assets_not_known"] == days and found["assets_not_known_blanked"][2017] == days and found["asset_jump_blanked"] == {}
    assert found["company_quarters_blanked"]["assets_not_known"]["roe_q"] == 2


def _mended():
    """The equity of 000001.SZ at 2017-03-31 with the cents that its filing prints on the next line."""
    return pd.DataFrame([{"announcementId": "000001.SZ5", "field": "equity_parent", "printed": 140.0, "value": 140.01, "how": "after the dot"},
                         {"announcementId": "600002.SH5", "field": "equity_parent", "printed": 280.0, "value": None, "how": "left"}])


def test_the_rest_of_a_figure_replaces_exactly_the_figure_it_was_read_from():
    readings = _world()[3]
    found = G.with_rests(readings, _mended())
    changed = found["equity_parent"].ne(readings["equity_parent"])
    assert found.loc[changed, "announcementId"].tolist() == ["000001.SZ5"] and found.loc[changed, "equity_parent"].tolist() == [140.01]
    assert found.drop(columns="equity_parent").equals(readings.drop(columns="equity_parent"))
    assert readings["equity_parent"].iloc[-1] == 300
    unknown = _mended().iloc[:1].assign(announcementId="x", printed=300.0)                         # no filing of ours, though the last reading has this figure
    for wrong in (_mended().assign(printed=141.0), pd.concat([_mended()] * 2), unknown):
        with pytest.raises(ValueError, match="rests"):
            G.with_rests(readings, wrong)


def test_the_rests_that_differ_between_two_tables_are_named():
    old = _mended()
    assert G.changed_rests(old, old).empty
    for new in (old.iloc[1:], old.assign(value=[140.02, None]), old.assign(value=None)):
        for one, other in ((old, new), (new, old)):
            assert G.changed_rests(one, other).values.tolist() == [["000001.SZ5", "equity_parent"]]
    assert G.changed_rests(old, old.iloc[:1]).empty                                         # a rest that was left alone changes nothing


def test_only_named_causes_may_separate_the_table_from_the_one_before():
    close, shares, reports, readings = _world()
    unread = readings["report_period"].eq("2017-03-31") & readings["symbol"].eq("600002.SH")
    readings["total_assets"] = readings["total_assets"].mask(unread)
    table = C.build(close, shares, reports, readings)
    items = C.registered_items(C.market_values(close, shares), reports, G.with_rests(readings, _mended()))
    late = table[C.OVERDUE].eq(1)
    before = table.assign(**{n: items[n].mask(late) for n in ITEMS})                        # as daily_v3: the cents, and nothing blank without assets
    changed = G.changed_rests(_mended(), _mended().iloc[1:])

    def gate(new=table, old=before, rests=changed, cause="assets_not_known"):
        return G.gate_previous(new, old, readings, rests, cause)

    found, on_time = gate(), table[C.OVERDUE].eq(0)
    cells = {s: int((table["symbol"].eq(s) & table["report_period"].isin(pd.to_datetime(p)) & on_time).sum())
             for s, p in (("000001.SZ", ["2017-06-30"]), ("600002.SH", ["2017-03-31", "2017-06-30"]))}
    assert found["passed"] and found["cells"]["roe_q"] == {
        "decimals": cells["000001.SZ"], "assets_not_known": cells["600002.SH"], "unexplained": 0, "largest_relative_change": pytest.approx(0.01 / 140)}
    assert found["cells"]["earnings_yield_q"]["assets_not_known"] == cells["600002.SH"] > 0 == found["cells"]["earnings_yield_q"]["decimals"] == found["other_columns"]
    for column, by in (("roe_q", 1.0001), ("roa_change_4q", np.nan), (C.AGE, 2.0)):
        assert not gate(table.assign(**{column: table[column].mask(table["trade_date"].eq("2017-05-15"), table[column] * by)}))["passed"]
    assert not gate(cause="asset_jump")["passed"] and not gate(rests=changed.iloc[:0])["passed"]            # only what was named
    of_the_half_year = table["symbol"].eq("000001.SZ") & table["report_period"].eq("2017-06-30") & on_time
    assert not gate(table.assign(roe_q=table["roe_q"].mask(of_the_half_year, table["roe_q"] * 1.001)))["passed"]         # cents do not move an item that far
    overdue = table["symbol"].eq("600002.SH") & table["trade_date"].eq("2017-11-15")
    assert late[overdue].all() and not gate(old=before.assign(roe_q=before["roe_q"].mask(overdue, 0.1)))["passed"]       # an overdue row was blank before
    shifted = before.assign(trade_date=before["trade_date"] + pd.Timedelta(days=1))
    for other in (before.iloc[1:].reset_index(drop=True), shifted, before.assign(symbol=before["symbol"].iloc[::-1].to_numpy())):
        assert gate(old=other) == {"passed": False, "reason": "other rows"}


def test_the_largest_cells_come_with_their_readings():
    readings = _world()[3]
    top = G.described(C.build(*_world()), readings)["roe_q"]["largest"][0]
    assert top["value"] == 35 / 120 and top["report_period"] == "2016-12-31"
    assert [(f, p, v) for f, p, v, _ in top["readings"]] == [
        ("net_profit_parent", "2016-12-31", 80 * (1 + (top["symbol"] > "6"))), ("net_profit_parent", "2016-09-30", 45 * (1 + (top["symbol"] > "6"))),
        ("equity_parent", "2016-09-30", 120 * (1 + (top["symbol"] > "6")))]


# -- the reading of the filings ------------------------------------------------------

def _sheet(monkeypatch, rows=3):
    readings = _world()[3].assign(report_type="q1", document_url="u")
    vendor = readings.drop(columns="announcementId").assign(net_profit_parent=readings["net_profit_parent"] * -1, total_assets=readings["total_assets"] * 4.9)
    monkeypatch.setattr(G, "SHEET_ROWS", rows)
    return lambda read=frozenset(): G.reading_sheet(readings, vendor, vendor, set(read))


def test_the_sheet_holds_distant_readings_that_nobody_has_read(monkeypatch):
    draw = _sheet(monkeypatch)
    sheet, candidates = draw()
    assert candidates == 14 and len(sheet) == 6 and set(sheet["item"]) == {"net_profit_parent"} and draw()[0].equals(sheet)
    assert sheet["row_id"].is_unique and sheet.groupby("draw").size().to_dict() == {33: 3, 34: 3}
    assert sheet[G.ANSWERS].eq("").all(axis=None) and draw(sheet["row_id"])[1] == 8 and not set(draw(sheet["row_id"])[0]["row_id"]) & set(sheet["row_id"])
    monkeypatch.setattr(G, "SHEET_SEEDS", (33,))
    assert set(draw()[0]["row_id"]) == set(sheet.loc[sheet["draw"].eq(33), "row_id"])                # a second draw leaves the first as it was


def test_the_readings_pass_only_when_two_other_people_read_them_all_and_agree(monkeypatch):
    sheet = _sheet(monkeypatch)()[0]
    full = sheet.assign(filing_value=sheet["our_value"].astype(str))
    last = [*full["filing_value"][:-1]]

    def gate(one, two, names=("a", "b")):
        return G.gate_readings(sheet, dict(zip(names, (one, two))), "builder")

    assert gate(full, full)["status"] == "PASS"
    for part in (full.iloc[1:], sheet, full.assign(filing_value=[*last, "illegible"])):
        assert gate(part, full)["status"] == gate(full, part)["status"] == "PARTLY READ"
    other = full.assign(filing_value=[*last, "7000"])
    for one, two, wrong, apart in ((other, full, 1, 1), (full, other, 1, 1), (other, other, 1, 0)):
        found = gate(one, two)
        assert found["status"] == "FAIL" and len(found["unlike_the_table"]) == wrong and len(found["readers_differ"]) == apart
    near = full.assign(filing_value=(full["our_value"] + 0.4).astype(str)), full.assign(filing_value=(full["our_value"] - 0.4).astype(str))
    assert gate(*near)["status"] == "FAIL" and gate(*near)["unlike_the_table"] == [] and gate(near[0], full)["status"] == "PASS"
    for names in (("", "b"), ("a", " "), ("a", "builder"), ("a", " a ")):
        with pytest.raises(ValueError, match="two readers"):
            gate(full, full, names)
    with pytest.raises(ValueError, match="two readers"):
        G.gate_readings(sheet, {"a": full}, "builder")
    for bad in (pd.concat([full, full.head(1)]), full.assign(row_id=["x", *full["row_id"][1:]])):
        with pytest.raises(ValueError, match="not those of the sheet"):
            gate(full, bad)


def test_an_empty_sheet_is_not_read(monkeypatch):
    sheet = _sheet(monkeypatch)()[0].iloc[:0].assign(filing_value="")
    assert G.gate_readings(sheet, {"a": sheet, "b": sheet}, "builder")["status"] == "PARTLY READ"


# -- the loader ----------------------------------------------------------------------

@pytest.fixture
def stored(tmp_path):
    """A table as the study finds it, and the arguments of a call that is allowed."""
    table, folder = C.build(*_world()), tmp_path / L.FOLDER
    folder.mkdir(parents=True)

    (folder / "reading").mkdir()
    pd.DataFrame({"row_id": ["1", "2", "3"]}).to_csv(folder / "reading/sheet.csv", index=False)
    sheet = hashlib.sha256((folder / "reading/sheet.csv").read_bytes()).hexdigest()

    def put(table: pd.DataFrame, manifest_sha=None, **said) -> str:
        table.to_parquet(folder / "company_fields.parquet", index=False)
        sha = hashlib.sha256((folder / "company_fields.parquet").read_bytes()).hexdigest()
        (folder / "company_fields.manifest.json").write_text(json.dumps(
            {"content_hashes": {"p": manifest_sha or sha}, "extra": {"inputs_sha256": {**dict.fromkeys(PANELS.values(), "a"), "other": "b"}}}))
        (folder / "g5_reading.json").write_text(json.dumps({
            "status": "PASS", "table_sha256": sha, "sheet_sha256": sheet, "rows": 3, "readers": ["a", "b"], "read": {"a": 3, "b": 3},
            "answers_sha256": {"a": "1", "b": "2"}, **said}))
        return sha

    symbols, sessions = pd.Index(["600002.SH", "000001.SZ"]), DAYS[300:420]
    given = dict(data=tmp_path, symbols=symbols, sessions=sessions, asked=np.ones((2, 120), bool), panels=dict.fromkeys(PANELS.values(), "a"), sha256=put(table), sheet_sha256=sheet,
                 reading_sha256=None)
    return types.SimpleNamespace(table=table, folder=folder, put=put, given=given)


def test_the_loader_gives_the_arrays_of_the_table(stored):
    found = L.load(**stored.given)
    expected = C.arrays(stored.table, stored.given["symbols"], stored.given["sessions"])
    assert set(found) == {*ITEMS, C.AGE, C.OVERDUE} and all(np.array_equal(found[k], expected[k], equal_nan=True) for k in found)


def test_the_loader_refuses_what_was_not_checked(stored):
    given, sessions = stored.given, stored.given["sessions"]
    more = pd.Index(["600002.SH", "688006.SH"])
    refused = [
        ({"sha256": "0" * 64}, "sha256"), ({"panels": {**given["panels"], next(iter(PANELS.values())): "c"}}, "the study reads"), ({"panels": {}}, "the study reads"),
        ({"sessions": sessions.tz_localize("Asia/Shanghai")}, "time zone"), ({"sessions": sessions + pd.Timedelta(hours=15)}, "time zone"),
        ({"symbols": pd.Index(["600002.SH", "600002.SH"])}, "repeats"), ({"sessions": sessions[:-1].append(sessions[:1])}, "repeats"),
        ({"asked": np.ones((2, 119), bool)}, "asked for"), ({"asked": np.ones((2, 120))}, "asked for"), ({"symbols": more}, "120 stock-sessions asked for have no row")]
    for change, message in refused:
        with pytest.raises(ValueError, match=message):
            L.load(**{**given, **change})
    assert np.isnan(L.load(**{**given, "symbols": more, "asked": np.array([[True], [False]]).repeat(120, 1)})["roe_q"][1]).all()
    twice = pd.concat([stored.table, stored.table[stored.table["trade_date"].eq("2017-06-20")]])
    with pytest.raises(ValueError, match="repeats a stock-session"):
        L.load(**{**given, "sha256": stored.put(twice)})
    with pytest.raises(ValueError, match="manifest is that of another table"):
        L.load(**{**given, "sha256": stored.put(stored.table, manifest_sha="1" * 64)})
    good = stored.put(stored.table)
    (stored.folder / "g5_reading.json").unlink()
    with pytest.raises(ValueError, match="PARTLY READ"):
        L.load(**{**given, "sha256": good})


@pytest.mark.parametrize("said", [
    {"status": "PARTLY READ"}, {"status": "FAIL"}, {"table_sha256": "1" * 64}, {"sheet_sha256": "1" * 64}, {"sheet_sha256": None}, {"rows": 1, "read": {"a": 1, "b": 1}}, {"rows": 1},
    {"read": {"a": 3, "b": 2}}, {"read": {"a": 3}}, {"readers": ["a"]}, {"readers": ["a", "a"], "read": {"a": 3}, "answers_sha256": {"a": "1"}},
    {"answers_sha256": {"a": "1", "b": "1"}}, {"answers_sha256": {"a": "1"}}, {"answers_sha256": {"a": "1", "b": None}}, {"answers_sha256": {"a": "1", "c": "2"}},
    {"readers": ["a", "b", "c"], "read": dict.fromkeys("abc", 3), "answers_sha256": {"a": "1", "b": "2", "c": "2"}},
    dict.fromkeys(("rows", "readers", "read", "answers_sha256", "sheet_sha256"))])
def test_the_loader_accepts_only_the_record_of_two_whole_readings_of_the_sheet(stored, said):
    with pytest.raises(ValueError, match="reading gate"):
        L.load(**{**stored.given, "sha256": stored.put(stored.table, **said)})


def test_the_loader_refuses_another_sheet(stored):
    sheet = stored.folder / "reading/sheet.csv"
    sheet.write_text("row_id\n1\n")
    cut = hashlib.sha256(sheet.read_bytes()).hexdigest()
    sha = stored.put(stored.table, sheet_sha256=cut, rows=1, read={"a": 1, "b": 1})
    with pytest.raises(ValueError, match="reading/sheet.csv has sha256"):
        L.load(**{**stored.given, "sha256": sha})


@pytest.mark.parametrize("pin", ["sha256", "sheet_sha256", "reading_sha256"])
def test_the_loader_reads_only_the_table_the_sheet_and_the_record_that_are_pinned(stored, pin):
    with pytest.raises(ValueError, match="sha256"):
        L.load(**{k: v for k, v in stored.given.items() if k != pin})


# -- the command -----------------------------------------------------------------------

def test_the_closes_are_those_of_the_study_days(monkeypatch):
    asked = {}
    monkeypatch.setattr(C, "panel_rows", lambda data, first, last, columns: asked.update(first=first, last=last))
    C.closes(Path("x"))
    assert asked == {"first": "2012-01-04", "last": "2025-08-29"} and C.LAST_DAY == G.LAST_DAY == script.fund_c33.LAST_DAY


@pytest.fixture
def command(tmp_path, monkeypatch):
    """``daily`` on small files; only the coverage gate is replaced, because its markets are whole panels."""
    close, shares, reports, readings = _world()
    data, root = tmp_path / "data/u0", tmp_path / "data/u0/fundamentals"
    readings = readings.assign(report_type="q1", document_url="u", retrieved_at="r")
    added = readings["report_period"].eq("2016-06-30") & readings["symbol"].eq("000001.SZ")
    keys = C.market_values(close, shares)
    monthly = C.registered_items(keys, reports[~added], readings[~added])
    vendor = readings.assign(net_profit_parent=readings["net_profit_parent"] * -1)
    files = {f"{script.VERSION}/periodic_reports": reports[~added], f"{script.VERSION}/first_reported_values": readings[~added],
             f"{script.VERSION}/{script.PANEL}": monthly[monthly["trade_date"].eq("2017-05-31")], f"{script.VERSION}/vendor_income_latest_vintage": vendor,
             f"{script.VERSION}/vendor_balance_latest_vintage": vendor, f"{script.ADDENDUM}/periodic_reports": reports[added],
             f"{script.ADDENDUM}/first_reported_values": readings[added], f"{script.RESTS}/figures": _mended(), f"{script.PREVIOUS_RESTS}/figures": _mended().iloc[1:],
             f"{script.PREVIOUS}/company_fields": C.build(close, shares, reports, readings), "../pit/share_capital/share_capital": shares,
             "../pit/industry_sw/industry_sw": shares, "../security_master": pd.DataFrame({"symbol": ["000001.SZ", "600002.SH"], "name": "n"}),
             **{f"../../{p[:-8]}": shares for p in {*PANELS.values(), script.fund_c33.MAIN.panel, script.fund_c33.EARLY.panel}},
             f"../../{script.STUDY_PANEL[:-8]}": close.assign(mask_is_suspended="FALSE", mask_is_st="FALSE", mask_seasoning="FALSE", buy_excluded=False)}
    for name, frame in files.items():
        path = (root / f"{name}.parquet").resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    (tmp_path / "checked.csv").write_text("row_id\nx\n")
    for name, value in (("DATA", data), ("READ_ALREADY", tmp_path / "checked.csv"), ("load_master", lambda: None),
                        ("code_state", lambda: {"commit": "c", "versions": {}})):
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script.fund_c33, "load_market", lambda *a: None)
    monkeypatch.setattr(C, "closes", lambda data: close)
    monkeypatch.setattr(script.checks, "gate_coverage", lambda *a: {"passed": True})
    monkeypatch.setattr(script.checks, "gate_cuts", lambda *a, real=G.gate_cuts, **k: real(*a, **k, cuts=CUTS))
    monkeypatch.setattr(script.filing_store, "stored_texts", lambda store, ids: {str(i): "text" for i in ids})
    return types.SimpleNamespace(args=types.SimpleNamespace(root=root, version=script.VERSION), out=root / script.DAILY)


def test_the_command_writes_the_table_the_sheet_and_the_manifest(command, tmp_path):
    script.cmd_daily(command.args)
    table = pd.read_parquet(command.out / "company_fields.parquet")
    close, shares, reports, readings = _world()
    pd.testing.assert_frame_equal(table, C.build(close, shares, reports, G.with_rests(readings, _mended())))        # the addendum and the rests of figures
    assert _row(table, "2017-08-30")["roe_q"] == 25 / 140.01
    manifest = json.loads((command.out / "company_fields.manifest.json").read_text())
    assert manifest["pit_violation_count"] == 0 and manifest["extra"]["G5"]["status"] == "PARTLY READ" and manifest["extra"]["commit"] == "c"
    assert manifest["extra"]["changes_against_daily_v1"]["addendum"][str(2016)] > 0
    sheet = pd.read_csv(command.out / "reading/sheet.csv", dtype=str, keep_default_na=False)
    given = pd.read_csv(command.out / "for_readers/sheet.csv", dtype=str, keep_default_na=False)
    assert len(sheet) == 14 and set(given["row_id"]) == set(sheet["row_id"]) and given["row_id"].is_monotonic_increasing and not list(command.out.glob(".*"))
    assert [*given] == ["row_id", "symbol", "company", "report_period", "report_type", "item", "announcement_id", "document_url", "filing_text", *G.ANSWERS]
    assert {p.name for p in (command.out / "for_readers").iterdir()} == {"sheet.csv", *given["filing_text"]}
    assert all((command.out / "for_readers" / p).read_text() == "text" for p in given["filing_text"])
    files = {"sheet_sha256": command.out / "reading/sheet.csv", "readers_sheet_sha256": command.out / "for_readers/sheet.csv"}
    assert all(manifest["extra"]["G5"][k] == script.hash_file(p) for k, p in files.items())


@pytest.fixture
def read(command, tmp_path):
    """The table of ``daily`` with the whole sheet read by two people."""
    script.cmd_daily(command.args)
    sheet = pd.read_csv(command.out / "reading/sheet.csv", dtype=str, keep_default_na=False)
    command.args.reader, command.args.answers = ["one", "two"], [tmp_path / "one.csv", tmp_path / "two.csv"]
    for path in command.args.answers:
        sheet.assign(filing_value=sheet["our_value"], note=path.stem)[["row_id", *G.ANSWERS]].to_csv(path, index=False)
    command.said = command.out / "g5_reading.json"
    return command


def test_the_reading_is_recorded_with_everything_it_rests_on(read):
    script.cmd_daily_read(read.args)
    said, manifest = json.loads(read.said.read_text()), json.loads((read.out / "company_fields.manifest.json").read_text())
    assert said["status"] == "PASS" and said["rows"] == 14 and said["table_sha256"] == next(iter(manifest["content_hashes"].values()))
    assert said["sheet_sha256"] == script.hash_file(read.out / "reading/sheet.csv") and said["readers_sheet_sha256"] == script.hash_file(read.out / "for_readers/sheet.csv")
    assert said["answers_sha256"] == {r: script.hash_file(p) for r, p in zip(read.args.reader, read.args.answers)}
    given = dict(symbols=pd.Index(["000001.SZ"]), sessions=DAYS[300:420], asked=np.ones((1, 120), bool), folder=f"u0/fundamentals/{script.DAILY}",
                 panels={p: manifest["extra"]["inputs_sha256"][p] for p in PANELS.values()}, sha256=said["table_sha256"], sheet_sha256=said["sheet_sha256"],
                 reading_sha256=script.hash_file(read.said))
    assert set(L.load(read.args.root.parents[1], **given)) == set(C.UNITS)                    # the loader takes what the command records
    for again in (script.cmd_daily, script.cmd_daily_read):
        with pytest.raises(SystemExit, match="refusing"):
            again(read.args)


def _same_file(read):
    read.args.answers[1] = read.args.answers[0]


def _copy(read):
    read.args.answers[1].write_bytes(read.args.answers[0].read_bytes())


def _third(read):
    read.args.answers.append(read.args.answers[0])


def _same_reader(read):
    read.args.reader = ["one", " one"]


def _builder(read):
    read.args.reader = ["one", script.BUILDER]


def _cut(folder):
    def cut(read):
        path = read.out / folder / "sheet.csv"
        pd.read_csv(path, dtype=str).head(1).to_csv(path, index=False)
    return cut


def _other_table(read):
    pd.read_parquet(read.out / "company_fields.parquet").iloc[1:].to_parquet(read.out / "company_fields.parquet")


@pytest.mark.parametrize("spoil, message", [
    (_same_file, "two different files"), (_copy, "two different files"), (_third, "two readers"), (_same_reader, "two readers"), (_builder, "two readers"),
    (_cut("reading"), "not the sheet"), (_cut("for_readers"), "not the sheet"), (_other_table, "another table")])
def test_one_reading_shown_twice_or_a_changed_sheet_is_refused(read, spoil, message):
    spoil(read)
    with pytest.raises((SystemExit, ValueError), match=message):
        script.cmd_daily_read(read.args)
    assert not read.said.exists()


@pytest.mark.parametrize("gate", ["gate_monthly", "gate_cuts", "gate_coverage", "gate_changes", "gate_previous", "early_cells"])
def test_a_failed_gate_writes_nothing(command, monkeypatch, gate):
    monkeypatch.setattr(script.checks, gate, lambda *a, **k: {"passed": False} if gate != "early_cells" else {"roe_q": 1})
    with pytest.raises(SystemExit, match="failed; nothing was written"):
        script.cmd_daily(command.args)
    assert not command.out.exists()


def test_a_changed_input_writes_nothing(command, monkeypatch):
    real = script.checks.gate_changes

    def gate(*a):
        with (command.args.root / script.ADDENDUM / "periodic_reports.parquet").open("ab") as f:
            f.write(b"x")
        return real(*a)

    monkeypatch.setattr(script.checks, "gate_changes", gate)
    with pytest.raises(SystemExit, match="an input changed"):
        script.cmd_daily(command.args)
    assert not command.out.exists()


def test_changed_files_or_a_package_from_elsewhere_build_nothing(monkeypatch, tmp_path):
    answers = {"status": " M src/x.py\n", "rev-parse": "abc\n"}
    monkeypatch.setattr(script.subprocess, "run", lambda command, **k: types.SimpleNamespace(stdout=answers[command[1]]))
    with pytest.raises(SystemExit, match="commit first"):
        script.code_state()
    answers["status"] = ""
    state = script.code_state()
    assert state["commit"] == "abc" and set(state["versions"]) == {"python", "pandas", "numpy", "pyarrow"}
    monkeypatch.setattr(script.quantagent, "__file__", str(tmp_path / "quantagent/__init__.py"))
    with pytest.raises(SystemExit, match="was imported from"):
        script.code_state()


def test_the_command_that_joins_broken_figures_writes_what_it_found_and_what_it_left(command, monkeypatch, tmp_path):
    text = {"000001.SZ5": ("equity_parent", 140.0, 140.01), "600002.SH5": ("equity_parent", 280.0, None), "000001.SZ3": ("total_assets", 99.0, 99.5)}
    monkeypatch.setattr(script, "RESTS", "rests_test")
    monkeypatch.setattr(script, "read_rests", lambda store, kinds, workers: [
        (a, {f: {"printed": old, "value": new, "how": "h"}}) for a, (f, old, new) in text.items() if a in kinds])
    command.args.workers = 1
    script.cmd_rests(command.args)
    found = pd.read_parquet(command.args.root / "rests_test/figures.parquet")
    assert json.loads((command.args.root / "rests_test/figures.manifest.json").read_text())["extra"]["commit"] == "c"
    assert found[["announcementId", "field", "printed"]].values.tolist() == [["000001.SZ5", "equity_parent", 140.0], ["600002.SH5", "equity_parent", 280.0]]
    assert found["value"].tolist()[0] == 140.01 and np.isnan(found["value"].iloc[1])      # the third reading is not the one in the table: it was set by hand
    assert {"source", "source_endpoint", "retrieved_at", "available_at", "quality_status"} <= set(found)


def test_a_table_is_renamed_when_it_is_whole_and_its_manifest_comes_last(monkeypatch, tmp_path):
    frame, seen = pd.DataFrame({"symbol": ["a"], "trade_date": [DAYS[0]]}), []
    real = script.os.replace
    monkeypatch.setattr(script.os, "replace", lambda a, b: (seen.append((Path(a).name, Path(b).name)), real(a, b)))
    script.save(frame, tmp_path / "t.parquet", vendor="v", pit_violations=0)
    assert [b for _, b in seen] == ["t.parquet", "t.manifest.json"] and all(a.startswith(".") and "unfinished" in a for a, _ in seen)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **k: Path(path).write_bytes(b"half") and 1 / 0)
    with pytest.raises(ZeroDivisionError):
        script.save(frame, tmp_path / "u.parquet", vendor="v", pit_violations=0)
    assert not (tmp_path / "u.parquet").exists()
