"""FUND_C33 section 2: single-quarter items from first-reported values, visible from their own date."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import slow_characteristics as sc

# period, session the report became visible, year-to-date profit, equity, assets
FILINGS = [("2016-03-31", "2016-04-29", 10, 100, 1000), ("2016-06-30", "2016-08-30", 25, 110, 1100),
           ("2016-09-30", "2016-10-31", 45, 120, 1200), ("2016-12-31", "2017-04-27", 80, 130, 1300),
           ("2017-03-31", "2017-04-27", 15, 140, 1400), ("2017-06-30", "2017-08-30", 40, 150, 1500),
           ("2017-09-30", "2017-10-31", 30, 160, 1600), ("2017-12-31", "2018-04-27", 20, 170, 1700)]


def filings(rows=FILINGS, symbol="000001.SZ") -> pd.DataFrame:
    f = pd.DataFrame(rows, columns=["report_period", "available_at", "net_profit_parent", "equity_parent", "total_assets"])
    f[["report_period", "available_at"]] = f[["report_period", "available_at"]].apply(pd.to_datetime)
    return f.assign(symbol=symbol).astype({c: float for c in sc.READINGS})


def panel(days, readings=None, reports=None, restated=None, value=50.0) -> pd.DataFrame:
    readings = filings() if readings is None else readings
    keys = pd.DataFrame({"symbol": "000001.SZ", "trade_date": pd.to_datetime(days), "market_value": value})
    reports = readings if reports is None else reports
    return sc.signal_panel(keys, reports, readings, restated).set_index("trade_date")


def test_items_are_single_quarter_values_over_the_quarter_before():
    p = panel(["2017-08-31", "2018-04-27"])
    a, b = p.loc["2017-08-31"], p.loc["2018-04-27"]
    assert a["net_profit_q"] == 40 - 15 and b["net_profit_q"] == 20 - 30        # Q2 alone; Q4 alone, a loss
    assert a["earnings_yield_q"] == 25 / 50 and b["earnings_yield_q"] == -10 / 50
    assert a["roe_q"] == 25 / 140 and b["roe_q"] == -10 / 160                   # equity of the quarter before
    assert a["roa_change_4q"] == pytest.approx(25 / 1400 - 15 / 1000)
    assert b["roa_change_4q"] == pytest.approx(-10 / 1600 - 35 / 1200)


def test_a_first_quarter_stands_alone():
    p = panel(["2017-04-28"]).iloc[0]
    assert p["net_profit_q"] == 15 and p["roe_q"] == 15 / 130
    f = filings([r for r in FILINGS if r[0] not in ("2015-12-31",)])
    assert np.isnan(panel(["2017-04-28"], f)["roa_change_4q"].iloc[0])          # assets of 2015-12-31 unknown


def test_a_report_counts_from_its_available_session_only():
    p = panel(["2017-08-29", "2017-08-30"])
    assert p["net_profit_q"].tolist() == [15, 25]
    assert (p["fundamentals_available_at"] <= p.index).all()


@pytest.mark.parametrize("period, field, gone", [
    ("2017-06-30", "net_profit_parent", {"earnings_yield_q", "roe_q", "roa_change_4q"}),
    ("2017-03-31", "net_profit_parent", {"earnings_yield_q", "roe_q", "roa_change_4q"}),
    ("2016-06-30", "net_profit_parent", {"roa_change_4q"}), ("2016-03-31", "net_profit_parent", {"roa_change_4q"}),
    ("2017-03-31", "equity_parent", {"roe_q"}), ("2017-06-30", "equity_parent", set()),
    ("2017-03-31", "total_assets", {"roa_change_4q"}), ("2016-03-31", "total_assets", {"roa_change_4q"}),
])
def test_one_missing_reading_takes_away_exactly_the_items_that_need_it(period, field, gone):
    f = filings()
    f.loc[f["report_period"].eq(period), field] = np.nan
    row = panel(["2017-08-31"], f)[list(sc.ITEMS)].iloc[0]
    assert set(row.index[row.isna()]) == gone
    needed = sc.item_readings(2017 * 4 + 1)
    quarter = sc.quarter_number(pd.Series(pd.to_datetime([period]))).iloc[0]
    assert {k for k, legs in needed.items() if (field, quarter) in legs} == gone    # the list gate 5 uses


def test_an_unread_report_makes_the_company_missing_not_stale():
    f = filings()
    unread = f[f["report_period"].ne("2017-06-30")]                             # published, no document read
    p = panel(["2017-08-29", "2017-08-30"], unread, reports=f)
    assert p["roe_q"].notna().tolist() == [True, False]
    assert p["report_period"].iloc[1] == pd.Timestamp("2017-06-30")


def test_equity_must_be_positive_and_a_report_expires_after_300_days():
    f = filings()
    f.loc[f["report_period"].eq("2017-03-31"), "equity_parent"] = -1.0
    row = panel(["2017-08-31"], f).iloc[0]
    assert np.isnan(row["roe_q"]) and np.isfinite(row["earnings_yield_q"])
    p = panel([pd.Timestamp("2017-12-31") + pd.Timedelta(days=d) for d in (300, 301)])
    assert p[list(sc.ITEMS)].notna().all(axis=1).tolist() == [True, False]


def restatement(period="2017-03-31", seen="2017-10-09", profit=5.0) -> pd.DataFrame:
    return pd.DataFrame({"symbol": "000001.SZ", "report_period": pd.Timestamp(period), "available_at": pd.Timestamp(seen),
                         "value_vintage": ["restated"], "income_net_profit_parent": profit,
                         "balance_equity_parent": np.nan, "balance_total_assets": 1400.0})


def test_a_restated_value_is_used_only_in_the_variant_and_only_from_its_date():
    days = ["2017-09-29", "2017-10-09"]
    assert panel(days)["net_profit_q"].tolist() == [25, 25]
    p = panel(days, restated=restatement())
    assert p["net_profit_q"].tolist() == [25, 35]
    assert p["roe_q"].tolist() == [25 / 140, 35 / 140]                          # equity withheld: last value stays
    f = filings()
    f.loc[f["report_period"].eq("2017-03-31"), "net_profit_parent"] = np.nan
    assert panel(days, f, restated=restatement())["net_profit_q"].isna().all()  # never fills an unread value


@pytest.mark.parametrize("cut", ["2017-04-26", "2017-04-27", "2017-08-30", "2018-01-31"])
def test_truncating_later_data_changes_no_value(cut):
    days = pd.bdate_range("2016-04-01", cut)
    f = filings()
    pd.testing.assert_frame_equal(panel(days, f), panel(days, f[f["available_at"] <= cut]))


def test_loss_makers_are_marked_only_when_both_years_are_known():
    rows = [(p, a, -5 if p.endswith("12-31") else n, e, t) for p, a, n, e, t in FILINGS]
    p = panel(["2017-08-31", "2018-04-27"], filings(rows))
    assert np.isnan(p["loss_two_years"].iloc[0]) and p["loss_two_years"].iloc[1] == 1.0
    assert p["negative_equity"].tolist() == [0.0, 0.0]


def test_two_first_values_of_one_period_are_refused():
    with pytest.raises(ValueError, match="one row per company and period"):
        panel(["2017-08-31"], pd.concat([filings(), filings().tail(1)]))
