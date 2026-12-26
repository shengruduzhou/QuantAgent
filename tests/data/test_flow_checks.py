"""The data gates of the flow tables fail on what they are there to find."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import flow_checks as C

DAYS = pd.bdate_range("2012-01-02", "2025-08-29", freq="21B")
NAMES = [f"{600000 + i}.SH" for i in range(120)] + [f"{i:06d}.SZ" for i in range(1, 121)]
DELISTED = set(NAMES[:40] + NAMES[120:160])


@pytest.fixture(scope="module")
def margin():
    g = np.random.default_rng(0)
    parts = []
    for name in NAMES[:20] + NAMES[120:140]:
        bought, repaid = g.integers(1, 9, len(DAYS)) * 1e6, g.integers(1, 9, len(DAYS)) * 1e6
        parts.append(pd.DataFrame({"symbol": name, "trade_date": DAYS, "loan_balance": 9e9 + np.cumsum(bought - repaid), "loan_purchases": bought,
                                   "loan_repayments": repaid, "short_balance_shares": 5.0, "short_sales_shares": 1.0}))
    return pd.concat(parts, ignore_index=True)


def test_margin_needs_both_exchanges_every_session_and_balances_that_follow(margin):
    good = C.margin_complete(margin, DAYS)
    assert good["passed"] and good["sessions"] == len(DAYS) and good["balances_that_add_up"] == {"SH": 1.0, "SZ": 1.0}
    day = margin["trade_date"].eq(DAYS[7])
    for lost in (day & margin["symbol"].str.endswith(".SZ"), day):
        out = C.margin_complete(margin[~lost], DAYS)
        assert not out["passed"] and out["sessions_without_an_exchange"] == [f"{DAYS[7].date()}"]
    only_a_balance = margin.assign(loan_purchases=margin["loan_purchases"].where(~day))          # a filled session
    assert C.margin_complete(only_a_balance, DAYS)["passed"]
    for end, passes in ((".SZ", False), (".SH", True)):                       # Shanghai publishes such days itself
        broken = margin.assign(loan_purchases=margin["loan_purchases"].where(~margin["symbol"].str.endswith(end), margin["loan_purchases"] + 5e8))
        assert C.margin_complete(broken, DAYS)["passed"] is passes


def test_margin_is_compared_number_by_number_with_the_exchange(margin, monkeypatch):
    monkeypatch.setattr(C, "MIN_EXCHANGE_DAYS", 2)
    own = {day: margin[margin["trade_date"].eq(day) & margin["symbol"].str.endswith(".SH")].drop(columns="trade_date") for day in DAYS[3:5]}
    assert C.same_as_exchange(margin, own)["passed"]
    assert not C.same_as_exchange(margin, {DAYS[3]: own[DAYS[3]]})["passed"]                      # too few days
    assert C.same_as_exchange(margin[margin["symbol"] != NAMES[0]], own)["stocks_that_differ"] == {f"{d.date()}": 1 for d in DAYS[3:5]}
    changed = margin.assign(short_sales_shares=margin["short_sales_shares"].where(margin.index != margin.index[margin["trade_date"].eq(DAYS[4])][0], 9.0))
    assert C.same_as_exchange(changed, own)["stocks_that_differ"] == {f"{DAYS[4].date()}": 1}
    fund = own[DAYS[4]].iloc[:1].assign(symbol="510710.SH")                                         # funds are neither used nor compared
    assert C.same_as_exchange(margin, {**own, DAYS[4]: pd.concat([own[DAYS[4]], fund])})["passed"]


@pytest.fixture(scope="module")
def panel():
    g = np.random.default_rng(1)
    f = pd.MultiIndex.from_product([NAMES, DAYS], names=["symbol", "trade_date"]).to_frame(index=False)
    return f.assign(close=g.uniform(5, 50, len(f)).round(2), amount=g.uniform(1e7, 1e9, len(f)))


@pytest.mark.parametrize("column", ["close", "amount"])
def test_events_must_carry_the_price_or_amount_of_their_day(panel, column):
    events = panel[["symbol", "trade_date", column]].sample(3000, random_state=0)
    assert C.same_prices(events, panel)["passed"]
    assert not C.same_prices(events.assign(**{column: events[column] * 100}), panel)["passed"]    # hands instead of shares
    shifted = events.assign(trade_date=events["trade_date"] + pd.Timedelta(days=1))
    assert not C.same_prices(shifted, panel)["passed"]


def test_delisted_stocks_must_appear_as_often_as_others(panel):
    events = panel[["symbol", "trade_date"]].sample(12000, random_state=0)
    good = C.delisted_present(events, "trade_date", panel, DELISTED)
    assert good["passed"] and all(0.9 < good[p]["relative_rate"] < 1.1 and good[p]["delisted_names"] == 80 for p in C.PERIODS)
    lost = events["symbol"].isin(DELISTED) & events["trade_date"].dt.year.between(2016, 2019)
    out = C.delisted_present(events[~lost], "trade_date", panel, DELISTED)
    assert not out["passed"] and out["2016-2019"]["relative_rate"] == 0 and out["2012-2015"]["relative_rate"] > 0.9
    assert not C.delisted_present(events, "trade_date", panel, set())["passed"]                    # nothing to compare is no pass
