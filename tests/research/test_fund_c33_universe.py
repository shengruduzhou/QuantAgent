"""FUND_C33 sections 3 and 4.1: signal days, the eligible universe, and nothing after 2025-08-29."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import QuarantineViolation
from quantagent.research import fund_c33 as R
from tests.research import fund_c33_data as data

DAY = pd.Timestamp("2025-03-31")


def test_signals_are_month_ends_plus_the_extension_and_execute_next_session():
    m = data.market()
    assert len(m.signals) == 12 and m.signals[0] == pd.Timestamp("2024-09-30")
    assert list(m.signals[-2:]) == [pd.Timestamp("2025-07-31"), pd.Timestamp("2025-08-28")]
    assert m.executions[-1] == R.LAST_DAY and (m.executions > m.signals).all()


def test_the_registered_samples_have_115_and_20_months():
    for sample, months in ((R.MAIN, 115), (R.EARLY, 20)):
        days = pd.bdate_range(sample.read_from, sample.read_to)
        assert len(R.signal_days(days, sample)) == months + 1


def _changed(column, value, days=(DAY,), name="600005.SH", **other):
    f = data.panel()
    f.loc[f["symbol"].eq(name) & f["trade_date"].isin(days), column] = value
    m = data.market(f, **other)
    return m.eligible[m.signals.get_loc(DAY), m.symbols.get_loc(name)]


def test_each_rule_of_the_universe_removes_a_name():
    base = sorted(data.NAMES)[100]
    before = pd.bdate_range(end=DAY, periods=20)
    assert _changed("is_st", False, name=base)
    assert not _changed("is_st", True, name=base)
    assert not _changed("is_limit_up", True, name=base)
    assert not _changed("is_suspended", True, name=base)
    assert not _changed("amount", 0.0, name=base)                       # no trade that day
    assert not _changed("amount", 1e6, days=before, name=base)          # 20-day average below 20 million
    assert not _changed("amount", 1.99e7, days=before, name=base)       # just below it
    assert _changed("amount", 2.01e7, days=before, name=base)
    assert not _changed("is_suspended", True, days=before[:6], name=base)   # 14 of 20 sessions
    assert _changed("is_suspended", True, days=before[:5], name=base)
    young = data.master().assign(listing_date=lambda f: f["listing_date"].where(f["symbol"].ne(base), DAY - pd.Timedelta(days=364)))
    assert not _changed("is_st", False, name=base, master=young)
    nowhere = data.industry().query("symbol != @base")
    assert not _changed("is_st", False, name=base, industry=nowhere)


def test_the_smallest_thirty_percent_of_listed_names_are_out():
    m = data.market()
    t = m.signals.get_loc(DAY)
    assert m.eligible[t].sum() == pytest.approx(0.7 * len(data.NAMES), abs=1)
    assert m.cap[t][m.eligible[t]].min() > np.quantile(m.cap[t], 0.3) - 1


def test_later_prices_do_not_change_an_earlier_universe():
    f = data.panel()
    late = f["trade_date"] > DAY
    g = f.assign(close=f["close"].where(~late, 1.0), amount=f["amount"].where(~late, 1.0), is_st=late)
    a, b = data.market(f), data.market(g)
    until = a.signals <= DAY
    assert (a.eligible[until] == b.eligible[until]).all() and np.array_equal(a.cap[until], b.cap[until])
    assert not b.eligible[~until].any()


def test_a_row_after_the_last_day_is_refused():
    f = data.panel()
    extra = f[f["trade_date"].eq(R.LAST_DAY)].assign(trade_date=pd.Timestamp("2025-09-01"))
    with pytest.raises(QuarantineViolation):
        data.market(pd.concat([f, extra]))
    with pytest.raises(QuarantineViolation):
        R.guard("2016-01-04", "2025-09-01")
    with pytest.raises(QuarantineViolation):
        R.load_market("/nowhere", dataclasses.replace(R.MAIN, read_to="2025-09-30"))   # before any file is opened


def test_b_shares_and_beijing_are_not_in_the_universe():
    f = data.panel()
    foreign = f[f["symbol"].eq("600001.SH")]
    m = data.market(pd.concat([f, foreign.assign(symbol="900901.SH"), foreign.assign(symbol="920001.BJ"),
                               foreign.assign(symbol="200011.SZ")]))
    assert list(m.symbols) == sorted(data.NAMES)
