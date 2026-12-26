"""Fields of the factor search on a small market: what is known when, and what is missing rather than zero."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.minute_bars import STATISTICS
from quantagent.factors import fields as F
from quantagent.factors.formula import MONEY, PRICE, SHARES

CALENDAR = pd.bdate_range("2019-01-01", "2020-12-31")
DAYS = CALENDAR[CALENDAR >= "2020-01-01"][:120]
NAMES = ["000001.SZ", "000002.SZ", "300003.SZ", "600004.SH", "600005.SH", "688006.SH"]
HALT, SPLIT = slice(40, 50), 45                  # 000002.SZ is halted on ten sessions and splits two for one inside them
PART_DAY = 75                                    # 000001.SZ is halted after some trades


def _flows():
    at = lambda i, hour: DAYS[i] + pd.Timedelta(hours=hour)  # noqa: E731
    margin = pd.DataFrame([dict(symbol=s, trade_date=DAYS[i], loan_balance=1e6 + i, loan_purchases=5e4, loan_repayments=4e4, short_balance_shares=100.0,
                                short_sales_shares=10.0, available_at=at(i + 1, 9), quality_status="OK")
                           for s in ("000002.SZ", "600004.SH") for i in range(119) if not (s == "000002.SZ" and i == 70)])
    block = pd.DataFrame([
        ("000001.SZ", 20, 9.0, 100.0, 10.0, "机构专用", "某证券营业部", "OK"), ("000001.SZ", 20, 9.5, 200.0, 10.0, "某证券营业部", "机构专用", "OK"),
        ("000001.SZ", 21, 9.5, 200.0, 10.0, "某", "某", "SUSPECT")], columns=["symbol", "i", "price", "volume", "close", "buyer", "seller", "quality_status"])
    block = block.assign(amount=block.price * block.volume, trade_date=DAYS[block.i], available_at=[at(i, 21) for i in block.i])
    unusual = pd.DataFrame([("600004.SH", 30, 5e6, 1e6), ("600004.SH", 30, 9e6, 3e6)], columns=["symbol", "i", "seats_bought", "seats_sold"])
    unusual = unusual.assign(trade_date=DAYS[unusual.i], available_at=[at(i, 21) for i in unusual.i], quality_status="OK")
    inside = unusual.rename(columns={"seats_bought": "bought", "seats_sold": "sold"})
    saturday = DAYS[DAYS.dayofweek == 4][5] + pd.Timedelta(days=1)
    holders = pd.DataFrame({"symbol": "600005.SH", "direction": ["减持", "增持"], "shares": [3e5, 1e5], "notice_date": saturday,
                            "available_at": saturday + pd.Timedelta(hours=21), "quality_status": "OK"})
    minutes = pd.DataFrame([dict(symbol=s, trade_date=DAYS[i], available_at=at(i, 21), quality_status="OTHER_VOLUME" if i == 20 else "OK",
                                 **{name: 10.0 + i if name == "twap" else 1e4 + i if name.endswith("_amount") else i / 100 for name in STATISTICS})
                            for s in ("000002.SZ", "600004.SH") for i in range(120) if not (s == "000002.SZ" and HALT.start <= i < HALT.stop)])
    return {"margin": margin, "block_trades": block, "unusual": unusual, "institutions": inside, "holders": holders, "intraday": minutes}


def _world():
    g = np.random.default_rng(0)
    p = pd.MultiIndex.from_product([NAMES, DAYS], names=["symbol", "trade_date"]).to_frame(index=False)
    i, k = np.tile(np.arange(len(DAYS)), len(NAMES)), np.repeat(np.arange(len(NAMES)), len(DAYS))
    close = 10 * np.exp(np.cumsum(g.normal(0, .01, (len(NAMES), len(DAYS))), 1)).ravel()
    p = p.assign(open=close * 1.01, high=close * 1.02, low=close * .98, close=close, volume=1e5 + 1e3 * i, adjust_factor=1.0, is_st=False,
                 is_limit_up=False, is_limit_down=False, suspension_status="FALSE", delisting_writeoff=False, buy_excluded=False)
    two = k == 1
    p.loc[two & (i >= SPLIT), "adjust_factor"] = 2.0
    p.loc[two & (i >= HALT.stop), ["open", "high", "low", "close"]] /= 2
    halted = two & (i >= HALT.start) & (i < HALT.stop)
    price = close[two][HALT.start - 1]
    p.loc[halted, ["open", "high", "low", "close"]], p.loc[halted, "volume"] = price, 0.0
    p.loc[halted, "suspension_status"] = np.where(i[halted] < 44, "TRUE", "UNKNOWN")
    p.loc[(k == 0) & (i == PART_DAY), "suspension_status"] = "TRUE"
    p["is_suspended"] = p["suspension_status"] != "FALSE"
    p["amount"] = p["volume"] * p["close"]
    p.loc[(k == 3) & (i >= 100), "is_st"] = True
    p.loc[(k == 4) & (i >= 110), "buy_excluded"] = True                               # 600005.SH is in its delisting period
    p = p[~((k == 5) & (i < 30))]                                                     # 688006.SH is listed on session 30
    shares = pd.DataFrame({"symbol": NAMES + ["000002.SZ"], "effective_date": [DAYS[0]] * 6 + [DAYS[SPLIT]], "notice_date": DAYS[0],
                           "total_shares": [2e7] * 6 + [4e7], "listed_a_shares": [1e7] * 6 + [2e7], "available_at": [DAYS[0]] * 6 + [DAYS[SPLIT]], "quality_status": "OK"})
    members = pd.DataFrame({"symbol": NAMES, "industry": ["a", "a", "b", "b", "b", "a"], "start_date": DAYS[0], "end_date": pd.NaT, "available_at": DAYS[3]})
    listed = pd.Series([CALENDAR[0]] * 5 + [DAYS[30]], index=NAMES)
    return dict(panel=p.sample(frac=1, random_state=1), shares=shares, membership=members, listed=listed, calendar=CALENDAR, flows=_flows())


@pytest.fixture(scope="module")
def world():
    return _world()


@pytest.fixture(scope="module")
def built(world):
    return F.build(**world)


def _row(f, name, symbol):
    return f.values[name][list(f.symbols).index(symbol)]


def test_every_field_has_a_unit_and_a_shape(built):
    assert list(built.values) == list(F.UNITS)
    assert all(x.dtype == np.float32 and x.shape == (1 if name.startswith("market_") and name != "market_cap" else 6, 120) for name, x in built.values.items())
    assert (F.UNITS["short_balance"], F.UNITS["block_discount"], F.UNITS["vwap"]) == (SHARES, MONEY, PRICE)
    np.testing.assert_allclose(_row(built, "vwap", "000001.SZ") * _row(built, "volume", "000001.SZ"), _row(built, "amount", "000001.SZ"), rtol=1e-5)


def test_a_halt_keeps_the_last_adjusted_price_and_tells_known_from_unknown(built, world):
    close, ret, volume, cap = (_row(built, name, "000002.SZ") for name in ("close", "ret1", "volume", "market_cap"))
    assert (close[HALT] == close[HALT.start - 1]).all() and (_row(built, "high", "000002.SZ")[HALT] == close[39]).all()
    assert (ret[HALT] == 0).all()                                 # the split inside the halt is no return
    raw = world["panel"].query("symbol == '000002.SZ'").sort_values("trade_date").reset_index()
    assert ret[50] == pytest.approx(raw.close[50] * 2 / raw.close[39] - 1, rel=1e-4)
    assert (volume[40:44] == 0).all() and np.isnan(volume[44:50]).all() and volume[50] == pytest.approx(raw.volume[50] / 2)
    assert np.isnan(_row(built, "amount", "000002.SZ")[44:50]).all() and np.isnan(_row(built, "turnover", "000002.SZ")[44:50]).all()
    assert (cap[HALT] == cap[39]).all() and cap[50] == pytest.approx(raw.close[50] * 4e7, rel=1e-5)
    assert not built.universe[list(built.symbols).index("000002.SZ")][HALT].any()


def test_margin_is_known_on_the_evening_of_the_next_session(built):
    loan, on = _row(built, "loan_balance", "600004.SH"), _row(built, "on_margin_list", "600004.SH")
    assert np.isnan(loan[0]) and loan[1:].tolist() == [1e6 + i for i in range(119)]
    assert np.isnan(on[0]) and (on[1:] == 1).all() and (_row(built, "on_margin_list", "600005.SH")[1:] == 0).all()
    assert np.isnan(_row(built, "loan_balance", "600005.SH")).all()                   # off the list: missing, not zero
    shenzhen = _row(built, "on_margin_list", "000001.SZ")
    assert np.isnan(shenzhen[71]) and (shenzhen[72:] == 0).all()                      # no Shenzhen row at all that day
    borrowed = _row(built, "short_balance", "000002.SZ")                              # adjusted shares: two for one on session 45
    assert borrowed[[40, 45, 46, 60]].tolist() == [100, 100, 50, 50] and _row(built, "short_sales", "000002.SZ")[[45, 46]].tolist() == [10, 5]


def test_events_are_zero_without_a_row_and_summed_on_their_own_day(built):
    amount, discount = _row(built, "block_amount", "000001.SZ"), _row(built, "block_discount", "000001.SZ")
    assert amount[20] == 2800 and discount[20] == 200 and amount.sum() == 2800 and discount.sum() == 200
    assert _row(built, "block_institutions_bought", "000001.SZ")[20] == 900 and _row(built, "block_institutions_sold", "000001.SZ")[20] == 1900
    assert _row(built, "unusual_bought", "600004.SH")[30] == 9e6 and _row(built, "unusual_day", "600004.SH").sum() == 1
    assert _row(built, "institutions_sold", "600004.SH")[30] == 3e6
    change = _row(built, "holders_change", "600005.SH")
    monday = np.flatnonzero(change)
    assert DAYS[monday].dayofweek.tolist() == [0] and change[monday] == pytest.approx(-0.02)
    late = _row(built, "block_amount", "688006.SH")
    assert np.isnan(late[:30]).all() and (late[30:] == 0).all()                       # before the listing there is nothing to say


def test_the_minutes_of_a_session_are_known_the_same_evening(built):
    money, shape, price = (_row(built, name, "000002.SZ") for name in ("auction_amount", "intraday_skew", "twap"))
    traded = np.r_[0:20, 21:HALT.start, HALT.stop:120]
    assert money[traded].tolist() == [1e4 + i for i in traded] and shape[traded] == pytest.approx(traded / 100)
    assert price[traded] == pytest.approx((10.0 + traded) * np.where(traded >= SPLIT, 2, 1))              # an adjusted price
    assert np.isnan([money[20], shape[20], price[20]]).all()                                           # a session that is not the panel's
    assert (money[40:44] == 0).all() and np.isnan(money[44:50]).all() and np.isnan(shape[HALT]).all()  # as "amount" does
    assert (price[HALT] == _row(built, "close", "000002.SZ")[HALT]).all()
    assert np.isnan(_row(built, "auction_amount", "000001.SZ")).all()                                  # no minutes: missing, not zero


def test_the_universe_needs_a_trade_sixty_sessions_and_no_warning_mark(built):
    who = dict(zip(built.symbols, built.universe))
    assert np.flatnonzero(~who["000001.SZ"]).tolist() == [PART_DAY] and who["600004.SH"][:100].all() and not who["600004.SH"][100:].any()
    assert not who["688006.SH"][:90].any() and who["688006.SH"][90:].all()
    assert who["600005.SH"][:110].all() and not who["600005.SH"][110:].any()
    assert (built.industry[:, 2] == -1).all() and built.industry[:, 3].tolist() == [0, 0, 1, 1, 1, 0]


def test_a_row_that_does_not_say_whether_it_may_be_bought_stops_the_build(world):
    panel = world["panel"].astype({"buy_excluded": object})
    panel.iloc[7, panel.columns.get_loc("buy_excluded")] = None
    with pytest.raises(ValueError, match="may be bought"):
        F.build(**{**world, "panel": panel})


def test_only_the_early_panel_may_lack_the_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "PANELS", {"2015-01-05": "early.parquet", "2016-01-04": "late.parquet"})
    row = {"symbol": "600004.SH", "close": 1.0}
    pd.DataFrame([row | {"trade_date": pd.Timestamp("2015-12-31")}]).to_parquet(tmp_path / "early.parquet")
    pd.DataFrame([row | {"trade_date": pd.Timestamp("2016-01-04"), "buy_excluded": True}]).to_parquet(tmp_path / "late.parquet")
    columns = ["symbol", "trade_date", "buy_excluded", "close"]
    rows = F.panel_rows(tmp_path, "2015-12-01", "2016-02-01", columns)
    assert list(rows) == columns and rows["buy_excluded"].tolist() == [False, True]
    assert list(F.panel_rows(tmp_path, "2015-12-01", "2016-02-01", ["symbol", "trade_date", "close"])) == ["symbol", "trade_date", "close"]
    before = F.panel_hashes(tmp_path)
    assert before == {"panel from 2015-01-05": F.hash_file(tmp_path / "early.parquet"), "panel from 2016-01-04": F.hash_file(tmp_path / "late.parquet")}
    pd.DataFrame([row | {"trade_date": pd.Timestamp("2016-01-04")}]).to_parquet(tmp_path / "late.parquet")
    assert {day for day, digest in F.panel_hashes(tmp_path).items() if digest != before[day]} == {"panel from 2016-01-04"}
    with pytest.raises(Exception, match="buy_excluded"):
        F.panel_rows(tmp_path, "2015-12-01", "2016-02-01", columns)


def test_the_state_of_the_market_counts_the_universe_only(built):
    ret, inside = built.values["ret1"][:, 60], built.universe[:, 60]
    assert built.values["market_ret1"][0, 60] == pytest.approx(ret[inside].mean(), rel=1e-5)
    assert built.values["market_spread"][0, 60] == pytest.approx(ret[inside].std(), rel=1e-5)
    assert built.values["market_up"][0, 60] == pytest.approx((ret[inside] > 0).mean())
    assert built.values["market_amount"][0, 60] == pytest.approx(built.values["amount"][inside, 60].sum(), rel=1e-6)


@pytest.mark.parametrize("cut", [44, 47, 71, 95])
def test_nothing_from_after_a_session_changes_its_fields(world, built, cut):
    evening = DAYS[cut] + F.DECISION
    past = world | {"panel": world["panel"][world["panel"]["trade_date"] <= DAYS[cut]], "calendar": CALENDAR[CALENDAR <= DAYS[cut]]}
    past |= {name: world[name][world[name]["available_at"] <= evening] for name in ("shares", "membership")}
    past["flows"] = {name: rows[rows["available_at"] <= evening] for name, rows in world["flows"].items()}
    then = F.build(**past)
    where = built.symbols.get_indexer(then.symbols)
    for name, x in then.values.items():
        now = built.values[name][:, : cut + 1]
        np.testing.assert_array_equal(x, now if len(now) == 1 else now[where], err_msg=name)
    np.testing.assert_array_equal(then.universe, built.universe[where, : cut + 1])
    np.testing.assert_array_equal(then.industry, built.industry[where, : cut + 1])


def test_a_quarantined_range_is_refused(tmp_path):
    with pytest.raises(ValueError, match="(?i)quarantine"):
        F.load(tmp_path, tmp_path, "2025-01-02", "2025-09-30")
