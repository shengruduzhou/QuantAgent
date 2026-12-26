"""quantagent.research.index_hedge: what is left of a book once its market risk is sold, and what that costs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.research import index_hedge as hedge

DAYS = pd.bdate_range("2019-01-02", periods=600)
CASH = 3e7


def market(discount: float = 0.0, dividends: float = 0.0, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An index and its futures: two months at a time, each 60 sessions apart, below the index by ``discount`` a year until they end."""
    moves = np.random.default_rng(seed).normal(0.0002, 0.012, len(DAYS))
    level = pd.Series(5000 * np.cumprod(1 + moves), DAYS)
    index = pd.DataFrame({"close": level, "total_return_close": level * (1 + dividends) ** (np.arange(len(DAYS)) / 252)})
    rows = []
    for number, last in enumerate(range(40, len(DAYS) + 130, 60)):
        for at in range(max(0, last - 119), min(last, len(DAYS) - 1) + 1):
            left = last - at
            rows.append({"product": "IC", "contract": f"IC{19 + number // 12}{number % 12 + 1:02d}", "trade_date": DAYS[at], "close": level.iloc[at] * (1 - discount * left / 252),
                         "open_interest": 1000 - 7 * abs(left - 60), "multiplier": 200, "sessions_left": left})
    return index, pd.DataFrame(rows)


def book(index: pd.DataFrame, extra: float = 0.0, times: float = 1.0) -> pd.Series:
    """The net value of stocks that move with the index: bought at the first close, for nothing."""
    gains = index["close"].pct_change().fillna(0) * times + extra
    gains.iloc[0] = -1e-9
    return CASH * (1 + gains).cumprod()


def test_a_book_that_is_the_index_keeps_nothing_but_the_costs() -> None:
    index, contracts = market()
    days = hedge.hedged(book(index), CASH, contracts, {"IC": index}, ["IC"])
    found = hedge.account(book(index), CASH, contracts, {"IC": index}, ["IC"])
    assert found["beta_left"] == pytest.approx(0, abs=0.02) and found["largest_fall_pct"] < 1.5
    assert found["points_a_year"]["discount"] == pytest.approx(0, abs=1e-6) and found["yearly_growth_pct"] == pytest.approx(0, abs=0.5)
    assert found["points_a_year"]["fees"] < 0 and found["points_a_year"]["stock_trades"] < 0
    assert days["contracts"].iloc[:2].tolist() == [0, 0] and (days["contracts"].iloc[2:] > 0).all()          # known the evening before
    assert days["contracts"].iloc[2] == round(CASH / (index["close"].iloc[0] * 200))


def test_what_the_stocks_earn_beside_the_market_is_left_and_the_discount_is_paid() -> None:
    index, contracts = market(discount=0.08, dividends=0.02)
    found = hedge.account(book(index, extra=0.10 / 252), CASH, contracts, {"IC": index}, ["IC"])
    parts = found["points_a_year"]
    share = 1 / (1 + hedge.RESERVE)
    assert parts["dividends"] == pytest.approx(-2 * share, abs=0.1) and parts["discount"] == pytest.approx(-6 * share, abs=0.3)
    assert found["yearly_growth_pct"] == pytest.approx((10 - 8) * share + parts["fees"] + parts["stock_trades"], abs=0.4)
    assert found["contracts"]["times_rolled"] == 10


def test_every_yuan_of_the_account_has_a_name() -> None:
    index, contracts = market(discount=0.05, dividends=0.01)
    nav = book(index, extra=2e-4, times=1.1)
    days = hedge.hedged(nav, CASH, contracts, {"IC": index}, ["IC"])
    values = pd.concat([pd.Series([CASH * 1.25]), days["value"]])
    named = days[["index", "dividends", "discount", "fees", "stock_trades"]].sum(axis=1).to_numpy() * values.to_numpy()[:-1]
    from_stocks = np.diff(values) - named
    gains = nav.pct_change().fillna(-1e-9).to_numpy()
    shares = from_stocks[1:] / gains[1:] / values.to_numpy()[1:-1]
    assert shares.mean() == pytest.approx(0.8, abs=0.02) and shares.max() < 1 / (1 + hedge.RESERVE / 2) + 0.01        # four fifths are in stocks


def test_nothing_that_comes_later_changes_an_earlier_day() -> None:
    index, contracts = market(discount=0.05)
    nav = book(index, extra=1e-4)
    before = hedge.hedged(nav, CASH, contracts, {"IC": index}, ["IC"])
    cut = DAYS[300]
    later = contracts.assign(close=contracts["close"].where(contracts["trade_date"] <= cut, 1.0), open_interest=contracts["open_interest"].where(contracts["trade_date"] <= cut, 5))
    levels = index.mul(np.where(index.index <= cut, 1, 3), axis=0)
    after = hedge.hedged(nav.where(nav.index <= cut, nav * 2), CASH, later, {"IC": levels}, ["IC"])
    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])


def test_the_number_sold_at_a_close_does_not_know_that_day() -> None:
    index, contracts = market(discount=0.05)
    nav, day = book(index, extra=1e-4, times=0.8), DAYS[300]
    assert hedge.beta(nav.pct_change(), index["close"].pct_change())[DAYS[299]] == pytest.approx(0.8, abs=0.01)
    own = nav.where(nav.index != day, nav * 1.3)                                         # beta, open interest and every price of the day itself
    that_day = contracts["trade_date"] == day
    other = contracts.assign(close=contracts["close"].mask(that_day, contracts["close"] * 1.2), open_interest=contracts["open_interest"].mask(that_day, contracts["sessions_left"]))
    levels = index.mul(np.where(index.index == day, 1.2, 1), axis=0)
    before, after = (hedge.hedged(of, CASH, months, {"IC": level}, ["IC"])["contracts"] for of, months, level in ((nav, contracts, index), (own, other, levels)))
    assert before[DAYS[301]] == after[DAYS[301]] > 0                                     # sold at the close of the day, held on the next


def test_futures_are_sold_and_never_bought() -> None:
    index, contracts = market()
    days = hedge.hedged(book(index, times=-0.5), CASH, contracts, {"IC": index}, ["IC"])
    assert (days["contracts"] >= 0).all() and (days["fees"] <= 0).all() and days["contracts"].iloc[-200:].max() == 0


def test_the_sessions_before_a_book_buys_do_not_count_for_its_beta() -> None:
    index, contracts = market()
    gains = index["close"].pct_change().fillna(0).where(DAYS > DAYS[200], 0.0)
    gains[DAYS[200]] = -1e-9
    days = hedge.hedged(CASH * (1 + gains).cumprod(), CASH, contracts, {"IC": index}, ["IC"])
    assert days["contracts"].iloc[:201].max() == 0 and days["contracts"].iloc[201:].min() >= 0.75 * days["contracts"].iloc[201:].max() > 0


def test_a_contract_is_left_in_time_and_no_earlier_month_comes_back() -> None:
    _, contracts = market()
    held = hedge.months_held(contracts, DAYS)
    left = contracts.set_index(["trade_date", "contract"])["sessions_left"]
    assert min(left[day, name] for day, name in held.items()) > hedge.LEFT_BEFORE
    assert held.is_monotonic_increasing and held.index[0] == DAYS[1]
    evening = contracts[contracts["trade_date"] == DAYS[100]].set_index("contract")
    assert held[DAYS[101]] == evening["open_interest"].idxmax()


def test_the_future_named_first_takes_over_once_it_exists() -> None:
    index, contracts = market()
    other = contracts[contracts["trade_date"] >= DAYS[200]].assign(product="IM", contract=lambda rows: "IM" + rows["contract"].str[2:])
    days = hedge.hedged(book(index), CASH, pd.concat([contracts, other]), {"IC": index, "IM": index}, ["IM", "IC"])
    alone = hedge.hedged(book(index), CASH, contracts, {"IC": index}, ["IC"])
    pd.testing.assert_frame_equal(days.loc[:DAYS[200]], alone.loc[:DAYS[200]])
    assert days["rolled"][DAYS[201]] and not alone["rolled"][DAYS[201]]


def test_a_missing_price_stops_it() -> None:
    index, contracts = market()
    hole = contracts["trade_date"] == DAYS[50]
    with pytest.raises(ValueError, match=f"no price of IC1902 on {DAYS[50].date()}"):
        hedge.hedged(book(index), CASH, contracts.assign(close=contracts["close"].mask(hole)), {"IC": index}, ["IC"])
    with pytest.raises(ValueError, match=f"no level of an index on {DAYS[50].date()}"):
        hedge.hedged(book(index), CASH, contracts, {"IC": index[index.index != DAYS[50]]}, ["IC"])
    with pytest.raises(ValueError, match=f"no level of an index on {DAYS[50].date()}"):                          # the price level alone
        hedge.hedged(book(index), CASH, contracts, {"IC": index.assign(close=index["close"].where(index.index != DAYS[50]))}, ["IC"])
    with pytest.raises(ValueError, match=f"no contract to sell on {DAYS[1].date()}"):
        hedge.hedged(book(index), CASH, contracts[:0], {"IC": index}, ["IC"])


def test_beside_an_index_with_its_dividends() -> None:
    index, contracts = market(dividends=0.03)
    indexes = pd.concat([index.assign(index_code=code).rename_axis("trade_date").reset_index() for code in ("000300", "000905")])
    found = hedge.against_indexes({"main": book(index, extra=0.05 / 252)}, {"main": CASH}, indexes, contracts, {"IC": "000905"}, ["000300", "000905"], {"IC": ["IC"]})["main"]
    beside = found["beside"]["000300"]
    assert beside["excess_a_year_pp"]["estimate"] == pytest.approx(5 - 3, abs=0.1) and beside["beta"] == pytest.approx(1, abs=0.01)
    assert beside["yearly_growth_pct"]["benchmark"] < beside["yearly_growth_pct"]["strategy"] and found["hedged"]["IC"]["beta_left"] == pytest.approx(0, abs=0.02)


def test_the_same_cash_without_a_hedge_shows_what_the_hedge_does() -> None:
    index, contracts = market(discount=0.08)
    indexes = index.assign(index_code="000905").rename_axis("trade_date").reset_index()
    nav = book(index, extra=0.05 / 252)
    found = hedge.against_indexes({"main": nav}, {"main": CASH}, indexes, contracts, {"IC": "000905"}, ["000905"], {"IC": ["IC"]})["main"]["same_cash"]
    value = pd.concat([pd.Series([1.0]), (1 + nav.pct_change().fillna(nav.iloc[0] / CASH - 1) * 0.8).cumprod()])           # four fifths in stocks, set right every day
    years = ((DAYS[-1] - DAYS[0]).days + 1) / 365.25
    assert found["yearly_growth_pct"] == pytest.approx((value.iloc[-1] ** (1 / years) - 1) * 100) and found["largest_fall_pct"] == pytest.approx((1 - value / value.cummax()).max() * 100)
