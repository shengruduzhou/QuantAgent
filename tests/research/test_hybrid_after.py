"""quantagent.research.hybrid_after: where the net excess of a judged book came from, on made-up prices."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.research import alpha_result as result
from quantagent.research import hybrid_after as after

DAYS = pd.bdate_range("2019-01-02", periods=700)


class Prices(SimpleNamespace):
    def __getitem__(self, name):
        return self.x[name]


@pytest.fixture
def market():
    """60 stocks; the small ones rise by 0.1 per cent a day more than the large ones."""
    draw, stocks = np.random.default_rng(4), 60
    cap = np.repeat(np.arange(1.0, stocks + 1)[:, None], len(DAYS), 1)
    ret = draw.normal(0, 0.01, (stocks, len(DAYS))) + np.where(np.arange(stocks) < 20, 1e-3, 0)[:, None]
    close = 10 * np.exp(np.cumsum(ret, 1))
    x = {"close": close, "market_cap": cap, "universe": np.ones_like(cap, bool), "limit_up": np.zeros_like(cap), "amount": np.ones_like(cap)}
    return Prices(x=x, sessions=DAYS)


def test_a_list_is_bought_a_session_later_and_kept_until_the_next_purchase():
    assert after.periods([10, 15, 20], 40) == [(10, 11, 16), (15, 16, 21), (20, 21, 39)]
    assert after.periods([10, 15, 38], 40) == [(10, 11, 16), (15, 16, 39)]                # the last one is bought at the last close: it earns nothing


def test_what_a_yuan_became_by_hand():
    close = np.array([[1, 2, 3, np.nan], [4, np.nan, np.nan, np.nan], [9, 9, 9, 9.0]])
    np.testing.assert_allclose(after.worth(close, np.array([0, 1]), 1, 3), [[1, 1.5, 1.5], [1, 1, 1]])
    with pytest.raises(ValueError, match="no price"):
        after.worth(close, np.array([1]), 3, 3)


def test_the_returns_of_a_style_by_hand(market):
    days, cap = np.arange(20, 690, 5), market["market_cap"]
    values = {"small size": cap[:, days].copy(), "value": cap[:, days].copy()}
    values["value"][:10] = np.nan                                                        # ten without a value: fifths of fifty
    market.x["universe"][55:] = False
    got = after.style_returns(market, days, values)
    assert got.index.equals(DAYS[22:]) and list(got) == ["small size", "value"]
    close = market["close"]

    def fifth(at, day):                          # held since the close of session 26, seen on session 29
        return close[at, day].__truediv__(close[at, 26]).mean() / close[at, day - 1].__truediv__(close[at, 26]).mean() - 1

    assert got["small size"].iloc[29 - 22] == pytest.approx(fifth(slice(0, 11), 29) - fifth(slice(44, 55), 29))
    assert got["value"].iloc[29 - 22] == pytest.approx(fifth(slice(46, 55), 29) - fifth(slice(10, 19), 29))
    assert got["small size"].mean() * 252 == pytest.approx(0.25, abs=0.12)
    values["value"][:] = np.nan
    with pytest.raises(ValueError, match="no values"):
        after.style_returns(market, days, values)


def test_the_styles_and_what_is_left_add_up(monkeypatch):
    draw = np.random.default_rng(1)
    styles = pd.DataFrame(draw.normal(2.5e-3, 5e-3, (690, 5)), DAYS[10:], list(after.STYLES))
    own = pd.Series(draw.normal(0, 1e-3, 700), DAYS) + 2e-4
    excess = own + 0.4 * styles["value"].reindex(DAYS).fillna(0) - 0.2 * styles["reversal"].reindex(DAYS).fillna(0)
    given, interval = [], result.interval
    monkeypatch.setattr(result, "interval", lambda daily: given.append(daily) or interval(daily))
    got = after.on_styles(excess, styles)
    slopes = {name: one["slope"] for name, one in got["styles"].items()}
    assert slopes["value"]["estimate"] == pytest.approx(0.4, abs=0.05) and slopes["reversal"]["estimate"] == pytest.approx(-0.2, abs=0.03) and abs(slopes["small size"]["estimate"]) < 0.05
    assert all(one["low"] < one["estimate"] < one["high"] and one["high"] - one["low"] < 0.06 for one in slopes.values())
    left = got["left without the styles, pp a year"]
    assert left["low"] < 5.04 < left["high"] and got["share of the variance explained"] > 0.7
    assert left["estimate"] + sum(one["explains, pp a year"] for one in got["styles"].values()) == pytest.approx(result.interval(excess)["estimate"])
    x = np.column_stack([np.ones(700), styles.reindex(DAYS).fillna(0)])
    np.testing.assert_allclose([left["estimate"] / 25_200, *(one["estimate"] for one in slopes.values())], np.linalg.lstsq(x, excess, rcond=None)[0])
    # the error of the slopes is in the interval of what is left: White's formula for the intercept, on days that do not depend on each other
    rest, turn = excess - x @ np.linalg.lstsq(x, excess, rcond=None)[0], np.linalg.inv(x.T @ x)
    white = np.sqrt((turn @ (x.T * rest.to_numpy() ** 2 @ x) @ turn)[0, 0]) * 25_200
    assert np.sqrt(((given[0] - given[0].mean()) ** 2).sum()) / 700 * 25_200 == pytest.approx(white) and left["standard_error"] == pytest.approx(white, rel=0.25)
    assert white > 1.25 * rest.std() / 700 ** 0.5 * 25_200                               # what it would be without the error of the slopes


@pytest.mark.parametrize("wrong", ["a gap", "another day"])
def test_days_that_do_not_fit_stop_it(wrong):
    styles = pd.DataFrame(np.random.default_rng(1).normal(size=(700, 5)), DAYS, list(after.STYLES))
    styles = styles.drop(DAYS[50]) if wrong == "a gap" else styles
    with pytest.raises(ValueError, match="a style has"):
        after.on_styles(pd.Series(0.001, DAYS if wrong == "a gap" else DAYS[:-1]), styles)


def test_the_thirds_add_up_and_name_the_right_one(market):
    days = np.arange(20, 690, 5)
    small_only = {int(t): np.arange(0, 20) for t in days}                               # the whole small third: nothing is chosen, all is weight
    close = market["close"]

    def excess_of(book, cost):
        parts = []
        for t, bought, last in after.periods(list(book), len(DAYS)):
            one, all_ = (after.worth(close, at, bought, last).mean(0) for at in (book[t], np.arange(60)))
            parts.append(pd.Series(one[1:] / one[:-1] - all_[1:] / all_[:-1] - cost, DAYS[bought + 1:last + 1]))
        return pd.concat(parts).reindex(DAYS).fillna(0.0)

    excess = excess_of(small_only, 1e-4)
    got = after.by_size(market, small_only, excess)
    parts = {name: one["estimate"] for name, one in got["parts, pp a year"].items()}
    assert all(abs(parts[f"chosen among the {name} third"]) < 1e-9 for name in after.SIZES) and parts["weights of the three thirds"] > 8
    assert parts["costs and all else"] == pytest.approx(-1e-4 * 678 / 700 * 25_200) and sum(parts.values()) == pytest.approx(excess.mean() * 25_200)
    assert got["mean share of the book"] == pytest.approx({"small": 1, "middle": 0, "large": 0})

    ends = {t: close[:, min(t + 6, len(DAYS) - 1)] / close[:, t + 1] for t in small_only}
    best = {t: np.concatenate([np.arange(0, 20), np.arange(20, 40), 40 + np.sort(np.argsort(ends[t][40:])[-10:])]) for t in small_only}      # it knows the winners among the large
    got = after.by_size(market, best, excess_of(best, 0))
    parts = {name: one["estimate"] for name, one in got["parts, pp a year"].items()}
    # the better half of normal numbers lies 0.8 of their spread, here 2.2 per cent in five days, above the mean
    assert parts["chosen among the large third"] == pytest.approx(0.2 * 0.8 * 2.2 * 50.4, abs=2) and abs(parts["chosen among the small third"]) < 1e-9 and abs(parts["costs and all else"]) < 1e-9
    assert got["mean share of the book"]["large"] == pytest.approx(0.2, abs=0.01)
    years = got["parts by year, pp of that year"]
    assert set(years) == {2019, 2020, 2021} and all(sum(v for k, v in one.items() if k != "net excess") == pytest.approx(one["net excess"]) for one in years.values())
    assert sum(one["net excess"] for one in years.values()) == pytest.approx(excess_of(best, 0).sum() * 100)
    market.x["universe"][3] = False
    with pytest.raises(ValueError, match="not eligible"):
        after.by_size(market, small_only, excess)
