"""The verdict and the gates of ALPHA_C33 on made-up net asset values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.quant_math.performance import _stationary_bootstrap_indices
from quantagent.research import alpha_result as ar

DAYS = pd.bdate_range("2019-01-02", "2025-08-29")


def _book(mean: float, seed: int, spread: float = 0.002) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, spread, len(DAYS)), index=DAYS)


def test_the_first_session_counts_from_the_opening_cash() -> None:
    nav = pd.Series([110.0, 99.0], index=DAYS[:2])
    assert np.expm1(ar.daily_log(nav, 100.0)).tolist() == pytest.approx([0.10, -0.10])
    for wrong in (nav[::-1], nav * 0, pd.concat([nav, nav])):
        with pytest.raises(ValueError, match="NAV"):
            ar.daily_log(wrong, 100.0)
    with pytest.raises(ValueError, match="different sessions"):
        ar.difference(nav, nav.iloc[:1])


def test_the_interval_is_the_one_of_the_stationary_bootstrap() -> None:
    daily = _book(0.0002, 1).iloc[:600]
    daily = daily + daily.shift(1, fill_value=0) + daily.shift(2, fill_value=0)       # runs of days, which short blocks would miss
    got = ar.interval(daily)
    rng = np.random.default_rng(3)
    slow = [daily.to_numpy()[_stationary_bootstrap_indices(len(daily), ar.BLOCK, rng)].mean() * 25200 for _ in range(3000)]
    assert got["estimate"] == pytest.approx(daily.mean() * 25200)
    assert got["standard_error"] == pytest.approx(np.std(slow, ddof=1), rel=0.06)
    assert (got["low"], got["high"]) == pytest.approx(tuple(np.quantile(slow, [0.025, 0.975])), abs=0.15 * got["standard_error"])
    assert got == ar.interval(daily)


def test_the_verdict_takes_the_first_row_that_fits() -> None:
    assert ar.verdict(0.1, 20, 10.0, True) == "GOAL REACHED IN DEVELOPMENT"
    assert ar.verdict(0.1, 20, 10.0, False) == ar.verdict(0.1, 20, 9.9, True) == ar.verdict(0.1, 2.9, 1, True) == "EFFECTIVE"
    assert ar.verdict(-1, 2.9, 30, True) == ar.verdict(0.0, 2.9, 30, True) == "CLOSED (this configuration)"
    assert ar.verdict(-1, 3.0, 30, True) == "CANNOT TELL"
    with pytest.raises(ValueError, match="not a number"):
        ar.verdict(float("nan"), 3, 1, True)


def test_growth_a_year_follows_the_calendar() -> None:
    log = pd.Series(np.log(1.1) / 365.25, index=pd.date_range("2019-01-01", periods=1461))
    assert ar.yearly_growth(log) == pytest.approx(10.0)


def _gates(**changes) -> dict[str, dict]:
    market = _book(0.0002, 7, 0.008)
    given = dict(dear=(market + 0.0006, market + 0.0001), phases={k: _book(0.0006, 20 + k) for k in range(1, 5)},
                 trials=400, turnover=0.05, lists={"industry": 0.2, "name": 0.004, "names": 250, "capacity": 9e7}, capital=3e7)
    strategy = market + _book(0.0008, 9)
    return ar.gates(changes.pop("strategy", strategy), market, **given | changes)


def test_a_good_book_holds_every_gate_and_each_gate_can_fail() -> None:
    assert all(g["pass"] for g in _gates().values()), {k: v for k, v in _gates().items() if not v["pass"]}
    market = _book(0.0002, 7, 0.008)
    late = pd.Series(np.where(DAYS.year <= 2021, -0.0004, 0.002), index=DAYS)
    crash = _book(0.0008, 9).where(DAYS != DAYS[400], -0.4)
    cases = {
        "R2 deflated Sharpe ratio of the excess": dict(strategy=market + _book(0.0001, 9)),
        "R2 share of losing years": dict(strategy=market + late),
        "R2 other phases, median share of the main excess": dict(phases={k: _book(0.0002, k) for k in range(1, 5)}),
        "R2 weaker of 2019-2021 and 2022-2025": dict(strategy=market + late),
        "R3 growth lost from 8 to 15 bps": dict(dear=(market + 0.0001, market)),
        "R3 growth above the benchmark at 15 bps": dict(dear=(market + 0.0006, market + 0.0007)),
        "R3 turnover a day": dict(turnover=0.36), "R3 sessions held": dict(turnover=0.36),
        "R4 median fall within a year, %": dict(strategy=(market + 0.0008) * 0 + np.where(np.arange(len(DAYS)) % 250 < 125, 0.003, -0.0025)),
        "R4 worst fall within a year, %": dict(strategy=market + crash),
        "R4 largest industry": dict(lists={"industry": 0.31, "name": 0.004, "names": 250, "capacity": 9e7}),
        "R4 largest name": dict(lists={"industry": 0.2, "name": 0.11, "names": 250, "capacity": 9e7}),
        "R4 fewest names": dict(lists={"industry": 0.2, "name": 0.004, "names": 9, "capacity": 9e7}),
        "R4 capacity, CNY": dict(lists={"industry": 0.2, "name": 0.004, "names": 250, "capacity": 2.9e7}),
    }
    assert set(cases) == set(_gates())
    for name, change in cases.items():
        assert not _gates(**change)[name]["pass"], name


def test_a_fall_starts_before_the_first_session_of_a_year() -> None:
    log = pd.Series(np.log([0.80, 1.10, 0.95]), index=DAYS[:3])
    assert ar.fall(log) == pytest.approx(20) and ar.fall(log.abs()) == 0
    strategy = pd.Series(0.0004, index=DAYS)
    strategy[strategy.index[strategy.index.year == 2022][0]] = np.log(0.69)
    market = _book(0.0002, 7, 0.008)
    worst = _gates(strategy=strategy + 0 * market)["R4 worst fall within a year, %"]
    assert worst["value"] == pytest.approx(31) and not worst["pass"]
    assert ar.describe(strategy, market)["largest_fall_pct"]["strategy"] == pytest.approx(31)


def test_overfitting_says_how_often_the_best_model_would_disappoint() -> None:
    one_is_better = {"main": _book(0.002, 0), **{str(k): _book(0.0, k) for k in range(1, 5)}}
    assert ar.overfitting(one_is_better) == 0
    assert ar.overfitting({str(k): _book(0.001, 60 + k) for k in range(5)}) > 0.25      # equally good: a coin, whatever they earn


def test_a_losing_book_passes_nothing_that_needs_a_gain() -> None:
    market = _book(0.0002, 7, 0.008)
    got = _gates(strategy=market - 0.001, phases={k: _book(-0.001, k) for k in range(1, 5)}, dear=(market - 0.0012, market))
    for name in ("R2 deflated Sharpe ratio of the excess", "R2 share of losing years", "R2 other phases, median share of the main excess",
                 "R2 weaker of 2019-2021 and 2022-2025", "R3 growth above the benchmark at 15 bps", "R3 growth lost from 8 to 15 bps"):
        assert not got[name]["pass"], name


def test_the_deflated_ratio_falls_with_the_number_of_trials() -> None:
    daily = _book(0.0002, 5)
    few, many = ar.deflated(daily, 10), ar.deflated(daily, 10_000)
    assert 0 < many < few < 1


def test_the_description_measures_beta_and_what_is_left_beside_it() -> None:
    market = _book(0.0005, 7, 0.01)
    got = ar.describe(np.log1p(1.2 * np.expm1(market) + 0.0004), market)
    assert got["beta"] == pytest.approx(1.2) and got["alpha_beside_beta_pp"] == pytest.approx(10.08)
    assert set(got["by_year_pct"]) == set(range(2019, 2026))
