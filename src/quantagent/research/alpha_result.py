"""ALPHA_C33: from the net asset values of the books to the verdict and the gates (sections 1 and 7 of the pre-registration).

``A`` = 252 x mean of ln(1 + strategy) - ln(1 + benchmark) by day, in percentage points a year. Nothing here knows which
formulas or stocks stand behind a book.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from quantagent.quant_math.performance import deflated_sharpe_ratio, max_drawdown, probability_of_backtest_overfitting

GOAL, LEAST = 10.0, 3.0                          # the owner's goal and smallest effect, percentage points a year
SESSIONS = 252
BLOCK, DRAWS, SEED = 21, 10_000, 20261226
PBO_PARTS = 8


def daily_log(nav: pd.Series, cash: float) -> pd.Series:
    """ln(1 + net return) of each session; the first is measured from the opening cash."""
    nav = pd.Series(nav.to_numpy(float), index=pd.DatetimeIndex(nav.index))
    if not nav.index.is_monotonic_increasing or nav.index.has_duplicates or not (nav > 0).all():
        raise ValueError("a NAV series is unordered, duplicated or not positive")
    return np.log(nav / nav.shift(1, fill_value=cash))


def difference(one: pd.Series, other: pd.Series) -> pd.Series:
    if not one.index.equals(other.index):
        raise ValueError("the two books have different sessions")
    return one - other


def interval(daily: pd.Series) -> dict[str, float]:
    """Mean of a daily series a year with its 95 % interval from a stationary bootstrap."""
    n, rng = len(daily), np.random.default_rng(SEED)
    new = rng.random((DRAWS, n)) < 1 / BLOCK
    new[:, 0] = True
    since = np.maximum.accumulate(np.where(new, np.arange(n), 0), axis=1)
    rows = (np.take_along_axis(rng.integers(0, n, (DRAWS, n)), since, axis=1) + np.arange(n) - since) % n
    means = daily.to_numpy()[rows].mean(1) * SESSIONS * 100
    low, high = np.quantile(means, [0.025, 0.975])
    return {"estimate": float(daily.mean() * SESSIONS * 100), "low": float(low), "high": float(high), "standard_error": float(means.std(ddof=1)),
            "sessions": n}


def fall(log: pd.Series) -> float:
    """Largest fall from an earlier high in per cent; the value before the first session is a high too."""
    return abs(max_drawdown(pd.Series(np.exp(np.concatenate([[0.0], log.cumsum()]))))) * 100


def yearly_growth(log: pd.Series) -> float:
    """Compound growth a year by the calendar, in per cent."""
    years = ((log.index[-1] - log.index[0]).days + 1) / 365.25
    return float(np.expm1(log.sum() / years) * 100)


def deflated(daily: pd.Series, trials: int) -> float:
    """Deflated Sharpe ratio of a daily series with the null dispersion 1 / (T - 1)."""
    sharpe = np.array([daily.mean() / daily.std(ddof=1)])
    return float(deflated_sharpe_ratio(daily, sharpe, SESSIONS, n_trials=trials, sr_variance=1 / (len(daily) - 1)))


def verdict(low: float, high: float, growth_gap: float, gates_hold: bool) -> str:
    """The first row of section 7 that fits. ``growth_gap`` is the difference of the two yearly growth rates."""
    if not np.isfinite([low, high, growth_gap]).all():
        raise ValueError("the interval or the difference of growth is not a number")
    if low > 0:
        return "GOAL REACHED IN DEVELOPMENT" if growth_gap >= GOAL and gates_hold else "EFFECTIVE"
    return "CLOSED (this configuration)" if high < LEAST else "CANNOT TELL"


def gates(strategy: pd.Series, benchmark: pd.Series, *, dear: tuple[pd.Series, pd.Series], phases: Mapping[int, pd.Series],
          trials: int, turnover: float, lists: Mapping[str, float], capital: float) -> dict[str, dict]:
    """GOVERNANCE R2 to R4 as section 7 spells them out. Every daily series is ``ln(1 + net return)``.

    ``dear``: both books at 15 bps. ``phases``: excess of the other rebalancing phases. ``lists``: largest industry and name,
    fewest names, capacity in CNY. The probability of overfitting is no gate here: see ``overfitting``.
    """
    excess = difference(strategy, benchmark)
    by_year = excess.groupby(excess.index.year).sum()
    halves = [float(part.mean() * SESSIONS * 100) for part in (excess[excess.index.year <= 2021], excess[excess.index.year >= 2022])]
    near = float(np.median([s.mean() for s in phases.values()]) / excess.mean())
    decay = 1 - yearly_growth(dear[0]) / yearly_growth(strategy)
    falls = [fall(part) for _, part in strategy.groupby(strategy.index.year)]
    dsr = deflated(excess, trials)
    dear_gap = yearly_growth(dear[0]) - yearly_growth(dear[1])

    def held(value: float, ok: bool, limit: str) -> dict:
        return {"value": value, "limit": limit, "pass": bool(np.isfinite(value) and ok)}

    return {
        "R2 deflated Sharpe ratio of the excess": held(dsr, dsr >= 0.95, f">= 0.95 at N = {trials}"),
        "R2 share of losing years": held(float((by_year < 0).mean()), (by_year < 0).mean() <= 0.4, "<= 0.40"),
        "R2 other phases, median share of the main excess": held(near, excess.mean() > 0 and near >= 0.6, ">= 0.60"),
        "R2 weaker of 2019-2021 and 2022-2025": held(min(halves), min(halves) > 0, "> 0"),
        "R3 growth lost from 8 to 15 bps": held(decay, yearly_growth(strategy) > 0 and decay <= 0.4, "<= 0.40"),
        "R3 growth above the benchmark at 15 bps": held(dear_gap, dear_gap > 0, "> 0"),
        "R3 turnover a day": held(turnover, turnover <= 0.35, "<= 0.35"),
        "R3 sessions held": held(1 / turnover, 1 / turnover >= 3, ">= 3"),
        "R4 median fall within a year, %": held(float(np.median(falls)), np.median(falls) <= 20, "<= 20"),
        "R4 worst fall within a year, %": held(float(max(falls)), max(falls) <= 30, "<= 30"),
        "R4 largest industry": held(lists["industry"], lists["industry"] <= 0.30, "<= 0.30"),
        "R4 largest name": held(lists["name"], lists["name"] <= 0.10, "<= 0.10"),
        "R4 fewest names": held(lists["names"], lists["names"] >= 10, ">= 10"),
        "R4 capacity, CNY": held(lists["capacity"], lists["capacity"] >= capital, f">= {capital:.0f}"),
    }


def overfitting(models: Mapping[str, pd.Series]) -> float:
    """Probability of overfitting (CSCV) if the best of the models were chosen by its excess. Reported only: the main model is
    named beforehand, and among models that are equally good this number is near one half whatever they earn."""
    return float(probability_of_backtest_overfitting(pd.DataFrame(dict(models)).dropna(), n_partitions=PBO_PARTS))


def describe(strategy: pd.Series, benchmark: pd.Series) -> dict:
    """What the verdict does not use: beta, alpha beside it, falls, years."""
    simple = pd.DataFrame({"strategy": np.expm1(strategy), "benchmark": np.expm1(benchmark)})
    beta = float(simple["strategy"].cov(simple["benchmark"]) / simple["benchmark"].var())
    excess = difference(strategy, benchmark)
    growth = {name: yearly_growth(s) for name, s in (("strategy", strategy), ("benchmark", benchmark))}
    return {"yearly_growth_pct": growth, "beta": beta,
            "alpha_beside_beta_pp": float((simple["strategy"] - beta * simple["benchmark"]).mean() * SESSIONS * 100),
            "tracking_error_pct": float(excess.std(ddof=1) * SESSIONS ** 0.5 * 100),
            "largest_fall_pct": {name: fall(s) for name, s in (("strategy", strategy), ("benchmark", benchmark))},
            "largest_fall_of_the_excess_pct": fall(excess),
            "by_year_pct": {int(y): {"strategy": float(np.expm1(strategy[strategy.index.year == y].sum()) * 100),
                                     "benchmark": float(np.expm1(benchmark[benchmark.index.year == y].sum()) * 100)}
                            for y in sorted(set(strategy.index.year))}}


__all__ = ["GOAL", "LEAST", "daily_log", "deflated", "describe", "difference", "fall", "gates", "interval", "overfitting", "verdict", "yearly_growth"]
