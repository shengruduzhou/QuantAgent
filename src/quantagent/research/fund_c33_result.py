"""FUND_C33: from two NAV series to the standard error of G0, the verdict and the NAV-based descriptions.

Section 5 of the pre-registration fixes every rule here. All numbers are in percentage points a year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantagent.quant_math.performance import _stationary_bootstrap_indices, deflated_sharpe_ratio, max_drawdown

DELTA = 3.0                                    # the owner's choice, confirmed 2026-12-24
MAX_SE = 1.5
BLOCK, DRAWS, SEED = 3, 10_000, 20261223
REGISTERED_N, WHOLE_LIBRARY_N = 78, 216
Z95 = float(norm.ppf(0.95))


class NavError(ValueError):
    """Two NAV series that cannot be compared. The message never quotes a value of theirs."""


def daily_returns(nav: pd.Series, cash: float) -> pd.Series:
    """Simple net returns by session; the first is measured from the opening cash."""
    nav = pd.Series(nav.to_numpy(float), index=pd.DatetimeIndex(nav.index))
    if not nav.index.is_monotonic_increasing or nav.index.has_duplicates or not (nav > 0).all():
        raise NavError("a NAV series is unordered, duplicated or not positive")
    return nav / nav.shift(1, fill_value=cash) - 1


def paired_returns(strategy: pd.Series, benchmark: pd.Series, cash: tuple[float, float], first: pd.Timestamp,
                   last: pd.Timestamp) -> pd.DataFrame:
    """Daily returns of both books without the extension's execution day ``last`` (section 3)."""
    if not strategy.index.equals(benchmark.index):
        raise NavError("the two NAV series have different dates")
    if strategy.index[0] != first or strategy.index[-1] != last:
        raise NavError("the NAV series do not run from the first to the last execution day")
    both = pd.DataFrame({"strategy": daily_returns(strategy, cash[0]), "benchmark": daily_returns(benchmark, cash[1])})
    return both.iloc[:-1]


def monthly_active(returns: pd.DataFrame, months: int) -> pd.Series:
    """``d_m``: the month's sum of ln(1 + strategy) - ln(1 + benchmark)."""
    log = np.log1p(returns)
    d = (log["strategy"] - log["benchmark"]).groupby(returns.index.to_period("M")).sum()
    if len(d) != months:
        raise NavError(f"{len(d)} months of returns, {months} expected")
    return d


def bootstrap_means(d: pd.Series) -> np.ndarray:
    """Annualised means of the registered stationary-bootstrap draws; the same draws serve G0 and the interval."""
    rng = np.random.default_rng(SEED)
    index = np.array([_stationary_bootstrap_indices(len(d), BLOCK, rng) for _ in range(DRAWS)])
    return d.to_numpy()[index].mean(axis=1) * 1200


def standard_error(d: pd.Series) -> float:
    return float(bootstrap_means(d).std(ddof=1))


def interval(d: pd.Series) -> dict:
    draws = bootstrap_means(d)
    low, high, low95, high95 = np.quantile(draws, [0.05, 0.95, 0.025, 0.975])
    return {"estimate": float(d.mean() * 1200), "L": float(low), "U": float(high), "ci95": [float(low95), float(high95)],
            "standard_error": float(draws.std(ddof=1)), "months": int(len(d))}


def verdict(low: float, high: float, b: float) -> str:
    """The three outcomes in their registered order."""
    if not np.isfinite([low, high, b]).all():
        raise ValueError("the interval or b is not a number")
    if high < DELTA:
        return "FAIL"
    if low - max(0.0, b) > 0 and high >= DELTA:
        return "PASS"
    return "CANNOT TELL"


def power(se: float, truth: float, b: float = 0.0) -> dict:
    """P(PASS) and P(FAIL) at a true excess, normal estimate with the measured standard error."""
    needed = max(max(0.0, b) + Z95 * se, DELTA - Z95 * se)
    return {"true_excess": truth, "pass": float(norm.sf((needed - truth) / se)),
            "fail": float(norm.cdf((DELTA - Z95 * se - truth) / se))}


def deflated(d: pd.Series, trials: int) -> float:
    """Section 7: DSR of ``d_m`` with the null variance 1 / (T - 1). For promotion, not for the verdict."""
    sharpe = float(d.mean() / d.std(ddof=1))
    return float(deflated_sharpe_ratio(d, np.array([sharpe]), 12, n_trials=trials, sr_variance=1 / (len(d) - 1)))


def main_result(returns: pd.DataFrame, months: int, b: float, family_n: int) -> dict:
    d = monthly_active(returns, months)
    out = interval(d)
    trials = max(REGISTERED_N, family_n)
    dsr = {f"N={n}": deflated(d, n) for n in (trials, WHOLE_LIBRARY_N)}
    return {"verdict": verdict(out["L"], out["U"], b), **out, "b": b, "delta": DELTA, "estimate_less_b": out["estimate"] - b,
            "power_at_measured_standard_error": [power(out["standard_error"], x, b) for x in (0.0, 1.6, DELTA)],
            "family_n": trials, "deflated_sharpe": dsr,
            "multiple_testing": "passed" if dsr[f"N={trials}"] >= 0.95 else "NOT passed: this result may not go past GOVERNANCE R2"}


def without(d: pd.Series, period: str) -> tuple[pd.Series, str]:
    """``d_m`` less its best calendar year, or less January and February 2024 (section 9)."""
    if period == "best_year":
        year = d.groupby(d.index.year).sum().idxmax()
        return d[d.index.year != year], str(year)
    gone = pd.PeriodIndex(["2024-01", "2024-02"], freq="M")
    return d[~d.index.isin(gone)], "2024-01, 2024-02"


def describe_returns(returns: pd.DataFrame, months: int) -> dict:
    """Section 9 from the main NAVs only: sub-sample, simple returns, beta, years."""
    d = monthly_active(returns, months)
    simple = (1 + returns).groupby(returns.index.to_period("M")).prod() - 1
    market = simple["benchmark"]
    beta = float(simple["strategy"].cov(market) / market.var())
    late = d[d.index >= pd.Period("2021-01", "M")]
    year = pd.DataFrame({"active_log_pct": 100 * d.groupby(d.index.year).sum()})
    for book in returns:
        year[f"{book}_pct"] = 100 * ((1 + returns[book]).groupby(returns.index.year).prod() - 1)
    return {"from_2021_01": interval(late), "simple_return_difference": float((simple["strategy"] - market).mean() * 1200),
            "beta_to_benchmark": beta, "beta_adjusted_alpha": float((simple["strategy"] - beta * market).mean() * 1200),
            "tracking_error": float(d.std(ddof=1) * 12 ** 0.5 * 100),
            "max_drawdown_pct": {book: 100 * max_drawdown((1 + returns[book]).cumprod()) for book in returns},
            "by_year": year.round(3).to_dict("index")}


__all__ = ["DELTA", "MAX_SE", "NavError", "bootstrap_means", "daily_returns", "deflated", "describe_returns", "interval", "main_result",
           "monthly_active", "paired_returns", "power", "standard_error", "verdict", "without"]
