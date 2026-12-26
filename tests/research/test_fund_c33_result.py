"""FUND_C33 section 5: d_m, the interval, G0's standard error, the order of the verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.quant_math.performance import _stationary_bootstrap_indices
from quantagent.research import fund_c33_result as V

FIRST, LAST = pd.Timestamp("2016-02-01"), pd.Timestamp("2025-08-29")
DAYS = pd.bdate_range(FIRST, LAST)


def navs(seed=0, active=0.0, last=0.0):
    g = np.random.default_rng(seed)
    market, extra = g.normal(3e-4, 0.01, len(DAYS)), g.normal(active, 0.002, len(DAYS))
    extra[-1] += last
    return (pd.Series(2e8 * np.exp(np.cumsum(market + extra)), DAYS), pd.Series(1e9 * np.exp(np.cumsum(market)), DAYS), extra)


def paired(s, b, **kw):
    return V.paired_returns(s, b, (2e8, 1e9), kw.get("first", FIRST), kw.get("last", LAST))


def test_monthly_active_returns_count_the_first_day_and_not_the_extension_day():
    s, b, extra = navs(last=0.5)
    d = V.monthly_active(paired(s, b), 115)
    expected = pd.Series(extra, DAYS)[:-1].groupby(DAYS[:-1].to_period("M")).sum()
    np.testing.assert_allclose(d, expected, atol=1e-12)
    assert str(d.index[0]) == "2016-02" and str(d.index[-1]) == "2025-08"
    assert d.iloc[0] == pytest.approx(extra[:21].sum())            # costs of the first execution day included


@pytest.mark.parametrize("change, message", [
    (lambda s, b: (s.drop(s.index[50]), b), "different dates"),
    (lambda s, b: (s.iloc[:-1], b.iloc[:-1]), "first to the last"),
    (lambda s, b: (s.iloc[5:], b.iloc[5:]), "first to the last"),
    (lambda s, b: (s.where(s.index != s.index[9], -1.0), b), "not positive")])
def test_wrong_series_are_refused_without_naming_a_value(change, message):
    s, b, _ = navs()
    with pytest.raises(ValueError, match=message) as error:
        paired(*change(s, b))
    assert not any(c.isdigit() for c in str(error.value))


def test_a_missing_month_is_refused():
    s, b, _ = navs()
    keep = DAYS.to_period("M") != pd.Period("2020-05")
    with pytest.raises(ValueError, match="114 months"):
        V.monthly_active(paired(s[keep], b[keep]), 115)


def test_the_interval_is_the_registered_bootstrap():
    d = pd.Series(np.random.default_rng(4).normal(0.001, 0.01, 115))
    rng = np.random.default_rng(20261223)
    means = np.array([d.to_numpy()[_stationary_bootstrap_indices(115, 3, rng)].mean() for _ in range(10_000)]) * 1200
    out = V.interval(d)
    assert [out["L"], out["U"]] == pytest.approx(list(np.quantile(means, [0.05, 0.95])))
    assert out["standard_error"] == V.standard_error(d) == pytest.approx(means.std(ddof=1))
    assert out["estimate"] == pytest.approx(12 * d.mean() * 100)


@pytest.mark.parametrize("low, high, b, expected", [
    (0.5, 2.9, 0.0, "FAIL"),                       # below 3 even though it excludes zero
    (0.5, 3.0, 0.0, "PASS"), (0.1, 4.0, 0.2, "CANNOT TELL"), (0.3, 4.0, 0.2, "PASS"),
    (0.0, 4.0, 0.0, "CANNOT TELL"), (-0.2, 4.0, -0.5, "CANNOT TELL"),     # a negative b is not added back
    (-3.0, 2.0, 0.0, "FAIL"), (-1.0, 5.0, 0.0, "CANNOT TELL")])
def test_the_three_verdicts_in_their_order(low, high, b, expected):
    assert V.verdict(low, high, b) == expected


def test_a_verdict_needs_numbers():
    with pytest.raises(ValueError):
        V.verdict(float("nan"), 4.0, 0.0)


def test_power_matches_the_numbers_of_the_text():
    assert V.power(1.2, 3.0)["pass"] == pytest.approx(0.80, abs=0.01) and V.power(1.2, 0.0)["fail"] == pytest.approx(0.80, abs=0.01)
    assert V.power(1.5, 3.0)["pass"] == pytest.approx(0.64, abs=0.01) and V.power(1.5, 0.0)["fail"] == pytest.approx(0.64, abs=0.01)
    # the table of section 6 simulates the bootstrap interval, which is slightly narrower than the normal one
    se = 3.6 / (115 / 12) ** 0.5                   # 42 / 36 at 1.6, tracking error 3.6%
    assert [V.power(se, 1.6)[k] for k in ("pass", "fail")] == pytest.approx([0.42, 0.36], abs=0.035)
    se = 2.4 / (115 / 12) ** 0.5                   # and 42 / 58 at 2.4%
    assert [V.power(se, 1.6)[k] for k in ("pass", "fail")] == pytest.approx([0.42, 0.58], abs=0.035)


def test_the_deflated_ratio_needs_about_four_standard_errors_at_78_trials_and_more_for_the_whole_library():
    noise = np.random.default_rng(1).normal(0, 1, 115)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    at = lambda z, n: V.deflated(pd.Series(0.01 * (noise + z / 115 ** 0.5)), n)  # noqa: E731
    assert at(3.7, 78) < 0.95 < at(4.5, 78) and at(4.5, V.WHOLE_LIBRARY_N) < 0.95 < at(5.0, V.WHOLE_LIBRARY_N)


def test_the_result_uses_the_larger_n_and_says_when_multiple_testing_is_not_passed():
    s, b, _ = navs(active=1e-4)
    out = V.main_result(paired(s, b), 115, b=0.1, family_n=80)
    assert out["family_n"] == 80 and V.main_result(paired(s, b), 115, 0.1, 5)["family_n"] == 78
    assert out["verdict"] == V.verdict(out["L"], out["U"], 0.1)
    assert out["multiple_testing"].startswith("NOT passed") == (out["deflated_sharpe"]["N=80"] < 0.95)


def test_removed_periods():
    s, b, _ = navs()
    d = V.monthly_active(paired(s, b), 115)
    best = d.groupby(d.index.year).sum().idxmax()
    left, year = V.without(d, "best_year")
    assert year == str(best) and best not in left.index.year and len(d) - len(left) in (8, 11, 12)
    left, _ = V.without(d, "2024")
    assert len(left) == 113 and not {"2024-01", "2024-02"} & set(left.index.astype(str))


def test_descriptions_of_the_returns():
    s, b, _ = navs(active=2e-4)
    r = paired(s, b)
    out = V.describe_returns(r, 115)
    assert out["from_2021_01"]["months"] == 56 and len(out["by_year"]) == 10
    double = r.assign(strategy=2 * r["benchmark"])
    twice = V.describe_returns(double, 115)
    assert twice["beta_to_benchmark"] == pytest.approx(2, abs=0.05) and abs(twice["beta_adjusted_alpha"]) < 0.5
    assert sum(y["active_log_pct"] for y in out["by_year"].values()) == pytest.approx(100 * V.monthly_active(r, 115).sum(), abs=0.01)
