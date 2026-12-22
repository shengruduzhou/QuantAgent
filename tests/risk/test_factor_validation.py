"""Validation tooling: each statistic against an independent reference or a known truth."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.covariance import ledoit_wolf

from quantagent.risk import factor_validation as val


def test_ledoit_wolf_matches_scikit_learn():
    rng = np.random.default_rng(0)
    returns = rng.standard_normal((60, 90)) @ np.diag(np.linspace(0.5, 2, 90)) + 0.3
    expected, shrinkage = ledoit_wolf(returns)
    fitted = val.LedoitWolf.fit(returns)
    assert fitted.shrinkage == pytest.approx(shrinkage, rel=1e-10)
    np.testing.assert_allclose(fitted.matrix(), expected, rtol=1e-10, atol=1e-12)
    w = rng.normal(size=(4, 90))
    np.testing.assert_allclose(fitted.variance(w), np.einsum("pi,ij,pj->p", w, expected, w), rtol=1e-10)


def test_minimum_variance_is_optimal():
    rng = np.random.default_rng(1)
    root = rng.standard_normal((8, 8))
    cov = (root @ root.T + 0.1 * np.eye(8)) * 1e-4
    long_only = val.minimum_variance(cov, long_only=True)
    assert (long_only >= 0).all() and long_only.sum() == pytest.approx(1.0)
    best = minimize(lambda w: 1e4 * w @ cov @ w, np.full(8, 1 / 8), bounds=[(0, 1)] * 8,
                    constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, tol=1e-14)
    np.testing.assert_allclose(long_only, best.x, atol=1e-4)
    free = val.minimum_variance(cov, long_only=False)
    inverse = np.linalg.solve(cov, np.ones(8))
    np.testing.assert_allclose(free, inverse / inverse.sum(), rtol=1e-8)


def test_portfolios_have_the_registered_shape():
    rng = np.random.default_rng(2)
    styles, cap = rng.normal(size=(1000, 7)), np.exp(rng.normal(size=1000))
    w, labels = val.build_portfolios(styles, cap, np.random.default_rng(3))
    count = {family: sum(f == family for f, _ in labels) for family in val.FAMILIES}
    assert count == {"RND": 100, "STYLE_LO": 14, "STYLE_LS": 7, "EW": 1, "CW": 1, "ACT": 1}
    neutral = np.array([f in ("STYLE_LS", "ACT") for f, _ in labels])
    np.testing.assert_allclose(w.sum(axis=1), np.where(neutral, 0.0, 1.0), atol=1e-12)
    again, _ = val.build_portfolios(styles, cap, np.random.default_rng(3))
    np.testing.assert_array_equal(w, again)


def test_bias_and_qlike_identify_the_true_forecast():
    rng = np.random.default_rng(4)
    sigma = np.exp(rng.normal(-4, 0.4, 20_000))
    r = sigma * rng.standard_normal(20_000)
    assert val.bias((r / sigma)[:, None])[0] == pytest.approx(1.0, abs=0.02)
    losses = {k: val.qlike(r, (k * sigma) ** 2).mean() for k in (0.8, 1.0, 1.25)}
    assert min(losses, key=losses.get) == 1.0


def test_bootstrap_interval_covers_the_sampling_error_of_the_bias_statistic():
    z = np.random.default_rng(5).standard_normal(1500)
    low, high = val.DateBootstrap(n_boot=600).interval(z, lambda s: s.std(ddof=1), min_block=5)
    assert low < 1.0 < high
    assert (high - low) / 2 == pytest.approx(1.96 / np.sqrt(2 * 1500), rel=0.25)
