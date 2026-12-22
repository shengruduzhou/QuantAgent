"""Validation tooling: each statistic against an independent reference or a known truth."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from sklearn.covariance import ledoit_wolf

from quantagent.risk import factor_estimation as est
from quantagent.risk import factor_validation as val
from quantagent.risk.factor_inputs import assemble
from quantagent.risk.factor_risk_model import FactorRiskModel

_SPEC = importlib.util.spec_from_file_location(
    "validate_risk_model", Path(__file__).resolve().parents[2] / "scripts" / "validate_risk_model.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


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


@pytest.fixture(scope="module")
def scored():
    """C2-like model covering fewer names than its C1 peer, scored on the same portfolios."""
    from tests.risk.test_factor_risk_model import N_NAMES, _market

    dates, symbols, raw, _ = _market(seed=5, n_days=620)
    inputs = assemble(dates, symbols, **raw)
    builder, daily = est.all_exposures(inputs)
    codes = np.broadcast_to(np.arange(N_NAMES) % 3, inputs.price.shape).astype(np.int16).copy()
    codes[:, ::40] = -1
    model = est.estimate(inputs, builder, daily, industry=codes, industry_names=("a", "b", "c"))
    peer, single = est.estimate(inputs, builder, daily), est.estimate(inputs, builder, daily, name="single_index")
    start = str(dates[590].date())
    return inputs, peer, val.score_horizon(inputs, builder, model, single, 5, start, peer=peer)


def test_the_peer_model_is_scored_on_the_same_names_and_portfolios(scored):
    inputs, peer, s = scored
    t = int(inputs.dates.get_loc(s.dates[0]))
    eligible = pd.Index([x for i, x in enumerate(inputs.symbols) if i % 40 and peer.estimation[t, i]])
    assert s.extra["eligible"][0] == len(eligible) < peer.estimation[t].sum()
    column = s.columns("EW")[0]
    equal = pd.Series(1.0 / len(eligible), index=eligible)
    assert s.variance[val.PEER][0, column] == pytest.approx(
        FactorRiskModel.from_run(peer).decompose(equal, s.dates[0], 5).total_variance, rel=1e-4)


def test_minimum_variance_returns_and_membership_reach_the_report(scored, tmp_path):
    *_, s = scored
    script.save_scores(tmp_path, s)
    saved = pd.read_parquet(tmp_path / "minimum_variance_h5.parquet")
    np.testing.assert_array_equal(saved["realised|LO:MODEL"], s.mv_realised["LO:MODEL"])
    assert {"realised|LO:SI", "realised|LO:LW", "variance|LO:MODEL|HS"} <= set(saved.columns)
    assert saved["portfolio_sha256"].str.fullmatch("[0-9a-f]{64}").all() and saved["portfolio_sha256"].is_unique
    names = pd.Index(["A", "B"])
    assert val.portfolio_hash(names, np.eye(2)) != val.portfolio_hash(names[::-1], np.eye(2))


def test_c2_is_accepted_only_if_it_also_beats_c1_and_the_seed_check():
    checks = {"checks": {g: {"x": True} for g in ("G1", "G2", "G3", "G4", "G5")},
              "gates": {g: True for g in ("G1", "G2", "G3", "G4", "G5")}, "passed": True}
    better = {h: {"qlike_vs_C1": {"mean": -0.1, "ci": [-0.2, -0.01]}} for h in (1, 5)}
    stable = {h: {b: {"median": -0.01} for b in ("SI", "LW")} for h in (1, 5)}

    def passed(main=better, seeds=stable, configuration="C2", base=checks):
        return script.acceptance(copy.deepcopy(base), main, seeds, configuration)["passed"]

    assert passed() and passed({}, {}, "C1")
    assert not passed(main={**better, 5: {"qlike_vs_C1": {"mean": -0.1, "ci": [-0.2, 0.001]}}})
    assert not passed(seeds={**stable, 5: {"SI": {"median": -0.01}, "LW": {"median": 0.0055}}})
    assert not passed(base={**checks, "gates": {**checks["gates"], "G5": False}})
    with pytest.raises(KeyError):                                   # an unscored comparison is not a pass
        passed(main={1: {}, 5: {}})
    with pytest.raises(ValueError, match="no registered acceptance rule"):
        passed(configuration="C3")


def test_a_dirty_tree_cannot_stamp(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "tree_state", lambda: ("0" * 40, True))
    monkeypatch.setattr("sys.argv", ["x", "--artifact", str(tmp_path), "--report", str(tmp_path / "r"), "--stamp"])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2 and "uncommitted" in capsys.readouterr().err
