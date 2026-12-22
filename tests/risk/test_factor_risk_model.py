"""Factor risk model on synthetic markets whose true risk is known."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import QuarantineViolation
from quantagent.data.ashare.share_capital import COLUMNS, normalise, shares_asof
from quantagent.risk import factor_estimation as est
from quantagent.risk.factor_exposures import STYLES, ExposureBuilder
from quantagent.risk.factor_inputs import (
    RiskModelInputError, assemble, industry_codes, load_inputs)
from quantagent.risk.factor_risk_model import (
    FactorRiskModel, RiskModelError, save_run, stamp_acceptance)

N_DAYS, N_NAMES = 700, 640


def _market(seed: int = 3, n_days: int = N_DAYS):
    """A one-factor-plus-size market with halts, limit flags and a late listing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    symbols = pd.Index([f"{600000 + i}.SH" if i % 2 else f"{i:06d}.SZ" for i in range(N_NAMES)])
    size = rng.normal(size=N_NAMES)
    beta = 1.0 + 0.4 * rng.normal(size=N_NAMES)
    vol = 0.015 * np.exp(0.3 * rng.normal(size=N_NAMES))
    market = 0.012 * rng.standard_normal(n_days)
    tilt = 0.005 * rng.standard_normal(n_days)
    ret = (market[:, None] * beta + tilt[:, None] * size
           + vol * rng.standard_normal((n_days, N_NAMES)))
    close = 10.0 * np.cumprod(1.0 + ret, axis=0)
    shape = close.shape
    traded = np.ones(shape, dtype=bool)
    traded[300:310, 5] = False
    shares = np.broadcast_to(np.exp(18.0 + size), shape)
    volume = shares * np.exp(rng.normal(-4.5, 0.4, shape)) * np.exp(0.5 * rng.normal(size=N_NAMES))
    listing = pd.Series(pd.Timestamp("2010-01-04"), index=symbols)
    listing.iloc[7] = dates[200]
    traded[:200, 7] = False
    raw = dict(traded=traded, locked=np.zeros(shape, dtype=bool), close=close,
               factor=np.ones(shape), volume=volume, total_shares=shares * 1.2,
               float_shares=shares, listing=listing)
    truth = dict(size=size, beta=beta, vol=vol, market=market, ret=ret)
    return dates, symbols, raw, truth


@pytest.fixture(scope="module")
def market():
    dates, symbols, raw, truth = _market()
    inputs = assemble(dates, symbols, **raw)
    builder, daily = est.all_exposures(inputs)
    return inputs, builder, daily, est.estimate(inputs, builder, daily), truth


@pytest.fixture(scope="module")
def model(market):
    return FactorRiskModel.from_run(market[3])


# -- known truth ------------------------------------------------------------------------
@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_factor_covariance_recovers_a_planted_matrix(horizon):
    rng = np.random.default_rng(0)
    true = np.array([[4.0, 1.2, 0.0], [1.2, 1.0, -0.3], [0.0, -0.3, 0.25]]) * 1e-4
    chol = np.linalg.cholesky(true)
    average = np.zeros((3, 3))
    for _ in range(200):
        state = est.FactorCovarianceState(3)
        for shock in rng.standard_normal((900, 3)):
            state.update(chol @ shock)
        average += state.forecast(horizon) / 200
    scale = np.sqrt(np.outer(np.diag(true), np.diag(true)))
    np.testing.assert_allclose(average / horizon / scale, true / scale, atol=0.05)


def test_serial_correlation_raises_the_multi_day_forecast_to_the_true_level():
    rng = np.random.default_rng(1)
    phi, ratio = 0.3, []
    for _ in range(40):
        state, f = est.FactorCovarianceState(1), np.zeros(1)
        for shock in rng.standard_normal(900):
            f = phi * f + 0.01 * shock
            state.update(f)
        ratio.append(state.forecast(5)[0, 0] / state.forecast(1)[0, 0])
    lags = np.arange(1, 5)
    truth = 5.0 + 2.0 * np.sum((5 - lags) * phi ** lags)
    assert np.mean(ratio) == pytest.approx(truth, rel=0.06)
    assert truth > 1.5 * 5


def test_regime_multiplier_reacts_to_a_volatility_jump():
    rng = np.random.default_rng(2)
    state = est.FactorCovarianceState(6)
    for shock in rng.standard_normal((600, 6)):
        state.update(0.01 * shock)
    assert state.regime.variance_scale == pytest.approx(1.0, abs=0.12)
    for shock in rng.standard_normal((20, 6)):
        state.update(0.03 * shock)
    assert state.regime.variance_scale > 1.8


def test_restricted_regression_is_exact_and_respects_the_constraint():
    rng = np.random.default_rng(4)
    n = 400
    group = rng.integers(0, 4, n)
    x = np.column_stack([np.ones(n), rng.normal(size=n), np.eye(4)[group]])
    cap = np.exp(rng.normal(size=n))
    held = np.array([cap[group == g].sum() for g in range(4)])
    free = np.array([0.01, -0.002, 0.003, 0.001, -0.004])
    truth = est.industry_restriction(2, held) @ free
    assert held @ truth[2:] == pytest.approx(0.0, abs=1e-15)
    got = est.factor_returns(x @ truth, x, cap / cap.sum(), est.industry_restriction(2, held))
    np.testing.assert_allclose(got, truth, atol=1e-14)
    with pytest.raises(RiskModelInputError, match="singular"):
        est.factor_returns(x @ truth, x, cap / cap.sum())


def test_specific_volatility_recovers_the_planted_level(market, model):
    inputs, _, _, _, truth = market
    s = model.specific_volatility(inputs.dates[-1])
    planted = pd.Series(truth["vol"], index=inputs.symbols).reindex(s.index)
    assert np.median(s / planted) == pytest.approx(1.0, abs=0.05)
    assert np.corrcoef(np.log(s), np.log(planted))[0, 1] > 0.9


def test_portfolio_variance_forecast_matches_the_generating_process(market, model):
    inputs, _, _, run, truth = market
    rng = np.random.default_rng(5)
    held = inputs.symbols[run.estimation[-1]]
    ratios = []
    for _ in range(20):
        names = rng.choice(held, 60, replace=False)
        w = pd.Series(1 / 60, index=names)
        j = inputs.symbols.get_indexer(names)
        true = ((truth["beta"][j].mean() * 0.012) ** 2 + (truth["size"][j].mean() * 0.005) ** 2
                + (truth["vol"][j] ** 2).sum() / 60 ** 2)
        ratios.append(model.decompose(w, inputs.dates[-1]).total_variance / true)
    # The market variance is one realised path: its EWMA has a standard error near 13%.
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.30)


# -- additivity and API -----------------------------------------------------------------
def test_decomposition_is_exactly_additive(market, model):
    inputs, _, _, run, _ = market
    names = inputs.symbols[run.estimation[-1]]
    w = pd.Series(np.random.default_rng(6).normal(size=len(names)), index=names)
    for horizon in est.HORIZONS:
        d = model.decompose(w, inputs.dates[-1], horizon)
        x = model.exposures(inputs.dates[-1]).loc[names].to_numpy()
        f = model.covariance(inputs.dates[-1], horizon).to_numpy()
        s = model.specific_volatility(inputs.dates[-1], horizon).loc[names].to_numpy()
        full = x @ f @ x.T + np.diag(s ** 2)
        assert d.total_variance == pytest.approx(w.to_numpy() @ full @ w.to_numpy(), rel=1e-10)
        assert d.factor_variance + d.specific_variance == d.total_variance
        assert d.by_factor.sum() == pytest.approx(d.factor_variance, rel=1e-10)
        assert d.by_name.sum() == pytest.approx(d.total_variance, rel=1e-10)
        assert np.linalg.eigvalsh(f).min() > 0


def test_tracking_error_is_the_risk_of_the_active_weights(market, model):
    inputs, _, _, run, _ = market
    date, names = inputs.dates[-1], inputs.symbols[run.estimation[-1]]
    a, b = pd.Series(1 / 50, index=names[:50]), pd.Series(1 / 80, index=names[20:100])
    te = model.tracking_error(a, b, date, annualise=False)
    assert te ** 2 == pytest.approx(
        model.decompose(a.sub(b, fill_value=0.0), date).total_variance, rel=1e-12)
    assert model.tracking_error(a, a, date) == 0.0
    assert model.tracking_error(a, b, date) == pytest.approx(te * np.sqrt(252))


def test_queries_fail_closed(market, model):
    inputs, _, _, run, _ = market
    date, names = inputs.dates[-1], inputs.symbols[run.estimation[-1]]
    good = pd.Series(0.02, index=names[:50])
    with pytest.raises(RiskModelError, match="not a session"):
        model.decompose(good, "2030-01-05")
    with pytest.raises(RiskModelError, match="insufficient history"):
        model.covariance(inputs.dates[200])
    with pytest.raises(RiskModelError, match="no exposures"):
        model.exposures(inputs.dates[10])
    with pytest.raises(RiskModelError, match="horizon"):
        model.decompose(good, date, 10)
    with pytest.raises(RiskModelError, match="missing or infinite"):
        model.decompose(good.where(good.index != names[0]), date)
    with pytest.raises(RiskModelError, match="missing or infinite"):
        model.tracking_error(good.where(good.index != names[0]), good, date)
    with pytest.raises(RiskModelError, match="duplicate"):
        model.decompose(pd.concat([good, good]), date)
    held = pd.concat([good, pd.Series({"999999.SH": 0.01})])
    with pytest.raises(RiskModelError, match="999999.SH"):
        model.decompose(held, date)
    assert list(model.decompose(held, date, max_uncovered=0.01).uncovered.index) == ["999999.SH"]


# -- causality and price treatment ------------------------------------------------------
def test_truncating_the_future_changes_no_past_estimate(market):
    inputs, _, _, run, _ = market
    cut = 520
    past = inputs.truncate(inputs.dates[cut - 1])
    again = est.estimate(past, *est.all_exposures(past))
    for name in ("exposures", "estimation", "factor_return", "factor_cov", "specific_vol"):
        np.testing.assert_array_equal(getattr(again, name), getattr(run, name)[:cut], err_msg=name)
    assert np.isfinite(again.factor_cov[-1]).all()


def test_future_prices_do_not_reach_an_exposure():
    dates, symbols, raw, _ = _market(n_days=330)
    base = ExposureBuilder(assemble(dates, symbols, **raw)).at(300)
    raw["close"][301:] *= 3.0
    raw["volume"] = raw["volume"].copy()
    raw["volume"][301:] *= 9.0
    changed = ExposureBuilder(assemble(dates, symbols, **raw)).at(300)
    np.testing.assert_array_equal(base.styles, changed.styles)


def test_halted_sessions_are_missing_and_the_resumption_return_is_not_a_daily_return(market):
    inputs, _, _, run, truth = market
    assert np.isnan(inputs.ret[300:310, 5]).all()
    assert inputs.gap[310, 5] == 11 and not inputs.clean[310, 5]
    assert inputs.ret[310, 5] == pytest.approx(np.prod(1 + truth["ret"][300:311, 5]) - 1, rel=1e-4)
    assert (inputs.price[300:310, 5] == inputs.price[299, 5]).all()
    assert not run.estimation[305, 5]


def test_new_listing_is_uncovered_until_it_has_history(market):
    inputs, _, daily, _, _ = market
    first = next(t for t in range(200, N_DAYS) if daily[t] is not None and daily[t].covered[7])
    assert first >= 200 + 20 + 126 - 1


def test_exposures_are_standardised_and_size_is_size(market):
    inputs, _, daily, _, truth = market
    day = daily[-1]
    use = day.estimation
    cap = inputs.float_cap[-1][use].astype(float)
    x = day.styles[use]
    np.testing.assert_allclose(cap @ x / cap.sum(), 0.0, atol=0.03)
    np.testing.assert_allclose(x.std(axis=0), 1.0, atol=0.08)  # the final +-3 clip trims a little
    log_cap = np.log(inputs.total_cap[-1][use].astype(float))
    assert np.corrcoef(x[:, STYLES.index("SIZE")], log_cap)[0, 1] > 0.98
    assert np.corrcoef(x[:, STYLES.index("BETA")], truth["beta"][use])[0, 1] > 0.8  # the cap-weighted index also carries size


def test_too_small_a_universe_is_an_error(market):
    inputs = market[0]
    traded = inputs.traded.copy()
    traded[-1, 100:] = False
    with pytest.raises(RiskModelInputError, match="estimation"):
        ExposureBuilder(replace(inputs, traded=traded)).at(N_DAYS - 1)


# -- dated industries (configuration C2) ------------------------------------------------
def test_dated_industries_enter_the_model_and_are_recovered(market):
    inputs, builder, daily, plain, _ = market
    rng = np.random.default_rng(8)
    codes = np.broadcast_to(np.arange(N_NAMES) % 4, inputs.price.shape).astype(np.int16).copy()
    codes[:, 11] = -1
    shocks = 0.01 * rng.standard_normal((N_DAYS, 4))
    moved = replace(inputs, ret=(inputs.ret + shocks[np.arange(N_DAYS)[:, None], codes]).astype(np.float32))
    run = est.estimate(moved, builder, daily, industry=codes, industry_names=("a", "b", "c", "d"))
    assert run.factors[-4:] == ("a", "b", "c", "d")
    got = run.factor_return[-300:, -4:]
    want = shocks[-300:]
    spread = lambda a: (a[:, 0] - a[:, 1])                                       # noqa: E731
    assert np.corrcoef(spread(got), spread(want))[0, 1] > 0.98
    api = FactorRiskModel.from_run(run)
    assert inputs.symbols[11] not in api.exposures(inputs.dates[-1]).index      # no industry: uncovered
    names = inputs.symbols[run.estimation[-1]]
    in_a = names[np.arange(N_NAMES)[inputs.symbols.get_indexer(names)] % 4 == 0][:60]
    bet = pd.Series(1 / 60, index=in_a)
    assert (api.decompose(bet, inputs.dates[-1]).total_variance
            > 1.2 * FactorRiskModel.from_run(plain).decompose(bet, inputs.dates[-1]).total_variance)


def _reclassified(switch: int):
    """Three old industries become four new ones at row ``switch``; names 0-9 change on the eve."""
    names = ("SW2014:a", "SW2014:b", "SW2014:c", "SW2021:p", "SW2021:q", "SW2021:r", "SW2021:s")
    i = np.arange(N_NAMES)
    codes = np.empty((N_DAYS, N_NAMES), dtype=np.int16)
    codes[:switch], codes[switch:] = i % 3, 3 + i % 4
    detail = np.empty_like(codes, dtype=np.int32)
    detail[:switch] = np.array([110101, 220101, 330101])[i % 3] + 100 * (i % 4)
    detail[switch:] = np.array([440101, 550101, 660101, 770101])[i % 4]
    moved = codes[:switch - 1, :10]
    codes[:switch - 1, :10], detail[:switch - 1, :10] = (moved + 1) % 3, 110101 + 100 * 3
    return codes, names, detail


def test_a_reclassification_runs_as_two_chains_and_never_mixes_systems(market):
    inputs, builder, daily, *_ = market
    switch = 600
    codes, names, detail = _reclassified(switch)
    run = est.estimate(inputs, builder, daily, industry=codes, industry_names=names, industry_detail=detail)
    old, new = np.arange(8, 11), np.arange(11, 15)
    for t in (switch - 1, switch):                      # a forecast on both sides of the change
        assert np.isfinite(run.factor_cov[t]).all()
        used = np.flatnonzero(np.diag(run.factor_cov[t, 0]) > 0)[8:]
        np.testing.assert_array_equal(used, old if t < switch else new)
        design = run.design(t)
        held = design[np.isfinite(design).all(axis=1)][:, 8:]
        np.testing.assert_array_equal(held.sum(axis=1), 1.0)
        assert not held[:, (new if t < switch else old) - 8].any()
        assert np.isfinite(run.specific_vol[t, 0, run.estimation[t]]).all()
    # The new system reaches no forecast made before it came into force.
    before = est.estimate(inputs.truncate(inputs.dates[switch - 1]), ExposureBuilder(inputs), daily[:switch],
                          industry=codes[:switch], industry_names=names[:3], industry_detail=detail[:switch])
    np.testing.assert_allclose(run.factor_cov[:switch, :, :11, :11], before.factor_cov, rtol=1e-9)
    np.testing.assert_allclose(run.specific_vol[:switch], before.specific_vol, rtol=1e-5)
    mixed = codes.copy()
    mixed[switch, 3] = 0
    with pytest.raises(RiskModelInputError, match="mixes classification systems"):
        est.estimate(inputs, builder, daily, industry=mixed, industry_names=names, industry_detail=detail)


def test_backcast_uses_own_industry_then_the_most_frequent_successor():
    names = ("O:x", "O:y", "N:p", "N:q")
    #            name: 0       1       2       3       4: old code unique  5: gone at the switch
    detail = np.array([[110101, 110101, 110101, 220101, 220203, 110101],
                       [110101, 110101, 110101, 220101, 110101, 110101],
                       [330101, 330101, 440101, 440101, 440101, -1],
                       [440101, 440101, 440101, 440101, 440101, 440101]], dtype=np.int32)
    codes = np.array([[0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0], [2, 2, 3, 3, 3, -1], [3, 3, 3, 3, 3, 3]],
                     dtype=np.int16)
    out = est.backcast(codes, names, detail, 2)
    np.testing.assert_array_equal(out[1], [2, 2, 3, 3, 3, 2])       # own; name 5: tie 2-2, lowest code
    np.testing.assert_array_equal(out[0], [2, 2, 3, 3, 3, 2])       # name 4: old code 2202xx -> prefix 22
    np.testing.assert_array_equal(out[2:], codes[2:])               # row 3 is never consulted
    assert est.system_epochs(codes, names) == [("O", 0, 2), ("N", 2, 4)]


def test_an_industry_born_or_retired_inside_one_system_does_not_abort(market):
    inputs, builder, daily, *_ = market
    codes = np.broadcast_to(np.arange(N_NAMES) % 3, inputs.price.shape).astype(np.int16).copy()
    codes[450:, :60] = 3                                            # born
    codes[500:][codes[500:] == 2] = 0                               # retired
    run = est.estimate(inputs, builder, daily, industry=codes, industry_names=("a", "b", "c", "d"))
    assert np.isnan(run.factor_return[440, -1]) and np.isfinite(run.factor_return[460, -1])
    assert np.isnan(run.factor_return[-1, -2])
    assert np.isnan(run.specific_vol[600, 0, :60]).all()            # 150 returns: no forecast yet
    others = np.flatnonzero(run.estimation[600] & (codes[600] < 3))
    assert np.isfinite(run.specific_vol[600, 0, others]).all()
    api = FactorRiskModel.from_run(run)
    assert api.decompose(pd.Series(0.01, index=inputs.symbols[others[:100]]), inputs.dates[600]).volatility > 0
    with pytest.raises(RiskModelError, match="no risk forecast"):
        api.decompose(pd.Series({inputs.symbols[1]: 1.0}), inputs.dates[600])


def test_a_late_reclassification_carries_the_old_industry_until_it_is_public():
    dates = pd.bdate_range("2020-01-01", periods=10)
    rows = pd.DataFrame({
        "symbol": ["A.SZ", "A.SZ", "B.SZ", "B.SZ", "C.SZ", "C.SZ"], "industry": ["x", "y"] * 3,
        "start_date": [dates[0], dates[4], dates[0], dates[4], dates[0], dates[6]],
        "end_date": [dates[3], pd.NaT, dates[4], pd.NaT, dates[3], pd.NaT],   # B: end equals next start
        "available_at": [dates[0], dates[7], dates[0], dates[4], dates[0], dates[6]]})
    codes, _ = industry_codes(rows, dates, pd.Index(["A.SZ", "B.SZ", "C.SZ"]))
    np.testing.assert_array_equal(codes[:, 0], [0] * 7 + [1] * 3)
    np.testing.assert_array_equal(codes[:, 1], [0] * 4 + [1] * 6)
    np.testing.assert_array_equal(codes[:, 2], [0] * 4 + [-1] * 2 + [1] * 4)  # a declared gap stays a gap


def test_industry_membership_must_be_dated():
    dates = pd.bdate_range("2020-01-01", periods=10)
    symbols = pd.Index(["A.SZ", "B.SZ", "C.SZ"])
    rows = pd.DataFrame({
        "symbol": ["A.SZ", "A.SZ", "B.SZ"], "industry": ["x", "y", "y"],
        "start_date": [dates[0], dates[4], dates[0]], "end_date": [dates[3], pd.NaT, pd.NaT],
        "available_at": [dates[0], dates[4], dates[7]]})
    codes, names = industry_codes(rows, dates, symbols)
    assert names == ("x", "y")
    np.testing.assert_array_equal(codes[:, 0], [0] * 4 + [1] * 6)
    np.testing.assert_array_equal(codes[:, 1], [-1] * 7 + [1] * 3)     # known only once available
    assert (codes[:, 2] == -1).all()
    with pytest.raises(RiskModelInputError, match="look-ahead"):
        industry_codes(rows[["symbol", "industry"]], dates, symbols)
    with pytest.raises(RiskModelInputError, match="overlapping"):
        industry_codes(rows.assign(end_date=pd.NaT), dates, symbols)


# -- artifact ---------------------------------------------------------------------------
def test_artifact_round_trip_status_and_tamper_check(tmp_path, market, model):
    inputs, _, _, run, _ = market
    root = save_run(run, tmp_path / "c1", inputs={"panel": "x"}, code_commit="abc",
                    configuration="C1", trust_class="test")
    with pytest.raises(RiskModelError, match="UNVALIDATED"):
        FactorRiskModel.load(root)
    stamp_acceptance(root, passed=False, evidence={"G1": False})
    with pytest.raises(RiskModelError, match="REJECTED"):
        FactorRiskModel.load(root)
    again = FactorRiskModel.load(root, allow_unaccepted=True)
    w = pd.Series(0.02, index=inputs.symbols[run.estimation[-1]][:50])
    assert (again.decompose(w, inputs.dates[-1], 5).total_variance
            == model.decompose(w, inputs.dates[-1], 5).total_variance)
    stamp_acceptance(root, passed=True, evidence={"G1": True})
    assert FactorRiskModel.load(root).manifest["extra"]["acceptance"] == "ACCEPTED"
    with pytest.raises(FileExistsError):
        save_run(run, root, inputs={}, code_commit="", configuration="C1", trust_class="t")
    changed = np.load(root / "factor_cov.npy")
    np.save(root / "factor_cov.npy", changed * 0.5)
    with pytest.raises(RiskModelError, match="hash"):
        FactorRiskModel.load(root)
    (root / "manifest.json").write_text(json.dumps({"extra": {}}))
    with pytest.raises(RiskModelError, match="manifest"):
        FactorRiskModel.load(root)


# -- inputs -----------------------------------------------------------------------------
def test_share_records_are_used_only_once_public():
    def row(symbol, effective, notice, shares, reason="定期报告"):
        return {"SECUCODE": symbol, "END_DATE": effective, "NOTICE_DATE": notice,
                "TOTAL_SHARES": shares, "LISTED_A_SHARES": shares / 2, "CHANGE_REASON": reason}

    history = normalise([
        row("A.SZ", "2020-01-01", "2020-01-01", 100.0),
        row("A.SZ", "2020-02-01", "2020-02-10", 130.0, "增发"),     # disclosed later
        row("A.SZ", "2020-01-31", "2020-03-01", 110.0),             # stale report, filed last
        row("A.SZ", "2020-04-01", "2020-04-20", 260.0, "转增股上市"),  # split: price moves on 04-01
        row("A.SZ", "2020-05-01", None, 999.0),                     # undated disclosure
    ], "now")
    assert list(history.columns) == COLUMNS
    dates = pd.DatetimeIndex(["2019-12-31", "2020-01-02", "2020-02-05", "2020-02-10",
                              "2020-03-02", "2020-04-01", "2020-06-01"])
    got = shares_asof(history, dates, pd.Index(["A.SZ", "B.SZ"]), "total_shares")
    np.testing.assert_array_equal(got[:, 0], [np.nan, 100, 100, 130, 130, 260, 260])
    assert np.isnan(got[:, 1]).all()


def _panel(tmp_path, start):
    dates = pd.bdate_range(start, periods=3)
    frame = pd.DataFrame([
        {"symbol": s, "trade_date": d, "close": 10.0 + i, "volume": 100.0, "adjust_factor": 1.0,
         "gap_classification": "TRADED", "limit_up_status": "FALSE", "limit_down_status": "UNKNOWN"}
        for s in ("000001.SZ", "830001.BJ") for i, d in enumerate(dates)])
    history = normalise([{"SECUCODE": "000001.SZ", "END_DATE": "2015-01-01", "NOTICE_DATE": "2015-01-01",
                          "TOTAL_SHARES": 1e6, "LISTED_A_SHARES": 5e5, "CHANGE_REASON": "x"}], "now")
    master = pd.DataFrame({"symbol": ["000001.SZ"], "listing_date": [pd.Timestamp("2015-01-01")]})
    for name, table in dict(panel=frame, shares=history, master=master).items():
        table.to_parquet(tmp_path / f"{name}.parquet")
    return [tmp_path / f"{name}.parquet" for name in ("panel", "shares", "master")], dates


def test_loader_cuts_at_end_and_leaves_unknowns_missing(tmp_path):
    paths, dates = _panel(tmp_path, "2020-01-06")
    inputs = load_inputs(*paths, end=str(dates[1].date()))
    assert list(inputs.dates) == list(dates[:2])
    assert inputs.locked.all()                       # an UNKNOWN limit status is not "off limit"
    assert inputs.ret[1, 0] == pytest.approx(0.1)
    assert inputs.float_cap[1, 0] == pytest.approx(5.5e6)
    assert np.isnan(inputs.float_cap[:, 1]).all()    # no share record: missing, not zero
    assert (inputs.age[:, 1] == -1).all()            # no listing date: never seasoned
    assert list(inputs.in_estimation_market) == [True, False]


def test_loader_refuses_a_quarantined_window(tmp_path):
    paths, _ = _panel(tmp_path, "2025-10-13")
    with pytest.raises(QuarantineViolation):
        load_inputs(*paths, end="2025-12-31")
