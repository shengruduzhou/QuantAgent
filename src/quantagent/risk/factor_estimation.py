"""Daily estimation of factor returns, factor covariance and specific risk.

One causal pass over the sessions: the forecast stored at row ``t`` uses rows ``<= t``.
All constants are pre-registered (``ENG_RISK33_preregistration.md``) and are not options.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantagent.risk.factor_exposures import (
    STYLES, DailyExposures, ExposureBuilder, regression_weights)
from quantagent.risk.factor_inputs import RiskInputs, RiskModelInputError

HORIZONS = (1, 5, 20)
VOL_HALFLIFE, CORR_HALFLIFE, REGIME_HALFLIFE = 84.0, 504.0, 42.0
VOL_LAGS, CORR_LAGS = 5, 2
MIN_FACTOR_DAYS = 252
RETURN_CLIP = 0.30
SHRINK_Q, N_DECILES = 0.1, 10
RATIO_BOUNDS = (0.5, 2.0)
MARKET = "MARKET"


def bartlett(horizon: int, max_lag: int) -> np.ndarray:
    """Newey-West weights for lags ``1..min(horizon - 1, max_lag)``."""
    lags = min(horizon - 1, max_lag)
    return 1.0 - np.arange(1, lags + 1) / (lags + 1.0)


def factor_returns(ret: np.ndarray, x: np.ndarray, weights: np.ndarray,
                   restriction: np.ndarray | None = None) -> np.ndarray:
    """Weighted least squares ``ret ~ x f``, optionally with ``f = restriction @ g``."""
    design = x if restriction is None else x @ restriction
    root = np.sqrt(weights)
    g, _, rank, _ = np.linalg.lstsq(design * root[:, None], ret * root, rcond=None)
    if rank < design.shape[1]:
        raise RiskModelInputError(f"singular factor regression (rank {rank} < {design.shape[1]})")
    return g if restriction is None else restriction @ g


def industry_restriction(n_plain: int, industry_cap: np.ndarray) -> np.ndarray:
    """Map free parameters to factor returns whose cap-weighted industry sum is zero."""
    n_ind = len(industry_cap)
    if n_ind < 2 or not (industry_cap > 0).all():
        raise RiskModelInputError("every industry needs positive cap in the estimation universe")
    out = np.zeros((n_plain + n_ind, n_plain + n_ind - 1))
    out[:-1] = np.eye(n_plain + n_ind - 1)
    out[-1, n_plain:] = -industry_cap[:-1] / industry_cap[-1]
    return out


class RegimeMultiplier:
    """EWMA of a daily cross-sectional ratio of realised to forecast variance."""

    def __init__(self) -> None:
        self._sum = self._weight = 0.0

    def update(self, ratio: float) -> None:
        decay = 0.5 ** (1.0 / REGIME_HALFLIFE)
        self._sum = decay * self._sum + ratio
        self._weight = decay * self._weight + 1.0

    @property
    def variance_scale(self) -> float:
        return self._sum / self._weight if self._weight else 1.0


class FactorCovarianceState:
    """EWMA autocovariances at two half-lives, combined into a covariance per horizon."""

    def __init__(self, n_factors: int) -> None:
        self._vol = np.zeros((VOL_LAGS + 1, n_factors))
        self._corr = np.zeros((CORR_LAGS + 1, n_factors, n_factors))
        self._vol_n, self._corr_n = np.zeros(VOL_LAGS + 1), np.zeros(CORR_LAGS + 1)
        self._recent: deque[np.ndarray] = deque(maxlen=VOL_LAGS + 1)
        self.days = 0
        self.regime = RegimeMultiplier()

    def update(self, f: np.ndarray) -> None:
        if self.days >= MIN_FACTOR_DAYS:
            self.regime.update(float(np.mean(f * f / (self._vol[0] / self._vol_n[0]))))
        self._recent.appendleft(f)
        for total, count, halflife in ((self._vol, self._vol_n, VOL_HALFLIFE),
                                       (self._corr, self._corr_n, CORR_HALFLIFE)):
            total *= 0.5 ** (1.0 / halflife)
            count *= 0.5 ** (1.0 / halflife)
            for lag in range(min(len(count), len(self._recent))):
                past = self._recent[lag]
                total[lag] += f * past if total.ndim == 2 else np.outer(f, past)
                count[lag] += 1.0
        self.days += 1

    def forecast(self, horizon: int) -> np.ndarray:
        """Covariance of the ``horizon``-day factor return, regime adjusted, PSD."""
        gamma = self._vol / self._vol_n[:, None]
        weights = bartlett(horizon, VOL_LAGS)
        variance = gamma[0] + 2.0 * weights @ gamma[1:len(weights) + 1]
        variance = np.maximum(variance, 0.1 * gamma[0]) * horizon * self.regime.variance_scale
        cross = self._corr / self._corr_n[:, None, None]
        combined = cross[0].copy()
        for lag, w in enumerate(bartlett(horizon, CORR_LAGS), start=1):
            combined += w * (cross[lag] + cross[lag].T)
        values, vectors = np.linalg.eigh(combined)
        combined = (vectors * np.maximum(values, 1e-8 * values.max())) @ vectors.T
        scale = np.sqrt(variance / np.diag(combined))
        out = combined * np.outer(scale, scale)
        return 0.5 * (out + out.T)


class SpecificRiskState:
    """Per-name EWMA specific variance with structural blend, shrinkage and regime scaling."""

    def __init__(self, n_names: int) -> None:
        self._sum = np.zeros((VOL_LAGS + 1, n_names))
        self._n = np.zeros((VOL_LAGS + 1, n_names))
        self._recent: deque[np.ndarray] = deque(maxlen=VOL_LAGS + 1)
        self.regime = RegimeMultiplier()

    def update(self, u: np.ndarray) -> None:
        """``u``: specific returns of the session, NaN where unobserved."""
        decay = 0.5 ** (1.0 / VOL_HALFLIFE)
        self._sum *= decay
        self._n *= decay
        self._recent.appendleft(u)
        for lag, past in enumerate(self._recent):
            product = u * past
            seen = np.isfinite(product)
            self._sum[lag][seen] += product[seen]
            self._n[lag][seen] += 1.0

    def daily_volatility(self, design: np.ndarray, covered: np.ndarray, universe: np.ndarray,
                         float_cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shrunk one-day specific volatility (no regime scaling) and size decile per name."""
        with np.errstate(invalid="ignore", divide="ignore"):
            series = np.sqrt(self._sum[0] / self._n[0])
        trust = np.clip((self._n[0] - 30.0) / 60.0, 0.0, 1.0)
        fit = universe & (trust >= 1.0) & (series > 0)
        if fit.sum() < 10 * design.shape[1]:
            raise RiskModelInputError(f"only {int(fit.sum())} names to fit structural specific risk")
        w = np.sqrt(regression_weights(float_cap[fit]))
        coef, *_ = np.linalg.lstsq(design[fit] * w[:, None], np.log(series[fit]) * w, rcond=None)
        with np.errstate(invalid="ignore", over="ignore"):
            structural = np.exp(design @ coef)
        cap = float_cap[fit]
        structural *= (series[fit] @ cap) / (structural[fit] @ cap)
        sigma = np.where(trust > 0, trust * np.nan_to_num(series), 0.0) + (1.0 - trust) * structural
        sigma = np.where(covered, sigma, np.nan)

        edges = np.quantile(float_cap[universe], np.arange(1, N_DECILES) / N_DECILES)
        decile = np.searchsorted(edges, float_cap, side="right")
        out = np.full(len(sigma), np.nan)
        for d in range(N_DECILES):
            core, group = universe & (decile == d), covered & (decile == d)
            mean = sigma[core] @ float_cap[core] / float_cap[core].sum()
            distance = SHRINK_Q * np.abs(sigma[group] - mean)
            spread = np.sqrt(np.mean((sigma[core] - mean) ** 2))
            v = distance / (spread + distance)
            out[group] = v * mean + (1.0 - v) * sigma[group]
        return out, decile

    def horizon_ratio(self, horizon: int, universe: np.ndarray, decile: np.ndarray) -> np.ndarray:
        """Variance ratio to iid scaling, pooled within size decile."""
        weights = bartlett(horizon, VOL_LAGS)
        ratio = np.ones(N_DECILES)
        if len(weights):
            with np.errstate(invalid="ignore", divide="ignore"):
                gamma = self._sum[:len(weights) + 1] / self._n[:len(weights) + 1]
                rho = gamma[1:] / gamma[0]
            good = universe & np.isfinite(rho).all(axis=0) & (self._n[0] >= 30.0)
            for d in range(N_DECILES):
                members = good & (decile == d)
                if members.any():
                    ratio[d] = 1.0 + 2.0 * weights @ rho[:, members].mean(axis=1)
        return np.clip(ratio, *RATIO_BOUNDS)[decile]


@dataclass
class ModelRun:
    """Everything a forecast at any scored session needs, plus diagnostics."""

    name: str
    dates: pd.DatetimeIndex
    symbols: pd.Index
    factors: tuple[str, ...]
    exposures: np.ndarray                 # (T, N, K_plain) float32, NaN = uncovered
    industry: np.ndarray | None           # (T, N) int16 code, -1 = none
    estimation: np.ndarray                # (T, N) bool
    factor_return: np.ndarray             # (T, K)
    factor_cov: np.ndarray                # (T, H, K, K), covariance of the h-day return
    specific_vol: np.ndarray              # (T, H, N) float32, volatility of the h-day return
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    def design(self, t: int) -> np.ndarray:
        """Full ``(N, K)`` exposure matrix at row ``t``."""
        return expand(self.exposures[t], self.industry[t] if self.industry is not None else None,
                      len(self.factors))


def expand(plain: np.ndarray, industry: np.ndarray | None, n_factors: int) -> np.ndarray:
    x = plain.astype(np.float64)
    if industry is None:
        return x
    dummies = np.zeros((len(x), n_factors - x.shape[1]))
    known = industry >= 0
    dummies[known, industry[known]] = 1.0
    dummies[~known] = np.nan
    return np.hstack([x, dummies])


def all_exposures(inputs: RiskInputs) -> tuple[ExposureBuilder, list[DailyExposures | None]]:
    """Exposures for every session that has enough history (``None`` before that)."""
    builder = ExposureBuilder(inputs)
    first = next((t for t in range(len(inputs.dates)) if _universe_size(inputs, t) >= 500), None)
    if first is None:
        raise RiskModelInputError("no session has enough names with sufficient history")
    return builder, [builder.at(t) if t >= first else None for t in range(len(inputs.dates))]


def _universe_size(inputs: RiskInputs, t: int) -> int:
    from quantagent.risk.factor_exposures import IPO_SKIP, MIN_OBS, MONTH, WINDOW

    if t < MIN_OBS + MONTH:
        return 0
    lo = max(0, t - WINDOW + 1)
    seen = (inputs.clean[lo:t + 1] & (inputs.age[lo:t + 1] >= IPO_SKIP)).sum(axis=0) >= MIN_OBS
    return int((seen & inputs.traded[t] & inputs.in_estimation_market
                & (inputs.float_cap[t] > 0)).sum())


def estimate(inputs: RiskInputs, builder: ExposureBuilder, daily: list[DailyExposures | None], *,
             name: str = "style", industry: np.ndarray | None = None,
             industry_names: tuple[str, ...] = ()) -> ModelRun:
    """Run the model. ``name='single_index'`` gives the matched single-index baseline.

    ``industry`` is an optional ``(T, N)`` array of codes into ``industry_names`` that must be
    *dated* membership known at each close; names coded ``-1`` become uncovered.
    """
    n_dates, n_names = inputs.price.shape
    single = name == "single_index"
    if single and industry is not None:
        raise ValueError("the single-index baseline has no industries")
    plain = ("INDEX",) if single else (MARKET, *STYLES)
    factors = (*plain, *industry_names)
    k = len(factors)
    exposures = np.full((n_dates, n_names, len(plain)), np.nan, dtype=np.float32)
    estimation = np.zeros((n_dates, n_names), dtype=bool)
    returns = np.full((n_dates, k), np.nan)
    cov = np.full((n_dates, len(HORIZONS), k, k), np.nan)
    specific = np.full((n_dates, len(HORIZONS), n_names), np.nan, dtype=np.float32)
    diag = {key: np.full(n_dates, np.nan) for key in
            ("r2", "n_estimation", "factor_regime", "specific_regime")}
    factor_state, specific_state = FactorCovarianceState(k), SpecificRiskState(n_names)
    clean = inputs.clean
    latest = np.full((n_names, k), np.nan)          # last covered exposures per name
    pending = np.zeros(n_names)                     # factor-explained return during a halt
    previous: tuple | None = None

    for t in range(n_dates):
        day = daily[t]
        if previous is not None:
            x, universe, cap, sigma = previous
            use = universe & clean[t]
            r = inputs.ret[t].astype(np.float64)
            if single:
                f = np.array([builder.index_return[t]])
            else:
                restriction = None
                if industry is not None:
                    held = np.array([cap[use & (x[:, len(plain) + j] == 1.0)].sum()
                                     for j in range(len(industry_names))])
                    restriction = industry_restriction(len(plain), held)
                f = factor_returns(np.clip(r[use], -RETURN_CLIP, RETURN_CLIP), x[use],
                                   regression_weights(cap[use]), restriction)
            if not np.isfinite(f).all():
                raise RiskModelInputError(f"{inputs.dates[t].date()}: non-finite factor return")
            explained = latest @ f
            gap = inputs.gap[t]
            with np.errstate(invalid="ignore"):
                u = np.where(inputs.traded[t] & (gap >= 1),
                             (r - explained - pending) / np.sqrt(np.maximum(gap, 1)), np.nan)
            pending = np.where(inputs.traded[t], 0.0, pending + explained)
            w = regression_weights(cap[use])
            centred = r[use] - w @ r[use]
            diag["r2"][t] = 1.0 - w @ u[use] ** 2 / (w @ centred ** 2)
            if sigma is not None:
                share = cap[use] / cap[use].sum()
                specific_state.regime.update(float(share @ (u[use] / sigma[use]) ** 2))
            factor_state.update(f)
            specific_state.update(u)
            returns[t] = f
        if day is None:
            continue
        base = day.raw_beta[:, None] if single else np.column_stack(
            [np.where(day.covered, 1.0, np.nan), day.styles])
        codes = None if industry is None else np.where(day.covered, industry[t], -1)
        x = expand(base, codes, k)
        covered = np.isfinite(x).all(axis=1)
        x[~covered] = np.nan
        universe = day.estimation & covered
        cap = inputs.float_cap[t].astype(np.float64)
        latest = np.where(covered[:, None], x, latest)
        exposures[t] = x[:, :len(plain)]
        estimation[t] = universe
        diag["n_estimation"][t] = universe.sum()
        sigma = None
        if factor_state.days >= MIN_FACTOR_DAYS:
            design = np.column_stack([np.where(covered, 1.0, np.nan), x]) if single else x
            sigma, decile = specific_state.daily_volatility(design, covered, universe, cap)
            for h, horizon in enumerate(HORIZONS):
                cov[t, h] = factor_state.forecast(horizon)
                ratio = specific_state.horizon_ratio(horizon, universe, decile)
                specific[t, h] = sigma * np.sqrt(
                    horizon * ratio * specific_state.regime.variance_scale)
            diag["factor_regime"][t] = np.sqrt(factor_state.regime.variance_scale)
            diag["specific_regime"][t] = np.sqrt(specific_state.regime.variance_scale)
        previous = (x, universe, cap, sigma)
    return ModelRun(name, inputs.dates, inputs.symbols, factors, exposures,
                    None if industry is None else industry.astype(np.int16), estimation,
                    returns, cov, specific, diag)


__all__ = ["HORIZONS", "MARKET", "FactorCovarianceState", "ModelRun", "RegimeMultiplier",
           "SpecificRiskState", "all_exposures", "bartlett", "estimate", "expand",
           "factor_returns", "industry_restriction"]
