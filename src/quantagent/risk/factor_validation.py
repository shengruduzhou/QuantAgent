"""Out-of-sample validation of the factor risk model (pre-registration ENG_RISK33).

Everything here scores variance forecasts made at the close of ``t`` against the
buy-and-hold return over ``(t, t + h]``. Nothing in this module estimates an expected return.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from quantagent.quant_math.performance import (
    _politis_romano_block_length, _stationary_bootstrap_indices)
from quantagent.risk.factor_estimation import HORIZONS, ModelRun
from quantagent.risk.factor_exposures import (
    IPO_SKIP, STYLES, WINDOW, ExposureBuilder, halflife_weights, regression_weights)
from quantagent.risk.factor_inputs import RiskInputs

SEED = 33
FAMILIES = ("RND", "STYLE_LO", "STYLE_LS", "EW", "CW", "ACT")
MODELS = ("MODEL", "SI", "LW", "HS")
PEER = "C1"
MV_POOL = 500
N_RANDOM, RANDOM_SIZES = 50, (50, 300)


# -- covariance baselines ---------------------------------------------------------------
@dataclass(frozen=True)
class LedoitWolf:
    """Ledoit & Wolf (2004) shrinkage held as returns, so no N x N matrix is needed."""

    demeaned: np.ndarray      # (T, N)
    shrinkage: float
    mu: float

    @classmethod
    def fit(cls, returns: np.ndarray) -> "LedoitWolf":
        x = returns.astype(np.float64) - returns.mean(axis=0, dtype=np.float64)
        n_obs, n = x.shape
        gram = x @ x.T
        row = np.diag(gram)
        trace = row.sum() / n_obs
        mu = trace / n
        squared = (gram ** 2).sum() / n_obs ** 2                 # ||S||_F^2
        noise = ((row ** 2).sum() / n_obs - squared) / (n * n_obs)
        distance = (squared - 2 * mu * trace + n * mu ** 2) / n
        noise = min(noise, distance)
        return cls(x, float(noise / distance) if noise > 0 else 0.0, float(mu))

    def variance(self, weights: np.ndarray) -> np.ndarray:
        """Portfolio variances for ``(P, N)`` weights."""
        sample = ((self.demeaned @ weights.T) ** 2).mean(axis=0)
        return (1 - self.shrinkage) * sample + self.shrinkage * self.mu * (weights ** 2).sum(axis=1)

    def matrix(self) -> np.ndarray:
        n_obs, n = self.demeaned.shape
        sample = self.demeaned.T @ self.demeaned / n_obs
        return (1 - self.shrinkage) * sample + self.shrinkage * self.mu * np.eye(n)


def minimum_variance(cov: np.ndarray, *, long_only: bool) -> np.ndarray:
    """Fully invested minimum-variance weights.

    The long-only problem is solved exactly as non-negative least squares: the minimiser of
    ``w'Vw + (1'w - 1)^2`` over ``w >= 0`` is a rescaling of the constrained solution.
    """
    scale = np.trace(cov) / len(cov)
    root = np.linalg.cholesky(cov / scale)
    if long_only:
        target = np.zeros(len(cov) + 1)
        target[-1] = 1.0
        w, _ = nnls(np.vstack([root.T, np.ones(len(cov))]), target, maxiter=30 * len(cov))
    else:
        half = np.linalg.solve(root, np.ones(len(cov)))
        w = np.linalg.solve(root.T, half)
    return w / w.sum()


# -- test portfolios --------------------------------------------------------------------
def build_portfolios(styles: np.ndarray, float_cap: np.ndarray, rng: np.random.Generator,
                     ) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Pre-registered portfolios over one date's eligible names: ``(P, n)`` weights and labels."""
    n = len(float_cap)
    rows, labels = [], []
    for size in RANDOM_SIZES:
        for i in range(N_RANDOM):
            held = min(size, n)        # amendment A2: crash days leave < 300 unlocked names
            w = np.zeros(n)
            w[rng.choice(n, held, replace=False)] = 1.0 / held
            rows.append(w)
            labels.append(("RND", f"{size}_{i}"))
    fifth = n // 5
    for k, style in enumerate(STYLES):
        order = np.argsort(styles[:, k], kind="stable")
        low, high = np.zeros(n), np.zeros(n)
        low[order[:fifth]], high[order[-fifth:]] = 1.0 / fifth, 1.0 / fifth
        rows += [high, low, high - low]
        labels += [("STYLE_LO", f"{style}_hi"), ("STYLE_LO", f"{style}_lo"), ("STYLE_LS", style)]
    equal, cap = np.full(n, 1.0 / n), float_cap / float_cap.sum()
    rows += [equal, cap, equal - cap]
    labels += [("EW", "EW"), ("CW", "CW"), ("ACT", "EW-CW")]
    return np.array(rows), labels


def portfolio_hash(symbols: pd.Index, weights: np.ndarray) -> str:
    """Identity of one date's test portfolios: which names, with which weights."""
    digest = hashlib.sha256("|".join(symbols).encode())
    digest.update(np.ascontiguousarray(weights, dtype=np.float64).tobytes())
    return digest.hexdigest()


@dataclass
class HorizonScores:
    """Realised returns and forecasts per date for one horizon."""

    horizon: int
    dates: pd.DatetimeIndex
    labels: list[tuple[str, str]]
    realised: np.ndarray                  # (D, P)
    variance: dict[str, np.ndarray]       # model -> (D, P)
    mv_realised: dict[str, np.ndarray]    # "LO:MODEL" ... -> (D,); "LO:MODEL|HS" = HS forecast of it
    mv_variance: dict[str, np.ndarray]
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def columns(self, family: str) -> np.ndarray:
        return np.array([i for i, (f, _) in enumerate(self.labels) if f == family])


def score_horizon(inputs: RiskInputs, builder: ExposureBuilder, model: ModelRun, single: ModelRun,
                  horizon: int, start: str, *, include_locked: bool = False,
                  optimise: bool = True, progress: bool = False, phase: int = 0,
                  peer: ModelRun | None = None) -> HorizonScores:
    """Form, forecast and realise every test portfolio on non-overlapping windows.

    ``peer`` (configuration C1) forecasts exactly the portfolios formed from ``model``'s names,
    so the two can be compared pairwise. ``phase`` shifts the first window by that many sessions.
    """
    h = HORIZONS.index(horizon)
    first = int(inputs.dates.searchsorted(pd.Timestamp(start)))
    rows = np.arange(first + phase, len(inputs.dates) - horizon, horizon)
    realised, dates = [], []
    variance: dict[str, list] = {m: [] for m in (*MODELS, *([PEER] if peer is not None else []))}
    mv_r: dict[str, list] = {}
    mv_v: dict[str, list] = {}
    extra: dict[str, list] = {"eligible": [], "locked_share": [], "halted_share": [], "lw_shrinkage": [],
                              "portfolio_sha256": []}
    labels: list[tuple[str, str]] = []
    unseasoned = inputs.age < IPO_SKIP
    for count, t in enumerate(rows):
        universe = model.estimation[t]
        ok = universe & np.isfinite(model.specific_vol[t, h]) & np.isfinite(single.specific_vol[t, h])
        names = np.flatnonzero(ok if include_locked else ok & ~inputs.locked[t])
        cap = inputs.float_cap[t, names].astype(np.float64)
        x = model.design(t)[names]
        s2 = model.specific_vol[t, h, names].astype(np.float64) ** 2
        beta = single.exposures[t, names, 0].astype(np.float64)
        e2 = single.specific_vol[t, h, names].astype(np.float64) ** 2
        cov, index_var = model.factor_cov[t, h], single.factor_cov[t, h, 0, 0]
        future = inputs.price[t + horizon, names] / inputs.price[t, names] - 1.0

        lo = t - WINDOW + 1
        history = np.nan_to_num(inputs.ret[lo:t + 1][:, names])
        fill = unseasoned[lo:t + 1][:, names]
        history = np.where(fill, builder.index_return[lo:t + 1, None], history)

        w, labels = build_portfolios(x[:, 1:1 + len(STYLES)], cap,
                                     np.random.default_rng([SEED, horizon, int(t)]))
        lw = LedoitWolf.fit(history)
        realised.append(w @ future)
        wx = w @ x
        variance["MODEL"].append(np.einsum("pk,kl,pl->p", wx, cov, wx) + w ** 2 @ s2)
        variance["SI"].append((w @ beta) ** 2 * index_var + w ** 2 @ e2)
        variance["LW"].append(horizon * lw.variance(w))
        own_history = horizon * halflife_weights(WINDOW, 84.0)
        variance["HS"].append(own_history @ (history @ w.T) ** 2)
        if peer is not None:
            px, ps = peer.design(t)[names], peer.specific_vol[t, h, names].astype(np.float64)
            if not (np.isfinite(px).all() and np.isfinite(ps).all()):
                raise ValueError(f"{inputs.dates[t].date()}: the peer model does not cover every name")
            pw = w @ px
            variance[PEER].append(np.einsum("pk,kl,pl->p", pw, peer.factor_cov[t, h], pw) + w ** 2 @ ps ** 2)
        extra["portfolio_sha256"].append(portfolio_hash(inputs.symbols[names], w))
        if optimise:
            pool = np.argsort(-cap, kind="stable")[:MV_POOL]
            matrices = {
                "MODEL": x[pool] @ cov @ x[pool].T + np.diag(s2[pool]),
                "SI": index_var * np.outer(beta[pool], beta[pool]) + np.diag(e2[pool]),
                "LW": horizon * LedoitWolf.fit(history[:, pool]).matrix(),
            }
            for owner, v in matrices.items():
                for kind, long_only in (("LO", True), ("LS", False)):
                    m = minimum_variance(v, long_only=long_only)
                    mv_r.setdefault(f"{kind}:{owner}", []).append(float(m @ future[pool]))
                    mv_v.setdefault(f"{kind}:{owner}", []).append(float(m @ v @ m))
                    if owner == "MODEL":
                        mv_r.setdefault(f"{kind}:MODEL|HS", []).append(float(m @ future[pool]))
                        mv_v.setdefault(f"{kind}:MODEL|HS", []).append(
                            float(own_history @ (history[:, pool] @ m) ** 2))
        dates.append(inputs.dates[t])
        extra["eligible"].append(len(names))
        extra["locked_share"].append(float((universe & inputs.locked[t]).sum() / universe.sum()))
        halted = model.exposures[t, :, 0]
        extra["halted_share"].append(float((np.isfinite(halted) & ~inputs.traded[t]).sum()
                                           / np.isfinite(halted).sum()))
        extra["lw_shrinkage"].append(lw.shrinkage)
        if progress and count % 200 == 0:
            print(f"h={horizon} {inputs.dates[t].date()} ({count}/{len(rows)})", flush=True)
    return HorizonScores(horizon, pd.DatetimeIndex(dates), labels, np.array(realised),
                         {m: np.array(v) for m, v in variance.items()},
                         {k: np.array(v) for k, v in mv_r.items()},
                         {k: np.array(v) for k, v in mv_v.items()},
                         {k: np.array(v) for k, v in extra.items()})


# -- statistics -------------------------------------------------------------------------
def bias(z: np.ndarray) -> np.ndarray:
    """Bias statistic per column: standard deviation of standardised returns."""
    return z.std(axis=0, ddof=1)


def qlike(realised: np.ndarray, variance: np.ndarray) -> np.ndarray:
    return np.log(variance) + realised ** 2 / variance


class DateBootstrap:
    """Stationary bootstrap over dates, one index set per (length, block)."""

    def __init__(self, n_boot: int = 2000, seed: int = 0) -> None:
        self.n_boot, self.seed = n_boot, seed
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def indices(self, series: np.ndarray, min_block: int) -> np.ndarray:
        key = (len(series), max(min_block, _politis_romano_block_length(series)))
        if key not in self._cache:
            rng = np.random.default_rng(self.seed)
            self._cache[key] = np.array(
                [_stationary_bootstrap_indices(key[0], key[1], rng) for _ in range(self.n_boot)])
        return self._cache[key]

    def interval(self, values: np.ndarray, statistic: Callable[[np.ndarray], float],
                 min_block: int = 1, driver: np.ndarray | None = None) -> list[float]:
        """95% interval of ``statistic(values[sample])``; ``values`` is ``(D, ...)``.

        ``driver`` is the ``(D,)`` series whose dependence sets the block length.
        """
        driver = values if driver is None else driver
        draws = [statistic(values[i]) for i in self.indices(driver, min_block)]
        return [float(q) for q in np.quantile(draws, [0.025, 0.975])]


def upper_bounds(series: dict[str, np.ndarray], min_block: int, seed: int) -> dict[str, float]:
    """Upper 95% bound of each mean under one bootstrap seed."""
    boot = DateBootstrap(seed=seed)
    return {key: boot.interval(d, np.mean, min_block)[1] for key, d in series.items()}


def cross_validated_r2(inputs: RiskInputs, model: ModelRun, single: ModelRun, start: str,
                       ) -> pd.DataFrame:
    """Daily weighted R2 on names whose returns were not used to fit that day's factor returns.

    ``MODEL`` is the full design, ``MARKET_BETA`` an intercept plus raw beta.
    """
    side = np.array([hashlib.sha256(s.encode()).digest()[0] % 2 for s in inputs.symbols])
    clean, out = inputs.clean, {}
    for t in range(int(inputs.dates.searchsorted(pd.Timestamp(start))), len(inputs.dates)):
        use = np.flatnonzero(model.estimation[t - 1] & clean[t])
        r = inputs.ret[t, use].astype(np.float64)
        w = regression_weights(inputs.float_cap[t - 1, use].astype(np.float64))
        design = {"MODEL": model.design(t - 1)[use]}
        beta = single.exposures[t - 1, use, 0].astype(np.float64)
        design["MARKET_BETA"] = np.column_stack([np.ones(len(use)), beta])
        total = w @ (r - w @ r) ** 2
        row = {}
        for name, x in design.items():
            error = 0.0
            for fold in (0, 1):
                fit, test = side[use] == fold, side[use] != fold
                root = np.sqrt(w[fit])
                # Minimum-norm solution: an industry absent from one half gets no return.
                f, *_ = np.linalg.lstsq(x[fit] * root[:, None],
                                        np.clip(r[fit], -0.30, 0.30) * root, rcond=None)
                error += w[test] @ (r[test] - x[test] @ f) ** 2
            row[name] = 1.0 - error / total
        out[inputs.dates[t]] = row
    return pd.DataFrame.from_dict(out, orient="index")


__all__ = ["DateBootstrap", "FAMILIES", "HorizonScores", "LedoitWolf", "MODELS", "PEER", "bias",
           "build_portfolios", "cross_validated_r2", "minimum_variance", "portfolio_hash", "qlike",
           "score_horizon", "upper_bounds"]
