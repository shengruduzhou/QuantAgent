"""Style exposures for the factor risk model (CNE5-style descriptors, price/volume/size only).

Definitions and parameters are fixed by
``docs/research/preregistrations/ENG_RISK33_preregistration.md``. ``ExposureBuilder.at(t)``
reads rows ``<= t`` only, so truncating later data cannot change an exposure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantagent.risk.factor_inputs import RiskInputs, RiskModelInputError

STYLES = ("SIZE", "NLSIZE", "BETA", "MOMENTUM", "RESVOL", "LIQUIDITY", "STREV")
WINDOW, MONTH, MIN_OBS = 252, 21, 126
IPO_SKIP = 20                 # sessions after listing ignored everywhere
MIN_UNIVERSE = 500
MAD_CLIP, FINAL_CLIP = 5.0, 3.0
_SIZE, _NLSIZE, _BETA, _MOM, _RESVOL, _LIQ, _STREV = range(len(STYLES))


def halflife_weights(length: int, halflife: float) -> np.ndarray:
    """Exponential weights summing to one, newest observation last."""
    w = 0.5 ** (np.arange(length - 1, -1, -1) / halflife)
    return w / w.sum()


def regression_weights(float_cap: np.ndarray) -> np.ndarray:
    """Square root of float cap, capped at the 95th percentile, summing to one."""
    root = np.sqrt(float_cap)
    root = np.minimum(root, np.quantile(root, 0.95))
    return root / root.sum()


def standardise(x: np.ndarray, universe: np.ndarray, float_cap: np.ndarray) -> np.ndarray:
    """Clip outliers, then cap-weighted mean 0 and equal-weighted std 1 over ``universe``."""
    inside = x[universe]
    centre = np.median(inside)
    spread = 1.4826 * np.median(np.abs(inside - centre))
    if not np.isfinite(spread) or spread <= 0:
        raise RiskModelInputError("descriptor is degenerate over the estimation universe")
    x = np.clip(x, centre - MAD_CLIP * spread, centre + MAD_CLIP * spread)
    inside, cap = x[universe], float_cap[universe].astype(np.float64)
    return np.clip((x - inside @ cap / cap.sum()) / inside.std(), -FINAL_CLIP, FINAL_CLIP)


def orthogonalise(x: np.ndarray, others: list[np.ndarray], universe: np.ndarray,
                  weights: np.ndarray) -> np.ndarray:
    """Residual of ``x`` on ``others`` plus an intercept, fitted on ``universe``."""
    design = np.column_stack([np.ones(len(x)), *others])
    root = np.sqrt(weights)[:, None]
    beta, *_ = np.linalg.lstsq(design[universe] * root, x[universe] * root[:, 0], rcond=None)
    return x - design @ beta


@dataclass(frozen=True)
class DailyExposures:
    """Exposures known at one close; rows of uncovered names are NaN."""

    styles: np.ndarray        # (N, 7) float64
    raw_beta: np.ndarray      # (N,)
    covered: np.ndarray       # (N,) bool
    estimation: np.ndarray    # (N,) bool


class ExposureBuilder:
    """Descriptors over trailing windows of a :class:`RiskInputs`."""

    def __init__(self, inputs: RiskInputs) -> None:
        self.inputs = inputs
        seasoned = inputs.age >= IPO_SKIP
        clean = inputs.clean & seasoned
        self._mask = clean.astype(np.float32)
        self._ret = np.where(clean, inputs.ret, 0.0).astype(np.float32)
        # All returns, including the multi-session ones after a halt.
        moved = np.isfinite(inputs.ret) & seasoned
        self._log = np.where(moved, np.log1p(np.where(moved, inputs.ret, 0.0)), 0.0).astype(np.float64)
        self._cumlog = np.cumsum(self._log, axis=0)
        self._seasoned = seasoned
        self._turnover = np.where(seasoned, inputs.turnover, 0.0).astype(np.float32)
        self.index_return = self._index()

    def _index(self) -> np.ndarray:
        """Float-cap-weighted return of all seasoned Shanghai/Shenzhen names."""
        cap = np.vstack([np.full((1, len(self.inputs.symbols)), np.nan), self.inputs.float_cap[:-1]])
        use = (self._mask > 0) & np.isfinite(cap) & (cap > 0) & self.inputs.in_estimation_market
        weight = np.where(use, cap, 0.0)
        total = weight.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, (weight * self._ret).sum(axis=1) / total, np.nan)

    def _cumulative(self, t: int, back: int) -> np.ndarray:
        """Log return over the last ``back`` sessions (shorter at the start of the panel)."""
        return self._cumlog[t] - (self._cumlog[t - back] if t >= back else 0.0)

    def _beta(self, lo: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        r, m = self._ret[lo:t + 1], self._mask[lo:t + 1]
        w = halflife_weights(len(r), 63.0)
        index = np.nan_to_num(self.index_return[lo:t + 1])
        wi, wii = w * index, w * index * index
        s0, s1, s2 = w @ m, wi @ m, wii @ m
        y0, y1, y2 = w @ r, wi @ r, np.einsum("t,tn,tn->n", w, r, r, optimize=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = s1 / s0, y0 / s0
            vx, cov, vy = s2 / s0 - mx * mx, y1 / s0 - mx * my, y2 / s0 - my * my
            beta = cov / vx
            return beta, np.sqrt(np.maximum(vy - beta * cov, 0.0))

    def _dastd(self, lo: int, t: int) -> np.ndarray:
        r, m = self._ret[lo:t + 1], self._mask[lo:t + 1]
        w = halflife_weights(len(r), 42.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            s0 = w @ m
            mean = w @ r / s0
            return np.sqrt(np.maximum(np.einsum("t,tn,tn->n", w, r, r, optimize=True) / s0
                                      - mean * mean, 0.0))

    def _turnover_log(self, t: int, back: int) -> np.ndarray:
        lo = max(0, t - back + 1)
        sessions = self._seasoned[lo:t + 1].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(MONTH * self._turnover[lo:t + 1].sum(axis=0, dtype=np.float64) / sessions)

    def at(self, t: int) -> DailyExposures:
        """Exposures at the close of row ``t``; raises if the universe is too small."""
        inputs = self.inputs
        lo = max(0, t - WINDOW + 1)
        total_cap = inputs.total_cap[t].astype(np.float64)
        cap = inputs.float_cap[t].astype(np.float64)
        beta, hsigma = self._beta(lo, t)
        dastd = self._dastd(lo, t)
        paths = np.array([self._cumulative(t, MONTH * k) for k in range(1, 13)])
        cmra = paths.max(axis=0) - paths.min(axis=0)
        head = t - MONTH
        momentum = np.full(len(cap), np.nan)
        if head >= 0:
            window = self._log[max(0, head - WINDOW + 1):head + 1]
            momentum = halflife_weights(WINDOW, 126.0)[-len(window):] @ window
        strev = self._cumulative(t, MONTH)
        stom, stoq, stoa = (self._turnover_log(t, MONTH * k) for k in (1, 3, 12))
        with np.errstate(invalid="ignore", divide="ignore"):
            size = np.log(total_cap)

        parts = np.array([size, beta, hsigma, dastd, cmra, momentum, strev, stom, stoq, stoa])
        covered = (np.isfinite(parts).all(axis=0) & (cap > 0) & (hsigma > 0)
                   & (self._mask[lo:t + 1].sum(axis=0) >= MIN_OBS))
        universe = covered & inputs.traded[t] & inputs.in_estimation_market
        if universe.sum() < MIN_UNIVERSE:
            raise RiskModelInputError(
                f"{inputs.dates[t].date()}: only {int(universe.sum())} names in the estimation "
                f"universe (need {MIN_UNIVERSE})")

        keep = np.flatnonzero(covered)
        inside, sub_cap = universe[keep], cap[keep]
        weights = regression_weights(sub_cap[inside])

        def std(x: np.ndarray) -> np.ndarray:
            return standardise(x, inside, sub_cap)

        def orth(x: np.ndarray, *others: np.ndarray) -> np.ndarray:
            return std(orthogonalise(x, list(others), inside, weights))

        z = {name: std(values[keep]) for name, values in dict(
            size=size, beta=beta, hsigma=hsigma, dastd=dastd, cmra=cmra, mom=momentum,
            strev=strev, stom=stom, stoq=stoq, stoa=stoa).items()}
        styles = np.full((len(cap), len(STYLES)), np.nan)
        styles[keep, _SIZE] = z["size"]
        styles[keep, _NLSIZE] = orth(z["size"] ** 3, z["size"])
        styles[keep, _BETA] = z["beta"]
        styles[keep, _MOM] = z["mom"]
        styles[keep, _RESVOL] = orth(0.74 * z["dastd"] + 0.16 * z["cmra"] + 0.10 * z["hsigma"],
                                     z["beta"], z["size"])
        styles[keep, _LIQ] = orth(0.35 * z["stom"] + 0.35 * z["stoq"] + 0.30 * z["stoa"], z["size"])
        styles[keep, _STREV] = z["strev"]
        return DailyExposures(styles, np.where(covered, beta, np.nan), covered, universe)


__all__ = ["DailyExposures", "ExposureBuilder", "STYLES", "halflife_weights", "orthogonalise",
           "regression_weights", "standardise"]
