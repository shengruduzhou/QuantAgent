"""Factor risk model: the read API and its versioned artifact.

    model = FactorRiskModel.load(path)
    model.exposures(date)                      # names x factors
    model.covariance(date, horizon=1)          # factor covariance of the horizon return
    model.decompose(weights, date)             # total / common / specific risk, additive
    model.tracking_error(weights, benchmark, date)

Weights are fractions of NAV; whatever they leave uninvested is cash with no risk.
Everything fails closed: an unknown date, a date without a forecast, a non-finite weight or a
held name the model does not cover raises :class:`RiskModelError`. An artifact whose
pre-registered validation did not pass can only be opened with ``allow_unaccepted=True``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.risk.factor_estimation import HORIZONS, ModelRun, expand

SCHEMA = "ashare_factor_risk_model_v1"
ACCEPTED, REJECTED, UNVALIDATED = "ACCEPTED", "REJECTED", "UNVALIDATED"
SESSIONS_PER_YEAR = 252
_ARRAYS = ("exposures", "industry", "factor_cov", "specific_vol")


class RiskModelError(ValueError):
    """The requested risk number cannot be produced honestly."""


@dataclass(frozen=True)
class RiskDecomposition:
    """Variance of the ``horizon``-session return, split exactly.

    ``factor_variance + specific_variance == total_variance``, ``by_factor`` sums to
    ``factor_variance`` and ``by_name`` sums to ``total_variance``.
    """

    date: pd.Timestamp
    horizon: int
    total_variance: float
    factor_variance: float
    specific_variance: float
    exposure: pd.Series
    by_factor: pd.Series
    by_name: pd.Series
    uncovered: pd.Series      # weights left out, only non-empty if explicitly tolerated

    @property
    def volatility(self) -> float:
        return float(np.sqrt(self.total_variance))

    @property
    def annualised_volatility(self) -> float:
        return float(np.sqrt(self.total_variance * SESSIONS_PER_YEAR / self.horizon))


class FactorRiskModel:
    """Read-only view of a fitted model."""

    def __init__(self, dates: pd.DatetimeIndex, symbols: pd.Index, factors: tuple[str, ...],
                 exposures: np.ndarray, factor_cov: np.ndarray, specific_vol: np.ndarray,
                 industry: np.ndarray | None = None, manifest: dict[str, Any] | None = None) -> None:
        self.dates, self.symbols, self.factors = dates, symbols, tuple(factors)
        self.manifest = manifest or {}
        self._x, self._f, self._s, self._industry = exposures, factor_cov, specific_vol, industry

    @classmethod
    def from_run(cls, run: ModelRun) -> "FactorRiskModel":
        return cls(run.dates, run.symbols, run.factors, run.exposures, run.factor_cov,
                   run.specific_vol, run.industry)

    @classmethod
    def load(cls, path: str | Path, *, allow_unaccepted: bool = False) -> "FactorRiskModel":
        """Open an artifact directory after checking its status and every file hash."""
        root = Path(path)
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            extra = manifest["extra"]
            status, hashes = extra["acceptance"], manifest["content_hashes"]
        except (OSError, ValueError, KeyError) as exc:
            raise RiskModelError(f"unreadable risk model manifest in {root}: {exc}") from exc
        if extra.get("schema") != SCHEMA:
            raise RiskModelError(f"{root}: schema {extra.get('schema')!r}, expected {SCHEMA!r}")
        if status != ACCEPTED and not allow_unaccepted:
            raise RiskModelError(f"{root}: validation status is {status}; not usable by default")
        for name, digest in hashes.items():
            if hash_file(root / name) != digest:
                raise RiskModelError(f"{root / name}: missing or does not match the manifest hash")
        axes = np.load(root / "axes.npz", allow_pickle=False)
        arrays = {name: np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                  for name in _ARRAYS if f"{name}.npy" in hashes}
        return cls(pd.DatetimeIndex(axes["dates"]), pd.Index(axes["symbols"].astype(str)),
                   tuple(axes["factors"].astype(str)), manifest=manifest, **arrays)

    # -- queries ------------------------------------------------------------------------
    def _row(self, date: object) -> int:
        t = self.dates.get_indexer([pd.Timestamp(date)])[0]
        if t < 0:
            raise RiskModelError(f"{date} is not a session of this model")
        return int(t)

    @staticmethod
    def _horizon(horizon: int) -> int:
        if horizon not in HORIZONS:
            raise RiskModelError(f"horizon {horizon} not estimated; available {HORIZONS}")
        return HORIZONS.index(horizon)

    def _design(self, t: int) -> np.ndarray:
        return expand(np.asarray(self._x[t]),
                      None if self._industry is None else np.asarray(self._industry[t]),
                      len(self.factors))

    def exposures(self, date: object) -> pd.DataFrame:
        """Exposures at the close of ``date``; covered names only."""
        x = self._design(self._row(date))
        covered = np.isfinite(x).all(axis=1)
        if not covered.any():
            raise RiskModelError(f"no exposures on {date}")
        return pd.DataFrame(x[covered], index=self.symbols[covered], columns=list(self.factors))

    def covariance(self, date: object, horizon: int = 1) -> pd.DataFrame:
        """Factor covariance of the ``horizon``-session return following ``date``."""
        f = np.asarray(self._f[self._row(date), self._horizon(horizon)])
        if not np.isfinite(f).all():
            raise RiskModelError(f"no covariance forecast on {date} (insufficient history)")
        return pd.DataFrame(f, index=list(self.factors), columns=list(self.factors))

    def specific_volatility(self, date: object, horizon: int = 1) -> pd.Series:
        """Specific volatility of the ``horizon``-session return; covered names only."""
        s = np.asarray(self._s[self._row(date), self._horizon(horizon)], dtype=np.float64)
        return pd.Series(s, index=self.symbols).dropna()

    def decompose(self, weights: pd.Series, date: object, horizon: int = 1, *,
                  max_uncovered: float = 0.0) -> RiskDecomposition:
        """Exact risk decomposition of ``weights``.

        ``max_uncovered`` tolerates that much gross weight in names without a forecast (for
        example a long-suspended holding); they are listed in ``uncovered`` and carry no risk
        in the numbers, so the caller must treat the result as a lower bound.
        """
        w = pd.Series(weights, dtype=np.float64)
        w.index = w.index.astype(str)
        if w.index.has_duplicates:
            raise RiskModelError("duplicate symbols in weights")
        if not np.isfinite(w.to_numpy()).all():
            raise RiskModelError("weights contain missing or infinite values")
        w = w[w != 0.0]
        f = self.covariance(date, horizon)
        t, h = self._row(date), self._horizon(horizon)
        column = self.symbols.get_indexer(w.index)
        found = np.maximum(column, 0)
        x = self._design(t)[found]
        s = np.asarray(self._s[t, h], dtype=np.float64)[found]
        covered = (column >= 0) & np.isfinite(x).all(axis=1) & np.isfinite(s)
        uncovered = w[~covered]
        if uncovered.abs().sum() > max_uncovered:
            raise RiskModelError(
                f"{len(uncovered)} held names have no risk forecast on {date}: "
                f"{list(uncovered.index[:10])} (gross weight {uncovered.abs().sum():.4f})")
        x, s, w = x[covered], s[covered], w[covered]
        value = w.to_numpy()
        exposure = value @ x
        pull = f.to_numpy() @ exposure
        specific = value * s * s
        by_factor = exposure * pull
        by_name = value * (x @ pull + specific)
        factor_variance, specific_variance = float(by_factor.sum()), float(value @ specific)
        return RiskDecomposition(
            pd.Timestamp(date), horizon, factor_variance + specific_variance, factor_variance,
            specific_variance, pd.Series(exposure, index=f.index), pd.Series(by_factor, index=f.index),
            pd.Series(by_name, index=w.index), uncovered)

    def tracking_error(self, weights: pd.Series, benchmark: pd.Series, date: object,
                       horizon: int = 1, *, annualise: bool = True) -> float:
        """Forecast volatility of ``weights - benchmark``."""
        for name, side in (("weights", weights), ("benchmark", benchmark)):
            if pd.Index(side.index).has_duplicates:
                raise RiskModelError(f"duplicate symbols in {name}")
            if not np.isfinite(side.to_numpy(dtype=np.float64)).all():
                raise RiskModelError(f"{name} contain missing or infinite values")
        active = weights.sub(benchmark, fill_value=0.0)
        decomposition = self.decompose(active, date, horizon)
        return decomposition.annualised_volatility if annualise else decomposition.volatility


def save_run(run: ModelRun, target: str | Path, *, inputs: dict[str, str], code_commit: str,
             configuration: str, trust_class: str) -> Path:
    """Write an ``UNVALIDATED`` artifact; refuses to overwrite an existing one."""
    root = Path(target)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root / "axes.npz", dates=run.dates.to_numpy(dtype="datetime64[ns]"),
             symbols=run.symbols.to_numpy().astype("U16"), factors=np.array(run.factors))
    np.save(root / "exposures.npy", run.exposures)
    np.save(root / "factor_cov.npy", run.factor_cov)
    np.save(root / "specific_vol.npy", run.specific_vol)
    if run.industry is not None:
        np.save(root / "industry.npy", run.industry)
    table = pd.DataFrame(run.factor_return, index=run.dates, columns=list(run.factors))
    table = table.join(pd.DataFrame(run.diagnostics, index=run.dates))
    table.rename_axis("trade_date").reset_index().to_parquet(root / "factor_returns.parquet", index=False)
    files = sorted(p.name for p in root.iterdir())
    scored = np.isfinite(run.factor_cov[:, 0, 0, 0])
    DataManifest(
        dataset_name=f"risk_model_v1/{configuration}", vendor="quantagent", fetch_time=utc_now_iso(),
        start_date=str(run.dates[0].date()), end_date=str(run.dates[-1].date()),
        symbols=tuple(run.symbols), raw_paths=tuple(inputs),
        output_paths=tuple(str(root / name) for name in files), row_count=int(run.estimation.sum()),
        column_count=len(run.factors), content_hashes={n: hash_file(root / n) for n in files},
        quality_status="unvalidated",
        extra={"schema": SCHEMA, "acceptance": UNVALIDATED, "configuration": configuration,
               "preregistration": "docs/research/preregistrations/ENG_RISK33_preregistration.md",
               "input_sha256": inputs, "code_commit": code_commit, "trust_class": trust_class,
               "horizons": list(HORIZONS), "factors": list(run.factors),
               "first_forecast": str(run.dates[scored][0].date()) if scored.any() else None},
    ).write(root / "manifest.json")
    return root


def stamp_acceptance(path: str | Path, *, passed: bool, evidence: dict[str, Any]) -> None:
    """Record the verdict of the pre-registered validation in the manifest."""
    target = Path(path) / "manifest.json"
    manifest = json.loads(target.read_text(encoding="utf-8"))
    manifest["extra"]["acceptance"] = ACCEPTED if passed else REJECTED
    manifest["extra"]["validation"] = evidence
    manifest["quality_status"] = "ok" if passed else "rejected"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, default=str),
                      encoding="utf-8")


__all__ = ["ACCEPTED", "FactorRiskModel", "REJECTED", "RiskDecomposition", "RiskModelError",
           "SCHEMA", "UNVALIDATED", "save_run", "stamp_acceptance"]
