"""Horizon classes (short 1-5d, mid 5-30d, long 30-120d) and the helper that
blends per-class predictions into one score per (date, symbol).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import pandas as pd


class HorizonClass(str, Enum):
    SHORT = "short_5d"
    MID = "mid_5d_30d"
    LONG = "long_30d_120d"


# ---------------------------------------------------------------------------
# Feature whitelists per class
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Bundle preparation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Inference ensemble
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HorizonEnsembleWeights:
    """Blend weights for the three horizon classes.

    Defaults bias mid-horizon slightly higher (the v8 spec
    consistently describes the medium term as the most actionable
    band). Long horizon gets the smallest weight not because it is
    less important but because its forecast is the noisiest in any
    single-period blend.
    """

    short: float = 0.30
    mid: float = 0.45
    long: float = 0.25

    def as_dict(self) -> dict[str, float]:
        return {
            HorizonClass.SHORT.value: float(self.short),
            HorizonClass.MID.value: float(self.mid),
            HorizonClass.LONG.value: float(self.long),
        }


def ensemble_horizon_predictions(
    predictions_by_class: Mapping[HorizonClass | str, pd.DataFrame],
    *,
    weights: HorizonEnsembleWeights | None = None,
    score_column: str = "alpha_score",
    key_columns: tuple[str, ...] = ("trade_date", "symbol"),
) -> pd.DataFrame:
    """Blend per-class prediction frames into a single composite score.

    Each input frame must have the ``key_columns`` plus the
    ``score_column``. Missing rows in any class are imputed as 0
    (the class abstains). The output also surfaces the per-class
    contribution for audit.
    """
    w = weights or HorizonEnsembleWeights()
    norm: dict[HorizonClass, pd.DataFrame] = {}
    for k, frame in predictions_by_class.items():
        cls = HorizonClass(k) if not isinstance(k, HorizonClass) else k
        if frame is None or frame.empty:
            continue
        missing = set(key_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"prediction frame for {cls.value} missing keys {missing}")
        if score_column not in frame.columns:
            raise ValueError(
                f"prediction frame for {cls.value} missing score column '{score_column}'"
            )
        f = frame[[*key_columns, score_column]].copy()
        f = f.rename(columns={score_column: f"{cls.value}_score"})
        norm[cls] = f
    if not norm:
        return pd.DataFrame(columns=[*key_columns, "composite_score"])
    # outer-join everything on the keys
    merged: pd.DataFrame | None = None
    for cls, frame in norm.items():
        merged = frame if merged is None else merged.merge(frame, on=list(key_columns), how="outer")
    assert merged is not None
    score_cols = [f"{cls.value}_score" for cls in norm]
    for col in score_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    wmap = {
        f"{HorizonClass.SHORT.value}_score": w.short,
        f"{HorizonClass.MID.value}_score": w.mid,
        f"{HorizonClass.LONG.value}_score": w.long,
    }
    merged["composite_score"] = sum(
        merged[col] * wmap.get(col, 0.0) for col in score_cols
    )
    keep = [*key_columns, "composite_score", *score_cols]
    return merged[keep].sort_values(list(key_columns)).reset_index(drop=True)


__all__ = ["HorizonClass", "HorizonEnsembleWeights", "ensemble_horizon_predictions"]
