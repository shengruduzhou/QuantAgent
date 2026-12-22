"""Horizon-grouped model spec tests."""

from __future__ import annotations

import pandas as pd

from quantagent.training.horizon_models import (
    HorizonClass,
    HorizonEnsembleWeights,
    ensemble_horizon_predictions,
)


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

def _pred_frame(class_score: float, dates: list[pd.Timestamp]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"trade_date": d, "symbol": "600519.SH", "alpha_score": class_score}
            for d in dates
        ]
    )


def test_ensemble_blends_three_classes_with_default_weights():
    dates = pd.bdate_range("2024-01-01", periods=3).tolist()
    out = ensemble_horizon_predictions(
        {
            HorizonClass.SHORT: _pred_frame(1.0, dates),
            HorizonClass.MID: _pred_frame(2.0, dates),
            HorizonClass.LONG: _pred_frame(3.0, dates),
        }
    )
    # default weights 0.30 * 1 + 0.45 * 2 + 0.25 * 3 = 1.95
    assert all(abs(v - 1.95) < 1e-9 for v in out["composite_score"])
    assert "short_5d_score" in out.columns
    assert "long_30d_120d_score" in out.columns


def test_ensemble_handles_missing_class_as_abstain():
    dates = pd.bdate_range("2024-01-01", periods=2).tolist()
    out = ensemble_horizon_predictions(
        {
            HorizonClass.SHORT: _pred_frame(1.0, dates),
            HorizonClass.MID: _pred_frame(2.0, dates),
            # long absent — should be treated as 0
        }
    )
    # 0.30*1 + 0.45*2 + 0.25*0 = 1.20
    assert all(abs(v - 1.20) < 1e-9 for v in out["composite_score"])


def test_ensemble_custom_weights():
    dates = pd.bdate_range("2024-01-01", periods=2).tolist()
    w = HorizonEnsembleWeights(short=0.10, mid=0.20, long=0.70)
    out = ensemble_horizon_predictions(
        {
            HorizonClass.SHORT: _pred_frame(1.0, dates),
            HorizonClass.MID: _pred_frame(2.0, dates),
            HorizonClass.LONG: _pred_frame(3.0, dates),
        },
        weights=w,
    )
    # 0.10 + 0.40 + 2.10 = 2.60
    assert all(abs(v - 2.60) < 1e-9 for v in out["composite_score"])


def test_ensemble_returns_empty_with_no_inputs():
    out = ensemble_horizon_predictions({})
    assert len(out) == 0
    assert "composite_score" in out.columns
