from __future__ import annotations


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def fraud_confidence_multiplier(fraud_risk_score: float, signal_kind: str = "fundamental") -> float:
    score = clamp01(fraud_risk_score / 100.0) * 100.0
    if score > 80.0:
        if signal_kind == "news":
            return 0.30
        if signal_kind == "fundamental":
            return 0.20
        return 0.25
    if score >= 60.0:
        return 0.50
    return max(0.70, 1.0 - score / 300.0)
