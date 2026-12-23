from __future__ import annotations

import numpy as np
import pandas as pd

from quantagent.fundamental.forensic_accounting import classify_audit_opinion, fraud_risk_composite
from quantagent.v7.schemas import FraudRiskScore


_WEIGHTS = {
    "receivables": 0.18,
    "inventory": 0.14,
    "accruals": 0.18,
    "cashflow": 0.18,
    "related_party": 0.10,
    "regulatory": 0.12,
    "audit_opinion": 0.10,
}


def score_fraud_risk(frame: pd.DataFrame) -> list[FraudRiskScore]:
    """Score accounting and disclosure risk from point-in-time financial rows.

    A component whose input is missing is ``None`` and is named in
    ``unknown_components``. The overall score then is ``None`` as well: a partial
    sum would read as a low risk. Flags still report what was measured.
    """
    if frame.empty:
        return []
    data = frame.copy()
    composite = fraud_risk_composite(data) if {"symbol", "report_date"}.issubset(data.columns) else pd.DataFrame()
    if not composite.empty:
        latest = composite.sort_values(["symbol", "report_date"]).groupby("symbol", sort=False).tail(1).set_index("symbol")
    else:
        latest = pd.DataFrame()
    data["report_date"] = pd.to_datetime(data["report_date"]) if "report_date" in data.columns else pd.Timestamp("1970-01-01")
    data = data.sort_values(["symbol", "report_date"]).groupby("symbol", sort=False).tail(1)
    scores: list[FraudRiskScore] = []
    for _, row in data.iterrows():
        symbol = str(row["symbol"])
        comp = latest.loc[symbol] if symbol in latest.index else pd.Series(dtype=float)
        accruals_quality = _optional_float(row.get("accruals_quality_score"))
        risks = {
            "receivables": _gap_risk(comp.get("receivable_gap"), row.get("receivables_risk_score")),
            "inventory": _gap_risk(comp.get("inventory_gap"), row.get("inventory_risk_score")),
            "accruals": _gap_risk(
                comp.get("accrual_ratio"), None if accruals_quality is None else 100.0 - accruals_quality
            ),
            "cashflow": _cashflow_risk(row),
            "related_party": _related_party_risk(row.get("related_party_amount"), row.get("revenue")),
            "regulatory": _regulatory_risk(row),
            "audit_opinion": _audit_risk(row.get("audit_opinion")),
        }
        unknown = tuple(name for name, value in risks.items() if value is None)
        overall = (
            None
            if unknown
            else float(np.clip(sum(weight * risks[name] for name, weight in _WEIGHTS.items()), 0.0, 100.0))
        )
        scores.append(
            FraudRiskScore(
                symbol=symbol,
                beneish_m_score=_optional_float(row.get("beneish_m_score")),
                piotroski_f_score=_optional_float(row.get("piotroski_f_score")),
                altman_z_score=_optional_float(row.get("altman_z_score")),
                accruals_quality_score=_complement(risks["accruals"]),
                cashflow_quality_score=_complement(risks["cashflow"]),
                receivables_risk_score=risks["receivables"],
                inventory_risk_score=risks["inventory"],
                related_party_risk_score=risks["related_party"],
                regulatory_penalty_score=risks["regulatory"],
                audit_opinion_score=risks["audit_opinion"],
                overall_fraud_risk_score=overall,
                risk_flags=_fraud_flags(overall, risks),
                unknown_components=unknown,
            )
        )
    return scores


def _gap_risk(gap: object, reported_score: object) -> float | None:
    """Risk from a measured growth gap, else a score the row already carries (0-100)."""
    measured = _optional_float(gap)
    if measured is not None:
        return float(np.clip(50.0 + measured * 120.0, 0.0, 100.0))
    reported = _optional_float(reported_score)
    return None if reported is None else float(np.clip(reported, 0.0, 100.0))


def _related_party_risk(amount: object, revenue: object) -> float | None:
    numerator, denominator = _optional_float(amount), _optional_float(revenue)
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return float(np.clip(numerator / abs(denominator) * 250.0, 0.0, 100.0))


def _cashflow_risk(row: pd.Series) -> float | None:
    cfo, net_income = _optional_float(row.get("operating_cash_flow")), _optional_float(row.get("net_income"))
    if cfo is None or net_income is None:
        return None
    if net_income <= 0:
        return 55.0 if cfo < 0 else 35.0
    ratio = cfo / max(net_income, 1.0)
    return float(np.clip(80.0 - ratio * 55.0, 0.0, 100.0))


def _regulatory_risk(row: pd.Series) -> float | None:
    penalised = _optional_float(row.get("has_regulatory_penalty"))
    if penalised:
        return 90.0
    reported = _optional_float(row.get("regulatory_penalty_score"))
    if reported is not None:
        return reported
    return None if penalised is None else 10.0


def _audit_risk(opinion: object) -> float | None:
    return {"standard": 10.0, "modified": 65.0, "severe": 95.0}.get(classify_audit_opinion(opinion) or "")


def _complement(risk: float | None) -> float | None:
    return None if risk is None else 100.0 - risk


def _optional_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _fraud_flags(overall: float | None, risks: dict[str, float | None]) -> tuple[str, ...]:
    flags = []
    if overall is None:
        flags.append("fraud_risk_unknown")
    elif overall > 80:
        flags.append("high_fraud_risk")
    elif overall >= 60:
        flags.append("medium_fraud_risk")
    for name, threshold, flag in (
        ("regulatory", 70, "regulatory_penalty"),
        ("audit_opinion", 60, "audit_opinion_risk"),
        ("cashflow", 70, "cashflow_profit_mismatch"),
        ("receivables", 70, "receivables_anomaly"),
        ("inventory", 70, "inventory_anomaly"),
    ):
        risk = risks[name]
        if risk is not None and risk > threshold:
            flags.append(flag)
    return tuple(flags)
