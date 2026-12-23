"""A missing statement field is unknown. It never reads as a clean one."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantagent.fundamental.due_diligence import build_fundamental_due_diligence
from quantagent.fundamental.forensic_accounting import classify_audit_opinion, goodwill_impairment_risk
from quantagent.fundamental.fraud_risk_agent import score_fraud_risk
from quantagent.fundamental.intrinsic_valuation import value_universe
from quantagent.fundamental.market_valuation import enrich_market_valuation
from quantagent.v7.schemas import FundamentalScore


def _statements(**latest: object) -> pd.DataFrame:
    base = {
        "symbol": "600001.SH",
        "receivables": 10.0,
        "inventory": 20.0,
        "cogs": 60.0,
        "revenue": 100.0,
        "net_income": 8.0,
        "operating_cash_flow": 4.0,
        "total_assets": 200.0,
        "related_party_amount": 4.0,
        "has_regulatory_penalty": False,
        "audit_opinion": "standard",
    }
    return pd.DataFrame(
        [
            {**base, "report_date": "2025-12-31"},
            {**base, "report_date": "2026-03-31", "receivables": 11.0, "inventory": 21.0} | latest,
        ]
    )


def test_fully_measured_company_keeps_its_score():
    score = score_fraud_risk(_statements())[0]
    # receivables 62, inventory 56, accruals 52.4, cash flow 52.5, related 10, regulatory 10, audit 10
    assert score.overall_fraud_risk_score == pytest.approx(
        0.18 * 62 + 0.14 * 56 + 0.18 * 52.4 + 0.18 * 52.5 + 0.10 * 10 + 0.12 * 10 + 0.10 * 10
    )
    assert score.unknown_components == ()
    assert score.risk_flags == ()


@pytest.mark.parametrize(
    ("column", "component"),
    [
        ("audit_opinion", "audit_opinion"),
        ("has_regulatory_penalty", "regulatory"),
        ("related_party_amount", "related_party"),
        ("operating_cash_flow", "cashflow"),
        ("receivables", "receivables"),
        ("inventory", "inventory"),
        ("total_assets", "accruals"),
    ],
)
@pytest.mark.parametrize("absent", ["no_column", "empty_cell"])
def test_a_missing_component_leaves_the_overall_score_unknown(column, component, absent):
    frame = _statements()
    frame = frame.drop(columns=column) if absent == "no_column" else _statements(**{column: None})
    score = score_fraud_risk(frame)[0]
    assert component in score.unknown_components
    assert score.overall_fraud_risk_score is None
    assert "fraud_risk_unknown" in score.risk_flags


def test_a_measured_warning_survives_an_unknown_total():
    score = score_fraud_risk(_statements(audit_opinion="adverse", related_party_amount=None))[0]
    assert score.overall_fraud_risk_score is None
    assert score.audit_opinion_score == 95.0
    assert "audit_opinion_risk" in score.risk_flags


def test_reported_component_scores_are_read_on_their_own_scale():
    row = {"symbol": "A", "receivables_risk_score": 10.0, "accruals_quality_score": 90.0}
    score = score_fraud_risk(pd.DataFrame([row]))[0]
    assert score.receivables_risk_score == 10.0
    assert score.accruals_quality_score == 90.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("standard", "standard"),
        ("Unqualified", "standard"),
        ("qualified", "modified"),
        ("unqualified with emphasis of matter", "modified"),
        ("Disclaimer of opinion", "severe"),
        ("non-standard", "severe"),
        ("无法表示意见", None),
        ("", None),
        (None, None),
        (np.nan, None),
    ],
)
def test_audit_opinion_text(text, expected):
    assert classify_audit_opinion(text) == expected


def test_goodwill_that_was_not_reported_is_not_zero():
    assert goodwill_impairment_risk(_statements()).isna().all()
    assert (goodwill_impairment_risk(_statements().assign(goodwill=0.0)) == 0.0).all()


def test_unvalued_company_gets_no_margin_of_safety():
    frame = pd.DataFrame(
        {
            "symbol": ["A", "B", "C"],
            "report_date": "2026-03-31",
            "industry": "x",
            "pe_ttm": [10.0, 20.0, np.nan],
            "profit_growth": 0.1,
        }
    )
    out = enrich_market_valuation(frame)
    assert out["margin_of_safety"].notna().tolist() == [True, True, False]
    assert out["valuation_bubble_score"].notna().tolist() == [True, True, False]
    assert out["history_valuation_percentile"].dropna().between(0, 100).all()


def test_missing_debt_does_not_lower_enterprise_value():
    frame = pd.DataFrame({"symbol": ["A"], "market_cap": [100.0], "ebitda": [10.0], "cash": [5.0]})
    assert enrich_market_valuation(frame)["ev_ebitda"].isna().all()
    assert enrich_market_valuation(frame.assign(total_debt=25.0))["ev_ebitda"].tolist() == [12.0]


def test_unchecked_company_is_never_valued_with_more_confidence():
    checked = {
        "symbol": "A",
        "report_date": "2026-03-31",
        "price": 10.0,
        "book_value_per_share": 5.0,
        "fraud_risk_score": 20.0,
        "audit_opinion": "standard",
        "recent_restatement": False,
    }

    def report(**change):
        return value_universe(pd.DataFrame([checked | change]), pd.DataFrame(), "2026-05-14")[0]

    clean = report()
    assert clean.confidence == pytest.approx(0.55)
    for column, flag, worst in (
        ("fraud_risk_score", "fraud_risk_unknown", 100.0),
        ("audit_opinion", "audit_opinion_unknown", "qualified"),
        ("recent_restatement", "restatement_unknown", True),
    ):
        missing = report(**{column: None})
        assert flag in missing.flags
        assert missing.confidence == pytest.approx(report(**{column: worst}).confidence)
        assert missing.confidence < clean.confidence


def test_due_diligence_asks_for_the_fraud_check_that_was_not_done():
    fundamental = FundamentalScore(
        symbol="600001.SH",
        fundamental_score=70.0,
        quality_score=65.0,
        growth_score=60.0,
        valuation_score=45.0,
        earnings_visibility_score=62.0,
        fraud_risk_score=20.0,
        management_risk_score=40.0,
        margin_of_safety=0.1,
        investment_horizon=120,
        confidence=0.8,
        rationale="fixture",
    )
    measured = score_fraud_risk(_statements())[0]
    unknown = replace(measured, overall_fraud_risk_score=None)
    frame = _statements(close=20.0)

    def follow_up(fraud):
        return build_fundamental_due_diligence(frame, [fundamental], fraud, "2026-05-14")[0].required_follow_up

    assert "fraud_risk_not_assessed" in follow_up([])
    assert "fraud_risk_not_assessed" in follow_up([unknown])
    assert "fraud_risk_not_assessed" not in follow_up([measured])
