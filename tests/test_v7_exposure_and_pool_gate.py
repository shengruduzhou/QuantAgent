
from quantagent.v7.schemas import UniverseBucket
from quantagent.v7.scoring import classify_universe_bucket


def test_universe_bucket_blocks_core_without_revenue_proof():
    bucket = classify_universe_bucket(
        exposure_score=85.0,
        fundamental_score=75.0,
        fraud_risk_score=30.0,
        liquidity_score=70.0,
        source_confidence=0.80,
        evidence_count=4,
        valuation_score=55.0,
        revenue_exposure_estimate=0.05,  # below 15% threshold
        exposure_type="direct_exposure",
        order_evidence_count=2,
    )
    assert bucket == UniverseBucket.STRONG_CORRELATION


def test_universe_bucket_blocks_core_for_non_direct_relation_when_provided():
    bucket = classify_universe_bucket(
        exposure_score=85.0,
        fundamental_score=78.0,
        fraud_risk_score=25.0,
        liquidity_score=70.0,
        source_confidence=0.85,
        evidence_count=4,
        revenue_exposure_estimate=0.30,
        exposure_type="weak_association",
        order_evidence_count=2,
    )
    assert bucket == UniverseBucket.STRONG_CORRELATION


def test_universe_bucket_excludes_explicit_disclaimer():
    bucket = classify_universe_bucket(
        exposure_score=70.0,
        fundamental_score=80.0,
        fraud_risk_score=30.0,
        liquidity_score=70.0,
        source_confidence=0.80,
        evidence_count=3,
        company_disclaimer_detected=True,
        revenue_exposure_estimate=0.02,
    )
    assert bucket == UniverseBucket.EXCLUSION


def test_universe_bucket_keeps_core_when_all_strict_signals_present():
    bucket = classify_universe_bucket(
        exposure_score=90.0,
        fundamental_score=80.0,
        fraud_risk_score=25.0,
        liquidity_score=70.0,
        source_confidence=0.80,
        evidence_count=4,
        revenue_exposure_estimate=0.30,
        exposure_type="direct_exposure",
        order_evidence_count=2,
    )
    assert bucket == UniverseBucket.CORE_BENEFICIARY
