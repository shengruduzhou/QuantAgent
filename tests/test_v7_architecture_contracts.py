
from quantagent.v7.schemas import EvidenceRecord, EventType, SourceType
from quantagent.v7.scoring import fraud_confidence_multiplier


def test_v7_evidence_record_hash_is_stable_and_point_in_time():
    record = EvidenceRecord(
        evidence_id="policy-20260514-001",
        source="state_council",
        source_type=SourceType.OFFICIAL_POLICY,
        source_authority_level=0.95,
        timestamp="2026-05-14T15:00:00+08:00",
        published_at="2026-05-14T10:00:00+08:00",
        theme="ai_compute",
        event_type=EventType.POLICY_SUPPORT,
        direction=1.0,
        magnitude=0.8,
        confidence=0.9,
        evidence_quality=0.9,
        source_reliability=0.95,
        cross_validation_count=2,
        horizon_days=120,
        rationale="Central policy supports compute infrastructure.",
    )

    hashed = record.with_hash()

    assert hashed.hash
    assert hashed.hash == record.with_hash().hash
    assert hashed.point_in_time_valid is True


def test_fraud_risk_caps_evidence_confidence():
    assert fraud_confidence_multiplier(85.0, "fundamental") == 0.20
    assert fraud_confidence_multiplier(85.0, "news") == 0.30
