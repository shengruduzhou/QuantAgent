import pandas as pd

from quantagent.data.ingestion import (
    EVIDENCE_COLUMNS,
    EvidenceStore,
    EvidenceStoreConfig,
)
from quantagent.data.ingestion.evidence_store import build_evidence_quality_report


def test_evidence_store_round_trip(tmp_path):
    frame = pd.DataFrame(
        [
            {
                "evidence_id": "e1",
                "source_type": "policy",
                "source_name": "gov.cn",
                "source_authority": 0.95,
                "source_reliability": 0.92,
                "is_primary_source": True,
                "is_official": True,
                "url": "https://www.gov.cn/p1",
                "title": "AI compute policy",
                "body": "Support GPU and server",
                "published_at": "2026-05-12",
                "available_at": "2026-05-12",
                "ingested_at": "2026-05-14",
                "symbol": "",
                "company_name": "",
                "theme_candidates": "ai_compute",
                "chain_node_candidates": "gpu,server",
                "event_type": "policy_support",
                "confidence": 0.85,
                "cross_validation_count": 0,
                "contradiction_count": 0,
                "horizon_days": 120,
                "decay_half_life": 90.0,
                "rumor_risk_flag": False,
                "affected_symbols": "",
                "raw_hash": "abcd",
                "point_in_time_valid": True,
            },
            {
                "evidence_id": "e2",
                "source_type": "news",
                "source_name": "eastmoney",
                "source_authority": 0.55,
                "source_reliability": 0.60,
                "is_primary_source": False,
                "is_official": False,
                "url": "https://eastmoney.com/n1",
                "title": "Server hot",
                "body": "Server market gains",
                "published_at": "2026-05-18",
                "available_at": "2026-05-18",  # leaks past as_of
                "ingested_at": "2026-05-14",
                "symbol": "600001.SH",
                "company_name": "Server Co",
                "theme_candidates": "ai_compute",
                "chain_node_candidates": "server",
                "event_type": "sentiment_positive",
                "confidence": 0.55,
                "cross_validation_count": 0,
                "contradiction_count": 0,
                "horizon_days": 5,
                "decay_half_life": 3.0,
                "rumor_risk_flag": False,
                "affected_symbols": "600001.SH",
                "raw_hash": "efgh",
                "point_in_time_valid": False,
            },
        ]
    )
    for column in EVIDENCE_COLUMNS:
        assert column in frame.columns
    store = EvidenceStore(EvidenceStoreConfig(root=str(tmp_path / "store"), file_format="csv"))
    store.write(frame)
    # Only the policy row is visible at 2026-05-14
    visible = store.read_visible("2026-05-14")
    assert len(visible) == 1
    assert visible.iloc[0]["evidence_id"] == "e1"
    quality = store.quality_report("2026-05-14")
    assert quality["row_count"] == 1
    assert quality["pit_violation_count"] == 0


def test_evidence_quality_report_counts_duplicates_missing_columns_and_pit():
    frame = pd.DataFrame(
        [
            {"source_reliability": 0.9, "available_at": "2026-05-10", "raw_hash": "h1"},
            {"source_reliability": 0.3, "available_at": "2026-05-20", "raw_hash": "h1"},
        ]
    )
    report = build_evidence_quality_report(
        frame,
        as_of_date="2026-05-14",
        required_columns=("available_at", "raw_hash", "source_reliability", "source"),
    )

    assert report["row_count"] == 2
    assert report["duplicate_rate"] == 0.5
    assert report["pit_violation_count"] == 1
    assert report["source_reliability_mean"] == 0.6
    assert report["missing_columns"] == ["source"]


def test_evidence_that_was_compared_with_no_day_has_no_count_of_early_rows():
    frame = pd.DataFrame([{"available_at": "2026-05-10", "raw_hash": "h1"}, {"available_at": "not a day", "raw_hash": "h2"}])
    assert build_evidence_quality_report(frame)["pit_violation_count"] is None
    assert build_evidence_quality_report(frame.iloc[:0], as_of_date="2026-05-14")["pit_violation_count"] is None
    assert build_evidence_quality_report(frame.drop(columns="available_at"), as_of_date="2026-05-14")["pit_violation_count"] is None
    assert build_evidence_quality_report(frame, as_of_date="2026-05-14")["pit_violation_count"] == 1        # nobody knows when it was there
    both_forms = frame.assign(available_at=["2026-05-10", "2026-05-11 10:00:00"])
    assert build_evidence_quality_report(both_forms, as_of_date="2026-05-14")["pit_violation_count"] == 0
