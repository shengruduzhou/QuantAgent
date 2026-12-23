"""The go-live page's evidence: existence and gate fields only, unknown when a record is missing."""
from __future__ import annotations

import json

import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.services.governance import GovernanceService, PerformanceLeakError


def _registry(settings: ApiSettings, **changes) -> None:
    record = {
        "generated": "2026-12-22T18:45:01", "valid_shadow_days": 2, "required_days": 7,
        "valid_dates": ["2026-07-21", "2026-07-22"], "ledger_chain_valid": True, "ledger_records_total": 11,
        "fidelity_certificate_passes": True, "unblind_or_nonroutine_accesses": [],
        "days": [{"trade_date": "2026-07-17", "valid_shadow_day": False, "invalid_reason": "a sharpe value"}],
    }
    path = settings.runtime_root / "paper/fresh_blind/shadow_day_registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: value for key, value in {**record, **changes}.items() if value is not None}))


def _certificate(settings: ApiSettings, verdict: str = "PASS", **changes) -> None:
    root = settings.runtime_root / "data/gold/full_universe_r29"
    root.mkdir(parents=True, exist_ok=True)
    (root / "quality_certificate.json").write_text(json.dumps({
        "certificate": "FULL_UNIVERSE_GOLD_READY", "granted": True, "generated": "2026-10-03T18:51:58+00:00",
        "rows": 10_561_245, "symbols": 5790, "date_range": ["2016-01-04", "2026-07-23"],
        "quality": {"checks": [{"check": "labels_present", "verdict": "PASS"},
                               {"check": "masks_present", "verdict": verdict}]}, **changes}))
    (root / "manifest.json").write_text(json.dumps({"st_coverage_basis": {"uncovered": ["BJ", "SH"]}}))


def test_governance_is_unknown_without_records(empty_quant_ui_settings) -> None:
    status = GovernanceService(empty_quant_ui_settings).status()
    assert {name: section["status"] for name, section in status.items()} == {
        "blindTest": "unknown", "dataset": "unknown"}


def test_governance_reads_the_current_records_not_the_july_smoke_certificate(quant_ui_settings) -> None:
    smoke = quant_ui_settings.runtime_root / "data/gold/full_universe_smoke/training_slice_certificate.json"
    smoke.parent.mkdir(parents=True)
    smoke.write_text(json.dumps({"decision": "JULY", "training_permitted": True}))
    _registry(quant_ui_settings)
    service = GovernanceService(quant_ui_settings)
    assert service.status()["dataset"]["status"] == "unknown"
    _certificate(quant_ui_settings)
    status = service.status()
    assert "JULY" not in json.dumps(status)
    assert status["blindTest"]["validDays"] == 2
    assert status["blindTest"]["lastValidDate"] == "2026-07-22"
    dataset = status["dataset"]
    assert (dataset["checks"], dataset["failedChecks"]) == (2, [])
    assert dataset["stUncoveredExchanges"] == ["BJ", "SH"]
    # GOLD_READY permits training; formal research claims need RESEARCH_READY
    assert (dataset["trainingPermitted"], dataset["researchClaimsPermitted"]) == (True, False)
    _certificate(quant_ui_settings, verdict="UNKNOWN", certificate="FULL_UNIVERSE_RESEARCH_READY", granted=False)
    dataset = service.status()["dataset"]
    assert dataset["failedChecks"] == ["masks_present"]
    assert (dataset["trainingPermitted"], dataset["researchClaimsPermitted"]) == (False, False)


@pytest.mark.parametrize(("certificate", "decision", "reason"), [
    ({"decision": "FROZEN_BLIND_PAPER_ACTIVE"}, "FROZEN_BLIND_PAPER_ACTIVE", None),
    ({"decision": "FROZEN_BLIND_PAPER_NOT_READY_LEDGER"}, "FROZEN_BLIND_PAPER_NOT_READY_LEDGER", None),
    (None, None, "证书缺失或读不出来"),
    ({}, None, "证书没有写结论"),
    # left behind by an earlier run, when more days counted
    ({"decision": "FROZEN_BLIND_PAPER_ACTIVE", "generated": "2026-12-21T18:45:01"}, None, "证书早于最近一次登记"),
])
def test_the_blind_test_shows_its_certificates_own_decision(quant_ui_settings, certificate, decision, reason) -> None:
    _registry(quant_ui_settings)
    if certificate is not None:
        path = quant_ui_settings.runtime_root / "paper/fresh_blind/shadow_test_certificate.json"
        path.write_text(json.dumps({"generated": "2026-12-22T18:45:01.702707", "dates": ["2026-07-21"], **certificate}))
    shown = GovernanceService(quant_ui_settings).status()["blindTest"]["certificate"]
    assert (shown["decision"], shown["reason"]) == (decision, reason)
    assert shown["dates"] == (None if certificate is None else ["2026-07-21"])


@pytest.mark.parametrize(("accesses", "certain", "possible"), [
    ([], 0, 0),
    ([{"kind": "unreadable_ledger_line", "ts": None}], 0, 1),
    ([{"kind": "decrypt_access", "ts": None}, {"kind": "unreadable_ledger_line", "ts": None}], 1, 1),
    (None, None, None),
])
def test_an_unreadable_ledger_line_is_a_possible_access(quant_ui_settings, accesses, certain, possible) -> None:
    _registry(quant_ui_settings, unblind_or_nonroutine_accesses=accesses)
    shown = GovernanceService(quant_ui_settings).status()["blindTest"]
    assert (shown["nonRoutineAccesses"], shown["possibleAccesses"]) == (certain, possible)


def test_the_first_read_shows_the_current_panel_integrity(quant_ui_settings) -> None:
    from datetime import datetime, timezone
    now = datetime(2026, 12, 23, 1, tzinfo=timezone.utc)
    _registry(quant_ui_settings)
    service = GovernanceService(quant_ui_settings)
    assert service.status(now)["blindTest"]["firstRead"]["panelIntegrity"] == "unknown"
    check = {"id": "panel_integrity", "title": "Panel integrity", "status": "FAIL", "since": "2026-12-23",
             "consecutive_failures": 1, "detail": ["PANEL_VENDOR_EMPTY_NO_EVIDENCE 4"]}
    (quant_ui_settings.runtime_root / "paper/fresh_blind/health.json").write_text(json.dumps({
        "schema_version": "fresh_health/1", "generated_at": "2026-12-22T18:30:00+09:00",
        "stale_after": "2026-12-23T19:00:00+09:00", "overall": "FAIL", "checks": [check], "deadlines": []}))
    assert service.status(now)["blindTest"]["firstRead"]["panelIntegrity"] == "failed"
    overdue = datetime(2026, 12, 24, tzinfo=timezone.utc)
    assert service.status(overdue)["blindTest"]["firstRead"]["panelIntegrity"] == "unknown"


def test_governance_refuses_to_publish_performance(quant_ui_settings) -> None:
    _registry(quant_ui_settings)
    service = GovernanceService(quant_ui_settings)
    service.status()  # a day's free-text reason is never copied, so it cannot leak
    _certificate(quant_ui_settings, certificate="S1 Sharpe 1.2")
    with pytest.raises(PerformanceLeakError):
        service.status()
