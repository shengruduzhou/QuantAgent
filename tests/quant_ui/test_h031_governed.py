"""H-031: governed operational commands + read-only governance surface.

Deterministic, fixtured tests over the exact contract the VNext product depends
on — the allowlist, the network gate, path safety, no free-form shell, and the
performance-non-disclosure guard on the governance read surface.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.services.governance import GovernanceService, PerformanceLeakError
from services.quant_api.services.jobs import COMMANDS, JobManager

H031_COMMANDS = (
    ("governance", "validate-shadow-days"),
    ("governance", "certify-s4-batch-replay"),
    ("data", "build-u0-security-master"),
    ("data", "report-u0-provider-coverage"),
    ("data", "assemble-u0-full-universe"),
    ("data", "audit-u0-full-universe"),
    ("data", "backfill-u0-market-panel"),
    ("data", "probe-u0-star-bse"),
    # H-032B additions
    ("data", "benchmark-tickflow-capability"),
    ("data", "audit-bse-identity"),
    ("data", "audit-u0-pit-readiness"),
    ("data", "report-u0-bar-readiness"),
    # H-032C additions
    ("data", "source-u0-pit-metadata"),
    ("data", "audit-tickflow-entitlement"),
    ("data", "report-u0-reconciliation"),
)
NETWORK_COMMANDS = {"backfill-u0-market-panel", "probe-u0-star-bse",
                    "benchmark-tickflow-capability", "audit-bse-identity",
                    "source-u0-pit-metadata", "audit-tickflow-entitlement"}


# --- allowlist ---------------------------------------------------------------
@pytest.mark.parametrize("job_type,command_id", H031_COMMANDS)
def test_governed_command_registered_and_maps_to_backend_script(job_type, command_id, quant_ui_settings) -> None:
    spec = COMMANDS[command_id]
    assert spec["type"] == job_type
    assert spec["entrypoint"].startswith("scripts/")
    assert (Path(__file__).resolve().parents[2] / spec["entrypoint"]).exists()
    # fixed Runtime outputs, no user-supplied output path
    assert spec.get("fixed_outputs")
    for out in spec["fixed_outputs"]:
        assert out.startswith("runtime/")


@pytest.mark.parametrize("job_type,command_id", H031_COMMANDS)
def test_governed_commands_have_no_free_form_shell_field(job_type, command_id) -> None:
    spec = COMMANDS[command_id]
    forbidden = {"shell", "command", "cmd", "exec", "script", "eval", "bash", "sh"}
    assert not (set(spec["allowed"]) & forbidden)
    # allowed set is bounded and explicit (never a wildcard / free string)
    assert isinstance(spec["allowed"], set)


def test_default_u0_commands_validate_parameterless(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    for job_type, command_id in H031_COMMANDS:
        params = {"allow_network": True} if command_id in NETWORK_COMMANDS else {}
        result = jm.validate(job_type, command_id, params)
        assert result["valid"] is True
        assert result["entrypoint"].startswith("scripts/")


def test_backfill_accepts_priority_boards_and_rejects_unknown(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    assert jm.validate("data", "backfill-u0-market-panel",
                       {"allow_network": True, "priority_boards": "STAR,BSE", "max_minutes": 20})["valid"]
    with pytest.raises(ValueError, match="unsupported parameters"):
        jm.validate("data", "backfill-u0-market-panel", {"allow_network": True, "board": "STAR"})


# --- network gate ------------------------------------------------------------
def test_network_commands_require_explicit_confirmation(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    for command_id in NETWORK_COMMANDS:
        with pytest.raises(ValueError, match="allow_network"):
            jm.validate("data", command_id, {})
        assert jm.validate("data", command_id, {"allow_network": True})["valid"]


def test_only_network_commands_declare_a_network_control() -> None:
    for _, command_id in H031_COMMANDS:
        control = COMMANDS[command_id].get("control", set())
        if command_id in NETWORK_COMMANDS:
            assert control == {"allow_network"}
        else:
            assert not control


@pytest.mark.parametrize("entrypoint,args", [
    ("scripts/u0_star_bse_probe.py", []),
    ("scripts/u0_full_universe_backfill.py", ["fetch"]),
    ("scripts/tickflow_capability_benchmark.py", []),
    ("scripts/u0_bse_identity.py", []),
])
def test_network_scripts_fail_closed_without_allow_network(entrypoint, args) -> None:
    """The backend scripts themselves refuse (exit 2) before any vendor call."""
    import subprocess
    import sys
    repo = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, str(repo / entrypoint), *args],
                          capture_output=True, text=True, cwd=repo, timeout=60)
    assert proc.returncode == 2
    assert "allow-network" in (proc.stdout + proc.stderr) or "refusing" in (proc.stdout + proc.stderr)


# --- path / param safety -----------------------------------------------------
def test_rogue_parameter_is_rejected(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="unsupported parameters"):
        jm.validate("data", "audit-u0-full-universe", {"output": "/etc/passwd"})
    with pytest.raises(ValueError, match="unsupported parameters"):
        jm.validate("governance", "validate-shadow-days", {"shell": "rm -rf /"})


def test_wrong_job_type_is_rejected(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="not allowed"):
        jm.validate("data", "validate-shadow-days", {})
    with pytest.raises(ValueError, match="not allowed"):
        jm.validate("governance", "audit-u0-full-universe", {})


def test_declared_output_symlink_is_rejected_before_queueing(quant_ui_settings) -> None:
    target = quant_ui_settings.runtime_root / "custom" / "real_output"
    link = quant_ui_settings.runtime_root / "custom" / "declared_output"
    target.mkdir(parents=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")

    jm = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="output path cannot be a symlink"):
        jm.validate("data", "probe-mt5-capability", {"output": str(link)})


# --- cancellation / resume ---------------------------------------------------
def test_queued_job_cancels_before_process_start(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import JobRecord, _now
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_x"] = JobRecord(id="job_x", type="data", status="queued",
                                  commandId="audit-u0-full-universe", createdAt=_now())
    result = jm.cancel("job_x")
    assert result["status"] == "cancelled"


def test_restart_reports_a_vanished_job_as_unknown_not_as_a_diagnosis(quant_ui_settings) -> None:
    """A job whose process is gone gets an honest 'exit status unknown'.

    The old behaviour flatly declared every in-flight job failed. That is a
    claim the API cannot support: the process may well have finished its work.
    """
    from services.quant_api.services.jobs import JobRecord, _now
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_live"] = JobRecord(id="job_live", type="data", status="running",
                                     commandId="backfill-u0-market-panel", createdAt=_now(),
                                     pid=None)
    jm._persist()
    reloaded = JobManager(quant_ui_settings)   # simulates an API restart
    record = reloaded._jobs["job_live"]
    assert record.status == "failed"
    assert record.failure["code"] == "lost_after_restart"
    assert record.failure["retryable"] is True
    assert record.exitStatusObserved is False


def test_restart_finalises_from_the_supervisor_exit_code(quant_ui_settings) -> None:
    """When the supervisor recorded an exit code, the restart uses it."""
    from services.quant_api.services.jobs import JobRecord, _now, _output_evidence_snapshot
    jm = JobManager(quant_ui_settings)
    output_path = quant_ui_settings.project_root / COMMANDS["audit-u0-full-universe"]["fixed_outputs"][0]
    jm._jobs["job_done"] = JobRecord(
        id="job_done", type="data", status="running",
        commandId="audit-u0-full-universe", createdAt=_now(),
        statusPath=None,
        outputEvidenceBaseline=_output_evidence_snapshot(
            quant_ui_settings, [str(output_path)]
        ),
    )
    status_path = quant_ui_settings.jobs_root / "job_done.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("{}", encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_done"].status == "running":
        time.sleep(0.05)
    assert reloaded._jobs["job_done"].status == "succeeded"
    assert reloaded._jobs["job_done"].exitStatusObserved is True


def test_zero_exit_without_declared_output_evidence_is_failed(quant_ui_settings) -> None:
    """A process exit code is not evidence that its promised artifact exists."""
    from services.quant_api.services.jobs import JobRecord, _now

    jm = JobManager(quant_ui_settings)
    jm._jobs["job_no_output"] = JobRecord(
        id="job_no_output", type="data", status="running",
        commandId="audit-u0-full-universe", createdAt=_now(), statusPath=None,
    )
    status_path = quant_ui_settings.jobs_root / "job_no_output.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_no_output"].status == "running":
        time.sleep(0.05)
    record = reloaded._jobs["job_no_output"]
    assert record.status == "failed"
    assert record.failure["code"] == "output_evidence_missing"
    assert record.exitStatusObserved is True


def test_custom_output_replaces_fixed_default_for_completion_evidence(quant_ui_settings) -> None:
    """A valid --output override must not also require the unused default path."""
    from services.quant_api.services.jobs import JobRecord, _now, _output_evidence_snapshot

    custom_output = quant_ui_settings.runtime_root / "custom" / "mt5_probe"

    jm = JobManager(quant_ui_settings)
    jm._jobs["job_custom_output"] = JobRecord(
        id="job_custom_output",
        type="data",
        status="running",
        commandId="probe-mt5-capability",
        createdAt=_now(),
        statusPath=None,
        parameters={"output": str(custom_output)},
        outputEvidenceBaseline=_output_evidence_snapshot(
            quant_ui_settings, [str(custom_output)]
        ),
    )
    custom_output.mkdir(parents=True)
    (custom_output / "capability_matrix.json").write_text("{}", encoding="utf-8")
    status_path = quant_ui_settings.jobs_root / "job_custom_output.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps({"state": "exited", "exitCode": 0}),
        encoding="utf-8",
    )
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_custom_output"].status == "running":
        time.sleep(0.05)

    record = reloaded._jobs["job_custom_output"]
    assert record.status == "succeeded"
    assert record.exitStatusObserved is True


def test_restart_rejects_unchanged_retry_artifacts_as_stale(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import JobRecord, _now, _output_evidence_snapshot

    output = quant_ui_settings.runtime_root / "custom" / "stale_retry"
    output.mkdir(parents=True)
    (output / "capability_matrix.json").write_text("old", encoding="utf-8")
    baseline = _output_evidence_snapshot(quant_ui_settings, [str(output)])
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_stale"] = JobRecord(
        id="job_stale", type="data", status="running",
        commandId="probe-mt5-capability", createdAt=_now(), statusPath=None,
        parameters={"output": str(output)}, retryOf="job_previous", attempt=2,
        outputEvidenceBaseline=baseline,
    )
    status_path = quant_ui_settings.jobs_root / "job_stale.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_stale"].status == "running":
        time.sleep(0.05)
    record = reloaded._jobs["job_stale"]
    assert record.status == "failed"
    assert record.failure["code"] == "output_evidence_stale"


def test_legacy_zero_exit_without_freshness_baseline_fails_closed(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import JobRecord, _now

    output = quant_ui_settings.runtime_root / "custom" / "legacy_output"
    output.mkdir(parents=True)
    (output / "capability_matrix.json").write_text("legacy", encoding="utf-8")
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_legacy"] = JobRecord(
        id="job_legacy", type="data", status="running",
        commandId="probe-mt5-capability", createdAt=_now(), statusPath=None,
        parameters={"output": str(output)},
    )
    status_path = quant_ui_settings.jobs_root / "job_legacy.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_legacy"].status == "running":
        time.sleep(0.05)
    assert reloaded._jobs["job_legacy"].failure["code"] == "output_freshness_unknown"


def test_every_declared_output_must_change_for_attempt_freshness(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import (
        _output_evidence_snapshot,
        _unchanged_output_evidence,
    )

    first = quant_ui_settings.runtime_root / "custom" / "multi_first.json"
    second = quant_ui_settings.runtime_root / "custom" / "multi_second.json"
    first.parent.mkdir(parents=True)
    first.write_text("old-first", encoding="utf-8")
    second.write_text("old-second", encoding="utf-8")
    baseline = _output_evidence_snapshot(
        quant_ui_settings,
        [str(first), str(second)],
    )

    first.write_text("new-first-with-new-size", encoding="utf-8")

    assert _unchanged_output_evidence(
        quant_ui_settings,
        [str(first), str(second)],
        baseline,
    ) == [f"{second}:unchanged_since_attempt_start"]


def test_output_symlink_is_not_accepted_as_attempt_evidence(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import (
        _missing_output_evidence,
        _output_evidence_snapshot,
    )

    target = quant_ui_settings.runtime_root / "custom" / "outside.json"
    link = quant_ui_settings.runtime_root / "custom" / "declared.json"
    target.parent.mkdir(parents=True)
    target.write_text("external evidence", encoding="utf-8")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")

    snapshot = _output_evidence_snapshot(quant_ui_settings, [str(link)])
    key = str(link.relative_to(quant_ui_settings.project_root))
    assert snapshot[key]["kind"] == "symlink"
    assert _missing_output_evidence(
        quant_ui_settings,
        [str(link)],
    ) == [f"{link}:symlink_not_allowed"]


def test_zero_byte_file_does_not_make_output_directory_complete(quant_ui_settings) -> None:
    from services.quant_api.services.jobs import _missing_output_evidence

    output = quant_ui_settings.runtime_root / "empty_artifact_directory"
    output.mkdir(parents=True)
    (output / "placeholder.json").touch()

    missing = _missing_output_evidence(
        quant_ui_settings,
        [str(output)],
    )

    assert missing == [f"{output}:empty_directory"]


# --- progress / stage parsing ------------------------------------------------
def test_progress_parses_paginated_counter() -> None:
    from services.quant_api.services.jobs import _parse_event_line
    assert _parse_event_line("[25 / 100] fetching")["progress"] == pytest.approx(0.25)
    assert _parse_event_line(
        json.dumps({"rows_written": 3, "total_rows": 6})
    )["progress"] == pytest.approx(0.5)
    assert _parse_event_line("no progress here") is None


def test_stage_and_message_survive_parsing(quant_ui_settings) -> None:
    """The stage a run is in must reach the UI, not just a percentage."""
    from services.quant_api.services.jobs import _parse_event_line
    event = _parse_event_line(json.dumps({
        "progress": 0.48, "stage": "training", "message": "walk-forward training completed",
    }))
    assert event["stage"] == "training"
    assert event["message"] == "walk-forward training completed"
    assert event["progress"] == pytest.approx(0.48)


# --- governance surface -------------------------------------------------------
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
