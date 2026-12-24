"""H-031 Track U0: schema/provenance/PIT contract over the produced artifacts.

Guarded skip-if-absent so the suite passes in a clean CI checkout, while giving
real coverage where the artifacts have been generated. Never asserts anything
about candidate performance.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
U0 = REPO / "runtime/data/u0"
PIT_AVAIL = U0 / "pit_field_availability.json"
READINESS = U0 / "full_universe_readiness_certificate.json"

VALID_READINESS_STATES = {
    "FULL_UNIVERSE_DATA_READY", "FULL_UNIVERSE_DATA_NOT_READY_COVERAGE",
    "FULL_UNIVERSE_DATA_NOT_READY_PIT", "FULL_UNIVERSE_DATA_NOT_READY_PROVIDER",
    "FULL_UNIVERSE_DATA_NOT_READY_INTEGRATION",
}


def test_security_master_marks_missing_pit_fields_blocked_not_false() -> None:
    """Each mandatory PIT field is either sourced with evidence or BLOCKED_BY_DATA.

    The point is that no field may be silently absent or defaulted to false. A
    field that HAS been sourced states what backs it (row counts and provider);
    one that has not says BLOCKED_BY_DATA and why.
    """
    if not PIT_AVAIL.exists():
        pytest.skip("pit_field_availability not generated")
    payload = json.loads(PIT_AVAIL.read_text())
    avail = payload["pit_field_availability"]
    mandatory = ("listing_date", "delisting_date", "trading_calendar", "price_limit_regime",
                 "ipo_special_limit", "corporate_action_identity", "suspension_intervals",
                 "st_intervals")
    for field in mandatory:
        status = str(avail[field])
        assert status, field
        assert status.startswith(("AVAILABLE", "BLOCKED_BY_DATA")), (field, status)
        if status.startswith("BLOCKED_BY_DATA"):
            # a blocker must say what is missing, not just that something is
            assert len(status) > len("BLOCKED_BY_DATA"), field
    assert set(payload["blocked_fields"]) == {
        f for f in mandatory if str(avail[f]).startswith("BLOCKED_BY_DATA")}


def test_readiness_decision_uses_the_defined_state_vocabulary() -> None:
    if not READINESS.exists():
        pytest.skip("readiness certificate not generated")
    cert = json.loads(READINESS.read_text())
    assert cert["data_readiness_state"] in VALID_READINESS_STATES
    # training is permitted only in the READY state
    assert cert["training_permitted"] == (cert["data_readiness_state"] == "FULL_UNIVERSE_DATA_READY")


def test_readiness_certificate_carries_no_performance() -> None:
    if not READINESS.exists():
        pytest.skip("readiness certificate not generated")
    import re
    text = READINESS.read_text().lower()
    assert not re.search(r"\b(nav|sharpe|cagr|drawdown|calmar|sortino|pnl)\b", text)


def test_readiness_reports_panel_quality_with_panel_hash() -> None:
    """The assembled panel is structurally gated and content-hashed.

    The structural gates moved out of the certificate into the validation report
    when they stopped being hardcoded constants, so the certificate now names the
    checks it consumed and carries their verdicts.
    """
    if not READINESS.exists():
        pytest.skip("readiness certificate not generated")
    cert = json.loads(READINESS.read_text())
    quality = cert["gates"]["quality"]
    for check in ("duplicate_symbol_date", "post_delisting_rows", "null_close",
                  "suspension_representation", "adjustment_is_raw",
                  "volume_unit_is_shares", "amount_volume_units"):
        assert check in quality["verdicts"], check
        # a check that never ran can never be reported as a pass
        assert quality["verdicts"][check] in {"PASS", "FAIL", "WARN", "NOT_RUN"}
    assert cert["panel_sha256"]
    assert "quality" in cert["gate_pass"]
    # the declared semantics travel with the certificate, not as prose
    assert quality["volume_unit"] == "shares"
    assert "raw" in str(quality["adjustment_method"]).lower()


def test_survivorship_bias_is_quantified_not_hidden() -> None:
    """Delisted coverage is stated as a measured ratio, never omitted."""
    if not READINESS.exists():
        pytest.skip("readiness certificate not generated")
    coverage = json.loads(READINESS.read_text())["gates"]["coverage"]
    by_status = coverage.get("by_status", {})
    assert "delisted" in by_status, "a universe that hides delisted names is survivorship-biased"
    delisted = by_status["delisted"]
    assert delisted["total"] > 0
    assert 0 <= delisted["covered"] <= delisted["total"]
