"""Cycle 33: the health record a UI can read (docs/OPERATIONS.md section 1)."""

from __future__ import annotations

import importlib.util
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
TODAY = date(2026, 12, 22)


@pytest.fixture()
def health(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("fresh_health_under_test",
                                                  SCRIPTS / "fresh_blind_healthcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, pit = tmp_path / "fresh_blind", tmp_path / "pit"
    (root / "daily").mkdir(parents=True)
    pit.mkdir()
    for name, value in {"REPO": tmp_path, "ROOT": root, "PIT": pit, "ALERT": root / "ALERT.txt",
                        "LEDGER": root / "ledger.jsonl", "LOG": root / "healthcheck.log",
                        "HEALTH": root / "health.json", "PANEL": tmp_path / "panel.parquet",
                        "CERT": tmp_path / "cert.json"}.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.chdir(tmp_path)
    return module


def _calendar(health, last="2027-12-31", quality="OK", **manifest):
    days = pd.bdate_range("2026-12-01", last).difference([pd.Timestamp("2027-01-01")])
    pd.DataFrame({"trade_date": days, "is_open": True, "quality_status": [
        "OK" if d.year == 2026 else quality for d in days]}).to_parquet(health.PIT / "trading_calendar.parquet")
    (health.PIT / "trading_calendar_manifest.json").write_text(json.dumps(manifest))


def _record(day, order="OK", candidates=None, failed=0):
    return {"kind": "daily_run", "run_date": day, "order_generation_status": order,
            "data_status": "OK", "prediction_status": "OK", "failed_job_count": failed,
            **({"candidate_status": candidates} if candidates else {})}


def test_calendar_expiry_was_invisible_and_is_now_a_deadline(health) -> None:
    """The live table on 2026-12-22 ended on 2026-12-31 and nothing said so."""
    _calendar(health, last="2026-12-31")
    one, deadline = health.calendar_check(TODAY)
    assert one["status"] == "FAIL" and one["detail"] == ["CALENDAR_EXPIRES 2026-12-31 (9 days)"]
    assert (deadline["date"], deadline["days_remaining"]) == ("2026-12-31", 9)
    assert health.calendar_check(date(2026, 12, 10))[0]["status"] == "WARN"
    _calendar(health)
    assert health.calendar_check(TODAY)[0]["status"] == "OK"


def test_calendar_conflict_and_overdue_confirmation(health) -> None:
    _calendar(health, conflict="2027 differs from the vendor")
    assert health.calendar_check(TODAY)[0]["status"] == "FAIL"
    _calendar(health, quality="PROVISIONAL_STATE_COUNCIL_NOTICE")
    assert health.calendar_check(TODAY)[0]["status"] == "OK"
    late = health.calendar_check(date(2026, 12, 28))[0]
    assert late["status"] == "WARN" and "CALENDAR_PROVISIONAL" in late["detail"][0]
    (health.PIT / "trading_calendar.parquet").unlink()
    assert health.calendar_check(TODAY)[0]["status"] == "FAIL"


def test_candidates_report_their_own_blockers_and_streaks(health) -> None:
    ok, bad = {"S1": "OK", "S2": "OK"}, {"S1": "FAILED", "S2": "OK"}
    records = [_record("2026-11-25", candidates=ok), _record("2026-11-26", "FAILED", failed=1),
               _record("2026-12-22", "PARTIAL", bad, failed=1)]
    blocking = [{"symbol": "300029.SZ", "reason": "missing_execution_bar", "sessions": 111,
                 "first": "2026-07-10", "last": "2026-12-21"}]
    (health.ROOT / "daily/2026-12-22_health.json").write_text(json.dumps({"steps": {"weights": {
        "books": {"S1": {"status": "FAILED", "blocking": blocking}, "S2": {"status": "OK"}}}}}))
    s1, s2 = health.candidate_checks(records)
    assert s1["status"] == "FAIL" and s1["evidence"]["blocking"] == blocking
    # the run before per-candidate records existed counts through the overall order status
    assert (s1["since"], s1["consecutive_failures"]) == ("2026-11-26", 2)
    assert s2["status"] == "OK" and "since" not in s2
    old = health.candidate_checks(records[:2])
    assert [c["id"] for c in old] == ["orders"] and old[0]["since"] == "2026-11-26"


def test_streaks_count_days_and_reset(health) -> None:
    def write(day, hour, fail):
        now = datetime(2026, 12, day, hour)
        return health.write_health([health.check("x", "X", fail)], [], now)["checks"][0]
    assert write(21, 13, ["a"])["consecutive_failures"] == 1
    assert write(21, 18, ["a"])["consecutive_failures"] == 1              # same day
    third = write(22, 13, ["b"])
    assert (third["since"], third["consecutive_failures"]) == ("2026-12-21", 2)
    good = write(23, 13, [])
    assert (good["status"], good["since"], good["consecutive_failures"]) == ("OK", "2026-12-23", 0)
    assert write(24, 13, [])["since"] == "2026-12-23"


def test_evidence_age_is_judged_per_exchange(health) -> None:
    assert health.evidence_check(TODAY)["status"] == "WARN"                # never read
    (health.PIT / "suspension_exchange").mkdir()
    (health.PIT / "delisting_fresh").mkdir()
    (health.PIT / "delisting_fresh/delisting_manifest.json").write_text(
        json.dumps({"generated": "2026-12-22T00:00:00+00:00"}))

    def status(sse, szse):
        (health.PIT / "suspension_exchange/suspension_manifest.json").write_text(
            json.dumps({"last_read": {"SSE": sse, "SZSE": szse}}))
        return health.evidence_check(TODAY)["status"]
    assert status("2026-12-22", "2026-12-21") == "OK"
    assert status("2026-12-22", "2026-12-16") == "WARN"
    assert status("2026-12-22", "2026-12-01") == "FAIL"


def _run_main(health, monkeypatch, integrity=()):
    pd.DataFrame({"trade_date": [pd.Timestamp(date.today())]}).to_parquet(health.PANEL)
    health.CERT.write_text(json.dumps({"passes": True}))
    pd.DataFrame({"trade_date": pd.date_range("2026-12-01", "2099-12-31")}).to_parquet(
        health.PIT / "trading_calendar.parquet")
    monkeypatch.setattr(health, "verify_chain", lambda: (True, 1))
    monkeypatch.setattr(health, "panel_integrity_problems", lambda: (list(integrity), {}))
    monkeypatch.setattr(health, "evidence_check", lambda today: health.check("exchange_evidence", "x"))
    monkeypatch.setattr(health, "calendar_check", lambda today: (
        health.check("trading_calendar", "x"), {"id": "trading_calendar_expiry"}))
    health.LEDGER.write_text(json.dumps(_record(str(date.today()), candidates={"S1": "OK"})) + "\n")
    code = health.main()
    return code, json.loads(health.HEALTH.read_text())


def test_main_writes_the_documented_schema(health, monkeypatch) -> None:
    health.ALERT.write_text("old")
    code, out = _run_main(health, monkeypatch)
    assert code == 0 and not health.ALERT.exists() and out["overall"] == "OK"
    assert set(out) == {"schema_version", "generated_at", "stale_after", "overall",
                        "last_without_failures", "checks", "deadlines", "blinding"}
    assert out["schema_version"] == "fresh_health/1"
    for one in out["checks"]:
        assert set(one) == {"id", "title", "status", "since", "consecutive_failures", "detail",
                            "evidence"}
    assert {"ledger_chain", "daily_run_recent", "daily_run", "candidate_S1", "panel_freshness",
            "panel_integrity", "fidelity_certificate", "trading_calendar",
            "exchange_evidence"} == {c["id"] for c in out["checks"]}
    code, out = _run_main(health, monkeypatch, ["PANEL_INTERIOR_HOLES_UNEXPLAINED 1"])
    assert code == 1 and out["overall"] == "FAIL"
    assert "PANEL_INTERIOR_HOLES_UNEXPLAINED 1" in health.ALERT.read_text()


def test_a_crash_is_a_failure_on_record(health, monkeypatch) -> None:
    monkeypatch.setattr(health, "collect", lambda today: 1 / 0)
    assert health.main() == 1
    out = json.loads(health.HEALTH.read_text())
    assert [c["id"] for c in out["checks"]] == ["healthcheck"] and out["overall"] == "FAIL"
    assert health.ALERT.exists()


def test_the_0600_chain_refreshes_evidence_before_and_repairs_holes_after() -> None:
    text = (SCRIPTS / "catchup_supervisor.sh").read_text()
    order = [text.index(x) for x in (
        "\nrefresh_evidence calendar", "\nrefresh_evidence delistings", "\nrefresh_evidence halts",
        "$PY scripts/catchup_panel_chunked.py", "scripts/repair_panel_holes.py --allow-network --apply",
        "bash scripts/auto_repair_20260715.sh --from-catchup")]
    assert order == sorted(order)
