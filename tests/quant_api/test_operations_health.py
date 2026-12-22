"""The operations view must never report health it cannot prove.

The daily paper pipeline produced no orders for 97 runs while the only signal was
a text file, so each test below is a way the view could have stayed green.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.services.operations_health import OperationsHealthService

CHINA = ZoneInfo("Asia/Shanghai")
#: Tuesday evening, after the healthcheck has judged that day's run.
NOW = datetime(2026, 12, 22, 20, 0, tzinfo=CHINA)
INTEGRITY_OK = {"status": "OK", "problems": [], "window": ["2026-05-19", "2026-12-21"]}


@pytest.fixture
def service(tmp_path: Path) -> OperationsHealthService:
    runtime = tmp_path / "QuantAgent" / "runtime"
    (runtime / "paper/fresh_blind/daily").mkdir(parents=True)
    result = OperationsHealthService(ApiSettings(
        project_root=runtime.parent, runtime_root=runtime,
        cache_root=runtime / "cache", jobs_root=runtime / "jobs"))
    _calendar(result, last=date(2026, 12, 31))
    return result


def _calendar(service: OperationsHealthService, *, last: date) -> None:
    path = service.settings.runtime_root / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    days = [date(2026, 7, 1) + timedelta(days=n) for n in range((last - date(2026, 7, 1)).days + 1)]
    days = [day for day in days if day.weekday() < 5]
    pl.DataFrame({"trade_date": days, "is_open": [True] * len(days)}).write_parquet(path)


def _record(service: OperationsHealthService, day: str, *, weights: dict | None = None, **status: object) -> Path:
    fields = {"data_status": "OK", "prediction_status": "OK", "order_generation_status": "OK",
              "fill_status": "OK", "panel_integrity_status": "OK", **status}
    path = service.runs.records_dir / f"{day}_health.json"
    path.write_text(json.dumps({
        "run_date": day, **fields,
        "steps": {"freshness": {"integrity": INTEGRITY_OK}, "weights": weights or {"status": "OK"}},
    }), encoding="utf-8")
    stamp = datetime.fromisoformat(f"{day}T15:31").replace(tzinfo=CHINA).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def _failed(service: OperationsHealthService, day: str, error: str) -> None:
    _record(service, day, order_generation_status="FAILED", fill_status="FAILED",
            weights={"status": "FAILED", "error": error})


def test_a_complete_run_is_healthy(service: OperationsHealthService) -> None:
    """Positive control: the view can say healthy, so the refusals below mean something."""
    _record(service, "2026-12-22")
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["outage"], pipeline["cause"]) == ("healthy", None, None)


def _missing_directory(service: OperationsHealthService) -> None:
    service.runs.records_dir.rmdir()


def _no_records(service: OperationsHealthService) -> None:
    (service.runs.records_dir / "cron.log").write_text("started\n", encoding="utf-8")


def _truncated(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22").write_text('{"run_date": "2026-12-22", "data_sta', encoding="utf-8")


def _wrong_date(service: OperationsHealthService) -> None:
    source = _record(service, "2026-12-21")
    (service.runs.records_dir / "2026-12-22_health.json").write_text(source.read_text(), encoding="utf-8")


def _no_run_today(service: OperationsHealthService) -> None:
    _record(service, "2026-12-21")


def _integrity_not_measured(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22", panel_integrity_status=None)


def _new_vocabulary(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22", fill_status="DONE")


@pytest.mark.parametrize("arrange", [
    _missing_directory, _no_records, _truncated, _wrong_date, _no_run_today,
    _integrity_not_measured, _new_vocabulary,
])
def test_missing_or_unreadable_evidence_is_unknown(service: OperationsHealthService, arrange) -> None:
    arrange(service)
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "unknown"
    assert pipeline["reason"]
    assert pipeline["nextAction"]["text"]


def test_a_run_not_yet_due_is_not_reported_missing(service: OperationsHealthService) -> None:
    _record(service, "2026-12-21")
    assert service.view(NOW.replace(hour=9))["pipeline"]["status"] == "healthy"


@pytest.mark.parametrize("status", ["PARTIAL", "FAILED", "BLOCKED_UPSTREAM", "FIDELITY_CERT_FAILED"])
def test_anything_short_of_every_candidate_is_a_failed_run(service: OperationsHealthService, status: str) -> None:
    _record(service, "2026-12-22", order_generation_status=status, fill_status=status)
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "failed"
    assert pipeline["outage"]["runs"] == 1


def test_incomplete_panel_is_degraded_with_readable_problems(service: OperationsHealthService) -> None:
    path = _record(service, "2026-12-22", panel_integrity_status="INCOMPLETE")
    record = json.loads(path.read_text())
    record["panel_integrity_problems"] = ["INTERIOR_HOLES_UNEXPLAINED 946 (42 symbols)", "SOMETHING_NEW 3"]
    path.write_text(json.dumps(record), encoding="utf-8")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "degraded"
    texts = [item["text"] for item in pipeline["panel"]["problems"]]
    assert "42" in texts[0] and "946" in texts[0]
    assert texts[1] == "SOMETHING_NEW 3"  # an unmapped code is shown as recorded, not dropped


def test_outage_and_cause_are_counted_separately(service: OperationsHealthService) -> None:
    _record(service, "2026-12-15")
    _failed(service, "2026-12-16", "module 'x' has no attribute '_apply_delay'")
    for day, holes in (("2026-12-17", 9), ("2026-12-18", 8), ("2026-12-21", 7), ("2026-12-22", 6)):
        _failed(service, day, f"execution_trace_error:missing_execution_bar {holes}")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["outage"] == {"since": "2026-12-16", "runs": 5, "unreadableRuns": 0,
                                  "lastCompletedRun": "2026-12-15"}
    assert (pipeline["cause"]["code"], pipeline["cause"]["since"], pipeline["cause"]["runs"]) == (
        "missing_execution_bar", "2026-12-17", 4)


def test_an_unreadable_run_does_not_end_an_outage(service: OperationsHealthService) -> None:
    _record(service, "2026-12-18")
    _record(service, "2026-12-21").write_text("not json", encoding="utf-8")
    _failed(service, "2026-12-22", "boom")
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["outage"]["runs"], pipeline["outage"]["unreadableRuns"]) == (2, 1)
    assert pipeline["cause"]["code"] == "unclassified"
    assert pipeline["cause"]["detail"] == "boom"


def test_per_candidate_failures_are_merged_without_candidate_results(service: OperationsHealthService) -> None:
    row = {"symbol": "000001.SZ", "reason": "missing_execution_bar", "sessions": 3,
           "first": "2026-12-01", "last": "2026-12-03"}
    _record(service, "2026-12-22", order_generation_status="PARTIAL", fill_status="PARTIAL", weights={
        "status": "PARTIAL",
        "books": {"S1": {"status": "OK", "n_holdings": 10, "failed_orders": 4, "weights_hash": "cafe"},
                  "S2": {"status": "FAILED", "error": "ValueError: missing_execution_bar", "blocking": [row]},
                  "S3": {"status": "FAILED", "error": "ValueError: missing_execution_bar", "blocking": [row]}}})
    view = service.view(NOW)
    assert view["pipeline"]["cause"]["blocking"] == [row]
    body = json.dumps(view)
    assert not [name for name in ("n_holdings", "weights_hash", "cafe", "S1", "S2") if name in body]


def test_a_later_alert_contradicts_a_clean_record(service: OperationsHealthService) -> None:
    record = _record(service, "2026-12-22")
    alert = service.settings.runtime_root / "paper/fresh_blind/ALERT.txt"
    alert.write_text("2026-12-22T18:30:03\nLEDGER_CHAIN_BROKEN at record 12\n", encoding="utf-8")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "degraded"
    assert pipeline["alert"]["problems"] == ["LEDGER_CHAIN_BROKEN at record 12"]
    before_run = record.stat().st_mtime - 3600
    os.utime(alert, (before_run, before_run))
    assert service.view(NOW)["pipeline"]["status"] == "healthy"


def _panel(service: OperationsHealthService, through: date) -> None:
    path = service.settings.runtime_root / "data/v7/silver/market_panel/market_panel.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": [through - timedelta(days=1), through], "close": [1.0, 2.0]}).write_parquet(path)


@pytest.mark.parametrize(("hour", "through", "status", "behind"), [
    (20, date(2026, 12, 21), "current", 0),
    (20, date(2026, 12, 17), "late", 2),
    # Before the daily run starts, yesterday's bars are not overdue yet.
    (9, date(2026, 12, 18), "current", 0),
])
def test_a_daily_dataset_is_judged_by_what_the_last_run_needed(
    service: OperationsHealthService, hour: int, through: date, status: str, behind: int,
) -> None:
    _panel(service, through)
    row = next(item for item in service.view(NOW.replace(hour=hour))["datasets"] if item["id"] == "market_panel")
    assert (row["status"], row["sessionsBehind"]) == (status, behind)
    assert row["coveredThrough"] == through.isoformat()


def test_absent_or_unreadable_datasets_are_unknown(service: OperationsHealthService) -> None:
    broken = service.settings.runtime_root / "data/u0/pit/st_manifest_v2.json"
    broken.write_text("{}", encoding="utf-8")
    rows = service.view(NOW)["datasets"]
    assert {row["status"] for row in rows} == {"unknown"}
    assert all(row["coveredThrough"] is None and row["detail"] for row in rows)


@pytest.mark.parametrize(("last", "status", "left"), [
    (date(2027, 12, 31), "ok", 268), (date(2026, 12, 31), "urgent", 7), (date(2026, 12, 21), "expired", 0),
])
def test_calendar_deadline(service: OperationsHealthService, last: date, status: str, left: int) -> None:
    _calendar(service, last=last)
    _panel(service, date(2026, 12, 21))
    view = service.view(NOW)
    assert (view["deadlines"][0]["status"], view["deadlines"][0]["sessionsLeft"]) == (status, left)
    # Once the calendar has run out, "0 sessions behind" would be a claim about nothing.
    panel = next(item for item in view["datasets"] if item["id"] == "market_panel")
    assert panel["status"] == ("unknown" if status == "expired" else "current")


def test_missing_calendar_is_unknown(service: OperationsHealthService) -> None:
    (service.settings.runtime_root / "data/u0/pit/trading_calendar.parquet").unlink()
    deadline = service.view(NOW)["deadlines"][0]
    assert (deadline["status"], deadline["date"], deadline["sessionsLeft"]) == ("unknown", None, None)
