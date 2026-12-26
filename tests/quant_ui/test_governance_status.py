"""The go-live page's evidence: existence and gate fields only, unknown when a record is missing."""
from __future__ import annotations

import ast
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

import polars as pl
import pytest

from services.quant_api.config import ApiSettings
from services.quant_api.adapters.utils import in_words
from services.quant_api.adapters.pipeline_runs import PipelineRunReader
from services.quant_api.services.governance import _DAY_REASONS, _DAY_TRACES, CONDITIONS, GovernanceService, PerformanceLeakError, _failed_day

ROOT = Path(__file__).resolve().parents[2]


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


def _health(settings: ApiSettings, **fields) -> None:
    check = {"id": "panel_integrity", "title": "Panel integrity", "status": "FAIL", "since": "2026-12-23",
             "consecutive_failures": 1, "detail": ["PANEL_VENDOR_EMPTY_NO_EVIDENCE 4"]}
    (settings.runtime_root / "paper/fresh_blind/health.json").write_text(json.dumps({
        "schema_version": "fresh_health/1", "generated_at": "2026-12-22T18:30:00+09:00",
        "stale_after": "2026-12-23T19:00:00+09:00", "overall": "FAIL", "checks": [check], "deadlines": [], **fields}))


def _run(settings: ApiSettings, day: str, panel: str = "COMPLETE") -> None:
    path = settings.runtime_root / f"paper/fresh_blind/daily/{day}_health.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_date": day, "data_status": "OK", "prediction_status": "OK", "order_generation_status": "OK",
                                "fill_status": "OK", "panel_integrity_status": panel}))
    stamp = datetime.fromisoformat(f"{day}T15:31+08:00").timestamp()
    os.utime(path, (stamp, stamp))


class _Panel:
    def sessions_since(self, first: str) -> int:
        return 151


NOW = datetime(2026, 12, 23, 1, tzinfo=timezone.utc)


def test_the_first_read_lists_every_condition_with_its_value(quant_ui_settings) -> None:
    """The page knew two of the conditions and called the rest a matter for a person."""
    _registry(quant_ui_settings)
    _health(quant_ui_settings, first_read_refusals=["the panel holds 119 of 120 sessions since 2026-05-19", "a new condition"])
    shown = GovernanceService(quant_ui_settings).status(NOW)["blindTest"]["firstRead"]
    assert len(shown["conditions"]) == len(CONDITIONS) + 1
    state = {row["id"]: (row["state"], row["value"]) for row in shown["conditions"]}
    assert state["sessions"] == ("unmet", "只有 119 个，要求 120 个")
    assert state["a new condition"] == ("unmet", None), "a condition nobody has worded still counts"
    assert state["frozen"] == ("met", None), "the script checked it and did not refuse"
    assert shown["checkedAt"].startswith("2026-12-22T18:30")


def test_a_health_record_without_the_conditions_is_not_a_missing_record(quant_ui_settings) -> None:
    """12-25: "no health check record for that day" stood on the page while that day's record existed, without the one field."""
    evals = quant_ui_settings.project_root / "configs/preregistered_evals.json"
    evals.parent.mkdir(parents=True, exist_ok=True)
    evals.write_text(json.dumps({"first_read_eligibility": {"min_fresh_trading_days": 120}}))
    _registry(quant_ui_settings)
    _run(quant_ui_settings, "2026-12-22", panel="INCOMPLETE")
    _health(quant_ui_settings)
    service = GovernanceService(quant_ui_settings, _Panel())
    state = {row["id"]: (row["state"], row["value"]) for row in service.status(NOW)["blindTest"]["firstRead"]["conditions"]}
    assert state["frozen"] == ("unknown", "健康检查还没有核对过这一项")
    # what the service measures itself is still stated: enough days are not complete days
    assert state["sessions"] == ("met", "有 151 个，要求 120 个")
    assert state["panel"] == ("unmet", "2026-12-22 运行时还不完整")
    assert state["last_run"] == ("met", "最近一次是 2026-12-22")
    assert state["access"] == ("met", "截至 2026-12-22 登记了 0 次")
    overdue = service.status(datetime(2026, 12, 24, tzinfo=timezone.utc))["blindTest"]["firstRead"]["conditions"]
    assert {row["value"] for row in overdue if row["state"] == "unknown"} == {"健康检查没有按时更新"}


def test_an_open_condition_says_who_goes_on_and_when_it_will_be_known(quant_ui_settings) -> None:
    """Six conditions only said that the record does not hold them: not who looks at them, nor when."""
    _registry(quant_ui_settings)
    _run(quant_ui_settings, "2026-12-25", panel="INCOMPLETE")
    _health(quant_ui_settings, generated_at="2026-12-25T18:30:00+09:00", stale_after="2026-12-28T19:00:00+09:00")
    saturday = datetime(2026, 12, 26, 4, tzinfo=timezone.utc)
    shown = GovernanceService(quant_ui_settings, _Panel()).status(saturday)["blindTest"]["firstRead"]
    rows = {row["id"]: row for row in shown["conditions"]}
    assert (rows["frozen"]["who"], rows["frozen"]["todo"]) == ("自动", "最早 2026-12-28 17:30（北京时间）核对。")
    assert rows["panel"]["who"] == "Claude" and "由你" in rows["panel"]["todo"]
    assert {(row["who"], row["todo"]) for row in rows.values() if row["state"] == "met"} == {(None, None)}
    assert all(row["who"] and row["todo"] for row in rows.values() if row["state"] != "met")


@pytest.mark.parametrize("refusals", [None, []])
def test_what_the_register_knows_to_fail_is_not_unknown_and_not_met(quant_ui_settings, refusals) -> None:
    """The page called S4 "unknown" and said further down that it cannot be computed."""
    register = json.loads((ROOT / "configs/register.json").read_text(encoding="utf-8"))
    register["deviations"] = [{"id": "D-F9", "title": "还缺盈利能力数据", "note": "", "blocks": "s4_ready"}]
    path = quant_ui_settings.project_root / "configs/register.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(register, ensure_ascii=False), encoding="utf-8")
    _registry(quant_ui_settings)
    _health(quant_ui_settings, first_read_refusals=refusals)
    rows = {row["id"]: row for row in GovernanceService(quant_ui_settings).status(NOW)["blindTest"]["firstRead"]["conditions"]}
    assert (rows["s4_ready"]["state"], rows["s4_ready"]["value"], rows["s4_ready"]["who"]) == ("unmet", "还缺盈利能力数据（D-F9）", "Claude")


@pytest.mark.parametrize(("answered", "who"), [(None, "你"), ("2026-12-27", "Claude")])
def test_work_that_waits_for_an_answer_says_so(quant_ui_settings, answered, who) -> None:
    """The page asked Claude to fill gaps whose corrections were ready and waited for the owner."""
    path = quant_ui_settings.project_root / "configs/register.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"deviations": [{"id": "D-F10", "title": "缺日线", "note": "", "blocks": "panel", "decision": "repair"}],
                                "decisions": [{"id": "repair", "answered": answered}]}, ensure_ascii=False), encoding="utf-8")
    _registry(quant_ui_settings)
    _health(quant_ui_settings, first_read_refusals=None)
    panel = next(row for row in GovernanceService(quant_ui_settings).status(NOW)["blindTest"]["firstRead"]["conditions"] if row["id"] == "panel")
    assert (panel["state"], panel["value"], panel["who"]) == ("unmet", "缺日线（D-F10）", who)
    assert ("更正已经备好" in panel["todo"]) == (who == "你")


def test_the_registry_says_what_it_does_not_hold_yet(quant_ui_settings) -> None:
    """The registry of the evening before stood beside the run of today as if both were of the same hour."""
    calendar = quant_ui_settings.runtime_root / "data/u0/pit/trading_calendar.parquet"
    calendar.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": [date(2026, 9, 30), date(2026, 10, 9)], "is_open": [True, True]}).write_parquet(calendar)
    days = [{"trade_date": day, "valid_shadow_day": True} for day in ("2026-09-30", "2026-10-01", "2026-10-09")]
    _registry(quant_ui_settings, days=days)
    _run(quant_ui_settings, "2026-12-22")
    service = GovernanceService(quant_ui_settings)
    shown = service.status(NOW)["blindTest"]
    assert shown["recordedSessions"] == 2, "a holiday has a row, but it is no day of the test"
    assert shown["laterRun"] is None
    _run(quant_ui_settings, "2026-12-23")
    assert service.status(datetime(2026, 12, 23, 9, tzinfo=timezone.utc))["blindTest"]["laterRun"] == "2026-12-23"


def test_every_condition_of_the_first_read_has_words_here() -> None:
    source = (ROOT / "scripts/fresh_blind_status.py").read_text(encoding="utf-8")
    check = next(node for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.FunctionDef) and node.name == "first_read_refusals")
    holds = next(node.value for node in ast.walk(check) if isinstance(node, ast.Assign)
                 and getattr(node.targets[0], "id", None) == "holds")
    assert len(holds.keys) == len(CONDITIONS), "one entry for each registered condition"
    lines = ["".join(part.value if isinstance(part, ast.Constant) else "7" for part in getattr(key, "values", [key]))
             for key in holds.keys]
    matched = [[condition.id for condition in CONDITIONS if in_words(line, condition.refusals)["text"] != line] for line in lines]
    assert sorted(matched) == sorted([condition.id] for condition in CONDITIONS)
    for line in ("unknown sessions have no scores made by segments", "the first eligible date is unknown", "the last run was never", "logged evaluations that may touch the period: unknown"):
        assert any(in_words(line, condition.refusals)["text"] != line for condition in CONDITIONS)


def test_governance_refuses_to_publish_performance(quant_ui_settings) -> None:
    _registry(quant_ui_settings)
    service = GovernanceService(quant_ui_settings)
    service.status()  # a day's free-text reason is never copied, so it cannot leak
    _certificate(quant_ui_settings, certificate="S1 Sharpe 1.2")
    with pytest.raises(PerformanceLeakError):
        service.status()


@pytest.mark.parametrize(("day", "shown"), [
    ({"trade_date": "2026-12-24", "valid_shadow_day": False,
      "invalid_reason": "data_status=FAILED;failed_job_count=2;order_status=BLOCKED_UPSTREAM;stale_panel_sessions_behind=2;missing_order_files"},
     {"date": "2026-12-24", "reason": "行情没有更新，没有下单，行情落后 2 个交易日"}),
    ({"trade_date": "2026-12-24", "valid_shadow_day": False, "invalid_reason": "failed_job_count=1"}, {"date": "2026-12-24", "reason": "有 1 步没有成功"}),
    ({"trade_date": "2026-12-24", "valid_shadow_day": False, "invalid_reason": "sharpe=1.2"}, {"date": "2026-12-24", "reason": "登记的原因没有归类"}),
    ({"trade_date": "2026-12-24", "valid_shadow_day": False, "invalid_reason": ""}, {"date": "2026-12-24", "reason": "登记没有写原因"}),
    ({"trade_date": "2026-12-24", "valid_shadow_day": True, "invalid_reason": ""}, None),
])
def test_a_day_that_did_not_count_says_why(day, shown):
    assert _failed_day([day], []) == shown


def test_a_day_with_one_failed_step_names_the_step(quant_ui_settings) -> None:
    """12-25: "the cause was not classified" stood beside a card that named it."""
    _run(quant_ui_settings, "2026-12-25", panel="INCOMPLETE")
    runs = PipelineRunReader(quant_ui_settings.runtime_root / "paper/fresh_blind/daily").runs(datetime(2026, 12, 26, tzinfo=timezone.utc))
    day = {"trade_date": "2026-12-25", "valid_shadow_day": False, "invalid_reason": "failed_job_count=1"}
    assert _failed_day([day], runs) == {"date": "2026-12-25", "reason": "有 1 步没有成功：行情完整性"}


def test_every_reason_the_registry_can_write_has_words_here() -> None:
    source = (ROOT / "scripts/shadow_day_registry.py").read_text(encoding="utf-8")
    written = [node.args[0] for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr == "append" and getattr(node.func.value, "id", None) == "reasons"]
    codes = ["".join(part.value if isinstance(part, ast.Constant) else "7" for part in getattr(node, "values", [node])) for node in written]
    assert len(codes) >= 16
    assert [code for code in [*codes, "schema_hash_drift(!=ab12)"] if in_words(code, (*_DAY_REASONS, *_DAY_TRACES))["text"] == code] == []
