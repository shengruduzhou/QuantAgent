"""The operations view must never report health it cannot prove.

The daily paper pipeline produced no orders for 97 runs while the only signal was
a text file, so each test below is a way the view could have stayed green.
"""
from __future__ import annotations

import ast
from datetime import date, datetime, timedelta
import importlib
import inspect
import json
import os
import re
from pathlib import Path
import textwrap
from zoneinfo import ZoneInfo

import pandas as pd
import polars as pl
import pytest

from quantagent.data.ashare.calendar_notices import MAX_SESSIONS_BEHIND, sessions_behind
from quantagent.data.ashare.session_gaps import panel_integrity
from services.quant_api.adapters.pipeline_runs import stage_state
from services.quant_api.config import ApiSettings
from services.quant_api.language import translate
from scripts import score_segments
from services.quant_api.services.operations_health import _CHECKS, _FINDINGS, DATASETS, OperationsHealthService
from tests.data.test_fresh_health_record import _record_of_a_good_run

ROOT = Path(__file__).resolve().parents[2]
CHINA = ZoneInfo("Asia/Shanghai")
#: Tuesday evening, after the healthcheck has judged that day's run.
NOW = datetime(2026, 12, 22, 20, 0, tzinfo=CHINA)
INTEGRITY_OK = {"status": "COMPLETE", "problems": [], "window": ["2026-05-19", "2026-12-21"]}


@pytest.fixture
def service(tmp_path: Path) -> OperationsHealthService:
    runtime = tmp_path / "QuantAgent" / "runtime"
    (runtime / "paper/fresh_blind/daily").mkdir(parents=True)
    result = OperationsHealthService(ApiSettings(
        project_root=runtime.parent, runtime_root=runtime,
        cache_root=runtime / "cache", jobs_root=runtime / "jobs"))
    _calendar(result, last=date(2026, 12, 31))
    _healthcheck(result)
    return result


def _calendar(service: OperationsHealthService, *, last: date) -> None:
    path = service.settings.runtime_root / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    days = [date(2026, 7, 1) + timedelta(days=n) for n in range((last - date(2026, 7, 1)).days + 1)]
    days = [day for day in days if day.weekday() < 5]
    pl.DataFrame({"trade_date": days, "is_open": [True] * len(days)}).write_parquet(path)


def _record(service: OperationsHealthService, day: str, *, weights: dict | None = None,
            data: dict | None = None, scoring: dict | None = None, **status: object) -> Path:
    fields = {"data_status": "OK", "prediction_status": "OK", "order_generation_status": "OK",
              "fill_status": "OK", "panel_integrity_status": "COMPLETE", **status}
    path = service.runs.records_dir / f"{day}_health.json"
    path.write_text(json.dumps({
        "run_date": day, **fields,
        "steps": {"data": data or {"status": "OK"}, "freshness": {"integrity": INTEGRITY_OK},
                  "scoring": scoring or {"status": "OK"}, "weights": weights or {"status": "OK"}},
    }), encoding="utf-8")
    return _written_at(path, day)


def _written_at(path: Path, day: str) -> Path:
    stamp = datetime.fromisoformat(f"{day}T15:31").replace(tzinfo=CHINA).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def _check(check_id: str, status: str, *detail: str, since: str = "2026-12-20", days: int = 3) -> dict:
    return {"id": check_id, "title": f"title of {check_id}", "status": status, "detail": list(detail),
            "evidence": {}, "since": since, "consecutive_failures": days}


def _healthcheck(service: OperationsHealthService, *checks: dict, **fields: object) -> None:
    """A fresh_health/1 record from that evening; without arguments every check passed."""
    rows = [_check("ledger_chain", "OK", days=0), *checks]
    worst = next(state for state in ("FAIL", "WARN", "OK") if state in {row["status"] for row in rows})
    service.health_record.write_text(json.dumps({
        "schema_version": "fresh_health/1", "generated_at": "2026-12-22T18:30:00+09:00",
        "stale_after": "2026-12-23T19:00:00+09:00", "overall": worst, "last_without_failures": None,
        "checks": rows, "deadlines": [], **fields}), encoding="utf-8")


def _snapshot(service: OperationsHealthService, day: str) -> None:
    path = service.settings.runtime_root / f"data/u0/eod_snapshots/published/{day}/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"session": day}))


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
    path = _record(service, "2026-12-22")
    path.write_text('{"run_date": "2026-12-22", "data_sta', encoding="utf-8")
    _written_at(path, "2026-12-22")


def _written_in_the_future(service: OperationsHealthService) -> None:
    _written_at(_record(service, "2026-12-22"), "2026-12-23")


def _wrong_date(service: OperationsHealthService) -> None:
    source = _record(service, "2026-12-21")
    path = service.runs.records_dir / "2026-12-22_health.json"
    path.write_text(source.read_text(), encoding="utf-8")
    _written_at(path, "2026-12-22")


def _no_run_today(service: OperationsHealthService) -> None:
    _record(service, "2026-12-21")


def _integrity_not_measured(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22", panel_integrity_status=None)


def _new_vocabulary(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22", fill_status="DONE")


def _complete_run_but(**fields: object):
    def arrange(service: OperationsHealthService) -> None:
        _record(service, "2026-12-22")
        _healthcheck(service, **fields)
    return arrange


def _no_healthcheck(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22")
    service.health_record.unlink()


def _truncated_healthcheck(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22")
    service.health_record.write_text(service.health_record.read_text()[:80], encoding="utf-8")


@pytest.mark.parametrize("arrange", [
    _missing_directory, _no_records, _truncated, _wrong_date, _no_run_today,
    _integrity_not_measured, _new_vocabulary, _no_healthcheck, _truncated_healthcheck, _written_in_the_future,
    pytest.param(_complete_run_but(stale_after="2026-12-22T19:30:00+08:00"), id="overdue"),
    pytest.param(_complete_run_but(stale_after="2026-12-23T19:00:00"), id="no_timezone"),
    pytest.param(_complete_run_but(stale_after=None), id="no_expiry"),
    pytest.param(_complete_run_but(generated_at="2027-10-18T18:30:00+09:00", stale_after="2027-10-19T19:00:00+09:00"),
                 id="from_the_future"),
    pytest.param(_complete_run_but(generated_at="2026-12-22T18:30:00"), id="generated_without_timezone"),
    pytest.param(_complete_run_but(deadlines=[{"id": "x", "date": "soon", "days_remaining": 1, "action": "y"}]),
                 id="deadline_without_a_date"),
    pytest.param(_complete_run_but(schema_version="fresh_health/2"), id="other_schema"),
    pytest.param(_complete_run_but(overall="GREEN"), id="new_status"),
    pytest.param(_complete_run_but(checks=[]), id="no_checks"),
])
def test_missing_or_unreadable_evidence_is_unknown(service: OperationsHealthService, arrange) -> None:
    arrange(service)
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "unknown"
    assert pipeline["reason"]
    assert pipeline["todo"].startswith("需要处理")


@pytest.mark.parametrize("name", ["2027-01-04", "2026-12-23", "2026-13-99"])
def test_a_record_of_a_day_that_has_not_been_hides_nothing(service: OperationsHealthService, name: str) -> None:
    _failed(service, "2026-12-22", "boom")
    good = _record(service, "2026-12-21")
    (service.runs.records_dir / f"{name}_health.json").write_text(good.read_text().replace("2026-12-21", name))
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["latestRun"]["runDate"]) == ("failed", "2026-12-22")
    assert (pipeline["outage"]["since"], pipeline["cause"]["detail"]) == ("2026-12-22", "boom")


def test_a_run_not_yet_due_is_not_reported_missing(service: OperationsHealthService) -> None:
    _record(service, "2026-12-21")
    _healthcheck(service, generated_at="2026-12-21T18:30:00+09:00", stale_after="2026-12-22T19:00:00+09:00")
    assert service.view(NOW.replace(hour=9))["pipeline"]["status"] == "healthy"


@pytest.mark.parametrize("status", ["PARTIAL", "FAILED", "BLOCKED_UPSTREAM", "FIDELITY_CERT_FAILED"])
def test_anything_short_of_every_candidate_is_a_failed_run(service: OperationsHealthService, status: str) -> None:
    _record(service, "2026-12-22", order_generation_status=status, fill_status=status)
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "failed"
    assert (pipeline["outage"]["since"], pipeline["outage"]["sessions"]) == ("2026-12-22", 1)


def test_an_incomplete_panel_is_not_a_healthy_run(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22", panel_integrity_status="INCOMPLETE")
    assert service.view(NOW)["pipeline"]["status"] == "degraded"


def test_a_run_that_finished_and_the_check_that_failed_are_one_sentence(service: OperationsHealthService) -> None:
    """2026-12-25: "completed" beside "failed: a step of the run failed", and nobody could say which step."""
    _record(service, "2026-12-22", panel_integrity_status="INCOMPLETE")
    _healthcheck(service, _check("daily_run", "FAIL", "LAST_RUN_HAD_FAILURES (2026-12-22: data=OK pred=OK orders=OK)", since="2026-08-10", days=97),
                 _check("panel_integrity", "FAIL", "PANEL_INTERIOR_HOLES_UNEXPLAINED 240 (5 symbols)", since="2026-12-18", days=9))
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["reason"]) == ("failed", "运行跑完了，但 1 项检查失败：行情完整性")
    # Whether its cure is found and what the owner is asked about it stands in the register (``settles``), and the page adds it from there.
    assert pipeline["todo"] == "不用动手修，选股和模拟成交照常。"
    (finding,) = pipeline["healthcheck"]["findings"]
    assert finding["details"][0]["text"] == "5 只股票共有 240 个无法解释的缺失交易日"
    assert (finding["since"], finding["sessions"]) == ("2026-12-18", 3)  # Friday to Tuesday; the weekend is no trading day


def test_a_reminder_beside_a_failure_is_counted_and_named_and_a_repetition_is_not(service: OperationsHealthService) -> None:
    """A tester read "1 check failed" over a list of 13 checks of which 10 had passed."""
    _record(service, "2026-12-22", panel_integrity_status="INCOMPLETE")
    _healthcheck(service, _check("daily_run", "FAIL", "LAST_RUN_HAD_FAILURES (2026-12-22: data=OK pred=OK orders=OK)"), _check("trading_calendar", "OK", days=0),
                 _check("panel_integrity", "FAIL", "PANEL_INTERIOR_HOLES_UNEXPLAINED 240 (5 symbols)"), _check("exchange_evidence", "WARN", "EVIDENCE_NEVER_READ halts_SZSE"))
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["reason"] == "运行跑完了，但 1 项检查失败：行情完整性；1 项提醒：交易所停复牌与退市登记"
    assert translate(pipeline["reason"]) == "The run finished, but 1 check failed: price completeness; 1 warning: exchange halt, resumption and delisting registers"
    shown = pipeline["healthcheck"]
    assert [(row["label"], row["state"]) for row in shown["findings"]] == [("行情完整性", "failed"), ("交易所停复牌与退市登记", "warning")]
    assert (shown["checks"], shown["statedAbove"], len(shown["passed"])) == (4, ["当日各步骤"], 2)


def test_a_failed_step_without_a_stage_is_named(service: OperationsHealthService) -> None:
    path = _record(service, "2026-12-22")
    record = json.loads(path.read_text())
    record["steps"]["suspension_evidence"] = {"status": "PARTIAL"}
    path.write_text(json.dumps(record))
    _written_at(path, "2026-12-22")
    _healthcheck(service, _check("daily_run", "FAIL", "LAST_RUN_HAD_FAILURES (2026-12-22: data=OK pred=OK orders=OK)"))
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["reason"] == "运行跑完了，但 1 项检查失败：当日各步骤"
    assert [row["text"] for row in pipeline["healthcheck"]["findings"][0]["details"]] == ["停牌证据没有刷新完"]


@pytest.mark.parametrize(("state", "status"), [("FAIL", "failed"), ("WARN", "degraded")])
def test_a_complete_run_is_judged_by_the_healthcheck_too(
    service: OperationsHealthService, state: str, status: str,
) -> None:
    _record(service, "2026-12-22")
    _healthcheck(service, _check("panel_integrity", state, "PANEL_INTERIOR_HOLES_UNEXPLAINED 946 (42 symbols)",
                                 "SOMETHING_NEW 3", since="2026-12-20", days=3))
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == status
    assert "行情完整性" in pipeline["reason"]
    (finding,) = pipeline["healthcheck"]["findings"]
    assert (finding["since"], finding["sessions"]) == ("2026-12-20", 2)  # a Sunday: two trading days since
    assert "42" in finding["details"][0]["text"] and "946" in finding["details"][0]["text"]
    assert finding["details"][1]["text"] == "SOMETHING_NEW 3"  # an unmapped code is shown, not dropped


def test_a_new_run_supersedes_findings_about_the_previous_one(service: OperationsHealthService) -> None:
    _record(service, "2026-12-22")  # recorded 15:31 in China
    about_the_last_run = [_check("daily_run", "FAIL", "LAST_RUN_HAD_FAILURES"), _check("candidate_S1", "FAIL", "x")]
    _healthcheck(service, *about_the_last_run, generated_at="2026-12-22T06:40:00+09:00")
    pipeline = service.view(NOW)["pipeline"]
    shown = pipeline["healthcheck"]
    assert pipeline["status"] == "healthy"
    # The page said "2 did not pass, see the stages above" over five stages that were all in order.
    assert (shown["findings"], shown["statedAbove"], shown["runAgainSince"]) == ([], [], ["当日各步骤", "候选 S1 下单与成交"])
    certificate = _check("fidelity_certificate", "FAIL", "FIDELITY_CERT_MISSING_OR_FAILING")
    _healthcheck(service, *about_the_last_run, certificate, generated_at="2026-12-22T06:40:00+09:00")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "failed"
    assert [row["id"] for row in pipeline["healthcheck"]["findings"]] == ["fidelity_certificate"]


def test_the_run_failure_is_stated_once_but_never_hidden(service: OperationsHealthService) -> None:
    findings = [_check("daily_run", "FAIL", "LAST_RUN_HAD_FAILURES"),
                _check("exchange_evidence", "WARN", "EVIDENCE_NEVER_READ halts_SSE"), _check("candidate_S1", "OK")]
    _failed(service, "2026-12-22", "boom")
    _healthcheck(service, *findings)
    shown = service.view(NOW)["pipeline"]["healthcheck"]
    assert [row["id"] for row in shown["findings"]] == ["exchange_evidence"]  # stages and outage already say the run failed
    assert (shown["statedAbove"], shown["passed"]) == (["当日各步骤"], ["账本哈希链", "候选 S1 下单与成交"])
    assert shown["checks"] == sum(len(shown[key]) for key in ("findings", "runAgainSince", "passed")) == 3, "every check is accounted for, and one that repeats the stages is none"
    _record(service, "2026-12-22")
    _healthcheck(service, *findings)  # judged after the run, and it disagrees with a clean-looking record
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "failed"
    assert [row["id"] for row in pipeline["healthcheck"]["findings"]] == ["daily_run", "exchange_evidence"]


@pytest.mark.parametrize(("detail", "text"), [
    ("PANEL_VENDOR_EMPTY_NO_EVIDENCE 4 (MISSING_UNEXPLAINED)", "4 只股票供应商返回空，且没有停牌证据"),
    ("PANEL_INTERIOR_HOLES_UNEXPLAINED 809 (27 symbols)", "27 只股票共有 809 个无法解释的缺失交易日"),
    ("EVIDENCE_NEVER_READ halts_SZSE", "深市停复牌登记从未完整读取"),
    ("EVIDENCE_STALE delistings as of 2026-12-01", "退市登记只更新到 2026-12-01"),
    ("EVIDENCE_READ_FAILED halts SZSE 2026-04: ConnectionError: SZSE page 1: HTTPConnectionPool(host='x')",
     "深市停复牌登记 2026-04 读取失败（ConnectionError）"),
    ("EVIDENCE_READ_FAILED delistings SZSE", "深市退市登记这次没有读到，仍用上一次的；另一家已更新"),
    ("EVIDENCE_READ_FAILED halts SZSE 2026-07: TimeoutError: the read operation timed out", "深市停复牌登记 2026-07 那一段读取超时"),
    ("EVIDENCE_READ_FAILED halts SSE 2026-07: ConnectTimeout: SSE page 1", "沪市停复牌登记 2026-07 那一段读取超时"),
    ("EVIDENCE_READ_FAILED halts SSE refused: the read lacks 3 known halts: 600000.SH@2026-06-01",
     "沪市停复牌登记的新结果少了 3 条已知停牌，没有采用"),
    ("PANEL_FRESHNESS_UNKNOWN FileNotFoundError: x", "这项检查没有做成（FileNotFoundError）"),
    ("CALENDAR_MANIFEST_MISSING: the last calendar refresh is unknown", "交易日历没有更新记录，不知道上次什么时候刷新"),
    ("NO_DAILY_RECORDS", "账本里没有任何一次运行"),
    ("LAST_RUN_HAD_FAILURES (2026-12-23: data=FAILED pred=OK orders=OK)", "2026-12-23 的运行有失败的步骤"),
    ("PANEL_NO_SESSIONS_IN_WINDOW", "盲测窗口里没有交易日"),
    ("PANEL_EXPECTED_UNIVERSE_UNAVAILABLE", "证券主表读不到，不知道应该有哪些股票"),
    ("PANEL_EMPTY_EXPECTED_UNIVERSE_ON_SOME_SESSIONS", "按证券主表，有的交易日没有任何应有股票"),
    ("PANEL_ST_PROVENANCE_COLUMN_MISSING", "面板没有记录 ST 状态的出处"),
    ("EOD_SNAPSHOT_MISSING 2026-12-22: no run left a record",
     "2026-12-22 的全市场收盘快照没有抓到，也没有抓取过的记录"),
    ("EOD_SNAPSHOT_MISSING 2026-12-22: completeness 93.3% < 99.5%",
     "2026-12-22 的全市场收盘快照抓到了但没有采用，理由：completeness 93.3% < 99.5%"),
    ("SOMETHING_NEW 7", "SOMETHING_NEW 7"),
])
def test_findings_read_as_plain_sentences_and_unknown_codes_stay_verbatim(
    service: OperationsHealthService, detail: str, text: str,
) -> None:
    _record(service, "2026-12-22")
    _healthcheck(service, _check("exchange_evidence", "WARN", detail))
    finding = service.view(NOW)["pipeline"]["healthcheck"]["findings"][0]
    assert finding["details"] == [{"text": text, "raw": detail}]


def test_a_snapshot_captured_after_the_healthcheck_is_no_longer_missing(service: OperationsHealthService) -> None:
    """On 2026-12-25 one page said "cannot be recovered" above "up to date": the capture ended at 23:31, the check at 17:30."""
    _record(service, "2026-12-22")
    missing = [f"EOD_SNAPSHOT_MISSING {day}: no run left a record" for day in ("2026-12-21", "2026-12-22")]
    _healthcheck(service, {**_check("eod_snapshot", "WARN"), "detail": missing})
    _snapshot(service, "2026-12-22")
    (finding,) = service.view(NOW)["pipeline"]["healthcheck"]["findings"]
    assert [detail["raw"] for detail in finding["details"]] == missing[:1]
    _snapshot(service, "2026-12-21")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "healthy" and pipeline["healthcheck"]["findings"] == []


def test_every_check_and_code_of_the_healthcheck_has_words_here() -> None:
    """A new check would show its English title and its raw code, as the closing snapshot did."""
    tree = ast.parse((ROOT / "scripts/fresh_blind_healthcheck.py").read_text(encoding="utf-8"))
    ids, codes = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "check":
            ids |= {arg.value for arg in node.args[:1] if isinstance(arg, ast.Constant)}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            codes |= set(re.findall(r"^[A-Z]+(?:_[A-Z]+)+(?=[ :]|$)", node.value))
    assert {"ledger_chain", "eod_snapshot"} <= ids and ids <= set(_CHECKS)
    # a pattern has to name the whole code; READ_INCOMPLETE is written behind the prefix ST_BACKUP_
    known = {code for code in codes for pattern, _ in _FINDINGS if re.search(rf"{code}(?![A-Z_])", pattern)}
    assert {"EOD_SNAPSHOT_MISSING", "READ_INCOMPLETE"} <= codes
    assert codes - known == {"AUTO_REMEDIATION"}, "this one goes to the log only"


def test_the_reader_accepts_what_the_healthcheck_writes(
    service: OperationsHealthService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contract with scripts/fresh_blind_healthcheck.py, through its own writer."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    producer = importlib.import_module("fresh_blind_healthcheck")
    monkeypatch.setattr(producer, "HEALTH", service.health_record)
    _record(service, "2026-12-22")
    evening = NOW.replace(hour=17, minute=30).astimezone().replace(tzinfo=None)
    deadline = {"id": "trading_calendar_expiry", "date": "2026-12-31", "days_remaining": 9, "action": "x"}
    producer.write_health([producer.check("ledger_chain", "Ledger hash chain")], [deadline], evening)
    assert service.view(NOW)["pipeline"]["status"] == "healthy"
    producer.write_health([producer.check("ledger_chain", "Ledger hash chain", ["LEDGER_CHAIN_BROKEN at record 12"])],
                          [], evening)
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["status"] == "failed"
    assert pipeline["healthcheck"]["findings"][0]["details"][0]["text"] == "账本哈希链在第 12 条记录处断开"


def _status_words(*functions) -> set[str]:
    """Every status these functions can write, read from their own source."""
    words: set[str] = set()
    for function in functions:
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(function)))):
            if isinstance(node, ast.Dict):
                values = [value for key, value in zip(node.keys, node.values) if getattr(key, "value", None) == "status"]
            elif isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Subscript) and getattr(target.slice, "value", None) == "status"
                    for target in node.targets):
                values = [node.value]
            elif isinstance(node, ast.Return) and function.__name__ == "combined_status":
                values = [node.value]
            else:
                continue
            words |= {leaf.value for value in values for leaf in ast.walk(value)
                      if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str) and leaf.value.isupper()}
    return words


def test_the_reader_knows_every_status_the_runner_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A word it does not know shows as unknown, for good: 'COMPLETE' did, so no run could look healthy."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    runner = importlib.import_module("fresh_blind_daily")
    words = _status_words(runner.step_update_data, runner.step_suspension_refresh, runner.step_freshness, runner.step_score,
                          runner.step_books_and_fills, runner.combined_status, runner.main, panel_integrity)
    assert {"OK", "COMPLETE", "INCOMPLETE", "BLOCKED_UPSTREAM", "PARTIAL"} <= words
    unknown = {word for word in words if stage_state(word) == "unknown"}
    assert unknown == {"SKIPPED_DRY_RUN"}, "teach services/quant_api/adapters/pipeline_runs.py the new words"
    assert stage_state("NOT_MEASURED") == "unknown"


def test_a_good_run_written_by_the_runner_itself_is_healthy(
    service: OperationsHealthService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.chdir(tmp_path)
    _record_of_a_good_run(tmp_path, monkeypatch)
    written, = (tmp_path / "good_run/daily").glob("*_health.json")
    path = _record(service, "2026-12-22")
    path.write_text(json.dumps({**json.loads(written.read_text()), "run_date": "2026-12-22"}), encoding="utf-8")
    _written_at(path, "2026-12-22")
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["outage"], pipeline["cause"]) == ("healthy", None, None), pipeline["reason"]
    assert [stage["raw"] for stage in pipeline["latestRun"]["stages"]] == ["OK", "COMPLETE", "OK", "OK", "OK"]


NOT_ORDERED = {"order_generation_status": "BLOCKED_UPSTREAM", "fill_status": "BLOCKED_UPSTREAM"}


@pytest.mark.parametrize(("fields", "status", "code", "detail"), [
    # The morning chain still holds the staging directory at 16:30.
    ({"data_status": "SKIPPED_LOCKED", "data": {"note": "catch-up supervisor owns the staging dir", "tail": ""}},
     "degraded", "data_backlog", "catch-up supervisor owns the staging dir"),
    ({"data_status": "FAILED", "data": {"tail": "refusing catch-up: 1212 of 3647 names have no dated ST evidence"}},
     "failed", "st_evidence_behind", "refusing catch-up: 1212 of 3647 names have no dated ST evidence"),
    ({"prediction_status": "FAILED", "scoring": {"error": "scoring exceeded 3600s"}, **NOT_ORDERED},
     "failed", "no_scores", "scoring exceeded 3600s"),
    # No text at all: the runner's own word is the only lead.
    ({"order_generation_status": "NO_FRESH_SCORES", "fill_status": "NO_FRESH_SCORES"},
     "failed", "no_scores", "NO_FRESH_SCORES"),
    ({"prediction_status": "FIDELITY_CERT_FAILED", **NOT_ORDERED},
     "failed", "scoring_certificate", "FIDELITY_CERT_FAILED"),
    ({"prediction_status": "FAILED", "scoring": {"error": "no new fidelity certificate after a change of ['x']: exit code 1"},
      **NOT_ORDERED}, "failed", "scoring_certificate", "no new fidelity certificate after a change of ['x']: exit code 1"),
    *(({"prediction_status": "FAILED", "scoring": {"error": error}, **NOT_ORDERED}, "failed", "scoring_input", error) for error in (
        "scoring input not decided: fresh_scoring_inputs.json has no decision of the project owner (D-F7)",
        "scoring input changed: runtime/model.pt is missing, fresh_scoring_inputs.json says 0123",
        "scoring input refused: Sina's CSI 300 closes differ from the stored ones",
        "no new fidelity certificate after a change of ['x']: scoring input missing: Sina has no CSI 300 close for 2026-12-22")),
    ({"prediction_status": "FAILED", **NOT_ORDERED}, "failed", "unclassified", "FAILED"),
])
def test_the_cause_says_what_stopped_the_run(
    service: OperationsHealthService, fields: dict, status: str, code: str, detail: str,
) -> None:
    _record(service, "2026-12-22", **fields)
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["cause"]["code"], pipeline["cause"]["detail"]) == (status, code, detail)


def test_outage_and_cause_are_counted_separately(service: OperationsHealthService) -> None:
    _record(service, "2026-12-15")
    _failed(service, "2026-12-16", "module 'x' has no attribute '_apply_delay'")
    for day, holes in (("2026-12-17", 9), ("2026-12-18", 8), ("2026-12-21", 7), ("2026-12-22", 6)):
        _failed(service, day, f"execution_trace_error:missing_execution_bar {holes}")
    pipeline = service.view(NOW)["pipeline"]
    assert pipeline["outage"] == {"since": "2026-12-16", "sessions": 5, "unreadableRuns": 0,
                                  "lastCompletedRun": "2026-12-15"}
    assert (pipeline["cause"]["code"], pipeline["cause"]["since"], pipeline["cause"]["sessions"]) == (
        "missing_execution_bar", "2026-12-17", 4)


def test_an_unreadable_run_does_not_end_an_outage(service: OperationsHealthService) -> None:
    _record(service, "2026-12-18")
    _record(service, "2026-12-21").write_text("not json", encoding="utf-8")
    _failed(service, "2026-12-22", "boom")
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["outage"]["sessions"], pipeline["outage"]["unreadableRuns"]) == (2, 1)
    assert pipeline["cause"]["code"] == "unclassified"
    assert pipeline["cause"]["detail"] == "boom"


def test_orders_from_a_run_with_a_failed_stage_do_not_end_an_outage(service: OperationsHealthService) -> None:
    """2026-12-23: every book filled on stale bars, and the counter of 97 runs vanished."""
    _record(service, "2026-12-18")
    _failed(service, "2026-12-21", "boom")
    _record(service, "2026-12-22", data_status="FAILED", data={"status": "FAILED", "tail": (
        '{"seed": 3639}\nhistorical ST evidence does not cover the catch-up window: historical ST evidence '
        "does not fully cover requested market rows; sample=['600000.SH@2026-12-22']")})
    pipeline = service.view(NOW)["pipeline"]
    assert (pipeline["status"], pipeline["reason"]) == ("failed", "2026-12-22 的运行有 1 步没有完成：行情数据")
    assert pipeline["latestRun"]["completed"] is False
    assert pipeline["outage"] == {"since": "2026-12-21", "sessions": 2, "unreadableRuns": 0,
                                  "lastCompletedRun": "2026-12-18"}
    assert (pipeline["cause"]["code"], pipeline["cause"]["stage"]) == ("st_evidence_behind", "data")
    advice = pipeline["cause"]["action"]
    assert "scripts/catchup_supervisor.sh" in advice and "configs/st_sz_backup.json" in advice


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


def _panel(service: OperationsHealthService, through: date) -> None:
    path = service.settings.runtime_root / "data/v7/silver/market_panel/market_panel.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"trade_date": [through - timedelta(days=1), through], "close": [1.0, 2.0]}).write_parquet(path)


@pytest.mark.parametrize(("hour", "through", "status", "behind"), [
    (20, date(2026, 12, 22), "current", 0),
    (20, date(2026, 12, 21), "current", 1),
    (20, date(2026, 12, 18), "late", 2),
    # Before today's close is out, yesterday's is the last one that can be missing.
    (9, date(2026, 12, 18), "current", 1),
    (9, date(2026, 12, 17), "late", 2),
])
def test_a_daily_dataset_is_judged_by_the_pipelines_own_rule(
    service: OperationsHealthService, hour: int, through: date, status: str, behind: int,
) -> None:
    """The healthcheck counted 2 sessions behind where this view counted 1."""
    _panel(service, through)
    moment = NOW.replace(hour=hour)
    row = next(item for item in service.view(moment)["datasets"] if item["id"] == "market_panel")
    assert (row["coveredThrough"], row["status"], row["sessionsBehind"]) == (through.isoformat(), status, behind)
    assert (row["detail"] is None) == (behind == 0)
    calendar = pd.read_parquet(service.settings.runtime_root / "data/u0/pit/trading_calendar.parquet")
    assert sessions_behind(calendar, through, moment) == behind
    assert (behind > MAX_SESSIONS_BEHIND) == (status == "late")


def _dataset(service: OperationsHealthService, name: str) -> dict:
    return next(item for item in service.view(NOW)["datasets"] if item["id"] == name)


def test_a_dataset_dated_after_today_covers_nothing(service: OperationsHealthService) -> None:
    pit = service.settings.runtime_root / "data/u0/pit"
    (pit / "suspension_exchange").mkdir()
    (pit / "suspension_exchange/suspension_manifest.json").write_text(
        json.dumps({"last_read": {"SSE": "2026-12-22", "SZSE": "2027-01-05"}}), encoding="utf-8")
    pl.DataFrame({"symbol": ["000001.SZ", "600000.SH", "920001.BJ"],
                  "end_date": [date(2026, 12, 22), date(2026, 12, 22), date(2027, 2, 1)]}).write_parquet(
        pit / "st_pit_evidence.parquet")
    _panel(service, date(2027, 2, 1))
    for name, day in (("market_panel", "2027-02-01"), ("halt_evidence", "2027-01-05"), ("st_evidence", "2027-02-01")):
        row = _dataset(service, name)
        assert (row["status"], row["coveredThrough"], row["detail"]) == ("unknown", None, f"日期在将来（{day}）")
    (pit / "suspension_exchange/suspension_manifest.json").write_text('{"last_read": {}}', encoding="utf-8")
    assert _dataset(service, "halt_evidence")["status"] == "unknown"


def test_halt_evidence_is_only_as_current_as_the_oldest_exchange_register(service: OperationsHealthService) -> None:
    def halts() -> tuple[str, str]:
        row = _dataset(service, "halt_evidence")
        return row["coveredThrough"], row["sourcePath"].split("/")[-2]

    pit = service.settings.runtime_root / "data/u0/pit"
    for folder, manifest in (("suspension_fresh", {"snapshot_date_range": ["2026-07-27", "2026-12-17"]}),
                             ("suspension_exchange", {"last_read": {"SSE": "2026-12-21", "SZSE": "2026-12-18"}})):
        (pit / folder).mkdir()
        (pit / folder / "suspension_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert halts() == ("2026-12-18", "suspension_exchange")
    # the weaker table answers for Shenzhen, and the row has to say so
    (pit / "suspension_exchange/suspension_manifest.json").write_text('{"last_read": {"SSE": "2026-12-21"}}')
    assert halts() == ("2026-12-17", "suspension_fresh")
    assert "交易所登记里没有深市" in _dataset(service, "halt_evidence")["detail"]
    (pit / "suspension_exchange/suspension_manifest.json").unlink()
    assert halts() == ("2026-12-17", "suspension_fresh")


def test_st_evidence_is_only_as_current_as_the_exchange_that_ends_first(service: OperationsHealthService) -> None:
    def publish(**last: date) -> dict:
        rows = [(f"000001.{exchange}", day) for exchange, end in last.items() for day in (date(2026, 9, 1), end)]
        pl.DataFrame(rows, schema=["symbol", "end_date"], orient="row").write_parquet(
            service.settings.runtime_root / "data/u0/pit/st_pit_evidence.parquet")
        return _dataset(service, "st_evidence")

    row = publish(SZ=date(2026, 12, 22), SH=date(2026, 12, 18), BJ=date(2026, 12, 21))
    assert (row["coveredThrough"], row["status"], row["sessionsBehind"]) == ("2026-12-18", "late", 2)
    # Their daily monitor withholds Shanghai and Beijing together; Shenzhen's date says nothing about them.
    row = publish(SZ=date(2026, 12, 22))
    assert (row["coveredThrough"], row["status"], row["detail"]) == (None, "unknown", "沪市、北交所没有带日期的证据")


def test_a_refresh_counts_only_when_every_stock_was_asked(service: OperationsHealthService) -> None:
    def refresh(folder: str, day: str, **fields: int) -> None:
        target = service.settings.runtime_root / "data/u0" / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "corporate_actions_manifest.json").write_text(json.dumps(
            {"universe": 5894, "symbols_with_data": 5794, "empty": 100, "failed": 0, "generated": f"{day}T01:00:00+00:00", **fields}), encoding="utf-8")

    refresh("pit", "2026-07-26")
    refresh("pit_2026-12-18", "2026-12-18")
    assert (_dataset(service, "corporate_actions")["coveredThrough"], _dataset(service, "corporate_actions")["status"]) == ("2026-12-18", "current")
    refresh("pit_2026-12-20_trial", "2026-12-20", symbols_with_data=38, empty=2)
    refresh("pit_2026-12-21", "2026-12-21", failed=3)
    row = _dataset(service, "corporate_actions")
    assert (row["coveredThrough"], row["sourcePath"].split("/")[-2]) == ("2026-12-18", "pit_2026-12-18")
    assert row["detail"].endswith("最近一次抓取没有完成，现在用的是备用来源")


def test_only_what_a_person_can_do_by_hand_comes_with_a_command_that_runs_as_it_is(service: OperationsHealthService) -> None:
    """A tester pasted "scripts/…py" from a page into a shell: not found."""
    commands = {row["id"]: row["command"] for row in service.view(NOW)["datasets"]}
    assert [name for name, command in commands.items() if command] == ["eod_snapshot"]
    folder, program = commands["eod_snapshot"].split(" && ")
    assert folder == f"cd {service.settings.project_root}" and program.endswith("scripts/u0_eod_snapshot.py capture --allow-network")
    assert (Path(__file__).parents[2] / "scripts/u0_eod_snapshot.py").is_file()


def test_a_dataset_names_the_checks_that_judge_it_and_from_when_it_is_scored(service: OperationsHealthService) -> None:
    """A tester read "up to date" on the card of a table whose completeness check had failed."""
    rows = {row["id"]: row for row in service.view(NOW)["datasets"]}
    judged = [check for row in rows.values() for check in row["checks"]]
    assert set(judged) == {"panel_freshness", "panel_integrity", "fidelity_certificate", "exchange_evidence", "eod_snapshot", "st_register"}
    assert set(judged) <= set(_CHECKS) and len(judged) == len(set(judged))
    assert rows["market_panel"]["checks"] == ["panel_freshness", "panel_integrity"]
    # The date stands on the page beside the days the table lacks: it has to be what the scoring reads.
    first_read = (score_segments.FIRST - score_segments.HISTORY).date().isoformat()
    assert {spec.id: spec.scored_from for spec in DATASETS if spec.scored_from} == {"market_panel": first_read}
    assert rows["market_panel"]["scoredFrom"] == first_read


def test_absent_or_unreadable_datasets_are_unknown(service: OperationsHealthService) -> None:
    broken = service.settings.runtime_root / "data/u0/pit/st_pit_evidence.parquet"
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


def test_a_deadline_only_the_healthcheck_knows_is_shown(service: OperationsHealthService) -> None:
    known = {"id": "trading_calendar_expiry", "date": "2026-12-31", "days_remaining": 9, "action": "extend"}
    _healthcheck(service, deadlines=[known, {**known, "id": "vendor_contract", "date": "2026-12-24"}])
    rows = service.view(NOW)["deadlines"]
    assert [(row["id"], row["status"], row["sessionsLeft"]) for row in rows] == [
        ("trading_calendar", "urgent", 7), ("vendor_contract", "urgent", 2)]


def test_the_last_session_of_the_st_backup_is_a_deadline_in_words(service: OperationsHealthService) -> None:
    _healthcheck(service, deadlines=[{"id": "st_backup_ends", "date": "2026-12-24", "action": "raw"}])
    row = service.view(NOW)["deadlines"][1]
    assert (row["status"], row["sessionsLeft"], row["date"]) == ("urgent", 2, "2026-12-24")
    assert "raw" not in json.dumps(row) and "三市都没有新行情" in row["consequence"]


def test_the_newest_closing_snapshot_counts(service: OperationsHealthService) -> None:
    for day in ("2026-12-18", "2026-12-21"):
        _snapshot(service, day)
    row = _dataset(service, "eod_snapshot")
    assert (row["coveredThrough"], row["sessionsBehind"], row["status"]) == ("2026-12-21", 1, "current")


@pytest.mark.parametrize(("panel", "snapshot", "through", "due"), [
    (date(2026, 12, 18), "2026-12-21", "2026-12-21", "2026-12-22"),  # the snapshot of the same evening is ahead of the daily prices
    (date(2026, 12, 17), "2026-12-18", "2026-12-18", "2026-12-21"),  # a Friday's prices come on Monday
    (date(2026, 12, 21), "2026-12-21", "2026-12-21", None), (date(2026, 12, 21), "2026-12-18", "2026-12-21", None),
    (date(2026, 12, 21), None, "2026-12-21", None), (None, "2026-12-21", "2026-12-21", "2026-12-22"), (None, None, None, None),
])
def test_the_newest_priced_session_is_that_of_the_newer_source(service: OperationsHealthService, panel, snapshot, through, due) -> None:
    """The head of every page named the day of the daily prices while the pages below it showed the next one."""
    if panel:
        _panel(service, panel)
    if snapshot:
        _snapshot(service, snapshot)
    assert service.view(NOW)["prices"] == {"through": through, "panel": panel and panel.isoformat(), "snapshot": snapshot, "panelDueOn": due}


def test_every_clock_time_names_its_zone(service: OperationsHealthService) -> None:
    """The schedule runs on Japan time; "05:00" alone was read as the wrong hour."""
    timed = [item["updatedBy"] for item in service.view(NOW)["datasets"] if re.search(r"\d\d:\d\d", item["updatedBy"])]
    assert len(timed) >= 4 and all("北京时间" in text for text in timed)


def test_each_dataset_names_a_script_that_exists(service) -> None:
    for item in service.view(NOW)["datasets"]:
        named = re.findall(r"scripts/\w+\.(?:py|sh)", f"{item['updatedBy']} {item['command']}")
        assert named and all((ROOT / name).is_file() for name in named), item


def _refresh(day: str, last: str, at: str = "06:00:03") -> str:
    return (f"=== ST register refresh start {day}T{at}+09:00 end={day} ===\n"
            "Traceback (most recent call last):\n"
            f"{last}\n")


_ANSWERED = "=== ST register refresh end 2026-12-22T06:07:06+09:00 ==="
_REFUSED_LINE = ("RuntimeError: cninfo query failed after 4 attempts: HTTPError: 555 Server Error:  for url: "
                 "http://www.cninfo.com.cn/new/hisAnnouncement/query")
_TIMED_OUT = "RuntimeError: cninfo query failed after 4 attempts: ReadTimeout: read timed out"


def _stopped_for_st(service: OperationsHealthService, log: str | None) -> dict:
    _failed(service, "2026-12-22", "historical ST evidence does not cover the catch-up window")
    if log is not None:
        path = service.settings.runtime_root / "data/u0/pit/_st_announcements/refresh.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(log, encoding="utf-8")
    return service.view(NOW)["pipeline"]["cause"]


def test_a_site_that_refuses_is_named_with_its_first_day_and_the_tries(service: OperationsHealthService) -> None:
    cause = _stopped_for_st(service, _refresh("2026-12-18", _ANSWERED) + _refresh("2026-12-21", _REFUSED_LINE)
                            + _refresh("2026-12-22", _REFUSED_LINE.replace("555", "429")))
    assert cause["code"] == "st_site_refused"
    assert "巨潮资讯网）自 2026-12-21 起拒绝我们的程序" in cause["summary"] and "已有 2 天" in cause["summary"]
    assert "http" not in cause["summary"] + cause["todo"] + cause["action"]
    assert "试得越多" in cause["todo"] and "自己补齐" in cause["todo"]
    english = [translate(cause[field]) for field in ("summary", "todo", "action")]
    assert not any(re.search(r"[\u4e00-\u9fff]", text) for text in english), english
    assert "since 2026-12-21; refreshes of the ST list have been refused on 2 days" in english[0]
    assert service.view(NOW)["pipeline"]["todo"] == cause["todo"]


@pytest.mark.parametrize("log", [
    None,
    "some other log\n",
    _refresh("2026-12-21", _REFUSED_LINE) + _refresh("2026-12-22", _ANSWERED),
    _refresh("2026-12-21", _TIMED_OUT) + _refresh("2026-12-22", _TIMED_OUT),
    _refresh("2026-12-21", _REFUSED_LINE) + "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\n=== ST register refresh stopped 2026-12-22T06:05:00+09:00 rc=75 ===\n",
], ids=["no log", "another form", "answered since", "timeouts only", "a timeout since"])
def test_without_a_refusal_that_still_holds_the_cause_stays_as_it_was(service: OperationsHealthService, log: str | None) -> None:
    assert _stopped_for_st(service, log)["code"] == "st_evidence_behind"


@pytest.mark.parametrize("tail", [
    "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\n{\"written\": \"x\"",
    "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\nRuntimeError: cninfo query failed after 4 att",
    "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\n",
])
def test_a_half_written_last_refresh_changes_nothing(service: OperationsHealthService, tail: str) -> None:
    cause = _stopped_for_st(service, _refresh("2026-12-21", _REFUSED_LINE) + tail)
    assert cause["code"] == "st_site_refused" and "已有 1 天" in cause["summary"]


def test_a_row_that_begins_before_what_is_read_says_at_least(service: OperationsHealthService) -> None:
    cause = _stopped_for_st(service, _refresh("2026-12-18", _REFUSED_LINE) * 2000)
    assert "至少自 2026-12-18 起" in cause["summary"] and "or earlier" in translate(cause["summary"])


def _closed(day: str, rc: int, *said: str, at: str = "06:00:03") -> str:
    return "\n".join([f"=== ST register refresh start {day}T{at}+09:00 end={day} ===", *said,
                      f"=== ST register refresh stopped {day}T{at}+09:00 rc={rc} ===", ""])


_NEW_LINE = "cninfo refused this machine, asked once: HTTPError: 555"


def test_the_closing_line_says_whether_the_site_refused_and_days_are_counted(service: OperationsHealthService) -> None:
    log = _closed("2026-12-18", 75) + _closed("2026-12-21", 77, _NEW_LINE) + _closed("2026-12-22", 77) + _closed("2026-12-22", 77, at="07:00:00")
    assert "自 2026-12-21 起" in _stopped_for_st(service, log)["summary"] and "已有 2 天" in _stopped_for_st(service, log)["summary"]


@pytest.mark.parametrize("newer", [
    _closed("2026-12-22", 75, "no answer"), _closed("2026-12-22", 143), _closed("2026-12-22", 1, "KeyError: 'x'"),
    "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\ncrawl complete: 3 new windows\nkilled\n",
    "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\n{\"plate\": \"sh\"}\n",
], ids=["no answer", "time limit", "another failure", "answered then killed", "a window answered"])
def test_a_newer_refresh_that_was_not_refused_ends_the_row(service: OperationsHealthService, newer: str) -> None:
    assert _stopped_for_st(service, _closed("2026-12-21", 77, _NEW_LINE) + newer)["code"] == "st_evidence_behind"


def test_only_the_newest_silent_refresh_is_skipped(service: OperationsHealthService) -> None:
    silent = "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\nstill at work\n"
    assert _stopped_for_st(service, _closed("2026-12-21", 77) + silent)["code"] == "st_site_refused"


def test_two_silent_refreshes_end_the_row(service: OperationsHealthService) -> None:
    silent = "=== ST register refresh start 2026-12-22T06:00:03+09:00 end=2026-12-22 ===\nstill at work\n"
    assert _stopped_for_st(service, _closed("2026-12-21", 77) + silent * 2)["code"] == "st_evidence_behind"


def test_a_date_out_of_range_does_not_break_the_page(service: OperationsHealthService) -> None:
    log = _closed("2026-12-21", 77).replace("2026-12-21T06:00:03+09:00 end", "0001-01-01T00:00:00+14:00 end")
    assert _stopped_for_st(service, log)["code"] == "st_evidence_behind"


def test_a_morning_without_an_answer_between_two_refusals_is_counted_across(service: OperationsHealthService) -> None:
    log = _closed("2026-12-18", 77) + _closed("2026-12-19", 75) + _closed("2026-12-21", 143) + _closed("2026-12-22", 77)
    summary = _stopped_for_st(service, log)["summary"]
    assert "自 2026-12-18 起" in summary and "已有 2 天" in summary and "至少" not in summary


def test_an_old_record_that_does_not_say_how_it_ended_leaves_the_row_open_at_its_start(service: OperationsHealthService) -> None:
    summary = _stopped_for_st(service, _refresh("2026-12-21", _TIMED_OUT) + _closed("2026-12-22", 77))["summary"]
    assert "至少自 2026-12-22 起" in summary


@pytest.mark.parametrize("status", [500, 503])
def test_a_server_failure_is_not_a_refusal(service: OperationsHealthService, status: int) -> None:
    assert _stopped_for_st(service, _refresh("2026-12-22", _REFUSED_LINE.replace("555", str(status))))["code"] == "st_evidence_behind"


def test_an_answered_refresh_ends_the_row_it_is_in(service: OperationsHealthService) -> None:
    log = _closed("2026-12-18", 77) + _closed("2026-12-21", 77, "crawl complete: 3 new windows") + _closed("2026-12-22", 77)
    assert "自 2026-12-21 起" in _stopped_for_st(service, log)["summary"]


def test_a_refusal_in_the_record_does_not_replace_another_cause(service: OperationsHealthService) -> None:
    path = service.settings.runtime_root / "data/u0/pit/_st_announcements/refresh.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_closed("2026-12-22", 77), encoding="utf-8")
    _failed(service, "2026-12-22", "boom")
    assert service.view(NOW)["pipeline"]["cause"]["code"] == "unclassified"
