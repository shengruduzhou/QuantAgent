"""Cycle 33: the health record a UI can read (docs/OPERATIONS.md section 1)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import date, datetime, timezone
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
    (health.PIT / "trading_calendar_manifest.json").write_text(
        json.dumps({"rows": len(days), **manifest}))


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


def test_a_calendar_without_its_manifest_is_not_ok(health) -> None:
    _calendar(health)
    assert health.calendar_check(TODAY)[0]["status"] == "OK"
    path = health.PIT / "trading_calendar_manifest.json"
    for text in ("{}", "", None):
        path.unlink() if text is None else path.write_text(text)
        one, _ = health.calendar_check(TODAY)
        assert one["status"] == "WARN" and "CALENDAR_MANIFEST_MISSING" in one["detail"][0]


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


def test_a_rejected_refresh_is_not_ok_and_does_not_reset_the_age(health) -> None:
    halts, gone = health.PIT / "suspension_exchange", health.PIT / "delisting_fresh"
    halts.mkdir()
    gone.mkdir()

    def check(errors=(), **delistings):
        (halts / "suspension_manifest.json").write_text(json.dumps(
            {"last_read": {"SSE": "2026-12-22", "SZSE": "2026-12-22"}, "errors": list(errors)}))
        (gone / "delisting_manifest.json").write_text(
            json.dumps({"generated": "2026-12-22T00:00:00+00:00", **delistings}))
        return health.evidence_check(TODAY)
    assert check(refused=None)["status"] == "OK"
    one = check(refused="lost 3 rows", accepted_at="2026-12-21T00:00:00+00:00")
    assert one["status"] == "WARN" and "lost 3 rows" in json.dumps(one)
    assert check(refused="lost 3 rows", accepted_at="2026-12-01T00:00:00+00:00")["status"] == "FAIL"
    assert check(refused="lost 3 rows")["status"] == "WARN"               # age unknown
    assert check(errors=["SZSE 2026-12: no records"], refused=None)["status"] == "WARN"


def test_a_refused_delisting_refresh_records_the_age_of_the_table_in_force(
        tmp_path, monkeypatch) -> None:
    import argparse
    import types

    import scripts.u0_pit_intervals as pit

    def register(codes):
        return pd.DataFrame({"公司代码": codes, "暂停上市日期": "2020-01-02", "终止上市日期": "2020-01-02"})
    served = {"sh": ["600001", "600002"]}
    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(
        stock_info_sh_delist=lambda symbol: register(served["sh"]),
        stock_info_sz_delist=lambda symbol: register(["000003"])))
    args = argparse.Namespace(out_dir=str(tmp_path))

    def run(now):
        monkeypatch.setattr(pit, "_now", lambda: now)
        return pit.cmd_delistings(args), json.loads(
            (tmp_path / "delisting_manifest.json").read_text())
    code, manifest = run("2026-12-01T00:00:00+00:00")
    assert code == 0 and manifest["accepted_at"] == "2026-12-01T00:00:00+00:00"
    served["sh"] = ["600001"]
    code, manifest = run("2026-12-22T00:00:00+00:00")
    assert code != 0 and "600002.SH@2020-01-02 missing" in manifest["refused"]
    assert manifest["accepted_at"] == "2026-12-01T00:00:00+00:00"
    assert len(pd.read_parquet(tmp_path / "delisting_intervals.parquet")) == 3
    args.accept_change, args.reason = ["600002.SH@2020-01-02"], "delisting withdrawn"
    code, manifest = run("2026-12-23T00:00:00+00:00")
    assert code == 0 and manifest["refused"] is None
    assert [(c["symbol"], c["reason"], c["new"]) for c in manifest["acknowledged"]] == [
        ("600002.SH", "delisting withdrawn", None)]
    assert len(pd.read_parquet(tmp_path / "delisting_intervals.parquet")) == 2


def test_an_exchange_that_did_not_answer_keeps_its_delistings_and_their_age(tmp_path, monkeypatch, health) -> None:
    """www.szse.cn reset the connection three mornings in a row, and Shanghai's new delistings were lost with it."""
    import argparse
    import types

    import scripts.u0_pit_intervals as pit

    served = {"sh": ["600001"], "sz": ["000003"]}

    def register(codes):
        if codes is None:
            raise ConnectionError("reset")
        return pd.DataFrame({"公司代码": codes, "暂停上市日期": "2020-01-02", "终止上市日期": "2020-01-02"})
    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(
        stock_info_sh_delist=lambda symbol: register(served["sh"]), stock_info_sz_delist=lambda symbol: register(served["sz"])))
    out = health.PIT / "delisting_fresh"
    table = out / "delisting_intervals.parquet"

    def run(day, **answers):
        served.update(answers)
        monkeypatch.setattr(pit, "_now", lambda: f"2026-12-{day}T00:00:00+00:00")
        code = pit.cmd_delistings(argparse.Namespace(out_dir=str(out)))
        return code, json.loads((out / "delisting_manifest.json").read_text()) if table.exists() else None
    sh, sz = "akshare.stock_info_sh_delist", "akshare.stock_info_sz_delist"
    assert run("01", sz=None) == (pit.EXIT_SUSPENSION_NOTHING_FETCHED, None)      # half a table is not a first table
    assert run("02", sz=["000003"])[0] == 0
    whole = pd.read_parquet(table)
    code, manifest = run("20", sh=["600001", "600002"], sz=None)
    assert code == pit.EXIT_SUSPENSION_PARTIAL and manifest["unread"] == {sz: "ConnectionError"}
    now = pd.read_parquet(table)
    assert list(now.columns) == list(whole.columns) and set(now["symbol"]) == {"600001.SH", "600002.SH", "000003.SZ"}
    assert now.set_index("symbol")["retrieved_at"]["000003.SZ"] == "2026-12-02T00:00:00+00:00"
    assert manifest["last_read"] == {sh: "2026-12-20T00:00:00+00:00", sz: "2026-12-02T00:00:00+00:00"}
    assert manifest["accepted_at"] == "2026-12-02T00:00:00+00:00"                 # the table is as old as its older half
    said = health.evidence_check(TODAY)
    assert "EVIDENCE_READ_FAILED delistings SZSE" in json.dumps(said) and said["evidence"]["as_of"]["delistings"] == "2026-12-02"
    code, manifest = run("21", sh=["600001"])                                     # a loss is refused all the same
    assert code == pit.EXIT_CALENDAR_CONFLICT and "600002.SH" in manifest["refused"]
    assert manifest["accepted_at"] == "2026-12-02T00:00:00+00:00" and pd.read_parquet(table).equals(now)
    before = (out / "delisting_manifest.json").read_bytes()
    assert run("22", sh=None, sz=None)[0] == pit.EXIT_SUSPENSION_NOTHING_FETCHED
    assert (out / "delisting_manifest.json").read_bytes() == before


def test_a_cut_connection_to_the_register_is_asked_again_and_a_refusal_or_an_answer_is_not(tmp_path, monkeypatch, capsys) -> None:
    """On three mornings from 2026-12-30 on the exchange cut the first connection, and its delistings stayed unread."""
    import argparse
    import types

    import requests

    import scripts.u0_pit_intervals as pit

    answers, waited = [], []

    def shenzhen(symbol):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    rows = pd.DataFrame({"证券代码": ["000003"], "终止上市日期": "2020-01-02"})
    monkeypatch.setitem(sys.modules, "akshare", types.SimpleNamespace(
        stock_info_sh_delist=lambda symbol: pd.DataFrame({"公司代码": ["600001"], "暂停上市日期": "2020-01-02"}),
        stock_info_sz_delist=shenzhen))
    monkeypatch.setattr(pit.time, "sleep", waited.append)
    args, below = argparse.Namespace(out_dir=str(tmp_path)), requests.packages.urllib3.exceptions
    cut = requests.exceptions.ConnectionError(below.ProtocolError("Connection aborted.", ConnectionResetError(104, "reset")))
    refused = requests.exceptions.ConnectionError(below.MaxRetryError(None, "/", "refused"))   # as on 2026-12-23 and 24
    answers[:] = [cut, cut, rows]
    assert pit.cmd_delistings(args) == 0 and waited == [3, 8]
    assert capsys.readouterr().out.count("asked again in") == 2
    assert len(pd.read_parquet(tmp_path / "delisting_intervals.parquet")) == 2
    answers[:] = [cut, cut, cut, rows]                            # Shenzhen's rows in force stay, and the end says so
    assert pit.cmd_delistings(args) == pit.EXIT_SUSPENSION_PARTIAL and len(answers) == 1
    for no in (refused, requests.exceptions.ConnectionError(), ValueError("a page that says no")):
        answers[:] = [no, rows]
        assert pit.cmd_delistings(args) == pit.EXIT_SUSPENSION_PARTIAL and len(answers) == 1


def test_a_known_delisting_may_not_vanish_or_move() -> None:
    import scripts.u0_pit_intervals as pit

    def table(**days):
        return pd.DataFrame({"symbol": list(days), "effective_start": list(days.values())})
    old = table(A="2020-01-02", B="2020-01-03")
    assert pit.delisting_changes(old, table(A="2020-01-02", B="2020-01-03", C="2020-01-06")) == []
    lost, = pit.delisting_changes(old, table(A="2020-01-02"))
    assert (lost["symbol"], lost["problem"]) == ("B", "missing")
    moved, = pit.delisting_changes(old, table(A="2020-01-02", B="2020-02-03"))
    assert (moved["start"], moved["problem"]) == ("2020-01-03", "re-dated to 2020-02-03")


def test_the_calendar_may_only_grow_at_its_end() -> None:
    import scripts.u0_pit_intervals as pit

    def table(*days):
        return pd.DataFrame({"trade_date": pd.to_datetime(list(days))})
    old = table("2026-01-05", "2026-01-07")
    assert pit.calendar_regression(old, table("2026-01-05", "2026-01-07", "2026-01-08")) is None
    for new, why in [((), "no dates"), (("2026-01-05",), "new last date"),
                     (("2026-01-07",), "would disappear"),
                     (("2026-01-05", "2026-01-06", "2026-01-07"), "inserted")]:
        assert why in pit.calendar_regression(old, table(*new))


def _run_main(health, monkeypatch, integrity=(), first_read=lambda today: [f"asked on {today}"], register=None):
    pd.DataFrame({"trade_date": [pd.Timestamp(date.today())]}).to_parquet(health.PANEL)
    health.CERT.write_text(json.dumps({"passes": True}))
    pd.DataFrame({"trade_date": pd.date_range("2026-12-01", "2099-12-31")}).to_parquet(
        health.PIT / "trading_calendar.parquet")
    (health.PIT / "st_manifest_v2.json").write_text(json.dumps({"szse_register_as_of": str(date.today())}))
    monkeypatch.setattr(health, "first_read_refusals", first_read)
    if register:
        monkeypatch.setattr(health, "st_register_check", lambda: health.check("st_register", "x", **register))
    monkeypatch.setattr(health, "verify_chain", lambda: (True, 1))
    monkeypatch.setattr(health, "panel_integrity_problems", lambda: (list(integrity), {}))
    monkeypatch.setattr(health, "evidence_check", lambda today: health.check("exchange_evidence", "x"))
    monkeypatch.setattr(health, "eod_snapshot_check", lambda: health.check("eod_snapshot", "x"))
    monkeypatch.setattr(health, "calendar_check", lambda today: (
        health.check("trading_calendar", "x"), {"id": "trading_calendar_expiry", "date": "2099-12-31", "action": "x"}))
    health.LEDGER.write_text(json.dumps(_record(str(date.today()), candidates={"S1": "OK"})) + "\n")
    code = health.main()
    return code, json.loads(health.HEALTH.read_text())


@pytest.mark.parametrize(("said", "recorded"), [
    ([], []), (["the first eligible date is unknown"], ["the first eligible date is unknown"]),
    (OSError("the registry cannot be read"), None), (KeyError("first_read_eligibility"), None)])
def test_conditions_that_could_not_be_worked_out_are_never_recorded_as_met(health, monkeypatch, said, recorded) -> None:
    """An empty list says that nothing forbids opening the blinded test. A check that broke has not said that."""
    from services.quant_api.adapters.pipeline_runs import read_healthcheck

    def first_read(today):
        if isinstance(said, Exception):
            raise said
        return said
    _, record = _run_main(health, monkeypatch, first_read=first_read)
    assert record["first_read_refusals"] == recorded
    assert any(one["id"] == "daily_run_recent" for one in record["checks"]), "the other checks are recorded all the same"
    shown = read_healthcheck(health.HEALTH, datetime.now(timezone.utc)).first_read_refusals
    assert shown == (None if recorded is None else tuple(recorded))


def test_a_crashed_healthcheck_records_no_condition_as_met(health, monkeypatch) -> None:
    def collect(today):
        raise OSError("the disk is gone")
    monkeypatch.setattr(health, "collect", collect)
    assert health.main() == 1
    record = json.loads(health.HEALTH.read_text())
    assert (record["overall"], record["first_read_refusals"]) == ("FAIL", None)


def test_the_last_session_of_the_st_backup_is_recorded_as_a_deadline(health, monkeypatch) -> None:
    _, record = _run_main(health, monkeypatch, register={"backup_ends": "2027-01-05"})
    assert [(one["id"], one["date"]) for one in record["deadlines"] if one["id"] == "st_backup_ends"] == [("st_backup_ends", "2027-01-05")]
    _, record = _run_main(health, monkeypatch, register={"last_read": "2026-12-23"})
    assert [one["id"] for one in record["deadlines"]] == ["trading_calendar_expiry"]


@pytest.mark.parametrize("damage", [
    b'{"record_ha', b"null", b'{"kind": "daily_run"}', '{"error": "\u6df1'.encode()[:-1]])
def test_a_damaged_ledger_line_is_reported_and_not_a_crash(health, monkeypatch, damage) -> None:
    import fresh_blind_status as status

    good = json.dumps(_record("2026-12-22", candidates={"S1": "OK"})).encode()
    health.LEDGER.write_bytes(good + b"\n" + damage)
    assert [r["run_date"] for r in health.daily_records()] == ["2026-12-22"]
    health.LEDGER.write_bytes(damage)
    assert status.verify_chain(health.LEDGER) == (False, 0)
    health.LEDGER.write_text("")
    assert status.verify_chain(health.LEDGER) == (True, 0) and status.read_ledger(health.LEDGER) == []


def _record_of_a_good_run(tmp_path, monkeypatch) -> dict:
    """What the paper run itself writes when every step succeeds: its words, not a fixture's."""
    import fresh_blind_daily as daily
    from quantagent.data.ashare.session_gaps import DATED_ST_PROVENANCE, panel_integrity

    day, root = pd.Timestamp("2026-12-22"), tmp_path / "good_run"
    integrity = panel_integrity(
        pd.DataFrame({"symbol": ["600000.SH"], "trade_date": [day], "is_st_provenance": [DATED_ST_PROVENANCE]}),
        sessions=[day], suspension_intervals=None, snapshot_dates=None, delisting_dates=None, start=day,
        expected_universe=pd.DataFrame({"symbol": ["600000.SH"], "listing_date": [pd.Timestamp("1999-11-10")],
                                        "delisting_date": [pd.NaT]}))
    (tmp_path / "any.parquet").write_bytes(b"x")
    for name, value in {
            "REPO": tmp_path, "ROOT": root, "LEDGER": root / "ledger.jsonl", "PANEL": tmp_path / "any.parquet",
            "get_key": lambda: b"k", "step_update_data": lambda dry: {"status": "OK"},
            "step_suspension_refresh": lambda dry: {"status": "OK"}, "step_score": lambda rescore: {"status": "OK"},
            "step_freshness": lambda: {"status": "OK", "integrity": integrity},
            "step_books_and_fills": lambda today: {
                "status": "OK", "books": {book: {"status": "OK"} for book in daily.BOOKS}}}.items():
        monkeypatch.setattr(daily, name, value)
    monkeypatch.setattr(sys, "argv", ["fresh_blind_daily.py"])
    assert daily.main() == 0
    record = json.loads((root / "ledger.jsonl").read_text())
    return {k: v for k, v in record.items() if k not in ("prev_hash", "record_hash")}


LEARNED = {"tau": 0.4, "weights": {"d1": 0.7, "quality": 0.3}, "n_days": 250}
KNOWN = {"d1": 0.99, "sector_rs": 0.99, "quality": 0.8}
FIGURES = {"roe": 0.8, "net_margin": 0.8, "gross_margin": 0.79}
IN_FOLDS = {**KNOWN, **FIGURES, "new figures": 0.99}


def _certify_s4(tmp_path, monkeypatch, **changed) -> dict:
    """The certificate the replay script itself writes when everything is right but what is ``changed``."""
    for folder in (SCRIPTS / "analysis", SCRIPTS):
        monkeypatch.syspath_prepend(str(folder))
    import s4_batch_replay as s4

    days = pd.bdate_range("2023-06-14", periods=26).strftime("%Y-%m-%d")
    (tmp_path / "trace.json").write_text(json.dumps({"weight_trace": {"RW1_4state": {
        "fold": {day: {"cutoff": day, "states": {"0": LEARNED}} for day in days}}}}))
    (tmp_path / "quality").touch()
    for name, value in {
            "TRACE": tmp_path / "trace.json", "OUT": tmp_path / "certificate.json", "QUALITY": tmp_path / "quality",
            "replay": lambda cutoffs: {str(c.date()): {0: LEARNED} for c in cutoffs},
            "archive_inventory": lambda: {"panel": {"exists": True}, "map": {"exists": True}, "_code_inputs": {}},
            "fold_check": lambda: ({"F1": True, "F2": True}, IN_FOLDS),
            "blinded_inputs": lambda: (pd.DataFrame({"trade_date": [pd.Timestamp("2026-12-21")]}), None),
            "results": dict, "made_from": lambda last: {"last_session": f"{last:%Y-%m-%d}"},
            "coverage": lambda scored: KNOWN, "figures_known": lambda path, *a: FIGURES if path == tmp_path / "quality" else dict.fromkeys(FIGURES, 0.0),
            "unchecked": lambda last: None, "new_figures": lambda path, *a: 0.95 if path == tmp_path / "quality" else 0.0,
            "frozen_figures_kept": lambda: True,
            "rule_check": lambda *a: {"rows": 9, "chosen": 0, "names": ["300029.SZ"]}, **changed}.items():
        monkeypatch.setattr(s4, name, value)
    monkeypatch.setattr(sys, "argv", ["s4_batch_replay.py"])
    code, certificate = s4.main(), json.loads(s4.OUT.read_text())
    assert code == (2 if certificate["not_ready_because"] else 0)
    assert certificate["decision"] == ("S4_NOT_READY" if code else "S4_BATCH_REPLAY_READY")
    return certificate


def _another_replay(**learned):
    return lambda cutoffs: {str(c.date()): {0: {**LEARNED, **learned}} for c in cutoffs}


def _unsteady_replay(calls=[]):                                                    # noqa: B006: remembers its calls
    calls.append(1)
    return {f"{day:%Y-%m-%d}": {0: {**LEARNED, "fallback": len(calls) % 2 == 0}} for day in pd.bdate_range("2023-06-14", periods=26)}


@pytest.mark.parametrize(("changed", "reason"), [
    ({}, None),
    ({"replay": _another_replay(tau=0.41)}, "the learned weights differ"),
    ({"replay": _another_replay(weights={"d1": 0.7, "quality": 0.31})}, "the learned weights differ"),
    ({"replay": _another_replay(n_days=251)}, "the learned weights differ"),
    ({"replay": lambda cutoffs: {str(c.date()): {1: LEARNED} for c in cutoffs}}, "the learned weights differ"),
    ({"replay": lambda cutoffs: _unsteady_replay()}, "two replays differ"),
    ({"archive_inventory": lambda: {"panel": {"exists": True}, "map": {"exists": False}}}, "an input is missing"),
    ({"frozen_figures_kept": lambda: False}, "the company figures of the frozen file are not kept"),
    ({"fold_check": lambda: ({"F1": True, "F2": False}, IN_FOLDS)}, "the positions differ"),
    ({"fold_check": lambda: ({}, IN_FOLDS)}, "the positions differ"),
    ({"rule_check": lambda *a: {"rows": 0, "chosen": 0}}, "or none was found to try it on"),
    ({"rule_check": lambda *a: {"rows": 9, "chosen": 1}}, "a name in its delisting period is chosen"),
    ({"coverage": lambda scored: {**KNOWN, "quality": 0.75}}, "quality has values for 75.0% of the names"),
    ({"coverage": lambda scored: {**KNOWN, "sector_rs": 0.5}}, "sector_rs has values for 50.0% of the names"),
    ({"fold_check": lambda: ({"F1": True}, {**IN_FOLDS, "d1": 0.0})}, "d1 has values for 99.0% of the names"),
    ({"figures_known": lambda *a: {**FIGURES, "gross_margin": 0.75}}, "gross_margin has values for 75.0% of the names"),
    ({"new_figures": lambda *a: 0.5}, "50.0% of the values of a company figure are new"),
    ({"unchecked": lambda last: f"checked before {last:%Y-%m-%d}"}, "checked before 2026-12-21"),
    ({"results": lambda: pd.read_parquet("no such file")}, "a registered result cannot be built"),
])
def test_the_certificate_of_s4_needs_every_condition(tmp_path, monkeypatch, changed, reason) -> None:
    reasons = _certify_s4(tmp_path, monkeypatch, **changed)["not_ready_because"]
    assert reasons == [] if reason is None else len(reasons) == 1 and reason in reasons[0]


def test_the_first_read_needs_every_registered_condition(health, tmp_path, monkeypatch, capsys) -> None:
    """2026-11-11 passed while the panel still had holes; the script then said the date was reached."""
    import hashlib

    import fresh_blind_status as status
    from quantagent.data.ashare.st_sz_backup import UNCOMPARED

    for name in ("LEDGER", "ELIG", "PANEL", "ACCESS_LOG", "S4_CERT", "MANIFEST", "ST_BACKUP"):
        monkeypatch.setattr(status, name, tmp_path / name)
    monkeypatch.setattr(status, "REPO", tmp_path)
    daily = importlib.import_module("fresh_blind_daily")
    monkeypatch.setattr(daily, "ROOT", tmp_path / "fresh")
    monkeypatch.setattr(status, "SCORES", [tmp_path / "blend.parquet", tmp_path / "sleeves.parquet"])
    good = {**_record_of_a_good_run(tmp_path, monkeypatch), "run_date": "2026-12-22"}
    complete = _certify_s4(tmp_path, monkeypatch)
    certificate = json.dumps(complete)
    fewer = json.dumps({**complete, "refit_cutoffs_replayed": 1})
    no_quality = json.dumps(_certify_s4(tmp_path, monkeypatch, coverage=lambda scored: {**KNOWN, "quality": 0.0}))
    chosen = json.dumps(_certify_s4(tmp_path, monkeypatch, rule_check=lambda *a: {"rows": 9, "chosen": 1}))
    old_certificate = json.dumps({**complete, "generated": f"{good['ts'][:10]}T00:00:00"})
    (tmp_path / "short.parquet").write_bytes(b"frozen")
    manifest = {"shared_prediction_source": {"sleeves": {"short_5d": {
        "path": "short.parquet", "sha256": hashlib.sha256(b"frozen").hexdigest()}}}}
    harmless = '{"requested_window": ["2025-09-01", "2025-10-31"]}\n{"window_touched": "2026-04-23..2026-05-07"}\n'

    def refusals(*records, today="2026-12-23", sessions=120, first="2026-11-11", log=harmless,
                 s4=certificate, frozen=manifest):
        prev, lines = "GENESIS", []
        for record in records or (good,):
            record = {**record, "prev_hash": prev}
            prev = hashlib.sha256((prev + json.dumps(record, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
            lines.append(json.dumps({**record, "record_hash": prev}))
        status.LEDGER.write_text("\n".join(lines) + "\n")
        status.ELIG.write_text(json.dumps({"first_eligible_unblinding_date": first}))
        status.ACCESS_LOG.write_text(log)
        status.S4_CERT.write_text(s4)
        status.MANIFEST.write_text(json.dumps(frozen))
        days = pd.bdate_range("2026-05-18", periods=sessions + 1)
        pd.DataFrame({"symbol": "A", "trade_date": days, "close": 1.0}).to_parquet(status.PANEL)
        for path in status.SCORES:
            pd.DataFrame({"trade_date": days, "scored_to": days.max()}).to_parquet(path)
        return status.first_read_refusals(today)

    assert refusals() == refusals(log="") == []
    s4 = "S4 was not replayed since the last run (scripts/s4_batch_replay.py)"
    rule = "the replay of S4 does not exclude stocks in their delisting period (D-F3)"
    for changed, reason in [
        (refusals(first="2026-12-24"), "the first eligible date is 2026-12-24"),
        (refusals(first=None), "the first eligible date is unknown"), (refusals(first=""), "the first eligible date is unknown"),
        (refusals(first="2026-06-01"), "the first eligible date is 2026-06-01"),        # not the registered one
        (refusals(sessions=119), "the panel holds 119 of 120 sessions since 2026-05-19"),
        (refusals({**good, "panel_integrity_status": "INCOMPLETE"}),
         "the panel integrity of the last run is INCOMPLETE"),
        (refusals({**good, "candidate_status": {"S1": "OK", "S2": "FAILED"}}), "no decisions of S2, S3 in the last run"),
        (refusals({**good, "run_date": "2026-12-18"}), "the last run was 2026-12-18"),
        (refusals(s4=old_certificate), s4), (refusals(s4=fewer), s4),
        (refusals(s4=no_quality), "S4 cannot be replayed: quality has values for 0.0% of the names on the thinnest day "
                                  "of the blinded window, 80.0% in the folds"),
        *((refusals(frozen=wrong), "frozen predictions missing or changed: no manifest") for wrong in (
            {}, [], {"shared_prediction_source": []}, {"shared_prediction_source": {"sleeves": {"short_5d": {}}}})),
        (refusals({"kind": "unblind"}, good), "1 ledger records are not daily runs: the results may have been read"),
    ]:
        assert changed == [reason]
    assert refusals(s4="[]") == [s4, "S4 cannot be replayed: no certificate", rule]
    assert refusals(s4=chosen) == [
        "S4 cannot be replayed: a name in its delisting period is chosen, or none was found to try it on", rule]
    assert "the last run was 2027-06-01" in refusals({**good, "run_date": "2027-06-01"})
    for window in (["2026-05-01", "2026-05-19"], ["2024-08-28", "None"], ["2024-08-28", "20261130"], ["2024-08-28"]):
        entry = json.dumps({"requested_window": window})
        assert refusals(log=harmless + entry) == ["logged evaluations that may touch the period: 1"], window
    assert refusals(log="{") == ["logged evaluations that may touch the period: 1"]
    for rows, reason in ((["OK_SZSE_AGREES"], []), (["OK_SZSE_AGREES", UNCOMPARED], [
            "1 rows of the Shenzhen ST backup are not compared with the register (D-F6)"])):
        pd.DataFrame({"quality_status": rows}).to_parquet(status.ST_BACKUP)
        assert refusals() == reason
    status.ST_BACKUP.unlink()
    scores = pd.read_parquet(status.SCORES[1])
    for made, count in ((scores.assign(scored_to=scores["scored_to"].where(scores.index < 119)), 2),       # a daily run added two
                        (scores.drop(columns="scored_to"), 121), ):                                       # in one piece
        made.to_parquet(status.SCORES[1])
        assert status.first_read_refusals("2026-12-23") == [f"{count} sessions have no scores made by segments"]
    assert refusals() == []
    daily.ask_for_rescore()                                  # killed between the two files: new sleeve scores, the old blend
    assert status.first_read_refusals("2026-12-23") == ["a rescore of the whole window is due: the scores may not belong to the panel"]
    daily.rescore_due().unlink()
    own = {"requested_window": ["2025-09-01", "2026-12-22"], "reason": status.S4_READ, "argv": ["scripts/s4_batch_replay.py", "--first-read", "x"]}
    assert refusals(log=harmless + json.dumps(own)) == []                                              # a part of the read itself
    for other in ({"argv": ["scripts/baseline_protocol.py", "--allow-quarantined", status.S4_READ]}, {"argv": []}, {"argv": None},
                  {"requested_window": ["2026-05-19", "2026-12-24"]}, {"requested_window": None}, {"reason": "forensics"}):
        assert refusals(log=harmless + json.dumps(own | other)) == ["logged evaluations that may touch the period: 1"], other
    refusals()
    (tmp_path / "short.parquet").write_bytes(b"other")
    assert status.first_read_refusals("2026-12-23") == ["frozen predictions missing or changed: short.parquet"]
    status.LEDGER.write_text(status.LEDGER.read_text() + "{")
    assert "the ledger chain is broken" in status.first_read_refusals("2026-12-23")
    for path in (status.PANEL, status.LEDGER, status.ACCESS_LOG):
        path.unlink()
    without_files = status.first_read_refusals("2026-12-23")
    assert len(without_files) == 8 and "unknown sessions have no scores made by segments" in without_files and "logged evaluations that may touch the period: unknown" in without_files
    monkeypatch.setattr("sys.argv", ["status", "--i-am-the-preregistered-first-read"])
    assert status.main() == 2 and "REFUSED" in capsys.readouterr().out


def test_main_writes_the_documented_schema(health, monkeypatch) -> None:
    health.ALERT.write_text("old")
    code, out = _run_main(health, monkeypatch)
    assert code == 0 and not health.ALERT.exists() and out["overall"] == "OK"
    assert set(out) == {"schema_version", "generated_at", "stale_after", "overall",
                        "last_without_failures", "checks", "deadlines", "first_read_refusals", "blinding"}
    assert out["first_read_refusals"] == [f"asked on {date.today()}"]
    assert out["schema_version"] == "fresh_health/1"
    for one in out["checks"]:
        assert set(one) == {"id", "title", "status", "since", "consecutive_failures", "detail",
                            "evidence"}
    assert {"ledger_chain", "daily_run_recent", "daily_run", "candidate_S1", "panel_freshness",
            "panel_integrity", "fidelity_certificate", "trading_calendar",
            "exchange_evidence", "st_register", "eod_snapshot"} == {c["id"] for c in out["checks"]}
    code, out = _run_main(health, monkeypatch, ["PANEL_INTERIOR_HOLES_UNEXPLAINED 1"])
    assert code == 1 and out["overall"] == "FAIL"
    assert "PANEL_INTERIOR_HOLES_UNEXPLAINED 1" in health.ALERT.read_text()


def test_a_crash_is_a_failure_on_record(health, monkeypatch) -> None:
    monkeypatch.setattr(health, "collect", lambda today: 1 / 0)
    assert health.main() == 1
    out = json.loads(health.HEALTH.read_text())
    assert [c["id"] for c in out["checks"]] == ["healthcheck"] and out["overall"] == "FAIL"
    assert out["first_read_refusals"] is None, "unknown, not nothing"
    assert health.ALERT.exists()


def test_the_0600_chain_refreshes_evidence_before_and_repairs_holes_after() -> None:
    text = (SCRIPTS / "catchup_supervisor.sh").read_text()
    order = [text.index(x) for x in (
        "\nrefresh_evidence calendar", "\nrefresh_evidence delistings", "\nrefresh_evidence halts",
        "$PY scripts/catchup_panel_chunked.py", "scripts/repair_panel_holes.py --allow-network --apply",
        "$PY scripts/fresh_blind_daily.py --rescore", "$PY scripts/fresh_blind_healthcheck.py")]
    assert order == sorted(order)


@pytest.mark.parametrize(("printed", "code", "logged"), [
    ("a library banner\n2026-12-22 2026-12-22 CURRENT", 0, "state=CURRENT"),
    ("2026-12-22 2026-12-22 CURRENT\nunexpected trailer", 6, "TARGET_UNKNOWN"),
    ("2026-12-22 2026-12-22 current", 6, "TARGET_UNKNOWN"),
    ("", 6, "TARGET_UNKNOWN")])
def test_the_supervisor_acts_only_on_an_exact_target(tmp_path, printed, code, logged) -> None:
    done, log, calls = _supervise(tmp_path, printed)
    assert done.returncode == code and logged in log, log
    # an unknown target starts neither the catch-up nor the hole repair
    assert "scripts/catchup_panel_chunked.py" not in calls
    assert any("repair_panel_holes" in c for c in calls) == (code == 0)


@pytest.mark.parametrize(("failures", "code", "deadline", "asked", "gave_up"), [
    (0, 75, "700", 1, False), (2, 75, "700", 3, False),
    (99, 75, "599", 1, True),        # too little time left for another attempt
    (99, 1, "700", 1, True)])        # asking again does not repair a register that cannot be published
def test_the_supervisor_asks_again_when_the_exchange_refuses(
        tmp_path, failures, code, deadline, asked, gave_up) -> None:
    """2026-12-23: one refused connection at 06:00 cost the whole day's prices."""
    refresh = f'echo x >> refreshes\n[ "$(wc -l < refreshes)" -gt {failures} ] || exit {code}\n'
    done, log, calls = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", refresh,
                                  ST_RETRY_WAIT="0", ST_DEADLINE=deadline)
    assert done.returncode == 0 and len((tmp_path / "refreshes").read_text().split()) == asked
    assert log.count("asking again") == asked - 1
    assert ("continuing with the last published table" in log) == gave_up
    # the other exchange reads come after the answer, never between two attempts
    assert [c.split()[1] for c in calls if "u0_pit_intervals" in c] == ["calendar", "delistings", "halts"]


def test_an_attempt_ends_at_the_deadline_and_the_wait_does_not_hold_the_lock(tmp_path) -> None:
    done, log, _ = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", "sleep 30\n", ST_DEADLINE="3")
    assert done.returncode == 0 and "FAILED rc=124" in log
    assert 'sleep "$ST_RETRY_WAIT" 9>&-' in (SCRIPTS / "catchup_supervisor.sh").read_text()


@pytest.mark.parametrize(("failing", "code", "published"), [
    ("nothing", 0, True), ("keyword-crawl", 75, False), ("refresh-szse", 75, False),
    ("build", 3, False), ("snapshot", 0, True), ("u0_st_forward.py publish", 3, True)])
def test_the_register_refresh_says_whether_asking_again_can_help(tmp_path, failing, code, published) -> None:
    import os
    import subprocess

    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/u0_st_register_refresh.sh"
    script.write_text((SCRIPTS / "u0_st_register_refresh.sh").read_text())
    python = tmp_path / "python"
    python.write_text(f'#!/bin/bash\necho "$*" >> calls\ncase "$*" in *"{failing}"*) exit 3 ;; esac\n')
    python.chmod(0o755)
    done = subprocess.run(["bash", str(script)], timeout=60, check=False, capture_output=True,
                          env={"PATH": os.environ["PATH"], "PY": str(python)})
    assert done.returncode == code
    assert ("u0_st_forward.py publish" in (tmp_path / "calls").read_text()) == published


@pytest.mark.parametrize(("code", "off", "attempts"), [
    (75, "1", ["0"]), (75, "0", ["0", "1"]), (3, "0", ["0"]), (0, "0", ["0"])])
def test_the_backup_gets_one_last_attempt_only_when_switched_on(tmp_path, code, off, attempts) -> None:
    refresh = f'echo "${{ST_SZ_BACKUP:-0}}" >> refreshes\n[ "${{ST_SZ_BACKUP:-0}}" = 1 ] || exit {code}\n'
    done, log, _ = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", refresh,
                              ST_RETRY_WAIT="0", ST_DEADLINE="1520" if off == "0" else "20", BACKUP_OFF=off,
                              ST_SZ_BACKUP="1")            # left over in somebody's shell: ignored
    assert done.returncode == 0 and (tmp_path / "refreshes").read_text().split() == attempts
    assert ("backup allowed: rc=0" in log) == (attempts == ["0", "1"])


@pytest.mark.parametrize(("code", "off", "used"), [
    (77, "0", True), (75, "0", True), (0, "0", False), (3, "0", False), (77, "1", False), (75, "1", False)])
def test_the_two_name_lists_are_used_only_when_switched_on_and_a_site_was_silent(tmp_path, code, off, used) -> None:
    """ENG_ST36: never beside a register that was read, nor for a failure of our own; ENG_ST33 is then not asked."""
    refresh = f'echo "${{ST_SZ_BACKUP:-0}}" >> refreshes\nexit {code}\n'
    done, _, calls = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", refresh, ST_RETRY_WAIT="0",
                                ST_DEADLINE="20" if off == "0" else "1520", BACKUP_OFF="0", TWO_LISTS_OFF=off)
    attempts = (tmp_path / "refreshes").read_text().split()
    assert done.returncode == 0 and ("scripts/u0_st_two_lists.py publish" in calls) == used
    assert attempts == (["0", "1"] if (code, off) == (75, "1") else ["0"])
    if used:                                               # before the prices, which read the table
        assert calls.index("scripts/u0_st_two_lists.py publish") < next(
            i for i, call in enumerate(calls) if "--print-target" in call)


def test_the_backup_attempt_ends_at_the_deadline_of_the_ordinary_ones(tmp_path) -> None:
    """The day's prices take seven hours; 1500 seconds of the deadline are kept for the backup."""
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin/timeout"
    stub.write_text('#!/bin/bash\ncase "$*" in *register_refresh*) echo "$1" >> limits ;; esac\nshift\nexec "$@"\n')
    stub.chmod(0o755)
    done, log, _ = _supervise(tmp_path, "2026-12-22 2026-12-22 CURRENT", "sleep 2\nexit 75\n", ST_RETRY_WAIT="0",
                              ST_DEADLINE="1530", BACKUP_OFF="0", PATH=f"{tmp_path}/bin:{os.environ['PATH']}")
    ordinary, backup = map(int, (tmp_path / "limits").read_text().split())
    assert done.returncode == 0 and 0 < ordinary <= 30 and 1500 <= backup <= 1528


@pytest.mark.parametrize(("failing", "allowed", "code", "last"), [
    ("nothing", "1", 0, "u0_st_sz_backup.py reconcile"),       # the register answered after all
    ("refresh-szse", "1", 0, "u0_st_sz_backup.py publish"),
    ("refresh-szse", "0", 75, "refresh-szse"),
    ("crawl", "1", 75, "refresh-szse --alone"),                # the backup needs the announcements; only a file is kept
    ("backup.py begin", "1", 0, "u0_st_sz_backup.py reconcile"),    # the backup never stops the register
    ("reconcile", "0", 0, "u0_st_sz_backup.py reconcile")])    # the table is published already
def test_the_refresh_uses_the_backup_only_for_a_silent_register(tmp_path, failing, allowed, code, last) -> None:
    import os
    import subprocess

    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/u0_st_register_refresh.sh"
    script.write_text((SCRIPTS / "u0_st_register_refresh.sh").read_text())
    python = tmp_path / "python"
    python.write_text(f'#!/bin/bash\necho "$*" >> calls\ncase "$*" in *"{failing}"*) exit 3 ;; esac\n')
    python.chmod(0o755)
    done = subprocess.run(["bash", str(script)], timeout=60, check=False, capture_output=True,
                          env={"PATH": os.environ["PATH"], "PY": str(python), "ST_SZ_BACKUP": allowed})
    calls = (tmp_path / "calls").read_text().splitlines()
    assert done.returncode == code and last in calls[-1]
    # ENG_ST31's own publish is never run on a register that was not read
    assert ("u0_st_forward.py publish" in " ".join(calls)) == ("reconcile" in last)


def test_the_days_name_list_comes_before_any_site_that_may_refuse(tmp_path):
    """It cannot be fetched later. The minute after 05:00 in China is waited out first."""
    import os
    import subprocess

    for name in ("scripts", "bin"):
        (tmp_path / name).mkdir()
    script = tmp_path / "scripts/u0_st_register_refresh.sh"
    script.write_text((SCRIPTS / "u0_st_register_refresh.sh").read_text())
    stubs = {
        "python": 'echo "$*" >> calls\ncase "$*" in *crawl*) exit 3 ;; esac\n',
        "sleep": 'echo "sleep" >> calls\n',
        "date": 'case "$*" in *%H%M*) echo >> asked; [ "$(wc -l < asked)" -le 2 ] && echo 0500 || echo 0501 ;;\n'
                '*) exec /bin/date "$@" ;; esac\n'}
    for name, body in stubs.items():
        (tmp_path / "bin" / name).write_text("#!/bin/bash\n" + body)
        (tmp_path / "bin" / name).chmod(0o755)
    done = subprocess.run(["bash", str(script)], timeout=60, check=False, capture_output=True,
                          env={"PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "PY": "python"})
    calls = (tmp_path / "calls").read_text().splitlines()
    assert done.returncode == 75
    assert calls[:3] == ["sleep", "sleep", "scripts/u0_st_forward.py snapshot"]
    # then yesterday's backup rows leave the table, before the first site can end this attempt
    assert calls[3] == "scripts/u0_st_sz_backup.py begin"
    assert calls[4].startswith("scripts/u0_st_announcements.py crawl") and len(calls) == 6
    assert calls[5].startswith("scripts/u0_st_announcements.py refresh-szse --alone")


@pytest.mark.parametrize(("fails", "clock", "tries", "waits"), [
    (1, "0501", 2, 1), (2, "0503", 3, 2), (9, "0501", 3, 2), (9, "0558", 3, 2),
    (9, "0559", 1, 0), (9, "0600", 1, 0), (9, "1606", 1, 0), (9, "0430", 1, 0), (0, "0501", 1, 0)])
def test_the_morning_list_is_tried_three_times_before_six(tmp_path, fails, clock, tries, waits):
    """On a morning that ends with cninfo's refusal there is no later attempt, and the day's list cannot be fetched afterwards."""
    import os
    import subprocess

    for name in ("scripts", "bin"):
        (tmp_path / name).mkdir()
    script = tmp_path / "scripts/u0_st_register_refresh.sh"
    script.write_text((SCRIPTS / "u0_st_register_refresh.sh").read_text())
    stubs = {"python": f'echo "$*" >> calls\ncase "$*" in *crawl*) exit 77 ;; *snapshot) [ "$(grep -c snapshot calls)" -gt {fails} ] ;; esac\n',
             "sleep": 'echo "sleep $*" >> calls\n',
             "date": f'case "$*" in *%H%M*) echo {clock} ;; *) exec /bin/date "$@" ;; esac\n'}
    for name, body in stubs.items():
        (tmp_path / "bin" / name).write_text("#!/bin/bash\n" + body)
        (tmp_path / "bin" / name).chmod(0o755)
    done = subprocess.run(["bash", str(script)], timeout=60, check=False, capture_output=True, text=True,
                          env={"PATH": f"{tmp_path}/bin:{os.environ['PATH']}", "PY": "python"})
    calls = (tmp_path / "calls").read_text().splitlines()
    assert done.returncode == 77 and sum("snapshot" in c for c in calls) == tries and calls.count("sleep 60") == waits
    assert ("instrument snapshot failed" in done.stdout) == (fails >= tries) and calls[tries + waits].endswith("begin")


def _supervise(tmp_path, printed, refresh="exit 0\n", **env):
    """Runs the real script on a temp tree whose python and helper scripts are stubs."""
    import os
    import subprocess

    text = (SCRIPTS / "catchup_supervisor.sh").read_text()
    assert text.count("cd /home/shanhefu/QuantAgent\n") == 1
    for name in ("AI_quant_venv/bin", "scripts", "runtime/paper/fresh_blind",
                 "runtime/data/u0/pit/_st_announcements"):
        (tmp_path / name).mkdir(parents=True)
    script = tmp_path / "scripts/catchup_supervisor.sh"
    script.write_text(text.replace("cd /home/shanhefu/QuantAgent\n", f"cd '{tmp_path}'\n"))
    (tmp_path / "scripts/u0_st_register_refresh.sh").write_text(refresh)
    (tmp_path / "printed").write_text(printed)
    python = tmp_path / "AI_quant_venv/bin/python3"
    python.write_text('#!/bin/bash\necho "$*" >> calls\n'
                      'case "$*" in *--print-target*) cat printed ;;\n'
                      '*"u0_st_two_lists.py enabled"*) exit "${TWO_LISTS_OFF:-1}" ;;\n'
                      '*"u0_st_sz_backup.py enabled"*) exit "${BACKUP_OFF:-1}" ;; esac\n')
    python.chmod(0o755)
    done = subprocess.run(["bash", str(script)], timeout=60, check=False,
                          env={"PATH": os.environ["PATH"], "MAX_ITERS": "1", **env})
    log = (tmp_path / "runtime/paper/fresh_blind/catchup_supervisor.log").read_text()
    return done, log, (tmp_path / "calls").read_text().splitlines()
