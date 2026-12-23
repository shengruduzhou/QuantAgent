"""Cycle 33: halts from the exchanges' own registers (real 2026 records)."""

from __future__ import annotations

import pandas as pd
import pytest

from quantagent.data.ashare import exchange_halts as eh

AS_OF, READ = "2026-12-22", "2026-12-22T10:13:00+00:00"


def _sz(code, halt, resume, reason="重大事项", kind=""):
    return {"zqdm": code, "zqjc": "x", "tpkssj": halt, "fpkssj": resume, "tpsj": kind, "tpyy": reason}


def _spans(frame, symbol):
    own = frame[frame["symbol"] == symbol]
    return [(str(a.date()), str(b.date()), bool(o)) for a, b, o in
            zip(own["effective_start"], own["effective_end"], own["halt_open"])]


def test_szse_event_log_replays_into_every_halt_of_a_security() -> None:
    records = [
        _sz("000016", "2026-09-04 开市", "", kind="停牌"),
        _sz("000016", "", "2026-08-28 开市", kind="取消停牌"),
        _sz("000016", "2026-08-24 开市", "", kind="停牌"),
        _sz("000016", "2026-04-29 开市", "2026-04-30 开市", kind="1天"),
        # 002731: a second halt record starts while the first is still running
        _sz("002731", "2026-05-06 开市", "", kind="停牌"),
        _sz("002731", "2026-07-06 开市", "2026-07-07 开市", kind="1天"),
        _sz("159390", "2026-05-20 开市", "", kind="停牌"),          # a fund
    ]
    out = eh.fold_szse(records + records[:2], as_of=AS_OF, retrieved_at=READ)
    assert _spans(out, "000016.SZ") == [("2026-04-29", "2026-04-29", False),
                                        ("2026-08-24", "2026-08-27", False),
                                        ("2026-09-04", "2026-12-22", True)]
    assert _spans(out, "002731.SZ") == [("2026-05-06", "2026-07-06", False)]
    assert set(out["symbol"]) == {"000016.SZ", "002731.SZ"}
    assert set(out["evidence"]) == {"exchange_halt_register"}


def test_szse_intraday_halts_never_become_halted_sessions() -> None:
    records = [
        _sz("000004", "2026-04-28 开市", ""),
        _sz("000004", "", "2026-06-23 开市"),
        _sz("000004", "2026-06-23 11:07:36", "2026-06-23 11:17:37", "盘中临时停牌"),
        _sz("000005", "2026-06-23 14:00:00", ""),                     # lifted at the next open
        _sz("000005", "", "2026-06-24 开市"),
        _sz("000006", "2026-06-23 开市", "2026-06-23 10:30:00"),
        _sz("000007", "2026-06-23 13:00:00", ""),                     # halted from the 24th on
        _sz("000007", "", "2026-06-26 开市"),
    ]
    out = eh.fold_szse(records, as_of=AS_OF, retrieved_at=READ)
    assert _spans(out, "000004.SZ") == [("2026-04-28", "2026-06-22", False)]
    assert _spans(out, "000007.SZ") == [("2026-06-24", "2026-06-25", False)]
    assert set(out["symbol"]) == {"000004.SZ", "000007.SZ"}


def _ss(code, start, end, stop="", kind="TR"):
    return {"productCode": code, "startStopDate": start, "endStopDate": end, "stopTime": stop,
            "controlType": kind, "stopReason": "重要公告", "type": "LXTP"}


def test_sse_records_keep_full_day_share_halts_only() -> None:
    out = eh.fold_sse([
        _ss("600193", "20260630", "20260703"), _ss("600193", "20260428", "20260605"),
        _ss("600228", "20260608", "20260608", stop="WH"),
        _ss("600229", "20260608", "20260608", stop="AM"),
        _ss("600230", "20260608", "20260608", kind="GB"),             # bond conversion
        _ss("600180", "20261215", ""),                                # still halted
        _ss("600181", "20261215", ""), _ss("600181", "20261215", "20261216"),   # later read wins
        _ss("600182", "20261224", ""),                                # announced for later
    ], as_of=AS_OF, retrieved_at=READ)
    assert _spans(out, "600193.SH") == [("2026-04-28", "2026-06-05", False),
                                        ("2026-06-30", "2026-07-03", False)]
    assert _spans(out, "600180.SH") == [("2026-12-15", "2026-12-22", True)]
    assert _spans(out, "600181.SH") == [("2026-12-15", "2026-12-16", False)]
    assert set(out["symbol"]) == {"600193.SH", "600228.SH", "600180.SH", "600181.SH"}


def test_a_changed_payload_is_an_error_not_no_halts() -> None:
    class Client:
        def __init__(self, payload):
            self.payload = payload

        def get_json(self, *a, **k):
            return type("R", (), {"ok": True, "payload": self.payload, "error": None,
                                  "retry_class": "OK"})()
    with pytest.raises(eh.HaltRegisterError, match="shape changed"):
        eh.fetch_szse(Client({"error": "x"}), "2026-05-01", "2026-05-31")
    with pytest.raises(eh.HaltRegisterError, match="read 1 of 3"):
        eh.fetch_szse(Client([{"metadata": {"pagecount": 1, "recordcount": 3}, "data": [{}]}]),
                      "2026-05-01", "2026-05-31")
    with pytest.raises(eh.HaltRegisterError, match="read 0 of 2"):
        eh.fetch_sse(Client({"pageHelp": {"total": 2}, "result": []}), "2026-05-01", "2026-05-31")


def test_a_read_before_the_open_only_covers_yesterday() -> None:
    assert eh.register_as_of("2026-12-21T21:00:00+00:00") == pd.Timestamp("2026-12-21")  # 05:00 CST
    assert eh.register_as_of("2026-12-22T07:30:00+00:00") == pd.Timestamp("2026-12-22")


def test_an_unreachable_exchange_keeps_its_intervals_and_does_not_hide_the_other(
        tmp_path, monkeypatch) -> None:
    """2026-12-22: www.szse.cn refused this host after ~100 requests."""
    import argparse

    import scripts.u0_pit_intervals as pit
    from quantagent.data.ashare.session_gaps import load_suspension_evidence

    kept = eh.fold_szse([_sz("000016", "2026-09-04 开市", "", kind="停牌")],
                        as_of="2026-12-01", retrieved_at="2026-12-01T10:00:00+00:00")
    kept.to_parquet(tmp_path / "suspension_intervals.parquet")
    calls = []

    def refused(client, lo, hi):
        calls.append(lo)
        raise ConnectionError("refused")
    monkeypatch.setattr(eh, "FETCH", {
        "SZSE": refused, "SSE": lambda c, lo, hi: [_ss("600193", "20260630", "20260703")]})
    code = pit.cmd_halts(argparse.Namespace(out_dir=str(tmp_path), start="2026-04-01",
                                            max_minutes=5, months_per_run=99))
    assert code == pit.EXIT_SUSPENSION_PARTIAL and len(calls) == 1      # no hammering
    intervals, covered = load_suspension_evidence([tmp_path])
    assert set(intervals["symbol"]) == {"000016.SZ", "600193.SH"}
    # the unread exchange's open halt is not extended past its last read
    assert intervals.set_index("symbol").loc["000016.SZ", "effective_end"] == pd.Timestamp("2026-12-01")
    assert pd.Timestamp("2026-07-03") in covered


def _halts(tmp_path, monkeypatch, szse, sse=None, now=None, **options):
    """Run the real refresh against stubbed registers; returns (exit code, manifest)."""
    import argparse
    import json

    import scripts.u0_pit_intervals as pit

    monkeypatch.setattr(eh, "FETCH", {
        "SZSE": szse, "SSE": sse or (lambda c, lo, hi: [_ss("600193", "20260630", "20260703")])})
    if now:
        monkeypatch.setattr(pit, "_now", lambda: now)
    code = pit.cmd_halts(argparse.Namespace(**{
        "out_dir": str(tmp_path), "start": "2026-04-01", "max_minutes": 5, "months_per_run": 99,
        **options}))
    return code, json.loads((tmp_path / "suspension_manifest.json").read_text())


def _known(tmp_path, *codes):
    rows = [_sz(c, "2026-09-04 开市", "2026-09-08 开市") for c in codes]
    table = eh.fold_szse(rows, as_of="2026-12-01", retrieved_at="2026-12-01T10:00:00+00:00")
    table.to_parquet(tmp_path / "suspension_intervals.parquet")
    return table


def _szse_rows(tmp_path):
    table = pd.read_parquet(tmp_path / "suspension_intervals.parquet")
    return table[table["source"] == eh.SOURCE["SZSE"]].reset_index(drop=True)


def test_a_reply_without_records_does_not_replace_the_known_halts(tmp_path, monkeypatch) -> None:
    known = _known(tmp_path, "000016", "300029")
    code, manifest = _halts(tmp_path, monkeypatch, lambda c, lo, hi: [])
    assert code != 0 and "no records" in manifest["errors"][0]
    assert "SZSE" not in manifest["last_read"] and "SSE" in manifest["last_read"]
    pd.testing.assert_frame_equal(_szse_rows(tmp_path), known, check_dtype=False)
    assert not list((tmp_path / "_register").glob("szse_*"))


def test_a_read_that_lost_a_known_halt_is_refused_by_name(tmp_path, monkeypatch) -> None:
    known = _known(tmp_path, "000016", "300029")
    asked = []

    def partial(client, lo, hi):
        asked.append(lo)
        return [_sz("000016", "2026-09-04 开市", "2026-09-08 开市")]
    code, manifest = _halts(tmp_path, monkeypatch, partial)
    assert code != 0 and "SZSE" not in manifest["last_read"]
    assert "300029.SZ@2026-09-04" in manifest["errors"][0]
    assert "000016" not in manifest["errors"][0]
    pd.testing.assert_frame_equal(_szse_rows(tmp_path), known, check_dtype=False)
    # the settled month it is missing from is read again, so a good reply heals it
    asked.clear()

    def complete(client, lo, hi):
        asked.append(lo)
        return [_sz(c, "2026-09-04 开市", "2026-09-08 开市") for c in ("000016", "300029")]
    code, manifest = _halts(tmp_path, monkeypatch, complete)
    assert code == 0 and "2026-09-01" in asked and "2026-05-01" not in asked
    assert set(_szse_rows(tmp_path)["symbol"]) == {"000016.SZ", "300029.SZ"}


def test_sse_must_repeat_every_known_halt_overlapping_the_period(tmp_path, monkeypatch) -> None:
    old = eh.fold_sse([_ss("600193", "20260320", "20260410"), _ss("600001", "20260301", "20260305")],
                      as_of="2026-12-01", retrieved_at="2026-12-01T10:00:00+00:00")
    new = eh.fold_sse([_ss("600002", "20260630", "20260703")],
                      as_of="2026-12-01", retrieved_at="2026-12-01T10:00:00+00:00")
    changes = eh.refused_changes("SSE", old, new, start="2026-04-01", as_of="2026-12-01")
    assert [c["symbol"] for c in changes] == ["600193.SH"]     # 600001 ended before the period


def test_an_unparseable_month_is_not_stored_and_heals_on_the_next_run(
        tmp_path, monkeypatch) -> None:
    good = [_sz("000016", "2026-09-04 开市", "2026-09-08 开市")]
    code, manifest = _halts(tmp_path, monkeypatch,
                            lambda c, lo, hi: [_sz("000016", "not a date", "")])
    assert code != 0 and "SZSE" not in manifest["last_read"]
    assert not list((tmp_path / "_register").glob("szse_*"))
    code, manifest = _halts(tmp_path, monkeypatch, lambda c, lo, hi: good)
    assert code == 0 and manifest["errors"] == []


def test_a_bad_month_already_stored_is_read_again(tmp_path, monkeypatch) -> None:
    import json

    raw = tmp_path / "_register"
    raw.mkdir()
    (raw / "szse_2026-05.json").write_text(json.dumps({
        "exchange": "SZSE", "start": "2026-05-01", "end": "2026-05-31",
        "retrieved_at": "2026-12-01T10:00:00+00:00", "records": [_sz("000016", "not a date", "")]}))
    code, _ = _halts(tmp_path, monkeypatch,
                     lambda c, lo, hi: [_sz("000016", "2026-09-04 开市", "2026-09-08 开市")])
    assert code == 0


@pytest.mark.parametrize(("exchange", "record"), [("SZSE", {"zqdm": "000016"}),
                                                  ("SSE", {"productCode": "600193"})])
def test_a_renamed_field_is_refused_before_it_is_stored(exchange, record) -> None:
    with pytest.raises(eh.HaltRegisterError, match="without"):
        eh.validate_month(exchange, [record], end="2026-05-31",
                          retrieved_at="2026-12-01T10:00:00+00:00")


def test_seeded_rows_keep_their_label_until_a_complete_read_replaces_them(
        tmp_path, monkeypatch) -> None:
    from quantagent.data.ashare.session_gaps import (
        GAP_SUSPENDED, classify_session_gaps, load_suspension_evidence)

    assert eh.SEEDED == "SEEDED_PER_SECURITY_QUERY"
    _known(tmp_path, "000016", "300029").assign(quality_status=eh.SEEDED).to_parquet(
        tmp_path / "suspension_intervals.parquet")

    def refused(client, lo, hi):
        raise ConnectionError("refused")
    good = [_sz(c, "2026-09-04 开市", "2026-09-08 开市") for c in ("000016", "300029")]
    for szse in (refused, lambda c, lo, hi: [], lambda c, lo, hi: good[:1], refused):
        code, manifest = _halts(tmp_path, monkeypatch, szse)
        assert code != 0 and set(_szse_rows(tmp_path)["quality_status"]) == {eh.SEEDED}
        assert manifest["quality_status"][eh.SOURCE["SZSE"]] == {eh.SEEDED: 2}
    # the label is provenance, not a rejection: the halts still explain gaps
    intervals, covered = load_suspension_evidence([tmp_path])
    gaps = pd.DataFrame({"symbol": ["300029.SZ"], "trade_date": [pd.Timestamp("2026-09-07")],
                         "gap_kind": ["interior"]})
    out = classify_session_gaps(gaps, suspension_intervals=intervals, snapshot_dates=covered)
    assert (out["classification"][0], out["evidence"][0]) == (GAP_SUSPENDED, eh.EVIDENCE)
    code, manifest = _halts(tmp_path, monkeypatch, lambda c, lo, hi: good)
    assert code == 0 and set(_szse_rows(tmp_path)["quality_status"]) == {"OK"}
    assert manifest["quality_status"][eh.SOURCE["SZSE"]] == {"OK": 2}


def test_a_reply_without_the_resumption_does_not_reopen_an_ended_halt(tmp_path, monkeypatch) -> None:
    """002808.SZ: dropping the resumption record ran its June halt on until December."""
    known = _known(tmp_path, "000016", "002808")
    good = _sz("000016", "2026-09-04 开市", "2026-09-08 开市")

    def answer(resume):
        return lambda c, lo, hi: [good, _sz("002808", "2026-09-04 开市", resume)]
    code, manifest = _halts(tmp_path, monkeypatch, answer(""))
    assert code != 0 and "SZSE" not in manifest["last_read"]
    assert "002808.SZ@2026-09-04 ended halt reopened" in manifest["errors"][0]
    pd.testing.assert_frame_equal(_szse_rows(tmp_path), known, check_dtype=False)
    code, manifest = _halts(tmp_path, monkeypatch, answer("2026-09-15 开市"))
    assert code != 0 and "002808.SZ@2026-09-04 ended halt lengthened" in manifest["errors"][0]


def test_a_running_halt_may_go_on_and_end() -> None:
    def fold(code, end, as_of, exchange="SZSE"):
        if exchange == "SSE":
            return eh.fold_sse([_ss(code, "20260904", end)], as_of=as_of,
                               retrieved_at=f"{as_of}T10:00:00+00:00")
        return eh.fold_szse([_sz(code, "2026-09-04 开市", end)], as_of=as_of,
                            retrieved_at=f"{as_of}T10:00:00+00:00")
    def changes(exchange, old, new):
        return eh.refused_changes(exchange, old, new, start="2026-04-01", as_of="2026-09-10")
    running = fold("000016", "", "2026-09-07")
    for end in ("", "2026-09-10 开市"):
        assert changes("SZSE", running, fold("000016", end, "2026-09-10")) == []
    # SSE publishes a planned last day: cut at the read, it had not ended yet
    planned = fold("600193", "20260909", "2026-09-07", "SSE")
    assert not planned["halt_open"].any()
    assert changes("SSE", planned, fold("600193", "20260909", "2026-09-10", "SSE")) == []


def test_only_the_named_change_is_accepted_and_it_is_recorded(tmp_path, monkeypatch) -> None:
    _known(tmp_path, "000016", "002808", "300029")
    keep = _sz("000016", "2026-09-04 开市", "2026-09-08 开市")
    moved = _sz("002808", "2026-09-07 开市", "2026-09-08 开市")          # revised start date

    def run(records, *accept):
        return _halts(tmp_path, monkeypatch, lambda c, lo, hi: records,
                      accept_change=list(accept), reason="notice 1")
    # 300029 was lost as well: accepting 002808 does not let it through
    code, manifest = run([keep, moved], "002808.SZ@2026-09-04")
    assert code != 0 and "300029.SZ@2026-09-04 missing" in manifest["errors"][0]
    assert manifest["acknowledged"] == [] and len(_szse_rows(tmp_path)) == 3
    full = [keep, moved, _sz("300029", "2026-09-04 开市", "2026-09-08 开市")]
    code, manifest = run(full, "002808.SZ@2026-09-04")
    assert code == 0 and manifest["errors"] == []
    one, = manifest["acknowledged"]
    assert (one["symbol"], one["start"], one["reason"]) == ("002808.SZ", "2026-09-04", "notice 1")
    assert one["old"]["effective_start"] == "2026-09-04" and one["accepted_at"]
    assert [r["effective_start"] for r in one["new"]] == ["2026-09-07"]
    rows = _szse_rows(tmp_path).set_index("symbol")["effective_start"]
    assert rows["002808.SZ"] == pd.Timestamp("2026-09-07") and len(rows) == 3
    # the record outlives later runs; an acknowledgement that matches nothing is an error
    code, manifest = run(full, "000016.SZ@2026-09-04")
    assert code != 0 and "000016.SZ@2026-09-04" in manifest["errors"][0]
    assert manifest["acknowledged"] == [one]


@pytest.mark.parametrize("argv", [
    ["halts", "--accept-change", "002808.SZ@2026-05-06"],                      # no reason
    ["halts", "--accept-change", "002808", "--reason", "x"],
    ["calendar", "--accept-change", "002808.SZ@2026-05-06", "--reason", "x"]])
def test_an_acknowledgement_must_be_exact(argv, monkeypatch) -> None:
    import sys

    import scripts.u0_pit_intervals as pit
    monkeypatch.setattr(sys, "argv", ["u0", *argv])
    with pytest.raises(SystemExit) as stop:
        pit.main()
    assert stop.value.code == 2


@pytest.fixture()
def server():
    """A loopback server: /big, /away (a redirect), /ok."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            self.send_response(302 if path == "/away" else 200)
            if path == "/away":
                self.send_header("Location", "/ok")
            self.end_headers()
            self.wfile.write(b"[" + b"1," * (5000 if path == "/big" else 0) + b"1]")

        def log_message(self, *args):
            pass
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_the_register_client_stays_on_its_host_and_caps_the_size(server) -> None:
    from quantagent.data.ashare.http import RETRY_PERMANENT, HttpClient

    client = HttpClient(max_attempts=1, follow_redirects=False, max_bytes=1000)
    assert client.get_json(server + "/ok").payload == [1]
    away = client.get_json(server + "/away")
    assert (away.ok, away.status_code, away.retry_class) == (False, 302, RETRY_PERMANENT)
    big = client.get_json(server + "/big")
    assert not big.ok and big.retry_class == RETRY_PERMANENT and "1000 bytes" in big.error
    assert HttpClient(max_attempts=1).get_json(server + "/away").payload == [1]   # default unchanged


def test_a_long_backlog_is_read_over_several_runs(tmp_path, monkeypatch) -> None:
    """www.szse.cn refused this machine after about 100 requests in one evening."""
    asked = []

    def szse(client, lo, hi):
        asked.append(lo[:7])
        return [_sz("000016", f"{lo[:7]}-08 开市", f"{lo[:7]}-10 开市")]
    _known(tmp_path, "000019")                                    # what the table held before
    runs = [_halts(tmp_path, monkeypatch, szse, now="2026-09-20T10:00:00+00:00", months_per_run=2)
            for _ in range(2)]
    assert asked == ["2026-04", "2026-05", "2026-06", "2026-07"]  # no month is asked twice
    assert all(code for code, _ in runs) and "next run continues" in runs[-1][1]["errors"][0]
    assert set(_szse_rows(tmp_path)["symbol"]) == {"000019.SZ"}   # nothing half-read is published


def test_halt_registers_are_read_over_https_with_the_strict_client(tmp_path, monkeypatch) -> None:
    seen = []

    def refused(client, lo, hi):
        seen.append(client)
        raise ConnectionError("refused")
    _halts(tmp_path, monkeypatch, refused)
    assert not seen[0].follow_redirects and seen[0].max_bytes == eh.MAX_PAGE_BYTES
    assert eh.SZSE_URL.startswith("https://www.szse.cn/")
    assert eh.SSE_URL.startswith("https://query.sse.com.cn/")
