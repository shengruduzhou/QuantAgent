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
                                            max_minutes=5))
    assert code == pit.EXIT_SUSPENSION_PARTIAL and len(calls) == 1      # no hammering
    intervals, covered = load_suspension_evidence([tmp_path])
    assert set(intervals["symbol"]) == {"000016.SZ", "600193.SH"}
    # the unread exchange's open halt is not extended past its last read
    assert intervals.set_index("symbol").loc["000016.SZ", "effective_end"] == pd.Timestamp("2026-12-01")
    assert pd.Timestamp("2026-07-03") in covered
