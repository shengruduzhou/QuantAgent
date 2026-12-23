"""Suspension representation for the traded-sessions-only silver panel (Cycle 32)."""

from __future__ import annotations

import pandas as pd
import pytest

from quantagent.backtest.ashare_execution_simulator import ExecutionTimingViolation
from quantagent.backtest.strict_v8 import run_strict_backtest_v8
from quantagent.data.ashare.session_gaps import (
    GAP_DELISTED,
    GAP_SUSPENDED,
    GAP_UNEXPLAINED,
    SessionGapError,
    augment_with_suspended_rows,
    classify_session_gaps,
    find_session_gaps,
    fold_suspension_snapshots,
    load_suspension_evidence,
)

SESSIONS = list(pd.bdate_range("2025-09-01", periods=8))
HELD = "600000.SH"
OTHER = "000001.SZ"


def _bar(symbol: str, day: pd.Timestamp, close: float) -> dict:
    return {"symbol": symbol, "trade_date": day, "open": close, "high": close, "low": close,
            "close": close, "volume": 1_000_000.0, "amount": close * 1_000_000.0,
            "available_at": day + pd.Timedelta(hours=15), "is_suspended": 0.0,
            "is_st": False, "is_limit_up": 0.0, "is_limit_down": 0.0}


def _panel(hole_days: tuple[int, ...] = (3, 4)) -> pd.DataFrame:
    rows = [_bar(OTHER, d, 10.0 + i) for i, d in enumerate(SESSIONS)]
    rows += [_bar(HELD, d, 20.0 + i) for i, d in enumerate(SESSIONS) if i not in hole_days]
    return pd.DataFrame(rows)


def _halt(symbol: str, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.DataFrame:
    return pd.DataFrame({"symbol": [symbol], "effective_start": [start],
                         "effective_end": [end], "suspension_reason": ["重大事项"]})


def test_gaps_come_from_the_calendar_not_the_panel_dates() -> None:
    panel = _panel()
    gaps = find_session_gaps(panel, SESSIONS)
    assert list(zip(gaps["symbol"], gaps["trade_date"])) == [
        (HELD, SESSIONS[3]), (HELD, SESSIONS[4])]
    assert set(gaps["gap_kind"]) == {"interior"}
    # a symbol that stops printing before the panel max has trailing gaps
    trailing = find_session_gaps(_panel(hole_days=(6, 7)), SESSIONS)
    assert list(trailing["gap_kind"]) == ["trailing", "trailing"]


def test_panel_date_off_calendar_is_refused() -> None:
    with pytest.raises(SessionGapError):
        find_session_gaps(_panel(), SESSIONS[:3] + SESSIONS[4:])


def test_classification_requires_interval_and_snapshot_coverage() -> None:
    gaps = find_session_gaps(_panel(), SESSIONS)
    halts = _halt(HELD, SESSIONS[3], SESSIONS[4])
    # snapshot only for the first gap day: the second stays unexplained even
    # though the interval spans it (no snapshot = no evidence)
    out = classify_session_gaps(gaps, suspension_intervals=halts, snapshot_dates=[SESSIONS[3]])
    assert list(out["classification"]) == [GAP_SUSPENDED, GAP_UNEXPLAINED]
    assert list(out["evidence"]) == ["eastmoney_suspension_snapshot",
                                     "outside_halt_snapshot_window"]
    none = classify_session_gaps(gaps, suspension_intervals=None, snapshot_dates=SESSIONS)
    assert set(none["classification"]) == {GAP_UNEXPLAINED}
    delisted = classify_session_gaps(gaps, suspension_intervals=None, snapshot_dates=SESSIONS,
                                     delisting_dates={HELD: SESSIONS[2]})
    assert set(delisted["classification"]) == {GAP_DELISTED}
    # the real U0 delisting table repeats rows: a duplicated index must not crash
    dup = pd.Series([SESSIONS[2], SESSIONS[2], SESSIONS[0]], index=[HELD, HELD, OTHER])
    again = classify_session_gaps(gaps, suspension_intervals=None, snapshot_dates=SESSIONS,
                                  delisting_dates=dup)
    assert set(again["classification"]) == {GAP_DELISTED}


def test_open_ended_halt_is_closed_at_last_snapshot() -> None:
    snaps = pd.DataFrame({
        "code": ["600000", "600000"], "name": ["x", "x"],
        "suspend_start": [SESSIONS[3], SESSIONS[3]], "suspend_end": [pd.NaT, pd.NaT],
        "suspension_reason": ["r", "r"], "snapshot_date": [SESSIONS[3], SESSIONS[4]],
    })
    iv = fold_suspension_snapshots(snaps, retrieved_at="2026-11-25T00:00:00+00:00")
    assert len(iv) == 1 and iv.loc[0, "symbol"] == HELD
    assert iv.loc[0, "effective_end"] == SESSIONS[4]
    for column in ("source", "source_endpoint", "retrieved_at", "available_at", "quality_status"):
        assert iv.loc[0, column]


def test_suspended_rows_are_untradeable_marks_at_the_carried_close() -> None:
    panel = _panel()
    out, classified = augment_with_suspended_rows(
        panel, sessions=SESSIONS, suspension_intervals=_halt(HELD, SESSIONS[3], SESSIONS[4]),
        snapshot_dates=SESSIONS)
    assert len(out) == len(panel) + 2
    rows = out[(out["symbol"] == HELD) & out["trade_date"].isin(SESSIONS[3:5])]
    assert (rows["close"] == 22.0).all()          # last traded raw close (session 2)
    assert (rows[["open", "high", "low"]].to_numpy() == 22.0).all()
    assert (rows["volume"] == 0).all() and (rows["amount"] == 0).all()
    assert (rows["is_suspended"] == 1).all()
    assert out.dtypes.equals(panel.dtypes)
    assert not out.duplicated(["symbol", "trade_date"]).any()


def test_unexplained_hole_is_not_filled() -> None:
    panel = _panel()
    out, classified = augment_with_suspended_rows(
        panel, sessions=SESSIONS, suspension_intervals=None, snapshot_dates=SESSIONS)
    assert len(out) == len(panel)
    assert set(classified["classification"]) == {GAP_UNEXPLAINED}


def _targets() -> pd.DataFrame:
    # hold HELD from session 0 onwards (signal-dated)
    return pd.DataFrame({HELD: [0.5] * 6, OTHER: [0.3] * 6}, index=SESSIONS[:6])


def test_held_name_with_omitted_suspension_row_fails_the_strict_simulator() -> None:
    """The FRESH books failure: the panel omits the halted session."""
    with pytest.raises(ExecutionTimingViolation, match="missing_execution_bar"):
        run_strict_backtest_v8(_targets(), _panel())


def test_held_name_through_an_evidenced_halt_is_valued_not_traded() -> None:
    out, _ = augment_with_suspended_rows(
        _panel(), sessions=SESSIONS, suspension_intervals=_halt(HELD, SESSIONS[3], SESSIONS[4]),
        snapshot_dates=SESSIONS)
    result = run_strict_backtest_v8(_targets(), out)
    nav = result.nav
    assert set(SESSIONS[3:5]) <= set(pd.to_datetime(nav.index))   # valued through the halt
    assert nav.notna().all()
    trades = result.trades
    on_halt = trades[(trades["symbol"].astype(str) == HELD)
                     & pd.to_datetime(trades["trade_date"]).isin(SESSIONS[3:5])]
    assert len(on_halt) and (on_halt["status"] == "rejected").all()
    assert set(on_halt["last_message"]) == {"suspended"}


def test_unexplained_hole_still_fails_closed_in_the_simulator() -> None:
    out, _ = augment_with_suspended_rows(
        _panel(), sessions=SESSIONS, suspension_intervals=None, snapshot_dates=SESSIONS)
    with pytest.raises(ExecutionTimingViolation, match="missing_execution_bar"):
        run_strict_backtest_v8(_targets(), out)


def test_load_evidence_counts_empty_snapshot_files_as_covered(tmp_path) -> None:
    staging = tmp_path / "pit" / "_suspension"
    staging.mkdir(parents=True)
    pd.DataFrame(columns=["code", "snapshot_date"]).to_parquet(staging / "20250904.parquet")
    _halt(HELD, SESSIONS[3], SESSIONS[4]).to_parquet(tmp_path / "pit" / "suspension_intervals.parquet")
    intervals, covered = load_suspension_evidence([tmp_path / "pit", tmp_path / "missing"])
    assert covered == [pd.Timestamp("2025-09-04")]
    assert len(intervals) == 1


def test_fresh_books_panel_gets_evidenced_suspension_rows(tmp_path, monkeypatch) -> None:
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "fresh_blind_daily.py"
    spec = importlib.util.spec_from_file_location("fresh_blind_daily_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    calendar = tmp_path / "calendar.parquet"
    pd.DataFrame({"trade_date": SESSIONS, "is_open": True}).to_parquet(calendar)
    pit = tmp_path / "fresh"
    (pit / "_suspension").mkdir(parents=True)
    for day in SESSIONS:
        pd.DataFrame(columns=["code", "snapshot_date"]).to_parquet(
            pit / "_suspension" / f"{day:%Y%m%d}.parquet")
    _halt(HELD, SESSIONS[3], SESSIONS[3]).to_parquet(pit / "suspension_intervals.parquet")
    monkeypatch.setattr(module, "CALENDAR", calendar)
    monkeypatch.setattr(module, "SUSPENSION_DIRS", [pit])
    monkeypatch.setattr(module, "DELISTINGS", [tmp_path / "absent.parquet"])

    out, report = module.with_suspension_rows(_panel(), SESSIONS[0])
    assert len(out) == len(_panel()) + 1
    assert report["by_classification"] == {"SUSPENDED": 1, "MISSING_UNEXPLAINED": 1}
    day = str(SESSIONS[4].date())
    assert report["unexplained"] == {HELD: {"sessions": 1, "first": day, "last": day}}


def test_integrity_is_not_current_when_holes_or_unverified_st_exist() -> None:
    from quantagent.data.ashare.session_gaps import panel_integrity

    panel = _panel()
    panel["is_st_provenance"] = "dated_pit_st_evidence"
    kwargs = dict(sessions=SESSIONS, snapshot_dates=SESSIONS, delisting_dates=None,
                  start=SESSIONS[0], expected_universe=_master())
    holed = panel_integrity(panel, suspension_intervals=None, **kwargs)
    assert holed["status"] == "INCOMPLETE"
    assert holed["interior_unexplained"] == 2
    assert holed["min_date_coverage"] == 0.5
    explained = panel_integrity(
        panel, suspension_intervals=_halt(HELD, SESSIONS[3], SESSIONS[4]), **kwargs)
    assert explained["status"] == "COMPLETE", explained["problems"]
    panel.loc[0, "is_st_provenance"] = "current_snapshot_broadcast"
    broadcast = panel_integrity(
        panel, suspension_intervals=_halt(HELD, SESSIONS[3], SESSIONS[4]), **kwargs)
    assert broadcast["status"] == "INCOMPLETE"
    assert broadcast["problems"][0].startswith("ST_PROVENANCE_UNVERIFIED 1 rows")


def _master(*extra: str) -> pd.DataFrame:
    symbols = [HELD, OTHER, *extra]
    return pd.DataFrame({"symbol": symbols, "listing_date": pd.Timestamp("2000-01-04"),
                         "delisting_date": pd.NaT})


def test_integrity_with_no_session_in_window_is_incomplete() -> None:
    """Auditor F4: an empty window must never be reported COMPLETE."""
    from quantagent.data.ashare.session_gaps import panel_integrity

    panel = _panel(hole_days=())
    panel["is_st_provenance"] = "dated_pit_st_evidence"
    report = panel_integrity(panel, sessions=SESSIONS, suspension_intervals=None,
                             snapshot_dates=SESSIONS, delisting_dates=None,
                             start=SESSIONS[-1] + pd.Timedelta(days=7),
                             expected_universe=_master())
    assert report["status"] == "INCOMPLETE"
    assert "NO_SESSIONS_IN_WINDOW" in report["problems"]


def test_integrity_expected_set_comes_from_the_master_not_the_panel() -> None:
    """Auditor F4: a listed name that never prints is invisible to a panel-derived
    expected set; against the master it is a coverage failure."""
    from quantagent.data.ashare.session_gaps import panel_integrity

    panel = _panel(hole_days=())                      # complete for the names it has
    panel["is_st_provenance"] = "dated_pit_st_evidence"
    kwargs = dict(sessions=SESSIONS, suspension_intervals=None, snapshot_dates=SESSIONS,
                  delisting_dates=None, start=SESSIONS[0])
    full = panel_integrity(panel, expected_universe=_master(), **kwargs)
    assert full["status"] == "COMPLETE", full["problems"]
    dropped = panel_integrity(panel, expected_universe=_master("600001.SH"), **kwargs)
    assert dropped["status"] == "INCOMPLETE"
    assert round(dropped["min_date_coverage"], 4) == round(2 / 3, 4)
    assert "EXPECTED_SYMBOLS_NEVER_IN_WINDOW 1" in dropped["problems"]
    # a dated delisting before the window removes it from the expected set
    gone = _master("600001.SH")
    gone.loc[gone["symbol"] == "600001.SH", "delisting_date"] = pd.Timestamp("2020-01-02")
    assert panel_integrity(panel, expected_universe=gone, **kwargs)["status"] == "COMPLETE"
    # no master at all fails closed
    missing = panel_integrity(panel, expected_universe=None, **kwargs)
    assert "EXPECTED_UNIVERSE_UNAVAILABLE" in missing["problems"]


def test_carried_mark_never_crosses_an_unexplained_session() -> None:
    """Auditor F3: a halt after an unexplained gap must not carry the old close."""
    panel = _panel(hole_days=(2, 3, 4, 5))   # only sessions 4..5 are halt-covered
    halt = _halt(HELD, SESSIONS[4], SESSIONS[5])
    out, classified = augment_with_suspended_rows(
        panel, sessions=SESSIONS, suspension_intervals=halt, snapshot_dates=SESSIONS)
    assert len(out) == len(panel)                       # nothing materialised
    assert set(classified["classification"]) == {GAP_UNEXPLAINED}
    assert set(classified.loc[classified["trade_date"] >= SESSIONS[4], "evidence"]) == {
        "halt_chain_broken"}
    # trimming to a later start must not hide the broken chain
    _, trimmed = augment_with_suspended_rows(
        panel, sessions=SESSIONS, suspension_intervals=halt, snapshot_dates=SESSIONS,
        start=SESSIONS[4])
    assert set(trimmed["classification"]) == {GAP_UNEXPLAINED}
    # a run that is halt-covered right from the prior bar is still materialised
    out2, _ = augment_with_suspended_rows(
        panel, sessions=SESSIONS, suspension_intervals=_halt(HELD, SESSIONS[2], SESSIONS[5]),
        snapshot_dates=SESSIONS)
    assert len(out2) == len(panel) + 4


def test_integrity_names_vendor_empty_symbols() -> None:
    from quantagent.data.ashare.session_gaps import panel_integrity

    panel = _panel(hole_days=())
    panel["is_st_provenance"] = "dated_pit_st_evidence"
    report = panel_integrity(panel, sessions=SESSIONS, suspension_intervals=None,
                             snapshot_dates=SESSIONS, delisting_dates=None, start=SESSIONS[0],
                             expected_universe=_master(), vendor_empty=["600001.SH"])
    assert report["status"] == "INCOMPLETE"
    assert "VENDOR_EMPTY_NO_EVIDENCE 1 (MISSING_UNEXPLAINED)" in report["problems"]


def test_exchange_register_explains_a_halt_eastmoney_overwrote(tmp_path) -> None:
    """Cycle 33 root cause: Eastmoney keeps only the latest halt per security."""
    latest = _halt(HELD, SESSIONS[6], SESSIONS[6])             # the later halt won
    register = _halt(HELD, SESSIONS[3], SESSIONS[4]).assign(evidence="exchange_halt_register")
    for name, table in (("exchange", register), ("eastmoney", latest)):
        (tmp_path / name).mkdir()
        table.to_parquet(tmp_path / name / "suspension_intervals.parquet")
        pd.DataFrame({"trade_date": SESSIONS}).to_parquet(tmp_path / name / "covered_sessions.parquet")
    gaps = find_session_gaps(_panel(), SESSIONS)

    def classify(*names):
        intervals, covered = load_suspension_evidence([tmp_path / n for n in names])
        return classify_session_gaps(gaps, suspension_intervals=intervals, snapshot_dates=covered)
    assert set(classify("eastmoney")["classification"]) == {GAP_UNEXPLAINED}
    both = classify("exchange", "eastmoney")
    assert set(both["classification"]) == {GAP_SUSPENDED}
    assert set(both["evidence"]) == {"exchange_halt_register"}


def test_a_daily_snapshot_is_one_more_evidence_directory(tmp_path) -> None:
    day = SESSIONS[3]
    _halt(HELD, day, day).assign(evidence="eod_quote_snapshot").to_parquet(
        tmp_path / "suspension_intervals.parquet")
    pd.DataFrame({"trade_date": [day]}).to_parquet(tmp_path / "covered_sessions.parquet")
    intervals, covered = load_suspension_evidence([tmp_path])
    out = classify_session_gaps(find_session_gaps(_panel(), SESSIONS),
                                suspension_intervals=intervals, snapshot_dates=covered)
    assert list(out["classification"]) == [GAP_SUSPENDED, GAP_UNEXPLAINED]
    assert list(out["evidence"]) == ["eod_quote_snapshot", "outside_halt_snapshot_window"]


def test_the_delisting_day_itself_is_not_a_missing_session() -> None:
    panel = _panel(hole_days=(6, 7))
    out = classify_session_gaps(find_session_gaps(panel, SESSIONS), suspension_intervals=None,
                                snapshot_dates=SESSIONS, delisting_dates={HELD: SESSIONS[6]})
    assert list(out["classification"]) == [GAP_DELISTED, GAP_DELISTED]


def _evidence_dirs(tmp_path, *, last_read, seeded=()):
    """An exchange register read 04-01..07-31 and Eastmoney's report behind it."""
    import json

    from quantagent.data.ashare import exchange_halts as eh

    register, eastmoney = tmp_path / "register", tmp_path / "eastmoney"
    (eastmoney / "_suspension").mkdir(parents=True)
    register.mkdir()

    def rows(evidence, items, quality="OK"):
        return pd.DataFrame([{
            "symbol": s, "effective_start": pd.Timestamp(a), "effective_end": pd.Timestamp(b),
            "suspension_reason": "", "evidence": evidence, "quality_status": quality,
            "retrieved_at": "2026-07-31T10:00:00+00:00"} for s, a, b in items])
    rows(eh.EVIDENCE, [("002898.SZ", "2026-05-06", "2026-06-25")],
         eh.SEEDED if seeded else "OK").to_parquet(register / "suspension_intervals.parquet")
    pd.DataFrame({"trade_date": pd.date_range("2026-04-01", "2026-07-31")}).to_parquet(
        register / "covered_sessions.parquet")
    (register / "suspension_manifest.json").write_text(json.dumps({"last_read": last_read}))
    rows("eastmoney_suspension_snapshot", [
        ("002898.SZ", "2026-05-06", "2026-06-26"), ("000001.SZ", "2026-06-26", "2026-06-26"),
        ("000002.SZ", "2026-03-30", "2026-08-04"), ("920001.BJ", "2026-06-26", "2026-06-26"),
    ]).to_parquet(eastmoney / "suspension_intervals.parquet")
    pd.DataFrame({"trade_date": pd.date_range("2026-03-01", "2026-08-31")}).to_parquet(
        eastmoney / "covered_sessions.parquet")
    return [register, eastmoney]


def _halted(directories, symbol, day):
    intervals, covered = load_suspension_evidence(directories)
    gap = pd.DataFrame({"symbol": [symbol], "trade_date": [pd.Timestamp(day)]})
    return classify_session_gaps(gap, suspension_intervals=intervals,
                                 snapshot_dates=covered)["classification"][0] == GAP_SUSPENDED


def test_the_exchange_register_overrides_eastmoney_where_it_was_read(tmp_path) -> None:
    dirs = _evidence_dirs(tmp_path, last_read={"SZSE": "2026-07-31"})
    assert _halted(dirs, "002898.SZ", "2026-06-25")
    assert not _halted(dirs, "002898.SZ", "2026-06-26")       # it traded that day
    assert not _halted(dirs, "000001.SZ", "2026-06-26")
    # outside the period or the exchange that was read, Eastmoney still counts
    assert not _halted(dirs, "000002.SZ", "2026-06-26")
    assert _halted(dirs, "000002.SZ", "2026-03-31") and _halted(dirs, "000002.SZ", "2026-08-03")
    assert _halted(dirs, "920001.BJ", "2026-06-26")


def test_a_delisting_period_runs_from_its_notice_to_the_dated_delisting(tmp_path) -> None:
    from quantagent.data.ashare.session_gaps import in_delisting_period, load_delisting_periods

    def write(**changed):
        pd.DataFrame({
            "symbol": ["600001.SH", "600001.SH", "000002.SZ"], "event": "DELIST_PERIOD",
            "announcement_date": pd.to_datetime(["2026-05-23", "2026-06-01", "2026-06-10"]),
            "effective_date": pd.to_datetime(["2026-06-01", "2026-06-01", "2026-06-18"]),
            "announcement_id": ["1", "2", "3"], "effective_basis": "body:x", "title": "t",
            **changed}).to_parquet(tmp_path / "events.parquet")
        return load_delisting_periods(
            tmp_path / "events.parquet", pd.Series({"600001.SH": pd.Timestamp("2026-06-29")}))
    periods = write()
    assert len(periods) == 2                                  # two notices, one period
    days = [("600001.SH", "2026-05-29", False), ("600001.SH", "2026-06-01", True),
            ("600001.SH", "2026-06-26", True), ("600001.SH", "2026-06-29", False),
            ("000002.SZ", "2026-06-17", False), ("000002.SZ", "2026-09-01", True),   # still running
            ("000003.SZ", "2026-06-18", False)]                                      # no evidence
    rows = pd.DataFrame([d[:2] for d in days], columns=["symbol", "trade_date"])
    assert list(in_delisting_period(rows, periods)) == [d[2] for d in days]
    # a late notice, or one whose first day could not be read, counts from its publication
    late = write(announcement_date=pd.Timestamp("2026-06-05")).set_index("symbol")["effective_start"]
    assert late.to_dict() == {"600001.SH": pd.Timestamp("2026-06-05"),
                              "000002.SZ": pd.Timestamp("2026-06-18")}
    undated = write(effective_date=pd.NaT)
    assert len(undated) == 2 and (undated["effective_start"] == undated["available_at"]).all()
    with pytest.raises(SessionGapError, match="no delisting-period notice"):
        write(event="ST_ON")
    with pytest.raises(SessionGapError, match="undated"):
        write(announcement_date=pd.NaT)


def test_a_per_security_query_only_speaks_for_that_security(tmp_path) -> None:
    dirs = _evidence_dirs(tmp_path, last_read={"SSE": "2026-07-31"}, seeded=True)
    assert not _halted(dirs, "002898.SZ", "2026-06-26")
    assert _halted(dirs, "000001.SZ", "2026-06-26")           # SZSE itself was never read


@pytest.mark.parametrize("dated", [None, pd.Series({"600999.SH": pd.Timestamp("2025-09-04")})])
def test_no_ending_rows_when_nobody_in_the_window_was_delisted(dated) -> None:
    from quantagent.data.ashare.session_gaps import delisting_execution_rows

    rows = delisting_execution_rows(_panel(()), SESSIONS, dated)
    assert rows.empty and {"symbol", "trade_date", "delisting_writeoff"} <= set(rows.columns)
