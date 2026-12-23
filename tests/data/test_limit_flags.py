"""Cycle 33: limit prices are rounded 四舍五入; the stored window changes in one step."""

from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import catchup_panel_chunked as cu  # noqa: E402
import recompute_limit_flags as rl  # noqa: E402

from quantagent.market_rules import ashare as rules  # noqa: E402

DAYS = list(pd.bdate_range("2026-05-11", "2026-07-10"))


def test_limit_prices_equal_exact_half_up_arithmetic() -> None:
    cents = np.arange(20, 60_000, 7)
    for ratio in ("0.05", "0.10", "0.20", "0.30"):
        up, down = rules.limit_price_cents(cents / 100.0, float(ratio))
        for got, factor in ((up, 1 + Decimal(ratio)), (down, 1 - Decimal(ratio))):
            exact = [int((Decimal(int(c)) * factor).quantize(Decimal(1), ROUND_HALF_UP)) for c in cents]
            assert np.array_equal(got, exact)
    limits = rules.price_limits(board=rules.SZ_MAIN, previous_close=2.05, trade_date="2026-07-10")
    assert (limits.limit_up, limits.limit_down) == (2.26, 1.85)


def _row(symbol="000001.SZ", close=1.85, prev_close=2.05):
    return pd.DataFrame({"symbol": [symbol], "trade_date": [pd.Timestamp("2026-07-10")], "close": [close],
                         "prev_close": [prev_close], "volume": [1e6], "is_st": [False]})


def test_a_limit_down_the_old_rounding_missed() -> None:
    assert cu.tradability_flags(_row(), cu.HALF_UP)["is_limit_down"].item()
    assert not cu.tradability_flags(_row(), cu.LEGACY_ROUNDING)["is_limit_down"].item()
    first = cu.tradability_flags(_row(prev_close=np.nan), cu.HALF_UP)
    assert not first["is_limit_up"].item() and not first["is_limit_down"].item()
    with pytest.raises(ValueError, match="unknown limit rule"):
        cu.tradability_flags(_row(), "x")


def test_the_vendor_adapters_round_the_same_way() -> None:
    from quantagent.data.providers.baostock_provider import _normalise_daily_frame
    from quantagent.data.providers.tickflow_provider import _derive_tradability_flags

    days = pd.to_datetime(["2026-07-09", "2026-07-10"])
    bars = pd.DataFrame({"symbol": "000001.SZ", "trade_date": days, "close": [2.05, 1.85],
                         "volume": 1e6, "is_st": False})
    vendor = pd.DataFrame({"symbol": "000001.SZ", "date": days, "close": [2.05, 1.85],
                           "preclose": [np.nan, 2.05], "volume": 1e6, "isST": "0", "tradestatus": "1"})
    for flags in (_derive_tradability_flags(bars), _normalise_daily_frame(vendor, point_in_time=False)):
        assert list(flags["is_limit_down"]) == [False, True] and not flags["is_limit_up"].any()


def _bars(symbol, closes, **changed):
    return pd.DataFrame({"symbol": symbol, "trade_date": DAYS, "close": closes, "volume": 1e6,
                         "is_limit_up": 0.0, "is_limit_down": 0.0, "is_suspended": 0.0,
                         "is_st": False, "is_st_provenance": "dated_pit_st_evidence",
                         "source": "tickflow_catchup_chunked"}).assign(**changed)


@pytest.fixture()
def window(tmp_path, monkeypatch):
    """One name per cause, and three rows that must stay as stored."""
    day = {str(d.date()): i for i, d in enumerate(DAYS)}

    def step(at, before, after):
        return [before if i < day[at] else after for i in range(len(DAYS))]
    rounding = _bars("000001.SZ", step("2026-06-10", 2.05, 1.85))                 # limit-down missed
    band = _bars("000002.SZ", step("2026-07-08", 10.0, 9.5), is_st=True)          # 5% band after 07-06
    band.loc[band.trade_date == "2026-07-08", "is_limit_down"] = 1.0
    reference = _bars("000003.SZ", 10.0)                                          # flag from nowhere
    reference.loc[reference.trade_date == "2026-06-10", "is_limit_up"] = 1.0
    period = _bars("000004.SZ", step("2026-06-23", 2.76, 0.31))                   # no limit that day
    hole = _bars("000005.SZ", step("2026-06-11", 10.0, 9.0))
    hole = hole[hole.trade_date != "2026-06-10"]                                  # reference unknown
    monkeypatch.setattr(cu, "PANEL", tmp_path / "silver/panel.parquet")
    monkeypatch.setattr(cu, "STAGING", tmp_path / "staging")
    monkeypatch.setattr(cu, "SUPERVISOR_LOCK", tmp_path / "supervisor.lock")
    monkeypatch.setattr(cu, "CALENDAR", tmp_path / "calendar.parquet")
    monkeypatch.setattr(cu, "SUSPENSION_DIRS", [])
    monkeypatch.setattr(cu, "DELISTINGS", [])
    cu.PANEL.parent.mkdir()
    pd.concat([rounding, band, reference, period, hole]).sort_values(
        ["trade_date", "symbol"]).to_parquet(cu.PANEL, index=False)
    pd.DataFrame({"trade_date": DAYS, "is_open": True}).to_parquet(cu.CALENDAR)

    def run(*argv):
        nonlocal runs
        runs += 1
        out = tmp_path / f"report{runs}"
        monkeypatch.setattr(sys, "argv", ["x", "--report-dir", str(out), *argv])
        code = rl.main()
        return code, pd.read_csv(out / "changes.csv"), json.loads((out / "summary.json").read_text())
    runs = 0
    return run


def test_the_dry_run_reports_every_change_and_writes_nothing_else(window, tmp_path) -> None:
    before = cu.PANEL.read_bytes()
    code, changes, summary = window()
    assert code == 0 and cu.PANEL.read_bytes() == before
    assert cu.window_limit_rule() == cu.LEGACY_ROUNDING == summary["stored_rule"]
    got = changes[["symbol", "trade_date", "column", "before", "after", "cause"]].values.tolist()
    assert sorted(got) == [
        ["000001.SZ", "2026-06-10", "is_limit_down", 0.0, 1.0, "rounding"],
        ["000002.SZ", "2026-07-08", "is_limit_down", 1.0, 0.0, "band"],
        ["000003.SZ", "2026-06-10", "is_limit_up", 1.0, 0.0, "reference"]]
    kept = pd.read_csv(tmp_path / "report1/kept_as_stored.csv")
    assert kept[["symbol", "kept"]].values.tolist() == [
        ["000004.SZ", "outside_band"], ["000005.SZ", "after_unexplained_hole"]]


def test_applying_changes_the_named_causes_and_the_rule_of_every_writer(window) -> None:
    before = pd.read_parquet(cu.PANEL)
    assert not cu.tradability_flags(_row())["is_limit_down"].item()         # new days: old rule
    code, _, summary = window("--apply", "rounding")
    after = pd.read_parquet(cu.PANEL)
    assert code == 0 and summary["applied_causes"] == ["rounding"]
    moved = after[(after.is_limit_down != before.is_limit_down) | (after.is_limit_up != before.is_limit_up)]
    assert moved[["symbol", "is_limit_down"]].values.tolist() == [["000001.SZ", 1.0]]
    assert cu.window_limit_rule() == cu.HALF_UP                             # from here: the new one
    assert cu.tradability_flags(_row())["is_limit_down"].item()


def test_an_interrupted_apply_stops_every_writer_until_it_is_run_again(
        window, tmp_path, monkeypatch) -> None:
    import recompute_limit_flags as rl

    real = rl._write_marker

    def killed_after_the_panel(marker, record):
        if not record.get("pending"):
            raise KeyboardInterrupt
        real(marker, record)
    monkeypatch.setattr(rl, "_write_marker", killed_after_the_panel)
    with pytest.raises(KeyboardInterrupt):
        window("--apply", "rounding")
    with pytest.raises(cu.LimitRulePending, match="run it again"):
        cu.tradability_flags(_row())
    monkeypatch.setattr(rl, "_write_marker", real)
    # the first report is the only record of the replaced flags: it is never overwritten
    record = (tmp_path / "report1/changes.csv").read_text()
    assert "rounding" in record
    with pytest.raises(SystemExit):
        window("--apply", "rounding", "--report-dir", str(tmp_path / "report1"))
    assert (tmp_path / "report1/changes.csv").read_text() == record
    code, changes, summary = window("--apply", "rounding")
    assert code == 0 and summary["stored_rule"] == "pending" and "rounding" not in set(changes["cause"])
    assert cu.window_limit_rule() == cu.HALF_UP


def test_a_refused_apply_leaves_the_old_rule_in_force(window, monkeypatch) -> None:
    import recompute_limit_flags as rl

    def refuse(*args, **kwargs):
        raise RuntimeError("disk full")
    monkeypatch.setattr(rl, "write_version", refuse)
    with pytest.raises(RuntimeError, match="disk full"):
        window("--apply", "rounding")
    assert cu.window_limit_rule() == cu.LEGACY_ROUNDING


def test_an_apply_waits_for_the_chain_and_the_coverage_guard(window) -> None:
    before, held = cu.PANEL.read_bytes(), cu.try_lock(cu.SUPERVISOR_LOCK)
    try:
        with pytest.raises(FileNotFoundError):                 # no report: it stopped at the lock
            window("--apply", "rounding")
    finally:
        held.close()
    assert cu.PANEL.read_bytes() == before


@pytest.mark.parametrize("argv", [["--apply", "band"], ["--apply", "all"],
                                  ["--apply", "rounding", "--panel", "x.parquet"]])
def test_an_apply_must_name_its_causes(window, argv) -> None:
    with pytest.raises(SystemExit) as stop:
        window(*argv)
    assert stop.value.code == 2


def test_no_live_writer_of_the_panel_has_its_own_limit_rounding() -> None:
    """After an apply, a private copy of the rule would mix two in one window."""
    for name in ("update_market_panel_daily", "repair_panel_holes", "backfill_fresh_trailing_symbols"):
        text = (SCRIPTS / f"{name}.py").read_text()
        assert "tradability_flags(" in text and "board_price_limit_vector" not in text, name


def test_the_daily_appender_follows_the_rule_of_its_panel(tmp_path) -> None:
    panel = tmp_path / "panel.parquet"
    assert cu.window_limit_rule(panel) == cu.LEGACY_ROUNDING
    (tmp_path / "limit_rule.json").write_text(json.dumps({"rule": cu.HALF_UP}))
    assert cu.window_limit_rule(panel) == cu.HALF_UP
