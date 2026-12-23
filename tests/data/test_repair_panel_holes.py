"""Cycle 33: interior FRESH holes are asked for again; nothing is inferred."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import repair_panel_holes as rh  # noqa: E402

SESS = list(pd.bdate_range("2026-05-11", "2026-06-05"))
HOLE = [pd.Timestamp("2026-05-19"), pd.Timestamp("2026-05-20")]
SZ, SH = "000639.SZ", "600037.SH"
BARS = rh.BAR_COLUMNS


def _panel_row(symbol, day, close=10.0, prov="dated_pit_st_evidence"):
    return {"symbol": symbol, "trade_date": day, "open": close, "high": close, "low": close,
            "close": close, "volume": 1e6, "amount": close * 1e6, "is_st": False,
            "is_st_provenance": prov, "st_evidence_sha256": "x", "is_limit_up": 0.0,
            "is_limit_down": 0.0, "is_suspended": 0.0, "source": "tickflow_catchup_chunked",
            "available_at": day + pd.Timedelta(days=1)}


def _vendor(days, close=10.0, **changed):
    """TickFlow's shape: volume in lots."""
    frame = pd.DataFrame([{"trade_date": str(d.date()), "open": close, "high": close, "low": close,
                           "close": close, "volume": 1e4, "amount": close * 1e6} for d in days])
    return frame.assign(**changed)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A checkout-shaped temp tree: a two-day hole in SZ, everything else complete."""
    paths = {"PANEL": tmp_path / "silver/market_panel.parquet",
             "CALENDAR": tmp_path / "calendar.parquet", "STAGING": tmp_path / "staging"}
    paths["PANEL"].parent.mkdir()
    for name, value in paths.items():
        monkeypatch.setattr(rh.cu, name, value)
    monkeypatch.setattr(rh.cu, "COHORT_START", pd.Timestamp("2026-05-19"))
    monkeypatch.setattr(rh.cu, "SUSPENSION_DIRS", [tmp_path / "halts"])
    monkeypatch.setattr(rh.cu, "DELISTINGS", [tmp_path / "none.parquet"])
    rows = [_panel_row(SZ, d) for d in SESS if d not in HOLE]
    rows += [_panel_row("000001.SZ", d) for d in SESS]
    pd.DataFrame(rows).to_parquet(paths["PANEL"])
    # the repair refuses a calendar that ends before the real today
    pd.DataFrame({"trade_date": [*SESS, pd.Timestamp("2099-12-31")],
                  "is_open": True}).to_parquet(paths["CALENDAR"])
    evidence = tmp_path / "st.parquet"
    pd.DataFrame({"symbol": [SZ, SH], "start_date": ["2026-01-01", "2026-05-20"],
                  "end_date": ["2026-12-31"] * 2, "is_st": [False] * 2,
                  "available_at": ["2026-01-01T00:00:00+08:00"] * 2}).to_parquet(evidence)
    monkeypatch.setattr(rh.cu.rep, "_tf_client", lambda: None)
    monkeypatch.setattr(rh.time, "sleep", lambda seconds: None)
    return tmp_path, evidence


def _run(monkeypatch, evidence, answer, *extra):
    calls = []

    def fetch(client, symbol, count):
        calls.append(symbol)
        return answer(symbol)
    monkeypatch.setattr(rh.cu.rep, "fetch_with_retry", fetch)
    monkeypatch.setattr(sys, "argv", ["repair", "--allow-network", "--historical-st-path",
                                      str(evidence), *extra])
    return rh.main(), calls


def _ledger():
    return json.loads((rh.cu.PANEL.parent / "hole_repair/requests.json").read_text())


def test_a_hole_is_filled_from_the_vendor_and_labelled(repo, monkeypatch) -> None:
    _, evidence = repo
    # +10% on the first missing day, so the bar after the hole is not a limit-up
    def answer(symbol):
        return pd.concat([_vendor([d for d in SESS if d < HOLE[0]], 9.0),
                          _vendor([d for d in SESS if d >= HOLE[0]])])
    panel = pd.read_parquet(rh.cu.PANEL)
    panel.loc[(panel.symbol == SZ) & (panel.trade_date == "2026-05-21"), "is_limit_up"] = 1.0
    panel.to_parquet(rh.cu.PANEL)
    code, calls = _run(monkeypatch, evidence, answer, "--apply")
    assert code == 0 and calls == [SZ]
    after = pd.read_parquet(rh.cu.PANEL)
    added = after[after["source"] == rh.SOURCE]
    assert list(added["trade_date"]) == HOLE and set(added["volume"]) == {1e6}
    assert set(added["is_st_provenance"]) == {"dated_pit_st_evidence"}
    # the flag computed across the hole is corrected; every other old cell is untouched
    assert after.loc[(after.symbol == SZ) & (after.trade_date == "2026-05-21"),
                     "is_limit_up"].item() == 0.0
    old = after[after["source"] != rh.SOURCE].reset_index(drop=True)
    before = panel.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(old.drop(columns="is_limit_up"),
                                  before.drop(columns="is_limit_up"), check_dtype=False)


@pytest.mark.parametrize("changed, verdict", [
    ({"close": 11.0}, "CLOSE_DISAGREES_WITH_PANEL"),
    ({"volume": 1e6}, "VOLUME_DISAGREES_WITH_PANEL"),       # already shares: x100 again
    ({"amount": 1e4}, "UNITS_NOT_VERIFIED"),
])
def test_an_answer_that_contradicts_the_panel_is_not_used(repo, monkeypatch, changed, verdict) -> None:
    _, evidence = repo
    before = rh.cu.PANEL.read_bytes()
    code, _ = _run(monkeypatch, evidence, lambda s: _vendor(SESS, **changed), "--apply")
    assert code == 0 and rh.cu.PANEL.read_bytes() == before
    assert _ledger()[SZ]["verdict"] == verdict


def test_a_bar_the_vendor_lacks_stays_missing_and_is_not_asked_daily(repo, monkeypatch) -> None:
    _, evidence = repo
    before = rh.cu.PANEL.read_bytes()

    def without_hole(symbol):
        return _vendor([d for d in SESS if d not in HOLE])
    _, calls = _run(monkeypatch, evidence, without_hole, "--apply")
    assert calls == [SZ] and rh.cu.PANEL.read_bytes() == before
    assert _ledger()[SZ]["absent"] == [str(d.date()) for d in HOLE]
    _, calls = _run(monkeypatch, evidence, without_hole, "--apply")
    assert calls == []
    old = {SZ: {**_ledger()[SZ], "asked_at": "2026-01-01T00:00:00"}}
    (rh.cu.PANEL.parent / "hole_repair/requests.json").write_text(json.dumps(old))
    _, calls = _run(monkeypatch, evidence, lambda s: None, "--apply")
    assert calls == [SZ] and _ledger() == old                 # a failed request proves nothing


def test_a_zero_volume_row_is_not_a_bar(repo, monkeypatch) -> None:
    _, evidence = repo
    vendor = _vendor(SESS)
    vendor.loc[vendor["trade_date"] == "2026-05-19", ["volume", "amount"]] = 0.0
    _run(monkeypatch, evidence, lambda s: vendor, "--apply")
    after = pd.read_parquet(rh.cu.PANEL)
    assert list(after.loc[after["source"] == rh.SOURCE, "trade_date"]) == [HOLE[1]]


def test_a_bar_without_a_statable_st_status_is_not_added(repo, monkeypatch) -> None:
    """600037.SH: dated SH evidence starts later and no unknown-ST row exists."""
    _, evidence = repo
    panel = pd.read_parquet(rh.cu.PANEL)
    panel["symbol"] = panel["symbol"].replace(SZ, SH)
    panel.to_parquet(rh.cu.PANEL)
    _run(monkeypatch, evidence, lambda s: _vendor(SESS), "--apply")
    after = pd.read_parquet(rh.cu.PANEL)
    assert list(after.loc[after["source"] == rh.SOURCE, "trade_date"]) == [HOLE[1]]
    assert _ledger()[SH]["verdict"] == "BAR_FOUND_BUT_ST_UNDATED"
    assert _ledger()[SH]["absent"] == ["2026-05-19"]


def test_a_dated_halt_is_never_requested(repo, monkeypatch) -> None:
    tmp_path, evidence = repo
    (tmp_path / "halts").mkdir()
    pd.DataFrame({"symbol": [SZ], "effective_start": [HOLE[0]], "effective_end": [HOLE[1]],
                  "suspension_reason": ["x"], "evidence": ["exchange_halt_register"]}).to_parquet(
        tmp_path / "halts/suspension_intervals.parquet")
    pd.DataFrame({"trade_date": SESS}).to_parquet(tmp_path / "halts/covered_sessions.parquet")
    _, calls = _run(monkeypatch, evidence, lambda s: _vendor(SESS), "--apply")
    assert calls == []


def test_apply_waits_for_the_catchup_lock(repo, monkeypatch) -> None:
    _, evidence = repo
    held = rh.cu._acquire_staging_lock(rh.cu.STAGING)
    code, calls = _run(monkeypatch, evidence, lambda s: _vendor(SESS), "--apply")
    held.close()
    assert code == rh.EXIT_LOCKED and calls == []


def test_a_panel_written_during_the_repair_is_not_overwritten(repo, monkeypatch) -> None:
    _, evidence = repo

    def answer(symbol):
        panel = pd.read_parquet(rh.cu.PANEL)
        panel.assign(source="another_writer").to_parquet(rh.cu.PANEL)
        return _vendor(SESS)
    with pytest.raises(rh.PanelVersionError, match="panel changed"):
        _run(monkeypatch, evidence, answer, "--apply")
    assert set(pd.read_parquet(rh.cu.PANEL)["source"]) == {"another_writer"}
    assert not (rh.cu.PANEL.parent / "hole_repair/requests.json").exists()     # asked again next run


def test_an_old_st_value_is_carried_from_before_the_loaded_part(repo, monkeypatch) -> None:
    """The repair loads 60 days; a name's last undated-ST row may be older."""
    _, evidence = repo
    panel = pd.read_parquet(rh.cu.PANEL)
    panel["symbol"] = panel["symbol"].replace(SZ, SH)                 # no dated ST on 05-19
    old = _panel_row(SH, pd.Timestamp("2024-01-02"), prov="current_snapshot_broadcast")
    pd.concat([pd.DataFrame([{**old, "is_st": True}]), panel]).to_parquet(rh.cu.PANEL, index=False)
    _run(monkeypatch, evidence, lambda s: _vendor(SESS), "--apply")
    after = pd.read_parquet(rh.cu.PANEL)
    added = after[after["source"] == rh.SOURCE].set_index("trade_date")["is_st"]
    assert added.to_dict() == {HOLE[0]: True, HOLE[1]: False}
