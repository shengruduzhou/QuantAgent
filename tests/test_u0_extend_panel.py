"""Forward extension of the U0 raw panel: universe, quota window, resume safety."""
from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare.acquire import BarAcquisition, ProviderSpec, completed_symbols
from quantagent.data.ashare.http import RETRY_OK, RETRY_PERMANENT, RETRY_RATE_LIMITED, RETRY_TRANSIENT
from quantagent.data.ashare.sources import SourceResult, TickFlowSource

REPO = Path(__file__).resolve().parents[1]
JST = dt.timezone(dt.timedelta(hours=9))


@pytest.fixture(scope="module")
def ext():
    spec = importlib.util.spec_from_file_location("u0_extend_panel", REPO / "scripts/u0_extend_panel.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["u0_extend_panel"] = module
    spec.loader.exec_module(module)
    return module


class _Klines:
    def __init__(self, answers):
        self.answers = list(answers)

    def get(self, symbol, **kwargs):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class _Client:
    def __init__(self, *answers):
        self.klines = _Klines(answers)


class RateLimitError(Exception):
    pass


def _bars(*days):
    stamps = [int(pd.Timestamp(d, tz="Asia/Shanghai").timestamp() * 1000) for d in days]
    return pd.DataFrame({"timestamp": stamps, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                         "volume": 5.0, "amount": 5000.0})


def test_throttled_and_dropped_requests_stay_retryable():
    source = TickFlowSource(_Client(RateLimitError("请求频率超限 (10/min)"), ConnectionError("reset"),
                                    ValueError("unknown symbol")))
    classes = [source.daily_bars("600519.SH").retry_class for _ in range(3)]
    assert classes == [RETRY_RATE_LIMITED, RETRY_TRANSIENT, RETRY_PERMANENT]


def test_fetch_window_backs_off_and_cuts_the_extra_session(ext):
    source = TickFlowSource(_Client(RateLimitError("429"),
                                    _bars("2026-07-17", "2026-07-20", "2026-12-22", "2026-12-23")))
    slept = []
    result = ext.fetch_window(source, "600519.SH", pd.Timestamp("2026-12-22"), sleep=slept.append)
    assert slept == [65]
    assert list(result.frame["trade_date"].dt.strftime("%Y-%m-%d")) == ["2026-07-20", "2026-12-22"]
    assert result.rows == 2


def test_universe_keeps_names_that_left_and_adds_new_listings(ext):
    master = pd.DataFrame({
        "symbol": ["600519.SH", "600087.SH", "601059.SH", "900901.SH"],
        "security_type": ["A_share", "A_share", "A_share", "B_share"],
        "delisting_date": [None, "2014-06-05", "2026-08-10", None]})
    instruments = pd.DataFrame({
        "symbol": ["600519.SH", "688825.SH", "301639.SZ", "600849.SH", "510300.SH"],
        "instrument_type": ["stock", "stock", "stock", "stock", "etf"],
        "listing_date": ["2001-08-27", "2026-07-27", "1970-01-01", None, "2012-05-28"]})
    symbols, stats = ext.extension_universe(master, instruments, pd.Timestamp("2026-12-22"))
    assert symbols == ["600519.SH", "601059.SH", "688825.SH"]
    assert stats["in_snapshot_but_unplaced"] == ["301639.SZ", "600849.SH"]


@pytest.mark.parametrize("stamp,reserved", [
    ("2026-12-23 05:44", False), ("2026-12-23 05:45", True), ("2026-12-23 13:09", True),
    ("2026-12-23 13:10", False), ("2026-12-26 08:00", False)])
def test_catch_up_window_is_reserved_on_weekdays(ext, stamp, reserved):
    now = pd.Timestamp(stamp).to_pydatetime().replace(tzinfo=JST)
    assert ext.in_reserved_window(now) is reserved


def test_budget_ends_before_the_next_weekday_catch_up(ext):
    now = dt.datetime(2026, 12, 23, 0, 45, tzinfo=JST)
    assert ext.minutes_until_reserved(now) == pytest.approx(300)
    friday_evening = dt.datetime(2026, 12, 25, 22, 0, tzinfo=JST)
    assert ext.minutes_until_reserved(friday_evening) == pytest.approx((48 + 7.75) * 60)


def test_interrupted_partition_write_is_not_a_completed_symbol(tmp_path, monkeypatch):
    frame = _bars("2026-07-20").assign(trade_date=pd.Timestamp("2026-07-20"))

    def fetch(symbol):
        return SourceResult(frame, "tickflow", "x", RETRY_OK, "now", len(frame))

    def torn(self, path, **kwargs):
        Path(path).write_bytes(b"PAR1")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", torn)
    worker = BarAcquisition(tmp_path / "s", tmp_path / "l.csv", [ProviderSpec("tickflow", fetch)])
    with pytest.raises(OSError):
        worker.run(["600519.SH"])
    assert completed_symbols(tmp_path / "s") == set()
    assert not list((tmp_path / "s").iterdir())


# -- assembly, on rows cut from the certified panel and the real TickFlow answers ------------
FIXTURES = REPO / "tests/fixtures/eod_snapshot"
THROUGH = "2026-07-29"


@pytest.fixture
def lake(ext, tmp_path, monkeypatch):
    import hashlib
    import json

    u0 = tmp_path / "u0"
    monkeypatch.setattr(ext, "U0", u0)
    for folder in ("panel", "pit/_st_forward/instrument_snapshots"):
        (u0 / folder).mkdir(parents=True)
    certified = pd.read_parquet(FIXTURES / "u0_certified_tail.parquet")
    certified.to_parquet(u0 / "panel/daily_bars_raw.parquet", index=False)
    digest = hashlib.sha256((u0 / "panel/daily_bars_raw.parquet").read_bytes()).hexdigest()
    (u0 / "panel/panel_manifest.json").write_text(json.dumps({"panel_sha256": digest[:16]}))
    names = sorted(certified["symbol"].unique())
    pd.DataFrame({"symbol": names, "security_type": "A_share", "delisting_date": pd.NaT}).to_parquet(
        u0 / "security_master.parquet")
    pd.DataFrame({"symbol": names, "instrument_type": "stock", "listing_date": pd.Timestamp("2010-01-04")}).to_parquet(
        u0 / "pit/_st_forward/instrument_snapshots/instruments_20260729T050000.parquet")
    pd.DataFrame({"trade_date": pd.bdate_range("2026-07-01", "2026-08-31"), "is_open": True}).to_parquet(
        u0 / "pit/trading_calendar.parquet")
    return ext


def stage(module, bars=None, skip=()):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet") if bars is None else bars
    staging = module.staging_dir(pd.Timestamp(THROUGH))
    staging.mkdir(parents=True)
    done = [s for s in sorted(bars["symbol"].unique()) if s not in skip]
    for symbol in done:
        bars[bars["symbol"].eq(symbol)].to_parquet(staging / f"sym_{symbol.replace('.', '_')}.parquet", index=False)
    pd.DataFrame({"symbol": done, "retry_class": "OK"}).to_csv(
        staging.with_name(f"{staging.name}_ledger.csv"), index=False)


def assemble(module, monkeypatch, *extra):
    import json

    monkeypatch.setattr(sys, "argv", ["u0_extend_panel.py", "assemble", "--through", THROUGH, *extra])
    code = module.main()
    folder = next((module.U0 / "panel/extended").glob("[0-9]*"))
    return code, folder, json.loads((folder / "manifest.json").read_text())


def test_each_name_continues_from_its_own_last_certified_bar(lake, monkeypatch):
    stage(lake)
    before = (lake.U0 / "panel/daily_bars_raw.parquet").read_bytes()
    code, folder, manifest = assemble(lake, monkeypatch)
    assert code == 0 and manifest["status"] == "COMPLETE"
    full = pd.read_parquet(folder / "daily_bars_raw.parquet")
    certified = pd.read_parquet(FIXTURES / "u0_certified_tail.parquet")
    assert not full.duplicated(["symbol", "trade_date"]).any()
    assert full.groupby("symbol")["trade_date"].max().eq(pd.Timestamp(THROUGH)).all()
    # Certified 688244 stops on 07-23; the missing 07-24 session is filled, not skipped.
    assert certified.loc[certified["symbol"].eq("688244.SH"), "trade_date"].max() == pd.Timestamp("2026-07-23")
    assert len(full[full["symbol"].eq("688244.SH") & full["trade_date"].eq("2026-07-24")]) == 1
    assert manifest["rows_filling_certified_last_session"] == 2
    assert manifest["continuity"]["withheld"] == []
    assert (lake.U0 / "panel/daily_bars_raw.parquet").read_bytes() == before


def test_a_restated_overlap_price_withholds_the_name(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    hit = bars["symbol"].eq("000655.SZ") & bars["trade_date"].eq("2026-07-22")
    bars.loc[hit, ["open", "high", "low", "close"]] -= 0.05
    stage(lake, bars)
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["continuity"]["withheld"] == [{"symbol": "000655.SZ", "reason": "price"}]
    full = pd.read_parquet(folder / "daily_bars_raw.parquet")
    assert full.loc[full["symbol"].eq("000655.SZ"), "trade_date"].max() == pd.Timestamp("2026-07-24")


def test_unit_and_ohlc_defects_are_quarantined_with_the_gap_reported(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    one = bars["symbol"].eq("920792.BJ")
    bars.loc[one & bars["trade_date"].eq("2026-07-28"), "volume"] /= 100
    bars.loc[one & bars["trade_date"].eq("2026-07-27"), "high"] = 0.01
    stage(lake, bars)
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["quarantined_rows"] == {"unit": 1, "ohlc": 1}
    assert manifest["session_gaps"] == {"MISSING_UNEXPLAINED": 2}


def test_a_vwap_outside_the_range_without_a_unit_explanation_stays_as_suspect(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    hit = bars["symbol"].eq("920792.BJ") & bars["trade_date"].eq("2026-07-28")
    bars.loc[hit, "amount"] *= 0.8
    stage(lake, bars)
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["quarantined_rows"] == {} and manifest["suspect_rows"] == 1
    rows = pd.read_parquet(folder / "extension_rows.parquet")
    assert rows.loc[rows["quality_status"].eq("SUSPECT"), "symbol"].tolist() == ["920792.BJ"]


def test_an_unfinished_fetch_never_becomes_a_full_panel(lake, monkeypatch):
    stage(lake, skip=("920792.BJ",))
    with pytest.raises(SystemExit, match="1 of 3 names not fetched"):
        assemble(lake, monkeypatch)
    _, folder, manifest = assemble(lake, monkeypatch, "--allow-partial")
    assert manifest["status"] == "PARTIAL_PREVIEW" and folder.name.endswith("_partial")
    assert not (folder / "daily_bars_raw.parquet").exists()


def test_a_changed_certified_panel_is_refused(lake, monkeypatch):
    stage(lake)
    path = lake.U0 / "panel/daily_bars_raw.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="certified panel hash"):
        assemble(lake, monkeypatch)


def _snapshot_day(monkeypatch, state):
    """A published snapshot for 2026-07-30 carrying the real 07-29 values."""
    import u0_eod_snapshot as eod_script

    day = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    day = day[day["trade_date"].eq(THROUGH)].assign(trade_date=pd.Timestamp("2026-07-30"), source="tencent",
                                                         after_hours_volume=100.0, after_hours_amount=1000.0)
    monkeypatch.setattr(eod_script, "acceptance_state", lambda: {"state": state, "convention": {
        "SZ_Main": "including_after_hours", "STAR": "excluding_after_hours", "BSE": "including_after_hours"}})
    monkeypatch.setattr(eod_script, "published_sessions", lambda: [pd.Timestamp("2026-07-30")])
    monkeypatch.setattr(eod_script, "load_published", lambda session: (day, None))


def test_snapshot_bars_are_off_by_default_and_refused_before_acceptance(lake, monkeypatch):
    stage(lake)
    _snapshot_day(monkeypatch, "NOT_ACCEPTED")
    with pytest.raises(SystemExit, match="ENG_EOD1"):
        assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-30")
    with pytest.raises(SystemExit, match="go together"):
        assemble(lake, monkeypatch, "--snapshot-through", "2026-07-30")
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["snapshot_bars"] is False
    assert set(pd.read_parquet(folder / "extension_rows.parquet")["serving_provider"]) == {"tickflow"}


def test_accepted_snapshot_bars_leave_a_source_boundary_per_name(lake, monkeypatch):
    stage(lake)
    _snapshot_day(monkeypatch, "ACCEPTED")
    _, folder, _ = assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-30")
    seams = pd.read_parquet(folder / "source_boundaries.parquet")
    assert sorted(seams["symbol"]) == ["000655.SZ", "688244.SH", "920792.BJ"]
    assert set(seams["provider_after"]) == {"tencent_eod_snapshot"}
    assert set(seams["boundary_date"]) == {"2026-07-30"}
    rows = pd.read_parquet(folder / "extension_rows.parquet").set_index(["symbol", "trade_date"])["volume"].unstack()
    dropped = rows[pd.Timestamp(THROUGH)] - rows[pd.Timestamp("2026-07-30")]
    assert dropped.to_dict() == {"000655.SZ": 0.0, "688244.SH": 100.0, "920792.BJ": 0.0}
