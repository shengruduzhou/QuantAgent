"""Forward extension of the U0 raw panel: universe, quota window, resume safety."""
from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import forward_execution as forward
from quantagent.data.ashare.acquire import BarAcquisition, ProviderSpec, completed_symbols, terminal_failures
from quantagent.data.ashare.http import (
    RETRY_ENTITLEMENT, RETRY_OK, RETRY_PERMANENT, RETRY_RATE_LIMITED, RETRY_TRANSIENT)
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


class ApiError(Exception):
    """Shape of the SDK's APIError: the HTTP status is an attribute."""

    def __init__(self, status_code, message=""):
        super().__init__(message)
        self.status_code = status_code


def _bars(*days):
    stamps = [int(pd.Timestamp(d, tz="Asia/Shanghai").timestamp() * 1000) for d in days]
    return pd.DataFrame({"timestamp": stamps, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                         "volume": 5.0, "amount": 5000.0})


@pytest.mark.parametrize("error,expected", [
    (ApiError(429, "请求频率超限 (10/min)"), RETRY_RATE_LIMITED),
    (ApiError(401, "invalid key"), RETRY_ENTITLEMENT),
    (ApiError(403, "no permission"), RETRY_ENTITLEMENT),
    (ApiError(502, "bad gateway"), RETRY_TRANSIENT),
    (ConnectionError("reset"), RETRY_TRANSIENT),
    (type("ReadError", (Exception,), {})("peer closed"), RETRY_TRANSIENT),
    (type("RemoteProtocolError", (Exception,), {})("300403.SZ"), RETRY_TRANSIENT),
    (ApiError(404, "SYMBOL_NOT_FOUND 300429.SZ"), RETRY_PERMANENT),      # neither 429 nor 403
    (ApiError(400, "bad symbol 300403.SZ 无权限"), RETRY_PERMANENT)])
def test_vendor_errors_are_classified_by_status_not_by_text(error, expected):
    assert TickFlowSource(_Client(error)).daily_bars("300429.SZ").retry_class == expected


@pytest.mark.parametrize("status", [401, 403])
def test_refused_credentials_stop_the_run_and_mark_no_name(tmp_path, status):
    source = TickFlowSource(_Client(*[ApiError(status, "expired")] * 3))
    names = ["600519.SH", "000001.SZ", "300429.SZ"]
    spec = [ProviderSpec("tickflow", source.daily_bars)]
    report = BarAcquisition(tmp_path / "s", tmp_path / "l.csv", spec, log=lambda _: None).run(names)
    assert (report.attempted, report.stopped_reason) == (1, "credentials_refused")
    assert terminal_failures(tmp_path / "l.csv") == set()


def test_a_crashing_adapter_does_not_retire_the_name(tmp_path):
    def crash(symbol):
        raise KeyError("close")

    BarAcquisition(tmp_path / "s", tmp_path / "l.csv", [ProviderSpec("x", crash)],
                   log=lambda _: None).run(["600519.SH"])
    assert terminal_failures(tmp_path / "l.csv") == set()


def test_a_rejected_key_never_reaches_the_error_or_the_ledger(tmp_path, monkeypatch):
    fake = "tk-madeup-0123456789"
    monkeypatch.setenv("TICKFLOW_API_KEY", fake + "\r")
    error = ValueError("Illegal header value " + "x" * 130 + f"{(fake + chr(13)).encode()!r}")
    source = TickFlowSource(_Client(error))
    assert "tk-madeup" not in source.daily_bars("600519.SH").error

    def crash(symbol):
        raise error

    BarAcquisition(tmp_path / "s", tmp_path / "l.csv", [ProviderSpec("x", crash)],
                   log=lambda _: None).run(["600519.SH"])
    ledger = (tmp_path / "l.csv").read_text()
    assert "Illegal header" in ledger and "tk-madeup" not in ledger


def test_the_sdk_client_gets_a_clean_key_and_no_hidden_retries(monkeypatch):
    import types

    seen = {}
    monkeypatch.setitem(sys.modules, "tickflow", types.SimpleNamespace(TickFlow=lambda **kw: seen.update(kw)))
    monkeypatch.setattr("quantagent.data.ashare.env.load_repo_env", lambda *a, **k: [])
    monkeypatch.setenv("TICKFLOW_API_KEY", "tk-madeup-0123456789\r")
    TickFlowSource(max_retries=0).client
    assert seen["api_key"] == "tk-madeup-0123456789" and seen["max_retries"] == 0


def test_fetch_window_backs_off_and_cuts_the_extra_session(ext):
    source = TickFlowSource(_Client(ApiError(429),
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


class _Clock(dt.datetime):
    """A fixed wall clock for ``cmd_fetch``."""

    fixed = dt.datetime(2026, 12, 23, 0, 45, tzinfo=JST)

    @classmethod
    def now(cls, tz=None):
        return cls.fixed.astimezone(tz)


@pytest.fixture
def fetching(ext, tmp_path, monkeypatch):
    """``fetch`` with a fake vendor; returns (run, requested symbols, sleeps, run options)."""
    import u0_eod_snapshot as eod_script

    monkeypatch.setattr(eod_script, "U0", tmp_path / "u0")
    monkeypatch.setattr(ext, "U0", tmp_path / "u0")
    monkeypatch.setattr(ext, "_universe", lambda through: (["600519.SH", "000001.SZ"], {}))
    monkeypatch.setattr(ext, "trading_day_cutoff", lambda: pd.Timestamp("2026-12-22"))
    monkeypatch.setattr(_Clock, "fixed", dt.datetime(2026, 12, 23, 0, 45, tzinfo=JST))
    monkeypatch.setattr(ext.dt, "datetime", _Clock)
    asked, options = [], {}

    class Source:
        client = object()

        def __init__(self, **kwargs):
            options.update(kwargs)

        def daily_bars(self, symbol, start, end):
            asked.append(symbol)
            frame = _bars("2026-07-20").assign(trade_date=pd.Timestamp("2026-07-20"))
            return SourceResult(frame, "tickflow", "x", RETRY_OK, "now", len(frame))

    monkeypatch.setattr(ext, "TickFlowSource", Source)
    monkeypatch.setattr(ext, "quota_owner_running", lambda: None)
    real_run = BarAcquisition.run

    def run_unpaced(self, symbols, max_minutes):
        options["max_minutes"] = max_minutes
        for spec in self.providers:
            options["interval"], spec.min_interval_s = spec.min_interval_s, 0.0
        return real_run(self, symbols, max_minutes=max_minutes)

    monkeypatch.setattr(BarAcquisition, "run", run_unpaced)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["u0_extend_panel.py", "fetch", "--through", "2026-12-22", *argv])
        return ext.main()

    return run, asked, options


def test_fetch_needs_network_confirmation(fetching):
    run, asked, _ = fetching
    assert run() == 2 and asked == []


def test_fetch_never_starts_inside_the_reserved_window(fetching, monkeypatch):
    run, asked, _ = fetching
    monkeypatch.setattr(_Clock, "fixed", dt.datetime(2026, 12, 23, 6, 0, tzinfo=JST))
    with pytest.raises(SystemExit, match="reserved"):
        run("--allow-network")
    assert asked == []


def test_fetch_refuses_a_session_that_has_not_closed(fetching):
    run, asked, _ = fetching
    with pytest.raises(SystemExit, match="2026-12-23 has not closed yet"):
        run("--allow-network", "--through", "2026-12-23")
    assert asked == []


def test_fetch_is_paced_without_sdk_retries_and_ends_before_the_catch_up(fetching):
    run, asked, options = fetching
    assert run("--allow-network", "--max-minutes", "9999") == 0
    assert sorted(asked) == ["000001.SZ", "600519.SH"]
    assert options == {"max_retries": 0, "max_minutes": pytest.approx(300), "interval": 7.5}
    with pytest.raises(SystemExit, match="per-minute"):
        run("--allow-network", "--per-minute", "9")


@pytest.mark.parametrize("answer,remaining", [("EMPTY", 0), ("PERMANENT", 0), ("TRANSIENT", 1)])
def test_a_fetch_is_complete_when_every_name_was_answered(fetching, ext, monkeypatch, answer, remaining):
    run, _, _ = fetching
    good = ext.TickFlowSource.daily_bars

    def daily_bars(self, symbol, start, end):
        return good(self, symbol, start, end) if symbol == "600519.SH" else SourceResult(
            pd.DataFrame(), "tickflow", "x", answer, "now", 0)

    monkeypatch.setattr(ext.TickFlowSource, "daily_bars", daily_bars)
    assert run("--allow-network") == (75 if remaining else 0)
    manifest = next((ext.U0 / "bars").glob("*_run_manifest.json"))
    assert json.loads(manifest.read_text())["remaining"] == remaining


def test_fetch_also_asks_for_the_names_a_capture_lost(fetching, ext):
    """The old codes 000022.SZ and 600849.SH are in no panel universe, so nothing ever asked for them."""
    run, asked, _ = fetching
    for day, lost in (("2026-12-22", ["000022.SZ", "600519.SH"]), ("2026-12-23", ["601313.SH"])):
        folder = ext.U0 / f"eod_snapshots/published/{day}"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(
            {"validation": {"missing_live": dict.fromkeys(lost, "NOT_RETURNED")}}))
    assert run("--allow-network") == 0
    assert sorted(asked) == ["000001.SZ", "000022.SZ", "600519.SH"]                  # 12-23 is after the window


def test_fetch_finds_the_captures_before_a_credentials_file_names_another_folder(fetching, ext, tmp_path, monkeypatch):
    """On 2027-01-01 a fresh process looked for the captures below the folder that the file named, found none, and asked for none of the seven old codes."""
    run, asked, _ = fetching
    monkeypatch.setenv("QUANTAGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("QUANTAGENT_DATA_ROOT", "")
    monkeypatch.delenv("QUANTAGENT_DATA_ROOT")
    monkeypatch.setattr(ext, "U0", tmp_path / "home/data/u0")
    monkeypatch.delitem(sys.modules, "u0_eod_snapshot")                             # as in a fresh process
    folder = ext.U0 / "eod_snapshots/published/2026-12-22"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"validation": {"missing_live": {"000022.SZ": "NOT_RETURNED"}}}))
    (tmp_path / "credentials").write_text(f"QUANTAGENT_DATA_ROOT={tmp_path / 'elsewhere'}\n")
    assert run("--allow-network", "--env-file", str(tmp_path / "credentials")) == 0
    assert "000022.SZ" in asked


def test_fetch_waits_while_another_quota_owner_runs(fetching, ext, monkeypatch):
    run, asked, _ = fetching
    owners, waits = ["fresh_blind_daily.py", None, None], []
    monkeypatch.setattr(ext, "quota_owner_running", lambda: owners.pop(0))
    monkeypatch.setattr("quantagent.data.ashare.acquire.time.sleep", lambda s: waits.append((s, len(asked))))
    assert run("--allow-network") == 0 and waits == [(60, 0)]


def test_two_windows_share_one_quota_lock(fetching, ext):
    import fcntl

    run, asked, _ = fetching
    (ext.U0 / "bars").mkdir(parents=True)
    with open(ext.U0 / "bars/tickflow_quota.lock", "w") as other:   # a worker of any window
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run("--allow-network") == 73
    assert asked == []


def test_the_worker_yields_to_the_catch_up_before_every_request(tmp_path, monkeypatch):
    waits, owners = [], ["catchup_panel_chunked.py", None]
    monkeypatch.setattr("quantagent.data.ashare.acquire.time.sleep", waits.append)

    def fetch(symbol):
        assert waits == [60], "requested while the catch-up was running"
        frame = _bars("2026-07-20").assign(trade_date=pd.Timestamp("2026-07-20"))
        return SourceResult(frame, "tickflow", "x", RETRY_OK, "now", 1)

    worker = BarAcquisition(tmp_path / "s", tmp_path / "l.csv", [ProviderSpec("tickflow", fetch)],
                            yield_check=lambda: owners.pop(0), log=lambda _: None)
    assert worker.run(["600519.SH"]).written == 1


@pytest.mark.parametrize("owners", [["catch-up", None], ["catch-up"] * 9])
def test_no_request_after_the_budget_ran_out_while_yielding(tmp_path, monkeypatch, owners):
    clock = [0.0]
    monkeypatch.setattr("quantagent.data.ashare.acquire.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("quantagent.data.ashare.acquire.time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    def fetch(symbol):
        raise AssertionError("requested after the budget ran out")

    worker = BarAcquisition(tmp_path / "s", tmp_path / "l.csv", [ProviderSpec("tickflow", fetch)],
                            yield_check=lambda: owners.pop(0), log=lambda _: None)
    report = worker.run(["600519.SH"], max_minutes=0.5)
    assert (report.attempted, report.stopped_reason, clock[0]) == (0, "time_budget_0.5min", 60.0)


def test_a_running_catch_up_is_recognised_in_the_process_table(ext, tmp_path):
    for pid, argv in (("101", b"bash\0-lc"), ("102", b"/venv/bin/python3\0scripts/catchup_panel_chunked.py\0--x")):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_bytes(argv)
    assert ext.quota_owner_running(tmp_path) == "catchup_panel_chunked.py"
    (tmp_path / "102/cmdline").write_bytes(b"python3\0scripts/partial_bar_guard.py")
    assert ext.quota_owner_running(tmp_path) == "partial_bar_guard.py"
    (tmp_path / "102/cmdline").write_bytes(b"vim\0notes.txt")
    assert ext.quota_owner_running(tmp_path) is None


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

    u0 = tmp_path / "u0"
    monkeypatch.setattr(ext, "U0", u0)
    for folder in ("panel", "pit/_st_forward/instrument_snapshots", "pit/share_capital"):
        (u0 / folder).mkdir(parents=True)
    shutil.copy(FIXTURES / "share_capital.parquet", u0 / "pit/share_capital")
    # the certified fixture starts in July 2026, so a table "ending" then covers its names
    (u0 / "pit/share_capital/manifest.json").write_text(json.dumps({"end_date": "2026-07-23"}))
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


def stage(module, bars=None, skip=(), empty=()):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet") if bars is None else bars
    staging = module.staging_dir(pd.Timestamp(THROUGH))
    staging.mkdir(parents=True)
    done = [s for s in sorted(bars["symbol"].unique()) if s not in (*skip, *empty)]
    for symbol in done:
        bars[bars["symbol"].eq(symbol)].to_parquet(staging / f"sym_{symbol.replace('.', '_')}.parquet", index=False)
    pd.DataFrame({"symbol": [*done, *empty], "retry_class": ["OK"] * len(done) + ["EMPTY"] * len(empty)}).to_csv(
        staging.with_name(f"{staging.name}_ledger.csv"), index=False)


def assemble(module, monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["u0_extend_panel.py", "assemble", "--through", THROUGH, *extra])
    code = module.main()
    folder = next((module.U0 / "panel/extended").glob("[0-9]*"))
    return code, folder, json.loads((folder / "manifest.json").read_text())


def test_each_name_continues_from_its_own_last_certified_bar(lake, monkeypatch):
    stage(lake)
    before = (lake.U0 / "panel/daily_bars_raw.parquet").read_bytes()
    code, folder, manifest = assemble(lake, monkeypatch)
    assert code == 0 and manifest["status"] == "COMPLETE" and manifest["panel_rows"] == len(pd.read_parquet(folder / lake.PANEL_FILE))
    full = pd.read_parquet(folder / lake.PANEL_FILE)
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
    full = pd.read_parquet(folder / lake.PANEL_FILE)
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
    assert manifest["status"] == "INCOMPLETE" and manifest["unexplained_sessions_by_name"] == {"920792.BJ": 2}


def test_a_vwap_outside_the_range_without_a_unit_explanation_stays_as_suspect(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    hit = bars["symbol"].eq("920792.BJ") & bars["trade_date"].eq("2026-07-28")
    bars.loc[hit, "amount"] *= 0.8
    stage(lake, bars)
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["quarantined_rows"] == {} and manifest["suspect_rows"] == 1
    rows = pd.read_parquet(folder / "extension_rows.parquet")
    assert rows.loc[rows["quality_status"].eq("SUSPECT"), "symbol"].tolist() == ["920792.BJ"]


def test_a_window_whose_last_session_has_no_bar_at_all_is_refused(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    stage(lake, bars[bars["trade_date"].lt(THROUGH)])       # otherwise the gap search ends one session early
    with pytest.raises(SystemExit, match="no bar at all on the last session"):
        assemble(lake, monkeypatch)


def test_an_unfinished_fetch_never_becomes_a_full_panel(lake, monkeypatch):
    stage(lake, skip=("920792.BJ",))
    with pytest.raises(SystemExit, match="1 of 3 names not fetched"):
        assemble(lake, monkeypatch)
    _, folder, manifest = assemble(lake, monkeypatch, "--allow-partial")
    assert manifest["status"] == "PARTIAL_PREVIEW" and folder.name.endswith("_partial")
    assert not (folder / lake.PANEL_FILE).exists()


def test_a_changed_certified_panel_is_refused(lake, monkeypatch):
    stage(lake)
    path = lake.U0 / "panel/daily_bars_raw.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="certified panel hash"):
        assemble(lake, monkeypatch)


def _halt_table(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"symbol": s, "effective_start": pd.Timestamp(a), "effective_end": pd.Timestamp(b),
                   "suspension_reason": "x", "evidence": "exchange_halt_register"} for s, a, b in rows]).to_parquet(
        folder / "suspension_intervals.parquet")
    pd.DataFrame({"trade_date": pd.date_range("2026-07-01", "2026-08-31")}).to_parquet(
        folder / "covered_sessions.parquet")


def _delist(module, rows):
    folder = module.U0 / "pit/delisting_fresh"
    folder.mkdir(parents=True)
    pd.DataFrame(rows, columns=["symbol", "effective_start"]).to_parquet(folder / "delisting_intervals.parquet")


def test_a_name_the_vendor_answers_empty_is_a_gap_not_silence(lake, monkeypatch):
    stage(lake, empty=("920792.BJ",))
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["status"] == "INCOMPLETE"
    assert manifest["universe"]["vendor_empty"] == ["920792.BJ"]
    # 07-24 (missing in the certified panel for some names) is counted from the name's own last bar.
    assert manifest["unexplained_sessions_by_name"]["920792.BJ"] >= 3


def test_a_delisted_name_needs_its_last_bars_and_the_fresh_register_dates_it(lake, monkeypatch):
    stage(lake, empty=("920792.BJ",))
    _delist(lake, [("920792.BJ", "2026-07-29")])               # the July master knows no date
    _, _, manifest = assemble(lake, monkeypatch)
    entry = manifest["delisted_in_window"][0]
    assert (entry["symbol"], entry["delisted"]) == ("920792.BJ", "2026-07-29")
    assert entry["unexplained_sessions"] == manifest["unexplained_sessions_by_name"]["920792.BJ"] > 0
    assert manifest["session_gaps"]["DELISTED"] == 1 and manifest["status"] == "INCOMPLETE"


def test_a_halt_in_the_exchange_register_explains_the_gap(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    bars = bars[~(bars["symbol"].eq("000655.SZ") & bars["trade_date"].eq("2026-07-28"))]
    stage(lake, bars)
    _halt_table(lake.U0 / "pit/suspension_exchange", [("000655.SZ", "2026-07-28", "2026-07-28")])
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 0 and manifest["session_gaps"] == {"SUSPENDED": 1} and manifest["status"] == "COMPLETE"


def test_a_new_listing_is_expected_from_its_listing_date(ext):
    sessions = pd.bdate_range("2026-07-01", "2026-08-31")
    instruments = pd.DataFrame({"symbol": ["688825.SH", "301639.SZ"],
                                "listing_date": [pd.Timestamp("2026-07-27"), pd.Timestamp("1970-01-01")]})
    anchors = ext.gap_anchors(["600519.SH", "688825.SH", "301639.SZ"],
                              pd.Series({"600519.SH": pd.Timestamp("2026-07-23")}), instruments, sessions)
    assert dict(zip(anchors["symbol"], anchors["trade_date"])) == {
        "600519.SH": pd.Timestamp("2026-07-23"), "688825.SH": pd.Timestamp("2026-07-24")}


def test_the_panel_sits_behind_the_quarantine_guard_under_a_name_no_study_reads(lake, monkeypatch):
    from quantagent.backtest.quarantine import check_window

    stage(lake)
    _, folder, manifest = assemble(lake, monkeypatch)
    window = check_window(*manifest["extension_window"])
    assert window is not None and window.start == pd.Timestamp("2026-05-19")
    assert not list(folder.glob("daily_bars*"))
    readers = {p.relative_to(REPO).as_posix() for root in ("src", "scripts", "services") for p in (REPO / root).rglob("*.py")
               if lake.PANEL_FILE in p.read_text(encoding="utf-8")}
    # The registered forward lists take a session's close and turnover from it when no capture was made; they compute no return.
    # The stock page shows the prices of the one stock that is asked for and draws the owner's formulas on them, their marks on
    # days of the blinded window included; it computes no return and no hit rate, and the page says those days count as seen.
    assert readers == {"scripts/u0_extend_panel.py", "scripts/fund_forward.py", "services/quant_api/services/stock_history.py"}
    forward = (REPO / "scripts/fund_forward.py").read_text(encoding="utf-8").splitlines()
    columns = [line.split("columns=")[1].split("]")[0] for line in forward if "read_parquet(path, columns=" in line or "read_parquet(panels[-1], columns=" in line]
    assert columns == ['["symbol", "trade_date", "close", "amount"', '["trade_date"']


def test_extension_rows_are_not_available_before_after_hours_trading_ended(lake, monkeypatch):
    stage(lake)
    _, folder, _ = assemble(lake, monkeypatch)
    rows = pd.read_parquet(folder / "extension_rows.parquet")
    lag = pd.to_datetime(rows["available_at"]) - rows["trade_date"]
    assert (lag >= pd.Timedelta(hours=15, minutes=30)).all() and (lag < pd.Timedelta(days=1)).all()


@pytest.mark.parametrize("batch", [1, 2, 400])
def test_the_streamed_panel_equals_a_plain_concatenation(lake, tmp_path, batch):
    certified = pd.read_parquet(FIXTURES / "u0_certified_tail.parquet")
    extra = certified.groupby("symbol").tail(1).assign(trade_date=pd.Timestamp("2026-07-30"))
    extra = pd.concat([extra, extra.iloc[[0]].assign(symbol="688825.SH")])          # a new name too
    rows = lake.write_panel(lake.U0 / "panel/daily_bars_raw.parquet", extra, tmp_path / "p.parquet", batch=batch)
    want = pd.concat([certified, extra]).sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    got = pd.read_parquet(tmp_path / "p.parquet")
    assert rows == len(got)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)
    with pytest.raises(SystemExit, match="overlaps"):
        lake.write_panel(lake.U0 / "panel/daily_bars_raw.parquet", certified.tail(1), tmp_path / "q.parquet")


def _snapshot_days(monkeypatch, state, passed=("2026-07-30",), days=("2026-07-30",),
                   entry={"first_day_only_in_tickflow": []}):
    """Published snapshots carrying the real 07-29 values; ``passed`` have a full pass of their own."""
    import u0_eod_snapshot as eod_script

    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    bars = bars[bars["trade_date"].eq(THROUGH)].assign(source="tencent", after_hours_volume=100.0,
                                                       after_hours_amount=1000.0)
    convention = {"SZ_Main": "including_after_hours", "STAR": "excluding_after_hours", "BSE": "including_after_hours"}
    monkeypatch.setattr(eod_script, "acceptance_state", lambda: {"state": state})
    monkeypatch.setattr(eod_script, "passing_sessions", lambda sessions: {
        pd.Timestamp(d): {"convention": convention, **entry} for d in passed if pd.Timestamp(d) in sessions})
    monkeypatch.setattr(eod_script, "published_sessions", lambda: [pd.Timestamp(d) for d in days])
    monkeypatch.setattr(eod_script, "load_published", lambda session: (bars.assign(trade_date=session), None))


def test_snapshot_bars_are_off_by_default_and_refused_before_acceptance(lake, monkeypatch):
    stage(lake)
    _snapshot_days(monkeypatch, "NOT_ACCEPTED")
    with pytest.raises(SystemExit, match="ENG_EOD5"):
        assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-30")
    with pytest.raises(SystemExit, match="go together"):
        assemble(lake, monkeypatch, "--snapshot-through", "2026-07-30")
    _, folder, manifest = assemble(lake, monkeypatch)
    assert manifest["snapshot_bars"] is False
    assert set(pd.read_parquet(folder / "extension_rows.parquet")["serving_provider"]) == {"tickflow"}


def test_acceptance_does_not_admit_a_session_without_its_own_pass(lake, monkeypatch):
    stage(lake)
    _snapshot_days(monkeypatch, "ACCEPTED", passed=("2026-07-30",), days=("2026-07-30", "2026-07-31"))
    with pytest.raises(SystemExit, match=r"no full ENG_EOD5 pass for \['2026-07-31'\]"):
        assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-31")


def test_accepted_snapshot_bars_leave_a_source_boundary_per_name(lake, monkeypatch):
    stage(lake)
    _snapshot_days(monkeypatch, "ACCEPTED")
    _, folder, _ = assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-30")
    seams = pd.read_parquet(folder / "source_boundaries.parquet")
    assert sorted(seams["symbol"]) == ["000655.SZ", "688244.SH", "920792.BJ"]
    assert set(seams["provider_after"]) == {"tencent_eod_snapshot"}
    assert set(seams["boundary_date"]) == {"2026-07-30"}
    rows = pd.read_parquet(folder / "extension_rows.parquet").set_index(["symbol", "trade_date"])["volume"].unstack()
    dropped = rows[pd.Timestamp(THROUGH)] - rows[pd.Timestamp("2026-07-30")]
    assert dropped.to_dict() == {"000655.SZ": 0.0, "688244.SH": 100.0, "920792.BJ": 0.0}


def _listed_on_0730(lake, monkeypatch, **changes):
    """688825.SH, listed after ``--through``: its first day is in TickFlow's later window only."""
    stage(lake)
    path = lake.U0 / "pit/_st_forward/instrument_snapshots/instruments_20260729T050000.parquet"
    listed = pd.read_parquet(path)
    pd.concat([listed, listed.tail(1).assign(symbol="688825.SH", listing_date=pd.Timestamp("2026-07-30"))]).to_parquet(path)
    later = lake.U0 / "bars/tickflow_ext_20260720_20260730"
    later.mkdir()
    bars = pd.read_parquet(FIXTURES / "tickflow_window.parquet")
    bar = bars[bars["symbol"].eq("688244.SH") & bars["trade_date"].eq(THROUGH)].assign(symbol="688825.SH", **changes)
    pd.concat([bar.assign(trade_date=pd.Timestamp(d)) for d in ("2026-07-30", "2026-07-31")]).to_parquet(
        later / "sym_688825_SH.parquet")
    _snapshot_days(monkeypatch, "ACCEPTED", entry={"first_day_only_in_tickflow": ["688825.SH"], "bars": str(later)})
    return assemble(lake, monkeypatch, "--allow-snapshot-bars", "--snapshot-through", "2026-07-30")


def test_a_first_day_the_snapshot_missed_comes_from_tickflow(lake, monkeypatch):
    _, folder, manifest = _listed_on_0730(lake, monkeypatch)
    rows = pd.read_parquet(folder / "extension_rows.parquet").set_index("symbol").loc[["688825.SH"]]
    assert rows["serving_provider"].tolist() == ["tickflow"] and rows["trade_date"].tolist() == [pd.Timestamp("2026-07-30")]
    assert manifest["names_without_any_bar"] == [] and "688825.SH" not in manifest["unexplained_sessions_by_name"]


def test_a_quarantined_first_day_is_a_gap(lake, monkeypatch):
    code, folder, manifest = _listed_on_0730(lake, monkeypatch, high=0.01)
    assert "688825.SH" in set(pd.read_parquet(folder / "quarantine.parquet")["symbol"])
    assert manifest["unexplained_sessions_by_name"] == {"688825.SH": 1}
    assert (code, manifest["status"]) == (4, "INCOMPLETE")


# -- 688806.SH: the certified panel holds its volume 100 times too high ----------------------
DAY = "2026-07-21"


def _add_688806(module, corrections=True, change=lambda table: None, bars=None, older=1.0,
                older_day="2026-07-17", certified=lambda bad: bad):
    """The real certified, TickFlow and share-count rows of 688806.SH, in the test lake."""
    import hashlib

    path = module.U0 / "panel/daily_bars_raw.parquet"
    bad = pd.read_parquet(FIXTURES / "certified_688806.parquet")
    first, bad = bad.head(1), certified(bad)
    first = first.assign(trade_date=pd.Timestamp(older_day), volume=39_286_150.0 * (older or 1)).head(int(older is not None))
    pd.concat([pd.read_parquet(path), first, bad]).to_parquet(path, index=False)
    (module.U0 / "panel/panel_manifest.json").write_text(
        json.dumps({"panel_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    for name in ("security_master.parquet", "pit/_st_forward/instrument_snapshots/instruments_20260729T050000.parquet"):
        frame = pd.read_parquet(module.U0 / name)
        pd.concat([frame, frame.tail(1).assign(symbol="688806.SH")]).to_parquet(module.U0 / name, index=False)
    good = pd.read_parquet(FIXTURES / "tickflow_688806.parquet")
    stage(module, pd.concat([pd.read_parquet(FIXTURES / "tickflow_window.parquet"), good if bars is None else bars]))
    if corrections:
        pair = bad.merge(good, on=["symbol", "trade_date"], suffixes=("_old", "_new"))
        table = pd.concat([pd.DataFrame({
            "symbol": pair["symbol"], "trade_date": pair["trade_date"], "field": field,
            "old_value": pair[f"{field}_old"], "new_value": pair[f"{field}_new"],
            "reason": "volume x100", "evidence": "TickFlow"}) for field in ("volume", "amount")], ignore_index=True)
        table = pd.concat([table, change(table)], ignore_index=True)
        (module.U0 / "panel/extended").mkdir()
        table.to_csv(module.U0 / "panel/extended/corrections.csv", index=False)
    return bad


def test_a_proven_correction_replaces_and_marks_the_certified_rows(lake, monkeypatch):
    bad = _add_688806(lake)
    before = (lake.U0 / "panel/daily_bars_raw.parquet").read_bytes()
    code, folder, manifest = assemble(lake, monkeypatch)
    assert (code, manifest["status"], len(manifest["corrected_rows"])) == (0, "COMPLETE", 4)
    seams = pd.read_parquet(folder / "source_boundaries.parquet").set_index("symbol")
    assert seams.loc["688806.SH", ["boundary_date", "provider_before", "provider_after"]].tolist() == [
        DAY, "tencent", "tickflow"]
    full = pd.read_parquet(folder / lake.PANEL_FILE).set_index(["symbol", "trade_date"])
    rows = full.loc["688806.SH"].loc[DAY:"2026-07-24"]
    serving = full.loc["688806.SH"]["serving_provider"]
    assert serving[:DAY].tolist() == ["tencent", "tickflow"] and set(serving[DAY:]) == {"tickflow"}
    assert rows["volume"].tolist() == [39_286_200, 31_474_700, 25_498_800, 18_237_300]
    assert rows["amount"].notna().all()
    assert set(rows["quality_status"]) == {"CORRECTED"} and set(rows["serving_provider"]) == {"tickflow"}
    assert rows["close"].tolist() == bad["close"].tolist()
    assert (full["quality_status"] == "CORRECTED").sum() == 4
    assert len(pd.read_csv(folder / "corrections.csv")) == 8
    assert (lake.U0 / "panel/daily_bars_raw.parquet").read_bytes() == before


def test_a_name_without_a_row_of_the_old_provider_has_no_boundary(lake, monkeypatch):
    """The real case: listed 2026-07-21, so every certified row of 688806.SH is corrected."""
    _add_688806(lake, older=None)
    code, folder, manifest = assemble(lake, monkeypatch)
    seams = pd.read_parquet(folder / "source_boundaries.parquet")
    served = pd.read_parquet(folder / lake.PANEL_FILE).set_index("symbol").loc["688806.SH", "serving_provider"]
    assert code == 0 and set(served) == {"tickflow"} and "688806.SH" not in set(seams["symbol"])


def test_a_snapshot_boundary_names_the_provider_that_came_before(ext):
    def rows(*symbols):
        return pd.DataFrame({"symbol": symbols, "trade_date": pd.Timestamp("2026-07-30")})

    seams = ext.boundaries({"HALTED": "tencent"}, rows("NEW"), rows("NEW", "HALTED", "FIRST"))
    assert dict(zip(seams["symbol"], seams["provider_before"])) == {"NEW": "tickflow", "HALTED": "tencent"}


def test_a_boundary_follows_the_last_row_of_the_old_provider(lake, monkeypatch):
    """07-23 is right in the certified panel; only the days around it are corrected."""
    good = pd.read_parquet(FIXTURES / "tickflow_688806.parquet").set_index("trade_date")["volume"]
    _add_688806(lake, older=None,
                change=lambda table: table.drop(table.index[table["trade_date"].eq("2026-07-23")], inplace=True),
                certified=lambda bad: bad.assign(volume=bad["volume"].where(
                    bad["trade_date"].ne("2026-07-23"), good[pd.Timestamp("2026-07-23")])))
    code, folder, _ = assemble(lake, monkeypatch)
    seams = pd.read_parquet(folder / "source_boundaries.parquet").set_index("symbol")["boundary_date"]
    assert code == 0 and seams["688806.SH"] == "2026-07-24"


def test_without_a_correction_the_name_is_withheld_and_the_rows_are_listed(lake, monkeypatch):
    _add_688806(lake, corrections=False)
    code, folder, manifest = assemble(lake, monkeypatch)
    assert (code, manifest["status"]) == (4, "INCOMPLETE")
    assert manifest["continuity"]["withheld"] == [{"symbol": "688806.SH", "reason": "volume"}]
    assert manifest["certified_rows_above_total_shares"] == {"688806.SH": 4}
    assert manifest["of_these_in_the_forward_window"] == 4


@pytest.mark.parametrize("field,column,value", [
    ("volume", "new_value", 39_286_300.0), ("volume", "old_value", 3_928_620_000.0),
    ("amount", "new_value", 1.0), ("amount", "field", "close")])
def test_a_correction_that_does_not_match_its_evidence_is_not_applied(lake, monkeypatch, field, column, value):
    def change(table):
        table.loc[table["field"].eq(field) & table["trade_date"].eq(DAY), column] = value

    _add_688806(lake, change=change)
    code, folder, manifest = assemble(lake, monkeypatch)
    assert code == 4 and {"symbol": "688806.SH", "trade_date": DAY} in manifest["corrections_not_proven"]
    assert manifest["continuity"]["withheld"] == [{"symbol": "688806.SH", "reason": "volume"}]


@pytest.mark.parametrize("column,factor", [("volume", 1.01), ("close", 1.001)])
def test_only_a_factor_of_100_at_identical_prices_is_corrected(lake, monkeypatch, column, factor):
    bars = pd.read_parquet(FIXTURES / "tickflow_688806.parquet")
    hit = bars["trade_date"].eq(DAY)
    bars.loc[hit, column] *= factor

    def change(table):
        if column == "volume":
            table.loc[table["field"].eq("volume") & table["trade_date"].eq(DAY), "new_value"] *= factor

    _add_688806(lake, change=change, bars=bars)
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["corrections_not_proven"] == [{"symbol": "688806.SH", "trade_date": DAY}]


def test_corrections_the_table_may_not_make_leave_the_panel_incomplete(lake, monkeypatch):
    def change(table):                 # a price field, and a row the certified panel does not have
        one = table.head(1)
        return pd.concat([one.assign(field="close"), one.assign(trade_date=pd.Timestamp("2026-07-16"))])

    _add_688806(lake, change=change)
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["corrected_rows"] == [] and len(manifest["corrections_not_proven"]) == 5


def test_a_stale_correction_alone_leaves_the_panel_incomplete(lake, monkeypatch):
    _add_688806(lake, change=lambda table: table.head(1).assign(trade_date=pd.Timestamp("2026-07-16")))
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["continuity"]["withheld"] == [] and len(manifest["corrected_rows"]) == 4


@pytest.mark.parametrize("day,blocks", [("2026-07-17", 1), ("2026-05-18", 0)])
def test_only_forward_certified_rows_above_the_total_shares_block(lake, monkeypatch, day, blocks):
    _add_688806(lake, older=100.0, older_day=day)
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 * blocks and manifest["continuity"]["withheld"] == []
    assert manifest["certified_rows_above_total_shares"] == {"688806.SH": 1}
    assert manifest["of_these_in_the_forward_window"] == blocks


def test_extension_volume_above_the_total_shares_is_quarantined(lake, monkeypatch):
    bars = pd.read_parquet(FIXTURES / "tickflow_688806.parquet")
    hit = bars["trade_date"].eq("2026-07-28")
    bars.loc[hit, ["volume", "amount"]] *= 100            # both wrong: the price range proves nothing
    _add_688806(lake, bars=bars)
    code, folder, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["quarantined_rows"] == {"above_total_shares": 1}
    assert manifest["unexplained_sessions_by_name"] == {"688806.SH": 1}


def test_a_missing_share_table_never_gives_a_complete_panel(lake, monkeypatch):
    stage(lake)
    (lake.U0 / "pit/share_capital/share_capital.parquet").unlink()
    code, _, manifest = assemble(lake, monkeypatch)
    names = pd.read_parquet(FIXTURES / "tickflow_window.parquet")["symbol"].unique()
    assert manifest["total_shares_unchecked"] == sorted(names)
    assert (code, manifest["status"]) == (4, "INCOMPLETE")


@pytest.mark.parametrize("end,complete", [("2026-07-23", False), ("2025-08-29", True)])
def test_a_share_table_must_cover_every_name_that_traded_before_its_end(lake, monkeypatch, end, complete):
    stage(lake)
    folder = lake.U0 / "pit/share_capital"
    table = pd.read_parquet(folder / "share_capital.parquet")
    table[table["symbol"].eq("000655.SZ")].to_parquet(folder / "share_capital.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps({"end_date": end}))
    code, _, manifest = assemble(lake, monkeypatch)
    others = ["688244.SH", "920792.BJ"]
    assert manifest["total_shares_unchecked"] == others                 # named either way
    assert manifest["total_shares_uncovered"] == ([] if complete else others)
    assert (code, manifest["status"]) == ((0, "COMPLETE") if complete else (4, "INCOMPLETE"))


def test_a_correct_volume_is_not_replaced_by_one_100_times_too_low(lake, monkeypatch):
    """Both sides moved down by 100: the ratio still fits, the turnover does not."""
    bars = pd.read_parquet(FIXTURES / "tickflow_688806.parquet")
    hit = bars["trade_date"].eq(DAY)
    bars.loc[hit, "volume"] /= 100

    def change(table):
        table.loc[table["field"].eq("volume") & table["trade_date"].eq(DAY), "new_value"] /= 100

    _add_688806(lake, change=change, bars=bars, certified=lambda bad: bad.assign(
        volume=bad["volume"].where(bad["trade_date"].ne(DAY), bad["volume"] / 100)))
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["corrections_not_proven"] == [{"symbol": "688806.SH", "trade_date": DAY}]


@pytest.mark.parametrize("column", ["reason", "evidence"])
def test_a_correction_without_reason_or_evidence_is_refused(lake, monkeypatch, column):
    def change(table):
        table.loc[table["field"].eq("amount") & table["trade_date"].eq(DAY), column] = " "

    _add_688806(lake, change=change)
    code, _, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["corrections_not_proven"] == [{"symbol": "688806.SH", "trade_date": DAY}]


def test_a_name_from_another_vendor_without_an_overlap_is_not_spliced(lake, monkeypatch):
    late = pd.read_parquet(FIXTURES / "tickflow_688806.parquet").query("trade_date > '2026-07-24'")
    _add_688806(lake, corrections=False, bars=late, certified=lambda bad: bad.iloc[:0])    # last bar 07-17, Tencent
    code, folder, manifest = assemble(lake, monkeypatch)
    assert code == 4 and manifest["continuity"]["withheld"] == [
        {"symbol": "688806.SH", "reason": "no overlap with another provider"}]
    assert "688806.SH" not in set(pd.read_parquet(folder / "extension_rows.parquet")["symbol"])


def test_certified_rows_that_were_not_copied_stop_the_panel(lake, tmp_path):
    path = lake.U0 / "panel/daily_bars_raw.parquet"
    certified = pd.read_parquet(path)
    pd.concat([certified, certified.tail(1).assign(symbol=None)]).to_parquet(path, index=False)
    with pytest.raises(SystemExit, match=f"{len(certified)} of {len(certified) + 1} certified rows were copied"):
        lake.write_panel(path, certified.iloc[:0], tmp_path / "p.parquet")


def test_the_share_count_in_force_on_the_day_is_used():
    from quantagent.data.ashare.share_check import check_volume

    row = {"symbol": "X", "quality_status": "OK"}
    days = pd.to_datetime(["2020-01-01", "2021-06-01", "2020-06-01"])       # effective
    known = pd.to_datetime(["2020-01-01", "2021-06-01", "2022-01-01"])      # disclosed; the last one late
    history = pd.DataFrame([row] * 3).assign(effective_date=days, notice_date=known, available_at=known,
                                             total_shares=[100.0, 1000.0, 10.0])
    rows = pd.DataFrame({"symbol": ["X", "X", "X", "X", "Y"], "volume": [101.0, 101.0, 500.0, 1.0, 1.0],
                         "trade_date": pd.to_datetime(["2021-05-31", "2021-06-01", "2022-06-01", "2019-12-31", "2022-01-01"])})
    assert check_volume(rows, history).tolist() == [
        "ABOVE_TOTAL_SHARES", "WITHIN_TOTAL_SHARES", "WITHIN_TOTAL_SHARES", "UNCHECKED", "UNCHECKED"]
    undated = rows.assign(trade_date=rows["trade_date"].where(rows["trade_date"].ne("2021-05-31")))
    assert check_volume(undated, history).tolist()[0] == "UNCHECKED"
    assert set(check_volume(rows.assign(trade_date=pd.NaT), history)) == {"UNCHECKED"}


# -- the execution panel -------------------------------------------------------------------------------
NAMES = ["000655.SZ", "688244.SH", "920792.BJ"]


def _st(symbol, start, end, state=False):
    return {"symbol": symbol, "start_date": pd.Timestamp(start), "end_date": pd.Timestamp(end), "is_st": state, "evidence_id": "t"}


@pytest.fixture
def evidence(lake, monkeypatch):
    """The dated tables of the command, for the three names of the fixture; 000655.SZ goes ex-dividend on 07-28."""
    import hashlib

    import u0_eod_snapshot as eod_script

    monkeypatch.setattr(eod_script, "U0", lake.U0)
    stage(lake)
    assemble(lake, monkeypatch)
    u0 = lake.U0
    for folder in ("pit_2026-08-30", "second_source/st35", "pit/_st_announcements"):
        (u0 / folder).mkdir(parents=True)
    pd.DataFrame({"symbol": NAMES, "code": [s[:6] for s in NAMES], "security_type": "A_share", "status": "listed",
                  "board": ["MAIN", "STAR", "BSE"], "listing_date": pd.Timestamp("2010-01-04"), "delisting_date": pd.NaT}).to_parquet(
        u0 / "security_master.parquet")
    pd.DataFrame({"symbol": NAMES, "code": [s[:6] for s in NAMES], "instrument_type": "stock", "listing_date": pd.Timestamp("2010-01-04")}
                 ).to_parquet(u0 / "pit/_st_forward/instrument_snapshots/instruments_20260729T050000.parquet")
    certified = pd.DataFrame({"symbol": NAMES, "effective_date": pd.Timestamp("2020-01-02"), "hfq_factor": [2.0, 1.0, 1.0],
                              "retrieved_at": "2026-07-26T12:00:00+00:00"})
    certified.to_parquet(u0 / "pit/adjust_factors.parquet")
    step = pd.DataFrame({"symbol": ["000655.SZ"], "effective_date": pd.Timestamp("2026-07-28"), "hfq_factor": [2.02]})
    pd.concat([certified, step]).assign(retrieved_at="2026-08-30T00:00:00+00:00").to_parquet(u0 / "pit_2026-08-30/adjust_factors.parquet")
    actions = pd.DataFrame({"symbol": ["000655.SZ"], "ex_date": pd.Timestamp("2026-07-28"), "cash_dividend_per_share": [0.0],
                            "stock_dividend_ratio": [0.0], "rights_ratio": [0.0]})
    actions.iloc[:0].to_parquet(u0 / "pit/corporate_actions.parquet")
    actions.to_parquet(u0 / "pit_2026-08-30/corporate_actions.parquet")
    for name in ("adjust_factors", "corporate_actions"):
        _pages_read(u0 / "pit_2026-08-30", name)
    shanghai = u0 / "second_source/st35/st_evidence_sse.parquet"
    pd.DataFrame([_st("688244.SH", "2016-01-04", "2026-07-26")]).to_parquet(shanghai)
    shanghai.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(
        {"accepted": True, "sha256": hashlib.sha256(shanghai.read_bytes()).hexdigest()}))
    pd.DataFrame([_st("000655.SZ", "2016-01-04", "2026-07-29"), _st("688244.SH", "2026-07-27", "2026-07-29"),
                  _st("920792.BJ", "2026-07-27", "2026-07-28")]).to_parquet(u0 / "pit/st_pit_evidence.parquet")
    pd.DataFrame({"symbol": ["X"], "trade_date": [pd.NaT], "amount": [1.0], "source": "x"}).iloc[:0].to_parquet(
        u0 / "second_source/measured_turnover.parquet")
    pd.DataFrame({"symbol": [], "ex_date": []}).to_csv(u0 / "second_source/factor_errata.csv", index=False)
    pd.DataFrame({"code": ["000001"], "change_date": pd.Timestamp("2012-08-02"), "name_before": "a", "name_after": "b"}).to_parquet(
        u0 / "pit/_st_announcements/szse_name_history_20260829.parquet")
    pd.DataFrame({"symbol": ["600001.SH"], "event": "DELIST_PERIOD", "announcement_date": pd.Timestamp("2020-01-02"), "title": "t",
                  "effective_date": pd.Timestamp("2020-01-03"), "announcement_id": "1"}).to_parquet(u0 / "pit/_st_announcements/events.parquet")
    _halt_table(u0 / "pit/suspension_exchange", [])
    (u0 / "pit/suspension_exchange/suspension_manifest.json").write_text("{}")
    for folder in ("pit", "pit/suspension_fresh"):
        (u0 / folder).mkdir(exist_ok=True)
        pd.read_parquet(u0 / "pit/suspension_exchange/suspension_intervals.parquet").to_parquet(u0 / folder / "suspension_intervals.parquet")
    _delist(lake, [("600001.SH", "2020-02-03")])
    return lake


def _pages_read(folder, name, **changes):
    (folder / f"{name}_manifest.json").write_text(json.dumps({"failed": 0, "symbols_with_data": 3, "empty": 0, "universe": 3, **changes}))


def execution(module, monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["u0_extend_panel.py", "execution", *map(str, extra)])
    return module.main()


def test_the_execution_panel_continues_the_certified_one_from_dated_evidence(evidence, monkeypatch):
    assert execution(evidence, monkeypatch) == 4
    folder = evidence.U0 / f"panel/extended/{THROUGH}/execution_v1"
    panel, manifest = pd.read_parquet(folder / forward.PANEL_FILE), json.loads((folder / "execution_panel_manifest.json").read_text())
    rows = panel.set_index(["symbol", "trade_date"])
    assert panel.groupby("symbol")["trade_date"].agg(["min", "max", "size"]).drop_duplicates().values.tolist() == [
        [pd.Timestamp("2026-07-24"), pd.Timestamp(THROUGH), 4]]
    before = rows.loc[("000655.SZ", "2026-07-27"), "close"]
    ex_day = rows.loc[("000655.SZ", "2026-07-28")]                                # the record names no amount: the factor's step counts
    assert ex_day["ca_cash_per_share"] == pytest.approx(before - before / 1.01) and ex_day["ca_basis"] == "factor_value_equivalent"
    # Nobody has read Beijing's ST state of 07-29, nor had a source for 07-24: such rows may be sold, never bought.
    assert rows.loc["920792.BJ", "buy_excluded"].tolist() == [True, False, False, True]
    assert not rows.loc["000655.SZ", "buy_excluded"].any() and not rows.loc["688244.SH", "buy_excluded"].any()
    assert manifest["status"] == "INCOMPLETE" and set(manifest["missing"]) <= {"st_unknown", "limit_undecided"}
    assert manifest["missing"]["st_unknown"]["by_name"] == {"920792.BJ": ["2026-07-24", THROUGH, 2]}
    assert manifest["inputs"]["adjust_factors"]["path"] == "pit_2026-08-30/adjust_factors.parquet"
    assert manifest["against_published"] == {} and manifest["not_compared"] == ["2026-07-24", "2026-07-27", "2026-07-28", THROUGH]
    # Certified 688244.SH and 920792.BJ came from another run of the same vendor; the evaluator reads the seams beside the panel.
    from quantagent.data.ashare.execution_panel import verify_execution_panel
    verify_execution_panel(panel, source_boundaries=pd.read_parquet(folder / "source_boundaries.parquet"))


def test_each_build_is_a_new_version_and_the_same_inputs_give_the_same_bytes(evidence, monkeypatch, tmp_path):
    folder = evidence.U0 / f"panel/extended/{THROUGH}"
    execution(evidence, monkeypatch)
    first = {p.name: p.read_bytes() for p in (folder / "execution_v1").iterdir()}
    execution(evidence, monkeypatch)
    assert first == {p.name: p.read_bytes() for p in (folder / "execution_v1").iterdir()}
    assert (folder / "execution_v2" / forward.PANEL_FILE).read_bytes() == first[forward.PANEL_FILE]
    with pytest.raises(SystemExit, match="immutable"):
        execution(evidence, monkeypatch, "--out", folder / "execution_v1")
    with pytest.raises(SystemExit, match="say with --out"):
        execution(evidence, monkeypatch, "--through", "2026-07-28")
    execution(evidence, monkeypatch, "--through", "2026-07-28", "--out", tmp_path / "cut")
    cut, full = (pd.read_parquet(p / forward.PANEL_FILE) for p in (tmp_path / "cut", folder / "execution_v2"))
    pd.testing.assert_frame_equal(cut, full[full["trade_date"] <= "2026-07-28"].reset_index(drop=True))


@pytest.mark.parametrize("name", ["st_evidence", "bars"])
def test_an_input_that_changes_during_the_build_is_refused(evidence, monkeypatch, name):
    real = evidence.execution_inputs

    def meanwhile(source, *rest):
        out = real(source, *rest)
        source[name].write_bytes(source[name].read_bytes() + b"x")
        return out

    monkeypatch.setattr(evidence, "execution_inputs", meanwhile)
    with pytest.raises(SystemExit, match=f"{name}.*changed"):
        execution(evidence, monkeypatch)
    assert not list((evidence.U0 / f"panel/extended/{THROUGH}").glob("*execution*"))


def test_bars_their_manifest_does_not_describe_are_refused(evidence, monkeypatch):
    bars = evidence.U0 / f"panel/extended/{THROUGH}/{evidence.PANEL_FILE}"
    pd.read_parquet(bars).assign(close=1.0).to_parquet(bars, index=False)
    with pytest.raises(SystemExit, match="not the file its manifest describes"):
        execution(evidence, monkeypatch)


@pytest.mark.parametrize("name,changes,problem", [
    ("adjust_factors", {"failed": 1}, "every page"), ("corporate_actions", {"failed": 1}, "every page"),
    ("adjust_factors", {"universe": 5954}, "every page"),                             # stopped early: three pages of 5,954, none failed
    ("adjust_factors", {"universe": 1, "symbols_with_data": 1}, "whole market")])     # a later folder for one stock
def test_page_reads_that_did_not_finish_are_refused(evidence, monkeypatch, name, changes, problem):
    _pages_read(evidence.U0 / "pit_2026-08-30", name, **changes)
    with pytest.raises(SystemExit, match=problem):
        execution(evidence, monkeypatch)


def test_a_folder_that_lacks_a_certified_stock_is_refused_unless_its_page_was_empty(evidence, monkeypatch):
    folder = evidence.U0 / "pit_2026-08-30"
    table = pd.read_parquet(folder / "adjust_factors.parquet")
    table[table["symbol"].ne("920792.BJ")].to_parquet(folder / "adjust_factors.parquet")
    with pytest.raises(SystemExit, match="1 certified stocks missing.*920792.BJ"):
        execution(evidence, monkeypatch)
    pd.DataFrame({"symbol": ["920792.BJ"], "retry_class": ["EMPTY"]}).to_csv(folder / "adjust_factors_ledger.csv", index=False)
    execution(evidence, monkeypatch)
    panel = pd.read_parquet(evidence.U0 / f"panel/extended/{THROUGH}/execution_v1/{forward.PANEL_FILE}").set_index("symbol")
    # The certified page was read on 07-26: nobody has looked since whether the stock went ex-rights, so it is not bought.
    assert panel.loc["920792.BJ", "buy_excluded"].tolist() == [True] * 4
    assert panel.loc["920792.BJ", "buy_excluded_reason"].tolist()[1:3] == ["adjustment_unknown"] * 2


def test_a_factor_page_that_lost_its_history_credits_nothing(evidence, monkeypatch):
    folder = evidence.U0 / "pit_2026-08-30"
    table = pd.read_parquet(folder / "adjust_factors.parquet")
    table[~(table["symbol"].eq("000655.SZ") & table["hfq_factor"].eq(2.0))].to_parquet(folder / "adjust_factors.parquet")
    execution(evidence, monkeypatch)
    folder = evidence.U0 / f"panel/extended/{THROUGH}/execution_v1"
    rows = pd.read_parquet(folder / forward.PANEL_FILE).set_index("symbol").loc["000655.SZ"]
    assert rows["adjust_factor"].eq(2.0).all() and rows["ca_cash_per_share"].eq(0.0).all()
    assert rows["buy_excluded"].tolist() == [False, True, True, True]
    manifest = json.loads((folder / forward.MANIFEST_FILE).read_text())
    assert list(manifest["factors_not_joined"]) == ["000655.SZ"] and "adjustment_unknown" in manifest["gaps"]


def test_dividends_of_a_stock_with_an_empty_factor_page_come_from_its_notices(evidence, monkeypatch, tmp_path):
    from quantagent.data.ashare import notice_distributions as notices

    for folder in ("pit", "pit_2026-08-30"):
        path = evidence.U0 / folder / "adjust_factors.parquet"
        table = pd.read_parquet(path)
        # The vendor's page was read again weeks later and holds no day at all: that says nothing about dividends.
        table.assign(effective_date=table["effective_date"].where(table["symbol"].ne("688244.SH"))).to_parquet(path)
    path = evidence.U0 / "pit_2026-08-30/corporate_actions.parquet"
    vendor = pd.read_parquet(path)
    pd.concat([vendor, vendor.assign(symbol="688244.SH", cash_dividend_per_share=0.5)]).to_parquet(path)       # the same dividend, not a second one
    source = {"title": "t", "date": "2026-07-20", "url": "u", "sha256": "a" * 64, "quote": "q"}
    table = {"schema": notices.SCHEMA, "stocks": {symbol: {"searched_at": "2026-07-28T09:00:00+00:00", "distributions": [
        {"ex_date": day, "cash_dividend_per_share": 0.5, "reference_cash_per_share": 0.499, "source": source} for day in days]}
        for symbol, days in (("688244.SH", ["2026-07-28", "2026-08-05", "2026-08-06"]), ("000655.SZ", ["2026-07-27"]))}}   # August lies behind the window
    path = tmp_path / "notices.json"
    path.write_text(json.dumps(table))
    monkeypatch.setattr(notices, "load_notice_distributions", lambda real=notices.load_notice_distributions: real(path))
    execution(evidence, monkeypatch)
    panel = pd.read_parquet(evidence.U0 / f"panel/extended/{THROUGH}/execution_v1/{forward.PANEL_FILE}").set_index("symbol")
    assert panel.loc["000655.SZ", "adjust_factor"].tolist() == [2.0, 2.0, 2.02, 2.02]              # a stock with a page of its own: the page counts
    rows = panel.loc["688244.SH"]
    before = rows["close"].iloc[1]
    assert rows["ca_cash_per_share"].tolist() == [0.0, 0.0, 0.5, 0.0] and rows["ca_basis"].iloc[2] == "corporate_action"
    assert rows["adjust_factor"].iloc[2] == pytest.approx(before / (before - 0.499))
    assert rows["buy_excluded"].tolist() == [False, False, False, True]               # the notices were last searched on 07-28


def test_a_stock_has_no_gap_row_after_its_delisting_and_beijing_is_limited_inside_the_band(evidence, monkeypatch):
    seen = {}
    real = evidence.execution_inputs

    def watch(*args):
        out = real(*args)
        seen["inputs"] = out[0]
        return out

    monkeypatch.setattr(evidence, "execution_inputs", watch)
    pd.DataFrame({"symbol": ["600001.SH", "688244.SH"], "effective_start": pd.to_datetime(["2020-02-03", "2026-07-27"])}).to_parquet(
        evidence.U0 / "pit/delisting_fresh/delisting_intervals.parquet")
    folder = evidence.U0 / f"panel/extended/{THROUGH}"
    bars = pd.read_parquet(folder / evidence.PANEL_FILE)
    bars = bars[~(bars["symbol"].eq("688244.SH") & (bars["trade_date"] >= "2026-07-27"))].reset_index(drop=True)
    beijing = bars["symbol"].eq("920792.BJ")
    prices = ["open", "high", "low", "close"]
    # 2.06 allows 2.678 and 1.442: the exchange prints 2.67 and 1.45, the nearest cents would be 2.68 and 1.44.
    bars.loc[beijing & (bars["trade_date"] < "2026-07-28"), prices] = 2.06
    bars.loc[beijing & (bars["trade_date"] >= "2026-07-28"), prices] = 2.67
    bars.to_parquet(folder / evidence.PANEL_FILE, index=False)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"][evidence.PANEL_FILE] = evidence._sha256(folder / evidence.PANEL_FILE)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    execution(evidence, monkeypatch)
    gaps = seen["inputs"].session_gaps
    assert gaps.loc[gaps["symbol"].eq("688244.SH"), "trade_date"].max() == pd.Timestamp("2026-07-27")
    panel = pd.read_parquet(folder / f"execution_v1/{forward.PANEL_FILE}").set_index(["symbol", "trade_date"])
    assert panel.loc["688244.SH"].index.max() == pd.Timestamp("2026-07-28") and panel.loc[("688244.SH", "2026-07-28"), "delisting_writeoff"]
    assert panel.loc[("920792.BJ", "2026-07-28"), "is_limit_up"]


def test_a_difference_from_what_was_published_keeps_the_panel_incomplete(evidence, monkeypatch):
    import u0_eod_snapshot as eod_script

    spells = pd.DataFrame([_st("000655.SZ", "2016-01-04", THROUGH), _st("688244.SH", "2026-07-27", THROUGH), _st("920792.BJ", "2026-07-24", THROUGH)])
    spells.to_parquet(evidence.U0 / "pit/st_pit_evidence.parquet")
    folder = evidence.U0 / f"panel/extended/{THROUGH}"
    assert execution(evidence, monkeypatch) == 0                                      # nothing is missing, nothing was compared
    rows = pd.read_parquet(folder / f"execution_v1/{forward.PANEL_FILE}").set_index(["symbol", "trade_date"])
    close = rows.loc[("688244.SH", "2026-07-28"), "close"]

    def published(day, sessions):
        listed = pd.DataFrame({"symbol": ["688244.SH"], "vendor_limit_up": [close * 1.2 + 1.0], "vendor_limit_down": [close * 0.8 + 1.0]})
        return (listed, "list") if day == pd.Timestamp(THROUGH) else (None, None)

    monkeypatch.setattr(eod_script, "closing_instrument_list", published)
    assert execution(evidence, monkeypatch) == 4
    manifest = json.loads((folder / "execution_v2" / forward.MANIFEST_FILE).read_text())
    assert manifest["status"] == "INCOMPLETE" and manifest["gaps"] == {"published_previous_close": 1}
    assert manifest["not_compared"] == ["2026-07-24", "2026-07-27", "2026-07-28"]
    with pytest.raises(ValueError, match="published_previous_close"):
        forward.load_forward_panel(folder / "execution_v2")


def test_versions_go_on_after_a_deleted_one_and_a_lost_race_leaves_nothing(evidence, monkeypatch):
    folder = evidence.U0 / f"panel/extended/{THROUGH}"
    (folder / "execution_v2").mkdir()
    execution(evidence, monkeypatch)
    assert (folder / "execution_v3" / forward.PANEL_FILE).exists()
    real = evidence.write_run_manifest

    def other_build_first(path, manifest):
        real(path, manifest)
        (folder / "execution_v4").mkdir()
        (folder / "execution_v4/file").write_text("theirs")

    monkeypatch.setattr(evidence, "write_run_manifest", other_build_first)
    with pytest.raises(SystemExit, match="another build"):
        execution(evidence, monkeypatch)
    assert not list(folder.glob(".execution*")) and (folder / "execution_v4/file").read_text() == "theirs"


def uses_the_valuation(text: str) -> bool:
    """Does code name one of its two programs, in an import of any form or in a string that is no docstring?"""
    tree = ast.parse(text)
    docstrings = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    said = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            said.append(node.value)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            said += [getattr(node, "module", None) or "", *(alias.name for alias in node.names)]
    return any(re.search(r"\bfund_(forward_value|value_book)\b", one) for one in said)


def test_no_study_may_open_the_forward_execution_panel(evidence, monkeypatch):
    import baseline_protocol
    from quantagent.backtest.quarantine import QuarantineViolation, check_window

    execution(evidence, monkeypatch)
    path = evidence.U0 / f"panel/extended/{THROUGH}/execution_v1/{forward.PANEL_FILE}"
    start, end = json.loads(path.with_name("execution_panel_manifest.json").read_text())["window"]
    assert check_window(start, end).start == pd.Timestamp("2026-05-19")
    with pytest.raises(QuarantineViolation):
        baseline_protocol.evaluate(str(path), top_k=10, start=start, end=end, slippage_bps=8.0, variants=["C_flags_eligible_delay1"])
    # One module knows the file. Whoever reads it calls its loader, and needs a registration and a line here.
    code = {p.relative_to(REPO).as_posix(): p.read_text(encoding="utf-8")
            for root in ("src", "scripts", "services", "apps") for p in (REPO / root).rglob("*.py")}
    module = "src/quantagent/data/ashare/forward_execution.py"
    value = "scripts/fund_forward_value.py"      # FUND_F33, section 11
    # Hands the rows on as raw tables of the hybrid, and only after configs/hybrid_evening.json holds the owner's decision; before it, it
    # compares prices and states and writes counts. It computes no return (tests/test_hybrid_later_tables.py).
    tables = "scripts/hybrid_later_tables.py"
    assert {name for name, text in code.items() if "forward_holdout_execution" in text} == {module}
    assert {name for name, text in code.items() if "load_forward_panel" in text} == {module, value, tables}
    assert {name for name, text in code.items() if "forward_execution" in text} == {module, value, tables, "src/quantagent/data/ashare/later_tables.py", "scripts/u0_extend_panel.py"}
    # Its functions compute a value without asking for the owner's yes, which only its command does: nobody may import them.
    assert [name for name, text in code.items() if "fund_" in text and uses_the_valuation(text)] == [value]       # its own child
    for text in ("from scripts import (\n    a,\n    fund_forward_value as v,\n)", "import importlib\nimportlib.import_module('scripts.fund_forward_value')",
                 "import scripts.fund_value_book", "from fund_value_book import one_book", "run(['python', 'scripts/fund_forward_value.py'])"):
        assert uses_the_valuation(text), text
    assert not uses_the_valuation('"""See scripts/fund_forward_value.py."""\nfrom quantagent.research import fund_value  # fund_forward_value')
