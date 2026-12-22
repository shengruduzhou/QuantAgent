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
