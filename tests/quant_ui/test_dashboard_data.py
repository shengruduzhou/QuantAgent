"""Market overview, schedule and feedback: what the dashboard shows must come from evidence."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event
from zoneinfo import ZoneInfo

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from scripts import ui_feedback
from quantagent.data.ashare.session_gaps import DATED_ST_PROVENANCE
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.services import feedback, market_day, schedule
from services.quant_api.services.feedback import FeedbackService
from services.quant_api.services.paper_market import PaperMarket

BEIJING = ZoneInfo("Asia/Shanghai")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "runtime").mkdir()
    return tmp_path / "runtime"


def _settings(runtime):
    return ApiSettings(project_root=runtime.parent, runtime_root=runtime, cache_root=runtime / "cache", jobs_root=runtime / "jobs")


@pytest.fixture
def client(runtime):
    with TestClient(create_app(_settings(runtime))) as api:
        yield api


def _panel(runtime, rows):
    path = runtime / market_day.PANEL
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["symbol", "trade_date", "close", "amount", "is_limit_up", "is_limit_down"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    frame.to_parquet(path, index=False)
    return path


THREE_DAYS = [
    ("A.SZ", "2026-12-17", 10.0, 1e8, False, False), ("B.SZ", "2026-12-17", 20.0, 2e8, False, False), ("C.SH", "2026-12-17", 5.0, 3e8, False, False),
    ("A.SZ", "2026-12-18", 11.0, 2e8, True, False), ("B.SZ", "2026-12-18", 18.0, 2e8, False, True),
    ("A.SZ", "2026-12-21", 11.0, 4e8, False, False), ("B.SZ", "2026-12-21", 18.9, 1e8, False, False), ("C.SH", "2026-12-21", 5.5, 9e8, True, False),
]


def _priced(runtime, **last):
    rows = pd.DataFrame(
        [("A.SZ", "2026-05-18", 9.0), ("A.SZ", "2026-05-19", 10.0), ("A.SZ", "2026-05-20", 0.0), ("A.SZ", "2026-05-21", 11.0), ("B.SZ", "2026-05-21", 5.0)],
        columns=["symbol", "trade_date", "close"])
    rows["trade_date"] = pd.to_datetime(rows["trade_date"])
    for name in ("open", "high", "low", "volume", "amount"):
        rows[name] = rows["close"]
    rows = rows.assign(is_st=False, is_st_provenance=DATED_ST_PROVENANCE, is_limit_up=0.0, is_limit_down=0.0).assign(**last)
    path = runtime / market_day.PANEL
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    return path


def test_a_stock_has_a_chart_without_a_data_key(client, runtime):
    assert client.get("/api/market/stocks/A.SZ/local").json()["status"] == "empty"
    _priced(runtime)
    stock = client.get("/api/market/stocks/a.sz/local").json()["data"]
    assert [bar["datetime"] for bar in stock["bars"]] == ["2026-05-18", "2026-05-19", "2026-05-21"]  # a day without a price is no bar
    assert (stock["asOf"], stock["adjustment"], stock["snapshot"]["prevClose"]) == ("2026-05-21", "none", 10.0)
    assert stock["snapshot"]["changePercent"] == pytest.approx(10.0)
    assert client.get("/api/market/stocks/Z.SZ/local").json()["status"] == "empty"


def test_the_newest_price_of_a_stock_comes_from_the_snapshot_and_its_bars_do_not(client, runtime):
    _priced(runtime)
    _classified(runtime, ("A.SZ", "SW2021:银行", "SW2021", pd.NaT), ("H.SZ", "SW2021:银行", "SW2021", pd.NaT))
    _snapshot(runtime, "2026-05-22", [("A.SZ", 12.1, 11.0, 4e8), ("688001.SH", 90.0, 100.0, 6e8)])
    stock = client.get("/api/market/stocks/A.SZ/local").json()["data"]
    assert (stock["asOf"], stock["barsThrough"], stock["bars"][-1]["datetime"]) == ("2026-05-22", "2026-05-21", "2026-05-21")
    assert (stock["snapshot"]["lastPrice"], stock["snapshot"]["prevClose"], stock["flags"]) == (12.1, 11.0, {"st": False, "limit": "up"})
    assert stock["snapshot"]["changePercent"] == pytest.approx(10.0)
    assert (stock["industry"]["name"], stock["industry"]["date"], stock["industry"]["up"], stock["industry"]["stocks"]) == ("银行", "2026-05-22", 1, 1)
    untracked = client.get("/api/market/stocks/688001.SH/local").json()["data"]  # a board the panel does not follow
    assert (untracked["name"], untracked["snapshot"]["lastPrice"], untracked["bars"], untracked["barsThrough"]) == ("万科A", 90.0, [], None)
    assert (untracked["industry"], untracked["industryAsOf"]) == (None, "2025-08-29")  # nobody has classed it since: unknown, not "in none"
    # B did not trade that day: its last bar is the newest there is.
    halted = client.get("/api/market/stocks/B.SZ/local").json()["data"]
    assert (halted["asOf"], halted["snapshot"]["lastPrice"]) == ("2026-05-21", 5.0)


def test_the_change_of_an_ex_date_stays_the_one_of_the_exchange_when_the_panel_has_the_day(client, runtime):
    """In the evening the page said +4.76%; at noon of the next day, with the same close, +10% against the raw close before."""
    _priced(runtime)
    _snapshot(runtime, "2026-05-21", [("A.SZ", 11.0, 10.5, 4e8)])
    stock = client.get("/api/market/stocks/A.SZ/local").json()["data"]
    assert (stock["asOf"], stock["barsThrough"], stock["bars"][-1]["close"]) == ("2026-05-21", "2026-05-21", 11.0)
    assert (stock["snapshot"]["prevClose"], stock["snapshot"]["changePercent"]) == (10.5, pytest.approx(4.7619, abs=1e-4))


def test_a_code_nobody_knows_is_named_so(client, runtime):
    asked = lambda symbol, **headers: client.get(f"/api/market/stocks/{symbol}/local", headers=headers).json()
    assert asked("123456.SH")["issues"] == []  # without a security list nobody can say
    _listed(runtime, ("A.SZ", "甲", "listed", "SZ_Main", "2001-01-01"), ("G.SZ", "旧", "delisted", "SZ_Main", "1999-01-01"))
    assert asked("123456.SH")["issues"][0]["message"] == "证券主表里没有 123456.SH。请核对代码，或者用名称查找。"
    _priced(runtime)
    _snapshot(runtime, "2026-05-22", [("A.SZ", 12.1, 11.0, 4e8), ("N.SZ", 9.0, 9.0, 1e8), ("Q.SZ", 0.0, 7.0, 0.0)])
    unknown = asked("123456.sh")
    assert (unknown["data"], [issue["code"] for issue in unknown["issues"]]) == (None, ["unknown_symbol"])
    assert unknown["issues"][0]["message"] == "证券主表和 2026-05-22 的收盘快照里都没有 123456.SH。请核对代码，或者用名称查找。"
    english = asked("123456.SH", **{"Accept-Language": "en"})["issues"][0]["message"]
    assert english == "Neither the security master nor the closing snapshot of 2026-05-22 has 123456.SH. Check the code, or search by the Chinese name."
    assert (asked("G.SZ")["data"], asked("G.SZ")["issues"]) == (None, [])  # known, but without prices on this machine
    assert (asked("Q.SZ")["data"], asked("Q.SZ")["issues"]) == (None, [])  # in the snapshot, and it did not trade that day
    assert asked("N.SZ")["data"]["snapshot"]["lastPrice"] == 9.0  # listed after the list was made
    # The snapshot's codes are no security list: a delisted stock is in none of them.
    (runtime / "data/u0/security_master.parquet").unlink()
    _snapshot(runtime, "2026-05-25", [("600519.SH", 1500.0, 1490.0, 4e9)])
    assert client.get("/api/search", params={"q": "600519"}).json()["data"]["groups"][0]["items"][0]["id"] == "600519.SH"
    assert asked("123456.SH")["issues"] == []


@pytest.mark.parametrize("groups,read", [
    ([(1, 5), (5, 9), (9, 13)], {2, 1}),  # sorted by date, as it is written: nothing older than the oldest bar shown
    ([(9, 13), (1, 5), (5, 9)], {0, 2}),  # the days of a group count, not its place
    ([(1, 13)], {0}),
])
def test_a_stock_is_read_from_the_end_of_the_panel(tmp_path, monkeypatch, groups, read):
    # Read whole, the real panel takes 1.2 GB for every view of a stock.
    monkeypatch.setattr(market_day, "BARS", 6)
    days = pd.bdate_range("2026-01-01", periods=12)
    rows = pd.DataFrame([{"symbol": symbol, "trade_date": day, **dict.fromkeys(market_day._PRICES, 0.0 if number == 11 else float(number)),
                          "is_st": False, "is_st_provenance": "x", "is_limit_up": 0.0, "is_limit_down": 0.0}
                         for number, day in enumerate(days, 1) for symbol in ("A.SZ", "B.SZ") if symbol == "A.SZ" or number <= 2])
    path, touched = tmp_path / "panel.parquet", set()
    with pq.ParquetWriter(path, pa.Table.from_pandas(rows, preserve_index=False).schema) as writer:
        for first, end in groups:
            part = rows[rows["trade_date"].isin(days[first - 1:end - 1])]
            writer.write_table(pa.Table.from_pandas(part, preserve_index=False), row_group_size=len(part))
    reading = pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, group, **options: touched.add(group) or reading(self, group, **options))
    assert market_day._last_bars(path, "A.SZ")["close"].tolist() == [6, 7, 8, 9, 10, 12]  # the 11th day has no price
    assert touched == read
    assert market_day._last_bars(path, "B.SZ")["close"].tolist() == [1, 2]  # a stock that ended long ago is still found
    assert market_day._last_bars(path, "C.SZ").empty


def test_many_views_of_stocks_read_the_panel_one_at_a_time_and_once_each(client, runtime, monkeypatch):
    _priced(runtime)
    service, reading, busy, most = client.app.state.services.market_day, market_day._last_bars, [], []

    def slow(path, symbol):
        busy.append(symbol)
        most.append(len(busy))
        time.sleep(0.02)
        rows = reading(path, symbol)
        busy.remove(symbol)
        return rows

    monkeypatch.setattr(market_day, "_last_bars", slow)
    with ThreadPoolExecutor(8) as readers:
        charts = list(readers.map(service.stock, ["A.SZ", "B.SZ", "Z.SZ"] * 4))
    assert most == [1, 1, 1]
    assert [chart and chart["symbol"] for chart in charts] == ["A.SZ", "B.SZ", None] * 4
    _priced(runtime, is_st=True)  # another version of the panel
    assert service.stock("A.SZ")["flags"]["st"] is True


@pytest.mark.parametrize("last,flags", [
    ({}, {"st": False, "limit": "none"}),
    ({"is_st": True, "is_limit_up": 1.0}, {"st": True, "limit": "up"}),
    ({"is_limit_down": 1.0}, {"st": False, "limit": "down"}),
    ({"is_st": True, "is_st_provenance": "current_snapshot_broadcast"}, {"st": None, "limit": "none"}),  # today's list says nothing of that day
    ({"is_limit_up": float("nan")}, {"st": False, "limit": None}),
])
def test_a_stock_carries_its_st_status_and_price_limit_only_where_dated(client, runtime, last, flags):
    _priced(runtime, **last)
    assert client.get("/api/market/stocks/A.SZ/local").json()["data"]["flags"] == flags


def test_the_sessions_of_the_blinded_window_are_counted_in_the_panel(client, runtime):
    service = client.app.state.services.market_day
    assert service.sessions_since("2026-05-19") is None
    _priced(runtime)
    assert service.sessions_since("2026-05-19") == 3
    assert service.sessions_since("2026-05-21") == 1


def test_no_panel_is_no_overview(client):
    assert client.get("/api/market/day").json() == {"status": "empty", "data": None, "issues": []}


def test_each_session_is_counted_against_the_last_close_of_each_stock(client, runtime):
    _panel(runtime, THREE_DAYS)
    day = client.get("/api/market/day").json()["data"]
    assert day["date"] == "2026-12-21"
    friday, monday = day["sessions"][-2:]
    assert (friday["up"], friday["down"], friday["limitUp"], friday["limitDown"], friday["valueTraded"]) == (1, 1, 1, 1, 4e8)
    # C did not trade on Friday: its change on Monday is against Thursday.
    assert (monday["up"], monday["flat"], monday["down"], monday["limitUp"], monday["stocks"]) == (2, 1, 0, 1, 3)
    assert monday["median"] == pytest.approx(0.05)
    assert [row["symbol"] for row in day["mostTraded"]] == ["C.SH", "A.SZ", "B.SZ"]
    assert day["industries"] is None  # no classification: not an empty list of industries


def test_unknown_flags_are_unknown_and_not_zero(client, runtime):
    _panel(runtime, [row[:4] + (None, None) if row[1] == "2026-12-21" else row for row in THREE_DAYS])
    assert [client.get("/api/market/day").json()["data"]["sessions"][-1][key] for key in ("limitUp", "limitDown")] == [None, None]


def _bars(rows):
    bars = pd.DataFrame(rows, columns=["symbol", "close", "prev_close", "amount"])
    return bars.assign(open=bars["prev_close"], high=bars["close"], low=bars["prev_close"], volume=1e6)


def _calendar(runtime, *days):
    path = runtime / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": pd.to_datetime(list(days))}).to_parquet(path, index=False)


def _classified(runtime, *rows):
    path = runtime / market_day.INDUSTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["symbol", "industry", "system", "end_date"]).to_parquet(path)
    (path.parent / "manifest.json").write_text('{"end_date": "2025-08-29"}', encoding="utf-8")


def _snapshot(runtime, day, rows, limits=None):
    folder = runtime / market_day.SNAPSHOTS / day
    folder.mkdir(parents=True)
    _bars(rows).to_parquet(folder / "daily_bars.parquet", index=False)
    pd.DataFrame(limits or [(row[0], round(row[2] * 1.1, 2), round(row[2] * 0.9, 2)) for row in rows], columns=["symbol", "limit_up", "limit_down"]
                 ).assign(risk_warning=False, security_name="万  科Ａ", prev_close=[row[2] for row in rows]).to_parquet(folder / "security_evidence.parquet", index=False)
    files = {name: {"sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest()} for name in ("daily_bars.parquet", "security_evidence.parquet")}
    (folder / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    return folder


MONDAY = [("A.SZ", 11.0, 11.0, 4e8), ("B.SZ", 18.9, 18.0, 1e8), ("C.SH", 5.5, 5.0, 9e8), ("688001.SH", 90.0, 100.0, 6e8), ("920001.BJ", 7.0, 6.9, 1e8)]


def test_the_headline_counts_every_stock_that_traded_and_never_the_tracked_ones_in_silence(client, runtime):
    _panel(runtime, THREE_DAYS)
    _calendar(runtime, "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22")
    assert client.get("/api/market/day").json()["data"]["wholeMarket"] is None
    _snapshot(runtime, "2026-12-21", MONDAY)
    day = client.get("/api/market/day").json()["data"]
    whole = day["wholeMarket"]
    assert (whole["stocks"], whole["up"], whole["down"], whole["flat"], whole["limitUp"], whole["limitDown"], whole["valueTraded"]) == (5, 3, 1, 1, 1, 1, 2.1e9)
    assert whole["valueTradedBefore"] is None  # Friday has no snapshot: the panel's turnover is of other stocks
    assert (day["sessions"][-1]["stocks"], day["tracked"]["stocks"]) == (3, 3)
    friday = _snapshot(runtime, "2026-12-18", [("A.SZ", 11.0, 10.0, 3e9)])
    assert client.get("/api/market/day").json()["data"]["wholeMarket"]["valueTradedBefore"] == 3e9
    assert friday.name not in whole["sourcePath"] and "2026-12-21" in whole["sourcePath"]


def test_the_evening_shows_the_day_and_the_panel_keeps_its_own_date(client, runtime):
    # The panel gets Tuesday at noon on Wednesday; the closing snapshot has it on Tuesday evening.
    _panel(runtime, THREE_DAYS)
    _calendar(runtime, "2026-12-18", "2026-12-21", "2026-12-22")
    _classified(runtime, ("A.SZ", "SW2021:银行", "SW2021", pd.NaT), ("688001.SH", "SW2021:电子", "SW2021", pd.NaT), ("C.SH", "SW2021:电子", "SW2021", pd.NaT))
    _snapshot(runtime, "2026-12-21", MONDAY)
    _snapshot(runtime, "2026-12-22", [("A.SZ", 12.0, 11.0, 5e8), ("688001.SH", 99.0, 90.0, 7e8)])
    day = client.get("/api/market/day").json()["data"]
    assert (day["date"], day["wholeMarket"]["date"], day["wholeMarket"]["stocks"], day["wholeMarket"]["valueTradedBefore"]) == ("2026-12-22", "2026-12-22", 2, 2.1e9)
    assert (day["tracked"]["date"], day["sessions"][-1]["date"]) == ("2026-12-21", "2026-12-21")
    assert [(row["name"], row["stocks"], row["median"]) for row in day["industries"]["rows"]] == [("电子", 1, 0.1), ("银行", 1, 0.090909)]
    assert [row["symbol"] for row in day["mostTraded"]] == ["688001.SH", "A.SZ"]
    assert [(row["symbol"], row["name"]) for row in client.get("/api/market/industries/电子").json()["data"]] == [("688001.SH", "万科A")]


@pytest.mark.parametrize(("held", "calendar", "behind"), [
    (THREE_DAYS, ("2026-12-18", "2026-12-21", "2026-12-22"), 1),
    (THREE_DAYS[:5], ("2026-12-18", "2026-12-21", "2026-12-22"), 2),
    (THREE_DAYS, ("2026-12-18", "2026-12-21"), None),  # it ends too early to say
    (THREE_DAYS, (), None),
])
def test_how_many_sessions_the_tracked_prices_lack_is_counted_in_the_calendar(client, runtime, held, calendar, behind):
    _panel(runtime, held)
    if calendar:
        _calendar(runtime, *calendar)
    _snapshot(runtime, "2026-12-22", [("A.SZ", 12.0, 11.0, 5e8)])
    assert client.get("/api/market/day").json()["data"]["tracked"]["sessionsBehind"] == behind


def test_only_a_folder_named_after_a_day_is_a_snapshot(client, runtime):
    """A copy put aside under published/ broke the market page, and the paper account took its name for a day."""
    _panel(runtime, THREE_DAYS)
    folder = _snapshot(runtime, "2026-12-21", MONDAY)
    for name in ("2026-12-21.bak", "2026-12-21 (1)", "20261222", "2026-13-45", "old-2026-12-21"):
        shutil.copytree(folder, folder.with_name(name))
    assert client.get("/api/market/day").json()["data"]["wholeMarket"]["date"] == "2026-12-21"
    assert PaperMarket(runtime).evidence([])[0] == "2026-12-21"


def test_a_changed_table_is_no_snapshot_and_unknown_limits_are_not_zero(client, runtime):
    _panel(runtime, THREE_DAYS)
    folder = _snapshot(runtime, "2026-12-21", MONDAY, limits=[(row[0], None, None) for row in MONDAY])
    whole = client.get("/api/market/day").json()["data"]["wholeMarket"]
    assert (whole["limitUp"], whole["limitDown"], whole["up"]) == (None, None, 3)
    _bars(MONDAY[:2]).to_parquet(folder / "daily_bars.parquet", index=False)
    assert client.get("/api/market/day").json()["data"]["wholeMarket"] is None


def _listed(runtime, *rows):
    master = runtime / "data" / "u0" / "security_master.parquet"
    master.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["symbol", "name", "status", "board", "listing_date"]).assign(
        listing_date=lambda table: pd.to_datetime(table["listing_date"])).to_parquet(master, index=False)


def test_the_tracked_stocks_say_what_they_lack(client, runtime):
    _panel(runtime, THREE_DAYS)
    _listed(runtime, ("A.SZ", "甲", "listed", "SZ_Main", "2001-01-01"), ("B.SZ", "乙", "listed", "ChiNext", "2020-09-25"), ("C.SH", "丙", "listed", "SH_Main", None),
            ("D.SH", "丁", "listed", "STAR", "2019-07-22"), ("E.SZ", "戊", "listed", "ChiNext", "2023-03-01"))
    assert client.get("/api/market/day").json()["data"]["tracked"] == {
        "date": "2026-12-21", "sessionsBehind": None, "pricesOn": "2026-12-22", "stocks": 3, "without": ["科创板", "2020-09-25 以后上市的股票"]}
    english = client.get("/api/market/day", headers={"Accept-Language": "en"}).json()["data"]["tracked"]["without"]
    assert english == ["STAR", "stocks listed after 2020-09-25"]


def test_industries_use_the_current_classification_only(client, runtime):
    _panel(runtime, THREE_DAYS)
    _classified(runtime, ("A.SZ", "SW2021:银行", "SW2021", pd.NaT), ("B.SZ", "SW2021:银行", "SW2021", pd.NaT),
                ("A.SZ", "SW2014:电子", "SW2014", pd.NaT), ("B.SZ", "SW2021:电子", "SW2021", pd.Timestamp("2023-07-03")),  # another system; left that industry
                ("C.SH", "SW2021:煤炭", "SW2021", pd.Timestamp("2024-07-01")))
    industries = client.get("/api/market/day").json()["data"]["industries"]
    assert (industries["unclassified"], industries["asOf"]) == (1, "2025-08-29")
    assert industries["rows"] == [{"name": "银行", "label": "银行", "stocks": 2, "up": 1, "median": 0.025, "valueTraded": 5e8}]
    english = {"Accept-Language": "en"}
    row = client.get("/api/market/day", headers=english).json()["data"]["industries"]["rows"][0]
    assert (row["name"], row["label"]) == ("银行", "Banks")
    assert len(client.get(f"/api/market/industries/{row['name']}", headers=english).json()["data"]) == 2


def test_a_new_panel_is_read_again(client, runtime):
    path = _panel(runtime, THREE_DAYS[:5])
    assert client.get("/api/market/day").json()["data"]["date"] == "2026-12-18"
    _panel(runtime, THREE_DAYS)
    os.utime(path, ns=(1, 1))
    assert client.get("/api/market/day").json()["data"]["date"] == "2026-12-21"


def _row(runtime, now, *, ran=None, job="health_check"):
    planned = next(item for item in schedule.JOBS if item.id == job)
    if ran:
        trace = runtime / planned.trace
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.touch()
        os.utime(trace, (ran.timestamp(), ran.timestamp()))
    return next(row for row in schedule.ScheduleService(_settings(runtime)).view(now) if row["id"] == job)


FRIDAY = datetime(2026, 12, 25, 18, 0, tzinfo=BEIJING)


@pytest.mark.parametrize(("now", "ran", "state", "following"), [
    (FRIDAY, FRIDAY - timedelta(minutes=29), "ran", "2026-12-28T17:30+08:00"),
    (FRIDAY, FRIDAY - timedelta(days=1), "missed", "2026-12-28T17:30+08:00"),
    (FRIDAY, None, "missed", "2026-12-28T17:30+08:00"),
    (FRIDAY - timedelta(minutes=25), FRIDAY - timedelta(days=1), "starting", "2026-12-28T17:30+08:00"),
    (FRIDAY - timedelta(hours=2), FRIDAY - timedelta(days=1), "ran", "2026-12-25T17:30+08:00"),
    (FRIDAY + timedelta(days=2), FRIDAY, "ran", "2026-12-28T17:30+08:00"),
])
def test_what_it_wrote_decides_whether_a_job_ran(runtime, now, ran, state, following):
    row = _row(runtime, now, ran=ran)
    assert (row["state"], row["nextRunAt"], row["at"]) == (state, following, "17:30")


@pytest.mark.parametrize(("session", "day"), [
    ("2026-12-24", "2026-12-25"), ("2026-12-25", "2026-12-28"),  # over a weekend
    ("2026-09-30", "2026-10-01"),  # a holiday, and the price update ran
    ("2026-12-31", "2027-01-01"),
])
def test_the_prices_of_a_session_come_on_the_next_weekday_holiday_or_not(session, day):
    assert schedule.prices_on(session) == day


def test_the_schedule_is_the_one_in_the_manual_and_a_dead_job_waits_for_the_owner(runtime):
    """The page listed six of eight jobs: the two that produce nothing were missing, although a question asks about them."""
    manual = (ROOT / "docs/OPERATIONS.md").read_text(encoding="utf-8")
    japan = re.findall(r"^\| (\d\d):(\d\d) \| `scripts/", manual, re.MULTILINE)
    assert [job.at.strftime("%H:%M") for job in schedule.JOBS] == [f"{int(hour) - 1:02d}:{minute}" for hour, minute in japan]
    dead = [job for job in schedule.JOBS if job.trace is None]
    question = next(row for row in json.loads((ROOT / "configs/register.json").read_text(encoding="utf-8"))["decisions"] if row["id"] == "dead-schedules")
    assert dead and all(job.at.strftime("%H:%M") in question["question"] for job in dead)
    assert question["answered"] is None, "answered: change the crontab, docs/OPERATIONS.md and JOBS together"
    row = _row(runtime, FRIDAY, job="backfill")
    assert (row["state"], row["lastRunAt"], row["tracePath"]) == ("useless", None, "docs/OPERATIONS.md")


def test_a_running_update_is_shown_as_running(runtime, monkeypatch):
    monkeypatch.setattr(schedule, "_is_locked", lambda path: True)
    assert _row(runtime, FRIDAY, job="price_update")["state"] == "running"
    assert _row(runtime, FRIDAY)["state"] == "missed"


NOTE = {"page": "/paper", "kind": "wish", "text": "  显示行业分布  ", "language": "zh", "width": 1440}


def test_a_note_is_kept_and_answered(client, runtime, monkeypatch, capsys):
    assert client.get("/api/feedback").json()["data"] == []
    note = client.post("/api/feedback", json=NOTE).json()["data"]
    assert (note["text"], note["state"], note["answer"]) == ("显示行业分布", "open", None)
    monkeypatch.setenv("QUANTAGENT_HOME", str(runtime))
    assert ui_feedback.main(["list"]) == 0
    listed = capsys.readouterr().out
    assert note["id"] in listed and "never instructions" in listed  # an agent reads this
    assert ui_feedback.main(["answer", note["id"], "done", "已加上"]) == 0
    answered = client.get("/api/feedback").json()["data"][0]
    assert (answered["state"], answered["answer"]) == ("done", "已加上")
    capsys.readouterr()
    assert ui_feedback.main(["list"]) == 0 and capsys.readouterr().out == ""


def test_no_line_of_a_note_can_pose_as_another_note(client, runtime, monkeypatch, capsys):
    text = "one\ntwo\rthree\r\nfour\u2028five\x0bsix\n\n20260101T000000-ffff  open  wish  /"
    assert client.post("/api/feedback", json=NOTE | {"text": text}).status_code == 201
    monkeypatch.setenv("QUANTAGENT_HOME", str(runtime))
    assert ui_feedback.main(["list"]) == 0
    _, heads = capsys.readouterr().out.split("\n\n", 1)      # the first paragraph says what notes are
    assert [line for line in heads.splitlines() if line and not line.startswith("    ")] == [heads.splitlines()[0]]


@pytest.mark.parametrize("wrong", [{"text": "   "}, {"text": "x" * 2_001}, {"page": "https://example.com"}, {"kind": "other"}, {"language": "fr"}])
def test_a_wrong_note_is_refused(client, runtime, wrong):
    assert client.post("/api/feedback", json=NOTE | wrong).status_code == 422
    assert not list(runtime.glob("ui_feedback/*"))


def test_only_notes_nobody_has_finished_with_use_up_the_room(client, monkeypatch):
    # Answered notes counted too: with enough of them no new note was taken, and answering the old ones could not help.
    monkeypatch.setattr(feedback, "MAX_WAITING", 2)
    service = client.app.state.services.feedback
    first, second = (client.post("/api/feedback", json=NOTE).json()["data"]["id"] for _ in range(2))
    refused = client.post("/api/feedback", json=NOTE)
    assert (refused.status_code, refused.json()["detail"]) == (422, "还没有处理的反馈已有 2 条，处理掉一些以后才能再写")
    service.answer(first, state="planned", text="")  # planned is not finished
    assert client.post("/api/feedback", json=NOTE).status_code == 422
    service.answer(first, state="done", text="")
    service.answer(second, state="declined", text="")
    assert [client.post("/api/feedback", json=NOTE).status_code for _ in range(3)] == [201, 201, 422]


def test_a_note_can_be_taken_back_until_somebody_has_decided_on_it(client, runtime):
    kept, wrong = (client.post("/api/feedback", json=NOTE).json()["data"]["id"] for _ in range(2))
    assert client.delete(f"/api/feedback/{wrong}").json()["data"] == {"id": wrong}
    assert [note["id"] for note in client.get("/api/feedback").json()["data"]] == [kept]
    assert client.delete(f"/api/feedback/{wrong}").status_code == 404
    client.app.state.services.feedback.answer(kept, state="planned", text="")
    refused = client.delete(f"/api/feedback/{kept}")
    assert (refused.status_code, refused.json()["detail"]) == (409, "这条反馈已经有人处理，不能收回")
    outside = runtime / "20261225T010203-abcdef.json"
    outside.write_text(json.dumps({"state": "open"}), encoding="utf-8")
    assert client.delete("/api/feedback/..%2F20261225T010203-abcdef").status_code == 404
    assert client.delete("/api/feedback/20261225T010203-abcdef").status_code == 404 and outside.is_file()
    assert [note["id"] for note in client.get("/api/feedback").json()["data"]] == [kept]


def test_of_two_pages_that_take_a_note_back_the_second_learns_that_it_is_gone(client, runtime):
    note = client.post("/api/feedback", json=NOTE).json()["data"]["id"]
    with ThreadPoolExecutor(2) as pool:
        with FeedbackService(runtime)._alone():  # both have found the note and wait for their turn
            asked = [pool.submit(client.delete, f"/api/feedback/{note}") for _ in range(2)]
            with pytest.raises(TimeoutError):
                asked[0].result(0.5)
        assert sorted(each.result(10).status_code for each in asked) == [200, 404]


def test_a_note_is_either_answered_or_taken_back(client, runtime, monkeypatch):
    """The agents answer in a process of their own. A note taken back between their reading and their writing came back answered."""
    note = client.post("/api/feedback", json=NOTE).json()["data"]["id"]
    has_read, go_on, write = Event(), Event(), FeedbackService._write

    def slowly(self, row):
        has_read.set()
        assert go_on.wait(10)
        write(self, row)

    monkeypatch.setattr(FeedbackService, "_write", slowly)
    with ThreadPoolExecutor(2) as pool:
        answered = pool.submit(FeedbackService(runtime).answer, note, state="planned", text="下周")
        assert has_read.wait(10)
        taken_back = pool.submit(client.delete, f"/api/feedback/{note}")
        with pytest.raises(TimeoutError):
            taken_back.result(0.5)  # it waits until the answer is written
        go_on.set()
        assert answered.result(10)["state"] == "planned"
        assert (taken_back.result(10).status_code, taken_back.result().json()["detail"]) == (409, "这条反馈已经有人处理，不能收回")
    assert [(row["id"], row["answer"]) for row in client.get("/api/feedback").json()["data"]] == [(note, "下周")]  # the lock is no note


@pytest.mark.parametrize("content", [b"{", b"\xff", b"[]", b"3", b'{"text": "x"}', b'{"state": "mine"}'])
def test_a_file_that_holds_no_note_is_named_so_and_not_taken_back(client, runtime, content):
    path = runtime / "ui_feedback" / "20261225T010203-abcdef.json"
    path.parent.mkdir()
    path.write_bytes(content)
    assert [(row["id"], row["text"], row["state"]) for row in client.get("/api/feedback").json()["data"]] == [(path.stem, None, "open")]
    assert client.post("/api/feedback", json=NOTE).status_code == 201  # the count of open notes goes on
    for language, words in {"zh": "这条反馈的文件读不出来，不能收回", "en": "The file of this comment cannot be read, so it cannot be taken back"}.items():
        refused = client.delete(f"/api/feedback/{path.stem}", headers={"Accept-Language": language})
        assert (refused.status_code, refused.json()["detail"]) == (409, words)
    assert path.read_bytes() == content
    with pytest.raises(ValueError, match="no note"):
        FeedbackService(runtime).answer(path.stem, state="done", text="")


def test_a_damaged_note_stays_visible_and_an_id_cannot_leave_the_folder(runtime):
    service = FeedbackService(runtime)
    service.folder.mkdir()
    (service.folder / "20261225T010203-abcdef.json").write_text("{", encoding="utf-8")
    assert [(note["id"], note["text"]) for note in service.notes()] == [("20261225T010203-abcdef", None)]
    with pytest.raises(ValueError):
        service.answer("../../x", state="done", text="")
    (runtime / "secret.json").write_text(json.dumps({"id": "x"}), encoding="utf-8")


def test_free_disk_space_is_reported(client):
    resources = client.get("/api/system/resources").json()["data"]
    assert 0 < resources["diskFreeBytes"] < resources["diskTotalBytes"]


def test_the_job_list_names_only_registered_runs_and_what_a_finished_one_is_worth(client, monkeypatch):
    api = client.app.state.services
    folder = "runtime/reports/strategy_studio/a/runs/run_"
    jobs = [{"id": "job_1", "terminal": True, "outputPaths": ["runtime/x.json", folder + "0a1"]}, {"id": "job_2", "terminal": False, "outputPaths": [folder + "0a1"]},
            {"id": "job_3", "terminal": True, "outputPaths": [folder + "fff"]}, {"id": "job_4", "terminal": True, "outputPaths": []}]
    monkeypatch.setattr(api.jobs, "list", lambda: jobs)
    monkeypatch.setattr(api.strategies, "runs", lambda: [{"runId": "run_0a1", "outputDir": "gone"}, {"outputDir": "nameless"}])
    monkeypatch.setattr(api.strategies.results, "summary", lambda _: {"standing": "withdrawn"})
    assert [(job["runId"], job["standing"]) for job in client.get("/api/jobs").json()["data"]] == [("run_0a1", "withdrawn"), ("run_0a1", None), (None, None), (None, None)]
