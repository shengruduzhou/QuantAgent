"""Flow tables: complete answers only, dated by when they were public, no figure from after the event."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import flow_tables
from quantagent.data.ashare.datacenter import DatacenterError, fetch_rows
from quantagent.data.ashare.flow_tables import PROVENANCE, TABLES, normalise, windows
from quantagent.data.ashare.http import FetchOutcome

SESSIONS = pd.DatetimeIndex(["2024-09-27", "2024-09-30", "2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11"])


class Vendor:
    """Serves ``rows`` as the datacenter does: filtered, sorted, in pages of two."""

    def __init__(self, rows, serve=lambda answer, asked: answer):
        self.rows, self.serve, self.asked = rows, serve, []

    def get_json(self, url, params=None):
        self.asked.append(params)
        rows = self.rows
        for name, relation, value in re.findall(r"\((\w+)(>=|<=|>|=)[\"']([^\"']*)[\"']\)", params["filter"]):
            kept = {">=": lambda v: v[:10] >= value, "<=": lambda v: v[:10] <= value, ">": lambda v: v > value,
                    "=": lambda v: v[:10] == value}[relation]
            rows = [row for row in rows if kept(str(row.get(name, value)))]
        rows = sorted(rows, key=lambda row: [str(row[name]) for name in params["sortColumns"].split(",")])
        first = 2 * (int(params["pageNumber"]) - 1)
        page = [{name: row.get(name) for name in params["columns"].split(",")} for row in rows[first:first + 2]]
        answer = {"code": 0, "result": {"count": len(rows), "pages": -(-len(rows) // 2), "data": page}} if rows else {
            "code": 9201, "message": "返回数据为空", "result": None}
        return FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload=self.serve(answer, len(self.asked)))


def _margin(codes, day="2024-09-30"):
    return [{"SCODE": code, "DATE": f"{day} 00:00:00", "RZYE": 100.0, "RZMRE": 1.0, "RZCHE": 2.0, "RQYE": 0.0,
             "RQYL": 0.0, "RQMCL": 0.0, "RQCHL": 0.0} for code in codes]


CODES = ["000001", "000002", "300750", "600519", "688981"]


@pytest.mark.parametrize("key", [("SCODE",), ("DATE", "SCODE")])
def test_an_answer_of_several_pages_is_put_together(key):
    vendor = Vendor(_margin(CODES) + _margin(["000004"], "2024-10-08"))
    rows = fetch_rows(vendor, "R", TABLES["margin"].columns, "(DATE='2024-09-30')", key)
    assert [row["SCODE"] for row in rows] == CODES and len(vendor.asked) == 3
    pages = [int(asked["pageNumber"]) for asked in vendor.asked]
    assert pages == ([1, 1, 1] if len(key) == 1 else [1, 2, 3])           # no late page of a large table


def _without_a_row(answer, asked):
    answer["result"]["data"] = answer["result"]["data"][:1 if asked == 2 else 2]
    return answer


def _first_page_again(answer, asked):
    if asked == 2:
        answer["result"]["data"] = _margin(CODES[:2])
    return answer


def _one_more(answer, asked):
    answer["result"]["count"] += asked == 2
    return answer


@pytest.mark.parametrize(("key", "serve", "says"), [
    (("DATE", "SCODE"), _without_a_row, "9201|返回数据为空|declared"), (("DATE", "SCODE"), _first_page_again, "duplicate"),
    (("SCODE",), _first_page_again, "declared"), (("DATE", "SCODE"), _one_more, "declared 5 rows, now 6"),
    (("SCODE",), _one_more, "declared 5 rows, now 6"),
    (("SCODE",), lambda answer, asked: {"code": 9201, "result": None, "message": "busy"} if asked == 2 else answer, "busy"),
    (("SCODE",), lambda answer, asked: {"result": {"count": 5, "pages": 3, "data": []}}, "got 0")])
def test_an_incomplete_answer_is_refused(key, serve, says):
    with pytest.raises(DatacenterError, match=says):
        fetch_rows(Vendor(_margin(CODES), serve), "R", TABLES["margin"].columns, "(DATE='2024-09-30')", key)


def test_an_empty_month_is_an_answer_but_an_empty_session_or_another_error_is_not():
    assert flow_tables.fetch(Vendor([]), TABLES["holders"], "2001-02-01", "2001-02-28") == []
    with pytest.raises(DatacenterError, match="返回数据为空"):
        flow_tables.fetch(Vendor([]), TABLES["margin"], "2024-09-30", "2024-09-30")
    busy = Vendor([], lambda answer, asked: {"code": 9501, "message": "服务器繁忙", "result": None})
    with pytest.raises(DatacenterError, match="服务器繁忙"):
        flow_tables.fetch(busy, TABLES["holders"], "2001-02-01", "2001-02-28")


def test_nothing_that_happened_after_an_event_is_ever_requested():
    after_the_event = re.compile(r"D\d+_|\dDAYS|RISE|INDEX_CLOSE|NEWEST|REAL_PRICE|QUOTES|EXPLAIN$|3DAY")
    for name, table in TABLES.items():
        asked = {*table.columns, *table.key, table.date}
        assert not [column for column in asked if after_the_event.search(column)], name
        assert asked == set(table.columns), f"{name}: a key that is not stored cannot be checked"


def test_the_windows_cover_the_period_once_and_a_part_of_the_sessions_spans_it():
    asked = windows(TABLES["margin"], SESSIONS, "2024-09-28", "2024-10-31")
    assert sorted(day for day, _ in asked) == [f"{day.date()}" for day in SESSIONS[1:]] and all(a == b for a, b in asked)
    sessions = pd.bdate_range("2024-01-01", periods=50)
    first = [day for day, _ in windows(TABLES["margin"], sessions, "2024-01-01", "2024-12-31")[:10]]
    assert first == [f"{day.date()}" for day in sessions[::5]]
    half_year_end = pd.DatetimeIndex(["2020-06-29", "2020-06-30", "2020-07-01"])
    assert [day for day, _ in windows(TABLES["margin"], half_year_end, "2020-06-01", "2020-07-31")] == ["2020-06-29", "2020-07-01"]
    assert windows(TABLES["holders"], SESSIONS, "2024-01-15", "2024-03-10") == [
        ("2024-01-15", "2024-01-31"), ("2024-02-01", "2024-02-29"), ("2024-03-01", "2024-03-10")]


def test_a_row_is_dated_by_when_it_was_public():
    margin = normalise(TABLES["margin"], _margin(["000001"], "2024-09-30") + _margin(["600519"], "2024-10-11"), SESSIONS, "now")
    assert margin["available_at"].tolist() == [pd.Timestamp("2024-10-08 09:00"), pd.NaT]       # the holiday lies between
    assert margin["quality_status"].tolist() == ["OK", "UNUSABLE"]                              # its next session is unknown
    assert set(PROVENANCE) < set(margin) and not [name for name in margin if "repaid" in name]
    notice = {"SECURITY_CODE": "600519", "NOTICE_DATE": "2024-10-05 00:00:00", "START_DATE": "2024-09-02", "END_DATE": "2024-09-27",
              "HOLDER_NAME": "a fund", "DIRECTION": "减持", "CHANGE_NUM": 12.5, "CHANGE_FREE_RATIO": 1.0, "HOLD_RATIO": 5.0,
              "MARKET": "二级市场", "EITIME": "2024-10-04 18:00:00"}
    holders = normalise(TABLES["holders"], [notice], SESSIONS, "now")
    assert holders["available_at"].tolist() == [pd.Timestamp("2024-10-05 21:00")]     # not the day of the trades
    assert holders["shares"].tolist() == [125_000.0] and holders["symbol"].tolist() == ["600519.SH"]


@pytest.mark.parametrize(("change", "good"), [
    ({}, True), ({"DEAL_VOLUME": 100.0}, False), ({"DEAL_AMT": None}, False), ({"DEAL_AMT": 0.0, "DEAL_VOLUME": 0.0}, False),
    ({"SECURITY_CODE": "x"}, False)])
def test_a_block_trade_whose_numbers_do_not_fit_is_not_used(change, good):
    trade = {"SECURITY_CODE": "301275", "TRADE_DATE": "2024-09-30", "DAILY_RANK": 1, "DEAL_PRICE": 37.97, "DEAL_VOLUME": 100_000,
             "DEAL_AMT": 3_797_000, "CLOSE_PRICE": 38.35, "BUYER_NAME": "机构专用", "SELLER_NAME": "a seat"}
    row = normalise(TABLES["block_trades"], [{**trade, **change}], SESSIONS, "now").iloc[0]
    assert (row["quality_status"] == "OK") is good
    assert row["available_at"] == pd.Timestamp("2024-09-30 21:00")


@pytest.mark.parametrize(("name", "change"), [
    ("margin", {"RZYE": None}), ("margin", {"RZYE": -1.0}), ("holders", {"DIRECTION": "?"}), ("holders", {"CHANGE_NUM": None})])
def test_a_row_without_its_main_number_is_kept_but_not_used(name, change):
    base = {"margin": _margin(["000001"])[0], "holders": {
        "SECURITY_CODE": "600519", "NOTICE_DATE": "2024-10-05", "DIRECTION": "增持", "CHANGE_NUM": 1.0}}[name]
    assert normalise(TABLES[name], [base], SESSIONS, "now")["quality_status"].tolist() == ["OK"]
    assert normalise(TABLES[name], [{**base, **change}], SESSIONS, "now")["quality_status"].tolist() == ["UNUSABLE"]


@pytest.fixture
def script(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "u0_flow_tables.py"
    spec = importlib.util.spec_from_file_location("u0_flow_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    days = SESSIONS.append(pd.DatetimeIndex(["2025-12-31"]))
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")

    def run(*words, vendor=None):
        monkeypatch.setattr(module, "HttpClient", lambda **how: vendor)
        monkeypatch.setattr(sys, "argv", ["u0_flow_tables.py", *words, "--raw", str(tmp_path / "raw"),
                                          "--calendar", str(tmp_path / "calendar.parquet")])
        return module.main()
    module.run = run
    return module


def test_fetching_goes_on_where_it_stopped_and_only_a_complete_period_is_built(script, tmp_path, capsys):
    period = ("--table", "margin", "--start", "2024-09-30", "--end", "2024-10-09")
    rows = [row for day in ("2024-09-30", "2024-10-08", "2024-10-09") for row in _margin(CODES[:2], day)]
    first = Vendor([row for row in rows if "10-08" not in row["DATE"]])
    assert script.run("fetch", "--allow-network", *period, vendor=first) == 4          # one session failed, the run went on
    assert script.run("build", *period, "--out", str(tmp_path / "v1")) == 4 and not (tmp_path / "v1").exists()
    assert "1 answers are missing, e.g. margin/2024-10-08.json.gz; nothing is built" in capsys.readouterr().out
    second = Vendor(rows)
    assert script.run("fetch", "--allow-network", *period, vendor=second) == 0
    assert [asked["filter"] for asked in second.asked] == ["(DATE='2024-10-08')"]
    assert script.run("build", *period, "--out", str(tmp_path / "v1")) == 0
    built = pd.read_parquet(tmp_path / "v1" / "margin.parquet")
    assert len(built) == 6 and built["quality_status"].eq("OK").all() and built["trade_date"].is_monotonic_increasing
    manifest = json.loads((tmp_path / "v1" / "margin_manifest.json").read_text())
    assert manifest["extra"]["answers"] == 3 and manifest["extra"]["unusable_rows"] == 0


def test_a_host_that_refuses_is_left_alone(script):
    vendor = Vendor([], lambda answer, asked: {"message": "refused", "result": None})
    assert script.run("fetch", "--allow-network", "--table", "margin", "--start", "2024-09-27", "--end", "2024-10-11", vendor=vendor) == 4
    assert len(vendor.asked) == script.MAX_FAILURES == 3


@pytest.mark.parametrize("words", [
    ("fetch", "--start", "2024-09-30", "--end", "2024-10-09"),                                  # no network allowed
    ("fetch", "--allow-network", "--start", "2024-09-30", "--end", "2025-09-01"),               # reaches the quarantined window
    ("build", "--start", "2024-09-30", "--end", "2024-10-09")])                                 # nowhere to write
def test_what_the_script_refuses(script, words):
    with pytest.raises(SystemExit) as refused:
        script.run(*words, vendor=Vendor([]))
    assert refused.value.code == 2


def test_a_built_folder_and_an_answer_to_another_question_are_refused(script, tmp_path, monkeypatch):
    period = ("--table", "margin", "--start", "2024-09-30", "--end", "2024-09-30")
    assert script.run("fetch", "--allow-network", *period, vendor=Vendor(_margin(CODES[:1]))) == 0
    (tmp_path / "v1").mkdir()
    with pytest.raises(SystemExit) as refused:
        script.run("build", *period, "--out", str(tmp_path / "v1"))
    assert refused.value.code == 2
    monkeypatch.delitem(TABLES["margin"].columns, "RQCHL")
    with pytest.raises(SystemExit, match="answers another question"):
        script.run("build", *period, "--out", str(tmp_path / "v2"))
