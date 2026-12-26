"""Flow tables: complete answers only, dated by when they were public, no figure from after the event."""
from __future__ import annotations

import gzip
import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import flow_tables
from quantagent.data.ashare.datacenter import DatacenterError, fetch_rows
from quantagent.data.ashare.flow_tables import TABLES, normalise, windows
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


class Exchange(Vendor):
    """Also serves Shanghai's own files, as text instead of a workbook."""

    def __init__(self, rows, files):
        super().__init__(rows)
        self.files, self.files_asked = files, []

    def get(self, url, encoding=None):
        day = re.search(r"gk(\d{8})\.xls$", url).group(1)
        self.files_asked.append(day)
        content = self.files.get(day)
        return FetchOutcome(ok=content is not None, endpoint=url, retry_class="OK", text=content and content.encode().decode("latin-1"),
                            error=None if content else "HTTP 403")


def _file(code, balance):
    return f"标的证券代码,标的证券简称,本日融资余额(元),本日融资买入额(元),本日融资偿还额(元),本日融券余量,本日融券卖出量\n{code},某,{balance},7,5,3,1\n"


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


def _a_row_too_many(answer, asked):
    if asked == 3:
        answer["result"]["data"] += _margin(["688999"])
    return answer


def _one_more(answer, asked):
    answer["result"]["count"] += asked == 2
    return answer


@pytest.mark.parametrize(("key", "serve", "says"), [
    (("DATE", "SCODE"), _without_a_row, "9201|返回数据为空|declared"), (("DATE", "SCODE"), _first_page_again, "duplicate"),
    (("DATE", "SCODE"), _a_row_too_many, "declared 5 rows, got 6"), (("SCODE",), _a_row_too_many, "declared 5 rows, got 6"),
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
    assert {"available_at", "source", "source_endpoint", "retrieved_at", "quality_status"} < set(margin) and not [name for name in margin if "repaid" in name]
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


def test_fetching_goes_on_where_it_stopped_and_only_a_complete_period_is_built(script, tmp_path, capsys, monkeypatch):
    period = ("--table", "margin", "--start", "2024-09-30", "--end", "2024-10-09")
    rows = [row for day in ("2024-09-30", "2024-10-08", "2024-10-09") for row in _margin(CODES[:2], day)]
    monkeypatch.setattr(pd, "read_excel", lambda file, **how: pd.read_csv(file, dtype=str))
    monkeypatch.setattr(script, "SHANGHAI_PAUSE", 0)
    first = Exchange([row for row in rows if "10-08" not in row["DATE"]], {})
    assert script.run("fetch", "--allow-network", *period, vendor=first) == 4          # one session failed, the run went on
    assert script.run("build", *period, "--out", str(tmp_path / "v1")) == 4 and not (tmp_path / "v1").exists()
    assert "1 answers are missing, e.g. margin/2024-10-08.json.gz; nothing is built" in capsys.readouterr().out
    second = Exchange(rows, dict.fromkeys(("20240930", "20241008", "20241009"), _file(600519, 1)))
    assert script.run("fetch", "--allow-network", *period, vendor=second) == 0
    assert [asked["filter"] for asked in second.asked] == ["(DATE='2024-10-08')"]
    assert script.run("build", *period, "--out", str(tmp_path / "v1")) == 0
    built = pd.read_parquet(tmp_path / "v1" / "margin.parquet")
    assert len(built) == 6 and built["quality_status"].eq("OK").all() and built["trade_date"].is_monotonic_increasing
    manifest = json.loads((tmp_path / "v1" / "margin_manifest.json").read_text())
    assert manifest["extra"]["answers"] == 3 and manifest["extra"]["unusable_rows"] == 0


@pytest.fixture
def lacking(script, monkeypatch):
    """The vendor has nothing of 2024-09-30; the exchange's files are read as text."""
    monkeypatch.setitem(TABLES, "margin", replace(TABLES["margin"], gaps=("2024-09-30",)))
    monkeypatch.setattr(pd, "read_excel", lambda file, **how: pd.read_csv(file, dtype=str))
    monkeypatch.setattr(script, "SHANGHAI_PAUSE", 0)
    return ("--table", "margin", "--start", "2024-09-27", "--end", "2024-10-08")


def test_a_session_the_vendor_lacks_is_filled_from_the_exchange_and_the_next_session(script, lacking, tmp_path):
    rows = _margin(["000001", "600519"], "2024-09-27") + _margin(["000001", "000002", "600519"], "2024-10-08")
    files = {"20240927": _file(600519, 100), "20240930": _file(600519, 123), "20241008": _file(600519, 100)}
    vendor = Exchange(rows, {**files, "20240930": None})
    assert script.run("fetch", "--allow-network", *lacking, vendor=vendor) == 4 and vendor.files_asked == ["20240930"]   # refused: left alone
    assert script.run("build", *lacking, "--out", str(tmp_path / "v1")) == 4 and not (tmp_path / "v1").exists()
    vendor = Exchange(rows, files)
    assert script.run("fetch", "--allow-network", *lacking, vendor=vendor) == 0
    assert vendor.files_asked == ["20240930", "20240927", "20241008"] and not vendor.asked                 # the rest was there
    assert script.run("build", *lacking, "--out", str(tmp_path / "v1")) == 0
    built = pd.read_parquet(tmp_path / "v1" / "margin.parquet")
    day = built[built["trade_date"] == "2024-09-30"].set_index("symbol")
    assert list(day.index) == ["600519.SH", "000001.SZ"]                         # 000002.SZ was put on the list later
    assert day.loc["600519.SH", ["loan_balance", "loan_purchases", "short_sales_shares", "source"]].tolist() == [123, 7, 1, "sse.com.cn"]
    assert day.loc["000001.SZ", "loan_balance"] == 100 - 1 + 2 and day.loc["000001.SZ", "source"] == "derived"
    assert day.loc["000001.SZ", ["loan_purchases", "loan_repayments", "short_balance_shares"]].isna().all()
    assert day["available_at"].eq(pd.Timestamp("2024-10-08 09:00")).all() and day["quality_status"].eq("OK").all()
    assert json.loads((tmp_path / "v1" / "margin_manifest.json").read_text())["extra"]["sessions_the_vendor_lacks"] == ["2024-09-30"]


def test_a_page_that_is_no_margin_file_is_refused(lacking):
    with pytest.raises(DatacenterError, match="columns"):
        flow_tables.shanghai_rows("a,b\n1,2\n".encode())
    assert flow_tables.shanghai_rows(_file(510050, 9).encode())["symbol"].tolist() == ["510050.SH"]


def test_the_sessions_to_compare_are_drawn_once_for_all(script):
    days = pd.bdate_range("2012-01-04", "2025-08-29")
    fill, compare = script.shanghai_days(days, "2012-01-04", "2025-08-29")
    assert len(fill) == 12 and len(compare) == 20 and compare == script.shanghai_days(days, "2012-01-04", "2025-08-29")[1]
    assert not set(fill) & set(compare) and compare[0].year < 2015 and compare[-1].year > 2021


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
    assert script.run("fetch", "--allow-network", *period, vendor=Exchange(_margin(CODES[:1]), {})) == 4       # only the exchange's file is lacking
    (tmp_path / "v1").mkdir()
    with pytest.raises(SystemExit) as refused:
        script.run("build", *period, "--out", str(tmp_path / "v1"))
    assert refused.value.code == 2
    (path,) = (tmp_path / "raw/margin").glob("*.json.gz")
    answer = path.read_bytes()
    path.write_bytes(gzip.compress(json.dumps({**json.loads(gzip.decompress(answer)), "rows": []}).encode()))
    with pytest.raises(SystemExit, match="an answer without rows"):
        script.run("build", *period, "--out", str(tmp_path / "v2"))
    path.write_bytes(answer)
    monkeypatch.delitem(TABLES["margin"].columns, "RQCHL")
    with pytest.raises(SystemExit, match="answers another question"):
        script.run("build", *period, "--out", str(tmp_path / "v3"))


def test_a_check_says_which_tables_and_panels_it_was_made_with(script, tmp_path, monkeypatch):
    out, data = tmp_path / "v1", tmp_path / "data"
    out.mkdir()
    (data / "u0").mkdir(parents=True)
    pd.DataFrame({"symbol": ["600000.SH"], "delisting_date": [pd.NaT]}).to_parquet(data / "u0/security_master.parquet")
    for name in TABLES:
        pd.DataFrame({"symbol": ["600000.SH"], "quality_status": ["OK"]}).to_parquet(out / f"{name}.parquet")
    for gate in ("margin_complete", "same_as_exchange", "same_prices", "delisted_present"):
        monkeypatch.setattr(script.flow_checks, gate, lambda *args: {"passed": True})
    monkeypatch.setattr(script, "panel_rows", lambda *args: pd.DataFrame())
    monkeypatch.setattr(script, "panel_hashes", lambda data: {"panel from 2016-01-04": "its sha256"})
    assert script.check(out, data, tmp_path / "raw", SESSIONS, "2024-09-30", "2024-10-09") == 0
    said = json.loads((out / "checks.json").read_text())
    assert said["passed"] and said["panels"] == {"panel from 2016-01-04": "its sha256"}
    assert said["tables"] == {name: script.hash_file(out / f"{name}.parquet") for name in TABLES}


def test_an_answer_comes_from_the_host_that_was_asked_and_has_a_limit(script, monkeypatch):
    asked = {}
    monkeypatch.setattr(script, "HttpClient", lambda **how: asked.update(how) or Vendor([], lambda answer, n: {"message": "refused", "result": None}))
    assert script.fetch_all(["holders"], pd.bdate_range("2024-09-02", "2024-10-31"), "2024-09-02", "2024-09-30", Path("/nowhere")) == 4
    assert asked["follow_redirects"] is False and asked["max_bytes"] == 8 << 20
