"""Flow tables: complete answers only, dated by when they were public, no figure from after the event."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from quantagent.data.ashare import flow_tables
from quantagent.data.ashare.datacenter import DatacenterError, fetch_rows
from quantagent.data.ashare.flow_tables import TABLES, normalise, windows
from quantagent.data.ashare.http import FetchOutcome

SESSIONS = pd.DatetimeIndex(["2024-09-27", "2024-09-30", "2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11"])


class Vendor:
    """Serves ``rows`` as the datacenter does: filtered, sorted, in pages of two."""
    page = 2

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
        first = self.page * (int(params["pageNumber"]) - 1)
        page = [{name: row.get(name) for name in params["columns"].split(",")} for row in rows[first:first + self.page]]
        answer = {"code": 0, "result": {"count": len(rows), "pages": -(-len(rows) // self.page), "data": page}} if rows else {
            "code": 9201, "message": "返回数据为空", "result": None}
        return FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload=self.serve(answer, len(self.asked)))


def _silent(error="ReadTimeout: Read timed out. (read timeout=75)", klass="TRANSIENT", text=None):
    return lambda url: FetchOutcome(ok=False, endpoint=url, retry_class=klass, error=error, text=text)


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
    module.as_written = module.AGAIN_AFTER
    monkeypatch.setattr(module, "AGAIN_AFTER", (0, 0, 0))
    monkeypatch.setattr(module, "HOST_LOCK", tmp_path / "host.lock")
    days = SESSIONS.append(pd.DatetimeIndex(["2025-12-31", "2026-02-27"]))
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")

    def run(*words, vendor=None):
        monkeypatch.setattr(module, "HttpClient", lambda **how: vendor)
        monkeypatch.setattr(sys, "argv", ["u0_flow_tables.py", *words, *(() if "--raw" in words else ("--raw", str(tmp_path / "raw"))),
                                          "--calendar", str(tmp_path / "calendar.parquet")])
        return module.main()
    module.run = run
    return module


def test_fetching_goes_on_where_it_stopped_and_only_a_complete_period_is_built(script, tmp_path, capsys, monkeypatch):
    period = ("--table", "margin", "--start", "2024-09-30", "--end", "2024-10-09")
    rows = [row for day in ("2024-09-30", "2024-10-08", "2024-10-09") for row in _margin(CODES[2:4], day)]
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
    assert script.run("fetch", "--allow-network", *period, vendor=Exchange(_margin(CODES[2:4]), {})) == 4       # only the exchange's file is lacking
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
    assert script.fetch_all(["holders"], {"holders": [("2024-09-02", "2024-09-30")]}, Path("/nowhere"), [], script.Vendor()) == 4
    assert asked["follow_redirects"] is False and asked["max_bytes"] == 8 << 20


@pytest.fixture
def closed(script, monkeypatch, tmp_path):
    """Everything from 2024-10-09 is quarantined; what the access log is given is kept here."""
    window, log = SimpleNamespace(start=pd.Timestamp("2024-10-09"), end=pd.Timestamp("2027-12-31"), reason="a holdout", evidence="a file"), []
    monkeypatch.setattr(script, "check_window", lambda start, end: window if pd.Timestamp(end) >= window.start else None)
    def written_down(window, reason, start, end, *, log_path, trust_class):
        assert log_path.is_absolute() and log_path.parent.is_dir()                   # never the project's log of evaluations
        log.append((reason, start, end, trust_class, log_path.relative_to(tmp_path).as_posix()))
        return {"reason": reason}
    monkeypatch.setattr(script, "log_access", written_down)
    return log


PERIOD = ("--table", "holders", "--start", "2024-09-30", "--end", "2024-10-09")


@pytest.mark.parametrize("more", [(), ("--allow-quarantined", ""), ("--allow-quarantined", "  ")])
@pytest.mark.parametrize(("what", "words"), [("fetch", PERIOD), ("build", PERIOD), ("check", PERIOD), ("again", PERIOD), ("evening", ("--day", "2024-10-09")), ("margin", ("--day", "2024-10-10")),
                                             ("evening", ("--day", "2025-12-31"))])      # the last one looks back from behind the edge
def test_a_quarantined_window_stays_shut_without_a_reason(script, closed, tmp_path, monkeypatch, what, words, more, capsys):
    days = pd.bdate_range("2024-09-02", "2024-10-31").append(pd.DatetimeIndex(["2025-12-31", "2026-02-27"]))
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    if words[-1] == "2025-12-31":                                                        # a window that ended the day before the session
        monkeypatch.setattr(script, "check_window", lambda start, end, shut=script.check_window("2024-10-09", "2024-10-09"):
                            shut if pd.Timestamp(start) <= pd.Timestamp("2025-12-30") else None)
    vendor = Vendor([])
    with pytest.raises(SystemExit) as refused:
        script.run(what, "--allow-network", *words, *more, "--out", str(tmp_path / "out"), vendor=vendor)
    assert refused.value.code == 2 and not vendor.asked and not closed and not (tmp_path / "raw").exists() and not (tmp_path / "out").exists()
    assert "QUARANTINE VIOLATION" in capsys.readouterr().err


@pytest.mark.parametrize("what", ["fetch", "again", "evening", "margin"])
def test_the_access_is_written_down_before_the_first_question(script, closed, tmp_path, what):
    days = pd.bdate_range("2024-09-02", "2024-10-31").append(pd.DatetimeIndex(["2025-12-31", "2026-02-27"]))
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    script.store(script.answer_path(tmp_path / "raw", "holders", ("2024-09-30", "2024-09-30")), [_notice("2024-09-30")], "holders")
    script.store(script.answer_path(tmp_path / "raw", "holders", ("2024-10-01", "2024-10-09")), [_notice("2024-10-08")], "holders")
    seen = []

    class Watching(Vendor):
        def get_json(self, url, params=None):
            seen.append(len(closed))
            return super().get_json(url, params)
    words = ("--day", "2024-10-10") if what == "margin" else ("--day", "2024-10-09", "--table", "holders") if what == "evening" else PERIOD if what == "again" else ("--table", "holders", "--start", "2024-09-30", "--end", "2024-11-01")
    script.run(what, "--allow-network", *words, "--allow-quarantined", "inputs", "--out", str(tmp_path / "out"), vendor=Watching([] if what == "margin" else [_notice("2024-10-08")]))
    assert seen and set(seen) == {1} and closed[0][4] == ("raw/access_log.jsonl" if what == "fetch" else "out/access_log.jsonl")


def test_the_record_lies_beside_the_answers_and_not_in_the_projects_log(script, tmp_path, monkeypatch):
    window = SimpleNamespace(start=pd.Timestamp("2024-10-09"), end=pd.Timestamp("2027-12-31"), reason="a holdout", evidence="a file")
    monkeypatch.setattr(script, "check_window", lambda start, end: window)
    vendor = Vendor([_notice("2024-10-08")])
    assert script.run("fetch", "--allow-network", *PERIOD, "--allow-quarantined", "inputs", vendor=vendor) == 0      # a write into the repository fails the test
    (line,) = (tmp_path / "raw/access_log.jsonl").read_text().splitlines()
    assert json.loads(line)["reason"] == "inputs" and json.loads(line)["requested_window"] == ["2024-09-30", "2024-10-09"]


@pytest.mark.parametrize("what", ["evening", "margin"])
def test_the_record_is_there_when_the_first_question_of_an_evening_is_asked(script, tmp_path, monkeypatch, what):
    """Asked of the file itself, at every question."""
    window = SimpleNamespace(start=pd.Timestamp("2024-10-09"), end=pd.Timestamp("2027-12-31"), reason="a holdout", evidence="a file")
    monkeypatch.setattr(script, "check_window", lambda start, end: window)
    (tmp_path / "raw").mkdir()
    found = []

    class Watching(Vendor):
        def get_json(self, url, params=None):
            found.append([json.loads(line)["reason"] for line in (tmp_path / "out/access_log.jsonl").read_text().splitlines()])
            return super().get_json(url, params)
    script.run(what, "--allow-network", "--day", "2024-10-10", "--out", str(tmp_path / "out"), "--allow-quarantined", "inputs", vendor=Watching([]))
    assert found and all(one == ["inputs"] for one in found)


def test_lock_answers_and_calendar_are_one_for_every_checkout(tmp_path, monkeypatch):
    """Of the checkout that holds the data and of a worktree of it: both are beside the tables of the first."""
    main, tree = tmp_path / "main", tmp_path / "tree"
    (main / ".git/worktrees/tree").mkdir(parents=True)
    places = set()
    for repo in (main, tree):
        (repo / "scripts").mkdir(parents=True)
        source = Path(__file__).resolve().parents[2] / "scripts/u0_flow_tables.py"
        (repo / "scripts/u0_flow_tables.py").write_bytes(source.read_bytes())
        if repo == tree:
            (tree / ".git").write_text(f"gitdir: {main}/.git/worktrees/tree\n")
        monkeypatch.setattr(sys, "path", list(sys.path))
        spec = importlib.util.spec_from_file_location("u0_flow_tables_somewhere", repo / "scripts/u0_flow_tables.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        places.add((module.HOST_LOCK, module.PRESENT, module.CALENDAR))
    flows = main / "runtime/data/u0/flows"
    assert places == {(flows / ".datacenter-web.eastmoney.com.lock", flows / "_raw_present", main / "runtime/data/u0/pit/trading_calendar.parquet")}


def _notice(day, code="600519", **more):
    return {**dict.fromkeys(TABLES["holders"].columns), "SECURITY_CODE": code, "NOTICE_DATE": f"{day} 00:00:00", "HOLDER_NAME": "a fund",
            "DIRECTION": "减持", "CHANGE_NUM": 1.0, **more}


def test_with_a_reason_it_is_fetched_and_built_and_the_access_is_written_down(script, closed, tmp_path):
    vendor = Vendor([_notice("2024-09-30"), _notice("2024-10-08"), _notice("2024-10-10")])
    with pytest.raises(SystemExit):
        script.run("fetch", *PERIOD, "--allow-quarantined", "inputs", vendor=vendor)         # the network is another question
    assert not closed
    assert script.run("fetch", "--allow-network", *PERIOD, "--allow-quarantined", " inputs ", vendor=vendor) == 0
    assert closed == [("inputs", "2024-09-30", "2024-10-09", "input_collection_no_evaluation", "raw/access_log.jsonl")]
    assert script.run("build", *PERIOD, "--allow-quarantined", "inputs", "--out", str(tmp_path / "v1")) == 0 and [one[4] for one in closed] == ["raw/access_log.jsonl", "v1/access_log.jsonl"]
    assert len(pd.read_parquet(tmp_path / "v1/holders.parquet")) == 2
    assert json.loads((tmp_path / "v1/holders_manifest.json").read_text())["extra"]["quarantine_access"] == {"reason": "inputs"}
    clean = ("--table", "holders", "--start", "2024-09-30", "--end", "2024-10-08")
    assert script.run("fetch", "--allow-network", *clean, "--allow-quarantined", "inputs", vendor=vendor) == 0 and len(closed) == 2
    assert script.run("build", *clean, "--out", str(tmp_path / "v2")) == 0
    assert "quarantine_access" not in json.loads((tmp_path / "v2/holders_manifest.json").read_text())["extra"]


def test_a_check_inside_a_quarantined_window_takes_its_prices_from_the_named_table(script, closed, tmp_path, monkeypatch):
    out, data, panel = tmp_path / "v1", tmp_path / "data", tmp_path / "days.parquet"
    out.mkdir()
    (data / "u0").mkdir(parents=True)
    pd.DataFrame({"symbol": ["600000.SH"], "delisting_date": [pd.NaT]}).to_parquet(data / "u0/security_master.parquet")
    for name in TABLES:
        pd.DataFrame({"symbol": ["600000.SH"], "quality_status": ["OK"]}).to_parquet(out / f"{name}.parquet")
    pd.DataFrame({"symbol": ["600000.SH", "600000.SH", "510050.SH"], "trade_date": pd.to_datetime(["2024-10-09", "2024-10-10", "2024-10-09"]),
                  "close": 1.0, "amount": 2.0}).to_parquet(panel)
    seen = []
    for gate in ("margin_complete", "same_as_exchange", "delisted_present"):
        monkeypatch.setattr(script.flow_checks, gate, lambda *args: {"passed": True})
    monkeypatch.setattr(script.flow_checks, "same_prices", lambda table, rows: seen.append(rows) or {"passed": True})
    monkeypatch.setattr(script, "panel_rows", lambda *args: pytest.fail("the certified panels are not read in there"))
    period = ("--start", "2024-09-30", "--end", "2024-10-09", "--allow-quarantined", "inputs", "--out", str(out), "--data", str(data))
    with pytest.raises(SystemExit) as refused:
        script.run("check", *period)
    assert refused.value.code == 2 and not closed
    assert script.run("check", *period, "--panel", str(panel)) == 0
    assert all(rows[["symbol", "trade_date"]].astype(str).values.tolist() == [["600000.SH", "2024-10-09"]] for rows in seen) and seen
    said = json.loads((out / "checks.json").read_text())
    assert said["panels"] == {str(panel): script.hash_file(panel)} and said["quarantine_access"] == {"reason": "inputs"}
    with pytest.raises(SystemExit, match="twice"):
        script.run("check", *period, "--panel", str(panel), "--panel", str(panel))


@pytest.mark.parametrize(("error", "asked"), [("HTTP 302", 1), ("HTTP 401", 1), ("HTTP 403", 1), ("HTTP 429", 1), ("HTTP 501", 1), ("HTTP 555", 1), ("HTTP 500", 4), ("ConnectTimeout", 4)])
def test_a_refusal_ends_the_run_at_once_and_no_answer_at_the_fourth(script, error, asked):
    class Refusing(Vendor):
        def get_json(self, url, params=None):
            self.asked.append(params)
            return FetchOutcome(ok=False, endpoint=url, retry_class="TRANSIENT", error=error)
    vendor = Refusing([])
    assert script.run("fetch", "--allow-network", "--table", "margin", "--start", "2024-09-27", "--end", "2024-10-11", vendor=vendor) == 4
    assert len(vendor.asked) == asked


def test_the_vendor_is_asked_at_most_once_a_second_and_once(script, monkeypatch):
    how = {}
    monkeypatch.setattr(script, "HttpClient", lambda **words: how.update(words))
    monkeypatch.setitem(script.http.HOST_MIN_INTERVAL, "datacenter-web.eastmoney.com", 0.8)
    script.Vendor()
    assert script.http.HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] == 1.0 and how["max_attempts"] == 1


def test_asked_again_the_rows_that_came_went_or_changed_are_counted(script, tmp_path):
    period = ("--table", "holders", "--start", "2024-09-01", "--end", "2024-10-31")
    then = [_notice("2024-09-27", "600000"), _notice("2024-09-27", "600519"), _notice("2024-10-08", "000001", HOLD_RATIO=5.0)]
    assert script.run("fetch", "--allow-network", *period, vendor=Vendor(then)) == 0
    now = [then[0], {**then[2], "HOLD_RATIO": 4.0}, _notice("2024-10-09", "000002"), _notice("2024-10-10", "000002")]
    held = {path: path.read_bytes() for path in (tmp_path / "raw").rglob("*.gz")}
    with pytest.raises(SystemExit) as refused:
        script.run("again", "--allow-network", *period, "--out", str(tmp_path / "raw"), vendor=Vendor(now))
    assert refused.value.code == 2
    assert script.run("again", "--allow-network", *period, "--out", str(tmp_path / "later"), vendor=Vendor(now)) == 0
    said = json.loads(next((tmp_path / "later").glob("differences_*.json")).read_text())["holders"]
    assert {name: said[name] for name in ("answers", "rows then", "rows now", "added", "removed", "changed")} == {
        "answers": 2, "rows then": 3, "rows now": 4, "added": 2, "removed": 1, "changed": 1}
    assert said["changed by column"] == {"HOLD_RATIO": 1} and {"HOLD_RATIO": [5.0, 4.0]}.items() <= said["examples"][-1].items()
    assert held == {path: path.read_bytes() for path in (tmp_path / "raw").rglob("*.gz")}
    with pytest.raises(SystemExit) as refused:                                       # those answers are there: it would compare them once more
        script.run("again", "--allow-network", *period, "--out", str(tmp_path / "later"), vendor=Vendor(then))
    assert refused.value.code == 2


def test_of_margin_the_same_twenty_sessions_are_asked_again(script, monkeypatch, tmp_path):
    days = [f"{day.date()}" for day in pd.bdate_range("2024-01-01", periods=50)]
    for day in days:
        script.store(script.answer_path(tmp_path / "raw", "margin", (day, day)), _margin(CODES[2:4], day), "margin")
    vendor = Vendor([row for day in days for row in _margin(CODES[2:4], day)])
    monkeypatch.setattr(script, "HttpClient", lambda **how: vendor)
    (tmp_path / "later").mkdir()
    assert script.again(["margin"], "2024-01-05", "2024-12-31", tmp_path / "raw", tmp_path / "later", script.Vendor()) == 0
    asked = [re.search(r"'([\d-]+)'", one["filter"]).group(1) for one in vendor.asked]
    assert len(asked) == 20 == len(set(asked)) and min(asked) >= "2024-01-05" and set(asked) <= set(days)


DAYS = pd.bdate_range("2024-07-01", "2024-11-29")                                     # every weekday is a session here
LAST = "2024-10-11"                                                                   # a Friday
TWENTY = [*(f"{600000 + n}" for n in range(20)), *(f"{n:06d}" for n in range(1, 21))]
MANY = [*(f"{600000 + n}" for n in range(160)), *(f"{n:06d}" for n in range(1, 161))]      # of margin: three rows are less than 2 %


def _before(day, n=1):
    return f"{DAYS[DAYS.get_loc(pd.Timestamp(day)) - n].date()}"


def _believed(day):
    """What the reason adds for a small session of which both exchanges have rows: from the fifth session after it on."""
    return f" (believed when a reading from {DAYS[DAYS.get_loc(pd.Timestamp(day)) + 5].date()} on still has the same)"


def _evening_rows(name, day, codes=TWENTY, **more):
    table = TABLES[name]
    return [{**dict.fromkeys(table.columns), **dict(zip(table.key, ["1"] * len(table.key))), next(iter(table.columns)): code, table.date: f"{day} 00:00:00",
             **({"EITIME": f"{day} 18:00:00"} if name == "holders" else {}), **more} for code in codes]


def _all_rows(until=LAST):
    """What the vendor holds on the evening of ``until``: margin to the session before."""
    days = [f"{day.date()}" for day in DAYS if f"{day.date()}" <= until]
    return {name: [row for day in (days[:-1] if name == "margin" else days) for row in _evening_rows(name, day, MANY if name == "margin" else TWENTY)] for name in TABLES}


@pytest.fixture
def tonight(script, tmp_path, monkeypatch):
    pd.DataFrame({"trade_date": DAYS.append(pd.DatetimeIndex(["2025-12-31", "2026-02-27"])), "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    stored = _before(LAST, 2)                                                           # the last session that was collected before the first evening
    script.store(script.answer_path(tmp_path / "raw", "margin", (stored, stored)), _evening_rows("margin", stored, MANY), "margin")

    def run(rows, at, day=LAST, what="evening", serve=lambda answer, asked: answer, words=(), takes=0, instead=lambda question: None):
        """One call at the hour ``at``; an answer comes ``takes`` seconds after its question; ``instead``: what comes to a question in place of the answer."""
        tables = {TABLES[name].report: found for name, found in rows.items()}

        class Tonight(Vendor):
            page = 500

            def get_json(self, url, params=None):
                if (other := instead(params)) is not None:
                    self.asked.append(params)
                    return other(url)
                self.rows = tables[params["reportName"]]
                answer = super().get_json(url, params)
                later = script.china_now() + pd.Timedelta(seconds=takes)
                monkeypatch.setattr(script, "china_now", lambda: later)
                return answer
        vendor, now = Tonight([], serve), pd.Timestamp(at, tz="Asia/Shanghai")
        monkeypatch.setattr(script, "china_now", lambda: now)
        code = script.run(what, "--allow-network", "--day", day, "--out", str(tmp_path / "out"), *words, vendor=vendor)
        kind = "status" if what == "evening" else "whole"
        newest = max((tmp_path / "out").glob(f"*/{day}_{kind}_*.json"), key=lambda path: (path.parent.name, path.name), default=None)
        return code, newest and json.loads(newest.read_text()), vendor
    return run


def _evening(tonight, rows, day=LAST):
    """The two readings of an evening."""
    tonight(rows, f"{day} 22:00:00", day)
    return tonight(rows, f"{day} 22:31:00", day)


def _asked(vendor, name):
    return sorted({one["filter"] for one in vendor.asked if one["reportName"] == TABLES[name].report and int(one["pageNumber"]) == 1})


def test_an_evening_is_settled_by_two_readings_half_an_hour_apart(tonight, tmp_path):
    code, said, vendor = tonight(_all_rows(), f"{LAST} 22:00:00")
    assert code == 4 and not said["complete"] and not any(one["settled"] for one in said["tables"].values())      # the first evening: nothing to hold it against
    assert {one["ask again from"] for one in said["tables"].values()} == {f"{LAST}T22:30:00+08:00"}
    since = f"{DAYS[DAYS.get_loc(pd.Timestamp(LAST)) - 59].date()}"
    assert pd.Timestamp(LAST) - pd.Timestamp(since) >= pd.Timedelta(days=70)
    assert all(f"(TRADE_DATE>='{since}')(TRADE_DATE<='{LAST}')" in _asked(vendor, name)[0] for name in ("block_trades", "unusual", "institutions"))
    assert _asked(vendor, "holders") == [f"(NOTICE_DATE>='{since}')(NOTICE_DATE<='{LAST}')", "(NOTICE_DATE>='2024-10-12')(NOTICE_DATE<='2024-10-26')"]
    assert _asked(vendor, "margin") == ["(DATE='2024-10-09')", "(DATE='2024-10-10')"]
    assert said["requests"] == len(vendor.asked)
    early = tonight(_all_rows(), f"{LAST} 22:29:59")[1]
    assert not any(one["settled"] for one in early["tables"].values())
    code, said, _ = tonight(_all_rows(), f"{LAST} 22:59:59")
    assert code == 0 and said["complete"] and all(one["complete"] and one["settled"] and one["gone"] == [] for one in said["tables"].values())
    for name, one in said["tables"].items():
        days = [f"{day.date()}" for day in DAYS if since <= f"{day.date()}" <= LAST]
        assert list(one["sessions"]) == (["2024-10-09", "2024-10-10"] if name == "margin" else days) and all(x["published"] for x in one["sessions"].values())
        assert one["from"] == ("2024-10-09" if name == "margin" else since) and one["files"] and all((tmp_path / "out" / path).exists() for path in one["files"])
    assert all(path.endswith("_225959.json.gz") for one in said["tables"].values() for path in one["files"])        # the newest answers count
    run = said["tables"]["unusual"]["sessions"][LAST]["readings"]
    assert run == [{"rows": {"SH": 20, "SZ": 20}, "first began": f"{LAST}T22:00:00+08:00", "first ended": f"{LAST}T22:00:00+08:00",
                    "last began": f"{LAST}T22:59:59+08:00", "last ended": f"{LAST}T22:59:59+08:00", "readings": 3}]
    assert said["tables"]["unusual"]["began"] == f"{LAST}T22:00:00+08:00" and said["tables"]["unusual"]["files"] == [f"{LAST}/{LAST}_unusual_{since}_{LAST}_225959.json.gz"]


def test_every_call_adds_a_reading_and_asks_only_for_what_is_open(tonight, tmp_path):
    tonight(_all_rows(), f"{LAST} 22:00:00")
    first = {path: path.read_bytes() for path in (tmp_path / "out").rglob("*.json*")}
    rows = _all_rows()
    rows["unusual"] = rows["unusual"][:-1]
    code, said, _ = tonight(rows, f"{LAST} 22:31:00")
    assert code == 4 and [name for name, one in said["tables"].items() if not one["settled"]] == ["unusual"]
    assert "no two readings" in said["tables"]["unusual"]["sessions"][LAST]["why"] and len(said["tables"]["unusual"]["sessions"][LAST]["readings"]) == 2
    assert all(path.read_bytes() == held for path, held in first.items())
    code, said, vendor = tonight(rows, f"{LAST} 23:05:00")
    assert code == 0 and {one["reportName"] for one in vendor.asked} == {TABLES["unusual"].report}
    code, said, vendor = tonight(rows, "2024-10-12 07:30:00")
    assert code == 0 and not vendor.asked and said["complete"]


ORDER = ["block_trades", "unusual", "institutions", "holders", "margin"]


def _at(name, answer=_silent(), sign=""):
    """What comes to the questions for the table ``name``, or to that with ``sign``, in place of the answer: nothing."""
    return lambda question: answer if question["reportName"] == TABLES[name].report and sign in question["filter"] else None


def _in_turn(vendor):
    return [name for name in dict.fromkeys(next(n for n in TABLES if TABLES[n].report == one["reportName"]) for one in vendor.asked)]


@pytest.mark.parametrize(("name", "sign", "second"), [
    ("margin", "", ["margin", *ORDER[:4]]), ("margin", "2024-10-10", ["margin", *ORDER[:4]]), ("holders", "", ["holders", "margin", *ORDER[:3]]),
    ("holders", "NOTICE_DATE>='2024-10-12'", ["holders", "margin", *ORDER[:3]]), ("institutions", "", [*ORDER[2:], *ORDER[:2]])])
def test_what_the_evening_does_not_hold_yet_is_asked_first(tonight, name, sign, second):
    """A question without an answer, of a whole table, of one session or of the days ahead; the next reading begins with its table."""
    said, vendor = tonight(_all_rows(), f"{LAST} 22:00:00", instead=_at(name, sign=sign))[1:]
    assert said["tables"][name]["failed"] and _in_turn(vendor) == ORDER[:ORDER.index(name) + 1]
    said, vendor = tonight(_all_rows(), f"{LAST} 22:05:00")[1:]
    assert _in_turn(vendor) == second and not any("failed" in one for one in said["tables"].values())
    assert _in_turn(tonight(_all_rows(), f"{LAST} 22:10:00")[2]) == ORDER                    # everything is held: the order as ever


@pytest.mark.parametrize("name", ORDER)
def test_a_table_that_fails_in_two_readings_no_longer_holds_up_the_others(tonight, name):
    before, after = ORDER[:ORDER.index(name)], ORDER[ORDER.index(name) + 1:]
    for at, turn in (("22:00:00", [*before, name]), ("22:31:00", [name]), ("23:02:00", [*after, *before, name]), ("23:33:00", [*after, name])):
        said, vendor = tonight(_all_rows(), f"{LAST} {at}", instead=_at(name))[1:]
        assert _in_turn(vendor) == turn, at
    assert {one: said["tables"][one]["settled"] for one in ORDER} == {one: one != name for one in ORDER}
    assert _in_turn(tonight(_all_rows(), "2024-10-12 00:04:00")[2]) == [name] and tonight(_all_rows(), "2024-10-12 00:35:00")[0] == 0


def test_a_table_that_failed_twice_and_is_answered_is_an_ordinary_one_again(tonight):
    for at, silent, turn in (("22:00:00", True, ORDER[:2]), ("22:01:00", True, ["unusual"]), ("22:02:00", False, [*ORDER[2:], *ORDER[:2]]),
                             ("22:03:00", False, ORDER), ("22:04:00", True, ORDER[:2]), ("22:05:00", False, ORDER)):
        assert _in_turn(tonight(_all_rows(), f"{LAST} {at}", instead=_at("unusual") if silent else lambda question: None)[2]) == turn, at


def test_margin_asks_first_for_what_was_read_least_tonight_and_of_that_for_the_session_that_counts(tonight):
    day, rows = "2024-10-18", _all_rows("2024-10-18")
    rows["margin"] = [row for d in range(9, 18) if d not in (12, 13) for row in _evening_rows("margin", f"2024-10-{d:02d}", MANY)]
    for at, sign, turn in (("22:00:00", "2024-10-11", [17, 9, 10, 11]), ("22:01:00", "nothing", [11, 14, 15, 16, 17, 9, 10]), ("22:02:00", "nothing", [11, 14, 15, 16, 17, 9, 10]),
                           ("22:03:00", "2024-10-14", [11, 14]), ("22:04:00", "nothing", [14, 15, 16, 17, 9, 10, 11])):
        vendor = tonight(rows, f"{day} {at}", day, words=("--table", "margin"), instead=_at("margin", sign=sign))[2]
        assert list(dict.fromkeys(int(one["filter"][-4:-2]) for one in vendor.asked)) == turn


def test_the_reason_of_a_table_that_was_not_read_says_why(script, tonight):
    for n, (answer, words) in enumerate(((_silent(), "the source did not answer"), (_silent("HTTP 429", "RATE_LIMITED"), "the source refused"))):
        said = tonight(_all_rows(), f"{LAST} 22:0{n}:00", instead=_at("unusual", answer))[1]["tables"]
        assert said["unusual"]["why not"] == words and said["institutions"]["why not"] == said["holders"]["why not"] == script.NOT_ASKED == "not asked, the source failed before"
        assert said["margin"]["why not"] == f"{script.NOT_ASKED}; 2024-10-09 was not read; 2024-10-10 was not read"
        assert said["institutions"]["failed"] == [f"{said['block_trades']['from']}: not asked, the source failed before"]
        assert ("failed" in said["block_trades"]) is bool(n)                                          # it was held after the first reading, and came last in the second
    said = tonight(_all_rows(), f"{LAST} 22:05:00", instead=_at("unusual", lambda url: FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload={"message": "busy", "result": None})))[1]["tables"]
    assert said["unusual"]["why not"].startswith("no whole answer came: ") and "busy" in said["unusual"]["why not"]
    said = tonight(_all_rows(), f"{LAST} 22:06:00", words=("--table", "margin"))[1]["tables"]
    assert said["unusual"]["why not"] == "no reading began at 22:00 or later"                       # nobody wanted it


def test_a_failure_does_not_undo_what_the_evening_holds(tonight):
    """The reading before stands; the reason names the failure beside what was open, and nothing is open in a table that was complete."""
    tonight(_all_rows(), f"{LAST} 22:00:00")
    one = tonight(_all_rows(), f"{LAST} 22:31:00", instead=_at("block_trades"))[1]["tables"]["block_trades"]
    assert one["why not"].startswith("the source did not answer; ") and "sessions were not stored before" in one["why not"] and one["files"] and one["failed"]
    assert tonight(_all_rows(), f"{LAST} 23:02:00")[0] == 0
    tonight(_all_rows(NEXT), f"{NEXT} 22:00:00", NEXT)
    one = tonight(_all_rows(NEXT), f"{NEXT} 22:31:00", NEXT, instead=_at("unusual"))[1]["tables"]["unusual"]
    assert one["complete"] and "why not" not in one and not one["settled"] and one["failed"]


@pytest.mark.parametrize("what", ["evening", "margin"])
def test_an_evening_is_not_made_up_after_an_answer_of_a_later_session(tonight, second, capsys, what):
    """Rows that the later answer had and that are gone since would not be missed. What needs no question is still said."""
    if what == "evening":
        second()
    else:
        tonight(_all_rows(NEXT), f"{AFTER[2]} 12:00:00", NEXT, "margin")
    code, said, vendor = tonight(_all_rows("2024-10-10"), f"{AFTER[2]} 12:00:00", "2024-10-10")
    assert code == 2 and said is None and not vendor.asked and "holds an answer of a later session, 2024-10-1" in capsys.readouterr().out
    assert tonight(_all_rows(), f"{AFTER[2]} 12:00:00")[0] == 0                          # that evening was settled: nothing is asked


def test_a_reading_from_before_ten_does_not_count(tonight):
    for at in ("21:00:00", "21:59:59"):
        code, said, _ = tonight(_all_rows(), f"{LAST} {at}")
    assert code == 4 and all("22:00 or later" in one["why not"] for name, one in said["tables"].items() if name != "margin")
    assert all(not one["complete"] and one["files"] == [] and one["sessions"] for one in said["tables"].values())


def _over(day=LAST):
    return flow_tables.evening_over(pd.Timestamp(day), DAYS)


def _runs(*counts, until=LAST, step=31):
    """Readings of LAST, half an hour apart from 22:00 of ``until`` on, with these rows by exchange."""
    runs = []
    for n, (sh, sz) in enumerate(counts):
        at = pd.Timestamp(f"{until} 22:00", tz="Asia/Shanghai") + n * pd.Timedelta(minutes=step)
        flow_tables.add_reading(runs, {"SH": sh, "SZ": sz}, at, at, _over())
    return runs


@pytest.mark.parametrize(("name", "rows", "lacking"), [
    ("unusual", (7, 17), set()), ("unusual", (6, 17), {"SH"}), ("unusual", (7, 16), {"SZ"}), ("unusual", (0, 0), {"SH", "SZ"}),
    ("block_trades", (1, 3), set()), ("block_trades", (1, 2), {"SZ"}), ("institutions", (1, 2), set()), ("institutions", (1, 1), {"SZ"}),
    ("block_trades", (0, 3), {"SH"}), ("institutions", (0, 2), {"SH"})])
def test_fewer_rows_than_on_any_day_of_the_study_mean_not_published(name, rows, lacking):
    day = pd.Timestamp(LAST)
    readings = {name: {LAST: _runs(rows, rows)}}
    assert set(flow_tables.lacks(name, readings, day, day, DAYS)) == lacking
    for alone in (_runs(rows), _runs((50, 50), rows), _runs(rows, rows, step=29), _runs(rows, (50, 50), rows)):        # never twice the same, half an hour apart
        assert set(flow_tables.lacks(name, {name: {LAST: alone}}, day, day, DAYS)) == {"SH", "SZ"}
    assert set(flow_tables.lacks(name, {name: {LAST: _runs((50, 50), until="2024-10-21")}}, day, day, DAYS)) == {"SH", "SZ"}      # of the day itself, however late


@pytest.mark.parametrize(("name", "at", "shenzhen", "unusual", "published"), [
    ("block_trades", "07:30", 3, 0, True), ("block_trades", "07:29", 3, 9, False), ("block_trades", "07:30", 2, 9, False),
    ("institutions", "07:30", 2, 7, True), ("institutions", "07:30", 2, 6, False), ("institutions", "07:30", 1, 7, False)])
def test_no_row_in_shanghai_is_believed_the_next_morning_when_the_rest_is_there(name, at, shenzhen, unusual, published):
    day, runs = pd.Timestamp(LAST), _runs((0, shenzhen), (0, shenzhen))
    morning = pd.Timestamp(f"2024-10-12 {at}", tz="Asia/Shanghai")
    flow_tables.add_reading(runs, {"SH": 0, "SZ": shenzhen}, morning, morning, _over())
    readings = {name: {LAST: runs}, "unusual": {LAST: _runs((unusual, 17), (unusual, 17))}}
    lacking = set(flow_tables.lacks(name, readings, day, day, DAYS))
    assert lacking == (set() if published else {"SH"} if shenzhen == TABLES[name].least["SZ"] else {"SH", "SZ"})


def test_an_unusually_small_day_is_believed_when_the_fifth_session_after_still_says_it():
    day, small = pd.Timestamp("2024-10-11"), _runs((3, 17), (3, 17))

    def later(n, counts, runs=small):
        evening, runs = DAYS[DAYS.get_loc(day) + n], [dict(run) for run in runs]
        for k, count in enumerate(counts):
            at = pd.Timestamp(f"{evening.date()} 22:00", tz="Asia/Shanghai") + k * pd.Timedelta(minutes=31)
            flow_tables.add_reading(runs, {"SH": count, "SZ": 17}, at, at, _over())
        return not flow_tables.lacks("unusual", {"unusual": {f"{day.date()}": runs}}, day, evening, DAYS)
    assert not later(4, [3, 3]) and later(5, [3]) and later(6, [3])
    assert not later(1, [7])                                                          # it was read on its evening, so the new number has to be read twice
    assert not later(5, [4]) and later(5, [4, 4]) and later(5, [7, 7]) and not later(4, [6, 6]) and later(1, [7, 7])
    first_read = _runs((3, 17), until="2024-10-17")                                  # four sessions after: the fifth says something else
    assert later(5, [3], first_read) and not later(5, [4], first_read) and later(5, [4, 4], first_read)
    assert later(5, [3], runs=[]) and not later(4, [3], runs=[]) and later(1, [7], runs=[])            # a day that nobody read on its evening: by the number alone


def test_a_small_day_waits_for_a_reading_of_the_fifth_session():
    """Judged on a later evening that did not read the table, or read it only before: the number is as old as its reading."""
    day, fifth = pd.Timestamp(LAST), DAYS[DAYS.get_loc(pd.Timestamp(LAST)) + 5]

    def lacking(at, evening):
        at, runs = pd.Timestamp(at, tz="Asia/Shanghai"), _runs((3, 17), (3, 17))
        flow_tables.add_reading(runs, {"SH": 3, "SZ": 17}, at, at, _over())
        return set(flow_tables.lacks("unusual", {"unusual": {LAST: runs}}, day, evening, DAYS))
    assert set(flow_tables.lacks("unusual", {"unusual": {LAST: _runs((3, 17), (3, 17))}}, day, fifth, DAYS)) == {"SH"}
    assert lacking(f"{DAYS[DAYS.get_loc(fifth) - 1].date()} 23:59:59", DAYS[-9]) == {"SH"} and lacking(f"{fifth.date()} 00:00:00", fifth) == set()


@pytest.mark.parametrize(("second", "its_own"), [(f"{'2024-10-14'} 09:14:59", True), (f"{'2024-10-14'} 09:15:00", False), ("2024-10-25 22:31:00", False)])
def test_the_evening_ends_at_a_quarter_past_nine_of_the_next_session(tonight, second, its_own):
    tonight(_all_rows(), f"{LAST} 22:00:00")
    code, said, vendor = tonight(_all_rows(), second)
    assert (code == 0) is its_own and vendor.asked
    for name, one in said["tables"].items():
        assert one["settled"] is its_own and (pd.Timestamp(one["began"]) == pd.Timestamp(f"{LAST} 22:00:00" if its_own else second, tz="Asia/Shanghai")), name
        assert name == "margin" or one["sessions"][LAST]["published"] is its_own
        assert its_own or (one["ask again from"] is None and not one["complete"])         # the reading in time does not stand for the days that nobody stored
    if not its_own:                                                                   # a third one, half an hour later: the table is filled, the day is not settled
        at = pd.Timestamp(second, tz="Asia/Shanghai")
        code, said, _ = tonight(_all_rows(), (at + pd.Timedelta(minutes=31)).tz_localize(None))
        assert code == 4 and all(one["complete"] and not one["settled"] and one["began"] == at.isoformat() for one in said["tables"].values())
        assert all(not one["sessions"][LAST]["published"] and one["sessions"][_before(LAST)]["published"] for name, one in said["tables"].items() if name != "margin")


@pytest.mark.parametrize(("at", "settled"), [("2024-10-15 09:14:59", True), ("2024-10-15 09:15:00", False)])
def test_a_table_that_needs_one_reading_needs_it_in_time(second, tonight, at, settled):
    said = tonight(_all_rows(NEXT), at, NEXT)[1]["tables"]
    assert all(said[name]["complete"] and said[name]["settled"] is settled for name in ("holders", "margin"))


def test_a_reading_belongs_to_the_evening_when_it_began_in_time(second, tonight):
    """Begun a minute before the end, and ended after it."""
    second()
    one = tonight(_all_rows(NEXT), "2024-10-15 09:14:00", NEXT, words=("--table", "unusual"), takes=60)[1]["tables"]["unusual"]
    assert one["settled"] and one["sessions"][NEXT]["published"] and one["sessions"][NEXT]["readings"][-1]["last ended"] > "2024-10-15T09:16"


def test_margin_that_came_after_the_evening_says_when(second, tonight):
    """The session before was only there the next day, and the one before that could not be read again then."""
    second(lambda rows: rows.update(margin=[row for row in rows["margin"] if row["DATE"][:10] < LAST]))
    one = tonight(_all_rows(NEXT), "2024-10-15 09:20:00", NEXT, serve=lambda answer, asked: {"message": "busy", "result": None} if asked == 2 else answer, words=("--table", "margin"))[1]["tables"]["margin"]
    assert len(one["failed"]) == 1 and one["sessions"][LAST]["readings"] and one["began"] == "2024-10-15T09:20:00+08:00" and not one["settled"]


def test_a_session_that_was_refused_measures_nothing_on_the_evening_after(second):
    def half(rows):
        rows["margin"] = [row for row in rows["margin"] if _less(MANY[:80], LAST, NEXT)(row)]
    for day, lacking in ((NEXT, {LAST}), ("2024-10-15", {LAST, NEXT})):
        for at in ("22:00:00", "22:31:00"):
            one = second(half, at, day)[1]["tables"]["margin"]
        assert not one["complete"] and {d for d, x in one["sessions"].items() if not x["published"]} == lacking
    assert {x["why"] for x in one["sessions"].values() if x["why"]} == {f"SH has 80 rows, {_before(LAST)} 160{_believed(d)}" for d in (LAST, NEXT)}


def test_what_was_settled_in_time_stays_so_and_the_next_evening_reads_the_day_again(second, tonight):
    rows = _all_rows(NEXT)
    code, said, vendor = tonight(rows, f"{NEXT} 11:00:00", LAST)
    assert code == 0 and not vendor.asked and said["tables"]["unusual"]["sessions"][LAST]["published"]
    assert second()[1]["tables"]["unusual"]["sessions"][LAST]["published"]             # the same number again: what was confirmed stays


def test_a_day_read_once_is_not_confirmed_by_the_next_evening(tonight):
    tonight(_all_rows(), f"{LAST} 22:00:00")
    days = [tonight(_all_rows(NEXT), f"{NEXT} {at}", NEXT)[1]["tables"]["unusual"]["sessions"][LAST] for at in ("22:00:00", "22:31:00")]
    assert [one["published"] for one in days] == [False, True] and [run["readings"] for run in days[1]["readings"]] == [1, 2]


def test_half_an_hour_is_counted_from_the_end_of_the_first_reading_to_the_beginning_of_the_second(tonight):
    for second, done in (("22:39:59", False), ("22:40:00", True)):
        runs = []
        for begins, ends in (("22:00:00", "22:10:00"), (second, "22:50:00")):
            flow_tables.add_reading(runs, {"SH": 20, "SZ": 20}, *(pd.Timestamp(f"{LAST} {at}", tz="Asia/Shanghai") for at in (begins, ends)), _over())
        assert flow_tables.apart(runs[0]) is done
    tonight(_all_rows(), f"{LAST} 22:00:00", words=("--table", "holders"), takes=120)        # five pages, two minutes each
    assert not tonight(_all_rows(), f"{LAST} 22:39:59", words=("--table", "holders"))[1]["tables"]["holders"]["complete"]
    assert tonight(_all_rows(), f"{LAST} 22:40:00", words=("--table", "holders"))[1]["tables"]["holders"]["settled"]


def test_margin_is_measured_by_the_session_before():
    day, last = pd.Timestamp(LAST), _before(LAST)

    def lacking(now, before=None, **stood):
        readings = {"margin": {last: _runs(now), **({_before(LAST, 2): _runs(before)} if before else {})}}
        return set(flow_tables.lacks("margin", readings, pd.Timestamp(last), day, DAYS, stood={d: {"SH": sh, "SZ": sz} for d, (sh, sz) in stood.items()}))
    two, three = _before(LAST, 2), _before(LAST, 3)
    for stored in ({two: (100, 100)}, {three: (100, 100)}):                            # the newest session that is stored, the day before or not
        assert lacking((98, 98), **stored) == set() and lacking((97, 98), **stored) == {"SH"} and lacking((98, 97), **stored) == {"SZ"} and lacking((100, 0), **stored) == {"SZ"}
    assert lacking((100, 100)) == lacking((100, 100), (100, 100)) == {"SH", "SZ"}      # nothing stored: nobody has judged the session before either
    assert lacking((50, 100), (50, 100), **{three: (100, 100)}) == {"SH"} and lacking((98, 98), (99, 99), **{three: (100, 100)}) == set()
    assert lacking((98, 98), (100, 100), **{three: (90, 90)}) == set() and lacking((97, 100), (100, 100), **{three: (90, 90)}) == {"SH"}
    assert lacking((99, 99), (50, 100), **{two: (100, 100)}) == set() and lacking((50, 100), (50, 100), **{two: (100, 100)}) == {"SH"}       # what is stored of it, not the bad reading
    assert lacking((89, 99), (50, 100), **{two: (90, 100), three: (100, 100)}) == set()
    for last_rows, where in (((100, 0), {"SZ"}), ((0, 100), {"SH"})):                 # an exchange without a row, whatever is stored
        assert lacking(last_rows, **{last: last_rows, two: (100, 100)}) == where and lacking((100, 100), **{two: last_rows, three: (100, 100)}) == set()
        assert lacking((100, 100), **{two: last_rows}) == {"SH", "SZ"}
    assert lacking((50, 100), **{last: (50, 100)}) == set() and lacking((50, 100), **{last: (51, 100), two: (100, 100)}) == {"SH"}


def test_large_holders_are_read_up_to_the_day_when_something_was_entered_on_it(tonight):
    rows = _all_rows()
    rows["holders"] = [{**row, "EITIME": f"{_before(LAST)} 19:00:00"} if row["NOTICE_DATE"][:10] == LAST else row for row in rows["holders"]]
    one = _evening(tonight, rows)[1]["tables"]["holders"]
    assert one["complete"] and not one["settled"] and not one["sessions"][LAST]["published"] and one["sessions"][_before(LAST)]["published"]
    rows["holders"] += _evening_rows("holders", "2024-10-14", ["600519"], EITIME=f"{LAST} 20:15:00")      # dated to Monday, entered on Friday evening
    code, said, _ = tonight(rows, f"{LAST} 23:05:00")
    one = said["tables"]["holders"]
    assert code == 0 and one["settled"] and one["newest entry"] == f"{LAST}T20:15:00+08:00" and not any("2024-10-14" in path for path in one["files"])


def test_bonds_do_not_stand_in_for_the_stocks_of_an_exchange(tonight):
    rows = _all_rows()
    rows["institutions"] = [row for row in rows["institutions"] if row["TRADE_DATE"][:10] != LAST or row["SECURITY_CODE"][0] == "6"]
    rows["institutions"] += _evening_rows("institutions", LAST, ["113050", "123001", "200002"])
    code, said, _ = _evening(tonight, rows)
    one = said["tables"]["institutions"]["sessions"][LAST]
    assert code == 4 and not one["published"] and one["readings"][-1]["rows"] == {"SH": 20, "SZ": 0} and one["why"].startswith("SZ has 0 rows")


NEXT = "2024-10-14"


@pytest.mark.parametrize("name", ["unusual", "holders"])
def test_on_a_first_evening_the_second_reading_has_to_hold_every_row_of_the_first(tonight, name):
    rows, fewer = _all_rows(), _all_rows()
    _drop(name, TWENTY[:1])(fewer)
    tonight(rows, f"{LAST} 22:00:00")
    one = tonight(fewer, f"{LAST} 22:31:00")[1]["tables"][name]
    assert not one["complete"] and "rows of the reading before are gone, e.g. 600000.SH 2024-09-02" in one["why not"]
    assert tonight(fewer, f"{LAST} 23:02:00")[1]["tables"][name]["settled"]


@pytest.fixture
def second(tonight):
    """The evening after one that was whole; ``change`` gets the vendor's rows before the second evening."""
    _evening(tonight, _all_rows())

    def run(change=lambda rows: None, at="22:00:00", day=NEXT):
        rows = _all_rows(day)
        change(rows)
        return tonight(rows, f"{day} {at}", day)
    return run


def _drop(name, codes, day="2024-09-02"):
    def change(rows):
        rows[name] = [row for row in rows[name] if not (row[TABLES[name].date][:10] == day and row[next(iter(TABLES[name].columns))] in codes)]
    return change


def test_once_an_evening_was_whole_the_next_needs_two_readings_only_for_the_day(second):
    code, said, _ = second()
    assert code == 4 and {name for name, one in said["tables"].items() if one["settled"]} == {"holders", "margin"} and all(one["complete"] for one in said["tables"].values())
    assert said["tables"]["holders"]["sessions"][LAST]["published"] and said["tables"]["unusual"]["came"] == 0
    code, said, vendor = second(at="22:31:00")
    assert code == 0 and "holders" not in {name for name in TABLES if TABLES[name].report in {one["reportName"] for one in vendor.asked}}
    assert said["tables"]["unusual"]["began"] == f"{NEXT}T22:00:00+08:00"
    assert said["tables"]["unusual"]["sessions"][LAST]["readings"][0]["first began"] == f"{LAST}T22:00:00+08:00"       # what the evening before read is not forgotten


@pytest.mark.parametrize("name", ["block_trades", "unusual", "institutions", "holders"])
def test_up_to_three_lost_rows_pass_when_two_readings_agree(second, name):
    lose = _drop(name, TWENTY[:3])
    one = second(lose)[1]["tables"][name]
    assert not one["complete"] and "no second reading agrees" in one["why not"] and len(one["gone"]) == 3
    one = second(lose, "22:31:00")[1]["tables"][name]
    assert one["complete"] and one["settled"] and [row[:20] for row in one["gone"]] == [f"{code}.SH 2024-09-02" for code in TWENTY[:3]]


@pytest.mark.parametrize(("first", "then", "complete"), [
    (TWENTY[:4], TWENTY[:4], False), (TWENTY[:2], TWENTY[1:3], False), (TWENTY[:3], TWENTY[:2], False), (TWENTY[:5], [], True)])
def test_more_lost_rows_or_two_readings_that_differ_do_not_pass(second, first, then, complete):
    second(_drop("unusual", first))
    assert second(_drop("unusual", then), "22:31:00")[1]["tables"]["unusual"]["complete"] is complete


def _evenings(second, *losses):
    """One whole evening after the other, each with two readings: by day what the vendor lacks."""
    for day, change in losses:
        for at in ("22:00:00", "22:31:00"):
            code, said, _ = second(change, at, day)
    return said["tables"]


def _lost(name, *what):
    """(codes, day) again and again."""
    return lambda rows: [_drop(name, codes, day)(rows) for codes, day in what]


@pytest.fixture
def record(script, tmp_path, monkeypatch):
    """The corrections file, with some entries."""
    def write(*entries, **more):
        said = {"note": "a", "rows gone": list(entries), **more}
        (tmp_path / "corrections.json").write_text(json.dumps(said, ensure_ascii=False))
        monkeypatch.setattr(script, "CORRECTIONS", tmp_path / "corrections.json")
    return write


def _entry(gone, name, **more):
    return {"table": name, "key": gone["key"], "reason": "the source corrected itself", "reviews": ["one", "two"], "recorded": "2024-10-11", "from": "2024-10-17", **more}


AFTER = ("2024-10-14", "2024-10-15", "2024-10-16", "2024-10-17")


@pytest.mark.parametrize("name", list(TABLES))
def test_ten_lost_rows_together_pass_and_no_more_whichever_evening_lost_them(second, record, name):
    old = {day: _before(day, 2) if name == "margin" else "2024-09-02" for day in AFTER}           # of margin an evening reads two sessions
    lose = [(TWENTY[3 * n:3 * n + 3], old[day]) for n, day in enumerate(AFTER)]
    one = _evenings(second, *((day, _lost(name, *lose[:n + 1])) for n, day in enumerate(AFTER[:3])))[name]
    assert one["complete"] and len(one["gone"]) == 9 and sorted(x["since"][:10] for x in one["rows gone"]) == [day for day in AFTER[:3] for _ in range(3)]
    assert all(x["passed"] == x["since"][:10] for x in one["rows gone"])                # by the evening that lost it, and that stays
    two = _evenings(second, (AFTER[3], _lost(name, *lose[:3], (TWENTY[9:11], old[AFTER[3]]))))[name]
    assert not two["complete"] and "11 rows of the last 70 days are gone together, more than 10" in two["why not"] and f"600010.SH {old[AFTER[3]]}" in two["why not"]
    assert len(two["gone"]) == 11
    record(_entry(one["rows gone"][0], name, **{"from": "2024-10-18"}))
    assert not second(_lost(name, *lose[:3], (TWENTY[9:11], old[AFTER[3]])), "23:02:00", AFTER[3])[1]["tables"][name]["complete"]          # not before the evening of "from"
    three = _evenings(second, ("2024-10-18", _lost(name, *lose[:3], (TWENTY[9:11], old[AFTER[3]]))))[name]
    assert three["complete"] and len(three["gone"]) == 10 and one["rows gone"][0]["row"] not in three["gone"] and len(three["rows gone"]) == 11


def test_what_comes_back_no_longer_counts(second):
    lose = [(TWENTY[3 * n:3 * n + 3], "2024-09-02") for n in range(3)]
    _evenings(second, *((day, _lost("unusual", *lose[:n + 1])) for n, day in enumerate(AFTER[:3])))
    one = _evenings(second, (AFTER[3], _lost("unusual", *lose[1:], (TWENTY[10:13], "2024-09-03"))))["unusual"]
    assert one["complete"] and len(one["gone"]) == 9 and {x["since"][:10] for x in one["rows gone"]} == set(AFTER[1:])


def test_more_than_three_on_one_evening_stay_refused_until_both_reviews_are_recorded(second, record):
    lose = _lost("block_trades", (TWENTY[:4], "2024-09-02"))
    for day in AFTER[:2]:
        one = _evenings(second, (day, lose))["block_trades"]
        assert not one["complete"] and "4 rows that were stored before are gone since the last whole evening, more than 3" in one["why not"]
        assert all(f"{code}.SH 2024-09-02" in one["why not"] for code in TWENTY[:4]) and {x["since"][:10] for x in one["rows gone"]} == {AFTER[0]}
    record(_entry(one["rows gone"][3], "block_trades", **{"from": AFTER[3]}))
    assert not _evenings(second, (AFTER[2], lose))["block_trades"]["complete"]
    one = _evenings(second, (AFTER[3], lose))["block_trades"]
    assert one["complete"] and len(one["gone"]) == 3 and all(x["passed"] == AFTER[3] for x in one["rows gone"])
    assert one["gone but recorded"] == [{"table": "block_trades", "session": "2024-09-02", "key": one["rows gone"][3]["key"], "rows": 1}]


def test_the_status_names_what_the_record_takes_out_also_when_nothing_else_is_gone(second, record, tonight):
    day, session = AFTER[0], _before(AFTER[0], 2)
    lose = _lost("margin", (TWENTY[:1], session))
    one = second(lose, "22:00:00", day)[1]["tables"]["margin"]
    assert len(one["gone"]) == 1 and one["gone but recorded"] == []
    record(_entry(one["rows gone"][0], "margin", **{"from": day}))
    one = second(lose, "22:31:00", day)[1]["tables"]["margin"]
    assert one["gone"] == [] and one["gone but recorded"] == [{"table": "margin", "session": session, "key": one["rows gone"][0]["key"], "rows": 1}]
    rows, named = _all_rows(day), one["gone but recorded"]
    lose(rows)
    assert tonight(rows, f"{AFTER[3]} 12:00:00", day, "margin")[1]["gone but recorded"] == named            # the check of the month says so too
    assert tonight(_all_rows(day), f"{AFTER[3]} 13:00:00", day, "margin")[1]["gone but recorded"] == []     # and no longer when the row is there again


def test_rows_that_went_on_evenings_that_were_not_whole_count_as_one_reading(second):
    """Three on one evening with a single reading, two more on the next: the last whole evening had all five."""
    second(_lost("unusual", (TWENTY[:3], "2024-09-02")))
    one = _evenings(second, (AFTER[1], _lost("unusual", (TWENTY[:5], "2024-09-02"))))["unusual"]
    assert not one["complete"] and "5 rows that were stored before are gone since the last whole evening" in one["why not"]


def test_one_entry_of_the_record_takes_out_one_row(second, record):
    lose = _lost("block_trades", (TWENTY[:5], "2024-09-02"))
    one = _evenings(second, (AFTER[0], lose))["block_trades"]
    twin = {**one["rows gone"][0], "key": one["rows gone"][1]["key"]}
    counted = flow_tables.not_recorded([twin, *one["rows gone"][1:]], flow_tables.recorded_gone(
        {"note": "", "rows gone": [_entry(twin, "block_trades")]}, pd.Timestamp("2024-10-17"))["block_trades"])
    assert len(counted) == 4


def test_the_first_evening_of_all_is_held_against_what_was_collected_before(script, tonight, tmp_path):
    def collect(codes):
        for name in ("block_trades", "holders"):
            script.store(script.answer_path(tmp_path / "raw", name, ("2024-09-01", "2024-09-30")), _evening_rows(name, "2024-09-02", codes), name)
        script.store(script.answer_path(tmp_path / "raw", "unusual", ("2024-07-01", "2024-07-31")), _evening_rows("unusual", "2024-07-31", ["600900"]), "unusual")      # 72 days before
        script.store(script.answer_path(tmp_path / "raw", "unusual", ("2024-10-01", "2024-10-31")), _evening_rows("unusual", LAST, ["600900"]) + _evening_rows("unusual", NEXT, ["600900"]), "unusual")
    collect([*TWENTY, "600900", "600901", "600902", "600903"])
    tables = _evening(tonight, _all_rows())[1]["tables"]
    for name in ("block_trades", "holders"):
        assert not tables[name]["complete"] and "4 rows that were stored before are gone" in tables[name]["why not"] and tables[name]["gone"][0].startswith("600900.SH 2024-09-02")
    assert tables["unusual"]["settled"] and tables["unusual"]["gone"] == []             # of the evening's own day nothing counts yet
    assert [x["row"][:20] for x in tables["unusual"]["rows gone"]] == [f"600900.SH {LAST}"]      # nor does a day that was not asked for, or one from before the seventy


def test_two_collected_answers_of_the_same_days_count_a_row_once(script, tonight, tmp_path):
    """December to the 30th, and later to the 31st: what both have is one row, and what either has was stored."""
    for end, codes, at in (("2024-09-29", [*TWENTY, "600900"], "2024-10-01"), ("2024-09-30", TWENTY, "2024-10-02")):
        path = script.answer_path(tmp_path / "raw", "unusual", ("2024-09-01", end))
        script.store(path, _evening_rows("unusual", "2024-09-02", codes), "unusual")
        path.write_bytes(gzip.compress(json.dumps({**json.loads(gzip.decompress(path.read_bytes())), "retrieved_at": f"{at}T10:00:00+08:00"}).encode()))
    tonight(_all_rows(), f"{LAST} 22:00:00")
    one = tonight(_all_rows(), f"{LAST} 22:31:00")[1]["tables"]["unusual"]
    assert one["settled"] and [x[:20] for x in one["gone"]] == ["600900.SH 2024-09-02"]


def test_a_reading_of_which_no_status_was_written_is_not_forgotten(second, tmp_path):
    """The machine stopped between the answers and the status file: what was stored was stored."""
    second(lambda rows: rows["unusual"].extend(_evening_rows("unusual", "2024-09-02", ["600900"])))
    next((tmp_path / "out" / NEXT).glob(f"{NEXT}_status_*.json")).unlink()
    one = _evenings(second, (AFTER[1], lambda rows: None))["unusual"]
    assert one["complete"] and [x[:20] for x in one["gone"]] == ["600900.SH 2024-09-02"] and one["rows gone"][0]["since"] == f"{AFTER[1]}T22:00:00+08:00"


def test_what_a_later_evening_lost_is_no_loss_of_an_earlier_one(second, tonight):
    second(_lost("unusual", (TWENTY[:4], "2024-09-02")))
    code, said, vendor = tonight(_all_rows(), f"{NEXT} 23:30:00", LAST)
    assert code == 0 and not vendor.asked and said["tables"]["unusual"]["rows gone"] == []


def test_a_table_over_the_limit_stays_so_on_an_evening_without_an_answer(second, tonight):
    lose = _lost("unusual", (TWENTY[:4], "2024-09-02"))
    _evenings(second, (AFTER[0], lose))
    one = tonight(_all_rows(AFTER[1]), f"{AFTER[1]} 22:00:00", AFTER[1], serve=lambda answer, asked: {"message": "busy", "result": None})[1]["tables"]["unusual"]
    assert "4 rows that were stored before are gone" in one["why not"] and len(one["rows gone"]) == 4


def test_a_lost_row_is_dropped_after_seventy_days(check, tonight):
    """Of margin no evening reads the session again: the first of the seventy days leaves with the next evening."""
    assert len(check(_less(MANY[:1], SINCE))[1]["rows gone"]) == 1
    assert len(_evening(tonight, _all_rows(NEXT), NEXT)[1]["tables"]["margin"]["rows gone"]) == 1
    one = _evening(tonight, _all_rows("2024-10-15"), "2024-10-15")[1]["tables"]["margin"]
    assert one["rows gone"] == [] and min(path.split("_")[2] for path in one["last read"]) == "2024-08-06"


def test_what_a_check_lost_counts_with_what_the_evenings_lost(check, tonight, record):
    """Of margin: nine by the check, then two by an evening; and what an evening lost alone is no matter of the check."""
    _evening(tonight, _all_rows())
    gone = _less(MANY[:3], "2024-09-02", "2024-09-03", "2024-09-04")
    code, said, *_ = check(gone)
    assert code == 0 and len(said["rows gone"]) == 9
    rows = {**_all_rows(NEXT), "margin": [row for day in _before_all(NEXT) for row in _evening_rows("margin", day, MANY, RZYE=1.0) if day != LAST or row["SCODE"] not in MANY[:2]]}
    one = _evening(tonight, rows, NEXT)[1]["tables"]["margin"]
    assert not one["complete"] and "11 rows of the last 70 days are gone together" in one["why not"] and "since the last whole evening" not in one["why not"]
    code, said, *_ = check(lambda row: gone(row) and _less(MANY[:2], LAST)(row), at=f"{NEXT} 23:30:00")
    assert code == 4 and "11 rows of the last 70 days are gone together" in said["why not"]
    assert [("passed" in x) for x in said["rows gone"] if x["row"].endswith(LAST)] == [False, False]
    record(_entry(said["rows gone"][0], "margin", **{"from": NEXT}))
    assert check(lambda row: gone(row) and _less(MANY[:2], LAST)(row), at=f"{NEXT} 23:40:00")[0] == 0


def test_what_a_check_lost_is_no_loss_of_the_evening_that_reads_the_session_again(check, tonight):
    """Four rows of Friday: the check after Friday's evening is the newer of the two that read that session, and has passed them on."""
    rows = {**_all_rows(NEXT), "margin": [row for day in _before_all(NEXT) for row in _evening_rows("margin", day, MANY, RZYE=1.0)]}
    assert _evening(tonight, rows, NEXT)[1]["tables"]["margin"]["settled"]
    gone = _less([*MANY[:2], *MANY[160:162]], LAST)
    assert check(gone, at="2024-10-15 11:00:00")[0] == 0
    after = {**_all_rows("2024-10-15"), "margin": [row for row in rows["margin"] if gone(row)] + _evening_rows("margin", NEXT, MANY)}
    _, said, vendor = tonight(after, "2024-10-15 22:00:00", "2024-10-15")
    assert f"(DATE='{LAST}')" in _asked(vendor, "margin") and "since the last whole evening" not in said["tables"]["margin"].get("why not", "") and len(said["tables"]["margin"]["gone"]) == 4


@pytest.mark.parametrize("codes", [MANY[:3], [*MANY[:2], *MANY[160:162]]])
def test_a_check_asks_only_for_the_ten_and_leaves_the_three_to_the_evenings(check, tonight, codes):
    """Three rows that a whole evening passed on stay so; four that stopped an evening do not stop the check, and the evenings wait on."""
    gone = _less(codes, LAST)
    rows = {**_all_rows(NEXT), "margin": [row for day in _before_all(NEXT) for row in _evening_rows("margin", day, MANY, RZYE=1.0) if gone(row)]}
    assert _evening(tonight, rows, NEXT)[1]["tables"]["margin"]["settled"] is (len(codes) == 3)
    code, said, *_ = check(gone, at="2024-10-15 11:00:00")
    assert code == 0 and [x.get("passed") for x in said["rows gone"]] == ([NEXT] * 3 if len(codes) == 3 else [None] * 4)
    after = {**_all_rows("2024-10-15"), "margin": rows["margin"] + _evening_rows("margin", NEXT, MANY)}
    one = _evening(tonight, after, "2024-10-15")[1]["tables"]["margin"]
    assert one["settled"] is (len(codes) == 3) and ("4 rows that were stored before are gone since the last whole evening" in one.get("why not", "")) is (len(codes) == 4)


def test_the_corrections_file_is_the_one_that_every_branch_has():
    path = Path(__file__).resolve().parents[2] / "configs/hybrid_evening_corrections.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "2bbe8c906a543a7f3ead138a4f6da1207508600fc2c5629853ebb106034d2326" or json.loads(path.read_text())["rows gone"]
    assert set(flow_tables.recorded_gone(json.loads(path.read_text()), pd.Timestamp("2099-01-01"))) == set(TABLES)


KEY = {"trade_date": "2024-09-02", "symbol": "600000.SH", "rank_of_day": "1"}


@pytest.mark.parametrize("wrong", [
    {"table": "blocktrades"}, {"key": {**KEY, "buyer": "x"}}, {"key": {"trade_date": "2024-09-02", "symbol": "600000.SH"}}, {"key": {**KEY, "symbol": "600000"}}, {"key": {**KEY, "trade_date": "20240902"}},
    {"key": {**KEY, "rank_of_day": 1}}, {"key": {}}, {"key": "600000.SH"}, {"reason": " "}, {"reviews": ["one"]}, {"reviews": ["one", ""]}, {"reviews": ["one", "one"]}, {"reviews": ["one", " One"]}, {"reviews": ["one", "two", " "]}, {"recorded": "2024-10-17"}, {"recorded": "2024-10-18"}, {"recorded": None}, {"recorded": "11 October"},
    {"table": "shares", "reviews": ["one", "one"]}, {"table": "shares", "recorded": "2024-10-17"}, {"reviews": "one two"}, {"from": "2024-13-01"}, {"from": "2024-10-17 22:00"},
    {"from": None}, {"more": "x"}, {"table": "shares", "key": {}}, {"table": "shares", "key": {"symbol": 1}}, {"table": "shares", "from": ""}])
def test_an_entry_of_another_form_stops_the_program_before_it_asks(tonight, record, wrong, tmp_path):
    record({**_entry({"key": KEY}, "block_trades"), **wrong})
    for what in ("evening", "margin"):
        with pytest.raises(SystemExit, match="corrections.json: an entry of another form"):
            tonight({name: [] for name in TABLES}, f"{LAST} 22:00:00", what=what)
    assert not list((tmp_path / "out").glob("*/*"))


def test_an_entry_without_the_day_of_its_record_stops_the_program(tonight, record):
    record({name: one for name, one in _entry({"key": KEY}, "block_trades").items() if name != "recorded"})
    with pytest.raises(SystemExit, match="corrections.json: an entry of another form"):
        tonight(_all_rows(), f"{LAST} 22:00:00")


@pytest.mark.parametrize("content", ["", "[]", '{"rows gone": []}', '{"note": "", "rows gone": {}}', '{"note": "", "rows gone": [], "more": 1}', None])
def test_a_corrections_file_of_another_form_stops_the_program(tonight, script, tmp_path, monkeypatch, content):
    monkeypatch.setattr(script, "CORRECTIONS", tmp_path / "corrections.json")
    if content is not None:
        script.CORRECTIONS.write_text(content)
    with pytest.raises(SystemExit, match="corrections.json"):
        tonight(_all_rows(), f"{LAST} 22:00:00")


def test_entries_of_the_other_program_are_let_be(second, record):
    record({"table": "shares", "key": {"symbol": "600000.SH", "effective_date": "2024-09-02"}, "reason": "a", "reviews": ["one", "two"], "recorded": "2024-09-30", "from": "2024-10-01"}, _entry({"key": KEY}, "block_trades"))
    assert second()[1]["tables"]["block_trades"]["complete"]


def test_rows_older_than_seventy_days_may_go(second):
    assert second(_drop("unusual", TWENTY[:10], day="2024-08-02"))[1]["tables"]["unusual"]["complete"]      # 73 days before, yet among the 60 sessions
    assert not second(_drop("unusual", TWENTY[:10], day="2024-08-05"), "22:31:00")[1]["tables"]["unusual"]["complete"]


def test_a_new_number_or_a_new_name_is_no_lost_row(second):
    def renumber(rows):
        for n, row in enumerate(rows["block_trades"]):
            row["DAILY_RANK"] = str(900 - n)
        for row in rows["holders"]:
            row["HOLDER_NAME"] = "another spelling"
    code, said, _ = second(renumber)
    assert said["tables"]["block_trades"]["gone"] == said["tables"]["block_trades"]["changed"] == [] and said["tables"]["block_trades"]["complete"]
    one = said["tables"]["holders"]
    assert one["complete"] and one["gone"] == [] and one["changed"][0]["HOLDER_NAME"] == ["1", "another spelling"]

    def reprice(rows):
        next(row for row in rows["block_trades"] if row["TRADE_DATE"][:10] == "2024-09-02")["DEAL_PRICE"] = 9.9
    one = second(reprice, "22:31:00")[1]["tables"]["block_trades"]
    assert len(one["gone"]) == 1 and one["came"] == 1 and not one["complete"]


def test_after_an_outage_the_days_that_nobody_read_need_two_readings(second):
    day = "2024-10-16"                                                                # nobody asked on the 14th and the 15th
    code, said, vendor = second(day=day)
    assert all(not one["complete"] and "2 sessions were not stored" in one["why not"] for name, one in said["tables"].items() if name != "margin")
    assert _asked(vendor, "margin") == [f"(DATE='{d}')" for d in ("2024-10-10", "2024-10-11", "2024-10-14", "2024-10-15")]
    code, said, _ = second(day=day, at="22:31:00")
    assert code == 0 and said["tables"]["unusual"]["sessions"]["2024-10-14"]["published"] and said["tables"]["margin"]["sessions"]["2024-10-11"]["published"]


@pytest.mark.parametrize(("lone", "until"), [("2024-10-17", "2024-10-18"), ("2024-10-17", "2024-10-21"), ("2024-10-16", "2024-10-18")])
def test_no_session_drops_out_after_an_outage_and_an_evening_with_one_reading(second, tmp_path, lone, until):
    """The evening of the 11th was whole; then nobody asked, then there was one reading only."""
    assert not second(day=lone)[1]["tables"]["margin"]["complete"]
    one = second(day=until)[1]["tables"]["margin"]
    assert not one["complete"] and "a second reading" in one["why not"]
    code, said, _ = second(day=until, at="22:31:00")
    one, days = said["tables"]["margin"], [f"{d.date()}" for d in DAYS if "2024-10-10" <= f"{d.date()}" < until]
    assert code == 0 and sorted(path.split("_margin_")[1][:10] for path in one["files"]) == days
    assert all(one["sessions"][d]["published"] and one["sessions"][d]["readings"][-1]["readings"] >= 2 for d in days)


def test_no_session_drops_out_when_the_first_evening_of_all_was_called_once(tonight):
    tonight(_all_rows(), f"{LAST} 22:00:00")
    code, said, _ = _evening(tonight, _all_rows(NEXT), NEXT)
    assert code == 0 and [path.split("_margin_")[1][:10] for path in said["tables"]["margin"]["files"]] == ["2024-10-09", "2024-10-10", LAST]


def test_a_later_session_that_somebody_stored_does_not_move_the_beginning(script, tonight, tmp_path):
    """Stored for its number, not handed on: what the first evening read once still has to come."""
    tonight(_all_rows(), f"{LAST} 22:00:00")
    script.store(script.answer_path(tmp_path / "raw", "margin", (NEXT, NEXT)), _evening_rows("margin", NEXT, MANY), "margin")
    _, _, vendor = tonight(_all_rows("2024-10-16"), "2024-10-16 22:00:00", "2024-10-16")
    assert _asked(vendor, "margin") == [f"(DATE='2024-10-{d}')" for d in ("09", "10", "11", "14", "15")]


def test_the_first_evening_of_all_asks_since_the_newest_that_is_stored(tonight):
    _, _, vendor = tonight(_all_rows("2024-10-16"), "2024-10-16 22:00:00", "2024-10-16")
    assert _asked(vendor, "margin") == [f"(DATE='2024-10-{d}')" for d in ("09", "10", "11", "14", "15")]


def test_the_first_evening_hands_on_what_is_stored_of_the_last_five_sessions(script, tonight, tmp_path):
    """Nothing of it has been in the files of an evening yet. The fifth has got one row more since: the sixth session back measures it."""
    for n in (1, 3, 4, 5, 6):
        script.store(script.answer_path(tmp_path / "raw", "margin", (_before(LAST, n),) * 2), _evening_rows("margin", _before(LAST, n), MANY[1:] if n == 5 else MANY), "margin")
    _, _, vendor = tonight(_all_rows(), f"{LAST} 22:00:00")
    days = [_before(LAST, n) for n in (5, 4, 3, 2, 1)]
    assert _asked(vendor, "margin") == [f"(DATE='{d}')" for d in days]
    one = tonight(_all_rows(), f"{LAST} 22:31:00")[1]["tables"]["margin"]
    assert one["settled"] and [path.split("_margin_")[1][:10] for path in one["files"]] == days
    _, _, vendor = tonight(_all_rows(NEXT), f"{NEXT} 22:00:00", NEXT)
    assert _asked(vendor, "margin") == [f"(DATE='{d}')" for d in (_before(LAST), LAST)]


def test_what_a_check_hands_on_is_not_asked_for_again(check, tonight):
    _evening(tonight, _all_rows())                                                      # up to the 10th, and the check to the 11th
    assert check()[0] == 0
    _, _, vendor = tonight(_all_rows("2024-10-17"), "2024-10-17 22:00:00", "2024-10-17")
    assert _asked(vendor, "margin") == [f"(DATE='2024-10-{d}')" for d in ("11", "14", "15", "16")]


def test_a_session_that_was_refused_is_asked_for_until_it_is_handed_on(second):
    """Too many rows gone on one evening: the next ones ask again, and the first whole one hands it on."""
    lose = _drop("margin", MANY[:1], day=_before(LAST))
    for at in ("22:00:00", "22:31:00"):
        assert not second(lambda rows: [lose(rows), _drop("margin", [*MANY[1:3], *MANY[160:162]], day=_before(LAST))(rows)], at)[1]["tables"]["margin"]["complete"]
    for at in ("22:00:00", "22:31:00"):
        one = second(day="2024-10-15", at=at)[1]["tables"]["margin"]
    assert one["settled"] and [path.split("_margin_")[1][:10] for path in one["files"]] == [_before(LAST), LAST, NEXT]


def _fallen():
    """A real fall: from LAST on five stocks of Shanghai less, 155 after 160."""
    return lambda rows: rows.update(margin=[row for row in rows["margin"] if row["DATE"][:10] < LAST or row["SCODE"] not in MANY[:5]])


def test_a_real_fall_counts_from_the_fifth_session_after_it_on_and_then_measures_the_next(second):
    """Friday the 11th has 155 rows of Shanghai after 160, and so has every session since; nobody stores anything by hand."""
    for day in ("2024-10-14", "2024-10-15", "2024-10-16", "2024-10-17"):
        one = _evenings(second, (day, _fallen()))["margin"]
        assert not one["complete"] and f"{LAST}: SH has 155 rows, 2024-10-10 160{_believed(LAST)}" in one["why not"] and "fetch" not in one["why not"]
        assert not one["sessions"][LAST]["published"]
    one = second(_fallen(), day="2024-10-18")[1]["tables"]["margin"]
    assert all(x["published"] for x in one["sessions"].values()) and not one["complete"] and "a second reading" in one["why not"]
    one = second(_fallen(), "22:31:00", "2024-10-18")[1]["tables"]["margin"]
    assert one["settled"] and [path.split("_margin_")[1][:10] for path in one["files"]] == ["2024-10-10", LAST, "2024-10-14", "2024-10-15", "2024-10-16", "2024-10-17"]
    assert _evenings(second, ("2024-10-21", _fallen()))["margin"]["settled"]


@pytest.mark.parametrize(("first", "then", "at", "believed"), [
    (97, 97, "2024-10-18 22:00:00", True), (97, 97, "2024-10-17 22:00:00", False), (97, 96, "2024-10-18 22:00:00", False), (96, 97, "2024-10-18 22:00:00", False),
    ((97, 100), (97, 99), "2024-10-18 22:00:00", False), (0, 0, "2024-10-18 22:00:00", False), ((100, 0), (100, 0), "2024-10-18 22:00:00", False)])
def test_a_small_session_of_margin_is_believed_when_the_same_number_is_read_on_the_fifth_session(first, then, at, believed):
    counts = [dict(zip(("SH", "SZ"), rows if isinstance(rows, tuple) else (rows, 100))) for rows in (first, then)]
    runs, stood = [], {_before(LAST): {"SH": 100, "SZ": 100}}
    for rows, hour in zip(counts, (f"{NEXT} 22:00:00", at)):
        began = pd.Timestamp(hour, tz="Asia/Shanghai")
        flow_tables.add_reading(runs, rows, began, began, flow_tables.evening_over(pd.Timestamp(LAST), DAYS))
    said = flow_tables.lacks("margin", {"margin": {LAST: runs}}, pd.Timestamp(LAST), pd.Timestamp(at[:10]), DAYS, stood=stood)
    assert (not said) is believed and ("believed" in str(said)) is (not believed and 0 not in counts[1].values())


def test_a_small_session_that_was_read_only_once_is_not_believed():
    runs, stood = {LAST: _runs((97, 100), until="2024-10-18")}, {_before(LAST): {"SH": 100, "SZ": 100}}
    assert set(flow_tables.lacks("margin", {"margin": runs}, pd.Timestamp(LAST), pd.Timestamp("2024-10-18"), DAYS, stood=stood)) == {"SH"}


def test_until_a_small_session_is_believed_the_next_are_measured_by_the_one_before_it():
    """97 after 100, then 96: refused by the hundred; once the 97 count, the 96 are measured by them."""
    def said(until):
        runs = {day: _runs(*[(rows, 100)] * 2, until=until) for day, rows in ((LAST, 97), (NEXT, 96))}
        return flow_tables.lacks("margin", {"margin": runs}, pd.Timestamp(NEXT), pd.Timestamp(until), DAYS, stood={_before(LAST): {"SH": 100, "SZ": 100}})
    assert said("2024-10-17") == {"SH": f"SH has 96 rows, {_before(LAST)} 100{_believed(NEXT)}"} and said("2024-10-18") == {}


def test_a_check_goes_by_the_fifth_session_too(check, tmp_path):
    """A session that nobody has stored, with a real fall, six sessions before the check; the one after it is as small."""
    days = [_before(NEXT, n) for n in (6, 5)]
    _forget(tmp_path, *days)
    less = _less(MANY[:5], *days)
    assert check(less, at=f"{NEXT} 10:00:00")[0] == 4
    code, said, *_ = check(less, at=f"{NEXT} 10:31:00")
    assert code == 0 and said["complete"] and said["sessions"][days[0]]["rows"] == {"SH": 155, "SZ": 160}


def test_a_check_does_not_believe_a_recent_fall_and_names_no_command(check, tmp_path):
    _forget(tmp_path, LAST)
    for at in ("10:00:00", "10:31:00"):
        code, said, *_ = check(_less(MANY[:5], LAST), at=f"{NEXT} {at}")
    assert code == 4 and said["why not"] == f"{LAST}: SH has 155 rows, {_before(LAST)} 160{_believed(LAST)}"


def test_whether_a_fall_counts_by_itself_is_decided_in_one_place(second, monkeypatch):
    monkeypatch.setattr(flow_tables, "fall_is_real", lambda runs, session, sessions: True)
    assert _evenings(second, (NEXT, _fallen()))["margin"]["settled"]


def test_fetch_keeps_a_fall_apart_until_the_rule_has_settled_it(script, tonight, tmp_path, monkeypatch, capsys):
    def fetch(at, less, start=LAST, end=NEXT):
        monkeypatch.setattr(script, "china_now", lambda: pd.Timestamp(at, tz="Asia/Shanghai"))
        rows = [row for row in _evening_rows("margin", LAST, MANY) + _evening_rows("margin", NEXT, MANY) if row["DATE"][:10] == NEXT or row["SCODE"] not in less]
        vendor = Vendor(rows)
        vendor.page = 500
        code = script.run("fetch", "--allow-network", "--table", "margin", "--start", start, "--end", end, vendor=vendor)
        return code, sorted(path.name[:10] for path in (tmp_path / "raw/margin").iterdir())
    script.fetch_shanghai = lambda *what: 0
    stored = _before(LAST, 2)
    assert fetch("2024-10-15 10:00:00", MANY[:5]) == (4, [stored, NEXT])                 # the 14th is measured by the 9th
    assert f"margin {LAST}: SH has 155 rows, {stored} 160{_believed(LAST)}; not stored as final" in capsys.readouterr().out
    assert [path.name for path in (tmp_path / "raw/not_final/margin").iterdir()] == [f"{LAST}_2024-10-15T100000.json.gz"]
    assert fetch("2024-10-17 23:59:00", MANY[:5]) == (4, [stored, NEXT])
    assert fetch("2024-10-18 10:00:00", MANY[:6]) == (4, [stored, NEXT])                 # another number than before
    assert fetch("2024-10-18 11:00:00", MANY[:6]) == (0, [stored, LAST, NEXT])


def test_what_lies_further_back_than_an_evening_reads_is_named_until_it_is_stored(script, tonight, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "JUDGED", 3)
    _evening(tonight, _all_rows())                                                      # handed on up to the 10th
    day = "2024-10-18"
    _, said, vendor = _evening(tonight, _all_rows(day), day)
    one = said["tables"]["margin"]
    assert _asked(vendor, "margin") == ["(DATE='2024-10-16')", "(DATE='2024-10-17')"]
    assert not one["complete"] and f"3 sessions since {LAST} lie further back than an evening reads, to 2024-10-15" in one["why not"]
    for d in (LAST, "2024-10-14", "2024-10-15"):
        script.store(script.answer_path(tmp_path / "raw", "margin", (d, d)), _evening_rows("margin", d, MANY), "margin")
    assert tonight(_all_rows(day), f"{day} 23:02:00", day)[1]["tables"]["margin"]["settled"]


def test_an_evening_that_was_not_whole_is_not_what_the_next_is_held_against(second):
    second(_drop("unusual", TWENTY[:5]))                                              # five lost: nothing of it is used
    one = second(_drop("unusual", TWENTY[:5]), day="2024-10-15")[1]["tables"]["unusual"]
    assert not one["complete"]
    one = second(_drop("unusual", TWENTY[:5]), day="2024-10-15", at="22:31:00")[1]["tables"]["unusual"]
    assert not one["complete"] and "5 rows that were stored before are gone" in one["why not"]


def test_a_question_without_an_answer_is_not_a_day_without_events(tonight):
    def busy(answer, asked):
        return {"message": "busy", "result": None}
    code, said, vendor = tonight(_all_rows(), f"{LAST} 22:00:00", serve=busy)
    assert code == 4 and len(vendor.asked) == 2 and not any(one["complete"] for one in said["tables"].values())
    assert "busy" in said["tables"]["block_trades"]["failed"][0] and "not asked" in said["tables"]["margin"]["failed"][0]
    assert said["tables"]["unusual"]["sessions"][LAST] == {"published": False, "why": "not read", "readings": []}


@pytest.mark.parametrize("days", [(2, 1), (1,)])
def test_half_an_exchange_does_not_pass_an_evening(script, tonight, tmp_path, days):
    """Twice the same rows, and too few of them: measured by what was stored before, never by the other half day."""
    rows, days, older = _all_rows(), [_before(LAST, n) for n in days], _before(LAST, 3)
    rows["margin"] = [row for row in rows["margin"] if row["DATE"][:10] not in days or row["SCODE"] not in MANY[:80]]
    _forget(tmp_path, _before(LAST, 2))
    script.store(script.answer_path(tmp_path / "raw", "margin", (older, older)), _evening_rows("margin", older, MANY), "margin")
    code, said, _ = _evening(tonight, rows)
    one = said["tables"]["margin"]
    assert code == 4 and not one["complete"] and not one["settled"] and {d for d, x in one["sessions"].items() if not x["published"]} == set(days)
    assert all("SH has 80 rows" in one["sessions"][d]["why"] for d in days)


def test_a_session_of_which_one_exchange_is_stored_does_not_settle_an_evening(script, tonight, tmp_path):
    """Stored too early with Shanghai alone, and read the same way in the evening."""
    rows, day = _all_rows(), _before(LAST)
    rows["margin"] = [row for row in rows["margin"] if row["DATE"][:10] != day or row["SCODE"][0] == "6"]
    script.store(script.answer_path(tmp_path / "raw", "margin", (day, day)), _evening_rows("margin", day, MANY[:160]), "margin")
    code, said, _ = _evening(tonight, rows)
    assert code == 4 and not said["tables"]["margin"]["complete"] and said["tables"]["margin"]["sessions"][day]["why"] == f"SZ has 0 rows, {_before(LAST, 2)} 160"


def test_fetch_does_not_store_a_session_with_one_exchange(script, tmp_path, capsys):
    rows = _margin(CODES, "2024-10-08") + _margin(CODES[3:], "2024-10-09")
    monday = ("fetch", "--allow-network", "--table", "margin", "--start", "2024-10-08", "--end", "2024-10-09")
    script.fetch_shanghai = lambda *what: 0
    assert script.run(*monday, vendor=Vendor(rows)) == 4
    assert [path.name for path in (tmp_path / "raw/margin").iterdir()] == ["2024-10-08.json.gz"] and "margin 2024-10-09: {'SH': 2, 'SZ': 0}, one exchange has no row" in capsys.readouterr().out
    assert script.run(*monday, vendor=Vendor(rows + _margin(CODES[:3], "2024-10-09"))) == 0 and len(list((tmp_path / "raw/margin").iterdir())) == 2


@pytest.mark.parametrize("fewer_first", [True, False])
def test_margin_that_nobody_stored_needs_two_readings_with_the_same_rows(tonight, fewer_first):
    rows, fewer = _all_rows(), _all_rows()
    _drop("margin", MANY[:1], day=_before(LAST))(fewer)
    for change, at in zip((fewer, rows) if fewer_first else (rows, fewer), ("22:00:00", "22:31:00")):
        one = tonight(change, f"{LAST} {at}")[1]["tables"]["margin"]
    assert not one["complete"] and ("more rows than in the reading before" if fewer_first else "rows of the reading before are gone") in one["why not"]
    assert tonight(change, f"{LAST} 23:02:00")[1]["tables"]["margin"]["settled"]


def test_margin_that_is_not_there_yet_is_not_read(second):
    code, said, _ = second(lambda rows: rows.update(margin=[row for row in rows["margin"] if row["DATE"][:10] < LAST]))
    one = said["tables"]["margin"]
    assert not one["complete"] and "was not read" in one["why not"] and not one["sessions"][LAST]["published"] and len(one["failed"]) == 1


def test_an_evening_of_a_day_without_trading_is_refused(tonight):
    with pytest.raises(SystemExit) as refused:
        tonight(_all_rows(), f"{LAST} 22:00:00", day="2024-10-12")
    assert refused.value.code == 2


SINCE = "2024-08-05"                                                                  # 70 days before the 14th


@pytest.fixture
def check(script, tonight, tmp_path):
    """The monthly check on the morning of the 14th, against what was fetched once under raw/."""
    days = [day for day in _before_all(NEXT) if day >= SINCE]
    for day in [_before(SINCE), *days]:
        path = script.answer_path(tmp_path / "raw", "margin", (day, day))
        path.unlink(missing_ok=True)
        script.store(path, _evening_rows("margin", day, MANY, RZYE=1.0), "margin")

    def run(change=lambda row: row, at=f"{NEXT} 10:00:00", serve=lambda answer, asked: answer, takes=0):
        rows = [new for day in days for row in _evening_rows("margin", day, MANY, RZYE=1.0) if (new := change(row))]
        return (*tonight({"margin": rows}, at, NEXT, "margin", serve, takes=takes), rows, days)
    return run


def _before_all(day):
    return [f"{d.date()}" for d in DAYS if f"{d.date()}" < day]


def test_once_a_month_all_seventy_days_of_margin_are_compared(check):
    code, said, vendor, _, days = check(lambda row: {**row, "RZYE": 2.0} if (row["SCODE"], row["DATE"][:10]) == ("600003", "2024-09-02") else row)
    assert code == 0 and said["complete"] and list(said["sessions"]) == days and len(vendor.asked) == len(days) == said["requests"]
    assert said["began"] == f"{NEXT}T10:00:00+08:00" and said["sessions"]["2024-09-02"]["changed"] == [{"row": "600003.SH 2024-09-02", "RZYE": [1.0, 2.0]}]
    assert sum(len(one["changed"]) + len(one["gone"]) for one in said["sessions"].values()) == 1 and all(one["compared with"] for one in said["sessions"].values())


@pytest.mark.parametrize(("codes", "complete"), [([*MANY[:2], *MANY[160:162]], True), ([*MANY[:3], *MANY[160:163]], True)])
def test_rows_that_are_gone_are_asked_for_again_at_once_and_named(check, codes, complete):
    code, said, vendor, _, days = check(lambda row: None if row["SCODE"] in codes and row["DATE"][:10] == "2024-09-02" else row)
    assert (code == 0) is said["complete"] is complete and len(vendor.asked) == len(days) + 1
    assert said["sessions"]["2024-09-02"]["gone"] == [f"{name}.{'SH' if name[0] == '6' else 'SZ'} 2024-09-02" for name in codes]


def test_a_check_counts_all_rows_that_are_gone_together(check):
    """Two of an exchange a day, which is no fall: ten in five days pass, one more does not."""
    days = _before_all(NEXT)[-5:]
    code, said, *_ = check(_less(MANY[:2], *days))
    assert code == 0 and said["complete"] and len(said["rows gone"]) == 10 and all(one["passed"] == NEXT for one in said["rows gone"])
    code, said, *_ = check(lambda row: _less(MANY[:2], *days)(row) and _less(MANY[160:161], "2024-09-02")(row), at=f"{NEXT} 11:00:00")
    assert code == 4 and "11 rows of the last 70 days are gone together, more than 10" in said["why not"] and "000001.SZ 2024-09-02" in said["why not"]
    assert [one["since"][11:16] for one in sorted(said["rows gone"], key=lambda one: one["since"])] == ["10:00"] * 10 + ["11:00"]
    code, said, *_ = check(_less(MANY[:2], *days[:2]), at=f"{NEXT} 12:00:00")
    assert code == 0 and len(said["rows gone"]) == 4                                   # what came back does not count


def test_a_check_that_was_cut_short_is_none(check):
    code, said, vendor, _, days = check(serve=lambda answer, asked: {"message": "busy", "result": None} if asked > 5 else answer)
    assert code == 4 and not said["complete"] and len(said["sessions"]) == 5 and "busy" in said["why not"]


def _less(codes, *days):
    return lambda row: None if row["SCODE"] in codes and row["DATE"][:10] in days else row


def test_a_check_whose_two_readings_lack_other_rows_is_none(check):
    days = [day for day in _before_all(NEXT) if day >= SINCE]

    def other(answer, asked):                                                         # of the last session: first one stock is not there, then another
        gone = {len(days): "600000", len(days) + 1: "600001"}.get(asked)
        rows = [row for row in answer["result"]["data"] if row["SCODE"] != gone]
        return {**answer, "result": {**answer["result"], "count": len(rows), "data": rows}}
    code, said, vendor, *_ = check(serve=other)
    assert code == 4 and not said["complete"] and said["why not"] == f"{LAST}: two readings lack other rows" and len(vendor.asked) == len(days) + 1


def _forget(tmp_path, *days):
    for day in days:
        (tmp_path / f"raw/margin/{day}.json.gz").unlink()


def test_a_session_that_is_stored_nowhere_is_read_by_two_calls_half_an_hour_apart(check, tmp_path):
    _forget(tmp_path, LAST)
    code, said, _, _, days = check()
    assert code == 4 and not said["complete"] and said["why not"].startswith(f"{LAST}: nothing is stored to compare it with") and said["ask again from"] == f"{NEXT}T10:30:00+08:00"
    assert list(said["sessions"]) == days and [d for d, one in said["sessions"].items() if "why not" in one] == [LAST]
    assert check(at=f"{NEXT} 10:29:59")[0] == 4
    code, said, *_ = check(at=f"{NEXT} 10:30:00")
    assert code == 0 and said["complete"] and said["sessions"][LAST]["compared with"].endswith("_100000.json.gz")


def test_the_half_hour_of_a_check_runs_from_the_end_of_an_answer_to_the_next_question(check, tmp_path):
    _forget(tmp_path, LAST)
    first = check(takes=60)[1]                                                        # a minute for each session, and the last one is asked for last
    assert pd.Timestamp(first["ask again from"]) == pd.Timestamp(first["ended"]) + pd.Timedelta(minutes=30)
    assert check(at=f"{NEXT} 10:30:59", takes=60)[0] == 4 and check(at=f"{NEXT} 11:30:00")[0] == 0


@pytest.mark.parametrize("fewer_first", [True, False])
def test_two_calls_that_do_not_have_the_same_rows_do_not_stand_for_each_other(check, tmp_path, fewer_first):
    _forget(tmp_path, LAST)
    whole, fewer = (lambda row: row), _less(["600000"], LAST)
    for change, at in zip((fewer, whole) if fewer_first else (whole, fewer), ("10:00:00", "10:31:00")):
        code, said, *_ = check(change, at=f"{NEXT} {at}")
    assert code == 4 and "of the reading before are gone" in said["why not"]
    assert check(whole if fewer_first else fewer, at=f"{NEXT} 11:02:00")[0] == 0


def test_half_an_exchange_does_not_pass_a_check_however_often_it_is_read(check, tmp_path):
    days = [_before(NEXT, n) for n in (3, 2, 1)]
    _forget(tmp_path, *days)
    half = _less(MANY[:80], *days)
    for at in ("10:00:00", "10:31:00"):
        code, said, *_ = check(half, at=f"{NEXT} {at}")
    stored = _before(NEXT, 4)
    assert code == 4 and [d for d, one in said["sessions"].items() if "why not" in one] == days
    assert all(said["sessions"][d]["why not"] == f"SH has 80 rows, {stored} 160{_believed(d)}" for d in days)         # never by a day that was not judged itself


def test_without_one_stored_session_nothing_is_judged(check, tonight, tmp_path):
    _forget(tmp_path, *(path.name[:10] for path in (tmp_path / "raw/margin").iterdir()))
    for at in ("10:00:00", "10:31:00"):
        code, said, *_ = check(at=f"{NEXT} {at}")
    assert code == 4 and all("no earlier session is stored or judged" in one["why not"] for one in said["sessions"].values()) and "sessions more" in said["why not"]
    one = _evening(tonight, _all_rows(NEXT), NEXT)[1]["tables"]["margin"]
    assert not one["complete"] and not one["settled"] and "no earlier session is stored or judged" in one["why not"] and "fetch" not in one["why not"] and not any(x["published"] for x in one["sessions"].values())


def test_a_check_is_held_against_answers_that_were_judged(check, tonight):
    """The evening read half of Shanghai for the session before: it is stored, and nothing is measured by it."""
    half = _all_rows()
    half["margin"] = [row for row in half["margin"] if _less(MANY[:80], _before(LAST))(row)]
    assert not _evening(tonight, half)[1]["tables"]["margin"]["complete"]
    _, said, *_ = check()
    assert said["complete"] and "/raw/margin/" in said["sessions"][_before(LAST)]["compared with"]
    after = {**_all_rows(NEXT), "margin": [row for day in _before_all(NEXT) for row in _evening_rows("margin", day, MANY, RZYE=1.0)]}
    assert _evening(tonight, after, NEXT)[1]["tables"]["margin"]["settled"]
    _, said, *_ = check(at=f"{NEXT} 23:30:00")
    assert said["complete"] and all("/out/" in one["compared with"] for one in said["sessions"].values())


@pytest.mark.parametrize("what", ["margin", "evening"])
def test_a_folder_of_answers_that_does_not_exist_is_refused(script, tmp_path, capsys, what):
    vendor = Vendor([])
    with pytest.raises(SystemExit) as refused:
        script.run(what, "--allow-network", "--day", "2024-10-10", "--out", str(tmp_path / "out"), "--raw", str(tmp_path / "nowhere"), vendor=vendor)
    assert refused.value.code == 2 and not vendor.asked and not (tmp_path / "out").exists() and "nowhere" in capsys.readouterr().err


def test_the_first_session_of_a_check_is_measured_by_the_one_before_the_seventy_days(check, tmp_path):
    _forget(tmp_path, SINCE)
    assert [check(at=f"{NEXT} {at}")[0] for at in ("10:00:00", "10:31:00")] == [4, 0]


def test_the_first_session_of_a_check_may_be_measured_by_what_is_stored_of_it(check, tmp_path):
    _forget(tmp_path, _before(SINCE))
    assert check()[0] == 0


def test_a_check_uses_no_answers_of_later_evenings_than_its_own(tonight, script, tmp_path):
    """The check of the 11th, run when the evening of the 14th had read the 10th again."""
    for day in [d for d in _before_all(LAST) if d >= _before(SINCE, 5)]:
        script.answer_path(tmp_path / "raw", "margin", (day, day)).unlink(missing_ok=True)
        script.store(script.answer_path(tmp_path / "raw", "margin", (day, day)), _evening_rows("margin", day, MANY), "margin")
    _evening(tonight, _all_rows())
    later = {**_all_rows(NEXT), "margin": [{**row, "RZYE": 9.0} for row in _all_rows(NEXT)["margin"]]}
    assert _evening(tonight, later, NEXT)[1]["tables"]["margin"]["settled"]
    said = tonight(later, "2024-10-15 11:00:00", LAST, "margin")[1]["sessions"]
    assert f"/{LAST}_margin_" in said["2024-10-10"]["compared with"] and said["2024-10-10"]["changed"][0]["RZYE"] == [None, 9.0]


def test_the_rows_that_a_check_counts_by_are_those_that_are_stored(tonight, script, tmp_path):
    """Three of a hundred are gone twice: few enough by their number, too many for the 98 %."""
    codes, last = [*MANY[:100], *MANY[160:]], _before(LAST)
    for path in (tmp_path / "raw/margin").iterdir():
        path.unlink()
    days = [d for d in _before_all(LAST) if d >= "2024-07-26"]
    for day in days:
        script.store(script.answer_path(tmp_path / "raw", "margin", (day, day)), _evening_rows("margin", day, codes), "margin")
    rows = [row for day in days for row in _evening_rows("margin", day, codes) if day != last or row["SCODE"] not in MANY[:3]]
    code, said, _ = tonight({"margin": rows}, f"{LAST} 10:00:00", LAST, "margin")
    assert code == 4 and len(said["sessions"][last]["gone"]) == 3 and said["why not"] == f"{last}: SH has 97 rows, {_before(LAST, 2)} 100{_believed(last)}"


@pytest.mark.parametrize("at", ["23:30:00", "next"])
def test_a_check_is_no_reading_of_the_evening(check, tonight, tmp_path, at):
    """Run when the evening is settled, or after it ended: the evening stays what it was, and nothing is asked again."""
    rows = {**_all_rows(NEXT), "margin": [row for day in _before_all(NEXT) for row in _evening_rows("margin", day, MANY, RZYE=1.0)]}
    before = _evening(tonight, rows, NEXT)[1]["tables"]
    at = f"{NEXT} {at}" if at != "next" else "2024-10-15 11:00:00"
    assert check(lambda row: {**row, "RZYE": 2.0}, at=at)[0] == 0
    code, said, vendor = tonight(rows, f"{at[:10]} 23:59:00", NEXT)
    assert code == 0 and not vendor.asked and said["tables"] == before
    assert len({path.name.split("_")[1] for path in (tmp_path / "out").glob("*/*.json.gz")} & {"margin", "margin-whole"}) == 2
    one = _evening(tonight, {**_all_rows("2024-10-15"), "margin": [{**row, "RZYE": 2.0} for row in rows["margin"]] + _evening_rows("margin", NEXT, MANY)}, "2024-10-15")[1]["tables"]["margin"]
    assert one["settled"] and any("_margin-whole_2024-09-02_" in path for path in one["files"])        # it goes on with the next one


def test_a_check_is_held_against_the_newest_of_several_judged_answers(check):
    def priced(at, price):
        said = check(lambda row: {**row, "RZYE": price} if (row["SCODE"], row["DATE"][:10]) == ("600003", LAST) else row, at=f"{NEXT} {at}")[1]
        return [one["RZYE"] for one in said["sessions"][LAST]["changed"]]
    assert [priced("10:00:00", 2.0), priced("11:00:00", 3.0), priced("12:00:00", 3.0)] == [[[1.0, 2.0]], [[2.0, 3.0]], []]


def test_what_a_check_found_goes_on_with_the_next_evening_and_only_once(check, tonight):
    _evening(tonight, _all_rows())
    _, _, _, margin, days = check(lambda row: {**row, "RZYE": 2.0} if row["DATE"][:10] == "2024-09-02" else row)
    one = _evening(tonight, {**_all_rows(NEXT), "margin": margin}, NEXT)[1]["tables"]["margin"]
    assert one["complete"] and one["settled"] and one["checked whole"] == f"{NEXT}T10:00:00+08:00" and one["from"] == SINCE
    named = sorted(re.search(r"_margin(?:-whole)?_([\d-]+)_", path).group(1) for path in one["files"])
    assert named == days and all(one["sessions"][day]["published"] for day in days)
    after = "2024-10-15"
    rows = _all_rows(after)
    one = _evening(tonight, {**rows, "margin": margin + _evening_rows("margin", NEXT, MANY)}, after)[1]["tables"]["margin"]
    assert one["complete"] and one["checked whole"] == f"{NEXT}T10:00:00+08:00" and one["from"] == LAST and len(one["files"]) == 2


@pytest.mark.parametrize("content", ["", '{"day": "2024-10-11", "comp', "[]", "{}"])
@pytest.mark.parametrize("kind", ["status", "whole"])
def test_a_broken_file_is_named(tonight, check, tmp_path, kind, content):
    _evening(tonight, _all_rows())
    check()
    broken = max((tmp_path / "out").glob(f"*/*_{kind}_*.json"))
    broken.write_text(content)
    for what in ((lambda: tonight(_all_rows(NEXT), f"{NEXT} 22:00:00", NEXT)), check):
        with pytest.raises(SystemExit, match=re.escape(str(broken))):
            what()


def test_a_status_file_is_there_as_a_whole_or_not_at_all(script, tonight, check, tmp_path, monkeypatch):
    def killed(*what, **how):
        raise KeyboardInterrupt
    _evening(tonight, _all_rows())
    there = set((tmp_path / "out").rglob("*.json"))
    replace = script.os.replace
    for what in ((lambda: tonight(_all_rows(NEXT), f"{NEXT} 22:00:00", NEXT)), check):
        monkeypatch.setattr(script.os, "replace", lambda a, b: replace(a, b) if str(b).endswith(".gz") else killed())
        with pytest.raises(KeyboardInterrupt):
            what()
        assert set((tmp_path / "out").rglob("*.json")) == there                        # the answers are there, and nothing that speaks of them
        monkeypatch.setattr(script.os, "replace", replace)
    assert tonight(_all_rows(NEXT), f"{NEXT} 22:31:00", NEXT)[0] == 0                   # and the next call goes on
    status = next(iter(there))
    with pytest.raises(FileExistsError):
        script.write_down(status, {})


def test_every_time_in_the_files_is_whole_seconds_in_china(script, check, tonight, tmp_path):
    check()
    _evening(tonight, _all_rows(NEXT), NEXT)
    texts = [path.read_text() for path in (tmp_path / "out").rglob("*.json")]
    texts += [script.gzip.decompress(path.read_bytes()).decode().partition('"rows"')[0] for path in (tmp_path / "out").rglob("*.json.gz")]
    times = [at for text in texts for at in re.findall(r'"(\d{4}-\d\d-\d\d[T ][^"]+)"', text)]
    assert len(times) > 50 and all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+08:00", at) for at in times), set(times)
    assert {"retrieved_at", "newest entry"} <= set(re.findall(r'"([^"]+)": "\d{4}-\d\d-\d\dT', " ".join(texts)))


def test_times_are_whole_seconds_in_china(script, tonight):
    """The program that reads the status file knows no other form."""
    assert script.china_now().microsecond == 0
    tonight(_all_rows(), f"{LAST} 22:00:00.250296")
    said = tonight(_all_rows(), f"{LAST} 22:45:10.7")[1]
    times = [one["began"] for one in said["tables"].values()] + [run[at] for one in said["tables"].values() for x in one["sessions"].values() for run in x["readings"]
                                                                  for at in ("first began", "first ended", "last began", "last ended")]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+08:00", at) for at in times)


def test_a_check_that_failed_is_not_spoken_of(check, tonight):
    check(serve=lambda answer, asked: {"message": "busy", "result": None} if asked > 5 else answer)
    one = _evening(tonight, _all_rows(NEXT), NEXT)[1]["tables"]["margin"]
    assert one["complete"] and "checked whole" not in one and len(one["files"]) == 5          # of the last five sessions, all from tonight


def test_a_check_asks_for_the_reason_from_its_first_day_on(script, check, monkeypatch):
    asked = []
    monkeypatch.setattr(script, "check_window", lambda start, end: asked.append((start, end)))
    check()
    assert asked == [(_before(SINCE, 5), LAST)]                                       # the sessions that may measure the first one included


def test_an_evening_without_a_check_does_not_speak_of_one(tonight):
    assert "checked whole" not in _evening(tonight, _all_rows())[1]["tables"]["margin"]


def test_an_answer_that_is_there_is_never_written_over(script, tmp_path):
    script.store(tmp_path / "a.json.gz", [], "holders")
    held = (tmp_path / "a.json.gz").read_bytes()
    with pytest.raises(FileExistsError):
        script.store(tmp_path / "a.json.gz", [_notice("2024-09-30")], "holders")
    assert (tmp_path / "a.json.gz").read_bytes() == held and len(list(tmp_path.iterdir())) == 2          # and the calendar


def test_an_evening_stops_at_the_first_refusal(script, tmp_path, monkeypatch):
    asked = []

    class Refusing:
        def get_json(self, url, params=None):
            asked.append(params)
            return FetchOutcome(ok=False, endpoint=url, retry_class="RATE_LIMITED", error="HTTP 429")
    monkeypatch.setattr(script, "HttpClient", lambda **how: Refusing())
    assert script.evening(list(TABLES), DAYS, pd.Timestamp(LAST), tmp_path / "out", tmp_path / "raw", script.Vendor()) == 4 and len(asked) == 1
    said = json.loads(next((tmp_path / "out").rglob("*_status_*.json")).read_text())
    assert not any(one["complete"] or one["settled"] for one in said["tables"].values())


class Flaky(Vendor):
    """Answers as the vendor does, but for the requests that ``plan`` names by their number."""

    def __init__(self, rows, plan, **changes):
        super().__init__(rows)
        self.plan, self.changes = plan, changes

    def get_json(self, url, params=None):
        if (answer := self.plan.get(len(self.asked) + 1)) is not None:
            self.asked.append(params)
            return answer(url)
        return super().get_json(url, params)

    @property
    def pages(self):
        return [int(one["pageNumber"]) for one in self.asked]


TEN = [_notice(f"2024-09-{day:02d}") for day in range(10, 22)]                        # twelve rows, six pages


@pytest.fixture
def patient(script, monkeypatch):
    """(what a vendor with this plan gives for one question, the waits); ``how``: what the program's own Vendor is told."""
    waits = []
    monkeypatch.setattr(script, "AGAIN_AFTER", script.as_written)
    monkeypatch.setattr(script.time, "sleep", waits.append)

    def run(plan, rows=TEN, questions=1, **how):
        client = plan if isinstance(plan, Vendor) else Flaky(rows, plan)
        monkeypatch.setattr(script, "HttpClient", lambda **what: client)
        vendor = script.Vendor(3.0, 2, **how)
        vendor.fake, vendor.waits = client, waits
        vendor.run = lambda: [vendor.ask("holders", ("2024-09-01", "2024-09-30")) for _ in range(questions)]
        return vendor
    return run


@pytest.mark.parametrize("no_answer", [_silent(), _silent("ConnectionError: reset"), _silent("HTTP 502"), _silent("HTTP 503"), _silent("json decode: x", "PERMANENT", '{"result": {"da'), _silent("json decode: x", "PERMANENT", "")])
def test_a_page_without_an_answer_is_asked_for_again_and_those_before_it_are_kept(patient, no_answer, capsys):
    vendor = patient({3: no_answer})
    assert vendor.run() == [TEN] and vendor.fake.pages == [1, 2, 3, 3, 4, 5, 6] and vendor.waits == [5] and vendor.silent == [3]
    assert "page 3: did not answer: " in (said := capsys.readouterr().out) and "asked for again in 5 seconds" in said and "REFUSED" not in said


def test_a_page_is_asked_for_three_times_more_and_then_no_more(script, patient, capsys):
    vendor = patient(dict.fromkeys((3, 4, 5), _silent()))
    assert vendor.run() == [TEN] and vendor.fake.pages == [1, 2, 3, 3, 3, 3, 4, 5, 6] and vendor.waits == [5, 20, 60]
    vendor = patient(dict.fromkeys((3, 4, 5, 6), _silent()))
    with pytest.raises(script.Stopped, match=r"^stopped after 4 failures in a row, the last one: RPT_SHARE_HOLDER_INCREASE .* page 3: did not answer: TRANSIENT ReadTimeout"):
        vendor.run()
    assert vendor.fake.pages == [1, 2, 3, 3, 3, 3] and "REFUSED" not in capsys.readouterr().out


@pytest.mark.parametrize(("sixth", "among", "ends"), [(None, None, False), (20, None, True), (120, None, True), (20, 100, True), (100, 100, True), (101, 100, False)])
def test_the_sixth_page_without_an_answer_ends_a_reading(script, patient, sixth, among, ends):
    """Of an evening altogether; of the commands that ask hundreds of pages among the last hundred."""
    vendor = patient(dict.fromkeys((1, 3, 5, 10, 12, *([sixth] if sixth else [])), _silent()), questions=20, among=among)
    if not ends:
        assert vendor.run() == [TEN] * 20 and vendor.requests == 125 + (sixth is not None)
    else:
        with pytest.raises(script.Stopped, match=f"^stopped after 6 failures {'among the last 100 requests' if among else 'altogether'}, the last one: .*did not answer"):
            vendor.run()
        assert vendor.requests == sixth


@pytest.mark.parametrize(("refusal", "code"), [
    (_silent("HTTP 401", "ENTITLEMENT"), "401"), (_silent("HTTP 403", "ENTITLEMENT"), "403"), (_silent("HTTP 429", "RATE_LIMITED"), "429"), (_silent("HTTP 501", "RATE_LIMITED"), "501"),
    (_silent("HTTP 555"), "555"), (_silent("HTTP 302", "PERMANENT"), "302"), (_silent("HTTP 451", "PERMANENT"), "451"), (_silent("HTTP 456", "PERMANENT"), "456"),
    (_silent("json decode: Expecting value", "PERMANENT", "<html>too fast</html>"), "words-instead-of-data"), (lambda url: FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload="busy"), "words-instead-of-data")])
def test_a_refusal_on_a_later_page_ends_the_reading_at_once(script, patient, refusal, code, capsys):
    vendor = patient({2: _silent(), 7: refusal})                                       # the page before it did not answer once
    with pytest.raises(script.Stopped, match="^stopped after 1 failures in a row, the last one: refused: .* page 6: "):
        vendor.run()
    assert vendor.fake.pages == [1, 2, 2, 3, 4, 5, 6] and vendor.waits == [5]
    assert f"REFUSED BY datacenter-web.eastmoney.com: {code}\n" in capsys.readouterr().out


def test_an_evening_tells_a_refusal_from_no_answer_and_names_what_was_not_asked(script, patient, tmp_path):
    rows = [row for day in ("2024-10-10", "2024-10-11") for row in _evening_rows("block_trades", day)]
    for n, (answer, words, silent) in enumerate(((_silent(), "stopped after 4 failures in a row, the last one: ", 4), (_silent("HTTP 429", "RATE_LIMITED"), "stopped after 1 failures in a row, the last one: refused: ", 0))):
        vendor = patient(dict.fromkeys(range(41, 49), answer), rows)
        assert script.evening(["block_trades", "unusual", "margin"], DAYS, pd.Timestamp(LAST), tmp_path / f"out{n}", tmp_path / "raw", vendor) == 4
        said = json.loads(next((tmp_path / f"out{n}").rglob("*_status_*.json")).read_text())
        assert said["without an answer"] == silent and "failed" not in said["tables"]["block_trades"] and len(said["tables"]["block_trades"]["files"]) == 1
        assert words in said["tables"]["unusual"]["failed"][0] and all(x.endswith("not asked, the source failed before") for x in said["tables"]["margin"]["failed"])


@pytest.mark.parametrize("again", [False, True])
def test_a_table_that_moves_while_a_page_is_asked_again_is_begun_again_once(script, patient, again):
    """A thirteenth row comes while page 3 does not answer: the number that the vendor declares is another one then."""
    class Moving(Flaky):
        def get_json(self, url, params=None):
            answer = super().get_json(url, params)
            if len(self.asked) == 3 or (again and len(self.asked) == 6):
                self.rows = [*self.rows, _notice(f"2024-09-{19 + len(self.asked)}")]
            return answer
    vendor = patient(Moving(TEN, {3: _silent()}))
    if again:
        with pytest.raises(script.DatacenterError, match="vendor declared 13 rows, now 14") as no:
            vendor.run()
        assert not isinstance(no.value, script.Stopped) and vendor.fake.pages == [1, 2, 3, 3, 1, 2, 3]
    else:
        assert len(vendor.run()[0]) == 13 and vendor.fake.pages == [1, 2, 3, 3, 1, 2, 3, 4, 5, 6, 7]


def test_a_row_that_comes_twice_begins_the_question_again(patient):
    """The table moved by a page while it was read, and still declares the same number of rows."""
    class Doubled(Flaky):
        def get_json(self, url, params=None):
            return super().get_json(url, {**params, "pageNumber": "2"} if len(self.asked) == 2 else params)
    vendor = patient(Doubled(TEN, {}))
    assert vendor.run() == [TEN] and vendor.fake.pages[-6:] == [1, 2, 3, 4, 5, 6] and vendor.requests == 12


def test_another_wrong_answer_is_not_asked_for_again_and_the_second_in_a_row_ends_the_reading(script, patient):
    def busy(url):
        return FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload={"message": "busy", "result": None})
    vendor = patient({2: busy, 9: busy, 10: busy})
    for requests, stopped in ((2, False), (8, None), (9, False), (10, True)):
        if stopped is None:                          # a whole table between them: it is not in a row
            vendor.run()
        else:
            with pytest.raises(script.DatacenterError, match="busy") as no:
                vendor.run()
            assert isinstance(no.value, script.Stopped) is stopped
        assert vendor.requests == requests


@pytest.mark.parametrize(("longest", "lost"), [(None, (18, 19)), (24 * 60, (18, 19)), (24 * 60, ())])
def test_an_evenings_reading_ends_in_time_even_when_every_answer_is_slow(script, patient, monkeypatch, longest, lost):
    clock = [0.0]

    class Slow(Flaky):
        def get_json(self, url, params=None):
            clock[0] += 74
            return super().get_json(url, params)
    monkeypatch.setattr(script.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(script.time, "sleep", lambda wait: clock.__setitem__(0, clock[0] + wait))
    vendor = patient(Slow(TEN, dict.fromkeys(lost, _silent())), questions=6, longest=longest)
    if longest is None:
        assert len(vendor.run()) == 6 and clock[0] > 40 * 60
    else:
        with pytest.raises(script.Stopped, match="^stopped: this reading has taken 2[234] minutes, and another page could end after the 24 that it may take"):
            vendor.run()
        assert 22 * 60 < clock[0] <= 24 * 60


def test_how_long_an_answer_is_waited_for_and_what_ends_which_run(script, tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(script, "HttpClient", lambda **how: made.append(how) or Vendor([]))
    script.Vendor()
    assert made[0]["timeout"] == 75 and made[0]["max_attempts"] == 1 and (script.TOGETHER, script.AMONG, script.LONGEST) == (6, 100, 1440)
    (tmp_path / "raw").mkdir()
    told, real = {}, script.Vendor
    for what in ("evening", "margin", "fetch"):
        monkeypatch.setattr(script, "Vendor", lambda *args, **how: told.__setitem__(what, (*args, how)) or real(*args, **how))
        script.run(what, "--allow-network", *(("--table", "holders", "--start", "2024-09-30", "--end", "2024-10-09") if what == "fetch" else ("--day", "2024-10-10", "--out", str(tmp_path / "out"))), vendor=Vendor([]))
    assert told == {"evening": (3, 2, {"longest": 1440}), "margin": (3, 2, {"among": 100}), "fetch": (1, 3, {"among": 100})}


def test_a_day_that_is_not_over_is_not_stored_as_final(script, tmp_path, monkeypatch):
    clock = type("Clock", (pd.Timestamp,), {"now": staticmethod(lambda tz=None: pd.Timestamp("2024-10-10 23:59", tz="Asia/Shanghai").tz_convert(tz or "Asia/Tokyo"))})
    monkeypatch.setattr(script.pd, "Timestamp", clock)
    vendor = Vendor([_notice("2024-10-08")])
    for what in ("fetch", "again"):
        with pytest.raises(SystemExit) as refused:                                   # in Tokyo it is the next day already
            script.run(what, "--allow-network", "--table", "holders", "--start", "2024-10-01", "--end", "2024-10-10", "--out", str(tmp_path / "x"), vendor=vendor)
        assert refused.value.code == 2 and not vendor.asked
    assert script.run("fetch", "--allow-network", "--table", "holders", "--start", "2024-10-01", "--end", "2024-10-09", vendor=vendor) == 0
    margin = Vendor([row for day in ("2024-10-08", "2024-10-09") for row in _margin(CODES[2:4], day)])
    words = ("fetch", "--allow-network", "--table", "margin", "--start", "2024-10-08", "--end")
    for end, at in (("2024-10-10", "2024-10-11 08:59"), ("2024-10-11", "2024-10-13 12:00")):      # the next session's morning, and a weekend between
        clock.now = staticmethod(lambda tz=None, at=at: pd.Timestamp(at, tz="Asia/Shanghai").tz_convert(tz or "Asia/Tokyo"))
        with pytest.raises(SystemExit) as refused:
            script.run(*words, end, vendor=margin)
        assert refused.value.code == 2 and not margin.asked
    clock.now = staticmethod(lambda tz=None: pd.Timestamp("2024-10-10 09:00", tz="Asia/Shanghai").tz_convert(tz or "Asia/Tokyo"))
    monkeypatch.setattr(script, "fetch_shanghai", lambda *what: 0)
    assert script.run(*words, "2024-10-09", vendor=margin) == 0 and margin.asked


@pytest.mark.parametrize(("name", "row", "retrieved", "good"), [
    ("holders", _notice("2024-10-08"), "2024-10-09T15:59:00+00:00", False), ("holders", _notice("2024-10-08"), "2024-10-09T16:00:00+00:00", True),
    ("margin", None, "2024-10-10T00:59:00+00:00", False), ("margin", None, "2024-10-10T01:00:00+00:00", True)])
def test_an_answer_from_before_its_last_day_was_over_is_not_built(script, tmp_path, monkeypatch, name, row, retrieved, good):
    monkeypatch.setattr(script, "china_now", lambda: pd.Timestamp(retrieved).tz_convert("Asia/Shanghai"))
    day = ("2024-10-01", "2024-10-09") if name == "holders" else ("2024-10-09",) * 2
    script.store(script.answer_path(tmp_path / "raw", name, day), [row] if row else _margin(CODES[:1], day[0]), name)
    words = ("build", "--table", name, "--start", day[0], "--end", day[1], "--out", str(tmp_path / "v1"))
    if good:
        assert script.run(*words) == 0
    else:
        with pytest.raises(SystemExit, match="before its last day was over"):
            script.run(*words)


def test_rows_of_days_that_were_not_asked_for_are_refused(script, tmp_path):
    rows = [_notice("2024-10-08"), _notice("2024-10-10")]
    deaf = Vendor(rows, lambda answer, asked: {"code": 0, "result": {"count": 2, "data": [{name: row[name] for name in TABLES["holders"].columns} for row in rows]}})
    with pytest.raises(DatacenterError, match="rows of other days, e.g. 2024-10-10"):
        flow_tables.fetch(deaf, TABLES["holders"], "2024-10-01", "2024-10-09")
    script.store(script.answer_path(tmp_path / "raw", "holders", ("2024-10-01", "2024-10-09")), rows, "holders")
    with pytest.raises(SystemExit, match="rows of other days, e.g. 2024-10-10"):
        script.run("build", "--table", "holders", "--start", "2024-10-01", "--end", "2024-10-09", "--out", str(tmp_path / "v1"))


@pytest.mark.parametrize("what", ["fetch", "build", "check", "again"])
def test_closed_days_never_go_to_the_folder_of_the_registered_study(script, closed, tmp_path, monkeypatch, what):
    vendor = Vendor([])
    monkeypatch.setattr(script, "RAW", script.REPO / "runtime/nowhere")
    monkeypatch.setattr(script, "HttpClient", lambda **how: vendor)
    monkeypatch.setattr(sys, "argv", ["x", what, "--allow-network", *PERIOD, "--allow-quarantined", "inputs", "--calendar", str(tmp_path / "calendar.parquet"),
                                      "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as refused:
        script.main()
    assert refused.value.code == 2 and not vendor.asked and not closed


def test_one_process_at_a_time_asks_the_vendor_whatever_it_writes_to(script, tmp_path):
    import fcntl
    vendor = Vendor([_notice("2024-10-08")])
    words = ("fetch", "--allow-network", "--table", "holders", "--start", "2024-10-01", "--end", "2024-10-09", "--raw")
    with (tmp_path / "host.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert script.run(*words, str(tmp_path / "a"), vendor=vendor) == 73 and script.run(*words, str(tmp_path / "b"), vendor=vendor) == 73
        assert not vendor.asked
    assert script.run(*words, str(tmp_path / "b"), vendor=vendor) == 0


def test_a_value_that_became_empty_or_appeared_is_a_change():
    table = TABLES["holders"]
    old, name = _notice("2024-10-08"), next(n for n in table.columns if n not in table.key and n != table.date)
    for before, after in ((1.0, None), (None, 1.0)):
        said = flow_tables.difference(table, [({"rows": [{**old, name: before}]}, {"rows": [{**old, name: after}]})])
        assert said["changed"] == 1 and said["changed by column"] == {name: 1} and not said["added"] and not said["removed"]


def test_a_slower_pace_and_an_earlier_stop_can_be_asked_for_but_no_faster_one(script, tmp_path, monkeypatch):
    class Refusing(Vendor):
        def get_json(self, url, params=None):
            self.asked.append(params)
            return FetchOutcome(ok=False, endpoint=url, retry_class="TRANSIENT", error="ReadTimeout")
    monkeypatch.setitem(script.http.HOST_MIN_INTERVAL, "datacenter-web.eastmoney.com", 0.8)
    words, vendor = ("fetch", "--allow-network", "--table", "holders", "--start", "2024-10-01", "--end", "2024-10-09"), Refusing([])
    assert script.run(*words, "--pace", "3", "--failures", "2", vendor=vendor) == 4
    assert len(vendor.asked) == 4 and script.http.HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] == 3
    for what, pace in (("fetch", 1), ("evening", 3), ("margin", 3)):                     # when nothing is said
        other = Refusing([])
        script.run(what, *(words[1:] if what == "fetch" else ("--allow-network", "--day", "2024-10-10")), *(("--out", str(tmp_path / "out")) if what != "fetch" else ()), vendor=other)
        assert len(other.asked) == 4 and script.http.HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] == pace
    for wrong in (("--pace", "0.9"), ("--pace", "nan"), ("--failures", "4"), ("--failures", "0")):
        with pytest.raises(SystemExit) as refused:
            script.run(*words, *wrong, vendor=vendor)
        assert refused.value.code == 2 and len(vendor.asked) == 4
