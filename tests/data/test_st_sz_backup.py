"""ENG_ST33: time-limited backup while the Shenzhen ST register is not read.

The command tests run the real ENG_ST30/ENG_ST31 publish on a small stored market:
the register was last read on 2026-12-22 05:00 China time and does not answer since.
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
import os
import shutil
import signal
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import st_sz_backup as rule
from quantagent.data.ashare.st_announcements import Calendar
from quantagent.data.providers.st_pit import (
    HistoricalSTCoverageError,
    load_historical_st_evidence,
    require_symbol_coverage,
)

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
CAL = Calendar.from_dates(pd.bdate_range("2026-07-20", "2027-12-31"))
READ = "2026-12-21T21:00:30+00:00"                     # 2026-12-22 05:00 China time


def _day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


# --- conditions -------------------------------------------------------------

def test_a_read_before_the_pre_open_settles_only_the_session_before():
    assert rule.settled_session(READ, CAL) == _day("2026-12-21")
    assert rule.settled_session("2026-12-22T01:25:00+00:00", CAL) == _day("2026-12-22")
    assert rule.settled_session("2026-12-20T03:00:00+00:00", CAL) == _day("2026-12-18")      # a Sunday
    with pytest.raises(ValueError, match="time zone"):
        rule.settled_session("2026-12-22 05:00", CAL)


def test_the_limit_is_ten_sessions_and_the_last_day_of_the_registration():
    def problems(settled, as_of):
        return rule.limit_problems(rule.interruption(settled, as_of, CAL))
    assert problems("2026-12-21", "2027-01-04") == []                      # the tenth weekday
    assert "session 11" in problems("2026-12-21", "2027-01-05")[0]
    assert problems("2027-03-29", "2027-03-31") == []
    assert "2027-03-31" in problems("2027-03-29", "2027-04-01")[0]
    with pytest.raises(ValueError, match="calendar"):
        rule.interruption("2027-12-20", "2028-01-03", CAL)


@pytest.mark.parametrize(("taken", "says"), [
    ("2026-12-23T21:01:00+00:00", None),               # 05:01 on the day of the run
    ("2026-12-22T21:01:00+00:00", "not from today"),
    ("2026-12-23T23:30:00+00:00", "not from today"),   # later than now
    (None, "no name list")])
def test_the_name_list_must_be_from_the_day_of_the_run(taken, says):
    found = rule.name_list_problems(taken, "2026-12-23T22:00:00+00:00", _day("2026-12-23"))
    assert (found == []) if says is None else says in found[0]


def test_a_list_taken_before_the_session_opened_does_not_describe_it():
    found = rule.name_list_problems("2026-12-22T21:01:00+00:00", "2026-12-23T08:00:00+00:00",
                                    _day("2026-12-23"))
    assert "before session 2026-12-23 opened" in found[0]


def _marker(month="12", until="2026-12-24", read="2026-12-23T21:05:00+00:00", complete=True, totals=(2,)):
    return {"window": [f"2026-{month}-01", until], "retrieved_at": read, "complete": complete,
            "totals": list(totals), "ids": ["1", "2"]}


@pytest.mark.parametrize(("marker", "good"), [
    (_marker(), True),
    (_marker("11", "2026-11-30", "2026-11-30T21:00:00+00:00"), True),    # read after the month closed
    (_marker("11", "2026-11-30", "2026-11-29T21:00:00+00:00"), False),   # the month was still open
    (_marker("11", "2026-11-28", "2026-12-23T21:05:00+00:00"), False),   # stops before the month's end
    (_marker(complete=False), False),
    (_marker(read="2026-12-22T21:05:00+00:00"), False),                  # yesterday's
    (_marker(until="2026-12-23"), False),                                # not asked up to today
    ({}, False), (None, False),
    (_marker(totals=(None,)), False),                    # the answer was an empty object
    (_marker(totals=(31, None)), False), (_marker(totals=()), False),
    (_marker(totals=(0,)), False)])                      # the month's only query says there are none
def test_every_announcement_query_must_be_complete_and_todays(marker, good):
    assert (rule.crawl_problems({"q_202612": marker}, "2026-12-23T22:00:00+00:00", {}) == []) == good


def test_a_month_may_not_lose_a_notice_and_not_every_query_may_say_none():
    def problems(seen, **markers):
        return rule.crawl_problems(markers, "2026-12-23T22:00:00+00:00", seen)
    full, none = _marker(), _marker(totals=(0,)) | {"ids": []}
    november = _marker("11", "2026-11-30", "2026-11-30T21:00:00+00:00", totals=(0,)) | {"ids": []}
    assert problems({}, a_202612=full, b_202612=none) == []                # one empty query is ordinary
    assert problems({}, a_202612=full, a_202611=november) == [
        "announcements 202611: every query says there are none"]
    assert problems({"a_202612": ["1"], "z_202611": ["9"]}, a_202612=full) == []
    assert "1 notices of an earlier run are gone, e.g. 3" in problems({"a_202612": ["1", "3"]}, a_202612=full)[0]
    assert "no record from today" in problems(None, a_202612=full)[0]


def _rows(*states, symbol="000001.SZ", start="2026-12-21"):
    days = CAL.sessions[CAL.sessions >= start][:len(states)]
    return pd.DataFrame({"symbol": symbol, "trade_date": days, "state": states})


def _truth(*states, **where):
    return _rows(*states, **where).rename(columns={"state": "truth"})


def test_one_contradiction_with_the_last_read_or_a_listed_change_missing_refuses():
    truth = _truth(True, False, False)                 # the read already lists a change on 12-22
    assert rule.agreement_problems(_rows("TRUE", "FALSE", "FALSE"), truth, "2026-12-21") == []
    assert "contradict" in rule.agreement_problems(_rows("FALSE", "FALSE", "FALSE"), truth, "2026-12-21")[0]
    for late in ("TRUE", "UNKNOWN"):
        found = rule.agreement_problems(_rows("TRUE", late, "FALSE"), truth, "2026-12-21")
        assert "change of 000001.SZ on 2026-12-22" in found[0]
    for nothing in (_rows(), _rows("TRUE", symbol="600001.SH")):      # nothing compared is not agreement
        assert rule.agreement_problems(nothing, _truth(True), "2026-12-21") == [
            "there is nothing to compare with the last complete read"]


def _lists(*taken_and_name, symbol="000001.SZ", evening=False):
    return pd.DataFrame([{"symbol": symbol, "name": n, "taken": _day(t), "evening": evening}
                         for t, n in taken_and_name], columns=["symbol", "name", "taken", "evening"]).astype(
                             {"taken": "datetime64[ns]", "evening": bool})


def _backup(rows, lists, journal=None, covered=("000001.SZ",)):
    days = pd.DatetimeIndex(sorted(rows["trade_date"].unique()))
    return list(rule.backup_rows(rows, days, set(covered), lists, CAL, journal)["state"])


def test_a_security_missing_from_the_list_gets_no_row_unless_already_published():
    rows, other = _rows("FALSE", "FALSE"), _lists(("2026-12-23 05:00", "万科"), symbol="000002.SZ")
    assert _backup(rows, other) == ["UNKNOWN", "UNKNOWN"]
    book = pd.DataFrame({"symbol": ["000001.SZ"], "trade_date": [_day("2026-12-21")], "is_st": [False]})
    assert _backup(rows, other, book) == ["FALSE", "UNKNOWN"]


@pytest.mark.parametrize("symbol", ["000001.SZ", "600001.SH", "920001.BJ"])
@pytest.mark.parametrize(("states", "lists", "published"), [
    # sessions 12-21 and 12-22; a list of 05:00 shows the session before
    (("FALSE", "FALSE"), [("2026-12-22 05:00", "平安"), ("2026-12-23 05:00", "平安")], ["FALSE", "FALSE"]),
    (("FALSE", "TRUE"), [("2026-12-22 05:00", "平安"), ("2026-12-23 05:00", "ST平安")], ["FALSE", "TRUE"]),
    # the last list denies the last state: nothing, not even the earlier session
    (("FALSE", "FALSE"), [("2026-12-22 05:00", "平安"), ("2026-12-23 05:00", "ST平安")], ["UNKNOWN"] * 2),
    (("TRUE", "TRUE"), [("2026-12-22 05:00", "ST平安"), ("2026-12-23 05:00", "平安")], ["UNKNOWN"] * 2),
    # its own list denies the earlier state, or there is none and the first later one does
    (("FALSE", "TRUE"), [("2026-12-22 05:00", "ST平安"), ("2026-12-23 05:00", "ST平安")], ["UNKNOWN", "TRUE"]),
    (("FALSE", "TRUE"), [("2026-12-23 05:00", "ST平安")], ["UNKNOWN", "TRUE"]),
    # two lists of one morning disagree; a list without a name; a state nobody knows
    (("FALSE", "FALSE"), [("2026-12-23 05:00", "ST平安"), ("2026-12-23 05:30", "平安")], ["UNKNOWN"] * 2),
    (("FALSE", "FALSE"), [("2026-12-23 05:00", " ")], ["UNKNOWN"] * 2),
    (("FALSE", "UNKNOWN"), [("2026-12-23 05:00", "平安")], ["UNKNOWN"] * 2)])
def test_a_row_needs_the_name_lists_to_show_its_state(symbol, states, lists, published):
    found = _backup(_rows(*states, symbol=symbol), _lists(*lists, symbol=symbol),
                    covered=[symbol] if symbol.endswith("SZ") else [])
    assert found == published


def test_the_register_judges_only_the_sessions_its_read_settles():
    days = CAL.sessions[CAL.sessions >= "2026-12-21"][:3]
    book = pd.DataFrame({"symbol": "000001.SZ", "trade_date": days, "is_st": [False, True, False],
                         "quality_status": rule.UNCOMPARED, "registration": rule.REGISTRATION, "compared_with": "",
                         "register_is_st": pd.Series([pd.NA] * 3, dtype="boolean")})
    out = rule.compare(book, _truth(False, False, True).assign(source="read"), "2026-12-22")
    assert list(out["compared_with"]) == ["read", "read", ""]
    assert list(out["quality_status"]) == [rule.CONFIRMED, rule.CONTRADICTED, rule.UNCOMPARED]
    assert list(rule.wrong_rows(out)["trade_date"]) == [days[1]]
    with pytest.raises(ValueError, match="no state"):
        rule.compare(book, _truth(False).assign(source="read"), "2026-12-22")


def test_lost_register_changes_are_counted():
    book = pd.DataFrame({"code": ["1", "2"], "change_date": [_day("2026-12-01")] * 2,
                         "name_before": ["a", "b"], "name_after": ["STa", "STb"]})
    assert rule.lost_changes(book, book) == 0 and rule.lost_changes(book, book.iloc[:1]) == 1
    assert rule.lost_changes(book.iloc[:1], book) == 0


# --- the commands on a stored market ----------------------------------------

NAMES = {"000001.SZ": "平安", "000002.SZ": "万科", "000004.SZ": "*ST国华", "600001.SH": "邯钢",
         "600002.SH": "ST齐鲁", "920001.BJ": "北一"}
MORNING = [("2026-12-22 05:00", "平安"), ("2026-12-23 05:00", "平安")]


@pytest.mark.parametrize("symbol", ["000001.SZ", "600001.SH", "920001.BJ"])
@pytest.mark.parametrize(("states", "lists", "evening", "published"), [
    # no list of its own for 12-21: that evening's capture decides, not the later list (603360.SH, A4)
    (("FALSE", "TRUE"), [("2026-12-23 05:00", "ST平安")], ("2026-12-21 23:40", "平安"), ["FALSE", "TRUE"]),
    (("FALSE", "TRUE"), [("2026-12-23 05:00", "ST平安")], ("2026-12-21 23:40", "ST平安"), ["UNKNOWN", "TRUE"]),
    (("FALSE", "TRUE"), [("2026-12-23 05:00", "ST平安")], ("2026-12-21 23:40", " "), ["UNKNOWN", "TRUE"]),
    # a blank name is no evidence, even if the lists agree
    (("FALSE", "FALSE"), [("2026-12-23 05:00", "平安")], ("2026-12-21 23:40", " "), ["UNKNOWN", "FALSE"]),
    (("FALSE", "FALSE"), MORNING, ("2026-12-21 16:40", " "), ["UNKNOWN", "FALSE"]),
    # the capture of the last session denies its state: nothing, although every list agrees
    (("FALSE", "FALSE"), MORNING, ("2026-12-22 16:40", "ST平安"), ["UNKNOWN"] * 2),
    # the session has its list, and the capture says otherwise
    (("FALSE", "FALSE"), MORNING, ("2026-12-21 16:40", "ST平安"), ["UNKNOWN", "FALSE"]),
    (("FALSE", "FALSE"), MORNING, ("2026-12-21 16:40", "平安"), ["FALSE", "FALSE"]),
    # one of two lists of the session lacks the name; a capture does not stand in for it
    (("FALSE", "FALSE"), [("2026-12-21 16:00", None), *MORNING], ("2026-12-21 16:40", "平安"), ["UNKNOWN", "FALSE"]),
    # a capture of 12-22 before its opening would be no evidence of 12-22
    (("FALSE", "TRUE"), [("2026-12-23 05:00", "ST平安")], ("2026-12-22 09:00", "平安"), ["FALSE", "TRUE"])])
def test_an_evening_capture_is_evidence_of_its_session(symbol, states, lists, evening, published):
    other = "000009.SZ" if symbol.endswith("SZ") else "600009.SH"             # keeps every list in existence
    known = pd.concat([_lists(*[x for x in lists if x[1] is not None], symbol=symbol),
                       _lists(*[(taken, "其他") for taken, _ in lists], symbol=other),
                       _lists(evening, symbol=symbol, evening=True)], ignore_index=True)
    covered = [symbol] if symbol.endswith("SZ") else []
    assert _backup(_rows(*states, symbol=symbol), known, covered=covered) == published
    # a security that the capture does not name is judged by the lists alone, as before
    lacking = known.assign(symbol=known["symbol"].where(~known["evening"], other))
    lists_only = known[~known["evening"]]
    assert _backup(_rows(*states, symbol=symbol), lacking, covered=covered) == _backup(
        _rows(*states, symbol=symbol), lists_only, covered=covered)


def test_the_names_of_a_capture_lose_the_mark_of_an_ex_date():
    names = rule.evening_names(pd.DataFrame({
        "symbol": ["1", "2", "3"], "security_name": ["XD中力股", "DR*ST国华", "XDST平安"],
        "retrieved_at": ["2026-12-22T15:40:38+00:00", "2026-12-22T15:40:41+00:00", "2026-12-22T15:40:39+00:00"]}))
    assert names["name"].tolist() == ["中力股", "*ST国华", "ST平安"] and names["evening"].all()
    assert set(names["taken"]) == {_day("2026-12-22 23:40:41")}


EXCHANGE = {".SZ": "SZSE", ".SH": "SSE", ".BJ": "BSE"}


class Market:
    """Files as the 06:00 job leaves them, and the commands bound to them."""

    def __init__(self, root: Path, monkeypatch) -> None:
        monkeypatch.syspath_prepend(str(SCRIPTS))
        self.st30 = importlib.import_module("u0_st_announcements")
        self.st31 = importlib.import_module("u0_st_forward")
        self.cmd = importlib.import_module("u0_st_sz_backup")
        self.eod = importlib.import_module("u0_eod_snapshot")
        self.patch, u0 = monkeypatch, root / "u0"
        self.pit, self.cache = u0 / "pit", u0 / "pit/_st_announcements"
        home = self.pit / "_st_sz_backup"
        for module, values in ((self.st30, {"U0": u0}), (self.eod, {"U0": u0}),
                               (self.st31, {"U0": u0, "CACHE": self.pit / "_st_forward",
                                            "ST30_CACHE": self.cache}),
                               (self.cmd, {"PIT": self.pit, "HOME": home, "JOURNAL": home / "journal.parquet",
                                           "STATUS": home / "status.json", "LAST_READ": home / "last_read",
                                           "NOTICES_SEEN": home / "notices_seen.json", "CONFIG": root / "switch.json",
                                           "EVIDENCE": self.pit / "st_pit_evidence.parquet",
                                           "MANIFEST": self.pit / "st_manifest_v2.json"})):
            for name, value in values.items():
                monkeypatch.setattr(module, name, value)
        for folder in ("query", "query_kw", "pdf_text"):
            (self.cache / folder).mkdir(parents=True)
        (self.pit / "_st_forward/instrument_snapshots").mkdir(parents=True)
        pd.DataFrame({"trade_date": CAL.sessions, "is_open": True}).to_parquet(
            self.pit / "trading_calendar.parquet")
        pd.DataFrame({
            "symbol": list(NAMES), "code": [s[:6] for s in NAMES], "name": list(NAMES.values()),
            "exchange": [EXCHANGE[s[-3:]] for s in NAMES], "security_type": "A_share", "status": "listed",
            "origin": "tickflow_live", "listing_date": _day("2010-01-04"), "delisting_date": pd.NaT,
            "source_timestamp": "2026-07-26T11:39:51Z"}).to_parquet(u0 / "security_master.parquet")
        (self.cache / "holdout_result.json").write_text(json.dumps({"acceptance": {"all_pass": False}}))
        (self.cache / "checks_result.json").write_text(json.dumps(
            {"C1": {"pass": False}, "C2": {"pass": True}, "C3": {"sse_pass": True, "bse_pass": False},
             "bse_announcements": 1}))
        pd.DataFrame(columns=["symbol", "effective_start", "effective_end", "st_state", "available_at",
                              "end_available_at", "source", "evidence_id", "start_basis", "end_basis",
                              "start_title", "end_title", "note"]).to_parquet(self.cache / "episodes.parquet")
        (self.pit / "_st_forward/validation_result.json").write_text(
            json.dumps({"acceptance": {"all_pass": True}}))
        self.notices: list[dict] = []
        self.read_register("20261221", "2026-12-20T21:00:30+00:00")
        self.read_register("20261222", READ)
        self.run_at("2026-12-22T21:05:00+00:00", as_of="2026-12-21")
        self.st31.cmd_publish(argparse.Namespace(as_of="2026-12-21"))
        self.last_read = self.files()                      # the table of the last complete read
        self.switch(True)

    def switch(self, enabled, **changes) -> None:
        self.cmd.CONFIG.write_text(json.dumps({"registration": "ENG_ST33", "enabled": enabled,
                                               "decision": "owner, test", **changes}))

    def read_register(self, stamp: str, at: str, extra=()) -> None:
        """A register read: 000004 is under a warning since 2020; ``extra`` = (code, day, before, after)."""
        history = pd.DataFrame([("000004", "2020-05-06", "国华", "*ST国华"), *extra],
                               columns=["code", "change_date", "name_before", "name_after"])
        history["change_date"] = pd.to_datetime(history["change_date"])
        pit_script = importlib.import_module("u0_pit_intervals")
        register = pit_script._st_intervals_from_name_history(
            history, pd.read_parquet(self.pit.parent / "security_master.parquet"), at)
        register["source"], register["retrieved_at"] = "register", at
        register.to_parquet(self.cache / f"szse_register_{stamp}.parquet")
        history.to_parquet(self.cache / f"szse_name_history_{stamp}.parquet")

    def run_at(self, now: str, *, as_of: str, names=None) -> None:
        """The morning's refresh up to the register: `begin`, name list and announcement crawl."""
        self.now, china = pd.Timestamp(now), rule.china_time(now)
        self.patch.setattr(self.cmd, "_now", lambda: self.now)
        if self.cmd.MANIFEST.exists():
            assert self.cmd.cmd_begin(None) == 0
        self.patch.setattr(self.st31, "_default_as_of", lambda: _day(as_of))
        listed = {**NAMES, **(names or {})}
        listed = {s: n for s, n in listed.items() if n}
        pd.DataFrame({"symbol": list(listed), "name": list(listed.values()), "instrument_type": "stock",
                      "listing_date": _day("2010-01-04"), "retrieved_at": now}).to_parquet(
            self.st31._snapshot_files.__globals__["CACHE"] / "instrument_snapshots"
            / f"instruments_{china:%Y%m%dT%H%M%S}.parquet")
        self.crawl()

    def capture(self, session: str, names=None, at=None) -> Path:
        """The evening price capture of ``session``, published as the collector does."""
        folder = self.eod._root() / "published" / session
        folder.mkdir(parents=True)
        shown = {**NAMES, **(names or {})}
        pd.DataFrame({"symbol": list(shown)}).to_parquet(folder / "daily_bars.parquet")
        pd.DataFrame({"symbol": list(shown), "security_name": list(shown.values()), "quality_status": "OK",
                      "retrieved_at": at or f"{session}T08:40:00+00:00"}).to_parquet(folder / "security_evidence.parquet")
        (folder / "manifest.json").write_text(json.dumps(
            {"files": {name: {"sha256": self.eod._sha(folder / name)} for name in self.eod.FILES}}))
        return folder

    def notice(self, symbol: str, day: str, title: str, text="正文", name=None) -> None:
        self.notices.append({"announcementId": str(len(self.notices) + 1), "secCode": symbol[:6],
                             "secName": name or NAMES[symbol], "orgId": symbol, "announcementTitle": title,
                             "announcementTime": int(pd.Timestamp(day, tz="Asia/Shanghai").timestamp() * 1000),
                             "adjunctUrl": "x"})
        (self.cache / f"pdf_text/{len(self.notices)}.json").write_text(json.dumps(
            {"announcementId": str(len(self.notices)), **({"text": text} if text else {"error": "timeout"})}))
        self.crawl()

    def crawl(self) -> None:
        """Every query of every month up to now, read today or on the first day after the month."""
        today = rule.china_time(self.now).normalize()
        for month in pd.date_range("2026-07-01", today, freq="MS"):
            end = month + pd.offsets.MonthEnd(0)
            daily = {"announcementId": f"0{month:%m}", "secCode": "000001", "secName": "平安", "orgId": "x",
                     "announcementTitle": "关于日常事项的公告", "adjunctUrl": "x",
                     "announcementTime": int(pd.Timestamp(month, tz="Asia/Shanghai").timestamp() * 1000)}
            rows = [daily, *(n for n in self.notices if pd.Timestamp(n["announcementTime"], unit="ms",
                                                                     tz="Asia/Shanghai").month == month.month)]
            read = self.now if end >= today else (end + pd.Timedelta(days=1, hours=5)).tz_localize("Asia/Shanghai")
            for plate, first in (("sz", "0"), ("sh", "6"), ("bj", "9")):
                own = [n for n in rows if n["secCode"].startswith(first)]
                for tag in (f"query/{plate}", *(f"query_kw/{plate}_kw{i}" for i in range(3))):
                    held = own if tag.startswith("query/") else []
                    self.answer(f"{tag}_{month:%Y%m}", {"announcements": held, "totalAnnouncement": len(held)},
                                {"window": [str(month.date()), str(min(end, today).date())],
                                 "retrieved_at": read.isoformat()})

    def answer(self, tag: str, page: dict, record: dict) -> None:
        """What ``_crawl_windows`` stores for one answer: an empty object counts as complete."""
        held, total = len(page.get("announcements") or []), int(page.get("totalAnnouncement") or 0)
        (self.cache / f"{tag}_p1.json").write_text(json.dumps(page))
        (self.cache / f"{tag}.done.json").write_text(json.dumps(
            {**record, "total": total, "pages": 1, "complete": held >= total}))

    def publish(self) -> int:
        return self.cmd.cmd_publish(argparse.Namespace())

    def reconcile(self) -> int:
        self.st31.cmd_publish(argparse.Namespace(as_of=None))
        self.last_read = self.files()
        return self.cmd.cmd_reconcile(argparse.Namespace())

    def journal(self) -> pd.DataFrame:
        return pd.read_parquet(self.cmd.JOURNAL)

    def killed(self, call, at: int, how: str) -> int | None:
        """Exit code of ``call`` in a child that gets SIGTERM, or dies, after its ``at``-th file replacement."""
        def child():
            real, seen = os.replace, []

            def replace(source, target):
                real(source, target)
                seen.append(target)
                if len(seen) == at:
                    os._exit(77) if how == "dies" else os.kill(os.getpid(), signal.SIGTERM)
            self.patch.setattr(os, "replace", replace)
            os._exit(call())
        process = multiprocessing.get_context("fork").Process(target=child)
        process.start()
        process.join(120)
        return process.exitcode

    def files(self) -> tuple:
        return self.cmd.EVIDENCE.read_bytes(), self.cmd.MANIFEST.read_bytes()

    def status(self) -> dict:
        return json.loads(self.cmd.STATUS.read_text())

    def st(self, symbol: str, day: str) -> bool:
        from quantagent.data.providers.st_pit import attach_historical_st
        row = pd.DataFrame({"symbol": [symbol], "trade_date": [day]})
        return bool(attach_historical_st(row, load_historical_st_evidence(self.cmd.EVIDENCE))["is_st"][0])


@pytest.fixture()
def market(tmp_path, monkeypatch):
    return Market(tmp_path, monkeypatch)


def _refused(market, words: str, uncovered="2026-12-23") -> None:
    """The table of the last complete read is in force, and the reason is on record."""
    assert market.publish() == 3 and market.files() == market.last_read
    assert market.status()["state"] == "REFUSED"
    assert any(words in r for r in market.status()["reasons"]), market.status()["reasons"]
    with pytest.raises(HistoricalSTCoverageError):
        market.st("000001.SZ", uncovered)


def test_without_the_backup_no_market_is_covered_and_with_it_all_are(market):
    covered = ["2026-12-22", "2026-12-23"]
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    evidence = load_historical_st_evidence(market.cmd.EVIDENCE)
    with pytest.raises(HistoricalSTCoverageError):
        require_symbol_coverage(evidence, list(NAMES), *covered)
    market.notice("000002.SZ", "2026-12-22", "关于公司股票被实施其他风险警示的公告")   # ST from 12-23
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"000002.SZ": "ST万科"})
    assert market.publish() == 0
    require_symbol_coverage(load_historical_st_evidence(market.cmd.EVIDENCE), list(NAMES), *covered)
    assert [market.st("000002.SZ", d) for d in ("2026-12-21", *covered)] == [False, False, True]
    assert market.st("000004.SZ", "2026-12-23") and market.st("600002.SH", "2026-12-23")
    # the rows say where they come from, the older ones still say "register"
    table = pd.read_parquet(market.cmd.EVIDENCE)
    backup = table[table["evidence_id"].eq("sz_backup_ENG_ST33")]
    assert set(backup["symbol"]) == set(NAMES)
    assert backup["start_date"].min() == _day("2026-12-22") and set(backup["source"]) == {rule.SOURCE}
    book = market.journal()
    assert len(book) == 12 and set(book["symbol"]) == set(NAMES) and set(book["quality_status"]) == {rule.UNCOMPARED}
    assert not book[["source", "source_endpoint", "retrieved_at", "available_at"]].isna().any().any()
    manifest = json.loads(market.cmd.MANIFEST.read_text())
    assert manifest["sz_backup"]["session_number"] == 2 and manifest["sz_backup"]["rows"] == 12
    assert manifest["sz_backup"]["decision"] == market.status()["decision"] == "owner, test"
    market.cmd.JOURNAL.unlink()                            # with it a wrong row would be forgotten
    _refused(market, "the journal of the published rows is gone")


@pytest.mark.parametrize("change", [
    {"enabled": False}, {"enabled": "true"}, {"registration": "ENG_ST34"}, {"decision": " "},
    {"decision": True}, {"decision": ["the owner"]}, {"decision": 1}])
def test_the_switch_needs_this_registration_and_a_named_decision(market, change):
    assert market.cmd.cmd_enabled(None) == 0
    market.switch(**{"enabled": True, **change})
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    before = market.files()
    assert market.cmd.cmd_enabled(None) == 1 and market.publish() == 3
    assert market.files() == before and not market.cmd.JOURNAL.exists()
    market.cmd.CONFIG.write_text("[]")                     # not even a record: refused, and on record as refused
    assert market.cmd.cmd_enabled(None) == 1 and market.publish() == 3
    market.cmd.CONFIG.unlink()
    assert market.cmd.cmd_enabled(None) == 1


def test_every_condition_refuses_on_its_own(market):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    marker = market.cache / "query_kw/bj_kw2_202612.done.json"
    record = json.loads(marker.read_text())
    for content in (json.dumps({**record, "complete": False}), "{torn"):
        marker.write_text(content)
        _refused(market, "query_kw/bj_kw2_202612")
    market.crawl()
    market.notice("600001.SH", "2026-12-23", "关于公司股票被实施其他风险警示的公告", text="")
    _refused(market, "text of notice 1")
    market.notices.clear()
    market.crawl()
    market.now = pd.Timestamp("2026-12-24T21:05:00+00:00")                   # the list is a day old
    _refused(market, "name list")


@pytest.mark.parametrize("month", ["2026-11", "2026-12"])
def test_an_empty_answer_of_cninfo_is_not_an_answer(market, month):
    """The crawl calls ``{}`` complete and lets it replace the notice it had stored."""
    market.notice("000002.SZ", f"{month}-20", "关于公司股票被实施其他风险警示的公告")
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    tag, stamp = "query/sz_" + month.replace("-", ""), {"retrieved_at": market.now.isoformat()}
    record = json.loads((market.cache / f"{tag}.done.json").read_text()) | stamp
    market.answer(tag, {}, record)
    _refused(market, f"{tag}: an answer does not say how many")
    market.answer(tag, {"totalAnnouncement": 0}, record)
    _refused(market, f"{tag[-6:]}: every query says there are none")
    # part of the month came back: the notice of the warning is what is missing
    daily = {"announcementId": "0" + month[-2:], "secCode": "000001", "secName": "平安", "orgId": "x",
             "announcementTitle": "x", "announcementTime": 1796000000000, "adjunctUrl": "x"}
    market.answer(tag, {"totalAnnouncement": 1, "announcements": [daily]}, record)
    market.cmd.cmd_begin(None)                                               # a second attempt still knows it
    _refused(market, f"{tag}: 1 notices of an earlier run are gone, e.g. 1")


def test_the_notices_of_earlier_runs_must_be_on_record_today(market):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    seen = json.loads(market.cmd.NOTICES_SEEN.read_text())
    market.cmd.NOTICES_SEEN.write_text(json.dumps(seen | {"at": "2026-12-22T21:05:00+00:00"}))
    _refused(market, "no record from today of the notices")
    market.cmd.NOTICES_SEEN.unlink()
    _refused(market, "no record from today of the notices")


def test_the_eleventh_session_and_a_register_that_lost_a_change_refuse(market):
    market.run_at("2027-01-05T21:05:00+00:00", as_of="2027-01-05")
    _refused(market, "session 11")
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    market.read_register("20261221", "2026-12-20T21:00:30+00:00",
                         extra=[("000002", "2026-12-18", "万科", "万科A")])
    _refused(market, "lacks 1 changes")
    # the read before may lack the same change: every earlier read counts
    market.read_register("20261220", "2026-12-19T21:00:30+00:00",
                         extra=[("000002", "2026-12-17", "万科", "万科B")])
    market.read_register("20261221", "2026-12-20T21:00:30+00:00")
    _refused(market, "lacks 1 changes")


def test_forward_rows_that_contradict_the_last_read_refuse(market):
    market.read_register("20261222", READ, extra=[("000002", "2026-12-15", "万科", "ST万科")])
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    _refused(market, "contradict the last complete read")


def test_a_missed_notice_is_unknown_and_not_a_wrong_row(market):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"000002.SZ": "ST万科"})
    assert market.publish() == 0
    with pytest.raises(HistoricalSTCoverageError):
        market.st("000002.SZ", "2026-12-23")
    assert market.status()["unknown_securities"] == ["000002.SZ"] and not market.st("000001.SZ", "2026-12-23")


def test_a_published_row_that_a_later_run_does_not_reproduce_refuses(market):
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22")
    assert market.publish() == 0
    market.notice("000002.SZ", "2026-12-21", "关于公司股票被实施其他风险警示的公告")   # seen late
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"000002.SZ": "ST万科"})
    _refused(market, "000002.SZ 2026-12-22 was published as not ST, today it is UNKNOWN")


@pytest.mark.parametrize("symbol", list(NAMES))
def test_a_change_the_name_list_shows_and_the_rows_lack_gets_no_row(market, symbol):
    """ST from 12-22, the notice is dated 12-23, the list of 12-23 05:05 already says ST."""
    other = symbol in ("000004.SZ", "600002.SH")                              # these two leave the warning
    name = NAMES[symbol].lstrip("*ST") if other else "ST" + NAMES[symbol]
    title = "关于撤销其他风险警示的公告" if other else "关于公司股票被实施其他风险警示的公告"
    market.notice(symbol, "2026-12-23", title)
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22", names={symbol: name})
    assert market.publish() == 0
    with pytest.raises(HistoricalSTCoverageError):
        market.st(symbol, "2026-12-22")
    assert set(market.journal()["symbol"]) == set(NAMES) - {symbol}
    assert market.status()["unknown_securities"] == [symbol]


@pytest.mark.parametrize("symbol", ["000001.SZ", "600001.SH", "920001.BJ"])
def test_a_security_the_name_list_lacks_gets_no_row_on_any_exchange(market, symbol):
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22", names={symbol: None})
    assert market.publish() == 0
    with pytest.raises(HistoricalSTCoverageError):
        market.st(symbol, "2026-12-22")
    assert market.st(symbol, "2026-12-21") is False                          # the last read's row stays
    assert set(market.journal()["symbol"]) == set(NAMES) - {symbol}


@pytest.mark.parametrize("symbol", ["000002.SZ", "600001.SH"])
def test_the_evening_capture_confirms_a_session_without_a_name_list(market, symbol):
    """The case of 603360.SH: ST from 12-23 by a notice of 12-22, and no list on the morning of 12-23."""
    market.notice(symbol, "2026-12-22", "关于公司股票被实施其他风险警示的公告")
    for list_of_1222 in (market.pit / "_st_forward/instrument_snapshots").glob("instruments_20261223T05*"):
        list_of_1222.unlink()
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={symbol: "ST" + NAMES[symbol]})
    assert market.publish() == 0 and market.status()["evening_captures"] == {}
    with pytest.raises(HistoricalSTCoverageError):
        market.st(symbol, "2026-12-22")
    market.cmd.JOURNAL.unlink()
    shutil.rmtree(market.cmd.LAST_READ)                                       # as if nothing had been published
    market.cmd.EVIDENCE.write_bytes(market.last_read[0])
    market.cmd.MANIFEST.write_bytes(market.last_read[1])
    folder = market.capture("2026-12-22")
    assert market.publish() == 0
    assert (market.st(symbol, "2026-12-22"), market.st(symbol, "2026-12-23")) == (False, True)
    assert list(market.status()["evening_captures"]) == ["2026-12-22"] and market.status()["unknown_rows"] == 0
    (folder / "security_evidence.parquet").write_bytes(b"damaged")
    _refused(market, "2026-12-22 fails its hashes")


def test_every_captured_session_counts_not_only_the_newest(market):
    for morning in ("20261223T05*", "20261224T05*"):
        for listed in (market.pit / "_st_forward/instrument_snapshots").glob(f"instruments_{morning}"):
            listed.unlink()
    market.notice("000002.SZ", "2026-12-23", "关于公司股票被实施其他风险警示的公告")
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24", names={"000002.SZ": "ST" + NAMES["000002.SZ"]})
    market.capture("2026-12-22")
    market.capture("2026-12-23")
    assert market.publish() == 0
    assert [market.st("000002.SZ", d) for d in ("2026-12-22", "2026-12-23", "2026-12-24")] == [False, False, True]
    assert list(market.status()["evening_captures"]) == ["2026-12-22", "2026-12-23"]
    assert market.status()["unknown_rows"] == 0


def test_a_second_day_extends_the_journal_and_the_table(market):
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22")
    assert market.publish() == 0
    first = market.journal()
    market.notice("600001.SH", "2026-12-22", "关于公司股票被实施其他风险警示的公告")
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"600001.SH": "ST邯钢"})
    assert market.files() == market.last_read                                 # `begin` took the rows back
    assert market.publish() == 0
    book = market.journal()
    assert len(first) == 6 and len(book) == 12 and not book.duplicated(rule.KEYS).any()
    pd.testing.assert_frame_equal(book.iloc[:6], first)                       # kept as published
    assert set(book.iloc[6:]["trade_date"]) == {_day("2026-12-23")}
    assert market.status()["session_number"] == 2 and market.status()["rows"] == 12
    assert [market.st("600001.SH", d) for d in ("2026-12-21", "2026-12-22", "2026-12-23")] == [False, False, True]
    assert market.publish() == 0 and len(market.journal()) == 12              # asked twice on one day


@pytest.mark.parametrize("symbol", ["000002.SZ", "600001.SH", "920001.BJ"])
def test_after_a_refusal_the_last_reads_table_is_back_in_force(market, symbol):
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22")
    assert market.publish() == 0 and market.files() != market.last_read
    market.notice(symbol, "2026-12-21", "关于公司股票被实施其他风险警示的公告")   # seen late: contradicts 12-22
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={symbol: "ST"})
    _refused(market, f"{symbol} 2026-12-22 was published as not ST, today it is UNKNOWN")
    assert len(market.journal()) == 6                                         # still to be compared


def test_backup_rows_leave_the_table_before_the_next_refresh_even_if_it_is_not_reached(market):
    """The crawl failed, the job was killed or the backup was switched off since."""
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22")
    assert market.publish() == 0
    in_force = market.files()
    market.switch(False)
    assert market.publish() == 3 and market.files() == market.last_read
    for path, content in zip((market.cmd.EVIDENCE, market.cmd.MANIFEST), in_force):
        path.write_bytes(content)
    (market.cmd.LAST_READ / market.cmd.EVIDENCE.name).write_bytes(b"damaged")
    with pytest.raises(market.cmd.Refused, match="not the one"):
        market.cmd.cmd_begin(None)
    assert market.files() == in_force


@pytest.mark.parametrize("at", range(1, 7))
@pytest.mark.parametrize("how", ["SIGTERM", "dies"])
def test_a_publish_that_is_stopped_leaves_the_last_reads_table(market, at, how):
    """``timeout`` sends SIGTERM; a power cut asks nobody. Six files are replaced before the status."""
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    code = market.killed(market.publish, at, how)
    if how == "SIGTERM":
        assert code == 3 and "signal 15" in market.status()["reasons"][0]
    else:
        assert code == 77 and not market.cmd.STATUS.exists()
        market.cmd.cmd_begin(None)
    assert market.files() == market.last_read


def test_a_change_the_last_read_lists_for_a_later_session_is_taken_over(market):
    """The table in force already has a span that begins inside the interruption."""
    market.read_register("20261222", READ, extra=[("000002", "2026-12-22", "万科", "ST万科")])
    market.st31.cmd_publish(argparse.Namespace(as_of="2026-12-21"))
    market.last_read = market.files()
    market.notice("000002.SZ", "2026-12-21", "关于公司股票被实施其他风险警示的公告")
    lists = market.pit / "_st_forward/instrument_snapshots"
    for path in lists.iterdir():                           # the list of 12-23 05:05 shows the new name
        frame = pd.read_parquet(path)
        frame.loc[frame["symbol"].eq("000002.SZ"), "name"] = "ST万科"
        frame.to_parquet(path)
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"000002.SZ": "ST万科"})
    assert market.publish() == 0
    assert [market.st("000002.SZ", d) for d in ("2026-12-21", "2026-12-22", "2026-12-23")] == [False, True, True]


def test_a_second_row_for_one_security_and_session_refuses(market):
    market.run_at("2026-12-22T21:06:00+00:00", as_of="2026-12-22")
    assert market.publish() == 0
    book = market.journal()
    book.assign(quality_status=rule.CONFIRMED).to_parquet(market.cmd.JOURNAL)  # judged before its time
    _refused(market, "two rows for one security and session")


def test_a_publish_that_breaks_half_way_leaves_the_old_table(market, monkeypatch):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    real = rule.splice
    monkeypatch.setattr(rule, "splice", lambda *a, **k: 1 / 0)
    _refused(market, "ZeroDivisionError")
    # the loader every reader of the table uses must accept it first
    monkeypatch.setattr(rule, "splice", lambda table, *a, **k: pd.concat([table, real(table, *a, **k)]))
    _refused(market, "overlapping intervals")


def test_eng_st31_must_have_passed_at_the_last_read_and_pass_today(market, monkeypatch):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    manifest = json.loads(market.cmd.MANIFEST.read_text())
    for change, words in (({"eng_st31": manifest["eng_st31"] | {"status": "WITHHELD_BY_MONITOR"}}, "WITHHELD"),
                          ({"szse_register": "szse_register_20261221.parquet"}, "not from the last read")):
        market.cmd.MANIFEST.write_text(json.dumps(manifest | change))
        market.last_read = market.files()
        _refused(market, words)
    market.cmd.MANIFEST.write_text(json.dumps(manifest))
    market.last_read = market.files()
    production = market.st31._production

    def with_unknown(*args, **kwargs):                     # 2 of 318 Shenzhen rows: more than 0.5%
        universe, rows, log = production(*args, **kwargs)
        rows.loc[rows["symbol"].eq("000001.SZ") & rows["trade_date"].between("2026-08-03", "2026-08-04"),
                 "state"] = "UNKNOWN"
        return universe, rows, log
    monkeypatch.setattr(market.st31, "_production", with_unknown)
    _refused(market, "ENG_ST31 monitor V4")


def test_a_shanghai_row_of_the_last_table_that_is_no_longer_computed_refuses(market):
    market.notice("600001.SH", "2026-12-10", "关于公司股票被实施其他风险警示的公告")   # seen late
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"600001.SH": "ST邯钢"})
    _refused(market, "1 Shanghai/Beijing spans of the last table are no longer computed, e.g. 600001.SH")


def test_the_register_confirms_and_the_next_interruption_counts_anew(market):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    assert market.cmd.cmd_reconcile(None) == 0 and market.status()["state"] == "IN_USE"   # no new read yet
    market.read_register("20261225", "2026-12-24T21:00:30+00:00")
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24")
    assert market.reconcile() == 0
    book = market.journal()
    assert set(book["quality_status"]) == {rule.CONFIRMED}
    judges = book.groupby(book["symbol"].str[-3:])["compared_with"].unique().map(list).to_dict()
    assert judges == {".SZ": ["szse_register_20261225.parquet"]} | dict.fromkeys(
        (".BJ", ".SH"), ["ENG_ST31 forward register of 2026-12-24"])
    assert market.status()["state"] == "NOT_IN_USE" and "sz_backup" not in json.loads(
        market.cmd.MANIFEST.read_text())
    market.run_at("2026-12-27T21:05:00+00:00", as_of="2026-12-27")
    assert market.publish() == 0 and market.status()["session_number"] == 1


def test_one_difference_is_listed_corrected_and_ends_the_backup(market, monkeypatch, tmp_path):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0 and market.st("000002.SZ", "2026-12-23") is False
    market.read_register("20261225", "2026-12-24T21:00:30+00:00",
                         extra=[("000002", "2026-12-23", "万科", "ST万科")])
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24", names={"000002.SZ": "ST万科"})
    assert market.reconcile() == 0
    assert market.status()["state"] == "ENDED" and market.status()["wrong"] == [
        {"symbol": "000002.SZ", "session": "2026-12-23", "published_is_st": False, "register_is_st": True}]
    assert market.st("000002.SZ", "2026-12-23") is True                     # the evidence table is corrected
    market.reconcile()                                                      # a later day keeps the verdict
    market.run_at("2026-12-25T21:05:00+00:00", as_of="2026-12-25", names={"000002.SZ": "ST万科"})
    assert market.publish() == 3 and "ended" in market.status()["reasons"][0]

    cu = importlib.import_module("catchup_panel_chunked")
    live = tmp_path / "live/market_panel.parquet"
    live.parent.mkdir()
    panel = pd.DataFrame([(s, _day(d), False, "old") for d in ("2026-12-22", "2026-12-23")
                          for s in ("000001.SZ", "000002.SZ")],
                         columns=["symbol", "trade_date", "is_st", "st_evidence_sha256"])
    panel.to_parquet(live, index=False)
    monkeypatch.setattr(cu, "PANEL", live)
    with pytest.raises(SystemExit, match="outside the live panel"):
        market.cmd.cmd_correct_panel(argparse.Namespace(output=str(live.parent / "new.parquet")))
    fixed, link = tmp_path / "fixed.parquet", tmp_path / "linked/market_panel.parquet"
    link.parent.mkdir()
    link.symlink_to(live)                                                   # its folder is not the panel's
    monkeypatch.setattr(cu, "PANEL", link)
    for name in (str(live.parent / "new.parquet"), str(fixed)):
        with pytest.raises(SystemExit, match="may not be a link"):
            market.cmd.cmd_correct_panel(argparse.Namespace(output=name))
    monkeypatch.setattr(cu, "PANEL", live)
    assert market.cmd.cmd_correct_panel(argparse.Namespace(output=str(fixed))) == 0
    after = pd.read_parquet(fixed)
    assert after.loc[after["is_st"], ["symbol", "trade_date"]].to_numpy().tolist() == [
        ["000002.SZ", _day("2026-12-23")]]
    assert pd.read_parquet(live).equals(panel)


@pytest.mark.parametrize("late", ["notice", "name", "withheld"])
def test_shanghai_rows_are_compared_with_eng_st31_once_the_register_answers(market, monkeypatch, late):
    """Published: not ST on 12-22 and 12-23. A row ENG_ST31 no longer knows stays uncompared."""
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    market.read_register("20261225", "2026-12-24T21:00:30+00:00")
    if late == "notice":                                   # ST from 12-23, against the list of 12-24
        market.notice("600001.SH", "2026-12-22", "关于公司股票被实施其他风险警示的公告")
    if late == "name":                                     # a filing of 12-23 under an ST name, no notice
        market.notice("600001.SH", "2026-12-23", "关于日常事项的公告", name="ST邯钢")
    if late == "withheld":
        monkeypatch.setitem(market.st31._fwd().THRESHOLDS, "V1", (">=", 2.0))
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24")
    assert market.reconcile() == 3
    assert market.status()["state"] == ("ENDED" if late == "name" else "NOT_COMPARED")
    book = market.journal().set_index(rule.KEYS)
    assert set(book.loc[["000001.SZ", "000002.SZ", "000004.SZ"], "quality_status"]) == {rule.CONFIRMED}
    assert list(book.loc["600001.SH", "quality_status"]) == [
        {"notice": rule.CONFIRMED, "name": rule.CONTRADICTED, "withheld": rule.UNCOMPARED}[late], rule.UNCOMPARED]
    if late == "name":
        assert [w["symbol"] for w in market.status()["wrong"]] == ["600001.SH"]
        return
    # nothing new is published before those rows have been compared
    market.run_at("2026-12-27T21:05:00+00:00", as_of="2026-12-27")
    _refused(market, "never compared", uncovered="2026-12-26")


def test_a_read_that_lost_changes_judges_nothing(market):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    market.read_register("20261224", "2026-12-23T22:00:30+00:00",
                         extra=[("000002", "2026-12-18", "万科", "万科A")])
    market.read_register("20261225", "2026-12-24T21:00:30+00:00")
    assert market.reconcile() == 3 and market.status()["state"] == "READ_INCOMPLETE"
    assert set(market.journal()["quality_status"]) == {rule.UNCOMPARED}


def test_the_replay_withholds_what_the_name_list_denies(market, monkeypatch, tmp_path):
    """The measurement judges the same rows the daily command would publish."""
    replay = importlib.import_module("u0_st_sz_backup_replay")
    market.read_register("20261225", "2026-12-24T21:00:30+00:00", extra=[("000002", "2026-12-23", "万科", "ST万科")])
    market.notice("000002.SZ", "2026-12-24", "关于公司股票被实施其他风险警示的公告")          # one day late
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23", names={"000002.SZ": "ST万科"})
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24", names={"000002.SZ": "ST万科"})
    monkeypatch.setattr(market.st31, "_git", lambda *args: "")
    monkeypatch.setattr("sys.argv", ["replay", "--output", str(tmp_path / "out"), "--variants", "rule"])
    assert replay.main() == 0
    report = json.loads((tmp_path / "out/replay.json").read_text())["variants"]["rule"]
    listed = {day: v for day, v in report["sessions"].items() if v["name_list"]}
    assert list(listed) == ["2026-12-22", "2026-12-23", "2026-12-24"]
    assert listed["2026-12-23"]["no_row_securities"] == ["000002.SZ"] and listed["2026-12-23"]["changes_unknown"] == 1
    assert report["parts"]["all"]["wrong_rows"] == 0 and report["parts"]["all"]["rows"] == 3 * len(report["sessions"])


# --- the health record --------------------------------------------------------

@pytest.fixture()
def seen(market, monkeypatch, tmp_path):
    """The health record's words on the ST register at a given China time."""
    health = importlib.import_module("fresh_blind_healthcheck")
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["000002.SZ"], "trade_date": [_day("2026-12-23")],
                  "is_st": [False]}).to_parquet(panel)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/st_sz_backup.json").write_text(
        '{"registration": "ENG_ST33", "enabled": true, "decision": "owner, test"}')
    for name, value in {"PIT": market.pit, "PANEL": panel, "REPO": tmp_path}.items():
        monkeypatch.setattr(health, name, value)

    def look(now):
        one = health.st_register_check(pd.Timestamp(now, tz="Asia/Shanghai"))
        look.ends = one["evidence"].get("backup_ends")
        return one["status"], " ".join(one["detail"])
    look.panel = panel
    return look


def test_the_health_record_names_the_last_session_the_backup_may_serve(market, seen, tmp_path):
    """Ten sessions after the last one the register settles; it was written down nowhere."""
    calendar = pd.read_parquet(market.pit / "trading_calendar.parquet")
    days = pd.to_datetime(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])
    assert seen("2026-12-22 18:00")[0] == "OK" and seen.ends is None
    seen("2026-12-23 18:00")
    tenth = days[days > _day("2026-12-21")].iloc[rule.MAX_SESSIONS - 1]      # read before the open of 12-22
    assert seen.ends == str(tenth.date())
    (tmp_path / "configs/st_sz_backup.json").write_text('{"enabled": false}')
    seen("2026-12-23 18:00")
    assert seen.ends is None


def test_the_health_record_shows_every_state_of_the_backup(market, seen):
    assert seen("2026-12-22 18:00") == ("OK", "")
    assert seen("2026-12-23 18:00") == ("WARN", "SZSE_REGISTER_NOT_READ since 2026-12-22")
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    status, words = seen("2026-12-24 08:00")
    assert status == "WARN" and "ST_BACKUP_IN_USE 2 of 10 sessions" in words
    kept = market.cmd.JOURNAL.read_bytes()
    for content in (None, "short"):                        # rows in force that nobody can compare later
        market.cmd.JOURNAL.unlink()
        if content:
            pd.read_parquet(pd.io.common.BytesIO(kept)).iloc[1:].to_parquet(market.cmd.JOURNAL)
        status, words = seen("2026-12-24 08:00")
        assert status == "FAIL" and f"ST_BACKUP_JOURNAL holds {11 if content else 0} of the 12 rows" in words
        market.cmd.JOURNAL.write_bytes(kept)
    market.now = pd.Timestamp("2026-12-24T21:05:00+00:00")
    assert market.publish() == 3
    status, words = seen("2026-12-25 08:00")
    assert status == "FAIL" and "ST_BACKUP_NOT_IN_FORCE 12" in words
    later = json.loads(market.cmd.STATUS.read_text()) | {"at": "2099-01-01T00:00:00+00:00"}
    market.cmd.STATUS.write_text(json.dumps(later))
    assert "ST_BACKUP_REFUSED" in seen("2026-12-25 08:00")[1]
    market.read_register("20261225", "2026-12-24T21:00:30+00:00",
                         extra=[("000002", "2026-12-23", "万科", "ST万科")])
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24", names={"000002.SZ": "ST万科"})
    market.st31.cmd_publish(argparse.Namespace(as_of=None))
    status, words = seen("2026-12-25 08:00")
    assert status == "FAIL" and "ST_BACKUP_NOT_COMPARED 12 rows up to 2026-12-23" in words
    assert market.cmd.cmd_reconcile(None) == 0
    status, words = seen("2026-12-25 08:00")
    assert (status, words) == ("FAIL", "ST_BACKUP_WRONG_ROW 000002.SZ 2026-12-23 still in the panel")
    pd.DataFrame({"symbol": ["000002.SZ"], "trade_date": [_day("2026-12-23")],
                  "is_st": [True]}).to_parquet(seen.panel)
    status, words = seen("2026-12-25 08:00")
    assert status == "WARN" and "ST_BACKUP_ENDED" in words
    market.cmd.MANIFEST.unlink()
    assert seen("2026-12-25 08:00")[0] == "FAIL"


def test_the_health_record_keeps_two_interruptions_apart(market, seen):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    market.read_register("20261225", "2026-12-24T21:00:30+00:00")             # read, but never compared
    market.run_at("2026-12-24T21:05:00+00:00", as_of="2026-12-24")
    market.st31.cmd_publish(argparse.Namespace(as_of=None))
    # the backup in use again beside them: rows of 12-25, as an earlier version could write
    book, manifest = market.journal(), json.loads(market.cmd.MANIFEST.read_text())
    pd.concat([book, book.iloc[:6].assign(trade_date=_day("2026-12-25"))]).to_parquet(market.cmd.JOURNAL)
    market.cmd.MANIFEST.write_text(json.dumps(manifest | {"sz_backup": {"rows": 6}}))
    status, words = seen("2026-12-28 08:00")
    assert status == "FAIL" and "ST_BACKUP_NOT_COMPARED 12 rows up to 2026-12-23" in words
    assert "ST_BACKUP_IN_USE 1 of 10 sessions" in words


def test_the_health_record_shows_a_read_that_lost_changes(market, seen):
    market.run_at("2026-12-23T21:05:00+00:00", as_of="2026-12-23")
    assert market.publish() == 0
    market.read_register("20261224", "2026-12-23T22:00:30+00:00", extra=[("000002", "2026-12-18", "万科", "万科A")])
    market.read_register("20261225", "2026-12-24T21:00:30+00:00")
    market.st31.cmd_publish(argparse.Namespace(as_of=None))
    market.now = pd.Timestamp("2099-01-01T00:00:00+00:00")                    # after the manifest of this test run
    assert market.cmd.cmd_reconcile(None) == 3
    status, words = seen("2026-12-25 08:00")
    assert status == "FAIL" and "ST_BACKUP_READ_INCOMPLETE the new read lacks 1 changes" in words
