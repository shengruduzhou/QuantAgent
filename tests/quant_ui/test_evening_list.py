"""The evening list of the hybrid as the server gives it, from made-up books in a temporary runtime."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from services.quant_api.adapters.evening_list import EveningListAdapter, NoResult
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from tests.quant_ui import evening_books as books

CHINA = ZoneInfo("Asia/Shanghai")
MARK = books.pair("分钟线不全。", "Minute bars incomplete.")


PUBLISHED = {"state": "published", "standing": "effective", "verdict": "EFFECTIVE"}


def adapter(home: ApiSettings, result: dict | None = PUBLISHED) -> EveningListAdapter:
    return EveningListAdapter(home, SecurityDirectory(home), lambda: result)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=CHINA)


@pytest.fixture
def home(empty_quant_ui_settings: ApiSettings):
    books.calendar(empty_quant_ui_settings.runtime_root)
    return empty_quant_ui_settings


def view(home: ApiSettings, now: str = "2027-01-13T12:00", day: str | None = None) -> dict:
    return adapter(home).view(day, at(now))


def test_before_the_first_list_there_is_nothing_and_the_next_day_comes_from_the_calendar(home: ApiSettings) -> None:
    found = view(home, "2027-01-02T12:00")
    assert (found["state"], found["days"], found["list"], found["newest"], found["status"]["state"]) == ("none", [], None, None, "missing")
    assert found["nextListDay"] == "2027-01-05"                                    # a Tuesday, the fifth session after the one before
    assert view(home, "2027-01-05T18:00")["nextListDay"] == "2027-01-05"           # tonight's, before it is made


def test_a_list_gives_its_rows_and_only_the_fields_the_rules_allow(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", marks=[MARK])
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    found = view(home)
    assert (found["state"], found["days"], found["newest"]) == ("listed", ["2027-01-12", "2027-01-05"], {"day": "2027-01-12", "verdict": "list", "holds": True})
    shown = found["list"]
    assert (shown["day"], shown["before"], shown["lastTraining"], shown["scored"]) == ("2027-01-12", "2027-01-05", "2024-12-04", 6)
    assert set(shown["rows"][0]) == {"symbol", "name", "industry", "sizeThird", "place", "score", "ranks", "isNew", "kept"}
    assert "12.34" not in json.dumps(found)                                         # a price in the file never leaves it
    assert [row["isNew"] for row in shown["rows"]] == [False, True, False, True, False, True]
    assert [row["industry"] for row in shown["rows"][:2]] == ["电子", "银行"]
    assert view(home, day="2027-01-05")["list"]["marks"] == [MARK]
    assert view(home)["nextListDay"] == "2027-01-19"
    with pytest.raises(KeyError):
        view(home, day="2027-01-19")


def test_a_changed_file_gives_no_row(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    (folder / "list.json").write_text((folder / "list.json").read_text().replace("2024-12-04", "2026-08-22"))
    found = view(home, "2027-01-06T12:00")
    assert (found["state"], found["broken"], found["list"], found["days"]) == ("unreadable", "hash", None, ["2027-01-05"])


@pytest.mark.parametrize("damage", ["extra", "gone"])
def test_a_file_added_or_taken_away_gives_no_row(home: ApiSettings, damage: str) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    (folder / "note.txt").write_text("x") if damage == "extra" else (folder / "contributions.parquet").unlink()
    assert view(home)["broken"] == "files"


@pytest.mark.parametrize("damage", ["changed", "torn", "cut"])
def test_a_broken_chain_gives_nothing_at_all(home: ApiSettings, damage: str) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    ledger = home.runtime_root / "paper/hybrid_evening/ledger.jsonl"
    lines = ledger.read_text().splitlines(keepends=True)
    ledger.write_text({"changed": lines[0].replace("c0ffee", "decaf0") + lines[1], "torn": lines[0] + lines[1][:-30], "cut": lines[0]}[damage])
    found = view(home)
    assert (found["state"], found["broken"], found["list"], found["days"], found["newest"]) == ("unreadable", "ledger", None, [], None)


def test_a_half_written_evening_is_not_shown(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05", unfinished=True)
    found = view(home)
    assert (found["days"], found["list"]["day"], found["newest"]["day"]) == (["2027-01-05"], "2027-01-05", "2027-01-05")


def test_an_evening_without_a_list_within_the_limits_leaves_the_last_one_and_says_so(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05")
    found = view(home)
    assert (found["newest"], found["list"]["day"], found["days"]) == ({"day": "2027-01-12", "verdict": "kept", "holds": True}, "2027-01-05", ["2027-01-05"])


@pytest.mark.parametrize("text", ["", "{\"day\": \"2027-01-12\", \"sta", "{}", json.dumps({"day": "2027-01-12", "state": "dreaming", "step": None, "why": [], "next try": None, "next list day": None, "at": "2027-01-12T22:00:00+08:00"})])
def test_a_status_that_is_torn_is_said_to_be_so(home: ApiSettings, text: str) -> None:
    (books.status(home.runtime_root, "waiting", "2027-01-12")).write_text(text)
    assert view(home)["status"]["state"] == "torn"


@pytest.mark.parametrize("said, day, now, shown", [
    ("collecting", "2027-01-12", "2027-01-12T23:00", "collecting"),
    ("collecting", "2027-01-12", "2027-01-13T08:00", "collecting"),       # the evening lasts until the next session opens
    ("collecting", "2027-01-12", "2027-01-13T09:16", "stale"),
    ("refused for now", "2027-01-12", "2027-01-12T23:00", "refused"),
    ("no list", "2027-01-12", "2027-01-15T12:00", "noList"),              # final: it stays until the next list day is over
    ("no list", "2027-01-12", "2027-01-20T12:00", "stale"),
    ("waiting", "2027-01-13", "2027-01-18T12:00", "waiting"),
    ("waiting", "2027-01-13", "2027-01-20T12:00", "stale"),
    ("stopped", "2027-01-12", "2027-01-13T12:00", "stopped"),
])
def test_a_status_older_than_what_has_happened_since_is_not_believed(home: ApiSettings, said: str, day: str, now: str, shown: str) -> None:
    books.status(home.runtime_root, said, day, at=f"{now}:00+08:00")              # written just now
    assert view(home, now)["status"]["state"] == shown


def test_a_status_older_than_the_newest_list_is_stale_and_an_evening_going_on_is_the_next(home: ApiSettings) -> None:
    books.status(home.runtime_root, "waiting", "2027-01-06")
    books.evening(home.runtime_root, "2027-01-12")
    assert view(home)["status"]["state"] == "stale"
    books.status(home.runtime_root, "refused for now", "2027-01-19", next_try="2027-01-20T07:00:00+08:00", why=[MARK], at="2027-01-20T00:58:00+08:00")
    found = view(home, "2027-01-20T01:00")
    assert (found["nextListDay"], found["status"]["nextTry"], found["status"]["why"]) == ("2027-01-19", "2027-01-20T07:00:00+08:00", [MARK])


def test_contributions_are_of_one_listed_stock_and_of_files_that_hold(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    one = adapter(home)
    rows = one.contributions("2027-01-05", books.symbol(1))
    assert len(rows) == 3 * 7 + 2 and {row["learner"] for row in rows} == set(books.LEARNERS) and set(rows[0]) == {"learner", "groupId", "contribution"}
    for day, name in (("2027-01-05", books.symbol(99)), ("2027-01-12", books.symbol(1))):
        with pytest.raises(KeyError):
            one.contributions(day, name)
    (folder / "contributions.parquet").write_bytes(b"PAR1")
    with pytest.raises(ValueError):
        one.contributions("2027-01-05", books.symbol(1))


def test_the_server_answers_in_both_languages_and_leaves_the_pairs_alone(home: ApiSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("services.quant_api.services.container.published_result", lambda _backtests: PUBLISHED)
    books.evening(home.runtime_root, "2027-01-05", marks=[MARK])
    client = TestClient(create_app(home))
    for language, industry in (("zh", "电子"), ("en", "Electronics")):
        answer = client.get("/api/factors/evening-list", headers={"Accept-Language": language}).json()
        assert answer["data"]["list"]["rows"][0]["industry"] == industry
        assert answer["data"]["list"]["marks"] == [MARK]
        assert answer["data"]["list"]["said"] == books.SAID
    one = client.get("/api/factors/evening-list/contributions", params={"day": "2027-01-05", "symbol": books.symbol(0)}, headers={"Accept-Language": "en"}).json()
    assert {row["groupId"] for row in one["data"]} >= {"company", "flags", "path"}      # ids, which the page words itself
    assert client.get("/api/factors/evening-list", params={"day": "2027-01-06"}).status_code == 404
    assert client.get("/api/factors/evening-list", params={"day": "../.."}).status_code == 422
    assert client.get("/api/factors/evening-list/contributions", params={"day": "2027-01-05", "symbol": "000000.SZ"}).status_code == 404


@pytest.mark.parametrize("result", [None, {"state": "unreadable", "sourcePath": "runtime/research/ALPHA_C37"},
                                    {**PUBLISHED, "standing": "withdrawn"}, {**PUBLISHED, "verdict": "BLOCKED", "standing": "unverified"}])
def test_without_a_published_result_nothing_of_any_evening_leaves(home: ApiSettings, result: dict | None) -> None:
    books.evening(home.runtime_root, "2027-01-05", marks=[MARK])
    books.status(home.runtime_root, "listed", "2027-01-05")
    for day in (None, "2027-01-05", "2027-01-06"):
        found = adapter(home, result).view(day, at("2027-01-06T12:00"))
        assert (found["state"], found["days"], found["newest"], found["list"], found["status"]["state"], found["nextListDay"]) == ("noResult", [], None, None, "missing", None)
        assert books.symbol(0) not in json.dumps(found)
    with pytest.raises(NoResult):
        adapter(home, result).contributions("2027-01-05", books.symbol(0))


@pytest.mark.parametrize("verdict", ["PASS", "EFFECTIVE", "FAIL"])
def test_each_published_verdict_of_rule_4_shows_the_list(home: ApiSettings, verdict: str) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    assert adapter(home, {**PUBLISHED, "verdict": verdict}).view(None, at("2027-01-06T12:00"))["state"] == "listed"


def test_the_server_without_a_result_sends_no_row(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    client = TestClient(create_app(home))                                          # nothing is published in this runtime
    assert client.get("/api/factors/evening-list").json()["data"]["state"] == "noResult"
    assert client.get("/api/factors/evening-list/contributions", params={"day": "2027-01-05", "symbol": books.symbol(0)}).status_code == 409


def unchanged(found: dict, kind: str = "files") -> None:
    assert (found["state"], found["broken"], found["list"]) == ("unreadable", kind, None)
    assert found["wrong"]


def test_a_broken_ledger_says_only_that_with_a_day_asked_for_too(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    (home.runtime_root / "paper/hybrid_evening/ledger.jsonl").write_text("[1]\n")        # a line that is no object
    for day in (None, "2027-01-05", "2027-01-12"):
        found = view(home, day=day)
        assert (found["state"], found["broken"], found["days"], found["newest"], found["nextListDay"]) == ("unreadable", "ledger", [], None, None)


@pytest.mark.parametrize("damage", ["folder without a line", "ledger gone", "ledger and head gone", "listed day unknown", "kept day unknown", "unknown verdict", "deep line"])
def test_records_that_do_not_hold_together(home: ApiSettings, damage: str) -> None:
    book = home.runtime_root / "paper/hybrid_evening"
    books.evening(home.runtime_root, "2027-01-05")
    if damage == "folder without a line":
        (book / "lists/2027-01-12").mkdir()
    elif damage == "ledger gone":
        (book / "ledger.jsonl").unlink()
    elif damage == "ledger and head gone":
        (book / "ledger.jsonl").unlink()
        (book / "ledger.head.json").unlink()
    elif damage == "deep line":
        (book / "ledger.jsonl").write_text("[" * 20000 + "]" * 20000 + "\n")
    elif damage == "unknown verdict":
        books.evening(home.runtime_root, "2027-01-12", verdict="PERHAPS")
    else:
        books.status(home.runtime_root, damage.split()[0], "2027-01-12")
    found = view(home)
    assert (found["state"], found["broken"], found["list"], found["days"]) == ("unreadable", "ledger", None, [])


def test_a_half_written_first_evening_is_not_broken_records(home: ApiSettings) -> None:
    (home.runtime_root / "paper/hybrid_evening/lists/.2027-01-05.unfinished").mkdir(parents=True)
    assert view(home, "2027-01-05T23:00")["state"] == "none"


def said_with(**changes):
    return lambda said: {**said, **changes}


def column(name: str, value, row: int = 0):
    def change(table):
        table.loc[row, name] = value
        return table
    return change


@pytest.mark.parametrize("hook", [
    {"change_said": said_with(day="2027-01-12")},
    {"change_said": said_with(verdict="NO LIST WITHIN THE LIMITS")},
    {"change_said": said_with(names=7)},
    {"change": column("rank_gru", 0.51)},
    {"change": column("rank_ridge", -0.51)},
    {"change": column("symbol", books.symbol(1))},
    {"change": column("score", float("nan"))},
    {"change": column("industry", "银行")},
    {"change": column("industry", "801780")},
    {"change": column("industry", "SW2014:银行")},
    {"change": column("industry", "SW2021:化工")},
    {"change": column("industry", None)},
], ids=["another day", "another verdict", "row count", "rank above", "rank below", "a stock twice", "not finite", "industry without its system", "a code", "another system", "no name of that system", "no text"])
def test_a_file_that_is_not_as_it_should_be_gives_no_row_and_says_what_is_wrong(home: ApiSettings, hook: dict) -> None:
    books.evening(home.runtime_root, "2027-01-05", **hook)
    unchanged(view(home, "2027-01-06T12:00"))


def test_an_empty_industry_is_not_known_and_the_rest_is_named(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", change=column("industry", ""))
    rows = view(home, "2027-01-06T12:00")["list"]["rows"]
    assert [row["industry"] for row in rows[:3]] == [None, "银行", "银行"]


def test_only_a_differing_hash_is_called_one(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    (folder / "scores.parquet").write_bytes(b"PAR1")
    unchanged(view(home, "2027-01-06T12:00"), "hash")
    (folder / "scores.parquet").unlink()
    unchanged(view(home, "2027-01-06T12:00"))


@pytest.mark.parametrize("what", ["folder", "file"])
def test_a_link_below_lists_is_not_followed(home: ApiSettings, tmp_path, what: str) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    moved = folder if what == "folder" else folder / "list.parquet"
    outside = tmp_path / "outside"
    moved.rename(outside)
    moved.symlink_to(outside, target_is_directory=what == "folder")
    unchanged(view(home, "2027-01-06T12:00"))


def test_contributions_of_a_changed_file_that_still_reads_are_refused(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    table = pd.read_parquet(folder / "contributions.parquet")
    table["contribution"] = 9.0
    table.to_parquet(folder / "contributions.parquet", index=False)
    with pytest.raises(ValueError):
        adapter(home).contributions("2027-01-05", books.symbol(1))


def test_contributions_of_a_learner_the_page_does_not_know_are_refused(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", change_parts=column("learner", "forest"))
    with pytest.raises(ValueError):
        adapter(home).contributions("2027-01-05", books.symbol(0))


@pytest.mark.parametrize("damage", ["changed", "gone"])
def test_the_files_of_a_kept_evening_are_checked_and_the_earlier_list_stays(home: ApiSettings, damage: str) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    folder = books.evening(home.runtime_root, "2027-01-12", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05")
    assert view(home)["newest"]["holds"] is True
    (folder / "list.json").write_text("{}") if damage == "changed" else (folder / "list.json").unlink()
    found = view(home)
    assert (found["state"], found["list"]["day"], found["newest"]) == ("listed", "2027-01-05", {"day": "2027-01-12", "verdict": "kept", "holds": False})


@pytest.mark.parametrize("now, named", [
    ("2027-01-05T21:59", "2027-01-05"), ("2027-01-06T00:10", "2027-01-05"), ("2027-01-06T09:14", "2027-01-05"), ("2027-01-06T09:16", "2027-01-12"),
])
def test_an_evening_ends_when_the_next_session_is_about_to_open(home: ApiSettings, now: str, named: str) -> None:
    assert view(home, now)["nextListDay"] == named


def test_an_evening_that_is_made_is_no_longer_the_next(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    assert view(home, "2027-01-05T23:00")["nextListDay"] == "2027-01-12"


def test_at_the_end_of_the_calendar_no_day_is_named_and_an_old_collecting_is_stale(home: ApiSettings) -> None:
    assert view(home, "2028-01-10T12:00")["calendar"] == "ends"
    books.status(home.runtime_root, "collecting", "2027-12-31")
    found = view(home, "2028-01-03T12:00")
    assert (found["nextListDay"], found["calendar"], found["status"]["state"]) == (None, "ends", "stale")


def test_a_calendar_that_cannot_be_read_is_not_one_that_ends(home: ApiSettings) -> None:
    (home.runtime_root / "data/u0/pit/trading_calendar.parquet").unlink()
    assert view(home)["calendar"] == "unreadable"


def test_the_status_says_whether_its_day_is_a_list_day(home: ApiSettings) -> None:
    books.status(home.runtime_root, "collecting", "2027-01-08", at="2027-01-08T22:58:00+08:00")
    found = view(home, "2027-01-08T23:00")
    assert (found["status"]["listDay"], found["nextListDay"]) == (False, "2027-01-12")
    books.status(home.runtime_root, "collecting", "2027-01-12", at="2027-01-12T22:58:00+08:00")
    assert view(home, "2027-01-12T23:00")["status"]["listDay"] is True


def test_a_list_made_after_the_status_was_written_makes_it_stale(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-12")
    books.status(home.runtime_root, "waiting", "2027-01-11")                       # no list day has passed since but the one that is listed
    assert view(home, "2027-01-12T23:00")["status"]["state"] == "stale"


@pytest.mark.parametrize("changes", [{"at": "2027-01-12T22:05:00"}, {"next try": "2027-01-13T07:00:00"}, {"padding": "a" * (4 * 1024 * 1024)}, None], ids=["time", "next try", "huge", "deep"])
def test_a_status_without_zones_or_too_large_or_deep_is_torn(home: ApiSettings, changes: dict | None) -> None:
    path = books.status(home.runtime_root, "waiting", "2027-01-12")
    if changes is None:
        path.write_text("[" * 20000 + "]" * 20000)
    else:
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    assert view(home)["status"]["state"] == "torn"


def test_unreadable_is_not_answered_as_ready(home: ApiSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("services.quant_api.services.container.published_result", lambda _backtests: PUBLISHED)
    (books.evening(home.runtime_root, "2027-01-05") / "list.json").write_text("{}")
    assert TestClient(create_app(home)).get("/api/factors/evening-list").json()["status"] == "partial"


@pytest.mark.parametrize("said, at_time, shown", [
    ("collecting", "2027-01-12T22:46:00+08:00", "collecting"),
    ("collecting", "2027-01-12T22:44:00+08:00", "halted"),      # the command says every five minutes that it is at work
    ("refused for now", "2027-01-12T22:00:00+08:00", "halted"),
    ("no list", "2027-01-12T18:00:00+08:00", "noList"),         # it has ended: nothing is awaited of it
    ("stopped", "2027-01-12T18:00:00+08:00", "stopped"),
])
def test_a_command_that_has_not_said_anything_for_a_quarter_of_an_hour_is_not_at_work(home: ApiSettings, said: str, at_time: str, shown: str) -> None:
    books.status(home.runtime_root, said, "2027-01-12", at=at_time)
    found = view(home, "2027-01-12T23:00")["status"]
    assert (found["state"], found["at"], found["listDay"]) == (shown, at_time, True)


def test_a_refusal_that_names_thousands_of_stocks_is_read(home: ApiSettings) -> None:
    long = books.pair("、".join(f"{n:06d}.SH" for n in range(6000)), "x")
    books.status(home.runtime_root, "no list", "2027-01-12", why=[long])
    assert view(home, "2027-01-12T23:00")["status"]["why"] == [long]


def test_a_void_evening_gives_no_stock_and_the_last_list_that_is_not_void(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    why = books.pair("两遍不同。", "Two computations differ.")
    books.void(home.runtime_root, "2027-01-12", why)
    gone = {"day": "2027-01-12", "what": "void", "why": [why], "hadList": True}
    for day, voided in ((None, None), ("2027-01-12", {"day": "2027-01-12", "why": why, "hadList": True}), ("2027-01-05", None)):
        found = view(home, day=day)
        assert (found["state"], found["days"], found["void"], found["voided"], found["since"]) == ("listed", ["2027-01-05"], ["2027-01-12"], voided, [gone])
        assert found["list"]["day"] == "2027-01-05" and found["newest"]["verdict"] == "void" and found["nextListDay"] == "2027-01-19"
    one = adapter(home)
    assert one.contributions("2027-01-05", books.symbol(1))
    with pytest.raises(KeyError):
        one.contributions("2027-01-12", books.symbol(1))


def test_a_void_first_list_leaves_no_row_at_all(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.void(home.runtime_root, "2027-01-05")
    found = view(home, "2027-01-06T12:00")
    assert (found["state"], found["list"], found["days"], [one["day"] for one in found["since"]]) == ("none", None, [], ["2027-01-05"])


def test_an_older_void_evening_shows_the_list_before_it_not_a_later_one(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    books.void(home.runtime_root, "2027-01-12")
    books.evening(home.runtime_root, "2027-01-19", before="2027-01-05")
    found = view(home, "2027-01-20T12:00", day="2027-01-12")
    assert (found["list"]["day"], found["voided"]["day"], found["newest"]["day"], found["since"]) == ("2027-01-05", "2027-01-12", "2027-01-19", [])
    assert view(home, "2027-01-20T12:00")["voided"] is None


def test_an_evening_without_a_list_can_be_void_too(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05")
    books.void(home.runtime_root, "2027-01-12")
    found = view(home)
    assert [(one["day"], one["what"], one["hadList"]) for one in found["since"]] == [("2027-01-12", "void", False)]
    assert (found["newest"]["verdict"], found["list"]["day"], found["void"]) == ("void", "2027-01-05", ["2027-01-12"])


@pytest.mark.parametrize("also_a_line", [False, True])
def test_an_evening_that_became_void_among_the_tries_alone_is_one_void_evening(home: ApiSettings, also_a_line: bool) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    why = books.pair("分数不同。", "The scores differ.")
    if also_a_line:
        books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
        books.void(home.runtime_root, "2027-01-12", why)
    books.void_among_the_tries(home.runtime_root, "2027-01-12", why)
    books.status(home.runtime_root, "no list", "2027-01-12", why=[MARK])
    for now in ("2027-01-13T12:00", "2027-01-18T12:00"):
        found = view(home, now)
        assert (found["void"], found["since"]) == (["2027-01-12"], [{"day": "2027-01-12", "what": "void", "why": [why], "hadList": also_a_line}])
        assert found["list"]["day"] == "2027-01-05" and found["nextListDay"] == "2027-01-19"
        assert view(home, now, day="2027-01-12")["voided"]["why"] == why


def test_what_came_after_the_newest_list_is_told_newest_first(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    books.void(home.runtime_root, "2027-01-12")
    books.status(home.runtime_root, "no list", "2027-01-19", why=[MARK])
    found = view(home, "2027-01-20T12:00")["since"]
    assert [(one["day"], one["what"]) for one in found] == [("2027-01-19", "none"), ("2027-01-12", "void")] and found[0]["why"] == [MARK]
    books.evening(home.runtime_root, "2027-01-19", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05")
    assert [one["what"] for one in view(home, "2027-01-20T12:00")["since"]] == ["kept", "void"]
    assert [one["what"] for one in view(home, "2027-01-27T12:00")["since"]] == ["unrecorded", "kept", "void"]


@pytest.mark.parametrize("said, day, now, told", [
    (None, None, "2027-01-13T12:00", ("2027-01-12", "unrecorded")),       # the book is there, the evening of the 12th passed without a line
    (None, None, "2027-01-13T09:00", None),                               # it is not over yet
    ("collecting", "2027-01-12", "2027-01-13T12:00", ("2027-01-12", "unrecorded")),
    ("waiting", "2027-01-06", "2027-01-20T12:00", ("2027-01-19", "unrecorded")),
    ("no list", "2027-01-12", "2027-01-12T23:00", ("2027-01-12", "none")),      # the command says why, at once
    ("stopped", "2027-01-12", "2027-01-13T12:00", ("2027-01-12", "none")),
    ("stopped", "2027-01-12", "2027-01-12T23:00", None),                  # it may go on while the evening lasts
])
def test_a_list_evening_that_passed_without_a_list_is_named(home: ApiSettings, said: str | None, day: str | None, now: str, told: tuple | None) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    if said:
        books.status(home.runtime_root, said, day)
    assert [(one["day"], one["what"]) for one in view(home, now)["since"]] == ([told] if told else [])


def test_before_the_book_and_the_command_no_past_evening_is_missed(home: ApiSettings) -> None:
    assert view(home)["since"] == []
    books.status(home.runtime_root, "collecting", "2027-01-12")
    assert [one["day"] for one in view(home)["since"]] == ["2027-01-12"]


@pytest.mark.parametrize("damage", ["no list before", "a list after", "no reason"])
def test_a_void_line_that_does_not_fit_is_broken_records(home: ApiSettings, damage: str) -> None:
    from quantagent.research.trial_ledger import TrialLedger

    if damage != "no list before":
        books.evening(home.runtime_root, "2027-01-05")
    if damage == "no reason":
        TrialLedger(home.runtime_root / "paper/hybrid_evening/ledger.jsonl").record_trial(
            "hybrid_evening_lists", "hybrid_evening_lists:2027-01-05", "test", "c0ffee", "config", {"signal": "2027-01-05"}, {}, "VOID", trials=0)
    else:
        books.void(home.runtime_root, "2027-01-05")
    if damage == "a list after":
        TrialLedger(home.runtime_root / "paper/hybrid_evening/ledger.jsonl").record_trial(
            "hybrid_evening_lists", "hybrid_evening_lists:2027-01-05", "test", "c0ffee", "config", {"signal": "2027-01-05"}, {"sha256": {}}, "LIST", trials=0)
    assert view(home, "2027-01-06T12:00")["broken"] == "ledger"


def test_contributions_of_an_evening_that_is_not_finished_are_refused(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", unfinished=True)
    with pytest.raises(KeyError):
        adapter(home).contributions("2027-01-05", books.symbol(1))


def test_a_size_that_is_none_of_the_thirds_is_passed_on_as_not_known(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", change=lambda table: table.assign(size_third=["huge", None, "", "small", "middle", "large"]))
    assert [row["sizeThird"] for row in view(home, "2027-01-06T12:00")["list"]["rows"]] == [None, None, None, "small", "middle", "large"]


def test_the_names_of_learners_and_groups_are_those_of_the_program() -> None:
    """Skipped while the evening's program is not in this checkout."""
    program = pytest.importorskip("quantagent.research.hybrid_evening")
    from quantagent.research import hybrid_model
    from services.quant_api.adapters import evening_list

    assert set(evening_list.GROUPS) == {*program.GROUPS, program.PATH, program.SAME}
    assert evening_list.LEARNERS == hybrid_model.LEARNERS
    page = (Path(__file__).parents[2] / "apps/quant-ui/src/vnext/factors/EveningList.tsx").read_text(encoding="utf-8")
    names = re.search(r"const GROUP_NAMES[^{]*\{(.*?)\n\};", page, re.S).group(1)
    assert set(re.findall(r"(\w+): t\(", names)) == set(evening_list.GROUPS.values())
    assert re.findall(r'\{ id: "(\w+)"', page.split("const LEARNERS")[1].split("];")[0]) == list(hybrid_model.LEARNERS)


def test_a_list_computed_once_is_shown_to_nobody(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05", confirmed=False)
    books.status(home.runtime_root, "listed", "2027-01-12", why=[MARK])
    once = {"day": "2027-01-12", "what": "once", "why": [], "hadList": True}
    for day in (None, "2027-01-12"):
        found = view(home, "2027-01-12T23:30", day=day)
        assert (found["days"], found["void"], found["voided"], found["since"], found["list"]["day"]) == (["2027-01-05"], [], None, [once], "2027-01-05")
        assert (found["newest"]["verdict"], found["status"]["why"], found["nextListDay"]) == ("once", [], "2027-01-19")
    one = adapter(home)
    assert one.contributions("2027-01-05", books.symbol(1))
    with pytest.raises(KeyError):
        one.contributions("2027-01-12", books.symbol(1))
    books.same_again(home.runtime_root, "2027-01-12")
    found = view(home, "2027-01-12T23:30")
    assert (found["days"], found["since"], found["list"]["day"]) == (["2027-01-12", "2027-01-05"], [], "2027-01-12")
    assert adapter(home).contributions("2027-01-12", books.symbol(1))


def test_a_first_list_computed_once_leaves_no_row_at_all(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", confirmed=False)
    for day in (None, "2027-01-05"):
        found = view(home, "2027-01-06T12:00", day=day)
        assert (found["state"], found["list"], found["days"], [one["what"] for one in found["since"]]) == ("none", None, [], ["once"])


def test_the_same_again_of_other_files_confirms_nothing(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", confirmed=False)
    books.same_again(home.runtime_root, "2027-01-05", files={"list.parquet": "0" * 64})
    assert view(home, "2027-01-06T12:00")["days"] == []


def test_from_ten_in_the_evening_of_the_next_signal_day_a_list_computed_once_counts_as_void(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05", confirmed=False)
    before = view(home, "2027-01-19T21:59")
    assert ([one["what"] for one in before["since"]], before["void"]) == (["once"], [])
    after = view(home, "2027-01-19T22:00")
    assert (after["void"], after["since"][-1], after["list"]["day"]) == (["2027-01-12"], {"day": "2027-01-12", "what": "void", "why": [], "hadList": True}, "2027-01-05")
    assert view(home, "2027-01-19T22:00", day="2027-01-12")["voided"] == {"day": "2027-01-12", "why": None, "hadList": True}


def test_an_evening_without_a_list_that_was_computed_once_runs_out_too(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05", confirmed=False)
    assert ([one["what"] for one in view(home, "2027-01-19T21:59")["since"]], view(home, "2027-01-19T21:59")["void"]) == (["kept"], [])
    after = view(home, "2027-01-19T22:00")
    assert (after["void"], after["newest"]["verdict"], after["list"]["day"]) == (["2027-01-12"], "void", "2027-01-05")
    assert after["since"][-1] == {"day": "2027-01-12", "what": "void", "why": [], "hadList": False}
    assert view(home, "2027-01-19T22:00", day="2027-01-12")["voided"] == {"day": "2027-01-12", "why": None, "hadList": False}


def test_an_evening_without_a_list_that_was_computed_twice_stays(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", verdict="NO LIST WITHIN THE LIMITS", before="2027-01-05")
    assert view(home, "2027-01-26T22:00")["void"] == []


def test_the_program_of_the_evenings_writes_these_lines() -> None:
    lists = pytest.importorskip("quantagent.research.hybrid_evening_list")
    from services.quant_api.adapters import evening_list as page

    assert (lists.FAMILY, lists.TRIES, lists.MADE, lists.VOID, lists.SAME) == (page.FAMILY, page.TRIES, page.MADE, page.VOID, page.SAME)


def test_a_kept_stock_has_no_figure_and_its_contributions_are_why_it_is_kept(home: ApiSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("services.quant_api.services.container.published_result", lambda _backtests: PUBLISHED)
    books.evening(home.runtime_root, "2027-01-05")
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05", kept=2)
    found = view(home, "2027-01-12T23:30")["list"]
    kept = [row for row in found["rows"] if row["kept"]]
    assert [(row["place"], row["score"], row["ranks"], row["isNew"], row["kept"]) for row in kept] == [(None, None, None, False, books.KEPT_WHY)] * 2
    assert all(row["place"] and row["ranks"] and row["kept"] is None for row in found["rows"] if row not in kept) and len(found["rows"]) == 6
    assert found["scored"] == 4 and kept[0]["industry"] and kept[0]["sizeThird"]
    one = adapter(home)
    assert one.contributions("2027-01-12", kept[0]["symbol"]) == {"kept": books.KEPT_WHY}
    assert one.contributions("2027-01-12", books.symbol(0))
    answer = TestClient(create_app(home)).get("/api/factors/evening-list/contributions", params={"day": "2027-01-12", "symbol": kept[0]["symbol"]})
    assert (answer.status_code, answer.json()["data"]) == (200, {"kept": books.KEPT_WHY})


@pytest.mark.parametrize("damage", ["no column", "kept with a score", "kept with a place", "kept with a rank", "kept and new", "unkept without a score",
                                    "unkept without a rank", "not named", "named and not kept", "no reason"])
def test_a_list_whose_kept_stocks_are_not_in_the_program_s_form_is_refused(home: ApiSettings, damage: str) -> None:
    def change(table: pd.DataFrame) -> pd.DataFrame:
        if damage == "no column":
            return table.drop(columns=["kept"])
        held = table.index[-1]
        table["place"] = table["place"].astype("float")
        table.loc[held, ["place", "score", "rank_ridge", "rank_trees", "rank_small", "rank_gru"]] = None
        table.loc[held, ["on_the_last_list", "kept"]] = True
        figure = {"kept with a score": "score", "kept with a place": "place", "kept with a rank": "rank_gru"}.get(damage)
        if figure:
            table.loc[held, figure] = 0.1
        if damage == "kept and new":
            table.loc[held, "on_the_last_list"] = False
        if damage.startswith("unkept"):
            table.loc[0, "score" if damage.endswith("score") else "rank_trees"] = None
        return table

    def said(record: dict) -> dict:
        named = [{"symbol": books.symbol(5), "why": books.KEPT_WHY}]
        if damage == "not named":
            named = []
        if damage == "named and not kept":
            named.append({"symbol": books.symbol(0), "why": books.KEPT_WHY})
        if damage == "no reason":
            named = [{"symbol": books.symbol(5)}]
        return record | {"kept": named}

    books.evening(home.runtime_root, "2027-01-05", change=change, change_said=said)
    found = view(home, "2027-01-06T12:00")
    assert (found["state"], found["broken"], found["list"]) == ("unreadable", "files", None)
