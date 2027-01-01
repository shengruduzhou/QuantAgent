"""The evening list of the hybrid as the server gives it, from made-up books in a temporary runtime."""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from services.quant_api.adapters.evening_list import EveningListAdapter
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from tests.quant_ui import evening_books as books

CHINA = ZoneInfo("Asia/Shanghai")
MARK = books.pair("分钟线不全。", "Minute bars incomplete.")


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=CHINA)


@pytest.fixture
def home(empty_quant_ui_settings: ApiSettings):
    books.calendar(empty_quant_ui_settings.runtime_root)
    books.industries(empty_quant_ui_settings.runtime_root)
    return empty_quant_ui_settings


def view(home: ApiSettings, now: str = "2027-01-13T12:00", day: str | None = None) -> dict:
    return EveningListAdapter(home, SecurityDirectory(home)).view(day, at(now))


def test_before_the_first_list_there_is_nothing_and_the_next_day_comes_from_the_calendar(home: ApiSettings) -> None:
    found = view(home, "2027-01-02T12:00")
    assert (found["state"], found["days"], found["list"], found["newest"], found["status"]["state"]) == ("none", [], None, None, "missing")
    assert found["nextListDay"] == "2027-01-05"                                    # a Tuesday, the fifth session after the one before
    assert view(home, "2027-01-05T18:00")["nextListDay"] == "2027-01-05"           # tonight's, before it is made


def test_a_list_gives_its_rows_and_only_the_fields_the_rules_allow(home: ApiSettings) -> None:
    books.evening(home.runtime_root, "2027-01-05", marks=[MARK])
    books.evening(home.runtime_root, "2027-01-12", before="2027-01-05")
    found = view(home)
    assert (found["state"], found["days"], found["newest"]) == ("listed", ["2027-01-12", "2027-01-05"], {"day": "2027-01-12", "verdict": "list"})
    shown = found["list"]
    assert (shown["day"], shown["before"], shown["lastTraining"], shown["scored"]) == ("2027-01-12", "2027-01-05", "2025-08-22", 6)
    assert set(shown["rows"][0]) == {"symbol", "name", "industry", "sizeThird", "place", "score", "ranks", "isNew"}
    assert "12.34" not in json.dumps(found)                                         # a price in the file never leaves it
    assert [row["isNew"] for row in shown["rows"]] == [False, True, False, True, False, True]
    assert [row["industry"] for row in shown["rows"][:2]] == ["电子", "银行"]
    assert view(home, day="2027-01-05")["list"]["marks"] == [MARK]
    assert view(home)["nextListDay"] == "2027-01-19"
    with pytest.raises(KeyError):
        view(home, day="2027-01-19")


def test_a_changed_file_gives_no_row(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    (folder / "list.json").write_text((folder / "list.json").read_text().replace("2025-08-22", "2026-08-22"))
    found = view(home, "2027-01-06T12:00")
    assert (found["state"], found["broken"], found["list"], found["days"]) == ("unreadable", "files", None, ["2027-01-05"])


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
    assert (found["newest"], found["list"]["day"], found["days"]) == ({"day": "2027-01-12", "verdict": "kept"}, "2027-01-05", ["2027-01-05"])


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
    books.status(home.runtime_root, said, day)
    assert view(home, now)["status"]["state"] == shown


def test_a_status_older_than_the_newest_list_is_stale_and_an_evening_going_on_is_the_next(home: ApiSettings) -> None:
    books.status(home.runtime_root, "waiting", "2027-01-06")
    books.evening(home.runtime_root, "2027-01-12")
    assert view(home)["status"]["state"] == "stale"
    books.status(home.runtime_root, "refused for now", "2027-01-19", next_try="2027-01-20T07:00:00+08:00", why=[MARK])
    found = view(home, "2027-01-20T01:00")
    assert (found["nextListDay"], found["status"]["nextTry"], found["status"]["why"]) == ("2027-01-19", "2027-01-20T07:00:00+08:00", [MARK])


def test_contributions_are_of_one_listed_stock_and_of_files_that_hold(home: ApiSettings) -> None:
    folder = books.evening(home.runtime_root, "2027-01-05")
    adapter = EveningListAdapter(home, SecurityDirectory(home))
    rows = adapter.contributions("2027-01-05", books.symbol(1))
    assert len(rows) == 3 * 7 + 1 and {row["learner"] for row in rows} == set(books.LEARNERS) and set(rows[0]) == {"learner", "groupId", "contribution"}
    for day, name in (("2027-01-05", books.symbol(99)), ("2027-01-12", books.symbol(1))):
        with pytest.raises(KeyError):
            adapter.contributions(day, name)
    (folder / "contributions.parquet").write_bytes(b"PAR1")
    with pytest.raises(ValueError):
        adapter.contributions("2027-01-05", books.symbol(1))


def test_the_server_answers_in_both_languages_and_leaves_the_pairs_alone(home: ApiSettings) -> None:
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
