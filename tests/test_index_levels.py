"""The index of each exchange from its publisher: what is read, what is left out and what a check says."""
from __future__ import annotations

import json
from hashlib import sha256

import pandas as pd
import pytest

from scripts import u0_index_levels as levels

DAYS = ["2010-01-04", "2010-01-05", "2010-01-06"]
CALENDAR = pd.DatetimeIndex(DAYS)


def _csi(code, rows):
    return json.dumps({"code": "200", "data": [{"tradeDate": day.replace("-", ""), "indexCode": code, "open": o, "high": h, "low": l,
                                                "close": c, "change": change} for day, o, h, l, c, change in rows]}).encode()


def _cni(code, rows):
    return json.dumps({"code": 200, "data": {"indexCode": code, "item": ["timestamp", "current", "high", "open", "low", "close", "chg"],
                                             "data": [[day, c, h, o, l, c, change] for day, o, h, l, c, change in reversed(rows)]}}).encode()


GOOD = [("2010-01-04", 10.0, 11.0, 9.0, 10.5, None), ("2010-01-05", 10.5, 10.8, 10.2, 10.6, 0.1), ("2010-01-06", 10.6, 10.9, 10.4, 10.7, 0.1)]


def _raw(folder, **other):
    folder.mkdir(parents=True, exist_ok=True)
    kept = {}
    for code in levels.INDEXES:
        body = (_cni if code.startswith("399") else _csi)(code, other.get(f"of_{code}", GOOD))
        (folder / f"{code}.json").write_bytes(body)
        kept[f"{code}.json"] = {"url": levels.address(code, CALENDAR[-1]), "through": DAYS[-1], "retrieved_at": "2026-12-27T00:00:00+00:00",
                                "sha256": sha256(body).hexdigest()}
    (folder / "files.json").write_text(json.dumps(kept))
    return folder


def test_both_publishers_are_read_alike():
    pd.testing.assert_frame_equal(levels.levels(_csi("000001", GOOD), "000001"), levels.levels(_cni("399001", GOOD), "399001"))
    for body, code in ((_csi("000300", GOOD), "000001"), (_cni("399006", GOOD), "399001")):
        with pytest.raises(ValueError):
            levels.levels(body, code)


def test_a_row_on_a_holiday_is_left_out_and_a_day_that_fails_a_check_is_marked(tmp_path):
    holiday = ("2010-01-01", 9.0, 9.0, 9.0, 9.0, None)
    disordered = [GOOD[0], ("2010-01-05", 10.5, 10.4, 10.2, 10.6, 0.1), GOOD[2]]
    raw = _raw(tmp_path / "raw", of_000001=[holiday, *GOOD], of_399001=disordered, of_000985=[GOOD[0], GOOD[1], ("2010-01-06", 10.6, 10.9, 10.4, 10.7, 0.0)])
    assert levels.build(raw, tmp_path / "v1", CALENDAR[-1], CALENDAR) == 4
    table = pd.read_parquet(tmp_path / "v1/indexes.parquet").set_index(["index_code", "trade_date"])
    assert len(table) == 9 and list(table.loc["000001", "quality_status"]) == ["OK"] * 3
    assert list(table.loc["399001", "quality_status"]) == ["OK", "SUSPECT", "OK"]
    assert list(table.loc["000985", "quality_status"]) == ["OK", "OK", "SUSPECT"]
    checks = json.loads((tmp_path / "v1/checks.json").read_text())
    assert checks["000001"]["rows on days without a session, left out"] == ["2010-01-01"] and checks["000001"]["verdict"] == "PASS"
    assert list(checks["399001"]["wrong"]) == ["prices out of order"]
    assert list(checks["000985"]["wrong"]) == ["the close is not the close before plus the change"]
    # Nobody counts the rows known too early: the time from which a level counts as known is set here.
    assert json.loads((tmp_path / "v1" / levels.MANIFEST).read_text())["pit_violation_count"] is None


def test_a_missing_session_fails_and_a_changed_file_is_not_built(tmp_path):
    raw = _raw(tmp_path / "raw", of_000001=GOOD[:2])
    assert levels.build(raw, tmp_path / "v1", CALENDAR[-1], CALENDAR) == 4
    assert json.loads((tmp_path / "v1/checks.json").read_text())["000001"]["wrong"] == {"sessions without a level": ["2010-01-06"]}
    (raw / "000001.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="is not the file that was fetched"):
        levels.build(raw, tmp_path / "v2", CALENDAR[-1], CALENDAR)


def _calendar(tmp_path):
    pd.DataFrame({"trade_date": CALENDAR, "is_open": True}).to_parquet(tmp_path / "calendar.parquet")
    return ["--end", DAYS[-1], "--calendar", str(tmp_path / "calendar.parquet")]


def test_nothing_is_asked_without_leave(tmp_path, capsys):
    assert levels.main([*_calendar(tmp_path), "--folder", str(tmp_path / "2026-12-28")]) == 2
    assert "--allow-network" in capsys.readouterr().out and not (tmp_path / "2026-12-28").exists()


def test_a_finished_table_and_its_answers_are_never_written_again(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "2026-12-28"
    _raw(folder / "raw")
    # the answers are here already, so the table is built without the network
    assert levels.main([*_calendar(tmp_path), "--folder", str(folder)]) == 0
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    assert (folder / "indexes.manifest.json") in before
    monkeypatch.setattr(levels, "fetch", lambda *_: pytest.fail("asked again"))
    assert levels.main([*_calendar(tmp_path), "--folder", str(folder), "--allow-network"]) == 2
    assert levels.build(folder / "raw", folder, CALENDAR[-1], CALENDAR) == 2
    assert "never written again" in capsys.readouterr().out
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == before


def test_a_folder_is_named_by_the_last_session_it_holds_and_a_second_build_gets_a_letter(tmp_path, monkeypatch):
    monkeypatch.setattr(levels, "ROOT_OF_TABLES", tmp_path / "tables")
    for name in (DAYS[-1], f"{DAYS[-1]}b"):
        _raw(tmp_path / "tables" / name / "raw")
        assert levels.main(_calendar(tmp_path)) == 0
        assert (tmp_path / "tables" / name / "indexes.manifest.json").exists()

