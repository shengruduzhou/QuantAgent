"""Cycle 33: the trading calendar extends itself from official closure notices."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import calendar_notices as cn

ROOT = Path(__file__).resolve().parents[2]
FIX = json.loads((ROOT / "tests/fixtures/calendar_notices/notices.json").read_text())
TRUTH = {int(y): {pd.Timestamp(d) for d in days}
         for y, days in FIX["truth_weekday_closures"].items()}


def _sessions(year: int) -> set[pd.Timestamp]:
    return set(pd.bdate_range(f"{year}-01-01", f"{year}-12-31")) - TRUTH[year]


def _notice(tier: str, year: int, text: str | None = None) -> cn.Notice:
    text = text or "\n".join(FIX[tier][str(year)])
    return cn.Notice(year=year, tier=tier, url=f"https://example/{tier}/{year}",
                     title=f"{tier} {year}", published=f"{year - 1}-11-05", text=text,
                     raw_sha256="0" * 64, retrieved_at="2026-12-22T10:00:00+00:00",
                     closures=cn.PARSERS[tier](text, year))


def _calendar(*years: int, quality: str = "OK") -> pd.DataFrame:
    dates = sorted(d for y in years for d in _sessions(y))
    return pd.DataFrame({
        "trade_date": dates, "exchange": "SSE_SZSE", "is_open": True, "source": "sina",
        "source_endpoint": "sina trading calendar", "retrieved_at": "2026-07-26T11:45:14+00:00",
        "available_at": [str(d.date()) for d in dates], "quality_status": quality})


@pytest.mark.parametrize("tier,year", [
    *[("state_council", y) for y in (2016, 2017, 2021, 2022, 2023, 2024, 2025, 2026)],
    *[("exchange", y) for y in (2023, 2024, 2025, 2026)]])
def test_rule_reproduces_every_validated_year(tier, year) -> None:
    derived = cn.derive_sessions(year, _notice(tier, year).closures)
    assert cn.sessions_difference(_sessions(year), derived) == {
        "only_in_truth": [], "only_in_derived": []}


def test_new_years_eve_2024_is_closed_although_not_a_public_holiday() -> None:
    line = next(x for x in FIX["state_council"]["2024"] if "春节" in x)
    assert "2月10日至17日放假" in line                       # the eve is only "encouraged"
    assert date(2024, 2, 9) in _notice("state_council", 2024).closures


def test_2027_sessions_from_the_state_council_notice() -> None:
    sessions = cn.derive_sessions(2027, _notice("state_council", 2027).closures)
    assert len(sessions) == 243
    assert sessions[0] == pd.Timestamp("2027-01-04")
    assert not {pd.Timestamp("2027-01-31"), pd.Timestamp("2027-02-14"),      # make-up workdays
                pd.Timestamp("2027-05-08")} & set(sessions)


@pytest.mark.parametrize("old,new,message", [
    ("2月15日（农历腊月二十八、周日）", "2月16日（农历腊月二十八、周日）", "is printed as"),
    ("共9天", "共8天", "says 8 days, read 9"),
    ("2月14日（周六）", "2月13日（周五）", "not a weekend day"),
])
def test_misread_state_council_text_is_refused(old, new, message) -> None:
    text = "\n".join(FIX["state_council"]["2026"])
    assert old in text
    with pytest.raises(cn.CalendarNoticeError, match=message):
        cn.parse_state_council_notice(text.replace(old, new), 2026)


def test_exchange_reopening_date_must_agree_with_the_closure() -> None:
    text = "\n".join(FIX["exchange"]["2026"])
    broken = text.replace("2月24日（星期二）起照常开市", "2月25日（星期三）起照常开市")
    assert broken != text
    with pytest.raises(cn.CalendarNoticeError, match="announced as reopening"):
        cn.parse_exchange_notice(broken, 2026)
    with pytest.raises(cn.CalendarNoticeError, match="no paragraph for"):
        cn.parse_exchange_notice("\n".join(FIX["exchange"]["2026"][:-1]), 2026)


def test_extension_keeps_confirmed_rows_verbatim_and_marks_provisional_ones() -> None:
    old = _calendar(2025, 2026)
    new, _ = cn.merge_calendar(old, None, [_notice("state_council", 2027)])
    pd.testing.assert_frame_equal(new.iloc[:len(old)].reset_index(drop=True), old)
    added = new.iloc[len(old):]
    assert len(added) == 243
    assert set(added["quality_status"]) == {"PROVISIONAL_STATE_COUNCIL_NOTICE"}
    assert set(added["available_at"]) == {"2026-11-05"}      # when it became public
    # the same notice again changes nothing
    again, actions = cn.merge_calendar(new, None, [_notice("state_council", 2027)])
    assert actions == []
    pd.testing.assert_frame_equal(again, new)


def test_exchange_notice_upgrades_or_refuses_a_provisional_year() -> None:
    base, _ = cn.merge_calendar(_calendar(2024, 2025), None, [_notice("state_council", 2026)])
    up, actions = cn.merge_calendar(base, None, [_notice("exchange", 2026)])
    assert set(up.loc[cn.is_derived(up), "quality_status"]) == {"DERIVED_EXCHANGE_NOTICE"}
    assert actions == ["2026 upgraded to DERIVED_EXCHANGE_NOTICE"]
    text = "\n".join(FIX["exchange"]["2026"]).replace(
        "5月1日（星期五）至5月5日（星期二）休市，5月6日（星期三）", "5月1日（星期五）至5月4日（星期一）休市，5月5日（星期二）")
    with pytest.raises(cn.CalendarConflict, match="2026-05-05"):
        cn.merge_calendar(base, None, [_notice("exchange", 2026, text)])


def test_vendor_must_reconcile_with_derived_rows() -> None:
    base, _ = cn.merge_calendar(_calendar(2025), None, [_notice("state_council", 2026)])
    good, _ = cn.merge_calendar(base, _calendar(2025, 2026), [])
    assert not cn.is_derived(good).any() and len(good) == len(base)
    vendor = _calendar(2025, 2026)
    for bad in (vendor[vendor["trade_date"] != "2026-06-22"],
                pd.concat([vendor, vendor.tail(1).assign(trade_date=pd.Timestamp("2026-06-19"))])):
        with pytest.raises(cn.CalendarConflict, match="derived from official notices"):
            cn.merge_calendar(base, bad, [])


def test_vendor_ending_before_the_derived_rows_is_not_a_regression() -> None:
    base, _ = cn.merge_calendar(_calendar(2025), None, [_notice("state_council", 2026)])
    same, actions = cn.merge_calendar(base, _calendar(2025), [])
    assert actions == [] and len(same) == len(base)
    with pytest.raises(cn.CalendarConflict, match="confirmed history"):
        cn.merge_calendar(base, _calendar(2025).iloc[1:], [])


def test_a_year_cannot_be_appended_over_a_gap() -> None:
    with pytest.raises(cn.CalendarConflict, match="cannot append 2026"):
        cn.merge_calendar(_calendar(2024), None, [_notice("state_council", 2026)])


def _script():
    spec = importlib.util.spec_from_file_location("pit_intervals_cal", ROOT / "scripts/u0_pit_intervals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(mod, monkeypatch, tmp_path, vendor, notice):
    fake = types.ModuleType("akshare")
    fake.tool_trade_date_hist_sina = lambda: pd.DataFrame({"trade_date": vendor})
    monkeypatch.setitem(sys.modules, "akshare", fake)
    monkeypatch.setattr(mod.calendar_notices, "fetch_exchange_notice", lambda c, y: None)
    monkeypatch.setattr(mod.calendar_notices, "fetch_state_council_notice",
                        lambda c, y: (notice, "<html/>") if notice and y == notice.year else None)
    monkeypatch.setattr(mod, "_notice_years", lambda cal, today: [notice.year] if notice else [])
    rc = mod.cmd_calendar(argparse.Namespace(out_dir=str(tmp_path), calendar=None))
    manifest = json.loads((tmp_path / "trading_calendar_manifest.json").read_text())
    return rc, manifest


def test_calendar_command_extends_then_refuses_a_conflicting_vendor(tmp_path, monkeypatch) -> None:
    mod = _script()
    monkeypatch.setattr(mod, "OUT", tmp_path)
    table = tmp_path / "trading_calendar.parquet"
    _calendar(2025).to_parquet(table, index=False)
    vendor = sorted(_sessions(2025))
    rc, manifest = _run(mod, monkeypatch, tmp_path, vendor, _notice("state_council", 2026))
    assert rc == 0 and manifest["last"] == "2026-12-31"      # old code: stays at 2025-12-31
    assert manifest["notices"][0]["published"] == "2025-11-05"
    assert list(tmp_path.glob("_calendar_notices/state_council_2026_*.html"))
    before = table.read_bytes()
    bad_vendor = sorted(_sessions(2025) | (_sessions(2026) - {pd.Timestamp("2026-06-22")}))
    rc, manifest = _run(mod, monkeypatch, tmp_path, bad_vendor, None)
    assert rc == mod.EXIT_CALENDAR_CONFLICT
    assert "2026-06-22" in manifest["conflict"]
    assert table.read_bytes() == before
