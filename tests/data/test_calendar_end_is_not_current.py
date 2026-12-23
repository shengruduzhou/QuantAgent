"""Cycle 33: when a calendar ends, "the last session" stops moving and every
reader that only filters it reports "current". The supervisor asked Sina, which
has no 2027 rows: from 2027-01-04 its target would have stayed 2026-12-31."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import catchup_panel_chunked as cu  # noqa: E402
import fresh_blind_healthcheck as health  # noqa: E402
import repair_panel_holes as rh  # noqa: E402
import u0_pit_intervals as pit  # noqa: E402

from quantagent.data.ashare import calendar_notices as cn  # noqa: E402

FIXTURE = json.loads((Path(__file__).resolve().parents[1]
                      / "fixtures/calendar_notices/notices.json").read_text())


def _cst(text):
    return pd.Timestamp(text, tz="Asia/Shanghai")


@pytest.fixture(scope="module")
def extended():
    """2026 as the vendor has it plus 2027 from the State Council notice."""
    entry = FIXTURE["state_council"]["2027"]
    closures = cn.parse_state_council_notice("\n".join(entry), 2027)
    december = pd.bdate_range("2026-12-01", "2026-12-31")
    return pd.DataFrame({"trade_date": [*december, *pd.to_datetime(cn.derive_sessions(2027, closures))],
                         "is_open": True})


@pytest.mark.parametrize("now, target", [
    ("2027-01-04 15:59", "2026-12-31"),
    ("2027-01-04 16:00", "2027-01-04"),
    ("2027-01-05 05:00", "2027-01-04"),          # the 06:00 JST run
    ("2027-02-10 17:00", "2027-02-04"),          # inside the Lunar New Year closure
    ("2027-02-15 17:00", "2027-02-15"),          # reopening
])
def test_target_follows_the_local_calendar(extended, now, target) -> None:
    assert cn.last_published_session(extended, _cst(now)) == pd.Timestamp(target)


def test_a_weekend_make_up_workday_is_not_a_target(extended) -> None:
    for day in ("2027-01-31", "2027-02-14", "2027-05-08", "2027-09-26", "2027-10-09"):
        assert pd.Timestamp(day).weekday() >= 5
        got = cn.last_published_session(extended, _cst(f"{day} 17:00"))
        assert got < pd.Timestamp(day) and got in set(extended["trade_date"])


def test_a_host_clock_in_another_timezone_gives_the_same_target(extended) -> None:
    assert cn.last_published_session(extended, pd.Timestamp("2027-01-04 17:00", tz="Asia/Tokyo")) \
        == pd.Timestamp("2027-01-04")
    assert cn.published_through(pd.Timestamp("2027-01-04 16:59", tz="Asia/Tokyo")) \
        == pd.Timestamp("2027-01-03")


def test_a_calendar_that_ends_before_today_is_an_error(extended) -> None:
    vendor_only = extended[extended["trade_date"] <= "2026-12-31"]
    assert cn.last_published_session(vendor_only, _cst("2026-12-31 17:00")) == pd.Timestamp("2026-12-31")
    for now in ("2027-01-01 05:00", "2027-01-04 15:00", "2027-01-04 17:00"):
        with pytest.raises(cn.CalendarExpired, match="ends 2026-12-31"):
            cn.last_published_session(vendor_only, _cst(now))


def test_supervisor_target_state_and_exit_code(extended, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cu, "PANEL", tmp_path / "panel.parquet")
    monkeypatch.setattr(cu, "CALENDAR", tmp_path / "calendar.parquet")
    pd.DataFrame({"trade_date": [pd.Timestamp("2026-12-31")]}).to_parquet(cu.PANEL)
    extended.to_parquet(cu.CALENDAR)
    assert cu.target_and_state(_cst("2027-01-04 15:00")) == "2026-12-31 2026-12-31 CURRENT"
    assert cu.target_and_state(_cst("2027-01-04 17:00")) == "2026-12-31 2027-01-04 BEHIND"
    extended[extended["trade_date"] <= "2020"].to_parquet(cu.CALENDAR)
    monkeypatch.setattr(sys, "argv", ["catchup", "--print-target"])
    assert cu.main() == cu.EXIT_CALENDAR_EXPIRED
    out = capsys.readouterr()
    assert out.out == "" and "CALENDAR_EXPIRED" in out.err


def test_supervisor_has_no_calendar_rule_of_its_own() -> None:
    text = (SCRIPTS / "catchup_supervisor.sh").read_text()
    assert "tool_trade_date_hist_sina" not in text and "weekday()" not in text
    assert "catchup_panel_chunked.py --print-target" in text and "exit 6" in text
    # the ST register resolves effective dates against the calendar
    assert text.index("\nrefresh_evidence calendar") < text.index("bash scripts/u0_st_register_refresh.sh")


def test_health_counts_missing_sessions_not_days(extended, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(health, "PIT", tmp_path)
    path = tmp_path / "trading_calendar.parquet"

    def status(pmax, now):
        one = health.freshness_check(pd.Timestamp(pmax), 0, _cst(now))
        return one["status"], one["evidence"]["sessions_behind"]
    extended.to_parquet(path)
    assert status("2026-12-31", "2027-01-04 17:30") == ("OK", 1)       # tomorrow's 06:00 run
    assert status("2026-12-31", "2027-01-05 17:30") == ("FAIL", 2)     # that run did not deliver
    assert status("2027-02-04", "2027-02-12 17:30") == ("OK", 0)       # eight days, no session
    extended[extended["trade_date"] <= "2026-12-31"].to_parquet(path)
    assert status("2026-12-31", "2027-01-04 17:30") == ("FAIL", None)


def test_other_readers_refuse_an_ended_calendar(tmp_path, monkeypatch) -> None:
    ended = tmp_path / "calendar.parquet"
    pd.DataFrame({"trade_date": pd.to_datetime(["2020-01-02"]), "is_open": True}).to_parquet(ended)
    monkeypatch.setitem(sys.modules, "akshare", argparse.Namespace())
    args = argparse.Namespace(calendar=str(ended), out_dir=str(tmp_path / "out"),
                              start="2019-12-01", end=None, max_minutes=1.0)
    with pytest.raises(cn.CalendarExpired):         # used to exit 0 with nothing fetched
        pit.cmd_suspension(args)
    monkeypatch.setattr(rh.cu, "CALENDAR", ended)
    monkeypatch.setattr(rh.cu, "_load_required_st_evidence", lambda path: None)
    monkeypatch.setattr(sys, "argv", ["repair", "--record-dir", str(tmp_path)])
    with pytest.raises(cn.CalendarExpired):         # would record existing bars as absent
        rh.main()


def test_st_register_is_not_published_past_the_calendar(monkeypatch) -> None:
    """The last state used to be extended through ``as_of`` with no event applied."""
    import u0_st_forward as forward

    from quantagent.data.ashare.st_announcements import Calendar

    calendar = Calendar.from_dates(pd.bdate_range("2026-12-01", "2026-12-31"))
    calendar.require_covers(pd.Timestamp("2026-12-31"))
    published = []
    monkeypatch.setattr(forward, "_calendar", lambda: calendar)
    monkeypatch.setattr(forward, "_st30", lambda: argparse.Namespace(cmd_publish=published.append))
    with pytest.raises(ValueError, match="extend the trading calendar"):
        forward.cmd_publish(argparse.Namespace(as_of="2027-01-05"))
    assert published == []                           # the previous table stays in place


@pytest.mark.parametrize("panel_max, now, status, behind", [
    ("2027-02-04", "2027-02-10 17:30", "OK", 0),          # closure: 6 calendar days, nothing missing
    ("2027-02-04", "2027-02-15 17:30", "OK", 1),          # first session back, 11 calendar days
    ("2027-02-03", "2027-02-10 17:30", "OK", 1),
    ("2027-02-02", "2027-02-10 17:30", "STALE", 2),
    ("2027-01-11", "2027-01-14 17:30", "STALE", 3),       # 3 calendar days, 3 sessions missing
])
def test_the_runner_counts_sessions_not_calendar_days(
        extended, tmp_path, monkeypatch, panel_max, now, status, behind) -> None:
    import fresh_blind_daily as daily

    monkeypatch.setattr(daily, "PANEL", tmp_path / "panel.parquet")
    monkeypatch.setattr(daily, "CALENDAR", tmp_path / "calendar.parquet")
    monkeypatch.setattr(daily, "integrity_report", lambda: {"status": "COMPLETE"})
    pd.DataFrame({"trade_date": [pd.Timestamp(panel_max)]}).to_parquet(daily.PANEL)
    extended.to_parquet(daily.CALENDAR)
    out = daily.step_freshness(_cst(now))
    assert (out["status"], out["sessions_behind"]) == (status, behind)
    extended[extended["trade_date"] <= "2026-12-31"].to_parquet(daily.CALENDAR)
    assert daily.step_freshness(_cst(now))["status"] == "STALE"        # unknown is not current
