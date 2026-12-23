"""A failed or missing closing snapshot is visible in the daily health record."""
from __future__ import annotations

import json

import pandas as pd

from tests.data.test_fresh_health_record import _calendar, health  # noqa: F401 - fixture


def _published(health, *days):  # noqa: F811
    for day in days:
        folder = health.PIT.parent / "eod_snapshots/published" / day
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text("{}")


def _at(stamp):
    return pd.Timestamp(stamp, tz="Asia/Shanghai")


def test_missing_and_refused_captures_are_warnings_with_their_reason(health):  # noqa: F811
    _calendar(health)
    one = health.eod_snapshot_check(_at("2026-12-22 17:30"))
    assert one["status"] == "WARN" and "2026-12-22: no run left a record" in one["detail"][0]
    _published(health, "2026-12-18", "2026-12-21", ".2026-12-22.tmp-9")
    refused = health.PIT.parent / "eod_snapshots/refused"
    refused.mkdir()
    (refused / "2026-12-22_20261222T164000.json").write_text(json.dumps({"reasons": ["completeness 93.3% < 99.5%"]}))
    one = health.eod_snapshot_check(_at("2026-12-22 17:30"))
    assert one["detail"] == ["EOD_SNAPSHOT_MISSING 2026-12-22: completeness 93.3% < 99.5%"]
    assert one["evidence"] == {"last_published": "2026-12-21", "missing": ["2026-12-22"]}


def test_a_captured_session_is_ok_and_today_is_not_due_before_the_first_run_ends(health):  # noqa: F811
    _calendar(health)
    _published(health, "2026-12-21")
    assert health.eod_snapshot_check(_at("2026-12-22 16:45"))["status"] == "OK"
    assert health.eod_snapshot_check(_at("2026-12-22 17:30"))["status"] == "WARN"
    _published(health, "2026-12-22")
    assert health.eod_snapshot_check(_at("2026-12-22 17:30"))["status"] == "OK"


def test_an_unreadable_calendar_is_not_a_captured_snapshot(health):  # noqa: F811
    assert "EOD_SNAPSHOT_UNKNOWN" in health.eod_snapshot_check(_at("2026-12-22 17:30"))["detail"][0]
