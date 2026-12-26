"""The list of the older reports, and that their download keeps to its own store, its pace and the marker of a refusal."""
from __future__ import annotations

import argparse
import json
from datetime import time

import pandas as pd
import pytest

from quantagent.data.ashare.http import HOST_MIN_INTERVAL
from scripts import u0_older_reports as older


def _index():
    """(first publications, announcements) of a few companies."""
    rows = [("600001.SH", "2013-09-30", "a1", False), ("600001.SH", "2009-12-31", "a2", False), ("000002.SZ", "2011-06-30", "a3", False),
            ("000002.SZ", "2013-12-31", "a4", False), ("000002.SZ", "2009-09-30", "a5", False), ("920002.BJ", "2011-06-30", "a6", False),
            ("200002.SZ", "2011-06-30", "a7", False)]
    first = pd.DataFrame(rows, columns=["symbol", "report_period", "announcementId", "is_revised"])
    first["report_period"] = pd.to_datetime(first["report_period"])
    first = first.assign(ann_date=first["report_period"] + pd.Timedelta(days=60), available_at=first["report_period"] + pd.Timedelta(days=61),
                         document_url="finalpage/" + first["announcementId"] + ".PDF", report_type="q3", first_doc_is_revised=False)
    titles = [("600001.SH", "a1", "2013年第三季度报告", "q3", "2013-10-30"), ("600001.SH", "b1", "2013年第三季度报告（更正后）", "q3", "2013-12-02"),
              ("600001.SH", "b2", "2013年第三季度报告更正公告", "q3", "2013-12-02"), ("000002.SZ", "b3", "2013年年度报告（修订版）", "annual", "2014-06-02"),
              ("000002.SZ", "a3", "2011年半年度报告", "semiannual", "2011-08-30"), ("920002.BJ", "b4", "2011年半年度报告（更正后）", "semiannual", "2011-09-30")]
    announcements = pd.DataFrame(titles, columns=["symbol", "announcementId", "title", "category", "ann_date"])
    announcements["ann_date"] = pd.to_datetime(announcements["ann_date"])
    announcements["adjunctUrl"] = "finalpage/" + announcements["announcementId"] + ".PDF"
    labels = pd.DataFrame([older.disclosures.classify_title(t) for t in announcements["title"]])
    return first, pd.concat([announcements, labels], axis=1)


def test_the_list_is_the_older_reports_of_shanghai_and_shenzhen_the_newest_first():
    found = older.wanted(*_index())
    assert found["announcementId"].tolist() == ["a1", "a3", "a2", "b1"] and found["corrected_version"].tolist() == [False, False, False, True]
    assert found["document_url"].notna().all()


def test_the_download_has_a_store_of_its_own_and_two_requests_a_second(tmp_path, monkeypatch):
    first, announcements = _index()
    (tmp_path / older.FOLDER).mkdir()
    older.wanted(first, announcements).to_parquet(tmp_path / older.FOLDER / "reports.parquet")
    with pytest.raises(SystemExit, match="not the fixed list"):
        older.fixed_list(tmp_path)
    path = tmp_path / older.FOLDER / "reports.parquet"
    monkeypatch.setattr(older, "LISTED", (4, older.build.hash_file(path)))
    monkeypatch.setitem(HOST_MIN_INTERVAL, "static.cninfo.com.cn", 0.25)
    asked = []

    def fetch(jobs, store, *, threads, workers, paused):
        asked.append((list(jobs), store, HOST_MIN_INTERVAL["static.cninfo.com.cn"]))
        return {"stopped": None}

    monkeypatch.setattr(older.build.filing_store, "fetch_filings", fetch)
    monkeypatch.setattr(older.build, "paused_reason", lambda now, stop_at: None)
    args = argparse.Namespace(root=tmp_path, trial=None, threads=3, workers=1, stop_at=time(5, 45))
    older.cmd_fetch(args)
    (jobs, store, interval), = asked
    assert [j[0] for j in jobs] == ["a1", "a3", "a2", "b1"] and interval == 0.5
    assert store == tmp_path / "_raw/filings_older.sqlite" and not (tmp_path / "_raw/filings.sqlite").exists()
    (tmp_path / "_raw/HOST_REFUSED.json").write_text(json.dumps({"at": "2026-12-27", "reason": "HTTP 403"}))
    with pytest.raises(SystemExit, match="HTTP 403"):
        older.cmd_fetch(args)
    assert len(asked) == 1
