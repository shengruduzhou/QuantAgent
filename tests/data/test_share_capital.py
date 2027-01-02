"""Dated share counts: a record counts only once it was public."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES, DatacenterError
from quantagent.data.ashare.http import FetchOutcome
from quantagent.data.ashare.share_capital import _FIELDS, COLUMNS, fetch_window, normalise, shares_asof


def test_share_records_are_used_only_once_public():
    def row(symbol, effective, notice, shares, reason="定期报告"):
        return {"SECUCODE": symbol, "END_DATE": effective, "NOTICE_DATE": notice,
                "TOTAL_SHARES": shares, "LISTED_A_SHARES": shares / 2, "CHANGE_REASON": reason}

    history = normalise([
        row("A.SZ", "2020-01-01", "2020-01-01", 100.0),
        row("A.SZ", "2020-02-01", "2020-02-10", 130.0, "增发"),     # disclosed later
        row("A.SZ", "2020-01-31", "2020-03-01", 110.0),             # stale report, filed last
        row("A.SZ", "2020-04-01", "2020-04-20", 260.0, "转增股上市"),  # split: price moves on 04-01
        row("A.SZ", "2020-05-01", None, 999.0),                     # undated disclosure
    ], "now")
    assert list(history.columns) == COLUMNS
    dates = pd.DatetimeIndex(["2019-12-31", "2020-01-02", "2020-02-05", "2020-02-10",
                              "2020-03-02", "2020-04-01", "2020-06-01"])
    got = shares_asof(history, dates, pd.Index(["A.SZ", "B.SZ"]), "total_shares")
    np.testing.assert_array_equal(got[:, 0], [np.nan, 100, 100, 130, 130, 260, 260])
    assert np.isnan(got[:, 1]).all()


def test_script_refuses_the_quarantine_window(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "u0_share_capital.py"
    done = subprocess.run([sys.executable, str(script), "--allow-network", "--end", "2025-09-30",
                           "--out", str(tmp_path / "x")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and not (tmp_path / "x").exists()


def test_script_never_overwrites_a_published_vintage(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "u0_share_capital.py"
    published = tmp_path / "share_capital"
    published.mkdir()
    (published / "share_capital.parquet").write_bytes(b"old vintage")
    done = subprocess.run([sys.executable, str(script), "--allow-network", "--end", "2025-08-29",
                           "--out", str(published)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and "exists" in done.stderr
    assert (published / "share_capital.parquet").read_bytes() == b"old vintage"


def test_records_come_from_the_vendors_host_and_have_a_size_limit(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "u0_share_capital.py"
    spec = importlib.util.spec_from_file_location("u0_share_capital", path)
    script, seen = importlib.util.module_from_spec(spec), []
    spec.loader.exec_module(script)

    def refused(client, start, stop):
        seen.append(client)
        raise DatacenterError("refused")
    monkeypatch.setattr(script, "fetch_window", refused)
    monkeypatch.setattr(sys, "argv", ["u0_share_capital.py", "--allow-network", "--end", "2025-08-29",
                                      "--out", str(tmp_path / "x")])
    with pytest.raises(DatacenterError):
        script.main()
    assert not seen[0].follow_redirects and seen[0].max_bytes == MAX_PAGE_BYTES
    assert not (tmp_path / "x").exists()


class _Vendor:
    """Answers one page per call."""

    def __init__(self, *payloads):
        self.payloads = list(payloads)

    def get_json(self, url, params=None):
        return FetchOutcome(ok=True, endpoint=url, retry_class="OK", payload=self.payloads.pop(0))


def _page(rows, pages=1, count=None):
    data = [{**dict.fromkeys(_FIELDS), "SECUCODE": s, "END_DATE": d, "NOTICE_DATE": d, "TOTAL_SHARES": 1.0} for s, d in rows]       # every column that was asked for, as the vendor answers
    return {"result": {"pages": pages, "count": len(rows) if count is None else count, "data": data}}


def test_an_empty_year_or_a_page_served_twice_is_refused():
    a, b = ("A.SZ", "2010-01-04"), ("B.SZ", "2010-01-04")
    assert len(fetch_window(_Vendor(_page([a], 2, 2), _page([b], 2, 2)), "2010-01-01", "2010-12-31")) == 2
    with pytest.raises(DatacenterError, match="duplicate"):
        fetch_window(_Vendor(_page([a], 2, 2), _page([a], 2, 2)), "2010-01-01", "2010-12-31")
    with pytest.raises(DatacenterError, match="返回数据为空"):
        fetch_window(_Vendor({"result": None, "message": "返回数据为空"}), "2010-01-01", "2010-12-31")
