"""Dated share counts: a record counts only once it was public."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.share_capital import COLUMNS, normalise, shares_asof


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
