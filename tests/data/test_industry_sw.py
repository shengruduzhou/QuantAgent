"""Dated Shenwan membership: availability, one system per date, unknown stays unknown."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.industry_sw import (
    FILES, MAX_FILE_BYTES, SWITCH_2014, SWITCH_2021, IndustrySourceError, attach_availability,
    build_intervals, industry_codes, parse_history, parse_level1)

LEVEL1 = {"SW2014": {"220101": "化工", "210101": "采掘", "270101": "电子"},
          "SW2021": {"220101": "基础化工", "750101": "石油石化", "270101": "电子"}}


def history(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "inclusion", "industry_code", "updated"])
    return frame.assign(inclusion=pd.to_datetime(frame["inclusion"], format="ISO8601"),
                        updated=pd.to_datetime(frame["updated"], format="ISO8601"))


def in_force(table: pd.DataFrame, symbol: str, day: str) -> str | None:
    day = pd.Timestamp(day)
    row = table[(table["symbol"] == symbol) & (table["start_date"] <= day)
                & (table["end_date"].isna() | (table["end_date"] >= day))]
    assert len(row) <= 1
    return row["industry"].iloc[0] if len(row) else None


def test_edit_time_bounds_availability_and_a_late_edit_is_not_believed():
    out = attach_availability(history(
        ("A.SZ", "2019-07-24", "270101", "2019-08-09 15:39"),
        ("B.SZ", "2019-07-24", "270101", "2024-07-29 11:30"),
        ("C.SZ", "2019-07-24 18:00", "270101", "2019-07-24 11:00")))
    assert out["availability_basis"].tolist() == ["EDIT_TIME", "ASSUMED_31D", "EDIT_TIME"]
    assert out["usable_from"].tolist() == [pd.Timestamp("2019-08-10"), pd.Timestamp("2019-08-24"),
                                           pd.Timestamp("2019-07-25")]


def test_2021_reclassification_is_not_back_dated_and_systems_never_mix():
    table = build_intervals(history(
        ("A.SH", "2010-01-04", "210101", "2015-10-27"), ("A.SH", "2021-07-30", "750101", "2025-10-15"),
        ("B.SZ", "2010-01-04", "220101", "2015-10-27"),                    # code kept, no 2021 row
        ("C.SZ", "2010-01-04", "210101", "2015-10-27"),                    # code gone in 2021
        ("D.SZ", "2010-01-04", "270101", "2015-10-27"), ("D.SZ", "2021-07-15", "220101", "2025-01-08"),
        ("E.BJ", "2021-07-30", "270101", "2025-10-10")), LEVEL1)
    before, after = SWITCH_2021 - pd.Timedelta(days=1), SWITCH_2021
    assert in_force(table, "A.SH", before) == "SW2014:采掘"
    assert in_force(table, "A.SH", after) == "SW2021:石油石化"
    assert in_force(table, "B.SZ", before) == "SW2014:化工"
    assert in_force(table, "B.SZ", after) == "SW2021:基础化工"
    assert in_force(table, "C.SZ", before) == "SW2014:采掘" and in_force(table, "C.SZ", after) is None
    assert in_force(table, "D.SZ", after) == "SW2021:电子"                  # July change not usable yet
    assert in_force(table, "D.SZ", "2021-08-16") == "SW2021:基础化工"
    assert in_force(table, "E.BJ", "2021-08-27") is None                   # the notice is not proof for BSE
    assert in_force(table, "E.BJ", "2021-08-30") == "SW2021:电子"
    for day in pd.date_range("2014-03-01", "2021-12-31", freq="7D").union([before, after]):
        live = table[(table["start_date"] <= day) & (table["end_date"].isna() | (table["end_date"] >= day))]
        assert live["system"].nunique() <= 1, day


def test_nothing_is_named_before_the_2014_system():
    table = build_intervals(history(("A.SZ", "2000-01-04", "270101", "2015-10-27")), LEVEL1)
    assert table["start_date"].min() == SWITCH_2014


def test_later_inclusion_wins_even_if_an_older_row_becomes_usable_afterwards():
    table = build_intervals(history(
        ("A.SZ", "2018-07-01", "270101", "2024-01-01"),                    # usable 2018-08-01
        ("A.SZ", "2018-07-13", "210101", "2018-07-13 10:00")), LEVEL1)     # usable 2018-07-14
    assert in_force(table, "A.SZ", "2018-07-13") is None
    assert in_force(table, "A.SZ", "2018-12-28") == "SW2014:采掘"


def test_as_of_lookup_accepts_the_published_table():
    table = build_intervals(history(
        ("A.SH", "2010-01-04", "210101", "2015-10-27"), ("A.SH", "2021-07-30", "750101", "2021-07-31 16:18"),
        ("B.SZ", "2020-08-03 09:00", "270101", "2020-08-05 10:00")), LEVEL1)
    dates = pd.DatetimeIndex(["2020-08-05", "2020-08-06", "2021-07-30", "2021-08-02"])
    codes, names = industry_codes(table, dates, pd.Index(["A.SH", "B.SZ", "X.SZ"]))
    label = [[names[c] if c >= 0 else None for c in row] for row in codes]
    assert label == [["SW2014:采掘", None, None], ["SW2014:采掘", "SW2014:电子", None],
                     ["SW2014:采掘", "SW2014:电子", None], ["SW2021:石油石化", "SW2021:电子", None]]


def test_a_late_reclassification_carries_the_old_industry_until_it_is_public():
    dates = pd.bdate_range("2020-01-01", periods=10)
    rows = pd.DataFrame({
        "symbol": ["A.SZ", "A.SZ", "B.SZ", "B.SZ", "C.SZ", "C.SZ"], "industry": ["x", "y"] * 3,
        "start_date": [dates[0], dates[4], dates[0], dates[4], dates[0], dates[6]],
        "end_date": [dates[3], pd.NaT, dates[4], pd.NaT, dates[3], pd.NaT],   # B: end equals next start
        "available_at": [dates[0], dates[7], dates[0], dates[4], dates[0], dates[6]]})
    codes, _ = industry_codes(rows, dates, pd.Index(["A.SZ", "B.SZ", "C.SZ"]))
    np.testing.assert_array_equal(codes[:, 0], [0] * 7 + [1] * 3)
    np.testing.assert_array_equal(codes[:, 1], [0] * 4 + [1] * 6)
    np.testing.assert_array_equal(codes[:, 2], [0] * 4 + [-1] * 2 + [1] * 4)  # a declared gap stays a gap


def test_industry_membership_must_be_dated():
    dates = pd.bdate_range("2020-01-01", periods=10)
    symbols = pd.Index(["A.SZ", "B.SZ", "C.SZ"])
    rows = pd.DataFrame({
        "symbol": ["A.SZ", "A.SZ", "B.SZ"], "industry": ["x", "y", "y"],
        "start_date": [dates[0], dates[4], dates[0]], "end_date": [dates[3], pd.NaT, pd.NaT],
        "available_at": [dates[0], dates[4], dates[7]]})
    codes, names = industry_codes(rows, dates, symbols)
    assert names == ("x", "y")
    np.testing.assert_array_equal(codes[:, 0], [0] * 4 + [1] * 6)
    np.testing.assert_array_equal(codes[:, 1], [-1] * 7 + [1] * 3)     # known only once available
    assert (codes[:, 2] == -1).all()
    with pytest.raises(IndustrySourceError, match="look-ahead"):
        industry_codes(rows[["symbol", "industry"]], dates, symbols)
    with pytest.raises(IndustrySourceError, match="overlapping"):
        industry_codes(rows.assign(end_date=pd.NaT), dates, symbols)


def test_script_refuses_the_quarantine_window(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "u0_industry_sw.py"
    done = subprocess.run([sys.executable, str(script), "--allow-network", "--end", "2025-09-30",
                           "--master", str(tmp_path / "master.parquet"), "--out", str(tmp_path / "x")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and not (tmp_path / "x").exists()


def _script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "u0_industry_sw.py"
    spec = importlib.util.spec_from_file_location("u0_industry_sw", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_workbooks_come_from_the_vendors_host_and_have_a_size_limit(tmp_path, monkeypatch):
    script, seen = _script(), []

    def refused(client, name):
        seen.append(client)
        raise IndustrySourceError("refused")
    monkeypatch.setattr(script, "download", refused)
    monkeypatch.setattr(sys, "argv", ["u0_industry_sw.py", "--allow-network", "--end", "2025-08-29", "--master",
                                      str(tmp_path / "master.parquet"), "--out", str(tmp_path / "x")])
    with pytest.raises(IndustrySourceError):
        script.main()
    assert not seen[0].follow_redirects and seen[0].max_bytes == MAX_FILE_BYTES
    assert not (tmp_path / "x").exists()


def test_a_rebuild_keeps_the_retrieval_time_and_refuses_altered_workbooks(tmp_path, monkeypatch, capsys):
    script = _script()
    # The workbook parsers need the optional Excel reader; what is tested here is around them.
    monkeypatch.setattr(script, "parse_level1", lambda content: LEVEL1[content.decode()])
    monkeypatch.setattr(script, "parse_history", lambda _: pd.DataFrame({
        "code": ["000001"], "inclusion": [pd.Timestamp("2015-01-05")], "industry_code": ["270101"],
        "updated": [pd.Timestamp("2015-01-06")]}))
    raw = tmp_path / "vintage" / "_raw"
    raw.mkdir(parents=True)
    for name, file in FILES.items():
        (raw / file).write_bytes(name.encode())
    digests = {f: hashlib.sha256((raw / f).read_bytes()).hexdigest() for f in FILES.values()}
    (raw.parent / "manifest.json").write_text(json.dumps(
        {"fetch_time": "2026-12-22T11:08:34Z", "extra": {"raw_sha256": digests}}))
    pd.DataFrame({"symbol": ["000001.SZ"]}).to_parquet(tmp_path / "master.parquet")

    def rebuild(out, raw=raw):
        monkeypatch.setattr(sys, "argv", ["u0_industry_sw.py", "--raw", str(raw), "--end", "2025-08-29", "--master",
                                          str(tmp_path / "master.parquet"), "--out", str(tmp_path / out)])
        return script.main()

    assert rebuild("again") == 0
    table = pd.read_parquet(tmp_path / "again" / "industry_sw.parquet")
    assert set(table["retrieved_at"]) == {"2026-12-22T11:08:34Z"} and len(table) == 2
    assert not list((tmp_path / "again").glob("*.partial"))
    assert rebuild("third", tmp_path / "again" / "_raw") == 0          # a rebuild of a rebuild
    third = pd.read_parquet(tmp_path / "third" / "industry_sw.parquet")
    assert set(third["retrieved_at"]) == {"2026-12-22T11:08:34Z"}
    with pytest.raises(SystemExit):                      # a published vintage is never overwritten
        rebuild("again")
    (raw / FILES["SW2021"]).write_bytes(b"altered")
    with pytest.raises(SystemExit):
        rebuild("other")
    assert "differ from their manifest" in capsys.readouterr().err and not (tmp_path / "other").exists()


HISTORY_SHEET = pd.DataFrame({"股票代码": ["000001"], "计入日期": ["2015-01-05"], "行业代码": ["270101"],
                              "更新日期": ["2015-01-06 10:00:00"]})


def test_the_vendor_workbook_is_read_strictly(monkeypatch):
    sheets = {b"good": HISTORY_SHEET, b"empty": HISTORY_SHEET.iloc[:0],
              b"renamed": HISTORY_SHEET.rename(columns={"行业代码": "x"}),
              b"bad code": HISTORY_SHEET.assign(行业代码="27"),
              b"twice": pd.concat([HISTORY_SHEET] * 2)}

    def read_excel(buffer, dtype, engine):
        assert dtype is str and engine == "xlrd"
        return sheets[buffer.getvalue()]
    monkeypatch.setattr(pd, "read_excel", read_excel)
    assert parse_history(b"good").iloc[0].tolist() == [
        "000001", pd.Timestamp("2015-01-05"), "270101", pd.Timestamp("2015-01-06 10:00")]
    for name in (b"empty", b"renamed", b"bad code", b"twice"):
        with pytest.raises(IndustrySourceError):
            parse_history(name)


def test_only_the_old_workbook_format_is_accepted(tmp_path):
    """An .xlsx or an HTML error page is not what the vendor publishes under this name."""
    pytest.importorskip("xlrd")
    pytest.importorskip("openpyxl")
    HISTORY_SHEET.to_excel(tmp_path / "new.xlsx", index=False)
    for content in ((tmp_path / "new.xlsx").read_bytes(), b"<html>404</html>", b""):
        with pytest.raises(IndustrySourceError, match="not a readable .xls"):
            parse_history(content)
