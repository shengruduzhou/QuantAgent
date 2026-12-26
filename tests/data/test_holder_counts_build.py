"""The holder-count commands of the fundamentals builder, on a root of four invented documents."""
from __future__ import annotations

import gzip
import json
import zlib
from argparse import Namespace

import pandas as pd
import pytest

import scripts.u0_fundamentals_build as build
from quantagent.data.ashare import filing_store

ROW = "报告期末普通股股东总数 {} 报告期末表决权恢复的优先股股东总数 0 \n"
#: announcement -> (symbol, period, type, text, pages of the document)
DOCUMENTS = {
    "a1": ("600001.SH", "2014-03-31", "q1", ROW.format("3,000"), 0),
    "a2": ("600001.SH", "2014-06-30", "semiannual", ROW.format("30,000"), 0),
    "a3": ("600001.SH", "2014-09-30", "q3", "重要提示", 30),
    "b1": ("000002.SZ", "2014-03-31", "q1", "股东总数 A 股：29719 户，H 股：292 户", 0),
}


@pytest.fixture()
def root(tmp_path, monkeypatch):
    out = tmp_path / "fundamentals"
    monkeypatch.setattr(build, "DATA", tmp_path)
    monkeypatch.setattr(build, "code_state", lambda: {"commit": "test"})
    pd.DataFrame({"symbol": ["600001.SH", "000002.SZ"], "code": ["600001", "000002"], "board": ["main", "main"],
                  "listing_date": pd.to_datetime(["2000-01-01"] * 2),
                  "delisting_date": pd.to_datetime([None, "2020-01-01"])}).to_parquet(tmp_path / "security_master.parquet")
    for folder, store, names in zip(("v0", build.ADDENDUM), build.text_stores(out), (["a1", "a2", "a3"], ["b1"])):
        db = filing_store.open_store(store)
        rows = []
        for aid in names:
            symbol, period, kind, text, pages = DOCUMENTS[aid]
            db.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (aid, "u", kind, f"sha-{aid}", 1, pages, zlib.compress(text.encode()), "{}", 0.0, None, "2026-12-01"))
            announced = pd.Timestamp(period) + pd.Timedelta(days=30)
            rows.append({"symbol": symbol, "report_period": pd.Timestamp(period), "report_type": kind, "ann_date": announced,
                         "available_at": announced + pd.Timedelta(days=1), "announcementId": aid,
                         "document_sha256": f"sha-{aid}", "quality_status": "OK"})
        db.commit()
        db.close()
        (out / folder).mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(out / folder / "first_reported_values.parquet", index=False)
    return out


def _args(root, **changes) -> Namespace:
    return Namespace(**{"root": root, "version": "v0", "tag": "v1", "workers": 2, "allow_network": False, **changes})


def test_one_row_per_first_report_and_nothing_is_overwritten(root):
    build.cmd_holders(_args(root))
    table = pd.read_parquet(root / "holders_v1" / "holders.parquet").set_index("announcement_id")
    assert table["holders"].dropna().to_dict() == {"a1": 3000, "a2": 30000, "b1": 30011}
    assert table["quality"].to_dict() == {"a1": "read", "a2": "read", "a3": "pages_not_stored", "b1": "read_sum"}
    assert table["quality_status"].to_dict() == {"a1": "OK", "a2": "OK", "a3": "NO_VALUE", "b1": "OK"}
    gates = json.loads((root / "holders_v1" / "checks.json").read_text())["gates"]
    assert gates["G1_every_first_report_has_a_row"]["status"] == "PASS"
    assert gates["G2_read_share_by_year_and_type"]["failed_cells"] == {"2014 q1": 0.5, "2014 q3": 0.0}
    assert gates["G3_equal_to_the_second_source"]["status"] == "NOT_RUN"
    assert [(r["announcement_id"], r["ratio"]) for r in gates["G4_jumps_against_the_previous_report"]["rows"]] == [("a2", 10.0)]
    with pytest.raises(SystemExit, match="refusing"):
        build.cmd_holders(_args(root))


def test_a_stored_document_that_is_not_the_reported_one_stops_the_build(root):
    path = root / "v0" / "first_reported_values.parquet"
    pd.read_parquet(path).assign(document_sha256="another").to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="not the ones"):
        build.cmd_holders(_args(root))
    assert not (root / "holders_v1").exists()


def test_second_source_is_compared_and_never_asked_without_the_flag(root, monkeypatch):
    build.cmd_holders(_args(root))
    with pytest.raises(SystemExit, match="--allow-network"):
        build.cmd_holders_second_source(_args(root))
    monkeypatch.setattr(build, "fetch_rows", lambda *a, **k: pytest.fail("a request without the flag"))
    raw = root / "_raw" / build.HOLDERS_RAW
    raw.mkdir(parents=True)
    served = {"2014-03-31": [("600001", 3000)], "2014-06-30": [("600001", 31000)], "2014-09-30": [("600001", 25000)]}
    for end, rows in served.items():
        body = {"rows": [{"SECURITY_CODE": c, "END_DATE": f"{end} 00:00:00", "HOLDER_NUM": n, "HOLD_NOTICE_DATE": end}
                         for c, n in rows]}
        (raw / f"{end}.json.gz").write_bytes(gzip.compress(json.dumps(body).encode()))
    build.cmd_holders_second_source(_args(root))
    found = json.loads((root / "holders_v1" / "second_source.json").read_text())
    gate = found["G3_equal_to_the_second_source"]
    assert (gate["compared"], gate["equal"], gate["status"]) == (2, 1, "FAIL")
    assert gate["differences_by_kind"] == {"within_5_percent": 1}
    assert found["companies_the_vendor_lacks"]["delisted"]["without_any_vendor_row"] == 1
    assert found["vendor_values_where_ours_is_empty"] == 1
    # the table takes nothing from the vendor
    assert pd.read_parquet(root / "holders_v1" / "holders.parquet")["holders"].sum() == 63011


def test_the_readers_sheet_holds_no_answer(root):
    build.cmd_holders(_args(root))
    build.cmd_holders_sheet(_args(root))
    sheet = pd.read_csv(root / "holders_v1_for_readers" / "sheet.csv", dtype=str, encoding="utf-8-sig")
    assert len(sheet) == 4 and sheet["holders_at_period_end"].isna().all()
    assert list(sheet.columns) == ["row_id", "report_type", "report_period", "excerpt", "holders_at_period_end",
                                   "holders_at_a_later_date", "which_later_date", "note"]
    key = pd.read_csv(root / "holders_v1_reader_key" / "key.csv", dtype=str, encoding="utf-8-sig")
    assert set(key["row_id"]) == set(sheet["row_id"]) and "30011" in set(key["holders"])
