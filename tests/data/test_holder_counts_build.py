"""The holder-count commands of the fundamentals builder, on a root of a few invented documents."""
from __future__ import annotations

import fcntl
import gzip
import json
import sqlite3
import zlib
from argparse import Namespace
from datetime import time

import pandas as pd
import pytest

import scripts.u0_fundamentals_build as build
from quantagent.data.ashare import filing_store, holder_pages

ROW = "公司代码:600001 报告期末普通股股东总数 {} 报告期末表决权恢复的优先股股东总数 0 \n"
#: announcement -> (symbol, period, type, text, pages of the document)
DOCUMENTS = {
    "a1": ("600001.SH", "2014-03-31", "q1", ROW.format("3,000"), 0),
    "a2": ("600001.SH", "2014-06-30", "semiannual", ROW.format("30,000"), 0),
    "a3": ("600001.SH", "2014-09-30", "q3", "重要提示", 30),
    "b1": ("000002.SZ", "2014-03-31", "q1", "股东总数 A 股：29719 户，H 股：292 户", 0),
    # listed in 2015: a handful of holders at this period end, many at the later date
    "c1": ("600002.SH", "2013-12-31", "annual", ROW.format("37") + "年度报告披露日前一个月末普通股股东总数 5,000 ", 0),
}


@pytest.fixture()
def root(tmp_path, monkeypatch):
    listed = tmp_path / "holders_one_class.csv"
    listed.write_text("announcement_id,read_number,holders_a,second_count,note\n")
    monkeypatch.setattr(build, "HOLDERS_ONE_CLASS", listed)
    out = tmp_path / "fundamentals"
    monkeypatch.setattr(build, "DATA", tmp_path)
    monkeypatch.setattr(build, "code_state", lambda: {"commit": "test"})
    pd.DataFrame({"symbol": ["600001.SH", "000002.SZ", "600002.SH"], "code": ["600001", "000002", "600002"],
                  "board": ["main"] * 3,
                  "listing_date": pd.to_datetime(["2000-01-01", "2000-01-01", "2015-01-01"]),
                  "delisting_date": pd.to_datetime([None, "2020-01-01", None])}
                 ).to_parquet(tmp_path / "security_master.parquet")
    for folder, store, names in zip(("v0", build.ADDENDUM), build.text_stores(out), (["a1", "a2", "a3", "c1"], ["b1"])):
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
    return Namespace(**{"root": root, "version": "v0", "tag": "v1", "workers": 2, "allow_network": False, "without_pages": True, **changes})


def _pages(root, aid: str, text: str, layout: str, sha: str | None = None):
    db = holder_pages.open_store(root / "_raw" / build.HOLDERS_PAGES)
    sha = sha or f"sha-{aid}"
    db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (aid, "u", sha, sha, 1, 30, 1, "stored", None, "0", "2026-12-26"))
    db.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?)",
               (aid, sha, 21, 1, zlib.compress(text.encode()), zlib.compress(layout.encode()), "2026-12-26"))
    db.commit()
    db.close()


def _table(root) -> pd.DataFrame:
    return pd.read_parquet(root / "holders_v1" / "holders.parquet").set_index("announcement_id")


def test_one_row_per_first_report_and_nothing_is_overwritten(root):
    build.cmd_holders(_args(root))
    table = _table(root)
    assert table["holders"].dropna().to_dict() == {"a1": 3000, "a2": 30000, "b1": 30011}
    assert table["quality"].to_dict() == {"a1": "read", "a2": "read", "a3": "pages_not_stored", "b1": "read_sum",
                                          "c1": "before_listing"}
    assert table["holders_a"].dropna().to_dict() == {"b1": 29719}
    gates = json.loads((root / "holders_v1" / "checks.json").read_text())["gates"]
    assert gates["G1_every_first_report_has_a_row"]["status"] == "PASS"
    listed = gates["G2_number_among_listed_companies_by_year_and_type"]
    assert (listed["rows_listed"], listed["rows_not_listed"]) == (4, 1)
    assert listed["failed_cells"] == {"2014 q3": 0.0}
    assert gates["G3_equal_to_the_second_source"]["status"] == "NOT_RUN"
    assert gates["G5_blind_reading"]["status"] == "NOT_RUN"
    assert [(r["announcement_id"], r["ratio"]) for r in gates["G4_jumps_against_the_previous_report"]["rows"]] == [("a2", 10.0)]
    with pytest.raises(SystemExit, match="refusing"):
        build.cmd_holders(_args(root))


def test_a_period_before_the_listing_keeps_its_number_apart(root):
    build.cmd_holders(_args(root))
    row = _table(root).loc["c1"]
    assert pd.isna(row["holders"]) and row["holders_before_listing"] == 37 and row["holders_later"] == 5000
    assert row["quality_status"] == "NO_VALUE"


@pytest.mark.parametrize("text, layout, source", [
    (ROW.format("4,000"), "", "fetched"),
    ("股东总数", ROW.format("4,000"), "fetched_layout"),
])
def test_a_report_read_again_from_its_fetched_pages(root, text, layout, source):
    _pages(root, "a3", text, layout)
    build.cmd_holders(_args(root))
    row = _table(root).loc["a3"]
    assert (row["holders"], row["quality"], row["read_from"]) == (4000, "read", source)


def test_pages_of_another_file_are_not_read(root):
    _pages(root, "a3", ROW.format("4,000"), "", sha="another")
    build.cmd_holders(_args(root))
    assert _table(root).loc["a3", "quality"] == "pages_not_stored"


def test_a_stored_document_that_is_not_the_reported_one_stops_the_build(root):
    path = root / "v0" / "first_reported_values.parquet"
    pd.read_parquet(path).assign(document_sha256="another").to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="not the ones"):
        build.cmd_holders(_args(root))
    assert not (root / "holders_v1").exists()


def test_second_source_is_compared_like_with_like_and_never_asked_without_the_flag(root, monkeypatch):
    build.cmd_holders(_args(root))
    with pytest.raises(SystemExit, match="--allow-network"):
        build.cmd_holders_second_source(_args(root))
    monkeypatch.setattr(build, "fetch_rows", lambda *a, **k: pytest.fail("a request without the flag"))
    raw = root / "_raw" / build.HOLDERS_RAW
    raw.mkdir(parents=True)
    served = {"2013-12-31": [], "2014-03-31": [("600001", 3000), ("000002", 29719)],
              "2014-06-30": [("600001", 31000)], "2014-09-30": [("600001", 25000)]}
    for end, rows in served.items():
        body = {"rows": [{"SECURITY_CODE": c, "END_DATE": f"{end} 00:00:00", "HOLDER_NUM": n, "HOLD_NOTICE_DATE": end}
                         for c, n in rows]}
        (raw / f"{end}.json.gz").write_bytes(gzip.compress(json.dumps(body).encode()))
    before = json.loads((root / "holders_v1" / "holders.manifest.json").read_text())["extra"]["gates"]
    assert before["G3_equal_to_the_second_source"] == "NOT_RUN"
    assert build.cmd_holders_second_source(_args(root)) == 4
    found = json.loads((root / "holders_v1" / "second_source.json").read_text())
    manifest = json.loads((root / "holders_v1" / "holders.manifest.json").read_text())
    checks = json.loads((root / "holders_v1" / "checks.json").read_text())
    assert manifest["quality_status"] == "failed" and manifest["extra"]["gates"]["G3_equal_to_the_second_source"] == "FAIL"
    assert manifest["extra"]["gate_3"]["table_sha256"] == found["table_sha256"]
    assert manifest["extra"]["gate_3"]["second_source_sha256"] == build.hash_file(root / "holders_v1" / "second_source.json")
    assert checks["gates"]["G3_equal_to_the_second_source"]["status"] == "FAIL"
    assert [w for w in manifest["warnings"] if w.startswith("G3")] == ["G3_equal_to_the_second_source is FAIL"]
    with pytest.raises(SystemExit, match="gate 3 has failed"):
        build.cmd_holders_sheet(_args(root))
    gate = found["G3_equal_to_the_second_source"]
    # the A-share count of 000002 counts as equal
    assert (gate["compared"], gate["equal"], gate["equal_to_the_a_share_number_only"], gate["status"]) == (3, 2, 1, "FAIL")
    assert gate["failed_cells"] == {"2014 semiannual": 0.0}
    assert gate["differences_by_kind"] == {"within_5_percent": 1}
    assert found["vendor_values_where_ours_is_empty"] == 1
    # the table takes nothing from the vendor
    assert _table(root)["holders"].sum() == 63011


def test_the_readers_sheet_holds_no_answer_and_no_stock_code(root):
    build.cmd_holders(_args(root))
    build.cmd_holders_sheet(_args(root))
    folder = root / "holders_v1_for_readers"
    assert sorted(p.name for p in folder.iterdir()) == ["README.txt", "sheet_1.csv"]
    sheet = pd.read_csv(folder / "sheet_1.csv", dtype=str, encoding="utf-8-sig")
    assert len(sheet) == 3                                                   # only rows with a number are drawn
    assert sheet.loc[:, "holders_at_period_end":"note"].isna().all(axis=None)
    assert not sheet["excerpt"].str.contains("600001").any() and sheet["excerpt"].str.contains("XXXXXX").any()
    assert list(sheet.columns) == ["row_id", "report_type", "report_period", "excerpt", "holders_at_period_end",
                                   "of_which_a_shares", "holders_at_a_later_date", "which_later_date", "note"]
    key = pd.read_csv(root / "holders_v1_reader_key" / "key.csv", dtype=str, encoding="utf-8-sig")
    assert set(key["row_id"]) == set(sheet["row_id"]) and "30011" in set(key["holders"])


def test_an_excerpt_is_short_and_shows_the_table_of_the_period_end_first():
    filler = "股东大会审议通过了利润分配方案。" * 100
    text = "股东数量说明。" + filler + "二、报告期末股东总数 单位:股 " + "x" * 30 + " 12,345 " + filler
    excerpt = build.holder_excerpt(text, "600001")
    assert len(excerpt) <= build.HOLDER_EXCERPT and "12,345" in excerpt
    # many places over page breaks: the separators and page marks count towards the limit
    many = ("股东总数\f" + "无" * 600) * 9
    assert len(build.holder_excerpt(many, "600001")) <= build.HOLDER_EXCERPT


def test_holders_pages_asks_nothing_without_the_flag_or_after_a_refusal(root, monkeypatch):
    build.cmd_holders(_args(root))
    monkeypatch.setattr(holder_pages, "fetch_pages", lambda *a, **k: pytest.fail("a request"))
    with pytest.raises(SystemExit, match="--allow-network"):
        build.cmd_holders_pages(_args(root, stop_at=time(5, 45)))
    build.record_refusal(root / "_raw" / "HOST_REFUSED.json", "HTTP 403")
    with pytest.raises(SystemExit, match="removed by hand"):
        build.cmd_holders_pages(_args(root, stop_at=time(5, 45), allow_network=True))


@pytest.mark.parametrize("status", [403, 429, 555])
def test_a_refusal_leaves_the_marker_and_exit_code_5(root, monkeypatch, status):
    build.cmd_holders(_args(root))
    asked = []

    class Session:
        headers: dict = {}

        def get(self, url, **kwargs):
            asked.append(url)
            return type("Answer", (), {"status_code": status, "__enter__": lambda s: s, "__exit__": lambda *a: False})()

    monkeypatch.setattr(build.requests, "Session", Session)
    monkeypatch.setattr(build, "paused_reason", lambda *a, **k: None)
    with pytest.raises(SystemExit) as stopped:
        build.cmd_holders_pages(_args(root, stop_at=time(5, 45), allow_network=True))
    assert stopped.value.code == 5 and len(asked) == 1
    assert str(status) in build.refusal(root / "_raw" / "HOST_REFUSED.json")["reason"]


def test_another_jobs_refusal_stops_a_running_fetch_and_keeps_its_record(root, monkeypatch):
    build.cmd_holders(_args(root))
    marker = root / "_raw" / "HOST_REFUSED.json"

    class Session:
        headers: dict = {}

        def get(self, url, **kwargs):
            pytest.fail("a request after another job was refused")

    real, asked = build.refusal, []

    def seen_at_the_start_only_then(path):      # the other job is refused while this one is already running
        if not asked:
            asked.append(path)
            build.record_refusal(marker, "fetch-notices: HTTP 429")
            return None
        return real(path)

    monkeypatch.setattr(build.requests, "Session", Session)
    monkeypatch.setattr(build, "refusal", seen_at_the_start_only_then)
    monkeypatch.setattr(build, "paused_reason", lambda *a, **k: None)
    with pytest.raises(SystemExit) as stopped:
        build.cmd_holders_pages(_args(root, stop_at=time(5, 45), allow_network=True))
    assert stopped.value.code == 5
    assert real(marker)["reason"] == "fetch-notices: HTTP 429"


def test_the_vendor_is_not_asked_again_after_a_refusal(tmp_path, monkeypatch):
    asked = []

    def refuse(client, report, columns, where, key, **kwargs):
        asked.append(where)
        raise build.DatacenterError("HTTP 456")

    monkeypatch.setattr(build, "fetch_rows", refuse)
    with pytest.raises(SystemExit, match="will not retry"):
        build.fetch_holder_counts(tmp_path, pd.date_range("2014-03-31", periods=4, freq="QE"))
    assert len(asked) == 1


@pytest.mark.parametrize("vendor_counts, status", [((3000, 30000), "PASS"), ((), "NOT_RUN")])
def test_a_comparison_in_which_nothing_differs_or_nothing_can_be_compared(vendor_counts, status):
    table = pd.DataFrame({"symbol": ["600001.SH"] * 2, "report_period": pd.to_datetime(["2014-03-31", "2014-06-30"]),
                          "report_type": ["q1", "semiannual"], "holders": pd.array([3000, 30000], dtype="Int64"),
                          "holders_a": pd.array([None, None], dtype="Int64"),
                          "holders_later": pd.array([None, None], dtype="Int64"),
                          "other_values": [[], []], "quality": ["read", "read"]})
    vendor = pd.DataFrame({"symbol": ["600001.SH"] * len(vendor_counts),
                           "report_period": pd.to_datetime(["2014-03-31", "2014-06-30"][:len(vendor_counts)]),
                           "HOLDER_NUM": pd.Series(vendor_counts, dtype=float),
                           "HOLD_NOTICE_DATE": ["2014-04-30", "2014-08-30"][:len(vendor_counts)]})
    found, differ = build.compare_holders(table, vendor, set())
    assert found["G3_equal_to_the_second_source"]["status"] == status and differ.empty


def test_a_named_document_that_is_not_stored_stops_the_build(root):
    store = build.text_stores(root)[0]
    with sqlite3.connect(store) as db:
        db.execute("DELETE FROM filings WHERE announcement_id = 'a2'")
    with pytest.raises(SystemExit, match="not in the text store.*a2"):
        build.cmd_holders(_args(root))
    assert not (root / "holders_v1").exists()


def test_an_absent_page_store_stops_the_build_and_every_input_is_hashed(root):
    with pytest.raises(SystemExit, match="--without-pages"):
        build.cmd_holders(_args(root, without_pages=False))
    build.cmd_holders(_args(root))
    inputs = json.loads((root / "holders_v1" / "holders.manifest.json").read_text())["extra"]["inputs"]
    assert inputs["page_store"] is None and len(inputs["files"]) == 5 and len(inputs["text_stores"]) == 2
    before = build.store_digest(build.text_stores(root)[0], ["a1", "a2", "a3"])
    with sqlite3.connect(build.text_stores(root)[0]) as db:
        db.execute("UPDATE filings SET text_z = ? WHERE announcement_id = 'a1'", (zlib.compress(b"other"),))
    assert build.store_digest(build.text_stores(root)[0], ["a1", "a2", "a3"]) != before


def test_a_failed_gate_reaches_the_exit_code_and_the_manifest(root, monkeypatch):
    assert build.cmd_holders(_args(root)) == 4              # the fixture has a year and type without any number
    manifest = json.loads((root / "holders_v1" / "holders.manifest.json").read_text())
    assert manifest["quality_status"] == "failed"
    assert manifest["extra"]["gates"]["G2_number_among_listed_companies_by_year_and_type"] == "FAIL"
    monkeypatch.setattr(build, "HOLDERS_MIN_NUMBER", 0.0)
    assert build.cmd_holders(_args(root, tag="v2")) == 0
    manifest = json.loads((root / "holders_v2" / "holders.manifest.json").read_text())
    assert manifest["quality_status"] == "warning"          # gates 3 and 5 are not run yet: never "passed"
    assert any("G5_blind_reading is NOT_RUN" in w for w in manifest["warnings"])


def _listed(rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.DataFrame({"symbol": [f"{600000 + i}.SH" for i in range(rows)],
                          "report_period": pd.to_datetime(["2014-03-31"] * rows), "report_type": ["q1"] * rows,
                          "holders": pd.array([1000 + i for i in range(rows)], dtype="Int64")})
    for column in ("holders_a", "holders_later", "holders_before_listing"):
        table[column] = pd.array([None] * rows, dtype="Int64")
    table["quality"], table["other_values"] = "read", [[] for _ in range(rows)]
    table["announcement_id"], table["snippet"] = [str(i) for i in range(rows)], "s"
    master = pd.DataFrame({"symbol": table["symbol"], "listing_date": "2000-01-01", "delisting_date": None})
    return table, master


def test_gate_1_fails_on_a_lost_and_on_a_doubled_row():
    table, master = _listed(3)
    first = table[["symbol", "report_period"]]
    gate = lambda t: build.holder_gates(t, first, master)["G1_every_first_report_has_a_row"]["status"]
    assert gate(table) == "PASS"
    assert gate(table.iloc[:2]) == "FAIL"
    assert gate(pd.concat([table.iloc[:2], table.iloc[:1]], ignore_index=True)) == "FAIL"
    assert gate(pd.concat([table, table.iloc[:1]], ignore_index=True)) == "FAIL"


def _vendor(table: pd.DataFrame, rows: int, wrong: int = 0) -> pd.DataFrame:
    counts = table["holders"].astype(float).iloc[:rows].to_numpy(copy=True)
    counts[:wrong] += 500
    return pd.DataFrame({"symbol": table["symbol"].iloc[:rows], "report_period": table["report_period"].iloc[:rows],
                         "HOLDER_NUM": counts, "HOLD_NOTICE_DATE": "2014-04-30"})


@pytest.mark.parametrize("compared, wrong, status", [(200, 0, "PASS"), (200, 3, "FAIL"), (179, 0, "FAIL"),
                                                     (181, 0, "PASS")])
def test_gate_3_needs_the_share_equal_overall_and_the_share_compared(monkeypatch, compared, wrong, status):
    monkeypatch.setattr(build, "HOLDERS_MIN_EQUAL_CELL", 0.5)           # only the overall threshold can fail
    table, _ = _listed(200)
    found, _ = build.compare_holders(table, _vendor(table, compared, wrong), set())
    assert found["G3_equal_to_the_second_source"]["status"] == status


def test_a_listed_one_class_cell_keeps_no_total_and_must_read_as_listed(root):
    listed = build.HOLDERS_ONE_CLASS
    head = "announcement_id,read_number,holders_a,second_count,note\n"
    for tag, a, kept in (("v1", "30000", 30000), ("v3", "", None)):
        listed.write_text(f"{head}a2,30000,{a},,n\n")
        build.cmd_holders(_args(root, tag=tag))
        row = pd.read_parquet(root / f"holders_{tag}" / "holders.parquet").set_index("announcement_id").loc["a2"]
        assert pd.isna(row["holders"]) and pd.isna(row["holders_later"])
        assert (row["quality"], row["quality_status"]) == ("one_class", "NO_VALUE")
        assert pd.isna(row["holders_a"]) if kept is None else row["holders_a"] == kept
    for wrong in ("a2,29999,29999,,n", "zz,30000,30000,,n", "a3,30000,30000,,n", "a2,30000,30000,46,n"):
        listed.write_text(f"{head}{wrong}\n")
        with pytest.raises(SystemExit, match="does not|do not"):
            build.cmd_holders(_args(root, tag="v2"))


@pytest.mark.parametrize("behind, total, quality", [
    ("公司除A股股东外,公司另有H股46户。", 30046, "read_sum"),
    ("股东总数:30,046,其中:A股:30,000;H股:46。另有H股股东46户", 30046, "read")])
def test_a_listed_cell_takes_the_second_class_the_report_gives(root, behind, total, quality):
    with sqlite3.connect(build.text_stores(root)[0]) as db:
        db.execute("UPDATE filings SET text_z = ? WHERE announcement_id = 'a2'",
                   (zlib.compress((ROW.format("30,000") + behind).encode()),))
    head = "announcement_id,read_number,holders_a,second_count,note\n"
    for wrong in ("47", ""):                                    # the rule reads 46: any other expectation stops
        build.HOLDERS_ONE_CLASS.write_text(f"{head}a2,30000,30000,{wrong},n\n")
        with pytest.raises(SystemExit, match="does not read"):
            build.cmd_holders(_args(root, tag="v9"))
    build.HOLDERS_ONE_CLASS.write_text(f"{head}a2,30000,30000,46,n\n")
    build.cmd_holders(_args(root))
    row = _table(root).loc["a2"]
    assert (row["holders"], row["holders_a"], row["quality"], row["quality_status"]) == (total, 30000, quality, "OK")
    assert "||" in row["snippet"]


def test_a_document_the_corrections_table_empties_keeps_no_number(root, monkeypatch, tmp_path):
    table = tmp_path / "corrections.csv"
    head = "announcement_id,field,value,printed,unit,quote,note\n"
    table.write_text(head + "".join(f"a1,{field},,,,q,n\n" for field in build.FIELDS) + "a2,revenue,,,,q,n\n")
    monkeypatch.setattr(build, "CORRECTIONS", table)
    build.cmd_holders(_args(root))
    rows = pd.read_parquet(root / "holders_v1" / "holders.parquet").set_index("announcement_id")
    assert rows.at["a1", "quality"] == "wrong_document"
    assert rows.loc["a1", ["holders", "holders_a", "holders_later", "holders_before_listing", "snippet"]].isna().all()
    assert rows.at["a2", "holders"] == 30000                # one empty field is not a wrong document


def test_the_history_marks_use_only_earlier_reports_that_were_available():
    periods = pd.to_datetime(["2014-03-31", "2014-06-30", "2014-09-30", "2014-12-31", "2015-03-31", "2015-06-30"])
    available = pd.to_datetime(["2014-04-30", "2014-08-30", "2015-09-01", "2015-04-20", "2015-04-19", "2015-08-30"])
    table = pd.DataFrame({"symbol": "600001.SH", "report_period": periods, "available_at": available,
                          "holders": pd.array([100, None, 400, 200, 100, 200], dtype="Int64")})
    build.add_history(table)
    # 2014-12-31: the September number was published later than it, so March is its previous number
    # 2015-03-31: published before the December report: compared with March 2014 alone, four quarters back
    assert table["ratio_to_previous"].tolist()[3:5] == [2.0, 1.0]
    assert table["same_number_quarters_ago"].tolist()[4] == 4
    assert table["same_number_quarters_ago"].tolist()[5] == 2
    assert pd.isna(table["ratio_to_previous"][0]) and pd.isna(table["ratio_to_previous"][1])
    assert table["same_number_quarters_ago"].isna().tolist()[:4] == [True] * 4


def test_outliers_need_both_neighbours_and_a_second_source_that_differs():
    numbers = [1000, 9000, 1000, 100, 1000, 6000, 6000, 1000]
    table = pd.DataFrame({"symbol": "600001.SH", "report_type": "q1", "announcement_id": [str(i) for i in range(8)],
                          "report_period": pd.date_range("2014-03-31", periods=8, freq="QE"),
                          "holders": pd.array(numbers, dtype="Int64"),
                          "holders_a": pd.array([None] * 8, dtype="Int64")})
    vendor = table[["symbol", "report_period"]].assign(HOLDER_NUM=[1000.0, 900, 1000, 100, 1000, 600, 600, 1000])
    found = build.one_report_outliers(table, vendor)
    assert found["holders"].tolist() == [9000]          # 100 is the vendor's too; 6000 has a neighbour like it
    assert (found["previous_holders"].iloc[0], found["next_holders"].iloc[0]) == (1000, 1000)


def test_one_page_fetch_at_a_time(root, monkeypatch):
    build.cmd_holders(_args(root))
    monkeypatch.setattr(holder_pages, "fetch_pages", lambda *a, **k: pytest.fail("a request"))
    with (root / "_raw" / "holder_pages.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another holders-pages run"):
            build.cmd_holders_pages(_args(root, stop_at=time(5, 45), allow_network=True))


def test_opening_a_missing_store_creates_nothing(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        build.read_only(tmp_path / "filings.sqlite")
    assert not list(tmp_path.iterdir())


def test_the_holders_commands_need_a_tag(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["u0_fundamentals_build.py", "holders"])
    with pytest.raises(SystemExit):
        build.main()
    assert "holders needs --tag" in capsys.readouterr().err


def test_nothing_of_the_table_the_comparison_or_the_sheet_is_overwritten(root, monkeypatch):
    build.cmd_holders(_args(root))
    out = root / "holders_v1"
    assert not (root / "holders_v1.partial").exists()
    manifest = json.loads((out / "holders.manifest.json").read_text())
    assert manifest["output_paths"] == [str(out / "holders.parquet")]
    assert list(manifest["content_hashes"]) == [str(out / "holders.parquet")]
    build.cmd_holders_sheet(_args(root))
    for again in (build.cmd_holders, build.cmd_holders_sheet):
        with pytest.raises(SystemExit, match="refusing to write into"):
            again(_args(root))
    (out / "second_source.json").write_text("kept")
    monkeypatch.setattr(build, "fetch_holder_counts", lambda *a: pytest.fail("a request"))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        build.cmd_holders_second_source(_args(root, allow_network=True))
    assert (out / "second_source.json").read_text() == "kept"


def test_a_crashed_build_leaves_no_folder_that_looks_finished(root, monkeypatch):
    monkeypatch.setattr(build, "record_gates", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        build.cmd_holders(_args(root))
    assert not (root / "holders_v1").exists()
    with pytest.raises(SystemExit, match="partial"):
        build.cmd_holders(_args(root))


def test_another_companys_document_keeps_no_number(root):
    path = root / "v0" / "first_reported_values.parquet"
    first = pd.read_parquet(path)
    first.loc[first["announcementId"].astype(str) == "a2", "quality_status"] = "OTHER_COMPANY"
    first.to_parquet(path, index=False)
    build.cmd_holders(_args(root))
    row = _table(root).loc["a2"]
    assert row["quality"] == "other_company" and len(row["other_values"]) == 0
    assert row[["holders", "holders_a", "holders_later", "later_date_kind", "label", "snippet"]].isna().all()


def test_listed_means_from_the_listing_date_to_before_the_delisting_date():
    table = pd.DataFrame({"symbol": "600001.SH", "report_period": pd.to_datetime(
        ["2013-12-31", "2014-03-31", "2015-03-31", "2015-06-30", "2015-09-30"])})
    master = pd.DataFrame({"symbol": ["600001.SH"], "listing_date": ["2014-03-31"], "delisting_date": ["2015-06-30"]})
    assert build.listed_at_period_end(table, master).tolist() == [False, True, True, False, False]


def test_jumps_are_listed_downwards_as_well_as_upwards():
    table, _ = _listed(3)
    table["symbol"], table["holders"] = "600001.SH", pd.array([6000, 1000, 6000], dtype="Int64")
    table["report_period"] = pd.to_datetime(["2014-03-31", "2014-06-30", "2014-09-30"])
    assert build.holder_jumps(table)["ratio"].tolist() == [0.167, 6.0]
