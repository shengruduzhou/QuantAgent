"""The notice table and its gates, on made-up windows."""
from __future__ import annotations

import datetime as dt
import importlib.util
import gzip
import json

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from quantagent.data.ashare import notice_index as ni
from quantagent.data.ashare import notice_vendor_check as vc
from quantagent.data.ashare.notice_classes import Rules

BEIJING = dt.timezone(dt.timedelta(hours=8))
REPO = Path(__file__).resolve().parents[1]
RULES = Rules(REPO / "configs/notice_classes.json")


def row(ident, code, when, title="公告", codes="01010503||010112", folder=None, org="o1", name="甲公司"):
    stamp = dt.datetime.fromisoformat(when).replace(tzinfo=BEIJING)
    return {"announcementId": str(ident), "secCode": code, "orgId": org, "secName": name,
            "announcementTitle": title, "announcementTime": int(stamp.timestamp() * 1000),
            "announcementType": codes, "columnId": "0902", "pageColumn": "SZZB",
            "adjunctUrl": f"finalpage/{folder or when[:10]}/{ident}.PDF", "adjunctSize": 10}


def window(raw, name, rows, lo, hi):
    raw.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / f"{name}.jsonl.gz", "wt", encoding="utf-8") as out:
        out.write(json.dumps({"query": {"seDate": f"{lo}~{hi}"}, "retrieved_at": "2026-12-26T00:00:00+00:00",
                              "answer": {"announcements": rows}}) + "\n")
    record = {"window": [lo, hi], "started_at": "2026-12-26T00:00:00+00:00", "complete": True, "short_by": 0,
              "days_short": {}, "stated": len(rows), "raw_sha256": ni.file_sha256(raw / f"{name}.jsonl.gz")}
    (raw / f"{name}.json").write_text(json.dumps(record))


@pytest.fixture()
def built(tmp_path):
    raw = tmp_path / "raw"
    window(raw, "sz_201901", [
        row(101, "000001", "2019-01-09 00:00:00", "<em>甲公司</em>:董事会决议&nbsp;公告"),
        row(102, "000001", "2019-01-09 11:39:00"),
        row(103, "000001", "2019-01-09 18:33:17", codes="010399"),
        row(104, "000999", "2019-01-10 06:30:00"),           # a former code, same company
        row(105, "200001", "2019-01-20 07:45:12", org="b"),
    ], "2019-01-01", "2019-01-31")
    master = pd.DataFrame({"symbol": ["000001.SZ"], "code": ["000001"], "bse_legacy_code": [None],
                           "listing_date": pd.to_datetime(["1991-04-03"]), "delisting_date": pd.to_datetime([None])})
    maps = ni.symbol_maps(master, [("000001", "o1")])
    records = ni.finished_windows(raw)
    table = tmp_path / "notices.parquet"
    stats = ni.write_table(raw, records, table, maps, RULES)
    return raw, records, table, maps, stats, master


def test_table_columns_and_times(built):
    _, _, table, _, stats, _ = built
    got = pq.read_table(table).to_pandas().set_index("announcement_id")
    assert list(got.loc[["101", "102", "104", "105"], "time_known"]) == [False, True, False, True]
    assert got.loc["101", "available_at"] == pd.Timestamp("2019-01-09 23:59:59")
    assert got.loc["102", "available_at"] == pd.Timestamp("2019-01-09 11:39:00")
    assert got.loc["104", "available_at"] == pd.Timestamp("2019-01-10 23:59:59")
    assert got.loc["101", "title"] == "甲公司:董事会决议 公告"
    assert (got.loc["104", "symbol"], got.loc["104", "master_symbol"]) == ("000999.SZ", "000001.SZ")
    assert got.loc["105", "quality_status"] == "NOT_IN_MASTER"
    assert stats["rows_outside_filter_day"] == 0 and not stats["hash_mismatch"]
    assert dict(stats["uploaded_before_session"]) == {"judged": 1, "below": 1}


def test_every_stamp_of_the_first_minute_is_no_time_of_day():
    day = "2013-05-06 "
    unknown = ["00:00:00", "00:00:01", "00:00:33", "00:00:59", "06:00:00", "06:59:59", "23:59:59"]
    known = ["00:01:00", "00:38:30", "05:59:59", "07:00:00", "23:59:58"]
    got = ni.time_known(pd.Series(pd.to_datetime([day + t for t in unknown + known])))
    assert list(got) == [False] * len(unknown) + [True] * len(known)


def test_an_org_that_leads_to_two_companies_is_not_guessed():
    master = pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"], "code": ["000001", "000002"],
                           "bse_legacy_code": [None, "830000.BJ"]})
    by_code, by_org = ni.symbol_maps(master, [("000001", "x"), ("000002", "x"), ("000002", "y")])
    assert by_code["830000"] == "000002.SZ" and by_org == {"y": "000002.SZ"}


def refs_of(master, ids):
    held = pd.DataFrame(ids, columns=["announcement_id", "sec_code", "date"])
    held["date"] = pd.to_datetime(held["date"])
    return {"master": master, "known": {"filing_index": held}, "held": held,
            "vendor": pd.DataFrame({"master_symbol": ["000001.SZ"], "date": pd.to_datetime(["2019-01-09"])}),
            "delisted": pd.DataFrame({"symbol": [], "delisting_date": pd.to_datetime([])})}


def test_gates(built, tmp_path):
    raw, records, table, maps, stats, master = built
    refs = refs_of(master, [("101", "000001", "2019-01-09"), ("102", "000001", "2019-01-09")])
    expected = ["sz_201901"]
    got = ni.run_gates(raw, table, records, stats, refs, maps, RULES, {}, expected)
    assert {k: got[k]["status"] for k in ("1_windows", "2_known_notices", "2b_company_months", "6_duplicates",
                                          "7_cut")} == dict.fromkeys(
        ("1_windows", "2_known_notices", "2b_company_months", "6_duplicates", "7_cut"), "PASS")
    assert got["5_times"]["status"] == "PASS" and got["7_cut"]["rows_compared"] == 4
    assert got["3_delisted"]["status"] == "NOT_RUN"
    assert got["8_code_names"]["status"] == "PASS" and got["8_code_names"]["codes"] == 3
    month = got["2b_company_months"]["months"]["201901"]
    assert (month["documents_held"], month["companies_with_fewer_notices_than_held"],
            month["vendor_events_with_a_notice_that_day"]) == (2, 0, 1)
    assert ni.run_gates(raw, table, records, stats, refs, maps, RULES, {}, ["sz_201901", "sh_201901"])[
        "1_windows"]["status"] == "NOT_RUN"

    wrong = refs_of(master, [("101", "000001", "2019-01-08"), ("999", "000001", "2019-01-09"),
                             ("998", "000001", "2019-01-09")])
    got = ni.run_gates(raw, table, records, stats, wrong, maps, RULES, {}, expected)
    assert got["2_known_notices"]["status"] == "FAIL"
    assert got["2_known_notices"]["filing_index"]["same_date"] == 0
    assert got["2b_company_months"]["months"]["201901"]["companies_with_fewer_notices_than_held"] == 0
    assert got["2c_vendor"]["status"] == "NOT_RUN"

    many = refs_of(master, [(str(i), "000001", "2019-01-09") for i in range(900, 910)])
    got = ni.run_gates(raw, table, records, stats, many, maps, RULES, {}, expected)
    assert (got["2b_company_months"]["status"], got["2b_company_months"]["below_documents_held"]) == ("FAIL", 1)


def test_cut_gate_sees_a_row_that_a_shorter_history_would_not_give(built):
    raw, records, table, maps, _, _ = built
    changed = pq.read_table(table).to_pandas()
    changed.loc[changed["announcement_id"] == "101", "title"] = "later text"
    other = table.with_name("changed.parquet")
    changed.to_parquet(other)
    assert ni.gate_cut(raw, records, other, maps, RULES, ["2019-01-15"])["status"] == "FAIL"


def test_a_known_time_after_the_documents_date_and_an_unlisted_filler_fail(tmp_path):
    index = pd.DataFrame({"plate": "sz", "published_at": pd.to_datetime(["2019-01-09 18:00:05"] * 200),
                          "url": "https://static.cninfo.com.cn/finalpage/2019-01-08/1.PDF"})
    index["dated"] = index["published_at"].dt.normalize()
    index["time_known"], index["available_at"] = True, index["published_at"]
    got = ni.gate_times(index, {"rows_outside_filter_day": 0, "uploaded_before_session": {}})
    assert got["status"] == "FAIL" and got["known_time_after_own_date"] == 200
    assert got["unlisted_heaps"][0]["time"] == "18:00:05"


def delisted_case(notices, codes, listed, windows=("sz_201812", "sz_201901")):
    """notices: (code, master symbol, company id, date); codes: (symbol, delisting date); listed: master rows."""
    index = pd.DataFrame(notices, columns=["sec_code", "master_symbol", "org_id", "dated"])
    index["dated"] = pd.to_datetime(index["dated"])
    delisted = pd.DataFrame(codes, columns=["symbol", "delisting_date"])
    delisted["delisting_date"] = pd.to_datetime(delisted["delisting_date"])
    master = pd.DataFrame(listed, columns=["symbol", "listing_date", "delisting_date"])
    for column in ("listing_date", "delisting_date"):
        master[column] = pd.to_datetime(master[column])
    return ni.gate_delisted(index, delisted, dict.fromkeys(windows, {}), master)


def test_delisted_companies_need_a_notice_in_their_last_month():
    got = delisted_case([("000001", "000001.SZ", "a", "2019-01-20"), ("000002", "000002.SZ", "b", "2018-10-01")],
                        [("000001.SZ", "2019-01-25"), ("000002.SZ", "2019-01-25"), ("000003.SZ", "2020-05-01")],
                        [("000001.SZ", "1991-01-01", "2019-01-25"), ("000002.SZ", "1991-01-01", "2019-01-25"),
                         ("000003.SZ", "1991-01-01", "2020-05-01")])
    assert got["status"] == "FAIL" and got["judged"] == 2 and got["months_not_yet_downloaded"] == 1
    assert [x["codes"] for x in got["not_covered"]] == [["000002.SZ"]]


def test_two_delisted_codes_of_one_company_are_one_company():
    got = delisted_case([("000018", "000018.SZ", "a", "2019-01-20"), ("200018", "200018.SZ", "a", "2018-10-01")],
                        [("000018.SZ", "2019-01-25"), ("200018.SZ", "2019-01-25")],
                        [("000018.SZ", "1992-01-01", "2019-01-25"), ("200018.SZ", "1992-01-01", "2019-01-25")])
    assert (got["status"], got["companies"], got["judged"]) == ("PASS", 1, 1)
    assert got["by_code"]["judged"] == 2 and got["by_code"]["covered_share"] == 0.5


def test_a_changed_code_and_a_b_share_whose_a_share_goes_on_are_not_delisted():
    got = delisted_case(
        [("000022", "000022.SZ", "c", "2018-12-01"), ("001872", "001872.SZ", "c", "2019-01-20"),
         ("200002", "200002.SZ", "v", "2018-10-01"), ("000002", "000002.SZ", "v", "2019-01-20"),
         ("000005", "000005.SZ", "z", "2019-01-24")],
        [("000022.SZ", "2018-12-25"), ("200002.SZ", "2019-01-25"), ("000005.SZ", "2019-01-25")],
        [("000022.SZ", "1993-01-01", "2018-12-25"), ("001872.SZ", "2018-12-26", None),
         ("200002.SZ", "1993-01-01", "2019-01-25"), ("000002.SZ", "1991-01-01", None),
         ("000005.SZ", "1991-01-01", "2019-01-25")])
    assert [x["codes"] for x in got["not_delisted_as_companies"]] == [["000022.SZ"], ["200002.SZ"]]
    assert (got["status"], got["companies"], got["judged"]) == ("PASS", 3, 1)
    assert got["by_code"]["not_covered"][0]["symbol"] == "200002.SZ"


def test_a_relisting_years_later_does_not_undo_a_delisting():
    got = delisted_case([("600087", "600087.SH", "d", "2018-10-01"), ("601975", "601975.SH", "d", "2019-01-20")],
                        [("600087.SH", "2019-01-10")],
                        [("600087.SH", "1997-01-01", "2019-01-10"), ("601975.SH", "2024-01-08", None)],
                        windows=("sh_201812", "sh_201901"))
    assert (got["judged"], got["not_delisted_as_companies"]) == (1, [])
    assert got["relisted_later_and_counted"][0]["listed_later"] == ["601975.SH"]
    # the notice under the later code, after the delisting, does not cover the company
    assert got["not_covered"] == [{"codes": ["600087.SH"], "delisted": "2019-01-10", "last_notice": "2018-10-01"}]


def test_title_stem_drops_the_company_and_numbers():
    assert ni.title_stem("甲公司:关于2019年第三次临时股东大会决议公告", "甲公司") == "关于#年第#次临时股东大会决议公告"


def test_code_profile_by_year(built):
    profile = ni.code_profile(built[2])
    assert profile["010112"]["rows"] == 4 and profile["010112"]["rows_by_year"] == {2019: 4}
    assert "titles" not in profile["010399"]


def test_catalogue_keeps_the_names_and_measures_the_rest():
    words = lambda *w: {"sampled": 30, "words": [(x, 0.5) for x in w]}
    profile = {"0101": {"rows": 5, "rows_by_year": {}},
               "010112": {"rows": 900, "rows_by_year": {"2012": 300, "2019": 300, "2020": 300},
                          "titles": {"2012": words("aaaa", "bbbb"), "2019": words("aaaa", "bbbb"),
                                     "2020": words("cccc", "dddd")}},
               "012327": {"rows": 250, "rows_by_year": {"2019": 250}}}
    doc = {"families": {"0101": "kind of document"}, "codes": {"010112": {"name": "Shenzhen", "confidence": "high"}}}
    out = ni.catalogue(profile, doc, {"010112": {"annual": 0.5}})["codes"]
    assert set(out) == {"010112", "012327"}
    assert (out["010112"]["name"], out["010112"]["parent"], out["010112"]["title_years"]) == (
        "Shenzhen", "0101", [2012, 2019, 2020])
    assert out["010112"]["lowest_year_similarity"] == 0.0 and out["012327"]["name"] is None


def builder():
    spec = importlib.util.spec_from_file_location("u0_notice_build", REPO / "scripts/u0_notice_build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build


def test_the_verdict_takes_gate_2c_from_the_comparison(tmp_path):
    build = builder()
    (tmp_path / "gates.json").write_text(json.dumps({"gates": {"1_windows": {"status": "PASS"},
                                                               "2c_vendor": {"status": "NOT_RUN"}}}))
    (tmp_path / "vendor_check.json").write_text("{}")
    assert build.write_verdict(tmp_path, "FAIL") == "BLOCKED"
    assert build.write_verdict(tmp_path, "PASS") == "PASS"
    assert json.loads((tmp_path / "gates.json").read_text())["gates"]["2c_vendor"]["status"] == "NOT_RUN"
    # a later regate replaces the gates the verdict reads, not the files
    (tmp_path / "gates_abc.json").write_text(json.dumps(
        {"gated_at": "2027-01-01T00:00:00+00:00", "gates": {"1_windows": {"status": "FAIL"},
                                                            "2c_vendor": {"status": "NOT_RUN"}}}))
    assert build.write_verdict(tmp_path, "PASS") == "BLOCKED"
    assert json.loads((tmp_path / "verdict.json").read_text())["gates_file"] == "gates_abc.json"


def test_the_second_tab_becomes_its_own_table_with_its_own_counts(tmp_path):
    build = builder()
    raw = tmp_path / "raw_relation"
    raw.mkdir()
    window(raw, "all_201901", [row(9001, "000001", "2019-01-09 17:00:00", "投资者关系活动记录表"),
                               row(9002, "430047", "2019-01-10 00:00:00", "投资者关系活动记录表")],
           "2019-01-01", "2019-01-31")
    out = tmp_path / "v"
    out.mkdir()
    pd.DataFrame({"announcement_id": ["1"]}).to_parquet(out / "notices.parquet")
    got, entry = build.build_relation(tmp_path, out, out / "notices.parquet", ({}, {}), RULES)
    assert got["status"] == "NOT_RUN" and got["rows"] == 2 and got["ids_also_in_notices"] == 0
    assert got["by_year_and_exchange"] == {"2019 BJ": {"rows": 1, "with_time_of_day": 0.0},
                                           "2019 SZ": {"rows": 1, "with_time_of_day": 1.0}}
    table = pd.read_parquet(out / "relation.parquet")
    assert set(table["raw_file"]) == {"raw_relation/all_201901.jsonl.gz"} and entry["rows"] == 2
    assert set(table["classes"]) == {"investor_meeting_record"}


def test_the_comparison_draws_only_from_windows_with_the_second_tab_and_not_used(tmp_path):
    build = builder()
    raw, second = tmp_path / "raw", tmp_path / "raw_relation"
    for month, day in (("201901", "2019-01-09"), ("201902", "2019-02-11"), ("201903", "2019-03-11")):
        window(raw, f"sz_{month}", [row(1, "000001", f"{day} 00:00:00")], day[:8] + "01", day[:8] + "28")
        # the second tab was fetched a week shorter for the last month
        for name in (f"all_{month}", f"bj_{month}"):
            window(second, name, [], day[:8] + "01", day[:8] + ("21" if month == "201903" else "28"))
    columns = {"master_symbol": ["000001.SZ"], "name": ["甲"], "title": ["公告"], "dated": pd.to_datetime(["2019-01-09"])}
    for tag, windows, relation in (("old", ["sz_201901"], {}),
                                   ("new", ["sz_201901", "sz_201902", "sz_201903"],
                                    {"windows": ["all_201901", "bj_201901", "all_201902", "bj_201902", "all_201903"]})):
        out = tmp_path / tag
        out.mkdir()
        for name in ("notices", "relation"):
            pd.DataFrame(columns).to_parquet(out / f"{name}.parquet")
        def shas(folder, names):
            return {n: json.loads((folder / f"{n}.json").read_text())["raw_sha256"] for n in names}

        manifest = {"raw_sha256": shas(raw, windows), "content_sha256": ni.file_sha256(out / "notices.parquet"),
                    "relation_tab": relation and {**relation, "raw_sha256": shas(second, relation["windows"]),
                                                  "content_sha256": ni.file_sha256(out / "relation.parquet")}}
        (out / "notices.manifest.json").write_text(json.dumps(manifest))
    table, built, downloaded, _ = build.vendor_inputs(tmp_path, "new", ["old"])
    assert built == {("sz", "201902")} and sorted(table["tab"]) == ["notices", "relation"]
    # what can be judged is all the build holds, not only what is drawn from
    assert downloaded == {("sz", "201901"): "2019-01-28", ("sz", "201902"): "2019-02-28",
                          ("sz", "201903"): "2019-03-21"}
    with pytest.raises(SystemExit, match="second tab"):
        build.vendor_inputs(tmp_path, "old", [])
    window(raw, "sz_201902", [], "2019-02-01", "2019-02-14")          # fetched again since the build
    with pytest.raises(SystemExit, match="not those the table was built from"):
        build.vendor_inputs(tmp_path, "new", ["old"])
    window(raw, "sz_201902", [row(1, "000001", "2019-02-11 00:00:00")], "2019-02-01", "2019-02-28")
    for name in ("relation", "notices"):
        whole = (tmp_path / f"new/{name}.parquet").read_bytes()
        pd.DataFrame(columns).head(0).to_parquet(tmp_path / f"new/{name}.parquet")
        with pytest.raises(SystemExit, match=f"{name}.parquet is not the table"):
            build.vendor_inputs(tmp_path, "new", ["old"])
        (tmp_path / f"new/{name}.parquet").write_bytes(whole)


def test_the_result_names_what_was_left_out_and_compare_takes_the_same(tmp_path, monkeypatch):
    import argparse

    build = builder()
    monkeypatch.setattr(build, "code_state", lambda: {"commit": "x"})
    manifest = {"content_sha256": "n", "relation_tab": {"content_sha256": "r"}}
    monkeypatch.setattr(build, "vendor_inputs", lambda *a: (None, set(), set(), manifest))
    asked = {}

    def run(table, master, built, folder, scope, **how):
        asked.update(how)
        return {"status": "FAIL"}

    monkeypatch.setattr(build.vendor_check, "run", run)
    (tmp_path / "v2").mkdir()
    (tmp_path / "v2/gates.json").write_text(json.dumps({"gates": {}}))
    master = tmp_path / "master.parquet"
    pd.DataFrame({"listing_date": ["1991-01-01"], "delisting_date": [None]}).to_parquet(master)
    args = argparse.Namespace(root=tmp_path, tag="v2", allow_network=True, master=master, draw_sha256="abc",
                              scope=REPO / "configs/notice_vendor_scope.json", exclude_tag=["trial_4", "trial_1"])
    build.cmd_vendor_check(args)
    result = json.loads((tmp_path / "v2/vendor_check.json").read_text())
    assert result["exclude_tags"] == ["trial_1", "trial_4"] and asked["expect_draw"] == "abc"
    assert (result["table_sha256"], result["relation_sha256"]) == ("n", "r")
    # a result that stands is neither asked for again nor written over
    asked.clear()
    stands = (tmp_path / "v2/vendor_check.json").read_bytes()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        build.cmd_vendor_check(args)
    assert not asked and (tmp_path / "v2/vendor_check.json").read_bytes() == stands

    for tag in ("v2", "v3"):
        (tmp_path / tag).mkdir(exist_ok=True)
        (tmp_path / tag / "notices.manifest.json").write_text("{}")
    monkeypatch.setattr(build, "check_tables", lambda *a: None)
    compare = argparse.Namespace(root=tmp_path, old="v2", tag="v3", gap=tmp_path / "none.csv",
                                 exclude_tag=["trial_4"], scope=args.scope)
    with pytest.raises(SystemExit, match="give the same"):
        build.cmd_compare(compare)


def test_the_cancel_mark_is_a_column_and_not_part_of_the_title(tmp_path):
    raw = tmp_path / "raw"
    window(raw, "sz_201901", [row(1, "000001", "2019-01-09 00:00:00", "年度报告（已取消）"),
                              row(2, "000001", "2019-01-10 00:00:00", "年度报告（更新后）")],
           "2019-01-01", "2019-01-31")
    ni.write_table(raw, ni.finished_windows(raw), tmp_path / "t.parquet", ({}, {}), RULES)
    got = pd.read_parquet(tmp_path / "t.parquet")
    assert got["title"].tolist() == ["年度报告", "年度报告（更新后）"]
    assert got["marked_cancelled_later"].tolist() == [True, False] and got["stage"].tolist() == ["", ""]


def test_the_title_sheets_keep_the_rules_answers_apart(tmp_path):
    import argparse

    build = builder()
    (tmp_path / "v").mkdir()
    n = 500
    pd.DataFrame({"announcement_id": [str(i) for i in range(n)], "name": ["甲公司"] * n, "title": ["公告"] * n,
                  "dated": pd.to_datetime([f"{2012 + i % 10}-03-01" for i in range(n)]), "kind": [""] * n,
                  "classes": [RULES.names[i % len(RULES.names)] if i % 2 else "" for i in range(n)],
                  "stage": [""] * n}).to_parquet(tmp_path / "v/notices.parquet")
    args = argparse.Namespace(root=tmp_path, tag="v", classes=REPO / "configs/notice_classes.json")
    build.cmd_titles(args)
    sheet = pd.read_csv(tmp_path / "titles_v/titles.csv")
    assert list(sheet.columns) == ["item", "year", "name", "title"] and sheet["item"].is_unique
    assert sorted(p.name for p in (tmp_path / "titles_v").iterdir()) == ["classes.csv", "how_to_read.txt",
                                                                        "titles.csv"]
    assert len(pd.read_csv(tmp_path / "titles_v_key/answers.csv")) == len(sheet)
    with pytest.raises(SystemExit, match="refusing"):
        build.cmd_titles(args)


def test_compare_judges_the_carried_draw_by_all_downloaded_months(tmp_path, monkeypatch):
    import argparse

    build = builder()
    monkeypatch.setattr(build, "code_state", lambda: {"commit": "x"})
    monkeypatch.setattr(build, "check_tables", lambda *a: None)
    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: argparse.Namespace(returncode=0))
    monkeypatch.setattr(build.notice_gap, "read_pairs", lambda path: {})
    monkeypatch.setattr(build.notice_gap, "compare_tables",
                        lambda *a: {"same_but_for_the_listed_rows": True, "added_rows": 0})
    drawn_from, held = {("sz", "201901")}, {("sz", "201812"), ("sz", "201901")}
    monkeypatch.setattr(build, "vendor_inputs", lambda root, tag, exclude: (tag, drawn_from, held, {}))
    given = {}

    def carry(result, store, old, new, downloaded, scope):
        given.update(old=old, new=new, downloaded=downloaded)
        return {"status": "FAIL"}

    monkeypatch.setattr(build.notice_gap, "carry_vendor", carry)
    for tag in ("v2", "v3"):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "notices.manifest.json").write_text(json.dumps(
            {"content_sha256": tag, "classes_sha256": "c", "commit": "x"}))
        (tmp_path / tag / "relation.parquet").write_bytes(b"same")
    (tmp_path / "v2/vendor_check.json").write_text(json.dumps(
        {"table_sha256": "v2", "status": "PASS", "exclude_tags": []}))
    (tmp_path / "v3/gates.json").write_text(json.dumps({"gates": {}}))
    monkeypatch.setattr(build.ni, "file_sha256",
                        lambda path: path.parent.name if path.name == "notices.parquet" else "s")
    build.cmd_compare(argparse.Namespace(root=tmp_path, old="v2", tag="v3", gap=tmp_path / "pairs.csv",
                                         exclude_tag=[], scope=REPO / "configs/notice_vendor_scope.json"))
    assert given == {"old": "v2", "new": "v3", "downloaded": held}
