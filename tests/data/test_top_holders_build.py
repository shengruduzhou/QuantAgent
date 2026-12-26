"""The commands that build and check the table of the ten largest holders, on a root of a few invented documents."""
from __future__ import annotations

import gzip
import json
import zlib
from argparse import Namespace

import pandas as pd
import pytest

import scripts.u0_fundamentals_build as base
import scripts.u0_top_holders as build
from quantagent.data.ashare import filing_store, holder_pages

NAMES = ["北京某某控股有限公司", "香港中央结算有限公司", "中央汇金资产管理有限责任公司", "全国社保基金一零二组合",
         "李国有", "王小明", "张大山", "赵一二", "钱三四", "孙五六"]
HEAD = ("前10名股东持股情况\n股东名称 股东性质 持股比例 持股数量 持有有限售条件的股份数量 质押或冻结情况\n股份状态 数量\n")


def report(shares: list[int], names: list[str] = NAMES, pledge: str = "质押 15,000,000") -> str:
    """The table of a company with 100,000,000 shares."""
    rows = [f"{name} {'境内非国有法人' if len(name) > 3 else '境内自然人'} {n / 1e6:.2f}% {n:,} 0 {pledge if k == 0 else ''}\n"
            for k, (name, n) in enumerate(zip(names, shares))]
    return HEAD + "".join(rows) + "前10名股东中不存在一致行动\n"


FIRST = [30_000_000, 5_000_000, 4_000_000, 3_000_000, 2_000_000, 1_900_000, 1_800_000, 1_700_000, 1_600_000, 1_500_000]
SECOND = [28_000_000, 6_000_000, *FIRST[2:]]
#: announcement -> (symbol, period, days until it is published, type, text, pages of the document)
DOCUMENTS = {
    "a1": ("600001.SH", "2016-03-31", 30, "q1", report(FIRST), 0),
    "a2": ("600001.SH", "2016-06-30", 60, "semiannual", report(SECOND, [*NAMES[:9], "周七八"], ""), 0),
    "a3": ("600001.SH", "2016-09-30", 30, "q3", "重要提示", 30),
    # the annual report of 2015 comes after the first quarter's
    "b0": ("000002.SZ", "2015-12-31", 200, "annual", report(SECOND), 0),
    "b1": ("000002.SZ", "2016-03-31", 30, "q1", report(FIRST), 0),
    "b2": ("000002.SZ", "2016-09-30", 30, "q3", report(FIRST).replace("5,000,000 0", "5,700,000 0"), 0),
}


@pytest.fixture()
def root(tmp_path, monkeypatch):
    out = tmp_path / "fundamentals"
    corrections = tmp_path / "corrections.csv"
    corrections.write_text("x\n")
    monkeypatch.setattr(base, "CORRECTIONS", corrections)
    monkeypatch.setattr(base, "DATA", tmp_path)
    monkeypatch.setattr(base, "code_state", lambda: {"commit": "test"})
    monkeypatch.setattr(base, "wrong_documents", lambda: set())
    pd.DataFrame({"symbol": ["600001.SH", "000002.SZ"], "code": ["600001", "000002"], "board": ["main"] * 2,
                  "listing_date": pd.to_datetime(["2000-01-01"] * 2), "delisting_date": pd.to_datetime([None, "2020-01-01"])}
                 ).to_parquet(tmp_path / "security_master.parquet")
    (tmp_path / "pit" / "share_capital").mkdir(parents=True)
    pd.DataFrame({"symbol": ["600001.SH", "000002.SZ"], "effective_date": pd.to_datetime(["2010-01-01"] * 2),
                  "total_shares": [1e8, 1e8], "h_shares": [None, 0.0], "b_shares": [None, 0.0]}
                 ).assign(notice_date=lambda c: c["effective_date"]).to_parquet(tmp_path / "pit" / "share_capital" / "share_capital.parquet")
    for folder, store, names in zip(("v0", base.ADDENDUM), base.text_stores(out), (["a1", "a2", "a3"], ["b0", "b1", "b2"])):
        db = filing_store.open_store(store)
        rows = []
        for aid in names:
            symbol, period, days, kind, text, pages = DOCUMENTS[aid]
            db.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (aid, "u", kind, f"sha-{aid}", 1, pages, zlib.compress(text.encode()), "{}", 0.0, None, "2026-12-01"))
            announced = pd.Timestamp(period) + pd.Timedelta(days=days)
            rows.append({"symbol": symbol, "report_period": pd.Timestamp(period), "report_type": kind, "ann_date": announced,
                         "available_at": announced + pd.Timedelta(days=1), "announcementId": aid,
                         "document_sha256": f"sha-{aid}", "quality_status": "OK"})
        db.commit()
        db.close()
        (out / folder).mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(out / folder / "first_reported_values.parquet", index=False)
    return out


def _args(root, **changes) -> Namespace:
    return Namespace(**{"root": root, "version": "v0", "tag": "v1", "workers": 1, "allow_network": False, "rehearse": None,
                        "seed": 0, "out": None, "sample": 2000, "sample_seed": build.SAMPLE_SEED, "answers": None, "against": None, "sheet_of": None, **changes})


def _summary(root) -> pd.DataFrame:
    return pd.read_parquet(root / "top_holders_v1" / "summary.parquet").set_index("announcement_id")


def _rows(root) -> pd.DataFrame:
    return pd.read_parquet(root / "top_holders_v1" / "holders.parquet")


def test_one_row_per_first_report_and_nothing_is_overwritten(root):
    build.cmd_build(_args(root))
    table = _summary(root)
    assert table["all_quality"].to_dict() == {"a1": "complete", "a2": "complete", "a3": "pages_not_stored", "b0": "complete",
                                              "b1": "complete", "b2": "partly"}
    gates = json.loads((root / "top_holders_v1" / "checks.json").read_text())["gates"]
    assert gates["G1_every_first_report_has_one_row"]["status"] == "PASS"
    assert gates["G6_no_look_ahead"]["status"] == "PASS"
    assert gates["G4_second_source"]["status"] == gates["G5_blind_reading"]["status"] == "NOT_RUN"
    manifest = json.loads((root / "top_holders_v1" / "summary.manifest.json").read_text())
    assert ".partial" not in json.dumps(manifest) and manifest["pit_violation_count"] == 0
    with pytest.raises(SystemExit, match="refusing"):
        build.cmd_build(_args(root))


def test_the_limits_of_the_gates_do_not_move():
    """Written before the first full build: a later version may be stricter, never looser."""
    assert build.MIN_COMPLETE >= 0.96 and build.MIN_COMPLETE_CELL >= 0.93 and build.MIN_COMPLETE_ANNUAL_CELL >= 0.92
    assert build.MIN_COMPLETE_FREE_CELL >= 0.92 and build.MAX_MISSING_GAP <= 0.04
    assert min(build.ARITHMETIC.values()) >= 0.97 and len(build.ARITHMETIC) == 9
    assert build.ARITHMETIC["no_holder_twice_in_a_complete_list"] == 1.0 and build.ARITHMETIC["no_larger_holder_only_in_the_second_list"] >= 0.998
    assert build.MIN_SAMPLE >= 500 and build.SECOND_MAX_WRONG == {"numbers": 1, "names": 4, "states": 4}
    assert min(v for k, v in build.SECOND_SOURCE.items() if k != "reports_the_vendor_has") >= 0.98 and len(build.SECOND_SOURCE) == 6
    assert (build.MAX_WRONG_NUMBERS, build.MAX_WRONG_NAMES, build.MAX_WRONG_STATES) == (2, 6, 6)


def test_sums_by_class_and_the_first_holder(root):
    build.cmd_build(_args(root))
    row = _summary(root).loc["a1"]
    assert row["first_name"] == NAMES[0] and row["first_percent"] == 30.0 and row["all_ten_percent"] == 52.5
    assert row["all_percent_northbound"] == 5.0 and row["all_n_natural_person"] == 6 and row["all_percent_insurer"] == 0
    assert row["first_pledged_percent_of_stake"] == 50.0 and row["first_frozen_percent_of_stake"] == 0.0
    assert row["implied_total_shares"] == pytest.approx(1e8, rel=1e-3)
    assert (row["source"], row["quality_status"]) == ("cninfo", "OK")


def test_what_is_not_read_is_empty_and_never_zero(root):
    build.cmd_build(_args(root))
    table = _summary(root)
    for aid in ("a3", "b2"):
        assert table.loc[aid, ["first_real_rank" if aid == "a3" else "all_total_shares_ratio", "all_days_since_previous"]].isna().all()
        assert table.loc[aid, build.COUNTS + build.PERCENTS + build.HISTORY].isna().all()
        assert pd.isna(table.loc[aid, "all_ten_percent"])
    assert table.loc["a3", "quality_status"] == "NO_VALUE" and table.loc["b2", "quality_status"] == "PARTLY"
    # nothing is printed in the cell of the pledges: that is not a holder without a pledge
    assert pd.isna(table.loc["a2", "first_pledged_percent_of_stake"]) and table.loc["a2", "first_state"] == "blank"
    # the row whose number fails its percentage has no number, and says what was printed
    bad = _rows(root).query("announcement_id == 'b2' and rank == 2").iloc[0]
    assert pd.isna(bad["shares"]) and bad["row_quality"] == "arithmetic_fails" and "5,700,000" in bad["printed"]


def test_changes_use_only_what_was_public_on_the_day(root):
    build.cmd_build(_args(root))
    table = _summary(root)
    row = table.loc["a2"]
    assert row["all_previous_period"] == pd.Timestamp("2016-03-31")
    assert (row["change_first_percent"], row["change_all_percent_northbound"]) == (-2.0, 1.0)
    assert (row["all_names_new"], row["all_names_gone"]) == (1, 1)
    assert row["all_days_since_previous"] == 91 and row["all_total_shares_ratio"] == pytest.approx(1, rel=1e-3)
    # a class of which neither list has a holder did not change: that is not a change of 0
    assert row["all_n_insurer"] == 0 and pd.isna(row["change_all_percent_insurer"]) and row["change_all_percent_social_security"] == 0
    # the annual report of 2015 was not out when the first quarter's was
    assert pd.isna(table.loc["b1", "all_previous_period"]) and pd.isna(table.loc["b1", "change_first_percent"])


def test_the_gate_of_the_later_reports_sees_a_look_ahead(root):
    build.cmd_build(_args(root))
    summary, rows = _summary(root).reset_index(), _rows(root)
    assert build.gate_lookahead(rows, summary)["status"] == "PASS"
    summary.loc[summary["announcement_id"].eq("b1"), "change_first_percent"] = 2.0
    assert build.gate_lookahead(rows, summary)["status"] == "FAIL"


def test_a_report_is_read_from_the_pages_fetched_again(root):
    db = holder_pages.open_store(root / "_raw" / base.HOLDERS_PAGES)
    for aid, sha in (("a3", "sha-a3"), ("a1", "another")):
        db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)", (aid, "u", sha, sha, 1, 30, 1, "stored", None, "0", "2026-12-26"))
        db.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?)",
                   (aid, sha, 21, 1, zlib.compress(report(SECOND).encode()), zlib.compress(b""), "2026-12-26"))
    db.commit()
    db.close()
    build.cmd_build(_args(root))
    table = _summary(root)
    assert table.loc["a3", ["all_quality", "read_from"]].tolist() == ["complete", "stored_and_fetched"]
    assert table.loc["a1", ["first_percent", "read_from"]].tolist() == [30.0, "stored"]


def test_the_report_of_another_company_has_no_values(root, monkeypatch):
    monkeypatch.setattr(base, "wrong_documents", lambda: {"a1"})
    build.cmd_build(_args(root))
    row = _summary(root).loc["a1"]
    assert row["all_quality"] == "wrong_document" and row[["first_name", "all_ten_percent"]].isna().all()
    assert "a1" not in set(_rows(root)["announcement_id"]) and pd.isna(_summary(root).loc["a2", "all_previous_period"])


def test_a_stored_document_that_is_not_the_reported_one_stops_the_build(root):
    path = root / "v0" / "first_reported_values.parquet"
    pd.read_parquet(path).assign(document_sha256="another").to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="not the ones"):
        build.cmd_build(_args(root))
    assert not (root / "top_holders_v1").exists()


def _answer(root, rows_of) -> None:
    db = build.vendor_store(root / "top_holders_second_source" / "answers.sqlite")
    summary = pd.read_parquet(root / "top_holders_v1" / "summary.parquet")
    for report_name, symbol, period in build.vendor_sample(summary, 2000):
        rows = rows_of(symbol, period)
        db.execute("INSERT INTO answers VALUES (?,?,?,?,?,?)", (report_name, symbol, period, "2026-12-26", len(rows),
                                                              gzip.compress(json.dumps(rows, ensure_ascii=False).encode())))
    db.commit()
    db.close()


def test_second_source_needs_the_network_flag_or_all_answers(root, monkeypatch):
    build.cmd_build(_args(root))
    with pytest.raises(SystemExit, match="--allow-network"):
        build.cmd_second_source(_args(root))
    shares = {"2016-03-31": FIRST, "2016-06-30": SECOND, "2015-12-31": SECOND, "2016-09-30": FIRST}

    def rows_of(symbol, period):
        return [{"HOLDER_NAME": name, "HOLD_NUM": n if k else n + 1, "HOLD_NUM_RATIO": n / 1e6}
                for k, (name, n) in enumerate(zip(NAMES, shares[period]))]
    _answer(root, rows_of)
    monkeypatch.setattr(build, "SECOND_SOURCE", {"all_shares_equal": 0.95})
    # a sample of a few reports proves nothing, whatever it shows
    assert build.cmd_second_source(_args(root, sample_seed=1)) == 4
    assert json.loads((root / "top_holders_v1" / "second_source_seed_1.json").read_text())["status"] == "NOT_RUN"
    monkeypatch.setattr(build, "MIN_SAMPLE", 5)
    assert build.cmd_second_source(_args(root)) == 4
    found = json.loads((root / "top_holders_v1" / "second_source.json").read_text())
    assert found["all_shares_equal"] == round(1 - 5 / found["all_rows"], 5) and found["status"] == "FAIL"
    assert found["reports_we_lack_that_the_vendor_has"] == 2
    recorded = json.loads((root / "top_holders_v1" / "holders.manifest.json").read_text())
    assert recorded["extra"]["gates"]["G4_second_source"] == "FAIL"


def test_the_first_refusal_ends_the_questions(tmp_path, monkeypatch):
    class Client:
        asked = 0

        def __init__(self, **_):
            pass

        def get_json(self, *_, **__):
            Client.asked += 1
            return Namespace(ok=False, payload=None, retry_class="PERMANENT", error="403")
    monkeypatch.setattr(build, "HttpClient", Client)
    db = build.vendor_store(tmp_path / "a" / "answers.sqlite")
    with pytest.raises(SystemExit, match="will not retry"):
        build.ask_vendor(db, [("R", "600001.SH", "2016-03-31"), ("R", "600001.SH", "2016-06-30")])
    assert Client.asked == 1 and db.execute("SELECT count(*) FROM answers").fetchone() == (0,)


def test_a_late_answer_is_left_out_and_the_questions_go_on(tmp_path, monkeypatch):
    class Client:
        def __init__(self, **_):
            self.asked = 0

        def get_json(self, *_, **__):
            self.asked += 1
            if self.asked % 2:
                return Namespace(ok=False, payload=None, retry_class="TRANSIENT", error="ReadTimeout: 30")
            return Namespace(ok=True, payload={"result": None, "code": 9201}, retry_class=None, error=None)
    waits = []
    monkeypatch.setattr(build, "HttpClient", Client)
    monkeypatch.setattr(build.time, "sleep", waits.append)
    db = build.vendor_store(tmp_path / "a" / "answers.sqlite")
    build.ask_vendor(db, [("R", "600001.SH", f"2016-0{i}-30") for i in range(1, 5)])
    assert waits == [60, 60] and db.execute("SELECT count(*) FROM answers").fetchone() == (2,)


def test_the_readers_do_not_get_the_answers_or_the_company(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    folder, key = root / "top_holders_v1_for_readers", root / "top_holders_v1_reader_key" / "key.csv"
    assert not any("key" in path.name for path in folder.iterdir())
    texts = [path.read_text() for path in folder.glob("R[0-9]*.txt")]
    assert texts and all("持股比例" in text and "600001" not in text for text in texts)
    answers = pd.read_csv(folder / "answers.csv", dtype=str)
    assert answers[["name", "shares", "percent", "state"]].isna().all(axis=None)


def _filled(root):
    """The answers of a reader who reads what the table has."""
    truth = pd.read_csv(root / "top_holders_v1_reader_key" / "key.csv", dtype={"announcement_id": str})
    sheet = pd.read_csv(root / "top_holders_v1_for_readers" / "answers.csv", dtype=str)[["row_id", "rank"]].astype({"rank": int})
    got = sheet.merge(truth[["row_id", "rank", "name", "shares", "percent", "state", "pledged_shares"]], how="left", on=["row_id", "rank"])
    return got.rename(columns={"pledged_shares": "pledged"}).assign(note="").astype({"shares": "Int64"})


def _read(root, one, two, third=None):
    paths = [root / f"{name}.csv" for name in ("one", "two", "third")]
    for frame, path in zip((one, two if two is None else two[two.columns[::-1]], third), paths):     # two files of the same answers
        if frame is not None:
            frame.to_csv(path, index=False)
    code = build.cmd_read(_args(root, answers=paths[:2], arbiter=paths[2] if third is not None else None))
    return code, json.loads((root / "top_holders_v1" / "checks.json").read_text())["gates"]["G5_blind_reading"]


def _open_again(root):
    """Takes the verdict out of the checks, which no command does."""
    path = root / "top_holders_v1" / "checks.json"
    checks = json.loads(path.read_text())
    checks["gates"]["G5_blind_reading"] = {"status": "NOT_RUN"}
    path.write_text(json.dumps(checks))


def test_what_two_readers_agree_on_is_the_reading(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    good = _filled(root)
    code, gate = _read(root, good, good)
    assert (code, gate["status"], gate["rows_for_the_third_reader"], gate["wrong"]["numbers"]) == (0, "PASS", 0, 0)
    bad = good.copy()
    bad.loc[bad["rank"].eq(1), "shares"] += 1
    with pytest.raises(SystemExit, match="has its verdict: PASS"):
        _read(root, bad, bad)
    assert not (root / "top_holders_v1" / "reader_differences.csv").read_text(encoding="utf-8-sig").strip()       # nor is what it left behind touched
    _open_again(root)
    code, gate = _read(root, bad, bad)
    assert (code, gate["status"], gate["wrong"]["numbers"]) == (4, "FAIL", good["row_id"].nunique())
    with pytest.raises(SystemExit, match="has its verdict: FAIL"):      # a second pair of readers does not make it better
        _read(root, good, good)
    assert json.loads((root / "top_holders_v1" / "checks.json").read_text())["gates"]["G5_blind_reading"] == gate


def test_one_file_is_not_two_readers_and_the_first_two_stay(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    good, checks = _filled(root), root / "top_holders_v1" / "checks.json"
    good.to_csv(root / "one.csv", index=False)
    (root / "copy.csv").write_bytes((root / "one.csv").read_bytes())
    for one, two, third in (("one", "one", None), ("one", "copy", None), ("one", "other", "copy")):
        good.assign(note="read").to_csv(root / "other.csv", index=False)
        with pytest.raises(SystemExit, match="the same answers"):
            build.cmd_read(_args(root, answers=[root / f"{one}.csv", root / f"{two}.csv"], arbiter=third and root / f"{third}.csv"))
    careless = good.assign(percent=good["percent"].mask(good["rank"].eq(1), 99.0))
    _, gate = _read(root, good, careless)
    assert gate["status"] == "NOT_RUN" and gate["waits_for"]
    third = good[good["rank"].eq(1)]
    for one, two, last in ((good, good, None), (careless, careless, third), (good, careless.assign(note="again"), third)):
        with pytest.raises(SystemExit, match="two other readers"):
            _read(root, one, two, last)
        assert json.loads(checks.read_text())["gates"]["G5_blind_reading"] == gate
    assert _read(root, good, careless, third)[1]["status"] == "PASS"


def test_both_manifests_say_that_the_table_is_not_for_research(root):
    build.cmd_build(_args(root))
    for name in ("holders", "summary"):
        body = json.loads((root / "top_holders_v1" / f"{name}.manifest.json").read_text())
        assert build.NOT_FOR_RESEARCH in body["warnings"] and body["quality_status"] != "passed"
    for module in (build, build.top_holders):
        assert build.NOT_FOR_RESEARCH in " ".join(module.__doc__.split()).replace("Version", "version")


def test_one_careless_reader_is_settled_by_the_third(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    good = _filled(root)
    careless = good.copy()
    careless.loc[careless["rank"].le(3), "percent"] = 99.0
    careless.loc[careless["rank"].eq(4), "note"] = "unreadable"
    code, gate = _read(root, good, careless)
    asked = 4 * good["row_id"].nunique()
    assert (code, gate["status"], gate["rows_for_the_third_reader"]) == (0, "NOT_RUN", asked)
    assert gate["rows_in_which_the_two_differ"]["numbers"] == 3 * good["row_id"].nunique()
    folder = root / "top_holders_v1_for_arbiter"
    sheet = pd.read_csv(folder / "arbiter.csv", dtype=str)
    assert len(sheet) == asked and sheet[build.FIELDS].isna().all(axis=None) and list(sheet.columns) == ["row_id", "rank", *build.FIELDS]
    assert {path.stem for path in folder.glob("R*.txt")} - {"README"} == set(sheet["row_id"])
    third = good[good["rank"].le(4)]
    code, gate = _read(root, good, careless, third)
    assert (code, gate["status"], gate["wrong"]) == (0, "PASS", {"numbers": 0, "names": 0, "states": 0})
    _open_again(root)
    assert _read(root, good, careless, third.assign(shares=third["shares"] + 1))[1]["status"] == "FAIL"
    _open_again(root)
    _, gate = _read(root, good, careless, third.assign(note="unreadable"))
    assert len(gate["unreadable_for_the_third_too"]) == asked and gate["status"] == ("NOT_RUN" if asked > 12 else "PASS")


def test_an_answer_that_lacks_rows_is_refused(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    good = _filled(root)
    with pytest.raises(SystemExit, match="missing"):
        _read(root, good, good.iloc[1:])


@pytest.mark.parametrize("found, limits, status", [
    ({"a": 0.99}, {"a": 0.98}, "PASS"), ({"a": 0.97}, {"a": 0.98}, "FAIL"), ({"a": None}, {"a": 0.98}, "NOT_RUN"), ({"a": 1.0}, {}, "NOT_RUN"),
])
def test_a_share_that_was_not_measured_does_not_pass(found, limits, status):
    assert build.judged(found, limits) == status


def test_every_row_that_differs_from_an_earlier_version_has_a_cause(root):
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    old = rows.copy()
    first = old["announcement_id"].eq("a1") & old["rank"].eq(1)
    old.loc[first, "name"] += "（注1）"
    old.loc[old["announcement_id"].eq("a1") & old["rank"].eq(2), "state"] = "pledged"
    before = summary.assign(all_quality=summary["all_quality"].where(summary["announcement_id"].ne("b1"), "unreadable"))
    old = old[old["announcement_id"].ne("b1")]
    found = build.why_different(old, rows, before, summary)
    assert found["cause"].value_counts().to_dict() == {
        "the list is read otherwise: unreadable -> complete": 10, "marks beside the name taken off": 1, "state of the pledge": 1}


def test_the_first_holder_that_is_no_nominee_and_its_pledge():
    line = "{} {} {:.2f}% {:,} 0 {}\n".format
    text = HEAD + line("香港中央结算（代理人）有限公司", "境外法人", 40, 40_000_000, "未知") + line("香港中央结算有限公司", "境外法人", 30, 30_000_000, "") + "".join(
        line(name, "境内自然人", n / 1e6, n, state) for name, n, state in (
            ("张大山", 9_000_000, "质押 4,500,000"), ("王小明", 8_000_000, "质押 80,000,000"), ("李国有", 7_000_000, "无 3,000,000")))
    read = build.read_top_holders(text)
    rows, out = build.describe(read)
    assert (out["first_state"], out["first_pledged_percent_of_stake"], out["first_pledge_says"]) == ("unknown", None, "not_said")
    assert out["first_real_pledge_says"] == "a_number"
    assert (out["first_real_rank"], out["first_real_name"], out["first_real_percent"], out["first_real_pledged_percent_of_stake"]) == (3, "张大山", 9.0, 50.0)
    assert [r["state_above_holding"] for r in rows] == [False, False, False, True, False]
    # a pledge above the holding and a number behind 无 give no share of the stake, and no 0 either
    assert [build.held_in(r, "pledged") for r in read["all"].rows[3:]] == [None, None]


def _two_lists(root):
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    free = rows[rows["announcement_id"].eq("a1")].assign(list="free", share_classes="人民币普通股")
    summary = summary.astype({"free_quality": object})
    summary.loc[summary["announcement_id"].eq("a1"), ["free_quality", "free_rows_printed"]] = ["complete", 10]
    return pd.concat([rows, free], ignore_index=True), summary


def test_the_gate_sees_a_holder_that_stands_twice(root):
    rows, summary = _two_lists(root)
    found, bad = build.twice_in_a_list(rows, summary)
    assert (found["share"], found["lists_with_two_equal_rows_allowed"], len(bad)) == (1.0, 0, 0)
    second = rows["announcement_id"].eq("a1") & rows["list"].eq("all") & rows["rank"].eq(2)
    first = rows["announcement_id"].eq("a1") & rows["list"].eq("all") & rows["rank"].eq(1)
    rows.loc[second, ["name", "shares"]] = rows.loc[first, ["name", "shares"]].to_numpy()
    found, bad = build.twice_in_a_list(rows, summary)
    assert found["share"] < 1 and set(bad["announcement_id"]) == {"a1"}
    assert build.gate_arithmetic(rows, summary)["status"] == "FAIL"
    # allowed only where nothing in the two rows differs, side by side in a table of ten lines
    rows.loc[second, ["state", "pledged_shares"]] = rows.loc[first, ["state", "pledged_shares"]].to_numpy()
    assert build.twice_in_a_list(rows, summary)[0]["lists_with_two_equal_rows_allowed"] == 1
    longer = summary.assign(all_rows_printed=11)
    assert build.twice_in_a_list(rows, longer)[0]["share"] < 1


def test_the_gate_sees_a_larger_holder_that_only_the_second_list_has(root):
    rows, summary = _two_lists(root)
    assert build.only_in_the_second(rows, summary)[0] == {"reports": 1, "share": 1.0}
    third = rows["list"].eq("free") & rows["rank"].eq(3)
    lost = rows.assign(name=rows["name"].mask(third, "周七八"), shares=rows["shares"].mask(third, 4_100_000))
    found, bad = build.only_in_the_second(lost, summary)
    assert (found["share"], list(bad["name"])) == (0.0, ["周七八"])
    allowed = lost.assign(name=lost["name"].mask(third, "某某证券股份有限公司客户信用交易担保证券账户"))
    assert build.only_in_the_second(allowed, summary)[0]["share"] == 1.0
    smaller = lost.assign(shares=lost["shares"].mask(third, 1_400_000))
    assert build.only_in_the_second(smaller, summary)[0]["share"] == 1.0


def test_a_state_above_the_holding_is_counted_with_or_without_its_mark(root):
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    first = rows["announcement_id"].eq("a1") & rows["rank"].eq(1)
    rows.loc[first, "pledged_shares"] = 90_000_000
    assert build.gate_arithmetic(rows, summary)["states_within_the_holding"] < 1
    rows.loc[first, "state_above_holding"] = True
    found = build.gate_arithmetic(rows, summary)
    assert found["states_within_the_holding"] < build.ARITHMETIC["states_within_the_holding"] <= 0.998
    assert found["rows_with_a_state_above_the_holding"] == 1


def test_the_sheet_of_an_earlier_version_and_the_second_sheet(root):
    build.cmd_build(_args(root))
    build.cmd_sheet(_args(root))
    good = _filled(root)
    build.cmd_build(_args(root, tag="v2"))
    paths = [root / "one.csv", root / "two.csv"]
    for path, note in zip(paths, ("", "read")):
        good.assign(note=note).to_csv(path, index=False)
    assert build.cmd_read(_args(root, tag="v2", answers=paths, arbiter=None, sheet_of="v1")) == 0
    gates = json.loads((root / "top_holders_v2" / "checks.json").read_text())["gates"]
    check = gates["development_check_sheet_of_v1"]
    assert (check["status"], check["agrees_within_the_limits"], check["wrong"]["numbers"]) == ("NOT_A_TEST", "PASS", 0) and "not a test" in check["what_it_is"]
    assert gates["G5_blind_reading"]["status"] == gates["G5_blind_reading_of_chosen_lists"]["status"] == "NOT_RUN"      # this version has not been read
    # the second sheet: lists that changed, and lists with a pledge near the top
    old = _rows(root)
    old.loc[old["announcement_id"].eq("a2") & old["rank"].eq(2), "name"] = "另一个名字"
    old.to_parquet(root / "top_holders_v1" / "holders.parquet", index=False)
    build.cmd_differences(_args(root, tag="v2", against="v1"))
    # no report of an earlier sheet is drawn again
    drawn = root / "top_holders_v1_reader_key" / "key.csv"
    pd.read_csv(drawn, dtype=str).query("announcement_id == 'b2'").to_csv(drawn, index=False)
    build.cmd_sheet(_args(root, tag="v2", against="v1"))
    key = pd.read_csv(root / "top_holders_v2_reader_key" / "key.csv", dtype={"announcement_id": str})
    assert key.groupby("group")["announcement_id"].agg(set).to_dict() == {"changed": {"a2"}, "pledged_or_frozen": {"a1", "b1", "b0"} & set(key["announcement_id"])}
    assert "group" not in pd.read_csv(root / "top_holders_v2_for_readers" / "answers.csv")
    assert [build.READERS_MORE in (root / f"top_holders_{v}_for_readers" / "README.txt").read_text() for v in ("v1", "v2")] == [False, True]
    filled = pd.read_csv(root / "top_holders_v2_for_readers" / "answers.csv", dtype=str)[["row_id", "rank"]].astype({"rank": int}).merge(
        key[["row_id", "rank", "name", "shares", "percent", "state", "pledged_shares"]], how="left", on=["row_id", "rank"]).rename(columns={"pledged_shares": "pledged"})
    filled = filled.assign(note="").astype({"shares": "Int64"})
    for path, note in zip(paths, ("", "read")):
        filled.assign(note=note).to_csv(path, index=False)
    assert build.cmd_read(_args(root, tag="v2", answers=paths, arbiter=None)) == 0
    gates = json.loads((root / "top_holders_v2" / "checks.json").read_text())["gates"]
    assert gates["G5_blind_reading_of_chosen_lists"]["status"] == "PASS" and gates["G5_blind_reading"]["wrong_rows_allowed"]["numbers"] == 2


# ------------------------------------------------------------------ v6

def test_a_zero_is_none_and_a_short_name_is_left_out_on_both_sides():
    assert build._states("pledged", 0) == build._states("", 0) == build._states("none") == frozenset({"none"})
    assert build._states("pledged", 5) == frozenset({"pledged"})
    assert build._as_compared("兖矿集团有限公司（以下简称兖矿集团）") == build._as_compared("兖矿集团有限公司") == build._as_compared("兖矿集团有限公司（兖矿集团）")
    assert build._as_compared("宁波某某投资合伙企业（有限合伙）") != build._as_compared("宁波某某投资合伙企业")


def _again(rows, summary):
    """The classes, sums and history of changed rows, as the build makes them."""
    rows = rows.reset_index(drop=True)
    rows["holder_class"] = build.settle_classes(rows, summary, build.capital_table())["holder_class"]
    keep = [c for c in summary if c not in {*build.HISTORY, *build.FROM_THE_LIST, *build.CLASS_OF_THE_FIRST}]
    return rows, build.add_history(build.add_classes(summary[keep], rows), rows).set_index("announcement_id")


def test_no_change_is_a_change_of_class(root):
    """A holder that is in both lists has the class of the earlier one in the change."""
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    second = rows["rank"].eq(3)
    rows.loc[second & rows["announcement_id"].isin(["a1", "a2"]), "name"] = "某某实业有限公司"
    rows.loc[second & rows["announcement_id"].eq("a1"), "nature"] = "其他"
    rows.loc[second & rows["announcement_id"].eq("a2"), "nature"] = "国有法人"
    rows, table = _again(rows, summary)
    assert rows.loc[second & rows["announcement_id"].isin(["a1", "a2"]), "holder_class"].tolist() == ["other_company", "state"]
    # nothing said what it was before; the class is new and the change does not count the difference
    assert table.loc["a2", "all_percent_state"] == 4.0 and table.loc["a2", "change_all_percent_other_company"] == -2.0


def test_an_account_of_unconfirmed_holders_empties_the_changes_of_the_institutions(root):
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    assert _again(rows, summary)[1].loc["a2", "change_all_percent_social_security"] == 0
    rows.loc[rows["announcement_id"].eq("a1") & rows["rank"].eq(5), "name"] = "某某股份有限公司未确认持有人证券专用账户"
    _, table = _again(rows, summary)
    assert table["all_has_account"].to_dict() == {"a1": True, "a2": False, "a3": None, "b0": False, "b1": False, "b2": False}
    assert table.loc["a1", "all_n_account"] == 1 and table.loc["a2", [f"change_all_percent_{k}" for k in build.INSTITUTIONS]].isna().all()
    assert table.loc["a2", "change_all_percent_northbound"] == 1.0


def test_a_line_that_may_be_either_gives_no_number_for_both(root):
    build.cmd_build(_args(root))
    path = build.capital_file()
    pd.read_parquet(path).assign(total_shares=1.1e8, h_shares=1e7).to_parquet(path)       # 5,000,000 of 10,000,000 H shares
    _, table = _again(_rows(root), _summary(root).reset_index())
    assert table.loc["a1", ["all_n_hkscc_unclear", "all_percent_hkscc_unclear"]].tolist() == [1, 5.0]
    assert table.loc["a1", ["all_percent_northbound", "all_percent_h_share_nominee"]].isna().all()
    assert table.loc["a2", ["change_all_percent_northbound", "change_all_percent_h_share_nominee"]].isna().all()


def test_the_gate_of_the_later_reports_sees_a_class_from_the_future(root):
    build.cmd_build(_args(root))
    rows, summary = _rows(root), _summary(root).reset_index()
    rows.loc[rows["announcement_id"].eq("a1") & rows["rank"].eq(9), "holder_class"] = "state"
    assert build.gate_lookahead(rows, summary)["status"] == "FAIL"


def test_the_gate_sees_one_holder_under_two_names(root):
    rows, summary = _two_lists(root)
    assert build.one_under_two_names(rows, summary.assign(all_rows_printed=11, free_rows_printed=11)) == 1.0
    mine = rows["announcement_id"].eq("a1") & rows["list"].eq("all")
    rows.loc[mine & rows["rank"].eq(2), ["name", "shares", "percent"]] = ["质" + NAMES[0], *rows.loc[mine & rows["rank"].eq(1), ["shares", "percent"]].iloc[0]]
    assert build.one_under_two_names(rows, summary.assign(all_rows_printed=11)) < 1
    assert build.one_under_two_names(rows, summary) == 1.0          # ten printed lines: the company counts them as two


def test_what_an_empty_pledge_stands_for():
    says = lambda state, pledged=None: build.pledge_says(build.top_holders.Holder(1, "某某", state=state, pledged=pledged))  # noqa: E731
    assert [says("pledged+frozen", 5), says("pledged"), says("none"), says("frozen"), says("blank"), says(None), says("contradictory")] == [
        "a_number", "pledged_without_a_number", "none", "other_state", "not_said", "not_said", "not_said"]
    only = lambda state, pledged=None: build.frozen_only(build.top_holders.Holder(1, "某某", state=state, pledged=pledged))  # noqa: E731
    assert [only("frozen"), only("pledged+frozen"), only("marked"), only("pledged+frozen", 5), only("none"), only("pledged"), only("blank")] == [
        True, True, True, False, False, False, False]


def test_a_freeze_says_nothing_about_a_pledge():
    held = lambda state, **numbers: build.held_in(build.top_holders.Holder(1, "某某", shares=100, state=state, **numbers), "pledged")  # noqa: E731
    assert [held("frozen", frozen=50), held("marked"), held("pledged+frozen", frozen=50), held("other"), held("number_without_a_word"), held("no_column"), held("blank")] == [
        None, None, None, 0.0, None, None, None]
    assert [held("none"), held("pledged", pledged=20), held("pledged+marked", pledged=20, marked=30)] == [0.0, 20.0, 20.0]


def test_a_report_that_differs_only_in_the_class_of_a_holder_is_not_drawn_as_changed(tmp_path):
    out = tmp_path / "top_holders_v9"
    out.mkdir()
    pd.DataFrame({"announcement_id": ["1", "2", "3"], "list": "all", "cause": ["class: as in the report before", "another name", "nature"]}).to_csv(
        out / "changes_against_v8.csv", index=False)
    rows = pd.DataFrame({"announcement_id": ["1", "2", "3"], "list": "all", "rank": 1, "state": ["none", "none", "none"]})
    drawn = build.second_sheet(out, rows, pd.DataFrame({"announcement_id": ["1", "2", "3"]}), "v8")
    assert drawn[["announcement_id", "group"]].to_numpy().tolist() == [["2", "changed"]]
