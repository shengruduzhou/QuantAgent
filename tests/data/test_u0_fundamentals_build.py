"""The builder of the fundamentals tables, run on a small root made of real Kangmei (600518) payloads.

Nine first documents, 2016 to 2018. The profit of 2017 was 4.10bn when first reported (2018-04-26)
and 2.15bn after the correction of 2019-04-30, which is all the vendor still has.
"""
from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import subprocess
import zlib
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

import scripts.u0_fundamentals_build as build
from quantagent.data.ashare import filing_store
from quantagent.data.ashare.vendor_statements import parse_payload

KANGMEI = json.loads((Path(__file__).parent / "fixtures" / "pit_fundamentals" / "kangmei_600518.json").read_text())
FY2017 = "1204793691"
TABLES = ("periodic_reports", "first_reported_values", "pit_statements", "slow_characteristics",
          "slow_characteristics_restated")
HEADER = "announcement_id,field,value,printed,unit,quote,note\n"


def _tables(root: Path) -> Path:
    return root / "v0"


def _args(root: Path, **changes) -> Namespace:
    return Namespace(**{"root": root, "version": "v0", "tag": "v1", "workers": 1, "since": "2016-12-31",
                        "needed_until": "2018-12-31", "allow_partial": False, "cuts": "2018-05-31,2018-11-30,2019-06-28", **changes})


@pytest.fixture(scope="module")
def raw_root(tmp_path_factory):
    """Raw payloads, vendor tables and calendar, as they lie on disk before the build."""
    data = tmp_path_factory.mktemp("u0")
    root = data / "fundamentals"
    (data / "pit").mkdir()
    pd.DataFrame({"symbol": ["600518.SH"], "code": ["600518"], "board": ["main"],
                  "listing_date": pd.to_datetime(["2001-03-19"]), "delisting_date": pd.to_datetime([None])}
                 ).to_parquet(data / "security_master.parquet")
    pd.DataFrame({"trade_date": pd.bdate_range("2009-01-01", "2021-12-31"), "is_open": True}
                 ).to_parquet(data / "pit" / "trading_calendar.parquet")
    (root / "_raw" / "announcements").mkdir(parents=True)
    for category, records in KANGMEI["announcements"].items():
        (root / "_raw" / "announcements" / f"{category}_all.json.gz").write_bytes(gzip.compress(json.dumps(
            {"complete": True, "announcements": records, "retrieved_at": "2026-12-23T00:00:00+00:00"}).encode()))
    store = filing_store.open_store(root / "_raw" / "filings.sqlite")
    for aid, text in KANGMEI["documents"].items():
        store.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            aid, f"finalpage/{aid}.PDF", "", "0" * 64, 1, 1, zlib.compress(text.encode()), "{}", 0.0, None, "2026-12-23"))
    store.commit()
    store.close()
    (root / "vintage_audit").mkdir()
    (root / "vintage_audit" / "report_v1.json").write_text(json.dumps({
        "rule_B": {"decision": "PASS"}, "accepted_fields": ["total_assets", "equity_parent"],
        "unsampled_flow_fields": "REJECT", "unsampled_balance_fields": "ACCEPT"}))
    _tables(root).mkdir()
    for statement, payload in KANGMEI["sina"].items():
        parse_payload(payload).to_parquet(_tables(root) / f"vendor_{statement}_latest_vintage.parquet")
    (data / "other.csv").write_text("announcement_id,symbol,document_of,title\n")
    (data / "corrections.csv").write_text(HEADER)
    return data


@pytest.fixture
def surroundings(raw_root, monkeypatch):
    days = pd.date_range("2017-06-30", "2020-06-30", freq="BME")
    monkeypatch.setattr(build, "DATA", raw_root)
    monkeypatch.setattr(build, "OTHER_COMPANY", raw_root / "other.csv")
    monkeypatch.setattr(build, "CORRECTIONS", raw_root / "corrections.csv")
    monkeypatch.setattr(build, "feature_keys", lambda: pd.DataFrame(
        {"symbol": "600518.SH", "trade_date": days, "market_value": 1e11}))
    return raw_root / "fundamentals"


@pytest.fixture
def built(surroundings):
    if not (_tables(surroundings) / "slow_characteristics.parquet").exists():
        for step in (build.cmd_index, build.cmd_original, build.cmd_pit, build.cmd_features):
            step(_args(surroundings))
    return surroundings


def _report(root: Path, tag: str) -> dict:
    return json.loads((_tables(root) / f"truncation_report_{tag}.json").read_text())


def _published(root: Path, name: str, monkeypatch, change) -> None:
    """Let the check read ``name`` as if it had been published with ``change`` applied."""
    read = pd.read_parquet

    def changed(path, *args, **kwargs):
        frame = read(path, *args, **kwargs)
        return change(frame) if Path(path).name == f"{name}.parquet" else frame
    monkeypatch.setattr(pd, "read_parquet", changed)


def test_every_table_equals_its_rebuild_at_each_cut(built):
    build.cmd_truncation(_args(built, tag="v1"))
    report = _report(built, "v1")
    assert sorted(report["tables"]) == sorted(TABLES) and report["differences"] == 0
    assert report["columns_left_out"] == {"periodic_reports": ["first_revised_version_date", "n_versions"]}
    for name, table in report["tables"].items():
        assert table["sha256"] == build.hash_file(_tables(built) / f"{name}.parquet")
        rows = [cut["rows"] for cut in table["cuts"].values()]
        assert list(table["cuts"]) == ["2018-05-31", "2018-11-30", "2019-06-28"] and 0 < rows[0] < rows[1] < rows[2]


def _one_cell(column, where):
    def change(frame):
        frame = frame.copy()
        frame.loc[where(frame), column] = 1.0
        return frame
    return change


def _early_restatement(frame):
    """The naive join: the corrected profit of 2017 on the first notice date."""
    frame = frame.copy()
    mine = frame["report_period"].eq("2017-12-31")
    later = frame.loc[mine & frame["value_vintage"].eq("restated")].assign(available_at=pd.Timestamp("2018-04-27"))
    return pd.concat([frame[~(mine & frame["value_vintage"].ne("restated"))], later], ignore_index=True)


@pytest.mark.parametrize("name,change", [
    ("periodic_reports", lambda f: f[f["report_period"].ne("2017-12-31")]),
    ("first_reported_values", _one_cell("net_profit_parent", lambda f: f["report_period"].eq("2017-12-31"))),
    ("pit_statements", _early_restatement),
    ("slow_characteristics", _one_cell("roe_q", lambda f: f["trade_date"].eq("2018-05-31"))),
    ("slow_characteristics_restated", _one_cell("roa_change_4q", lambda f: f["trade_date"].eq("2018-05-31"))),
])
def test_the_rebuild_check_fails_on_a_value_from_after_the_cut(built, monkeypatch, name, change):
    tag = f"broken_{name}"
    _published(built, name, monkeypatch, change)
    (built / "vintage_audit" / f"report_{tag}.json").write_text((built / "vintage_audit" / "report_v1.json").read_text())
    with pytest.raises(SystemExit, match="FAILED"):
        build.cmd_truncation(_args(built, tag=tag))
    found = _report(built, tag)["tables"]
    assert found[name]["cuts"]["2018-05-31"]["differences"] > 0


def test_a_correction_after_the_cut_hides_the_vendor_copy_it_may_have_changed(built, tmp_path):
    """The vendor's nine months of 2017 are dated 2018-10-27; the correction of 2019-04-30 may have changed them."""
    root = tmp_path / "fundamentals"
    shutil.copytree(built, root)
    for name in TABLES[2:]:
        (_tables(root) / f"{name}.parquet").unlink()
    path = _tables(root) / "vendor_income_latest_vintage.parquet"
    income = pd.read_parquet(path)
    income.loc[income["report_period"].eq("2017-09-30"), "net_profit_parent"] *= 0.5
    income.to_parquet(path)
    build.cmd_pit(_args(root))
    build.cmd_features(_args(root))
    table = pd.read_parquet(_tables(root) / "pit_statements.parquet")
    rows = table[table["report_period"].eq("2017-09-30") & table["value_vintage"].eq("restated")]
    assert rows["available_at"].tolist() == [pd.Timestamp("2019-05-01")]
    (_tables(root) / "truncation_report_v1.json").unlink(missing_ok=True)
    build.cmd_truncation(_args(root))
    assert _report(root, "v1")["differences"] == 0


def test_a_table_without_rows_before_a_cut_fails_the_check(built):
    (built / "vintage_audit" / "report_early.json").write_text((built / "vintage_audit" / "report_v1.json").read_text())
    with pytest.raises(SystemExit, match="no rows"):
        build.cmd_truncation(_args(built, tag="early", cuts="2017-05-31"))


def test_the_statement_table_says_when_its_inputs_were_retrieved(built):
    when = pd.to_datetime(pd.read_parquet(_tables(built) / "pit_statements.parquet")["retrieved_at"])
    inputs = [pd.read_parquet(p)["retrieved_at"].max() for p in _tables(built).glob("*.parquet")
              if p.name.startswith(("periodic", "first", "vendor"))]
    assert when.unique().tolist() == [pd.Timestamp(max(inputs))]


def test_an_existing_table_is_never_overwritten(built):
    for step, name in ((build.cmd_original, "first_reported_values"), (build.cmd_features, "slow_characteristics")):
        before = (_tables(built) / f"{name}.parquet").read_bytes()
        with pytest.raises(SystemExit, match="refusing to overwrite"):
            step(_args(built))
        assert (_tables(built) / f"{name}.parquet").read_bytes() == before


def test_the_build_does_not_start_with_filings_missing(built, monkeypatch):
    """Two needed filings of 2018 are in the index and not in the store."""
    monkeypatch.setattr(build.subprocess, "Popen", lambda *a, **k: pytest.fail("a stage was started"))
    needed, stored = build.filing_jobs(_args(built))[1].sum(), len(KANGMEI["documents"])
    assert needed == stored
    with pytest.raises(SystemExit, match="BLOCKED"):
        build.cmd_build(_args(built, needed_until="2019-06-30"))


def test_nothing_after_the_last_day_reaches_the_characteristics(built, monkeypatch):
    last, seen = pd.Timestamp("2018-10-31"), {}
    monkeypatch.setattr(build.fund_c33, "LAST_DAY", last)
    monkeypatch.setattr(build, "save", lambda *a, **k: None)
    real = build.slow_characteristics.signal_panel

    def spy(keys, reports, readings, restated=None):
        seen.update(reports=reports, readings=readings, **({} if restated is None else {"restated": restated}))
        return real(keys, reports, readings, restated=restated)
    monkeypatch.setattr(build.slow_characteristics, "signal_panel", spy)
    build.cmd_features(_args(built))
    for name in ("reports", "readings", "restated"):
        assert len(seen[name]) and seen[name]["available_at"].max() <= last, name


PRINTED = "4,100,926,148.57"
GOOD = {"announcement_id": FY2017, "field": "net_profit_parent", "value": "4100926148.57", "printed": PRINTED,
        "unit": "元", "quote": f"归属于上市公司股东的净利润 {PRINTED}", "note": "read by hand"}


IN_WAN = "本年归属于上市公司\n股东的净利润为 410,093 万元，"         # this sentence is not in the real report


def _corrected(root, *rows, text: str = "") -> pd.DataFrame:
    frame = pd.read_parquet(_tables(root) / "first_reported_values.parquet")
    texts = filing_store.stored_texts(root / "_raw" / "filings.sqlite", [FY2017, "1"])
    assert list(texts) == [FY2017]
    build.apply_corrections(frame, pd.DataFrame(rows, dtype=str), {FY2017: texts[FY2017] + text})
    return frame.set_index("announcementId").loc[FY2017]


def test_a_correction_sets_or_removes_a_reading_and_its_precision(built):
    assert _corrected(built, GOOD)["net_profit_parent"] == 4_100_926_148.57
    row = _corrected(built, {**GOOD, "value": "4100930000", "printed": "410,093", "unit": "万元",
                             "quote": "股东的净利润为 410,093万元"}, text=IN_WAN)
    assert (row["net_profit_parent"], row["net_profit_parent_step"]) == (4_100_930_000, 10_000)
    row = _corrected(built, {**GOOD, "value": "", "printed": "", "unit": "", "quote": "净利润 4,100,92 6,148"})
    assert pd.isna(row["net_profit_parent"]) and pd.isna(row["net_profit_parent_step"]) and row["total_assets"] > 0


@pytest.mark.parametrize("rows,problem", [
    ([{**GOOD, "announcement_id": "1"}], "unknown announcement"),
    ([{**GOOD, "field": "goodwill"}], "unknown field"),
    ([{**GOOD, "value": "4100926148"}], "printed x unit"),
    ([{**GOOD, "unit": "千元"}], "printed x unit"),
    ([{**GOOD, "unit": "股"}], "unknown unit"),
    ([{**GOOD, "value": "4.1bn"}], "not a number"),
    ([{**GOOD, "quote": "归属于上市公司股东的净利润"}], "does not hold"),
    ([{**GOOD, "quote": ""}], "no quote or note"),
    ([{**GOOD, "note": ""}], "no quote or note"),
    # a figure that its own quote confirms, and a removal, need the filing itself to say so
    ([{**GOOD, "value": "4200926148.57", "printed": "4,200,926,148.57", "quote": "净利润 4,200,926,148.57"}], "not in the filing"),
    ([{**GOOD, "value": "", "printed": "", "unit": "", "quote": "2018 年年度报告全文"}], "not in the filing"),
    ([GOOD, GOOD], "duplicate"),
])
def test_a_correction_that_cannot_be_checked_is_refused(built, rows, problem):
    with pytest.raises(SystemExit, match=problem):
        _corrected(built, *rows)


def test_corrections_and_a_document_of_another_company_reach_the_tables(built, tmp_path, monkeypatch):
    path = tmp_path / "corrections.csv"
    pd.DataFrame([{**GOOD, "value": "3340403640.26", "printed": "3,340,403,640.26", "quote": f"{PRINTED} 3,340,403,640.26"}]
                 ).to_csv(path, index=False)
    monkeypatch.setattr(build, "CORRECTIONS", path)
    kept = {}
    monkeypatch.setattr(build, "save", lambda frame, *a, **k: kept.update(frame=frame, **k["extra"]))
    build.cmd_original(_args(built))
    row = kept["frame"].set_index("announcementId").loc[FY2017]
    assert row["net_profit_parent"] == 3_340_403_640.26 and kept["documents_of_another_company"] == []
    assert (kept["corrections_applied"], kept["corrections_sha256"]) == (1, build.hash_file(path))
    assert kept["pypdf_versions"] == {"not recorded": 9} and len(kept["reader_sha256"]) == 64
    # the same document, now seen to be another company's: no value, listed, and no correction of it
    monkeypatch.setattr(build.disclosures, "of_another_company",
                        lambda frame, codes: frame["announcementId"].eq(FY2017))
    with pytest.raises(SystemExit, match="another company"):
        build.cmd_original(_args(built))
    path.write_text(HEADER)
    build.cmd_original(_args(built))
    row = kept["frame"].set_index("announcementId").loc[FY2017]
    assert row["quality_status"] == "OTHER_COMPANY" and row[list(build.FIELDS)].isna().all()
    assert [d["announcementId"] for d in kept["documents_of_another_company"]] == [FY2017]


def test_every_notice_of_every_name_goes_into_a_store_of_its_own(tmp_path, monkeypatch):
    """Survivors and delisted names alike, only previews and flash results, only of the time asked for."""
    rows = [("1", "000001.SZ", "guidance", "", "2018-09-30"), ("2", "000001.SZ", "guidance", "", "2018-10-01"),
            ("3", "600001.SH", "guidance", "", "2020-01-20"), ("4", "600001.SH", "periodic", "", "2020-01-20"),
            ("5", "600002.SH", "guidance", "foreign", "2020-01-20"), ("6", None, "guidance", "", "2020-01-20"),
            ("7", "830001.BJ", "guidance", "", "2020-01-20"), ("8", "600002.SH", "guidance", "", "2025-08-30")]
    ann = pd.DataFrame(rows, columns=["announcementId", "symbol", "category", "doc_kind", "ann_date"])
    ann["ann_date"], ann["adjunctUrl"] = pd.to_datetime(ann["ann_date"]), "finalpage/" + ann["announcementId"] + ".PDF"
    (tmp_path / "v0").mkdir()
    ann.to_parquet(tmp_path / "v0" / "announcements.parquet")
    asked = {}
    monkeypatch.setattr(build, "guarded_fetch", lambda args, jobs, store: asked.update(jobs=jobs, store=store))
    monkeypatch.setattr(build, "load_master", lambda: pytest.fail("who was delisted must not matter"))
    build.cmd_fetch_notices(_args(tmp_path, every_notice=["2018-10-01", "2025-08-29"]))
    assert [job[0] for job in asked["jobs"]] == ["3", "2"]
    assert asked["store"] == tmp_path / "_raw" / "notices_all.sqlite"


LONG = "本公司及董事会全体成员保证信息披露的内容真实、准确、完整，没有虚假记载、误导性陈述或重大遗漏，敬请广大投资者注意投资风险。"


@pytest.fixture
def notice_store(tmp_path, monkeypatch):
    """Twelve notices of 2019 of twelve names, a second one of the first name, all stored; no vendor holds any."""
    text = LONG + "预计2018年度实现归属于上市公司股东的净利润为500万元至700万元。"
    rows = [(str(k), f"{k:06d}.SZ", "2019-01-21") for k in range(1, 13)] + [("13", "000001.SZ", "2019-02-20")]
    ann = pd.DataFrame(rows, columns=["announcementId", "symbol", "ann_date"]).assign(
        category="guidance", doc_kind="", title="2018年度业绩预告", adjunctUrl="u")
    ann["ann_date"] = pd.to_datetime(ann["ann_date"])
    root = tmp_path / "fundamentals"
    (root / "v0").mkdir(parents=True)
    (root / "_raw").mkdir()
    ann.to_parquet(root / "v0" / "announcements.parquet")
    monkeypatch.setattr(build, "NOTICE_CATALOGUE", build.hash_file(root / "v0" / "announcements.parquet"), raising=False)
    monkeypatch.setattr(build, "NOTICE_CUTS", "2019-01-31")
    pd.DataFrame({"symbol": ["000001.SZ"], "report_period": pd.Timestamp("2017-12-31"), "available_at": pd.Timestamp("2018-04-30"),
                  "net_profit_parent": 1e6}).to_parquet(root / "v0" / "first_reported_values.parquet")
    filing_store.open_store(root / "_raw" / "notices.sqlite").close()
    db = filing_store.open_store(root / "_raw" / "notices_all.sqlite")
    db.executemany("INSERT INTO filings (announcement_id, url, sha256, text_z, retrieved_at) VALUES (?, 'u', ?, ?, 't')",
                   [(aid, "sha" + aid, zlib.compress(text.encode())) for aid, *_ in rows])
    db.commit()
    db.close()
    monkeypatch.setattr(build, "DATA", tmp_path)
    monkeypatch.setattr(build, "load_sessions", lambda: pd.Series(pd.bdate_range("2018-01-01", "2020-12-31")))
    monkeypatch.setattr(build, "load_master", lambda: pd.DataFrame({"code": [s[:6] for _, s, _ in rows], "symbol": [s for _, s, _ in rows],
                                                                   "delisting_date": pd.NaT}).drop_duplicates())
    flash = {"SECURITY_CODE": "999999", "REPORT_DATE": "2018-12-31", "NOTICE_DATE": "2019-01-20", "PARENT_NETPROFIT": 1.0}
    monkeypatch.setattr(build, "read_events", lambda root, name: [flash])
    monkeypatch.setattr(build.fundamental_events, "eastmoney_guidance", lambda *a: pd.DataFrame(
        {"symbol": ["999999.SZ"], "report_period": pd.NaT, "ann_date": pd.NaT, "profit_lower": 1.0, "profit_upper": 1.0}))
    return root


def _notices(root: Path, **changes) -> Namespace:
    return _args(root, **{"every_notice": None, "cuts": None, **changes})


def _change(root: Path, statement: str) -> None:
    db = sqlite3.connect(root / "_raw" / "notices_all.sqlite")
    db.execute(statement)
    db.commit()
    db.close()


@pytest.mark.parametrize("damage, status", [("DELETE FROM filings WHERE announcement_id = '1'", "NOT_FETCHED"),
                                            ("UPDATE filings SET error = 'HTTP 503', text_z = NULL WHERE announcement_id = '1'", "FETCH_ERROR")])
def test_a_notice_that_is_not_stored_has_a_row_and_no_later_one_counts_as_the_first(notice_store, damage, status):
    _change(notice_store, damage)
    build.cmd_notice_values(_notices(notice_store, tag="rehearsal", allow_partial=True))
    table = pd.read_parquet(build.DATA / "earnings_events" / "rehearsal" / "earnings_notices.parquet").set_index("document_id")
    assert len(table) == 13 and table.loc["1", "quality_status"] == status and pd.notna(table.loc["1", "available_at"])
    assert table.loc["13", "notice_number"] == 2 and pd.isna(table.loc["1", "middle"])
    gates = json.loads((build.DATA / "earnings_events" / "rehearsal" / "gates.json").read_text())
    assert gates["stored_share"] == round(12 / 13, 4) and gates["G3"]["cuts"]["2019-01-31"]["differences"] == 0
    with pytest.raises(SystemExit, match="only 92.31%"):
        build.cmd_notice_values(_notices(notice_store))


def test_the_frozen_reader_is_the_one_in_the_tree():
    """A change of the reader needs a new freeze: a new entry here, in the command and in the draft registration."""
    assert build.reader_state()["reader"] == build.FROZEN_READER
    draft = (Path(build.__file__).parents[1] / "docs" / "research" / "preregistrations" / "EVENT_C33_preregistration.md").read_text()
    assert all(sha in draft for sha in build.FROZEN_READER.values())


def test_a_table_with_a_version_is_only_built_by_the_frozen_reader(notice_store, monkeypatch):
    monkeypatch.setitem(build.FROZEN_READER, "guidance_values.py", "0" * 64)
    with pytest.raises(SystemExit, match="not the frozen one"):
        build.cmd_notice_values(_notices(notice_store))
    with pytest.raises(SystemExit, match="not a version"):
        build.cmd_notice_values(_notices(notice_store, allow_partial=True))
    build.cmd_notice_values(_notices(notice_store, tag="rehearsal", allow_partial=True))
    made = json.loads((build.DATA / "earnings_events" / "rehearsal" / "earnings_notices.manifest.json").read_text())
    assert "read_with_a_reader_that_is_not_the_frozen_one" in made["warnings"] and made["extra"]["rehearsal"]
    assert made["extra"]["reader"] == build.reader_state()["reader"]


def test_a_reader_that_was_edited_names_no_commit(tmp_path, monkeypatch):
    git = lambda *command: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *command], cwd=tmp_path, check=True, capture_output=True)
    for name in build.FROZEN_READER:
        (tmp_path / name).write_text("one")
    git("init"), git("add", "."), git("commit", "-m", "one")
    monkeypatch.setattr(build.earnings_events, "__file__", str(tmp_path / "earnings_events.py"))
    assert len(build.reader_state()["reader_commit"]) == 40
    (tmp_path / "guidance_values.py").write_text("two")
    assert build.reader_state()["reader_commit"] == "not committed"


@pytest.fixture
def table_v1(notice_store, monkeypatch):
    monkeypatch.setattr(build, "SAMPLE_SIZE", 6)
    build.cmd_notice_values(_notices(notice_store))
    return build.DATA / "earnings_events" / "v1" / "earnings_notices.parquet"


def test_the_readers_get_a_folder_with_the_texts_and_nothing_else(notice_store, table_v1):
    build.cmd_notice_sample(_notices(notice_store))
    folder = build.DATA / "earnings_events" / "v1_for_readers"
    assert [f.name for f in folder.iterdir()] == ["sample.jsonl"]
    given = [json.loads(line) for line in (folder / "sample.jsonl").read_text().splitlines()]
    assert len(given) == 6 and set(given[0]) == {"number", "document_id", "document_url", "symbol", "ann_date", "title", "text"}
    key = json.loads((table_v1.parent / "sample_key.manifest.json").read_text())["extra"]
    assert key["table_sha256"] == build.hash_file(table_v1) and key["reader"] == build.FROZEN_READER
    assert key["readers_file_sha256"] == build.hash_file(folder / "sample.jsonl")
    with pytest.raises(SystemExit, match="drawn once"):
        build.cmd_notice_sample(_notices(notice_store))


def test_no_sample_from_a_table_that_changed_or_from_another_reader(notice_store, table_v1, monkeypatch):
    with monkeypatch.context() as m:
        m.setitem(build.FROZEN_READER, "guidance_values.py", "0" * 64)
        with pytest.raises(SystemExit, match="not read by the frozen reader"):
            build.cmd_notice_sample(_notices(notice_store))
    _change(notice_store, "UPDATE filings SET sha256 = 'another'")
    with pytest.raises(SystemExit, match="no longer holds the documents"):
        build.cmd_notice_sample(_notices(notice_store))
    pd.read_parquet(table_v1).assign(lower=0.0).to_parquet(table_v1)
    with pytest.raises(SystemExit, match="not the table its manifest describes"):
        build.cmd_notice_sample(_notices(notice_store))
    assert not (build.DATA / "earnings_events" / "v1_for_readers").exists()


@pytest.mark.parametrize("allowed", [False, True])
def test_a_table_with_look_ahead_is_not_written(notice_store, monkeypatch, allowed):
    monkeypatch.setattr(build.earnings_events, "next_session", lambda days, sessions: pd.to_datetime(days))
    with pytest.raises(SystemExit, match="look-ahead.*'available_not_after_announcement': 13"):
        build.cmd_notice_values(_notices(notice_store, tag="rehearsal" if allowed else "v1", allow_partial=allowed))
    assert not (build.DATA / "earnings_events").exists()


def test_a_table_that_changes_when_rebuilt_at_a_cut_is_not_written(notice_store, monkeypatch):
    whole = build.earnings_events.notice_table
    monkeypatch.setattr(build.earnings_events, "notice_table",
                        lambda listed, *rest: whole(listed, *rest).assign(prior_profit=float(len(listed))))
    with pytest.raises(SystemExit, match="look-ahead"):
        build.cmd_notice_values(_notices(notice_store))
    assert not (build.DATA / "earnings_events").exists()


@pytest.mark.parametrize("cuts", ["1990-01-01", "2030-01-01", "2019-01-31,2030-01-01"])
@pytest.mark.parametrize("tag", ["v1", "rehearsal"])
def test_a_cut_that_checks_nothing_does_not_pass_a_table(notice_store, monkeypatch, tag, cuts):
    whole = build.earnings_events.notice_table
    monkeypatch.setattr(build.earnings_events, "notice_table", lambda listed, *rest: whole(listed, *rest).assign(
        prior_profit=float(len(listed) if "," not in cuts else 0)))
    with pytest.raises(SystemExit, match="no --cuts" if tag == "v1" else "checks nothing"):
        build.cmd_notice_values(_notices(notice_store, tag=tag, allow_partial=tag != "v1", cuts=cuts))
    with monkeypatch.context() as m, pytest.raises(SystemExit, match="checks nothing"):
        m.setattr(build, "NOTICE_CUTS", cuts)
        build.cmd_notice_values(_notices(notice_store))
    assert not (build.DATA / "earnings_events").exists()


def test_no_sample_from_another_catalogue(notice_store, table_v1, monkeypatch):
    monkeypatch.setattr(build, "NOTICE_CATALOGUE", "0" * 64, raising=False)
    with pytest.raises(SystemExit, match="another catalogue"):
        build.cmd_notice_sample(_notices(notice_store))
    assert not (table_v1.parent / "sample_key.parquet").exists()


def test_the_sample_is_drawn_from_the_first_whole_table_and_never_again(notice_store, table_v1, monkeypatch):
    made = json.loads(table_v1.with_suffix(".manifest.json").read_text())["extra"]
    assert [made["from"], made["to"]] == list(build.NOTICE_WINDOW)
    assert made["command_sha256"] == build.hash_file(Path(build.__file__))
    build.cmd_notice_values(_notices(notice_store, tag="v2", every_notice=["2019-01-01", "2019-12-31"]))
    with pytest.raises(SystemExit, match="from table v1"):
        build.cmd_notice_sample(_notices(notice_store, tag="v2"))
    with monkeypatch.context() as m:
        m.setattr(build, "NOTICE_WINDOW", ("2012-01-01", "2026-12-26"))
        with pytest.raises(SystemExit, match="from table v1"):
            build.cmd_notice_sample(_notices(notice_store))
    (build.DATA / "earnings_events" / "v0_for_readers").mkdir()
    with pytest.raises(SystemExit, match="drawn once"):
        build.cmd_notice_sample(_notices(notice_store))


def test_no_sample_from_a_rehearsal_in_any_way(notice_store):
    build.cmd_notice_values(_notices(notice_store, tag="rehearsal", allow_partial=True))
    for allowed in (False, True):
        with pytest.raises(SystemExit, match="not from a rehearsal"):
            build.cmd_notice_sample(_notices(notice_store, tag="rehearsal", allow_partial=allowed))
