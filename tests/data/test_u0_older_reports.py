"""The list of the older reports, and that their download keeps to its own store, its pace and the marker of a refusal."""
from __future__ import annotations

import argparse
import json
import zlib
from datetime import time

import pandas as pd
import pytest

from quantagent.data.ashare.http import HOST_MIN_INTERVAL
from scripts import u0_company_items as company_items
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


def _text(n: int, revenue: str = "") -> str:
    def row(label: str, now: float, before: float, printed: str = "") -> str:
        return f"{label} {printed or f'{now:,.2f}'} {before:,.2f} {(now / before - 1) * 100:.2f}"

    return "\n".join([f"公司 {n:06d} 年度报告摘要", "§3 会计数据和财务指标摘要", "3.1 主要会计数据", "单位：元", "2011年 2010年 本年比上年增减(%)",
                      row("营业收入", 1000111.10 + n * 1000, 900111.10, revenue), row("归属于上市公司股东的净利润", 100222.20 + n * 1000, 90222.20),
                      row("经营活动产生的现金流量净额", 200333.30 + n * 1000, 80333.30), "2011年末 2010年末 本年末比上年末增减(%)",
                      row("资产总额", 30444444.40 + n * 1e6, 20444444.40), row("归属于上市公司股东的所有者权益", 10555555.50 + n * 1e6, 9555555.50),
                      f"股份总数 {10 + n},000,000", ""])


@pytest.fixture
def small(tmp_path, monkeypatch):
    """Twenty-four annual reports of 2011, one of them not stored, one with a revenue that was not read, and the tables around them."""
    names, end = [f"{n:06d}.SZ" for n in range(1, 25)], pd.Timestamp("2011-12-31")
    f = pd.DataFrame({"symbol": names, "report_period": end, "report_type": "annual", "ann_date": pd.Timestamp("2012-03-01"), "available_at": pd.Timestamp("2012-03-02"),
                      "announcementId": [str(6 * 10 ** 7 + n) for n in range(1, 25)], "document_url": "x", "first_doc_is_revised": False, "corrected_version": [False] * 23 + [True]})
    folder, version = tmp_path / older.FOLDER, tmp_path / older.build.VERSION
    for d in (folder, version, tmp_path / "vintage_audit", tmp_path / "_raw", tmp_path / "pit/share_capital"):
        d.mkdir(parents=True)
    f.to_parquet(folder / "reports.parquet")
    db = older.filing_store.open_store(tmp_path / older.STORE)
    for n, a in enumerate(f["announcementId"], 1):
        if n != 3:
            db.execute("INSERT INTO filings (announcement_id, sha256, bytes, pages, text_z, parsed, retrieved_at) VALUES (?, ?, 1, 1, ?, '{}', '2099-01-01T08:06:00+09:00')",
                       (a, "a" * 64, zlib.compress(_text(n, "见附注" if n == 5 else "").encode())))
    db.commit()
    db.close()
    n = pd.Series(range(1, 25), dtype=float)
    keys = {"symbol": names, "report_period": end}
    pd.DataFrame({**keys, "revenue": 1000111.10 + n * 1000, "total_revenue": 7.0, "net_profit_parent": 100222.20 + n * 1000}).to_parquet(version / "vendor_income_latest_vintage.parquet")
    pd.DataFrame({**keys, "total_assets": 30444444.40 + n * 1e6, "equity_parent": 10555555.50 + n * 1e6}).to_parquet(version / "vendor_balance_latest_vintage.parquet")
    pd.DataFrame({**keys, "operating_cash_flow": (200333.30 + n * 1000).where(n != 7)}).to_parquet(version / "vendor_cashflow_latest_vintage.parquet")
    pd.DataFrame({"secCode": f["symbol"].str[:6], "symbol": f["symbol"]}).to_parquet(version / "announcements.parquet")
    (tmp_path / "vintage_audit/dev_ids.json").write_text(json.dumps([{"id": f["announcementId"][0]}]))
    f.loc[[1], ["announcementId"]].to_parquet(tmp_path / "vintage_audit/sample.parquet")
    pd.DataFrame({"symbol": names, "effective_date": end, "available_at": end, "notice_date": end, "total_shares": 1e7 + n * 1e6, "quality_status": "OK"}).to_parquet(
        tmp_path / "pit/share_capital/share_capital.parquet")
    for name, value in {"LISTED": (24, older.build.hash_file(folder / "reports.parquet")), "SAMPLE": tmp_path / "sample.csv", "TRIAL": 1}.items():
        monkeypatch.setattr(older, name, value)
    monkeypatch.setattr(older.build, "DATA", tmp_path)
    monkeypatch.setattr(older.build, "code_state", lambda: {"commit": "c"})
    monkeypatch.setattr(older.build, "load_master", lambda: pd.DataFrame({"symbol": names, "delisting_date": pd.NaT}))
    monkeypatch.setattr(older.build.filing_store, "ProcessPoolExecutor", _Here)
    monkeypatch.setattr(older.build, "ProcessPoolExecutor", _Here)
    for name in ("CONTROLS", "MORE"):
        monkeypatch.setattr(older.check, name, 5)
    return tmp_path


class _Here:
    """An executor without a process of its own."""
    def __init__(self, *_): pass
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def map(self, job, items, chunksize=1): return map(job, items)


def _filled(sheet, path, change=()) -> object:
    """The sheet as a reader fills it in from the texts; ``change``: {row_id: printed}."""
    rows = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    label = {older.check.NAMES[k]: v for k, v in (("revenue", "营业收入"), ("net_profit_parent", "归属于上市公司股东的净利润"), ("operating_cash_flow", "经营活动产生的现金流量净额"),
                                                 ("total_assets", "资产总额"), ("equity_parent", "归属于上市公司股东的所有者权益"), ("shares", "股份总数"))}
    for i, r in rows.iterrows():
        line, = [x for x in (sheet.parent / "texts" / r["file"]).read_text(encoding="utf-8").splitlines() if x.startswith(label[r["item"]])]
        figure = dict(change).get(r["row_id"], line.split()[1])
        rows.loc[i, ["printed", "unit", "page"]] = ["none" if figure == "见附注" else figure, "股" if r["item"] == older.check.NAMES["shares"] else "元", "1"]
    rows.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_the_check_from_the_draw_to_the_verdict(small, monkeypatch, capsys):
    args = argparse.Namespace(root=small, missing=0, answers=None, third=None, more=None)
    for command in (older.cmd_read, older.cmd_draw):
        with pytest.raises(SystemExit, match="1 documents are not stored"):
            command(args)
    args.missing = 1
    older.cmd_read(args)
    assert len(pd.read_parquet(small / older.FOLDER / "readings.parquet")) == 22
    assert pd.read_parquet(small / older.FOLDER / "readings_of_corrected_versions.parquet")["quality_status"].tolist() == ["NOT_CHECKED"]
    older.cmd_cross(args)
    cross = json.loads((small / older.FOLDER / "cross.json").read_text())
    assert cross["unread_largest_groups"] == [["no row with the name", "revenue", "annual", "SZ", 1]] and cross["read_share"]["revenue"] == {"2011": round(21 / 22, 5)}
    before = older.filing_store.open_store(small / "other/_raw/filings.sqlite")
    before.execute("INSERT INTO filings (announcement_id) VALUES ('60000001'), ('60000008')")               # the first is one of those the reader was made with
    before.commit()
    with pytest.raises(SystemExit, match="read before.*60000008"):
        older.cmd_draw(args)
    before.execute("DELETE FROM filings WHERE announcement_id = '60000008'")
    before.commit()
    before.close()
    older.cmd_draw(args)
    said = json.loads(older.SAMPLE.with_suffix(".json").read_text())
    assert said["other_stores_with_a_text_of_the_population"] == {"other/_raw/filings.sqlite": 0} and said["not_stored"] in ([], ["60000003"])
    with pytest.raises(SystemExit, match="drawn once"):
        older.cmd_draw(args)
    with pytest.raises(SystemExit, match="not the committed one"):
        older.cmd_sheet(args)
    monkeypatch.setattr(older, "SAMPLE_SHA256", older.build.hash_file(older.SAMPLE))
    made = small / older.FOLDER / "rests.manifest.json"
    right = made.read_text()
    made.write_text(right.replace('"filing_values.py": "', '"filing_values.py": "0'))
    with pytest.raises(SystemExit, match="rests and the draw are not of the same reader"):
        older.cmd_sheet(args)
    made.write_text(right)
    older.cmd_sheet(args)
    folder = small / older.FOLDER / "check"
    seen = older.seen_before(small, older.fixed_list(small))
    ids = pd.read_csv(older.SAMPLE, dtype=str)["announcementId"]
    assert not set(ids) & seen and len(ids) == 23 - len(seen - {"60000024"})
    key, sheet = pd.read_parquet(folder / "key/key.parquet"), folder / "for_readers/sheet.csv"
    asked = key[~key["control"] & key["field"].ne("shares")]
    expected = {("60000005", "revenue"), ("60000007", "operating_cash_flow")}
    assert set(zip(asked["announcementId"], asked["field"])) == {x for x in expected if x[0] in set(ids)}
    assert {p.name for p in (folder / "for_readers").iterdir()} == {"sheet.csv", "rules.txt", "texts"}
    share, = key.loc[key["field"].eq("shares"), "row_id"].iloc[:1]
    args.answers = [_filled(sheet, small / "a.csv"), _filled(sheet, small / "b.csv", {share: "1"})]
    with pytest.raises(SystemExit, match="differ in 1 rows"):
        older.cmd_judge(args)
    third = pd.read_csv(folder / "for_readers/third_sheet.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(third) == ["row_id", "file", "item", "printed", "unit", "page", "note"] and third["row_id"].tolist() == [share] and third[["printed", "unit", "page", "note"]].eq("").all().all()
    args.third = _filled(folder / "for_readers/third_sheet.csv", small / "c.csv")
    capsys.readouterr()
    older.cmd_judge(args)
    found = json.loads((folder / "judgement.json").read_text())
    year = found["years"]["2011"]
    assert found["status"] == "JUDGED" and found["shares_at_the_end_of_2011"]["passed"] and year["right"] == 1 and found["wrong"] == []
    assert year["figures"] == 5 * len(ids) - ("60000005" in set(ids)) and year["read"] == pytest.approx(1 - 5 * ("60000003" in set(ids)) / year["figures"], abs=1e-5)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        older.cmd_judge(args)
    args.answers[1] = args.answers[0]
    with pytest.raises(SystemExit, match="a file of its own"):
        older.cmd_judge(args)


def test_an_error_in_a_control_asks_for_more_of_them(small, monkeypatch, capsys):
    args = argparse.Namespace(root=small, missing=1, answers=None, third=None, more=None)
    older.cmd_read(args)
    older.cmd_draw(args)
    monkeypatch.setattr(older, "SAMPLE_SHA256", older.build.hash_file(older.SAMPLE))
    older.cmd_sheet(args)
    folder = small / older.FOLDER / "check"
    key, sheet = pd.read_parquet(folder / "key/key.parquet"), folder / "for_readers/sheet.csv"
    other = {key.loc[key["control"], "row_id"].iloc[0]: "55"}
    args.answers = [_filled(sheet, small / "a.csv", other), _filled(sheet, small / "b.csv", other)]
    args.answers[1].write_text(args.answers[1].read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig")
    older.cmd_judge(args)
    assert not (folder / "judgement.json").exists() and len(pd.read_csv(folder / "for_readers/more_sheet.csv")) == 5
    args.more = [_filled(folder / "for_readers/more_sheet.csv", small / "d.csv"), _filled(folder / "for_readers/more_sheet.csv", small / "e.csv")]
    args.more[1].write_text(args.more[1].read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig")
    older.cmd_judge(args)
    found = json.loads((folder / "judgement.json").read_text())
    assert found["error_rate_of_equal_figures"] == 0.1 and not found["years"]["2011"]["passed"]


def test_only_the_years_that_passed_come_to_the_items():
    ends = pd.to_datetime(["2009-12-31", "2010-06-30", "2010-12-31", "2011-03-31"])
    readings = pd.DataFrame({"announcementId": list("abcd"), "symbol": "x", "report_period": ends, "revenue": [1.0, 2, 3, 4]})
    rests = pd.DataFrame({"announcementId": ["c", "d"], "field": "revenue", "printed": [3.0, 4], "value": [3.5, 4.5]})
    verdict = {"status": "JUDGED", "years": {"2009": {"passed": True}, "2010": {"passed": False}, "2011": {"passed": True}}}
    found = company_items.older_readings(readings, rests, verdict)
    assert found["announcementId"].tolist() == ["a", "d"] and found["revenue"].tolist() == [1.0, 4.5]
    with pytest.raises(ValueError, match="not judged"):
        company_items.older_readings(readings, rests, verdict | {"status": "READ AGAIN"})
    with pytest.raises(ValueError, match="in the time of the others"):
        company_items.older_readings(readings.assign(report_period=pd.Timestamp("2013-12-31")), rests, verdict)


def test_the_readings_against_each_other():
    ends = pd.to_datetime(["2010-12-31", "2011-03-31", "2011-06-30", "2011-09-30", "2011-12-31"])
    f = pd.DataFrame({"announcementId": list("abcde"), "symbol": "600001.SH", "report_period": ends, "report_type": ["annual", "q1", "semiannual", "q3", "annual"], "quality_status": "OK",
                      "revenue": [100.0, 30, 25, 90, 120], "net_profit_parent": 1.0, "operating_cash_flow": 1.0, "total_assets": [1000.0, 1100, 1200, 12.0, 1300], "equity_parent": 500.0})

    def cells(now, *others):
        return {"blind": now, "values": [now, *others], "decimals": [0] * (1 + len(others)), "unit": 1.0}

    parsed = [("a", {}, False), ("b", {"total_assets": cells(1100.0, 1000.0)}, True), ("d", {"total_assets": cells(12.0, 900.0), "revenue": {**cells(90.0, 1.0), "blind": None}}, True),
              ("e", {"total_assets": cells(1300.0, 1010.0, 1000.0), "revenue": cells(120.0, 150.0), "equity_parent": {**cells(1.0), "blind": None}}, True)]
    out = older.cross_checks(f, parsed)
    assert out["last_year_printed_again"] == {"revenue": {"2011": [0.0, 1]}, "total_assets": {"2011": [round(2 / 3, 5), 3]}}
    assert out["sales_year_to_date_fall"] == [1, 3] and out["balances_more_than_three_times"] == {"total_assets": [2, 4], "equity_parent": [0, 4]}
    reasons = {(why, field): n for why, field, _, _, n in out["unread_largest_groups"]}
    assert reasons[("no text in the document", "revenue")] == 1 and reasons[("columns not certain", "revenue")] == 1 and reasons[("one figure or none in the row", "equity_parent")] == 1
    assert reasons[("no row with the name", "revenue")] == 1


def test_the_reader_of_a_place_is_replaced_twice_at_most(small, monkeypatch, capsys):
    args = argparse.Namespace(root=small, missing=1, answers=None, third=None, more=None)
    older.cmd_read(args)
    older.cmd_draw(args)
    monkeypatch.setattr(older, "SAMPLE_SHA256", older.build.hash_file(older.SAMPLE))
    monkeypatch.setattr(older.check, "WRONG_ALLOWED", 0)
    older.cmd_sheet(args)
    folder = small / older.FOLDER / "check"
    key, sheet = pd.read_parquet(folder / "key/key.parquet"), folder / "for_readers/sheet.csv"
    row, good = key.loc[key["control"], "row_id"].iloc[0], _filled(sheet, small / "good.csv")
    for n in range(3):
        assert not (folder / "judgement.json").exists()
        args.answers, args.third = [good, _filled(sheet, small / f"bad{n}.csv", {row: str(55 + n)})], None
        if n == 0:
            with pytest.raises(SystemExit, match="differ in 1 rows"):
                older.cmd_judge(args)
        args.third = _another(_filled(folder / "for_readers/third_sheet.csv", small / "third.csv"), f"third{n}.csv")          # who decides between other two answers anew
        older.cmd_judge(args)
        if n == 0:
            with pytest.raises(SystemExit, match="are void"):
                older.cmd_judge(args)
    found = json.loads((folder / "judgement.json").read_text())
    assert found["status"] == "NOT FINISHED" and not any(y["passed"] for y in found["years"].values()) and [v["place"] for v in found["void_answers"]] == [2, 2, 2]


def test_a_second_sheet_for_a_third_reader_does_not_replace_the_first(small):
    key = pd.DataFrame({"row_id": ["r1", "r2"], "announcementId": ["a", "b"], "name": ["revenue", "total_assets"]})
    one = older.write_sheet(small, "third_sheet", key, {"a": "x", "b": "y"})
    two = older.write_sheet(small, "third_sheet", key.tail(1), {"a": "x", "b": "y"})
    assert (one.name, two.name) == ("third_sheet.csv", "third_sheet_2.csv") and len(pd.read_csv(one)) == 2
    with pytest.raises(SystemExit, match="third_sheet_2.csv is there already"):
        older.write_sheet(small, "third_sheet", key.tail(1), {"b": "y"})


def test_a_reader_changed_after_the_first_older_text_draws_nothing(small):
    db = older.filing_store.open_store(small / older.STORE)
    db.execute("UPDATE filings SET retrieved_at = '2020-01-01T00:00:00+00:00' WHERE announcement_id = '60000009'")
    db.commit()
    db.close()
    older.cmd_read(argparse.Namespace(root=small, missing=1))
    with pytest.raises(SystemExit, match="the first text of 2020-01-01"):
        older.cmd_draw(argparse.Namespace(root=small, missing=1))


def _sheets(small, monkeypatch, capsys):
    args = argparse.Namespace(root=small, missing=1, answers=None, third=None, more=None)
    older.cmd_read(args)
    older.cmd_draw(args)
    monkeypatch.setattr(older, "SAMPLE_SHA256", older.build.hash_file(older.SAMPLE))
    older.cmd_sheet(args)
    folder = small / older.FOLDER / "check"
    return args, folder, pd.read_parquet(folder / "key/key.parquet"), folder / "for_readers/sheet.csv"


def _another(path, name: str):
    """The same answers in a file of its own."""
    copy = path.with_name(name)
    copy.write_text(path.read_text(encoding="utf-8-sig") + "\n" * (sum(map(ord, name)) % 50 + 1), encoding="utf-8-sig")
    return copy


def test_answers_stand_once_they_are_given(small, monkeypatch, capsys):
    """After 400 more controls were asked for, nobody corrects the first answers, nor leaves the further ones out."""
    args, folder, key, sheet = _sheets(small, monkeypatch, capsys)
    wrong = {key.loc[key["control"], "row_id"].iloc[0]: "55"}
    first = _filled(sheet, small / "a.csv", wrong)
    second, right = _another(first, "b.csv"), _filled(sheet, small / "right.csv")
    args.more = [_another(first, "x.csv"), _another(first, "yy.csv")]
    args.answers = [first, second]
    with pytest.raises(SystemExit, match="when, and as soon as"):
        older.cmd_judge(args)                                                       # there is no sheet of further controls yet
    args.more = None
    older.cmd_judge(args)
    assert (folder / "for_readers/more_sheet.csv").exists()
    with pytest.raises(SystemExit, match="as soon as, their sheet is there"):
        older.cmd_judge(args)
    more = folder / "for_readers/more_sheet.csv"
    row = pd.read_csv(more, dtype=str, encoding="utf-8-sig")["row_id"].iloc[0]
    args.more = [_filled(more, small / "d.csv"), _filled(more, small / "e.csv", {row: "66"})]
    for answers in ([right, _another(right, "right2.csv")], [first, right], [second, first]):
        args.answers = answers
        with pytest.raises(SystemExit, match="has answered already"):
            older.cmd_judge(args)
    args.answers = [first, second]
    with pytest.raises(SystemExit, match="differ in 1 rows"):
        older.cmd_judge(args)
    pair, third = args.more, folder / "for_readers/more_third_sheet.csv"
    args.more = [*pair, _filled(third, small / "f.csv")]
    older.cmd_judge(args)
    (folder / "judgement.json").unlink()
    args.more = [*pair, _filled(third, small / "f2.csv", {row: "66"})]
    with pytest.raises(SystemExit, match="reader 3 of more_sheet.csv has answered already"):
        older.cmd_judge(args)
    args.more = [pair[0], _another(pair[0], "e2.csv")]                    # the second of the further controls after he saw that he differs
    with pytest.raises(SystemExit, match="reader 2 of more_sheet.csv has answered already"):
        older.cmd_judge(args)
    assert not (folder / "judgement.json").exists()


def test_the_third_answers_once_too(small, monkeypatch, capsys):
    args, folder, key, sheet = _sheets(small, monkeypatch, capsys)
    share = key.loc[key["field"].eq("shares"), "row_id"].iloc[0]
    args.answers = [_filled(sheet, small / "a.csv"), _filled(sheet, small / "b.csv", {share: "1"})]
    with pytest.raises(SystemExit, match="differ in 1 rows"):
        older.cmd_judge(args)
    args.third = _filled(folder / "for_readers/third_sheet.csv", small / "c.csv", {share: "1"})
    older.cmd_judge(args)
    told = json.loads((folder / "judgement.json").read_text())
    assert [(k["sheet"], k["place"]) for k in told["answers"]] == [("sheet", 1), ("sheet", 2), ("sheet", 3)] and {k["sha256"] for k in told["answers"]} == set(told["answers_sha256"].values())
    args.third = _filled(folder / "for_readers/third_sheet.csv", small / "c2.csv")
    with pytest.raises(SystemExit, match="reader 3 of sheet.csv has answered already"):
        older.cmd_judge(args)


@pytest.mark.parametrize("name", ["figures", "key", "more"])
def test_a_changed_key_judges_nothing(small, monkeypatch, capsys, name):
    args, folder, key, sheet = _sheets(small, monkeypatch, capsys)
    one = _filled(sheet, small / "a.csv")
    args.answers, path = [one, _another(one, "b.csv")], folder / f"key/{name}.parquet"
    pd.read_parquet(path).assign(vendor=1.0).to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="the key or the sheet is not the one"):
        older.cmd_judge(args)


def test_the_sheet_is_written_once_and_by_the_reader_of_the_draw(small, monkeypatch, capsys):
    args, folder, *_ = _sheets(small, monkeypatch, capsys)
    with pytest.raises(SystemExit, match="refusing to write into"):
        older.cmd_sheet(args)
    folder.rename(small / "elsewhere")
    now = older.reader()
    monkeypatch.setattr(older, "reader", lambda: now | {"reader_sha256": {k: "0" for k in now["reader_sha256"]}})
    with pytest.raises(SystemExit, match="not of the same reader"):
        older.cmd_sheet(args)
    assert not folder.exists()


def test_the_documents_read_before_the_rules_are_not_drawn(small):
    f = older.fixed_list(small)
    trial = f.sample(older.TRIAL, random_state=1)["announcementId"].item()
    assert older.seen_before(small, f) == {"60000001", "60000002", trial}
    sample, _ = older.drawn(small)
    assert set(sample["announcementId"]) == set(f.loc[~f["corrected_version"], "announcementId"]) - {"60000001", "60000002", trial}


def test_rows_in_the_wrong_form_go_back_to_the_same_reader_once(small, monkeypatch, capsys):
    args, folder, key, sheet = _sheets(small, monkeypatch, capsys)
    right = _filled(sheet, small / "right.csv")
    rows = pd.read_csv(right, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    asked = key.index[key["ours"].notna() & ~key["control"]].append(key.index[key["control"]][:1]).sort_values()
    rows.loc[asked, "unit"] = "圆"
    rows.to_csv(small / "a.csv", index=False, encoding="utf-8-sig")
    args.answers = [small / "a.csv", right]
    for _ in range(2):
        with pytest.raises(SystemExit) as stopped:
            older.cmd_judge(args)
        assert str([int(n) + 2 for n in asked]) in str(stopped.value) and "圆" not in str(stopped.value) and "reader 1 of sheet.csv" in str(stopped.value)
    form, = folder.glob("for_readers/again_sheet_1_*.csv")
    empty = pd.read_csv(form, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert empty["row_id"].tolist() == key.loc[asked, "row_id"].tolist() and empty[["printed", "unit", "page", "note"]].eq("").all().all()
    rows.loc[asked, "printed"] = "1.00"
    rows.to_csv(small / "a.csv", index=False, encoding="utf-8-sig")                                         # nor may he change the others
    with pytest.raises(SystemExit, match="reader 1 of sheet.csv has answered already"):
        older.cmd_judge(args)
    rows = pd.read_csv(right, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows.loc[asked, "unit"] = "圆"
    rows.to_csv(small / "a.csv", index=False, encoding="utf-8-sig")
    _filled(form, small / "a.again.csv")
    older.cmd_judge(args)
    told = json.loads((folder / "judgement.json").read_text())
    assert told["status"] == "JUDGED" and [(k["rows_written_again"], k["still_not_in_the_form"]) for k in told["answers"]] == [(len(asked), 0), (0, 0)]
    assert told["answers"][0]["written_again"] == older.build.hash_file(small / "a.again.csv")
    (folder / "judgement.json").unlink()
    (small / "a.again.csv").write_text((small / "a.again.csv").read_text(encoding="utf-8-sig") + "\n", encoding="utf-8-sig")
    with pytest.raises(SystemExit, match="written these rows again already"):
        older.cmd_judge(args)


def test_what_is_still_in_the_wrong_form_is_unreadable(small, monkeypatch, capsys):
    args, folder, key, sheet = _sheets(small, monkeypatch, capsys)
    asked = key.index[key["ours"].isna() & key["field"].ne("shares")]
    for name in "ab":
        rows = pd.read_csv(_filled(sheet, small / f"{name}.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        rows.loc[asked, "printed"], rows.loc[asked, "note"] = "", name
        rows.to_csv(small / f"{name}.csv", index=False, encoding="utf-8-sig")
        rows.loc[asked].to_csv(small / f"{name}.again.csv", index=False, encoding="utf-8-sig")
    args.answers = [small / "a.csv", small / "b.csv"]
    older.cmd_judge(args)
    told = json.loads((folder / "judgement.json").read_text())
    assert told["not_printed"] == 0 and [k["still_not_in_the_form"] for k in told["answers"]] == [len(asked)] * 2 and told["unreadable_by_year_and_reader"] == {"2011": [len(asked), len(asked), 0]}
