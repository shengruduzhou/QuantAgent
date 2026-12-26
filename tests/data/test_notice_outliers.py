"""The outliers of the notice table: who confirms them, what the readers get, and what is corrected. Made-up notices only."""
from __future__ import annotations

import json
import sqlite3
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import notice_corrections
from quantagent.data.ashare.earnings_events import COLUMNS
from quantagent.data.manifest import hash_file
from scripts import u0_notice_outliers as outliers
from scripts import u0_notice_reading as reading

NONE, DIM = reading.ABSENT, reading.UNCLEAR


def notice(number: int, symbol="000001.SZ", day="2020-01-20", kind="preview", period="2019-12-31", **more) -> dict:
    amount = number * 1e4
    return dict.fromkeys(COLUMNS) | {
        "symbol": symbol, "kind": kind, "report_period": pd.Timestamp(period), "says_revision": False, "is_first": True, "is_revision": False, "notice_number": 1,
        "earlier_unclear": 0, "ann_date": pd.Timestamp(day), "available_at": pd.Timestamp(day) + pd.Timedelta(days=1), "lower": amount, "upper": amount, "middle": amount,
        "basis": "amount", "quality_status": "OK", "title": "业绩预告", "document_id": str(number), "document_url": f"{number}.PDF", "sha256": f"sha{number}",
        "retrieved_at": "2026-12-27", "source": "cninfo"} | more


def frame(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=COLUMNS)
    figures = ["lower", "upper", "middle", "growth_lower", "growth_upper", "prior_profit"]
    return out.astype(dict.fromkeys(figures, float))


REPORTED = pd.DataFrame({"symbol": ["000001.SZ", "000001.SZ"], "report_period": pd.to_datetime(["2018-12-31", "2018-12-31"]),
                         "available_at": pd.to_datetime(["2019-04-01", "2020-04-01"]), "net_profit_parent": [1e8, 9e8]})


@pytest.mark.parametrize("row, by", [
    (dict(lower=1e8, upper=2e8, vendor_value=1.5e8), "vendor"), (dict(lower=1e8, upper=2e8, vendor_value=1.5014e8), "vendor"), (dict(lower=1e8, upper=2e8, vendor_value=1.503e8), ""),
    (dict(lower=1.3e8, upper=1.6e8, growth_lower=.3, growth_upper=.6), "growth"), (dict(lower=1.3e8, upper=1.6e8, growth_lower=.6, growth_upper=.3), "growth"),
    (dict(lower=1.3e8, upper=1.8e8, growth_lower=.3, growth_upper=.6), ""), (dict(lower=1.3e8, upper=1.6e8, growth_lower=.3, growth_upper=.6, basis="growth"), ""),
    # the notice's own figure of last year (13 instead of 1) would make amount and growth fit: it does not count
    (dict(lower=1.69e9, upper=2.08e9, growth_lower=.3, growth_upper=.6, prior_profit=1.3e9), ""),
    (dict(lower=1.3e8, upper=1.6e8, growth_lower=.3, growth_upper=.6, ann_date=pd.Timestamp("2019-03-31")), ""),   # not published yet
    (dict(lower=1.5e8, upper=None, growth_lower=.5), "growth"), (dict(lower=1e8, upper=2e8), "")])
def test_only_a_figure_from_elsewhere_confirms_a_reading(row, by):
    rows = frame([notice(1, **{key: value for key, value in row.items() if key != "vendor_value"})]).assign(vendor_value=row.get("vendor_value", np.nan))
    assert outliers.confirmed(rows, REPORTED).tolist() == [by]


def part(lower=NONE, upper=NONE, kind="preview", end="2019-12-31", prior=NONE, low=NONE, high=NONE, of="none") -> dict:
    return {"kind": kind, "period_end": end, "lower": lower, "upper": upper, "change_lower": low, "change_upper": high, "change_of": of, "prior": prior, "prior_adjusted": NONE,
            "quote": f"预计{lower}"}


def settled(*parts: dict) -> dict:
    one = reading.parts_of({"number": 1, "parts": list(parts)}) if parts else {}
    return reading.settle(one, one, None)


@pytest.mark.parametrize("parts, changes", [
    ([part("5,000万元", "6,000万元")], {"lower": 5e7, "upper": 6e7}),
    ([part("4,000.4万元", "6,000万元")], {"lower": 40004000.0, "upper": 6e7}),
    ([part("4,000万元")], {"upper": np.nan}), ([part("4,000万元", DIM)], {"upper": np.nan}),
    ([part("4,000万元", "8,000万元", end="2019-09-30")], {"report_period": pd.Timestamp("2019-09-30"), "prior_profit": np.nan}),
    ([part("4,000万元", "8,000万元", kind="flash", prior="1万元")], {"kind": "flash", "prior_profit": 1e4}),
    ([part(kind="neither", end="")], {"kind": "other", "report_period": pd.NaT, "lower": np.nan, "upper": np.nan, "prior_profit": np.nan}),
    # two other periods: nobody can say which of them the row would have to be
    ([part("1万元", "1万元", end="2019-09-30"), part("1万元", "1万元", end="2019-06-30")], {"report_period": pd.NaT, "lower": np.nan, "upper": np.nan, "prior_profit": np.nan}),
    # one part whose period cannot be read may be the row's own: the figures of the quarter beside it are not taken
    ([part("1万元", "1万元", end=DIM), part("1万元", "1万元", end="2020-03-31")], {"report_period": pd.NaT, "lower": np.nan, "upper": np.nan, "prior_profit": np.nan}),
    ([], {"report_period": pd.NaT, "lower": np.nan, "upper": np.nan, "prior_profit": np.nan})])
def test_a_wrong_row_takes_what_the_notice_says_and_what_nobody_can_read_goes_missing(parts, changes):
    row = pd.Series(notice(1, lower=4e7, upper=8e7, prior_profit=1e8), dtype=object)
    new = outliers.said(row, settled(*parts), False, REPORTED)
    told = notice_corrections.told
    assert {item: told(value) for item, value in new.items() if told(value) != told(row[item])} == {item: told(value) for item, value in changes.items()}


@pytest.mark.parametrize("prior, printed, new", [(1e8, "2,000万元", 1e8), (3e8, "2,000万元", 2e7), (3e8, NONE, 1e8), (np.nan, "2,000万元", np.nan)])
def test_last_years_profit_is_the_printed_one_or_the_first_published(prior, printed, new):
    row = pd.Series(notice(1, lower=4e7, upper=8e7, prior_profit=prior), dtype=object)
    assert outliers.said(row, settled(part("4,000万元", "8,000万元", prior=printed)), False, REPORTED)["prior_profit"] == pytest.approx(new, nan_ok=True)


@pytest.mark.parametrize("ends, period", [(("2019-06-30", "2019-09-30"), ""), (("2019-06-30", None), "2020-03-31"), ((None, None), "2020-03-31")])
def test_a_part_on_which_two_readers_are_apart_may_be_the_rows_own(tmp_path, ends, period):
    row, quarter = pd.Series(notice(1, lower=4e7, upper=8e7), dtype=object), part("1万元", "1万元", end="2020-03-31")
    told = [[*([part("4,000万元", "8,000万元", end=end)] if end else []), quarter] for end in (*ends, None)]
    paths = [tmp_path / f"{n}.json" for n in range(3)]
    for path, parts in zip(paths, told):
        path.write_text(json.dumps([{"number": 1, "parts": parts}]), "utf-8")
    settled, _ = reading.settled_answers(paths, 1)
    assert list(settled[1]) == [("preview", "2020-03-31")]
    open_part = 1 in outliers.left_open(paths, settled)
    new = outliers.said(row, settled[1], open_part, REPORTED)
    assert notice_corrections.told(new["report_period"]) == period and notice_corrections.told(new["lower"]) == ("10000.0" if period else "")
    assert outliers.unread(row, settled[1], open_part) is (not period)


def fix(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["document_id", "item", "old", "new"])


def test_corrections_are_laid_over_the_table_and_first_notices_told_anew():
    table = frame([notice(1, day="2019-10-20", period="2019-09-30"), notice(2, day="2020-01-20", period="2019-09-30", is_first=False, is_revision=True, notice_number=2),
                   notice(3, day="2020-02-20", kind="flash", upper=None, middle=None, quality_status="ONE_SIDED")])
    new = notice_corrections.corrected(table, fix(("2", "report_period", "2019-09-30", "2019-12-31"), ("2", "lower", "20000.0", "5000000.0"), ("3", "upper", "", "30000.0")))
    assert new["report_period"].astype(str).tolist() == ["2019-09-30", "2019-12-31", "2019-12-31"]
    assert new["is_first"].tolist() == [True, True, True] and new["is_revision"].tolist() == [False] * 3 and new["notice_number"].tolist() == [1, 1, 1]
    assert new["middle"].tolist() == [1e4, 2.51e6, 3e4] and new["quality_status"].tolist() == ["OK"] * 3
    assert table.loc[1, "lower"] == 2e4 and new["available_at"].equals(table["available_at"])                       # the table itself is not changed
    gone = notice_corrections.corrected(table, fix(("1", "kind", "preview", "other"), ("1", "report_period", "2019-09-30", ""), ("1", "lower", "10000.0", ""), ("1", "upper", "10000.0", "")))
    assert gone["quality_status"].tolist()[0] == "NOT_A_RESULT" and gone["is_first"].tolist()[:2] == [False, True] and np.isnan(gone["middle"][0])
    unread = notice_corrections.corrected(table, fix(("1", "lower", "10000.0", ""), ("1", "upper", "10000.0", "")))
    assert unread["quality_status"][0] == "UNREADABLE" and unread["is_first"].tolist() == [True, False, True]


@pytest.mark.parametrize("rows, why", [
    ([("9", "lower", "1.0", "2.0")], "not in the table"), ([("1", "lower", "7.0", "2.0")], "is '10000.0' in this table"), ([("1", "title", "", "x")], "not corrected"),
    ([("1", "lower", "10000.0", "2.0"), ("1", "lower", "10000.0", "3.0")], "given twice")])
def test_a_correction_that_does_not_belong_to_the_table_is_refused(rows, why):
    with pytest.raises(ValueError, match=why):
        notice_corrections.corrected(frame([notice(1)]), fix(*rows))


def test_the_place_of_a_notice_that_followed_one_before_2012_is_kept():
    # notice 2 is a second one because of a notice of 2011 that the table does not hold; correcting another one must not change that
    table = frame([notice(2, day="2012-01-20", period="2011-12-31", is_first=False, is_revision=True, notice_number=2), notice(3, day="2013-01-20", period="2012-12-31")])
    new = notice_corrections.corrected(table, fix(("3", "report_period", "2012-12-31", "2012-09-30")))
    assert new["is_first"].tolist() == [False, True] and new["notice_number"].tolist() == [2, 1]
    # nor does a notice of 2012 become a first one: 1 on its new period, 4 once 3 has left theirs
    table = frame([notice(1, day="2012-02-20", period="2011-12-31"), notice(3, day="2012-07-20", period="2012-06-30"),
                   notice(4, day="2012-07-30", period="2012-06-30", is_first=False, is_revision=True, notice_number=2), notice(5, day="2013-07-20", period="2013-06-30"),
                   notice(6, day="2013-07-30", period="2013-06-30", is_first=False, is_revision=True, notice_number=2)])
    new = notice_corrections.corrected(table, fix(("1", "report_period", "2011-12-31", "2012-03-31"), ("3", "report_period", "2012-06-30", "2012-09-30"), ("5", "report_period", "2013-06-30", "2013-09-30")))
    assert new["is_first"].tolist() == [False, False, False, True, True]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """400 notices, 60 of them outliers: 20 the vendor confirms, 20 their growth, 18 nobody, two were read for gate G2.

    The program misreads notice 5 (nobody confirms it) and notice 31 (the vendor has the same mistake).
    """
    monkeypatch.setattr(reading, "TEXT", tmp_path / "rules.md")
    monkeypatch.setattr(reading, "uncommitted", lambda *paths: "")
    monkeypatch.setattr(reading, "SIZE", 2)
    monkeypatch.setattr(outliers, "SPOT", 10)
    monkeypatch.setattr(outliers, "load_master", lambda: pd.DataFrame({"symbol": ["000002.SZ"], "delisting_date": pd.to_datetime(["2022-01-01"])}))
    truth = {n: n * 1e4 for n in range(1, 401)}
    rows = [notice(n, symbol=f"{(n % 2) + 1:06d}.SZ", day="2017-01-20" if n % 4 < 2 else "2020-01-20", period="2016-12-31" if n % 4 < 2 else "2019-12-31") for n in truth]
    for n in (5, 31):
        rows[n - 1] |= {"lower": n * 1e8, "upper": n * 1e8, "middle": n * 1e8}
    for n in range(41, 61):
        rows[n - 1] |= {"growth_lower": n * 1e4 / 1e8 - 1, "growth_upper": n * 1e4 / 1e8 - 1}
    table = frame(sorted(rows, key=lambda row: (row["symbol"], row["ann_date"], int(row["document_id"]))))
    folder = tmp_path / "v1"
    (folder / "reading").mkdir(parents=True)
    table.to_parquet(folder / "earnings_notices.parquet", index=False)
    far = pd.DataFrame({"document_id": [str(n) for n in range(1, 61)], "vendor_value": [rows[n - 1]["middle"] if 21 <= n <= 40 else np.nan for n in range(1, 61)],
                        "reported": 2e8, "far_from_vendor": False, "far_from_report": True})
    far.to_parquet(folder / "outliers_to_check.parquet", index=False)
    pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"] * 2, "report_period": pd.to_datetime(["2015-12-31"] * 2 + ["2018-12-31"] * 2),
                  "available_at": pd.to_datetime(["2016-04-01"] * 2 + ["2019-04-01"] * 2), "net_profit_parent": 1e8}).to_parquet(tmp_path / "reported.parquet")
    with sqlite3.connect(tmp_path / "store.sqlite") as store:
        store.execute("CREATE TABLE filings (announcement_id, url, sha256, text_z, retrieved_at, error)")
        store.executemany("INSERT INTO filings VALUES (?, ?, ?, ?, '2026-12-27', NULL)", [(str(n), f"{n}.PDF", f"sha{n}", zlib.compress(f"正文{n}".encode())) for n in truth])
    table[table["document_id"].isin(("1", "2"))].to_parquet(folder / "sample_key.parquet", index=False)

    def answers(name: str, ids: list[str], slip: dict[str, str] = {}) -> None:
        said = [{"number": number, "note": name, "parts": [part(lower=slip.get(aid, f"{aid}万元"), upper=slip.get(aid, f"{aid}万元"), end=f"{table.set_index('document_id').at[aid, 'report_period']:%Y-%m-%d}")]}
                for number, aid in enumerate(ids, 1)]
        (tmp_path / f"{name}.json").write_text(json.dumps(said, ensure_ascii=False), "utf-8")

    sampled = pd.read_parquet(folder / "sample_key.parquet")["document_id"].tolist()
    for reader in "abc":
        answers(f"g2_{reader}", sampled)
    (folder / "reading/result.json").write_text(json.dumps({"passed": True, "answers_sha256": {f"g2_{r}.json": hash_file(tmp_path / f"g2_{r}.json") for r in "abc"}}), "utf-8")

    def commit() -> None:
        lists = [*tmp_path.glob("v1_*/sample.jsonl"), *folder.glob("outliers/*_key.parquet"), *outliers.PROGRAMS]
        (tmp_path / "rules.md").write_text("\n".join(hash_file(path) for path in [folder / "reading/result.json", *tmp_path.glob("*.json"), *lists]), "utf-8")

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["x", *args, "--table", str(folder), "--reported", str(tmp_path / "reported.parquet"), "--store", str(tmp_path / "store.sqlite")])
        outliers.main()

    commit()
    return tmp_path, folder, run, answers, commit


def ids_of(readers) -> list[str]:
    return [row["document_id"] for row in reading.sample(readers)]


def named(folder, names: str) -> list[str]:
    return [str(folder / f"{name}.json") for name in names.split()]


def test_the_list_holds_what_nothing_confirms_and_two_spot_checks_and_tells_the_readers_nothing(world, capsys):
    folder, table, run, *_ = world
    run("list")
    told = json.loads(capsys.readouterr().out.splitlines()[0])
    assert told == {"outliers": 60, "read_for_gate_G2": 2, "confirmed": {"vendor": 20, "growth": 20}, "spot_checks": {"vendor": 10, "growth": 10}, "by_nothing": 18}
    ids = [int(aid) for aid in ids_of(folder / "v1_second/sample.jsonl")]
    assert set(range(3, 21)) < set(ids) and len(ids) == 38 and ids != sorted(ids)
    assert set(json.loads((folder / "v1_second/sample.jsonl").read_text("utf-8").splitlines()[0])) == {"number", "document_id", "document_url", "symbol", "ann_date", "title", "text"}
    assert pd.read_parquet(table / "outliers/second_key.parquet")["document_id"].astype(int).tolist() == ids
    with pytest.raises(SystemExit, match="made once"):
        run("list")


@pytest.mark.parametrize("result, why", [(None, "stands in the text"), ({"passed": True}, "stands in the text"), ({"passed": False}, "has not passed")])
def test_the_list_waits_for_the_verdict_of_the_first_gate(world, result, why):
    _, table, run, _, commit = world
    path = table / "reading/result.json"
    path.unlink()
    if result:
        path.write_text(json.dumps(result), "utf-8")
    if result == {"passed": False}:
        commit()
    with pytest.raises(SystemExit, match=why):
        run("list")
    assert not (table / "outliers").exists()


def test_the_answers_correct_the_table_and_the_gate_is_judged_once(world, monkeypatch, capsys):
    folder, table, run, answers, commit = world
    monkeypatch.setattr(outliers, "WRONG_SHARE", 0.02)
    run("list")
    ids = ids_of(folder / "v1_second/sample.jsonl")
    answers("a", ids)
    answers("b", ids, {"7": "8万元"})
    answers("c", ids)
    both = ["settle", "--answers", *named(folder, "a b c"), "--sample-answers", *named(folder, "g2_a g2_b g2_c")]
    with pytest.raises(SystemExit, match=r"does not hold the sha256 of \['sample.jsonl', 'second_key.parquet'\]"):
        run(*both)
    commit()
    rules = (folder / "rules.md").read_text("utf-8")
    for program in outliers.PROGRAMS:                                                # one that has changed since has to be named anew
        (folder / "rules.md").write_text(rules.replace(hash_file(program), ""), "utf-8")
        with pytest.raises(SystemExit, match=rf"\['{program.name}'\]"):
            run(*both)
    commit()
    kept = (folder / "a.json").read_text("utf-8")
    (folder / "a.json").write_text(kept.replace("2016-12-31", "2016-06-31", 1), "utf-8")
    with pytest.raises(SystemExit, match="missing there"):
        run(*both)
    commit()
    with monkeypatch.context() as sealed, pytest.raises(SystemExit, match="2016-06-31"):                          # refused with nothing opened
        sealed.setattr(outliers.pd, "read_parquet", lambda *a, **k: pytest.fail("opened"))
        run(*both)
    (folder / "a.json").write_text(kept.replace('"quote": "预计5万元"', '"quote": null'), "utf-8")
    commit()
    capsys.readouterr()
    with pytest.raises(SystemExit) as done:
        run(*both)
    assert done.value.code == 0
    result = json.loads((table / "outliers/result.json").read_text("utf-8"))
    wrong = 1 + ("31" in ids)
    assert result["passed"] and result["shares"]["all"] == {"wrong": wrong, "read": 400, "share": round(wrong / 400, 6)} and result["read_one_by_one"] == 38
    assert result["sampled_for_G2_and_no_outlier"] == {"read": 0, "wrong": 0, "share_95%": [0.0, 1.0]} and result["firsts_lost_to_a_row_without_period"] == 0
    assert result["counts"]["spot_checks"] == {"vendor": 10, "growth": 10}
    assert result["corrected_by_reason_to_look"] == {"later report only": wrong} and result["towards_the_later_report"]["nearer"] + result["towards_the_later_report"]["farther"] == wrong
    corrections = pd.read_parquet(table / "outliers/corrections.parquet")
    assert corrections.loc[corrections["document_id"].eq("5"), ["item", "old", "new"]].to_numpy().tolist() == [["lower", "500000000.0", "50000.0"], ["upper", "500000000.0", "50000.0"]]
    assert corrections["quote"].tolist() == [""] * 2 + ["预计31万元"] * (len(corrections) - 2) and corrections["answers_sha256"].str.count(";").eq(2).all()
    new = notice_corrections.corrected(pd.read_parquet(table / "earnings_notices.parquet"), corrections).set_index("document_id")
    assert new.at["5", "middle"] == 5e4 and new.at["6", "middle"] == 6e4
    with pytest.raises(SystemExit, match="counted once"):
        run(*both)


def test_a_failed_spot_check_has_the_rest_of_its_kind_read(world, capsys):
    folder, table, run, answers, commit = world
    run("list")
    ids = ids_of(folder / "v1_second/sample.jsonl")
    drawn = [aid for aid in ids if 21 <= int(aid) <= 40]
    for reader in "abc":
        answers(reader, ids, {aid: "9万元" for aid in drawn[:2]})
    commit()
    first = ["settle", "--answers", *named(folder, "a b c"), "--sample-answers", *named(folder, "g2_a g2_b g2_c")]
    with pytest.raises(SystemExit, match="no spot check has failed"):
        run("rest")
    with pytest.raises(SystemExit) as more:
        run(*first)
    assert more.value.code == 5 and "vendor's figure" in capsys.readouterr().out and not (table / "outliers/result.json").exists()
    run("rest")
    rest = ids_of(folder / "v1_more/sample.jsonl")
    assert sorted(int(aid) for aid in [*rest, *drawn]) == list(range(21, 41))
    for reader in "def":
        answers(reader, rest)
    commit()
    with pytest.raises(SystemExit) as done:
        run(*first[:5], *named(folder, "d e f"), *first[5:])
    result = json.loads((table / "outliers/result.json").read_text("utf-8"))
    assert done.value.code == 4 and not result["checks"]["wrong_at_most_0.5%"] and result["read_one_by_one"] == 48 and result["spot_checks_wrong"]["vendor"] >= 2


def test_a_failed_spot_check_that_was_the_whole_kind_needs_no_second_list(world, monkeypatch):
    folder, table, run, answers, commit = world
    monkeypatch.setattr(outliers, "SPOT", 20)
    run("list")
    ids = ids_of(folder / "v1_second/sample.jsonl")
    for reader in "abc":
        answers(reader, ids, {"33": "9万元", "34": "9万元"})
    commit()
    with pytest.raises(SystemExit) as done:
        run("settle", "--answers", *named(folder, "a b c"), "--sample-answers", *named(folder, "g2_a g2_b g2_c"))
    result = json.loads((table / "outliers/result.json").read_text("utf-8"))
    assert done.value.code == 4 and result["spot_checks_wrong"] == {"vendor": 3, "growth": 0} and result["shares"]["all"]["wrong"] == 4


@pytest.mark.parametrize("parts, dim", [
    ([part("1万元", "1万元")], False), ([part("7万元", DIM)], True), ([part("1万元", "1万元", end=DIM)], True), ([], True), ([part(kind="neither", end="")], False),
    ([part("1万元", "1万元", end="2019-09-30")], False), ([part("1万元", "1万元", end="2019-09-30"), part("1万元", "1万元", end="2019-06-30")], True), ([part("1万元")], False)])
def test_a_notice_counts_as_unread_whatever_else_is_wrong_with_it(parts, dim):
    assert outliers.unread(pd.Series(notice(1), dtype=object), settled(*parts), False) is dim


def test_a_row_that_lost_its_period_and_the_first_notices_it_takes_along_are_counted():
    table = frame([notice(1, day="2019-10-20", period="2019-09-30"), notice(2, day="2020-01-20"), notice(3, day="2020-02-20", period="2019-06-30")])
    blank = fix(("1", "report_period", "2019-09-30", ""), ("1", "lower", "10000.0", ""), ("1", "upper", "10000.0", ""))
    alone = fix(("3", "report_period", "2019-06-30", "2019-12-31"))
    new = notice_corrections.corrected(table, blank)
    assert outliers.firsts_lost(table, blank) == outliers.firsts_lost(table, pd.concat([blank, alone])) == int(table["is_first"][1:].sum() - new["is_first"][1:].sum()) > 0
    assert outliers.firsts_lost(table, alone) == 0


def test_how_often_other_rows_are_wrong_comes_with_its_interval():
    told = outliers.outside(pd.DataFrame({"fault": [None] * 290}))
    assert told["wrong"] == 0 and told["share_95%"][0] == 0 and told["share_95%"][1] == pytest.approx(0.01264, abs=1e-5)


def test_every_limit_of_the_gate_can_fail():
    table = frame([notice(n, symbol="000001.SZ" if n % 2 else "000002.SZ", day="2017-01-20" if n <= 600 else "2020-01-20") for n in range(1, 1001)])

    def judged(wrong: list[int], **more) -> dict:
        looked = table.assign(fault=["lower" if int(aid) in wrong else None for aid in table["document_id"]], here=True, unread=False, far_from_vendor=True, far_from_report=False,
                              confirmed_by=np.where(table["document_id"].astype(int) > 15, "vendor", ""))
        return outliers.verdict(table, looked.assign(**more), {"000002.SZ"})

    assert judged([1, 2, 3])["passed"] and judged([1, 2, 3, 700, 801])["passed"]
    assert judged([1, 2, 3, 4])["checks"]["wrong_at_most_0.5%"] is False and judged([1, 2, 700, 701, 702])["checks"]["wrong_at_most_0.5%"] is False
    assert judged(list(range(1, 14, 2)))["checks"]["delisted_and_listed_within_1_point"] is False
    assert judged(list(range(1, 21)), unread=True)["checks"]["unread_at_most_2%"] is True and judged(list(range(1, 22)), unread=True)["checks"]["unread_at_most_2%"] is False
    assert judged(list(range(1, 22)), unread=True, here=False)["unread"] == 0
    assert judged(list(range(1, 22)), unread=True)["unread_by_what_confirmed_them"] == {"nothing": 15, "vendor": 6}
