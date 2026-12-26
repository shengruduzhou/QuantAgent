"""The counts on the share capital and the industries that their manifests never held."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from quantagent.data.ashare import company_table_checks as checks
from quantagent.data.manifest import hash_file

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("u0_company_table_checks", REPO / "scripts/u0_company_table_checks.py")
program = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(program)
UNTIL = pd.Timestamp("2025-06-30")


def shares(*rows: tuple[str, str, str | None, float, str, str | None]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "effective_date", "notice_date", "total_shares", "change_reason", "available_at"])
    return frame.assign(**{name: pd.to_datetime(frame[name]) for name in ("effective_date", "notice_date", "available_at")})


def holders(symbol: str, period: str, total: float, percents: tuple[float, ...] = (40.0, 12.34, 3.21, 0.77), kind: str = "annual") -> pd.DataFrame:
    rows = [{"announcement_id": f"{symbol}{period}", "symbol": symbol, "report_period": pd.Timestamp(period), "report_type": kind, "list": "all",
             "shares": round(total * percent / 100), "percent": percent, "row_quality": "read"} for percent in percents]
    return pd.DataFrame(rows)


def test_a_row_usable_before_it_took_effect_or_was_disclosed_is_counted_but_a_bonus_issue_is_not_an_error():
    history = shares(("A", "2020-01-10", "2020-01-08", 1e8, "其他", "2020-01-10"),      # disclosed before, usable from the effective day
                     ("A", "2020-03-10", "2020-03-20", 2e8, "增发A股上市", "2020-03-20"),
                     ("A", "2020-05-10", "2020-05-20", 3e8, "转增股上市", "2020-05-10"),  # by rule
                     ("B", "2020-03-10", "2020-03-20", 2e8, "增发A股上市", "2020-03-10"),  # ten days before it was disclosed
                     ("B", "2020-06-10", "2020-06-01", 2e8, "回购", "2020-06-01"),        # before it took effect
                     ("B", "2020-07-10", None, 2e8, "回购", "2020-07-10"),               # nobody knows when it was disclosed
                     ("B", "2020-08-10", None, 2e8, "回购", None))                       # never used
    assert checks.early_share_rows(history) == {"rows": 3, "of": 6, "by_rule_before_the_notice": 1, "of_these_with_an_issue_or_a_buyback": 0}
    assert checks.early_share_rows(history.assign(change_reason=history["change_reason"].replace("转增股上市", "转增股上市,债转股上市")))["of_these_with_an_issue_or_a_buyback"] == 1


def test_the_rows_of_a_list_narrow_the_total_down_and_a_contradicting_list_is_marked():
    whole = checks.printed_totals(holders("A", "2024-12-31", 123_456_789))
    assert len(whole) == 1 and whole.loc[0, "agree"] and whole.loc[0, "low"] <= 123_456_789 <= whole.loc[0, "high"]
    assert whole.loc[0, "high"] / whole.loc[0, "low"] - 1 < 0.0003        # the 40 % holder says it to a few hundredths of a percent
    wrong = holders("A", "2024-12-31", 123_456_789)
    wrong.loc[1, "shares"] = 99
    assert checks.printed_totals(wrong)["agree"].tolist() == [False]
    assert checks.printed_totals(holders("A", "2024-12-31", 1e8, (30.0, 20.0))).empty          # two rows say too little
    assert checks.printed_totals(holders("A", "2024-12-31", 1e8, (30.0, 20.0, 0.49, 0.31))).empty   # and so do holdings below half a percent
    assert checks.printed_totals(holders("A", "2024-12-31", 1e8).assign(list="free")).empty
    assert checks.printed_totals(holders("A", "2024-12-31", 1e8).assign(row_quality="arithmetic_fails")).empty


def test_the_number_in_force_on_the_report_day_is_compared():
    history = shares(("A", "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10"), ("A", "2024-12-20", "2025-01-03", 1.5e8, "增发A股上市", "2025-01-03"),
                     ("A", "2001-01-10", "2001-01-10", 5e7, "其他", "2001-01-10"), ("D", "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10"),   # before any report; no report at all
                     ("A", "2024-12-10", "2024-12-10", 1.0001e8, "其他", "2024-12-10"))                                                            # ten days between two reports
    printed = checks.printed_totals(pd.concat([holders("A", "2023-12-31", 1e8), holders("A", "2024-12-31", 1e8), holders("A", "2025-03-31", 1.5e8, kind="q1"),
                                               holders("A", "2025-09-30", 9e8, kind="q3"), holders("C", "2024-12-31", 1e8)]))
    found = checks.against_reports(history, printed, set(), UNTIL)
    assert (found["reports"], found["to_the_printed_digit"], found["wrong"], found["reports_without_a_stored_number"]) == (3, 2, 1, 1)
    assert found["of_these_the_number_before_the_change"] == 1            # eleven days after an issue the company still prints the old total
    assert found["share_of_material_errors"]["each_type"] == {"annual": 0.5, "q1": 0.0}
    assert (found["stored_rows_seen"], found["of_these_a_report_could_see"], found["stored_rows"]) == (2, 3, 5)
    early = checks.against_reports(history, checks.printed_totals(holders("A", "2024-12-15", 1.5e8)), set(), UNTIL)       # five days before the stored change
    assert (early["wrong"], early["of_these_the_number_before_the_change"], early["of_these_the_number_after_the_next_change"]) == (1, 0, 1)


def test_a_change_counts_from_its_own_day_and_the_later_notice_of_one_day_holds():
    history = shares(("A", "2024-12-31", "2024-12-31", 2e8, "回购", "2024-12-31"), ("A", "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10"),
                     ("B", "2020-01-10", "2020-02-10", 3e8, "其他", "2020-02-10"), ("B", "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10"),
                     ("B", "2025-07-10", "2025-07-10", 4e8, "其他", "2025-07-10"))                    # took effect after the last report asked for
    misread = holders("A", "2023-12-31", 1e8)
    misread.loc[1, "shares"] = 99
    found = checks.against_reports(history, checks.printed_totals(pd.concat([holders("A", "2024-12-31", 2e8), holders("B", "2024-12-31", 3e8), misread])), set(), UNTIL)
    assert (found["reports"], found["to_the_printed_digit"], found["wrong"]) == (2, 2, 0)
    assert (found["stored_rows_seen"], found["of_these_a_report_could_see"], found["stored_rows"]) == (2, 2, 4) and found["reports_whose_rows_contradict_each_other"] == 1


def test_one_kind_of_report_may_not_hide_behind_the_others():
    names = [f"S{n:03}" for n in range(100)]
    history = shares(*((name, "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10") for name in names))
    printed = checks.printed_totals(pd.concat([holders(name, "2024-12-31", 1.02e8 if n < 3 else 1e8, kind="q1" if n < 25 else "annual") for n, name in enumerate(names)]))
    found = checks.against_reports(history, printed, set(names[50:]), UNTIL)
    assert found["share_of_material_errors"] == {"all": 0.03, "delisted": 0.0, "type": 0.12, "each_type": {"annual": 0.0, "q1": 0.12}} and found["passed"] is False
    # and six of a hundred, spread evenly, are too many in all although no kind has too many
    spread = checks.printed_totals(pd.concat([holders(name, "2024-12-31", 1.02e8 if n < 6 else 1e8, kind="q1" if n % 2 else "annual") for n, name in enumerate(names)]))
    found = checks.against_reports(history, spread, set(names[50:]), UNTIL)
    assert found["share_of_material_errors"] == {"all": 0.06, "delisted": 0.0, "type": 0.06, "each_type": {"annual": 0.06, "q1": 0.06}} and found["passed"] is False


@pytest.mark.parametrize(("wrong", "delisted", "passed"), [(0, 0, True), (4, 0, True), (6, 0, False), (3, 3, False)])
def test_the_vendor_is_judged_by_the_rule_registered_for_its_other_figures(wrong, delisted, passed):
    names = [f"S{n:03}" for n in range(100)]
    history = shares(*((name, "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10") for name in names))
    printed = checks.printed_totals(pd.concat([holders(name, "2024-12-31", 1.02e8 if n < wrong else 1e8, kind=("q1", "q3", "annual", "semiannual")[n % 4])
                                               for n, name in enumerate(names)]))
    gone = {*names[:delisted], *names[90:]} if delisted else set(names[50:])
    found = checks.against_reports(history, printed, gone, UNTIL)
    assert found["wrong"] == wrong and found["passed"] is passed
    assert checks.against_reports(history, printed.iloc[:0], gone, UNTIL)["passed"] is False                       # nothing compared is no pass


def test_an_industry_counts_from_the_day_after_it_became_known_and_intervals_do_not_overlap():
    def table(*rows):
        frame = pd.DataFrame(rows, columns=["symbol", "start_date", "end_date", "inclusion_date", "available_at"])
        return frame.assign(**{name: pd.to_datetime(frame[name], format="mixed") for name in frame.columns[1:]}, availability_basis=["ASSUMED_31D", *["VENDOR_EDIT"] * (len(frame) - 1)])

    good = table(("A", "2020-02-01", "2021-07-30", "2020-01-01", "2020-02-01"), ("A", "2021-07-31", None, "2021-07-30", "2021-07-31"),
                 ("B", "2020-03-03", None, "2020-03-01 14:00", "2020-03-02 09:12"))
    assert checks.early_industry_rows(good) == {"rows": 0, "of": 3, "by_assumption": 1, "overlapping": 0}
    same_day = table(("B", "2020-03-02", None, "2020-03-01", "2020-03-02 09:12"), ("C", "2020-01-31", None, "2020-02-01", "2020-01-20"), ("D", "2020-01-31", None, "2020-01-01", None))
    assert checks.early_industry_rows(same_day)["rows"] == 3
    twice = table(("A", "2020-02-01", "2021-07-31", "2020-01-01", "2020-02-01"), ("A", "2021-07-31", None, "2021-07-30", "2021-07-31"), ("B", "2020-02-01", None, "2020-01-01", "2020-02-01"),
                  ("B", "2020-05-01", None, "2020-04-01", "2020-05-01"))
    assert checks.early_industry_rows(twice)["overlapping"] == 2


@pytest.fixture
def stored(tmp_path):
    """The folders of a share capital that agrees with ten reports, four of them of delisted companies, and of the industries of one stock."""
    for name in ("share_capital", "industry_sw", "reports"):
        (tmp_path / name).mkdir()
    names = [f"S{n}" for n in range(10)]
    shares(*((name, "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10") for name in names)).to_parquet(tmp_path / "share_capital/share_capital.parquet")
    (tmp_path / "share_capital/manifest.json").write_text(json.dumps({"end_date": "2025-08-29"}))
    pd.concat([holders(name, "2024-12-31", 1e8) for name in names]).to_parquet(tmp_path / "reports/holders.parquet")
    pd.DataFrame({"symbol": names, "status": ["listed"] * 6 + ["delisted"] * 4}).to_parquet(tmp_path / "master.parquet")
    days = pd.to_datetime(["2020-02-01", "2020-01-01", "2020-02-01"])
    pd.DataFrame({"symbol": ["A"], "start_date": days[:1], "end_date": [pd.NaT], "inclusion_date": days[1:2], "available_at": days[2:], "availability_basis": ["ASSUMED_31D"]}).to_parquet(tmp_path / "industry_sw/industry_sw.parquet")
    return tmp_path


def ask(stored: Path, table: str = "share-capital") -> int:
    folder = stored / ("share_capital" if table == "share-capital" else "industry_sw")
    return program.main([table, str(folder), *(["--holders", str(stored / "reports"), "--master", str(stored / "master.parquet")] if table == "share-capital" else [])])


def said(folder: Path) -> dict:
    return json.loads((folder / "checks.json").read_text())


def test_the_program_writes_the_result_beside_the_table_and_names_every_file_it_read(stored):
    folder = stored / "share_capital"
    done = subprocess.run([sys.executable, str(REPO / "scripts/u0_company_table_checks.py"), "share-capital", str(folder)], capture_output=True, text=True)
    assert done.returncode == 2 and "--holders and --master are needed" in done.stderr and not (folder / "checks.json").exists()
    assert ask(stored) == 0 and said(folder)["passed"] is True and (said(folder)["against_reports"]["reports"], said(folder)["against_reports"]["reports_of_delisted_companies"]) == (10, 4)
    assert said(folder)["table_sha256"] == hash_file(folder / "share_capital.parquet") and (said(folder)["too_early"]["rows"], said(folder)["too_early"]["of"]) == (0, 10)
    assert {name: held["sha256"] for name, held in said(folder)["read"].items()} == {
        "holders": hash_file(stored / "reports/holders.parquet"), "master": hash_file(stored / "master.parquet"), "manifest": hash_file(folder / "manifest.json")}
    assert ask(stored, "industries") == 0 and said(stored / "industry_sw")["too_early"] == {"rows": 0, "of": 1, "by_assumption": 1, "overlapping": 0}
    assert said(stored / "industry_sw")["table_sha256"] == hash_file(stored / "industry_sw/industry_sw.parquet") and [path.name for path in folder.glob("*.partial")] == []


def test_a_row_usable_too_early_fails_the_table_however_well_it_agrees(stored):
    for table, path, column in (("share-capital", stored / "share_capital/share_capital.parquet", "available_at"), ("industries", stored / "industry_sw/industry_sw.parquet", "start_date")):
        frame = pd.read_parquet(path)
        frame.loc[0, column] = pd.Timestamp("2019-12-31")
        frame.to_parquet(path)
        assert ask(stored, table) == 4 and said(path.parent)["passed"] is False and said(path.parent)["too_early"]["rows"] == 1
        frame.iloc[:0].to_parquet(path)                                            # nothing counted is no pass
        assert ask(stored, table) == 4 and said(path.parent)["passed"] is False


def test_no_report_of_a_delisted_company_leaves_that_share_unknown_and_the_table_not_passed(stored):
    pd.DataFrame({"symbol": ["Z"], "status": ["delisted"]}).to_parquet(stored / "master.parquet")
    assert ask(stored) == 4 and said(stored / "share_capital")["against_reports"]["share_of_material_errors"]["delisted"] is None


@pytest.mark.parametrize("changed", ["share_capital/share_capital.parquet", "share_capital/manifest.json", "reports/holders.parquet", "master.parquet"])
def test_a_file_that_changes_while_it_is_read_leaves_no_result(stored, monkeypatch, capsys, changed):
    count = checks.early_share_rows

    def meanwhile(table):
        (stored / changed).write_bytes(b"another version")
        return count(table)

    # All but the reports are read before this point: those are changed once they were read.
    if changed.startswith("reports"):
        totals = checks.printed_totals
        monkeypatch.setattr(checks, "printed_totals", lambda rows: (totals(rows), (stored / changed).write_bytes(b"another version"))[0])
    else:
        monkeypatch.setattr(checks, "early_share_rows", meanwhile)
    with pytest.raises(SystemExit) as stopped:
        ask(stored)
    assert stopped.value.code == 2 and changed in capsys.readouterr().err and not (stored / "share_capital/checks.json").exists()
