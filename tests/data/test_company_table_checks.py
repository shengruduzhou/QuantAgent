"""The counts on the share capital and the industries that their manifests never held."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from quantagent.data.ashare import company_table_checks as checks
from quantagent.data.manifest import hash_file

REPO = Path(__file__).resolve().parents[2]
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
    assert checks.early_share_rows(history) == {"rows": 3, "of": 6, "by_rule_before_the_notice": 1}


def test_the_rows_of_a_list_narrow_the_total_down_and_contradicting_lists_are_left_out():
    whole = checks.printed_totals(holders("A", "2024-12-31", 123_456_789))
    assert len(whole) == 1 and whole.loc[0, "low"] <= 123_456_789 <= whole.loc[0, "high"]
    assert whole.loc[0, "high"] / whole.loc[0, "low"] - 1 < 0.0003        # the 40 % holder says it to a few hundredths of a percent
    wrong = holders("A", "2024-12-31", 123_456_789)
    wrong.loc[1, "shares"] = 99
    assert checks.printed_totals(wrong).empty
    assert checks.printed_totals(holders("A", "2024-12-31", 1e8, (30.0, 20.0))).empty          # two rows say too little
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
    assert (found["stored_rows_seen"], found["stored_rows"]) == (2, 3)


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
        return frame.assign(**{name: pd.to_datetime(frame[name], format="mixed") for name in frame.columns[1:]})

    good = table(("A", "2020-02-01", "2021-07-30", "2020-01-01", "2020-02-01"), ("A", "2021-07-31", None, "2021-07-30", "2021-07-31"),
                 ("B", "2020-03-03", None, "2020-03-01 14:00", "2020-03-02 09:12"))
    assert checks.early_industry_rows(good) == {"rows": 0, "of": 3, "overlapping": 0}
    same_day = table(("B", "2020-03-02", None, "2020-03-01", "2020-03-02 09:12"), ("C", "2020-01-31", None, "2020-02-01", "2020-01-20"), ("D", "2020-01-31", None, "2020-01-01", None))
    assert checks.early_industry_rows(same_day)["rows"] == 3
    twice = table(("A", "2020-02-01", "2021-07-31", "2020-01-01", "2020-02-01"), ("A", "2021-07-31", None, "2021-07-30", "2021-07-31"), ("B", "2020-02-01", None, "2020-01-01", "2020-02-01"),
                  ("B", "2020-05-01", None, "2020-04-01", "2020-05-01"))
    assert checks.early_industry_rows(twice)["overlapping"] == 2


def test_the_program_writes_the_result_beside_the_table_and_says_of_which_version(tmp_path):
    folder, reports = tmp_path / "share_capital", tmp_path / "reports"
    folder.mkdir(), reports.mkdir()
    shares(("A", "2020-01-10", "2020-01-10", 1e8, "其他", "2020-01-10")).to_parquet(folder / "share_capital.parquet")
    (folder / "manifest.json").write_text(json.dumps({"end_date": "2025-08-29"}))
    holders("A", "2024-12-31", 1e8).to_parquet(reports / "holders.parquet")
    pd.DataFrame({"symbol": ["A", "Z"], "status": ["listed", "delisted"]}).to_parquet(tmp_path / "master.parquet")
    command = [sys.executable, str(REPO / "scripts/u0_company_table_checks.py"), "share-capital", str(folder)]
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode == 2 and not (folder / "checks.json").exists()
    done = subprocess.run([*command, "--holders", str(reports), "--master", str(tmp_path / "master.parquet")], capture_output=True, text=True)
    said = json.loads((folder / "checks.json").read_text())
    assert done.returncode == 4 and said["passed"] is False                  # no report of a delisted company was compared: unknown, not passed
    assert said["against_reports"]["reports"] == 1 and said["against_reports"]["share_of_material_errors"]["delisted"] is None
    assert said["table_sha256"] == hash_file(folder / "share_capital.parquet") and said["too_early"] == {"rows": 0, "of": 1, "by_rule_before_the_notice": 0}
