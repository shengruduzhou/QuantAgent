"""Rule 3 of ALPHA_C37 section 12: when an evening is scored, when with a mark, and when not. Each limit from both sides."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantagent.research import hybrid_evening_rules as rules

DAY = pd.Timestamp("2027-03-31")
REFERENCE = {"coverage": {"bp": 0.97, "sue": 0.40, "loans": 0.99}, "already on the newer one": {"reports": {"03-31": 0.45, "01-08": 0.004, "01-25": 0.03}, "holder_counts": {"03-31": 0.08, "01-08": 0.0, "01-25": 0.03}}}
GOOD = rules.Seen(DAY, 5000, 0, {"bp": 0.98, "sue": 0.55, "loans": 1.0}, [True] * 5)


def _say(**other) -> rules.Answer:
    return rules.may_be_scored(replace(GOOD, **other), REFERENCE)


def test_an_evening_as_the_study_had_them_is_scored_without_a_word():
    found = _say()
    assert found.score and found == rules.Answer((), (), ()) and found.as_dict() == {"score": True, "against": [], "marks": [], "told": []}


@pytest.mark.parametrize(("coverage", "score"), [({"bp": 0.60}, True), ({"bp": 0.5999}, False), ({"sue": 0.41}, True), ({"sue": 0.40}, True), ({"sue": 0.39}, False), ({"bp": 0.61, "loans": 0.0}, False)])
def test_a_column_must_be_below_both_limits_to_stop_the_evening(coverage, score):
    found = _say(coverage={**GOOD.coverage, **coverage})
    assert found.score == score and (score or "columns have a value for too few stocks" in found.against[0].en)


def test_a_column_that_nobody_has_measured_is_an_error():
    with pytest.raises(ValueError, match="usual coverage of .*new"):
        _say(coverage={"new": 1.0})


@pytest.mark.parametrize(("absent", "score"), [(50, True), (51, False)])
def test_daily_bars_may_lack_for_one_stock_in_a_hundred(absent, score):
    found = _say(absent=absent)
    assert found.score == score and bool(found.told) == score and not found.marks and str(absent) in (found.told or found.against)[0].zh


@pytest.mark.parametrize(("minutes", "score", "marks"), [([True] * 5, True, 0), ([False, True, True, True, True], True, 1), ([True, True, True, False, True], True, 1), ([False, True, False, True, True], False, 0), ([True] * 4 + [False], False, 0)])
def test_minute_bars_may_lack_one_session_and_not_the_day(minutes, score, marks):
    found = _say(minutes=minutes)
    assert (found.score, len(found.marks)) == (score, marks)


@pytest.mark.parametrize("name", ["reports", "holder_counts"])
@pytest.mark.parametrize(("unread", "score", "marks"), [(0, True, 0), (50, True, 0), (51, True, 1), (500, True, 1), (501, False, 0)])
def test_what_was_disclosed_and_not_read_is_counted_from_the_official_list(name, unread, score, marks):
    found = _say(unread={name: unread}, behind={name: DAY - pd.Timedelta(days=9)})                               # the list decides, and not the calendar
    assert (found.score, len(found.marks)) == (score, marks)
    if marks:
        assert found.marks[0].zh.startswith({"reports": "财报不全", "holder_counts": "股东户数不全"}[name])


@pytest.mark.parametrize(("day", "name", "score", "marks"), [("2027-01-08", "reports", True, 0), ("2027-01-25", "reports", True, 1), ("2027-03-31", "reports", False, 0), ("2027-03-31", "holder_counts", True, 1), ("2027-08-31", "reports", False, 0)])
def test_without_a_list_the_same_date_of_the_earlier_years_counts(day, name, score, marks):
    found = _say(day=pd.Timestamp(day), behind={name: pd.Timestamp(day) - pd.Timedelta(days=2)})
    assert (found.score, len(found.marks)) == (score, marks)
    if day == "2027-08-31":
        assert "no figure of earlier years for this date" in found.against[0].en


@pytest.mark.parametrize(("stocks", "score"), [(0, True), (50, True), (51, False)])
def test_columns_of_one_flag_may_be_torn_for_one_stock_in_a_hundred(stocks, score):
    assert _say(torn={"missing_bp": stocks}).score == score


def test_an_event_table_that_was_not_fetched_is_told_and_its_columns_decide():
    found = _say(behind={"block_trades": DAY - pd.Timedelta(days=1)})
    assert found.score and "不当作" in found.told[0].zh and "block trades" in found.told[0].en.lower()
    assert not _say(behind={"margin": DAY - pd.Timedelta(days=2)}, coverage={**GOOD.coverage, "loans": 0.0}).score


def test_every_reason_is_told_at_once_and_in_both_languages():
    found = _say(absent=100, minutes=[False] * 5, coverage={**GOOD.coverage, "bp": 0.1}, torn={"missing_bp": 70}, unread={"reports": 600, "holder_counts": 90})
    assert len(found.against) == 5 and len(found.marks) == 1 and not found.score
    for one in (*found.against, *found.marks):
        assert any("一" <= c <= "鿿" for c in one.zh) and not any("一" <= c <= "鿿" for c in one.en)
    with pytest.raises(ValueError, match="without its last five sessions"):
        _say(minutes=[True])


# -- what is counted ---------------------------------------------------------------------------------------------

def test_the_last_published_list_says_who_is_a_margin_stock():
    nan = np.nan
    on = np.array([[1, 1, nan], [0, 1, nan], [1, 0, 0], [1, nan, nan]], dtype=np.float32)
    assert rules.last_list(on)[:, -1].tolist() == [True, True, False, True]
    assert not rules.last_list(np.array([[1, *[nan] * (rules.LIST_BACK + 1)]]))[0, -1] and rules.last_list(np.array([[1, *[nan] * rules.LIST_BACK]]))[0, -1]
    there, could = np.array([[True], [False], [True], [False]]), np.array([[True], [True], [False], [False]])
    assert rules.coverage(there, could).tolist() == [0.5] and rules.coverage(there, ~there & False).tolist() == [0.0]


def test_the_share_on_the_newer_report_is_the_largest_of_the_years():
    sessions = pd.bdate_range("2018-12-20", "2020-12-31")
    universe = pd.DataFrame(True, index=sessions, columns=list("abcd"))
    universe.loc["2020-01-01":, "d"] = False
    newest = pd.DataFrame([("a", "2018-12-31", "2019-01-31"), ("b", "2018-12-31", "2019-02-28"), ("b", "2019-03-31", "2019-04-20"), ("a", "2019-12-31", "2020-02-15"), ("b", "2019-12-31", "2020-02-29"), ("c", "2019-09-30", "2020-01-02"), ("c", "2020-03-31", "2020-04-30")],
                          columns=["symbol", "report_period", "available_at"]).astype({"report_period": "datetime64[ns]", "available_at": "datetime64[ns]"})
    found = rules.on_the_newer_one(newest, universe, [2019, 2020])
    assert len(found) == 121 and list(found)[0] == "01-01" and list(found)[-1] == "04-30"
    assert [found[day] for day in ("01-01", "01-30", "01-31", "02-14", "02-16", "02-28", "02-29", "04-29", "04-30")] == [0.0, 0.0, 0.25, 0.25, pytest.approx(1 / 3, abs=1e-6), 0.5, pytest.approx(2 / 3, abs=1e-6), pytest.approx(2 / 3, abs=1e-6), 1.0]


def test_a_stock_is_unread_when_the_list_has_a_newer_report():
    announced = pd.DataFrame({"symbol": ["a", "a", "b", "c", "x"], "report_period": pd.to_datetime(["2026-09-30", "2026-12-31", "2026-12-31", "2026-12-31", "2026-12-31"])})
    read = pd.DataFrame({"symbol": ["a", "b", "d"], "report_period": pd.to_datetime(["2026-09-30", "2026-12-31", "2026-09-30"])})
    assert rules.unread(announced, read, ["a", "b", "c", "d"]) == 2


def test_the_figures_that_the_program_reads_are_those_of_the_study():
    """Made by ``scripts/hybrid_evening.py reference``, never by hand: columns of every group, a share for each date, and the hash of every file behind them."""
    import json
    from pathlib import Path

    said = json.loads((Path(__file__).parents[2] / "configs/hybrid_evening_reference.json").read_text())
    assert said["days"] == {"first": "2019-01-02", "last": "2025-08-28", "number": 1616} and said["quantile"] == rules.QUANTILE and said["formulas of"] == 2025
    assert set(said["coverage"]) >= {"ret_1d", "alpha096", "gtja060", "bp", "loans"} and all(0 <= x <= 1 for x in said["coverage"].values())
    for name in (rules.REPORTS, rules.COUNTS):
        share = said["already on the newer one"][name]
        assert len(share) == 121 and share["01-07"] < rules.FEW < share["02-28"] and share["03-31"] > rules.MANY
    assert all(len(x) == 64 for x in said["made from, sha256"].values()) and said["code"]["scripts/hybrid_evening.py"]
