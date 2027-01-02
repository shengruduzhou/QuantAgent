"""Rule 3 of ALPHA_C37 section 12: when an evening is scored, when with a mark, and when not. Each limit from both sides."""
from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.research import hybrid_evening_formulas as by_rule  # noqa: E402
from quantagent.research import hybrid_evening_rules as rules  # noqa: E402

DAY = pd.Timestamp("2027-03-31")
LOWEST = {"bp": 0.97, "sue": 0.40, "loans": 0.99}
GOOD = rules.Seen(DAY, 5000, {"bp": 0.98, "sue": 0.55, "loans": 1.0}, [True] * 5, {"bp": "company", "sue": "company", "loans": "flows"})


def _say(**other) -> rules.Answer:
    return rules.may_be_scored(replace(GOOD, **other), LOWEST)


def test_an_evening_as_the_study_had_them_is_scored_without_a_word():
    found = _say()
    assert found.score and found == rules.Answer((), (), ()) and found.as_dict() == {"score": True, "against": [], "marks": [], "told": []}


@pytest.mark.parametrize(("coverage", "score"), [({"bp": 0.60}, True), ({"bp": 0.5999}, False), ({"sue": 0.41}, True), ({"sue": 0.40}, True), ({"sue": 0.39}, False), ({"bp": 0.61, "loans": 0.0}, False)])
def test_a_column_must_be_below_both_limits_to_stop_the_evening(coverage, score):
    found = _say(coverage={**GOOD.coverage, **coverage})
    assert found.score == score and (score or "for too few stocks today" in found.against[0].en)


def _before(n, of=5100, day="2027-01-05"):
    return {"before": [[f"s{k}", "bar", day, day] for k in range(n)], "by session": {day: [n, of]}}


@pytest.mark.parametrize(("lacking", "score"), [(153, True), (154, False)])
def test_on_an_earlier_session_three_stocks_in_a_hundred_may_lack_a_bar_or_a_state(lacking, score):
    """Point (2) of the fourth supplement: 3% of the 5,100 stocks listed on that session are 153, and up to them every one is named."""
    found = _say(states=_before(lacking))
    one = (found.told or found.against)[0]
    assert found.score == score == bool(found.told) and not found.marks and "2027-01-05" in one.zh and "2027-01-05" in one.en
    assert not score or len(found.told) == 2 and "s0" not in one.zh + one.en and "共 153 只" in one.zh and "3.00%（上限 3%）" in one.zh and all(f"s{k} (2027-01-05)" in text for k in range(lacking) for text in vars(found.told[1]).values())
    assert (score or "154 只，占 3.02%；补齐以前不打分" in one.zh and "No score until they are filled" in one.en)


def test_one_session_too_many_is_enough_and_the_worst_is_named():
    found = _say(states={"before": [], "by session": {"2027-01-05": [300, 5000], "2027-01-06": [400, 5000], "2027-01-07": [5, 5000]}})
    assert not found.score and "2 个交易日" in found.against[0].zh and "最多的是 2027-01-06，400 只，占 8.00%" in found.against[0].zh and "On 2 sessions" in found.against[0].en


def test_who_lacked_something_before_is_named_by_stock_with_its_days():
    rows = [["600000.SH", "bar", "2027-01-05", "2027-01-07"], ["600000.SH", "bar", "2027-01-11", "2027-01-11"], ["600001.SH", "price limit", "2027-01-06", "2027-01-06"]]
    how, one = _say(states={"before": rows, "by session": {"2027-01-06": [2, 5000]}}).told
    assert "600000.SH (2027-01-05–2027-01-07 2027-01-11)" in one.zh and "不知道是否涨跌停的：600001.SH (2027-01-06)" in one.zh and "共 2 只" in how.zh and how.en.startswith("On the sessions before today 2 stocks lack ") and one.en.startswith("These 2 stocks are (the days in brackets): ") and "price-limit state: 600001.SH" in one.en


def test_an_exchange_that_told_nothing_and_what_was_filled_are_named():
    found = _say(states={"few warned": [["SH", "2026-12-29", 0]], "filled": [["a", "TRUE", "2026-12-29", "2026-12-30"], ["a", "FALSE", "2027-01-05", "2027-01-05"], ["b", "FALSE", "2026-12-30", "2026-12-30"]]})
    assert found.score and "沪市 2026-12-29（0）" in found.told[0].zh and "Shanghai 2026-12-29 (0)" in found.told[0].en and "2 只股票，2026-12-29 至 2027-01-05" in found.told[1].zh and "2 stocks" in found.told[1].en


@pytest.mark.parametrize(("each", "flags", "score"), [(50, 1, True), (17, 3, False), (16, 3, True)])
def test_torn_flags_are_counted_together(each, flags, score):
    """1% of the 5,000 stocks are 50, for all flags together (fourth supplement, point (2))."""
    found = _say(torn={f"flag{n}": [f"s{n}-{k}" for k in range(each)] for n in range(flags)})
    assert found.score == score and len(found.against) == (not score) and len(found.told) == 1 and f"{each * flags} for all flags together" in (*found.against, *found.told)[0].en
    assert _say(torn={f"flag{n}": [f"s{k}" for k in range(50)] for n in range(3)}).score                       # the same stocks under each count once
    found = _say(torn={f"flag{n}": [f"s{k}" for k in range(60)] for n in range(3)})
    assert "60 只，占 1.20%" in found.against[0].zh and all(f"flag{n}, 60: s0, " in found.told[0].en for n in range(3))


def _shares(n, off=1.06, scored=True, what="total", first=0):
    same = {"total": [1e8, 1e8], "listed": [1e8, 1e8]}
    return [{"symbol": f"s{k}", **same, what: [off * 1e8, 1e8], "scored": scored} for k in range(first, first + n)]


@pytest.mark.parametrize("what", ["total", "listed"])
@pytest.mark.parametrize(("off", "named"), [(1.0501, True), (1.0499, False), (0.9499, True), (0.9501, False)])
def test_a_number_of_shares_far_from_the_closing_list_names_its_stock(what, off, named):
    """Point (3) of the fourth supplement: more than 5% in either number; the others are a count."""
    found = _say(still_different=_shares(7, off, what=what))
    (one,) = found.told
    assert found.score and not found.marks and all((f"s{k} (5.0" in text) == named for k in range(7) for text in vars(one).values()) and ("7 只" in one.zh and "7 stocks" in one.en)


@pytest.mark.parametrize(("scored", "others", "score"), [(250, 100, True), (251, 0, False)])
def test_too_many_scored_stocks_with_old_numbers_of_shares_stop_the_evening(scored, others, score):
    """5% of the 5,000 stocks that can be scored are 250; one that is not scored is named and does not count."""
    found = _say(still_different=[*_shares(scored), *_shares(others, scored=False, first=1000), *_shares(3000, 1.01, first=2000)])
    one, who = (found.told if score else found.against)[0], found.told[0]
    assert found.score == score and len(found.told) == 2 and "3000 stocks" in found.told[-1].en and f"可打分的 {scored} 只" in one.zh and "s249 (6.00%)" in who.zh and ("s249" in one.zh) == score and (not others or "s1099" in who.en)


def test_a_disputed_size_is_only_told():
    """Point (4) of the fourth supplement: here stand only those less than 5% apart, and none of them stops an evening."""
    found = _say(size_disputed=[[f"60000{n}.SH", "2027-01-05", 1.0123, 1.0119] for n in range(7)] * 50)
    assert found.score and len(found.told) == 1 and "350 处，相差不到 5%，照用供应商的" in found.told[0].zh and "600000.SH (2027-01-05: 1.0123 / 1.0119)" in found.told[0].en and not hasattr(rules, "SIZES_MAY_DIFFER")


def test_an_unresolved_stock_counts_once():
    """Two ex-days of one stock are one of "such stocks"."""
    rows = [f"s{n} (2027-01-0{k})" for n in range(50) for k in (5, 6)]
    found = _say(ex_days={"unresolved": rows})
    assert found.score and "1.00%" in found.told[0].en and "100 ex-days" in found.told[0].en
    assert not _say(ex_days={"unresolved": [*rows, "another (2027-01-05)"]}).score


def test_a_column_that_nobody_has_measured_is_an_error():
    with pytest.raises(ValueError, match="usual coverage of .*new"):
        _say(coverage={"new": 1.0})


@pytest.mark.parametrize(("absent", "score"), [(50, True), (51, False)])
def test_bars_and_states_of_the_day_may_lack_for_one_stock_in_a_hundred(absent, score):
    """All that is not known of the day counts together, and up to the limit every stock is named."""
    found = _say(states={"of the day": {"bar": [f"s{n}" for n in range(30)], "risk warning": [f"s{n}" for n in range(30, absent)], "price limit": []}})
    one, who = (found.told if score else found.against)[0], found.told[-1]
    assert found.score == score and len(found.told) == 1 and not found.marks and f"有 {absent} 只" in one.zh and one.en.startswith(f"{absent} stocks") and ("s1" in one.zh + one.en) == score
    assert all((f"s{absent - 1}" in text) == score and "s31" in text for text in (who.zh, who.en)) and "without a daily bar or its turnover and without a record of a halt (30): s0" in who.en and "停牌记录的 30 只：s0" in who.zh and "涨跌停" not in who.zh


@pytest.mark.parametrize(("minutes", "score", "marks"), [([True] * 5, True, 0), ([False, True, True, True, True], True, 1), ([True, True, True, False, True], True, 1), ([False, True, False, True, True], False, 0), ([True] * 4 + [False], False, 0)])
def test_minute_bars_may_lack_one_session_and_not_the_day(minutes, score, marks):
    found = _say(minutes=minutes)
    assert (found.score, len(found.marks)) == (score, marks)
    if marks:                                    # the one that is missing is never the day itself, and the sentence says so
        assert "此前 4 个交易日里缺 1 天，当天的有" in found.marks[0].zh and "today's are there" in found.marks[0].en


@pytest.mark.parametrize("name", ["reports", "holder_counts"])
@pytest.mark.parametrize(("unread", "score", "marks"), [(0, True, 0), (50, True, 0), (51, True, 1), (500, True, 1), (501, False, 0)])
def test_what_was_disclosed_and_not_read_is_counted_from_the_official_list(name, unread, score, marks):
    found = _say(unread={name: unread}, behind={name: DAY - pd.Timedelta(days=9)}, may_lack={name: 0.5})                       # the list decides, and not the calendar
    assert (found.score, len(found.marks)) == (score, marks)
    if marks:
        assert found.marks[0].zh.startswith({"reports": "财报不全", "holder_counts": "股东户数不全"}[name])


@pytest.mark.parametrize("name", ["reports", "holder_counts"])
@pytest.mark.parametrize(("share", "score", "marks"), [(0.0, True, 0), (0.01, True, 0), (0.0101, True, 1), (0.10, True, 1), (0.1001, False, 0)])
def test_without_a_list_the_share_of_the_same_stretch_counts(name, share, score, marks):
    found = _say(behind={name: DAY - pd.Timedelta(days=9)}, may_lack={name: share})
    assert (found.score, len(found.marks)) == (score, marks) and "2027-03-22" in (found.marks or found.against or found.told)[0].zh


@pytest.mark.parametrize(("last", "score"), [("2026-04-01", True), ("2026-03-31", False)])
def test_reports_last_read_a_year_ago_stop_the_evening_whatever_the_share(last, score):
    found = _say(behind={"reports": pd.Timestamp(last)}, may_lack={"reports": 0.0})
    assert found.score == score and (score or "已满一年" in found.against[0].zh)
    assert rules.a_year(pd.Timestamp("2027-02-28"), pd.Timestamp("2028-02-28")) and not rules.a_year(pd.Timestamp("2028-02-29"), pd.Timestamp("2029-02-27")) and rules.a_year(pd.Timestamp("2028-02-29"), pd.Timestamp("2029-02-28"))


@pytest.mark.parametrize(("stocks", "score"), [(0, True), (50, True), (51, False)])
def test_columns_of_one_flag_may_be_torn_for_one_stock_in_a_hundred(stocks, score):
    found = _say(torn={"missing_bp": [f"s{n}" for n in range(stocks)]})
    assert found.score == score and (not stocks or all(f"s{n}" in text for n in (0, stocks - 1) for text in vars(found.told[0]).values())) and bool(found.against) != score and all("missing_bp" not in one.zh + one.en for one in found.against)


@pytest.mark.parametrize(("how", "stocks", "score"), [("unresolved", 50, True), ("unresolved", 51, False), ("stand-in", 51, True), ("stand-in after the fifth session", 51, True)])
def test_ex_days_without_a_step_stop_the_evening_when_too_many_are_unresolved(how, stocks, score):
    """Rule (7): each is named with its day, in both languages."""
    found = _say(ex_days={how: [f"s{n} (2027-03-31)" for n in range(stocks)]})
    (one,) = found.told
    assert found.score == score and len(found.against) == (not score) and all(f"s{stocks - 1} (2027-03-31)" in text for text in vars(one).values())


@pytest.mark.parametrize("name", ["shares", "industry", "margin"])
@pytest.mark.parametrize(("days", "score", "marks"), [(0, True, 0), (35, True, 0), (36, True, 1), (70, True, 1), (71, False, 0)])
def test_the_monthly_tables_get_a_mark_after_35_days_and_stop_the_evening_after_70(name, days, score, marks):
    found = _say(read_whole={name: DAY - pd.Timedelta(days=days)})
    assert (found.score, len(found.marks)) == (score, marks) and (score or "70" in found.against[0].zh)


BEFORE = DAY - pd.Timedelta(days=6)


@pytest.mark.parametrize(("missing", "read", "score", "marks"), [
    ([("unusual", BEFORE)], "2027-03-31 22:31", True, 1), ([("holders", BEFORE), ("unusual", BEFORE)], "2027-04-01 08:00", False, 0), ([("unusual", BEFORE), ("unusual", DAY)], "2027-04-01 08:00", False, 0),
    ([("block_trades", DAY)], "2027-04-01 07:29", False, 0), ([("block_trades", DAY)], "2027-04-01 07:30", True, 1), ([("block_trades", DAY)], "2027-03-31 22:31", False, 0)])
def test_the_event_tables_may_lack_one_day_and_the_evening_only_after_the_next_morning(missing, read, score, marks):
    """Point (2) of the second supplement: one table and one day among all four in sixty sessions, with a mark that names both."""
    found = _say(missing_days=missing, last_read={name: pd.Timestamp(read) for name in ("unusual", "holders", "block_trades")})
    assert (found.score, len(found.marks)) == (score, marks)
    (one,) = found.marks or found.against
    assert all(rules.NAMED[name][0] in one.zh and str(day.date()) in one.zh and rules.NAMED[name][1] in one.en and str(day.date()) in one.en for name, day in missing if day != DAY or len(missing) == 1)


def test_the_days_that_event_tables_lack_are_told_by_table():
    """Sessions in a row are one stretch, a weekend does not break it, and a gap does."""
    days = lambda *x: [pd.Timestamp(d) for d in x]  # noqa: E731
    missing = [*(("unusual", d) for d in days("2026-12-29", "2026-12-30", "2026-12-31")), *(("holders", d) for d in days("2026-12-24", "2026-12-25", "2026-12-28", "2026-12-31")), ("block_trades", pd.Timestamp("2027-01-04")),
               *(("institutions", d) for d in days("2026-12-31", "2027-01-01"))]
    (one,) = _say(missing_days=missing).against
    assert "缺 10 个表日，最多只能缺 1 个：龙虎榜 3 天（2026-12-29 至 12-31）、股东增减持 4 天（2026-12-24 至 12-28、2026-12-31）、大宗交易 1 天（2027-01-04）、龙虎榜机构席位 2 天（2026-12-31 至 2027-01-01）。" in one.zh
    assert "may lack 1. By table: the exchange's list of unusual trading, 3 days (2026-12-29 to 12-31); trades of large shareholders, 4 days (2026-12-24 to 12-28, 2026-12-31); block trades, 1 day (2027-01-04); " in one.en


def test_an_event_table_that_was_not_fetched_is_told_and_its_columns_decide():
    found = _say(behind={"block_trades": DAY - pd.Timedelta(days=1)})
    assert found.score and "不当作" in found.told[0].zh and "block trades" in found.told[0].en.lower()
    assert not _say(behind={"margin": DAY - pd.Timedelta(days=2)}, coverage={**GOOD.coverage, "loans": 0.0}).score


@pytest.mark.parametrize(("lacking", "zh", "en"), [(["SH"], "沪市前", "of Shanghai for"), (["SZ"], "深市前", "of Shenzhen for"), (["SH", "SZ"], "沪深两市前", "of Shanghai and Shenzhen for"), ([], None, None)])
def test_without_the_margin_list_of_one_exchange_there_is_no_score(lacking, zh, en):
    """Point (5) of the fourth supplement, whatever the coverage."""
    found = _say(no_margin_list=lacking)
    assert found.score == (not lacking) and (found.score or zh in found.against[0].zh and en in found.against[0].en)
    assert not _say(behind={"margin": DAY - pd.Timedelta(days=2)}).score


def test_every_reason_is_told_at_once_and_in_both_languages():
    found = _say(states={"of the day": {"bar": ["s"] * 100}}, minutes=[False] * 5, coverage={**GOOD.coverage, "bp": 0.1}, torn={"missing_bp": [f"s{n}" for n in range(70)]}, unread={"reports": 600, "holder_counts": 90})
    assert len(found.against) == 5 and len(found.marks) == 1 and len(found.told) == 3 and not found.score
    for one in (*found.against, *found.marks, *found.told):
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


def _published(answered, day, years=(2019, 2020), last="2020-12-31"):
    sessions = pd.bdate_range("2018-12-03", "2020-12-31")
    universe = pd.DataFrame(True, index=sessions, columns=list("abcd"))
    universe.loc["2020-01-01":, "d"] = False
    first = pd.DataFrame([("a", "2018-12-20"), ("a", "2019-02-28"), ("b", "2019-02-28"), ("c", "2019-12-30"), ("d", "2020-02-28"), ("a", "2020-02-29"), ("b", "2020-03-02"), ("b", "2020-03-02 22:00"), ("c", "2020-03-02 22:01"), ("x", "2020-03-02")],
                         columns=["symbol", "available_at"]).astype({"available_at": "datetime64[ns]"})
    return rules.published_between(first, universe, pd.Timestamp(answered), pd.Timestamp(day), list(years), pd.Timestamp(last))


@pytest.mark.parametrize(("answered", "day", "share"), [
    ("2027-02-27", "2027-02-28", 0.5),           # a and b in 2019; d, in 2020, is not in the universe
    ("2027-02-28", "2027-03-02", 2 / 3),         # a on 29 February and b once, out of three; c came after 22:00
    ("2027-02-28", "2027-03-01", 1 / 3), ("2027-03-02", "2027-03-02", 0.0), ("2027-03-05", "2027-03-02", 0.0),
    ("2028-02-29", "2028-03-02", 1 / 3),         # in 2019 after 28 February nothing; in 2020 after the 29th b alone
    ("2026-12-15", "2027-01-10", 1 / 3)])        # across the year's end: from December of the year before, a of the four in 2019 and c of the three in 2020
def test_the_share_that_published_on_the_same_stretch_is_the_largest_of_the_years(answered, day, share):
    assert _published(answered, day) == pytest.approx(share)


def test_a_year_that_does_not_run_through_the_stretch_does_not_count():
    assert _published("2027-02-28", "2027-03-02", last="2020-03-01") == 0.0 and _published("2027-02-28", "2027-03-02", last="2020-03-02") == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="no year of the study"):
        _published("2027-02-28", "2027-03-02", last="2019-01-01")


def test_a_stock_is_unread_when_the_list_has_a_newer_report():
    announced = pd.DataFrame({"symbol": ["a", "a", "b", "c", "x"], "report_period": pd.to_datetime(["2026-09-30", "2026-12-31", "2026-12-31", "2026-12-31", "2026-12-31"])})
    read = pd.DataFrame({"symbol": ["a", "b", "d"], "report_period": pd.to_datetime(["2026-09-30", "2026-12-31", "2026-09-30"])})
    assert rules.unread(announced, read, ["a", "b", "c", "d"]) == 2


def test_the_figures_that_the_program_reads_are_those_of_the_study():
    """Made by ``scripts/hybrid_evening.py reference``, never by hand: columns of every group, the dates of the supplement, and the hash of every file behind them."""
    import json
    from pathlib import Path

    said = json.loads((Path(__file__).parents[2] / "configs/hybrid_evening_reference.json").read_text())
    low = said["lowest coverage"]
    assert said["days"] == {"first": "2019-01-02", "last": "2025-08-28", "number": 1616} and said["formulas of"] == 2025 and len(low) == 353 + 20 and {by_rule.F1, by_rule.F2, by_rule.F3} < set(low)
    assert set(low) >= {"ret_1d", "alpha096", "gtja060", "bp", "loans"} and all(0 <= x <= 1 for x in low.values())
    assert round(low["alpha053"], 3) == 0.138 and said["on"]["alpha053"] == "2020-02-03" and set(said["on"]) == {name for name, x in low.items() if x < rules.COVERED}
    assert sum(name.startswith(("loans", "shorts")) for name in said["on"]) == 7
    share = {key.split("up to ")[1].replace(", evening of 2027", ""): x for key, x in said["shares to check"].items()}              # the day before each date of rule (2) lies within the limit, and the date beyond it
    for start, one, before, ten, just in (("2026-12-31", "02-27", "02-26", "03-22", "03-21"), ("2027-06-30", "07-23", "07-22", "08-12", "08-11"), ("2027-09-30", "10-18", "10-17", "10-24", "10-23")):
        assert share[f"{start}-{before}"] <= rules.FEW < share[f"{start}-{one}"] and share[f"{start}-{just}"] <= rules.MANY < share[f"{start}-{ten}"]
    assert all(len(x) == 64 for x in said["made from, sha256"].values()) and said["code"]["scripts/hybrid_evening.py"]
    assert len(said["reports and universe"]["reports"]) == 2 and len(said["reports and universe"]["store"]) == 3


def test_who_has_no_listing_day_no_industry_or_no_market_value_is_named():
    """Point (11) of the fourth supplement: the study's rules say what becomes of them, and nobody is left out or scored without a word."""
    found = _say(states={"without a listing day": ["001232.SZ"]}, no_industry=["a", "b"], no_shares=["c", "a"])
    assert found.told[0].zh.startswith("有 3 只股票当天缺日线、状态、行业或股本") and found.told[0].zh.endswith("来源也没有行业或股本的 3 只照研究的规则打分。") and found.told[0].en.endswith("3 are scored by the study's rule, since the source has no industry or number of shares either.")
    found = replace(found, told=found.told[1:])
    assert found.score and [("没有上市日期的股票 1 只" in one.zh, "没有行业的股票 2 只" in one.zh, "没有股本（总股本或已上市 A 股）的股票 2 只" in one.zh) for one in found.told] == [(True, False, False), (False, True, False), (False, False, True)]
    assert found.told[0].en.endswith("not scored: 1 (001232.SZ).") and found.told[1].en.endswith(": 2 (a, b).") and found.told[2].en.endswith(": 2 (c, a).")


@pytest.mark.parametrize(("bar", "source", "bare", "score"), [(10, 10, 30, True), (10, 11, 30, False), (51, 0, 0, False), (0, 0, 50, True), (0, 0, 51, False)])
def test_everything_that_is_lacking_makes_one_count(bar, source, bare, score):
    """Fifth supplement, (8): with a bar or a state, who lacks an industry or a number of shares, whether the source has it or not; of 5,000 stocks 50 may."""
    names = iter(f"s{n}" for n in range(200))
    take = lambda n: [next(names) for _ in range(n)]  # noqa: E731
    found = _say(universe=5000, states={"of the day": {"bar": take(bar), "risk warning": [], "price limit": [], "industry": take(source), "shares": []}}, no_industry=(own := take(bare)), no_shares=own[:7])
    one = (found.told if score else found.against)[0]
    assert found.score == score and f"有 {bar + source + bare} 只股票当天缺日线、状态、行业或股本" in one.zh and one.en.startswith(f"{bar + source + bare} stocks lack") and any("来源有行业而我们的表没有的" in x.zh for x in found.told) == bool(source)
    assert not (gone := bar + source) or not bare or f"{bare} 只照研究的规则打分；其余 {gone} 只不进当晚的打分宇宙。" in one.zh and f"; {gone} are left out this evening." in one.en


@pytest.mark.parametrize(("x", "what"), [(0.97, None), (0.98, None), (0.82, "marks"), (0.60, "marks"), (0.5999, "against")])
def test_a_column_below_the_lowest_day_of_the_study_is_named_with_both_figures(x, what):
    """Point (7) of the fourth supplement: at least 60% is scored as usual, and the list says which columns these are. ``bp`` has 97% on the lowest day."""
    found = _say(coverage={**GOOD.coverage, "bp": x})
    assert LOWEST["bp"] == 0.97 and [name for name in ("against", "marks") if getattr(found, name)] == ([what] if what else [])
    if what:
        (one,), (which,) = getattr(found, what), found.told
        assert all(f"bp {100 * x:.2f}% / 97.00%" in text for text in (which.zh, which.en)) and ("照常打分" in one.zh) == (what == "marks") and "bp" not in one.zh + one.en
        assert f"公司财报的数据 1 列。最少的一列今天 {100 * x:.2f}%，它在研究期间最低 97.00%。" in one.zh and one.en.startswith("1 column has a value for ") and "company reports (1). " in one.en
    assert not _say(coverage={**GOOD.coverage, "sue": LOWEST["sue"]}).marks                                     # below 60%, as on a day of the study


@pytest.mark.parametrize(("left", "new", "score"), [(0, 0, True), (150, 150, True), (151, 0, False), (0, 151, False)])
def test_the_universe_is_held_against_that_of_five_sessions_before(left, new, score):
    """3% of the 5,000 stocks of then are 150; either way, and not both together."""
    found = _say(earlier=5000, left=[f"a{n}" for n in range(left)], new=[f"b{n}" for n in range(new)])
    (one,) = found.told if score else found.against
    assert found.score is score and f"离开 {left} 只" in one.zh and f"新进 {new} 只" in one.zh and f"{left} have left" in one.en and f"{new} are new" in one.en and "a0" not in one.en and len(found.told) == 1 and ("a0, a1, a2, a3, a4 and others" in found.told[0].en) == (left > 150)
    assert not _say(earlier=0, new=["a"]).score


# -- the owner's sentences ----------------------------------------------------------------------------------------

def _all_at_once():
    """Everything that can be against an evening or marked on it, in the sizes of a bad one."""
    coverage = {f"{kind}_{n}": x for kind in rules.KINDS for x, n in ((0.1, 1), (0.1, 2), (0.7, 3), (0.7, 4))}
    who = [f"60{n:04}.SH" for n in range(300)]
    seen = replace(GOOD, coverage=coverage, kinds={name: name.rsplit("_", 1)[0] for name in coverage}, minutes=[True, False, True, True, True], torn={"missing_bp": who[:70]}, states={"of the day": {"bar": who[:90]}, **_before(154)},
                   no_industry=["a"], ex_days={"unresolved": [f"{s} (2027-03-31)" for s in who[:70]]}, still_different=[{"symbol": s, "total": [1.2, 1], "listed": [1, 1], "scored": True} for s in who], earlier=5000, left=who[:200],
                   taken_for_0=[(s, -3e-6) for s in who[:7]], no_margin_list=["SH"], missing_days=[(name, DAY - pd.Timedelta(days=n)) for name in ("unusual", "institutions", "holders", "block_trades") for n in (20, 21, 22)])
    return seen, rules.may_be_scored(seen, dict.fromkeys(coverage, 0.95))


def test_what_stands_above_a_list_is_short_and_names_no_column():
    """The owner reads ``marks`` and ``against``; what has a program's name is told below, and nothing is lost."""
    seen, found = _all_at_once()
    assert len(found.against) == 9 and len(found.marks) == 3
    for one in (*found.against, *found.marks):
        assert all(len(x) <= 220 or "By table" in x for text in vars(one).values() for x in re.split("。|[.] ", text)), [(len(x), x) for x in re.split("。|[.] ", one.en)]
        assert not any(name in text for name in (*seen.coverage, *seen.torn) for text in vars(one).values()), one
    for name, x in seen.coverage.items():
        assert all(any(f"{name} {100 * x:.2f}% / 95.00%" in vars(one)[language] for one in found.told) for language in ("zh", "en")), name
    (few,), (thin,) = ([one for one in some if " 列数据" in one.zh] for some in (found.against, found.marks))
    assert few.zh.startswith("有 10 列数据今天有数的股票不到 60%，") and "：公司财报的数据 2 列、公开研究里的指标 2 列、当天分钟线的统计 2 列、资金流与股东 2 列、研究找到的公式 2 列。最少的一列今天 10.00%，它在研究期间最低 95.00%。" in few.zh
    assert thin.en.startswith("10 columns have a value for fewer stocks today than on the lowest day of the study, ") and "By kind: company reports (2), indicators from published research (2), " in thin.en and thin.en.endswith("The lowest: 70.00% today, 95.00% on its lowest day of the study.")


def test_one_is_written_as_one():
    one = {"symbol": "s", "total": [1.2, 1], "listed": [1, 1], "scored": True}
    found = _say(states={"of the day": {"bar": ["s"]}, **_before(1)}, earlier=5000, left=["a"], new=["b"], still_different=[one, {**one, "symbol": "t", "total": [1.01, 1]}], ex_days={"stand-in": ["s (2027-03-31)"]},
                 coverage={**GOOD.coverage, "bp": 0.9}, taken_for_0=[("s", 1e-6)])
    text = " ".join(x.en for some in (found.marks, found.told) for x in some)
    assert not re.search(r"(?<![\d.,])1 (stocks|columns|sessions|have|are|numbers|ex-days)\b", text), text
    assert all(x in text for x in ("1 stock lacks", "1 has left", "1 is new", "1 is left out", "1 column has", "1 number in", "1 ex-day ", "This stock is"))


# -- a limit is a decimal number ------------------------------------------------------------------------------------

def test_a_quotient_that_is_the_limit_in_decimals_is_not_beyond_it():
    """1.05 is 5% above 1 and not 5.000000000000004%."""
    assert rules.off(1.05, 1) == rules.off(21, 20) == rules.off(0.95, 1) == 0.05 < abs(1.05 / 1 - 1) and rules.part_of(3, 100) == 0.03
    one = {"symbol": "s", "total": [1.05, 1.0], "listed": [2.1e8, 2.0e8], "scored": True}
    assert "不超过 5% 的股票 1 只" in _say(still_different=[one]).told[0].zh and "相差超过 5% 的股票 1 只" in _say(still_different=[{**one, "total": [1.0500001, 1.0]}]).told[0].zh
    assert _say(coverage={**GOOD.coverage, "bp": 0.6 - 1.2e-16}).score and not _say(coverage={**GOOD.coverage, "bp": 0.97 - 1.2e-16}).marks


def test_a_real_value_that_counts_as_0_is_marked_by_stock_and_value():
    """Point 5 of the fourth review: it is said and does not stop the evening."""
    (one,) = _say(taken_for_0=[("600000.SH", -3e-6), ("000001.SZ", 1e-9)]).marks
    assert one.zh == "研究找到的公式里有 2 个数小于 0.000005、却不是舍入误差，照规则当作 0：600000.SH（-3e-06）、000001.SZ（1e-09）。" and "600000.SH (-3e-06), 000001.SZ (1e-09)" in one.en
    many = _say(taken_for_0=[(f"s{n}", 1e-6) for n in range(7)])
    assert many.score and "s4" in many.marks[0].zh and "s5" not in many.marks[0].zh and all("s6" in text for text in vars(many.told[0]).values())
