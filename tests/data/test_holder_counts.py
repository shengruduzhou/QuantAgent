"""The number of shareholders as printed in a report: short snippets, each a layout seen in the stored filings."""
from __future__ import annotations

from datetime import date

import pytest

from quantagent.data.ashare.holder_counts import LATER_KINDS, QUALITY, read_holders, read_number

YEAR = date(2014, 12, 31)
QUARTER = date(2024, 3, 31)


def read(text: str, period: date = YEAR):
    reading = read_holders(text, period)
    assert reading.quality in QUALITY
    assert (reading.holders is None) == (reading.quality not in ("read", "read_sum"))
    assert (reading.holders_later is None) == (reading.later_date_kind is None)
    assert reading.later_date_kind in (None, *LATER_KINDS)
    return reading


@pytest.mark.parametrize("text, end, later, kind", [
    ("（2）前 10 名普通股股东持股情况表 \n报告期末普通股股东总数 13,548 年度报告披露日前第 5 个交易日末普通股股东总数 19,546 \n",
     13548, 19546, "fifth_session_before_publication"),
    ("截止报告期末股东总数（户） 111,023 \n年度报告披露日前第五个交易日末的股东总数（户） 90,267 \n前10 名股东持股情况",
     111023, 90267, "fifth_session_before_publication"),
    ("单位: 股 \n截至报告期末普通股股东总数(户) 7,015 \n年度报告披露日前上一月末的普通股股东总数(户) 6,402 \n",
     7015, 6402, "month_end_before_publication"),
    ("报告期末普通\n股股东总数 111,593 \n年度报告披露\n日前一个月末\n普通股股东总\n数 \n89,963 \n报告期末表\n决权恢复的优先\n股股东总数 \n0 \n",
     111593, 89963, "month_end_before_publication"),
    ("2014 年末股东总数 741,806 户\n2015 年 3 月初股东总\n数 \n770,885 户 \n前 10 名股东持股情况", 741806, 770885, "stated_date"),
])
def test_end_and_later_number(text, end, later, kind):
    reading = read(text)
    assert (reading.holders, reading.holders_later, reading.later_date_kind, reading.quality) == (end, later, kind, "read")
    assert "股东总数" in reading.label and reading.snippet


@pytest.mark.parametrize("text, number", [
    ("普通股股东人数 7,7602.4 持股5%以上的股东或前十名股东情况", 7760),                  # the next heading is glued on
    ("普通股股东人数 4,4646单位：股 \n持股 5%以上的股东", 4464),
    ("报告期末普通股股东总数 20,3234年度报告披露日前上一月末的普通股股东总数 19,918", 20323),
    ("报告期末普通股股东总数 14,226.00 报告期末表决权恢复的优先股股东总数（如有） 0.00", 14226),
    ("股东总数（户） 9,769.00 前十名股东持股情况", 9769),
    ("报告期末普通股股东总数\n注1\n630,879 报告期末表决权恢复的优先股股东总数 -", 630879),
    ("股东总数（户） 45880 \n前十名股东持股情况", 45880),
    ("报告期末普通股股东总数 33208 户 \n报告期末表决权恢复", 33208),
    ("股东总数 截至报告期末，公司共有普通股股东92,994 户。", 92994),
])
def test_digits_that_are_delimited(text, number):
    assert read(text).holders == number


@pytest.mark.parametrize("text", [
    "普通股股东人数 77602.4 持股5%以上的股东",           # no comma: where does the number end?
    "报告期末股东总数 15095报告期末表决权恢复的优先股股东总数 0",
    "报告期末普通股股东总数 1 1,284 报告期末表决权恢复的优先股股东总数 0",   # broken over a space: not put together
    "报告期末普通股股东总数 1,079,159,7\n报告期末表决权",
    "报告期末普通股股东总数 12.5 万户",
    "股东总数\n\x0c600388\n福建龙净环保股份有限公司",        # a new page stands between words and digits
])
def test_uncertain_digits_stay_empty(text):
    assert read(text).quality == "uncertain_digits"


def test_read_number_says_why():
    assert read_number("7,760 2.4") == (7760, None, 5)
    assert read_number("20,3 23") == (20323, None, 7)
    assert read_number("12,34")[1] == "uncertain_digits"
    assert read_number("2016 年 04 月 13 日")[1] == "no_number"


@pytest.mark.parametrize("text, number, quality", [
    ("股东总数 A 股：29719 户，H 股：292 户 \n前十名股东持股情况", 30011, "read_sum"),
    ("股东总数（户） A 股 93070 户，B 股 21266 户 \n前十名", 114336, "read_sum"),
    ("报告期末股东总数 A股股东：98,119户 H股股东：24,802户 \n前十名", 122921, "read_sum"),
    ("截止报告期末股东总数（户） 405,975户，其中，A股股东405,540户，H股登记股东435户", 405975, "read"),
    ("报告期末股东总数为93,305户（A股82,503户、B股10,802户）", 93305, "read"),
    ("截至报告期末，本行 A 股股东总数 792,325 户，H 股股东总数 39,038 户，合计\n831,363 户。", 831363, "read_sum"),
    ("单位：户 \n A 股 H 股 \n报告期末股东总数 341,380 1,041 \n", 342421, "read_sum"),
])
def test_share_classes(text, number, quality):
    reading = read(text, date(2014, 6, 30))
    assert (reading.holders, reading.quality) == (number, quality)


def test_column_header_holds_for_the_next_row_too():
    reading = read("单位：户 \n A 股 H 股 \n报告期末股东总数 156,101 807 \n截至本报告披露日前一月末股东总数 150,883 804 \n", date(2024, 12, 31))
    assert (reading.holders, reading.holders_later, reading.later_date_kind) == (156908, 151687, "month_end_before_publication")


def test_one_class_alone_is_no_total():
    assert read("报告期末A股股东总数 100,123 户。公司H股股东的情况见下。").quality == "one_class_only"
    assert read("单位：户 \n A 股 H 股 \nA 股年报披露日前一月最后交易日股东总数 331,428 - \n").holders_later is None
    assert read("报告期末A股股东总数 100,123 户。").holders == 100123          # a company with no other class


def test_preferred_and_special_voting_shares_are_never_taken():
    reading = read("报告期末表决权恢复的优先股股东总数（如有） 1,200 持有特别表决权股份的股东总数 3,000 "
                   "年度报告披露日前一个月末表决权恢复的优先股股东总数 1,300 报告期末优先股股东总数 2,000")
    assert (reading.holders, reading.holders_later, reading.quality) == (None, None, "no_number")


@pytest.mark.parametrize("text", [
    "报告期末普通股股东总数 4,811,165,857 报告期末表决权恢复的优先股股东总数（如有） 0",     # share capital
    "报告期末普通股股东总数 6 报告期末表决权恢复的优先股股东总数 0",
])
def test_implausible_numbers_stay_empty(text):
    assert read(text).quality == "implausible"


@pytest.mark.parametrize("text", [
    "股东总数 普通股股东总\n数 \n股股东总数 表决权恢复的\n优先股股东总\n数 \n前 10 名股东持股情况",   # printed column by column
    "报告期末普通股股东总数 年度报告披露日前一个月末普通股股东总数 19,555 19,666",
    "二、报告期末股东总数及前十名股东持股情况表",
    "公司于会议上说明：截至 2014 年 3 月 31 日股东人数 \n2016 年 04 月 13 日 电话沟通",
    "出席会议的股东人数 1,234 人",
    "截至上年度末股东总数 12,345",
])
def test_no_number_behind_the_words(text):
    assert read(text).quality == "no_number"


def test_two_columns_without_a_header_stay_empty():
    reading = read("报告期末普通股股东总数 \n389,603 380,550 \n年度报告披露日前上一月末的普通股\n股东总数 \n386,299 374,781 \n")
    assert (reading.holders, reading.holders_later, reading.quality) == (None, None, "several_columns")


def test_the_table_outranks_a_note_on_another_basis():
    reading = read("股东总数（户） 67,302 \n前十名股东持股情况 \n注： 上表中股东总数为合并股东普通账户与融资融券信用账户口径数据， "
                   "报告期末未\n合并股东普通账户与融资融券信用账户的股东总数为 62,979 户。", date(2018, 3, 31))
    assert (reading.holders, reading.other_values, reading.quality) == (67302, (62979,), "read")


def test_several_numbers_the_one_printed_most_often_and_a_tie_is_a_conflict():
    row = "报告期末普通股股东总数 {} 报告期末表决权恢复的优先股股东总数 0 \n"
    twice = read(row.format("18,589") + row.format("19,590") + row.format("18,589"), QUARTER)
    assert (twice.holders, twice.other_values) == (18589, (19590,))
    tie = read(row.format("18,589") + row.format("19,590"), QUARTER)
    assert (tie.quality, tie.other_values) == ("conflict", (18589, 19590))


@pytest.mark.parametrize("text, quality", [("", "no_text"), (None, "no_text"), ("重要提示 本公司董事会保证", "no_words")])
def test_no_text_and_no_words(text, quality):
    assert read(text).quality == quality


def test_every_empty_reason_of_the_closed_list_is_covered():
    """``other_company`` and ``pages_not_stored`` are set by the builder; every other reason has a case here."""
    examples = {"no_words": "x", "no_text": "", "no_number": "股东总数及前十名", "uncertain_digits": "股东总数 12.5万户",
                "several_columns": "股东总数 138,994 219,570 前 10 名", "implausible": "股东总数 6 户",
                "conflict": "报告期末股东总数 2,000 户。报告期末股东总数 3,000 户。", "one_class_only": "A股股东总数 5,000 户。H股股东另计。"}
    assert set(examples) | {"read", "read_sum", "other_company", "pages_not_stored"} == set(QUALITY)
    for quality, text in examples.items():
        assert read(text).quality == quality, quality


def test_a_reprinted_correction_of_an_earlier_report_is_not_this_periods_number():
    """601881's first quarter of 2017 reprints the corrected shareholder rows of its 2016 annual report."""
    text = ("单位:股 \n股东总数(户) 193,026 \n前十名股东持股情况 \n"
            "公司2017年3月31日披露的2016年年度报告 “第六节” 中的“(一)股东总数”部分更正补充如下: \n"
            "截止报告期末普通股股东总数(户) 内资股股东37户,H 股股东1,141户 \n"
            "年度报告披露日前上一月末的普通股股东总数(户) A股股东192,302户,H股股东1,131户 \n")
    got = read_holders(text, date(2017, 3, 31))
    assert (got.holders, got.holders_later, got.quality) == (193026, None, "read")
