"""The number of shareholders as printed in a report: short snippets, each a layout seen in the stored filings."""
from __future__ import annotations

from datetime import date

import pytest

from quantagent.data.ashare.holder_counts import (LATER_KINDS, QUALITY, breakdown_adds_up, read_holders, read_number,
                                                   second_classes)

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
    """The builder sets five of the values; every reason the reader gives has a case here."""
    examples = {"no_words": "x", "no_text": "", "no_number": "股东总数及前十名", "uncertain_digits": "股东总数 12.5万户",
                "several_columns": "股东总数 138,994 219,570 前 10 名", "implausible": "股东总数 6 户",
                "conflict": "报告期末股东总数 2,000 户。报告期末股东总数 3,000 户。", "one_class_only": "A股股东总数 5,000 户。H股股东另计。"}
    built = {"other_company", "pages_not_stored", "before_listing", "one_class", "wrong_document"}
    assert set(examples) | {"read", "read_sum"} | built == set(QUALITY)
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


FOUR = ("单位:股 \n报告期末普\n通股股东总 13,032 年度报告披露日前一个月末 36,182 报告期末表决权恢复的优先 0 年度报告披露日前一个月末表决 0 \n"
        "数 普通股股东总数 股股东总数 权恢复的优先股股东总数 \n前 10 名股东持股情况 \n")


def test_the_four_column_table_of_a_summary_is_read_across_its_wrapped_labels():
    got = read_holders(FOUR, date(2020, 12, 31))
    assert (got.holders, got.holders_later, got.later_date_kind, got.quality, got.split_label) == \
        (13032, 36182, "month_end_before_publication", "read", True)
    # an annotation left open behind a value
    got = read_holders("报告期末\n普通股股 302,727(其中A 年度报告披露日前 295,083(其中A 报告期末表决权恢 0 年度报告披露日前一个月末 0 东总数 股288,651户 \n", date(2022, 12, 31))
    assert (got.holders, got.holders_later, got.split_label) == (302727, 295083, True)


def test_the_two_column_table_of_a_quarterly_report_is_read_across_its_wrapped_label():
    got = read_holders("单位:股 \n报告期末普通股股\n东总 7,277 报告期末表决权恢复的优\n数先股股东总数(如有) \n", date(2025, 9, 30))
    assert (got.holders, got.holders_later, got.quality, got.split_label) == (7277, None, "read", True)


def test_a_number_with_no_label_in_front_of_it_stays_empty():
    text = "1、报告期末普通股股东总数及前十名普通股股东持股情况表 \n单位:股 \n47,687 前10名股东持股情况 \n"
    assert read_holders(text, date(2014, 9, 30)).holders is None


@pytest.mark.parametrize("text, total, a", [
    ("报告期末普通股股东总数 118,196 户,其中 A 股股东 117,043 户,H 股股东 1,153 户。", 118196, 117043),
    ("普通股股东总数256,466 名(其中包括253,816 名A 股股东及2,650 名H 股股东)", 256466, 253816),
    ("截至报告期末普通股股东总数(户) 63,392 \n其中:A 股股东户数 63,266 \n", 63392, 63266),
    ("截至2017年3月31日,公司股东总数为193,026户,其中,A 股股东191,904户,H股股东 1,122户。", 193026, 191904),
    ("股东总数 A 股:135,190 户H 股:4,500 户 ", 139690, 135190),
    ("A 股 H 股 \n报告期末股东总数 261,923 1,017 \n", 262940, 261923),
    ("报告期末股东总数(户) 53,034(其中:B 股 23,978) ", 53034, None),
    ("报告期末普通股股东总数 14,542 报告期末表决权恢复的优先股股东总数 0 ", 14542, None),
])
def test_holders_of_a_shares_are_kept_where_the_report_prints_them(text, total, a):
    got = read_holders(text, date(2016, 12, 31) if "A 股 H 股" in text else date(2017, 3, 31))
    assert (got.holders, got.holders_a) == (total, a)


def test_the_a_share_count_never_comes_from_a_number_it_does_not_belong_to():
    """601077 prints 226,913 in its table and 266,913 = A + H in a sentence: the table stays."""
    text = ("截至 2021 年 6 月末,本行股东总数为 266,913 户。其中 A 股股东 265,687 户,H 股股东 1,226 户。\n"
            "单位: 股 截止报告期末股东总数(户) 226,913 ")
    got = read_holders(text, date(2021, 6, 30))
    assert (got.holders, got.other_values, got.holders_a) == (226913, (266913,), None)


def test_a_preferred_share_code_is_no_second_value():
    text = "报告期末股东总数(户) 184,005 \n优先股代码 优先股简称 股东人数 \n360003 浦发优1 2014-11-28 10 \n"
    got = read_holders(text, date(2016, 3, 31))
    assert (got.holders, got.other_values) == (184005, ())


def test_holders_of_h_shares_written_without_the_second_character_are_not_a_total():
    got = read_holders("报告期末股东总数 513,174 \n其中 H 股东户数为 2,060 户。", date(2025, 6, 30))
    assert (got.holders, got.other_values) == (513174, ())


def test_a_holder_of_record_counted_in_homes():
    got = read_holders("截至报告期末,本公司共有股东84,390家,其中A股股东84,103家,H股股东287家。", date(2023, 6, 30))
    assert (got.holders, got.holders_a) == (84390, 84103)


def test_an_unlisted_company_may_have_a_handful_of_holders():
    text = "截止报告期末普通股股东总数(户) 37 "
    assert read_holders(text, date(2016, 12, 31)).quality == "implausible"
    assert read_holders(text, date(2016, 12, 31), lowest=2).holders == 37


@pytest.mark.parametrize("text, total, a", [
    ("报告期末股东总数(2023年12月31日) 85,775 (A股85,492;H股283) ", 85775, 85492),
    ("报告期末普通股股东总数为579,040户,无表决权恢复的优先股股东。其中H股股东123,028户,A股股东456,012户。", 579040, 456012),
    ("报告期末普通股股东总数 177,197 注:股东总数包括A股普通股股东和H股登记股东。报告期末A股普通股股东176,605户、H股登记股东592户。", 177197, 176605),
    ("报告期末普通股股东总数 177,197 本行持有A股14,430,000股,H股1,000股。", 177197, None),
])
def test_an_a_share_count_is_taken_when_it_and_the_other_class_make_the_total(text, total, a):
    got = read_holders(text, date(2023, 12, 31))
    assert (got.holders, got.holders_a) == (total, a)


HEADING = "(3)以方框图形式披露公司与实际控制人之间的产权及控制关系 \n \n"


def test_a_heading_with_a_word_of_publication_before_the_period_end_is_the_period_end():
    reading = read(HEADING + "报告期末股东总数 51,060 年度报告披露日前第 5 个交易日末股东总数 52,901 \n")
    assert (reading.holders, reading.holders_later, reading.later_date_kind) == (
        51060, 52901, "fifth_session_before_publication")
    reading = read(HEADING + "报告期末普通股股东总数 22,836 年度报告披露日前上一月末普通股股东总数 22,359 ")
    assert (reading.holders, reading.holders_later) == (22836, 22359)


@pytest.mark.parametrize("text", [
    "股东总数 4588\n0 户", "股东总数为 2,500,000股", "股东总数 45880股", "股东总数 12万户", "股东总数 3,000亿",
])
def test_broken_digits_and_amounts_of_shares_are_not_counts(text):
    assert read(text).holders is None


@pytest.mark.parametrize("words", ["截至本报告签署日", "截至本报告出具日", "截至目前"])
def test_the_day_a_report_is_signed_is_a_later_date(words):
    reading = read(f"报告期末股东总数 3,000 户。{words}股东总数 4,000 户。")
    assert (reading.holders, reading.holders_later) == (3000, 4000)


def test_the_end_of_another_quarter_is_not_the_period_end():
    assert read("三季度末股东总数 3,000 户").holders is None
    assert read("第一季度末股东总数 3,000 户").holders is None
    assert read("三季度末股东总数 3,000 户", date(2024, 9, 30)).holders == 3000
    assert read("半年度末股东总数 3,000 户", date(2024, 6, 30)).holders == 3000
    assert read("2013年末股东总数 3,000 户", date(2014, 12, 31)).holders is None      # an earlier date's number


def test_a_wrapped_table_of_a_capital_is_not_read():
    values = " 1,000,000 本年度报告披露日 500,000 报告期末 0 年度报告披露日 0 "
    assert read("报告期末股本" + values + "股东总数").holders is None
    assert read("报告期末普通股" + values + "总额").holders is None
    assert read("报告期末普通股" + values + "股东总数").holders == 1000000


@pytest.mark.parametrize("text, a, other", [
    ("报告期末普通股股东总数179,149(A股);33(H股) 年度报告", 179149, {"H": 33}),
    ("股东总数97,223(A股))3,110(H股) 前十名", 97223, {"H": 3110}),
    ("股东总数 325,694 (A 股) 46(H 股)", 325694, {"H": 46}),
    ("94,553(其中A股股东数294,511户;H股股东数42户)披露日前303,233(其中A股股东数303,190户;H股股东数43户)", 294511, {"H": 42}),
    ("公司A股股东户数为126,118户,H股登记股东户数为236户。", 126118, {"H": 236}),
    ("股东总数A股:171,202户 报告期末表决权恢复的优先股股东 不适用 -3- H股:5,238户", 171202, {"H": 5238}),
    ("股东总数(户)212,746名A股股东及566名H股登记股东", 212746, {"H": 566}),
    ("股东总数64,587 持股情况。注4:除A股股东外,公司另有H股216户。", 64587, {"H": 216}),
    ("股东总数:51,885,其中:A股:27,533;B股:24,352。", 27533, {"B": 24352}),
])
def test_the_second_class_is_found_as_the_reports_print_it(text, a, other):
    assert second_classes(text, a)[0] == other


@pytest.mark.parametrize("text, a", [
    ("股东总数(户)A股:26,313;B股: 截至报告期末表决权恢复的优先股股东总数(户)0", 26313),
    ("股东总数 24,453 年度报告披露日前上一月末 27,533", 24453),
    ("126,118户,H股登记股东户数为236户。126,118户,H股股东237户", 126118),                # two numbers for one class
    ("股东总数 5,000 户。" + "x" * 80 + "H股股东12户", 5000),                             # too far to belong to it
    ("股东总数 5,000 H股:5,856,000股", 5000),
])
def test_a_second_class_that_is_not_there_or_not_clear_is_not_made_up(text, a):
    assert second_classes(text, a) is None


def test_a_total_is_printed_only_with_classes_that_add_up_to_it():
    assert breakdown_adds_up("股东总数:51,885,其中:A股:27,533;B股:24,352", 51885)
    assert breakdown_adds_up("303,233(其中A股股东数303,190户;H股股东数43户)", 303233)
    assert not breakdown_adds_up("94,553(其中A股股东数294,511户;H股股东数42户)", 94553)
    assert not breakdown_adds_up("年度报告披露日前 27,533", 27533)


def test_a_date_that_says_it_is_not_the_period_end_is_a_later_one():
    reading = read("报告期末股东总数 3,000 户。年度报告披露日前一个月末(非报告期末)股东总数 9,000 户。")
    assert (reading.holders, reading.holders_later) == (3000, 9000)
    assert read("披露日前一个月末(非报告期末)股东总数 9,000 户").holders is None


def test_an_amount_of_shares_written_apart_is_not_a_count():
    assert read("股东总数为 2,500,000 股。").holders is None
    assert read("股东总数 2,500 股东性质").holders == 2500


def test_a_wrapped_table_of_preferred_holders_is_not_read():
    values = " 12 本年度报告披露日 13 报告期末 0 年度报告披露日 0 股东总数"
    assert read("报告期末优先股股" + values).holders is None


@pytest.mark.parametrize("text", [
    "股东总数 1,000 户,H股 151,055万股",                                        # an amount of shares
    "股东总数 1,000 户,H股 1,510.55万股",
    "股东总数 1,000 户。年度报告披露日前一个月末 H股 35 户",                        # a later date's count
    "报告期末股东总数 1,000 户。年度报告披露日前一个月末,公司另有H股股东35户。",
    "股东总数 1,000 户,披露日前一个月末 A股股东 1,000 户,H股股东 35 户",
    "股东总数 1,000 户 境外优先股股东总数 H股 12",                                 # preferred holders
])
def test_a_later_or_preferred_count_or_an_amount_is_not_a_second_class(text):
    assert second_classes(text, 1000) is None


@pytest.mark.parametrize("text, other", [
    ("A股股东 1,000 户,合计 100,033户H股股东33户", {"H": 33}),                     # not the total as H
    ("股东总数 1,000(A股);20(B股);30(H股)", {"B": 20, "H": 30}),
    ("A股股东 1,000 户,B股股东 20 户,H股股东 30 户", {"B": 20, "H": 30}),
])
def test_the_class_has_its_own_number_and_no_class_is_left_out(text, other):
    assert second_classes(text, 1000)[0] == other
