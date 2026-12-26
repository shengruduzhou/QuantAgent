"""The reader of the ten largest shareholders, on short pieces of the forms the reports print."""
from __future__ import annotations

import re

import pandas as pd
import pytest

from quantagent.data.ashare import holder_classes
from quantagent.data.ashare.holder_classes import CLASSES, classify
from quantagent.data.ashare.top_holders import Holder, clean_name, join_name, name_doubt, read_top_holders


def table(rows: str, header: str = "股东名称 股东性质 持股比例 持股数量 持有有限售条件的股份数量 质押、标记或冻结情况 股份状态 数量",
          title: str = "前 10 名股东持股情况") -> str:
    return f"报告期末普通股股东总数 12,345\n{title}\n{header}\n{rows}\n上述股东关联关系或一致行动的说明 无\n"


def people(first: int, count: int, line) -> str:
    """Rows that all imply a total of 100,000,000 shares."""
    names = "赵钱孙李周吴郑王冯陈"
    return "\n".join(line(names[k] + "一鸣", 900_000 - 10_000 * k) for k in range(first, first + count))


def shenzhen(name: str, shares: int) -> str:
    return f"{name} 境内自然人 {shares / 1e6:.2f}% {shares:,} 0 不适用 0"


SHENZHEN = table("北京某某控股\n有限公司 境内非国有法人 30.00% 30,000,000 1,000,000 质押 20,000,000 冻结 5,000,000 \n"
                 "香港中央结算有限公司 境外法人 2.50% 2,500,000 0 不适用 0 \n" + people(0, 8, shenzhen))


def test_shenzhen_with_two_states() -> None:
    read = read_top_holders(SHENZHEN)["all"]
    assert (read.quality, len(read.rows), read.order_kept) == ("complete", 10, True)
    first = read.rows[0]
    assert (first.name, first.nature, first.shares, first.percent, first.restricted) == (
        "北京某某控股有限公司", "境内非国有法人", 30_000_000, 30.0, 1_000_000)
    assert (first.state, first.pledged, first.frozen) == ("pledged+frozen", 20_000_000, 5_000_000)
    assert (read.rows[1].state, read.rows[1].pledged) == ("none", None)
    assert read.implied_total == pytest.approx(1e8, rel=1e-3)


def test_blank_cells_are_not_zero() -> None:
    rows = "张三丰 境内自然人 30.00% 30,000,000   \n" + people(0, 9, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,}   ")
    read = read_top_holders(table(rows))["all"]
    assert read.quality == "complete"
    assert {(r.restricted, r.state, r.pledged) for r in read.rows} == {(None, "blank", None)}


def test_shanghai_annual_with_change_first_and_nature_last() -> None:
    rows = ("中国某某集团\n有限公司 -1,000,000 30,000,000 30.00 0 质押 9,000,000 国有法\n人 \n"
            + people(0, 9, lambda n, s: f"{n} {s:,} {s:,} {s / 1e6:.2f} 0 无 0 境内自然\n人"))
    read = read_top_holders(table(rows, "股东名称\n（全称） \n报告期内\n增减 \n期末持股数\n量 \n比例\n(%) \n持有有限售\n条件的股份\n数量 \n"
                                        "质押、标记或冻结\n情况 股东\n性质 股份\n状态 数量"))["all"]
    first = read.rows[0]
    assert read.quality == "complete"
    assert (first.name, first.nature, first.change, first.shares, first.pledged) == (
        "中国某某集团有限公司", "国有法人", -1_000_000, 30_000_000, 9_000_000)
    assert read.rows[1].change == read.rows[1].shares and read.rows[1].nature == "境内自然人"


def test_shanghai_quarter_with_shares_before_percentage() -> None:
    rows = ("某某（集团）有限公司 国有法人 30,000,000 30.00 0 无 0\n"
            + people(0, 9, lambda n, s: f"{n} 未知 {s:,} {s / 1e6:.2f} 0 未知 0"))
    read = read_top_holders(table(rows, "股东名称 股东性质 持股数量 持股比例(%) 持有有限售条件股份数量 质押、标记或冻结情况 股份状态 数量"))["all"]
    assert read.quality == "complete" and read.rows[0].state == "none"
    assert (read.rows[1].nature, read.rows[1].state) == ("未知", "unknown")


def test_beijing_with_numbered_rows() -> None:
    rows = ("1 某\n某\n科\n技\n有\n限\n公\n司\n境\n内\n非\n国\n有\n法\n人\n29,000,000 1,000,000 30,000,000 30.00% 30,000,000 0 9,000,000 0 \n"
            + "\n".join(f"{k + 2} 赵{c}明 境内自然人 {s:,} 0 {s:,} {s / 1e6:.2f}% 0 {s:,} 0 0"
                        for k, c in enumerate("一二三四五六七八九") for s in [900_000 - 10_000 * k]) + "\n合计 - 38,000,000 0")
    read = read_top_holders(table(rows, "序\n号 股东名称 股东性质 期初持股数 持股变动 期末持股数 期末持股比例% 期末持有限售股份数量 "
                                        "期末持有无限售股份数量 期末持有的质押股份数量 期末持有的司法冻结股份数量",
                                  "持股5%以上的股东或前十名股东情况"))["all"]
    first = read.rows[0]
    assert (read.quality, read.rows_printed) == ("complete", 10)
    assert (first.name, first.shares, first.change, first.restricted, first.pledged, first.frozen, first.state) == (
        "某某科技有限公司", 30_000_000, 1_000_000, 30_000_000, 9_000_000, None, "pledged")
    assert (read.rows[1].name, read.rows[1].state) == ("赵一明", "none")


def test_a_row_that_fails_its_arithmetic_gives_no_numbers() -> None:
    read = read_top_holders(SHENZHEN.replace("2.50% 2,500,000", "2.50% 25,000,000"))["all"]
    row = read.rows[1]
    assert read.quality == "partly"
    assert (row.row_quality, row.shares, row.percent, row.name) == ("arithmetic_fails", None, None, "香港中央结算有限公司")
    assert "25,000,000" in row.printed


def test_the_total_comes_from_the_rows_that_say_most() -> None:
    """Seven small percentages that agree with each other by rounding do not outvote three large ones."""
    big = "甲乙丙 境内自然人 24.44% 652,805,330 0 不适用 0\n丁戊己 境内自然人 23.77% 635,042,264 0 不适用 0\n庚辛壬 境内自然人 2.38% 63,531,373 0 不适用 0\n"
    small = "\n".join(f"赵{c}明 境内自然人 0.06% {s:,} 0 不适用 0" for c, s in zip("一二三四五六七", range(16_518_850, 15_000_000, -200_000)))
    read = read_top_holders(table(big + small))["all"]
    assert [r.shares is not None for r in read.rows] == [True] * 3 + [False] * 7


def test_two_rows_prove_nothing() -> None:
    read = read_top_holders(table("甲乙丙 境内自然人 24.44% 652,805,330 0 不适用 0\n丁戊己 境内自然人 9.10% 1,234,567 0 不适用 0"))["all"]
    assert read.quality == "unreadable" and not read.rows


def test_page_end_inside_a_name_and_a_number_broken_over_lines() -> None:
    text = table("某某创业投资合伙企业（有\n\f某某股份有限公司 2024 年年度报告摘要\n3\n限合伙） 其他 30.00% 30,000,00\n0 0 不适用 0 \n" + people(0, 9, shenzhen))
    first = read_top_holders(text)["all"].rows[0]
    assert (first.name, first.shares) == ("某某创业投资合伙企业（有限合伙）", 30_000_000)


def test_row_cut_after_its_numbers_goes_on_behind_the_page_end() -> None:
    text = table("中冶某某集团 境内非国有 30.00% 30,000,000 0 冻结 30,000,000 \n\f某某股份有限公司 2023 年第三季度报告\n8 / 18\n有限公司 法人\n"
                 + people(0, 9, shenzhen))
    first, second = read_top_holders(text)["all"].rows[:2]
    assert (first.name, first.nature, second.name) == ("中冶某某集团有限公司", "境内非国有法人", "赵一鸣")


def test_name_and_nature_that_share_their_lines() -> None:
    text = table("深圳市某某润资 境内非国\n产管理有限公司 有法人 30.00% 30,000,000 0 不适用 0\n" + people(0, 9, shenzhen))
    first = read_top_holders(text)["all"].rows[0]
    assert (first.name, first.nature) == ("深圳市某某润资产管理有限公司", "境内非国有法人")


def test_two_classes_of_shares_of_one_holder_are_one_row() -> None:
    rows = ("中国某某集团有限公司 国有法人\n20,000,000 A 股 20.00 - -\n10,000,000 H 股 10.00 - -\n"
            + people(0, 9, lambda n, s: f"{n} 境内自然人 {s:,} A 股 {s / 1e6:.2f} - -"))
    read = read_top_holders(table(rows, "股东名称 股东性质 持股数量 股份类别 持股比例 持有有限售条件股份数量 质押或冻结的股份数量"))["all"]
    assert (len(read.rows), read.rows[0].shares, read.rows[0].percent) == (10, 30_000_000, 30.0)


def test_units_of_ten_thousand_shares() -> None:
    rows = "某某集团有限公司 3,000.5000 30.00 0 无 境内非国有法人\n" + people(
        0, 9, lambda n, s: f"{n} {s / 1e4 + .0321:.4f} {s / 1e6:.2f} 0 无 境内自然人")
    read = read_top_holders(table(rows, "股东名称（全称） 期末持股数量 比例(%) 持有有限售条件股份数量 质押或冻结情况 股东性质"))["all"]
    assert (read.quality, read.rows[0].shares, read.rows[1].shares) == ("complete", 30_005_000, 900_321)


def test_preferred_shares_are_not_the_list() -> None:
    rows = "\n".join(f"境内优先股－某某信托{k}号 其他 {20_000_000 - k * 1_000_000:,} {20 - k}.00 0 无 0" for k in range(10))
    assert read_top_holders(table(rows, "股东名称 股东性质 持股数量 持股比例(%) 所持股份类别 质押或冻结情况"))["all"].quality == "not_in_text"
    text = table(rows.replace("境内优先股－", ""), title="前 10 名优先股股东持股情况表")
    assert read_top_holders(text)["all"].quality == "not_in_text"


def test_list_of_free_shares() -> None:
    free = ("前 10 名无限售条件股东持股情况\n股东名称 持有无限售条件股份数量 股份种类及数量\n种类 数量\n"
            "北京某某控股有限公司 29,000,000 人民币普通股 29,000,000 \n香港中央结算有限公司 2,600,000 人民币普通股 2,500,000 \n"
            + people(0, 8, lambda n, s: f"{n} {s:,} 人民币普通股 {s:,}") + "\n上述股东关联关系的说明 无\n")
    read = read_top_holders(SHENZHEN + free)
    assert (read["all"].quality, read["free"].quality, len(read["free"].rows)) == ("complete", "partly", 10)
    assert read["free"].rows[0].shares == 29_000_000 and read["free"].rows[0].share_classes == "人民币普通股"
    assert (read["free"].rows[1].row_quality, read["free"].rows[1].shares) == ("arithmetic_fails", None)


def test_free_shares_of_two_classes_with_the_name_printed_once() -> None:
    free = ("前 10 名无限售条件股东持股情况\n股东名称 持有无限售条件股份数量 股份种类 数量\n"
            "某某集团有限公司 4,000,000 人民币普通股 4,000,000\n3,000,000 境内上市外资股 3,000,000\n"
            + people(0, 9, lambda n, s: f"{n} {s:,} 人民币普通股 {s:,}") + "\n上述股东关联关系的说明 无\n")
    read = read_top_holders(free)["free"]
    assert (read.quality, len(read.rows), read.rows[0].shares, read.rows[0].share_classes) == (
        "complete", 10, 7_000_000, "人民币普通股+境内上市外资股")


def test_absence_is_said_and_not_filled() -> None:
    assert {r.quality for r in read_top_holders("").values()} == {"no_text"}
    assert {r.quality for r in read_top_holders(None).values()} == {"no_text"}
    read = read_top_holders("本报告摘要没有股东名册。")
    assert {r.quality for r in read.values()} == {"not_in_text"} and not read["all"].rows


def test_digits_apart_are_not_guessed() -> None:
    rows = "\n".join(" ".join(f"股东{c}公司 境内法人股 3 2 . 8 8 % 1 , 0 2 5 , 6 1 9 , 7 2 9 -") for c in "甲乙丙丁戊己")
    assert read_top_holders(table(rows))["all"].quality in ("unreadable", "not_in_text")


def test_join_name() -> None:
    assert join_name("中国银行股份有限公司－某某\n混合型证券投资基金") == "中国银行股份有限公司－某某混合型证券投资基金"
    assert join_name("HKSCC NOMINEES\nLIMITED") == "HKSCC NOMINEES LIMITED"


@pytest.mark.parametrize(("name", "nature", "expected"), [
    ("香港中央结算有限公司", "境外法人", "northbound"),
    ("香港中央结算（代理人）有限公司", "境外法人", "h_share_nominee"),
    ("HKSCC NOMINEES LIMITED", None, "h_share_nominee"),
    ("全国社保基金一零三组合", "其他", "social_security"),
    ("基本养老保险基金八零二组合", "其他", "social_security"),
    ("中国工商银行股份有限公司－华夏沪深300交易型开放式指数证券投资基金", "境内非国有法人", "mutual_fund"),
    ("中国农业银行股份有限公司－摩根士丹利优享臻选六个月持有期混合型证券投资基金", "其他", "mutual_fund"),
    ("上海阿杏投资管理有限公司－阿杏延安7号私募证券投资基金", "其他", "private_fund"),
    ("深圳某某股权投资基金合伙企业（有限合伙）", "境内非国有法人", "private_fund"),
    ("中国人寿保险股份有限公司－分红－个人分红－005L－FH002沪", "其他", "insurer"),
    ("华宝信托有限责任公司－时节好雨11号集合资金信托", "其他", "trust_or_plan"),
    ("易方达基金－工商银行－易方达基金臻选2号资产管理计划", "其他", "trust_or_plan"),
    ("大成基金－农业银行－大成中证金融资产管理计划", "其他", "state"),
    ("中央汇金资产管理有限责任公司", "国有法人", "state"),
    ("安徽全柴集团有限公司", "国有法人", "state"),
    ("中信证券股份有限公司客户信用交易担保证券账户", "其他", "broker"),
    ("UBS AG", "境外法人", "foreign_institution"),
    ("高盛公司有限责任公司", "其他", "foreign_institution"),
    ("BARCLAYS BANK PLC", None, "foreign_institution"),
    ("某某股份有限公司－第一期员工持股计划", "其他", "employee_plan"),
    ("某某股份有限公司回购专用证券账户", "境内非国有法人", "treasury"),
    ("浙江某某集团有限公司非公开发行2019年可交换公司债券（第二期）质押专户", "其他", "other_company"),
    ("宁波某某投资合伙企业（有限合伙）", "境内非国有法人", "other_company"),
    ("李国有", "境内自然人", "natural_person"),
    ("#王建军", None, "natural_person"),
    ("怡珀新能源", "其他", "unknown"),
    (None, None, "unknown"),
])
def test_classes(name: str | None, nature: str | None, expected: str) -> None:
    kind, _ = classify(name, nature)
    assert kind == expected and kind in CLASSES


def test_a_second_state_on_a_line_of_its_own_belongs_to_the_row_above() -> None:
    rows = ("某某控股有限公司 30,000,000 30.00 0 质押 20,000,000\n[注1]境内非国有法人\n冻结 5,000,000\n"
            + people(0, 9, lambda n, s: f"{n} {s:,} {s / 1e6:.2f} 0 无 0 境内自然人"))
    read = read_top_holders(table(rows, "股东名称 期末持股数量 比例(%) 持有有限售条件股份数量 质押、标记或冻结情况 股东性质 股份状态 数量"))["all"]
    assert (read.quality, len(read.rows)) == ("complete", 10)
    first = read.rows[0]
    assert (first.nature, first.state, first.pledged, first.frozen) == ("境内非国有法人", "pledged+frozen", 20_000_000, 5_000_000)


@pytest.mark.parametrize("name, nature, wanted", [
    ("黄文", "境内非国有法人", "natural_person"), ("航发资产", "国有法人", "state"), ("刘明洋", "国内自然人", "natural_person"),
    ("全国社保基金一一四组合", "境内自然人", "social_security"), ("中信证券资产管理（香港）有限公司－客户资金", "国有法人", "foreign_institution"),
    ("招商证券香港有限公司", "国有法人", "foreign_institution"), ("招商证券股份有限公司", "国有法人", "broker"), ("锦江国际酒店集团（香港）投资管理有限公司", "国有法人", "state"), ("海拉提·阿不力米提", "境内自然人", "natural_person"),
    ("中国国际金融香港资产管理有限公司－客户资金2", "其他", "foreign_institution"), ("香港中央结算有限公司", "境外法人", "northbound"),
])
def test_class_of_short_names(name, nature, wanted) -> None:
    assert classify(name, nature)[0] == wanted


@pytest.mark.parametrize("cell", ["无质押和冻结 0", "不存在质押或冻结情况", "无质押冻结", "无质押或冻结 -", "未质押或冻结", "质押 0\n冻结 0", "无质押、无冻结", "无质押\n、无冻结 0"])
def test_a_denied_state_is_none_and_not_a_pledge(cell) -> None:
    rows = "\n".join(f"{'赵钱孙李周吴郑王冯陈'[k]}一鸣 境内自然人 {(900_000 - 10_000 * k) / 1e6:.2f}% {900_000 - 10_000 * k:,} 0 {cell} " for k in range(10))
    read = read_top_holders(table(rows))["all"]
    assert read.quality == "complete"
    assert {(r.state, r.pledged, r.frozen) for r in read.rows} == {("none", None, None)}


def test_a_state_with_the_number_zero_behind_a_page_end() -> None:
    line = lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,} 0 \n质押 0 \n冻结 0 "  # noqa: E731
    rows = "香港中央结 境外法人 2.93% 2,930,000 0 质押 0 \n\f算有限公司 冻结 0 \n" + people(0, 9, line)
    read = read_top_holders(table(rows))["all"]
    assert read.quality == "complete"
    assert [(r.name, r.state) for r in read.rows[:2]] == [("香港中央结算有限公司", "none"), ("赵一鸣", "none")]


def test_custody_is_a_state_of_its_own() -> None:
    rows = ("某某控股有限公司 30,000,000 30.00 0 托管 30,000,000 国有法人\n"
            "某某二号有限公司 20,000,000 20.00 0 质押（为“某某转债”\n提供担保） 5,000,000 国有法人\n临时保管 1,000,000\n"
            + people(0, 8, lambda n, s: f"{n} {s:,} {s / 1e6:.2f} 0 无 0 境内自然人"))
    read = read_top_holders(table(rows, "股东名称 期末持股数量 比例(%) 持有有限售条件股份数量 质押、标记或冻结情况 股东性质 股份状态 数量"))["all"]
    assert (read.quality, len(read.rows)) == ("complete", 10)
    assert [(r.state, r.pledged, r.state_shares) for r in read.rows[:2]] == [("other", None, 30_000_000), ("pledged+other", 5_000_000, 1_000_000)]


def test_names_with_words_that_end_a_table() -> None:
    rows = ("某某（部分参与融资融券） 境内自然人 30.00% 30,000,000 0 无 0\n"
            "某信托－某某股份控股股东及其关联企业第一期员工持股单一资金信托 其他 20.00% 20,000,000 0 无 0\n" + people(0, 8, shenzhen))
    read = read_top_holders(table(rows))["all"]
    assert (read.quality, len(read.rows)) == ("complete", 10)


@pytest.mark.parametrize("title", ["前十名普通股股东和前十名无限售条件普通股股东如下：", "前十名普通股股东（前十名无限售条件普通股股东）持股情况"])
def test_one_table_for_both_lists(title) -> None:
    line = lambda n, s: f"{n} 境内自然人 {s:,} {s / 1e6:.2f}% - - 人民币普通股"  # noqa: E731
    read = read_top_holders(table(people(0, 10, line), "股东名称 股东性质 期末持股数量（股） 持股比例 持有有限售条件股份数量（股） 质押、标记或冻结情况 股份种类", title))
    assert read["all"].quality == "complete"


def test_the_change_between_the_percentage_and_the_shares() -> None:
    rows = ("某某投资公司 国家 57.03 - 57,030,000（H股） 无\n0.08 - 80,000（A股） 无\n"
            + people(0, 9, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f} +1,234,000 {s:,}（A股） 无"))
    read = read_top_holders(table(rows, "股东名称 股东性质 持股比例(%) 报告期内增减 持股总数 质押或冻结的股份数量"))["all"]
    assert (read.quality, len(read.rows)) == ("complete", 10)
    assert (read.rows[0].shares, read.rows[0].percent, read.rows[0].state) == (57_110_000, 57.11, "none")


def test_the_number_of_a_note_behind_a_number() -> None:
    rows = people(0, 10, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,}.00① 0.00 质押 1,000.00")
    read = read_top_holders(table(rows))["all"]
    assert read.quality == "complete" and {(r.restricted, r.pledged) for r in read.rows} == {(0, 1000)}


@pytest.mark.parametrize("printed, name, nature", [
    ("质浙江省能源集团有限公司", "浙江省能源集团有限公司", None), ("香港中央结算有限公司（注1）", "香港中央结算有限公司", None),
    ("中国石油化工集团公司A股", "中国石油化工集团公司", None), ("全国社保基金一一一组合1", "全国社保基金一一一组合", None),
    ("某某6号资产管理计划其他", "某某6号资产管理计划", "其他"), ("某某基金证券投资基金证券投资基金", "某某基金证券投资基金", None),
    ("某某再保险有限责任公司国有法人-H股", "某某再保险有限责任公司", "国有法人"), ("某某控股有限公司-A股", "某某控股有限公司", None), ("张某某A股", "张某某", None),
    ("。某某投资有限公司", "某某投资有限公司", None), ("股西安某某控股有限公司", "西安某某控股有限公司", None), ("股份制某某公司", "股份制某某公司", None),
    ("无限售条件的A股--4中国某某集团", "中国某某集团", None), ("某某集团有限公司国有法人股", "某某集团有限公司", "国有法人"), ("某某结算有限公司3,5", "某某结算有限公司", None),
    ("林汝捷1", "林汝捷1", None), ("无锡某某有限公司", "无锡某某有限公司", None), ("某某投资中心（有限合伙）", "某某投资中心（有限合伙）", None),
    ("某某员工持股计划", "某某员工持股计划", None), ("质子投资", "质子投资", None), ("UBS AG", "UBS AG", None),
])
def test_what_the_cells_beside_a_name_leave_is_taken_off(printed, name, nature) -> None:
    row = Holder(1, printed)
    clean_name(row)
    assert (row.name, row.nature) == (name, nature)


@pytest.mark.parametrize("name, doubt", [
    ("证券投资基金中国工商银行股份有限公司", True), ("中国工商银行股", True), ("博时基金－农业银行－博", True), ("中国工商银行股份有限公司－中欧潜力价值灵", True),
    ("中央汇金资产管理有限责", True), ("中国农业银行股份有限公司－中证500", True), ("北京某某源私募基", True), ("富国资产－宁波", True), ("华夏基金－农业银行－华夏中证金", True), ("中国人寿保险股份有限公司－传统", False), ("某某基金－吴国继", False), ("某某基金－自有资金", False),
    ("博时基金管理有限公司－社保基金四一九组合", False), ("广发基金－建设银行－中国人寿委托广发基金公司混合型组合", False), ("泰康人寿保险股份有限公司－分红－个人分红", False),
    ("王小明", False), ("UBS AG", False), ("香港中央结算有限公司", False),
])
def test_names_that_are_cut_are_doubted(name, doubt) -> None:
    assert name_doubt(name) is doubt


FREE_HEAD = "股东名称 持有无限售条件流通股的数量 股份种类 数量"
_free_line = lambda n, s: f"{n} {s:,} 人民币普通股 {s:,}"  # noqa: E731


def both(free_rows: str, all_rows: str | None = None, title: str = "前十名无限售条件股东持股情况") -> str:
    return table(all_rows or people(0, 10, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,} 0 无 0")) + "\n" + table(free_rows, FREE_HEAD, title)


def test_the_accounts_behind_a_cut_table_are_no_holders() -> None:
    lines = "短期借款 2,705,000,000.00 1,870,000,000.00 835,000,000.00 44.65 主要为本期流资贷款增加\n"
    read = read_top_holders(both(lines + people(0, 10, _free_line)))["free"]
    assert read.quality == "complete" and all("借款" not in r.name for r in read.rows)
    assert read.rows[0].shares == max(r.shares for r in read.rows)


def test_no_holder_has_more_free_shares_than_the_largest_holder_has() -> None:
    rows = people(0, 10, _free_line).split("\n")
    rows[1] = re.sub(r"\d[\d,]+", "999,999,999", rows[1])
    read = read_top_holders(both("\n".join(rows)))["free"]
    assert read.quality == "partly" and read.rows[1].shares is None and "999,999,999" in read.rows[1].printed


def test_holders_of_preferred_shares_are_another_list() -> None:
    line = lambda n, s: f"{n} 其他 {s:,} {s / 1e6:.2f} - -"  # noqa: E731
    text = "（二）报告期末优先股股东总数及前十名优先股股东\n1、某某优 1（代码 360013）\n单位：股\n股东名称 股东性质 持股数量 持股比例 持有有限售条件股份数量 质押、标记或冻结的股份数量\n"
    assert read_top_holders(text + people(0, 10, line))["all"].quality == "not_in_text"


def test_the_h_shares_of_a_holder_below_its_a_shares() -> None:
    line = lambda n, s: f"{n} 国有法人 A 股 {s:,} {s / 1e6:.2f} -"  # noqa: E731
    rows = people(0, 10, line).split("\n")
    rows.insert(1, "H 股 5,000,000 5.00 -")
    read = read_top_holders(table("\n".join(rows), "股东名称 股东性质 股份类别 持股数量 持股比例 质押、标记或冻结的股份数量"))["all"]
    plain_rows = read_top_holders(table(people(0, 10, line), "股东名称 股东性质 股份类别 持股数量 持股比例 质押、标记或冻结的股份数量"))["all"]
    assert read.quality == "complete" and read.rows[0].shares == plain_rows.rows[0].shares + 5_000_000
    assert [r.name for r in read.rows] == [r.name for r in plain_rows.rows]


def test_a_dash_in_the_column_of_the_state_is_none() -> None:
    header = "股东名称 股东性质 持股比例 持股数量 持有有限 质押或冻结情况 \n\f某某公司第三季度报告 5\n售条件的\n股份数量 股份状态 数量"
    read = read_top_holders(table(people(0, 10, lambda n, s: f"{n} 国有法人 {s / 1e6:.2f}% {s:,} {s:,} -- --"), header))["all"]
    assert read.quality == "complete" and {(r.state, r.state_shares, r.restricted == r.shares) for r in read.rows} == {("none", None, True)}


def test_the_number_of_the_next_row_is_no_pledge() -> None:
    names = iter(range(2, 12))
    rows = "1 " + people(0, 10, lambda n, s: f"{n} 国有法人 {s:,} {s / 1e6:.2f} 0 - {next(names)}")
    read = read_top_holders(table(rows, "序号 股东名称 股东性质 持股数量 持股比例 持有有限售条件股份数量 质押或冻结的股份数量"))["all"]
    assert {r.state for r in read.rows[:9]} == {"none"} and not any(r.state_shares for r in read.rows)


#: 002141, third quarter of 2024: the whole row of a holder again for its second state; 000691 has three such rows
ROW_FOR_EACH_STATE = """广东贤丰控股有限公司 境内非国有法人 28.59% 295,358,647 0 质押 292,200,000
广东贤丰控股有限公司 境内非国有法人 28.59% 295,358,647 0 冻结 295,358,647
贤丰控股集团有限公司 境内非国有法人 15.41% 159,152,000 0 质押 114,000,000
贤丰控股集团有限公司 境内非国有法人 15.41% 159,152,000 0 冻结 159,152,000
南方资本－宁波银行－梁雄健 其他 2.62% 27,084,228 0 不适用 0
萧巧当 境内自然人 1.38% 14,301,300 0 不适用 0
黄国良 境内自然人 1.28% 13,211,600 0 不适用 0
深圳市云图资产管理服务有限
公司－云图聚利 5 号私募证券
投资基金
其他 0.97% 10,000,000 0 不适用 0
黄键良 境内自然人 0.82% 8,424,900 0 不适用 0
郑昀希 境内自然人 0.63% 6,464,503 0 不适用 0
朱晓念 境内自然人 0.54% 5,624,600 0 不适用 0
林利娥 境内自然人 0.52% 5,320,000 0 不适用 0"""


def test_a_holder_printed_once_for_each_state_is_one_holder() -> None:
    read = read_top_holders(table(ROW_FOR_EACH_STATE))["all"]
    assert (read.quality, len(read.rows), read.rows_printed, read.repeated, read.tie_at_tenth) == ("complete", 10, 12, 2, False)
    first, second = read.rows[:2]
    assert (first.name, first.state, first.pledged, first.frozen) == ("广东贤丰控股有限公司", "pledged+frozen", 292_200_000, 295_358_647)
    assert (second.name, second.pledged, second.frozen) == ("贤丰控股集团有限公司", 114_000_000, 159_152_000)
    assert [r.name for r in read.rows[-2:]] == ["朱晓念", "林利娥"] and [r.rank for r in read.rows] == list(range(1, 11))
    assert sum(r.percent for r in read.rows) == pytest.approx(52.76)


def test_three_lines_of_one_holder() -> None:
    line = "兰州亚太矿业\n集团有限公司 \n境内非国有法\n人 9.95% 32,177,295.00 0.00 {} \n"
    rows = "".join(line.format(state) for state in ("质押 26,500,000.00", "标记 26,500,000.00", "冻结 5,677,295.00"))
    rows += """王玉倩 境内自然人 5.01% 16,200,000.00 0.00 不适用 0.00
张汉亮 境内自然人 1.05% 3,397,700.00 0.00 不适用 0.00
徐慧娟 境内自然人 0.97% 3,137,700.00 0.00 不适用 0.00"""
    read = read_top_holders(table(rows))["all"]
    first = read.rows[0]
    assert (first.state, first.pledged, first.marked, first.frozen) == ("pledged+marked+frozen", 26_500_000, 26_500_000, 5_677_295)
    assert (read.quality, len(read.rows), read.rows_printed) == ("fewer_than_ten", 4, 6)


def test_the_pledge_on_the_second_line_is_not_zero() -> None:
    """000413, first quarter of 2023: frozen on the first line, pledged on the second."""
    rows = """东旭集团有限公
司
境内非国有
法人 16.25 915,064,091 352,006,791 冻结 915,064,091
东旭集团有限公
司
境内非国有
法人 16.25 915,064,091 352,006,791 质押 799,643,042
石家庄宝石电子
集团有限责任公
司
境内非国有
法人 4.47 251,665,471  质押 153,520,000
昆山开发区国投
控股有限公司 国有法人 0.74 41,838,269
徐开东 境内自然人 0.22 12,593,500"""
    first = read_top_holders(table(rows))["all"].rows[0]
    assert (first.state, first.pledged, first.frozen, first.restricted) == ("frozen+pledged", 799_643_042, 915_064_091, 352_006_791)


def test_a_second_line_without_the_name() -> None:
    rows = """深圳翼威新材料有限
公司
境内非国有法人 19.55% 127,400,000 0 质押 59,606,200
境内非国有法人 19.55% 127,400,000 0 冻结 93,003,900
江苏九鼎集团有限公
司 境内非国有法人 10.18% 66,330,806 0
顾清波 境内自然人 6.94% 45,249,648 0 质押 14,994,000"""
    read = read_top_holders(table(rows))["all"]
    assert [(r.name, r.state, r.pledged, r.frozen) for r in read.rows] == [
        ("深圳翼威新材料有限公司", "pledged+frozen", 59_606_200, 93_003_900), ("江苏九鼎集团有限公司", "blank", None, None),
        ("顾清波", "pledged", 14_994_000, None)]


def test_the_second_line_may_stand_further_down() -> None:
    far = shenzhen("张大山", 1_500_000).replace("不适用 0", "{}")
    rows = far.format("冻结 1,000,000") + "\n" + people(0, 9, shenzhen) + "\n" + far.format("质押 500,000")
    read = read_top_holders(table(rows))["all"]
    assert (read.quality, len(read.rows), read.rows[0].state, read.rows[0].pledged) == ("complete", 10, "frozen+pledged", 500_000)


def test_two_contracts_are_added_and_the_same_number_is_not() -> None:
    one, other = shenzhen("张大山", 1_500_000).replace("不适用 0", "质押 {}"), people(0, 9, shenzhen)
    for second, pledged in (("200,000", 700_000), ("500,000", 500_000)):
        read = read_top_holders(table("\n".join([one.format("500,000"), one.format(second), other])))["all"]
        assert read.rows[0].pledged == pledged and len(read.rows) == 10


def test_who_stays_two_holders() -> None:
    # two accounts of one name with other shares; two funds of one manager with the same shares
    rows = "\n".join([shenzhen("某某人寿保险股份有限公司－万能保险产品", 1_500_000), shenzhen("某某人寿保险股份有限公司－万能保险产品", 1_400_000),
                      shenzhen("中欧基金－农业银行－中欧中证金融资产管理计划", 1_200_900), shenzhen("博时基金－农业银行－博时中证金融资产管理计划", 1_200_900),
                      people(0, 6, shenzhen)])
    read = read_top_holders(table(rows.replace("境内自然人", "其他")))["all"]
    assert (read.quality, len(read.rows), read.repeated) == ("complete", 10, 0)
    # ten lines, two of them equal in everything and side by side: the company counts them as two of its ten
    twice = "\n".join([shenzhen("张大山", 1_500_000)] * 2 + [people(0, 8, shenzhen)])
    assert len(read_top_holders(table(twice))["all"].rows) == 10
    # not side by side it is a line printed again, and the tenth holder is not known (688636, 2024)
    apart = "\n".join([shenzhen("张大山", 1_500_000), people(0, 8, shenzhen), shenzhen("张大山", 1_500_000)])
    assert (lambda r: (r.quality, len(r.rows)))(read_top_holders(table(apart))["all"]) == ("fewer_than_ten", 9)


def test_two_classes_of_shares_are_still_added() -> None:
    rows = "\n".join(["某某集团有限公司 国有法人\nA 股 24,000,000 24.00 -\nH 股 1,000,000 1.00 -", people(
        0, 9, lambda n, s: f"{n} 境内自然人 A 股 {s:,} {s / 1e6:.2f} -")])
    read = read_top_holders(table(rows, "股东名称 股东性质 股份类别 持股数量 持股比例 质押、标记或冻结的股份数量"))["all"]
    assert (read.rows[0].shares, read.rows[0].percent, len(read.rows)) == (25_000_000, 25.0, 10)


def test_a_repeated_line_of_the_second_list() -> None:
    line = lambda name, n: f"{name} {n:,} 人民币普通股 {n:,}"  # noqa: E731
    rows = [line("三环集团有限公司", 9_000_000)] * 2 + [line(f"张{c}明", 1_000_000 - k) for k, c in enumerate("一二三四五六七八九")]
    free = read_top_holders(SHENZHEN + "前10名无限售条件股东持股情况\n股东名称 持有无限售条件股份数量 股份种类 数量\n" + "\n".join(rows))["free"]
    assert (free.quality, len(free.rows), free.rows_printed, free.rows[-1].name) == ("complete", 10, 11, "张九明")


@pytest.mark.parametrize("cells, state, pledged", [
    ("0 *质押 555,172,414", "pledged", 555_172_414), ("2,322,863 【注】 \n质押 2,099,000", "pledged", 2_099_000),
    ("_ 质押 11,152,002", "pledged", 11_152_002), ("不变 0 600,000,000 质押 37,700,000", "pledged", 37_700_000),
    ("部分流通，部分未流\n通 1,301,391 质押 106,620,000", "pledged", 106_620_000),
    ("0 \n报告期内，质押状态 190,274,800 \n截至公告披露日，司\n法冻结状态 200,588,800", "pledged+frozen", 190_274_800),
    ("0 无 47,982,376", "contradictory", None), ("0 无 600,000,000", "none", None), ("0 无 0", "none", None), ("0 不适用 2", "none", None),
])
def test_marks_and_broken_words_before_a_state(cells, state, pledged) -> None:
    rows = f"某某集团有限公司 国有法人 60.00% 600,000,000 {cells}\n" + "\n".join(
        f"赵{c}明 境内自然人 {n / 1e7:.2f}% {n:,} 0 不适用 0" for c, n in zip("一二三四", (9_000_000, 8_000_000, 7_000_000, 6_000_000)))
    first, second = read_top_holders(table(rows))["all"].rows[:2]
    assert (first.shares, first.state, first.pledged) == (600_000_000, state, pledged)
    assert (second.name, second.state) == ("赵一明", "none")


def test_a_state_broken_around_its_number() -> None:
    """605016, 2023: "质 22,340,000 境 / 押 内": the word and the nature share their lines."""
    rows = ("窦宝德 33,614,000 117,649,000 47.34 117,649,000 质 22,340,000 境\n押 内\n自\n然\n人 \n"
            "青岛恩复开金创业\n投资基金合伙企业\n（有限合伙） \n2,910,000 22,010,000 8.86 0 无   \n境\n内\n非\n国\n有\n法\n人 \n"
            "赵家礼 1,939,012 6,786,543 2.73 0 无   \n境\n内\n自\n然\n人")
    read = read_top_holders(table(rows, "股东名称 （全称） 报告期内增减 期末持股数量 比例(%) 持有有限售条件的股份数量 质押、标记或冻结情况 股东性质 股份状态 数量"))["all"]
    assert [(r.name, r.state, r.pledged, r.nature) for r in read.rows[:2]] == [
        ("窦宝德", "pledged", 22_340_000, "境内自然人"), ("青岛恩复开金创业投资基金合伙企业（有限合伙）", "none", None, "境内非国有法人")]


def test_the_last_digit_of_a_pledge_behind_the_page_end() -> None:
    """000584, 2023: "79,239,99", the page end, and "0" on a line of its own."""
    rows = ("无锡哲方 其他 14.99% 114,078,327.00 0 质押 79,239,99\n\f\n哈工智能\n机器人投\n资企业\n（有限合\n伙） \n0 \n冻结 79,239,990 \n"
            "江苏双良\n科技有限\n公司 \n境内非国\n有法人 2.59% 19,722,793.00 0 不适用 0 \n李东璘 境内自然人 1.22% 9,302,800.00 0 不适用 0")
    first = read_top_holders(table(rows))["all"].rows[0]
    assert (first.name, first.state, first.pledged, first.frozen) == ("无锡哲方哈工智能机器人投资企业（有限合伙）", "pledged+frozen", 79_239_990, 79_239_990)


def test_a_pledge_above_the_holding_is_kept_and_marked() -> None:
    rows = SHENZHEN.replace("质押 20,000,000 冻结 5,000,000", "质押 80,000,000")
    first, second = read_top_holders(rows)["all"].rows[:2]
    assert (first.pledged, first.above_holding, second.above_holding) == (80_000_000, True, False)


def test_more_than_ten_holders_and_a_tie_at_the_tenth_place() -> None:
    same = "\n".join(shenzhen(f"张{c}明", 500_000) for c in "一二三")
    read = read_top_holders(table(people(0, 9, shenzhen) + "\n" + same))["all"]
    assert (read.quality, len(read.rows), read.rows_printed, read.tie_at_tenth) == ("complete", 10, 12, True)


BEIJING = "序\n号 股东名称 股东性质 期初持股数 持股变动 期末持股数 期末持股比例% 期末持有限售股份数量 期末持有无限售股份数量"


def test_beijing_with_the_percentage_at_the_start_of_the_period() -> None:
    """920663, 2023: shares and percentage of the start stand before those of the end; the end is meant."""
    rows = ("1 王明祥\n境内自\n然人 47,508,220 46.0351% 47,508,220 46.0351% 47,508,220 0\n2 沈旸\n境内自\n然人 18,500,000 17.9264% 18,500,000 17.9264% 18,500,000 0\n"
            "3\n中国农业银\n行股份有限\n公司 其他 1,728,421 1.6748% 1,402,065 1.3586% 0 1,402,065\n"
            "4 东北证券股份有限公司 国有法人 760,000 0.7364% 1,222,000 1.1841% 0 1,222,000\n5 何瑞芳\n境内自\n然人 0 0.0000% 495,739 0.4804% 0 495,739")
    read = read_top_holders(table(rows, BEIJING))["all"]
    assert [(r.name, r.shares, r.change) for r in read.rows] == [
        ("王明祥", 47_508_220, 0), ("沈旸", 18_500_000, 0), ("中国农业银行股份有限公司", 1_402_065, -326_356), ("东北证券股份有限公司", 1_222_000, 462_000),
        ("何瑞芳", 495_739, None)]


def test_beijing_and_the_number_of_the_next_row() -> None:
    rows = ("4 金建新 境内自然人 7,027,026 0 7,027,026 5.01% 0 7,027,026\n5 周丹 境内自然人 5,258,000 0 5,258,000 3.75% 0 5,258,000\n"
            "6 程鹏 境内自\n然人\n4,880,025 -\n580,000\n4,300,025 3.066% 0 4,300,025\n"
            "7 叶长青 境内自\n然人\n97,596 243,279 340,875 0.243% 0 340,875\n1\n0\n陈萍 境内自\n然人\n106,043 232,962 339,005 0.2417% 0 339,005")
    read = read_top_holders(table(rows, BEIJING))["all"]
    assert [(r.name, r.shares, r.state, r.pledged) for r in read.rows] == [
        ("金建新", 7_027_026, "no_column", None), ("周丹", 5_258_000, "no_column", None), ("程鹏", 4_300_025, "no_column", None),
        ("叶长青", 340_875, "no_column", None), ("陈萍", 339_005, "no_column", None)]


@pytest.mark.parametrize("title", ["子公司前10名股东持股情况", "上年末前10名股东持股情况", "上期末前十名股东持股情况", "前10名股东持股情况（上年）", "报告期初前10名股东持股情况".replace("报告", "")])
def test_a_list_of_another_company_or_day_is_refused(title) -> None:
    other = table("\n".join([shenzhen("子公司甲", 2_000_000), people(0, 9, shenzhen)]), title=title)
    assert read_top_holders(other)["all"].quality == "not_in_text"
    both = read_top_holders(other + SHENZHEN)["all"]
    assert (both.quality, both.rows[0].name) == ("complete", "北京某某控股有限公司")


def test_a_sum_above_a_hundred_is_not_complete() -> None:
    rows = shenzhen("张大山", 97_000_000) + "\n" + people(0, 9, shenzhen)
    read = read_top_holders(table(rows))["all"]
    assert sum(r.percent for r in read.rows) > 100.05
    assert (read.quality, read.note) == ("partly", "percentages add up to more than 100")


@pytest.mark.parametrize("name, wanted", [
    ("香港（中央结算）代理人有限公司", "h_share_nominee"), ("HKSCC NOMINESS LIMITED", "h_share_nominee"), ("HKSCC NOMINEE LIMITED", "h_share_nominee"),
    ("香港中央結算（代理人）有限公司", "h_share_nominee"), ("香港中央結算代理人有限公司", "h_share_nominee"), ("香港中央结算（代理）有限公司", "h_share_nominee"),
    ("香港中央結算有限公司", "northbound"), ("香港中央结算有限公司", "northbound"), ("RAFFLES NOMINEES (PTE) LIMITED", "foreign_institution"),
    ("SHENWAN HONGYUAN NOMINEES (H.K.) LIMITED", "foreign_institution"), ("交银施罗德资管－交银施罗德资管卓远2号集合资产管理计划", "trust_or_plan"),
])
def test_the_spellings_of_the_nominee(name, wanted) -> None:
    assert classify(name, "境外法人")[0] == wanted


@pytest.mark.parametrize("name", ["基金 泰和", "汉盛基金", "易方达中小盘混合"])
def test_funds_are_no_persons(name) -> None:
    assert classify(name, None)[0] == classify(name, "其他")[0] == "mutual_fund"
    assert classify("李成长", "境内自然人")[0] == "natural_person"


@pytest.mark.parametrize("printed, name", [
    ("李五令境内自然人", "李五令"), ("国家机关中国烟草总公司", "中国烟草总公司"), ("[注1]李太杰", "李太杰"), ("（注2）张近东", "张近东"), ("香港中央结算有限公司\uf06d", "香港中央结算有限公司"),
    ("境内国有法人股中国烟草总公司陕西省公司", "中国烟草总公司陕西省公司"), (". 0 0杨国文", "杨国文"), ("陇南众惠投资管理中心（有限合伙）（以下简称“众惠投资”）", "陇南众惠投资管理中心（有限合伙）"),
    ("香港中央结算（代理人）有限公司H股", "香港中央结算（代理人）有限公司"), ("华夏基金－农业银行－华夏中证金融资产管理计划A股", "华夏基金－农业银行－华夏中证金融资产管理计划"),
    ("量石投资有限公司", "量石投资有限公司"), ("无锡天人国际投资有限公司", "无锡天人国际投资有限公司"), ("华宝信托有限责任公司－“辉煌”195号单一资金信托", "华宝信托有限责任公司－“辉煌”195号单一资金信托"),
])
def test_more_marks_beside_a_name(printed, name) -> None:
    row = Holder(1, printed)
    clean_name(row)
    assert row.name == name


def test_the_change_behind_the_state_is_no_contradiction() -> None:
    """601398, 2015: "无 4,170,647,177" is the state and then the change of the holding; one holder has a line for each class."""
    rows = """中央汇金投资有限责任公司 国家 A 股 34.71 123,717,852,951 无 -438,000,000
中华人民共和国财政部 国家 A 股 34.60 123,316,451,864 无 -
香港中央结算有限公司/
香港中央结算代理人有
限公司
（3）
境外法人
A 股 0.09 308,324,177 无 -316,704,584
H 股 24.15 86,059,557,613 未知 38,517,695
中国证券金融股份有限
公司 国有法人 A 股 1.23 4,374,260,086 无 4,170,647,177
中国平安人寿保险股份
有限公司－传统－普通
保险产品
其他 A 股 1.21 4,322,828,137 无 -180,943,273"""
    read = read_top_holders(table(rows, "股东名称 股东性质 股份类别 持股比例（%） 持股总数 质押或冻结的股份数量 报告期内股份增减变动情况"))["all"]
    assert [(r.shares, r.percent, r.state, r.state_shares) for r in read.rows[2:]] == [
        (86_367_881_790, 24.24, "none", None), (4_374_260_086, 1.23, "none", None), (4_322_828_137, 1.21, "none", None)]


def test_digits_of_a_broken_number_inside_a_name() -> None:
    row = Holder(1, "西藏盟烜创业投资管理有限,3公司")
    clean_name(row)
    assert (row.name, row.name_sure) == ("西藏盟烜创业投资管理有限公司", False)
    assert name_doubt("人民,5币普通股60") and name_doubt("BILL & MELINDA GATES FOUNDATION TRUST,81") and not name_doubt("百合花控股有限公司")


# ------------------------------------------------------------------ v6


@pytest.mark.parametrize("above, below, name, state, pledged, frozen", [
    ("质\n徐诚东 30,000,000 30.00 30,000,000 质押 20,000,000 境内自然人", "徐诚东 30,000,000 30.00 30,000,000 冻结 5,500,000 境内自然人",
     "徐诚东", "pledged+frozen", 20_000_000, 5_500_000),
    ("南京某某股权投资基金合伙 30,000,000 30.00 0 质押 20,000,000 境内非国有法人", "南京某某股权投资基金合伙企业（有限合伙） 30,000,000 30.00 0 冻结 3,330,000 境内非国有法人",
     "南京某某股权投资基金合伙企业（有限合伙）", "pledged+frozen", 20_000_000, 3_330_000),
])
def test_one_holder_under_a_garbled_name(above, below, name, state, pledged, frozen) -> None:
    """600766 2017Q1, 300742 2023H1: two lines, one of them with a piece of a cell in the name."""
    header = "股东名称（全称） 期末持股数量 比例(%) 持有有限售条件股份数量 质押或冻结情况 股份状态 数量 股东性质"
    rows = f"{above}\n{below}\n" + people(0, 9, lambda n, s: f"{n} {s:,} {s / 1e6:.2f} 0 未知 0 境内自然人")
    read = read_top_holders(table(rows, header))["all"]
    first = read.rows[0]
    assert (read.quality, len(read.rows), read.rows[1].name) == ("complete", 10, "赵一鸣")
    assert (first.name, first.state, first.pledged, first.frozen) == (name, state, pledged, frozen)


def test_neighbours_with_similar_names_stay_two() -> None:
    header = "股东名称（全称） 期末持股数量 比例(%) 持有有限售条件股份数量 质押或冻结情况 股份状态 数量 股东性质"
    line = "{} 10,000,000 10.00 0 质押 {} 境内非国有法人\n".format
    rows = line("安徽共邦投资有限公司", "9,000,000") + line("安徽元邦投资有限公司", "8,000,000") + people(
        0, 9, lambda n, s: f"{n} {s:,} {s / 1e6:.2f} 0 未知 0 境内自然人")
    assert [r.name for r in read_top_holders(table(rows, header))["all"].rows[:2]] == ["安徽共邦投资有限公司", "安徽元邦投资有限公司"]


def test_a_pledge_in_shares_inside_a_table_in_ten_thousands() -> None:
    """603331 2018A: "270 ... 质押 1,700,000"."""
    lines = [("百达某某集团有限公司", "4,800", 37.14, "无 0", "境内非国有法人"), ("施小某", "1,124.55", 8.70, "无 0", "境内自然人"), ("张启某", "892.5", 6.91, "无 0", "境内自然人"),
             ("阮吉某", "739.55", 5.72, "无 0", "境内自然人"), ("张斌某", "428.4", 3.31, "无 0", "境内自然人"), ("阮卢某", "385", 2.98, "无 0", "境内自然人"),
             ("魏成某", "360", 2.79, "无 0", "境内自然人"), ("史建某", "270", 2.09, "质押 1,700,000", "境内自然人"), ("台州某某投资合伙企业（有限合伙）", "220", 1.70, "无 0", "境内非国有法人"),
             ("杨海某", "162", 1.25, "质押 90", "境内自然人")]
    rows = "\n".join(f"{name} 0 {shares} {percent:.2f} {shares} {state} {nature}" for name, shares, percent, state, nature in lines)
    header = "股东名称（全称） 报告期内增减 期末持股数量 比例(%) 持有有限售条件的股份数量 质押或冻结情况 股份状态 数量 股东性质"
    read = read_top_holders(table(rows, header, title="前 10 名股东持股情况 单位：万股"))["all"]
    assert [(r.shares, r.pledged, r.above_holding) for r in read.rows[7:]] == [(2_700_000, 1_700_000, False), (2_200_000, None, False), (1_620_000, 900_000, False)]


@pytest.mark.parametrize("cells, restricted, state, pledged", [
    ("无 19,793,685 10,206,315", 19_793_685, "blank", None),             # 002703 2021
    ("无 5,000,000 无 无 无", 5_000_000, "none", None),                  # 001979 2016
    ("无 5,000,000 25,000,000 质押 1,000,000", 5_000_000, "pledged", 1_000_000),
    ("减 0 30,000,000 不适用 0", 0, "none", None),                       # 002703 2025
])
def test_a_word_in_the_column_of_the_change(cells, restricted, state, pledged) -> None:
    header = ("股东名称 股东性质 持股比例 报告期末持股数量 报告期内增减变动情况 持有有限售条件的股份数量 持有无限售条件的股份数量 质押或冻结情况 股份状态 数量")
    rows = f"某某控股有限公司 国有法人 30.00% 30,000,000 {cells}\n" + people(0, 9, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,} 100 0 {s:,} 不适用 0")
    first = read_top_holders(table(rows, header))["all"].rows[0]
    assert (first.restricted, first.state, first.pledged) == (restricted, state, pledged)


def test_courts_that_wait_do_not_hide_the_freeze() -> None:
    """000525: 轮候冻结 adds up to more than the holding, 冻结 does not."""
    text = SHENZHEN.replace("冻结 5,000,000 ", "\n冻结 25,000,000\n轮候冻结 1,389,416,244")
    first = read_top_holders(text)["all"].rows[0]
    assert (first.state, first.frozen, first.queued, first.above_holding) == ("pledged+frozen", 25_000_000, 1_389_416_244, False)


def test_the_list_of_a_named_subsidiary_is_refused() -> None:
    for title in ("公司全资子公司某某药业股份有限公司前10名股东持股情况", "控股子公司某某集团的前10名股东持股情况"):
        assert read_top_holders(SHENZHEN.replace("前 10 名股东持股情况", title))["all"].quality != "complete"
    assert read_top_holders(SHENZHEN.replace("前 10 名股东持股情况", "公司有三家子公司。前10名股东持股情况"))["all"].quality == "complete"


@pytest.mark.parametrize("cell, pledged", [("1 14,452,900", 114_452_900), ("1 4,452,900", 14_452_900), ("85", 85)])
def test_the_first_digit_of_a_pledge_apart_from_the_others(cell, pledged) -> None:
    text = table(f"黄某某 境内自然人 60.00% 175,990,025 131,417,004 质押 {cell} \n" + people(
        0, 9, lambda n, s: f"{n} 境内自然人 {s / 2933167.08:.2f}% {s:,} 0 不适用 0"))
    assert read_top_holders(text)["all"].rows[0].pledged == pledged


def test_a_column_of_pledged_shares_without_a_column_of_the_state() -> None:
    """000703 2018H1: the only number of the line stands in the column of the pledge."""
    header = "股东名称 股东性质 持股比例 持股数量 持有有限售条件的股份数量 质押股份数量"
    rows = ("某某集团有限公司 境内非国有法人 30.00% 30,000,000  20,000,000\n某某投资有限公司 境内非国有法人 8.00% 8,000,000 7,000,000\n"
            + people(0, 8, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,}"))
    one, two = read_top_holders(table(rows, header))["all"].rows[:2]
    assert (one.restricted, one.state, one.pledged) == (None, "pledged", 20_000_000)
    assert (two.restricted, two.pledged) == (7_000_000, None)


@pytest.mark.parametrize("printed, name, doubt", [
    ("1深圳市某某投资基金管理有限公司", "深圳市某某投资基金管理有限公司", False), ("%2刘家诚", "刘家诚", False), ("%0无0境内非国有法人郑坚江", "郑坚江", False),
    ("626投資控股有限公司", "626投資控股有限公司", False), ("3W GLOBAL FUND", "3W GLOBAL FUND", False), ("1461565 ONTARIO LTD", "1461565 ONTARIO LTD", False),
    ("财政部2", "财政部", False), ("全国社会保障基金理事会2，4（社保基金会）", "全国社会保障基金理事会", False), ("香港中央结算（代理人）有限公司（附注2）", "香港中央结算（代理人）有限公司", False),
    ("及司法轮候冻结李霞", "李霞", False), ("主要系保证金增加合同负债", "主要系保证金增加合同负债", True), ("①", "①", True), ("报告期初数", "报告期初数", True),
    ("海航资本集团有限公司", "海航资本集团有限公司", False), ("某某集团有限公司－可交换公司债券质押专户", "某某集团有限公司－可交换公司债券质押专户", False),
    ("中国南方航空集团有限公司（以下简称南航集团）", "中国南方航空集团有限公司", False), ("兖矿集团有限公司（兖矿集团）", "兖矿集团有限公司", False),
    ("宁波某某投资合伙企业（有限合伙）", "宁波某某投资合伙企业（有限合伙）", False), ("富士通（中国）有限公司", "富士通（中国）有限公司", False),
])
def test_text_of_the_table_in_a_name(printed, name, doubt) -> None:
    row = Holder(1, printed)
    clean_name(row)
    assert (row.name, name_doubt(row.name)) == (name, doubt)


@pytest.mark.parametrize("name, nature, wanted", [
    ("HKSC NOMINEES LIMITED", "境外法人", "h_share_nominee"), ("某某股份有限公司未确认持有人证券专用账户", "境内非国有法人", "account"),
    ("未明确持有人", "其他", "account"), ("某某股份有限公司未确权股份托管账户", "其他", "account"),
    ("某某特殊钢股份有限公司破产企业财产处置专用账户", "其他", "other_company"),
    ("中国某某交通有限公司", "境外法人", "foreign_institution"), ("上海商业银行有限公司", "境外法人", "foreign_institution"),
    ("深圳某某资本管理有限公司－某某逆向证券投资基金", "其他", "private_fund"), ("宁波某某资产管理中心（有限合伙）－融通5号证券投资基金", "其他", "private_fund"),
    ("北京某某投资基金管理有限公司－泽泉六号证券投资基金", "其他", "private_fund"), ("广东某某投资管理有限责任公司－尚泰1号证券投资基金", "其他", "private_fund"),
    ("中国银行－华夏回报二号证券投资基金", "其他", "mutual_fund"), ("交通银行－易方达科讯股票型证券投资基金", "其他", "mutual_fund"),
    ("上海东方证券资产管理有限公司－东方红睿丰证券投资基金", "其他", "mutual_fund"), ("某某基金管理有限公司－社保核心证券投资基金", "其他", "mutual_fund"),
    ("富士通（中国）有限公司", "境外法人", "other_company"), ("上海世茂企业发展有限公司", "境外法人", "other_company"), ("李峰", "国有法人", "natural_person"),
    ("上海某某有限公司（香港）", "境外法人", "foreign_institution"),
])
def test_the_name_decides_before_the_nature(name, nature, wanted) -> None:
    assert classify(name, nature)[0] == wanted


REPORTS = pd.DataFrame({"symbol": "600001.SH", "announcement_id": ["r1", "r2", "r3"], "report_period": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30"]),
                        "ann_date": pd.to_datetime(["2020-04-30", "2020-08-30", "2020-10-30"]), "available_at": pd.to_datetime(["2020-05-01", "2020-08-31", "2020-10-31"])})
H_SHARES = pd.DataFrame({"symbol": "600001.SH", "effective_date": pd.to_datetime(["2015-01-01"]), "notice_date": pd.to_datetime(["2015-01-01"]),
                         "total_shares": [300e6], "h_shares": [100e6], "b_shares": [None]})


def settled(rows: list[tuple], capital: pd.DataFrame = H_SHARES, reports: pd.DataFrame = REPORTS) -> list[str]:
    """``rows``: (report, list, rank, name, nature, shares, printed class of shares)."""
    frame = pd.DataFrame(rows, columns=["announcement_id", "list", "rank", "name", "nature", "shares", "share_classes"]).assign(name_sure=True)
    return holder_classes.settle_classes(frame, reports, capital)["holder_class"].tolist()


def test_a_holder_keeps_its_class_from_report_to_report() -> None:
    """002636: the nature of one company changes four times, the company does not."""
    one = [(r, "all", 1, name, nature, 9_000_000, None) for r, name, nature in (
        ("r1", "金安某某科技集團有限公司", "境外法人"), ("r2", "金安某某科技集团有限公司", "境内非国有法人"), ("r3", "#金安某某科技集团有限公司", "国有法人"))]
    assert settled(one) == ["foreign_institution"] * 3
    two = [(r, "all", 1, "某某有限公司", nature, 9_000_000, None) for r, nature in (("r1", "其他"), ("r2", "国有法人"), ("r3", "境内非国有法人"))]
    # "其他" beside a company says nothing, so the first nature that says something decides from there on
    assert settled(two) == ["other_company", "state", "state"]
    three = [(r, "all", 1, "某某有限公司", nature, 9_000_000, None) for r, nature in (("r1", "境内非国有法人"), ("r2", "国有法人"), ("r3", None))]
    assert settled(three) == ["other_company"] * 3 and settled(three[1:]) == ["state"] * 2
    four = [(r, "all", 1, "怡珀新能源", nature, 9_000_000, None) for r, nature in (("r1", "其他"), ("r2", "境内非国有法人"))]
    assert settled(four) == ["unknown", "other_company"]            # what no rule knew is not handed on
    # the first period came out last: it has no part in the others, and they are no earlier lists for it
    late = REPORTS.assign(available_at=pd.to_datetime(["2021-05-01", "2020-08-31", "2020-10-31"]))
    assert settled(two, reports=late) == ["other_company", "state", "state"]
    assert settled(one, reports=late) == ["foreign_institution", "other_company", "other_company"]


def test_the_clearing_house_with_and_without_its_word() -> None:
    house = "香港中央结算有限公司"
    line = lambda shares, name=house, r="r1", kind="all", rank=1, printed=None: (r, kind, rank, name, "境外法人", shares, printed)  # noqa: E731
    assert settled([line(99_000_000)]) == ["h_share_nominee"] and settled([line(99_000_000)], H_SHARES.assign(h_shares=None)) == ["northbound"]
    assert settled([line(9_000_000)]) == ["northbound"]
    assert settled([line(70_000_000)]) == ["h_share_nominee"]                                       # 35 % of the A shares: not allowed
    assert settled([line(50_000_000)]) == ["hkscc_unclear"]
    assert settled([line(50_000_000, "香港中央结算（代理人）有限公司"), line(45_000_000, rank=2)]) == ["h_share_nominee", "northbound"]
    assert settled([line(50_000_000), line(50_000_000, kind="free", printed="境外上市外资股")]) == ["h_share_nominee"] * 2
    assert settled([line(50_000_000), line(50_000_000, kind="free", printed="人民币普通股")]) == ["northbound"] * 2
    # one line that adds both, and the next report prints no class of shares
    assert settled([line(99_000_000), line(99_000_000, kind="free", printed="境外上市外资股+人民币普通股"), line(98_000_000, r="r2")]) == ["hkscc_unclear"] * 3
    # settled by the report before
    assert settled([line(50_000_000, kind="free", printed="境外上市外资股"), line(51_000_000, r="r2")]) == ["h_share_nominee"] * 2
    assert settled([line(51_000_000), line(50_000_000, r="r2", kind="free", printed="境外上市外资股")]) == ["hkscc_unclear", "h_share_nominee"]


def test_the_h_shares_are_those_published_by_then() -> None:
    later = H_SHARES.assign(notice_date=pd.Timestamp("2020-09-15"), effective_date=pd.Timestamp("2020-06-01"))
    rows = [(r, "all", 1, "香港中央结算有限公司", "境外法人", 99_000_000, None) for r in ("r1", "r2", "r3")]
    assert settled(rows, later) == ["northbound", "northbound", "h_share_nominee"]


def test_two_classes_of_shares_with_the_same_number_are_two_lines() -> None:
    """``share_classes`` belongs to what makes two lines the same: A and H shares of one holder are added, not dropped."""
    from quantagent.data.ashare.top_holders import _join_repeats
    others = [Holder(1, f"赵{c}明", shares=900_000 - n, percent=0.9) for n, c in enumerate("一二三四五六七八九")]
    for classes, joined in ((("人民币普通股", "境外上市外资股"), 0), (("人民币普通股", "人民币普通股"), 1)):
        rows = [Holder(1, "某某有限公司", shares=5_000_000, percent=5.0, share_classes=c) for c in classes] + list(others)
        assert _join_repeats(rows) == joined and len(rows) == 11 - joined


def test_a_manager_and_its_product_are_two_holders() -> None:
    """1203407509: the same number of shares, and one name is the start of the other."""
    from quantagent.data.ashare.top_holders import one_name
    assert one_name("上海某某投资管理有限公司", "上海某某投资管理有限公司－长安天迪定增1号基金") is None
    assert one_name("质徐诚东", "徐诚东") == ("徐诚东", "质") and one_name("安徽共邦", "安徽元邦") is None


def test_a_digit_between_a_number_and_its_class_makes_no_second_row() -> None:
    """1207602765: "4,502,098 / 1 / 人民币普通股 4,502,098" at the end of a page, and the name goes on behind it."""
    funds = "".join(f"{n}基金－农业银行－{n}中证金融资\n产管理计划 \n4,502,098 人民币普通股 4,502,098 \n" for n in ("南方", "中欧", "博时", "大成"))
    free = ("中央汇金资产管理有限责任公司 13,214,336 人民币普通股 13,214,336 \n工银瑞信基金－农业银行－工银瑞信中 4,502,098\n1 \n人民币普通股 4,502,098 \n"
            "\n\x0c某某股份有限公司 2020 年第一季度报告全文 \n 5 \n证金融资产管理计划 \n" + funds)
    read = read_top_holders(both(free))["free"]
    assert [r.name for r in read.rows[1:3]] == ["工银瑞信基金－农业银行－工银瑞信中证金融资产管理计划", "南方基金－农业银行－南方中证金融资产管理计划"]


@pytest.mark.parametrize("above, below, wanted", [
    ("唯赛勃环保材料控", "股有限公司人汕头市某某管理合伙企业(有限合伙)", ("唯赛勃环保材料控股有限公司", "汕头市某某管理合伙企业(有限合伙)")),        # 688718 2022H1
    ("杭州某某达控", "集团有限公司人2陈某", ("杭州某某达控股集团有限公司", "陈某")), ("山东某某企业管理咨境内非", "询服务有限公司国有法人中国银行", ("山东某某企业管理咨询服务有限公司", "中国银行")),
    ("中央汇金资产管理未", "有限责任公司知谢某", ("中央汇金资产管理有限责任公司", "谢某")),
    ("中国一拖集团有限公司HKSCC NOMINEES", "LIMITED", ("中国一拖集团有限公司", "HKSCC NOMINEES LIMITED")),                                  # 601038 2018H1
    ("上海某某投资", "合伙企业（有限合伙）深圳市某某投资有限公司", ("上海某某投资合伙企业（有限合伙）", "深圳市某某投资有限公司")),
    ("湖南某某投资基金合伙企业", "（有限合伙）10江某某", ("湖南某某投资基金合伙企业（有限合伙）", "江某某")),
    ("上海某某管理合伙企业", "（有限合伙）－某某精选基金", ("上海某某管理合伙企业", "（有限合伙）－某某精选基金")),
    ("北京某某有限公司", "有限公司上海某某有限公司", ("北京某某有限公司", "有限公司上海某某有限公司")),
    ("鑫芯（香港）投资有限公司（Xinxin（Hongkong）Capital Co., Limited）", "UBS AG", ("鑫芯（香港）投资有限公司（Xinxin（Hongkong）Capital Co., Limited）", "UBS AG")),
])
def test_pieces_of_a_name_go_back_to_their_row(above, below, wanted) -> None:
    from quantagent.data.ashare.top_holders import move_ends
    rows = [Holder(1, above), Holder(2, below)]
    move_ends(rows)
    assert (rows[0].name, rows[1].name) == wanted


def test_a_latin_name_glued_to_a_chinese_one_is_no_sure_name() -> None:
    assert name_doubt("深圳市某某投资有限公司BARCLAYS") and name_doubt("LIMITED")
    assert not name_doubt("鑫芯（香港）投资有限公司（Xinxin（Hongkong）Capital Co., Limited）") and not name_doubt("GUOTAI JUNAN SECURITIES（HONG KONG）LIMITED")


@pytest.mark.parametrize("read, name, nature", [
    ("中国某某有限公司国有法人A股、H股", "中国某某有限公司", "国有法人"), ("张某某境内自然人26.45%", "张某某", "境内自然人"), ("宝某集团有限公司国有法人股东", "宝某集团有限公司", "国有法人"),
    ("无境外法人全国社会保障基金理事会", "全国社会保障基金理事会", "境外法人"), ("安徽某某投资. 140,628,500.不适用0集团有限公司", "安徽某某投资集团有限公司", None),
    ("无邢某某境内自然人", "邢某某", "境内自然人"), ("香港某某集团有限公司冻结23,888,245", "香港某某集团有限公司", None),
])
def test_cells_beside_a_name_are_taken_off(read, name, nature) -> None:
    from quantagent.data.ashare.top_holders import clean_name
    row = Holder(1, read)
    clean_name(row)
    assert (row.name, row.nature) == (name, nature) and not name_doubt(row.name)


@pytest.mark.parametrize("read, name", [
    ("安徽某某集团有限责任公司（以下简称“某某集团（附注1）”）", "安徽某某集团有限责任公司"), ("SAP SE（原名称为“SAP AG”）", "SAP SE"),
    ("奇某（北京）基金管理有限公司（曾用名：奇某（北京）投资管理有限公司）－北京奇某投资合伙企业（有限合伙）", "奇某（北京）基金管理有限公司－北京奇某投资合伙企业（有限合伙）"),
    ("上海某某中心（有限合伙）【曾用名：宁波某某合伙企业（有限合伙）】", "上海某某中心（有限合伙）"), ("UBS AG A股", "UBS AG"), ("某某证券股份有限公司3 A股", "某某证券股份有限公司"),
    ("中国人寿保险股份有限公司－传统－普通保险产品－005L－CT001沪A股", "中国人寿保险股份有限公司－传统－普通保险产品－005L－CT001沪"), ("朱某注2", "朱某"),
    ("瑞银环球资产管理（新加坡）－瑞银卢森堡机构中国A股", "瑞银环球资产管理（新加坡）－瑞银卢森堡机构中国A股"), ("上海某某（集团）有限公司（*注2）", "上海某某（集团）有限公司"),
])
def test_former_names_classes_and_notes_are_no_part_of_a_name(read, name) -> None:
    from quantagent.data.ashare.top_holders import clean_name
    row = Holder(1, read)
    clean_name(row)
    assert row.name == name


def test_h_shares_on_a_line_of_their_own_belong_to_the_holder_above() -> None:
    """000063: the percentage is that of both classes."""
    rows = "".join(f"{n}、某某基金{'一二三四五六七八九十'[n - 1]}号 其他 {p}% {round(p * 47_835_000):,} A 股 - 无 \n" for n, p in zip(range(3, 11), (1.61, 1.15, 0.88, 0.87, 0.83, 0.81, 0.62, 0.53)))
    text = ("前10名股东持股情况\n股东名称 股东性质 持股比例 报告期末持股数量（股） 股份类别 持有有限售条件股份数量（股） 质押、标记或冻结的股份数量（股） \n"
            "1、中兴某某有限公司 境内一般法人 20.09% 958,940,400 A 股 - 无 \n2,038,000\n注 1 H 股 \n2、香港中央结算代理人有限公司 外资股东 15.73% 752,355,332 H 股 - 未知 \n" + rows)
    found = read_top_holders(text)["all"]
    assert [(r.name, r.shares, r.state) for r in found.rows[:2]] == [("中兴某某有限公司", 960_978_400, "none"), ("香港中央结算代理人有限公司", 752_355_332, "unknown")]
    assert found.quality == "complete"


def test_a_dash_before_the_free_shares_is_no_minus() -> None:
    """920924 2023: 境内 "-  3,095,205 - -": none restricted, all free, and no pledge."""
    from quantagent.data.ashare.top_holders import _assign, _Tail
    row = Holder(1, "浙江某某有限公司", shares=3_095_205)
    _assign(row, _Tail(numbers=[-3_095_205, None, None]), ("nature", "start", "shares", "change", "percent", "restricted", "unrestricted", "state"), [3_095_205, None])
    assert (row.state, row.restricted) == ("none", None)


# ------------------------------------------------------------------ v7

def test_a_and_h_shares_on_one_line_are_one_holder() -> None:
    """601328 2019 to 2020: the class of shares stands before the nature, and the second class follows without a name."""
    rows = ("中华人民共和国财政部 13,178,424,446 17.75 无 - A 股 国家 4,553,999,999 6.13 无 - H 股 \n香港中央结算（代理人）有限公司 14,968,942,755 20.16 未知 - H 股 境外法人 \n"
            "香港上海汇丰银行有限公司 13,886,417,698 18.70 无 - H 股 境外法人 \n全国社会保障基金理事会 1,134,886,185 1.53 无 - A 股 国家 1,405,555,555 1.89 无 - H 股 \n"
            + "".join(f"某某{c}投资集团公司 {s:,} {s / 742_627_266.45:.2f} 无 - A 股 国有法人 \n" for c, s in zip("一二三四五六", range(2_222_588_791, 700_000_000, -250_000_000))))
    found = read_top_holders(table(rows, "股东名称 期末持股数量（股） 比例（%） 质押或冻结情况 股份状态 数量 股份类别 股东性质"))["all"]
    assert [(r.name, r.shares, r.percent, r.nature) for r in found.rows[:5]] == [
        ("中华人民共和国财政部", 17_732_424_445, 23.88, "国家"), ("香港中央结算（代理人）有限公司", 14_968_942_755, 20.16, "境外法人"),
        ("香港上海汇丰银行有限公司", 13_886_417_698, 18.7, "境外法人"), ("全国社会保障基金理事会", 2_540_441_740, 3.42, "国家"),
        ("某某一投资集团公司", 2_222_588_791, 2.99, "国有法人")]
    assert found.quality == "complete" and len(found.rows) == 10


def test_a_class_of_shares_in_front_of_the_number_is_no_holder() -> None:
    """601818: the H shares of the holder above, behind a dash or the change of the period."""
    rows = ("某某光大集团股份公司 境内法人 \n- A 股 24,000,000 24.00 - \n1,610,000 H 股 3,000,000 3.00 - \n某某再保险股份有限公司 境内法人 \n-196,618 A 股 9,000,000 9.00 - \n- H 股 1,000,000 1.00 - \n"
            + people(0, 8, lambda n, s: f"{n} 境内自然人 - A 股 {s:,} {s / 1e6:.2f} - "))
    found = read_top_holders(table(rows, "股东名称 股东性质 \n报告期内增减 \n股份 \n类别 \n持股数量 \n持股 \n比例 \n质押或冻结 \n的股份数量"))["all"]
    assert [(r.name, r.shares, r.percent, r.state) for r in found.rows[:2]] == [
        ("某某光大集团股份公司", 27_000_000, 27.0, "none"), ("某某再保险股份有限公司", 10_000_000, 10.0, "none")]
    assert found.quality == "complete" and not any("股" == r.name[-1:] or r.shares is None for r in found.rows)


def test_a_class_of_shares_behind_a_page_end_keeps_the_names_apart() -> None:
    """600547, 600028: "国投 A 股 1.14 / page end / 中国人寿…沪 / A 股 0.44"."""
    rows = (people(0, 5, lambda n, s: f"{n} A 股 {s:,} {s / 1e6:.2f} - 无 - ") + "\n\f\n某某人寿保险股份有限公司－传\n统－普通保险产品\nA 股 800,000 0.80 - 无 - \n"
            + people(6, 4, lambda n, s: f"{n}明 A 股 {s - 100_000:,} {(s - 100_000) / 1e6:.2f} - 无 - "))
    found = read_top_holders(table(rows, "股东名称 持股数量（股） 持股比例(%) 持有有限售条件股份数量（股） 质押、标记或冻结情况 股份状态 数量"))["all"]
    assert [r.name for r in found.rows[4:7]] == ["周一鸣", "某某人寿保险股份有限公司－传统－普通保险产品", "郑一鸣明"]


def test_a_header_in_disorder_does_not_move_the_nature() -> None:
    """000657: the header names the nature last, the rows print it first."""
    rows = "某某五矿股份有限公司 国有法人 30.60% 30,600,000 0 不适用 0 \n国新某某有限公司 国有法人 3.83% 3,830,000 0 不适用 0 \n" + people(0, 8, shenzhen)
    found = read_top_holders(table(rows, "股东名称 股东 持股比例 持股数量 持有有限售条件的股 质押、标记或冻结情况\n性质 （%） 份数量 股份状\n态 数量"))["all"]
    assert [(r.name, r.nature, r.name_sure) for r in found.rows[:2]] == [("某某五矿股份有限公司", "国有法人", True), ("国新某某有限公司", "国有法人", True)]


def test_a_word_in_the_cell_of_the_state_is_no_holder() -> None:
    """920284 and 600936 print 有, 601838 prints 否."""
    header = "股东名称 期末持股数量 比例(%) 持有有限售条件股份数量 质押或冻结情况 股东性质 股份状态 数量"
    line = lambda n, s, state="无": f"{n} {s:,} {s / 1e6:.2f}% {s:,} {state} 国有法人\n"  # noqa: E731
    found = read_top_holders(table(line("某某电视台", 9_000_000) + line("某某广播台", 8_000_000, "有  8,000,000") + "".join(
        line(f"第{c}电视台", 900_000 - 10_000 * k) for k, c in enumerate("一二三四五六七八")), header))["all"]
    assert found.quality == "complete" and [r.rank for r in found.rows] == list(range(1, 11))
    assert [(r.state, r.pledged, r.state_shares) for r in found.rows[:3]] == [("none", None, None), ("number_without_a_word", None, 8_000_000), ("none", None, None)]
    found = read_top_holders(table("".join(f"{n}\n" + line(name, 9_000_000 - n * 100_000, "否") for n, name in enumerate(
        ["某某金融控股集团有限公司", "HONG LEONG BANK BERHAD", *(f"第{c}电视台" for c in "一二三四五六七八")], 1)), header))["all"]
    assert found.rows[1].name == "HONG LEONG BANK BERHAD" and {(r.state, r.name_sure) for r in found.rows} == {("none", True)}


def test_a_line_left_out_makes_a_short_list_no_complete_one() -> None:
    from quantagent.data.ashare.top_holders import Reading, _grade
    rows = lambda count: [Holder(n, f"第{n}电视台" if n != 2 else "A股", shares=None if n == 2 else 1_000_000 - n, percent=1.0) for n in range(1, count + 1)]  # noqa: E731
    for count, quality, last in ((11, "complete", 10), (10, "partly", 9)):
        reading = Reading("all")
        _grade(reading, rows(count))
        assert (reading.quality, reading.rows[-1].rank, reading.rows[1].name) == (quality, last, "第3电视台")


def test_two_words_with_a_number_each_below_each_other() -> None:
    """600928 2023: 质押 / 冻结 / 61,208,188 / 75,208,188, and the nature is one of shares (法人股)."""
    header = "股东名称 期末持股数量 比例(%) 持有有限售条件股份数量 质押或冻结情况 股东性质 股份状态 数量"
    rows = ("某某控股集团有限\n公司 75,208,188 7.52 0 \n质押\n冻结\n61,208,188\n75,208,188\n境内非国\n有法人股\n西安某某有限公司 66,666,659 6.67 0 无 -\n境内国有法\n人股\n"
            "某某风险投资有限\n公司 50,000,000 5.00 0\n质押 40,000,000 境内国有法\n人股冻结 45,000,000\n" + people(0, 7, lambda n, s: f"{n} {s * 10:,} {s / 1e6:.2f} 0 无 - 境内自然人"))
    found = read_top_holders(table(rows, header))["all"]
    assert [(r.name, r.nature, r.state, r.pledged, r.frozen) for r in found.rows[:3]] == [
        ("某某控股集团有限公司", "境内非国有法人", "pledged+frozen", 61_208_188, 75_208_188), ("西安某某有限公司", "境内国有法人", "none", None, None),
        ("某某风险投资有限公司", "境内国有法人", "pledged+frozen", 40_000_000, 45_000_000)]


def test_a_nature_woven_into_a_fund_leaves_a_doubtful_name() -> None:
    row = Holder(6, "中国基工商银行股份有限公司－某某混合型证券投资基金金、理财产品7")
    clean_name(row)
    assert (row.name, row.nature, row.name_sure) == ("中国工商银行股份有限公司－某某混合型证券投资基金", "基金、理财产品", False)


BELOW = "持股5%以上的股东或前十名股东是否存在质押、司法冻结股份 \n{} \n"
SMALL = "序号 股东名称 期末持有的质押股份数量 期末持有的司法冻结股份数量 \n1 某某控股\n集团有限公司 6,500,000 0 \n2 李四 {} \n合计 {} \n"


@pytest.mark.parametrize("below, first, second, third", [
    (BELOW.format("□是 √否"), ("none", None), ("none", None), "none"), ("", ("no_column", None), ("no_column", None), "no_column"),
    (BELOW.format("□适用 √不适用"), ("none", None), ("none", None), "none"),
    (BELOW.format("√是 □否") + SMALL.format("0 100,000", "6,500,000 100,000"), ("pledged", 6_500_000), ("frozen", None), "none"),
    (BELOW.format("√是 □否") + SMALL.format("100,000", "6,500,000 100,000"), ("pledged", 6_500_000), ("number_without_a_word", None), "no_column"),
    (BELOW.format("√是 □否") + SMALL.format("0 100,000", "9,500,000 100,000"), ("pledged", 6_500_000), ("frozen", None), "no_column"),     # somebody is missing
])
def test_pledges_that_stand_below_the_list(below, first, second, third) -> None:
    """Beijing's quarters: the list has no column of the state."""
    from quantagent.data.ashare.top_holders import pledges_below
    rows = [Holder(1, "某某控股集团有限公司", shares=39_550_205, state="no_column"), Holder(2, "李四", shares=900_000, state="no_column"), Holder(3, "王五", shares=800_000, state="no_column")]
    pledges_below(below, rows)
    assert [(r.state, r.pledged) for r in rows[:2]] == [first, second] and rows[2].state == third
    printed = [Holder(1, "某某", shares=5, state="pledged")]
    pledges_below(below, printed)
    assert printed[0].state == "pledged"                            # a column of the list itself counts


def test_a_line_above_the_limit_of_holders_abroad_is_the_nominees() -> None:
    """All holders abroad together may have 30 % of the A shares."""
    assert holder_classes.LIMIT_ABROAD == 0.30
    assert [holder_classes.by_size(0.1, a) for a in (0.2999, 0.3001)] == ["northbound", "h_share_nominee"]


def test_a_broken_number_moves_the_total_only_by_a_little() -> None:
    from quantagent.data.ashare.top_holders import _near, _Pair
    pair = lambda shares: _Pair(0, 1, shares, 50.0, 2, "ps", True)  # noqa: E731
    assert [_near(pair(n), 1e8) for n in (50_240_000, 49_760_000, 50_260_000, 49_740_000)] == [True, True, False, False]


def test_h_shares_behind_a_page_end_and_a_list_with_a_nameless_line() -> None:
    """601328 2023: the A shares end the page, the H shares begin the next. What only lacks its name there is no second class."""
    header = "股东名称 报告期内增减（股） 期末持股数量（股） 比例(%) 股份类别 质押或冻结情况 股东性质"
    line = "{} – {:,} {:.2f} {} 无 {}\n".format
    for klass, quality, named in (("H 股", "complete", 10), ("A股", "partly", 9)):
        text = line("某某理事会", 31_000_000, 31, "A股", "国家") + "\f\n" + line("", 8_000_000, 8, klass, "") + people(0, 9, lambda n, s: line(n, s, s / 1e6, "A股", "境内自然人"))
        found = read_top_holders(table(text, header))["all"]
        assert (found.quality, found.rows[0].shares) == (quality, 39_000_000 if klass == "H 股" else 31_000_000)
        assert sum(bool(r.name) for r in found.rows[:10]) == named


def test_a_piece_of_a_broken_number_is_no_percentage() -> None:
    """002073: "1.23% 1 1,724,800" is 11,724,800, not 1 % and 1,724,800; 688468: "45,42 / 1,070" is not 4 % and 5,421,070."""
    big = people(0, 4, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,} 0\n")
    text = big + "".join(f"某某{c}有限公司 境内非国有法人 1.23% 1 ,230,000 0\n" for c in "一二三四五六").replace("1 ,230,000", "1 1,230,000").replace("1.23%", "11.23%")
    rows = read_top_holders(table(text, "股东名称 股东性质 持股比例 持股数量 持有有限售条件的股份数量"))["all"].rows
    assert [(r.shares, r.percent) for r in rows[4:]] == [(11_230_000, 11.23)] * 6
    text = "".join(f"某某{c}有限公司\n境内\n法人\n45,42\n1,070\n11.\n33\n45,421,07\n0 无 0\n" for c in "一二三四五六七八九十")
    found = read_top_holders(table(text, "股东名称 股东性质 持股数量 持股比例(%) 持有有限售条件股份数量 质押、标记或冻结情况"))["all"]
    assert not [r for r in found.rows if r.shares not in (None, 45_421_070)]


def test_the_last_digit_of_a_percentage_and_the_mark_of_a_footnote_are_no_restricted_shares() -> None:
    """688071 "7.5 / 4 5,495,850", 603158 "51.0 / 0 / 54,400,000", and "112,262,400 (3) 35,081,100" with the mark as a number."""
    header = "股东名称 股东性质 持股数量 持股比例(%) 持有有限售条件股份数量 质押、标记或冻结情况"
    text = "某甲 境内自然人 51,000,000 51.0\n0 \n50,000,000 无 0\n某乙 境内自然人 15,540,000 15.5\n4 15,540,000 无 0\n某丙 境内自然人 9,870,000 9.87\n3 \n9,000,000 无 0\n"
    rows = read_top_holders(table(text + people(3, 7, lambda n, s: f"{n} 境内自然人 {s:,} {s / 1e6:.2f} 0 无 0\n"), header))["all"].rows
    assert [(r.percent, r.restricted) for r in rows[:4]] == [(51.0, 50_000_000), (15.54, 15_540_000), (9.87, 9_000_000), (rows[3].percent, 0)]


def test_a_state_broken_over_lines_is_no_part_of_a_name() -> None:
    """920690: "未质押或司法 0 / 有法 / 人 / 冻结"."""
    text = people(0, 9, lambda n, s: f"{n} 境内自然人 {s / 1e6:.2f}% {s:,} 无\n") + "瑞众投资或司法 境内非国有法人 0.10% 100,000 无\n"
    last = read_top_holders(table(text, "股东名称 股东性质 持股比例 持股数量 质押或冻结情况"))["all"].rows[-1]
    assert (last.name, last.name_sure) == ("瑞众投资", True)


def test_the_number_of_the_next_row_is_no_percentage() -> None:
    """920942: "5,508,000 1,836,000" ends the second row, and the 3 of the third stands alone on its line."""
    line = lambda n, name, s: f"{n}\n{name} \n境内非国有法人 {s:,} 0 {s:,} {s / 1e6:.2f}% {s - 3_000_000:,} 3,000,000\n"  # noqa: E731
    text = "".join(line(n, f"某某{c}有限公司", 12_000_000 - 500_000 * n) for n, c in enumerate("一二三四五六七八九十", 1))
    found = read_top_holders(table(text, "股东 名称 股东 性质 期初持股数 持股 变动 期末持股数 期末持股比例% 期末持有限售股份数量 期末持有无限售股份数量"))["all"]
    assert [r.name for r in found.rows] == [f"某某{c}有限公司" for c in "一二三四五六七八九十"] and found.quality == "complete"
