"""Reading earnings previews and flash results from the notice: short made-up texts, one for each form."""
from __future__ import annotations

import signal

import pandas as pd
import pytest

from quantagent.data.ashare import earnings_events as events
from quantagent.data.ashare.guidance_values import (notice_kind, notice_period, read_flash, read_preview, title_mark,
                                                     title_on_the_day)

T = "2016年度业绩预告"
FIX = "2016年度业绩预告修正公告"
TABLE = "一、本期业绩预计情况 1、业绩预告期间：2016年1月1日至2016年12月31日 2、预计的业绩："
ROW = " 项目 本报告期 上年同期 归属于上市公司股东的净利润 "


@pytest.mark.parametrize("text, title, prior, status, expected", [
    # one amount, a range, a loss, a range from loss to profit
    ("预计2016年度实现归属于上市公司股东的净利润为500万元左右。", T, None, "OK", (5e6, 5e6)),
    (TABLE + "扭亏为盈" + ROW + "盈利：500 万元~900 万元 亏损：73.16 万元 基本每股收益", T, None, "OK", (5e6, 9e6)),
    (TABLE + "亏损" + ROW + "亏损：1,000万元–1,500万元 盈利：200万元 基本每股收益", T, None, "OK", (-1.5e7, -1e7)),
    (TABLE + "扭亏为盈" + ROW + "盈利：-300 万元-700 万元 -4,426,900 元 基本每股收益", T, None, "OK", (-3e6, 7e6)),
    ("预计2016年年度经营业绩将出现亏损，实现归属于上市公司股东的净利润为-1.3亿元到-1.1亿元。", T, None, "OK", (-1.3e8, -1.1e8)),
    # last year's column comes first
    (ROW + "比上年同期下降：190%～220% \n盈利：221 万元 \n亏损：-200 万元～-265 万元", T, 2_211_862.0, "OK", (-2.65e6, -2.0e6)),
    # one end equals last year's profit
    (ROW + "比上年同期下降 0%-30% 盈利：1068 万元 盈利：748 万元—1068 万元", T, 1.068e7, "OK", (7.48e6, 1.068e7)),
    # 净利润 stands above the row of the parent's shareholders
    ("净利润 盈利：105.00 亿元–110.00 亿元 归属于上市公司股东的净利润 盈利：102.00 亿元–107.00 亿元", T, 8.29e8, "OK", (1.02e10, 1.07e10)),
    # only the change is told
    ("预计公司 2016 年度归属于上市公司股东的净利润较上年同期增长 55%--65%。", T, 979e6, "OK", (1.51745e9, 1.61535e9)),
    ("预计归属于上市公司股东的净利润与上年同期相比，将增加 13,136 万元到17,178 万元，同比增加130%到 170%。", T, 101_046_700.0, "OK",
     (232_406_700.0, 272_826_700.0)),
    ("预计公司 2016 年度归属于上市公司股东的净利润较上年同期增长 55%--65%。", T, None, "GROWTH_ONLY", (None, None)),
    ("预计2016年度归属于上市公司股东的净利润与上年同期相比，将减少50%以上。", T, 1e7, "ONE_SIDED", (None, 5e6)),
    ("预计2016年度实现归属于上市公司股东的净利润不超过800万元。", T, None, "ONE_SIDED", (None, 8e6)),
    ("预计公司2016年度实现归属于母公司的净利润是上年同期的350%～400%。", T, 1e7, "OK", (3.5e7, 4e7)),
    ("经初步测算，2016年度归属于上市公司股东的净利润预计有1.8亿元左右的亏损。", T, None, "OK", (-1.8e8, -1.8e8)),
    # a dash that is not "to": the second cell is last year's loss
    (ROW + "约 -2,000 万元 -2,846 万元 约-30% 基本每股收益", T, None, "OK", (-2e7, -2e7)),
    (ROW + "约 500,000 元 -10,312,741 元 - 基本每股收益", T, None, "OK", (5e5, 5e5)),
    (ROW + "-3000 -3378 万元 不适用 基本每股收益", T, None, "OK", (-3e7, -3e7)),
    # a loss is announced and last year's profit stands first
    (TABLE + "亏损" + ROW + "本期亏损 盈利4494.26万元 约-4850万元 基本每股收益", T, None, "OK", (-4.85e7, -4.85e7)),
    # the exchanges' later wording
    ("1、经财务部门初步测算，预计2016年年度实现归属于母公司所有者的净利润为10,000万元到12,000万元，与上年同期（法定披露数据）相比，将增加2,000万元到"
     "4,000万元，同比增加25%到50%。2、预计归属于母公司所有者的扣除非经常性损益的净利润为9,000万元到11,000万元。", T, None, "OK", (1e8, 1.2e8)),
    (ROW + "亏损：30,000万元–45,000万元 盈利：800万元 扣除非经常性损益后的净利润 亏损：31,000万元–46,000万元 亏损：700万元 营业收入 200,000万元–210,000万元", T, None,
     "OK", (-4.5e8, -3e8)),
    ("项目 本报告期（调整前） 本报告期（调整后） 上年同期 归属于上市公司股东的净利润 盈利：2,000万元–3,000万元 亏损：12,000万元–15,000万元 盈利：1,000万元", FIX, None,
     "OK", (-1.5e8, -1.2e8)),
    (ROW + "盈利（或亏损）：不确定 盈利：40.57万元 基本每股收益", T, None, "TEXT_ONLY", (None, None)),
    ("预计2016年累计净利润为盈利。二、上年同期业绩 归属于上市公司股东的净利润为-22,723,365.85元，扣除非经常性损益后的净利润为-23,282,697.73元。", T, None, "TEXT_ONLY",
     (None, None)),
    # words only
    ("预计公司2016年度累计净利润与上年同期相比将发生大幅度变动，敬请投资者注意投资风险。", T, 1e7, "TEXT_ONLY", (None, None)),
    # revisions: the later figure, and none when the columns are not told apart
    ("项目 修正前 修正后 上年同期 净利润（万元） 6800～7300 11000～12000 177.10", FIX, 1_771_001.3, "OK", (1.1e8, 1.2e8)),
    ("净利润（万元） 6800～7300 11000～12000 177.10", FIX, 1_771_001.3, "AMBIGUOUS", (None, None)),
    ("一、前次业绩预告情况：预计2016年度归属于上市公司股东的净利润为盈利300万元至500万元。二、修正后的预计业绩：预计2016年度归属于上市公司股东的净利润为"
     "亏损900万元至1,200万元。", FIX, None, "OK", (-1.2e7, -9e6)),
])
def test_a_preview_is_read_in_every_form(text, title, prior, status, expected):
    got = read_preview(text, title, prior)
    assert got.status == status
    for value, right in zip((got.lower, got.upper), expected):
        assert value is None if right is None else value == pytest.approx(right)


def test_three_quarters_are_read_not_the_third_quarter_alone():
    text = ("1、业绩预告期间：2016年1月1日至2016年9月30日 2、前三季度业绩预计 项目 2016年1月1日-9月30日 上年同期 归属于上市公司股东的净利润 "
            "盈利：3,000万元-4,000万元 盈利：2,500万元 3、2016年第三季度业绩预计 项目 2016年7月1日-9月30日 上年同期 归属于上市公司股东的净利润 "
            "盈利：800万元-1,200万元 盈利：700万元")
    got = read_preview(text, "2016年前三季度业绩预告", 2.5e7)
    assert (got.lower, got.upper) == (3e7, 4e7)


def test_a_growth_without_last_years_profit_stays_a_growth():
    got = read_preview("预计公司 2016 年度归属于上市公司股东的净利润较上年同期增长 55%--65%。", T, None)
    assert (got.growth_lower, got.growth_upper) == pytest.approx((0.55, 0.65)) and got.lower is None


@pytest.mark.parametrize("title, text, day, expected", [
    ("2016年半年度业绩预告", "", "2016-07-01", "2016-06-30"),
    ("2017年第一季度业绩预告", "", "2017-04-01", "2017-03-31"),
    ("2016年前三季度业绩预告", "", "2016-10-10", "2016-09-30"),
    ("业绩预增公告", "一、业绩预告期间：2016年1月1日至2016年12月31日。", "2017-01-20", "2016-12-31"),
    ("2017年度业绩预告", "业绩预告期间：2016年1月1日至2016年12月31日", "2017-01-20", "2016-12-31"),    # a slip in the title
    ("2013年度第一季度业绩预告", "", "2013-04-10", "2013-03-31"),
    ("2013年度上半年业绩预告", "", "2013-07-12", "2013-06-30"),                                              # not the whole year
    ("2014年度上半年度业绩预告", "", "2014-07-14", "2014-06-30"),
    ("2016年度(上半年)业绩预告", "", "2016-07-15", "2016-06-30"),
    ("关于重大事项的公告", "本公司正在接受调查。", "2016-07-01", None),
])
def test_the_period_of_a_notice(title, text, day, expected):
    assert notice_period(title, text, pd.Timestamp(day)) == expected


def test_the_kind_of_a_notice():
    assert notice_kind("2016年度业绩预告") == ("preview", False)
    assert notice_kind("2016年度业绩预告修正公告") == ("preview", True)
    assert notice_kind("2016年度业绩快报") == ("flash", False)
    assert notice_kind("2016年度业绩快报修正公告") == ("flash", True)
    assert notice_kind("股票可能被实施退市风险警示的提示性公告")[0] == "unnamed"
    assert title_mark("2016年度业绩预告（已取消）") == "cancelled" and title_mark("2016年度业绩预告（更新后）") == "updated"
    assert title_mark("2016年度业绩预告") == "" and title_mark("2016年度业绩预告（更新前）") == "replaced"


@pytest.mark.parametrize("mark", ["（更新后）", "（已取消）", "（更新前）", "(更新后)"])
def test_what_cninfo_adds_to_a_title_later_is_not_a_word_of_the_notice(mark):
    assert title_on_the_day(T + mark) == T and notice_kind(T + mark) == ("preview", False)
    assert notice_kind(FIX + mark) == ("preview", True) and notice_kind("2016年度业绩预告（更正后）") == ("preview", True)


FLASH = ("一、2016年度主要财务数据和指标 单位：{unit} 项目 本报告期 上年同期 增减变动幅度（%） 营业总收入 {rev} 归属于上市公司股东的净利润 {net} "
         "基本每股收益（元） 0.45 0.30 50.00% 本报告期末 本报告期初 增减变动幅度（%） 总资产 {ass} 归属于上市公司股东的所有者权益 {eq} 股本 100.00 100.00 0.00%")


def test_a_flash_result_is_read_and_checked_against_its_growth():
    got = read_flash(FLASH.format(unit="万元", rev="1,200.00 1,000.00 20.00%", net="-90.00 300.00 -130.00%", ass="5,500.00 5,000.00 10.00%",
                                  eq="3,300.00 3,000.00 10.00%"), "2016年度业绩快报")
    assert got.status == "OK" and set(got.checks.values()) == {"FITS"}
    assert got.values == pytest.approx({"revenue": 1.2e7, "net_profit_parent": -9e5, "total_assets": 5.5e7, "equity_parent": 3.3e7})
    assert got.prior["net_profit_parent"] == pytest.approx(3e6)


def test_a_figure_that_does_not_give_the_growth_beside_it_is_marked():
    got = read_flash(FLASH.format(unit="元", rev="1,200.00 1,000.00 20.00%", net="450.00 300.00 80.00%", ass="5,500.00 5,000.00 10.00%",
                                  eq="3,300.00 3,000.00 10.00%"), "2016年度业绩快报")
    assert got.checks["net_profit_parent"] == "DIFFERS" and got.checks["revenue"] == "FITS" and got.status == "UNCHECKED"


def test_a_revised_flash_result_gives_the_revised_column():
    text = ("单位：元 项目 本报告期 上年同期 修正后与上年同期的增减变动幅度（%） 修正前 修正后 营业总收入 1,500.00 1,200.00 1,000.00 20.00% "
            "归属于上市公司股东的净利润 600.00 450.00 300.00 50.00% 总资产 6,000.00 5,500.00 5,000.00 10.00% "
            "归属于上市公司股东的所有者权益 3,500.00 3,300.00 3,000.00 10.00%")
    got = read_flash(text, "2016年度业绩快报修正公告")
    assert got.values == {"revenue": 1200.0, "net_profit_parent": 450.0, "total_assets": 5500.0, "equity_parent": 3300.0}


LONG = "本公司及董事会全体成员保证信息披露的内容真实、准确、完整，没有虚假记载、误导性陈述或重大遗漏，敬请广大投资者注意投资风险。"


OWN = "预计2016年度实现归属于上市公司股东的净利润为500万元至700万元。"


def _table(rows):
    """``rows``: (symbol, day, title, text); a text of None was never fetched, an exception's text is a failed fetch."""
    listed = pd.DataFrame([{"symbol": s, "ann_date": pd.Timestamp(day), "title": title, "announcementId": str(k), "adjunctUrl": "u"}
                           for k, (s, day, title, _) in enumerate(rows, 1)])
    texts = {str(k): ("u", "h", None if isinstance(text, Exception) else LONG + text, "t", str(text) if isinstance(text, Exception) else None)
             for k, (*_, text) in enumerate(rows, 1) if text is not None}
    original = pd.DataFrame(columns=["symbol", "report_period", "available_at", "net_profit_parent"])
    return events.notice_table(listed, texts, original, pd.bdate_range("2016-01-01", "2017-12-31"))


def test_a_revision_is_a_row_of_its_own_and_every_row_is_usable_only_later():
    first = ("000001.SZ", "2017-01-20", T, "预计2016年度实现归属于上市公司股东的净利润为500万元至700万元。")
    second = ("000001.SZ", "2017-03-31", FIX, "修正后的预计业绩：预计2016年度归属于上市公司股东的净利润为亏损900万元至1,200万元。")
    both, alone = _table([first, second]), _table([first])
    pd.testing.assert_frame_equal(both.iloc[:1], alone, check_dtype=False)
    assert both["notice_number"].tolist() == [1, 2] and both["is_revision"].tolist() == [False, True]
    assert both["middle"].tolist() == [6e6, -1.05e7]
    assert (both["available_at"] > both["ann_date"]).all() and both["available_at"].iloc[1] == pd.Timestamp("2017-04-03")


@pytest.mark.parametrize("missing, status", [(None, "NOT_FETCHED"), (OSError("HTTP 503"), "FETCH_ERROR")])
def test_a_listed_notice_without_a_text_keeps_its_place(missing, status):
    """What comes after a notice that could not be read is never taken for the first one."""
    table = _table([("000001.SZ", "2017-01-20", T, missing), ("000001.SZ", "2017-02-20", T, OWN), ("000002.SZ", "2017-02-20", T, OWN)])
    assert table["quality_status"].tolist() == [status, "OK", "OK"] and table["notice_number"].tolist() == [1, 2, 1]
    assert table["is_first"].tolist() == [True, False, True] and table["is_revision"].tolist() == [False, True, False]
    assert table.loc[0, "available_at"] == pd.Timestamp("2017-01-23") and table.loc[0, ["lower", "upper", "middle"]].isna().all()
    assert table.loc[0, "report_period"] == pd.Timestamp("2016-12-31") and table.loc[0, "document_url"] == "u"


@pytest.mark.parametrize("title", ["业绩预告公告", "股票可能被暂停上市的风险提示公告"])
def test_a_missing_notice_that_may_be_about_the_same_period_makes_the_next_one_no_first(title):
    table = _table([("000001.SZ", "2017-01-20", title, None), ("000001.SZ", "2017-02-20", T, OWN), ("000001.SZ", "2017-02-21", T, OWN)])
    assert table["is_first"].tolist() == [False] * 3 and table["earlier_unclear"].tolist() == [0, 1, 1]
    assert table["notice_number"].tolist() == [pd.NA, 2, 3] and table["is_revision"].tolist() == [False, False, True]
    known = _table([("000001.SZ", "2017-01-20", title, "公司股票可能被暂停上市。"), ("000001.SZ", "2015-01-20", title, None),
                    ("000001.SZ", "2017-02-20", "2016年度业绩快报", OWN)])
    assert known["notice_number"].iloc[-1] == 1                # nothing about 2016 can have been said in January 2015


def test_a_mark_added_later_changes_nothing_but_the_column_that_holds_it():
    """The first version, marked cancelled, and the second, marked updated, are the first and the second notice."""
    def pair(a, b):
        return _table([("000001.SZ", "2017-01-20", T + a, OWN), ("000001.SZ", "2017-01-20", T + b, OWN), ("000002.SZ", "2017-01-20", T + b, OWN)])

    marked, plain = pair("（已取消）", "（更新后）"), pair("", "")
    assert marked["title_mark"].tolist() == ["cancelled", "updated", "updated"]
    pd.testing.assert_frame_equal(marked.drop(columns="title_mark"), plain.drop(columns="title_mark"))
    assert marked["is_first"].tolist() == [True, False, True] and marked["is_revision"].tolist() == [False, True, False]


def test_what_cannot_be_read_stays_empty_and_says_so():
    table = _table([("000001.SZ", "2017-01-20", T, "预计公司2016年度累计净利润与上年同期相比将发生大幅度变动。"),
                    ("000002.SZ", "2017-01-20", T, "预计2016年度实现归属于上市公司股东的净利润为9,000亿元。"),
                    ("000003.SZ", "2017-01-20", "关于股票可能被暂停上市的风险提示公告", "公司股票可能被暂停上市。")])
    assert table["quality_status"].tolist() == ["TEXT_ONLY", "WRONG_UNIT", "NOT_A_RESULT"] and table["lower"].isna().all()
    assert events.read_notice(T, "扫描件", "2017-01-20", lambda period: None)["quality_status"] == "UNREADABLE"


def test_a_risk_warning_that_carries_a_preview_is_a_preview():
    text = "公司预计2016年度归属于上市公司股东的净利润为亏损900万元至1,200万元。"
    table = _table([("000001.SZ", "2017-01-20", "关于股票可能被暂停上市的风险提示公告", text)])
    assert table.loc[0, ["kind", "lower", "upper"]].tolist() == ["preview", -1.2e7, -9e6]
    assert table.loc[0, "report_period"] == pd.Timestamp("2016-12-31")


def _made_up(n):
    return pd.DataFrame({"document_id": [str(k) for k in range(n)], "symbol": ["000001.SZ", "000002.SZ"] * (n // 2),
                         "ann_date": pd.to_datetime(["2019-01-20", "2020-01-20", "2020-02-20", "2021-01-20"] * (n // 4)),
                         "kind": ["preview", "preview", "preview", "flash"] * (n // 4), "quality_status": "OK", "notice_number": 1,
                         "report_period": pd.Timestamp("2018-12-31"), "lower": 1e7, "upper": 1e7, "middle": 1e7, "title": "t", "document_url": "u",
                         "basis": "amount", "quote": "q"})


def test_the_sample_is_the_same_every_time_and_covers_every_year_and_kind():
    table = _made_up(400)
    one, two = events.draw_sample(table, 40, 7), events.draw_sample(table.sample(frac=1, random_state=1), 40, 7)
    pd.testing.assert_frame_equal(one, two)
    assert len(one) == 40 and one["document_id"].is_unique and one.groupby([one["ann_date"].dt.year, "kind"]).size().min() >= 5


def test_completeness_counts_what_is_missing_and_what_is_not_readable():
    table = _table([("000001.SZ", "2017-01-20", T, OWN), ("000002.SZ", "2017-01-20", T, "预计公司净利润将发生大幅度变动。"),
                    ("600001.SH", "2017-01-20", T, None), ("600001.SH", "2017-02-20", FIX, OWN), ("600001.SH", "2017-01-20", "业绩预告公告", None)])
    got = events.completeness(table, {"600001.SH"}).set_index("later_delisted")
    columns = ["notices", "fetched", "first", "first_no_text", "first_read"]
    assert got.loc[False, columns].tolist() == [2, 2, 2, 0, 1] and got.loc[True, columns].tolist() == [3, 1, 2, 2, 0]


def test_only_figures_far_from_another_source_are_listed_for_checking():
    table = _made_up(4)
    vendor = table[["symbol", "report_period", "ann_date", "kind"]].assign(vendor_value=[1.1e7, -1e7, 1e7, 1e7])
    reported = pd.Series({("000001.SZ", pd.Timestamp("2018-12-31")): 1.6e7})
    got = events.outliers(table, vendor, reported).set_index("document_id")
    assert got.index.tolist() == ["0", "1", "2"] and got["far_from_vendor"].tolist() == [False, True, False]


_INTRO = "本公司及董事会全体成员保证信息披露的内容真实、准确、完整，没有虚假记载、误导性陈述或重大遗漏。"


@pytest.mark.parametrize("run", ["1", ".", "1,", "1,111", "1 ", "-", "- ", "_", "~", "%", "约为", "亏损", "1万元", "归属于母公司股东的", "净利润1", "修正前修正后1"])
@pytest.mark.parametrize("label", ["归属于母公司股东的", "预计2016年度归属于上市公司股东的净利润为1万元", "营业总收入"])
@pytest.mark.parametrize("title", [T, "2016年度业绩快报"])
def test_no_run_of_characters_stops_the_reader(title, label, run):
    """A long run after a label is read in linear time; one more way to split it would take hours."""
    def too_long(*_):
        raise TimeoutError(f"{title} {label} {run}")

    before = signal.signal(signal.SIGALRM, too_long)
    signal.alarm(5)
    try:
        events.read_notice(title, _INTRO + label + run * (6000 // len(run)) + "甲1万元，净利润为500万元。", "2017-01-20", lambda period: 1e7)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
