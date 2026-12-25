"""PIT fundamentals contract, on fixtures cut from real cninfo and Sina payloads.

Kangmei (600518) reported FY2017 profit of 4.10bn on 2018-04-26 and restated it to
2.15bn on 2019-04-30; the vendor keeps only 2.15bn. Kangde Xin (002450) was delisted
in 2021 and is absent from every Eastmoney table.
"""
from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import (
    disclosures,
    fetch_window,
    filing_store,
    fundamental_events,
    pit_fundamentals,
)
from quantagent.data.ashare.filing_values import FIELDS, matches, parse_main_table
from quantagent.data.ashare.fundamental_sources import (
    REPORT_FIELDS,
    CninfoDisclosureSource,
    EastmoneyReportSource,
    SinaStatementSource,
)
from quantagent.data.ashare.guidance_values import parse_guidance
from quantagent.data.ashare.http import RETRY_EMPTY, FetchOutcome
from quantagent.data.ashare.vendor_statements import parse_payload

FIXTURES = Path(__file__).parent / "fixtures" / "pit_fundamentals"
SESSIONS = pd.bdate_range("2009-01-01", "2021-12-31")
MASTER = pd.DataFrame({"symbol": ["600518.SH", "002450.SZ"], "code": ["600518", "002450"],
                       "listing_date": pd.to_datetime(["2001-03-19", "2010-07-16"]),
                       "delisting_date": pd.to_datetime([None, "2021-05-31"])})
FY2017 = pd.Timestamp("2017-12-31")


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def _build(*names: str, with_documents: bool = True, accepted=(), sessions=SESSIONS):
    raw, vendor, documents = [], {}, {}
    for name in names:
        body = _load(name)
        for category, records in body["announcements"].items():
            raw.append(disclosures.normalise_announcements(records, category))
        for statement, payload in body["sina"].items():
            vendor.setdefault(statement, []).append(parse_payload(payload))
        documents.update(body.get("documents", {}))
    raw = pd.concat(raw, ignore_index=True)
    raw["symbol"] = disclosures.map_symbols(raw, MASTER)
    filings = disclosures.report_filings(raw)
    reports = disclosures.first_publications(filings, sessions)
    events = disclosures.restatement_events(raw, filings, sessions)
    rows = []
    for r in reports.itertuples():
        text = documents.get(str(r.announcementId)) if with_documents else None
        cells = parse_main_table(text, r.report_type) if text else {}
        row = {"symbol": r.symbol, "report_period": r.report_period,
               "revenue_is_total": "总" in cells.get("revenue", {}).get("label", "")}
        for field in FIELDS:
            cell = cells.get(field)
            row[field] = cell["blind"] if cell else np.nan
            row[f"{field}_step"] = cell["unit"] * 10.0 ** -cell["decimals"][0] if cell else np.nan
        rows.append(row)
    table, counts = pit_fundamentals.build_pit_statements(
        reports, {k: pd.concat(v, ignore_index=True) for k, v in vendor.items()},
        pd.DataFrame(rows), events, sessions, accepted)
    return table, counts, reports, events


def _profit(table, when, period=FY2017, symbol="600518.SH"):
    row = table[table["symbol"].eq(symbol) & table["report_period"].eq(period) & table["available_at"].le(when)]
    return None if row.empty else row.sort_values("available_at")["income_net_profit_parent"].iloc[-1]


def test_restated_profit_is_never_visible_on_the_original_notice_date():
    table, *_ = _build("kangmei_600518.json")
    assert _profit(table, "2018-04-26") is None                     # published that day: next session
    assert _profit(table, "2018-04-27") == pytest.approx(4_100_926_148.57)
    assert _profit(table, "2019-04-30") == pytest.approx(4_100_926_148.57)
    assert _profit(table, "2019-05-01") == pytest.approx(2_149_836_281.41)


AUDITED = ("total_assets", "equity_parent", "goodwill", "inventory")          # what ENG_FV33 accepted


def test_without_the_original_document_an_accepted_value_waits_for_its_restatement():
    """The naive join (vendor value on the first notice date) must be impossible."""
    table, *_ = _build("kangmei_600518.json", with_documents=False,
                       accepted=("net_profit_parent", "revenue", "total_assets"))
    assert np.isnan(_profit(table, "2019-04-30"))
    assert _profit(table, "2019-05-01") == pytest.approx(2_149_836_281.41)
    rows = table[table["report_period"].eq(FY2017)]
    assert rows["value_vintage"].tolist() == ["no_value", "restated"]


def test_an_unread_filing_leaves_flows_missing_at_every_date():
    """Missing, never the vendor's flow, not even after the vendor's publication date."""
    table, counts, *_ = _build("kangmei_600518.json", "kangdexin_002450.json", with_documents=False, accepted=AUDITED)
    flows = [c for c in table if c.startswith(("income_", "cashflow_"))]
    assert len(flows) == 4 and len(table) >= 10
    assert table[flows].isna().all().all()
    assert table.loc[table["value_vintage"].eq("unverified"), "balance_total_assets"].notna().all()
    assert set(table["value_vintage"]) == {"unverified", "restated", "no_value"}
    assert counts["restated_reports_whose_flows_stay_missing"] >= 1


def test_one_unread_flow_stays_missing_while_the_rest_of_the_filing_is_used(monkeypatch):
    real = parse_main_table
    monkeypatch.setitem(globals(), "parse_main_table", lambda text, kind: {
        k: v for k, v in real(text, kind).items() if k != "net_profit_parent"})
    table, *_ = _build("kangmei_600518.json", accepted=AUDITED)
    row = table[table["report_period"].eq(FY2017)]
    assert set(row["value_vintage"]) == {"verified_first_reported", "restated"}
    assert row["income_net_profit_parent"].isna().all()
    assert row["cashflow_operating_cash_flow"].notna().all()


def test_vendor_detail_is_withheld_when_a_headline_value_was_restated():
    table, *_ = _build("kangmei_600518.json", accepted=AUDITED)
    first = table[table["report_period"].eq(FY2017) & table["value_vintage"].eq("verified_first_reported")]
    assert first["detail_withheld"].all()
    assert first["balance_inventory"].isna().all()           # the vendor's inventory is the 2019 figure
    restated = table[table["report_period"].eq(FY2017) & table["value_vintage"].eq("restated")]
    assert restated["balance_inventory"].notna().all()


def test_rejected_vendor_items_are_not_in_the_table():
    table, *_ = _build("kangmei_600518.json", accepted=AUDITED)
    assert not {"income_operating_cost", "cashflow_capex", "income_basic_eps"} & set(table)


def test_delisted_company_is_present_and_dated():
    table, counts, reports, _ = _build("kangmei_600518.json", "kangdexin_002450.json", with_documents=False, accepted=AUDITED)
    delisted = table[table["symbol"].eq("002450.SZ")]
    periods = set(delisted["report_period"].dt.strftime("%Y-%m-%d"))
    assert {"2010-09-30", "2010-12-31", "2011-03-31", "2011-06-30", "2011-09-30", "2011-12-31"} <= periods
    # pre-listing prospectus periods have no periodic report and are excluded, and counted
    assert "2009-12-31" not in periods
    assert counts["excluded_vendor_period_without_announcement"] >= 1


def test_first_publication_survives_cancellation_and_a_corrected_version():
    _, _, reports, events = _build("kangdexin_002450.json", with_documents=False, accepted=AUDITED)
    half = reports[reports["report_period"].eq("2011-06-30")].iloc[0]
    assert not half["first_doc_is_revised"]                  # titled 已取消, still the original
    assert half["first_revised_version_date"] > half["ann_date"]
    assert half["available_at"] > half["ann_date"]
    assert ((events["report_period"] == half["report_period"])
            & (events["event_kind"] == "corrected_version")).any()


def test_correction_without_a_period_is_kept_as_a_company_event():
    *_, events = _build("kangmei_600518.json")
    notice = events[events["title"].eq("关于前期会计差错更正的公告")]
    assert len(notice) == 1 and notice["report_period"].isna().all()
    assert notice["ann_date"].iloc[0] == pd.Timestamp("2019-04-30")


@pytest.mark.parametrize("mutate, message", [
    (lambda t: t.assign(available_at=t["ann_date"]), "after ann_date"),
    (lambda t: t.assign(ann_date=t["first_ann_date"], value_vintage="restated"), "original announcement"),
    (lambda t: t.assign(value_vintage="ok"), "unknown value_vintage"),
    (lambda t: pd.concat([t, t.head(1)]), "duplicate"),
])
def test_contract_rejects_lookahead_tables(mutate, message):
    table, *_ = _build("kangmei_600518.json")
    with pytest.raises(pit_fundamentals.PITContractError, match=message):
        pit_fundamentals.validate_pit_statements(mutate(table))


def test_printed_values_are_read_from_original_documents():
    body = _load("kangmei_600518.json")
    annual = parse_main_table(body["documents"]["1204793691"], "annual")
    assert annual["net_profit_parent"]["blind"] == pytest.approx(4_100_926_148.57)
    assert annual["total_assets"]["blind"] == pytest.approx(68_722_020_630.61)
    assert set(annual) == set(FIELDS)


Q3_TABLES = {
    # quarter then year-to-date (SZSE 2014 template, 000xxx 2014-10-28)
    "quarter_first": ("一、主要会计数据和财务指标 \n 本报告期末 上年度末 本报告期末比上年度末增减\n总资产（元） 1,760,330,345.51 "
                      "1,783,337,111.84 -1.29%\n归属于上市公司股东的净资产\n（元） \n1,647,536,343.46 1,629,353,128.49 1.12%\n "
                      "本报告期 \n本报告期比上年同期\n增减 \n年初至报告期末 \n年初至报告期末比上\n年同期增减 \n营业收入（元） "
                      "170,949,854.00 -8.52% 507,107,565.64 -8.59%\n归属于上市公司股东的净利润\n（元） \n23,173,865.68 1.2% 71,405,184.42 3.1%\n",
                      507_107_565.64),
    # year-to-date only (SSE 2017 template)
    "ytd_only": ("2.1 主要财务数据 \n单位：元 币种：人民币 \n 本报告期末 上年度末 本报告期末比上年度末增减(%) \n总资产 1,258,015,924.51 "
                 "901,385,053.00 39.56\n归属于上市公司股东的净资产 1,084,366,546.37 701,352,027.89 54.61\n 年初至报告期末 \n(1-9月) "
                 "上年初至上年报告期末 \n(1-9月) 比上年同期增减(%) \n营业收入 854,584,593.00 656,493,215.35 30.17\n", 854_584_593.0),
}


@pytest.mark.parametrize("name", sorted(Q3_TABLES))
def test_q3_flow_rows_pick_year_to_date(name):
    text, expected = Q3_TABLES[name]
    assert parse_main_table(text, "q3")["revenue"]["blind"] == pytest.approx(expected)


HEAD = "主要会计数据和财务指标 单位：元 \n"
FILLER = "\n总资产 11,472,671,426.68 10,372,599,212.97\n归属于上市公司股东的净资产 1,084,366,546.37 701,352,027.89\n"


@pytest.mark.parametrize("text,kind,field,expected", [
    # the by-quarter table of an annual report is not the annual figure
    (HEAD + "第一季度 第二季度 第三季度 第四季度\n营业收入 110,427,726.28 131,017,845.84 85,104,359.47 313,759,461.62"
     + FILLER, "annual", "revenue", None),
    # running text in 万元 is not read as 元
    (HEAD + "归属于上市公司股东的所有者权益为133,036.87 万元，" + FILLER.replace("归属于上市公司股东的净资产", "每股"),
     "annual", "equity_parent", None),
    # a minus sign detached from its digits is not dropped
    (HEAD + "归属于上市公司股东的净利润 - 239,330,646.00 12,000,000.00" + FILLER, "annual", "net_profit_parent", -239_330_646.0),
    # unless the printed growth says that the dash is none
    (HEAD + "归属于上市公司股东的净利润 - 12,000,000.00 10,000,000.00 20.00%" + FILLER, "annual", "net_profit_parent", None),
    # and a company can have no revenue at all (688520.SH 2021Q1: the figure is last year's)
    (HEAD + "营业收入 - 82,041.27 -100.00" + FILLER, "q1", "revenue", None),
    # variance table of a Q3 report: current | prior year, betrayed by its own growth rate
    (HEAD + "本报告期(7-9月) 年初至报告期末(1-9月)\n营业收入 9,227,774,726.16 5,479,998,451.85 68.39%" + FILLER,
     "q3", "revenue", None),
])
def test_layouts_that_misled_the_audit_yield_no_value(text, kind, field, expected):
    assert parse_main_table(text, kind).get(field, {}).get("blind") == expected


LOOSE = "主要会计数据和财务指标\n(人民币百万元,特别注明除外)\n"
YUAN = "\n总资产 11,472,671,426.68 10,372,599,212.97\n营业收入 1,084,366,546.37 701,352,027.89 54.61\n"


@pytest.mark.parametrize("text,kind,field,expected", [
    # 600036.SH 2022Q1: the unit stands in a bracket, not on a 单位 line
    (LOOSE + "总资产 8,664,641 8,361,448 3.63\n归属于本行股东权益 755,107 723,750 4.33\n营业收入 93,990 86,751 8.34\n",
     "q1", "total_assets", 8_664_641e6),
    # 600036.SH 2025Q1: (2) is a footnote mark
    (LOOSE + "总资产 8,664,641 8,361,448\n营业收入 93,990 86,751\n经营活动产生的现金流量净额(2) 95,026 (1,208)不适用",
     "q1", "operating_cash_flow", 95_026e6),
    # 601618.SH 2018H1: whole numbers and no unit anywhere
    ("主要会计数据和财务指标\n总资产 441,236,303 414,565,174 6.43\n营业收入 126,112,573 101,085,487 24.76\n"
     "归属于上市公司股东的净资产 83,141,824 82,499,829 0.78", "semiannual", "revenue", None),
    # 300510.SZ 2020: yuan printed under a 万元 line; the whole table is refused
    ("主要会计数据和财务指标 单位：万元\n总资产 3,907,819,868.73 5,381,711,588.18 -27.39%\n"
     "营业收入 845,185,627.22 926,686,569.68 -8.79%\n", "annual", "revenue", None),
    # 600800.SH 2014Q1: a macron printed as the minus sign
    (HEAD + "归属于上市公司股东的净利润 \u02c95,063,870.67 4,556,593.03" + YUAN, "q1", "net_profit_parent", -5_063_870.67),
    # 688280.SH 2022Q3: the detached minus belongs to a later column
    (HEAD + "归属于上市公司股东的净利润 -120,070,144.60 \n-\n301,986,914.12" + YUAN, "annual", "net_profit_parent", -120_070_144.60),
    # 600808.SH 2015H1: the sign is in the label
    (HEAD + "归属于上市公司股东的净亏损 1,236,592,000.00 730,266,000.00 69.3" + YUAN, "semiannual", "net_profit_parent", None),
    # 600817.SH 2015Q3: a separator lost in extraction
    (HEAD + "归属于上市公司股东的净利润 -1,131573.46 297,510.57 -480.35" + YUAN, "annual", "net_profit_parent", None),
    # 002948.SZ 2022: a return ratio is not total assets
    ("主要会计数据和财务指标 单位：人民币千元\n总资产回报率(5) 0.65 0.60\n总资产 529,613,992 522,249,934\n"
     "营业收入 11,643,882 11,135,716 4.56\n净利息收入 8,288,412 7,645,767\n", "annual", "total_assets", 529_613_992e3),
])
def test_units_and_signs_that_misled_the_full_build(text, kind, field, expected):
    got = parse_main_table(text, kind).get(field, {}).get("blind")
    assert got == (expected if expected is None else pytest.approx(expected))


def test_the_bank_template_gives_shares_and_parent_equity():
    # 600036.SH balance sheet as answered by the vendor on 2026-12-23 (four of its lines)
    lines = [["TOTASSET", "资产总计", "13760456000000.000000"], ["TOTLIAB", "负债合计", "12369990000000.000000"],
             ["CAPISTOCK", "股本", "25220000000.000000"], ["PARECOMPSHARRIGHT", "归属于母公司股东的权益", "1381986000000.000000"]]
    frame = parse_payload({"statement": "balance", "symbol": "600036.SH", "endpoint": "x", "retrieved_at": "x",
                           "report_list": {"20260930": {"publish_date": "20261031", "data": lines}}})
    assert not frame.columns.duplicated().any()
    assert frame.loc[0, ["paid_in_capital", "equity_parent"]].tolist() == [25_220_000_000.0, 1_381_986_000_000.0]


SZ_Q3 = HEAD + "本报告期 \n本报告期比上年同期增减 \n年初至报告期末 \n年初至报告期末比上年同期增减 \n"
SZ_Q3_RESTATED = HEAD + ("本报告期 上年同期 \n本报告期\n比上年同\n期增减 \n年初至报\n告期末 \n上年同期 \n年初至报告期\n末比上年同期\n增减 \n"
                         "调整前 调整后 调整后 调整前 调整后 调整后 \n")
SH_Q3 = HEAD + ("总资产 11,472,671,426.68 10,372,599,212.97 10.61\n归属于上市公司股东的净资产 1,084,366,546.37 701,352,027.89 54.61 \n"
                "年初至报告期末 \n（1-9 月） \n上年初至上年报告期末 \n（1-9 月） \n比上年同期增减(%) \n")


@pytest.mark.parametrize("text,field,expected", [
    # last year's figures before and after restatement: 002947.SZ 2023, digits split across lines
    (SZ_Q3_RESTATED + "归属于上市公司股东的\n净利润（元） \n100,447,6\n40.63 \n70,445,75\n6.36 \n70,552,14\n6.74 42.37% "
     "195,113,275.02 151,776,876.26 151,930,626.90 28.42% \n归属于上市公司股东的\n扣除" + FILLER, "net_profit_parent", 195_113_275.02),
    # cents torn off their figure: 600879.SH 2024
    (SZ_Q3_RESTATED + "归属于上市\n公司股东的\n净利润 \n312,351,\n400.46 \n124,499,\n194.37 \n125,237,09\n9.47 \n149.41 \n561,799,928\n.14 "
     "\n512,717,3\n62.46 \n513,579,8\n66.31 \n9.39 \n" + FILLER, "net_profit_parent", 561_799_928.14),
    # months written 7~9 and 1~9: 000402.SZ 2017
    (HEAD + "2017 年 7~9 月 本报告期比上年 同期增减（%） 2017 年 1~9 月 年初至报告期末比上年同期增减（%） \n归属于上市公司股东的净利润\n（元） "
     "382,507,443.67 746.04% 1,443,926,530.98 79.63% \n" + FILLER, "net_profit_parent", 1_443_926_530.98),
    # both years under each period: 601318.SH 2024
    ("主要会计数据及财务指标 \n 2024 年 \n7-9 月 \n2023 年 \n7-9 月 \n同比变动\n(%) \n2024 年 \n1-9 月 \n2023 年 \n1-9 月 \n同比变动\n(%) \n"
     "营业收入（人民币百万元） 280,417 216,155 29.7 775,383 704,938 10.0  \n归属于母公司股东的净利润 \n（人民币百万元） "
     "44,563 17,734 151.3 119,182 87,575 36.1  \n", "net_profit_parent", 119_182e6),
    # a heading of the company's own making, proved by both printed growth rates: 600028.SH 2025
    ("主要会计数据及财务指标 \n单位：人民币百万元 \n \n截至 9 月 30 日止 \n3 个月期间 \n本报告期比 \n上年同期增减\n变动幅度(%) \n截至 9 月 30 日止 \n"
     "9 个月期间 \n年初至报告期末\n比上年同期增减\n变动幅度(%) 2025 年 2024 年 2025 年 2024 年 \n营业收入 704,389 790,410 (10.9) "
     "2,113,441 2,366,541 (10.7) \n利润总额 12,277 12,210 0.5 41,044 63,078 (34.9) ", "revenue", 2_113_441e6),
    # nine months in front of the quarter: 601628.SH 2026
    ("主要会计数据和财务指标\n单位：人民币百万元\n项目\n年初至\n报告期末\n（1-9 月）\n年初至报告期末\n比上年同期\n增减变动幅度\n本报告期\n（7-9 月）\n本报告期\n"
     "比上年同期\n增减变动幅度\n营业收入 367,812 -31.6% (66,495) 不适用\n利润总额 94,433 -53.9% (68,616) 不适用\n"
     "归属于母公司股东的净利润 89,430 -46.7% (45,059) 不适用\n", "net_profit_parent", 89_430e6),
    # amounts in 万元 look like rates: 688661.SH 2023
    ("主要会计数据和财务指标 \n单位：万元  币种：人民币 \n项目 本报告期 \n本报告期比上\n年同期增减变\n动幅度(%) \n年初至报告\n期末 \n年初至报告期\n末比上年同期\n"
     "增减变动幅度\n(%) \n营业收入 8,365.20 33.12 18,228.99 -21.25 \n归属于上市公司股东的净利润 -542.84 -166.06 -2,236.59 -150.12 \n经营活动"
     "产生的现金流量净额 -1,387.01 -1,360.57 -3,881.63 -", "net_profit_parent", -2_236.59e4),
    # the quarter's cash flow is not reported; the stock code of the page heading is no amount: 600268.SH 2024
    (SZ_Q3 + "经营活动产生的现金流\n量净额 不适用 不适用 322,560,355.90 不适用 \n\x0c600268      国电南京自动化股份有限公司 2024 年第三季度报告 \n2 / 13"
     + FILLER, "operating_cash_flow", 322_560_355.90),
    # the change is given as an amount: 000032.SZ 2014
    (SZ_Q3 + "经营活动产生的现金流量净额\n（元） -- -- 67,402,841.51 增加 103,342,832.79 元 \n基本每股收益" + FILLER,
     "operating_cash_flow", 67_402_841.51),
    # "-1,002.22" is a rate, and the label wraps around the row: 600560.SH 2024
    (SZ_Q3 + "经营活动产生的现金流 不适用 不适用 -88,188,617.09 -1,002.22 \n\x0c北京金自天正智能控制股份有限公司 2024 年第三季度报告 \n2 / 12 \n \n"
     "量净额 \n基本每股收益" + FILLER, "operating_cash_flow", -88_188_617.09),
    # digits left alone at a line end: 600415.SH 2016
    (SH_Q3 + "经营活动产生的现金流量净额 -63\n3,723,523.66 3,170,041,017.21 -119.99 \n", "operating_cash_flow", -633_723_523.66),
    # a footnote mark between a rate and the next figure: 301179.SZ 2026
    (SZ_Q3 + "归属于上市公司股东的净利润（元）\n6,020,526.42 -73.77%\n注\n65,011,544.70 12.00%\n归属于上市公司股东的扣除" + FILLER,
     "net_profit_parent", 65_011_544.70),
    # a company without revenue: 688759.SH 2026
    (SZ_Q3 + "营业收入 0.00 不适用 0.00 不适用\n利润总额 -53,547,653.31 不适用 -151,042,336.10 不适用" + FILLER, "revenue", 0.0),
])
def test_third_quarter_rows_give_the_nine_month_figure(text, field, expected):
    assert parse_main_table(text, "q3")[field]["blind"] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("text,field", [
    # growth says +, a stray dash says -: 603843.SH 2016
    (SH_Q3 + "归属于上市公司股东的净利润 - 49,588,703.73 54,675,905.18 -9.30 \n", "net_profit_parent"),
    # nine months below the quarter: the columns are not what the heading says
    (SZ_Q3 + "营业收入（元） 507,107,565.64 -8.59% 170,949,854.00 -8.52%\n" + FILLER, "revenue"),
    # one figure for two columns: 000892.SZ prints a word where the rate and the next figure belong
    (SZ_Q3 + "归属于上市公司股东的净利润（元） 24,820,533.96 大幅增加" + FILLER, "net_profit_parent"),
    # the heading names no nine-month column
    (HEAD + "报告期 比上年同期增减\n归属于上市公司股东的净利润（元） 24,820,533.96 12.50%" + FILLER, "net_profit_parent"),
])
def test_third_quarter_rows_that_prove_nothing_give_no_value(text, field):
    assert parse_main_table(text, "q3").get(field, {}).get("blind") is None


@pytest.mark.parametrize("text,kind,field,expected", [
    # the label wraps around the figures and minority interests follow: 300679.SZ 2021
    (HEAD + "总资产（元） 5,248,351,875.63 4,710,805,678.74 11.41%\n归属于上市公司股东 3,769,516,751.20 3,573,782,986.47 5.48%\n的所有者权益（元）\n"
     "少数股东权益 46,182,974.43 49,288,405.12\n", "q3", "equity_parent", 3_769_516_751.20),
    # current and non-current assets stand above the total: 601857.SH 2021
    ("主要会计数据 单位：人民币百万元\n流动资产总额 480,838 486,767 466,913 438,241 430,294 \n非流动资产总额 2,021,424 2,001,359 2,265,997 2,002,636 1,983,205 \n"
     "资产总额 2,502,262 2,488,126 2,732,910 2,440,877 2,413,499 \n", "annual", "total_assets", 2_502_262e6),
    # a rate in brackets with the percent sign inside: 002142.SZ 2024
    (HEAD + "经营活动产生的现金流量净额（百万元） 95,445  146,356  (34.79%) \n基本每股收益（元/股） 1.06" + FILLER, "q1", "operating_cash_flow", 95_445e6),
    # a torn growth rate, "1 10.29%": 000403.SZ 2021
    (HEAD + "归属于上市公司股东的净利润 391,063,978.44 185,965,308.33 1 10.29% 160,448,038.94" + FILLER, "annual", "net_profit_parent", 391_063_978.44),
    # 万元 printed to the cent (read to two decimals): 600270.SH 2015
    ("主要会计数据 单位：万元\n归属于上市公司股东的净利润  101,029.032114 61,743.886763 63.63 68,624.663443 68,083.28 \n总资产 1,110,304.844629 "
     "1,104,098.93102 5.96 103,869.48\n", "annual", "net_profit_parent", 1_010_290_300),
    # a leading digit is missing in the document: 1.7 billion after 11.5 is not +1.6 %: 600037.SH 2016
    (HEAD + "归属于上市公司股东的净资产 1,714,564,663.01 11,529,982,712.40 1.60\n总资产 14,472,671,426.68 14,372,599,212.97", "q1", "equity_parent", None),
    # a loss: companies print such rates by no common rule, so they prove nothing
    (HEAD + "归属于上市公司股东的净利润 -6,187,296,787.94 -2,847,056,067.29 -94.71%" + FILLER, "annual", "net_profit_parent", -6_187_296_787.94),
    # no revenue row above, and the first table after the words 合并利润表 is by quarter: 300295.SZ 2016
    (HEAD + FILLER + "执行该规定影响合并利润表的列报。\n第一季度 第二季度 第三季度 第四季度\n营业收入 133,684,228.29 158,796,111.38 160,547,095.96 125,515,242.96",
     "annual", "revenue", None),
    # the income statement prints millions and names its unit out of sight: 601088.SH 2024
    (HEAD + FILLER + "公司经营情况说明。\n" * 500 + "合并利润表\n项目 2024 年 1-3 月 2023 年 1-3 月\n营业收入 87,647 87,042\n", "q1", "revenue", None),
])
def test_rows_that_the_growth_rate_and_the_labels_decide(text, kind, field, expected):
    got = parse_main_table(text, kind).get(field, {}).get("blind")
    assert got == (expected if expected is None else pytest.approx(expected, abs=0.01))


ASSETS = "主要会计数据和财务指标 单位：元 \n总资产 11,472,671,426.68 10,372,599,212.97\n"
WRONG_GLYPHS = ("归属亍上市公司股东的净利润     44,782,665.45 43,066,260.52 3.99 \n"
                "经营活劢产生的现金流量净额 108,836,920.22 266,542,565.54 -59.17 \n")


@pytest.mark.parametrize("text,kind,field,expected", [
    # the by-quarter table with a label that wraps around its row: 600366.SH 2020
    (ASSETS + "第一季度 （1-3 月份） 第二季度 （4-6 月份） 第三季度 （7-9 月份） 第四季度 （10-12 月份） \n"
     "营业收入 388,612,271.16 603,734,871.33 727,574,286.51 679,186,162.66 \n"
     "归属于上市公司股东的 -21,952,975.03 101,652,404.26 61,630,058.50 36,426,067.86 \n\x0c净利润 \n", "annual", "net_profit_parent", None),
    # a wrapped row, and below it the effect of a changed accounting policy at the start of last year: 600939.SH 2017
    (ASSETS + "归 属 于 上 市 公 6,634,186,379.92 4,721,580,228.42 4,270,420,004.34 40.51 4,197,527,608.29 \n\x0c司 股 东 的 净 资\n产 \n"
     "2016 年 1 月 1 日 \n项目 会计政策变更前 会计政策变更后 影响数（增加+/减少-） \n"
     "归属于母公司所有者权益 4,197,527,608.29   4,420,620,108.32        223,092,500.03  \n", "annual", "equity_parent", 6_634_186_379.92),
    # the number of the next page inside the label, and a first quarter restated further down: 603227.SH 2021
    (ASSETS + "归属于上市公司股 146,128,668.93 107,492,502.73 35.94 99,148,166.13 \n\x0c5 \n东的净利润 \n"
     "第一季度（调整前） \n调整金额 \n第一季度（调整后） \n（1-3 月份） （1-3 月份） \n"
     "归属于上市公司股东的净利润 19,431,103.42 9,635,617.89 29,066,721.31 \n", "annual", "net_profit_parent", 146_128_668.93),
    # a note in the label, and segments in 万元 further down: 600153.SH 2021Q1
    (ASSETS + "归属于上市公司股东\n的净利润（说明1） 776,672,972.98 1,467,791,855.38 -47.09 \n说明1：供应链运营业务、房地产业务及合计：\n"
     "归属于母公司股东的净利润 67,643.40 10,023.89 77,667.30 28,702.13 118,077.05 146,779.19 135.67 -91.51 \n",
     "q1", "net_profit_parent", 776_672_972.98),
    # a sentence about last year below the wrapped row: 002256.SZ 2021Q3
    (ASSETS + "归属于上市公司股东的 1,363,769,599.60 1,671,819,021.10 -18.43% \n\x0c深圳市兆新能源股份有限公司 2021 年第三季度报告 \n3 \n所有者权益（元） \n"
     "截至2020年12月31日，归属于上市公司股东的净资产为1,671,819,021.10元。\n", "q3", "equity_parent", 1_363_769_599.60),
    (ASSETS + "截至2020年12月31日，归属于上市公司股东的净资产为1,671,819,021.10元。\n", "q3", "equity_parent", None),
    # the label is torn after its fourth character: 605056.SH 2024
    (ASSETS + "归属于上 222,930,639.22 96,643,016.43 130.67 206,896,413.31 206,865,417.81\n\n市公司股东的净利润\n",
     "annual", "net_profit_parent", 222_930_639.22),
    # each rule on its own: a complete row below a wrapped one, a sentence, the running header with a page number
    (ASSETS + "归属于上市公司股 146,128,668.93 107,492,502.73 35.94 \n东的净利润 \n母公司 \n"
     "归属于上市公司股东的净利润 19,431,103.42 9,635,617.89 101.66 \n", "q1", "net_profit_parent", 146_128_668.93),
    (ASSETS + "年初归属于上市公司股东的净资产为1,671,819,021.10元。\n归属于上市公司股东的净资产 1,363,769,599.60 1,671,819,021.10 "
     "-18.43%\n", "q3", "equity_parent", 1_363_769_599.60),
    (ASSETS + "归属于上市公司股 146,128,668.93 107,492,502.73 35.94 99,148,166.13 \n\x0c某某集团股份有限公司 2023 年年度报告摘要 5 / 12 \n"
     "东的净利润 \n", "annual", "net_profit_parent", 146_128_668.93),
    (ASSETS + "2016 年 1 月 1 日 \n项目 会计政策变更前 会计政策变更后 影响数（增加+/减少-） \n"
     "归属于母公司所有者权益 4,197,527,608.29 4,420,620,108.32 223,092,500.03 \n", "annual", "equity_parent", None),
    (ASSETS + "第一季度（调整前） \n调整金额 \n第一季度（调整后） \n（1-3 月份） （1-3 月份） \n"
     "归属于上市公司股东的净利润 19,431,103.42 9,635,617.89 29,066,721.31 \n", "annual", "net_profit_parent", None),
    # by quarter, and the last digit of the first figure stands on the next line: 603236.SH 2020
    (ASSETS + "第一季度 （1-3 月份） 第二季度 （4-6 月份） 第三季度 （7-9 月份） 第四季度 （10-12 月份） \n"
     "经营活动产生的现金流量净额 \n-390,099,666.1\n0 65,741,623.20 -196,559,216.15 122,377,054.83 \n", "annual", "operating_cash_flow", None),
    # the wrong glyphs of one PDF font: 600634.SH 2014
    (ASSETS + WRONG_GLYPHS, "semiannual", "net_profit_parent", 44_782_665.45),
    (ASSETS + WRONG_GLYPHS, "semiannual", "operating_cash_flow", 108_836_920.22),
])
def test_the_row_of_the_main_table_wins_over_every_other_print_of_its_label(text, kind, field, expected):
    got = parse_main_table(text, kind).get(field, {}).get("blind")
    assert got == (expected if expected is None else pytest.approx(expected, abs=0.01))


@pytest.mark.parametrize("text,kind,field,expected", [
    # the unit stands alone on its line: 300132.SZ 2023
    ("主要会计数据和财务指标 \n会计政策变更 \n百万元 \n 2023 年末 \n总资产 2,371.15 3,194.60 3,221.92 -26.41% \n营业收入 1,969.49 2,917.37 2,917.37 -32.49%\n归属于上市公司股东的净资产 1,310.07 1,379.33 1,379.33 -5.02%\n",
     "annual", "total_assets", 2_371.15e6),
    # assets and equity printed in each other's row: 600871.SH 2024H1
    ("主要财务数据 单位：千元 \n总资产 8,724,132 8,023,202 8.7 \n归属于上市公司股东的净资产 75,900,751 75,162,974 1.0\n营业收入 36,873,214 37,241,532 -1.0\n", "semiannual", "equity_parent", None),
    ("主要财务数据 单位：千元 \n总资产 8,724,132 8,023,202 8.7 \n归属于上市公司股东的净资产 75,900,751 75,162,974 1.0\n营业收入 36,873,214 37,241,532 -1.0\n", "semiannual", "total_assets", None),
    # equity far below zero is real: 300104.SZ 2019; a little above assets too, with negative minorities: 300242.SZ 2025
    (HEAD + "总资产（元） 5,907,557,676.78 8,450,006,617.06 -30.09%\n归属于上市公司股东的净资产 -14,329,160,421.37 -3,026,109,742.91\n营业收入 486,000,000.00 1,558,000,000.00\n", "annual", "equity_parent", -14_329_160_421.37),
    (HEAD + "总资产 218,694,649.77 435,393,483.26 -49.77%\n归属于上市公司股东的净资产 248,532,265.77 297,200,376.68 -16.38%\n营业收入 181,159,191.99 200,000,000.00\n", "annual", "equity_parent", 248_532_265.77),
    # cells torn over a page end: 001965.SZ 2020
    # 002286.SZ 2025H1; 600193.SH 2015Q1: no revenue this year; 001299.SZ 2023: a page that breaks its figures in two
    (HEAD + "营业收入(元) 1,399,238,903.60 1,185,567,446.50 18.02%\n扣除股份支付费用影响后的归属于上市公司股东的净利润(元) "
     "95,327,189.76 69,331,995.88 37.49%\n归属于上市公司股东的净利润(元) 92,671,957.63 69,331,995.88 33.66%\n",
     "semiannual", "net_profit_parent", 92671957.63),
    (HEAD + "营业收入 0 19,328,619.60 -100.00%" + FILLER, "q1", "revenue", 0.0),
    (HEAD + "总资产 1,753,659,220.97 1,618,936,213.62 1,618,944,567.77 8.32%\n归属于上市公 1,310,660,97 1,226,806,71 "
     "1,226,781,36 6.84% 676,959,875. 676,916,765.\n司股东的净资产 \n0.48 0.17 3.12 35 11\n", "annual", "equity_parent", None),
    (HEAD + "总资产 94,009,174 90,913,208 91,019,317 3.28% 84,084,253 84,209,911\n,838.88 ,561.92 ,004.27 ,695.73 ,307.41 \n营业收入 7,069,427,042.61 8,185,068,157.04\n归属于上市公司股东的净资产 54,953,527,378.00 49,442,131,558.99\n", "annual", "total_assets", None),
    # running text in 万元 below the words 合并利润表: 300703.SZ 2018Q1
    (HEAD + FILLER + "合并利润表项目。公司实现营业收入\n14,308.28\n万元\n，比上年同期下降\n2.37%\n", "q1", "revenue", None),
    # thousands printed under "单位：元": 601618.SH 2018H1. Torn cents are not whole numbers: 603696.SH 2025
    (HEAD + "总资产 441,236,303 414,565,174 6.43\n归属于上市公司股东的净资产 83,141,824 82,499,829 0.78\n营业收入 126,112,573 101,085,487 24.76\n", "semiannual", "revenue", None),
    (HEAD + "总资产 647,087,248 .36 602,204,171 .32 618,162,689 .88 7.45\n归属于上市公司股东的净资产 500,000,000.00 400,000,000.00\n营业收入 647,000,000.00 602,000,000.00\n",
     "annual", "total_assets", 647_087_248.0),
    # the by-quarter table when one of its four figures is small: 601778.SH 2021
    (HEAD + FILLER + "单位：万元 \n第一季度 第二季度 第三季度 第四季度 \n归属于上市公司股东的净利润 -11,090.29 28,120.28 18,394.97 676.43 \n", "annual", "net_profit_parent", None),
    # running text, and the balance sheet total that carries the word equity: 300967.SZ 2023, 601328.SH 2014
    (HEAD + FILLER.replace("归属于上市公司股东的净资产", "每股") + "相应减少所有者权益 19,996,525.88 元。具体内容详见公告", "annual", "equity_parent", None),
    (HEAD + FILLER.replace("归属于上市公司股东的净资产", "每股") + "负债及股东权益合计 5,954,733,000.00 5,392,452,000.00\n利息净收入", "annual", "equity_parent", None),
    # total equity stands above the share of the parent's owners: 002142.SZ 2014Q3
    ("主要会计数据 单位：人民币千元\n总资产 543,266,000 467,772,601 16.14%\n股东权益 32,730,686 25,521,888 28.25% 22,116,960\n"
     " 其中：归属于母公司股东的权益 32,661,567 25,506,693 28.05% 22,000,000\n", "q3", "equity_parent", 32_661_567e3),
    # ordinary shareholders only stand below the total of a bank without minorities: 000001.SZ 2019Q1
    ("主要会计数据 单位：人民币百万元\n总资产 3,530,180 3,418,592 3.3%\n股东权益 250,938 240,042 4.5%\n归属于普通股股东的股东权益 230,985 220,089 5.0%\n"
     "营业收入 32,476 28,026 15.9%\n", "q1", "equity_parent", 250_938e6),
    # a broker's own risk table and a balance sheet total: 601995.SH 2024Q3, 601628.SH 2019Q1
    (HEAD + FILLER.replace("归属于上市公司股东的净资产", "每股") + "净资产 82,452,170,881 78,137,322,506\n各项风险资本准备之和 25,233,618,269", "q1", "equity_parent", None),
    (HEAD + FILLER.replace("归属于上市公司股东的净资产", "每股") + "股东权益合计 369,439,000,000 323,290,000,000\n负债及股东权益总计 3,373,287,000,000", "q1", "equity_parent", None),
])
def test_units_that_the_rest_of_the_table_contradicts(text, kind, field, expected):
    got = parse_main_table(text, kind).get(field, {}).get("blind")
    assert got == (expected if expected is None else pytest.approx(expected, abs=0.01))


@pytest.mark.parametrize("text,kind,field,expected", [
    # 300166.SZ 2023: a loss whose sign and cents stand on other lines of its narrow column
    (HEAD + "归属于上市公司股东的净利润 \n- 386,361,434. \n- 361,136,453. \n- 361,207,628. \n-6.96% 301,962,926.86" + YUAN,
     "annual", "net_profit_parent", -386_361_434.0),
    # 688244.SH 2024: under 1,000 in 万元, proved by the printed growth; 605255.SH 2024Q1 prints nothing that proves it
    ("主要会计数据和财务指标 单位：万元 \n归属于上市公司股东的净利润 848.22 3,110.54 -72.73 5,080.64\n总资产 211,472.68 210,372.97\n"
     "营业收入 108,436.54 101,352.89 6.99\n", "annual", "net_profit_parent", 8_482_200.0),
    ("主要会计数据和财务指标 单位：万元 \n归属于上市公司股东的净利润 972.92 10.44\n总资产 211,472.68 210,372.97\n"
     "营业收入 108,436.54 101,352.89 6.99\n", "q1", "net_profit_parent", None),
    # 000063.SZ 2016Q1, 600871.SH 2019, 000012.SZ 2018Q1, 601328.SH 2019, 601658.SH 2021
    (HEAD + "归属于上市公司普通股股东的净利润(千元人民币) \n 949,510 818,723 15.97%" + FILLER, "q1", "net_profit_parent", 949_510_000.0),
    ("主要会计数据和财务指标 单位：千元 \n归属于上市公司股东的\n净利润  （亏损以 “-”号填\n列）  \n914,244 142,056 543.6"
     "\n总资产 62,069,378 60,904,715 1.9\n营业收入 69,870,147 58,409,078 19.6\n", "annual", "net_profit_parent", 914_244_000.0),
    (HEAD + "归属于上市公司股东的净利润(元)[注(1)] 159,382,821 170,130,942 -6.32%" + FILLER, "q1", "net_profit_parent", 159_382_821.0),
    (LOOSE + "净利润（归属于母公司股东）  77,281 73,630  4.96  70,223\n扣除非经常性损益后的净利润\n（归属于母公司股东）\n 76,619 73,281 4.56"
     "\n资产总额 9,905,600 9,531,171\n", "annual", "net_profit_parent", 77_281e6),
    (LOOSE + "归属于银行股东的净利润   76,170      64,199  18.65 60,933\n资产总额 12,587,873 11,353,263\n营业收入 318,762 286,202",
     "annual", "net_profit_parent", 76_170e6),
    # 600569.SH 2025H1 and 601789.SH 2022: the label wraps around its figures, there over a page end
    (HEAD + "归属于上市公司股 38,058,251.14 -1,263,058,871.61 不适用\n东的净利润" + YUAN, "semiannual", "net_profit_parent", 38_058_251.14),
    (HEAD + "归属于上市公司股 348,790,038.37 415,745,740.78 -16.10 279,589,539.24 \n\f宁波建工股份有限公司 2022 年年度报告摘要 \n东的净利润" + YUAN,
     "annual", "net_profit_parent", 348_790_038.37),
])
def test_layouts_that_left_profits_missing(text, kind, field, expected):
    cell = parse_main_table(text, kind).get(field)
    assert (cell and cell["blind"]) == expected


def test_wrong_total_assets_void_the_whole_table():
    """Total assets of 1.1 million yuan: the unit is wrong, and so is every other row of the table."""
    cells = parse_main_table(HEAD + "营业收入 108,436.54 101,352.89 6.99\n归属于上市公司股东的净利润 84,822.22 51,054.37 66.14\n"
                             "总资产 1,147,267.14 1,037,259.92\n归属于上市公司股东的净资产 503,133.87 485,204.11\n", "annual")
    assert len(cells) == 4 and all(cell["blind"] is None for cell in cells.values())


def test_the_unit_of_a_table_is_applied():
    for name, factor in (("千元", 1e3), ("万元", 1e4), ("百万元", 1e6)):
        cells = parse_main_table(f"主要会计数据和财务指标 单位：{name} \n营业收入 1,084,366 701,352 54.61\n"
                                 "归属于上市公司股东的净利润 84,822 51,054 66.14\n总资产 11,472,671 10,372,599\n", "annual")
        assert cells["net_profit_parent"]["blind"] == 84_822 * factor, name


def test_matches_uses_the_printed_precision():
    assert matches(1_234_567.0, 1_230_000.0, 1e4, 0)
    assert not matches(1_244_567.0, 1_230_000.0, 1e4, 0)


@pytest.mark.parametrize("title, expected", [
    ("二○○八年年度报告摘要", [(2008, "annual")]),
    ("2OO7年第三季度报告", [(2007, "q3")]),
    ("2006年年度报告及2007年第一季度报告补充更正公告", [(2006, "annual"), (2007, "q1")]),
    ("第三季度报告更正公告", [(None, "q3")]),
    ("关于前期会计差错更正及追溯调整的公告", []),
])
def test_title_periods(title, expected):
    assert disclosures.title_periods(title) == expected


@pytest.mark.parametrize("title, kind", [
    ("中国国际航空股份有限公司2021年第三季度报告", "full"),       # a name, not a foreign-language filing
    ("中芯国际2020年年度报告摘要", "abstract"),
    ("中国平安：平安银行股份有限公司2022年第一季度报告", "other"),   # the subsidiary's report
    ("经纬恒润：北京经纬恒润科技股份有限公司2022年第一季度报告", "full"),
    ("公告2022-013（中国第一重型机械股份公司2022年第一季度报告）", "full"),
    ("中国人寿偿付能力季度报告摘要（2022年第三季度）", "notice"),       # a solvency report, not the quarterly report
    ("2020 Annual Report", "foreign"),
    ("2010年年度报告（英文版）", "foreign"),
    ("2010年年度报告（国际财务报告准则）", "foreign"),
])
def test_foreign_language_filings_are_told_from_company_names(title, kind):
    assert disclosures.classify_title(title)["doc_kind"] == kind


def test_a_report_of_another_company_is_recognised_by_its_opening():
    bank = "平安银行股份有限公司 \n2018 年第三季度报告 \n第一节 重要提示"
    openings = [("000001.SZ", bank)] * 10 + [
        ("601318.SH", bank),                                                           # no code line: 2018Q3
        ("601318.SH", "平安银行 2018年半年度报告摘要 \n证券代码：000001 \n证券简称：平安银行"),     # no full name: 2018H1
        ("601318.SH", "公司代码：601318 公司简称：中国平安 \n中国平安保险(集团)股份有限公司 2019年年度报告摘要"),
        ("002148.SZ", "北京北纬通信科技股份有限公司2014年第一季度报告正文 \n证券代码：002418"),       # its code is mistyped
        ("002452.SZ", "证券代码：002452 \n前10名股东 平安银行股份有限公司 5.1%"),                 # a shareholder
        ("601318.SH", bank + "\n证券代码：601318"),                                       # its own code beside another's name
        ("600000.SH", ""),
        ("603993.SH", "投资者应当到上海证券交易所、香 港 联 合 交 易 所 有 限 公 司网站阅读全文")] + [      # H shares
        ("601318.SH", "香港联合交易所有限公司 \n证券代码：601318")] * 10
    documents = pd.DataFrame([(s, *disclosures.opening_identity(t)) for s, t in openings], columns=["symbol", "name", "codes"])
    codes = {"000001": "000001.SZ", "601318": "601318.SH", "002418": "002418.SZ", "002148": "002148.SZ", "002452": "002452.SZ"}
    other = disclosures.of_another_company(documents, codes)
    assert other[other].index.tolist() == [10, 11]


# -- adapters: offline payload shapes ----------------------------------------

class _Client:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def post_json(self, url, data, headers=None):
        self.calls.append(data)
        return FetchOutcome(True, url, "OK", 200, payload=self.answer(data))

    def get_json(self, url, params=None, headers=None):
        self.calls.append(params)
        return FetchOutcome(True, url, "OK", 200, payload=self.answer(params))


def test_cninfo_window_above_the_server_cap_is_reported_short():
    """Past page 100 the server repeats page 100; the caller must split the window."""
    client = _Client(lambda d: {"totalAnnouncement": 3874, "announcements": [
        {"announcementId": f"{min(int(d['pageNum']), 100)}-{i}"} for i in range(30)]})
    rows, total = CninfoDisclosureSource(client).query_window(start="2018-04-16", end="2018-04-30")
    assert total == 3874 and len(rows) < total and len(client.calls) == 1


def test_sina_empty_answer_is_not_a_success_with_rows():
    client = _Client(lambda d: {"result": {"status": {"code": 0}, "data": None}})
    assert SinaStatementSource(client).fetch("835305.BJ", "income").retry_class == RETRY_EMPTY


def test_analyst_source_never_returns_eps_forecasts():
    """predict*Eps are re-based to the current year by the vendor."""
    client = _Client(lambda d: {"hits": 1, "TotalPage": 1, "data": [
        {"infoCode": "A", "stockCode": "600519", "publishDate": "2019-04-01", "predictThisYearEps": "9.9"}]})
    rows, _ = EastmoneyReportSource(client).window("2019-04-01", "2019-04-30")
    assert set(rows[0]) == set(REPORT_FIELDS) and not any("predict" in k for k in rows[0])


def test_vendor_zero_amounts_are_missing_not_break_even():
    row = {"SECURITY_CODE": "601117", "REPORT_DATE": "2010-12-31 00:00:00", "NOTICE_DATE": "2011-01-19 00:00:00",
           "PREDICT_FINANCE_CODE": "004", "PREDICT_AMT_LOWER": 0, "PREDICT_AMT_UPPER": 0, "ADD_AMP_LOWER": 55,
           "ADD_AMP_UPPER": 65, "_retrieved_at": "t"}
    out = fundamental_events.eastmoney_guidance([row], {"601117": "601117.SH"}, SESSIONS).iloc[0]
    assert np.isnan(out["profit_lower"]) and out["growth_lower"] == pytest.approx(0.55)
    assert out["available_at"] == pd.Timestamp("2011-01-20")


def test_a_report_the_vendor_received_late_is_dated_at_receipt():
    row = {"infoCode": "AP202206081570793919", "stockCode": "600754", "publishDate": "2022-04-30 00:00:00.000",
           "orgSName": "x", "emRatingName": "买入", "lastEmRatingName": "买入", "ratingChange": 3, "_retrieved_at": "t"}
    out = fundamental_events.rating_events([row], {"600754": "600754.SH"}, pd.bdate_range("2022-01-01", "2022-12-31"))
    assert out["available_at"].iloc[0] == pd.Timestamp("2022-06-09")


@pytest.mark.parametrize("text, prior, revision, expected", [
    ("归属于上市公司股东的净利润 盈利：500 万元~900 万元 亏损：-73.16 万元 基本每股收益", -731_600.0, False, (5e6, 9e6)),
    ("归属于上市公司股东的净利润 比上年同期下降：190%～220% \n盈利：221 万元 \n亏损：-200 万元～-265 万元", 2_211_862.0, False,
     (-2.65e6, -2.0e6)),                                          # columns in reverse order
    ("预计公司 2010 年度归属于上市公司股东的净利润较上年同期增长 55%--65%。", 979e6, False, (1.51745e9, 1.61535e9)),
    ("净利润（万元） 6800～7300 11000～12000 177.10", 1_771_001.3, True, None),   # no 修正后 mark: not read
    # 600693.SH 2017: the amount is the change on last year, not the profit
    ("预计归属于上市公司股东的净利润与上年同期相比，将增加 13,136 万元到17,178 万元，同比增加130%到 170%。", 101_046_700.0, False,
     (232_407_410.0, 272_826_090.0)),
    # 300534.SZ 2019: one end of the range equals last year's profit
    ("归属于上市公司股东的净利润 比上年同期下降 0%-30% 盈利：1068 万元 盈利：748 万元—1068 万元", 1.068e7, False, (7.48e6, 1.068e7)),
    # 002714.SZ 2025: 净利润 stands above the row for the parent's shareholders
    ("净利润 盈利：105.00 亿元–110.00 亿元 归属于上市公司股东的净利润 盈利：102.00 亿元–107.00 亿元", 8.29e8, False, (1.02e10, 1.07e10)),
    ("项目 修正前 修正后 上年同期 净利润（万元） 6800～7300 11000～12000 177.10", 1_771_001.3, True, (1.1e8, 1.2e8)),
])
def test_guidance_ranges(text, prior, revision, expected):
    got = parse_guidance(text, prior=prior, revision=revision)
    assert (got is None) if expected is None else (got["profit_lower"], got["profit_upper"]) == pytest.approx(expected)


def test_vendor_guidance_is_dated_at_the_last_notice_of_its_period():
    period = pd.Timestamp("2017-12-31")
    vendor = pd.DataFrame({"symbol": ["A", "B", "C"], "report_period": period,
                           "ann_date": pd.to_datetime(["2018-01-10", "2018-03-01", "2018-01-10"]),
                           "available_at": pd.NaT, "profit_lower": [1.0, 2.0, 3.0]})
    last = pd.Series(pd.to_datetime(["2018-02-27", "2018-02-01"]),
                     index=pd.MultiIndex.from_tuples([("A", period), ("B", period)]))
    dated, moved = fundamental_events.date_at_last_notice(vendor, last, SESSIONS)
    assert moved == 1
    assert dated["ann_date"].dt.strftime("%m-%d").tolist() == ["02-27", "03-01", "01-10"]   # never earlier
    assert (dated["available_at"] > dated["ann_date"]).all()


def test_values_from_after_the_cut_are_found_by_the_table_comparison():
    table, *_ = _build("kangmei_600518.json")
    cut = pd.Timestamp("2018-12-31")
    known = table[table["available_at"] <= cut]
    clean = pit_fundamentals.values_from_after(table, known, cut)
    assert clean["checked"].sum() > 20 and clean["from_later"].sum() == 0
    leaked = table.copy()
    row = leaked["report_period"].eq(FY2017) & leaked["value_vintage"].eq("verified_first_reported")
    leaked.loc[row, "income_net_profit_parent"] = 2_149_836_281.41      # the 2019 figure on the 2018 row
    found = pit_fundamentals.values_from_after(leaked, known, cut)
    assert found.loc[("verified_first_reported", "income_net_profit_parent"), "from_later"] == 1


# --- downloads keep clear of the morning job and stop when the host refuses -------------------

def _supervisor(tmp_path, log=""):
    lock = tmp_path / ".catchup_supervisor.lock"
    lock.touch()
    (tmp_path / "catchup_supervisor.log").write_text(log)
    table = tmp_path / "locks"
    table.write_text("")
    return lock, table


def _run(start, *lines):
    return f"=== catchup supervisor start {start}+09:00 (max_iters=8 timeout=10800s) ===\n" + "".join(
        f"{line}\n" for line in lines)


CALENDAR = "evidence refresh calendar rc=0"
RETRY = "ST register refresh FAILED 2026-12-23T06:30:30+09:00 (see refresh.log) -- asking again in 1800s"
ITER = "--- iter 1 2026-12-23T06:01:11+09:00: panel_max=2026-12-21 target=2026-12-22 state=BEHIND"
END = "=== catchup supervisor end 2026-12-23T13:05:07+09:00 ==="
INCOMPLETE = "=== catchup supervisor end-incomplete 2026-12-23T13:05:07+09:00 ==="
ABORT = "=== catchup supervisor ABORT 2026-12-23T06:01:13+09:00 ==="
YESTERDAY = _run("2026-12-22T06:00:01", CALENDAR, ITER.replace("12-23T", "12-22T"), END.replace("12-23T", "12-22T"))
MORNING = "2026-12-23T06:00:01"


@pytest.mark.parametrize("now,held,log,allowed", [
    # nobody holds the lock
    ("2026-12-23T05:44:59", False, "", True),
    ("2026-12-23T05:45:00", False, YESTERDAY, False),
    ("2026-12-23T12:00:00", False, YESTERDAY, False),
    ("2026-12-23T13:06:00", False, YESTERDAY + _run(MORNING, CALENDAR, ITER, END), True),
    ("2026-12-23T14:00:00", False, YESTERDAY + _run(MORNING, CALENDAR, ITER, INCOMPLETE), False),
    # 2026-12-23 as it happened: the first iteration was logged, then the chain aborted
    ("2026-12-23T13:45:00", False, YESTERDAY + _run(MORNING, CALENDAR, ITER, ABORT), False),
    ("2026-12-23T08:00:00", False, YESTERDAY + _run(MORNING, CALENDAR, ABORT), False),
    ("2026-12-26T09:00:00", False, "", True),                                           # Saturday
    # a run is going on
    ("2026-12-23T06:00:02", True, YESTERDAY, False),                                    # start not logged yet
    ("2026-12-23T06:40:00", True, YESTERDAY + _run(MORNING, CALENDAR, RETRY), False),   # register retries
    ("2026-12-23T07:00:00", True, YESTERDAY + _run(MORNING, CALENDAR, ITER), True),
    ("2026-12-23T17:05:00", True, _run(MORNING, ITER, ABORT) + _run("2026-12-23T17:01:00", CALENDAR), False),
    ("2026-12-23T17:20:00", True, _run(MORNING, ITER, ABORT) + _run("2026-12-23T17:01:00", ITER), True),
    ("2026-12-23T17:00:59", True, _run(MORNING, ITER, ABORT), False),                   # restarted, not logged
    ("2026-12-24T02:00:00", True, _run("2026-12-23T17:01:00", ITER), True),             # past midnight
    ("2026-12-24T05:45:00", True, _run("2026-12-23T17:01:00", ITER), False),            # next morning's stop
    ("2026-12-24T05:50:00", False, _run("2026-12-24T00:30:00", ITER, END.replace("23T13", "24T04")),
     False),                                                                            # 06:00 is still to come
])
def test_download_window_is_closed_while_the_chain_needs_cninfo(tmp_path, now, held, log, allowed):
    lock, table = _supervisor(tmp_path, log)
    if held:
        info = lock.stat()
        table.write_text(f"1: FLOCK  ADVISORY  WRITE 77 {os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:"
                         f"{info.st_ino} 0 EOF\n")
    reason = fetch_window.paused_reason(pd.Timestamp(now, tz="Asia/Tokyo").to_pydatetime(),
                                        folder=tmp_path, locks=table)
    assert (reason is None) is allowed, reason


def test_a_held_supervisor_lock_is_seen_and_never_taken(tmp_path):
    lock, table = _supervisor(tmp_path, _run(MORNING, CALENDAR))
    night = pd.Timestamp("2026-12-24T02:00:00", tz="Asia/Tokyo").to_pydatetime()
    with lock.open() as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "still needs cninfo" in fetch_window.paused_reason(night, folder=tmp_path)
    assert fetch_window.paused_reason(night, folder=tmp_path) is None
    assert "fcntl" not in Path(fetch_window.__file__).read_text()


def test_unreadable_supervisor_state_closes_the_window(tmp_path):
    lock, table = _supervisor(tmp_path, "=== catchup supervisor start garbage ===\n" + ITER + "\n")
    noon = pd.Timestamp("2026-12-23T12:00:00", tz="Asia/Tokyo").to_pydatetime()
    ask = lambda locks=table: fetch_window.paused_reason(noon, folder=tmp_path, locks=locks)  # noqa: E731
    assert "cannot read" in ask()
    (tmp_path / "catchup_supervisor.log").write_text("nothing here\n")
    assert "no supervisor run" in ask()
    (tmp_path / "catchup_supervisor.log").unlink()
    assert "cannot read" in ask()
    assert "cannot read" in ask(tmp_path / "absent")
    lock.unlink()
    assert "cannot read" in ask()


def _fake_host(monkeypatch, answers):
    calls = []

    def download(url):
        calls.append(url)
        answer = answers(len(calls))
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(filing_store, "_download", download)
    return calls


JOBS = [(str(i), f"u{i}", "annual") for i in range(40)]
PAGE = b"<html><body>text</body></html>"


@pytest.mark.parametrize("error,limit", [(filing_store.HostRefused("HTTP 403"), 4), (OSError("reset"), 5 + 3)])
def test_download_stops_when_the_host_refuses(tmp_path, monkeypatch, error, limit):
    calls = _fake_host(monkeypatch, lambda n: error)
    with pytest.raises(filing_store.HostRefused):
        filing_store.fetch_filings(JOBS, tmp_path / "s.sqlite", threads=2, workers=1)
    assert len(calls) <= limit


def test_a_failed_download_is_not_stored(tmp_path, monkeypatch):
    """Two documents in turn fail; they are errors in the store and are asked for again."""
    calls = _fake_host(monkeypatch, lambda n: OSError("reset") if n in (2, 3) else PAGE)
    store = tmp_path / "s.sqlite"
    first = filing_store.fetch_filings(JOBS[:6], store, threads=1, workers=1)
    assert (first["stored"], first["failed"]) == (4, 2)
    assert filing_store.check_store(store) == {"stored": 4, "with_error": 2}
    assert filing_store.stored_ids(filing_store.open_store(store)) == {i for i, *_ in JOBS[:6]} - {calls[1][1:], calls[2][1:]}
    filing_store.fetch_filings(JOBS[:6], store, threads=1, workers=1)
    assert calls[6:] == calls[1:3] and filing_store.check_store(store)["stored"] == 6
    assert filing_store.extractor_versions(store, [i for i, *_ in JOBS]) == {filing_store.PYPDF_VERSION: 6}


@pytest.mark.parametrize("complete,read", [(True, 10), (False, 40)])
def test_pages_after_the_tenth_are_read_while_a_value_is_missing(monkeypatch, complete, read):
    import pypdf

    table = (HEAD + "营业收入 1,084,366,546.37 701,352,027.89 54.61\n归属于上市公司股东的净利润 84,822,221.14 51,054,371.20 66.14\n"
             "经营活动产生的现金流量净额 " + ("14,822,221.14 11,054,371.20" if complete else "14,822,22 11,054,371.20") + FILLER)

    class Page:
        def __init__(self, number):
            self.number = number

        def extract_text(self):
            return table if self.number == 2 else f"page {self.number}"

    monkeypatch.setattr(pypdf, "PdfReader", lambda _: type("Reader", (), {"pages": [Page(i) for i in range(50)]}))
    text, pages, parsed = filing_store.extract(b"%PDF-1.4", "annual")
    assert (text.count("\f") + 1, pages) == (read, 50) and parsed["net_profit_parent"]["blind"] == 84_822_221.14


def test_html_cleaning_keeps_the_text_and_is_linear():
    page = "<html><STYLE>p {x}</style><script>if (a<b) {}</script><p>营业收入&nbsp;5</p><td>6</td></html> 1 < 2"
    assert filing_store._html_text(page.encode()).split() == ["营业收入", "5", "6", "1", "<", "2"]
    for unclosed in (b"<script>", b"<style ", b"<"):
        started = time.process_time()
        filing_store._html_text(b"<p>x</p>" + unclosed * (150_000 // len(unclosed)))
        assert time.process_time() - started < 1


def test_restart_skips_whole_documents_and_a_pause_stops_requests(tmp_path, monkeypatch):
    calls = _fake_host(monkeypatch, lambda n: PAGE)
    store = tmp_path / "s.sqlite"
    first = filing_store.fetch_filings(JOBS, store, threads=2, workers=1,
                                       paused=lambda: "stop" if len(calls) >= 10 else None)
    assert first["stopped"] == "stop" and 10 <= len(calls) <= 12 and first["stored"] == len(calls)
    assert filing_store.check_store(store) == {"stored": len(calls), "with_error": 0}
    filing_store.fetch_filings(JOBS, store, threads=2, workers=1)
    assert sorted(calls) == sorted(url for _, url, _ in JOBS)          # each document asked for once
    with sqlite3.connect(store) as db:
        db.execute("UPDATE filings SET text_z = substr(text_z, 1, 6) WHERE announcement_id = '3'")
    with pytest.raises(zlib.error):
        filing_store.check_store(store)
