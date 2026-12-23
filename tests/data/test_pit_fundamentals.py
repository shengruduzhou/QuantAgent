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
    slow_characteristics,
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
    known = pit_fundamentals.as_known_at(table, when)
    row = known[(known["symbol"] == symbol) & (known["report_period"] == period)]
    return None if row.empty else row["income_net_profit_parent"].iloc[0]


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


def test_rejected_vendor_items_are_not_in_the_table_and_block_their_characteristics():
    table, *_ = _build("kangmei_600518.json", accepted=AUDITED)
    assert not {"income_operating_cost", "cashflow_capex", "income_basic_eps"} & set(table)
    events = slow_characteristics.characteristic_events(table)
    assert events["roe_ttm"].notna().any()
    assert events[["gross_profitability_ttm", "gross_margin_ttm", "capex_to_assets_ttm"]].isna().all().all()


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
    (HEAD + "归属于上市公司股东的净利润 - 239,330,646.00 12,000,000.00" + FILLER, "annual", "net_profit_parent", None),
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
    (HEAD + "归属于上市公司股东的净利润 -120,070,144.60 \n-\n301,986,914.12" + YUAN, "annual", "net_profit_parent", None),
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


def test_ambiguous_q3_layout_gives_no_blind_value():
    text = ("(一)主要会计数据和财务指标 \n 本报告期 上年同期 \n本报告期比上年同期增减 \n年初至报告期末 \n上年同期 \n年初至报告期末比上年同期增减 \n"
            " 调整前 调整后 调整后 调整前 调整后 调整后 \n营业收入（元） \n1,619,957\n,122.63 \n1,287,782\n,807.58 1,287,782,807.58 25.79% "
            "3,883,655,333.22 3,522,090,922.75 3,522,090,922.75 10.27%\n总资产（元） 11,472,671,426.68 10,372,599,212.97\n")
    cell = parse_main_table(text, "q3")["revenue"]
    assert cell["values"][0] == pytest.approx(1_619_957_122.63)       # digits split across lines rejoined
    assert cell["blind"] is None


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
    ("2020 Annual Report", "foreign"),
    ("2010年年度报告（英文版）", "foreign"),
    ("2010年年度报告（国际财务报告准则）", "foreign"),
])
def test_foreign_language_filings_are_told_from_company_names(title, kind):
    assert disclosures.classify_title(title)["doc_kind"] == kind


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


# -- characteristics -----------------------------------------------------------

def _panel_inputs(table, end="2019-12-31"):
    days = pd.bdate_range("2017-06-01", end)
    keys = pd.DataFrame({"symbol": "600518.SH", "trade_date": days, "close": 20.0})
    actions = pd.DataFrame({"symbol": ["600518.SH"], "ex_date": pd.to_datetime(["2018-07-02"]),
                            "stock_dividend_ratio": [0.5]})
    return dict(keys=keys, table=table, listing=MASTER.set_index("symbol")["listing_date"], actions=actions)


@pytest.mark.parametrize("cutoff", ["2018-06-29", "2018-12-28", "2019-04-30", "2019-05-02"])
def test_truncating_later_data_changes_no_historical_value(cutoff):
    table, *_ = _build("kangmei_600518.json")
    cutoff = pd.Timestamp(cutoff)
    full = slow_characteristics.daily_panel(**_panel_inputs(table))
    past = slow_characteristics.daily_panel(**_panel_inputs(table[table["available_at"] <= cutoff], cutoff))
    expected = full[full["trade_date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(past, expected, check_dtype=False)
    assert past["roe_ttm"].notna().any()


def test_restatement_moves_characteristics_only_from_its_own_date():
    whole, *_ = _build("kangmei_600518.json")
    # reports whose filing is not in the fixture; next test covers what they do
    table = whole[whole["value_vintage"].ne("no_value")]
    panel = slow_characteristics.daily_panel(**_panel_inputs(table)).set_index("trade_date")
    ttm = panel["net_profit_ttm"]
    assert ttm["2018-04-27"] != ttm["2018-04-26"]
    assert ttm.loc["2018-10-29":"2019-04-30"].nunique() == 1
    assert ttm["2019-05-01"] < ttm["2019-04-30"]
    # a 5-for-10 bonus issue scales the share count from its ex-date
    value = panel["market_value"]
    assert value["2018-07-02"] / value["2018-06-29"] == pytest.approx(1.5)


def test_a_report_without_a_usable_value_makes_the_company_missing_not_stale():
    """Showing last quarter's figure instead would depend on what is corrected later."""
    table, *_ = _build("kangmei_600518.json")
    late = table[table["value_vintage"].eq("no_value") & table["report_period"].eq("2019-03-31")]
    assert len(late) == 1 and late["income_net_profit_parent"].isna().all()
    ttm = slow_characteristics.daily_panel(**_panel_inputs(table)).set_index("trade_date")["net_profit_ttm"]
    day = late["available_at"].iloc[0]
    assert np.isfinite(ttm[day - pd.offsets.BDay(1)]) and np.isnan(ttm[day])


def test_percentage_guidance_uses_the_profit_known_at_the_time():
    """FY2018 guidance is measured against FY2017 profit as published by then."""
    table, *_ = _build("kangmei_600518.json")
    guidance = pd.DataFrame({"symbol": "600518.SH", "report_period": [pd.Timestamp("2018-12-31")] * 2,
                             "available_at": pd.to_datetime(["2018-07-02", "2019-06-03"]),
                             "profit_lower": np.nan, "profit_upper": np.nan,
                             "growth_lower": 0.1, "growth_upper": 0.3})
    change = slow_characteristics.guidance_signal(guidance, table)["guided_profit_change"].tolist()
    assert change[0] == pytest.approx(0.2 * 4_100_926_148.57)      # first-reported FY2017
    assert change[1] == pytest.approx(0.2 * 2_149_836_281.41)      # after the restatement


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


def test_rating_window_counts_enter_and_leave():
    ratings = pd.DataFrame({"symbol": "A", "available_at": pd.to_datetime(["2020-01-02", "2020-01-10"]),
                            "rating_direction": [1, -1]})
    signal = slow_characteristics.rating_signal(ratings).set_index("available_at")
    assert signal["analyst_reports_90d"].tolist() == [1, 2, 1, 0]
    assert signal["net_rating_changes_90d"].tolist() == [1, 0, -1, 0]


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
