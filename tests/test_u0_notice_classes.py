"""The title rules: kinds, classes and the usual traps; and the check against a second vendor."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests

from quantagent.data.ashare import notice_classes as nc
from quantagent.data.ashare import notice_vendor_check as vc
from quantagent.data.ashare.notice_classes import Rules

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULES = Rules(CONFIGS / "notice_classes.json")
SCOPE = vc.Scope(CONFIGS / "notice_vendor_scope.json")


@pytest.mark.parametrize("title, classes", [
    ("关于控股股东减持股份计划的预披露公告", "reduction_plan"),
    ("关于控股股东减持计划实施进展的公告", "reduction_done"),
    ("关于股东减持股份结果公告", "reduction_done"),
    ("关于股东减持公司股份的公告", "reduction_done"),
    ("关于终止减持计划的公告", "reduction_done"),
    ("关于控股股东承诺不减持公司股份的公告", ""),
    ("关于员工持股计划减持公告", "reduction_done||employee_share_plan"),
    ("关于控股股东增持公司股份计划的公告", "holding_increase"),
    ("关于以集中竞价交易方式回购股份的预案", "buyback_plan"),
    ("关于回购公司股份的进展公告", "buyback_progress"),
    ("关于回购注销部分限制性股票的公告", "equity_incentive"),
    ("关于控股股东股份解除质押的公告", "pledge_release"),
    ("关于控股股东股份解除质押及再质押的公告", "pledge||pledge_release"),
    ("关于股份质押式回购交易提前购回的公告", "pledge_release"),
    ("关于对深圳证券交易所关注函回复的公告", "exchange_inquiry"),
    ("关于收到中国证监会立案调查通知书的公告", "investigation_penalty"),
    ("关于最近五年未被证券监管部门处罚的公告", ""),
    ("关于非公开发行限售股份上市流通的提示性公告", "lockup_expiry"),
    ("2018年度利润分配及资本公积金转增股本预案公告", "dividend"),
    ("关于股票停牌核查结果暨复牌公告", "resumption"),
    ("2018年度业绩快报", "flash_report"),
    ("关于公司股票可能被暂停上市的风险提示公告", "delisting_risk"),
    ("投资者关系活动记录表", "investor_meeting_record"),
    ("关于股东办理股票解质押的公告", "pledge_release"),
    ("延期复牌公告", "halt"),
    ("关于与关联方共同增资的公告", "related_party"),
    ("关于非公开发行股票发行结果暨重大资产置换的公告", "private_placement||restructuring_acquisition"),
    ("关于控股股东部分股份质押延期购回的公告", "pledge"),
    ("关于控股股东股票质押式回购交易部分提前购回的公告", "pledge_release"),
    ("关于签署资产管理合同暨第一期员工持股计划实施进展的公告", "employee_share_plan"),
    ("关于签订投资意向合同的公告", ""),
    ("关于签署垃圾焚烧发电项目特许经营协议的公告", "contract_won"),
    ("关于撤回公司股票在上海证券交易所交易的方案", "delisting_risk"),
    ("关于为恢复上市所采取的措施的公告", "delisting_risk"),
    ("关于控股股东及其关联方股东配股承诺的公告", "rights_issue"),
    ("控股股东及其他关联方资金占用情况的专项说明", "related_party"),
    ("关于股东增持股份获豁免要约收购义务的公告", "holding_increase"),
    ("关于出售资产暨关联交易实施完成的公告", "restructuring_acquisition||related_party"),
    ("关于控股股东股权转让的公告", ""),
    ("《关于回购股份预案的公告》之补充修订的公告", "buyback_plan||correction"),
    ("2018年度业绩预告修正公告", "profit_preview||correction"),
    ("关于对股票交易异常波动问询函的回复", "abnormal_price_movement"),
    ("关于对上海证券交易所股票交易异常波动问询函的回复公告", "exchange_inquiry||abnormal_price_movement"),
])
def test_classes_of_company_notices(title, classes):
    assert RULES.read(title)[1] == classes


@pytest.mark.parametrize("title, kind, classes", [
    ("北京市中伦律师事务所关于公司回购股份的法律意见书", "intermediary", ""),
    ("中信证券股份有限公司关于公司限售股上市流通的核查意见", "intermediary", ""),
    ("关于更换保荐代表人的公告", "notice", ""),
    ("独立董事关于回购股份预案的独立意见", "board_opinion", ""),
    ("2018年第一次临时股东大会会议资料", "meeting_papers", "shareholder_meeting"),
    ("2018年年度报告(更新后)", "periodic_report", "correction"),
    ("股东大会议事规则", "rules", ""),
    ("投资者调研接待办法", "rules", ""),
    ("战略委员会议事规则（2012年1月）等", "rules", ""),
    ("监事会关于公司会计政策变更的说明", "board_opinion", ""),
    ("董事会审计委员会2018年度履职情况报告", "board_opinion", ""),
    ("独立董事提名人声明", "notice", ""),
    ("股东大会议事规则修正案（尚须股东大会审议）", "rules", ""),
    ("华普天健会计师事务所对上交所关于公司转让子公司股权的问询函的回复", "intermediary", ""),
    ("独立董事对公司对外担保情况的专项说明", "board_opinion", ""),
    ("2018年年度报告(英文版)", "english", ""),
])
def test_kind_of_document(title, kind, classes):
    assert RULES.read(title)[:2] == (kind, classes)


def test_stage_and_subsidiary():
    assert RULES.read("关于子公司终止收购股权的公告")[2:] == ("ended", True)
    assert RULES.read("关于重大资产重组进展公告")[2:] == ("progress", False)


def test_bare_title_ignores_prefix_brackets_and_name():
    names = vc.name_forms(["*ST甲公司", "甲公司A"])
    assert vc.bare_title("甲公司：*ST甲公司关于（2019年）分红的公告", names) == vc.bare_title("关于2019年分红的公告", names)


class Answer:
    status_code = 200

    def __init__(self, rows):
        self.rows = rows

    def json(self):
        return {"data": {"total_hits": len(self.rows), "list": self.rows}}


class Session:
    def __init__(self, by_code):
        self.by_code, self.asked = by_code, []

    def get(self, url, params=None, **_):
        self.asked.append(params["stock_list"])
        rows = [{"art_code": "a", "notice_date": f"{day} 00:00:00", "title": title,
                 "codes": [{"stock_code": params["stock_list"], "short_name": "甲公司"}]}
                for day, title in self.by_code.get(params["stock_list"], [])]
        return Answer(rows)


def test_vendor_check_counts_what_we_lack(tmp_path):
    master = pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"], "listing_date": pd.to_datetime(["1991-01-01"] * 2),
                           "delisting_date": pd.to_datetime([None, None])})
    table = pd.DataFrame({"master_symbol": ["000001.SZ"], "name": ["甲公司"], "title": ["甲公司:董事会决议公告"],
                          "dated": pd.to_datetime(["2019-01-10"]), "tab": ["notices"]})
    built = {("sz", "201901")}
    good = Session({"000001": [("2019-01-09", "董事会决议公告")]})
    got = vc.run(table, master, built, tmp_path, SCOPE, session=good, sleep=lambda _: None)
    assert (got["status"], got["silent_company_months"], got["other_company_months"], got["found"]) == ("PASS", 1, 1, 1)
    again = vc.run(table, master, built, tmp_path, SCOPE, session=Session({}), sleep=lambda _: None)
    assert again["requests"] == 0 and again["status"] == "PASS"

    (tmp_path / "other").mkdir()
    bad = Session({"000002": [("2019-01-15", "重大合同公告")], "000001": [("2019-01-20", "另一公告")]})
    got = vc.run(table, master, built, tmp_path / "other", SCOPE, session=bad, sleep=lambda _: None)
    assert (got["status"], got["silent_with_a_notice_we_lack"], got["found_share"]) == ("FAIL", 1, 0.0)


def test_vendor_refusal_stops():
    class Refuses:
        def __init__(self, status):
            self.status, self.sent = status, 0

        def get(self, *a, **k):
            self.sent += 1
            if self.status is None:
                raise requests.ConnectionError("x")
            answer = Answer([])
            answer.status_code = self.status
            return answer

    for status, sent in ((429, 1), (403, 1), (None, 5)):
        session = Refuses(status)
        with pytest.raises(vc.Stopped):
            vc.Vendor(session, sleep=lambda _: None).company_month("000001", "201901")
        assert session.sent == sent


def test_draw_is_fixed_and_spread_over_years():
    months = pd.DataFrame([(f"{i:06d}.SZ", "sz", f"{y}01", i % 2 == 0) for y in (2012, 2019) for i in range(600)],
                          columns=["symbol", "plate", "month", "silent"])
    one, two = vc.draw(months), vc.draw(months)
    assert one.equals(two) and len(one) == 400
    assert one.groupby(["silent", one["month"].str[:4]]).size().tolist() == [100] * 4


def test_the_reading_is_scored_against_titles_both_readers_agree_on():
    rules = {i: {"halt"} for i in range(20)} | {20: set(), 21: {"pledge"}}
    one = {i: {"halt"} for i in range(19)} | {19: set(), 20: {"halt"}, 21: {"pledge"}}
    two = dict(one) | {21: set()}                                  # disagreed: left out
    got = nc.score(rules, one, two)
    assert (got["status"], got["agreed"], got["unclassed_with_a_class"]) == ("FAIL", 21, 1)
    assert got["classes"]["halt"] == {"titles": 21, "precision": 0.95, "recall": 0.95, "passes": True}
    assert got["precision"] == 0.95 and got["classes_failed"] == []          # pooled below 0.97
    same = {i: rules[i] for i in rules}
    assert nc.score(rules, same, same)["status"] == "PASS"
    assert nc.score(rules, {}, {})["status"] == "NOT_RUN"


@pytest.mark.parametrize("vendor, ours", [
    ("600444:甲公司:董事会决议公告(2019/01/05)", "董事会决议公告"),
    ("600444：甲公司关于变更的公告", "关于变更的公告"),
    ("甲公司:600444甲公司投资者关系管理制度20190130", "投资者关系管理制度"),
    ("甲公司投资者活动记录表20190314", "甲公司投资者活动记录表"),
])
def test_bare_title_takes_off_codes_and_date_stamps(vendor, ours):
    assert vc.bare_title(vendor, ["甲公司"]) == vc.bare_title(ours, ["甲公司"])


def test_bare_title_keeps_a_year_in_the_title():
    assert vc.bare_title("2018年年度报告(2018)", []) == "2018年年度报告2018"


def test_only_differences_of_writing_are_undone():
    assert vc.bare_title("公司章程(二〇二〇年五月修订)", []) == vc.bare_title("公司章程（2020年5月修订）", [])
    assert vc.bare_title("第十一届董事会第二十三次会议决议", []) == vc.bare_title("第11届董事会第23次会议决议", [])
    mine = pd.DataFrame({"title": ["独立董事意见"] * 2 + ["2019年年度报告（已取消）"], "name": ["甲公司"] * 3,
                         "dated": pd.to_datetime(["2020-04-18"] * 3), "tab": ["notices"] * 3})
    vendor = [{"date": "2020-04-18", "title": f"甲公司:{t}", "name": "甲公司", "codes": 1}
              for t in ("独立董事意见(1)", "独立董事意见(2)", "独立董事意见(3)", "2019年年度报告")]
    got = vc.compare(vendor, mine, "202004", {"202004"})
    assert got["found"] == 3 and [u["title"] for u in got["unseen"]] == ["甲公司:独立董事意见(3)"]


def test_the_sites_later_cancel_mark_reaches_no_class_or_stage():
    assert RULES.read("关于股东减持股份计划的公告（已取消）") == RULES.read("关于股东减持股份计划的公告")


def test_scope_is_the_vendors_category_not_the_match():
    letter = {"title": "甲公司关注函", "categories": ["001002011004", "010001004"]}
    reply = {"title": "关于深圳证券交易所关注函回复的公告", "categories": ["001002011004"]}
    record = {"title": "投资者调研报告", "categories": ["050003"]}
    hong_kong = {"title": "甲公司:於其他市场发布的公告", "categories": ["001"]}
    assert [SCOPE.out(letter, "SZ"), SCOPE.out(reply, "SZ"), SCOPE.out(hong_kong, "SH")] == [True, False, True]
    assert [SCOPE.out(record, "SH"), SCOPE.out(record, "SZ")] == [True, False]


def test_a_record_found_on_the_second_tab_is_counted_apart():
    mine = pd.DataFrame({"title": ["投资者关系活动记录表"], "name": ["甲公司"],
                         "dated": pd.to_datetime(["2019-01-10"]), "tab": ["relation"]})
    got = vc.compare([{"date": "2019-01-10", "title": "甲公司:投资者关系活动记录表", "name": "甲公司", "codes": 1}],
                     mine, "201901", {"201901"})
    assert (got["found"], got["found_only_on_relation_tab"]) == (1, 1)
