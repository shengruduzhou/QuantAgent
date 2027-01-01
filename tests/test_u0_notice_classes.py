"""The title rules: kinds, classes and the usual traps; and the check against a second vendor."""
from __future__ import annotations

import json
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


def whole(months):
    """``downloaded`` for months held to their last day."""
    return {(p, m): f"{pd.Timestamp(m + '01') + pd.offsets.MonthEnd(0):%Y-%m-%d}" for p, m in months}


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
    got = vc.run(table, master, built, tmp_path, SCOPE, session=good, downloaded=whole(built), sleep=lambda _: None)
    assert (got["status"], got["silent_company_months"], got["other_company_months"], got["found"]) == ("PASS", 1, 1, 1)
    again = vc.run(table, master, built, tmp_path, SCOPE, session=Session({}), downloaded=whole(built), sleep=lambda _: None)
    assert again["requests"] == 0 and again["status"] == "PASS"

    (tmp_path / "other").mkdir()
    bad = Session({"000002": [("2019-01-15", "重大合同公告")], "000001": [("2019-01-20", "另一公告")]})
    got = vc.run(table, master, built, tmp_path / "other", SCOPE, session=bad, downloaded=whole(built),
                 sleep=lambda _: None)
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


def month_case():
    """Two months held, one drawn from; the vendor has a notice of the 1st of the drawn month."""
    master = pd.DataFrame({"symbol": ["000001.SZ"], "listing_date": pd.to_datetime(["1991-01-01"]),
                           "delisting_date": pd.to_datetime([None])})
    table = pd.DataFrame({"master_symbol": ["000001.SZ"], "name": ["甲公司"], "title": ["董事会决议公告"],
                          "dated": pd.to_datetime(["2019-01-10"]), "tab": ["notices"]})
    return master, table, {("sz", "201901")}, {("sz", "201812"), ("sz", "201901"), ("sz", "201902")}


def test_a_month_held_but_not_drawn_from_excuses_nothing(tmp_path):
    master, table, built, downloaded = month_case()
    session = Session({"000001": [("2019-01-01", "重大合同公告"), ("2019-01-31", "另一公告")]})
    got = vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=whole(downloaded), sleep=lambda _: None)
    assert (got["at_an_edge"], got["vendor_notices_judged"], got["found"], got["status"]) == (0, 2, 0, "NOT_RUN")
    assert len(got["company_months"][0]["unseen"]) == 2


class Short:
    """States more than it gives."""

    def __init__(self, total, items):
        self.total, self.items, self.asked = total, items, 0

    def get(self, url, params=None, **_):
        self.asked += 1
        answer = Answer(self.items if params["page_index"] == "1" else [])
        answer.json = lambda: {"data": {"total_hits": self.total, "list": answer.rows}}
        return answer


@pytest.mark.parametrize("items", [0, 1])
def test_fewer_items_than_stated_is_a_failed_request(items):
    item = {"art_code": "a", "notice_date": "2019-01-09 00:00:00", "title": "公告", "codes": [{"stock_code": "000001"}]}
    session = Short(3, [item] * items)
    with pytest.raises(vc.Stopped, match=f"{items} of 3"):
        vc.Vendor(session, sleep=lambda _: None, clock=lambda: 0.0).company_month("000001", "201901")
    assert session.asked == 5 * (1 + items)


def test_a_vendor_that_pages_in_smaller_steps_is_read_to_the_end():
    class Pages:
        def get(self, url, params=None, **_):
            page = int(params["page_index"])
            rows = [{"art_code": f"{page}", "notice_date": "2019-01-09", "title": "公告",
                     "codes": [{"stock_code": "000001"}]}] if page <= 3 else []
            answer = Answer(rows)
            answer.json = lambda: {"data": {"total_hits": 3, "list": rows}}
            return answer

    got = vc.Vendor(Pages(), sleep=lambda _: None).company_month("000001", "201901")
    assert [r["id"] for r in got] == ["1", "2", "3"]


def test_the_report_counts_the_months_the_vendor_had_nothing_for(tmp_path):
    master, table, built, downloaded = month_case()
    got = vc.run(table, master, built, tmp_path, SCOPE, session=Session({}), downloaded=whole(downloaded),
                 sleep=lambda _: None)
    assert got["other_company_months"] == 1
    assert got["other_company_months_vendor_had_nothing"] == got["other_company_months_nothing_in_scope"] == 1


def many():
    master = pd.DataFrame({"symbol": [f"{i:06d}.SZ" for i in range(1, 61)],
                           "listing_date": pd.to_datetime(["1991-01-01"] * 60),
                           "delisting_date": pd.to_datetime([None] * 60)})
    dated = [f"{2019 + m // 12}-{m % 12 + 1:02d}-10" for m in range(24) for _ in range(30)]
    table = pd.DataFrame({"master_symbol": [f"{i:06d}.SZ" for i in range(1, 61, 2)] * 24,
                          "dated": pd.to_datetime(dated), "name": "甲公司", "title": "公告", "tab": "notices"})
    return master, table, {("sz", f"{2019 + m // 12}{m % 12 + 1:02d}") for m in range(24)}


#: of ``many()``, computed before the repairs of 2027-01-01
DRAWN = "636b68558fabf6c281ead3b586697ab86797893a387a104b87a9e5798501ec84"


def test_the_draw_is_the_one_of_before_and_another_is_refused_unasked(tmp_path):
    master, table, built = many()
    assert vc.draw_sha256(vc.draw(vc.company_months(table, master, built))) == DRAWN
    session = Session({})
    with pytest.raises(ValueError, match="nothing asked"):
        vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=whole(built), expect_draw="0" * 64)
    assert session.asked == []
    got = vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=whole(built), expect_draw=DRAWN,
                 sleep=lambda _: None, clock=lambda: 0.0)
    assert got["draw_sha256"] == DRAWN and len(session.asked) == 400


class Dies(Session):
    def __init__(self, after):
        super().__init__({})
        self.after = after

    def get(self, url, params=None, **_):
        if len(self.asked) == self.after:
            raise KeyboardInterrupt
        return super().get(url, params=params)


def test_a_stopped_run_keeps_what_it_got_and_goes_on(tmp_path):
    master, table, built = many()
    folder = tmp_path / "v"
    folder.mkdir()
    how = {"downloaded": whole(built), "sleep": lambda _: None, "clock": lambda: 0.0}
    with pytest.raises(KeyboardInterrupt):
        vc.run(table, master, built, folder, SCOPE, session=Dies(3), **how)
    store = folder / "vendor_answers.jsonl.gz"
    assert len(vc.read_store(store)[0]) == 3
    written = store.read_bytes()
    store.write_bytes(written[:-7])                                    # killed in the middle of a write
    session = Session({})
    got = vc.run(table, master, built, folder, SCOPE, session=session, **how)
    assert got["requests"] == 398 and len(vc.read_store(store)[0]) == 400
    kept = list(folder.glob("vendor_answers.jsonl.gz.cut-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == written[:-7]
    store.write_bytes(b"")                                           # stopped before anything was written
    assert vc.run(table, master, built, folder, SCOPE, session=Session({}), **how)["requests"] == 400


def test_two_runs_at_once_are_refused(tmp_path):
    import fcntl

    master, table, built, downloaded = month_case()
    (tmp_path / "v").mkdir()
    session = Session({})
    with open(tmp_path / ".vendor_check.lock", "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(vc.Stopped, match="another comparison"):
            vc.run(table, master, built, tmp_path / "v", SCOPE, session=session, downloaded=whole(downloaded))
    assert session.asked == []


def test_vendor_requests_are_a_second_apart():
    now, sent_at = [0.0], []

    class Times(Session):
        def get(self, url, params=None, **_):
            sent_at.append(now[0])
            return super().get(url, params=params)

    vendor = vc.Vendor(Times({}), sleep=lambda seconds: now.__setitem__(0, now[0] + seconds), clock=lambda: now[0])
    for month in ("201901", "201902", "201903"):
        vendor.company_month("000001", month)
    assert [b - a for a, b in zip(sent_at, sent_at[1:])] == [1.0, 1.0]
    assert vc.MIN_INTERVAL == 1.0


def test_the_seed_of_the_last_draw():
    assert (vc.SEED, vc.SAMPLE) == (20270108, 200)
    master, table, built = many()
    months = vc.company_months(table, master, built)
    assert vc.draw_sha256(vc.draw(months, seed=20270103)) != DRAWN


class Status(Answer):
    def __init__(self, status):
        super().__init__([])
        self.status_code = status


class StopsAt(Session):
    """Answers ``after`` requests, then with ``status``."""

    def __init__(self, after, status):
        super().__init__({})
        self.after, self.status = after, status

    def get(self, url, params=None, **_):
        answer = super().get(url, params=params)
        return Status(self.status) if len(self.asked) > self.after else answer


@pytest.mark.parametrize("status, requests_of_it", [(403, 1), (429, 1), (555, 1), (500, 5)])
def test_a_failed_month_is_not_stored_and_the_stop_is_written_down(tmp_path, status, requests_of_it):
    master, table, built = many()
    folder = tmp_path / "v"
    folder.mkdir()
    how = {"downloaded": whole(built), "sleep": lambda _: None, "clock": lambda: 0.0}
    session = StopsAt(2, status)
    with pytest.raises(vc.Stopped, match="by hand"):
        vc.run(table, master, built, folder, SCOPE, session=session, **how)
    assert len(session.asked) == 2 + requests_of_it
    assert len(vc.read_store(folder / "vendor_answers.jsonl.gz")[0]) == 2
    marker = json.loads((folder / "vendor_REFUSED.json").read_text())
    assert marker["host"] == "np-anotice-stock.eastmoney.com" and marker["at"] and str(status) in marker["status"]
    again = Session({})
    with pytest.raises(vc.Stopped, match="Nothing asked"):
        vc.run(table, master, built, folder, SCOPE, session=again, **how)
    assert again.asked == []
    (folder / "vendor_REFUSED.json").unlink()        # looked at and removed by hand
    assert vc.run(table, master, built, folder, SCOPE, session=again, **how)["requests"] == 398


def test_a_title_with_a_line_separator_is_read_back(tmp_path):
    store = tmp_path / "vendor_answers.jsonl.gz"
    rows = [{"title": "甲\u2028乙\u2029丙\u0085丁", "date": "2019-01-09"}]
    vc.keep_answer(store, "000001", "201901", rows)
    vc.keep_answer(store, "000002", "201901", [])
    held, good = vc.read_store(store)
    assert held == {("000001", "201901"): rows, ("000002", "201901"): []} and good == store.stat().st_size


def december():
    """One company; December 2026 held to the 25th, on the tables of which is one notice."""
    master = pd.DataFrame({"symbol": ["000001.SZ"], "listing_date": pd.to_datetime(["1991-01-01"]),
                           "delisting_date": pd.to_datetime([None])})
    table = pd.DataFrame({"master_symbol": ["000001.SZ"], "name": ["甲公司"], "title": ["董事会决议公告"],
                          "dated": pd.to_datetime(["2026-12-10"]), "tab": ["notices"]})
    return master, table, {("sz", "202612")}, {("sz", "202611"): "2026-11-30", ("sz", "202612"): "2026-12-25"}


class Dated(Session):
    """Gives what it has up to the end of the request, as the vendor does; ``late`` ignores the end."""

    def __init__(self, by_code, late=False):
        super().__init__(by_code)
        self.late, self.ends = late, []

    def get(self, url, params=None, **_):
        self.ends.append(params["end_time"])
        answer = super().get(url, params=params)
        if not self.late:
            answer.rows = [r for r in answer.rows if r["notice_date"][:10] <= params["end_time"]]
        return answer


@pytest.mark.parametrize("late", [False, True])
def test_a_month_held_in_part_is_asked_and_judged_to_its_last_day(tmp_path, late):
    master, table, built, downloaded = december()
    session = Dated({"000001": [("2026-12-10", "董事会决议公告"), ("2026-12-24", "重大合同公告"),
                                ("2026-12-25", "另一公告"), ("2026-12-26", "第三公告")]}, late=late)
    got = vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=downloaded, sleep=lambda _: None)
    assert session.ends == ["2026-12-25"]
    month = got["company_months"][0]
    assert (month["vendor"], month["found"], month["edge"], month["edge_at_table_end"]) == (3, 1, 1, 1)
    assert [u["date"] for u in month["unseen"]] == ["2026-12-24"]
    assert (got["at_an_edge"], got["of_those_on_the_last_day_of_a_part_month"], got["vendor_notices_judged"]) == (1, 1, 2)
    assert got["months_held_in_part"] == {"sz 202612": "2026-12-25"}


def test_a_notice_of_the_last_day_that_the_table_holds_is_found(tmp_path):
    master, table, built, downloaded = december()
    table = table.assign(dated=pd.to_datetime(["2026-12-25"]))
    session = Dated({"000001": [("2026-12-25", "董事会决议公告")]})
    got = vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=downloaded, sleep=lambda _: None)
    assert (got["found"], got["at_an_edge"]) == (1, 0)


def test_a_whole_month_is_asked_and_judged_as_before(tmp_path):
    master, table, built, downloaded = month_case()
    session = Dated({"000001": [("2019-01-31", "另一公告")]})
    got = vc.run(table, master, built, tmp_path, SCOPE, session=session, downloaded=whole(downloaded),
                 sleep=lambda _: None)
    assert session.ends == ["2019-01-31"] and len(got["company_months"][0]["unseen"]) == 1
    assert got["of_those_on_the_last_day_of_a_part_month"] == 0 and got["months_held_in_part"] == {}
