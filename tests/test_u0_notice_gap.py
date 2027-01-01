"""The companies our own lists hid: the written list, the later fetch, the join, the comparison."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from quantagent.data.ashare import notice_gap as ng
from quantagent.data.ashare import notice_index as ni
from quantagent.data.ashare import notice_vendor_check as vc
from tests.test_u0_notice_build import RULES, REPO
from tests.test_u0_notice_classes import whole
from tests.test_u0_notice_index import FakeSite, notices, site_of

HIDDEN, DAY = "300105", "2019-04-29"
SCOPE_PATH = REPO / "configs/notice_vendor_scope.json"


@pytest.fixture(scope="module")
def script():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("u0_notice_index", REPO / "scripts/u0_notice_index.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["u0_notice_index"] = module
    spec.loader.exec_module(module)
    return module


def stamped(rows):
    for n in rows:
        at = dt.datetime.fromisoformat(n["day"] + "T18:00:00+08:00")
        n.update(announcementTime=int(at.timestamp() * 1000), announcementTitle="董事会决议公告",
                 secName="甲公司", announcementType="010112", columnId="0902", pageColumn="SZZB",
                 adjunctUrl=None, adjunctSize=1)
    return rows


@pytest.fixture()
def hidden(script, tmp_path, monkeypatch):
    """A download as it was: both ids of one code in one list, the wrong one last."""
    rows = stamped(notices(DAY, 6300, 210))
    listed = [(f"{300000 + i:06d}", f"gssz{i}") for i in range(210)]
    seed = tmp_path / "seed.parquet"
    pd.DataFrame({"secCode": [HIDDEN], "orgId": ["gssz9999"]}).to_parquet(seed)

    def all_together(self, span, total, companies, seen):
        for start in range(0, len(companies), 50):
            self.group(span, total, companies[start:start + 50], seen)

    with monkeypatch.context() as old:
        old.setattr(script.Window, "by_company", all_together)
        script.fetch(site_of(script, FakeSite(rows, listed=listed), tmp_path), tmp_path, dt.date(2019, 4, 1),
                     dt.date(2019, 4, 30), seed=seed)
    return rows, listed


def build_table(tmp_path, path, gap=()):
    records = ni.finished_windows(tmp_path / "raw")
    return ni.write_table(tmp_path / "raw", records, path, ({}, {}), RULES, gap), records


def test_the_hidden_company_is_listed_fetched_and_added(script, hidden, tmp_path):
    rows, listed = hidden
    _, records = build_table(tmp_path, tmp_path / "old.parquet")
    assert records["sz_201904"]["days_short"] == {DAY: 30}
    pairs = tmp_path / "pairs.csv"
    listed_rows = ng.gap_pairs(tmp_path / "raw", {"sz_201904": [DAY]}, tmp_path / "old.parquet", dict(listed))
    assert [(r["code"], r["org_id"], r["asked_with_own_id"], r["control_code"], r["control_rows"])
            for r in listed_rows] == [(HIDDEN, "gssz105", "no", "300000", 30)]
    ng.write_pairs(pairs, listed_rows)
    with pytest.raises(FileExistsError):
        ng.write_pairs(pairs, listed_rows)
    groups = ng.read_pairs(pairs)
    with pytest.raises(FileNotFoundError, match="1 of 1"):
        ng.gap_parts(tmp_path / "raw_gap", groups)

    before = sorted(p.name for p in (tmp_path / "raw").iterdir())
    fake = FakeSite(rows, listed=listed)
    assert script.gap_fetch(site_of(script, fake, tmp_path), tmp_path, pairs) == 0
    assert [q["stock"] for q in fake.sent] == ["300105,gssz105;300000,gssz0"] * len(fake.sent)
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == before          # the old files stay
    again = FakeSite(rows, listed=listed)
    assert script.gap_fetch(site_of(script, again, tmp_path), tmp_path, pairs) == 0 and again.sent == []

    gap = ng.gap_parts(tmp_path / "raw_gap", groups)
    stats, _ = build_table(tmp_path, tmp_path / "new.parquet", gap)
    assert stats["gap_rows"] == {f"sz_201904 {DAY}": 30}
    new = pq.read_table(tmp_path / "new.parquet").to_pandas()
    added = new[new["raw_file"].str.startswith("raw_gap/")]
    assert len(added) == 30 and set(added["sec_code"]) == {HIDDEN}
    assert set(added["quality_status"]) == {"WINDOW_SHORT"} and set(added["symbol"]) == {"300105.SZ"}

    got = ng.compare_tables(tmp_path / "old.parquet", tmp_path / "new.parquet", {(HIDDEN, DAY)})
    assert got["same_but_for_the_listed_rows"] and got["added_rows"] == 30 and got["old_rows_missing_in_new"] == 0
    assert got["listed_pairs_with_added_rows"] == 1
    assert not ng.compare_tables(tmp_path / "old.parquet", tmp_path / "new.parquet",
                                 {(HIDDEN, "2019-04-28")})["same_but_for_the_listed_rows"]
    new.loc[new.index[0], "title"] = "另一"
    new.to_parquet(tmp_path / "changed.parquet", index=False)
    got = ng.compare_tables(tmp_path / "old.parquet", tmp_path / "changed.parquet", {(HIDDEN, DAY)})
    assert not got["same_but_for_the_listed_rows"] and "title" in got["columns_that_differ"]
    new.iloc[1:].to_parquet(tmp_path / "fewer.parquet", index=False)
    assert ng.compare_tables(tmp_path / "old.parquet", tmp_path / "fewer.parquet",
                             {(HIDDEN, DAY)})["old_rows_missing_in_new"] == 1


def test_an_answer_without_the_control_is_not_complete(script, hidden, tmp_path):
    rows, listed = hidden
    build_table(tmp_path, tmp_path / "old.parquet")
    pairs = tmp_path / "pairs.csv"
    ng.write_pairs(pairs, ng.gap_pairs(tmp_path / "raw", {"sz_201904": [DAY]}, tmp_path / "old.parquet",
                                       dict(listed)))
    silent = FakeSite([n for n in rows if n["secCode"] != "300000"], listed=listed)
    with pytest.raises(script.Refused, match="not answered in full.*by hand"):
        script.gap_fetch(site_of(script, silent, tmp_path), tmp_path, pairs)
    with pytest.raises(FileNotFoundError):
        ng.gap_parts(tmp_path / "raw_gap", ng.read_pairs(pairs))
    assert len(list((tmp_path / "raw_gap").glob("*.jsonl.gz"))) == 1          # kept all the same


def table_of_both(rows):
    return pd.DataFrame(rows, columns=["master_symbol", "name", "title", "dated", "tab"]).assign(
        dated=lambda f: pd.to_datetime(f["dated"]))


def test_the_drawn_reading_is_carried_over_and_checked(tmp_path):
    from tests.test_u0_notice_classes import Session

    master = pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"], "listing_date": pd.to_datetime(["1991-01-01"] * 2),
                           "delisting_date": pd.to_datetime([None, None])})
    old = table_of_both([("000001.SZ", "甲公司", "甲公司:董事会决议公告", "2019-01-10", "notices")])
    new = pd.concat([old, table_of_both([("000002.SZ", "甲公司", "重大合同公告", "2019-01-15", "notices")])],
                    ignore_index=True)
    built, scope = {("sz", "201901")}, vc.Scope(SCOPE_PATH)
    session = Session({"000001": [("2019-01-09", "董事会决议公告")], "000002": [("2019-01-15", "重大合同公告")]})
    result = vc.run(old, master, built, tmp_path, scope, session=session, downloaded=whole(built), sleep=lambda _: None)
    assert result["status"] == "FAIL"                    # a silent month with a notice we lack
    got = ng.carry_vendor(result, tmp_path / "vendor_answers.jsonl.gz", old, new, whole(built), scope)
    assert got["reproduces_the_old_result"] and got["company_months_that_change_group"] == 1
    assert got["groups_as_drawn"]["silent_with_a_notice_we_lack"] == 0
    assert got["groups_as_drawn"]["status"] == "PASS" and got["groups_by_the_new_table"]["status"] == "NOT_RUN"
    assert got["status"] == "FAIL"                       # it passes only if both readings pass
    other = ng.carry_vendor(result, tmp_path / "vendor_answers.jsonl.gz", new, new, whole(built), scope)
    assert not other["reproduces_the_old_result"] and other["status"] == "FAIL"


@pytest.mark.parametrize("held_before, status", [(2, "PASS"), (1, "FAIL")])
def test_a_failed_draw_is_not_repaired_by_later_rows(tmp_path, held_before, status):
    from tests.test_u0_notice_classes import Session

    master = pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ"], "listing_date": pd.to_datetime(["1991-01-01"] * 2),
                           "delisting_date": pd.to_datetime([None, None])})
    rows = [("000001.SZ", "甲公司", "董事会决议公告", "2019-01-10", "notices"),
            ("000001.SZ", "甲公司", "重大合同公告", "2019-01-15", "notices")]
    old, new, scope = table_of_both(rows[:held_before]), table_of_both(rows), vc.Scope(SCOPE_PATH)
    session = Session({"000001": [("2019-01-10", "董事会决议公告"), ("2019-01-15", "重大合同公告")]})
    result = vc.run(old, master, {("sz", "201901")}, tmp_path, scope, session=session,
                    downloaded=whole({("sz", "201901")}), sleep=lambda _: None)
    assert result["status"] == status
    got = ng.carry_vendor(result, tmp_path / "vendor_answers.jsonl.gz", old, new, whole({("sz", "201901")}), scope)
    assert got["groups_as_drawn"]["status"] == got["groups_by_the_new_table"]["status"] == "PASS"
    assert got["reproduces_the_old_result"] and got["status"] == status


def two_days(tmp_path):
    """A pairs file of two days, one hidden company and a control on each."""
    rows = [{"window": "sz_201904", "plate": "sz", "day": day, "code": HIDDEN, "org_id": "gssz105",
             "ids_in_the_old_lists": "gssz105 gssz9999", "asked_with_own_id": "no", "day_stated": 6300,
             "control_code": "300000", "control_org": "gssz0", "control_rows": 90}
            for day in (DAY, "2019-04-30")]
    ng.write_pairs(tmp_path / "pairs.csv", rows)
    (tmp_path / "raw").mkdir()
    return tmp_path / "pairs.csv"


@pytest.mark.parametrize("answers", ["stated and not served", "empty"])
def test_the_first_day_not_answered_ends_the_run_and_the_next_start(script, tmp_path, answers):
    pairs = two_days(tmp_path)
    control = [n for n in stamped(notices(DAY, 6300, 70)) if n["secCode"] == "300000"]
    fake = FakeSite([] if answers == "empty" else control)
    if answers != "empty":
        real = fake.request

        def request(method, url, data=None, **how):
            answer = real(method, url, data=data, **how)
            answer.body["announcements"] = None
            return answer

        fake.request = request
    with pytest.raises(script.Refused, match="by hand"):
        script.gap_fetch(site_of(script, fake, tmp_path), tmp_path, pairs)
    assert {q["seDate"] for q in fake.sent} == {f"{DAY}~{DAY}"}
    assert json.loads((tmp_path / "raw_gap/REFUSED.marker").read_text())["host"] == "www.cninfo.com.cn"
    again = FakeSite(control)
    with pytest.raises(script.Refused, match="Nothing asked"):
        script.gap_fetch(site_of(script, again, tmp_path), tmp_path, pairs)
    assert again.sent == []


def test_a_refused_gap_fetch_does_not_start_again_unseen(script, tmp_path):
    from tests.test_u0_notice_index import Fails

    pairs = two_days(tmp_path)
    site = script.OneTry(Fails("down"), per_second=1, marker=tmp_path / "HOST_REFUSED.json", gate=lambda: None,
                         sleep=lambda _: None)
    with pytest.raises(script.Refused, match="by hand"):
        script.gap_fetch(site, tmp_path, pairs)
    assert "no answer" in json.loads((tmp_path / "raw_gap/REFUSED.marker").read_text())["status"]
    assert not (tmp_path / "HOST_REFUSED.json").exists()
    again = FakeSite([])
    with pytest.raises(script.Refused, match="Nothing asked"):
        script.gap_fetch(site_of(script, again, tmp_path), tmp_path, pairs)
    assert again.sent == []


def test_the_gap_fetch_reads_every_page_one_second_apart(script, tmp_path):
    pairs = two_days(tmp_path)
    rows = [n for day in (DAY, "2019-04-30") for n in stamped(notices(day, 6300, 70)) if n["secCode"] == "300000"]
    rows += [dict(n, secCode=HIDDEN, orgId="gssz105", announcementId="h" + n["announcementId"]) for n in rows]
    now, sent_at = [0.0], []
    fake = FakeSite(rows)
    real = fake.request

    def request(*args, **how):
        sent_at.append(now[0])
        return real(*args, **how)

    fake.request = request
    site = script.OneTry(fake, per_second=1, marker=tmp_path / "HOST_REFUSED.json", gate=lambda: None,
                         sleep=lambda seconds: now.__setitem__(0, now[0] + seconds), clock=lambda: now[0])
    assert script.gap_fetch(site, tmp_path, pairs) == 0
    assert [int(q["pageNum"]) for q in fake.sent] == [1, 2, 3, 4, 5, 6] * 2
    assert min(b - a for a, b in zip(sent_at, sent_at[1:])) >= 1
    for path in (tmp_path / "raw_gap").glob("*.json"):
        assert json.loads(path.read_text())["listed_rows"] == 90


def test_a_later_answer_adds_no_row_the_window_holds(script, hidden, tmp_path):
    rows, listed = hidden
    build_table(tmp_path, tmp_path / "old.parquet")
    pairs = tmp_path / "pairs.csv"
    ng.write_pairs(pairs, ng.gap_pairs(tmp_path / "raw", {"sz_201904": [DAY]}, tmp_path / "old.parquet",
                                       dict(listed)))
    assert script.gap_fetch(site_of(script, FakeSite(rows, listed=listed), tmp_path), tmp_path, pairs) == 0
    gap = ng.gap_parts(tmp_path / "raw_gap", ng.read_pairs(pairs))
    gap[0]["codes"] = {HIDDEN, "300000"}             # the control's rows are in the answer and in the table
    stats, _ = build_table(tmp_path, tmp_path / "new.parquet", gap)
    assert stats["gap_rows"] == {f"sz_201904 {DAY}": 30}
    new = pq.read_table(tmp_path / "new.parquet", columns=["announcement_id", "sec_code"]).to_pandas()
    assert not new.duplicated().any()


def test_a_part_month_is_judged_the_same_way_in_the_carry_over(tmp_path):
    from tests.test_u0_notice_classes import Dated, december

    master, old, built, downloaded = december()
    new = pd.concat([old, table_of_both([("000001.SZ", "甲公司", "重大合同公告", "2026-12-24", "notices")])],
                    ignore_index=True)
    scope = vc.Scope(SCOPE_PATH)
    session = Dated({"000001": [("2026-12-10", "董事会决议公告"), ("2026-12-24", "重大合同公告"),
                                ("2026-12-25", "另一公告"), ("2026-12-26", "第三公告")]}, late=True)
    result = vc.run(old, master, built, tmp_path, scope, session=session, downloaded=downloaded, sleep=lambda _: None)
    got = ng.carry_vendor(result, tmp_path / "vendor_answers.jsonl.gz", old, new, downloaded, scope)
    assert got["reproduces_the_old_result"]
    after = got["groups_as_drawn"]
    assert (after["found"], after["vendor_notices_judged"], after["of_those_on_the_last_day_of_a_part_month"]) == (2, 2, 1)
