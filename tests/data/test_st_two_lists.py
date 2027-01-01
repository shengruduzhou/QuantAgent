"""ENG_ST36: the ST state of a session from two vendors' name lists, on a made-up market.

The register was last read on 2026-12-22 05:00 China time; every list and capture is invented.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from quantagent.data.ashare import st_sz_backup as backup
from quantagent.data.ashare import st_two_lists as rule
from quantagent.data.ashare.st_announcements import Calendar
from quantagent.data.providers.st_pit import HistoricalSTCoverageError
from tests.data.test_st_sz_backup import NAMES, Market

CAL = Calendar.from_dates(pd.bdate_range("2026-11-02", "2027-12-31").difference([pd.Timestamp("2027-01-01")]))
DAY = pd.Timestamp("2026-12-22")                                     # a Tuesday


def _list(taken: str, evening=False, **names) -> pd.DataFrame:
    return pd.DataFrame({"symbol": [f"{s[1:]}.SZ" for s in names], "name": list(names.values()),
                         "taken": pd.Timestamp(taken), "evening": evening})


# --- which list speaks for which session ---------------------------------------

@pytest.mark.parametrize(("session", "taken", "speaks"), [
    ("2026-12-22", "2026-12-23 05:01", True),
    ("2026-12-22", "2026-12-22 05:01", False),       # the morning of the session still shows the day before
    ("2026-12-22", "2026-12-22 14:59", False),
    ("2026-12-22", "2026-12-22 16:06", False),       # fetched by hand in the afternoon
    ("2026-12-22", "2026-12-23 04:59", False),
    ("2026-12-22", "2026-12-23 05:00", True),
    ("2026-12-22", "2026-12-23 05:59", True),
    ("2026-12-22", "2026-12-23 06:00", False),       # may already show the names of 12-23
    ("2026-12-25", "2026-12-26 05:01", True),        # a Saturday speaks for its Friday
    ("2026-12-25", "2026-12-26 11:00", False),
    ("2026-12-25", "2026-12-28 05:01", True),
    ("2026-12-31", "2027-01-01 05:01", True),        # a holiday
    ("2026-12-31", "2027-01-05 05:01", False)])
def test_a_morning_list_speaks_for_the_session_that_closed_before_it(session, taken, speaks):
    assert len(rule.morning_list(_list(taken, s1="a"), session, CAL)) == speaks


def test_the_first_list_counts_so_that_a_later_one_changes_no_published_row():
    lists = pd.concat([_list("2026-12-23 05:31", s1="ST甲"), _list("2026-12-23 05:01", s1="甲", s2="乙"),
                       _list("2026-12-22 05:01", s1="ST甲")])
    assert rule.morning_list(lists, DAY, CAL)["name"].tolist() == ["甲", "乙"]
    assert rule.morning_list(lists, CAL.sessions[-1], CAL).empty              # no next session: nothing is known


def test_a_list_fetched_in_the_afternoon_does_not_take_the_place_of_the_next_morning():
    lists = pd.concat([_list("2026-12-23 16:06", s1="甲"), _list("2026-12-24 05:01", s1="ST甲")])
    assert rule.morning_list(lists, "2026-12-23", CAL)["name"].tolist() == ["ST甲"]


@pytest.mark.parametrize(("taken", "good"), [
    ("2026-12-22 15:00", True), ("2026-12-22 23:59", True), ("2026-12-22 14:59", False),
    ("2026-12-23 00:01", False)])                    # a capture made the day after is not of that evening
def test_a_capture_counts_only_from_the_evening_itself(taken, good):
    assert rule.of_the_evening(_list(taken, True, s1="a"), DAY) is good


# --- what two names show ---------------------------------------------------------

def _shown(evening, morning) -> bool | None:
    """The state of one stock; None: no row. A second stock keeps both lists in existence."""
    lists = [_list("2026-12-22 17:13", True, s9="其他", **({} if evening is None else {"s1": evening})),
             _list("2026-12-23 05:01", s9="其他", **({} if morning is None else {"s1": morning}))]
    marks = rule.shown(pd.concat(lists, ignore_index=True), DAY, CAL)
    assert marks["9.SZ"] == False  # noqa: E712
    return bool(marks["1.SZ"]) if "1.SZ" in marks.index else None


@pytest.mark.parametrize(("evening", "morning", "state"), [
    ("甲", "甲", False), ("ST甲", "ST甲", True), ("*ST甲", "ST甲", True), ("SST甲", "S*ST甲", True),
    ("ST甲", "甲", None), ("甲", "*ST甲", None),                       # they differ: no row, whoever is right
    (None, "甲", None), ("甲", None, None), (" ", "甲", None), ("甲", "", None), ("甲", None, None),
    ("XDST甲", "ST甲", True), ("ＸＤ＊ＳＴ甲", "* S T 甲", True), ("DR*ST甲", "XR*ST甲", True),
    ("NST甲", "CST甲", True), ("XD中国平", "中国平安", False), ("N甲", "甲", False),
    ("甲退", "退市甲", False),
    # ST somewhere else in the name of both: a form nobody knows
    ("甲ST", "甲ST", None), ("DST甲", "DST甲", None), ("XRXDST甲", "XRXDST甲", None), ("甲", "DST甲", None)])
def test_a_row_needs_both_lists_to_show_the_same_state(evening, morning, state):
    assert _shown(evening, morning) is state


def test_a_stock_shown_twice_with_different_states_gets_no_row():
    lists = pd.concat([_list("2026-12-22 17:13", True, s1="甲"), _list("2026-12-23 05:01", s1="甲"),
                       _list("2026-12-23 05:01", s1="ST甲")], ignore_index=True)
    assert rule.shown(lists, DAY, CAL).empty


def test_only_stocks_of_the_last_complete_read_are_carried():
    table = pd.DataFrame({"symbol": ["old", "gone", "late"], "start_date": ["2026-01-05", "2026-01-05", "2026-12-23"],
                          "end_date": ["2026-12-22", "2026-12-01", "2026-12-31"]})
    assert rule.covered_on(table, DAY) == {"old"}


# --- the commands ----------------------------------------------------------------

LEDGER = ("- **D-F11 两份当日名单（ENG_ST36；2027-01-02 决定）**：D-F6 逐条适用。", "  2. 第二结果：D-F3、D-F5（…）、D-F6（…）、D-F7、\n     D-F10、D-F11。",
          "  11. **第二结果**：D-F3、D-F5、D-F6、D-F7、D-F11 照上面")


class TwoLists(Market):
    def __init__(self, root: Path, monkeypatch) -> None:
        self.answers = True                                           # up to the last complete read
        super().__init__(root, monkeypatch)
        self.answers = False
        for path in (self.pit / "_st_forward/instrument_snapshots").iterdir():
            path.unlink()                                             # every test takes its own lists
        self.names = importlib.import_module("u0_st_two_lists")
        monkeypatch.setattr(self.names, "CONFIG", root / "two_lists.json")
        monkeypatch.setattr(self.names, "PREREG", root / "registration.md")
        monkeypatch.setattr(self.names, "LEDGER", root / "ledger.md")
        self.ledger(*LEDGER)
        self.switch(False)                                            # ENG_ST33 is off
        self.allow()
        self.verdict("PASS")

    def allow(self, **changes) -> None:
        self.names.CONFIG.write_text(json.dumps({"registration": "ENG_ST36", "enabled": True,
                                                 "decision": "owner, test", **changes}))

    def ledger(self, *lines: str) -> None:
        self.names.LEDGER.write_text("\n\n\n\n".join(lines), encoding="utf-8")

    def verdict(self, text: str) -> None:
        self.cmd.HOME.mkdir(parents=True, exist_ok=True)
        self.names.result_path().write_text(json.dumps({"verdict": text}))

    def publish(self) -> int:
        return self.names.cmd_publish(None)

    def morning(self, day: str, names=None, clock="05:01:15", as_of=None) -> None:
        """The refresh of ``day``: the name list is taken, then the sites refuse."""
        instant = pd.Timestamp(f"{day} {clock}", tz="Asia/Shanghai").tz_convert("UTC")
        self.run_at(instant.isoformat(), as_of=as_of or str((pd.Timestamp(day) - pd.Timedelta(days=1)).date()),
                    names=names)

    def alone(self, stamp: str, at: str, extra=()) -> None:
        """The Shenzhen register read on a morning without cninfo."""
        ordinary, self.cache = self.cache, self.cache / self.st30.SZSE_ALONE
        self.cache.mkdir(exist_ok=True)
        self.read_register(stamp, at, extra)
        path = self.cache / f"szse_register_{stamp}.parquet"
        pd.read_parquet(path).assign(source_endpoint="https://www.szse.cn/x").to_parquet(path)
        self.cache = ordinary

    def crawl(self) -> None:
        """cninfo refuses after the last read: the rule must not need a single announcement."""
        if self.answers:
            super().crawl()

    def cninfo_answers(self) -> None:
        """Once it does, ENG_ST31 reads that 000002.SZ is under a warning from 12-23 on."""
        self.answers = True
        self.notice("000002.SZ", "2026-12-22", "关于公司股票被实施其他风险警示的公告")


@pytest.fixture()
def market(tmp_path, monkeypatch):
    return TwoLists(tmp_path, monkeypatch)


def _refused(market, words: str) -> None:
    assert market.publish() == 3 and market.files() == market.last_read
    assert market.status()["state"] == "REFUSED" and market.status()["registration"] == "ENG_ST36"
    assert any(words in r for r in market.status()["reasons"]), market.status()["reasons"]


def _no_row(market, symbol, day) -> None:
    with pytest.raises(HistoricalSTCoverageError):
        market.st(symbol, day)


ST = {"600001.SH": "ST邯钢"}


def test_a_change_is_in_force_from_its_own_session_on_every_exchange(market):
    """New names from 12-23: the list of that morning still shows the old ones, the evening the new ones."""
    new = {"000002.SZ": "*ST万科", "600001.SH": "ST邯钢", "920001.BJ": "ST北一", "600002.SH": "齐鲁"}
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    market.capture("2026-12-23", new)
    market.morning("2026-12-24", new)
    assert market.publish() == 0
    for symbol, name in new.items():
        assert [market.st(symbol, d) for d in ("2026-12-22", "2026-12-23")] == [symbol == "600002.SH", "ST" in name]
    table, book = pd.read_parquet(market.cmd.EVIDENCE), market.journal()
    own = table[table["evidence_id"].eq("two_lists_ENG_ST36")]
    assert set(own["symbol"]) == set(NAMES) and set(own["source"]) == {rule.SOURCE}
    assert len(book) == 12 and set(book["registration"]) == {"ENG_ST36"} and set(book["quality_status"]) == {"UNCOMPARED"}
    first = book[book["trade_date"].eq(DAY)].iloc[0]
    assert first["name_list"].startswith("instruments_20261223T050115.parquet ") and "eod_snapshots/2026-12-22 " in first["name_list"]
    assert first["retrieved_at"] == "2026-12-22T21:01:15+00:00" and "qt.gtimg.cn" in first["source_endpoint"]
    manifest = json.loads(market.cmd.MANIFEST.read_text())["sz_backup"]
    assert manifest["registration"] == "ENG_ST36" and manifest["rows"] == 12 and manifest["decision"] == "owner, test"


def test_without_one_of_its_lists_a_session_has_no_row_and_the_others_keep_theirs(market):
    market.capture("2026-12-22")
    market.morning("2026-12-23", clock="16:06:52", as_of="2026-12-23")        # too late for 12-22
    market.capture("2026-12-23")
    market.morning("2026-12-24")                                              # and no capture of 12-24
    market.morning("2026-12-25")
    assert market.publish() == 0
    assert market.status()["sessions_without_both_lists"] == ["2026-12-22", "2026-12-24"]
    assert market.st("000004.SZ", "2026-12-23") is True
    for day in ("2026-12-22", "2026-12-24"):
        _no_row(market, "000004.SZ", day)
    assert set(market.journal()["trade_date"]) == {pd.Timestamp("2026-12-23")}


def test_a_stock_on_which_the_lists_differ_has_no_row_that_day_only(market):
    market.capture("2026-12-22", ST)                                          # one day too early
    market.morning("2026-12-23")
    market.capture("2026-12-23", ST)
    market.morning("2026-12-24", ST)
    assert market.publish() == 0 and market.status()["unknown_securities"] == ["600001.SH"]
    _no_row(market, "600001.SH", "2026-12-22")
    assert market.st("600001.SH", "2026-12-23") is True and market.st("000001.SZ", "2026-12-22") is False


def test_it_is_refused_when_switched_off_untested_or_without_a_session(market):
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    for change in ({"enabled": False}, {"decision": " "}, {"registration": "ENG_ST33"}):
        market.allow(**change)
        assert market.names.cmd_enabled(None) == 1 and market.publish() == 3 and market.files() == market.last_read
    market.allow()
    assert market.names.cmd_enabled(None) == 0
    market.verdict("CANNOT_TELL")
    _refused(market, "did not pass: CANNOT_TELL")
    market.names.result_path().unlink()
    _refused(market, "did not pass: NOT_RUN")
    market.verdict("PASS")
    market.read_register("20261223", "2026-12-22T21:02:30+00:00")             # the register was read after all
    _refused(market, "already covers every session")


def test_the_shipped_switch_is_off_or_on_with_everything_that_the_job_asks_for():
    names = importlib.import_module("u0_st_two_lists")
    config = json.loads(names.CONFIG.read_text())
    assert set(config) == {"registration", "enabled", "decision"} and config["registration"] == "ENG_ST36"
    assert config["enabled"] in (True, False)
    if config["enabled"]:
        assert config["decision"].strip() and names.ledger_problems() == []


@pytest.mark.parametrize(("without", "said"), [
    (0, "it has no entry of its own"), (1, "1 of the 2 points that name the second results name it"),
    (2, "1 of the 2 points that name the second results name it")])
def test_nothing_is_used_before_the_blinded_test_knows_what_to_do_with_it(market, without, said):
    _two_days(market)
    market.ledger(*(line.replace("D-F11", "D-F12") if i == without else line for i, line in enumerate(LEDGER)))
    _refused(market, f"D-F11 in EXPERIMENT_LEDGER.md: {said}")
    market.ledger(*(line for i, line in enumerate(LEDGER) if i != without))
    _refused(market, "D-F11 in EXPERIMENT_LEDGER.md: ")
    market.ledger(LEDGER[0].replace("2027-01-02", "项目所有者〈日期〉"), *LEDGER[1:])
    _refused(market, "its entry still says 〈日期〉")


@pytest.mark.parametrize("lines", [
    ("- D-F11（ENG_ST36，改写过的标题）：……",
     "  3. 各条的第二结果（D-F3、\n     D-F5、\n     D-F6、\n     D-F7、\n     D-F10、\n     D-F11）各算一次。", "  12. 第二结果见上：D-F5、D-F6、D-F7、D-F11。"),
    (*LEDGER, "  - 首读一次建好 D-F3、D-F5、D-F6、D-F7 的持仓", "  4. D-F5 与 D-F6 的顺序")])
def test_rewording_wrapping_or_renumbering_the_ledger_does_not_stop_the_prices(market, lines):
    _two_days(market)
    market.ledger(*lines)
    assert market.publish() == 0


def test_the_check_finds_the_two_points_of_the_ledger_as_it_is_written_today(market):
    real = (Path(__file__).resolve().parents[2] / "docs/research/ledgers/EXPERIMENT_LEDGER.md").read_text(encoding="utf-8")
    without = real.replace("D-F11", "D-F99")
    market.ledger(without, LEDGER[0])
    assert market.names.ledger_problems() == [
        "D-F11 in EXPERIMENT_LEDGER.md: 0 of the 2 points that name the second results name it"]
    market.ledger(without.replace("D-F7", "D-F7、D-F11"), LEDGER[0])
    assert market.names.ledger_problems() == []


def test_the_last_session_of_the_rule_is_the_31st_of_march(market, monkeypatch):
    assert rule.LAST_SESSION == pd.Timestamp("2027-03-31")
    _two_days(market)
    monkeypatch.setattr(rule, "LAST_SESSION", pd.Timestamp("2026-12-23"))
    assert market.publish() == 0
    monkeypatch.setattr(rule, "LAST_SESSION", DAY)
    _refused(market, "covers sessions up to 2026-12-22")


@pytest.mark.parametrize("at", ["2026-12-22T06:30:00+00:00", "2026-12-22T16:30:00+00:00"])   # 14:30, and 00:30 the day after
def test_a_published_capture_of_another_hour_is_none(market, at):
    market.capture("2026-12-22", at=at)
    market.morning("2026-12-23")
    _refused(market, "no session after the last complete read has both")
    market.capture("2026-12-23")
    market.morning("2026-12-24")
    assert market.publish() == 0 and market.status()["sessions_without_both_lists"] == ["2026-12-22"]
    _no_row(market, "000001.SZ", "2026-12-22")


def test_a_wrong_row_of_the_other_rule_does_not_end_this_one(market):
    _two_days(market)
    assert market.publish() == 0
    book = market.journal()
    other = book.iloc[:1].assign(trade_date=pd.Timestamp("2026-12-15"), registration="ENG_ST33",
                                 quality_status="CONTRADICTED", register_is_st=True)
    pd.concat([other, book]).to_parquet(market.cmd.JOURNAL)
    market.morning("2026-12-24", NEW, clock="05:31:50")
    assert market.publish() == 0, market.status()["reasons"]


def test_a_damaged_capture_and_a_session_without_lists_refuse(market):
    market.morning("2026-12-23")
    _refused(market, "no session after the last complete read has both")
    folder = market.capture("2026-12-22")
    (folder / "security_evidence.parquet").write_bytes(b"damaged")
    _refused(market, "2026-12-22 fails its hashes")


def test_the_next_morning_starts_from_the_table_of_the_last_read_and_keeps_what_was_published(market):
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    assert market.publish() == 0
    first = market.journal()
    market.morning("2026-12-23", ST, clock="05:31:50")                        # a second attempt, another list
    assert market.files() == market.last_read and market.publish() == 0       # `begin` took the rows out
    pd.testing.assert_frame_equal(market.journal(), first)
    market.capture("2026-12-23", ST)
    market.morning("2026-12-24", ST)
    assert market.publish() == 0 and len(market.journal()) == 12
    (market.pit / "_st_forward/instrument_snapshots/instruments_20261223T050115.parquet").unlink()
    market.morning("2026-12-24", ST, clock="05:31:50")
    _refused(market, "was published as")                                      # the files no longer say so


def test_one_wrong_row_ends_the_rule_and_is_left_to_the_correction(market):
    """Both vendors showed the new name a day late; the register says so when it answers."""
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    market.capture("2026-12-23")
    market.morning("2026-12-24")
    assert market.publish() == 0
    market.read_register("20261225", "2026-12-24T21:00:30+00:00", extra=[("000002", "2026-12-23", "万科", "ST万科")])
    market.morning("2026-12-25", {"000002.SZ": "ST万科"})
    market.cninfo_answers()
    # in a market of six the late list also makes ENG_ST31 withhold Shanghai and Beijing: uncompared
    assert market.reconcile() == 3 and len(market.status()["wrong"]) == 1
    status = market.status()
    assert status["state"] == "ENDED" and status["registration"] == "ENG_ST36"
    assert [w["symbol"] for w in status["wrong"]] == ["000002.SZ"] and market.st("000002.SZ", "2026-12-23") is True
    book = market.journal()
    assert len(backup.wrong_rows(book)) == len(backup.wrong_rows(book, "ENG_ST36")) == 1
    assert backup.wrong_rows(book, "ENG_ST33").empty                          # a later registration may start anew
    market.capture("2026-12-25", {"000002.SZ": "ST万科"})
    market.morning("2026-12-28", {"000002.SZ": "ST万科"})
    _refused(market, "ENG_ST36 ended: 1 published rows were wrong")


def test_the_register_confirms_the_rows_and_the_table_is_the_registers_again(market):
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    assert market.publish() == 0
    market.read_register("20261224", "2026-12-23T21:00:30+00:00")
    market.morning("2026-12-24")
    assert market.reconcile() == 0
    assert set(market.journal()["quality_status"]) == {"CONFIRMED"} and market.status()["state"] == "NOT_IN_USE"
    assert not pd.read_parquet(market.cmd.EVIDENCE)["evidence_id"].eq(rule.EVIDENCE_ID).any()


@pytest.fixture()
def health(market, monkeypatch, tmp_path):
    """The health record of this market at a China time, with both switches on unless ``switch`` changes one."""
    module = importlib.import_module("fresh_blind_healthcheck")
    (tmp_path / "configs").mkdir()
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["000002.SZ"], "trade_date": [DAY], "is_st": [False]}).to_parquet(panel)
    for name, value in {"PIT": market.pit, "PANEL": panel, "REPO": tmp_path}.items():
        monkeypatch.setattr(module, name, value)

    def look(now: str) -> dict:
        return module.st_register_check(pd.Timestamp(now, tz="Asia/Shanghai"))

    def switch(name: str, **changes) -> None:
        on = {"registration": {"st_two_lists": "ENG_ST36", "st_sz_backup": "ENG_ST33"}[name], "enabled": True,
              "decision": "owner, test"}
        (tmp_path / f"configs/{name}.json").write_text(json.dumps(on | changes))
    look.switch = switch
    switch("st_two_lists")
    switch("st_sz_backup")
    return look


def test_the_health_record_says_that_it_is_in_use_and_names_no_limit(market, health):
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    assert market.publish() == 0
    seen = health("2026-12-23 08:00")
    assert seen["status"] == "WARN" and "ST_TWO_LISTS_IN_USE 1 sessions" in seen["detail"]
    assert seen["evidence"]["limit"] is None and seen["evidence"]["backup_ends"] == "2027-03-31"


@pytest.mark.parametrize("change", [{"decision": ""}, {"decision": " "}, {"registration": "ENG_ST33"}, {"enabled": False}])
def test_the_health_record_reports_the_rule_that_the_job_uses(health, change):
    """Without a decision the switch is off for the job, which then uses ENG_ST33."""
    health.switch("st_two_lists", **change)
    seen = health("2026-12-23 18:00")["evidence"]
    assert seen["limit"] == backup.MAX_SESSIONS and seen["backup_ends"] == "2027-01-04"
    health.switch("st_sz_backup", decision="")
    assert "backup_ends" not in health("2026-12-23 18:00")["evidence"]


# --- the Shenzhen register without cninfo (§3.3) -------------------------------------

VANKE = ("000002", "2026-12-23", "万科", "ST万科")
NEW = {"000002.SZ": "ST万科"}


def _two_days(market, names=NEW) -> None:
    """12-22 and 12-23 with their lists; 000002.SZ changes on 12-23."""
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    market.capture("2026-12-23", names)
    market.morning("2026-12-24", names)


def test_shenzhen_is_from_the_register_that_was_read_and_the_others_from_the_two_lists(market):
    _two_days(market)
    market.capture("2026-12-24", NEW)
    market.morning("2026-12-25", {**NEW, "000001.SZ": "ST平安"})              # here the lists differ about 12-24
    market.alone("20261225", "2026-12-24T21:05:00+00:00", [VANKE])
    assert market.publish() == 0
    status, book = market.status(), market.journal()
    assert status["shenzhen_from_the_register"] == ["2026-12-22", "2026-12-23", "2026-12-24"] and status["unknown_rows"] == 0
    assert [market.st("000002.SZ", d) for d in ("2026-12-22", "2026-12-23", "2026-12-24")] == [False, True, True]
    assert market.st("000001.SZ", "2026-12-24") is False and market.st("600002.SH", "2026-12-24") is True
    shenzhen = book["symbol"].str.endswith(".SZ")
    assert set(book.loc[shenzhen, "source"]) == {rule.REGISTER_SOURCE} and set(book.loc[~shenzhen, "source"]) == {rule.SOURCE}
    assert book.loc[shenzhen, "name_list"].str.startswith("szse_without_cninfo/szse_register_20261225.parquet ").all()
    assert set(book.loc[shenzhen, "retrieved_at"]) == {"2026-12-24T21:05:00+00:00"}
    table = pd.read_parquet(market.cmd.EVIDENCE)
    assert set(table.loc[table["evidence_id"].eq("szse_register_ENG_ST36"), "symbol"]) == {s for s in NAMES if s.endswith("SZ")}


def test_a_morning_on_which_the_register_was_not_read_either_goes_on_with_the_lists(market):
    """What the register gave for the earlier sessions stays, also where the lists of that day say nothing."""
    market.capture("2026-12-22", {"000001.SZ": "ST平安"})                     # one list alone: no row by the lists
    market.morning("2026-12-23")
    market.alone("20261223", "2026-12-22T21:05:00+00:00")
    assert market.publish() == 0 and market.st("000001.SZ", "2026-12-22") is False
    market.capture("2026-12-23", NEW)
    market.morning("2026-12-24", NEW)
    assert market.publish() == 0 and market.status()["shenzhen_from_the_register"] == ["2026-12-22"]
    assert [market.st("000002.SZ", d) for d in ("2026-12-22", "2026-12-23")] == [False, True]
    table = pd.read_parquet(market.cmd.EVIDENCE)
    last = table[table["symbol"].eq("000002.SZ")].sort_values("start_date").iloc[-2:]
    assert last["evidence_id"].tolist() == ["szse_register_ENG_ST36", "two_lists_ENG_ST36"]
    assert len(market.journal()) == 12


@pytest.mark.parametrize("published", [True, False])
def test_one_contradiction_stops_all_exchanges_and_ends_the_rule(market, published):
    """Both vendors showed the new name a day late. It counts whether or not the row was in force."""
    _two_days(market, {})
    if published:
        assert market.publish() == 0
    market.capture("2026-12-24", NEW)
    market.morning("2026-12-25", NEW)
    market.alone("20261225", "2026-12-24T21:05:00+00:00", [VANKE])
    _refused(market, "contradicts 1 rows of the two lists, e.g. 000002.SZ 2026-12-23")
    for symbol in ("000001.SZ", "600001.SH", "920001.BJ"):
        _no_row(market, symbol, "2026-12-23")
    ended = json.loads(market.names.ended_path().read_text())
    assert ended["contradicted"] == [["000002.SZ", "2026-12-23", "FALSE"]] and "szse_register_20261225" in ended["register"]
    if published:
        wrong = backup.wrong_rows(market.journal(), "ENG_ST36")
        assert wrong[["symbol", "register_is_st"]].values.tolist() == [["000002.SZ", True]]
    else:
        assert not market.cmd.JOURNAL.exists()
    (market.cache / market.st30.SZSE_ALONE / "szse_register_20261225.parquet").unlink()
    _refused(market, "ENG_ST36 ended")                                        # for good, whatever is read later


def test_a_published_row_is_judged_even_if_its_lists_are_gone(market):
    """The files no longer give the wrong row; that it was published still ends the rule."""
    _two_days(market, {})
    assert market.publish() == 0
    (market.pit / "_st_forward/instrument_snapshots/instruments_20261224T050115.parquet").unlink()
    market.capture("2026-12-24", NEW)
    market.morning("2026-12-25", NEW)
    market.alone("20261225", "2026-12-24T21:05:00+00:00", [VANKE])
    _refused(market, "contradicts 1 rows of the two lists, e.g. 000002.SZ 2026-12-23")
    assert market.names.ended_path().exists() and len(backup.wrong_rows(market.journal(), "ENG_ST36")) == 1


def test_the_health_record_tells_that_the_rule_has_ended_though_no_row_was_published(market, health):
    _two_days(market, {})
    market.alone("20261224", "2026-12-23T21:05:00+00:00", [("000002", "2026-12-22", "万科", "ST万科")])
    assert not any("ST_BACKUP_ENDED" in line for line in health("2026-12-24 08:00")["detail"])
    _refused(market, "contradicts 2 rows")
    assert not market.cmd.JOURNAL.exists()
    assert "ST_BACKUP_ENDED ENG_ST36: a new registration is needed" in health("2026-12-24 08:00")["detail"]


def test_the_other_rule_is_no_matter_while_this_one_is_on(market, health, tmp_path):
    """Nor is a damaged switch of ENG_ST33, which the job does not read then."""
    (tmp_path / "configs/st_sz_backup.json").write_text("{")
    seen = health("2026-12-23 18:00")
    assert seen["status"] == "WARN" and seen["detail"] == ["SZSE_REGISTER_NOT_READ since 2026-12-22"]
    health.switch("st_two_lists", enabled=False)
    assert health("2026-12-23 18:00")["status"] == "FAIL"


def test_a_register_that_lost_changes_is_no_register_and_stops_only_the_day_on_which_it_was_read(market):
    _two_days(market)
    market.alone("20261223", "2026-12-22T21:05:00+00:00", [("000001", "2026-12-22", "ST平安", "平安")])
    market.alone("20261224", "2026-12-23T21:05:00+00:00", [VANKE])
    _refused(market, "read today without cninfo lacks 1 changes of earlier reads")
    for day, morning in (("2026-12-24", "2026-12-25"), ("2026-12-25", "2026-12-28")):       # Shenzhen silent since
        market.capture(day, NEW)
        market.morning(morning, NEW, as_of=day)
        assert market.publish() == 0
        status = market.status()
        assert status["incomplete_shenzhen_reads"] == ["szse_register_20261224.parquet"]
        # the newest one that lacks nothing is that of 12-23, which vouches for 12-22
        assert status["shenzhen_register"].endswith("szse_register_20261223.parquet")
        assert status["shenzhen_from_the_register"] == ["2026-12-22"]
    assert [market.st("000002.SZ", d) for d in ("2026-12-22", "2026-12-23", "2026-12-25")] == [False, True, True]


def test_without_any_complete_register_the_later_days_are_the_lists_own(market):
    _two_days(market)
    lost = market.cache / "szse_name_history_20261222.parquet"                # an earlier read knew one change more
    known = pd.read_parquet(lost)
    pd.concat([known, known.iloc[:1].assign(code="000004", change_date=pd.Timestamp("2026-12-01"))]).to_parquet(lost)
    market.alone("20261224", "2026-12-23T21:05:00+00:00", [VANKE])
    _refused(market, "read today without cninfo lacks 1 changes")
    market.capture("2026-12-24", NEW)
    market.morning("2026-12-25", NEW)
    assert market.publish() == 0 and "shenzhen_register" not in market.status()
    assert set(market.journal()["source"]) == {rule.SOURCE}


def test_a_register_older_than_the_last_complete_read_is_not_used(market):
    _two_days(market)
    market.alone("20261222", "2026-12-21T20:00:00+00:00", [VANKE])
    assert market.publish() == 0 and "shenzhen_register" not in market.status()


def test_with_the_switch_off_the_stored_register_changes_nothing(market, monkeypatch, tmp_path):
    health = importlib.import_module("fresh_blind_healthcheck")
    panel = tmp_path / "panel.parquet"
    pd.DataFrame({"symbol": ["000002.SZ"], "trade_date": [DAY], "is_st": [False]}).to_parquet(panel)
    for name, value in {"PIT": market.pit, "PANEL": panel, "REPO": tmp_path}.items():
        monkeypatch.setattr(health, name, value)
    _two_days(market)
    market.allow(enabled=False)
    before = market.cmd.last_read()["path"]
    said = health.st_register_check(pd.Timestamp("2026-12-24 08:00", tz="Asia/Shanghai"))
    assert said["detail"] == ["SZSE_REGISTER_NOT_READ since 2026-12-22"]
    market.alone("20261224", "2026-12-23T21:05:00+00:00", [VANKE])
    assert market.publish() == 3 and market.files() == market.last_read and not market.cmd.JOURNAL.exists()
    assert market.cmd.last_read()["path"] == before                           # nor for ENG_ST33 and the next publish
    said = health.st_register_check(pd.Timestamp("2026-12-24 08:00", tz="Asia/Shanghai"))
    assert said["status"] == "WARN" and said["detail"] == ["SZSE_REGISTER_ALONE 2026-12-24 table 2026-12-22"]


@pytest.fixture()
def exchange(market, monkeypatch):
    """``refresh-szse`` with a clock to set; every download is counted, and fails while ``fails``."""
    import datetime as dt
    from types import SimpleNamespace

    pit = importlib.import_module("u0_pit_intervals")
    seen = SimpleNamespace(asked=0, fails=False, now=None)

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return pd.Timestamp(seen.now, tz="Asia/Shanghai").tz_convert(tz).to_pydatetime()

    def download():
        seen.asked += 1
        history = pd.DataFrame([("000002", pd.Timestamp("2026-12-23"), "万科", "ST万科")],
                               columns=["code", "change_date", "name_before", "name_after"])
        return (pd.DataFrame(), {"error": "reset"}) if seen.fails else (history, {"endpoint": "https://www.szse.cn/x"})

    def run(now: str, alone: bool) -> int:
        seen.now = now
        return market.st30.cmd_refresh_szse(argparse.Namespace(cache=str(market.cache), alone=alone))
    monkeypatch.setattr(pit, "_szse_name_history", download)
    monkeypatch.setattr(market.st30, "dt", SimpleNamespace(datetime=Clock, timezone=dt.timezone, timedelta=dt.timedelta,
                                                          date=dt.date))
    seen.run, seen.cache, seen.alone = run, market.cache, market.cache / market.st30.SZSE_ALONE
    return seen


def test_the_exchange_is_asked_once_a_day_when_it_answered(exchange):
    for clock in ("05:06", "05:36", "06:07", "19:00"):
        assert exchange.run(f"2026-12-30 {clock}", alone=True) == 0
    assert exchange.asked == 1
    assert sorted(p.name for p in exchange.alone.iterdir()) == ["szse_name_history_20261230.parquet", "szse_register_20261230.parquet"]
    assert not (exchange.cache / "szse_register_20261230.parquet").exists()
    assert exchange.run("2026-12-31 05:06", alone=True) == 0 and exchange.asked == 2


def test_when_cninfo_answers_later_that_morning_the_stored_register_is_taken_over(exchange):
    exchange.run("2026-12-30 05:06", alone=True)
    assert exchange.run("2026-12-30 05:40", alone=False) == 0 and exchange.asked == 1
    for name in ("szse_register_20261230.parquet", "szse_name_history_20261230.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(exchange.cache / name), pd.read_parquet(exchange.alone / name))
    # it was read before the session's pre-open and cannot vouch for that session
    assert exchange.run("2026-12-30 09:25", alone=False) == 0 and exchange.asked == 2
    assert exchange.run("2026-12-30 10:00", alone=True) == 0 and exchange.asked == 2


def test_a_register_that_did_not_answer_is_asked_by_the_next_attempt_and_leaves_no_file(exchange):
    exchange.fails = True
    for clock in ("05:06", "05:36"):
        with pytest.raises(SystemExit, match="SZSE register fetch failed"):
            exchange.run(f"2026-12-30 {clock}", alone=True)
    assert exchange.asked == 2 and not list(exchange.alone.iterdir())


def test_a_register_stored_before_rows_were_published_is_asked_for_again_to_compare_them(market, exchange):
    """05:06 Shenzhen alone, 07:30 rows published, 08:30 the refresh by hand is answered."""
    import os

    exchange.run("2026-12-23 05:06", alone=True)
    market.cmd.JOURNAL.parent.mkdir(exist_ok=True)
    market.cmd.JOURNAL.touch()
    os.utime(market.cmd.JOURNAL, (pd.Timestamp("2026-12-23 05:00", tz="Asia/Shanghai").timestamp(),) * 2)
    exchange.run("2026-12-23 08:30", alone=False)                             # nothing published since: taken over
    assert exchange.asked == 1
    os.utime(market.cmd.JOURNAL, (pd.Timestamp("2026-12-23 07:30", tz="Asia/Shanghai").timestamp(),) * 2)
    exchange.run("2026-12-23 08:31", alone=False)
    assert exchange.asked == 2


def test_a_list_that_could_not_be_written_whole_leaves_no_file(market, monkeypatch):
    """A half-written one made every later reader stop until somebody removed it."""
    from types import SimpleNamespace

    from quantagent.data.ashare import sources
    answer = [{"symbol": "x", "code": "1", "name": "甲", "type": "stock", "ext": {}}]
    monkeypatch.setattr(sources, "build_tickflow_client",
                        lambda: SimpleNamespace(exchanges=SimpleNamespace(get_instruments=lambda exchange: answer)))
    monkeypatch.setattr(market.st31.time, "sleep", lambda seconds: None)
    whole = pd.DataFrame.to_parquet

    def half(frame, path, **k):
        Path(path).write_bytes(b"PAR1")
        raise OSError("no space left")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", half)
    with pytest.raises(OSError, match="no space"):
        market.st31.cmd_snapshot(argparse.Namespace(env_file=None))
    folder = market.st31.CACHE / "instrument_snapshots"
    assert list(folder.iterdir()) == []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", whole)
    assert market.st31.cmd_snapshot(argparse.Namespace(env_file=None)) == 0
    assert [p.name[:12] for p in folder.iterdir()] == ["instruments_"]


def test_a_register_whose_table_was_never_built_does_not_stop_the_next_days(market, health):
    """12-23: cninfo and Shenzhen answered and `build` failed. From 12-24 on cninfo refuses."""
    market.read_register("20261223", "2026-12-22T21:02:30+00:00")
    path = market.cache / "szse_register_20261223.parquet"
    pd.read_parquet(path).assign(source_endpoint="https://www.szse.cn/x").to_parquet(path)
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    _refused(market, "already covers every session")                          # both registers were read that day
    market.capture("2026-12-23", NEW)
    market.morning("2026-12-24", NEW)
    assert market.publish() == 0, market.status()["reasons"]
    status, book = market.status(), market.journal()
    assert status["register_read"].endswith("szse_register_20261222.parquet")
    assert status["shenzhen_register"].endswith("szse_register_20261223.parquet")
    assert status["shenzhen_from_the_register"] == ["2026-12-22"] and status["sessions"] == ["2026-12-22", "2026-12-23"]
    first = book[book["symbol"].eq("000002.SZ")].set_index("trade_date")["name_list"][DAY]
    assert first.startswith("_st_announcements/szse_register_20261223.parquet ")
    seen = health("2026-12-24 08:00")
    assert seen["status"] == "WARN" and "ST_TWO_LISTS_IN_USE 2 sessions" in seen["detail"]


def test_a_corrected_row_names_the_file_that_gives_its_state(market, monkeypatch, tmp_path):
    """Found by the register read without cninfo: the table of the last complete read ends before that day."""
    from quantagent.data.ashare.panel_version import sha256_file

    cu = importlib.import_module("catchup_panel_chunked")
    _two_days(market, {})
    assert market.publish() == 0
    market.capture("2026-12-24", NEW)
    market.morning("2026-12-25", NEW)
    market.alone("20261225", "2026-12-24T21:05:00+00:00", [VANKE])
    _refused(market, "contradicts 1 rows")
    live = tmp_path / "live/market_panel.parquet"
    live.parent.mkdir()
    pd.DataFrame([(s, pd.Timestamp(d), False, "old") for d in ("2026-12-22", "2026-12-23") for s in ("000001.SZ", "000002.SZ")],
                 columns=["symbol", "trade_date", "is_st", "st_evidence_sha256"]).to_parquet(live, index=False)
    monkeypatch.setattr(cu, "PANEL", live)
    register = market.cache / market.st30.SZSE_ALONE / "szse_register_20261225.parquet"

    def corrected(name: str) -> dict:
        assert market.cmd.cmd_correct_panel(argparse.Namespace(output=str(tmp_path / name))) == 0
        rows = pd.read_parquet(tmp_path / name)
        return {(r.symbol, str(r.trade_date.date())): r.st_evidence_sha256 for r in rows[rows["is_st"]].itertuples()}
    assert corrected("one.parquet") == {("000002.SZ", "2026-12-23"): sha256_file(register)}
    register.rename(register.with_suffix(".gone"))
    with pytest.raises(SystemExit, match="no stored file gives 000002.SZ 2026-12-23"):
        corrected("two.parquet")
    register.with_suffix(".gone").rename(register)
    market.read_register("20261228", "2026-12-27T21:00:30+00:00", extra=[VANKE])       # both answer again
    market.cninfo_answers()
    market.morning("2026-12-28", NEW, as_of="2026-12-25")
    market.reconcile()
    assert corrected("three.parquet") == {("000002.SZ", "2026-12-23"): sha256_file(market.cmd.EVIDENCE)}


def test_a_stored_register_always_has_its_history_beside_it(market, exchange, monkeypatch):
    """Without it no later read can show that it lacks nothing, and every reader stops."""
    store = market.st30._store

    def full(frame, target):
        if "name_history" in target.name:
            raise OSError("no space left")
        store(frame, target)
    monkeypatch.setattr(market.st30, "_store", full)
    for alone in (True, False):
        with pytest.raises(OSError, match="no space"):
            exchange.run("2026-12-30 05:06", alone=alone)
    assert not list(exchange.alone.iterdir()) and not (exchange.cache / "szse_register_20261230.parquet").exists()


# --- what the catch-up asks for ------------------------------------------------------

def _catch_up(market, monkeypatch, tmp_path, delisted=None):
    """The catch-up's own inputs: a cohort of three of the six stocks, one of which may have left."""
    cu = importlib.import_module("catchup_panel_chunked")
    panel, gone = tmp_path / "panel.parquet", tmp_path / "delistings.parquet"
    pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ", "600001.SH", "000009.SZ"],
                  "trade_date": pd.Timestamp("2026-05-18")}).to_parquet(panel)
    if delisted:
        pd.DataFrame({"symbol": ["600001.SH"], "effective_start": [delisted]}).to_parquet(gone)
    for name, value in {"PANEL": panel, "MASTER": market.pit.parent / "security_master.parquet", "DELISTINGS": [gone]}.items():
        monkeypatch.setattr(cu, name, value)
    return cu


def _days_around_a_delisting(market) -> None:
    """600001.SH leaves on Monday 12-28: from then on neither vendor names it."""
    days = ["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29"]
    for day, morning in zip(days, [*days[1:], "2026-12-30"]):
        gone = {"600001.SH": None} if day >= "2026-12-28" else {}
        market.capture(day, {"600001.SH": ""} if gone else {})
        market.morning(morning, gone, as_of=day)


@pytest.mark.parametrize(("delisted", "missing"), [
    ("2026-12-28", {}), (None, {"2026-12-28": ["600001.SH"], "2026-12-29": ["600001.SH"]}),
    ("2026-12-29", {"2026-12-28": ["600001.SH"]})])
def test_publish_names_the_stocks_for_which_the_catch_up_will_stop(market, monkeypatch, tmp_path, delisted, missing):
    cu = _catch_up(market, monkeypatch, tmp_path, delisted)
    _days_around_a_delisting(market)
    prices = market.st31.U0.parent / "v7/silver/market_panel/market_panel.parquet"
    prices.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ", "600001.SH"], "trade_date": pd.Timestamp("2026-12-25")}).to_parquet(prices)
    assert market.publish() == 0 and market.status()["needed_without_a_state"] == missing
    assert market.status()["seed_coverage"]["catchup_would_accept"] is (not missing)
    evidence = cu._load_required_st_evidence(str(market.cmd.EVIDENCE))
    master, left = pd.read_parquet(cu.MASTER), cu.load_delisting_evidence(cu.DELISTINGS)

    def asks(first, last) -> bool:
        """Does the catch-up, run for this window, get every state it asks for?"""
        seed = cu.seed_universe(pd.read_parquet(cu.PANEL), master, left, first, last)[0]
        try:
            cu._require_st_coverage(evidence, [s for s in seed if s != "000009.SZ"], first, last, cu.dated_delistings(master, left))
        except SystemExit:
            return False
        return True
    # a Monday's own window, which holds the weekend, and one that waited since 12-22
    assert asks("2026-12-26", "2026-12-28") is asks("2026-12-22", "2026-12-28") is ("2026-12-28" not in missing)
    assert asks("2026-12-22", "2026-12-29") is (not missing)


def test_the_replay_asks_for_the_stocks_of_the_windows_that_the_catch_up_forms(market, monkeypatch, tmp_path):
    cu, seen = _catch_up(market, monkeypatch, tmp_path, "2026-12-28"), []
    real = cu.seed_universe
    monkeypatch.setattr(cu, "seed_universe", lambda *a, **k: seen.append(tuple(str(d.date()) for d in a[3:5])) or real(*a, **k))
    days = CAL.sessions[(CAL.sessions >= "2026-12-25") & (CAL.sessions <= "2026-12-29")]
    got = market.names._demanded(days, CAL, set(NAMES))
    assert seen == [("2026-12-25", "2026-12-25"), ("2026-12-26", "2026-12-28"), ("2026-12-29", "2026-12-29")]
    assert ["600001.SH" in got[d] for d in days] == [True, False, False] and len(got[days[0]]) == 3


# --- the replay --------------------------------------------------------------------

def _truth(*states, symbol="1.SZ") -> pd.DataFrame:
    days = CAL.sessions[CAL.sessions >= "2026-12-21"][:len(states)]
    return pd.DataFrame({"symbol": symbol, "trade_date": days, "truth": states})


def _marks(*states, symbol="1.SZ") -> dict:
    """From 12-22 on; None: no row."""
    days = CAL.sessions[CAL.sessions >= "2026-12-22"]
    return {d: pd.Series({symbol: s} if s is not None else {}, dtype=object) for d, s in zip(days, states)}


def _score(truth, marks, demanded=(), halted=()) -> dict:
    return rule.score(truth, marks, {s: set(demanded) for s in marks}, {s: set(halted) for s in marks})


@pytest.mark.parametrize(("marks", "wrong", "no_row", "changes", "late"), [
    ((False, True, True), 0, 0, 1, 0),
    ((False, False, True), 1, 0, 1, 0),              # both a day late
    ((False, None, True), 0, 1, 1, 1),
    ((True, True, True), 1, 0, 1, 0)])               # both a day early
def test_the_replay_counts_wrong_rows_gaps_and_changes(marks, wrong, no_row, changes, late):
    got = _score(_truth(False, False, True, True), _marks(*marks))
    assert (got["sessions"], got["rows"]) == (3, 3)
    assert (got["wrong"], got["no_row"], got["changes"], got["changes_without_row"]) == (wrong, no_row, changes, late)
    assert got["by_exchange"]["SZ"]["wrong"] == wrong == len(got["wrong_rows"])


def test_a_day_on_which_a_stock_that_the_catch_up_needs_has_no_row_is_counted_whatever_the_table_holds():
    """One needed stock stops the prices of all; the register need not even know it."""
    got = _score(_truth(False, False, False, False), _marks(False, None, False), demanded=["1.SZ", "2.SH"])
    assert got["demanded_without_row"] == {"2026-12-22": ["2.SH"], "2026-12-23": ["1.SZ", "2.SH"], "2026-12-24": ["2.SH"]}
    got = _score(_truth(False, False, False, False), _marks(False, None, False), demanded=["1.SZ"], halted=["1.SZ"])
    assert got["demanded_without_row"] == {"2026-12-23": ["1.SZ"]} and got["demanded"]["2026-12-22"] == 1
    assert (got["halted"]["rows"], got["halted"]["no_row"]) == (3, 1)
    assert _score(_truth(False, False, False, False), _marks(False, None, False))["halted"]["rows"] == 0


@pytest.mark.parametrize(("truth", "marks", "unknown", "with_row", "changes", "without_a_day"), [
    ((False, None, False, False), (False, False, False), 1, 1, 0, 0),
    ((False, None, False, False), (None, False, False), 1, 0, 0, 0),
    ((False, None, True, True), (True, True, True), 1, 1, 0, 2),    # it changed on 12-22 or 12-23: nobody can say
    ((False, None, True, True), (None, True, True), 1, 0, 0, 1),
    ((False, False, True, None), (False, True, True), 1, 1, 1, 0),
    ((False, False, None, None), (False, True, True), 2, 2, 0, 2),  # a change that only the lists show
    ((None, None, True, True), (True, True, True), 1, 1, 0, 0)])    # no state before: no change is known
def test_a_row_without_a_state_in_the_register_is_counted_and_not_judged(truth, marks, unknown, with_row, changes, without_a_day):
    got = _score(_truth(*truth), _marks(*marks))
    assert (got["unknown"], got["unknown_with_row"]) == (unknown, with_row) and len(got["unknown_rows"]) == unknown
    assert (got["changes"], got["changes_without_a_day"]) == (changes, without_a_day)
    assert got["wrong"] == 0 and got["rows"] == 3 - unknown


def _parts(both=None, morning=None) -> dict:
    good = {"wrong": 0, "changes_without_a_day": 0, "demanded_without_row": {}, "changes_without_row": 0}
    return {"both_lists": good | {"sessions": 4, "rows": 1000, "changes": 3} | (both or {}),
            "morning_list": good | {"sessions": 24, "rows": 6000, "changes": 12} | (morning or {})}


@pytest.mark.parametrize(("both", "morning", "said"), [
    ({}, {}, "PASS"), ({"wrong": 1}, {}, "FAIL"), ({}, {"wrong": 1}, "FAIL"),
    ({"wrong": 1, "sessions": 1}, {"sessions": 1}, "FAIL"),                   # an error is an error, however few days
    ({"sessions": 2}, {}, "CANNOT_TELL"), ({"changes": 0}, {}, "CANNOT_TELL"),
    ({}, {"sessions": 14}, "CANNOT_TELL"), ({}, {"changes": 9}, "CANNOT_TELL"),
    ({}, {"demanded_without_row": {"a": ["1"] * 30}}, "PASS"), ({}, {"demanded_without_row": {"a": ["1"], "b": ["1"]}}, "FAIL"),
    ({"demanded_without_row": {"a": ["1"]}}, {}, "FAIL"),                     # one stock on one day
    ({"no_row": 900}, {"no_row": 900}, "PASS"),                               # stocks that the catch-up does not need
    ({}, {"changes_without_a_day": 1}, "CANNOT_TELL"), ({"wrong": 1}, {"changes_without_a_day": 1}, "FAIL"),
    ({"changes_without_row": 1}, {}, "FAIL"), ({}, {"changes_without_row": 1}, "PASS"),
    ({}, {"changes_without_row": 2}, "FAIL")])
def test_the_verdict(both, morning, said):
    assert rule.verdict(_parts(both, morning)) == said


def test_what_no_wrong_row_still_allows():
    """The two bounds of the registration's §5."""
    assert [rule.most_still_wrong(n) for n in (16, 3, 0)] == [0.17, 0.63, None]


def test_the_replay_runs_once_after_the_review_and_judges_the_rows_that_would_be_published(market, monkeypatch, tmp_path):
    """Dry run on invented lists: 12-22 to 12-24, one change on 12-23, one list that is late with it.

    Before it, everything that must stop it without a result.
    """
    cu = importlib.import_module("catchup_panel_chunked")
    panel = tmp_path / "panel.parquet"                                        # the catch-up's stocks: three of the six
    pd.DataFrame({"symbol": ["000001.SZ", "000002.SZ", "600001.SH", "000009.SZ"],
                  "trade_date": pd.Timestamp("2026-05-18")}).to_parquet(panel)
    for name, value in {"PANEL": panel, "MASTER": market.pit.parent / "security_master.parquet", "DELISTINGS": []}.items():
        monkeypatch.setattr(cu, name, value)
    (market.pit / "suspension_exchange").mkdir()
    pd.DataFrame({"symbol": ["600002.SH"], "effective_start": [DAY], "effective_end": [pd.Timestamp("2026-12-23")]}).to_parquet(
        market.pit / "suspension_exchange/suspension_intervals.parquet")
    monkeypatch.setattr(rule, "REPLAY_FROM", DAY)
    monkeypatch.setattr(market.st31, "_git", lambda *args: "")
    new = {"000002.SZ": "ST万科"}
    market.capture("2026-12-22")
    market.morning("2026-12-23")
    market.capture("2026-12-23", {**new, **ST})                               # 600001.SH only in the evening list
    market.morning("2026-12-24", new)
    market.morning("2026-12-25", new)                                         # no capture of 12-24 yet
    market.read_register("20261225", "2026-12-24T21:00:30+00:00", extra=[("000002", "2026-12-23", "万科", "ST万科")])
    market.cninfo_answers()
    market.st31.cmd_publish(argparse.Namespace(as_of=None))
    market.names.result_path().unlink()
    market.names.PREREG.write_text("状态：**草案，未登记**", encoding="utf-8")
    with pytest.raises(SystemExit, match="is a draft"):
        market.names.cmd_replay(None)
    market.names.PREREG.write_text("状态：已登记", encoding="utf-8")
    monkeypatch.setattr(market.st31, "_git", lambda *args: " M changed.py")
    with pytest.raises(SystemExit, match="commit the code"):
        market.names.cmd_replay(None)
    monkeypatch.setattr(market.st31, "_git", lambda *args: "")

    def stops(words: str) -> None:
        with pytest.raises(SystemExit, match=words):
            market.names.cmd_replay(None)
        assert not market.names.result_path().exists()
    stops("no result: no published capture of the evening of 2026-12-24")
    folder = market.capture("2026-12-24", new)
    manifest = (folder / "manifest.json").read_bytes()
    (folder / "manifest.json").unlink()                                       # a folder without its manifest is no capture
    stops("no result: no published capture of the evening of 2026-12-24")
    (folder / "manifest.json").write_bytes(manifest)
    rows = market.st31.CACHE / "forward_rows.parquet"
    whole = pd.read_parquet(rows)
    beijing, that_day = whole["symbol"].str.endswith(".BJ"), whole["trade_date"].eq(pd.Timestamp("2026-12-23"))
    for left, where in ((whole[~beijing], "2026-12-21 BJ, 2026-12-22 BJ"), (whole.iloc[:0], "2026-12-21 SH"),
                        (whole[~(beijing & that_day)], "2026-12-23 BJ .1 gaps"),
                        (whole.assign(state=whole["state"].mask(beijing & that_day, "UNKNOWN")), "2026-12-23 BJ .1 gaps")):
        left.to_parquet(rows)
        stops(f"no result: the registers give no state at all on {where}")
    whole.to_parquet(rows)
    history = market.cache / "szse_name_history_20261225.parquet"
    complete = pd.read_parquet(history)
    complete[complete["change_date"].lt("2026-12-01")].to_parquet(history)    # the last read lost a change
    earlier = market.cache / "szse_name_history_20261222.parquet"
    before = pd.read_parquet(earlier)
    complete.to_parquet(earlier)
    stops("lacks 1 changes of earlier reads")
    complete.to_parquet(history)
    before.to_parquet(earlier)
    assert market.names.cmd_replay(None) == 3                                 # too few changes to tell
    report = json.loads(market.names.result_path().read_text())
    both, morning = report["parts"]["both_lists"], report["parts"]["morning_list"]
    assert report["verdict"] == "CANNOT_TELL" and report["sessions"] == ["2026-12-22", "2026-12-23", "2026-12-24"]
    assert (both["sessions"], both["rows"], both["wrong"], both["changes"]) == (3, 18, 0, 1)
    assert both["without_row"] == [["600001.SH", "2026-12-23", "UNKNOWN"]]
    assert set(both["demanded"].values()) == {3} and both["demanded_without_row"] == {"2026-12-23": ["600001.SH"]}
    assert morning["demanded_without_row"] == {} and (both["halted"]["rows"], morning["halted"]["rows"]) == (2, 2)
    assert (morning["sessions"], morning["rows"], morning["wrong"], morning["no_row"]) == (3, 18, 0, 0)
    assert "almost no new evidence" in report["meaning"] and both["share_of_changes_that_may_still_be_wrong"] == 0.95
    with pytest.raises(SystemExit, match="runs once"):
        market.names.cmd_replay(None)
