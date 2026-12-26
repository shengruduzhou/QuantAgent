"""An order entered on the page waits for the next session and fills, or ends, at that day's raw close.

The market here is a small runtime on disk: a calendar, a panel that grows by a day at a time, factor and dividend
tables, closing snapshots and a dated industry table. The clock is set by the test."""

from __future__ import annotations

from argparse import Namespace
from datetime import datetime, time
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantagent.data.ashare.eod_snapshot import EARLIEST_CAPTURE_CST
from quantagent.data.ashare.session_gaps import delisting_execution_rows
from quantagent.domain.ledger import CanonicalLedger, LedgerWriteUnavailable
from quantagent.domain.lineage import Lineage
from quantagent.domain.orders import CorporateAction
from quantagent.paper.risk import RiskLimits
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.services import schedule
from services.quant_api.services.jobs import shell_prefix
from services.quant_api.services.market_day import INDUSTRY, PANEL, SNAPSHOTS
from services.quant_api.services.operations_health import DATASETS
from services.quant_api.services.paper_market import PaperMarket
from services.quant_api.services.paper_orders import PaperOrderService, SubmissionRejected
from services.quant_api.services.paper_reasons import REASONS, reason_of, short_of_limit

BEIJING = ZoneInfo("Asia/Shanghai")
THU, FRI, MON, TUE, WED = "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30"
A, B, C, NEW = "600001.SH", "000002.SZ", "300003.SZ", "601999.SH"
CASH = 1_000_000.0


class World:
    def __init__(self, root: Path) -> None:
        self.root, self.rows, self.clock = root, [], f"{FRI} 20:00"
        self.pit = root / "data/u0/pit"
        self.pit.mkdir(parents=True)
        days = pd.bdate_range("2026-12-21", "2027-01-15").drop(pd.Timestamp("2027-01-01"))
        pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(self.pit / "trading_calendar.parquet")
        self.tables(made=FRI)
        self.delisted({})
        (root / INDUSTRY).parent.mkdir(parents=True)
        pd.DataFrame([(symbol, f"SW2021:{name}", pd.Timestamp("2021-08-02"), pd.NaT, pd.Timestamp("2021-08-02"))
                      for symbol, name in ((A, "银行"), (B, "银行"), (C, "电子"))],
                     columns=["symbol", "industry", "start_date", "end_date", "available_at"]).to_parquet(root / INDUSTRY)
        (root / INDUSTRY).with_name("manifest.json").write_text(json.dumps({"end_date": "2025-08-29"}))
        for day in (THU, FRI):
            self.day(day, {A: 10.0, B: 20.0, C: 50.0, NEW: 5.0})

    def day(self, day: str, closes: dict[str, float], **columns: dict[str, object]) -> None:
        """Another session in the panel: a stock without a close has no row, as when it is suspended."""
        for symbol, close in closes.items():
            row = {"symbol": symbol, "trade_date": pd.Timestamp(day), "open": close, "high": close, "low": close, "close": close,
                   "volume": 1e7, "amount": close * 1e7, "is_st": False, "is_st_provenance": "dated_pit_st_evidence",
                   "is_limit_up": 0.0, "is_limit_down": 0.0}
            self.rows.append(row | {name: values[symbol] for name, values in columns.items() if symbol in values})
        path = self.root / PANEL
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_parquet(path, index=False, row_group_size=4)

    def tables(self, *, made: str, folder: str = "pit", factors: dict = {}, records: dict = {}, failed: int = 0) -> None:
        """Adjustment factors as they were read on ``made``, in the morning, and announced distributions."""
        where = self.root / "data/u0" / folder
        where.mkdir(exist_ok=True)
        said = f"{made}T01:00:00+00:00"
        rows = [(symbol, pd.Timestamp("1900-01-01"), 1.0, said) for symbol in (A, B, C, NEW)]
        rows += [(symbol, pd.Timestamp(day), value, said) for (symbol, day), value in factors.items()]
        pd.DataFrame(rows, columns=["symbol", "effective_date", "hfq_factor", "retrieved_at"]).to_parquet(where / "adjust_factors.parquet")
        pd.DataFrame([(symbol, pd.Timestamp(day), *terms) for (symbol, day), terms in records.items()], columns=[
            "symbol", "ex_date", "cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]).astype({"ex_date": "datetime64[ns]"}).to_parquet(where / "corporate_actions.parquet")
        for name in ("adjust_factors", "corporate_actions"):
            (where / f"{name}_manifest.json").write_text(json.dumps({"rows": 9, "failed": failed, "generated": said}))
        pd.DataFrame({"symbol": [A, B, C, NEW], "retry_class": "TRANSIENT" if failed else "OK", "recorded_at": said}).to_csv(
            where / "corporate_actions_ledger.csv", index=False)

    def snapshot(self, day: str, previous: dict[str, float], close: float = 99.0, volume: float = 1e6, warned: bool = False) -> None:
        folder = self.root / SNAPSHOTS / day
        folder.mkdir(parents=True)
        known = pd.DataFrame({"symbol": list(previous), "prev_close": list(previous.values())})
        known.assign(open=close, high=close, low=close, close=close, volume=volume, amount=1e8).to_parquet(folder / "daily_bars.parquet")
        known.assign(limit_up=close * 2, limit_down=1.0, risk_warning=warned, security_name="甲").to_parquet(folder / "security_evidence.parquet")
        files = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in folder.glob("*.parquet")}
        (folder / "manifest.json").write_text(json.dumps({"files": files}))

    def delisted(self, days: dict[str, str], periods: dict[str, str] = {}) -> None:
        """The exchanges' dated list, and the first day of a delisting period where the company gave notice of one."""
        (self.pit / "delisting_fresh").mkdir(exist_ok=True)
        (self.pit / "_st_announcements").mkdir(exist_ok=True)
        pd.DataFrame({"symbol": list(days), "effective_start": list(days.values())}).to_parquet(self.pit / "delisting_fresh/delisting_intervals.parquet")
        pd.DataFrame([(symbol, "DELIST_PERIOD", pd.Timestamp(day), pd.Timestamp(day), f"n{symbol}", "关于公司股票进入退市整理期交易的公告")
                      for symbol, day in ({"000009.SZ": THU} | periods).items()],
                     columns=["symbol", "event", "announcement_date", "effective_date", "announcement_id", "title"]).to_parquet(self.pit / "_st_announcements/events.parquet")

    def market(self) -> PaperMarket:
        return PaperMarket(self.root, names={A: "甲银行"}.get, now=lambda: datetime.fromisoformat(self.clock).replace(tzinfo=BEIJING))

    def service(self, **options) -> PaperOrderService:
        return PaperOrderService(self.root / "paper_orders", market_source=self.market(), **options)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.fixture
def service(world):
    with world.service() as made:
        yield made


def order(key: str, symbol: str = A, side: str = "BUY", quantity: int = 1_000, limit: float | None = None, **more) -> dict:
    return {"idempotencyKey": key, "runId": "web", "signalId": f"web-{key}", "symbol": symbol, "side": side,
            "quantity": quantity, "limitPrice": limit, "tradeDate": "", **more}


def last(service) -> dict:
    return service.submissions()[0]


def files(root: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in (root / "paper_orders").iterdir()}


# -- which session -------------------------------------------------------------
@pytest.mark.parametrize(("clock", "session"), [
    (f"{FRI} 09:14:59", FRI), (f"{FRI} 09:15:00", MON), (f"{FRI} 20:00", MON), ("2026-12-26 12:00", MON), (f"{MON} 08:00", MON),
    ("2026-12-31 16:00", "2027-01-04"),
])
def test_an_order_is_for_the_first_session_whose_opening_auction_lies_ahead(world, service, clock, session):
    world.clock = clock
    assert service.submit(order("k"))["request"]["tradeDate"] == session


def test_the_server_names_the_session_and_not_the_client(world, service):
    with pytest.raises(SubmissionRejected) as refused:
        service.submit(order("k", tradeDate=FRI))  # its prices are known already
    assert refused.value.reason == "session_mismatch"
    assert service.submit(order("k", tradeDate=MON))["request"]["tradeDate"] == MON
    world.clock = "2027-01-15 10:00"
    with pytest.raises(SubmissionRejected) as refused:
        service.submit(order("k2"))
    assert refused.value.reason == "calendar_unreadable"


def test_an_estimate_from_before_the_auction_is_not_sent_for_the_day_after(world, service):
    """At 09:14 the page showed Monday; the click at 09:16 filed the order for Tuesday. The page sends the day it showed."""
    world.clock = f"{MON} 09:14"
    shown = service.preview(A, "BUY", 100)["session"]
    world.clock = f"{MON} 09:16"
    with pytest.raises(SubmissionRejected) as said:
        service.submit(order("k", quantity=100, tradeDate=shown))
    assert (shown, said.value.reason, service.submissions()) == (MON, "session_mismatch", [])
    service.submit(order("k", quantity=100, tradeDate=service.preview(A, "BUY", 100)["session"]))  # nothing had taken the key
    assert last(service)["session"] == TUE


def test_a_delivery_repeated_a_day_later_is_the_same_order(world, service):
    first = service.submit(order("k"))
    world.clock = f"{MON} 20:00"
    again = service.submit(order("k"))
    assert again["duplicate"] and again["request"] == first["request"]
    assert len(service.submissions()) == 1


# -- waiting, filled, refused ----------------------------------------------------
def test_an_order_waits_for_its_session_and_fills_at_that_days_close(world, service):
    service.submit(order("k"))
    world.snapshot(MON, {A: 10.0})  # knows a close of 99, and must not price anything
    assert service.advance() == [] and last(service)["state"] == "waiting"
    world.day(MON, {A: 11.0, B: 20.0})
    world.day(TUE, {A: 12.0, B: 20.0})  # the panel jumped two days: the order still is for Monday
    service.advance()
    done = last(service)
    assert (done["state"], done["session"], done["filledQuantity"], done["why"], done["name"]) == ("filled", MON, 1_000, None, "甲银行")
    price = 11.0 * 1.0008
    costs = {"slippage": 8.8, "commission": 5.0, "stampDuty": 0.0, "transferFee": price * 1_000 * 1e-5,
             "impact": price * 1_000 * 10 * 1e-4 ** 0.5 / 1e4, "dividendTax": 0.0}
    assert done["fill"]["price"] == pytest.approx(price) and done["fill"]["costs"] == pytest.approx(costs)
    account = service.account()
    assert account["cash"] - CASH == pytest.approx(done["fill"]["cash"]) == pytest.approx(-(price * 1_000 + sum(costs.values()) - 8.8))
    # Tuesday has no evidence of an ex-date: the account stands at Monday's close and says so.
    assert account["holdings"][0] | {"price": 11.0, "priceDate": MON, "industry": "银行", "sellable": 1_000.0, "value": 11_000.0} == account["holdings"][0]
    assert account["progress"]["blocked"] == {"session": TUE, "symbols": [A], "unread": []}
    assert account["riskState"]["nav"] == account["nav"] == pytest.approx(account["cash"] + 11_000)


@pytest.mark.parametrize(("sent", "day", "state", "code"), [
    (order("k"), {"closes": {}}, "refused", "market_data_unavailable"),
    (order("k"), {"is_limit_up": {A: 1.0}}, "refused", "limit_up"),
    (order("k"), {"is_st": {A: True}}, "refused", "st_buy"),
    (order("k"), {"is_st_provenance": {A: "current_snapshot_broadcast"}}, "refused", "market_data_invalid"),
    (order("k"), {"volume": {A: float("nan")}}, "refused", "market_data_invalid"),
    (order("k"), {"volume": {A: 900.0}}, "refused", "participation"),
    (order("k"), {"volume": {A: 4_000.0}}, "partly_filled", "volume_cap"),
    (order("k", limit=10.0), {}, "not_filled", "limit_not_reached"),
    (order("k", limit=10.01), {}, "filled", None),
    (order("k", limit=11.01), {}, "refused", "limit_outside_band"),
    (order("k", quantity=10_100), {}, "refused", "single_name_weight"),
    (order("k", quantity=30_000), {}, "refused", "order_notional,single_name_weight,industry_weight"),
    (order("k", symbol=NEW), {}, "refused", "industry_unmeasured"),
])
def test_every_other_ending_has_its_reason_in_words(world, service, sent, day, state, code):
    service.submit(sent)
    world.day(MON, day.pop("closes", {A: 10.0, NEW: 5.0}) | {B: 20.0}, **day)
    service.advance()
    done = last(service)
    assert (done["state"], done["why"] and done["why"]["code"]) == (state, code)
    if code:
        assert done["why"]["text"] == "；".join(REASONS[{"limit_not_reached": "price_above_limit"}.get(part, part)] for part in code.split(","))
    assert done["filledQuantity"] == {"filled": 1_000, "partly_filled": 400}.get(state, 0)
    world.day(TUE, {A: 10.0, B: 20.0, NEW: 5.0})  # what did not fill on its session never fills
    world.tables(made=WED, folder="pit_later")
    service.advance()
    assert last(service) == done and service.pending() == []


def test_a_sale_counts_what_an_earlier_order_may_have_bought(world, service):
    """More than can be there on its session is refused at once, with the numbers; what an earlier order may bring waits."""
    def refused(quantity: int) -> dict:
        with pytest.raises(SubmissionRejected) as said:
            service.submit(order("much", side="SELL", quantity=quantity))
        seen = service.preview(A, "SELL", quantity)
        assert (said.value.reason, seen["sendable"], seen["estimate"], seen["refusals"][0]["text"]) == ("more_than_held", False, None, said.value.text)
        return seen

    service.submit(order("monday"))
    assert refused(1_000)["refusals"][0]["text"].startswith("那天没有可以卖的")  # bought and sold on one day: never
    world.clock = f"{MON} 20:00"
    service.submit(order("another", B))  # another stock's purchase brings nothing to sell of this one, and neither does a sale
    assert "你持有 0 股，等待中的买入全部成交后最多能卖 1,000 股" in refused(1_100)["refusals"][0]["text"]
    service.submit(order("tuesday", side="SELL"))
    assert last(service)["expected"] == [{"code": "not_settled", "text": f"现在只持有 0 股，等 {MON} 的买入（1,000 股）入账后才够卖"}]  # as things stand
    refused(1_100)
    service.cancel("another", "web")
    world.day(MON, {A: 11.0}, is_limit_up={A: 1.0})
    world.day(TUE, {A: 11.0})
    service.advance()
    assert [(row["state"], row["why"]["code"]) for row in service.submissions() if row["symbol"] == A] == [("refused", "not_settled"), ("refused", "limit_up")]


def test_new_shares_announced_for_that_day_can_be_sold_on_it(world):
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        world.tables(made=MON, records={(A, TUE): (0.0, 0.0, 0.4)})
        assert service.preview(A, "SELL", 1_400)["sendable"] and not service.preview(A, "SELL", 1_500)["sendable"]
        assert service.preview(A, "SELL", 1_400)["refusals"] == [{"code": "not_settled", "text": "现在只持有 1,000 股，等公告的新股入账后才够卖"}]
        assert service.preview(A, "SELL", 150)["refusals"] == [reason_of("invalid_lot")]


def test_a_sale_of_everything_there_will_be_may_take_an_odd_lot_along(world):
    """1,000 held and 397 new shares on the day of the sale: all 1,397 were refused when entered, although the day fills them."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        world.tables(made=MON, folder="pit_new", records={(A, TUE): (0.0, 0.0, 0.397)})
        assert not service.preview(A, "SELL", 1_350)["sendable"]
        service.submit(order("all", side="SELL", quantity=1_397))
        world.day(TUE, {A: 7.16})
        world.snapshot(TUE, {A: 7.16})
        service.advance()
        assert (last(service)["state"], last(service)["filledQuantity"], service.account()["positions"]) == ("filled", 1_397, {})


def test_a_waiting_order_says_what_would_refuse_it_and_when_its_session_is_over(world, service):
    service.submit(order("k", limit=1.0))
    before = files(world.root)
    waiting = last(service)
    assert [reason["code"] for reason in waiting["expected"]] == ["limit_outside_band", "limit_not_reached"] and waiting["cancellable"] and not waiting["sessionOver"]
    world.clock = f"{MON} 14:58"
    assert not last(service)["cancellable"] and not last(service)["sessionOver"]
    world.clock = f"{MON} 15:00"
    assert last(service)["state"] == "waiting" and last(service)["sessionOver"]
    assert files(world.root) == before  # said when the list is read, and written nowhere
    world.day(MON, {A: 10.0})
    service.advance()
    assert (last(service)["why"]["code"], last(service)["sessionOver"], last(service)["expected"]) == ("limit_outside_band", False, [])


def test_the_page_knows_what_the_last_session_still_needs(world):
    with _holding(world) as service:
        said = lambda: service.account()["progress"]["evidence"]
        world.clock = f"{TUE} 08:00"
        # The data page adds the dividend pages to the evening's work; a second process that only reads does not know.
        assert service.holding(TUE) is True and world.service(acquire_writer_lock=False).holding(TUE) is None
        assert said()["booked"] and said()["exDatesKnown"] and (said()["session"], said()["lastSnapshot"], said()["nextSnapshot"]) == (MON, None, TUE)
        world.clock = f"{TUE} 20:00"
        assert said() == {"session": TUE, "unbooked": None, "booked": False, "snapshot": False, "exDatesKnown": False, "unread": [], "today": True, "lastSnapshot": None, "nextSnapshot": TUE}
        world.snapshot(TUE, {A: 7.14})
        assert (said()["snapshot"], said()["exDatesKnown"], said()["unread"], said()["lastSnapshot"], said()["nextSnapshot"]) == (True, False, [A], TUE, WED)
        world.tables(made=WED, folder="dividends_held", records={(A, TUE): (0.0, 0.0, 0.4)})
        assert said()["exDatesKnown"] and said()["unread"] == []
        world.clock = f"{WED} 20:00"
        assert not said()["snapshot"] and not said()["exDatesKnown"]  # Tuesday comes first


def test_a_purchase_that_waits_for_late_prices_needs_the_snapshots_after_it(world, service):
    """The prices of Monday came a day late: nothing was booked as held on Tuesday evening, no page asked for its closing
    snapshot, and on Wednesday the account stood still for lack of it."""
    said = lambda: service.account()["progress"]["evidence"]
    awaits = lambda: {row["session"]: row["awaitsSnapshot"] for row in service.submissions()}
    service.submit(order("mon"))
    for clock in (f"{FRI} 20:00", f"{MON} 14:00", f"{MON} 20:00", f"{TUE} 09:00"):
        world.clock = clock
        assert said() is None and awaits() == {MON: False}  # nothing was held when Monday opened
        assert (service.holding(MON), service.holding(TUE)) == (False, True)
    service.submit(order("tue", quantity=100))
    world.clock = f"{TUE} 20:00"
    needs = said()
    assert (needs["session"], needs["unbooked"], needs["booked"], needs["snapshot"], needs["today"], needs["nextSnapshot"]) == (TUE, MON, False, False, True, TUE)
    assert (needs["unread"], needs["exDatesKnown"], awaits()) == ([], False, {MON: False, TUE: True})
    world.snapshot(TUE, {A: 10.0})
    assert (said()["snapshot"], said()["nextSnapshot"], awaits()) == (True, WED, {MON: False, TUE: False})
    world.day(MON, {A: 10.0})
    world.day(TUE, {A: 10.1})
    world.clock = f"{WED} 12:30"
    service.advance()
    assert (service.closed, service.blocked, said()["unbooked"], service.account()["positions"]) == (TUE, None, None, {A: 1_100})


def test_a_sale_whose_purchase_was_taken_back_needs_no_snapshot(world, service):
    service.submit(order("buy"))
    world.clock = f"{MON} 09:30"
    service.submit(order("sell", side="SELL"))
    service.cancel("buy", "web")
    world.clock = f"{WED} 20:00"
    assert service.account()["progress"]["evidence"] is None and service.holding(WED) is False  # nothing is held, and nothing will be


def test_every_check_of_the_risk_engine_has_words():
    source = (Path(__file__).parents[2] / "src/quantagent/paper/risk.py").read_text(encoding="utf-8")
    checks = source[source.index("def check_order"):source.index("# -- portfolio")]
    names = set(re.findall(r'RiskCheck\(\s*"([a-z_]+)"', checks)) - {"model_approved", "dataset_approved"}  # no web order has them
    assert len(names) >= 15 and names <= REASONS.keys()
    assert reason_of("something new") == {"code": "something new", "text": "something new"}


def test_what_no_price_can_change_is_refused_at_once(world, service):
    for sent, reason in ((order("a", symbol="688001.SH"), "not_in_panel"), (order("b", quantity=150), "invalid_lot"),
                         (order("c", side="SELL", quantity=150), "more_than_held")):
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(sent)
        assert refused.value.reason == reason
    assert service.submissions() == []


def test_a_stock_that_cannot_be_ordered_yet_says_why(world):
    listed = {A: "2001-01-01", B: "2020-09-25", "601888.SH": "2021-05-06", "600002.SH": "1999-01-01"}
    world.delisted({NEW: MON})
    market = PaperMarket(world.root, listings=lambda: {symbol: {"listed": day} for symbol, day in listed.items()}, now=world.market().now)
    with PaperOrderService(world.root / "mine", market_source=market) as service:
        texts = [service.preview(symbol, "BUY", 100)["refusals"][0]["text"] for symbol in ("688001.SH", "920028.BJ", "601888.SH", "600002.SH")]
        assert [text.split("还不能下单")[0] for text in texts] == ["科创板（688…）的股票", "北交所（920…）的股票", "2020-09-25 以后上市的股票", REASONS["not_in_panel"]]
        world.day(MON, {A: 10.0, C: 50.0})
        world.clock = f"{MON} 20:00"
        progress = service.account()["progress"]
        assert (progress["stocks"], progress["stocksQuiet"]) == (3, 1)  # one has left, and one did not trade on Monday
        gone = service.preview(NEW, "SELL", 100)
        assert (gone["refusals"], gone["last"], gone["estimate"], gone["sendable"]) == ([reason_of("delisted")], None, None, False)


# -- taking an order back -------------------------------------------------------
def test_a_waiting_order_can_be_taken_back_until_the_auction_that_prices_it(world, service):
    service.submit(order("a"))
    service.submit(order("b"))
    world.clock = f"{MON} 14:56"
    assert last(service)["cancellable"]
    assert service.cancel("a", "web")["state"] == "cancelled"
    world.clock = f"{MON} 14:57"
    assert not last(service)["cancellable"]
    with pytest.raises(SubmissionRejected) as refused:
        service.cancel("b", "web")
    assert refused.value.reason == "too_late_to_cancel"
    world.day(MON, {A: 10.0})
    service.advance()
    assert [(row["idempotencyKey"], row["state"]) for row in service.submissions()] == [("b", "filled"), ("a", "cancelled")]
    with pytest.raises(SubmissionRejected) as refused:
        service.cancel("b", "web")
    assert refused.value.reason == "not_cancellable"


# -- restarts --------------------------------------------------------------------
def test_shares_bought_on_monday_can_be_sold_on_tuesday_after_a_restart(world):
    """After a restart the venue had no session and no prices: the shares stayed unsettled and the book unvalued."""
    with world.service() as service:
        service.submit(order("buy"))
        assert service.recover() == [] and last(service)["state"] == "waiting"  # an order that waits is not lost
        world.day(MON, {A: 10.0})
        service.advance()
        before = service.account()
        world.clock = f"{MON} 20:00"
        service.submit(order("sell", side="SELL"))
    with world.service() as service:
        after = service.account()
        for part in ("cash", "nav", "holdings"):
            assert after[part] == before[part]
        assert after["riskState"]["drawdownFromPeak"] == pytest.approx(before["riskState"]["drawdownFromPeak"])
        world.day(TUE, {A: 10.5})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert last(service)["state"] == "filled" and last(service)["fill"]["costs"]["stampDuty"] > 0
        assert service.account()["holdings"] == []


def test_an_interruption_between_two_orders_repeats_neither(world, monkeypatch):
    with world.service() as service:
        for key, symbol in (("a", A), ("b", B)):
            service.submit(order(key, symbol))
        world.day(MON, {A: 10.0, B: 20.0})
        whole = service._execute
        monkeypatch.setattr(service, "_execute", lambda key: whole(key) if "b" not in service.claims.get(key).payload["request"]["idempotencyKey"] else 1 / 0)
        with pytest.raises(ZeroDivisionError):
            service.advance()
    with world.service() as service:
        service.advance()
        assert [row["state"] for row in service.submissions()] == ["filled", "filled"]
        assert len(service.orders()) == 2
        assert service.account()["progress"]["closedSession"] == MON
        assert service.account()["riskState"]["sessionTurnover"]["notional"] == pytest.approx(30_000 * 1.0008)
    CanonicalLedger(world.root / "paper_orders/canonical.jsonl").verify()


def _killed(world, stop) -> dict:
    """The service dies at the point where ``stop`` breaks it, and another one takes over."""
    with world.service() as service:
        service.submit(order("k"))
        stop(service)
        with pytest.raises(KeyboardInterrupt):
            service.advance()
    with world.service() as service:
        service.advance()
        assert service.pending() == [] and service.account()["progress"]["closedSession"] == MON
        assert [row["leavesQuantity"] for row in service.orders()] == [0]
        assert service.broker.book.orders()[0].is_terminal
        done = last(service)
        service.advance()
        assert last(service) == done
    assert CanonicalLedger(world.root / "paper_orders/canonical.jsonl").verify()["valid"]
    return done


def _die(*_args, **_kwargs):
    raise KeyboardInterrupt


@pytest.mark.parametrize(("stop", "volume", "state", "filled", "code"), [
    (lambda service: setattr(service.broker, "quote", _die), 1e7, "not_filled", 0, "interrupted"),
    (lambda service: setattr(service.broker, "cancel", _die), 4_000.0, "partly_filled", 400, "rest_interrupted"),
    (lambda service: setattr(service.claims, "resolve", lambda key, **said: _die() if key.startswith("req_") else type(service.claims).resolve(service.claims, key, **said)),
     1e7, "filled", 1_000, None),
], ids=["accepted", "partly filled", "filled, not yet said"])
def test_a_crash_inside_an_order_leaves_nothing_open_and_nothing_unsaid(world, stop, volume, state, filled, code):
    world.day(MON, {A: 10.0}, volume={A: volume})
    done = _killed(world, stop)
    assert (done["state"], done["filledQuantity"], done["why"] and done["why"]["code"]) == (state, filled, code)
    assert (done["fill"] and done["fill"]["price"]) == (pytest.approx(10.008) if filled else None)


# -- one order and the account ----------------------------------------------------
def test_a_signal_is_good_for_one_order(world, service):
    """Two orders with one signal stopped the account for good: the order manager refused the second, every minute."""
    service.submit(order("a"))
    for sent in (order("b", limit=10.5, signalId="web-a"), order("c", quantity=500, signalId="web-a")):
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(sent)
        assert refused.value.reason == "signal_reused"
    assert service.submit(order("a"))["duplicate"]
    assert len(service.submissions()) == 1


def test_an_order_that_goes_wrong_ends_alone(world, monkeypatch):
    with world.service() as service:
        service.submit(order("a"))
        with monkeypatch.context() as before:  # entered when the signal was not looked at yet
            before.setattr(service, "_signal_taken", lambda *_: False)
            service.submit(order("b", limit=10.5, signalId="web-a"))
        for key, symbol in (("broken", C), ("fine", B)):
            service.submit(order(key, symbol, quantity=100))
        whole = service.broker.quote
        monkeypatch.setattr(service.broker, "quote", lambda order, market: 1 / 0 if order.symbol == C else whole(order, market))
        world.day(MON, {A: 10.0, B: 20.0, C: 50.0})
        service.advance()
        assert [(row["state"], row["why"] and row["why"]["code"]) for row in service.submissions()] == [
            ("filled", None), ("not_filled", "order_failed"), ("refused", "signal_reused"), ("filled", None)]
        assert service.account()["positions"] == {A: 1_000, B: 100} and service.account()["progress"]["closedSession"] == MON
        assert all(row["leavesQuantity"] == 0 for row in service.orders())


def test_what_did_not_reach_the_file_is_not_said_to_be_filled(world, service, monkeypatch):
    """400 were filled in memory, the write failed, and the page said 400 where the chain has none."""
    whole = service.ledger.append

    def append(event, **more):
        return 1 / 0 if event.fill else whole(event, **more)

    monkeypatch.setattr(service.ledger, "append", append)
    service.submit(order("k"))
    world.day(MON, {A: 10.0}, volume={A: 4_000.0})
    service.advance()
    done = last(service)
    assert (done["state"], done["filledQuantity"], done["fill"], done["why"]["code"]) == ("not_filled", 0, None, "order_failed")
    assert service.broker.book.fills() == () and service.account()["positions"] == {}
    CanonicalLedger(world.root / "paper_orders/canonical.jsonl").verify()


def test_a_fill_that_did_not_reach_the_chain_did_not_happen(world, service, monkeypatch):
    service.submit(order("a"))
    service.submit(order("b", B, quantity=100))
    whole = service.broker._canonical_fill
    monkeypatch.setattr(service.broker, "_canonical_fill", lambda order, fill, **more: 1 / 0 if order.symbol == A else whole(order, fill, **more))
    world.day(MON, {A: 10.0, B: 20.0})
    service.advance()
    account = service.account()
    assert account["positions"] == {B: 100} == {symbol: position.total for symbol, position in service.broker.portfolio.positions.items() if position.total}
    assert service.broker.portfolio.cash == account["cash"]


@pytest.mark.parametrize("error", [OSError("disk full"), LedgerWriteUnavailable("no more writes")])
def test_what_is_wrong_with_more_than_one_order_still_stops_the_account(world, service, monkeypatch, error):
    service.submit(order("a"))
    world.day(MON, {A: 10.0})

    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(service.ledger, "append", fail)
    with pytest.raises(type(error)):
        service.advance()
    assert last(service)["state"] == "waiting" and service.closed is None


def test_a_second_process_shows_nothing_it_only_knows_from_its_own_start(world, client):
    client.app.state.services.paper_orders.close()  # the lock goes to the other one
    with _holding(world):
        for path in ("account", "submissions", f"orders/preview?symbol={A}&quantity=100"):
            seen = client.get(f"/api/paper/{path}")
            assert (seen.status_code, seen.json()["detail"]) == (409, REASONS["read_only"])


def test_nothing_that_reads_writes(world, service):
    service.submit(order("k"))
    world.day(MON, {A: 10.0})
    seen = files(world.root)
    service.account(), service.submissions(), service.orders(), service.risk_state(), service.preview(A, "BUY", 100)
    assert files(world.root) == seen
    service.advance()
    seen = files(world.root)
    assert seen["canonical.jsonl"] and service.advance() == [] and files(world.root) == seen


def test_the_thread_of_the_server_works_off_what_waits_and_ends_with_it(world):
    from time import monotonic, sleep

    service = world.service()
    service.submit(order("k"))
    world.day(MON, {A: 10.0})
    service.start(every=0.02)
    until = monotonic() + 20
    while last(service)["state"] == "waiting" and monotonic() < until:
        sleep(0.02)
    assert last(service)["state"] == "filled"
    (world.root / "data/u0/pit/trading_calendar.parquet").unlink()
    while service.worker_error is None and monotonic() < until:
        sleep(0.02)
    assert service.account()["progress"]["workerError"].startswith("CalendarUnreadable")
    thread = service._worker
    service.close()
    assert not thread.is_alive()


# -- ex-dates -------------------------------------------------------------------
def _holding(world, symbol: str = A, quantity: int = 1_000, limits: RiskLimits | None = None) -> PaperOrderService:
    service = world.service(risk_limits=limits)
    service.submit(order("hold", symbol, quantity=quantity))
    world.day(MON, {A: 10.0, B: 20.0, C: 50.0})
    service.advance()
    assert last(service)["state"] == "filled"
    return service


def test_the_account_says_that_nobody_takes_the_closing_snapshot_until_a_schedule_does(service, monkeypatch):
    """The pages name the hours: from 16:20 on, which the capture itself keeps to."""
    by_hand = lambda: service.account()["progress"]["snapshotByHand"]
    assert by_hand() is True and EARLIEST_CAPTURE_CST == pd.Timedelta("16:20:00")
    job = schedule.ScheduledJob(schedule.CLOSING_SNAPSHOT, "收盘快照", "采全市场的收盘快照", time(16, 40))
    monkeypatch.setattr(schedule, "JOBS", (*schedule.JOBS, job))
    assert by_hand() is False


@pytest.mark.parametrize(("factor", "record", "close", "shares", "cash"), [
    (1.25, (2.0, 0.0, 0.0), 8.0, 1_000, 2_000),           # a dividend of 2 a share
    (1.4, (0.0, 0.0, 0.4), 10 / 1.4, 1_400, 0),           # 转增 4 for 10
    (1.5 / 0.95, (0.5, 0.2, 0.3), 9.5 / 1.5, 1_500, 500),  # all of it at once
    (1.0478, (0.0, 0.0, 1.2), 10 / 1.0478, 1_000, 10_000 - 10_000 / 1.0478),  # a restructuring: the new shares go to creditors
    (1.25, None, 8.0, 1_000, 2_000),                       # a step the page, read since, does not know
    (1.0, (2.0, 0.0, 0.0), 10.0, 1_000, 0),                # announced, and the factor did not move
])
@pytest.mark.parametrize("evidence", ["factor", "snapshot"])
def test_an_ex_date_is_no_loss(world, evidence, factor, record, close, shares, cash):
    with _holding(world) as service:
        before = service.account()
        known = {"records": {(A, TUE): record}} if record else {}
        if evidence == "factor":
            world.tables(made=WED, folder="pit_new", factors={(A, TUE): factor}, **known)
        else:
            world.tables(made=MON, folder="pit_new", **known)
            if record in (None, (0.0, 0.0, 1.2)):  # nothing that explains the step: only a page read since says so
                world.tables(made=TUE, folder="dividends_held", **known)
            world.snapshot(TUE, {A: 10 / factor})
        world.day(TUE, {A: close})
        service.advance()
        after = service.account()
        assert after["progress"]["blocked"] is None and after["progress"]["closedSession"] == TUE
        assert after["positions"] == {A: shares} and after["cash"] - before["cash"] == pytest.approx(cash, abs=0.01)
        assert after["nav"] == pytest.approx(before["nav"], abs=0.02)
        assert after["riskState"]["sessionStartEquity"] == pytest.approx(before["nav"], abs=0.02)
        world.day(WED, {A: close})
        world.snapshot(WED, {A: close})
        service.advance()
        assert service.account()["cash"] == after["cash"]  # once
    CanonicalLedger(world.root / "paper_orders/canonical.jsonl").verify()


@pytest.mark.parametrize("record", [(2.0, 0.0, 0.0), (0.0, 0.0, 0.25), (0.0, 0.0, 0.0013)])  # the last leaves a fraction
def test_an_interruption_after_an_ex_date_does_not_book_it_twice(world, monkeypatch, record):
    cash, _, free = record
    factor = 10 / ((10 - cash) / (1 + free))
    world.tables(made=WED, folder="pit_new", factors={(A, TUE): factor}, records={(A, TUE): record})
    with _holding(world) as service:
        before = service.account()
        world.day(TUE, {A: 10 / factor})
        monkeypatch.setattr(service.broker, "close_session", lambda session: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            service.advance()
    for _ in range(2):
        with world.service() as service:
            service.advance()
            after = service.account()
    assert after["progress"]["closedSession"] == TUE and after["nav"] == pytest.approx(before["nav"], abs=0.02)
    assert len(CanonicalLedger(world.root / "paper_orders/canonical.jsonl").replay_book().fills()) == 1


def test_without_evidence_the_account_stops_and_shows_no_loss(world):
    with _holding(world) as service:
        before = service.account()
        world.day(TUE, {A: 8.0, B: 20.0})
        world.clock = f"{MON} 20:00"
        service.submit(order("next", B, quantity=100))
        world.tables(made=WED, folder="pit_broken", failed=3)  # an incomplete table proves nothing
        assert service.advance() == [] and service.advance() == []
        stopped = service.account()
        assert stopped["progress"]["blocked"] == {"session": TUE, "symbols": [A], "unread": []}
        assert (stopped["nav"], stopped["holdings"]) == (before["nav"], before["holdings"])
        assert last(service)["state"] == "waiting" and not service.risk_state()["killSwitch"]["active"]
        world.snapshot(TUE, {A: 8.0, B: 20.0})
        world.tables(made=TUE, folder="dividends_held")
        service.advance()
        assert service.account()["progress"]["blocked"] is None and last(service)["state"] == "filled"
        assert service.account()["cash"] == pytest.approx(before["cash"] + 2_000 + last(service)["fill"]["cash"])


def test_new_shares_are_whole_and_only_the_fraction_is_cash(world):
    """The audit's case: with lots of 700 and 100 and 0.39702 new shares for one, all 317 became taxed cash."""
    ratio, close = 0.39702, 7.16
    with _holding(world, quantity=700) as service:
        world.clock = f"{MON} 20:00"
        service.submit(order("more", quantity=100))
        world.day(TUE, {A: 10.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        before = service.account()
        world.tables(made=TUE, folder="pit_new", records={(A, WED): (0.0, 0.0, ratio)})
        world.snapshot(WED, {A: close})
        world.day(WED, {A: close})
        service.advance()
        after = service.account()
        fraction = 800 * ratio - 317
        assert after["positions"] == {A: 1_117} and after["cash"] - before["cash"] == pytest.approx(fraction * close)
        assert after["nav"] == pytest.approx(before["nav"], abs=8) and after["identityResidual"] == pytest.approx(0, abs=1e-6)
        assert after["corporateActions"][0] | {"basis": "corporate_action", "shares": 800, "newShares": 317} == after["corporateActions"][0]
        assert after["corporateActions"][0]["cash"] == pytest.approx(fraction * close)
        position = service.broker.portfolio.position(A)
        assert (position.total, position.sellable) == (1_117, 1_117)
        world.clock = f"{WED} 20:00"
        service.submit(order("all", side="SELL", quantity=1_117))  # the odd lot of 17 goes with the whole holding
        world.day("2026-12-31", {A: close})
        world.snapshot("2026-12-31", {A: close})
        service.advance()
        assert last(service)["state"] == "filled" and last(service)["fill"]["costs"]["dividendTax"] == 0.0
    with world.service() as service:
        assert service.account()["cash"] == service.broker.portfolio.cash


def test_new_shares_are_not_taken_for_a_dividend_while_nobody_has_read_the_page(world):
    """After the capture alone 10 for 4 became 2,857 CNY of cash, taxed at 20%: a step has a value and no kind."""
    with _holding(world) as service:
        before = service.account()
        world.day(TUE, {A: 7.14})
        world.snapshot(TUE, {A: 7.14})
        world.tables(made=TUE, folder="dividends_held", failed=1)  # tried, and not read
        service.advance()
        stopped = service.account()
        assert stopped["progress"]["blocked"] == {"session": TUE, "symbols": [A], "unread": [A]}
        assert stopped["cash"] == before["cash"] and service.dividends_to_read() == [A]
        world.tables(made=TUE, folder="dividends_held", records={(A, TUE): (0.0, 0.0, 0.4)})
        service.advance()
        after = service.account()
        assert after["progress"]["blocked"] is None and after["positions"] == {A: 1_400}
        assert after["cash"] == before["cash"] and after["latentDividendTax"] == 0 and service.dividends_to_read() == []


def test_a_record_that_does_not_explain_the_step_is_read_again_and_the_newest_read_counts(world):
    """10 for 3 was announced and became 10 for 4: the old record booked 2,857 CNY, even beside the new one."""
    with _holding(world) as service:
        world.tables(made=MON, records={(A, TUE): (0.0, 0.0, 0.3)})
        world.day(TUE, {A: 7.14})
        world.snapshot(TUE, {A: 7.14})
        service.advance()
        assert service.account()["progress"]["blocked"] == {"session": TUE, "symbols": [A], "unread": [A]} and service.dividends_to_read() == [A]
        world.tables(made=TUE, folder="dividends_held", records={(A, TUE): (0.0, 0.0, 0.4)})
        service.advance()
        assert service.account()["positions"] == {A: 1_400} and service.account()["corporateActions"][0]["cash"] == 0


@pytest.mark.parametrize("published", [9.88, 9.87])
def test_half_a_cent_of_rounding_is_no_ex_date(world, published):
    """A stock suspended on its ex-date stands at 9.875; the exchange can only publish whole cents."""
    with world.service() as service:
        service.submit(order("hold"))
        world.day(MON, {A: 9.99})
        world.tables(made=MON, records={(A, TUE): (0.115, 0.0, 0.0)})
        service.advance()
        world.day(TUE, {B: 20.0})
        world.snapshot(TUE, {A: 9.875})
        world.day(WED, {A: 9.9})
        world.snapshot(WED, {A: published})
        service.advance()
        after = service.account()
        assert after["progress"]["closedSession"] == WED and after["progress"]["blocked"] is None
        assert [row["cash"] for row in after["corporateActions"]] == [pytest.approx(115.0)]


def test_orders_can_be_taken_back_while_the_account_stands_still(world):
    """But not one whose closing auction is over: it still fills at that close once the account goes on."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        service.submit(order("tuesday", B, quantity=100))
        world.day(TUE, {A: 7.14, B: 20.0})
        world.snapshot(TUE, {A: 7.14, B: 20.0})
        world.clock = f"{TUE} 20:00"
        service.submit(order("wednesday", B, quantity=100))
        service.advance()
        assert service.account()["progress"]["blocked"]["unread"] == [A]
        assert [row["cancellable"] for row in service.submissions()[:2]] == [True, False]
        assert service.cancel("wednesday", "web")["state"] == "cancelled"
        with pytest.raises(SubmissionRejected) as refused:
            service.cancel("tuesday", "web")
        assert refused.value.reason == "too_late_to_cancel"
        service.advance()
        assert [row["state"] for row in service.submissions()[:2]] == ["cancelled", "waiting"]


def test_a_real_share_issue_is_booked_as_the_certified_panel_has_it(world):
    """001210.SZ, 10 for 4 and 2.50 CNY on 2026-06-05: closes of 35.06 and 24.93, and what panel r33 credits one share with."""
    certified = {"ca_cash_per_share": 0.25, "ca_share_ratio": 0.4, "ca_basis": "corporate_action"}
    with world.service() as service:
        service.submit(order("hold"))
        world.day(MON, {A: 35.06})
        service.advance()
        before = service.account()
        world.snapshot(TUE, {A: 24.86})
        world.tables(made=TUE, folder="dividends_held", records={(A, TUE): (0.25, 0.0, 0.4)})
        assert service.market.credit(A, TUE, before=MON, previous_close=35.06) == tuple(certified.values())
        world.day(TUE, {A: 24.93})
        service.advance()
        after = service.account()
        assert after["positions"] == {A: 1_400} and after["cash"] - before["cash"] == pytest.approx(250.0)
        assert after["nav"] - before["nav"] == pytest.approx(1_400 * 24.93 + 250 - 35_060)


SHARE_ISSUE = ("<table id='sharebonus_1'><tr><th>公告日期</th><th>送股</th><th>转增</th><th>派息</th><th>除权除息日</th><th>股权登记日</th></tr>"
               f"<tr><td>2026-12-22</td><td>0</td><td>4</td><td>0</td><td>{TUE}</td><td>{MON}</td></tr></table>")


@pytest.mark.parametrize(("page", "code", "shares", "basis"), [
    (SHARE_ISSUE, 0, 1_400, "corporate_action"),
    (SHARE_ISSUE.replace(TUE, "2025-06-20"), 0, 1_000, "factor_value_equivalent"),  # paid rights, say: read, and not there
    ("", 4, 1_000, None),                                                           # no answer is no statement
], ids=["share issue", "nothing about it", "no answer"])
def test_the_daily_read_asks_only_for_what_keeps_the_account(world, monkeypatch, capsys, page, code, shares, basis):
    spec = importlib.util.spec_from_file_location("u0_pit_intervals_held", Path(__file__).parents[2] / "scripts/u0_pit_intervals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asked = []

    class Pages:
        def get(self, url, **_):
            asked.append(url)
            return SimpleNamespace(ok=True, text=page, endpoint=url, retry_class="OK", retrieved_at=f"{TUE}T10:00:00+00:00", error=None)

    monkeypatch.setattr(module, "OUT", world.pit)
    monkeypatch.setattr(module, "HttpClient", lambda **_: Pages())
    monkeypatch.setattr(module, "_now", lambda: f"{TUE}T10:00:00+00:00")
    read = lambda: module.cmd_dividends(Namespace(held=True, out_dir=None, limit=0, max_minutes=1.0))
    assert read() == 0 and "nothing to read" in capsys.readouterr().out and not (world.root / "paper_orders").exists()
    known = {path: path.read_bytes() for path in world.pit.rglob("*") if path.is_file()}
    with _holding(world) as service:  # the workstation goes on and keeps its lock
        assert read() == 0 and asked == []
        world.day(TUE, {A: 7.14, B: 20.0})
        world.snapshot(TUE, {A: 7.14, B: 20.0})
        account = files(world.root)
        assert read() == code and len(asked) == 1 and files(world.root) == account
        service.advance()
        after = service.account()
        assert after["positions"] == {A: shares}
        assert [row["basis"] for row in after["corporateActions"]] == ([basis] if basis else [])
        assert (after["progress"]["blocked"] or {}).get("unread") == (None if basis else [A])
        if not basis:
            other = world.root / "data/u0/dividends_held/_corporate_actions/sym_000002_SZ.parquet"
            other.write_bytes(b"cut off")  # of another stock: read again, and the held one still is
            with (other.parents[1] / ".lock").open("w") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                assert read() == 73 and len(asked) == 1
            assert read() == code and len(asked) == 3 and not other.exists()
        else:
            assert read() == code and len(asked) == 1
    assert {path: path.read_bytes() for path in known} == known
    whole_market = next(spec for spec in DATASETS if spec.id == "corporate_actions").sources
    assert not any("dividends_held" in str(path) for pattern, _ in whole_market for path in world.root.glob(pattern))


def test_what_is_booked_at_its_value_is_never_taxed_and_a_dividend_is(world):
    for basis, records, tax in (("factor_value_equivalent", {}, 0.0), ("corporate_action", {(A, TUE): (2.0, 0.0, 0.0)}, 400.0)):
        there = World(world.root / basis)
        with _holding(there) as service:
            there.tables(made=TUE, folder="dividends_held", records=records)
            there.day(TUE, {A: 8.0})
            there.snapshot(TUE, {A: 8.0})
            there.clock = f"{TUE} 20:00"
            service.advance()
            account = service.account()
            assert account["corporateActions"] == [{"symbol": A, "name": "甲银行", "session": TUE, "basis": basis, "shares": 1_000,
                                                    "cash": 2_000.0, "newShares": 0, "delistedOn": None, "close": None}]
            assert account["latentDividendTax"] == pytest.approx(tax)
            service.submit(order("sell", side="SELL"))
            there.day(WED, {A: 8.0})
            there.snapshot(WED, {A: 8.0})
            service.advance()
            assert last(service)["fill"]["costs"]["dividendTax"] == pytest.approx(tax)
            moved = [row["fill"]["cash"] for row in service.submissions()] + [row["cash"] for row in account["corporateActions"]]
            assert CASH + sum(moved) == pytest.approx(service.account()["cash"])  # what the page lists adds up


def test_the_first_complete_table_that_covers_the_day_counts_and_pit_comes_first(world):
    world.tables(made=WED, folder="pit_a", factors={(A, FRI): 2.0})
    market = world.market()
    assert market.credit(A, THU, before="2026-12-23", previous_close=10.0) == (0.0, 0.0, "")  # pit covers Thursday
    assert market.credit(A, FRI, before=THU, previous_close=10.0) == (5.0, 0.0, "factor_value_equivalent")  # and not Friday, the day it was made
    assert market.credit(A, WED, before=TUE, previous_close=10.0) is None
    world.tables(made=WED, folder="pit_a", failed=1)
    assert market.credit(A, FRI, before=THU, previous_close=10.0) is None


# -- leaving the market ------------------------------------------------------------
def _through(world, service, days, held: str = A) -> None:
    """Sessions without a bar of the held stock, each with a capture that does not list it."""
    for day in days:
        world.day(day, {B: 20.0})
        world.snapshot(day, {B: 20.0})
        world.clock = f"{day} 20:00"
        service.advance()


def test_a_delisted_holding_is_written_off_when_the_evaluator_writes_it_off(world):
    with _holding(world) as service:
        world.delisted({A: TUE}, periods={A: THU})  # known after the purchase
        before = service.account()
        _through(world, service, [TUE])
        during = service.account()  # on the day itself: at the carried close
        assert (during["nav"], during["corporateActions"]) == (before["nav"], [])
        assert during["holdings"][0] | {"delisted": TUE, "price": 10.0, "priceDate": MON} == during["holdings"][0]
        world.clock = f"{TUE} 20:00"
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(order("sell", side="SELL"))
        assert refused.value.reason == "delisted"
        service.submit(order("other", B, quantity=100))
        _through(world, service, [WED])
        after = service.account()
        bars = pd.DataFrame(world.rows)
        rows = delisting_execution_rows(bars.assign(is_suspended=False), [MON, TUE, WED, "2026-12-31"], pd.Series({A: pd.Timestamp(TUE)}))
        assert rows.loc[rows["delisting_writeoff"], "trade_date"].dt.date.astype(str).tolist() == [WED]
        assert after["corporateActions"] == [{"symbol": A, "name": "甲银行", "session": WED, "basis": "delisting_writeoff", "delistedOn": TUE,
                                              "shares": 1_000, "close": 10.0, "cash": 0.0, "newShares": 0}]
        assert after["positions"] == {B: 100} and last(service)["state"] == "filled"
        assert after["cash"] == pytest.approx(before["cash"] + last(service)["fill"]["cash"])  # at nothing
        assert after["realisedPnl"] == pytest.approx(-10_013.20016) and after["identityResidual"] == pytest.approx(0, abs=1e-6)
        assert service.broker.portfolio.realised_pnl == pytest.approx(after["realisedPnl"])
        assert after["riskState"]["sessionStartEquity"] == pytest.approx(before["nav"])  # the loss counts in that day's limit
    with world.service() as service:
        again = service.account()
        assert all(again[part] == after[part] for part in ("cash", "nav", "positions", "corporateActions", "realisedPnl"))
    assert CanonicalLedger(world.root / "paper_orders/canonical.jsonl").verify()["valid"]


@pytest.mark.parametrize("dated", [True, False], ids=["delisted without a delisting period", "not listed any more"])
def test_a_holding_nobody_says_the_worth_of_keeps_its_last_price_and_stops_nothing(world, dated):
    """It stopped the account for good, and what the page said to run could not help."""
    if dated:
        world.delisted({A: TUE})
    with _holding(world) as service:
        before = service.account()
        world.clock = f"{MON} 20:00"
        service.submit(order("other", B, quantity=100))
        _through(world, service, [TUE, WED])
        after = service.account()
        assert after["progress"]["blocked"] is None and after["progress"]["closedSession"] == WED and after["corporateActions"] == []
        held = next(row for row in after["holdings"] if row["symbol"] == A)
        assert held | {"price": 10.0, "priceDate": MON, "delisted": TUE if dated else None, "value": 10_000.0} == held
        assert last(service)["state"] == "filled" and after["nav"] == pytest.approx(before["nav"], abs=10)


def test_a_chain_that_says_it_the_old_way_is_refused(world, monkeypatch):
    """The hash was right and the shares were back: the old name of a write-off was read as no effect at all."""
    from quantagent.domain import ledger as chain

    path = world.root / "old.jsonl"
    old, read = CanonicalLedger(path), CanonicalLedger._record_from_dict
    action = CorporateAction.create(symbol=A, ex_date=WED, lineage=Lineage(run_id="x"), booked={"basis": "delisting_writeoff"})
    to_dict = CorporateAction.to_dict
    monkeypatch.setattr(CorporateAction, "to_dict", lambda self: {("writtenOff" if key == "booked" else key): value for key, value in to_dict(self).items()})
    monkeypatch.setattr(CanonicalLedger, "_record_from_dict", staticmethod(lambda payload: None))
    old.append_corporate_action(action, trade_date=WED)
    monkeypatch.setattr(CanonicalLedger, "_record_from_dict", staticmethod(read))
    with pytest.raises(chain.LedgerCorruption, match="writtenOff"):
        CanonicalLedger(path)


def test_an_interruption_after_a_write_off_does_not_repeat_it(world, monkeypatch):
    with _holding(world) as service:
        world.delisted({A: TUE}, periods={A: THU})  # known after the purchase
        _through(world, service, [TUE])
        monkeypatch.setattr(service.broker, "close_session", lambda session: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            _through(world, service, [WED])
    with world.service() as service:
        service.advance()
        account = service.account()
        assert len(account["corporateActions"]) == 1 and account["nav"] == account["cash"]


def test_a_stock_that_trades_again_after_its_date_is_not_a_delisted_one(world):
    world.delisted({A: FRI}, periods={A: THU})
    with _holding(world) as service:
        world.day(TUE, {A: 10.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert service.account()["positions"] == {A: 1_000} and service.account()["holdings"][0]["delisted"] is None


@pytest.mark.parametrize("dated", [True, False], ids=["with its end", "without an end yet"])
def test_a_stock_with_an_announced_delisting_period_can_be_sold_and_not_bought(world, dated):
    """002731.SZ took a buy of 100,000 shares inside its period, and lost all of it at the end."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        service.submit(order("before", quantity=100))  # the notice comes out the next day
        world.delisted({A: "2027-01-15"} if dated else {}, periods={A: TUE})
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(order("buy", quantity=100))
        seen = service.preview(A, "BUY", 100)
        assert (refused.value.reason, seen["refusals"], seen["sendable"]) == ("leaving", [reason_of("leaving")], False)
        assert service.preview(A, "SELL", 1_000)["sendable"]
        world.day(TUE, {A: 10.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert (last(service)["state"], last(service)["why"]) == ("refused", reason_of("leaving"))
        world.clock = f"{TUE} 20:00"
        service.submit(order("sell", side="SELL"))
        world.day(WED, {A: 10.0})
        world.snapshot(WED, {A: 10.0})
        service.advance()
        assert last(service)["state"] == "filled"


@pytest.mark.parametrize("broken", [Path.unlink, lambda path: path.write_bytes(b"cut off")], ids=["missing", "cut off"])
def test_nothing_is_bought_while_the_delisting_notices_cannot_be_read(world, broken):
    """Unknown was taken for no: without the file the buy of a stock in its delisting period went through again."""
    with _holding(world) as service:
        assert service.account()["progress"]["delistingNoticesError"] is None
        world.clock = f"{MON} 20:00"
        service.submit(order("sell", side="SELL"))
        service.submit(order("waiting", B, quantity=100))
        broken(world.pit / "_st_announcements/events.parquet")
        assert service.account()["progress"]["delistingNoticesError"]
        seen = service.preview(B, "BUY", 100)
        assert (seen["refusals"], seen["sendable"]) == ([reason_of("notices_unreadable")], False)
        assert service.preview(A, "SELL", 1_000)["sendable"]
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(order("buy", B, quantity=100))
        assert refused.value.reason == "notices_unreadable"
        world.day(TUE, {A: 10.0, B: 20.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert [(row["state"], row["why"]) for row in service.submissions()[:2]] == [("refused", reason_of("notices_unreadable")), ("filled", None)]


# -- the limits -------------------------------------------------------------------
@pytest.mark.parametrize(("symbol", "side", "limit", "before", "close"), [
    (A, "BUY", 10.50, 10.0, 9.40), (A, "BUY", 10.90, 10.0, 9.80), (C, "BUY", 55.0, 50.0, 49.0), (A, "SELL", 9.20, 10.0, 10.50),
    (C, "BUY", None, 50.0, 58.0)])  # without a limit nothing is measured
def test_a_limit_is_held_against_the_close_known_before(world, symbol, side, limit, before, close):
    """The close of the session, which nobody knew, had moved in the owner's favour, and the order was refused for it."""
    with _holding(world, symbol, quantity=200) as service:
        world.clock = f"{MON} 20:00"
        assert service.preview(symbol, side, 200, limit)["refusals"] == []
        assert service.preview(C, "BUY", 200, 56.0)["refusals"] == [{"code": "fat_finger", "text": "限价离上一个收盘价太远：相差 12%，最多 10%"}]
        service.submit(order("k", symbol, side, quantity=200, limit=limit))
        world.day(TUE, {symbol: close})
        world.snapshot(TUE, {symbol: before})
        service.advance()
        assert last(service)["state"] == "filled"


def test_a_limit_is_held_against_the_price_an_ex_date_leaves(world, service):
    world.tables(made=FRI, folder="pit_new", records={(A, MON): (0.0, 0.0, 0.4)})
    seen = service.preview(A, "BUY", 1_000, 7.2)  # judged by the last close, and says what will change
    assert seen["sendable"] and seen["announced"] == {"cash": 0.0, "newShares": 0.4} and service.preview(B, "BUY", 100)["announced"] is None
    service.submit(order("k", limit=7.2))
    world.day(MON, {A: 7.1})
    world.snapshot(MON, {A: 7.14})
    service.advance()
    assert last(service)["state"] == "filled"


@pytest.mark.parametrize("backwards", [False, True])
def test_the_folder_named_later_counts_when_two_tables_were_read_at_the_same_moment(world, monkeypatch, backwards):
    """The order in which the disk lists its folders decided it, and GitHub's lists them the other way round."""
    world.tables(made=FRI, folder="pit_new", records={(A, MON): (0.0, 0.0, 0.4)})
    listed = Path.glob
    monkeypatch.setattr(Path, "glob", lambda path, pattern: iter(sorted(listed(path, pattern), reverse=backwards)))
    assert world.market().announced(A, MON)[0] == (0.0, 0.4)


def test_the_costs_count_when_the_estimate_looks_at_the_cash(world):
    limits = RiskLimits(max_participation=1.0, max_single_name_weight=1.0, max_industry_weight=1.0, max_gross_exposure=1.0)
    with world.service(initial_cash=10_010.0, risk_limits=limits) as service:
        seen = service.preview(A, "BUY", 1_000)
        assert seen["refusals"] == [{"code": "cash_available", "text": f"现金不够：这笔要 {10_010 - seen['estimate']['cashAfter']:,.2f} 元，现金有 10,010 元"}]
        assert seen["estimate"]["cashAfter"] < 0 and seen["most"] == 900
        service.submit(order("k"))
        world.day(MON, {A: 10.0})
        service.advance()
        assert last(service)["why"]["code"] == "cash_available"  # the session says the same


@pytest.mark.parametrize(("quantity", "limit", "texts"), [
    (100_000, None, ["超过单笔金额上限：这笔 1,000,800 元，上限 200,000 元", "现金不够：这笔要 1,001,2", "超过一只股票占净值的上限：成交后占 100.08%，上限 10%", "超过一个行业占净值的上限：成交后占 100.08%，上限 30%"]),
    (10_000, None, ["超过一只股票占净值的上限：成交后占 10.01%，上限 10%"]),  # 10.008%, and never "10%, the limit is 10%"
    (10_000, 10.9, ["超过一只股票占净值的上限：按限价计，成交后占 10.9%，上限 10%"]), (100, 12.0, [f"限价超出当天的涨跌停范围：按 {FRI} 的收盘价算是 9.00 至 11.00 元"])])
def test_a_refusal_says_by_how_much_and_what_would_pass(world, service, quantity, limit, texts):
    seen = service.preview(A, "BUY", quantity, limit)
    said = [why["text"] for why in seen["refusals"]]  # one by one: the page gives each a line
    assert len(said) == len(texts) and all(text.startswith(start) for text, start in zip(said, texts))
    most = seen["most"]
    assert (most is None) == (limit == 12.0)  # fewer shares are no cure for a wrong price
    if most:
        assert most % 100 == 0 and service.preview(A, "BUY", most, limit)["refusals"] == [] != service.preview(A, "BUY", most + 100, limit)["refusals"]


@pytest.mark.parametrize(("side", "limit", "said"), [
    ("BUY", 9.5, "估计成交价 10.008 元高于限价 9.50 元，按这个价不会成交"), ("SELL", 10.5, "估计成交价 9.992 元低于限价 10.50 元，按这个价不会成交"),
    ("BUY", 10.01, None), ("SELL", 9.99, None), ("BUY", None, None)])
def test_a_limit_away_from_the_market_says_on_which_side_the_price_is(world, side, limit, said):
    """"The estimated price does not reach the limit" was read the wrong way round."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        expected = [{"code": "limit_not_reached", "text": said}] if said else []
        seen = service.preview(A, side, 1_000, limit)
        assert (seen["sendable"], seen["refusals"], seen["most"]) == (True, expected, None)
        assert seen["estimate"]["price"] == pytest.approx(10.0 * (1.0008 if side == "BUY" else 0.9992))  # what the market asks, not the limit
        service.submit(order("k", A, side, limit=limit))
        assert last(service)["expected"] == expected  # the same of the order that waits
        assert service.preview(B, "BUY", 100)["estimate"]["others"] == (0 if said else 1)  # it takes no cash at that price
        world.day(TUE, {A: 10.0, B: 20.0})
        world.snapshot(TUE, {A: 10.0, B: 20.0})
        service.advance()
        done = last(service)
        assert (done["state"], done["why"]) == (("not_filled", {"code": "limit_not_reached", "text": said and (
            "那天的成交价高于限价，没有买到" if side == "BUY" else "那天的成交价低于限价，没有卖出")}) if said else ("filled", None))


def test_a_limit_away_from_the_market_stands_beside_what_refuses_the_order(world, service):
    """贵州茅台 with a limit of 1,500 at an estimate of 1,527.97 named only what else was wrong."""
    seen = service.preview(A, "BUY", 12_000, 9.5)
    assert [why["code"] for why in seen["refusals"]] == ["single_name_weight", "limit_not_reached"]
    assert seen["most"] == 10_500  # 9.9% of the net value at the limit; the price beyond the limit is no matter of size


def test_an_amount_counted_at_the_limit_says_so_beside_the_one_at_the_estimated_price(world):
    """"This one is CNY 420,000" stood beside an estimated amount of 458,391.42."""
    limits = RiskLimits(max_participation=1.0, max_order_notional=100_000.0)
    with world.service(risk_limits=limits) as service:
        said = lambda limit: [why["text"] for why in service.preview(A, "BUY", 10_500, limit)["refusals"] if why["code"] == "order_notional"]
        assert said(9.6) == ["超过单笔金额上限：这笔按限价计 100,800 元，上限 100,000 元"]
        assert said(None) == ["超过单笔金额上限：这笔 105,084 元，上限 100,000 元"]
        cash = lambda limit: [why["text"] for why in service.preview(A, "BUY", 100_000, limit)["refusals"] if why["code"] == "cash_available"]
        assert cash(10.9) == ["现金不够：这笔按限价计要 1,090,000 元，现金有 1,000,000 元"]
    with PaperOrderService(world.root / "small", market_source=world.market(), initial_cash=10_012.0, risk_limits=RiskLimits(
            max_participation=1.0, max_single_name_weight=5.0, max_industry_weight=5.0, max_daily_turnover=5.0)) as service:
        (why,) = service.preview(A, "BUY", 1_000, 10.01)["refusals"]  # with the costs it takes more than its limit price does
        assert re.fullmatch(r"现金不够：这笔要 10,013\.\d+ 元，现金有 10,012 元", why["text"]), why


def test_the_estimate_never_reads_like_the_limit_it_misses() -> None:
    (why,) = short_of_limit("BUY", 12.51 * 1.0008, 12.52)
    assert why["text"] == "估计成交价 12.52001 元高于限价 12.52 元，按这个价不会成交"
    assert short_of_limit("BUY", 1_527.97, 1_500)[0]["text"].startswith("估计成交价 1,527.970 元高于限价 1,500 元")
    assert short_of_limit("BUY", 12.52, 12.52) == short_of_limit("SELL", 12.52, 12.52) == []


def test_the_cash_is_counted_with_what_the_other_waiting_orders_take(world, service):
    alone = service.preview(A, "BUY", 1_000)["estimate"]
    assert (alone["others"], alone["cashAfterAll"]) == (0, alone["cashAfter"])
    service.submit(order("b", B, quantity=1_000))
    service.submit(order("never", quantity=100, limit=1.0))  # outside its band: it takes nothing
    seen = service.preview(A, "BUY", 1_000)["estimate"]
    b = service.preview(B, "BUY", 1_000)["estimate"]
    assert (seen["others"], seen["cashAfter"]) == (1, alone["cashAfter"]) and seen["cashAfterAll"] == pytest.approx(alone["cashAfter"] + b["cash"])
    world.clock = f"{MON} 09:16"  # the day after counts too: its cash is spoken for as well
    service.submit(order("c", B, quantity=1_000))
    assert service.preview(A, "BUY", 1_000)["estimate"]["others"] == 2


def test_a_sale_that_waits_for_a_purchase_and_for_new_shares_names_both(world):
    """1,000 held, 500 bought for Tuesday, 4 for 10 announced for that day: 2,000 on Wednesday need both, 1,500 only the purchase."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        world.tables(made=MON, folder="pit_new", records={(A, TUE): (0.0, 0.0, 0.4)})
        service.submit(order("more", quantity=500))
        world.clock = f"{TUE} 10:00"
        said = {n: service.preview(A, "SELL", n)["refusals"] for n in (1_500, 1_900)}
        assert said[1_500] == [{"code": "not_settled", "text": f"现在只持有 1,000 股，等 {TUE} 的买入（500 股）入账后才够卖"}]
        assert said[1_900] == [{"code": "not_settled", "text": f"现在只持有 1,000 股，等 {TUE} 的买入（500 股）和公告的新股都入账后才够卖"}]


def test_what_would_pass_also_fills(world, service):
    """2,050 shares traded that day: 2,000 would be accepted, but only a tenth of the day's volume is ever filled."""
    world.day(MON, {A: 10.0}, volume={A: 2_050.0})
    world.clock = f"{MON} 20:00"
    seen = service.preview(A, "BUY", 5_000)
    assert (seen["most"], service.preview(A, "BUY", seen["most"])["estimate"]["quantity"]) == (200, 200)


def _no_rows(path: Path) -> None:
    pd.read_parquet(path).iloc[:0].to_parquet(path)


def _all_text(path: Path) -> None:
    pd.read_parquet(path).astype(str).to_parquet(path)


@pytest.mark.parametrize("broken", ["trading_calendar.parquet", "delisting_fresh/delisting_intervals.parquet", "panel"])
@pytest.mark.parametrize("damage", [Path.unlink, lambda path: path.write_bytes(b"cut off"), _no_rows, _all_text], ids=["missing", "cut off", "no rows", "all text"])
def test_the_waiting_orders_stay_on_the_page_while_a_table_cannot_be_read(world, broken, damage):
    """One table cut off took the whole list away, with the buttons that take an order back."""
    with _holding(world) as service:
        world.clock = f"{MON} 20:00"
        service.submit(order("sell", side="SELL"))
        assert last(service)["expected"] == []
    damage(world.root / PANEL if broken == "panel" else world.pit / broken)
    with world.service() as service:
        waiting = last(service)
        assert (waiting["state"], waiting["cancellable"]) == ("waiting", True) and waiting["expected"] in (None, [])
        if damage is not Path.unlink and (broken == "panel" or damage not in (_no_rows, _all_text)):
            assert waiting["expected"] is None  # nobody knows, which is not "nothing against it"
        service.cancel("sell", "web")
        assert last(service)["state"] == "cancelled"


def test_what_cannot_be_said_is_logged_once_each(world, service, monkeypatch, caplog):
    for key, symbol in (("a", A), ("b", B)):
        service.submit(order(key, symbol, quantity=100))
    def broken(request, session):
        raise ValueError(f"no table for {request.symbol}")
    monkeypatch.setattr(service, "_judge", broken)
    for _ in range(3):
        assert [row["expected"] for row in service.submissions()] == [None, None]
    assert len([record for record in caplog.records if "cannot be said" in record.message]) == 2


def test_a_limit_price_has_two_decimals(world, service):
    with pytest.raises(SubmissionRejected) as said:
        service.submit(order("k", quantity=100, limit=10.0085))
    assert said.value.reason == "limit_tick" and service.preview(A, "BUY", 100, 10.01)["sendable"]


def test_the_estimate_is_judged_by_the_session_it_is_for(world):
    """Yesterday's halt and turnover refused, in the estimate only, an order that then was filled."""
    limits = RiskLimits(max_participation=1.0, max_daily_loss=100.0, max_daily_turnover=0.015)
    with _holding(world, limits=limits) as service:
        world.day(TUE, {A: 9.5, B: 20.0})
        world.snapshot(TUE, {A: 10.0})
        world.clock = f"{MON} 20:00"
        service.submit(order("sell", side="SELL"))
        service.submit(order("halted", B, quantity=100))
        service.advance()
        assert [(row["state"], row["why"] and row["why"]["code"]) for row in service.submissions()[:2]] == [
            ("refused", "daily_loss_halt"), ("filled", None)]
        world.clock = f"{TUE} 20:00"
        assert service.risk_state()["dailyLossHalt"]["active"]
        assert service.preview(B, "BUY", 500)["refusals"] == []
        service.submit(order("next", B, quantity=500))
        world.day(WED, {A: 9.5, B: 20.0})
        service.advance()
        assert last(service)["state"] == "filled"
        service.broker.trigger_kill_switch("drawdown 21% exceeds 20%", scope="PORTFOLIO")
        assert service.preview(B, "BUY", 100)["refusals"][0]["code"] == "kill_switch"  # that one does carry over


def test_a_last_bar_that_prices_nothing_is_said_in_words(world, service):
    world.day(MON, {A: 10.0}, volume={A: float("nan")})
    world.clock = f"{MON} 20:00"
    seen = service.preview(A, "BUY", 100)
    assert (seen["refusals"][0]["code"], seen["estimate"], seen["last"], seen["sendable"]) == ("market_data_invalid", None, None, True)


def test_the_industry_is_the_dated_one_and_a_table_the_owner_names_wins(world, tmp_path):
    limits = RiskLimits(max_participation=1.0, max_industry_weight=0.05, max_single_name_weight=0.04)
    with _holding(world, quantity=3_000, limits=limits) as service:
        said = service.risk_state()["industryLimit"]
        assert (said["mode"], said["mapSymbolCount"], said["asOf"]) == ("measured_with_map", 3, "2025-08-29")
        world.clock = f"{MON} 20:00"
        service.submit(order("other", C, quantity=500))
        service.submit(order("same", B, quantity=1_100))  # the same industry as the 3% held: 5.2% together
        world.day(TUE, {A: 10.0, B: 20.0, C: 50.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert [(row["state"], row["why"] and row["why"]["code"]) for row in service.submissions()[:2]] == [("refused", "industry_weight"), ("filled", None)]
    mine = tmp_path / "mine.csv"
    pd.DataFrame({"symbol": [A], "industry": ["Mine"]}).to_csv(mine, index=False)
    for path, name in ((mine, "Mine"), (tmp_path / "missing.csv", None)):
        with PaperOrderService(tmp_path / path.stem, market_source=world.market(), sector_map_path=path) as service:
            assert service.preview(A, "BUY", 100)["industry"] == name


# -- the page ----------------------------------------------------------------------
@pytest.fixture
def client(world):
    settings = ApiSettings(project_root=world.root, runtime_root=world.root, cache_root=world.root / "cache", jobs_root=world.root / "jobs").ensure()
    app = create_app(settings)
    app.state.services.paper_orders.market_source = world.market()
    yield TestClient(app)
    app.state.services.paper_orders.close()


def test_the_page_sees_what_an_order_would_cost_before_it_is_sent(client, world):
    ask = {"symbol": A, "side": "BUY", "quantity": 1_000}
    seen = client.get("/api/paper/orders/preview", params=ask).json()["data"]
    assert (seen["session"], seen["last"], seen["industry"], seen["refusals"]) == (MON, {"close": 10.0, "date": FRI, "snapshot": False}, "银行", [])
    sent = client.post("/api/paper/orders", json={key: value for key, value in order("k").items() if key != "tradeDate"})
    assert sent.status_code == 200, sent.text
    world.day(MON, {A: 10.0})
    client.post("/api/paper/orders/drain")
    done = client.get("/api/paper/submissions").json()["data"][0]
    # The market did not move: the estimate was the outcome.
    assert {key: seen["estimate"][key] for key in ("price", "notional", "cash")} == pytest.approx({key: done["fill"][key] for key in ("price", "notional", "cash")})
    assert seen["estimate"]["costs"] == pytest.approx(done["fill"]["costs"])
    assert client.get("/api/paper/account").json()["data"]["cash"] == pytest.approx(seen["estimate"]["cashAfter"])


def test_an_order_is_estimated_by_the_newest_close_and_filled_by_the_daily_prices(client, world):
    """From the evening to the next noon the daily prices lack the day that ended, and estimate and price limits were a day old:
    1,526.75 of Thursday beside 1,531.49 of Friday on the stock's own page."""
    ask = lambda **more: client.get("/api/paper/orders/preview", params={"symbol": A, "side": "BUY", "quantity": 1_000} | more).json()["data"]
    world.clock = f"{MON} 20:00"
    world.snapshot(THU, {A: 10.0})  # older than the last bar, and of the same day: the daily prices go first
    world.snapshot(FRI, {A: 10.0})
    assert (ask()["session"], ask()["last"]) == (TUE, {"close": 10.0, "date": FRI, "snapshot": False})
    world.snapshot(MON, {A: 10.0}, close=10.4)
    seen = ask(limitPrice=11.3)  # by Friday's close no limit above 11 is allowed
    assert (seen["last"], seen["refusals"], seen["estimate"]["price"]) == ({"close": 10.4, "date": MON, "snapshot": True}, [], pytest.approx(10.4 * 1.0008))
    assert ask(limitPrice=9.2)["refusals"][0] == {"code": "limit_outside_band", "text": f"限价超出当天的涨跌停范围：按 {MON} 的收盘价算是 9.36 至 11.44 元"}

    sent = client.post("/api/paper/orders", json={key: value for key, value in order("k", limit=11.3).items() if key != "tradeDate"})
    assert sent.status_code == 200, sent.text
    world.clock = f"{TUE} 20:00"
    world.snapshot(TUE, {A: 10.4}, close=12.0)  # the close of the order's own session: over 11.3, and nothing of that order hears of it
    waits = client.get("/api/paper/submissions").json()["data"][0]
    assert (waits["state"], waits["expected"]) == ("waiting", [])
    assert ask()["last"] == {"close": 12.0, "date": TUE, "snapshot": True}  # the next order's session is Wednesday
    world.day(MON, {A: 10.4})
    world.day(TUE, {A: 10.6})
    client.post("/api/paper/orders/drain")
    done = client.get("/api/paper/submissions").json()["data"][0]
    assert (done["state"], done["fill"]["price"]) == ("filled", pytest.approx(10.6 * 1.0008))


@pytest.mark.parametrize("monday", [10.0, None])
def test_the_close_before_a_fill_comes_from_the_daily_prices_where_the_snapshot_has_another(world, service, monday):
    """By the snapshot of Monday, 10.4, a limit of 11.3 lies within the price limits of Tuesday. The daily prices have 10 for
    Monday, or no trade at all and 10 for Friday, and by them it does not: the session itself goes by them."""
    world.clock = f"{MON} 20:00"
    world.snapshot(MON, {A: 10.0}, close=10.4)
    service.submit(order("k", limit=11.3))
    assert last(service)["expected"] == []
    world.day(MON, {B: 20.0} | ({A: monday} if monday else {}))
    world.day(TUE, {A: 10.6, B: 20.0})
    world.clock = f"{WED} 12:30"
    service.advance()
    assert (last(service)["state"], last(service)["why"]["code"]) == ("refused", "limit_outside_band")


@pytest.mark.parametrize("spoilt", ["halted", "without a trade", "damaged", "not published"])
def test_a_snapshot_that_says_nothing_of_a_stock_leaves_the_estimate_at_its_last_bar(world, service, spoilt):
    world.clock = f"{MON} 20:00"
    world.snapshot(MON, {B if spoilt == "halted" else A: 10.0}, close=10.4, volume=0.0 if spoilt == "without a trade" else 1e6)
    if spoilt == "damaged":
        (world.root / SNAPSHOTS / MON / "daily_bars.parquet").write_bytes(b"not the table of the manifest")
    if spoilt == "not published":
        (world.root / SNAPSHOTS / MON / "manifest.json").unlink()
    assert service.preview(A, "BUY", 100)["last"] == {"close": 10.0, "date": FRI, "snapshot": False}


def test_the_newest_close_brings_its_volume_and_st_state_and_values_no_holding(world):
    with _holding(world) as service:
        world.clock = f"{TUE} 20:00"
        before = service.account()
        world.snapshot(TUE, {A: 10.0}, close=12.0, volume=5_000.0, warned=True)
        after = service.account()
        assert (after["nav"], after["holdings"][0]["price"]) == (before["nav"], 10.0) and before["nav"] < CASH
        assert service.preview(A, "SELL", 1_000)["estimate"]["quantity"] == 500  # a tenth of what traded on Tuesday
        assert service.preview(A, "BUY", 100)["refusals"][0]["code"] == "st_buy"


def test_a_waiting_order_names_the_day_of_its_result_until_it_is_worked_off(world, service):
    service.submit(order("k"))
    assert (service.account()["progress"]["nextSession"], service.account()["progress"]["resultOn"]) == (MON, TUE)
    assert (last(service)["session"], last(service)["sessionOver"], last(service)["resultOn"]) == (MON, False, TUE)
    world.clock = f"{MON} 15:01"
    assert (last(service)["cancellable"], last(service)["sessionOver"], last(service)["resultOn"]) == (False, True, TUE)  # still waits for it
    world.clock = f"{TUE} 12:30"
    world.day(MON, {A: 10.0})
    service.advance()
    assert (last(service)["state"], last(service)["resultOn"]) == ("filled", None)  # nothing left to wait for


def test_an_order_for_the_last_day_of_the_year_has_its_result_on_new_years_day(world, service):
    """No session, and the price update runs all the same; the next session is 2027-01-04."""
    for day in (MON, TUE, WED):
        world.day(day, {A: 10.0})
    world.tables(made=WED)
    world.clock = f"{WED} 20:00"
    service.submit(order("k", tradeDate="2026-12-31"))
    progress = service.account()["progress"]
    assert (progress["nextSession"], progress["resultOn"], last(service)["resultOn"]) == ("2026-12-31", "2027-01-01", "2027-01-01")


@pytest.mark.parametrize("inside", [True, False])
def test_the_page_can_write_out_a_command_that_runs_as_it_stands(client, world, monkeypatch, inside):
    python = sys.executable
    if inside:  # the repository's own environment, in a folder with a blank in its name
        (world.root / "my venv").mkdir()
        (world.root / "my venv/python3").symlink_to(python)
        monkeypatch.setattr(sys, "executable", str(world.root / "my venv/python3"))
    shell = client.get("/api/paper/account").json()["data"]["shell"]
    assert shell == shell_prefix(world.root)
    assert (str(world.root) in shell.split(" && ")[1]) is False  # relative to the folder it has just gone to
    said = subprocess.run(["bash", "-c", f"{shell} -c 'import os; print(os.getcwd())'"], cwd="/", capture_output=True, text=True, check=True)
    assert Path(said.stdout.strip()) == world.root.resolve()


@pytest.mark.parametrize(("ask", "code"), [
    ({"symbol": "688001.SH"}, "not_in_panel"), ({"quantity": 150}, "invalid_lot"), ({"quantity": 30_000}, "order_notional,single_name_weight,industry_weight"),
    ({"side": "SELL"}, "more_than_held"), ({"symbol": NEW}, "industry_unmeasured"), ({"limitPrice": 20.0}, "limit_outside_band"),
])
def test_the_estimate_names_what_would_refuse_the_order(client, ask, code):
    seen = client.get("/api/paper/orders/preview", params={"symbol": A, "side": "BUY", "quantity": 1_000} | ask).json()["data"]
    assert ",".join(reason["code"] for reason in seen["refusals"]) == code


def test_reasons_are_english_for_an_english_page(client):
    refused = client.post("/api/paper/orders", json=order("k", symbol="688001.SH"), headers={"Accept-Language": "en"})
    assert refused.status_code == 422 and not re.search("[\u4e00-\u9fff]", refused.text)
    assert refused.json()["detail"] == "not_in_panel: Stocks of the STAR board (688…) cannot be ordered yet: their daily prices have not been accepted"
    short = client.post("/api/paper/orders", json=order("s", side="SELL"), headers={"Accept-Language": "en"}).json()["detail"]
    assert short.startswith("more_than_held: Nothing to sell on that day: you do not hold this stock")
    seen = client.get("/api/paper/orders/preview", params={"symbol": A, "quantity": 30_000}, headers={"Accept-Language": "en"}).json()["data"]
    assert len(seen["refusals"]) == 3 and all(re.fullmatch("[A-Z][^\u4e00-\u9fff]+", why["text"]) for why in seen["refusals"])
