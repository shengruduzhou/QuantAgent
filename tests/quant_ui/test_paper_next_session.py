"""An order entered on the page waits for the next session and fills, or ends, at that day's raw close.

The market here is a small runtime on disk: a calendar, a panel that grows by a day at a time, factor and dividend
tables, closing snapshots and a dated industry table. The clock is set by the test."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantagent.data.ashare.session_gaps import delisting_execution_rows
from quantagent.domain.ledger import CanonicalLedger, LedgerWriteUnavailable
from quantagent.paper.risk import RiskLimits
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.services.market_day import INDUSTRY, PANEL, SNAPSHOTS
from services.quant_api.services.paper_market import PaperMarket
from services.quant_api.services.paper_orders import PaperOrderService, SubmissionRejected
from services.quant_api.services.paper_reasons import REASONS, reason_of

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

    def snapshot(self, day: str, previous: dict[str, float], close: float = 99.0) -> None:
        folder = self.root / SNAPSHOTS / day
        folder.mkdir(parents=True)
        pd.DataFrame({"symbol": list(previous), "close": close}).to_parquet(folder / "daily_bars.parquet")
        pd.DataFrame({"symbol": list(previous), "prev_close": list(previous.values())}).to_parquet(folder / "security_evidence.parquet")
        files = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in folder.glob("*.parquet")}
        (folder / "manifest.json").write_text(json.dumps({"files": files}))

    def delisted(self, days: dict[str, str], periods: dict[str, str] = {}) -> None:
        """The exchanges' dated list, and the first day of a delisting period where the company gave notice of one."""
        (self.pit / "delisting_fresh").mkdir(exist_ok=True)
        (self.pit / "_st_announcements").mkdir(exist_ok=True)
        pd.DataFrame({"symbol": list(days), "effective_start": list(days.values())}).to_parquet(self.pit / "delisting_fresh/delisting_intervals.parquet")
        pd.DataFrame([(symbol, "DELIST_PERIOD", pd.Timestamp(day), pd.Timestamp(day), f"n{symbol}", "关于公司股票进入退市整理期交易的公告")
                      for symbol, day in ({C: THU} | periods).items()],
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
    assert account["progress"]["blocked"] == {"session": TUE, "symbols": [A]}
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
    (order("k", side="SELL"), {}, "refused", "not_settled"),
])
def test_every_other_ending_has_its_reason_in_words(world, service, sent, day, state, code):
    service.submit(sent)
    world.day(MON, day.pop("closes", {A: 10.0, NEW: 5.0}) | {B: 20.0}, **day)
    service.advance()
    done = last(service)
    assert (done["state"], done["why"] and done["why"]["code"]) == (state, code)
    if code:
        assert done["why"]["text"] == "；".join(REASONS[part] for part in code.split(","))
    assert done["filledQuantity"] == {"filled": 1_000, "partly_filled": 400}.get(state, 0)
    world.day(TUE, {A: 10.0, B: 20.0, NEW: 5.0})  # what did not fill on its session never fills
    world.tables(made=WED, folder="pit_later")
    service.advance()
    assert last(service) == done and service.pending() == []


def test_every_check_of_the_risk_engine_has_words():
    source = (Path(__file__).parents[2] / "src/quantagent/paper/risk.py").read_text(encoding="utf-8")
    checks = source[source.index("def check_order"):source.index("# -- portfolio")]
    names = set(re.findall(r'RiskCheck\(\s*"([a-z_]+)"', checks)) - {"model_approved", "dataset_approved"}  # no web order has them
    assert len(names) >= 15 and names <= REASONS.keys()
    assert reason_of("something new") == {"code": "something new", "text": "something new"}


def test_what_no_price_can_change_is_refused_at_once(world, service):
    for sent, reason in ((order("a", symbol="688001.SH"), "not_in_panel"), (order("b", quantity=150), "invalid_lot"),
                         (order("c", side="SELL", quantity=150), "invalid_lot")):
        with pytest.raises(SubmissionRejected) as refused:
            service.submit(sent)
        assert refused.value.reason == reason
    assert service.submissions() == []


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
        for path in ("account", "submissions"):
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


@pytest.mark.parametrize(("factor", "record", "close", "shares", "cash"), [
    (1.25, (2.0, 0.0, 0.0), 8.0, 1_000, 2_000),           # a dividend of 2 a share
    (1.4, (0.0, 0.0, 0.4), 10 / 1.4, 1_400, 0),           # 转增 4 for 10
    (1.5 / 0.95, (0.5, 0.2, 0.3), 9.5 / 1.5, 1_500, 500),  # all of it at once
    (1.0478, (0.0, 0.0, 1.2), 10 / 1.0478, 1_000, 10_000 - 10_000 / 1.0478),  # a restructuring: the new shares go to creditors
    (1.25, None, 8.0, 1_000, 2_000),                       # a step nobody announced here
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


@pytest.mark.parametrize("record", [(2.0, 0.0, 0.0), (0.0, 0.0, 0.25), (0.0, 0.0, 0.0013)])  # the last leaves a fraction: value in cash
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
        assert stopped["progress"]["blocked"] == {"session": TUE, "symbols": [A]}
        assert (stopped["nav"], stopped["holdings"]) == (before["nav"], before["holdings"])
        assert last(service)["state"] == "waiting" and not service.risk_state()["killSwitch"]["active"]
        world.snapshot(TUE, {A: 8.0, B: 20.0})
        service.advance()
        assert service.account()["progress"]["blocked"] is None and last(service)["state"] == "filled"
        assert service.account()["cash"] == pytest.approx(before["cash"] + 2_000 + last(service)["fill"]["cash"])


def test_new_shares_that_no_lot_can_hold_whole_are_booked_at_their_value(world):
    """Two lots of 700 and 100 with 3 new for 7 held: 42.86 shares on the second lot cannot be booked."""
    with _holding(world, quantity=700) as service:
        world.clock = f"{MON} 20:00"
        service.submit(order("more", quantity=100))
        world.day(TUE, {A: 10.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        before, ratio = service.account(), 3 / 7
        world.tables(made=TUE, folder="pit_new", records={(A, WED): (0.0, 0.0, ratio)})
        world.snapshot(WED, {A: 7.0})
        world.day(WED, {A: 7.0})
        service.advance()
        after = service.account()
        assert after["positions"] == {A: 800} and after["nav"] == pytest.approx(before["nav"])


def test_the_first_complete_table_that_covers_the_day_counts_and_pit_comes_first(world):
    world.tables(made=WED, folder="pit_a", factors={(A, FRI): 2.0})
    market = world.market()
    assert market.credit(A, THU, before="2026-12-23", previous_close=10.0) == (0.0, 0.0)  # pit covers Thursday
    assert market.credit(A, FRI, before=THU, previous_close=10.0) == (5.0, 0.0)             # and not Friday, the day it was made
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
    world.delisted({A: TUE}, periods={A: THU})
    with _holding(world) as service:
        before = service.account()
        _through(world, service, [TUE])
        during = service.account()  # on the day itself: at the carried close
        assert (during["nav"], during["writtenOff"]) == (before["nav"], [])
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
        assert after["writtenOff"] == [{"symbol": A, "name": "甲银行", "session": WED, "delistedOn": TUE, "shares": 1_000, "close": 10.0}]
        assert after["positions"] == {B: 100} and last(service)["state"] == "filled"
        assert after["cash"] == pytest.approx(before["cash"] + last(service)["fill"]["cash"])  # at nothing
        assert after["realisedPnl"] == pytest.approx(-10_013.20016) and after["identityResidual"] == pytest.approx(0, abs=1e-6)
        assert service.broker.portfolio.realised_pnl == pytest.approx(after["realisedPnl"])
        assert after["riskState"]["sessionStartEquity"] == pytest.approx(before["nav"])  # the loss counts in that day's limit
    with world.service() as service:
        again = service.account()
        assert all(again[part] == after[part] for part in ("cash", "nav", "positions", "writtenOff", "realisedPnl"))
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
        assert after["progress"]["blocked"] is None and after["progress"]["closedSession"] == WED and after["writtenOff"] == []
        held = next(row for row in after["holdings"] if row["symbol"] == A)
        assert held | {"price": 10.0, "priceDate": MON, "delisted": TUE if dated else None, "value": 10_000.0} == held
        assert last(service)["state"] == "filled" and after["nav"] == pytest.approx(before["nav"], abs=10)


def test_an_interruption_after_a_write_off_does_not_repeat_it(world, monkeypatch):
    world.delisted({A: TUE}, periods={A: THU})
    with _holding(world) as service:
        _through(world, service, [TUE])
        monkeypatch.setattr(service.broker, "close_session", lambda session: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            _through(world, service, [WED])
    with world.service() as service:
        service.advance()
        account = service.account()
        assert len(account["writtenOff"]) == 1 and account["nav"] == account["cash"]


def test_a_stock_that_trades_again_after_its_date_is_not_a_delisted_one(world):
    world.delisted({A: FRI}, periods={A: THU})
    with _holding(world) as service:
        world.day(TUE, {A: 10.0})
        world.snapshot(TUE, {A: 10.0})
        service.advance()
        assert service.account()["positions"] == {A: 1_000} and service.account()["holdings"][0]["delisted"] is None


# -- the limits -------------------------------------------------------------------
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
    assert (seen["session"], seen["last"], seen["industry"], seen["refusals"]) == (MON, {"close": 10.0, "date": FRI}, "银行", [])
    sent = client.post("/api/paper/orders", json={key: value for key, value in order("k").items() if key != "tradeDate"})
    assert sent.status_code == 200, sent.text
    world.day(MON, {A: 10.0})
    client.post("/api/paper/orders/drain")
    done = client.get("/api/paper/submissions").json()["data"][0]
    # The market did not move: the estimate was the outcome.
    assert {key: seen["estimate"][key] for key in ("price", "notional", "cash")} == pytest.approx({key: done["fill"][key] for key in ("price", "notional", "cash")})
    assert seen["estimate"]["costs"] == pytest.approx(done["fill"]["costs"])
    assert client.get("/api/paper/account").json()["data"]["cash"] == pytest.approx(seen["estimate"]["cashAfter"])


@pytest.mark.parametrize(("ask", "code"), [
    ({"symbol": "688001.SH"}, "not_in_panel"), ({"quantity": 150}, "invalid_lot"), ({"quantity": 30_000}, "order_notional,single_name_weight,industry_weight"),
    ({"side": "SELL"}, "not_settled"), ({"symbol": NEW}, "industry_unmeasured"), ({"limitPrice": 20.0}, "limit_outside_band"),
])
def test_the_estimate_names_what_would_refuse_the_order(client, ask, code):
    seen = client.get("/api/paper/orders/preview", params={"symbol": A, "side": "BUY", "quantity": 1_000} | ask).json()["data"]
    assert [reason["code"] for reason in seen["refusals"]] == [code]


def test_reasons_are_english_for_an_english_page(client):
    refused = client.post("/api/paper/orders", json=order("k", symbol="688001.SH"), headers={"Accept-Language": "en"})
    assert refused.status_code == 422 and not re.search("[\u4e00-\u9fff]", refused.text)
    seen = client.get("/api/paper/orders/preview", params={"symbol": A, "quantity": 30_000}, headers={"Accept-Language": "en"}).json()["data"]
    assert re.fullmatch("[A-Z][^\u4e00-\u9fff]+; [a-z][^\u4e00-\u9fff]+", seen["refusals"][0]["text"])
