"""One order costs the same whether it is the first or the ten-thousandth.

``mirror_open`` / ``mirror_event`` copied the whole event history twice per call
to learn whether an event had been recorded, so a 65,616-order book spent half
of its time copying tuples; the full-liquidation proof walked every symbol ever
held to look at one. These tests count the elements visited in every
container that grows with a run (history, orders, records, positions, fills,
claims); a clock would make them flaky.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from quantagent.domain.ledger import CanonicalLedger, LineageCollision, mirror_event, mirror_open
from quantagent.domain.lineage import Lineage
from quantagent.domain.orders import Fill, OrderBook, OrderEventType, OrderIntent, Side, Signal
from quantagent.execution.broker_base import BrokerBase, Order, OrderSide, OrderStatus, OrderType, Position
from quantagent.execution.order_manager import OrderManager
from quantagent.execution.virtual_broker import VirtualBroker

RUN = Lineage(strategy_version_id="sv_work", run_id="run_work")
SESSION = "2024-03-04"


class Visits:
    """Counts the elements any whole-container read hands out."""

    def __init__(self) -> None:
        self.count = 0

    def watch(self, container):
        visits = self

        def counted(iterable):
            for item in iterable:
                visits.count += 1
                yield item

        if isinstance(container, list):
            class Watched(list):
                def __iter__(self):
                    return counted(super().__iter__())

                def copy(self):
                    visits.count += len(self)
                    return super().copy()
        else:
            class Watched(dict):
                def __iter__(self):
                    return counted(super().__iter__())

                def keys(self):
                    return list(counted(super().keys()))

                def values(self):
                    return list(counted(super().values()))

                def items(self):
                    return list(counted(super().items()))

        return Watched(container)


def _intent(number: int, side: Side = Side.BUY) -> OrderIntent:
    signal = Signal.create(symbol=f"{600000 + number}.SH", trade_date=SESSION, score=0.0, lineage=RUN)
    return OrderIntent.create(symbol=signal.symbol, side=side, quantity=1_000, trade_date=SESSION,
                              lineage=signal.lineage, reference_price=10.0)


def _full_lifecycle(book: OrderBook, ledger: CanonicalLedger, number: int) -> None:
    order = mirror_open(book, ledger, _intent(number), trade_date=SESSION)
    for step in (OrderEventType.RISK_APPROVED, OrderEventType.SUBMITTED, OrderEventType.ACCEPTED):
        mirror_event(book, ledger, order.order_id, step, trade_date=SESSION)
    fill = Fill(execution_id=f"ex_{number}", order_id=order.order_id, symbol=order.symbol, side=order.side,
                quantity=1_000, price=10.0, reference_price=10.0, commission=5.0,
                lineage=order.lineage.derive(execution_id=f"ex_{number}"))
    mirror_event(book, ledger, order.order_id, OrderEventType.FILL, trade_date=SESSION, fill=fill)
    # A re-delivered execution must still leave no trace, at the same price.
    mirror_event(book, ledger, order.order_id, OrderEventType.FILL, trade_date=SESSION, fill=fill)


def test_ledger_writes_do_not_read_the_history():
    book, ledger, visits = OrderBook(), CanonicalLedger(), Visits()
    book._events = visits.watch(book._events)
    book._orders = visits.watch(book._orders)
    ledger._records = visits.watch(ledger._records)

    per_order = []
    for number in range(120):
        before = visits.count
        _full_lifecycle(book, ledger, number)
        per_order.append(visits.count - before)

    assert len(book.events()) == len(ledger) == 5 * 120, "every event once, the duplicate fills not at all"
    assert max(per_order) == min(per_order) == 0, f"visits per order grew: {per_order[:3]} ... {per_order[-3:]}"
    assert tuple(record.event for record in ledger.read()) == book.events()
    assert ledger.verify()["valid"]


def test_the_count_still_refuses_a_second_opening():
    """The count is what detects DEF-014; it must fire deep into a history too."""
    book, ledger = OrderBook(), CanonicalLedger()
    for number in range(30):
        _full_lifecycle(book, ledger, number)
    head = ledger.head_hash
    with pytest.raises(LineageCollision):
        mirror_open(book, ledger, _intent(7), trade_date=SESSION)
    assert ledger.head_hash == head
    assert len(ledger) == len(book.events()) == 150


class _ListOnlyBroker(BrokerBase):
    """A venue that can only list its positions (the QMT and paper shape)."""

    def __init__(self, inner: VirtualBroker) -> None:
        self.inner = inner

    def submit(self, order): return self.inner.submit(order)
    def cancel(self, client_order_id): return self.inner.cancel(client_order_id)
    def query_order(self, client_order_id): return self.inner.query_order(client_order_id)
    def query_positions(self): return self.inner.query_positions()
    def query_account_value(self): return self.inner.query_account_value()
    def on_trade(self, callback): self.inner.on_trade(callback)


def _sell(symbol: str, quantity: int, number: int) -> Order:
    return Order(client_order_id=f"c{number}", symbol=symbol, side=OrderSide.SELL, quantity=quantity,
                 order_type=OrderType.LIMIT, price=10.0, signal_id=f"s{number}",
                 timestamp="2024-03-04T10:00:00+08:00")


def _held(tmp_path, names: int) -> VirtualBroker:
    broker = VirtualBroker(audit_log_dir=tmp_path)
    broker.ledger.positions = {
        f"{600000 + n}.SH": Position(f"{600000 + n}.SH", 250, 0, 10.0) for n in range(names)
    }
    broker.set_market_state([{"symbol": s, "volume": 1e9, "trade_date": SESSION} for s in broker.ledger.positions])
    return broker


def test_simulated_order_work_does_not_grow_with_the_run(tmp_path):
    """Whole submit path (claims, risk, ledger, venue), full liquidations of a 400-name account."""
    broker, visits = _held(tmp_path, 400), Visits()
    manager = OrderManager(broker=broker, lineage=RUN)
    for owner, name in ((manager.book, "_events"), (manager.book, "_orders"), (manager.canonical, "_records"),
                        (manager.claims, "_claims"), (manager, "_wire"), (manager, "_client_order_ids"),
                        (manager, "counts_today"), (broker, "orders"), (broker, "market_state"),
                        (broker.ledger, "positions"), (broker.ledger, "fills")):
        setattr(owner, name, visits.watch(getattr(owner, name)))

    per_order = []
    for number, symbol in enumerate(tuple(broker.ledger.positions)):
        before = visits.count
        state = manager.submit_orders([_sell(symbol, 250, number)])[0]
        per_order.append(visits.count - before)
        assert state.status is OrderStatus.FILLED

    # The first order of a session seeds the per-symbol counters from the book.
    assert max(per_order[1:]) == min(per_order[1:]) == 0, f"visits per order grew: {per_order[:4]} ... {per_order[-3:]}"


@pytest.mark.parametrize("wrap", [lambda broker: broker, _ListOnlyBroker], ids=["lookup", "list_only"])
@pytest.mark.parametrize("available, frozen, quantity, proven", [
    (250, 0, 250, True), (37, 0, 37, True),
    (250, 0, 150, False),      # partial odd lot
    (250, 100, 250, False),    # T+1 shares remain
    (0, 0, 0, False), (0, 250, 250, False),
])
def test_full_liquidation_proof_is_the_same_for_both_broker_shapes(tmp_path, wrap, available, frozen, quantity, proven):
    broker = _held(tmp_path, 5)
    broker.ledger.positions["600003.SH"] = Position("600003.SH", available, frozen, 10.0)
    manager = OrderManager(broker=wrap(broker), lineage=RUN)
    assert manager._is_proven_full_liquidation("600003.SH", quantity) is proven
    assert manager._is_proven_full_liquidation("000001.SZ", 250) is False, "never held"


def test_a_broker_that_reports_positions_its_own_way_is_asked_for_that_report(tmp_path):
    """Its ledger alone would prove 250 free shares; the venue it speaks for holds 100 of them back."""
    class Venue(VirtualBroker):
        def query_positions(self):
            return [replace(p, available_shares=150, frozen_shares=100) for p in super().query_positions()]

    class Away(VirtualBroker):
        def query_positions(self):
            raise ConnectionError("venue away")

    for kind in (Venue, Away):
        broker = _held(tmp_path / kind.__name__, 2)
        broker.__class__ = kind
        assert OrderManager(broker=broker, lineage=RUN)._is_proven_full_liquidation("600000.SH", 250) is False


def test_full_liquidation_proof_fails_closed(tmp_path, monkeypatch):
    broker = _held(tmp_path, 2)
    manager = OrderManager(broker=broker, lineage=RUN)
    # An entry filed under another symbol proves nothing about this one.
    broker.ledger.positions["600001.SH"] = Position("600000.SH", 250, 0, 10.0)
    assert manager._is_proven_full_liquidation("600001.SH", 250) is False

    def broken(symbol):
        raise ConnectionError("venue away")

    monkeypatch.setattr(broker, "query_position", broken)
    assert manager._is_proven_full_liquidation("600000.SH", 250) is False
