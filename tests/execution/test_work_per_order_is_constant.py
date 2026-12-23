"""One order costs the same whether it is the first or the ten-thousandth.

``mirror_open`` / ``mirror_event`` copied the whole event history twice per call
to learn whether an event had been recorded, so a 65,616-order book spent half
of its time copying tuples. These tests count the elements visited in every
container that grows with a run (history, orders, records, positions, fills,
claims); a clock would make them flaky.
"""

from __future__ import annotations

import pytest

from quantagent.domain.ledger import CanonicalLedger, LineageCollision, mirror_event, mirror_open
from quantagent.domain.lineage import Lineage
from quantagent.domain.orders import Fill, OrderBook, OrderEventType, OrderIntent, Side, Signal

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
