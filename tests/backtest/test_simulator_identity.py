"""The faster simulator returns the same bits as the one it replaced.

Two independent proofs over random books that hold every awkward case (cash
dividends, bonus shares, delisting write-offs, suspensions, price limits, ST
names, partial fills, odd-lot liquidations, both stamp-duty regimes):

* the previous ledger writes and liquidation proof, kept here as a reference,
  must yield the same account *and* the same hash chain;
* the account must equal digests recorded from commit 22efa03, the last one
  before the change, which covers the code the reference does not replace.
"""

from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from quantagent.backtest import ashare_execution_simulator_impl as impl
from quantagent.backtest import strict_v8
from quantagent.backtest.ashare_execution_simulator import AShareExecutionSimulationConfig
from quantagent.domain import idempotency, ledger as ledger_module, orders as orders_module
from quantagent.domain.ledger import LineageCollision
from quantagent.execution import order_manager

FROZEN = datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

#: sha256 of nav, orders, rejects, skips, positions, round trips and corporate
#: actions of ``random_book(seed)`` under 22efa03.
RECORDED = {
    0: "98c2c9582006e14f60bbc4f86449085021f106338e4d9b3fb9eda529510f1644",
    1: "9c66cbf357586fb451de82b17c792a9b32bd9192148087e9b731d00493c2b2e5",
    2: "1565db82d49f37a71011c37523c80fafe01e0307bb5ab2dcbc8cc7e041454a93",
    3: "d8a5ad4b1d208851d3610c75e3eb5e9053877ace9c497485a84377ac3b2b23a5",
    4: "172d8b84980fe9d690f912ad4ee42accc0a2a0203c5c446eba4cb92cdb3044dc",
    5: "b1bdc5b0fab04ad61a8d714aff9ac701c34bc493daf7212f538467bccc5c5962",
}


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return FROZEN.astimezone(tz)


def random_book(seed: int, *, names: int = 26, sessions: int = 70) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signal-dated targets and a raw panel. ``random.Random`` is stable across versions."""
    rng = random.Random(seed)
    days = pd.bdate_range("2023-07-03", periods=sessions)  # crosses the 2023-08-28 stamp-duty cut
    prefixes = ("600", "000", "300", "688")
    symbols = [f"{prefixes[n % 4]}{100 + n}.{'SH' if n % 4 in (0, 3) else 'SZ'}" for n in range(names)]
    last_day = {s: (rng.randrange(20, sessions) if rng.random() < 0.2 else None) for s in symbols}
    rows = []
    for symbol in symbols:
        close = rng.uniform(3, 60)
        depth = rng.choice((8_000, 90_000, 4_000_000, 30_000_000))
        for number, day in enumerate(days):
            if last_day[symbol] is not None and number > last_day[symbol]:
                break
            draw = rng.random()
            cash, ratio = 0.0, 0.0
            if draw < 0.02:
                cash = round(rng.uniform(0.01, 0.8), 3)
            elif draw < 0.035:
                ratio = rng.choice((0.1, 0.3, 0.45, 1.0))
            move = rng.gauss(0, 0.025)
            suspended, up, down = rng.random() < 0.03, rng.random() < 0.04, rng.random() < 0.04
            close = max(0.5, round((close - cash) / (1 + ratio) * (1 + (0 if suspended else move)), 2))
            volume = 0.0 if suspended else float(int(depth * rng.uniform(0.3, 2.0)))
            rows.append({
                "trade_date": day, "symbol": symbol, "open": close, "high": close, "low": close, "close": close,
                "volume": volume, "amount": volume * close, "is_suspended": suspended,
                "is_st": rng.random() < 0.02, "is_limit_up": up and not suspended,
                "is_limit_down": down and not up and not suspended,
                "ca_cash_per_share": cash, "ca_share_ratio": ratio,
                "ca_basis": "dividend" if cash else "bonus" if ratio else "",
                "delisting_writeoff": number == last_day[symbol],
            })
    targets = {}
    for number, day in enumerate(days[:-1]):
        if number and rng.random() > 0.45:
            continue
        # A name must have a bar when the order executes; a holder is written off instead.
        alive = [s for s in symbols if last_day[s] is None or number + 1 < last_day[s]]
        picked = rng.sample(alive, rng.randrange(0, min(12, len(alive))))
        raw = {s: rng.uniform(0.2, 1.0) for s in picked}
        gross = rng.uniform(0.5, 1.0) / (sum(raw.values()) or 1.0)
        targets[day] = {s: raw.get(s, 0.0) * gross for s in symbols}
    return pd.DataFrame.from_dict(targets, orient="index").sort_index(), pd.DataFrame(rows)


def _run(monkeypatch, tmp_path, book, *, reference: bool = False) -> SimpleNamespace:
    seen = SimpleNamespace(manager=None, sim=None)
    with monkeypatch.context() as patch:
        for module in (ledger_module, orders_module, order_manager, idempotency):
            patch.setattr(module, "datetime", _FrozenClock)
        patch.setattr(impl, "id", lambda config: 0xABC, raising=False)  # the run id is an object address

        class Manager(order_manager.OrderManager):
            def __post_init__(self):
                super().__post_init__()
                seen.manager = self

        if reference:
            patch.setattr(order_manager, "mirror_open", _open_by_copying_the_history)
            Manager._is_proven_full_liquidation = _proof_by_walking_every_position
        patch.setattr(impl, "OrderManager", Manager)
        simulate = strict_v8.simulate_ashare_target_weights

        def keep(*args, **kwargs):
            seen.sim = simulate(*args, **kwargs)
            return seen.sim

        patch.setattr(strict_v8, "simulate_ashare_target_weights", keep)
        seen.report = strict_v8.run_strict_backtest_v8(
            *book, config=AShareExecutionSimulationConfig(initial_cash=400_000.0, audit_log_dir=str(tmp_path)))
    return seen


@pytest.fixture(scope="module")
def fast(tmp_path_factory):
    """The six books under the shipped code, each run once."""
    with pytest.MonkeyPatch.context() as patch:
        yield [_run(patch, tmp_path_factory.mktemp("fast"), random_book(seed)) for seed in range(6)]


def _open_by_copying_the_history(book, ledger, intent, *, trade_date=None, parent_order_id=None):
    before = len(book.events())
    order = book.open(intent, parent_order_id=parent_order_id)
    if len(book.events()) == before:
        raise LineageCollision(order.order_id, order.status.value)
    ledger.append(book.history_of(order.order_id)[-1], trade_date=trade_date, intent=intent)
    return order


def _proof_by_walking_every_position(self, symbol, quantity):
    for position in self.broker.query_positions():
        if str(position.symbol) == str(symbol):
            available, frozen = int(position.available_shares), int(position.frozen_shares)
            return available > 0 and available == int(quantity) and frozen == 0
    return False


def _tables(seen) -> dict[str, pd.DataFrame]:
    return {
        "nav": seen.report.nav.rename("nav").to_frame(), "orders": seen.report.trades,
        "failed": seen.report.failed_orders, "skipped": seen.sim.skipped_order_audit,
        "positions": seen.sim.position_history, "round_trips": seen.report.realized_trades,
        "corporate_actions": seen.report.corporate_action_audit,
    }


def _digest(seen) -> str:
    """Every value by ``repr``, which round-trips a float exactly."""
    digest = hashlib.sha256()
    for name, table in _tables(seen).items():
        digest.update(repr((name, list(table.columns))).encode())
        for column in [table.index.to_series()] + [table[c] for c in table.columns]:
            digest.update(repr(column.tolist()).encode())
    return digest.hexdigest()


@pytest.mark.parametrize("seed", range(6))
def test_same_account_and_same_hash_chain_as_the_copying_ledger(monkeypatch, tmp_path, fast, seed):
    fast, reference = fast[seed], _run(monkeypatch, tmp_path, random_book(seed), reference=True)

    for name, table in _tables(reference).items():
        pd.testing.assert_frame_equal(_tables(fast)[name], table, check_exact=True, obj=name)
    assert repr(fast.report.metrics) == repr(reference.report.metrics)
    assert fast.report.risk_events == reference.report.risk_events
    assert fast.manager.book.events() == reference.manager.book.events()
    assert [r.record_hash for r in fast.manager.canonical.read()] == [
        r.record_hash for r in reference.manager.canonical.read()]
    assert len(fast.manager.canonical) > 200
    assert fast.manager.canonical.verify()["valid"]


@pytest.mark.parametrize("seed", sorted(RECORDED))
def test_account_equals_the_one_recorded_before_the_change(fast, seed):
    assert _digest(fast[seed]) == RECORDED[seed]


def test_the_random_books_hold_every_case_they_claim(fast):
    """Without this the identity above could be a statement about easy books."""
    reasons, statuses, bases, sides, odd_liquidations = set(), set(), set(), set(), 0
    for seen in fast:
        orders = seen.report.trades
        reasons |= set(seen.report.failed_orders["last_message"])
        statuses |= set(orders["status"])
        sides |= set(orders["side"])
        bases |= set(seen.report.corporate_action_audit["basis"])
        odd = orders[(orders["side"] == "sell") & (orders["quantity"] % 100 != 0) & (orders["status"] == "filled")]
        odd_liquidations += len(odd)
    assert statuses == {"filled", "partial", "rejected"} and sides == {"buy", "sell"}
    assert {"suspended", "limit_up_no_buy", "limit_down_no_sell", "insufficient_cash"} <= reasons
    assert {"dividend", "bonus", "delisting_writeoff", "dividend_tax"} <= bases
    assert odd_liquidations > 20


def test_round_trip_matching_does_not_rescan_the_fills_per_name():
    """Counts the Series pandas builds: the old code built several per name and per fill."""

    def series_built(names: int) -> int:
        days = pd.bdate_range("2024-01-02", periods=2)
        audit = pd.DataFrame([
            {"symbol": f"{600000 + n}.SH", "trade_date": day, "side": side, "filled_quantity": 100,
             "avg_price": 10.0 + n, "total_cost": 5.0}
            for day, side in zip(days, ("buy", "sell")) for n in range(names)
        ])
        built, real = [], pd.Series.__init__
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pd.Series, "__init__", lambda self, *a, **k: (built.append(1), real(self, *a, **k))[1])
            trades = strict_v8._realized_round_trip_pnl(audit)
        assert len(trades) == names and trades["net_pnl"].eq(-10.0).all()
        return len(built)

    assert series_built(200) == series_built(10)


def test_metrics_accept_the_round_trips_already_matched(fast):
    report, initial = fast[0].report, 400_000.0
    again = strict_v8._compute_metrics(report.nav, report.trades, initial_nav=initial,
                                       corporate_actions=report.corporate_action_audit)
    assert repr(again) == repr(report.metrics)


def test_sizing_still_refuses_a_symbol_with_two_prices(tmp_path):
    manager = order_manager.OrderManager(broker=impl.VirtualBroker(audit_log_dir=tmp_path))
    prices = pd.Series([10.0, 11.0], index=["600000.SH", "600000.SH"])
    with pytest.raises(TypeError):
        manager.target_weights_to_order_intents(pd.Series({"600000.SH": 0.5}), prices, 1e6)
