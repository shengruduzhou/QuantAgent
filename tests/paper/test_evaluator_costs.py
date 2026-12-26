"""The web account fills and charges an order as the evaluator's simulator does on the same bar."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd
import pytest

from quantagent.backtest.ashare_execution_simulator import AShareExecutionSimulationConfig
from quantagent.domain.ledger import CanonicalLedger
from quantagent.domain.lineage import Lineage
from quantagent.execution.broker_base import Order, OrderSide, OrderStatus, OrderType, TradeFill
from quantagent.execution.fill_simulator import FillSimulator
from quantagent.execution.order_manager import OrderManager
from quantagent.execution.paper_adapter import PaperBrokerAdapter
from quantagent.execution.virtual_broker import VirtualBroker
from quantagent.paper.broker import BrokerConfig, MarketSnapshot, PaperBroker
from quantagent.paper.ledger import EventLedger
from quantagent.paper.orders import BUY, LIMIT, Order as PaperOrder
from quantagent.paper.portfolio import Portfolio
from quantagent.paper.risk import RiskEngine, RiskLimits

LAW = AShareExecutionSimulationConfig()
CASH = 1_000_000.0


def _bar(symbol, day, close, volume, **flags):
    board = "SH_Main" if symbol.endswith("SH") else "ChiNext" if symbol.startswith("30") else "SZ_Main"
    return MarketSnapshot(symbol=symbol, trade_date=day, last_price=close, previous_close=close, session_volume=volume,
                          board=board, clock="15:00:00", **{"is_limit_up": False, "is_limit_down": False} | flags)


def _paper(tmp_path, bars, *, config=None, cash=CASH):
    chain = CanonicalLedger(tmp_path / "chain.jsonl")
    broker = PaperBroker(Portfolio("p", cash, cash), EventLedger(tmp_path / "events.jsonl"), run_id="r",
                         config=config or BrokerConfig.like_the_evaluator(), canonical_ledger=chain)
    adapter = PaperBrokerAdapter(broker, lambda symbol, day: bars.get((symbol, day)))
    manager = OrderManager(broker=adapter, lineage=Lineage(run_id="r"), canonical_ledger=chain, order_book=broker.book)
    return broker, manager


def _order(symbol, side, quantity, day, limit=None):
    return Order(f"{symbol}-{side}-{day}", symbol, OrderSide(side.lower()), quantity,
                 OrderType.LIMIT if limit else OrderType.MARKET, price=limit, signal_id=f"{side}{day}", timestamp=f"{day}T15:00:00+08:00")


def _evaluator(tmp_path, bar, side, quantity, held=0):
    broker = VirtualBroker(initial_cash=CASH, audit_log_dir=tmp_path / "audit",
                           fill_simulator=FillSimulator(LAW.volume_participation_cap, LAW.slippage_bps))
    broker.set_market_state([{"symbol": bar.symbol, "trade_date": bar.trade_date, "volume": bar.session_volume,
                              "is_limit_up": bar.is_limit_up, "is_limit_down": bar.is_limit_down}])
    if held:
        broker.ledger.apply_fill(TradeFill("seed", bar.symbol, OrderSide.BUY, held, 0.0, "", 0.0, 0.0, 0.0, 0.0))
        broker.advance_trading_day()
    state = broker.submit(Order("x", bar.symbol, OrderSide(side.lower()), quantity, OrderType.LIMIT, price=bar.last_price))
    return state, broker.fills_by_client_order_id.get("x"), broker.ledger.cash - CASH


CASES = {
    "a plain buy": ("600519.SH", "BUY", 1_000, 10.0, 5e6, "2026-12-24"),
    "the commission floor": ("600519.SH", "BUY", 100, 3.21, 5e6, "2026-12-24"),
    "Shenzhen": ("000001.SZ", "BUY", 8_000, 12.06, 8.4e7, "2026-12-24"),
    "ChiNext": ("300750.SZ", "BUY", 400, 251.37, 3e7, "2026-12-24"),
    "a sell with stamp duty of 0.10%": ("600519.SH", "SELL", 1_000, 10.0, 5e6, "2023-08-25"),
    "a sell with stamp duty of 0.05%": ("600519.SH", "SELL", 1_000, 10.0, 5e6, "2023-08-28"),
    "9% of the day's volume": ("600519.SH", "BUY", 9_000, 10.0, 1e5, "2026-12-24"),
    "more than a tenth of the day's volume": ("600519.SH", "BUY", 9_000, 10.0, 12_345, "2026-12-24"),
    "a sell of more than a tenth": ("000001.SZ", "SELL", 9_000, 10.0, 12_345, "2026-12-24"),
    "no volume": ("600519.SH", "BUY", 1_000, 10.0, 0.0, "2026-12-24"),
    "more than the account holds": ("600519.SH", "BUY", 100_000, 10.0, 5e6, "2026-12-24"),
}


@pytest.mark.parametrize("case", CASES)
def test_the_same_order_on_the_same_bar_costs_the_same(tmp_path, case):
    symbol, side, quantity, close, volume, day = CASES[case]
    bar = _bar(symbol, day, close, volume)
    held = quantity if side == "SELL" else 0
    theirs, trade, cash = _evaluator(tmp_path, bar, side, quantity, held)
    broker, manager = _paper(tmp_path, {(symbol, day): bar})
    if held:
        position = broker.portfolio.position(symbol)
        position.total = position.sellable = float(held)
    ours = manager.submit_orders([_order(symbol, side, quantity, day)])[0]
    assert ours.filled_quantity == theirs.filled_quantity
    assert broker.portfolio.cash - CASH == pytest.approx(cash, abs=1e-9)
    if trade is None:
        assert not broker.fills and theirs.status is OrderStatus.REJECTED
        return
    fill = broker.fills[0]
    assert (fill.price, fill.commission, fill.stamp_duty, fill.transfer_fee, fill.impact_cost) == pytest.approx(
        (trade.fill_price, trade.commission, trade.stamp_duty, trade.transfer_fee, trade.impact_cost), abs=1e-12)
    # The record of account says the same, slippage included, after it is read back from the file.
    booked = next(record.event.fill for record in CanonicalLedger(tmp_path / "chain.jsonl").read() if record.event.fill)
    assert booked.slippage == pytest.approx(abs(trade.fill_price - close) * trade.fill_quantity)
    assert booked.cash_delta == pytest.approx(cash, abs=1e-6)


def test_variant_c_runs_with_the_default_slippage():
    script = Path(__file__).parents[2] / "scripts/baseline_protocol.py"
    default = re.search(r'"--slippage-bps", type=float, default=([\d.]+)', script.read_text(encoding="utf-8"))[1]
    config = BrokerConfig.like_the_evaluator()
    assert (float(default), config.fill_simulator.slippage_bps, config.fill_simulator.participation_rate) == (8.0, 8.0, 0.10)


@pytest.mark.parametrize(("side", "limit", "filled"), [
    ("BUY", 10.01, 1_000), ("BUY", 10.008, 1_000), ("BUY", 10.0, 0), ("SELL", 9.99, 1_000), ("SELL", 10.0, 0)])
def test_a_limit_is_reached_by_the_price_with_its_slippage(tmp_path, side, limit, filled):
    """The old law cut the slippage off at the limit: a limit at the close filled at the close, for nothing."""
    bar = _bar("600519.SH", "2026-12-24", 10.0, 5e6)
    broker, manager = _paper(tmp_path, {("600519.SH", "2026-12-24"): bar})
    position = broker.portfolio.position("600519.SH")
    position.total = position.sellable = 1_000.0
    state = manager.submit_orders([_order("600519.SH", side, 1_000, "2026-12-24", limit)])[0]
    assert state.filled_quantity == filled
    assert [fill.price for fill in broker.fills] == ([] if not filled else [pytest.approx(10.008 if side == "BUY" else 9.992)])


def test_the_law_of_the_replay_and_the_continuous_loop_has_not_moved(tmp_path):
    """Buying 1% of the volume costs 1,126.29 there and 121.03 here: a decision of its own (ROADMAP P1-3)."""
    bar, order = _bar("600519.SH", "2026-12-28", 10.0, 1e6), ("600519.SH", "BUY", 10_000, "2026-12-28")
    paid = {}
    for name, config in (("old", BrokerConfig()), ("evaluator", BrokerConfig.like_the_evaluator())):
        (tmp_path / name).mkdir()
        broker, manager = _paper(tmp_path / name, {(bar.symbol, bar.trade_date): bar}, config=config)
        manager.submit_orders([_order(*order, limit=11.0)])
        paid[name] = CASH - broker.portfolio.cash - 100_000
    assert paid == {"old": pytest.approx(1_126.29, abs=0.01), "evaluator": pytest.approx(121.03, abs=0.01)}


def test_the_dividend_tax_is_the_evaluators_and_survives_a_restart(tmp_path):
    """20% within a month, 10% within a year, nothing after; first in, first out."""
    days = ("2026-01-05", "2026-06-01", "2026-06-15", "2026-06-16")
    bars = {("600519.SH", day): _bar("600519.SH", day, 10.0, 5e8) for day in days}
    broker, manager = _paper(tmp_path, bars)
    for day in days[:2]:
        manager.submit_orders([_order("600519.SH", "BUY", 1_000, day)])
        broker.close_session(day)
    broker.apply_corporate_action("600519.SH", share_ratio=1.5, cash_per_share=0.30, ex_date=days[2])
    # 1,000 + 1,000 shares were paid 300 each; every lot now has 1,500 shares.
    assert broker.dividend_tax_due("600519.SH", 1_500, days[3]) == pytest.approx(300 * 0.10)
    assert broker.dividend_tax_due("600519.SH", 3_000, days[3]) == pytest.approx(300 * 0.10 + 300 * 0.20)
    assert broker.dividend_tax_due("600519.SH", 3_000, "2027-06-02") == 0.0
    manager.submit_orders([_order("600519.SH", "SELL", 1_500, days[3])])
    assert broker.fills[-1].dividend_tax == pytest.approx(30.0)
    _, account = CanonicalLedger(tmp_path / "chain.jsonl").replay(initial_cash=CASH)
    assert account.cash == pytest.approx(broker.portfolio.cash) and account.total_fees == pytest.approx(broker.portfolio.fees_paid)
    assert broker.dividend_tax_due("600519.SH", 1_500, days[3]) == pytest.approx(60.0)


def test_a_chain_written_before_the_new_costs_still_verifies(tmp_path):
    bar = _bar("600519.SH", "2026-12-24", 10.0, 5e6)
    broker, manager = _paper(tmp_path, {("600519.SH", "2026-12-24"): bar}, config=BrokerConfig())
    manager.submit_orders([_order("600519.SH", "BUY", 100, "2026-12-24", 11.0)])
    text = (tmp_path / "chain.jsonl").read_text()
    assert "impactCost" not in text and "dividendTax" not in text
    CanonicalLedger(tmp_path / "chain.jsonl").verify()
    assert json.loads(text.splitlines()[-1])["event"]["fill"]["commission"] == 5.0


def test_an_order_of_exactly_the_allowed_weight_is_not_refused_for_a_rounding(tmp_path):
    """6,800 shares at 23.42 are 10% of 1,592,560 and measure 0.10000000000000002; one lot more is refused."""
    held, buy, price, cash = 4_500, 2_300, 23.42, 1_487_170.0
    bar = _bar("600519.SH", "2026-12-24", price, 5e8)
    for quantity, passes in ((buy, True), (buy + 100, False)):
        portfolio = Portfolio("p", cash, cash)
        portfolio.position("600519.SH").total = held
        engine = RiskEngine(RiskLimits(max_industry_weight=1.0))
        order = PaperOrder("600519.SH", BUY, quantity, LIMIT, price)
        decision = engine.check_order(order, portfolio, reference_price=price, session_volume=bar.session_volume, record=False)
        assert (decision.failed == []) is passes
        assert engine.session_turnover == 0 and not engine._seen_orders
