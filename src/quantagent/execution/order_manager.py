from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha1
from typing import Iterable
from uuid import uuid4

import pandas as pd

from quantagent.execution.broker_base import (
    BrokerBase,
    Order,
    OrderIntent,
    OrderSide,
    OrderState,
    OrderStatus,
    OrderType,
    VenueRefusal,
)
from quantagent.execution.constraints import (
    ExecutionConstraintEvaluator,
    OrderIntentRecord,
    UnmeasuredConstraint,
)
from quantagent.domain.idempotency import IdempotencyStore, order_intent_key
from quantagent.domain.ledger import CanonicalLedger, mirror_open
from quantagent.domain.lineage import Lineage
from quantagent.domain.orders import (
    OrderBook,
    OrderEventType as CanonicalEventType,
    OrderIntent as CanonicalIntent,
    OrderStatus as CanonicalOrderStatus,
    RiskDecision as CanonicalRiskDecision,
    Side as CanonicalSide,
    Signal,
)
from quantagent.market_rules import ashare as market_rules
from quantagent.quant_math.ashare import AshareRuleEngine


def _exchange_session(timestamp: str | pd.Timestamp) -> str:
    """Use the same Shanghai session for persistence, claims and risk recovery."""
    stamp = pd.Timestamp(timestamp)
    if pd.isna(stamp):
        raise ValueError("order timestamp must identify a valid session")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Shanghai")
    return stamp.date().isoformat()


class MissingIdempotencyLineage(RuntimeError):
    """An economic submission arrived without the identity needed to de-duplicate it."""


class IdempotencyConflict(RuntimeError):
    """The same idempotency key was reused with different economics."""

    def __init__(self, key: str, stored: str, attempted: str) -> None:
        super().__init__(
            f"idempotency key {key!r} was already used with fingerprint {stored!r}; "
            f"this request has {attempted!r}"
        )
        self.key = key
        self.stored = stored
        self.attempted = attempted


class ForensicHarnessLeak(RuntimeError):
    """A forensic replay was pointed at a broker that can execute economically."""


class PreTradeRiskRejected(RuntimeError):
    """A production pre-trade rule refused an order before the broker was touched."""


def _request_fingerprint(order: Order) -> str:
    """Deterministic digest of everything that makes the request economically distinct."""
    return sha1(
        "|".join(
            str(part) for part in (
                order.symbol,
                order.side.value,
                int(order.quantity),
                order.order_type.value,
                order.price,
                order.strategy_version,
            )
        ).encode("utf-8")
    ).hexdigest()[:16]


def assert_forensic_isolation(broker: object) -> None:
    """Refuse a forensic harness wired to anything that can really trade."""
    name = type(broker).__module__ + "." + type(broker).__qualname__
    forbidden = ("paper", "shadow", "live", "qmt", "broker_gateway")
    if any(token in name.lower() for token in forbidden):
        raise ForensicHarnessLeak(
            f"forensic_replay=True cannot be used with {name}: it can reach economic execution"
        )


def _cash_equity_board(rule_engine: AshareRuleEngine, symbol: str) -> str | None:
    """Map a cash-equity symbol to the neutral exchange-rule board.

    ETFs, convertible bonds and futures deliberately stay on their specialised
    adapter path instead of inheriting stock quantity rules from a ticker prefix.
    """
    asset_board = rule_engine.infer_board(symbol)
    if asset_board not in {"main_board", "chinext", "star", "bse"}:
        return None
    return market_rules.exchange_board_for_symbol(symbol)


def _round_delta_quantity(
    rule_engine: AshareRuleEngine,
    symbol: str,
    side: str,
    quantity: float,
    *,
    is_full_liquidation: bool = False,
    order_type: str = "LIMIT",
) -> int:
    """Round one target delta and cap it at an encoded exchange order maximum."""
    board = _cash_equity_board(rule_engine, symbol)
    if board is None:
        return rule_engine.round_order_quantity(symbol, side, quantity)
    rounded = market_rules.round_to_lot(
        quantity,
        board=board,
        side=side,
        is_full_liquidation=is_full_liquidation,
    )
    maximum = market_rules.max_order_quantity(board, order_type)
    if maximum is not None:
        rounded = min(rounded, maximum)
    return int(rounded)


@dataclass(frozen=True)
class OrderManagerConfig:
    lot_size: int = 100
    min_order_value_yuan: float = 100.0
    allow_odd_lot_sell_only_for_full_liquidation: bool = True
    #: Enforced on every non-forensic submission (`submit_orders` and
    #: `reconcile`) against the canonical same-session count, so a restart does
    #: not refund it. It used to be read only inside `reconcile()`, which
    #: neither production paper path calls.
    max_orders_per_symbol_per_day: int = 5
    # `block_buy_limit_up` / `block_sell_limit_down` were declared here and never
    # read; the venue (paper broker tradability rules) is what refuses a
    # limit-up buy or a limit-down sell. Removed rather than left advertising a
    # control this class does not apply.
    # No participation limit lives here on purpose.  ``max_participation_rate``
    # was declared on this dataclass and written by two production callers, but
    # nothing in this module ever read it, so setting it constrained nothing
    # (Round 21 A-09 / Round 22 Q-01).  It was not wired up because its
    # semantics -- how much of one bar a single order may consume -- are a fill
    # quantity, and this class does not match orders.  The participation limit
    # the production path really enforces is
    # ``ExecutionConstraintSet.max_single_stock_participation_rate``, checked by
    # ``constraint_evaluator`` below and fail-closed when the day volume is
    # unmeasured.  The venue's own fill metering is
    # ``BrokerConfig.participation_cap``; the two must stay different numbers or
    # a partial fill becomes unreachable.
    negligible_weight: float = 1e-6
    strategy_version: str = "v4.0"


@dataclass
class OrderRecord:
    order: Order
    state: OrderState
    submitted_at: str
    last_updated_at: str


@dataclass
class OrderManager:
    """Idempotent order router and canonical pre-trade gate."""

    broker: BrokerBase
    config: OrderManagerConfig = field(default_factory=OrderManagerConfig)
    rule_engine: AshareRuleEngine = field(default_factory=AshareRuleEngine)
    counts_today: dict[str, int] = field(default_factory=dict)
    last_skipped_orders: list[dict[str, object]] = field(default_factory=list)
    skipped_orders: list[dict[str, object]] = field(default_factory=list)
    ledger_path: str | None = None
    lineage: Lineage = field(default_factory=Lineage)
    idempotency_path: str | None = None
    forensic_replay: bool = False
    canonical_ledger: CanonicalLedger | None = None
    order_book: OrderBook | None = None
    constraint_evaluator: ExecutionConstraintEvaluator = field(
        default_factory=ExecutionConstraintEvaluator
    )
    #: Per-symbol day-volume snapshots feeding the participation-rate limit.
    #: Callers that own market data inject it here; a broker may instead expose
    #: ``query_daily_volume(symbol)``.  Neither present ⇒ the constraint is
    #: reported unmeasured and production submission fails closed.
    daily_volume_hints: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.forensic_replay:
            assert_forensic_isolation(self.broker)
        if self.canonical_ledger is not None and self.ledger_path is not None:
            raise ValueError(
                "pass either canonical_ledger or ledger_path, not both: two chains "
                "for one order manager is the duplicate record of account this "
                "argument exists to prevent"
            )
        self.canonical = (
            self.canonical_ledger
            if self.canonical_ledger is not None
            else CanonicalLedger(self.ledger_path)
        )
        self.book = (
            self.order_book
            if self.order_book is not None
            else (self.canonical.replay_book() if len(self.canonical) else OrderBook())
        )
        self._venue_is_canonical = callable(getattr(self.broker, "attach_canonical", None))
        self.claims = IdempotencyStore(self.idempotency_path)
        self._wire: dict[str, OrderRecord] = {}
        self._client_order_ids: dict[str, str] = {}
        self._risk_intents_today: list[OrderIntentRecord] = []
        self._risk_session: str | None = None
        self._risk_recovery_errors: list[str] = []
        #: Session `counts_today` was last seeded from the canonical book for.
        self._count_session: str | None = None

    def reset_daily_counters(self) -> None:
        """Declare a new trading day for the in-memory counters.

        Used by the backtest simulator, whose orders carry a wall-clock
        timestamp, as its explicit day boundary. The live path still re-derives
        its consumed limits from the canonical chain after a reset.
        """
        self.counts_today.clear()
        self._risk_intents_today.clear()
        self._risk_session = None

    def _submitted_orders(self, session: str) -> list:
        """Canonical orders of ``session`` that reached SUBMITTED (terminal included)."""
        return [
            order for order in self.book.orders()
            if order.trade_date == session and any(
                event.event_type == CanonicalEventType.SUBMITTED
                for event in self.book.history_of(order.order_id)
            )
        ]

    def _symbol_orders_today(self, order: Order) -> int:
        """Same-session submitted-order count for ``order.symbol``.

        Seeded from the canonical book whenever the session changes, so a
        restarted process counts the orders its predecessor already sent.
        """
        session = _exchange_session(order.timestamp)
        if self._requires_production_pretrade():
            self._restore_daily_risk(pd.Timestamp(order.timestamp))
        elif self._count_session != session:
            self.counts_today.clear()
            for submitted in self._submitted_orders(session):
                self.counts_today[submitted.symbol] = self.counts_today.get(submitted.symbol, 0) + 1
        self._count_session = session
        return self.counts_today.get(order.symbol, 0)

    def _restore_daily_risk(self, timestamp: pd.Timestamp) -> None:
        """Restore consumed limits from the canonical chain, including terminal orders."""
        session = _exchange_session(timestamp)
        if session == self._risk_session:
            return
        self._risk_session = session
        self._risk_intents_today.clear()
        self._risk_recovery_errors.clear()
        self.counts_today.clear()
        for order in self._submitted_orders(session):
            history = self.book.history_of(order.order_id)
            self.counts_today[order.symbol] = self.counts_today.get(order.symbol, 0) + 1
            decisions = [event.risk_decision for event in history
                         if event.event_type == CanonicalEventType.RISK_APPROVED and event.risk_decision]
            try:
                payload = dict(decisions[-1].measured["risk_intent"])
                payload["timestamp"] = pd.Timestamp(payload["timestamp"])
                intent = OrderIntentRecord(**payload)
                if (intent.symbol != order.symbol or intent.quantity != order.quantity
                        or intent.side.upper() != order.side.value
                        or not math.isfinite(intent.order_value) or intent.order_value <= 0
                        or pd.isna(intent.timestamp)):
                    raise ValueError("risk intent does not bind to the submitted order")
            except (IndexError, KeyError, TypeError, ValueError):
                self._risk_recovery_errors.append(order.order_id)
                continue
            self._risk_intents_today.append(intent)
            self._client_order_ids[order.order_id] = intent.intent_id

    def reconcile(
        self,
        target_weights: pd.Series,
        prices: pd.Series,
        nav: float,
        signal_id: str = "manual",
    ) -> list[OrderState]:
        positions = {p.symbol: p for p in self.broker.query_positions()}
        intents = self.target_weights_to_order_intents(
            target_weights, prices, nav, positions=positions, signal_id=signal_id
        )
        orders: list[Order] = []
        for intent in intents:
            if self.counts_today.get(intent.symbol, 0) >= self.config.max_orders_per_symbol_per_day:
                continue
            orders.append(
                Order(
                    client_order_id=intent.intent_id,
                    symbol=intent.symbol,
                    side=intent.side,
                    quantity=intent.quantity,
                    order_type=OrderType.LIMIT,
                    price=intent.reference_price,
                    note="target_weight_reconcile",
                    signal_id=intent.signal_id,
                    model_version=intent.model_version,
                    feature_version=intent.feature_version,
                    strategy_version=intent.strategy_version,
                    risk_check_result=intent.risk_check_result,
                    timestamp=intent.timestamp,
                )
            )
        return list(self._submit_all(orders))

    def target_weights_to_order_intents(
        self,
        target_weights: pd.Series,
        prices: pd.Series,
        nav: float,
        positions: dict[str, object] | None = None,
        signal_id: str = "manual",
        model_version: str = "unknown",
        feature_version: str = "unknown",
        risk_check_result: str = "not_checked",
    ) -> list[OrderIntent]:
        positions = positions or {p.symbol: p for p in self.broker.query_positions()}
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        intents: list[OrderIntent] = []
        self.last_skipped_orders = []
        # The loop visits every priced name of the market, held or not. A repeated
        # symbol has no single price: ``.loc`` then still refuses it.
        price_of = prices.to_dict() if prices.index.is_unique else prices.loc
        for symbol, weight in target_weights.reindex(prices.index).fillna(0.0).items():
            price = float(price_of[symbol])
            if pd.isna(price) or price <= 0 or nav <= 0:
                self._skip(str(symbol), OrderSide.BUY, 0, float(weight), 0.0 if pd.isna(price) else price, "skipped_invalid_price", now, 0.0)
                continue
            current = positions.get(str(symbol))
            current_shares = int(getattr(current, "available_shares", 0) + getattr(current, "frozen_shares", 0)) if current else 0
            available_shares = int(getattr(current, "available_shares", 0)) if current else 0
            raw_target = float(weight) * nav / price
            if current_shares == 0 and abs(float(weight)) <= self.config.negligible_weight:
                continue
            delta_shares = raw_target - current_shares
            delta_value = abs(delta_shares) * price
            if raw_target >= current_shares:
                side = OrderSide.BUY
                quantity = _round_delta_quantity(self.rule_engine, str(symbol), "buy", delta_shares, order_type="LIMIT")
                if quantity <= 0:
                    self._skip(str(symbol), side, 0, float(weight), price, "skipped_below_min_lot", now, delta_value, implied_shares=delta_shares)
                    continue
                if quantity * price < self.config.min_order_value_yuan:
                    self._skip(str(symbol), side, quantity, float(weight), price, "skipped_small_order", now, quantity * price)
                    continue
            else:
                side = OrderSide.SELL
                desired_sell = current_shares - raw_target
                target_is_zero = float(weight) <= self.config.negligible_weight
                # Only today's available shares can be sold: T+1-frozen shares
                # (e.g. bonus shares credited on the ex-date) list next session.
                # Sizing the sell on available + frozen made the venue reject the
                # whole order instead of selling what it could (R31-RISK-07).
                capped_by_t_plus_one = desired_sell > available_shares
                desired_sell = min(desired_sell, float(available_shares))
                quantity = _round_delta_quantity(
                    self.rule_engine,
                    str(symbol),
                    "sell",
                    desired_sell,
                    is_full_liquidation=(
                        target_is_zero
                        and not capped_by_t_plus_one
                        and self.config.allow_odd_lot_sell_only_for_full_liquidation
                    ),
                    order_type="LIMIT",
                )
                if quantity <= 0:
                    self._skip(
                        str(symbol), side, 0, float(weight), price,
                        "skipped_t_plus_one_locked" if capped_by_t_plus_one and available_shares <= 0
                        else "skipped_not_full_odd_lot_liquidation" if desired_sell > 0 and not target_is_zero
                        else "skipped_below_min_lot",
                        now, delta_value, implied_shares=-desired_sell,
                    )
                    continue
                if quantity * price < self.config.min_order_value_yuan and not target_is_zero:
                    self._skip(str(symbol), side, quantity, float(weight), price, "skipped_small_order", now, quantity * price)
                    continue
            intent_id = self._make_id(str(symbol), side, signal_id=signal_id, model_version=model_version)
            intents.append(
                OrderIntent(
                    intent_id=intent_id,
                    symbol=str(symbol),
                    side=side,
                    quantity=quantity,
                    target_weight=float(weight),
                    reference_price=price,
                    signal_id=signal_id,
                    model_version=model_version,
                    feature_version=feature_version,
                    strategy_version=self.config.strategy_version,
                    risk_check_result=risk_check_result,
                    timestamp=now,
                )
            )
        # Sells first: A-share sell proceeds fund same-session buys, so a
        # rotation must not depend on whether the new name sorts before the
        # old one. Stable sort keeps the deterministic symbol order per side.
        intents.sort(key=lambda intent: intent.side != OrderSide.SELL)
        return intents

    def _skip(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        target_weight: float,
        reference_price: float,
        reason: str,
        timestamp: str,
        delta_value: float,
        implied_shares: float | None = None,
    ) -> None:
        row = {
            "symbol": symbol,
            "side": side.value,
            "quantity": int(quantity),
            "target_weight": float(target_weight),
            "reference_price": float(reference_price),
            "reason": reason,
            "delta_value": float(delta_value),
            "implied_shares": None if implied_shares is None else float(implied_shares),
            "timestamp": timestamp,
        }
        self.last_skipped_orders.append(row)
        self.skipped_orders.append(row)

    def submit_orders(self, orders: Iterable[Order]) -> list[OrderState]:
        """Route explicit orders through the same guarded path as reconciliation."""
        return list(self._submit_all(orders))

    def cancel_all_open(self) -> list[OrderState]:
        results: list[OrderState] = []
        for record in self.history.values():
            if record.state.status in {OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL}:
                state = self.broker.cancel(record.order.client_order_id)
                self._update(record.order, state)
                results.append(state)
        return results

    def _submit_all(self, orders: Iterable[Order]) -> Iterable[OrderState]:
        for original_order in orders:
            order = original_order
            if not order.timestamp:
                order = replace(order, timestamp=datetime.now(timezone.utc).isoformat())
            if not self.forensic_replay and not self.lineage.run_id:
                raise MissingIdempotencyLineage(
                    f"order {order.client_order_id} has no lineage.run_id; economic submission requires canonical lineage and an idempotency key"
                )
            key = order_intent_key(
                run_id=self.lineage.run_id or "forensic",
                signal_id=order.signal_id or "manual",
                symbol=order.symbol,
                side=order.side.value,
                quantity=int(order.quantity),
                trade_date=_exchange_session(order.timestamp),
            )
            fingerprint = _request_fingerprint(order)
            if not self.forensic_replay:
                claim = self.claims.claim(
                    key,
                    payload={"clientOrderId": order.client_order_id, "fingerprint": fingerprint},
                )
                if not claim.granted:
                    stored = claim.record.payload.get("fingerprint")
                    if stored is not None and stored != fingerprint:
                        raise IdempotencyConflict(key, str(stored), fingerprint)
                    existing = self._wire.get(str(claim.record.payload.get("clientOrderId") or ""))
                    if existing is not None:
                        yield existing.state
                    continue
            if self.forensic_replay and order.client_order_id in self.history:
                continue

            canonical_order = self._open_canonical_pending(order)
            self._client_order_ids[canonical_order.order_id] = order.client_order_id
            order, risk_decision, risk_intent = self._pretrade_decision(order, canonical_order)
            if not risk_decision.approved:
                self._apply_canonical_risk(canonical_order, risk_decision, approved=False)
                state = OrderState(
                    client_order_id=order.client_order_id,
                    broker_order_id=None,
                    status=OrderStatus.REJECTED,
                    filled_quantity=0,
                    avg_price=0.0,
                    last_message=f"pretrade_risk_rejected:{risk_decision.reason}",
                )
                self._update(order, state)
                if not self.forensic_replay:
                    self.claims.resolve(
                        key,
                        outcome=order.client_order_id,
                        payload={
                            "clientOrderId": order.client_order_id,
                            "orderId": canonical_order.order_id,
                            "fingerprint": fingerprint,
                            "riskApproved": False,
                            "riskReason": risk_decision.reason,
                        },
                    )
                yield state
                continue

            canonical_order = self._apply_canonical_risk(canonical_order, risk_decision, approved=True)
            if risk_intent is not None:
                self._risk_intents_today.append(risk_intent)
            if self._venue_is_canonical:
                self.broker.attach_canonical(order.client_order_id, canonical_order.order_id)
            venue_refusal: str | None = None
            try:
                state = self.broker.submit(order)
            except VenueRefusal as exc:
                # The venue declined before acknowledging anything. Without a
                # terminal event the canonical order would stay SUBMITTED with
                # its full leaves quantity: a working order no venue holds.
                venue_refusal = exc.reason
                state = self._record_venue_refusal(order, canonical_order, exc)
            self._update(order, state)
            if not self._venue_is_canonical and venue_refusal is None:
                self._record_canonical_state(canonical_order, state)
            if not self.forensic_replay:
                resolution = {
                    "clientOrderId": order.client_order_id,
                    "orderId": canonical_order.order_id,
                    "fingerprint": fingerprint,
                    "riskApproved": True,
                }
                if venue_refusal is not None:
                    resolution["venueRefused"] = venue_refusal
                self.claims.resolve(key, outcome=order.client_order_id, payload=resolution)
            self.counts_today[order.symbol] = self.counts_today.get(order.symbol, 0) + 1
            yield state

    def _requires_production_pretrade(self) -> bool:
        broker_config = getattr(self.broker, "config", None)
        if broker_config is None:
            return False
        return bool(
            getattr(broker_config, "require_risk_approval", False)
            and getattr(broker_config, "live_trading_enabled", False)
            and not getattr(broker_config, "dry_run", True)
        )

    def _is_proven_full_liquidation(self, symbol: str, quantity: int) -> bool:
        """Prove a sell is the account's entire unfrozen position.

        This is intentionally broker-state based rather than a caller flag.  It
        covers both a sub-minimum residual (for example 37 shares) and a legal
        combined round-lot-plus-residual liquidation (for example 250 shares on
        a 100-share-increment board).  Partial odd-lot splitting remains blocked.
        """
        # A broker that can look one symbol up is asked for that position only;
        # otherwise every position is read, as a venue query returns them. Either
        # way the answer is the broker's state and must name this symbol.
        lookup = getattr(self.broker, "query_position", None)
        try:
            if callable(lookup):
                found = lookup(symbol)
                positions = [] if found is None else [found]
            else:
                positions = self.broker.query_positions()
        except Exception:
            return False
        for position in positions:
            if str(position.symbol) != str(symbol):
                continue
            available = int(getattr(position, "available_shares", 0))
            frozen = int(getattr(position, "frozen_shares", 0))
            return available > 0 and available == int(quantity) and frozen == 0
        return False

    def _exchange_quantity_rejection(self, order: Order) -> str | None:
        """Return a fail-closed cash-equity quantity violation, if any."""
        board = _cash_equity_board(self.rule_engine, order.symbol)
        if board is None:
            return None
        quantity = int(order.quantity)
        minimum, increment = market_rules.LOT_RULES[board]
        maximum = market_rules.max_order_quantity(board, order.order_type.value.upper())
        if maximum is not None and quantity > maximum:
            return (
                f"{board} {order.order_type.value} quantity {quantity} exceeds exchange maximum {maximum}"
            )
        full_liquidation = (
            order.side is OrderSide.SELL
            and self._is_proven_full_liquidation(order.symbol, quantity)
        )
        if quantity < minimum:
            if full_liquidation:
                return None
            return (
                f"{board} quantity {quantity} is below normal minimum {minimum}; "
                "sub-minimum sell requires proven full liquidation"
            )
        if (quantity - minimum) % increment != 0:
            if full_liquidation:
                return None
            return (
                f"{board} quantity {quantity} violates minimum/increment "
                f"{minimum}+n*{increment}; non-increment sell requires proven full liquidation"
            )
        return None

    def _pretrade_decision(
        self,
        order: Order,
        canonical_order,
    ) -> tuple[Order, CanonicalRiskDecision, OrderIntentRecord | None]:
        explicit = (order.risk_check_result or "not_checked").strip().lower()
        if explicit in {"rejected", "reject", "blocked", "failed", "fail", "denied"}:
            return (
                order,
                CanonicalRiskDecision.create(
                    approved=False,
                    rule="upstream_risk",
                    threshold="approved",
                    measured=explicit,
                    reason="upstream risk explicitly rejected the order",
                    lineage=canonical_order.lineage,
                ),
                None,
            )

        if int(order.quantity) <= 0:
            return (
                order,
                CanonicalRiskDecision.create(
                    approved=False,
                    rule="order_manager_basic_admissibility",
                    threshold="quantity>0",
                    measured=int(order.quantity),
                    reason="order quantity must be positive",
                    lineage=canonical_order.lineage,
                ),
                None,
            )
        if order.order_type == OrderType.LIMIT and (
            order.price is None or not math.isfinite(float(order.price)) or float(order.price) <= 0
        ):
            return (
                order,
                CanonicalRiskDecision.create(
                    approved=False,
                    rule="order_manager_basic_admissibility",
                    threshold="limit_price>0",
                    measured=order.price,
                    reason="limit order requires a finite positive price",
                    lineage=canonical_order.lineage,
                ),
                None,
            )

        quantity_rejection = self._exchange_quantity_rejection(order)
        if quantity_rejection is not None:
            return (
                order,
                CanonicalRiskDecision.create(
                    approved=False,
                    rule="exchange_quantity_admissibility",
                    threshold="board_minimum_increment_maximum_or_proven_full_liquidation",
                    measured={
                        "symbol": order.symbol,
                        "quantity": int(order.quantity),
                        "order_type": order.order_type.value,
                    },
                    reason=quantity_rejection,
                    lineage=canonical_order.lineage,
                    decided_by="order_manager",
                ),
                None,
            )

        # A forensic replay reconstructs history and is asserted isolated from
        # any economic venue, so it keeps its historical behaviour.
        if not self.forensic_replay:
            limit = int(self.config.max_orders_per_symbol_per_day)
            submitted_today = self._symbol_orders_today(order)
            if submitted_today >= limit:
                return (
                    order,
                    CanonicalRiskDecision.create(
                        approved=False,
                        rule="max_orders_per_symbol_per_day",
                        threshold=limit,
                        measured={
                            "symbol": order.symbol,
                            "session": _exchange_session(order.timestamp),
                            "submitted_today": submitted_today,
                        },
                        reason=(
                            f"{order.symbol} already has {submitted_today} submitted "
                            f"orders this session (limit {limit})"
                        ),
                        lineage=canonical_order.lineage,
                        decided_by="order_manager",
                    ),
                    None,
                )

        if not self._requires_production_pretrade():
            decision = CanonicalRiskDecision.create(
                approved=True,
                rule="order_manager_basic_admissibility",
                threshold="positive_quantity+valid_limit_price+exchange_quantity",
                measured={"upstream": explicit, "mode": "non_live_or_research"},
                reason=(
                    "basic OMS and exchange-quantity admissibility passed; this is not production risk certification"
                ),
                lineage=canonical_order.lineage,
                decided_by="order_manager",
            )
            return order, decision, None

        if (
            order.order_type == OrderType.MARKET or order.price is None
            or not math.isfinite(float(order.price)) or float(order.price) <= 0
        ):
            return (
                order,
                CanonicalRiskDecision.create(
                    approved=False,
                    rule="execution_constraint_dsl",
                    threshold="bounded_limit_order",
                    measured={"order_type": order.order_type.value, "price": order.price},
                    reason="live A-share order requires a bounded positive reference/limit price",
                    lineage=canonical_order.lineage,
                ),
                None,
            )

        timestamp = pd.Timestamp(order.timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat())
        self._restore_daily_risk(timestamp)
        if self._risk_recovery_errors:
            return order, CanonicalRiskDecision.create(
                approved=False,
                rule="intraday_risk_recovery",
                threshold="complete canonical risk-intent history",
                measured={"unresolved_orders": self._risk_recovery_errors},
                reason="recovery-required: submitted orders lack bound risk-intent evidence",
                lineage=canonical_order.lineage,
            ), None
        nav: float | None = None
        try:
            queried_nav = float(self.broker.query_account_value())
            if math.isfinite(queried_nav) and queried_nav > 0:
                nav = queried_nav
        except Exception:
            nav = None
        risk_intent = OrderIntentRecord(
            intent_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side.value,
            quantity=int(order.quantity),
            price=float(order.price),
            timestamp=timestamp,
            order_value=float(order.quantity) * float(order.price),
            portfolio_nav=nav,
            daily_volume_hint=self._daily_volume_hint(order.symbol),
        )
        report = self.constraint_evaluator.evaluate([*self._risk_intents_today, risk_intent])
        # Aggregate history must never substitute for this submission's inputs.
        constraints = self.constraint_evaluator.constraints
        missing_current = [
            UnmeasuredConstraint(
                constraint=name,
                missing_input=measurement,
                reason="current order has no finite positive risk measurement",
                detail={"intent_id": risk_intent.intent_id},
            )
            for name, measurement, enabled, value in (
                ("max_daily_turnover", "portfolio_nav", constraints.max_daily_turnover, nav),
                ("max_single_stock_participation_rate", "daily_volume_hint",
                 constraints.max_single_stock_participation_rate, risk_intent.daily_volume_hint),
            )
            if enabled is not None and value is None
            and name not in report.unmeasured_constraints
        ]
        if missing_current:
            report = replace(report, unmeasured=[*report.unmeasured, *missing_current])
        # A constraint the evaluator could not measure is not a pass.  Production
        # submission requires the whole configured set to have been evaluated,
        # otherwise a broker that cannot answer ``query_account_value`` (NAV) or a
        # caller that supplies no day-volume snapshot would silently retire the
        # turnover and participation limits while the report still read passed.
        certified = report.passed and report.fully_measured
        if not report.passed:
            reason = "blocking execution constraint violation: " + ",".join(sorted(report.by_constraint))
        elif not report.fully_measured:
            reason = (
                "production pre-trade refuses to certify an order against an "
                "unmeasured constraint: " + ",".join(report.unmeasured_constraints)
            )
        else:
            reason = "all production pre-submit execution constraints passed"
        decision = CanonicalRiskDecision.create(
            approved=certified,
            rule="execution_constraint_dsl",
            threshold=self.constraint_evaluator.constraints.as_dict(),
            measured={**report.to_dict(), "risk_intent": {
                **asdict(risk_intent), "timestamp": timestamp.isoformat(),
            }},
            reason=reason,
            lineage=canonical_order.lineage,
            decided_by="execution_constraint_dsl",
        )
        if not certified:
            return order, decision, None
        return replace(order, risk_check_result="approved"), decision, risk_intent

    def _daily_volume_hint(self, symbol: str) -> float | None:
        """Day-volume snapshot for the participation-rate constraint.

        Returns ``None`` when the venue cannot answer, which now surfaces as an
        unmeasured constraint rather than as a silent pass.
        """
        hint = self.daily_volume_hints.get(str(symbol))
        if hint is not None:
            try:
                value = float(hint)
            except (TypeError, ValueError):
                return None
            return value if math.isfinite(value) and value > 0 else None
        query = getattr(self.broker, "query_daily_volume", None)
        if not callable(query):
            return None
        try:
            value = float(query(symbol))
        except Exception:
            return None
        return value if math.isfinite(value) and value > 0 else None

    def _open_canonical_pending(self, order: Order):
        session = _exchange_session(order.timestamp)
        signal = Signal.create(
            symbol=order.symbol,
            trade_date=f"{session}-{order.signal_id or 'manual'}",
            score=0.0,
            lineage=self.lineage,
        )
        intent = CanonicalIntent.create(
            symbol=order.symbol,
            side=CanonicalSide(order.side.value.upper()),
            quantity=int(order.quantity),
            trade_date=session,
            lineage=signal.lineage,
            reference_price=order.price,
        )
        return mirror_open(self.book, self.canonical, intent, trade_date=session)

    def _apply_canonical_risk(
        self,
        canonical_order,
        decision: CanonicalRiskDecision,
        *,
        approved: bool,
    ):
        session = canonical_order.trade_date
        risk_event = CanonicalEventType.RISK_APPROVED if approved else CanonicalEventType.RISK_REJECTED
        self.book.apply(
            canonical_order.order_id,
            risk_event,
            risk_decision=decision,
            reason=None if approved else decision.reason,
        )
        self.canonical.append(self.book.history_of(canonical_order.order_id)[-1], trade_date=session)
        if not approved:
            return self.book.state_of(canonical_order.order_id)
        self.book.apply(canonical_order.order_id, CanonicalEventType.SUBMITTED)
        self.canonical.append(self.book.history_of(canonical_order.order_id)[-1], trade_date=session)
        return self.book.state_of(canonical_order.order_id)

    def _record_venue_refusal(self, order: Order, canonical, exc: VenueRefusal) -> OrderState:
        """Terminate a SUBMITTED canonical order the venue declined.

        Only an order the venue never acknowledged is terminated here. If the
        venue had already appended its own events the refusal cannot be a clean
        "nothing happened", so the state is left for explicit reconciliation.
        """
        current = self.book.state_of(canonical.order_id)
        if current.status is CanonicalOrderStatus.SUBMITTED:
            self.book.apply(canonical.order_id, CanonicalEventType.REJECTED, reason=exc.reason)
            self.canonical.append(
                self.book.history_of(canonical.order_id)[-1], trade_date=canonical.trade_date
            )
        return OrderState(
            client_order_id=order.client_order_id,
            broker_order_id=None,
            status=OrderStatus.REJECTED,
            filled_quantity=0,
            avg_price=0.0,
            last_message=exc.reason,
        )

    def _record_canonical_state(self, canonical, state: OrderState) -> None:
        session = str(getattr(state, "timestamp", "") or "")[:10] or None
        mapping = {
            OrderStatus.REJECTED: CanonicalEventType.REJECTED,
            OrderStatus.CANCELLED: CanonicalEventType.CANCELLED,
        }
        event = mapping.get(state.status, CanonicalEventType.ACCEPTED)
        try:
            self.book.apply(canonical.order_id, event, reason=getattr(state, "reason", None))
        except Exception:
            return
        self.canonical.append(self.book.history_of(canonical.order_id)[-1], trade_date=session)

    def _update(self, order: Order, state: OrderState) -> None:
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        record = self._wire.get(order.client_order_id)
        submitted_at = record.submitted_at if record is not None else now
        self._wire[order.client_order_id] = OrderRecord(
            order=order,
            state=state,
            submitted_at=submitted_at,
            last_updated_at=now,
        )

    @property
    def history(self) -> dict[str, OrderRecord]:
        projected: dict[str, OrderRecord] = {}
        for canonical in self.book.orders():
            client_order_id = self._client_order_ids.get(canonical.order_id)
            if client_order_id is None:
                continue
            cached = self._wire.get(client_order_id)
            if cached is None:
                continue
            projected[client_order_id] = cached
        return projected

    def rebuild_history(self) -> dict[str, OrderRecord]:
        source = CanonicalLedger(self.canonical.path) if self.canonical.path is not None else self.canonical
        book = source.replay_book()
        known = {order.order_id for order in book.orders()}
        return {
            client_order_id: record
            for order_id, client_order_id in self._client_order_ids.items()
            if order_id in known and (record := self._wire.get(client_order_id)) is not None
        }

    @staticmethod
    def _make_id(
        symbol: str,
        side: OrderSide,
        signal_id: str = "",
        model_version: str = "",
    ) -> str:
        seed = f"{symbol}-{side.value}-{signal_id}-{model_version}"
        suffix = uuid4().hex[:10] if not signal_id else sha1(seed.encode("utf-8")).hexdigest()[:10]
        return f"{symbol}-{side.value}-{suffix}"
