"""Production-grade A-share execution simulation around signal-dated target weights.

The target-weight index is a **signal date**, never an execution date.  Under the
canonical executable-label contract a signal produced at session T close can
only be executed at the close of the next market session.  The simulator emits
a machine-readable trace so strict evaluation can prove that timing rather than
trusting a summary boolean.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import pandas as pd

from quantagent.backtest.execution_timing import (
    EXECUTION_TIMING_SEMANTICS,
    TRACE_SCHEMA_VERSION,
)
from quantagent.config.paths import quant_paths
from quantagent.domain.lineage import Lineage
from quantagent.execution.fill_simulator import FillSimulator
from quantagent.execution.order_manager import OrderManager, OrderManagerConfig
from quantagent.backtest.dividend_tax import POLICY as DIVIDEND_TAX_POLICY, DividendTaxLots
from quantagent.execution.broker_base import OrderSide
from quantagent.execution.virtual_broker import VirtualBroker

if TYPE_CHECKING:  # pragma: no cover - typing only
    from quantagent.risk.exposure_policy import ExposurePolicy


@dataclass(frozen=True)
class AShareExecutionSimulationConfig:
    initial_cash: float = 1_000_000.0
    lot_size: int = 100
    min_order_value_yuan: float = 100.0
    allow_odd_lot_sell_only_for_full_liquidation: bool = True
    volume_participation_cap: float = 0.10
    slippage_bps: float = 8.0
    block_st_buy: bool = True
    max_st_weight: float = 0.0
    audit_log_dir: str | None = None
    # Target-weight rows are signal-dated. There is intentionally no supported
    # same-session execution mode at this production-grade boundary.
    execution_timing_semantics: str = EXECUTION_TIMING_SEMANTICS
    # INC-E1 (EVALUATOR_ORDER_DEDUP_BUG.md (removed in Round 31; git show 2c4e296:EVALUATOR_ORDER_DEDUP_BUG.md)): PROMOTED to trusted-evaluator
    # default 2026-07-06 with user approval. False is retained only for the
    # isolated forensic harness; the facade separately prevents unsafe brokers.
    fix_cross_day_order_dedup: bool = True

    def __post_init__(self) -> None:
        if self.execution_timing_semantics != EXECUTION_TIMING_SEMANTICS:
            raise ValueError(
                "production A-share simulator only supports "
                f"{EXECUTION_TIMING_SEMANTICS}; got {self.execution_timing_semantics!r}"
            )


@dataclass(frozen=True)
class AShareExecutionSimulationResult:
    nav: pd.Series
    order_audit: pd.DataFrame
    position_history: pd.DataFrame
    failed_order_audit: pd.DataFrame
    skipped_order_audit: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_events: list[dict] = field(default_factory=list)
    config: dict[str, object] = field(default_factory=dict)
    execution_trace: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Dividend cash / bonus shares credited to held positions (raw-price panels
    #: that publish corporate-action columns only; empty otherwise).
    corporate_action_audit: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: One row per signal date when an exposure policy scaled the targets
    #: (risk.exposure_policy decision records); empty when no policy was given.
    exposure_decisions: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: (trade_date, nav, invested_value) per session close -- the exact history
    #: the exposure policy read; empty when no policy was given.
    account_path: pd.DataFrame = field(default_factory=pd.DataFrame)

    def write_risk_events(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.risk_events, indent=2, default=str), encoding="utf-8"
        )
        return target

    def write_execution_trace(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.execution_trace.to_csv(target, index=False)
        return target


_POSITION_COLUMNS = (
    "trade_date", "signal_date", "execution_date", "symbol",
    "available_shares", "frozen_shares", "market_value",
)


def simulate_ashare_target_weights(
    target_weight_history: pd.DataFrame,
    market_panel: pd.DataFrame,
    config: AShareExecutionSimulationConfig | None = None,
    *,
    exposure_policy: "ExposurePolicy | None" = None,
) -> AShareExecutionSimulationResult:
    """Replay signal-dated targets on the next available market-session close.

    Invalid timing/data never falls back to same-day execution.  The generic
    simulator records an ``execution_error`` and skips that signal atomically;
    :func:`run_strict_backtest_v8` validates the trace and rejects such a run.

    ``exposure_policy`` (opt-in, round 30): at each signal date ``t`` the
    policy decides a gross multiplier from the account's own session closes
    ``<= t`` (inception = initial cash), the signal's weights are scaled by it,
    and the scaled target executes at the next session like any other. Without
    a policy this function is byte-for-byte the previous code path. A
    fail-closed decision raises instead of liquidating on a data gap.
    """
    config = config or AShareExecutionSimulationConfig()
    audit_log_dir = config.audit_log_dir or str(quant_paths().logs / "v7_backtest")
    if target_weight_history is None or target_weight_history.empty:
        return AShareExecutionSimulationResult(
            nav=pd.Series(dtype=float),
            order_audit=pd.DataFrame(),
            position_history=pd.DataFrame(),
            failed_order_audit=pd.DataFrame(),
            skipped_order_audit=pd.DataFrame(),
            risk_events=[],
            config=asdict(config),
            execution_trace=pd.DataFrame(),
        )
    if market_panel is None or market_panel.empty:
        return AShareExecutionSimulationResult(
            nav=pd.Series(dtype=float),
            order_audit=pd.DataFrame(),
            position_history=pd.DataFrame(),
            failed_order_audit=pd.DataFrame(),
            skipped_order_audit=pd.DataFrame(),
            risk_events=[],
            config=asdict(config),
            execution_trace=_unmapped_trace_for_all_signals(
                target_weight_history,
                reason="market_panel_empty",
            ),
        )

    market = market_panel.copy()
    market["trade_date"] = pd.to_datetime(market["trade_date"], errors="coerce").dt.normalize()
    market = market.dropna(subset=["trade_date", "symbol"]).sort_values(["trade_date", "symbol"])
    target = target_weight_history.copy()
    target.index = pd.to_datetime(target.index, errors="coerce").normalize()
    target = target[~target.index.isna()].sort_index()
    if target.index.duplicated().any():
        duplicates = sorted({str(pd.Timestamp(value).date()) for value in target.index[target.index.duplicated(keep=False)]})
        raise ValueError(f"target weights contain duplicate signal dates: {duplicates[:5]}")

    sessions = pd.DatetimeIndex(sorted(pd.unique(market["trade_date"])))
    session_set = set(sessions)
    # ``market`` is sorted by date, so a session is a slice; a boolean mask per
    # session read the whole panel once per valuation day.
    session_starts = market["trade_date"].searchsorted(sessions, side="left")
    session_ends = market["trade_date"].searchsorted(sessions, side="right")
    session_rows = {
        day: slice(int(start), int(end))
        for day, start, end in zip(sessions, session_starts, session_ends)
    }

    broker = VirtualBroker(
        initial_cash=config.initial_cash,
        dry_run=True,
        audit_log_dir=audit_log_dir,
        fill_simulator=FillSimulator(
            participation_rate=config.volume_participation_cap,
            slippage_bps=config.slippage_bps,
        ),
    )
    manager = OrderManager(
        broker=broker,
        lineage=Lineage(run_id=f"ashare_sim_{id(config):x}", strategy_version_id="v7_ashare_simulation"),
        forensic_replay=not config.fix_cross_day_order_dedup,
        config=OrderManagerConfig(
            lot_size=config.lot_size,
            min_order_value_yuan=config.min_order_value_yuan,
            allow_odd_lot_sell_only_for_full_liquidation=config.allow_odd_lot_sell_only_for_full_liquidation,
            # `volume_participation_cap` is not passed to the order manager: it
            # meters fills, and the order manager does not match orders.  It
            # reaches the only component that can act on it, the FillSimulator
            # above.  Until Round 24 it was also written onto OrderManagerConfig,
            # where nothing read it -- a caller setting the cap here believed it
            # had constrained routing as well, and it never had.
            strategy_version="v7_ashare_simulation",
        ),
    )
    nav_rows: list[tuple[pd.Timestamp, float]] = []
    order_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    # One entry per held name per session, the largest record of a run (9 million on
    # an equal-weight decade): kept as columns, a dictionary per row takes GBs.
    position_columns: dict[str, list] = {name: [] for name in _POSITION_COLUMNS}
    risk_events: list[dict[str, object]] = []
    trace_rows: list[dict[str, object]] = []
    ca_rows: list[dict[str, object]] = []
    # Raw execution panels (corporate-action columns present) pay dividends
    # gross; the A-share holding-period dividend tax is settled at sale.
    tax_lots = (
        DividendTaxLots()
        if {"ca_cash_per_share", "ca_share_ratio"} & set(market.columns)
        else None
    )
    session_clock: dict[str, pd.Timestamp | None] = {"date": None}
    if tax_lots is not None:
        def _on_fill(trade) -> None:
            when = session_clock["date"]
            if trade.side == OrderSide.BUY:
                tax_lots.buy(str(trade.symbol), when, float(trade.fill_quantity))
                return
            tax = tax_lots.sell(str(trade.symbol), when, float(trade.fill_quantity))
            if tax > 0:
                broker.ledger.cash -= tax
                ca_rows.append({
                    "trade_date": when, "symbol": str(trade.symbol),
                    "shares_before": float(trade.fill_quantity), "cash_per_share": 0.0,
                    "share_ratio": 0.0, "bonus_shares": 0, "cash_credit": -tax,
                    "close": float(trade.fill_price), "basis": "dividend_tax",
                })

        broker.on_trade(_on_fill)

    exposure_rows: list[dict[str, object]] = []
    account_obs: list[tuple[pd.Timestamp, float, float]] = []

    schedule: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Series]] = {}
    for signal_date, weights in target.iterrows():
        signal_date = pd.Timestamp(signal_date).normalize()
        execution_date = _next_market_session(signal_date, sessions) if signal_date in session_set else None
        if execution_date is None:
            reason = (
                "signal_date_not_market_session"
                if signal_date not in session_set
                else "no_next_market_session"
            )
            trace_rows.append(_trace_row(
                record_type="session_mapping",
                signal_date=signal_date,
                execution_date=None,
                status="unmapped",
                reason=reason,
                price_source="close",
            ))
            continue

        trace_rows.append(_trace_row(
            record_type="session_mapping",
            signal_date=signal_date,
            execution_date=execution_date,
            status="mapped",
            reason="",
            price_source="close",
        ))

        schedule[execution_date] = (signal_date, weights)

    # Signals determine trades, while every observed session in the evaluation
    # window determines valuation. Do not extend the evaluated window implicitly.
    valuation_sessions = sessions[(sessions >= min(schedule)) & (sessions <= max(schedule))] if schedule else []
    if exposure_policy is not None and schedule:
        # Inception: the account is initial cash, nothing invested, at the
        # close of the first scheduled signal session.
        account_obs.append((schedule[min(schedule)][0], float(config.initial_cash), 0.0))
    for execution_date in valuation_sessions:
        signal_date, weights = schedule.get(execution_date, (None, pd.Series(dtype=float)))
        day_market = market.iloc[session_rows[execution_date]]
        if day_market.empty:
            trace_rows.append(_trace_row(
                record_type="execution_error",
                signal_date=signal_date,
                execution_date=execution_date,
                status="blocked",
                reason="execution_session_missing",
                price_source="close",
            ))
            continue
        if day_market["symbol"].astype(str).duplicated().any():
            trace_rows.append(_trace_row(
                record_type="execution_error",
                signal_date=signal_date,
                execution_date=execution_date,
                status="blocked",
                reason="duplicate_symbol_execution_bar",
                price_source="close",
            ))
            continue
        if "close" not in day_market.columns:
            trace_rows.append(_trace_row(
                record_type="execution_error",
                signal_date=signal_date,
                execution_date=execution_date,
                status="blocked",
                reason="execution_close_column_missing",
                price_source="close",
            ))
            continue

        market_symbols = set(day_market["symbol"].astype(str))
        held_symbols = {
            str(position.symbol)
            for position in broker.query_positions()
            if int(position.available_shares) + int(position.frozen_shares) > 0
        }
        desired_active = {
            str(symbol)
            for symbol, weight in weights.items()
            if pd.notna(weight) and abs(float(weight)) > manager.config.negligible_weight
        }
        required_symbols = held_symbols | desired_active
        missing_bars = sorted(required_symbols - market_symbols)
        if missing_bars:
            for symbol in missing_bars:
                trace_rows.append(_trace_row(
                    record_type="execution_error",
                    signal_date=signal_date,
                    execution_date=execution_date,
                    status="blocked",
                    reason="missing_execution_bar",
                    symbol=symbol,
                    price_source="close",
                ))
            continue

        close_by_symbol = pd.to_numeric(
            day_market.set_index(day_market["symbol"].astype(str))["close"],
            errors="coerce",
        )
        close_of = close_by_symbol.to_dict()  # one bar per symbol, checked above
        invalid_required = sorted(
            symbol for symbol in required_symbols
            if symbol not in close_of
            or not math.isfinite(float(close_of[symbol]))
            or float(close_of[symbol]) <= 0
        )
        if invalid_required:
            for symbol in invalid_required:
                trace_rows.append(_trace_row(
                    record_type="execution_error",
                    signal_date=signal_date,
                    execution_date=execution_date,
                    status="blocked",
                    reason="invalid_execution_close",
                    symbol=symbol,
                    price_source="close",
                ))
            continue

        # Advance T+1 inventory on valuation sessions as well as execution days.
        broker.advance_trading_day()
        if config.fix_cross_day_order_dedup:
            manager.reset_daily_counters()
        # Raw-price panels carry dated corporate-action credits; without them an
        # ex-rights date would be booked as a loss on every held name.
        session_clock["date"] = execution_date
        _apply_corporate_actions(
            broker, day_market, execution_date=execution_date, audit_rows=ca_rows,
            tax_lots=tax_lots,
        )
        if signal_date is not None:  # orders exist only on execution sessions
            broker.set_market_state(day_market.to_dict("records"))
        prices = close_by_symbol.dropna()
        prices = prices[prices > 0]
        if prices.empty:
            trace_rows.append(_trace_row(
                record_type="execution_error",
                signal_date=signal_date,
                execution_date=execution_date,
                status="blocked",
                reason="no_valid_execution_prices",
                price_source="close",
            ))
            continue
        price_of = prices.to_dict()

        states = []
        manager.last_skipped_orders.clear()
        if signal_date is not None:
            current_weights = _current_weights(broker, price_of)
            signal_weights = weights.astype(float)
            if exposure_policy is not None:
                signal_weights = signal_weights * _exposure_multiplier(
                    exposure_policy, account_obs, signal_date, execution_date, exposure_rows,
                )
            adjusted = _apply_st_policy(signal_weights, current_weights, day_market, config)
            nav = _mark_to_market_nav(broker, price_of)
            day_signal_id = f"bt-sig-{signal_date:%Y%m%d}-exec-{execution_date:%Y%m%d}"
            states = manager.reconcile(adjusted, prices, nav, signal_id=day_signal_id)


        for skipped in manager.last_skipped_orders:
            skipped_row = {
                "trade_date": execution_date,
                "signal_date": signal_date,
                "execution_date": execution_date,
                "price_source": "close",
                **skipped,
            }
            skipped_rows.append(skipped_row)
            trace_rows.append(_trace_row(
                record_type="skip",
                signal_date=signal_date,
                execution_date=execution_date,
                status="skipped",
                reason=str(skipped.get("reason") or ""),
                symbol=str(skipped.get("symbol") or ""),
                client_order_id="",
                price_source="close",
                reference_price=skipped.get("reference_price"),
                target_weight=skipped.get("target_weight"),
            ))

        for state in states:
            order = broker.order_objects.get(state.client_order_id)
            fill = broker.fills_by_client_order_id.get(state.client_order_id)
            row: dict[str, object] = {
                "trade_date": execution_date,
                "signal_date": signal_date,
                "execution_date": execution_date,
                "price_source": "close",
                "client_order_id": state.client_order_id,
                "status": state.status.value,
                "filled_quantity": state.filled_quantity,
                "avg_price": state.avg_price,
                "last_message": state.last_message,
            }
            if fill is not None:
                row |= {
                    "commission": float(fill.commission),
                    "stamp_duty": float(fill.stamp_duty),
                    "transfer_fee": float(fill.transfer_fee),
                    "impact_cost": float(fill.impact_cost),
                    "total_cost": float(
                        fill.commission
                        + fill.stamp_duty
                        + fill.transfer_fee
                        + fill.impact_cost
                    ),
                }
            if order is not None:
                row |= {
                    "symbol": order.symbol,
                    "side": order.side.value,
                    "quantity": order.quantity,
                    "reference_price": order.price,
                }
            order_rows.append(row)
            trace_rows.append(_trace_row(
                record_type="order",
                signal_date=signal_date,
                execution_date=execution_date,
                status=state.status.value,
                reason=str(state.last_message or ""),
                symbol="" if order is None else str(order.symbol),
                client_order_id=str(state.client_order_id),
                price_source="close",
                reference_price=None if order is None else order.price,
                target_weight=None if order is None else float(adjusted.get(order.symbol, 0.0)),
            ))
            if state.status.value in ("rejected", "cancelled", "partial"):
                risk_events.append(
                    {
                        "trade_date": str(execution_date),
                        "signal_date": str(signal_date),
                        "execution_date": str(execution_date),
                        "event_type": f"order_{state.status.value}",
                        "client_order_id": state.client_order_id,
                        "symbol": getattr(order, "symbol", None) if order else None,
                        "reason": state.last_message,
                        "filled_quantity": state.filled_quantity,
                    }
                )
        for skipped in manager.last_skipped_orders:
            risk_events.append(
                {
                    "trade_date": str(execution_date),
                    "signal_date": str(signal_date),
                    "execution_date": str(execution_date),
                    "event_type": "order_skipped",
                    "symbol": skipped.get("symbol"),
                    "side": skipped.get("side"),
                    "reason": skipped.get("reason"),
                    "target_weight": skipped.get("target_weight"),
                }
            )

        nav_after = _mark_to_market_nav(broker, price_of)
        nav_rows.append((execution_date, nav_after))
        if exposure_policy is not None:
            account_obs.append(
                (execution_date, float(nav_after), float(nav_after) - float(broker.ledger.cash))
            )
        for position in broker.query_positions():
            price = _position_price(position, price_of)
            row_values = (
                execution_date, signal_date, execution_date, position.symbol,
                position.available_shares, position.frozen_shares,
                (position.available_shares + position.frozen_shares) * price,
            )
            for column, value in zip(position_columns.values(), row_values):
                column.append(value)

    order_audit = pd.DataFrame(order_rows)
    failed = (
        order_audit[order_audit["status"].isin(["rejected", "cancelled"])]
        if not order_audit.empty
        else pd.DataFrame()
    )
    metadata = asdict(config)
    metadata["execution_trace_schema"] = TRACE_SCHEMA_VERSION
    metadata["target_index_semantics"] = "signal_date"
    metadata["execution_price_source"] = "close"
    metadata["valuation_frequency"] = "each_observed_market_session"
    metadata["valuation_window"] = "first_to_last_mapped_execution"
    metadata["calendar_source"] = "observed_market_panel"
    if tax_lots is not None:
        last_session = nav_rows[-1][0] if nav_rows else None
        metadata["dividend_tax"] = {
            "policy": DIVIDEND_TAX_POLICY,
            "dividends_gross_cny": round(tax_lots.dividends_gross, 2),
            "tax_paid_at_sale_cny": round(tax_lots.tax_paid, 2),
            "latent_tax_on_open_lots_cny": (
                round(tax_lots.latent_tax(last_session), 2) if last_session is not None else 0.0
            ),
        }
    extra: dict[str, object] = {}
    if exposure_policy is not None:
        metadata["exposure_policy"] = {
            **exposure_policy.to_dict(),
            "policy_sha256": exposure_policy.sha256,
            "applied_at": "signal_date_close_scales_next_session_target",
        }
        extra = {
            "exposure_decisions": pd.DataFrame(exposure_rows),
            "account_path": pd.DataFrame(
                account_obs, columns=["trade_date", "nav", "invested_value"]
            ),
        }
    return AShareExecutionSimulationResult(
        nav=pd.Series(dict(nav_rows), name="nav").sort_index(),
        order_audit=order_audit,
        position_history=(
            pd.DataFrame(position_columns) if position_columns["symbol"] else pd.DataFrame()
        ),
        failed_order_audit=failed.reset_index(drop=True),
        skipped_order_audit=pd.DataFrame(skipped_rows),
        risk_events=risk_events,
        config=metadata,
        execution_trace=pd.DataFrame(trace_rows),
        corporate_action_audit=pd.DataFrame(ca_rows),
        **extra,
    )


def _exposure_multiplier(
    policy: "ExposurePolicy",
    account_obs: list[tuple[pd.Timestamp, float, float]],
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
    exposure_rows: list[dict[str, object]],
) -> float:
    """Decide at the signal close from session closes ``<= signal_date`` only."""
    from quantagent.risk.exposure_policy import (
        ExposureDecisionRefused,
        account_history_frame,
        decide_exposure,
    )

    history = account_history_frame(
        [row[0] for row in account_obs],
        [row[1] for row in account_obs],
        [row[2] for row in account_obs],
    )
    decision = decide_exposure(history, policy, decision_date=signal_date)
    exposure_rows.append({
        **decision.to_dict(),
        "reasons": ";".join(decision.reasons),
        "execution_date": pd.Timestamp(execution_date).date().isoformat(),
    })
    if not decision.ok:
        raise ExposureDecisionRefused(decision)
    return float(decision.multiplier)


def _next_market_session(signal_date: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    position = int(sessions.searchsorted(pd.Timestamp(signal_date), side="right"))
    if position >= len(sessions):
        return None
    return pd.Timestamp(sessions[position]).normalize()


def _unmapped_trace_for_all_signals(
    target_weight_history: pd.DataFrame,
    *,
    reason: str,
) -> pd.DataFrame:
    rows = []
    for value in pd.to_datetime(target_weight_history.index, errors="coerce"):
        if pd.isna(value):
            continue
        rows.append(_trace_row(
            record_type="session_mapping",
            signal_date=pd.Timestamp(value).normalize(),
            execution_date=None,
            status="unmapped",
            reason=reason,
            price_source="close",
        ))
    return pd.DataFrame(rows)


def _trace_row(
    *,
    record_type: str,
    signal_date: pd.Timestamp | None,
    execution_date: pd.Timestamp | None,
    status: str,
    reason: str,
    symbol: str = "",
    client_order_id: str = "",
    price_source: str = "close",
    reference_price: object = None,
    target_weight: object = None,
) -> dict[str, object]:
    return {
        "record_type": record_type,
        "signal_date": None if signal_date is None else pd.Timestamp(signal_date).normalize(),
        "execution_date": None if execution_date is None else pd.Timestamp(execution_date).normalize(),
        "status": status,
        "reason": reason,
        "symbol": symbol,
        "client_order_id": client_order_id,
        "price_source": price_source,
        "reference_price": reference_price,
        "target_weight": target_weight,
        "execution_timing_semantics": EXECUTION_TIMING_SEMANTICS,
        "trace_schema": TRACE_SCHEMA_VERSION,
    }


_CORPORATE_ACTION_FIELDS = (
    "symbol", "close", "ca_cash_per_share", "ca_share_ratio", "ca_basis", "delisting_writeoff",
)


def _apply_corporate_actions(
    broker: VirtualBroker,
    day_market: pd.DataFrame,
    *,
    execution_date: pd.Timestamp,
    audit_rows: list[dict[str, object]],
    tax_lots: DividendTaxLots | None = None,
) -> None:
    """Credit held positions with the session's dividend cash and bonus shares.

    Only panels that publish ``ca_cash_per_share`` / ``ca_share_ratio`` (the
    certified raw execution panel) trigger this; adjusted legacy panels carry
    neither column and are unaffected. Bonus/transfer shares settle as frozen
    (tradeable next session, as 红股 list the day after the ex-date); the
    fractional remainder is paid as cash in lieu at the session close.
    Dividends are credited gross; with ``tax_lots`` the holding-period
    dividend tax (财税〔2015〕101号) is charged when the lot is sold. A
    ``delisting_writeoff`` row removes a still-held position at zero proceeds.
    """
    if not {"ca_cash_per_share", "ca_share_ratio", "delisting_writeoff"} & set(day_market.columns):
        return
    held = {
        str(position.symbol): position
        for position in broker.query_positions()
        if int(position.available_shares) + int(position.frozen_shares) > 0
    }
    if not held:
        return
    # Every field the loop below reads; the other panel columns are not converted.
    used = [column for column in _CORPORATE_ACTION_FIELDS if column in day_market.columns]
    rows = day_market.loc[day_market["symbol"].astype(str).isin(held), used]
    for row in rows.to_dict("records"):
        # neither "nothing happened" nor "worth nothing" may be assumed of a value that is not there
        for name in ("delisting_writeoff", "ca_cash_per_share", "ca_share_ratio"):
            if name in row and (pd.isna(row[name]) or not math.isfinite(row[name])):
                raise ValueError(f"{name} is missing for the held {row['symbol']} on {execution_date}")
        if bool(row.get("delisting_writeoff", False)):
            symbol = str(row["symbol"])
            position = held[symbol]
            shares = int(position.available_shares) + int(position.frozen_shares)
            close = float(row.get("close") or 0.0)
            broker.ledger.positions.pop(symbol, None)
            if tax_lots is not None:
                tax_lots.write_off(symbol)
            audit_rows.append({
                "trade_date": execution_date, "symbol": symbol, "shares_before": shares,
                "cash_per_share": 0.0, "share_ratio": -1.0, "bonus_shares": -shares,
                "cash_credit": 0.0, "close": close, "basis": "delisting_writeoff",
                "written_off_value": shares * close,
            })
            continue
        cash_per_share = float(row.get("ca_cash_per_share", 0.0))
        share_ratio = float(row.get("ca_share_ratio", 0.0))
        if cash_per_share == 0.0 and share_ratio == 0.0:
            continue
        symbol = str(row["symbol"])
        position = held[symbol]
        shares = int(position.available_shares) + int(position.frozen_shares)
        exact_new = shares * share_ratio
        new_shares = int(math.floor(exact_new + 1e-9))
        close = float(row.get("close") or 0.0)
        credit = shares * cash_per_share + (exact_new - new_shares) * close
        broker.ledger.cash += credit
        if tax_lots is not None:
            tax_lots.dividend(symbol, cash_per_share)
            tax_lots.bonus(symbol, share_ratio)
        total = shares + new_shares
        avg_cost = (
            (float(position.avg_cost) * shares - credit) / total if total else 0.0
        )
        broker.ledger.positions[symbol] = replace(
            position, frozen_shares=int(position.frozen_shares) + new_shares, avg_cost=avg_cost,
        )
        # Not a trace row: the timing trace proves signal->execution mapping and
        # requires a signal date on every record; credits happen on any session.
        audit_rows.append({
            "trade_date": execution_date,
            "symbol": symbol,
            "shares_before": shares,
            "cash_per_share": cash_per_share,
            "share_ratio": share_ratio,
            "bonus_shares": new_shares,
            "cash_credit": credit,
            "close": close,
            "basis": str(row.get("ca_basis", "") or ""),
        })


def _current_weights(broker: VirtualBroker, prices: Mapping[str, float]) -> pd.Series:
    positions = broker.query_positions()
    nav = _mark_to_market_nav(broker, prices)
    values = {
        position.symbol: (position.available_shares + position.frozen_shares) * _position_price(position, prices)
        for position in positions
    }
    return pd.Series(values, dtype=float).div(nav).fillna(0.0) if nav > 0 else pd.Series(dtype=float)


def _mark_to_market_nav(broker: VirtualBroker, prices: Mapping[str, float]) -> float:
    cash = float(broker.ledger.cash)
    value = 0.0
    for position in broker.query_positions():
        shares = position.available_shares + position.frozen_shares
        value += shares * _position_price(position, prices)
    return cash + value


def _position_price(position: object, prices: Mapping[str, float]) -> float:
    fallback = float(getattr(position, "avg_cost", 0.0))
    price_value = prices.get(getattr(position, "symbol", ""), fallback)
    return fallback if pd.isna(price_value) else float(price_value)


def _apply_st_policy(
    target_weights: pd.Series,
    current_weights: pd.Series,
    day_market: pd.DataFrame,
    config: AShareExecutionSimulationConfig,
) -> pd.Series:
    if "is_st" not in day_market.columns:
        return target_weights
    st_symbols = set(day_market.loc[day_market["is_st"].fillna(False).astype(bool), "symbol"].astype(str))
    adjusted = target_weights.copy()
    for symbol in st_symbols:
        current = float(current_weights.get(symbol, 0.0))
        desired = float(adjusted.get(symbol, 0.0))
        if config.block_st_buy and desired > current:
            adjusted.loc[symbol] = current
        if config.max_st_weight >= 0 and desired > config.max_st_weight:
            adjusted.loc[symbol] = min(float(adjusted.get(symbol, 0.0)), max(current, config.max_st_weight))
    return adjusted
