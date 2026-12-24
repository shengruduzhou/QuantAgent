"""StrictBacktestV8 — spec section 9 full-output backtest wrapper.

Wraps the existing :func:`simulate_ashare_target_weights` (T+1 +
limit-up/down + suspension + ST + cost model + risk events) with the
extra metric computation + CSV emission demanded by the spec:

* total_return / annualized_return / max_drawdown / sharpe / calmar /
  volatility / turnover / win_rate / avg_profit_per_trade
* profit_by_stock / profit_by_sector
* selected_stocks.csv / trades.csv / pnl.csv / failed_orders.csv /
  risk_events.json / factor_weights.json / metrics.json

The output bundle is a single :class:`StrictBacktestArtifactSet` so
callers can ``set.write(output_dir)`` and get every file in one place.

Metric semantics v2 use the configured ``initial_cash`` as the NAV baseline.
The earlier implementation started the return series at the first *post-trade*
NAV, which normalized away first-day slippage/fees/PnL.  A backtest now records
the first economic return as ``first_post_trade_nav / initial_cash - 1`` and
includes initial capital in the drawdown path.

This module does NOT model anything new — it is a reporting layer on top of the
existing simulator + cost model. That keeps the PIT / T+1 / cost / slippage
semantics of the upstream layer intact while making the reported performance
path economically complete from initial capital.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from quantagent.backtest.ashare_execution_simulator import (
    AShareExecutionSimulationConfig,
    AShareExecutionSimulationResult,
    simulate_ashare_target_weights,
)
from quantagent.quant_math.performance import max_drawdown, sharpe_ratio
from quantagent.backtest.quarantine import (
    FORENSICS_TRUST_CLASS,
    check_window,
)


METRIC_SEMANTICS_VERSION = "strict_v8_nav_v2_initial_cash"


def quarantine_trust_stamp(dates) -> dict[str, object] | None:
    """Return a forensics trust stamp when any of ``dates`` falls in a
    quarantined window, else None. Metadata only — never blocks execution
    (27 research scripts call run_strict_backtest_v8 directly; the trusted
    fail-closed path is baseline_protocol.evaluate)."""
    if dates is None or len(dates) == 0:
        return None
    start, end = min(dates), max(dates)
    hit = check_window(start, end)
    if hit is None:
        return None
    return {
        "trust_class": FORENSICS_TRUST_CLASS,
        "quarantine_window": f"{hit.start.date()}..{hit.end.date()}",
        "quarantine_reason": hit.reason,
        "quarantine_evidence": hit.evidence,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrictBacktestMetrics:
    total_return: float
    annualized_return: float
    max_drawdown: float
    sharpe: float
    calmar: float
    volatility: float
    turnover: float
    # ── realised round-trip trade statistics (FIFO-matched, net of cost) ──
    win_rate: float                 # fraction of CLOSED trades with net_pnl > 0
    avg_profit_per_trade: float     # mean net realised PnL per closed trade (yuan)
    median_profit_per_trade: float
    profit_factor: float            # gross_profit / gross_loss
    gross_profit: float
    gross_loss: float
    total_cost: float               # all fills: explicit fees + impact + slippage (CNY)
    n_trades: int                   # number of CLOSED round-trip trades
    n_fills: int                    # number of individual fills (was the old n_trades)
    start_date: str
    end_date: str
    #: 0.0 when no NAV series existed, i.e. no backtest ran. The performance
    #: fields are then NaN and must not be ranked against a real trial. See
    #: ensemble/strict_policy_search._score_metrics, which scores such a trial
    #: -inf so a book that never traded cannot win a search.
    evaluated: float = 1.0
    #: Cost breakdown over every fill (open lots included), in CNY. Slippage is
    #: baked into the fill price, so it is measured against the decision
    #: reference price; it used to be absent from ``total_cost`` entirely.
    explicit_fees: float = float("nan")
    impact_cost: float = float("nan")
    slippage_cost: float = float("nan")

    def to_dict(self) -> dict[str, object]:
        return {
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "max_drawdown": self.max_drawdown,
            "sharpe": self.sharpe,
            "calmar": self.calmar,
            "volatility": self.volatility,
            "turnover": self.turnover,
            "win_rate": self.win_rate,
            "avg_profit_per_trade": self.avg_profit_per_trade,
            "median_profit_per_trade": self.median_profit_per_trade,
            "profit_factor": self.profit_factor,
            "gross_profit": self.gross_profit,
            "gross_loss": self.gross_loss,
            "total_cost": self.total_cost,
            "total_cost_basis": "all_fills_explicit_fees_plus_impact_plus_slippage",
            "explicit_fees": self.explicit_fees,
            "impact_cost": self.impact_cost,
            "slippage_cost": self.slippage_cost,
            "n_trades": int(self.n_trades),
            "n_fills": int(self.n_fills),
            "start_date": self.start_date,
            "end_date": self.end_date,
            "evaluated": float(self.evaluated),
            "metric_semantics_version": METRIC_SEMANTICS_VERSION,
            "nav_baseline": "configured_initial_cash",
        }


def _fill_cost_breakdown(order_audit: pd.DataFrame | None) -> tuple[float, float, float]:
    """(explicit fees, impact, slippage) in CNY over every fill.

    A column the audit does not carry is unmeasured, so the corresponding
    component is NaN rather than a flattering 0.
    """
    if order_audit is None or order_audit.empty or "filled_quantity" not in order_audit.columns:
        return 0.0, 0.0, 0.0
    fills = order_audit[pd.to_numeric(order_audit["filled_quantity"], errors="coerce").abs() > 0]
    if fills.empty:
        return 0.0, 0.0, 0.0

    def _sum(column: str) -> float:
        if column not in fills.columns:
            return float("nan")
        return float(pd.to_numeric(fills[column], errors="coerce").sum())

    explicit = _sum("commission") + _sum("stamp_duty") + _sum("transfer_fee")
    impact = _sum("impact_cost")
    if {"reference_price", "avg_price", "side"} <= set(fills.columns):
        quantity = pd.to_numeric(fills["filled_quantity"], errors="coerce").abs()
        reference = pd.to_numeric(fills["reference_price"], errors="coerce")
        executed = pd.to_numeric(fills["avg_price"], errors="coerce")
        direction = np.where(fills["side"].astype(str).str.lower() == "buy", 1.0, -1.0)
        slippage = float(((executed - reference) * direction * quantity).sum(min_count=1))
    else:
        slippage = float("nan")
    return explicit, impact, slippage


def _realized_round_trip_pnl(
    order_audit: pd.DataFrame,
    cost_model: "AShareCostModel | None" = None,
    corporate_actions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """FIFO-match buy/sell fills per symbol into closed round-trip trades.

    Slippage is already baked into ``avg_price`` by the fill simulator; the
    explicit commission / stamp / transfer fees are re-derived here with the
    engine's own :class:`AShareCostModel` (single source of truth) and
    charged to the matched quantity, so ``net_pnl`` is a faithful realised
    PnL per closed trade. Lots still open at the end are left unrealised and
    excluded — the NAV already reflects their mark-to-market.

    ``corporate_actions`` is the simulator's ``corporate_action_audit``. On a
    raw-price panel a 10-for-10 bonus halves the price, so matching fills alone
    booked it as a -50% losing trade and the bonus shares as an unmatched sell
    (round-29 R10-F04). Each credit is applied to the open lots the way the
    simulator applies it to the position: quantity scaled to the new share
    count, the cash credit (dividend + cash in lieu) taken off the lot's cost
    basis. A delisting write-off closes the lots at zero, and dividend tax
    withheld at a sale is charged to the trades that sale closes.
    """
    from collections import deque

    from quantagent.execution.broker_base import OrderSide
    from quantagent.execution.cost_model import AShareCostModel

    cols = ["symbol", "buy_date", "sell_date", "quantity", "buy_price",
            "sell_price", "gross_pnl", "cost", "net_pnl"]
    if order_audit is None or order_audit.empty or "side" not in order_audit.columns:
        return pd.DataFrame(columns=cols)
    cm = cost_model or AShareCostModel()
    f = order_audit[order_audit["filled_quantity"].astype(float).abs() > 0].copy()
    if f.empty:
        return pd.DataFrame(columns=cols)
    f["side"] = f["side"].astype(str).str.lower()
    f["filled_quantity"] = f["filled_quantity"].astype(float).abs()
    f["avg_price"] = pd.to_numeric(f["avg_price"], errors="coerce")
    f = f.dropna(subset=["avg_price"]).sort_values("trade_date", kind="stable")
    ca_events: dict[str, list[dict]] = {}
    sale_tax: dict[tuple[str, object], float] = {}
    if corporate_actions is not None and not corporate_actions.empty:
        for event in corporate_actions.to_dict("records"):
            symbol = str(event.get("symbol"))
            when = pd.Timestamp(event.get("trade_date"))
            if str(event.get("basis") or "") == "dividend_tax":
                key = (symbol, when)
                sale_tax[key] = sale_tax.get(key, 0.0) + float(-(event.get("cash_credit") or 0.0))
            else:
                ca_events.setdefault(symbol, []).append({**event, "trade_date": when})

    def _fee_per_share(audited: float, date: object, side: str, qty: float, price: float) -> float:
        if qty <= 0:
            return 0.0
        if pd.notna(audited) and float(audited) >= 0:
            return float(audited) / qty
        total = cm.calculate(OrderSide(side), int(qty), float(price), trade_date=date)["total"]
        return total / qty

    trades: list[dict] = []

    def _close(sym, lots, qty, price, date, sell_fee_ps, tax_total=0.0) -> None:
        remaining = qty
        while remaining > 1e-9 and lots:
            lot = lots[0]
            matched = min(remaining, lot[0])
            gross = matched * (price - lot[1])
            cost = matched * lot[3] + matched * sell_fee_ps + tax_total * matched / qty
            trades.append({
                "symbol": sym, "buy_date": lot[2], "sell_date": date,
                "quantity": matched, "buy_price": lot[1], "sell_price": price,
                "gross_pnl": gross, "cost": cost, "net_pnl": gross - cost,
            })
            lot[0] -= matched
            remaining -= matched
            if lot[0] <= 1e-9:
                lots.popleft()

    def _apply_credit(lots, event) -> None:
        shares_before = float(event.get("shares_before") or 0.0)
        if shares_before <= 0:
            return
        scale = (shares_before + float(event.get("bonus_shares") or 0.0)) / shares_before
        credit_per_share = float(event.get("cash_credit") or 0.0) / shares_before
        for lot in lots:
            lot[1] = (lot[1] - credit_per_share) / scale
            lot[3] = lot[3] / scale
            lot[0] = lot[0] * scale

    # One pass over the fills, in date order. Selecting each symbol's rows from the
    # whole audit made this quadratic (names x fills).
    audited_cost = (
        pd.to_numeric(f["total_cost"], errors="coerce") if "total_cost" in f.columns
        else pd.Series(np.nan, index=f.index)
    )
    fills_of: dict[str, list[tuple]] = {}
    for sym, *fill in zip(
        f["symbol"].astype(str), f["filled_quantity"], f["avg_price"], f["trade_date"], f["side"], audited_cost,
    ):
        fills_of.setdefault(sym, []).append(tuple(fill))

    for sym in sorted(set(fills_of) | set(ca_events)):
        lots: deque[list[float]] = deque()  # [qty, price, date, buy_fee_per_share]
        # Credits land at the session open (before that session's fills).
        stream = [(pd.Timestamp(e["trade_date"]), 0, e) for e in ca_events.get(sym, [])]
        stream += [(pd.Timestamp(fill[2]), 1, fill) for fill in fills_of.get(sym, [])]
        stream.sort(key=lambda item: (item[0], item[1]))
        for when, kind, item in stream:
            if kind == 0:
                if str(item.get("basis") or "") == "delisting_writeoff":
                    open_qty = sum(lot[0] for lot in lots)
                    if open_qty > 1e-9:
                        _close(sym, lots, open_qty, 0.0, item["trade_date"], 0.0)
                else:
                    _apply_credit(lots, item)
                continue
            qty, price, date, side, audited = item
            if side == "buy":
                lots.append([qty, price, date, _fee_per_share(audited, date, "buy", qty, price)])
            elif side == "sell":
                sell_fee_ps = _fee_per_share(audited, date, "sell", qty, price)
                tax_total = sale_tax.pop((sym, when), 0.0)
                _close(sym, lots, qty, price, date, sell_fee_ps, tax_total)
    return pd.DataFrame(trades, columns=cols)


def _compute_metrics(
    nav: pd.Series,
    order_audit: pd.DataFrame,
    *,
    periods: int = 252,
    initial_nav: float | None = None,
    corporate_actions: pd.DataFrame | None = None,
    realized_trades: pd.DataFrame | None = None,
) -> StrictBacktestMetrics:
    """``realized_trades`` takes the caller's own ``_realized_round_trip_pnl`` of the
    same audit and corporate actions, so that the matching runs once."""
    if nav is None or nav.empty:
        # NaN, not 0.0: no NAV series means no backtest ran, and zeros here are
        # not placeholders but flattering claims. `max_drawdown=0.0` reads as a
        # flawless risk profile rather than an absent one, and `sharpe=0.0` beats
        # every genuinely losing strategy in a ranking. Counts stay 0 because
        # "no trades" is a real observation; the performance ratios are not.
        _nan = float("nan")
        return StrictBacktestMetrics(
            total_return=_nan, annualized_return=_nan, max_drawdown=_nan,
            sharpe=_nan, calmar=_nan, volatility=_nan, turnover=_nan,
            win_rate=_nan, avg_profit_per_trade=_nan, median_profit_per_trade=_nan,
            profit_factor=_nan, gross_profit=_nan, gross_loss=_nan, total_cost=_nan,
            n_trades=0, n_fills=0, start_date="", end_date="",
            evaluated=0.0,
        )
    nav_clean = nav.sort_index().replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if nav_clean.empty:
        # NaN, not 0.0: no NAV series means no backtest ran, and zeros here are
        # not placeholders but flattering claims. `max_drawdown=0.0` reads as a
        # flawless risk profile rather than an absent one, and `sharpe=0.0` beats
        # every genuinely losing strategy in a ranking. Counts stay 0 because
        # "no trades" is a real observation; the performance ratios are not.
        _nan = float("nan")
        return StrictBacktestMetrics(
            total_return=_nan, annualized_return=_nan, max_drawdown=_nan,
            sharpe=_nan, calmar=_nan, volatility=_nan, turnover=_nan,
            win_rate=_nan, avg_profit_per_trade=_nan, median_profit_per_trade=_nan,
            profit_factor=_nan, gross_profit=_nan, gross_loss=_nan, total_cost=_nan,
            n_trades=0, n_fills=0, start_date="", end_date="",
            evaluated=0.0,
        )

    if initial_nav is None:
        base_nav = float(nav_clean.iloc[0])
    else:
        base_nav = float(initial_nav)
        if not np.isfinite(base_nav) or base_nav <= 0:
            raise ValueError("initial_nav must be finite and > 0")

    # The first observation is an economic return from initial capital, not a
    # synthetic zero.  This preserves first-day fees, slippage and PnL.
    daily_ret = nav_clean.pct_change()
    daily_ret.iloc[0] = float(nav_clean.iloc[0] / base_nav - 1.0)
    daily_ret = daily_ret.replace([np.inf, -np.inf], np.nan).dropna()
    n_obs = max(1, len(daily_ret))
    # +1 includes the first trading observation represented by the initial->day1
    # return. Sparse series still use elapsed clock time rather than pretending
    # every observation is an adjacent trading day.
    elapsed_calendar_days = max(1, int((nav_clean.index[-1] - nav_clean.index[0]).days) + 1)
    elapsed_years = max(elapsed_calendar_days / 365.25, 1.0 / periods)
    elapsed_trading_days = max(1, len(pd.bdate_range(nav_clean.index[0], nav_clean.index[-1])))
    obs_per_year = n_obs / elapsed_years
    total_return = float(nav_clean.iloc[-1] / base_nav - 1.0)
    ann_return = float((1.0 + total_return) ** (1.0 / elapsed_years) - 1.0) if elapsed_years > 0 and total_return > -1.0 else -1.0
    if len(daily_ret) >= 2:
        std = float(daily_ret.std(ddof=1))
        sharpe = sharpe_ratio(daily_ret, periods_per_year=obs_per_year) if std > 1e-12 else 0.0
        vol = float(std * (obs_per_year ** 0.5))
    else:
        sharpe = 0.0
        vol = 0.0
    nav_curve = np.concatenate(([base_nav], nav_clean.to_numpy(dtype=float)))
    max_dd = abs(max_drawdown(pd.Series(nav_curve)))
    # `ann_return * 10` is a fabricated stand-in: with no drawdown Calmar is
    # undefined (division by zero), not ten times the return. quant_math's
    # own implementation returns nan here, and republishing a made-up finite
    # value makes a no-drawdown run look like a ranked, comparable result.
    calmar = float(ann_return / max_dd) if max_dd > 1e-9 else float("nan")
    # Turnover proxy: average daily traded value / NAV.
    n_fills = 0
    turnover = 0.0
    if order_audit is not None and not order_audit.empty and "filled_quantity" in order_audit.columns:
        filled = order_audit[order_audit["filled_quantity"].astype(float).abs() > 0]
        if not filled.empty and "avg_price" in filled.columns:
            turnover_value = float(
                (filled["filled_quantity"].astype(float).abs() * filled["avg_price"].astype(float)).sum()
            )
            nav_mean = float((nav_clean.sum() + base_nav) / (len(nav_clean) + 1))
            turnover = turnover_value / max(1.0, nav_mean) / max(1, elapsed_trading_days)
            n_fills = int(len(filled))

    # Realised round-trip trade statistics (FIFO-matched, net of cost).
    rt = (
        realized_trades if realized_trades is not None
        else _realized_round_trip_pnl(order_audit, corporate_actions=corporate_actions)
    )
    if not rt.empty:
        net = rt["net_pnl"].astype(float)
        n_trades = int(len(net))
        win_rate = float((net > 0).mean())
        avg_profit = float(net.mean())
        median_profit = float(net.median())
        gross_profit = float(net[net > 0].sum())
        gross_loss = float(-net[net < 0].sum())
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (
            float("inf") if gross_profit > 0 else 0.0
        )
    else:
        n_trades = 0
        win_rate = avg_profit = median_profit = 0.0
        gross_profit = gross_loss = profit_factor = 0.0
    explicit_fees, impact_cost, slippage_cost = _fill_cost_breakdown(order_audit)
    total_cost = explicit_fees + impact_cost + slippage_cost

    return StrictBacktestMetrics(
        explicit_fees=explicit_fees,
        impact_cost=impact_cost,
        slippage_cost=slippage_cost,
        total_return=total_return,
        annualized_return=ann_return,
        max_drawdown=max_dd,
        sharpe=sharpe,
        calmar=calmar,
        volatility=vol,
        turnover=turnover,
        win_rate=win_rate,
        avg_profit_per_trade=avg_profit,
        median_profit_per_trade=median_profit,
        profit_factor=profit_factor,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        total_cost=total_cost,
        n_trades=n_trades,
        n_fills=n_fills,
        start_date=str(nav_clean.index[0]) if len(nav_clean) else "",
        end_date=str(nav_clean.index[-1]) if len(nav_clean) else "",
    )


def _profit_by_stock(realized_trades: pd.DataFrame, order_audit: pd.DataFrame) -> pd.DataFrame:
    """Per-stock realised PnL attribution using the same FIFO trade ledger.

    Earlier v8 reports used signed traded value as ``pnl_proxy``. That was
    useful for checking cash-flow direction, but it is not a PnL measure and
    can mis-rank stocks when a book still has open lots. The report now uses
    closed round-trip trades net of engine costs; the legacy ``pnl_proxy``
    column is retained as an alias for compatibility with existing readers.
    """
    cols = [
        "symbol", "n_trades", "n_fills", "quantity", "gross_pnl", "cost",
        "net_pnl", "win_rate", "avg_profit_per_trade", "pnl_proxy",
    ]
    if realized_trades is None or realized_trades.empty:
        if order_audit is None or order_audit.empty:
            return pd.DataFrame(columns=cols)
        filled = order_audit[order_audit["filled_quantity"].astype(float).abs() > 0]
        if filled.empty:
            return pd.DataFrame(columns=cols)
        grp = filled.groupby("symbol")
        out = pd.DataFrame({
            "symbol": grp["symbol"].first(),
            "n_trades": 0,
            "n_fills": grp.size(),
            "quantity": 0.0,
            "gross_pnl": 0.0,
            "cost": 0.0,
            "net_pnl": 0.0,
            "win_rate": 0.0,
            "avg_profit_per_trade": 0.0,
            "pnl_proxy": 0.0,
        }).reset_index(drop=True)
        return out.sort_values("net_pnl", ascending=False)

    rt = realized_trades.copy()
    rt["net_pnl"] = pd.to_numeric(rt["net_pnl"], errors="coerce").fillna(0.0)
    rt["gross_pnl"] = pd.to_numeric(rt["gross_pnl"], errors="coerce").fillna(0.0)
    rt["cost"] = pd.to_numeric(rt["cost"], errors="coerce").fillna(0.0)
    rt["quantity"] = pd.to_numeric(rt["quantity"], errors="coerce").fillna(0.0)
    grp = rt.groupby("symbol")
    out = pd.DataFrame({
        "symbol": grp["symbol"].first(),
        "n_trades": grp.size(),
        "quantity": grp["quantity"].sum(),
        "gross_pnl": grp["gross_pnl"].sum(),
        "cost": grp["cost"].sum(),
        "net_pnl": grp["net_pnl"].sum(),
        "win_rate": grp["net_pnl"].apply(lambda s: float((s > 0).mean()) if len(s) else 0.0),
        "avg_profit_per_trade": grp["net_pnl"].mean(),
    }).reset_index(drop=True)

    if order_audit is not None and not order_audit.empty:
        filled = order_audit[order_audit["filled_quantity"].astype(float).abs() > 0]
        fills = (
            filled.groupby("symbol").size().rename("n_fills").reset_index()
            if not filled.empty else pd.DataFrame(columns=["symbol", "n_fills"])
        )
        out = out.merge(fills, on="symbol", how="left")
    else:
        out["n_fills"] = 0
    out["n_fills"] = out["n_fills"].fillna(0).astype(int)
    out["pnl_proxy"] = out["net_pnl"]
    return out[cols].sort_values("net_pnl", ascending=False).reset_index(drop=True)


def _profit_by_sector(
    by_stock: pd.DataFrame,
    sector_map: pd.DataFrame | None,
) -> pd.DataFrame:
    if by_stock is None or by_stock.empty:
        return pd.DataFrame(columns=["sector_level_1", "n_trades", "n_fills", "gross_pnl", "cost", "net_pnl", "pnl_proxy"])
    if sector_map is None or sector_map.empty or "sector_level_1" not in sector_map.columns:
        return pd.DataFrame(columns=["sector_level_1", "n_trades", "n_fills", "gross_pnl", "cost", "net_pnl", "pnl_proxy"])
    sm = sector_map.copy()
    sm["symbol"] = sm["symbol"].astype(str)
    by_stock = by_stock.copy()
    by_stock["symbol"] = by_stock["symbol"].astype(str)
    joined = by_stock.merge(
        sm[["symbol", "sector_level_1"]].drop_duplicates("symbol"),
        on="symbol", how="left",
    )
    joined["sector_level_1"] = joined["sector_level_1"].fillna("UNKNOWN")
    return (
        joined.groupby("sector_level_1")
        .agg(
            n_trades=("n_trades", "sum"),
            n_fills=("n_fills", "sum"),
            gross_pnl=("gross_pnl", "sum"),
            cost=("cost", "sum"),
            net_pnl=("net_pnl", "sum"),
            pnl_proxy=("pnl_proxy", "sum"),
        )
        .reset_index()
        .sort_values("net_pnl", ascending=False)
    )


# ---------------------------------------------------------------------------
# Artifact bundle

def _json_safe(payload: dict[str, object]) -> dict[str, object]:
    """Replace non-finite floats with None so the result is valid JSON.

    NaN means "not measured" here; ``null`` is its JSON spelling. Emitting the
    bare ``NaN`` token instead produces a file that strict parsers reject and
    lenient ones silently mis-handle -- which would turn an honest "unevaluated"
    signal back into an absent one.
    """
    out: dict[str, object] = {}
    for key, value in payload.items():
        if isinstance(value, float) and not math.isfinite(value):
            out[key] = None
        else:
            out[key] = value
    return out

# ---------------------------------------------------------------------------

@dataclass
class StrictBacktestArtifactSet:
    metrics: StrictBacktestMetrics
    nav: pd.Series
    daily_pnl: pd.DataFrame
    selected_stocks: pd.DataFrame
    trades: pd.DataFrame
    failed_orders: pd.DataFrame
    risk_events: list[dict]
    profit_by_stock: pd.DataFrame
    profit_by_sector: pd.DataFrame
    realized_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    factor_weights: dict[str, float] = field(default_factory=dict)
    config: dict[str, object] = field(default_factory=dict)
    # Set when the simulated window overlaps a quarantined holdout: merged into
    # metrics.json so direct callers cannot emit trusted-looking numbers there.
    trust_stamp: dict[str, object] | None = None
    # Dividend cash / bonus shares the simulator credited (raw execution panels
    # only). Kept in memory for callers that report on it.
    corporate_action_audit: pd.DataFrame | None = None
    # Opt-in exposure policy (round 30): its per-signal decision records and
    # the account history it read. None when no policy was applied.
    exposure_decisions: pd.DataFrame | None = None
    account_path: pd.DataFrame | None = None

    def write(self, output_dir: str | Path) -> dict[str, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        paths["metrics"] = out / "metrics.json"
        metrics_payload = _json_safe(self.metrics.to_dict())
        if self.trust_stamp:
            metrics_payload.update(self.trust_stamp)
        paths["metrics"].write_text(
            # allow_nan=False: an unevaluated backtest now reports NaN rather
            # than a flattering 0.0, and json.dumps would otherwise emit a bare
            # `NaN` token, which is not valid JSON. Readers that swallow the
            # parse error degrade silently to "no metrics"; readers that do not
            # simply break. Missing values serialise as null instead.
            json.dumps(metrics_payload, indent=2, default=str, allow_nan=False),
            encoding="utf-8",
        )
        paths["nav"] = out / "nav.csv"
        self.nav.to_frame("nav").to_csv(paths["nav"], index_label="trade_date")
        paths["pnl"] = out / "pnl.csv"
        self.daily_pnl.to_csv(paths["pnl"], index=False)
        paths["selected_stocks"] = out / "selected_stocks.csv"
        self.selected_stocks.to_csv(paths["selected_stocks"], index=False)
        paths["trades"] = out / "trades.csv"
        self.trades.to_csv(paths["trades"], index=False)
        paths["failed_orders"] = out / "failed_orders.csv"
        self.failed_orders.to_csv(paths["failed_orders"], index=False)
        paths["risk_events"] = out / "risk_events.json"
        paths["risk_events"].write_text(
            json.dumps(self.risk_events, indent=2, default=str),
            encoding="utf-8",
        )
        paths["realized_trades"] = out / "realized_trades.csv"
        self.realized_trades.to_csv(paths["realized_trades"], index=False)
        paths["profit_by_stock"] = out / "profit_by_stock.csv"
        self.profit_by_stock.to_csv(paths["profit_by_stock"], index=False)
        paths["profit_by_sector"] = out / "profit_by_sector.csv"
        self.profit_by_sector.to_csv(paths["profit_by_sector"], index=False)
        paths["factor_weights"] = out / "factor_weights.json"
        paths["factor_weights"].write_text(
            json.dumps(self.factor_weights, indent=2, default=str),
            encoding="utf-8",
        )
        if self.exposure_decisions is not None:
            paths["exposure_decisions"] = out / "exposure_decisions.csv"
            self.exposure_decisions.to_csv(paths["exposure_decisions"], index=False)
        if self.account_path is not None:
            paths["account_path"] = out / "account_path.csv"
            self.account_path.to_csv(paths["account_path"], index=False)
        return paths


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------

def run_strict_backtest_v8(
    target_weights: pd.DataFrame,
    market_panel: pd.DataFrame,
    *,
    sector_map: pd.DataFrame | None = None,
    factor_weights: Mapping[str, float] | None = None,
    config: AShareExecutionSimulationConfig | None = None,
    exposure_policy=None,
) -> StrictBacktestArtifactSet:
    """Run the existing strict simulator + emit the full v8 report bundle.

    ``exposure_policy`` is opt-in (round 30, risk.exposure_policy): the gross
    multiplier decided at each signal close scales that signal's target. With
    ``None`` the canonical path is unchanged.
    """
    cfg = config or AShareExecutionSimulationConfig()
    # Non-blocking quarantine check (P-G): warn + stamp, never alter execution.
    trust_stamp = quarantine_trust_stamp(
        pd.to_datetime(target_weights.index) if target_weights is not None and len(target_weights) else None
    )
    if trust_stamp:
        import sys as _sys
        print(
            f"[strict_v8] QUARANTINE WARNING: simulated window overlaps quarantined "
            f"holdout {trust_stamp['quarantine_window']} — results are "
            f"{trust_stamp['trust_class']}, NOT trusted evaluation evidence "
            f"(see {trust_stamp['quarantine_evidence']}).",
            file=_sys.stderr, flush=True,
        )
    if exposure_policy is None:
        sim: AShareExecutionSimulationResult = simulate_ashare_target_weights(
            target_weights, market_panel, cfg,
        )
    else:
        sim = simulate_ashare_target_weights(
            target_weights, market_panel, cfg, exposure_policy=exposure_policy,
        )
    ca_audit = getattr(sim, "corporate_action_audit", None)
    realized_trades = _realized_round_trip_pnl(sim.order_audit, corporate_actions=ca_audit)
    metrics = _compute_metrics(
        sim.nav, sim.order_audit, initial_nav=cfg.initial_cash, corporate_actions=ca_audit,
        realized_trades=realized_trades,
    )
    by_stock = _profit_by_stock(realized_trades, sim.order_audit)
    by_sector = _profit_by_sector(by_stock, sector_map)

    nav_series = sim.nav.copy() if sim.nav is not None else pd.Series(dtype=float)
    if not nav_series.empty:
        daily_return = nav_series.pct_change()
        daily_return.iloc[0] = float(nav_series.iloc[0] / cfg.initial_cash - 1.0)
        daily_pnl = daily_return.rename("daily_return").to_frame()
        daily_pnl["nav"] = nav_series.values
        daily_pnl = daily_pnl.reset_index().rename(columns={"index": "trade_date"})
    else:
        daily_pnl = pd.DataFrame(columns=["trade_date", "daily_return", "nav"])

    # selected_stocks = unique symbols with at least one filled order
    if sim.order_audit is not None and not sim.order_audit.empty:
        filled = sim.order_audit[sim.order_audit["filled_quantity"].astype(float).abs() > 0]
        if not filled.empty:
            selected = (
                filled.groupby("symbol")
                .agg(first_filled=("trade_date", "min"),
                     last_filled=("trade_date", "max"),
                     n_fills=("symbol", "size"))
                .reset_index()
            )
        else:
            selected = pd.DataFrame(columns=["symbol", "first_filled", "last_filled", "n_fills"])
    else:
        selected = pd.DataFrame(columns=["symbol", "first_filled", "last_filled", "n_fills"])

    trades = sim.order_audit.copy() if sim.order_audit is not None else pd.DataFrame()
    failed = sim.failed_order_audit.copy() if sim.failed_order_audit is not None else pd.DataFrame()
    artifact_config = dict(sim.config or {})
    artifact_config["metric_semantics_version"] = METRIC_SEMANTICS_VERSION
    artifact_config["nav_baseline"] = "configured_initial_cash"

    return StrictBacktestArtifactSet(
        metrics=metrics,
        nav=nav_series,
        daily_pnl=daily_pnl,
        selected_stocks=selected,
        trades=trades,
        failed_orders=failed,
        risk_events=list(sim.risk_events) if sim.risk_events else [],
        profit_by_stock=by_stock,
        profit_by_sector=by_sector,
        realized_trades=realized_trades,
        factor_weights=dict(factor_weights or {}),
        config=artifact_config,
        trust_stamp=trust_stamp,
        corporate_action_audit=getattr(sim, "corporate_action_audit", None),
        exposure_decisions=(sim.exposure_decisions if exposure_policy is not None else None),
        account_path=(sim.account_path if exposure_policy is not None else None),
    )


__all__ = [
    "METRIC_SEMANTICS_VERSION",
    "StrictBacktestArtifactSet",
    "StrictBacktestMetrics",
    "run_strict_backtest_v8",
]
