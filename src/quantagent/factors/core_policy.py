"""Column whitelist for ``train-v8-deep --feature-policy core30``."""

from __future__ import annotations

from typing import Iterable


CORE_FEATURE_COLUMNS: tuple[str, ...] = (
    "core_policy_score",
    "core_sentiment_score",
    "fundamental_quality_score",
    "cicc_stock_selection_score",
    "cicc_sector_selection_score",
    "cicc_aggressive_momentum_score",
    "cicc_defensive_quality_score",
    "cicc_liquidity_defense_score",
    "sector_resonance_score",
    "dip_buy_flow_score",
    "old_dealer_risk_score",
    "trend_strength_score",
    "return_1d",
    "momentum_5d",
    "momentum_20d",
    "volatility_20d",
    "amount_mean_20d",
    "volume_mean_20d",
    "intraday_return",
    "first30_return",
    "last30_return",
    "vwap_deviation",
    "intraday_range_pos",
    "net_buy_pressure",
    "volume_concentration",
    "spike_minutes",
    "close30_volume_share",
    "flow_north_total",
    "agent_stock_score",
    "agent_conviction_score",
)


def core_feature_columns(available_columns: Iterable[str]) -> list[str]:
    """Return available core feature columns, capped at 30."""
    available = set(available_columns)
    return [c for c in CORE_FEATURE_COLUMNS if c in available][:30]


__all__ = ["CORE_FEATURE_COLUMNS", "core_feature_columns"]
