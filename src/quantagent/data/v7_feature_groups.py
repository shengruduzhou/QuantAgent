"""V7 feature-group registry: which columns belong to which group.

``select_v7_feature_columns`` resolves the columns of an arbitrary frame against
the groups below; it computes nothing and never touches labels or prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Static column catalogues (kept for backwards compatibility)
# ---------------------------------------------------------------------------

SHORT_TERM_FEATURES: tuple[str, ...] = (
    "return_1d",
    "momentum_5d",
    "intraday_return",
    "gap_open_return",
    "volume_zscore_5d",
    "amount_zscore_5d",
    "turnover_rate_5d",
    "fund_flow_5d",
    "news_sentiment_score",
)
MEDIUM_TERM_FEATURES: tuple[str, ...] = (
    "momentum_20d",
    "momentum_60d",
    "volatility_20d",
    "reversal_5d",
    "sector_rotation_score",
    "earnings_revision_score",
    "amount_mean_20d",
    "volume_mean_20d",
    "liquidity_20d",
)
LONG_HORIZON_FEATURES: tuple[str, ...] = (
    "momentum_120d",
    "momentum_252d",
    "trend_strength_252d",
    "drawdown_252d",
    "policy_strength",
    "policy_chain_centrality_120d",
    "macro_industry_phase_120d",
    "macro_credit_cycle_120d",
    "macro_monetary_tailwind_120d",
    "structural_domestic_substitution_120d",
    "structural_bottleneck_120d",
    "exposure_score",
)
FUNDAMENTAL_FEATURES: tuple[str, ...] = (
    "revenue_growth",
    "net_income_growth",
    "gross_margin",
    "net_margin",
    "roe",
    "roa",
    "ocf_to_profit",
    "fcff",
    "quality_score",
    "growth_score",
)
VALUATION_FEATURES: tuple[str, ...] = (
    "pe_ttm",
    "pb",
    "ps_ttm",
    "ev_ebitda",
    "peg",
    "dividend_yield",
    "valuation_history_zscore_120d",
    "valuation_industry_zscore_120d",
    "valuation_margin_of_safety_120d",
)
RISK_FEATURES: tuple[str, ...] = (
    "fraud_risk_score",
    "management_risk_score",
    "debt_to_asset",
    "current_ratio",
    "quick_ratio",
    "regulatory_penalty_score",
    "audit_opinion_score",
    "is_st",
    "is_suspended",
)
LIQUIDITY_FEATURES: tuple[str, ...] = (
    "turnover_rate",
    "amount_mean_20d",
    "free_float_market_cap",
    "market_cap",
    "capacity_proxy_120d",
)
REGIME_FEATURES: tuple[str, ...] = (
    "market_regime_score",
    "volatility_regime",
    "liquidity_regime",
    "breadth_score",
    "drawdown_risk",
    "market_drawdown_120d",
)


V7_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "short_term": SHORT_TERM_FEATURES,
    "medium_term": MEDIUM_TERM_FEATURES,
    "long_horizon": LONG_HORIZON_FEATURES,
    "fundamental": FUNDAMENTAL_FEATURES,
    "valuation": VALUATION_FEATURES,
    "risk": RISK_FEATURES,
    "liquidity": LIQUIDITY_FEATURES,
    "regime": REGIME_FEATURES,
}


# ---------------------------------------------------------------------------
# Real feature-group registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V7FeatureSelection:
    selected: tuple[str, ...]
    group_to_columns: dict[str, tuple[str, ...]] = field(default_factory=dict)


def select_v7_feature_columns(
    frame: pd.DataFrame,
    groups: Iterable[str] = (),
    extra_columns: Iterable[str] = (),
) -> V7FeatureSelection:
    available = set(frame.columns) if frame is not None else set()
    target_groups = tuple(groups) or tuple(V7_FEATURE_GROUPS.keys())
    selected: list[str] = []
    seen: set[str] = set()
    group_map: dict[str, tuple[str, ...]] = {}
    for group in target_groups:
        if group not in V7_FEATURE_GROUPS:
            raise ValueError(f"unknown V7 feature group: {group}")
        present = tuple(c for c in V7_FEATURE_GROUPS[group] if c in available)
        group_map[group] = present
        for column in present:
            if column not in seen:
                seen.add(column)
                selected.append(column)
    for column in extra_columns:
        if column in available and column not in seen:
            seen.add(column)
            selected.append(column)
    return V7FeatureSelection(selected=tuple(selected), group_to_columns=group_map)


__all__ = [
    "V7_FEATURE_GROUPS",
    "V7FeatureSelection",
    "select_v7_feature_columns",
    "SHORT_TERM_FEATURES",
    "MEDIUM_TERM_FEATURES",
    "LONG_HORIZON_FEATURES",
    "FUNDAMENTAL_FEATURES",
    "VALUATION_FEATURES",
    "RISK_FEATURES",
    "LIQUIDITY_FEATURES",
    "REGIME_FEATURES",
]
