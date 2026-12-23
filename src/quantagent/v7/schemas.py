from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from hashlib import sha256
import json
from typing import Any


class SourceType(str, Enum):
    OFFICIAL_POLICY = "official_policy"
    COMPANY_ANNOUNCEMENT = "company_announcement"
    EXCHANGE_DISCLOSURE = "exchange_disclosure"
    FINANCIAL_STATEMENT = "financial_statement"
    INDUSTRY_DATA = "industry_data"
    NEWS = "news"
    RESEARCH_REPORT = "research_report"
    SOCIAL_MEDIA = "social_media"
    MARKET_DATA = "market_data"
    ANALYST_ESTIMATE = "analyst_estimate"
    ALTERNATIVE_DATA = "alternative_data"


class EventType(str, Enum):
    POLICY_SUPPORT = "policy_support"
    SUBSIDY = "subsidy"
    INDUSTRIAL_PLAN = "industrial_plan"
    DEMAND_GROWTH = "demand_growth"
    SUPPLY_SHORTAGE = "supply_shortage"
    ORDER_CONFIRMED = "order_confirmed"
    EARNINGS_GROWTH = "earnings_growth"
    MARGIN_EXPANSION = "margin_expansion"
    VALUATION_REPAIR = "valuation_repair"
    CAPITAL_INFLOW = "capital_inflow"
    SENTIMENT_POSITIVE = "sentiment_positive"
    SENTIMENT_NEGATIVE = "sentiment_negative"
    REGULATORY_PENALTY = "regulatory_penalty"
    FRAUD_RISK = "fraud_risk"
    ACCOUNTING_ANOMALY = "accounting_anomaly"
    LIQUIDITY_RISK = "liquidity_risk"
    THEME_ROTATION = "theme_rotation"
    BUBBLE_WARNING = "bubble_warning"
    NO_TRADE = "no_trade"
    HEDGE_SIGNAL = "hedge_signal"


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    source: str
    source_type: SourceType
    source_authority_level: float
    timestamp: str
    published_at: str
    available_at: str | None = None
    effective_start_date: str | None = None
    effective_end_date: str | None = None
    symbol: str | None = None
    sector: str | None = None
    industry: str | None = None
    theme: str | None = None
    sub_theme: str | None = None
    chain_node: str | None = None
    event_type: EventType = EventType.NO_TRADE
    direction: float = 0.0
    magnitude: float = 0.0
    confidence: float = 0.5
    evidence_quality: float = 0.5
    source_reliability: float = 0.5
    cross_validation_count: int = 0
    decay_half_life: float = 5.0
    horizon_days: int = 5
    rationale: str = ""
    raw_reference: dict[str, Any] = field(default_factory=dict)
    raw_hash: str = ""
    hash: str = ""
    point_in_time_valid: bool = True
    risk_flags: tuple[str, ...] = ()

    def with_hash(self) -> "EvidenceRecord":
        return replace(self, hash=stable_record_hash(self))


@dataclass(frozen=True)
class FundamentalScore:
    symbol: str
    fundamental_score: float
    quality_score: float
    growth_score: float
    valuation_score: float
    earnings_visibility_score: float
    fraud_risk_score: float
    management_risk_score: float
    margin_of_safety: float
    investment_horizon: int
    confidence: float
    rationale: str
    key_risks: tuple[str, ...] = ()
    required_follow_up: tuple[str, ...] = ()
    market_cap: float | None = None
    free_float_market_cap: float | None = None
    pe_ttm: float | None = None
    pb: float | None = None
    ps_ttm: float | None = None
    ev_ebitda: float | None = None
    peg: float | None = None
    industry_valuation_percentile: float | None = None
    history_valuation_percentile: float | None = None
    valuation_bubble_score: float = 0.0


@dataclass(frozen=True)
class FundamentalDueDiligenceReport:
    symbol: str
    as_of_date: str
    price: float | None
    total_shares: float | None
    market_cap: float | None
    free_float_market_cap: float | None
    estimated_intrinsic_value_per_share: float | None
    margin_of_safety: float
    quality_score: float
    growth_score: float
    valuation_score: float
    earnings_visibility_score: float
    fraud_risk_score: float
    confidence: float
    investment_horizon_days: int
    valuation_flags: tuple[str, ...] = ()
    fraud_flags: tuple[str, ...] = ()
    required_follow_up: tuple[str, ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class FraudRiskScore:
    symbol: str
    beneish_m_score: float | None
    piotroski_f_score: float | None
    altman_z_score: float | None
    accruals_quality_score: float | None
    cashflow_quality_score: float | None
    receivables_risk_score: float | None
    inventory_risk_score: float | None
    related_party_risk_score: float | None
    regulatory_penalty_score: float | None
    audit_opinion_score: float | None
    overall_fraud_risk_score: float | None
    risk_flags: tuple[str, ...] = ()
    unknown_components: tuple[str, ...] = ()


def stable_record_hash(record: EvidenceRecord) -> str:
    payload = asdict(record)
    payload["hash"] = ""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return sha256(raw.encode("utf-8")).hexdigest()
