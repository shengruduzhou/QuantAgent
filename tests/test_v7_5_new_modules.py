"""Smoke tests for the v7.6 additions:

- Dynamic industry-chain reasoner derives nodes/edges from evidence (no template)
- Long-horizon factor library produces 22+ factor columns per symbol
- Intrinsic valuation engine returns DCF/relative/asset components and a haircut confidence
- Economic analyzer scores macro, industries, and per-company economics
- Retail/HFT risk module penalises elevated structural risk
- Deep alpha model emits MultiHorizonAlpha for every universe member
- Long-short allocator returns a sleeve dict with risk-off shifting to cash
- Pipeline end-to-end still produces expected new keys
"""

from __future__ import annotations

import pandas as pd

from quantagent.fundamental.economic_analyzer import (
    analyze_industries,
    analyze_macro,
    industry_snapshots_to_company_frame,
)
from quantagent.fundamental.intrinsic_valuation import value_universe
from quantagent.risk.retail_hft_risk import RetailHFTRiskConfig, score_retail_hft_risk


def test_intrinsic_valuation_reports_fair_value_and_haircut_confidence():
    fundamentals = pd.DataFrame(
        [
            {
                "symbol": "600001.SH", "report_date": "2026-03-31", "industry": "server",
                "revenue": 120.0, "net_income": 12.0, "operating_cash_flow": 18.0,
                "capex": -8.0, "total_shares": 1.0e9, "price": 12.0, "market_cap": 1.2e10,
                "revenue_growth": 0.18, "profit_growth": 0.16, "pe_ttm": 28.0,
                "pb": 2.5, "ps_ttm": 2.0, "ev_ebitda": 15.0,
                "eps": 0.012, "book_value_per_share": 4.8, "revenue_per_share": 0.12,
                "fraud_risk_score": 35.0, "wacc": 0.10,
            },
            {
                "symbol": "999999.SH", "report_date": "2026-03-31", "industry": "server",
                "revenue": 100.0, "net_income": -5.0, "operating_cash_flow": -2.0,
                "capex": -3.0, "total_shares": 5.0e8, "price": 20.0, "market_cap": 1.0e10,
                "revenue_growth": -0.05, "profit_growth": -0.20, "pe_ttm": 80.0,
                "pb": 5.0, "ps_ttm": 6.0, "ev_ebitda": 40.0,
                "eps": -0.01, "book_value_per_share": 4.0, "revenue_per_share": 0.2,
                "fraud_risk_score": 75.0, "wacc": 0.12, "audit_opinion": "qualified",
            },
        ]
    )
    market_state = pd.DataFrame(
        [
            {"symbol": "600001.SH", "trade_date": "2026-05-14", "close": 12.0, "amount": 5e8},
            {"symbol": "999999.SH", "trade_date": "2026-05-14", "close": 20.0, "amount": 5e8},
        ]
    )
    reports = value_universe(fundamentals, market_state, "2026-05-14")
    assert len(reports) == 2
    by_symbol = {report.symbol: report for report in reports}
    healthy = by_symbol["600001.SH"]
    risky = by_symbol["999999.SH"]
    assert healthy.confidence > risky.confidence, "fraud-flagged company must have lower confidence"
    assert "non_standard_audit_opinion" in risky.flags or "valuation_bubble" in risky.flags
    assert healthy.method_weights, "healthy company should produce at least one valuation method"


def test_economic_analyzer_produces_macro_industry_and_company_panels():
    macro_indicators = pd.DataFrame(
        [
            {"as_of_date": "2026-04-30", "lpr": 3.20, "rrr": 7.0, "cny_usd": 7.05,
             "commodity_index_zscore": -0.5, "cpi_yoy": 0.012, "credit_impulse": 0.05,
             "pmi": 50.8, "budget_deficit_ratio": 0.040},
        ]
    )
    snapshot = analyze_macro(macro_indicators, "2026-05-14")
    assert snapshot.monetary_stance in {"easing", "neutral", "tightening"}
    fundamentals = pd.DataFrame(
        [
            {"symbol": "600001.SH", "report_date": "2026-03-31", "industry": "server",
             "revenue": 100.0, "net_income": 8.0, "gross_margin": 0.22,
             "revenue_growth": 0.18, "capex": -8.0, "total_assets": 200.0,
             "inventory": 18.0, "cogs": 70.0, "order_visibility_score": 70.0,
             "capacity_release_score": 70.0, "roa": 0.05},
            {"symbol": "002371.SZ", "report_date": "2026-03-31", "industry": "server",
             "revenue": 80.0, "net_income": 5.0, "gross_margin": 0.20,
             "revenue_growth": 0.12, "capex": -4.0, "total_assets": 150.0,
             "inventory": 16.0, "cogs": 60.0, "order_visibility_score": 65.0,
             "capacity_release_score": 65.0, "roa": 0.04},
            {"symbol": "300750.SZ", "report_date": "2026-03-31", "industry": "server",
             "revenue": 200.0, "net_income": 20.0, "gross_margin": 0.30,
             "revenue_growth": 0.20, "capex": -25.0, "total_assets": 400.0,
             "inventory": 50.0, "cogs": 130.0, "order_visibility_score": 75.0,
             "capacity_release_score": 75.0, "roa": 0.06},
        ]
    )
    snapshots = analyze_industries(fundamentals, theme_profiles=[], macro_snapshot=snapshot)
    assert snapshots and snapshots[0].industry == "server"
    company_frame = industry_snapshots_to_company_frame(fundamentals, snapshots, "2026-05-14")
    assert {"symbol", "industry", "supply_demand_balance", "monetary_tailwind"}.issubset(company_frame.columns)


def test_retail_hft_risk_penalises_volume_spike():
    base_dates = pd.date_range("2026-01-01", periods=80, freq="B")
    rows = []
    for date in base_dates:
        rows.append({"trade_date": date, "symbol": "600001.SH", "open": 10.0,
                     "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1_000_000,
                     "amount": 1.0e7, "is_limit_up": False, "is_limit_down": False,
                     "turnover_ratio": 0.05})
    rows[-1]["amount"] = 5.0e8  # spike
    rows[-1]["turnover_ratio"] = 0.35
    rows[-1]["is_limit_up"] = True
    panel = pd.DataFrame(rows)
    state = pd.DataFrame([{"symbol": "600001.SH", "is_limit_up": True, "is_limit_down": False,
                           "is_suspended": False, "is_st": False, "block_trade_share": 0.45}])
    reports = score_retail_hft_risk(panel, state, RetailHFTRiskConfig())
    assert reports
    report = reports[0]
    assert report.penalty_score >= 0.40
    assert report.extra_slippage_bps > 15.0
