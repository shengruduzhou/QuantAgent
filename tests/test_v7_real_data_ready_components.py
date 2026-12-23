
import pandas as pd

from quantagent.data.providers.base import ProviderRequest
from quantagent.data.providers.policy_web_provider import PolicyWebProvider
from quantagent.data.providers.tradingview_provider import TradingViewPublicProvider
from quantagent.data.providers.v7_research_provider import LocalV7ResearchProvider
from quantagent.fundamental.due_diligence import build_fundamental_due_diligence
from quantagent.v7.schemas import FundamentalScore, FraudRiskScore


def test_local_v7_research_provider_filters_future_rows(tmp_path):
    root = tmp_path / "v7"
    root.mkdir()
    (root / "policies.csv").write_text(
        "document_id,title,body,source,source_level,published_at\n"
        "p1,AI policy,Support GPU,gov,ministry,2026-05-14\n"
        "p2,Future policy,Future leak,gov,ministry,2026-06-01\n",
        encoding="utf-8",
    )
    provider = LocalV7ResearchProvider(root)
    bundle = provider.load_bundle(ProviderRequest("2026-05-01", "2026-05-31"), "2026-05-14")

    assert len(bundle.policies.frame) == 1
    assert bundle.policies.frame.iloc[0]["document_id"] == "p1"
    assert "missing_v7_file" in bundle.fundamentals.warnings[0]


def test_policy_web_provider_degrades_when_network_disabled():
    result = PolicyWebProvider(allow_network=False).fetch_policy_documents(
        ProviderRequest("2026-05-01", "2026-05-31"),
        ["https://www.gov.cn/example.html"],
        as_of_date="2026-05-14",
    )

    assert result.frame.empty
    assert result.quality_score == 0.0
    assert "disabled" in result.warnings[0]


def test_tradingview_public_provider_is_disabled_by_default():
    result = TradingViewPublicProvider(allow_network=False).fetch_public_pages(
        ProviderRequest("2026-05-01", "2026-05-31"),
        ["https://www.tradingview.com/symbols/SSE-600000/"],
        as_of_date="2026-05-14",
    )

    assert result.frame.empty
    assert result.quality_score == 0.0
    assert "disabled" in result.warnings[0]


def test_fundamental_due_diligence_calculates_market_cap_and_discounts_fraud():
    financials = pd.DataFrame(
        [
            {
                "symbol": "600001.SH",
                "report_date": "2026-03-31",
                "close": 20.0,
                "total_share_capital": 1_000_000_000.0,
                "revenue": 100.0,
                "net_income": 8.0,
                "operating_cash_flow": 2.0,
                "total_assets": 180.0,
            }
        ]
    )
    fundamental = FundamentalScore(
        symbol="600001.SH",
        fundamental_score=70.0,
        quality_score=65.0,
        growth_score=60.0,
        valuation_score=45.0,
        earnings_visibility_score=62.0,
        fraud_risk_score=85.0,
        management_risk_score=40.0,
        margin_of_safety=-0.10,
        investment_horizon=120,
        confidence=0.80,
        rationale="synthetic report",
    )
    fraud = FraudRiskScore(
        symbol="600001.SH",
        beneish_m_score=None,
        piotroski_f_score=None,
        altman_z_score=None,
        accruals_quality_score=30.0,
        cashflow_quality_score=25.0,
        receivables_risk_score=80.0,
        inventory_risk_score=40.0,
        related_party_risk_score=20.0,
        regulatory_penalty_score=90.0,
        audit_opinion_score=10.0,
        overall_fraud_risk_score=85.0,
        risk_flags=("high_fraud_risk",),
    )

    report = build_fundamental_due_diligence(financials, [fundamental], [fraud], "2026-05-14")[0]

    assert report.market_cap == 20_000_000_000.0
    assert report.estimated_intrinsic_value_per_share == 18.0
    assert report.confidence < 0.20
    assert "high_fraud_risk" in report.fraud_flags
