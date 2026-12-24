from __future__ import annotations

import pandas as pd
import pytest

import services.quant_api.services.market_data as market_module
from services.quant_api.services.connections import ConnectionManager
from services.quant_api.services.market_data import MarketDataService


class _FakeResult:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame


class _FakeProvider:
    def __init__(self) -> None:
        self.asked: dict[str, object] = {}

    def ticker_search(self, query: str, *, asset_type: str, limit: int) -> pd.DataFrame:
        self.asked["search"] = (query, asset_type, limit)
        return pd.DataFrame([{
            "thscode": "600519.SH",
            "ticker": "600519",
            "name": "贵州茅台",
            "exchange": "SH",
            "asset_type": "a-share",
            "currency": "CNY",
        }])

    def snapshot(self, symbols: tuple[str, ...]) -> pd.DataFrame:
        return pd.DataFrame([{
            "symbol": symbol,
            "ticker": symbol.split(".")[0],
            "last_price": 1500.0,
            "price_change": 15.0,
            "price_change_ratio_pct": 1.01,
            "open": 1488.0,
            "high": 1510.0,
            "low": 1480.0,
            "prev": 1485.0,
            "volume": 1_000_000,
            "amount": 1_500_000_000.0,
            "available_at": pd.Timestamp("2026-08-07 15:00:00"),
        } for symbol in symbols])

    def historical_prices(self, request, *, adjust: str):
        assert request.symbols == ("600519.SH",)
        assert adjust == "forward"
        dates = pd.date_range("2025-08-01", periods=260, freq="B")
        return _FakeResult(pd.DataFrame({
            "symbol": "600519.SH",
            "trade_date": dates,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": [100.0 + index for index in range(len(dates))],
            "volume": 1_000_000,
            "amount": 100_000_000.0,
        }))

    def valuations_snapshot(self, symbols: tuple[str, ...]) -> pd.DataFrame:
        assert symbols == ("600519.SH",)
        return pd.DataFrame([{
            "thscode": "600519.SH",
            "name": "贵州茅台",
            "pe_ttm": 20.5,
            "pe_mrq": 20.1,
            "pb_mrq": 7.2,
            "ps_ttm": 10.3,
            "pcf_ttm": 18.4,
        }])

    def index_daily(self, request):
        dates = pd.date_range("2026-01-01", periods=120, freq="B")
        return _FakeResult(pd.DataFrame({
            "symbol": request.symbols[0],
            "trade_date": dates,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": [100 + index * 0.1 for index in range(len(dates))],
            "volume": 2_000_000,
            "amount": 300_000_000.0,
        }))

    def index_constituents(self, thscode: str) -> pd.DataFrame:
        assert thscode == "881101.TI"
        return pd.DataFrame([
            {"thscode": "600519.SH", "ticker": "600519", "name": "贵州茅台"},
            {"thscode": "000858.SZ", "ticker": "000858", "name": "五粮液"},
            *({"thscode": f"{code:06d}.SZ", "ticker": f"{code:06d}", "name": f"成分 {code}"} for code in range(1, 101)),
        ])

    def get_capability(self, path: str, params=None):
        self.asked["/".join(path.split("/")[-2:])] = params
        if path.endswith("ths-index-list"):
            return {"timestamp": 1, "item": [{"thscode": "881101.TI", "name": "食品饮料"}]}
        if "financials" in path:
            base = {
                "thscode": "600519.SH",
                "period": "annual",
                "fiscal_year": 2025,
                "report_date_ms": 1767110400000,
                "period_end_ms": 1767110400000,
                "currency": "CNY",
            }
            if "income" in path:
                base.update({"operating_income": 180_000_000_000, "net_profit": 90_000_000_000, "parent_holder_net_profit": 86_000_000_000})
            if "balance" in path:
                base.update({"assets_total": 300_000_000_000, "total_debt": 60_000_000_000})
            if "cash-flow" in path:
                base.update({"act_cash_flow_net": 100_000_000_000})
            return {"timestamp": 1, "item": [base]}
        if path.endswith("hot-stock-list"):
            return {"timestamp": 1, "item": [{"thscode": "600519.SH", "name": "贵州茅台", "rank": 1, "heat": "1000", "rank_change": 2}]}
        if path.endswith("skyrocket-list"):
            return {"timestamp": 1, "item": [{"thscode": "000858.SZ", "name": "五粮液", "rank": 1, "heat": "900", "rank_change": 5}]}
        if path.endswith("dragon-tiger-list"):
            return {"timestamp": 1, "trade_date": "2026-08-07", "stock_count": 1, "stock_items": [{"thscode": "600519.SH", "name": "贵州茅台", "net_value": 100_000_000}]}
        if path.endswith("limit-up-pool"):
            return {"timestamp": 1, "pagination": {"total": 1, "page": 1, "size": 200, "pages": 1}, "item": [{"thscode": "603986.SH", "name": "兆易创新", "continue_day_cnt": 2, "continue_day_text": "2连板", "seal_money": 123_000_000, "limit_up_time": "09:34", "limit_up_reason": "存储芯片"}]}
        if path.endswith("limit-up-ladder"):
            return {"timestamp": 1, "window": {"length": 30}, "item": [{"date": "20260807", "boards": {"two_board": [{"thscode": "600519.SH", "name": "贵州茅台", "board_num": 2}]}}]}
        if path.endswith("anomaly-analysis-list"):
            return {"timestamp": 1, "item": [{"stock_name": "贵州茅台", "analysis_content": "测试异动解读", "keyword_list": ["白酒"], "thscode": "600519.SH", "tag_name": "大涨"}]}
        if path.startswith("/api/fund/"):
            return {"item": []}
        raise AssertionError(path)


@pytest.fixture
def provider(monkeypatch) -> _FakeProvider:
    fake = _FakeProvider()
    monkeypatch.setenv("HITHINK_FINANCE_API_KEY", "test-key-not-secret")
    monkeypatch.setattr(market_module, "FuyaoProvider", lambda allow_network: fake)
    return fake


@pytest.fixture
def service(provider: _FakeProvider) -> MarketDataService:
    return MarketDataService(ConnectionManager())


def test_stock_overview_keeps_every_field_in_its_place(service: MarketDataService) -> None:
    result = service.stock_overview("600519.SH")

    assert (result["source"], result["adjustment"], result["name"]) == ("hithink_fuyao", "forward", "贵州茅台")
    assert result["snapshot"] == {
        "symbol": "600519.SH", "ticker": "600519", "lastPrice": 1500.0, "priceChange": 15.0, "changePercent": 1.01,
        "open": 1488.0, "high": 1510.0, "low": 1480.0, "prevClose": 1485.0, "volume": 1_000_000,
        "amount": 1_500_000_000.0, "asOf": "2026-08-07T15:00:00.000",
    }
    assert result["valuation"] == {"peTtm": 20.5, "peMrq": 20.1, "pbMrq": 7.2, "psTtm": 10.3, "pcfTtm": 18.4}
    assert len(result["bars"]) == 260
    assert result["bars"][-1] == {
        "datetime": "2026-07-30T00:00:00.000", "symbol": "600519.SH", "open": 100.0, "high": 102.0, "low": 99.0,
        "close": 359.0, "volume": 1_000_000, "amount": 100_000_000.0,
    }
    assert "test-key-not-secret" not in str(result)
    assert "api_key" not in str(result).lower()


def test_a_stock_never_borrows_the_name_of_another_search_hit(service, provider, monkeypatch) -> None:
    others = pd.DataFrame([{"thscode": "600518.SH", "ticker": "600518", "name": "康美药业", "exchange": "SH"}])
    monkeypatch.setattr(provider, "ticker_search", lambda *_, **__: others)
    assert service.stock_overview("600519.SH")["name"] == "贵州茅台"  # from its own valuation row
    monkeypatch.setattr(provider, "valuations_snapshot", lambda _: pd.DataFrame())
    result = service.stock_overview("600519.SH")
    assert (result["name"], result["ticker"], result["exchange"]) == (None, "600519", None)


def test_market_search_returns_normalized_a_share_identity(service, provider) -> None:
    rows = service.search(" 茅台 ", limit=500)
    assert rows == [{
        "symbol": "600519.SH",
        "ticker": "600519",
        "name": "贵州茅台",
        "exchange": "SH",
        "assetType": "a-share",
        "currency": "CNY",
    }]
    assert provider.asked["search"] == ("茅台", "a-share", 50)


def test_financial_health_preserves_disclosure_fields(service, provider) -> None:
    result = service.financial_health("600519.SH")
    assert result["pitKey"] == "report_date_ms"
    assert result["periodKey"] == "period_end_ms"
    assert result["statements"]["income"][0]["report_date_ms"] == 1767110400000
    assert result["statements"]["income"][0]["operating_income"] == 180_000_000_000
    assert result["statements"]["balance"][0]["assets_total"] == 300_000_000_000
    assert result["statements"]["cashflow"][0]["act_cash_flow_net"] == 100_000_000_000
    annual = {"thscode": "600519.SH", "period": "annual", "limit": 5}
    assert provider.asked == {f"financials/{name}": annual for name in (
        "income-statements", "balance-sheets", "cash-flow-statements")}


def test_index_views_and_constituent_snapshot(service: MarketDataService) -> None:
    assert service.index_catalog("industry")["items"][0]["thscode"] == "881101.TI"
    overview = service.index_overview("881101.TI")
    # Prices are asked for the first 80 members only; the count is of all of them.
    assert (overview["constituentCount"], len(overview["snapshots"])) == (102, 80)
    assert overview["snapshots"][1] == {
        "symbol": "000858.SZ", "name": "五粮液", "lastPrice": 1500.0, "changePercent": 1.01, "amount": 1_500_000_000.0}
    assert len(overview["bars"]) == 120
    assert overview["bars"][-1] == {
        "datetime": "2026-06-17T00:00:00.000", "symbol": "881101.TI", "open": 100.0, "high": 102.0, "low": 99.0,
        "close": 111.9, "volume": 2_000_000, "amount": 300_000_000.0}


def test_market_intelligence_is_composed_from_real_capabilities(service, provider) -> None:
    result = service.market_intelligence()
    assert result["issues"] == []
    assert result["panels"]["hotDay"]["item"][0]["rank"] == 1
    assert result["panels"]["dragonAll"]["stock_count"] == 1
    assert result["panels"]["limitPool"]["pagination"]["total"] == 1
    assert result["panels"]["limitPool"]["item"][0]["continue_day_cnt"] == 2
    assert result["panels"]["limitLadder"]["window"]["length"] == 30
    assert result["panels"]["anomalyList"]["item"][0]["tag_name"] == "大涨"
    assert "test-key-not-secret" not in str(result)
    assert provider.asked == {
        "special-data/hot-stock-list": {"period": "day"}, "special-data/skyrocket-list": {"period": "day"},
        "special-data/dragon-tiger-list": {"board_type": "all"}, "special-data/limit-up-ladder": None,
        "special-data/anomaly-analysis-list": None, "special-data/limit-up-pool": {
            "page": 1, "size": 200, "sort_field": "continue_day_cnt", "sort_dir": "desc"}}


def test_a_fund_is_asked_for_by_its_own_type(service, provider) -> None:
    fund = {"fund_type": "lof", "thscode": "161725.SZ"}
    assert service.fund_overview(" 161725.sz ", fund_type="lof")["symbol"] == "161725.SZ"
    assert provider.asked == {
        "profile/detail": fund, "performance/nav": {**fund, "range": "fyear", "nav_type": "unit,adj"},
        "performance/returns": fund, "portfolio/holdings": fund, "holders/detail": {**fund, "merge_scope": "all"}}
