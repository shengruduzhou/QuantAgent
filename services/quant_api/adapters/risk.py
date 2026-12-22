from __future__ import annotations

from typing import Any

from quantagent.paper.risk import RiskLimits


def venue_rules() -> list[dict[str, Any]]:
    """The limits the paper venue's RiskEngine actually enforces.

    These used to come from ``V6RiskLimits`` / ``KillSwitchLimits`` - config
    classes no order path reads - so the UI showed a 5% name cap, a 15%
    drawdown switch and a 3% daily-loss switch, all "enabled", while the
    venue enforced 10%, 20% and 20,000 CNY (and, before round 29, never
    evaluated drawdown or daily loss at all).
    """
    limits = RiskLimits()
    venue = "src/quantagent/paper/risk.py"
    return [
        {
            "id": "max_single_name_weight",
            "name": "Single-name weight cap",
            "description": "买入后单票权重上限（paper venue 逐单检查）。",
            "threshold": limits.max_single_name_weight,
            "unit": "fraction_of_equity",
            "enforcedAt": "pre_trade_order",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_industry_weight",
            "name": "Industry weight cap",
            "description": "买入后行业权重上限；缺少行业映射时拒绝买入（industry_unmeasured）。",
            "threshold": limits.max_industry_weight,
            "unit": "fraction_of_equity",
            "enforcedAt": "pre_trade_order_with_sector_map",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_drawdown",
            "name": "Drawdown kill switch",
            "description": "相对历史最高净值的回撤超过阈值后锁定，只允许减仓，需人工解除。",
            "threshold": limits.max_drawdown,
            "unit": "fraction_from_all_time_peak",
            "enforcedAt": "portfolio_after_fill_and_session_open",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_daily_loss",
            "name": "Daily loss kill switch",
            "description": "单个交易日亏损超过开盘权益的该比例后锁定，只允许减仓，需人工解除。",
            "threshold": limits.max_daily_loss_fraction,
            "unit": "fraction_of_session_opening_equity",
            "enforcedAt": "portfolio_after_fill_and_session_open",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_gross_exposure",
            "name": "Gross exposure cap",
            "description": "总敞口/净值上限。",
            "threshold": limits.max_gross_exposure,
            "unit": "fraction_of_equity",
            "enforcedAt": "portfolio_after_fill_and_session_open",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_daily_turnover",
            "name": "Daily turnover cap",
            "description": "按交易所交易日累计的成交额/净值上限（重启后恢复）。",
            "threshold": limits.max_daily_turnover,
            "unit": "fraction_of_equity_per_session",
            "enforcedAt": "pre_trade_order",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_order_notional",
            "name": "Order notional cap",
            "description": "单笔委托金额上限。",
            "threshold": limits.max_order_notional,
            "unit": "cny",
            "enforcedAt": "pre_trade_order",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "max_price_deviation",
            "name": "Fat-finger guard",
            "description": "限价偏离参考价上限。",
            "threshold": limits.max_price_deviation,
            "unit": "fraction_of_reference_price",
            "enforcedAt": "pre_trade_order",
            "enabled": True,
            "codeLocation": venue,
        },
        {
            "id": "t_plus_one_and_price_limits",
            "name": "T+1 / limit / suspension / ST rules",
            "description": "T+1 可卖、涨停不买、跌停不卖、停牌不交易、ST 买入受限。",
            "threshold": None,
            "unit": None,
            "enforcedAt": "venue_instrument_rules",
            "enabled": True,
            "codeLocation": "src/quantagent/paper/broker.py",
        },
    ]
