from __future__ import annotations

from typing import Any

from quantagent.paper.risk import RiskLimits


def venue_rules() -> list[dict[str, Any]]:
    """The limits the paper venue's RiskEngine enforces, with its code defaults.

    The running account may be configured differently; its own limits come with
    ``/api/paper/account`` and win over these.
    """
    limits = RiskLimits()
    rules = [
        ("max_single_name_weight", "一只股票占净值", "买入后一只股票占净值的比例，逐笔检查。", limits.max_single_name_weight, "fraction"),
        ("max_industry_weight", "一个行业占净值", "买入后一个行业占净值的比例；没有行业归属时拒绝全部买入。", limits.max_industry_weight, "fraction"),
        ("max_gross_exposure", "全部持仓占净值", "全部持仓占净值的比例，成交后和开盘时检查。", limits.max_gross_exposure, "fraction"),
        ("max_drawdown", "回撤熔断", "从历史最高净值回落超过这个比例后只能减仓，需要人工解除。", limits.max_drawdown, "fraction"),
        # A session-scoped halt, not a latch (RiskEngine.check_portfolio).
        ("max_daily_loss", "单日亏损", "亏损超过开盘净值的这个比例后，当日停止买入，下一个交易日恢复。", limits.max_daily_loss_fraction, "fraction"),
        ("max_daily_turnover", "当日换手", "当日成交额占净值的比例，逐笔检查，重启不清零。", limits.max_daily_turnover, "fraction"),
        ("max_order_notional", "单笔金额", "一笔委托的金额。", limits.max_order_notional, "cny"),
        ("max_price_deviation", "报价偏离", "限价偏离参考价的比例。", limits.max_price_deviation, "fraction"),
        ("t_plus_one_and_price_limits", "交易规则", "T+1 可卖数量、涨停不买、跌停不卖、停牌不交易、不买 ST。", None, None),
    ]
    return [dict(zip(("id", "label", "description", "threshold", "unit"), rule)) for rule in rules]
