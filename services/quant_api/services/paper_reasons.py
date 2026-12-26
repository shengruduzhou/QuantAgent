"""Why a paper order was not (wholly) filled, in plain words.

The venue, the order manager and the risk engine each say it in their own way; the ledger keeps what they said, and
this is the one place that translates it. A reason nobody has written down here is shown as it is, never dropped."""

from __future__ import annotations

REASONS: dict[str, str] = {
    # Before it is accepted
    "not_in_panel": "本机日行情里没有这只股票，不能下单",
    "invalid_lot": "股数不合规：买入按 100 股一手，只有一次卖出全部持仓时才能带零股",
    "delisted": "这只股票已经退市，不能下单",
    "not_ordered_yet": "{0}还不能下单：它们的日行情还没有通过验收",
    "more_than_held": "卖不了这么多：持有 {0} 股，其中可卖 {1} 股；算上更早的交易日还在等待的买入也不够",
    "leaving": "公司已公告退市整理期，不接受买入；持有的可以卖出，到期还没卖的按 0 核销",
    "notices_unreadable": "读不到公司的退市整理期公告，不知道哪些股票即将退市，所以不接受买入；卖出不受影响",
    "signal_reused": "这个信号编号已经用在另一笔委托上；同一个信号只能下一笔",
    "session_mismatch": "委托只能针对下一个交易日",
    "calendar_unreadable": "交易日历读不出来，或没有覆盖到下一个交易日，无法确定委托是哪一天的",
    "too_late_to_cancel": "收盘集合竞价已经开始，不能再撤",
    "read_only": "另一个进程持有这个账户的写锁。本服务只知道自己启动时的持仓和限额，所以不显示账户",
    "not_cancellable": "委托已经处理完，不能再撤",
    # On its session
    "market_data_unavailable": "那天没有这只股票的行情：停牌，或数据缺失",
    "market_data_invalid": "那天的行情不完整：价格、成交量或 ST 证据缺失",
    "limit_up": "收盘封涨停，买不到",
    "limit_down": "收盘封跌停，卖不出",
    "suspended": "当天停牌",
    "st_buy": "ST 股票不允许买入",
    "limit_not_reached": "那天的成交价没有达到限价",
    "volume_cap": "超过当天成交量的 10%，只成交了一部分，其余作废",
    "no_liquidity": "那天几乎没有成交量",
    "limit_outside_band": "限价超出当天的涨跌停范围",
    "not_settled": "可卖的股数不够：没有持有这么多，或者是当天才买的",
    "too_many_orders": "同一只股票同一天的委托太多",
    "outside_session": "不在交易时段内",
    # The limits of the account
    "kill_switch": "熔断已触发，不接受买入",
    "daily_loss_halt": "当日亏损超过上限，当天停止买入",
    "order_notional": "超过单笔金额上限",
    "order_shares": "超过单笔股数上限",
    "fat_finger": "限价离上一个收盘价太远",
    "stale_data": "行情已经过时",
    "participation": "超过当天的全部成交量",
    "book_priceable": "有持仓没有价格，算不出占比",
    "cash_available": "现金不够",
    "single_name_weight": "超过一只股票占净值的上限",
    "industry_weight": "超过一个行业占净值的上限",
    "industry_unmeasured": "这只股票没有行业归属，算不出一个行业占多少",
    "position_available": "可卖的股数不够：没有持有这么多，或者是当天才买的",
    "daily_turnover": "超过当日换手上限",
    "duplicate_order": "同一笔委托重复提交",
    # How it ended otherwise
    "operator_cancel": "你撤回了这笔委托",
    "interrupted": "处理到一半时程序中断，没有成交。需要的话请重新下单",
    "rest_interrupted": "处理到一半时程序中断，没有成交的部分作废",
    "order_failed": "处理这一笔时出错，没有成交的部分作废；其他委托照常处理",
}

#: What the venue and the order manager say, by a part of it; the first match counts.
_SAID: tuple[tuple[str, str], ...] = (
    ("kill switch active", "kill_switch"),
    ("market_data_invalid", "market_data_invalid"),
    ("outside a tradable session phase", "outside_session"),
    ("security is suspended", "suspended"),
    ("locked at limit up", "limit_up"),
    ("locked at limit down", "limit_down"),
    ("T+1: shares bought today", "not_settled"),
    ("ST buy blocked", "st_buy"),
    ("minimum lot", "invalid_lot"),
    ("exceeds the price ceiling", "limit_outside_band"),
    ("below the price floor", "limit_outside_band"),
    ("exceeds the T+1-settled", "not_settled"),
    ("submitted orders this session", "too_many_orders"),
    ("quantity", "invalid_lot"),
    ("is available", "cash_available"),
    ("nothing was executed", "interrupted"),
    ("order_failed", "order_failed"),
)
_RISK = "portfolio risk rejected: "


def reason(code: str, *values: str) -> dict[str, str]:
    """``{"code", "text"}`` with its values: the numbers somebody needs to do better."""
    return {"code": code, "text": REASONS[code].format(*values)}


def reason_of(said: str | None) -> dict[str, str] | None:
    """``{"code", "text"}`` of a reason as the ledger keeps it; None where there is none."""
    if not said:
        return None
    if _RISK in said:
        codes = said.split(_RISK, 1)[1].split(",")
        return {"code": ",".join(codes), "text": "；".join(REASONS.get(code, code) for code in codes)}
    code = said if said in REASONS else next((code for part, code in _SAID if part in said), said)
    return {"code": code, "text": REASONS.get(code, said)}
