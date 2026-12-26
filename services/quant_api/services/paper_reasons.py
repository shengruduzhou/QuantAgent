"""Why a paper order was not (wholly) filled, in plain words.

The venue, the order manager and the risk engine each say it in their own way; the ledger keeps what they said, and
this is the one place that translates it. A reason nobody has written down here is shown as it is, never dropped."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping

REASONS: dict[str, str] = {
    # Before it is accepted
    "not_in_panel": "本机日行情里没有这只股票，不能下单",
    "invalid_lot": "股数不合规：买入和卖出都按 100 股一手，零股只能随全部持仓一次卖出",
    "delisted": "这只股票已经退市，不能下单",
    "not_ordered_yet": "{0}还不能下单：它们的日行情还没有通过验收",
    "more_than_held": "卖不了这么多：你持有 {0} 股，最多能卖 {1} 股",
    "more_than_bought": "卖不了这么多：你持有 {0} 股，等待中的买入全部成交后最多能卖 {1} 股",
    "nothing_to_sell": "那天没有可以卖的：你没有持有这只股票，当天买入的要到下一个交易日才能卖",
    "leaving": "公司已公告退市整理期，不接受买入；持有的可以卖出，到期还没卖的按 0 核销",
    "notices_unreadable": "读不到公司的退市整理期公告，不知道哪些股票即将退市，所以不接受买入；卖出不受影响",
    "signal_reused": "这个信号编号已经用在另一笔委托上；同一个信号只能下一笔",
    "session_mismatch": "委托日期已经变了：现在提交的算下一个交易日。看过新的估计再提交一次",
    "limit_tick": "限价最多两位小数，报价以 0.01 元为单位",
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
    "price_above_limit": "那天的成交价高于限价，没有买到",
    "price_below_limit": "那天的成交价低于限价，没有卖出",
    "estimate_above_limit": "估计成交价 {0} 元高于限价 {1} 元，按这个价不会成交",
    "estimate_below_limit": "估计成交价 {0} 元低于限价 {1} 元，按这个价不会成交",
    "volume_cap": "超过当天成交量的 10%，只成交了一部分，其余作废",
    "no_liquidity": "那天几乎没有成交量",
    "limit_outside_band": "限价超出当天的涨跌停范围",
    "limit_outside_this_band": "限价超出当天的涨跌停范围：按 {2} 的收盘价算是 {0} 至 {1} 元",
    "not_settled": "可卖的股数不够：没有持有这么多，或者是当天才买的",
    "not_bought_yet": "现在只持有 {0} 股，等 {1} 的买入（{2} 股）入账后才够卖",
    "new_shares_first": "现在只持有 {0} 股，等公告的新股入账后才够卖",
    "bought_and_new_first": "现在只持有 {0} 股，等 {1} 的买入（{2} 股）和公告的新股都入账后才够卖",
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


def _money(value: float) -> str:
    return f"{value:,.2f}".removesuffix(".00")


def _percent(share: float) -> str:
    """To a hundredth of a percent, upwards: 10.0003% breaks a limit of 10% and has to read so."""
    return f"{math.ceil(share * 1e4 - 1e-6) / 100:g}%"


#: The limits of the account with what one order comes to and the limit itself, and how both are written.
_MEASURED: dict[str, tuple[str, Callable[[float], str]]] = {
    "order_notional": ("超过单笔金额上限：这笔 {0} 元，上限 {1} 元", _money),
    "order_shares": ("超过单笔股数上限：这笔 {0} 股，上限 {1} 股", "{:,.0f}".format),
    "fat_finger": ("限价离上一个收盘价太远：相差 {0}，最多 {1}", _percent),
    "cash_available": ("现金不够：这笔要 {0} 元，现金有 {1} 元", _money),
    "single_name_weight": ("超过一只股票占净值的上限：成交后占 {0}，上限 {1}", _percent),
    "industry_weight": ("超过一个行业占净值的上限：成交后占 {0}，上限 {1}", _percent),
    "daily_turnover": ("超过当日换手上限：当天合计为净值的 {0}，上限 {1}", _percent),
}
#: The same for an order with a limit: they count it at its limit, while the estimate beside them is at the price it is likely to get.
_AT_LIMIT: dict[str, str] = {
    "order_notional": "超过单笔金额上限：这笔按限价计 {0} 元，上限 {1} 元",
    "cash_available": "现金不够：这笔按限价计要 {0} 元，现金有 {1} 元",
    "single_name_weight": "超过一只股票占净值的上限：按限价计，成交后占 {0}，上限 {1}",
    "industry_weight": "超过一个行业占净值的上限：按限价计，成交后占 {0}，上限 {1}",
    "daily_turnover": "超过当日换手上限：按限价计，当天合计为净值的 {0}，上限 {1}",
}
#: Refuses nothing: the order waits, and fills only when the price comes to its limit.
SHORT_OF_LIMIT = "limit_not_reached"
#: What fewer shares would cure.
AMOUNTS = frozenset({*_MEASURED, "participation"} - {"fat_finger"})


def reason(code: str, *values: str) -> dict[str, str]:
    """``{"code", "text"}`` with its values: the numbers somebody needs to do better."""
    return {"code": code, "text": REASONS[code].format(*values)}


def short_of_limit(side: str, price: float, limit: float) -> list[dict[str, str]]:
    """Whether the estimated price is on the wrong side of the limit, with both numbers; empty when it is not.
    "Does not reach its limit" was read the wrong way round for a purchase, whose price is above it."""
    if price <= limit if side == "BUY" else price >= limit:
        return []
    digits = next((digits for digits in range(3, 16) if round(price, digits) != limit), 16)  # more than three where three read like the limit
    text = "estimate_above_limit" if side == "BUY" else "estimate_below_limit"
    return [reason(text, f"{price:,.{digits}f}", _money(limit)) | {"code": SHORT_OF_LIMIT}]


def recorded(said: str | None, side: str) -> dict[str, str] | None:
    """The reason an order ended with, in words: of a limit it says on which side of it the price was."""
    why = reason_of(said)
    if why and why["code"] == SHORT_OF_LIMIT:
        why |= {"text": REASONS["price_above_limit" if side.upper() == "BUY" else "price_below_limit"]}
    return why


def reason_of(said: str | None) -> dict[str, str] | None:
    """``{"code", "text"}`` of a reason as the ledger keeps it, in one line; None where there is none."""
    each = reasons_of(said)
    return {"code": ",".join(why["code"] for why in each), "text": "；".join(why["text"] for why in each)} if each else None


def reasons_of(said: str | None, figures: Mapping[str, tuple[float, float]] = {}, at_limit: Collection[str] = ()) -> list[dict[str, str]]:
    """``{"code", "text"}`` of each check that said no. ``figures``: what an order comes to and the limit, by check, where
    it is asked before the order is sent; ``at_limit``: the checks that counted it at its limit price."""
    if not said:
        return []
    codes = said.split(_RISK, 1)[1].split(",") if _RISK in said else [
        said if said in REASONS else next((code for part, code in _SAID if part in said), said)]

    def words(code: str) -> str:
        if code in figures and code in _MEASURED:
            text, written = _MEASURED[code]
            return (_AT_LIMIT[code] if code in at_limit and code in _AT_LIMIT else text).format(*map(written, figures[code]))
        return REASONS.get(code, code)

    return [{"code": code, "text": words(code)} for code in codes]
