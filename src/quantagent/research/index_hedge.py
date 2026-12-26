"""A stock book with its market risk sold in index futures: what is left of it, and what the selling costs. A description after a
verdict, never a verdict (ALPHA_C33, section 6). The rules were fixed before any result of that study was known.

The money is the stock book and a reserve of a quarter of its value for the margin of the futures, which earns nothing. After every
close as many whole contracts are sold as the book's beta asks for. Their number, their month and the beta come from what was known
the evening before. The reserve is filled up, or its surplus put back into stocks, at the first close of a month and whenever half of
it is gone; those stock trades pay their costs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from quantagent.market_rules.ashare import trading_costs
from quantagent.research.alpha_result import SESSIONS, daily_log, describe, difference, fall, interval, yearly_growth

RESERVE = 0.25                  # of the value of the stocks: about twice the exchange's margin of 12 to 15 % since 2019
FEE = 1e-4                      # of every contract's value, bought or sold: the exchange's fee and half the spread
SLIPPAGE = 8e-4                 # of the stock trades that fill the reserve, as in the priced books
WINDOW, LEAST = 250, 120        # sessions behind a beta; it is 1 until there are LEAST
LEFT_BEFORE = 2                 # sessions before its last day by which a contract has been left


def beta(book: pd.Series, index: pd.Series) -> pd.Series:
    """Slope of the book's daily returns on the index's over the last WINDOW sessions, the day itself included. Sessions on which the
    book held nothing yet are missing in ``book`` and do not count."""
    index = index.where(book.notna())
    slope = book.rolling(WINDOW, min_periods=LEAST).cov(index) / index.rolling(WINDOW, min_periods=LEAST).var()
    return slope.fillna(1.0)


def months_held(contracts: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """The contract to have after each close: of those with more than LEFT_BEFORE sessions to go then, the one with the most open
    interest the evening before. Once a later month is held, never an earlier one again."""
    chosen, now, evening = {}, "", dict(iter(contracts.groupby("trade_date")))
    for before, day in zip(sessions, sessions[1:]):
        rows = evening.get(before, contracts[:0])
        rows = rows[(rows["sessions_left"] > LEFT_BEFORE + 1) & (rows["contract"] >= now)]
        if len(rows):
            now = chosen[day] = rows.sort_values(["open_interest", "contract"], ascending=[False, True])["contract"].iloc[0]
    return pd.Series(chosen, dtype=object)


def hedged(nav: pd.Series, cash: float, contracts: pd.DataFrame, indexes: Mapping[str, pd.DataFrame], products: Sequence[str]) -> pd.DataFrame:
    """The account by session. ``contracts``: product, contract, trade_date, close, open_interest, multiplier, sessions_left. ``indexes``:
    for each product the ``close`` and ``total_return_close`` of its index. ``products``: the first one with a contract to hold is sold.
    A book that already buys at the first close of ``nav`` is hedged from the second one on: before the first one nothing is known.
    What the futures did is told apart: the index, its dividends, and the discount beyond them. Shares of the account the evening before."""
    sessions = pd.DatetimeIndex(nav.index)
    gains = pd.Series(np.expm1(daily_log(nav, cash)).to_numpy(), sessions)
    close = contracts.pivot(index="trade_date", columns="contract", values="close")
    points, product_of = (contracts.groupby("contract")[name].first() for name in ("multiplier", "product"))
    held = {product: months_held(contracts[contracts["product"] == product], sessions) for product in products}
    moves = {product: indexes[product].pct_change(fill_method=None).reindex(sessions) for product in products}
    holds = pd.Series((nav != cash).cummax().to_numpy(), sessions)       # from the first close at which it buys; that list is known since the evening before
    slopes = {product: beta(gains.where(holds), moves[product]["close"]) for product in products}

    def price(day: pd.Timestamp, contract: str) -> float:
        if not (found := close.at[day, contract]) > 0:
            raise ValueError(f"no price of {contract} on {day.date()}")
        return float(found)

    stocks, reserve, now, count, rows = cash, cash * RESERVE, None, 0, []
    for i, day in enumerate(sessions):
        before, value_before = sessions[i - 1], stocks + reserve
        row = {"index": 0.0, "dividends": 0.0, "discount": 0.0, "fees": 0.0, "stock_trades": 0.0, "contracts": count, "rolled": False}
        if count:
            sold = count * points[now] * price(before, now)                              # worth of what is sold, the evening before
            moved, level, total = price(day, now) / price(before, now) - 1, *moves[product_of[now]].loc[day, ["close", "total_return_close"]]
            row |= {"index": -sold * level, "dividends": -sold * (total - level), "discount": -sold * (moved - total)}
            reserve -= sold * moved
        stocks_before, stocks = stocks, stocks * (1 + gains.iloc[i])
        new, target = next((held[product][day] for product in products if day in held[product].index), None), 0
        if i and holds.iloc[i]:
            if new is None:
                raise ValueError(f"no contract to sell on {day.date()}")
            target = max(0, round(slopes[product_of[new]].iloc[i - 1] * stocks_before / (price(before, new) * points[new])))       # sold, never bought
        traded = {now: abs(target - count)} if new == now else {now: count, new: target}
        row["fees"] = -FEE * sum((number * points[name] * price(day, name) for name, number in traded.items() if number), 0.0)
        reserve += row["fees"]
        row["rolled"], now, count = bool(count and target and new != now), new, target
        if i and (day.month != before.month or reserve < stocks * RESERVE / 2):
            move = (stocks + reserve) / (1 + RESERVE) - stocks
            row["stock_trades"] = -abs(move) * SLIPPAGE - trading_costs(notional_cny=move, side="BUY" if move > 0 else "SELL", trade_date=day).total
            stocks, reserve = stocks + move, reserve - move + row["stock_trades"]
        rows.append({**{name: value / value_before if isinstance(value, float) else value for name, value in row.items()}, "value": stocks + reserve})
    days = pd.DataFrame(rows, sessions)
    if len(unknown := days.index[~np.isfinite(days[["index", "dividends", "discount"]]).all(axis=1)]):
        raise ValueError(f"no level of an index on {unknown[0].date()}")
    return days


def account(nav: pd.Series, cash: float, contracts: pd.DataFrame, indexes: Mapping[str, pd.DataFrame], products: Sequence[str]) -> dict:
    """The hedged account in figures; the parts are points of the whole account a year."""
    days = hedged(nav, cash, contracts, indexes, products)
    log = daily_log(days["value"], cash * (1 + RESERVE))
    gains, market = np.expm1(log), indexes[products[-1]]["close"].pct_change(fill_method=None).reindex(days.index)
    return {
        "yearly_growth_pct": yearly_growth(log), "largest_fall_pct": fall(log), "volatility_pct": float(gains.std(ddof=1) * SESSIONS ** 0.5 * 100),
        "beta_left": float(gains.cov(market) / market.var()), "by_year_pct": {int(year): float(np.expm1(part.sum()) * 100) for year, part in log.groupby(log.index.year)},
        "points_a_year": {name: float(days[name].mean() * SESSIONS * 100) for name in ("index", "dividends", "discount", "fees", "stock_trades")},
        "contracts": {"median": float(days["contracts"].median()), "most": int(days["contracts"].max()), "times_rolled": int(days["rolled"].sum())},
    }


def against_indexes(books: Mapping[str, pd.Series], cash: Mapping[str, float], indexes: pd.DataFrame, contracts: pd.DataFrame,
                    settled: Mapping[str, str], beside: Sequence[str], hedges: Mapping[str, Sequence[str]]) -> dict:
    """Every book beside each index with its dividends, with its beta sold in each way of ``hedges``, and with the cash of a hedged
    account but no hedge: only that shows what the hedge itself does. ``settled``: product -> index."""
    by_code = {code: rows.set_index("trade_date")[["close", "total_return_close"]] for code, rows in indexes.groupby("index_code")}
    levels = {product: by_code[code] for product, code in settled.items()}
    found: dict = {}
    for name, nav in books.items():
        own, sessions = daily_log(nav, cash[name]), pd.DatetimeIndex(nav.index)
        part = np.log1p(np.expm1(own) / (1 + RESERVE))                              # as much cash as a hedged account keeps, and nothing sold
        found[name] = {"beside": {}, "hedged": {}, "same_cash": {"yearly_growth_pct": yearly_growth(part), "largest_fall_pct": fall(part)}}
        for code in beside:
            total = by_code[code]["total_return_close"].reindex(sessions)
            index = daily_log(total, float(total.iloc[0]))                          # bought when the book is: at the first close
            found[name]["beside"][code] = {**describe(own, index), "excess_a_year_pp": interval(difference(own, index))}
        for label, products in hedges.items():
            found[name]["hedged"][label] = account(nav, cash[name], contracts, levels, products)
    return found


__all__ = ["against_indexes", "account", "beta", "hedged", "months_held"]
