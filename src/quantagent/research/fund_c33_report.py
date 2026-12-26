"""FUND_C33 section 9: what each book held, traded and paid. Descriptive only; read after the verdict."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from quantagent.research.fund_c33 import A_SHARE, LAST_DAY, Books, Market
from quantagent.research.fund_c33_gates import later_delisted

VARIANT = "C_flags_eligible_delay1"
INDUSTRY_SWITCH = pd.Timestamp("2021-07-31")


def shares_after(trades: pd.DataFrame, actions: pd.DataFrame, days: pd.DatetimeIndex, symbols: pd.Index) -> np.ndarray:
    """(day, name) share counts at the close, from fills, bonus shares and delisting write-offs."""
    sign = np.where(trades["side"].eq("buy"), 1.0, -1.0)
    moves = [pd.DataFrame({"day": trades["trade_date"], "symbol": trades["symbol"], "n": sign * trades["filled_quantity"]})]
    if len(actions):
        gone = actions["basis"].eq("delisting_writeoff")
        moves.append(pd.DataFrame({"day": actions["trade_date"], "symbol": actions["symbol"],
                                   "n": np.where(gone, -actions["shares_before"].astype(float), actions["bonus_shares"])}))
    f = pd.concat(moves)
    row, column = days.searchsorted(pd.to_datetime(f["day"])), symbols.get_indexer(f["symbol"])
    if (column < 0).any():
        raise ValueError("a trade in a name outside the market")
    out = np.zeros((len(days) + 1, len(symbols)))
    np.add.at(out, (row, column), f["n"].to_numpy(float))
    return out[:-1].cumsum(axis=0)


def prices(panel: Path, days: pd.DatetimeIndex, symbols: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """(raw close carried over days without trading, not traded that day) on ``days``."""
    day = ds.field("trade_date")
    f = ds.dataset(str(panel)).to_table(columns=["symbol", "trade_date", "close", "is_suspended"], filter=(
        day >= days[0] - pd.Timedelta(days=400)) & (day <= min(days[-1], LAST_DAY))).to_pandas()
    f = f[f["symbol"].isin(symbols)]
    close = f.pivot(index="trade_date", columns="symbol", values="close").reindex(columns=symbols)
    halted = f.pivot(index="trade_date", columns="symbol", values="is_suspended").reindex(columns=symbols)
    return close.ffill().reindex(days).to_numpy(float), halted.reindex(days).ne(False).to_numpy()


def describe_book(folder: Path, which: str, market: Market, books: Books, close: np.ndarray, halted: np.ndarray,
                  gone: np.ndarray) -> dict:
    """One main book: exposures, untraded orders, holdings of later delisted names, turnover, tax."""
    trades, actions = pd.read_parquet(folder / "trades.parquet"), pd.read_parquet(folder / "actions.parquet")
    nav = pd.read_parquet(folder / "nav.parquet")["nav"].reindex(market.executions).to_numpy()
    record = json.loads((folder / "result.json").read_text())["variants"][VARIANT]
    value = shares_after(trades, actions, market.executions, market.symbols) * np.nan_to_num(close)
    weight = value / nav[:, None]
    year = pd.Index(market.executions.year)
    ordered, filled = trades["quantity"] * trades["reference_price"], trades["filled_quantity"] * trades["reference_price"]
    traded = filled.groupby(pd.to_datetime(trades["trade_date"])).sum().reindex(market.executions, fill_value=0.0)
    turnover = pd.Series(traded.to_numpy() / 2 / nav, index=market.signals)
    month = turnover.index.to_period("M")
    around = turnover[(month >= "2021-02") & (month <= "2022-02")]
    listed_rank = pd.DataFrame(np.where(books.use, market.cap, np.nan)).rank(axis=1, pct=True).to_numpy()
    held_rank = np.where(books.use, weight, 0.0)
    writeoff = actions[actions["basis"].eq("delisting_writeoff")] if len(actions) else actions
    by_year = pd.DataFrame({"weight_in_later_delisted": weight[:, gone].sum(axis=1), "weight_not_traded_that_day": (weight * halted).sum(axis=1),
                            "invested": weight.sum(axis=1)}, index=year).groupby(level=0).mean()
    loss = writeoff.groupby(pd.to_datetime(writeoff["trade_date"]).dt.year)["written_off_value"].sum() if "written_off_value" in writeoff else {}
    chosen = books.chosen if which == "strategy" else books.use
    return {"names_per_signal_median": float(np.median(chosen.sum(axis=1))),
            "two_item_share": float((books.items_held[chosen] == 2).mean()),
            "order_value_not_filled": float(1 - filled.sum() / ordered.sum()),
            "not_filled_reasons": trades.loc[trades["filled_quantity"] < trades["quantity"], "last_message"].value_counts().to_dict(),
            "mean_value_percentile_held": float((np.nan_to_num(listed_rank) * held_rank).sum() / held_rank.sum()),
            "turnover_one_way_per_year": float(turnover.iloc[1:].sum() / (len(turnover) - 1) * 12),
            "turnover_signals_2021_02_to_2022_02": {str(p): round(float(v), 4) for p, v in zip(around.index.to_period("M"), around)},
            "by_year": by_year.round(5).to_dict("index"), "write_off_loss_cny": {int(y): float(v) for y, v in dict(loss).items()},
            "dividend_tax_paid_cny": record["corporate_action_credits_applied"].get("dividend_tax_paid_cny"),
            "st_unknown_buy_value_share": record["st_unknown_buy_value_share"], "cost_cny": record["total_cost_cny"],
            "slippage_cny": record["slippage_cost_cny"]}


def universe_against_master(market: Market, master: pd.DataFrame) -> dict:
    """A shares the master calls listed on a signal day that have no row in the panel, and later delisted names by year."""
    m = master[master["symbol"].str.fullmatch(A_SHARE)].drop_duplicates("symbol").set_index("symbol")
    absent = {}
    for t, day in enumerate(market.signals):
        listed = m.index[(m["listing_date"] <= day) & ~(m["delisting_date"] <= day)]
        have = market.symbols[market.listed[t]]
        absent[str(day.date())] = int(len(listed.difference(have)))
    gone = later_delisted(market, master)
    seen = pd.Series((market.eligible & gone).sum(axis=1), index=market.signals.year).groupby(level=0).sum()
    return {"listed_without_a_row_max": max(absent.values()), "listed_without_a_row": absent,
            "later_delisted_in_master": int(gone.sum()), "later_delisted_eligible_name_months": {int(k): int(v) for k, v in seen.items()}}


__all__ = ["VARIANT", "describe_book", "prices", "shares_after", "universe_against_master"]
