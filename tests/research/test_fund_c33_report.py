"""FUND_C33 section 9: holdings rebuilt from fills and corporate actions, and the numbers read from them."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from quantagent.research import fund_c33 as R
from quantagent.research import fund_c33_report as P
from tests.research import fund_c33_data as data

M = data.market()
A, B = M.symbols[70], M.symbols[75]
D = M.executions


def fills(rows):
    f = pd.DataFrame(rows, columns=["trade_date", "symbol", "side", "quantity", "filled_quantity", "reference_price", "last_message"])
    return f


TRADES = fills([(D[0], A, "buy", 1000, 1000, 10.0, "filled"), (D[0], B, "buy", 1000, 0, 10.0, "limit_up_no_buy"),
                (D[1], B, "buy", 500, 500, 20.0, "filled"), (D[3], A, "sell", 300, 300, 10.0, "filled")])
ACTIONS = pd.DataFrame({"trade_date": [D[1] + pd.Timedelta(days=5), D[4] + pd.Timedelta(days=1)], "symbol": [A, B],
                        "shares_before": [1000, 500], "bonus_shares": [100, -500], "basis": ["corporate_action", "delisting_writeoff"],
                        "written_off_value": [np.nan, 700.0]})


def test_share_counts_follow_fills_bonus_shares_and_write_offs():
    n = P.shares_after(TRADES, ACTIONS, D, M.symbols)
    a, b = M.symbols.get_indexer([A, B])
    assert n[:6, a].tolist() == [1000, 1000, 1100, 800, 800, 800]
    assert n[:6, b].tolist() == [0, 500, 500, 500, 500, 0]
    assert n.sum() == n[:, [a, b]].sum()
    assert P.shares_after(TRADES, pd.DataFrame(), D, M.symbols)[-1, b] == 500
    with pytest.raises(ValueError, match="outside the market"):
        P.shares_after(TRADES.assign(symbol="999999.SH"), ACTIONS, D, M.symbols)


def test_prices_are_carried_over_a_suspension(tmp_path):
    f = data.panel()
    f = f[~(f["symbol"].eq(A) & f["trade_date"].between(D[2] - pd.Timedelta(days=3), D[2]))]
    f.loc[f["symbol"].eq(B) & f["trade_date"].eq(D[3]), "is_suspended"] = True
    f.to_parquet(tmp_path / "panel.parquet", index=False)
    close, halted = P.prices(tmp_path / "panel.parquet", D, M.symbols)
    a, b = M.symbols.get_indexer([A, B])
    before = f[f["symbol"].eq(A) & (f["trade_date"] < D[2])]["close"].iloc[-1]
    assert close[2, a] == before and halted[2, a] and halted[3, b] and halted.sum() == 2
    assert np.isfinite(close).all()


def test_the_description_of_a_book(tmp_path):
    TRADES.to_parquet(tmp_path / "trades.parquet")
    ACTIONS.to_parquet(tmp_path / "actions.parquet")
    pd.DataFrame({"nav": 100_000.0}, index=D).to_parquet(tmp_path / "nav.parquet")
    (tmp_path / "result.json").write_text(json.dumps({"variants": {P.VARIANT: {
        "corporate_action_credits_applied": {"dividend_tax_paid_cny": 12.5}, "st_unknown_buy_value_share": 0.4,
        "total_cost_cny": 3.0, "slippage_cost_cny": 2.0}}}))
    books = R.build_books(M, R.placebo_items(M, 1))
    close, halted, gone = np.full((len(D), len(M.symbols)), 10.0), np.zeros((len(D), len(M.symbols)), bool), M.symbols == B
    halted[1] = True
    out = P.describe_book(tmp_path, "strategy", M, books, close, halted, gone)
    assert out["order_value_not_filled"] == pytest.approx(10_000 / 33_000) and out["not_filled_reasons"] == {"limit_up_no_buy": 1}
    y = out["by_year"][2024]                                 # D[0..3) are 2024-10, 11, 12: weights of B 0, 5%, 5%
    assert (D.year == 2024).sum() == 3 and y["weight_in_later_delisted"] == pytest.approx(0.1 / 3, abs=1e-5)
    assert y["weight_not_traded_that_day"] == pytest.approx(0.15 / 3, abs=1e-5)
    assert out["write_off_loss_cny"] == {2025: 700.0} and out["dividend_tax_paid_cny"] == 12.5
    assert out["two_item_share"] == pytest.approx((books.items_held[books.chosen] == 2).mean())
    assert out["turnover_one_way_per_year"] == pytest.approx((10_000 + 3_000) / 2 / 1e5 / (len(D) - 1) * 12)
    rank = np.where(books.use, pd.DataFrame(np.where(books.use, M.cap, np.nan)).rank(axis=1, pct=True), 0)
    assert 0 < out["mean_value_percentile_held"] <= rank.max()


def test_names_the_master_lists_but_the_panel_lacks_are_counted():
    master = data.master()
    master.loc[len(master)] = ["688999.SH", pd.Timestamp("2025-01-15"), pd.NaT]
    master.loc[len(master)] = ["900901.SH", pd.Timestamp("1992-01-01"), pd.NaT]                # a B share
    master.loc[master["symbol"].eq(A), "delisting_date"] = pd.Timestamp("2025-08-01")
    market = dataclasses.replace(M, listed=np.ones_like(M.listed))
    out = P.universe_against_master(market, master)
    assert out["listed_without_a_row_max"] == 1 and out["listed_without_a_row"]["2024-12-31"] == 0
    assert out["listed_without_a_row"]["2025-01-27" if "2025-01-27" in out["listed_without_a_row"] else "2025-01-31"] == 1
    assert out["later_delisted_in_master"] == 1
    assert sum(out["later_delisted_eligible_name_months"].values()) == M.eligible[:, M.symbols.get_loc(A)].sum()
