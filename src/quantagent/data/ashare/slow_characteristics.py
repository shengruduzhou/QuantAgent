"""Slow characteristics from the PIT statement table: event frame, then daily panel.

Everything is computed in event time. At each session on which any row of a company
became visible, the state of knowledge is the latest visible row of every period up
to that session, so a restatement changes characteristics from its own date and
never before. The daily panel carries the last event forward.

Year-to-date flows are turned into trailing twelve months with
``YTD(P) + FY(Y-1) - YTD(P-1y)``; a missing leg gives a missing value, never a
partial sum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: a company whose newest report is older than this has no current fundamentals.
#: The longest normal gap is Q3 (30 Sep) to the annual report (30 Apr): 212 days.
MAX_REPORT_AGE_DAYS = 300

FLOWS = ("revenue", "net_profit_parent", "operating_cash_flow", "operating_cost", "capex")
STOCKS = ("total_assets", "equity_parent")

COLUMNS = {
    "revenue": "income_revenue", "total_revenue": "income_total_revenue", "net_profit_parent": "income_net_profit_parent",
    "operating_cost": "income_operating_cost",
    "operating_cash_flow": "cashflow_operating_cash_flow", "capex": "cashflow_capex",
    "total_assets": "balance_total_assets", "equity_parent": "balance_equity_parent"}

#: characteristics that need market value; computed on the daily panel
YIELDS = {"earnings_yield_ttm": "net_profit_ttm", "sales_yield_ttm": "revenue_ttm",
          "ocf_yield_ttm": "ocf_ttm", "book_yield": "equity_parent"}
#: built from the five headline values only (first-reported where verified)
CORE_CHARACTERISTICS = ("roe_ttm", "roa_ttm", "accruals_ttm", "asset_growth_1y", "revenue_growth_ttm_1y",
                        "profit_change_1y_to_assets", "ytd_profit_change_to_assets", "equity_to_assets")
#: need items the filings were not read for: BLOCKED (all missing) until their vintage has
#: been audited. Cost and capex are rejected vendor flows. Goodwill inherits the acceptance
#: of total assets, but three quarters of its values rested on a vendor copy published
#: after the date shown, and its absence marked periods restated later
DETAIL_CHARACTERISTICS = ("gross_profitability_ttm", "gross_margin_ttm", "capex_to_assets_ttm",
                          "goodwill_to_assets")


def _ratio(top: pd.Series, bottom: pd.Series, positive: bool = True) -> pd.Series:
    bottom = bottom.where(bottom > 0) if positive else bottom.where(bottom != 0)
    return top / bottom


def _as_of(values: pd.DataFrame, events: pd.DataFrame, period: pd.Series) -> pd.DataFrame:
    """Rows of ``values`` for (symbol, period) as visible at each event's session."""
    query = pd.DataFrame({"symbol": events["symbol"], "available_at": events["available_at"],
                          "report_period": period, "_i": np.arange(len(events))})
    ok = query["report_period"].notna()
    found = pd.merge_asof(query[ok].sort_values("available_at"),
                          values.sort_values("available_at"),
                          on="available_at", by=["symbol", "report_period"], direction="backward")
    found = found.set_index("_i").reindex(query["_i"])
    return found.drop(columns=["symbol", "available_at", "report_period"]).reset_index(drop=True)


def characteristic_events(table: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, session on which knowledge changed)."""
    values = table.reindex(columns=["symbol", "report_period", "available_at", "value_vintage",
                                    *COLUMNS.values()]).rename(columns={v: k for k, v in COLUMNS.items()})
    # a filing prints 营业收入 or only 营业总收入; they differ for groups with a finance arm
    values["revenue"] = values["revenue"].fillna(values.pop("total_revenue"))
    values["is_verified"] = values.pop("value_vintage").eq("verified_first_reported").astype(float)
    # A field withheld in the newest row keeps its last visible value for that period.
    values = values.sort_values(["symbol", "report_period", "available_at"])
    fields = [*FLOWS, *STOCKS]
    values[fields] = values.groupby(["symbol", "report_period"], sort=False)[fields].ffill()

    events = table[["symbol", "report_period", "available_at"]].sort_values(["symbol", "available_at"])
    events["report_period"] = events.groupby("symbol")["report_period"].cummax()
    events = events.drop_duplicates(["symbol", "available_at"], keep="last").reset_index(drop=True)

    period = events["report_period"]
    year = period.dt.year
    is_annual = period.dt.month.eq(12)

    def shift(years: int) -> pd.Series:
        return pd.Series(pd.to_datetime({"year": year - years, "month": period.dt.month,
                                         "day": period.dt.day}), index=events.index)

    def year_end(years: int) -> pd.Series:
        return pd.Series(pd.to_datetime({"year": year - years, "month": 12, "day": 31}), index=events.index)

    now, back1, back2 = (_as_of(values, events, shift(k)) for k in (0, 1, 2))
    fy1, fy2 = (_as_of(values, events, year_end(k)) for k in (1, 2))

    def ttm(name: str, lag: int = 0) -> pd.Series:
        here, before, last_year = ((now, back1, fy1), (back1, back2, fy2))[lag]
        return here[name].where(is_annual, here[name] + last_year[name] - before[name])

    out = events.copy()
    revenue, profit, cash = ttm("revenue"), ttm("net_profit_parent"), ttm("operating_cash_flow")
    average_assets = (now["total_assets"] + back1["total_assets"]) / 2
    average_equity = (now["equity_parent"] + back1["equity_parent"]) / 2
    out["revenue_ttm"], out["net_profit_ttm"], out["ocf_ttm"] = revenue, profit, cash
    out["equity_parent"], out["total_assets"] = now["equity_parent"], now["total_assets"]
    out["roe_ttm"] = _ratio(profit, average_equity)
    out["roa_ttm"] = _ratio(profit, average_assets)
    out["accruals_ttm"] = _ratio(profit - cash, average_assets)
    out["asset_growth_1y"] = _ratio(now["total_assets"], back1["total_assets"]) - 1
    out["revenue_growth_ttm_1y"] = _ratio(revenue, ttm("revenue", 1)) - 1
    out["profit_change_1y_to_assets"] = _ratio(profit - ttm("net_profit_parent", 1), back1["total_assets"])
    out["ytd_profit_change_to_assets"] = _ratio(
        now["net_profit_parent"] - back1["net_profit_parent"], back1["total_assets"])
    out["equity_to_assets"] = _ratio(now["equity_parent"], now["total_assets"])
    gross = revenue - ttm("operating_cost")
    out["gross_profitability_ttm"] = _ratio(gross, average_assets)
    out["gross_margin_ttm"] = _ratio(gross, revenue)
    out["capex_to_assets_ttm"] = _ratio(ttm("capex"), average_assets)
    out["goodwill_to_assets"] = np.nan
    out["latest_report_verified"] = now["is_verified"]
    return out


def share_count_events(table: pd.DataFrame, listing: pd.Series) -> pd.DataFrame:
    """Paid-in capital as a share count, from reports of periods after listing.

    Paid-in capital equals shares only at a par value of 1 yuan. That is tested on
    the company's own reports known so far: net profit / basic EPS must agree with
    paid-in capital (expanding median ratio in [0.6, 1.6]); without evidence, or
    against it, the count is not usable and market-value ratios stay missing.
    """
    data = table[["symbol", "report_period", "available_at", "balance_paid_in_capital",
                  "balance_par_ratio"]].rename(columns={"balance_paid_in_capital": "paid_in_capital"})
    data = data[data["paid_in_capital"] > 0]
    data = data[data["report_period"] >= data["symbol"].map(listing)]
    # the newest period known at each session, not the newest row
    data = data.sort_values(["symbol", "available_at", "report_period"])
    data["_max"] = data.groupby("symbol")["report_period"].cummax()
    data = data[data["report_period"].eq(data["_max"])].drop(columns="_max")
    median = data.groupby("symbol")["balance_par_ratio"].expanding().median().reset_index(level=0, drop=True)
    data["par_one_proven"] = median.reindex(data.index).between(0.6, 1.6)
    return data.rename(columns={"report_period": "share_period"})[
        ["symbol", "available_at", "share_period", "paid_in_capital", "par_one_proven"]
    ].drop_duplicates(["symbol", "available_at"], keep="last").reset_index(drop=True)


def cumulative_share_factor(actions: pd.DataFrame) -> pd.DataFrame:
    """Cumulative (1 + bonus ratio) by ex-date for each symbol."""
    data = actions[actions["stock_dividend_ratio"].fillna(0) > 0]
    data = data.groupby(["symbol", "ex_date"], as_index=False)["stock_dividend_ratio"].sum()
    data = data.sort_values(["symbol", "ex_date"])
    data["share_factor"] = (1 + data["stock_dividend_ratio"]).groupby(data["symbol"]).cumprod()
    return data[["symbol", "ex_date", "share_factor"]]


def _factor_at(factors: pd.DataFrame, symbols: pd.Series, dates: pd.Series) -> np.ndarray:
    query = pd.DataFrame({"symbol": symbols.to_numpy(), "date": dates.to_numpy(), "_i": np.arange(len(dates))})
    query = query[query["date"].notna()].sort_values("date")
    hit = pd.merge_asof(query, factors.sort_values("ex_date"), left_on="date", right_on="ex_date", by="symbol")
    out = np.ones(len(dates))
    out[hit["_i"].to_numpy()] = hit["share_factor"].fillna(1.0).to_numpy()
    return out


def guidance_signal(guidance: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Guided year-to-date profit change against last year's profit as then known.

    The vendor's own prior-year figure is not used: it is a later vintage than the
    notice. Guidance given only as a percentage is applied to the same known profit.
    """
    data = guidance.reset_index(drop=True)
    profits = table[["symbol", "report_period", "available_at", COLUMNS["net_profit_parent"]]].rename(
        columns={COLUMNS["net_profit_parent"]: "profit"}).dropna(subset=["profit"])
    prior = _as_of(profits, data, data["report_period"] - pd.DateOffset(years=1))["profit"]
    amount = data[["profit_lower", "profit_upper"]].mean(axis=1, skipna=False)
    growth = data[["growth_lower", "growth_upper"]].mean(axis=1, skipna=False)
    data["guided_profit_change"] = (amount - prior).fillna((growth * prior).where(prior > 0))
    data = data[data["guided_profit_change"].notna()].sort_values(["symbol", "available_at", "report_period"])
    return data.drop_duplicates(["symbol", "available_at"], keep="last")[
        ["symbol", "available_at", "report_period", "guided_profit_change"]
    ].rename(columns={"report_period": "guidance_period"})


def rating_signal(ratings: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """Trailing-window report count and net rating changes, evaluated at each change.

    Events enter at ``available_at`` and leave ``window_days`` later, so the frame
    needs a row at both times; between them the counts are constant.
    """
    data = ratings[["symbol", "available_at", "rating_direction"]].dropna(subset=["available_at"])
    data = data.assign(rating_direction=data["rating_direction"].fillna(0))
    enter = data.assign(n=1, net=data["rating_direction"])
    leave = data.assign(n=-1, net=-data["rating_direction"],
                        available_at=data["available_at"] + pd.Timedelta(days=window_days))
    moves = pd.concat([enter, leave]).groupby(["symbol", "available_at"], as_index=False)[["n", "net"]].sum()
    moves[["analyst_reports_90d", "net_rating_changes_90d"]] = moves.groupby("symbol")[["n", "net"]].cumsum()
    return moves[["symbol", "available_at", "analyst_reports_90d", "net_rating_changes_90d"]]


def daily_panel(keys: pd.DataFrame, table: pd.DataFrame, *, listing: pd.Series, actions: pd.DataFrame,
                guidance: pd.DataFrame | None = None, ratings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Characteristics for each (symbol, trade_date) in ``keys`` (needs raw ``close``)."""
    def join(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
        return pd.merge_asof(left, right.sort_values("available_at"), left_on="trade_date",
                             right_on="available_at", by="symbol")

    panel = keys[["symbol", "trade_date", "close"]].sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    events = characteristic_events(table)
    panel = join(panel, events).rename(columns={"available_at": "fundamentals_available_at"})
    age = (panel["trade_date"] - panel["report_period"]).dt.days
    panel["report_age_days"] = age
    stale = ~(age <= MAX_REPORT_AGE_DAYS)
    levels = ["revenue_ttm", "net_profit_ttm", "ocf_ttm", "equity_parent", "total_assets"]
    computed = [*levels, *CORE_CHARACTERISTICS, *DETAIL_CHARACTERISTICS]
    panel.loc[stale, computed] = np.nan

    panel = join(panel, share_count_events(table, listing)).drop(columns="available_at")
    factors = cumulative_share_factor(actions)
    growth = _factor_at(factors, panel["symbol"], panel["trade_date"]) / \
        _factor_at(factors, panel["symbol"], panel["share_period"])
    fresh = (panel["trade_date"] - panel["share_period"]).dt.days <= MAX_REPORT_AGE_DAYS
    shares = panel["paid_in_capital"] * growth
    panel["market_value"] = (shares * panel["close"]).where(
        panel["par_one_proven"].eq(True) & fresh)
    for name, level in YIELDS.items():
        panel[name] = _ratio(panel[level], panel["market_value"])

    if guidance is not None:
        signal = guidance_signal(guidance, table)
        panel = join(panel, signal).drop(columns="available_at")
        # guidance is news only until the report it anticipates is out
        live = panel["guidance_period"] > panel["report_period"]
        live &= (panel["trade_date"] - panel["guidance_period"]).dt.days <= MAX_REPORT_AGE_DAYS
        panel["guidance_surprise_to_assets"] = _ratio(panel["guided_profit_change"],
                                                      panel["total_assets"]).where(live)
        panel = panel.drop(columns=["guided_profit_change", "guidance_period"])
    if ratings is not None:
        panel = join(panel, rating_signal(ratings)).drop(columns="available_at")
    return panel.drop(columns=["paid_in_capital", "par_one_proven", "share_period"]).sort_values(
        ["symbol", "trade_date"]).reset_index(drop=True)
