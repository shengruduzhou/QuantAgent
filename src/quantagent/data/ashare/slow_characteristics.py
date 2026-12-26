"""Single-quarter profit characteristics from first-reported filing values (FUND_C33 section 2).

A year-to-date profit becomes one quarter's profit as ``YTD(q) - YTD(q-1)``; a first
quarter stands alone. ``q`` is the newest report period published by the session,
whether or not its document could be read:

``earnings_yield_q``  profit of q / market value
``roe_q``             profit of q / equity at the end of q-1 (must be positive)
``roa_change_4q``     profit of q / assets at q-1, minus the same ratio four quarters earlier

Every reading was read from the first document of its period and enters at that
document's ``available_at``. A missing reading gives a missing characteristic: neither
a vendor value nor an older report takes its place.
"""

from __future__ import annotations

import pandas as pd

#: a company whose newest report is older than this has no current fundamentals.
#: The longest normal gap is Q3 (30 Sep) to the annual report (30 Apr): 212 days.
MAX_REPORT_AGE_DAYS = 300

#: headline values read from the filings -> their columns in the PIT statement table
READINGS = {"net_profit_parent": "income_net_profit_parent", "equity_parent": "balance_equity_parent",
            "total_assets": "balance_total_assets"}
ITEMS = ("earnings_yield_q", "roe_q", "roa_change_4q")


def quarter_number(period: pd.Series) -> pd.Series:
    """Consecutive number of a calendar quarter; the remainder by 4 is 0 for a first quarter."""
    if not period.dt.is_quarter_end.all():
        raise ValueError("a report period is not the end of a calendar quarter")
    return period.dt.year * 4 + period.dt.quarter - 1


def item_readings(quarter: int) -> dict[str, list[tuple[str, int]]]:
    """(field, quarter) of every reading behind each item when the newest report is of ``quarter``."""
    def profit(q: int) -> list[tuple[str, int]]:
        return [("net_profit_parent", q)] + ([("net_profit_parent", q - 1)] if q % 4 else [])
    return {"earnings_yield_q": profit(quarter), "roe_q": [*profit(quarter), ("equity_parent", quarter - 1)],
            "roa_change_4q": [*profit(quarter), *profit(quarter - 4),
                              ("total_assets", quarter - 1), ("total_assets", quarter - 5)]}


def _values(readings: pd.DataFrame, restated: pd.DataFrame | None) -> pd.DataFrame:
    """(symbol, quarter, available_at, readings), with restated values as later rows if given."""
    keys, fields = ["symbol", "quarter"], list(READINGS)
    values = readings[["symbol", "report_period", "available_at", *fields]].dropna(subset=["available_at"])
    values = values.assign(quarter=quarter_number(values["report_period"])).drop(columns="report_period")
    if values.duplicated(keys).any():
        raise ValueError("first-reported readings must hold one row per company and period")
    if restated is None:
        return values
    later = restated.loc[restated["value_vintage"].eq("restated"),
                         ["symbol", "report_period", "available_at", *READINGS.values()]]
    later = later.rename(columns={v: k for k, v in READINGS.items()})
    later = later.assign(quarter=quarter_number(later["report_period"])).drop(columns="report_period")
    # a restatement replaces a value that was read; it does not fill one that was not
    first = later[keys].merge(values, on=keys, how="left")
    later[fields] = later[fields].where(first[fields].notna().to_numpy())
    both = pd.concat([values, later]).sort_values([*keys, "available_at"], kind="stable")
    both[fields] = both.groupby(keys, sort=False)[fields].ffill()
    return both.drop_duplicates([*keys, "available_at"], keep="last")


def quarterly_events(reports: pd.DataFrame, readings: pd.DataFrame,
                     restated: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (symbol, session on which knowledge changed), before market value enters.

    ``reports``  every first publication (symbol, report_period, available_at)
    ``readings`` values read from the first documents, keyed alike
    ``restated`` the PIT statement table, only for the variant in which a restated value
    replaces the first one from the restatement's own date
    """
    values = _values(readings, restated).sort_values("available_at")
    known = [reports[["symbol", "report_period", "available_at"]]]
    if restated is not None:
        known.append(restated.loc[restated["value_vintage"].eq("restated"), known[0].columns])
    events = pd.concat(known).dropna(subset=["available_at"]).sort_values(["symbol", "available_at", "report_period"])
    events["report_period"] = events.groupby("symbol")["report_period"].cummax()
    events = events.drop_duplicates(["symbol", "available_at"], keep="last").sort_values("available_at")
    events["quarter"] = quarter_number(events["report_period"])
    events = events.reset_index(drop=True)

    def visible(quarter: pd.Series) -> pd.DataFrame:
        query = events[["symbol", "available_at"]].assign(quarter=quarter)
        return pd.merge_asof(query, values, on="available_at", by=["symbol", "quarter"])

    now, back1, back4, back5 = (visible(events["quarter"] - k) for k in (0, 1, 4, 5))
    first = events["quarter"] % 4 == 0

    def one_quarter(here: pd.DataFrame, before: pd.DataFrame) -> pd.Series:
        ytd = here["net_profit_parent"]
        return ytd.where(first, ytd - before["net_profit_parent"])

    def positive(x: pd.Series) -> pd.Series:
        return x.where(x > 0)

    profit = one_quarter(now, back1)
    out = events[["symbol", "report_period", "available_at"]].copy()
    out["net_profit_q"] = profit
    out["roe_q"] = profit / positive(back1["equity_parent"])
    out["roa_change_4q"] = (profit / positive(back1["total_assets"])
                            - one_quarter(back4, back5) / positive(back5["total_assets"]))
    # for the check without loss makers: 1 true, 0 false, missing = not known
    year_end = events["quarter"] - (events["quarter"] + 1) % 4
    last, before_last = (visible(year_end - 4 * k)["net_profit_parent"] for k in (0, 1))
    out["loss_two_years"] = ((last < 0) & (before_last < 0)).astype(float).where(last.notna() & before_last.notna())
    out["negative_equity"] = (now["equity_parent"] < 0).astype(float).where(now["equity_parent"].notna())
    return out


def signal_panel(keys: pd.DataFrame, reports: pd.DataFrame, readings: pd.DataFrame,
                 restated: pd.DataFrame | None = None) -> pd.DataFrame:
    """Characteristics for each (symbol, trade_date) in ``keys``, which carries ``market_value``."""
    panel = keys[["symbol", "trade_date", "market_value"]].sort_values(["trade_date", "symbol"])
    events = quarterly_events(reports, readings, restated)
    panel = pd.merge_asof(panel, events, left_on="trade_date", right_on="available_at", by="symbol").rename(
        columns={"available_at": "fundamentals_available_at"})
    values = ["net_profit_q", "roe_q", "roa_change_4q", "loss_two_years", "negative_equity"]
    current = (panel["trade_date"] - panel["report_period"]).dt.days <= MAX_REPORT_AGE_DAYS
    panel[values] = panel[values].where(current)
    size = panel["market_value"].where(panel["market_value"] > 0)
    panel.insert(panel.columns.get_loc("roe_q"), "earnings_yield_q", panel["net_profit_q"] / size)
    return panel.sort_values(["symbol", "trade_date"]).reset_index(drop=True)


__all__ = ["ITEMS", "MAX_REPORT_AGE_DAYS", "READINGS", "item_readings", "quarter_number", "quarterly_events",
           "signal_panel"]
