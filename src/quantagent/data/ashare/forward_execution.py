"""Evidence of the execution panel after the certified end, and the checks on that panel.

The panel itself is built by :mod:`execution_panel` with the masks of :mod:`gold_bridge`, as
the certified one is. Here is only what the certified build does not need: two factor tables
joined on one level, the day up to which a stock's distributions are known, the rows a listed
stock must have, and the comparison with the previous close and the price limits the exchange
published for a day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantagent.data.ashare.execution_panel import GAP_DELISTED, GAP_TRADED
from quantagent.data.ashare.gold_bridge import MASK_TRUE, MASK_UNKNOWN
from quantagent.market_rules.ashare import half_up_cents

KEYS = ["symbol", "trade_date"]
ADJUSTMENT_UNKNOWN = "adjustment_unknown"


def _level_at(factors: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """Factor in force on ``day`` for each symbol with a step by then."""
    known = factors[factors["effective_date"] <= day].sort_values("effective_date", kind="mergesort")
    return known.groupby("symbol")["hfq_factor"].last()


def continue_factors(certified: pd.DataFrame, newer: pd.DataFrame, join: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """(certified steps up to ``join`` and the newer table's later steps, stocks whose level was rescaled).

    A vendor that restates an old step moves the level of every later one. Only the ratio of a
    later step to the level at the join is taken, so the restatement makes no step of its own.
    """
    old, new = (t.assign(effective_date=t["effective_date"].astype("datetime64[ns]")).dropna(subset=["effective_date"])
                for t in (certified, newer))
    old, late = old[old["effective_date"] <= join], new[new["effective_date"] > join]
    ours = _level_at(old, join)
    scale = (ours / _level_at(new, join).reindex(ours.index).fillna(1.0)).reindex(late["symbol"]).fillna(1.0).to_numpy()
    moved = pd.Series(scale, index=late["symbol"].to_numpy())
    moved = moved[(moved - 1.0).abs() > 1e-9].groupby(level=0).first()
    late = late.assign(hfq_factor=late["hfq_factor"].to_numpy() * np.where(np.abs(scale - 1.0) > 1e-9, scale, 1.0))
    return (pd.concat([old, late], ignore_index=True).sort_values(["symbol", "effective_date"], kind="mergesort")
            .reset_index(drop=True), moved)


def valued_records(certified: pd.DataFrame, newer: pd.DataFrame, join: pd.Timestamp) -> pd.DataFrame:
    """Distributions of the certified table up to ``join`` and of the newer one after it, if they carry a value.

    Beijing's rows name the day and no amount. Taken as a record of zero, such a row "explains" every
    step below the matching tolerance and the dividend is lost; without it the factor's step is credited.
    """
    both = pd.concat([certified[certified["ex_date"] <= join], newer[newer["ex_date"] > join]], ignore_index=True)
    both["ex_date"] = both["ex_date"].astype("datetime64[ns]")
    values = both[["cash_dividend_per_share", "stock_dividend_ratio", "rights_ratio"]].fillna(0.0)
    return both[values.gt(0).any(axis=1)].reset_index(drop=True)


def known_until(*tables: pd.DataFrame) -> pd.Series:
    """Last day (China) on which each stock's factor page was read: later steps are unknown, not absent."""
    read = pd.concat([t[["symbol", "retrieved_at"]] for t in tables], ignore_index=True)
    day = pd.to_datetime(read["retrieved_at"], utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
    return day.groupby(read["symbol"].astype(str)).max()


def adjustment_unknown(panel: pd.DataFrame, until: pd.Series) -> pd.Series:
    """Rows of days for which nobody read whether the stock went ex-rights."""
    return ~(panel["trade_date"] <= panel["symbol"].map(until)) & ~panel["delisting_writeoff"]


def exclude_unknown_adjustment(panel: pd.DataFrame, until: pd.Series) -> pd.DataFrame:
    """Such a stock is not bought; it may be held and sold."""
    unknown = adjustment_unknown(panel, until)
    reason = panel["buy_excluded_reason"].mask(unknown & panel["buy_excluded_reason"].eq(""), ADJUSTMENT_UNKNOWN)
    return panel.assign(buy_excluded=panel["buy_excluded"] | unknown, buy_excluded_reason=reason)


def expected_rows(names: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per session of a listed stock, from its listing to the session after its delisting (the write-off).

    ``names``: ``symbol, listing_date, delisting_date``. A stock without a listing date is expected nowhere;
    the caller names it.
    """
    days = pd.DataFrame({"trade_date": sessions, "before": pd.Series(sessions).shift(1)})
    all_days = names.dropna(subset=["listing_date"]).merge(days, how="cross")
    left = all_days["delisting_date"].notna() & (all_days["trade_date"] > all_days["delisting_date"])
    first_after = left & ~(all_days["before"] > all_days["delisting_date"])
    # A stock that left before the first session of the window has no row in it.
    first_after &= all_days["before"].notna()
    return all_days.loc[(all_days["trade_date"] >= all_days["listing_date"]) & (~left | first_after), KEYS]


def missing_evidence(panel: pd.DataFrame, expected: pd.DataFrame, delisted: pd.Series, until: pd.Series,
                     records: pd.DataFrame) -> pd.DataFrame:
    """``symbol, trade_date, what`` of everything the panel cannot answer or should not hold.

    ``until``: :func:`known_until`; ``records``: :func:`valued_records`.
    """
    uncredited = panel.loc[panel["ca_basis"].eq(""), KEYS].merge(
        records[["symbol", "ex_date"]].drop_duplicates(), left_on=KEYS, right_on=["symbol", "ex_date"])
    both = panel[KEYS].merge(expected, on=KEYS, how="outer", indicator=True)
    traded = panel["gap_classification"].eq(GAP_TRADED)
    unknown_limit = panel["limit_up_status"].eq(MASK_UNKNOWN) | panel["limit_down_status"].eq(MASK_UNKNOWN)
    alive = panel["gap_classification"].ne(GAP_DELISTED)
    unexplained = panel["gap_classification"].isin(["MISSING_UNEXPLAINED", "PROVIDER_HISTORY_TRUNCATED"])
    leaving = panel["trade_date"].eq(panel["symbol"].map(delisted))         # no longer listed: no bar, no halt, no ST state
    parts = {
        "no_row_while_listed": both.loc[both["_merge"].eq("right_only"), KEYS],
        "row_outside_the_life": both.loc[both["_merge"].eq("left_only"), KEYS],
        "no_bar_and_no_halt": panel.loc[unexplained & ~leaving, KEYS],
        "st_unknown": panel.loc[alive & ~leaving & panel["st_status"].eq(MASK_UNKNOWN), KEYS],
        ADJUSTMENT_UNKNOWN: panel.loc[adjustment_unknown(panel, until), KEYS],
        "distribution_not_credited": uncredited[KEYS],
        "limit_undecided": panel.loc[traded & unknown_limit, KEYS],
    }
    return pd.concat([rows.assign(what=what) for what, rows in parts.items()], ignore_index=True)


def against_exchange(panel: pd.DataFrame, evidence: pd.DataFrame, day: pd.Timestamp,
                     previous: pd.Timestamp) -> tuple[dict[str, int], pd.DataFrame]:
    """(counts, every difference by name) between the rows of ``day`` and what was published for that day.

    ``evidence`` is the evening capture, or a vendor's list with the two limit prices only, whose
    middle is the previous close to half a cent. The previous close the exchange publishes must be
    our close of ``previous`` after the credits of ``day``: that proves dividends, share issues and
    the join of two sources at once.
    """
    whole = "trading_status" in evidence.columns
    if not whole:
        evidence = evidence[["symbol", "limit_up", "limit_down"]].dropna().assign(
            prev_close=lambda t: (t["limit_up"] + t["limit_down"]) / 2)
    rows = panel[panel["trade_date"].eq(day) & ~panel["delisting_writeoff"]]
    last = panel[panel["trade_date"].eq(previous)].set_index("symbol")["close"]
    pair = rows.assign(ours_before=rows["symbol"].map(last)).merge(
        evidence, on="symbol", how="outer", indicator=True, suffixes=("", "_published"))
    both, alone = pair["_merge"].eq("both"), pair["_merge"].ne("both")
    due = (pair["ours_before"] - pair["ca_cash_per_share"]) / (1.0 + pair["ca_share_ratio"])
    off = np.abs(half_up_cents(due.to_numpy(float)) - np.round(pair["prev_close"].to_numpy(float) * 100, 1))
    close = half_up_cents(pair["close"].to_numpy(float))
    first = both & pair["ours_before"].isna()
    traded = both & pair["gap_classification"].eq(GAP_TRADED)
    undecided = traded & (pair["limit_up_status"].eq(MASK_UNKNOWN) | pair["limit_down_status"].eq(MASK_UNKNOWN))
    # (which rows can be compared, where the two agree, ours, theirs)
    checks = {"previous_close": (both & ~first, off <= (0.0 if whole else 0.5), due, pair["prev_close"])}
    for column in ("limit_up", "limit_down"):
        # Without a printed limit the day has none and nothing can be closed at it.
        sealed = pair[column].notna() & (close == half_up_cents(pair[column].to_numpy(float)))
        checks[column] = (traded & ~undecided, pair[f"{column}_status"].eq(MASK_TRUE).eq(sealed), pair[f"{column}_status"], pair[column])
    if whole:
        checks |= {
            "only_one_side": (alone, ~alone, pair["_merge"].eq("left_only"), pair["_merge"].eq("right_only")),
            "halt": (both, pair["gap_classification"].ne(GAP_TRADED).eq(pair["trading_status"].ne("TRADED")),
                     pair["gap_classification"], pair["trading_status"]),
            "st": (both & pair["st_status"].ne(MASK_UNKNOWN), pair["st_status"].eq(MASK_TRUE).eq(pair["risk_warning"].eq(True)),
                   pair["st_status"], pair["risk_warning"]),
            "delisting_period": (both, pair["buy_excluded_reason"].eq("delisting_period").eq(pair["delisting_period"].eq(True)),
                                 pair["buy_excluded_reason"], pair["delisting_period"])}
    counts, found = {"rows": int(both.sum()), "first_sessions": int(first.sum()), "limits_undecided": int(undecided.sum())}, []
    for name, (asked, agrees, ours, theirs) in checks.items():
        bad = asked & ~agrees
        counts |= {f"{name}_compared": int(asked.sum()), f"{name}_differ": int(bad.sum())}
        found.append(pd.DataFrame({"symbol": pair.loc[bad, "symbol"], "trade_date": day, "check": name,
                                   "ours": ours[bad].astype(str), "published": theirs[bad].astype(str)}))
    return counts, pd.concat(found, ignore_index=True)


__all__ = ["ADJUSTMENT_UNKNOWN", "adjustment_unknown", "against_exchange", "continue_factors", "exclude_unknown_adjustment", "expected_rows",
           "known_until", "missing_evidence", "valued_records"]
