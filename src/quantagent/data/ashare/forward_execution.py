"""Evidence of the execution panel after the certified end, and the checks on that panel.

The panel itself is built by :mod:`execution_panel` with the masks of :mod:`gold_bridge`, as
the certified one is. Here is only what the certified build does not need: two factor tables
joined on one level, the day up to which a stock's distributions are known, the rows a listed
stock must have, the comparison with the previous close and the price limits the exchange
published for a day, and :func:`load_forward_panel`, the only way to read the result.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.execution_panel import CA_BASIS_FACTOR_VALUE, GAP_DELISTED, GAP_TRADED
from quantagent.data.ashare.gold_bridge import MASK_TRUE, MASK_UNKNOWN
from quantagent.market_rules.ashare import half_up_cents

KEYS = ["symbol", "trade_date"]
ADJUSTMENT_UNKNOWN = "adjustment_unknown"
DATASET = "u0_forward_execution_panel"
PANEL_FILE, MANIFEST_FILE = "forward_holdout_execution.parquet", "execution_panel_manifest.json"
MISSING_FILE, DIFFERENCES_FILE = "missing_evidence.parquet", "published_differences.parquet"
#: Before the join both factor pages must name the same ex-days for this long; else a step may have moved across it.
JOIN_OVERLAP = pd.Timedelta(days=30)
LARGE_STEP = 0.05
#: Listed, but no reason to call the panel incomplete: the row says itself that the limit is unknown.
NOT_BLOCKING = frozenset({"limit_undecided"})


def _level_at(factors: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """Factor in force on ``day`` for each symbol with a step by then."""
    known = factors[factors["effective_date"] <= day].sort_values("effective_date", kind="mergesort")
    return known.groupby("symbol")["hfq_factor"].last()


def _recent_ex_days(factors: pd.DataFrame, join: pd.Timestamp) -> dict[str, frozenset]:
    """Days within ``JOIN_OVERLAP`` before the join on which each stock's factor changed."""
    rows = factors.sort_values(["symbol", "effective_date"], kind="mergesort")
    ratio = rows["hfq_factor"] / rows.groupby("symbol")["hfq_factor"].shift()
    recent = rows["effective_date"].gt(join - JOIN_OVERLAP) & rows["effective_date"].le(join)
    steps = rows[recent & (ratio - 1.0).abs().gt(1e-9)]
    return steps.groupby("symbol")["effective_date"].agg(frozenset).to_dict()


def continue_factors(certified: pd.DataFrame, newer: pd.DataFrame, join: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """(certified steps up to ``join`` and the newer table's later steps, stocks whose level was rescaled, stocks not joined).

    A vendor that restates an old step moves the level of every later one. Only the ratio of a
    later step to the level at the join is taken, so the restatement makes no step of its own.
    Where that ratio cannot be trusted, the later steps are left out and the stock is named with the
    reason: the newer page has no level at the join, or the two pages differ in the last ex-days before
    it (a step moved across the join would be counted twice). Nothing after the join is known of such a stock.
    """
    old, new = (t.assign(effective_date=t["effective_date"].astype("datetime64[ns]")).dropna(subset=["effective_date"])
                for t in (certified, newer))
    old, late = old[old["effective_date"] <= join], new[new["effective_date"] > join]
    ours, theirs = _level_at(old, join), _level_at(new, join)
    both = ours.index.intersection(theirs.index)
    ours_recent, theirs_recent = _recent_ex_days(old, join), _recent_ex_days(new, join)
    doubtful = {s: "the newer page has no level at the join" for s in ours.index.intersection(late["symbol"]).difference(theirs.index)}
    doubtful |= {s: "the two pages differ in the last ex-days before the join" for s in both
                 if ours_recent.get(s, frozenset()) != theirs_recent.get(s, frozenset())}
    late = late[~late["symbol"].isin(doubtful)]
    # Without a certified page the panel is at level 1 up to the join.
    scale = late["symbol"].map(ours).astype(float).fillna(1.0).to_numpy() / late["symbol"].map(theirs).astype(float).fillna(1.0).to_numpy()
    moved = pd.Series(scale, index=late["symbol"].to_numpy(), dtype=float)
    moved = moved[(moved - 1.0).abs() > 1e-9].groupby(level=0).first()
    late = late.assign(hfq_factor=late["hfq_factor"].to_numpy() * np.where(np.abs(scale - 1.0) > 1e-9, scale, 1.0))
    return (pd.concat([old, late], ignore_index=True).sort_values(["symbol", "effective_date"], kind="mergesort")
            .reset_index(drop=True), moved, pd.Series(doubtful, dtype=object))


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
    """Last day (China) that was over when each stock's factor page was read: later steps are unknown, not absent.

    A page read before the close of a day (15:00) says nothing certain about that day.
    """
    read = pd.concat([t[["symbol", "retrieved_at"]] for t in tables], ignore_index=True)
    china = pd.to_datetime(read["retrieved_at"], utc=True, format="ISO8601").dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    day = (china - pd.Timedelta(hours=15)).dt.normalize()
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


def factor_steps(panel: pd.DataFrame) -> pd.DataFrame:
    """``symbol, trade_date, step, ca_basis, fits`` of every ex-day; ``fits``: the day's trades lie within the board's
    price band around the previous close after the step. A false step of any size above the band shows here, on
    every session, also where nothing was published to compare with."""
    before = panel.groupby("symbol")[["close", "adjust_factor"]].shift()
    step = panel["adjust_factor"] / before["adjust_factor"]
    rows = panel.assign(step=step, due=before["close"] / step)[step.sub(1.0).abs().gt(1e-9) & ~panel["delisting_writeoff"]]
    beijing, growth = rows["symbol"].str.endswith(".BJ"), rows["symbol"].str[:2].isin(["30", "68"])
    band = np.select([beijing, growth], [0.30, 0.20], 0.10)
    outside = rows["high"].gt(rows["due"] * (1 + band) + 0.011) | rows["low"].lt(rows["due"] * (1 - band) - 0.011)
    return rows.assign(fits=~(outside & rows["gap_classification"].eq(GAP_TRADED)))[[*KEYS, "step", "ca_basis", "fits"]].reset_index(drop=True)


def large_steps_without_record(steps: pd.DataFrame) -> pd.DataFrame:
    """Steps of at least ``LARGE_STEP`` that no dividend record explains; they are credited at the factor's value."""
    return steps[steps["step"].sub(1.0).abs().ge(LARGE_STEP) & steps["ca_basis"].eq(CA_BASIS_FACTOR_VALUE)].reset_index(drop=True)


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
    steps = factor_steps(panel)
    parts = {
        "no_row_while_listed": both.loc[both["_merge"].eq("right_only"), KEYS],
        "row_outside_the_life": both.loc[both["_merge"].eq("left_only"), KEYS],
        "no_bar_and_no_halt": panel.loc[unexplained & ~leaving, KEYS],
        "st_unknown": panel.loc[alive & ~leaving & panel["st_status"].eq(MASK_UNKNOWN), KEYS],
        ADJUSTMENT_UNKNOWN: panel.loc[adjustment_unknown(panel, until), KEYS],
        "distribution_not_credited": uncredited[KEYS],
        "step_outside_the_days_range": steps.loc[~steps["fits"], KEYS],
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


def gaps(missing: pd.DataFrame, differences: pd.DataFrame, manifest: Mapping) -> dict[str, set[str]]:
    """Everything that keeps the panel from being COMPLETE: kind of gap -> stocks (for ``bars_status`` the status)."""
    found = {str(what): set(rows["symbol"]) for what, rows in missing.groupby("what") if what not in NOT_BLOCKING}
    found |= {f"published_{check}": set(rows["symbol"]) for check, rows in differences.groupby("check")}
    if manifest["without_listing_date"]:
        found["without_listing_date"] = set(manifest["without_listing_date"])
    if manifest["bars_status"] != "COMPLETE":
        found["bars_status"] = {manifest["bars_status"]}
    return found


def load_forward_panel(folder: str | Path, *, accepted: Mapping[str, Collection[str]] | None = None,
                       since: str | pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """(rows from ``since`` on, manifest) of a panel written by ``u0_extend_panel.py execution``; the only way to read it.

    Refuses a file that is not the one the manifest describes, and a panel with gaps unless the caller accepts each
    by name: ``accepted={"st_unknown": ["301688.SZ"], "bars_status": ["INCOMPLETE"]}``. With ``since`` only gaps
    from that day on count. The sessions nobody could compare are in ``manifest["not_compared"]``.
    The window is the frozen FRESH one: a program that calls this needs a registration.
    """
    folder = Path(folder)
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("dataset") != DATASET:
        raise ValueError(f"{folder} is not a {DATASET}")
    for name in {PANEL_FILE, MISSING_FILE, DIFFERENCES_FILE, *manifest["files"]}:
        if manifest["files"].get(name) != hashlib.sha256((folder / name).read_bytes()).hexdigest():
            raise ValueError(f"{folder / name} is not the file its manifest describes")
    missing, differences = pd.read_parquet(folder / MISSING_FILE), pd.read_parquet(folder / DIFFERENCES_FILE)
    if (manifest["status"] == "COMPLETE") != (not gaps(missing, differences, manifest)):
        raise ValueError(f"{folder}: status {manifest['status']} contradicts its own tables")
    first = pd.Timestamp(since) if since is not None else pd.Timestamp(manifest["window"][0])
    left = {}
    for kind, names in gaps(missing[missing["trade_date"] >= first], differences[differences["trade_date"] >= first], manifest).items():
        if open_ := sorted(names - set((accepted or {}).get(kind, ()))):
            left[kind] = open_
    if left:
        few = {kind: names if len(names) <= 10 else [*names[:10], f"and {len(names) - 10} more"] for kind, names in left.items()}
        raise ValueError(f"{folder} is {manifest['status']}; not accepted: {few}")
    panel = pd.read_parquet(folder / PANEL_FILE)
    return panel[panel["trade_date"] >= first].reset_index(drop=True), manifest


__all__ = ["ADJUSTMENT_UNKNOWN", "DATASET", "DIFFERENCES_FILE", "MANIFEST_FILE", "MISSING_FILE", "PANEL_FILE", "adjustment_unknown",
           "against_exchange", "continue_factors", "exclude_unknown_adjustment", "expected_rows", "factor_steps", "gaps", "known_until",
           "large_steps_without_record", "load_forward_panel", "missing_evidence", "valued_records"]
