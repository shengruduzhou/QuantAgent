"""FUND_C33 section 8: the data gates that look at statements, coverage and readings.

Each function returns ``{"passed": bool, ...}`` with the numbers behind the answer. None
reads a price or a return. Gates 4 and 6 need the audited power study and live in the runner.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.slow_characteristics import READINGS, item_readings, quarter_number
from quantagent.data.manifest import hash_file
from quantagent.research.fund_c33 import ITEMS, LAST_DAY, Books, Market

# gate 2
MIN_SCORED_DAY, MIN_SCORED_PART, MIN_YEAR_NAMES = 0.85, 0.70, 200
# gate 3
CORRECTIONS = ("corrected_version", "report_correction", "accounting_error_correction")
LAST_CORRECTION_SIGNAL, WINDOW_MONTHS, MAX_GAP = pd.Timestamp("2023-08-31"), 24, 0.05
# gate 5
FACTOR, MAX_OPEN, MIN_CORRECT = 5.0, 0.0005, 0.995
RANDOM_NO_VENDOR, RANDOM_TABLE, SEED = 100, 400, 20261223


def gate1_dates(folder: Path, tag: str = "v1", panel: str = "slow_characteristics") -> dict:
    """The statement table and the panel are published, rebuilt without a difference, and hold no look-ahead."""
    out, files = {}, {"pit_statements": folder / "pit_statements.parquet", "panel": folder / f"{panel}.parquet"}
    for name, path in files.items():
        manifest = path.with_suffix(".manifest.json")
        recorded = json.loads(manifest.read_text()) if path.exists() and manifest.exists() else {}
        digest = hash_file(path)
        out[f"{name}_published"] = bool(digest) and digest in recorded.get("content_hashes", {}).values()
        out[f"{name}_dates_ok"] = recorded.get("pit_violation_count") == 0
    report_file = folder / f"truncation_report_{tag}.json"
    report = json.loads(report_file.read_text()) if report_file.exists() else {}
    out["rebuild_checked_these_files"] = bool(report.get("cuts")) and [
        report.get("pit_statements_sha256"), report.get("panel_sha256")] == [hash_file(p) for p in files.values()]
    out["rebuild_differences"] = report.get("differences")
    if out["panel_published"]:
        f = pd.read_parquet(files["panel"], columns=["trade_date", "fundamentals_available_at"])
        out["values_after_the_signal"] = int((f["fundamentals_available_at"] > f["trade_date"]).sum())
        out["rows_after_the_last_day"] = int((f["trade_date"] > LAST_DAY).sum())
    ok = all(v for k, v in out.items() if k.endswith(("_published", "_ok", "_files")))
    zero = [out["rebuild_differences"], out.get("values_after_the_signal"), out.get("rows_after_the_last_day")]
    return {"passed": ok and all(z == 0 and z is not None for z in zero), **out}


def later_delisted(market: Market, master: pd.DataFrame) -> np.ndarray:
    gone = master.drop_duplicates("symbol").set_index("symbol")["delisting_date"].reindex(market.symbols)
    return (pd.to_datetime(gone) <= LAST_DAY).to_numpy()


def gate2_coverage(market: Market, books: Books, items: dict[str, np.ndarray], master: pd.DataFrame) -> dict:
    """Share of the names eligible without a score that have one: by day, size third, industry, later delisted.

    Days include the extension signal; pooled shares use the 115 signals of the sample.
    """
    row, column = np.nonzero(market.eligible)
    cap = market.cap[row, column]
    f = pd.DataFrame({"t": row, "year": market.signals.year[row], "scored": books.use[row, column],
                      "industry": np.array(market.industries, object)[market.industry[row, column]],
                      "gone": later_delisted(market, master)[column]})
    edges = pd.Series(cap).groupby(row).quantile([1 / 3, 2 / 3]).unstack()
    f["third"] = 1 + (cap > edges[1 / 3].to_numpy()[row]).astype(int) + (cap > edges[2 / 3].to_numpy()[row])
    for name in ITEMS:
        f[name] = np.isfinite(items[name][row, column])
    day, third = f.groupby("t")["scored"].mean(), f.groupby(["t", "third"])["scored"].mean()
    f = f[f["t"] < len(market.signals) - 1]
    industry = f.groupby("industry")["scored"].mean()
    gone = f[f["gone"]]
    gone_year = gone.groupby("year")["scored"].agg(["size", "mean"])
    enough = gone_year[gone_year["size"] >= MIN_YEAR_NAMES]["mean"]
    checks = {"every_day": bool((day >= MIN_SCORED_DAY).all()), "every_size_third": bool((third >= MIN_SCORED_PART).all()),
              "every_industry": bool((industry >= MIN_SCORED_PART).all()),
              "later_delisted": bool(len(gone)) and gone["scored"].mean() >= MIN_SCORED_PART and bool((enough >= MIN_SCORED_PART).all())}
    return {"passed": all(checks.values()), "checks": checks, "lowest_day": [str(market.signals[day.idxmin()].date()), float(day.min())],
            "mean_day": float(day.mean()), "lowest_size_third": {int(k): float(v) for k, v in third.groupby(level=1).min().items()},
            "industries": industry.sort_values().round(4).to_dict(),
            "later_delisted": {"names": int(later_delisted(market, master).sum()), "name_months": int(len(gone)),
                               "share": float(gone["scored"].mean()) if len(gone) else None,
                               "by_year": {int(y): [int(r["size"]), round(float(r["mean"]), 4)] for y, r in gone_year.iterrows()}},
            "items_by_year": f.groupby("year")[["scored", *ITEMS]].mean().round(4).to_dict("index")}


def gate3_missingness(market: Market, books: Books, events: pd.DataFrame) -> dict:
    """Does a missing score foretell a later correction? Missing rate of names corrected within 24 months, less the rest."""
    use = np.flatnonzero(market.signals <= LAST_CORRECTION_SIGNAL)
    row, column = np.nonzero(market.eligible[use])
    missing = ~books.use[use][row, column]
    known = events[events["event_kind"].isin(CORRECTIONS) & events["ann_date"].notna() & (events["ann_date"] <= LAST_DAY)]

    def corrected(kinds) -> np.ndarray:
        out = np.zeros((len(use), len(market.symbols)), bool)
        dates = known[known["event_kind"].isin(kinds)].groupby("symbol")["ann_date"]
        for symbol, group in dates:
            j = market.symbols.get_indexer([symbol])[0]
            if j >= 0:
                days = np.sort(group.to_numpy())
                start = market.signals[use]
                out[:, j] = (np.searchsorted(days, (start + pd.DateOffset(months=WINDOW_MONTHS)).to_numpy(), side="right")
                             > np.searchsorted(days, start.to_numpy(), side="right"))
        return out[row, column]

    result = {}
    for name, kinds in (("any", CORRECTIONS), *((k, (k,)) for k in CORRECTIONS)):
        hit = corrected(kinds)
        if not hit.any() or hit.all():
            result[name] = {"name_months": int(hit.sum()), "gap": None}
            continue
        result[name] = {"name_months": int(hit.sum()), "missing": float(missing[hit].mean()),
                        "missing_rest": float(missing[~hit].mean()), "gap": float(missing[hit].mean() - missing[~hit].mean())}
    decisive = [result[k]["gap"] for k in ("any", "accounting_error_correction")]
    return {"passed": all(g is not None and abs(g) <= MAX_GAP for g in decisive), "name_months": int(len(row)), **result}


# -- gate 5 --------------------------------------------------------------------

def readings_used(market: Market, books: Books, items: dict[str, np.ndarray], panel: pd.DataFrame) -> pd.DataFrame:
    """(symbol, field, quarter) of every reading that entered a score of a name in the books."""
    newest = panel[["symbol", "trade_date", "report_period"]].dropna()
    row, column = market.signals.get_indexer(newest["trade_date"]), market.symbols.get_indexer(newest["symbol"])
    ok = (row >= 0) & (column >= 0)
    newest, row, column = newest[ok], row[ok], column[ok]
    keep = books.use[row, column]
    f = pd.DataFrame({"symbol": newest["symbol"].to_numpy(), "quarter": quarter_number(newest["report_period"]).to_numpy(),
                      **{name: np.isfinite(items[name][row, column]) for name in ITEMS}})[keep]
    parts = []
    for quarter, group in f.groupby("quarter"):
        for name, legs in item_readings(int(quarter)).items():
            symbols = group.loc[group[name], "symbol"].unique()
            parts += [pd.DataFrame({"symbol": symbols, "field": field, "quarter": q}) for field, q in legs]
    return pd.concat(parts).drop_duplicates().sort_values(["symbol", "field", "quarter"]).reset_index(drop=True)


def _long(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    f = frame.assign(quarter=quarter_number(frame["report_period"])).melt(["symbol", "quarter"], list(READINGS), "field", value)
    return f.dropna(subset=[value])


def _far(a: pd.Series, b: pd.Series) -> pd.Series:
    """Opposite signs, or five times apart or more. A missing side is not a finding here."""
    low, high = np.minimum(a.abs(), b.abs()), np.maximum(a.abs(), b.abs())
    return a.notna() & b.notna() & ((a * b < 0) | ((high >= FACTOR * low) & (high > 0)))


def numbers_to_check(used: pd.DataFrame, readings: pd.DataFrame, income: pd.DataFrame, balance: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """(every reading to compare by hand with its filing, readings used that have no vendor value).

    ``filing_value`` is empty and is filled in by a person.
    """
    mainland = readings["symbol"].str.endswith((".SH", ".SZ")) & (readings["available_at"] <= LAST_DAY)
    first = _long(readings[mainland], "value")
    vendor = _long(income[["symbol", "report_period", "net_profit_parent"]].merge(
        balance[["symbol", "report_period", "equity_parent", "total_assets"]], how="outer"), "vendor_value")
    keys = ["symbol", "field", "quarter"]
    table = first.merge(vendor, on=keys, how="left").sort_values([*keys[:2], "quarter"])
    kind = [table["symbol"], table["field"], table["quarter"] % 4]      # the same type of report of the same company
    before, after = table.groupby(kind)["value"].shift(1), table.groupby(kind)["value"].shift(-1)
    table["neighbour_far"] = _far(table["value"], before) | _far(table["value"], after) | (before.isna() & after.isna())
    mine = used.merge(table, on=keys, how="left", validate="one_to_one")
    if mine["value"].isna().any():
        raise ValueError("a score rests on a reading that is not in the table of first-reported values")
    without = mine[mine["vendor_value"].isna()]
    rng = np.random.default_rng(SEED)

    def draw(frame: pd.DataFrame, n: int) -> pd.DataFrame:
        return frame.iloc[np.sort(rng.choice(len(frame), min(n, len(frame)), replace=False))]

    out = pd.concat([mine[_far(mine["value"], mine["vendor_value"])].assign(check="differs_from_vendor"),
                     without[without["neighbour_far"]].assign(check="no_vendor_far_from_neighbours"),
                     draw(without, RANDOM_NO_VENDOR).assign(check="no_vendor_random"),
                     draw(table, RANDOM_TABLE).assign(check="table_random")], ignore_index=True)
    end = [pd.Period(year=q // 4, quarter=q % 4 + 1, freq="Q").end_time.date().isoformat() for q in out["quarter"]]
    documents = readings.assign(quarter=quarter_number(readings["report_period"]))[["symbol", "quarter", "document_url"]]
    out = out.assign(report_period=end).merge(documents, on=["symbol", "quarter"], how="left", validate="many_to_one")
    out["filing_value"] = np.nan
    return out[["check", "symbol", "report_period", "field", "value", "vendor_value", "document_url", "filing_value"]], len(without)


def gate5_numbers(prepared: pd.DataFrame, checked: pd.DataFrame, used: int, used_without_vendor: int) -> dict:
    """Section 8.5 from the file a person filled in: ``filing_value`` in CNY; empty = not resolved."""
    keys = ["check", "symbol", "report_period", "field"]
    a, b = prepared.sort_values(keys).reset_index(drop=True), checked.sort_values(keys).reset_index(drop=True)
    if not (a[keys].astype(str).equals(b[keys].astype(str)) and np.allclose(a["value"], b["value"], rtol=1e-9)):
        raise ValueError("the checked file is not the prepared list")
    printed = pd.to_numeric(b["filing_value"], errors="coerce")
    right = (printed - b["value"]).abs() <= np.maximum(1.0, 1e-6 * b["value"].abs())       # the printed figure in CNY
    out, checks = {}, {}
    for name, base in (("differs_from_vendor", used), ("no_vendor_far_from_neighbours", used_without_vendor), ("no_vendor_random", None)):
        mask = b["check"].eq(name)
        base = int(mask.sum()) if base is None else base
        open_ = int((mask & ~right).sum())
        out[name] = {"listed": int(mask.sum()), "not_resolved": open_, "of": base}
        checks[name] = open_ <= MAX_OPEN * base
    table = b["check"].eq("table_random")
    share = float(right[table].mean()) if table.any() else 0.0
    out["table_random"] = {"listed": int(table.sum()), "correct": share}
    checks["table_random"] = int(table.sum()) >= RANDOM_TABLE and share >= MIN_CORRECT
    checks["no_vendor_random"] &= out["no_vendor_random"]["listed"] >= min(RANDOM_NO_VENDOR, used_without_vendor)
    return {"passed": all(checks.values()), "checks": checks, **out, "readings_used": used, "without_vendor": used_without_vendor}


__all__ = ["gate1_dates", "gate2_coverage", "gate3_missingness", "gate5_numbers", "later_delisted", "numbers_to_check",
           "readings_used"]
