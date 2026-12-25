"""Return on equity, net margin and gross margin of strategy S4 after the vendor's file ends (ledger D-F9).

The frozen file ``tickflow_fin_features.parquet`` holds, per stock and session, the figures of the last report
published by then. It ends on 2026-05-15 and its vendor is closed to us. This module carries the same three
figures on from three sources: a community table (A), Eastmoney's statements (B) and Sina's statements (S). A
figure is taken only where all three agree; elsewhere it is computed from the filing itself, or left empty.
The limits below were registered on 2026-12-25 before the two new quarters were compared.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

FIGURES = ("roe", "net_margin", "gross_margin")
AMOUNTS = ("net_profit", "net_profit_parent", "revenue", "operating_cost", "equity_begin", "equity_end")
LAST_FROZEN = pd.Timestamp("2026-05-15")
KNOWN_QUARTERS = tuple(pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"]))
SAME_VERSION_QUARTERS = KNOWN_QUARTERS[-2:]      # of the earlier ones B keeps only the next year's comparatives
NEW_QUARTERS = tuple(pd.to_datetime(["2026-06-30", "2026-09-30"]))

TOLERANCE = 0.05                # percentage points
MIN_WITHIN = 0.97
MIN_RANK_CORRELATION = 0.998
MIN_SAME_VERSION = 0.80         # share of the names that must be comparable in one version
MIN_SAME_DAY = 0.98
SAMPLE, SAMPLE_SEED, MAX_WRONG = 60, 20261225, 1
MIN_TIMELY = 0.95               # of the lowest share after any deadline in 2022-2025
MAX_UNEXPLAINED_JUMPS = 0.01


def figures(amounts: pd.DataFrame) -> pd.DataFrame:
    """The three figures in percent, as the frozen file defines them, from amounts of the year to date."""
    a = amounts.astype(float)
    equity = (a["equity_begin"] + a["equity_end"]) / 2
    revenue = a["revenue"].where(a["revenue"] > 0)
    return pd.DataFrame({
        "roe": a["net_profit_parent"] / equity.where(equity > 0) * 100,
        "net_margin": a["net_profit"] / revenue * 100,
        "gross_margin": (1 - a["operating_cost"] / revenue) * 100}, index=a.index).round(4)


def close(x: pd.Series, y: pd.Series) -> pd.Series:
    return (x - y).abs() <= TOLERANCE + 1e-9


# --------------------------------------------------------------------------- sources, one row per name and quarter

def _statement_quarters(income: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Join a quarter's income with its closing equity and the equity at the end of the year before."""
    income = income.assign(opening=pd.to_datetime((income["period_end"].dt.year - 1).astype(str) + "-12-31"))
    closing = balance.rename(columns={"equity": "equity_end", "version": "version_end", "notice": "notice_end"})
    opening = balance.drop(columns="notice").rename(
        columns={"period_end": "opening", "equity": "equity_begin", "version": "version_begin"})
    joined = income.merge(closing, on=["symbol", "period_end"], how="left", validate="1:1")
    joined = joined.merge(opening, on=["symbol", "opening"], how="left", validate="m:1").drop(columns="opening")
    return pd.concat([joined, figures(joined[list(AMOUNTS)])], axis=1)


def eastmoney_quarters(income: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Source B from the raw rows of its income and balance tables."""
    def tidy(raw: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
        if set(raw["CURRENCY"].dropna()) - {"CNY"}:
            raise ValueError(f"amounts in {sorted(set(raw['CURRENCY'].dropna()))}")
        out = raw.rename(columns={"SECUCODE": "symbol", **names})
        for new, old in (("period_end", "REPORT_DATE"), ("notice", "NOTICE_DATE"), ("version", "UPDATE_DATE")):
            out[new] = pd.to_datetime(out[old])
        return out[["symbol", "period_end", "notice", "version", *names.values()]]

    rows = _statement_quarters(
        tidy(income, {"NETPROFIT": "net_profit", "PARENT_NETPROFIT": "net_profit_parent",
                      "OPERATE_INCOME": "revenue", "OPERATE_COST": "operating_cost"}),
        tidy(balance, {"TOTAL_PARENT_EQUITY": "equity"}))
    rows["version"] = rows[["notice", "notice_end", "version", "version_end", "version_begin"]].max(axis=1)
    rows["notice"] = rows[["notice", "notice_end"]].max(axis=1)
    return rows.drop(columns=["notice_end", "version_end", "version_begin"])


def sina_quarters(income: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """Source S from the statement tables of ``runtime/data/u0/fundamentals``."""
    keys = {"report_period": "period_end", "vendor_publish_date": "notice"}
    income = income.rename(columns=keys)[["symbol", "period_end", "notice", *AMOUNTS[:4]]]
    balance = balance.rename(columns=keys | {"equity_parent": "equity"})[["symbol", "period_end", "notice", "equity"]]
    rows = _statement_quarters(income.assign(version=pd.NaT), balance.assign(version=pd.NaT))
    return rows.drop(columns=["notice_end", "version", "version_end", "version_begin"])


def community_quarters(table: pd.DataFrame) -> pd.DataFrame:
    """Source A: fractions, one row per name and quarter."""
    t = table[table["stock_code"].str[0].isin(list("036"))]
    out = pd.DataFrame({
        "symbol": t["stock_code"] + np.where(t["stock_code"].str[0].eq("6"), ".SH", ".SZ"),
        "period_end": pd.to_datetime(t["stat_date"]), "notice": pd.to_datetime(t["pub_date"]),
        "roe": t["roe"] * 100, "net_margin": t["net_profit_margin"] * 100, "gross_margin": t["gross_margin"] * 100})
    if out.duplicated(["symbol", "period_end"]).any():
        raise ValueError("source A has two rows for one quarter")
    return out


def our_quarters(folder: str | Path) -> pd.DataFrame:
    """Every row the closed vendor served, in the order it was stored."""
    files = sorted(Path(folder).glob("*.parquet"))
    # a bank's file has no column for the gross margin
    q = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)[
        ["symbol", "period_end", "announce_date", *FIGURES]]
    q["period_end"], q["announce_date"] = pd.to_datetime(q["period_end"]), pd.to_datetime(q["announce_date"])
    return q


# ------------------------------------------------------------------------------------------------ comparison

def agreement(x: pd.Series, y: pd.Series, expected_empty: pd.Series | None = None) -> dict:
    """How well two aligned columns agree. A figure only one side has counts as a disagreement."""
    use = x.notna() | y.notna()
    if expected_empty is not None:
        use &= ~expected_empty
    both = x.notna() & y.notna() & use
    return {"names": int(use.sum()), "one_side_only": int((use & ~both).sum()),
            "within": float(close(x, y)[use].mean()) if use.any() else 0.0,
            "rank_correlation": float(x[both].corr(y[both], method="spearman")) if both.sum() > 2 else 0.0}


def three_way(names: list[str], quarter: pd.Timestamp, a: pd.DataFrame, b: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    """One row per name: the figures of the three sources, side by side."""
    out = pd.DataFrame(index=pd.Index(names, name="symbol"))
    for tag, source in (("a", a), ("b", b), ("s", s)):
        rows = source[source["period_end"] == quarter].set_index("symbol")
        keep = [*FIGURES, "notice", *(["version"] if tag == "b" else [])]
        out = out.join(rows[keep].add_suffix(f"_{tag}"), how="left")
        out[f"has_{tag}"] = out.index.isin(rows.index)
    for f in FIGURES:
        # empty by definition: both statement sources have the report and neither gives a figure
        out[f"empty_{f}"] = out["has_b"] & out["has_s"] & out[f"{f}_b"].isna() & out[f"{f}_s"].isna()
        out[f"agreed_{f}"] = out[f"empty_{f}"] | (close(out[f"{f}_a"], out[f"{f}_b"]) & close(out[f"{f}_s"], out[f"{f}_b"]))
    return out


def draw_sample(tables: list[pd.DataFrame]) -> list[list[str]]:
    """The names to be read from the filing, per quarter: drawn among those that would be taken unread."""
    rng = random.Random(SAMPLE_SEED)
    return [sorted(rng.sample(sorted(t.index[t[[f"agreed_{f}" for f in FIGURES]].all(axis=1)
                                             & t["has_a"] & t["has_b"] & t["has_s"]]), SAMPLE)) for t in tables]


# ------------------------------------------------------------------------------------------------ acceptance

def accept(table: pd.DataFrame, quarter: pd.Timestamp, first_filed: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """The accepted figures of a quarter and the day from which they count.

    ``first_filed`` (index symbol): ``filed`` and ``revised``, the days of the first report and of its first
    correction on cninfo. ``readings`` (index symbol): figures computed from the first version of the filing.
    """
    t = table[table["has_a"] | table["has_b"] | table["has_s"]].join(first_filed, how="left")
    read = readings.reindex(t.index)
    out = pd.DataFrame(index=t.index)
    out["period_end"] = quarter
    origin = []
    for f in FIGURES:
        agreed = t[f"agreed_{f}"]
        out[f] = t[f"{f}_b"].where(agreed, read[f])
        origin.append(np.where(agreed, "three sources", np.where(t.index.isin(readings.index), "filing", "none")))
    out["origin"] = ["; ".join(f"{f}: {o}" for f, o in zip(FIGURES, row)) for row in zip(*origin)]
    published = t[["notice_a", "notice_b", "filed"]].max(axis=1)
    version = pd.concat([published, t["version_b"], t["revised"]], axis=1).max(axis=1)
    same = pd.concat([close(read[f], out[f]) | (read[f].isna() & out[f].isna()) for f in FIGURES], axis=1).all(axis=1)
    unread = ~pd.Series(t.index.isin(readings.index), index=t.index)
    out["published"], out["version"] = published, version
    out["announce_date"] = published.where((version <= published) | (same & ~unread), version)
    if (out["announce_date"] < t["filed"]).any() or out["announce_date"].isna().any():
        raise ValueError("a figure would count before its report was filed")
    return out.reset_index()


# ------------------------------------------------------------------------------------------------ the daily file

def newest_period(events: pd.DataFrame) -> pd.DataFrame:
    """Drop every row that reports an older quarter than one already published, and all but the last row of a day."""
    e = events.reset_index(drop=True).reset_index().sort_values(["symbol", "announce_date", "period_end", "index"])
    e = e[e["period_end"] >= e.groupby("symbol")["period_end"].cummax()]
    return e.drop_duplicates(["symbol", "announce_date"], keep="last").drop(columns="index")


def _dated(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    return rows.assign(**{column: rows[column].astype("datetime64[ns]")})


def as_of(days: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per name and session the newest published quarter; a figure counts from its publication day."""
    left = _dated(days[["symbol", "trade_date"]], "trade_date").sort_values(["trade_date", "symbol"])
    right = _dated(newest_period(events), "announce_date").sort_values("announce_date")
    out = pd.merge_asof(left, right, left_on="trade_date", right_on="announce_date", by="symbol", direction="backward")
    return out.sort_values(["symbol", "trade_date"], ignore_index=True)


def as_first_built(days: pd.DataFrame, quarters: pd.DataFrame) -> pd.DataFrame:
    """The original builder, line for line: among rows of one day it takes whichever the sort leaves last."""
    by_name = dict(tuple(_dated(quarters, "announce_date").groupby("symbol", sort=False)))
    frames = []
    for symbol, own in _dated(days, "trade_date").groupby("symbol", sort=False):
        q = by_name[symbol].reset_index(drop=True).sort_values("announce_date")
        frames.append(pd.merge_asof(own[["trade_date"]], q, left_on="trade_date", right_on="announce_date",
                                    direction="backward").assign(symbol=symbol))
    return pd.concat(frames, ignore_index=True)


def extend(frozen: pd.DataFrame, sessions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """The frozen rows unchanged, then one row per later session of each frozen name."""
    names = set(frozen["symbol"])
    later = sessions[(sessions["trade_date"] > LAST_FROZEN) & sessions["symbol"].isin(names)]
    if later.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("a session appears twice")
    columns = ["symbol", "trade_date", *FIGURES]
    out = pd.concat([frozen[columns], as_of(later, events)[columns]], ignore_index=True)
    return out.sort_values(["symbol", "trade_date"], kind="stable", ignore_index=True)


def same_cells(x: pd.DataFrame, y: pd.DataFrame, columns: tuple[str, ...]) -> int:
    """Number of cells that differ; raises when the rows are not the same rows."""
    keys = ["symbol", "trade_date"]
    if len(x) != len(y) or not (x[keys].to_numpy() == y[keys].to_numpy()).all():
        raise ValueError("not the same rows")
    return int(sum((~((x[c].to_numpy() == y[c].to_numpy()) | (x[c].isna().to_numpy() & y[c].isna().to_numpy()))).sum()
                   for c in columns))


def deadline_shares(days: pd.DataFrame, events: pd.DataFrame, first_year: int, last_year: int) -> pd.DataFrame:
    """Per statutory deadline: the share of names whose newest quarter, on the next session, is the one then due."""
    held = as_of(days, events)
    sessions = np.sort(days["trade_date"].unique())
    rows = []
    for year in range(first_year, last_year + 1):
        for deadline, due in (("04-30", "03-31"), ("08-31", "06-30"), ("10-31", "09-30")):
            later = sessions[sessions > np.datetime64(f"{year}-{deadline}")]
            if len(later) and (later[0] - np.datetime64(f"{year}-{deadline}")) < np.timedelta64(15, "D"):
                day = held[held["trade_date"] == later[0]]
                rows.append({"deadline": f"{year}-{deadline}", "session": str(later[0])[:10], "names": len(day),
                             "share": float((day["period_end"] >= pd.Timestamp(f"{year}-{due}")).mean())})
    return pd.DataFrame(rows)
