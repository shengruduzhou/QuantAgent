"""One row per earnings preview or flash result, read from the notice as first published.

Every row holds only what its own notice says and what had been published before it: last
year's profit as first reported, and how many notices on the same period came earlier. A
later revision is a row of its own and never changes an earlier one.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

from quantagent.data.ashare.disclosures import next_session
from quantagent.data.ashare.guidance_values import notice_kind, notice_period, read_flash, read_preview, title_mark

#: no company has announced a profit or a loss of this size (CNY); such a reading has the wrong unit
LARGEST_PROFIT = 5e11
COLUMNS = ["symbol", "report_period", "kind", "is_revision", "notice_number", "ann_date", "available_at",
           "lower", "upper", "middle", "growth_lower", "growth_upper", "basis", "prior_profit",
           "revenue", "equity", "total_assets", "revenue_prior", "equity_prior", "total_assets_prior", "checks",
           "quality_status", "title", "title_mark", "quote", "document_id", "document_url", "sha256", "retrieved_at", "source"]
#: statuses that carry a figure of the period's profit
READ = ("OK", "ONE_SIDED", "UNCHECKED")


def read_notice(title: str, text: str, ann_date: object, prior_of) -> dict:
    """The columns a notice fills by itself; ``prior_of(period)`` is last year's profit as known on the day."""
    kind, revision = notice_kind(title)
    period = notice_period(title, text, ann_date)
    row = {"kind": kind, "is_revision": revision, "report_period": period}
    if len(re.findall("[\u4e00-\u9fff]", text)) < 40:
        return row | {"quality_status": "UNREADABLE"}          # a scanned page, or a font without a character map
    if kind == "other":
        return row | {"quality_status": "NOT_A_RESULT"}
    prior = prior_of(period) if period else None
    if kind == "flash":
        flash = read_flash(text, title)
        profit = flash.values.get("net_profit_parent")
        if flash.values:
            return row | {
                "lower": profit, "upper": profit, "basis": "table" if profit is not None else None,
                "prior_profit": flash.prior.get("net_profit_parent"),
                "revenue": flash.values.get("revenue"), "equity": flash.values.get("equity_parent"),
                "total_assets": flash.values.get("total_assets"), "revenue_prior": flash.prior.get("revenue"),
                "equity_prior": flash.prior.get("equity_parent"), "total_assets_prior": flash.prior.get("total_assets"),
                "checks": ";".join(f"{name}={flash.checks[name]}" for name in sorted(flash.checks)),
                "quote": flash.quotes.get("net_profit_parent") or next(iter(flash.quotes.values())),
                "quality_status": "NO_PROFIT" if profit is None else flash.status}
    read = read_preview(text, title, prior)
    if kind == "unnamed":
        told = read.status in ("OK", "ONE_SIDED", "GROWTH_ONLY") and period and re.search(
            r"(?:预计|预测|测算)[^。]{0,60}(?:净利|亏损|盈利)", read.quote + text[:6000].replace("\n", ""))
        row["kind"] = "preview" if told else "other"
        if not told:
            return row | {"quality_status": "NOT_A_RESULT"}
    status = "NO_TABLE" if kind == "flash" and read.status != "OK" else read.status
    return row | {"lower": read.lower, "upper": read.upper, "growth_lower": read.growth_lower,
                  "growth_upper": read.growth_upper, "basis": read.basis, "prior_profit": read.prior,
                  "quote": read.quote, "quality_status": status}


def build(notices: pd.DataFrame, read: Iterable[dict], sessions) -> pd.DataFrame:
    """The table: ``notices`` (symbol, ann_date, title, document columns) beside what was ``read`` from each."""
    out = pd.concat([notices.reset_index(drop=True), pd.DataFrame(list(read))], axis=1).reindex(
        columns=[c for c in COLUMNS if c not in ("available_at", "middle", "notice_number", "title_mark")])
    out["report_period"] = pd.to_datetime(out["report_period"])
    figures = ["lower", "upper", "growth_lower", "growth_upper", "prior_profit", "revenue", "equity", "total_assets",
               "revenue_prior", "equity_prior", "total_assets_prior"]
    out[figures] = out[figures].astype(float)
    absurd = out[["lower", "upper"]].abs().max(axis=1) > LARGEST_PROFIT
    out.loc[absurd, ["lower", "upper"]], out.loc[absurd, "quality_status"] = np.nan, "WRONG_UNIT"
    out.loc[out["report_period"].isna() & out["quality_status"].isin((*READ, "GROWTH_ONLY", "TEXT_ONLY")), "quality_status"] = "NO_PERIOD"
    out["middle"] = (out["lower"] + out["upper"]) / 2
    out["title_mark"] = out["title"].map(title_mark)
    out["available_at"] = next_session(out["ann_date"], sessions)
    order = pd.to_numeric(out["document_id"], errors="coerce")
    out = out.assign(_order=order).sort_values(["symbol", "ann_date", "_order"], kind="stable").drop(columns="_order")
    out["notice_number"] = out.groupby(["symbol", "report_period", "kind"], dropna=False).cumcount() + 1
    return out[COLUMNS].reset_index(drop=True)


def completeness(wanted: pd.DataFrame, table: pd.DataFrame, delisted: set[str]) -> pd.DataFrame:
    """Per year, exchange and later delisted or not: notices listed, fetched, and first notices with a profit figure."""
    keyed = table.set_index("document_id")
    at = wanted["announcementId"].astype(str)
    status = at.map(keyed["quality_status"])
    groups = [wanted["ann_date"].dt.year.rename("year"), wanted["symbol"].str[-2:].rename("exchange"),
              wanted["symbol"].isin(delisted).rename("later_delisted")]
    results = ~status.eq("NOT_A_RESULT")
    first = status.notna() & results & at.map(keyed["notice_number"]).eq(1)
    return pd.DataFrame({"notices": results, "fetched": status.notna() & results, "first": first,
                         "first_read": first & status.isin(READ)}).groupby(groups).sum().reset_index()


def outliers(table: pd.DataFrame, vendor: pd.DataFrame, reported: pd.Series, ratio: float = 1.5) -> pd.DataFrame:
    """Readings ``ratio`` times away from the vendor's figure of the same day or the later report, or of the other sign.

    Only for checking the reader against the text: both figures may be later than the notice.
    """
    rows = table[table["quality_status"].isin(READ) & table["report_period"].notna()].copy()
    rows["value"] = rows["middle"].fillna(rows["lower"]).fillna(rows["upper"])
    rows = rows[rows["value"].notna()].merge(vendor, on=["symbol", "report_period", "ann_date", "kind"], how="left")
    rows["reported"] = pd.MultiIndex.from_frame(rows[["symbol", "report_period"]]).map(reported)

    def far(other: pd.Series) -> pd.Series:
        low, high = np.minimum(rows["value"].abs(), other.abs()), np.maximum(rows["value"].abs(), other.abs())
        return other.notna() & ((np.sign(rows["value"]) != np.sign(other)) | (high > ratio * low)) & ((rows["value"] - other).abs() > 1e4)

    rows["far_from_vendor"], rows["far_from_report"] = far(rows["vendor_value"]), far(rows["reported"])
    keep = rows["far_from_vendor"] | rows["far_from_report"]
    return rows.loc[keep, ["document_id", "document_url", "symbol", "report_period", "kind", "ann_date", "title", "lower", "upper",
                           "basis", "quality_status", "vendor_value", "reported", "far_from_vendor", "far_from_report", "quote"]]


def draw_sample(table: pd.DataFrame, size: int, seed: int, least: int = 5) -> pd.DataFrame:
    """Random notices in proportion to their number per year and kind, at least ``least`` from each such group."""
    pool = table[~table["quality_status"].eq("NOT_A_RESULT")].sort_values("document_id")
    groups = pool.groupby([pool["ann_date"].dt.year, "kind"])
    count = groups.size()
    share = (count / count.sum() * size).clip(lower=np.minimum(count, least))
    take = np.floor(share).astype(int)
    while take.sum() != size:                                  # largest remainder up, largest group down
        if take.sum() < size:
            take[(share - take).where(take < count).idxmax()] += 1
        else:
            take[take.where(take > least).idxmax()] -= 1
    picked = [group.sample(int(take[key]), random_state=seed + k) for k, (key, group) in enumerate(groups)]
    return pd.concat(picked).sample(frac=1, random_state=seed).reset_index(drop=True)
