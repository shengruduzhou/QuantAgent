"""What the manifests of two dated company tables never counted: rows that can be used before they were known, and how far
the stored number of shares is from the one the companies print themselves.

The printed number comes from the list of the ten largest holders in every report: shares over percent, which all rows of
one list narrow down together. What counts as an error and how many are allowed is borrowed from rule A of ENG_FV33, which
was registered for a vendor's statement figures and judges upper bounds; here the plain shares are held against it.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quantagent.data.ashare.share_capital import _RESCALING_REASON

MATERIAL = 0.01
#: The limits of ENG_FV33 section 5, rule A: material errors in all reports, in those of delisted companies and in one type of report.
RULE_A = {"all": 0.05, "delisted": 0.10, "type": 0.075}
#: A printed percent has two decimals. Smaller holdings say too little about the whole.
_HALF, _LEAST_PERCENT, _LEAST_ROWS = 0.0051, 0.5, 3
#: Changes that bring new shares or take some away for money, unlike a bonus issue or a split.
_FOR_MONEY = "增发|债转股|回购"


def early_share_rows(history: pd.DataFrame) -> dict[str, int]:
    """Usable rows of the share capital that could be used before they took effect or before the vendor's notice date.

    Bonus shares and splits are usable from the effective day by rule: their terms have to be published before. The table does not
    hold when they were, so such rows with a later notice date are counted apart, and among them those that name an issue,
    a conversion or a buyback as well, which the rule lets through with them.
    """
    use = history[history["available_at"].notna()]
    by_rule = use["change_reason"].astype(str).str.contains(_RESCALING_REASON, regex=True)
    effective = use["available_at"] >= use["effective_date"]
    noticed = use["available_at"] >= use["notice_date"]      # without a notice date: False
    before = effective & ~noticed & by_rule
    return {"rows": int((~effective | (~noticed & ~by_rule)).sum()), "of": len(use), "by_rule_before_the_notice": int(before.sum()),
            "of_these_with_an_issue_or_a_buyback": int((before & use["change_reason"].astype(str).str.contains(_FOR_MONEY, regex=True)).sum())}


def printed_totals(holders: pd.DataFrame) -> pd.DataFrame:
    """One row a report: the range the total number of shares must lie in, from the rows of its list of the ten largest holders.
    ``agree`` is False where the rows contradict each other: such a list was misread or misprinted and says nothing about the total."""
    rows = holders[(holders["list"] == "all") & (holders["row_quality"] == "read") & holders["shares"].notna() & (holders["percent"] >= _LEAST_PERCENT)]
    shares, percent = rows["shares"].astype(float), rows["percent"].astype(float)
    each = rows.assign(low=100 * shares / (percent + _HALF), high=100 * shares / (percent - _HALF)).groupby("announcement_id", sort=False)
    out = each.agg(symbol=("symbol", "first"), report_period=("report_period", "first"), report_type=("report_type", "first"),
                   rows=("low", "size"), low=("low", "max"), high=("high", "min")).reset_index()
    return out[out["rows"] >= _LEAST_ROWS].assign(agree=lambda each: each["low"] <= each["high"]).reset_index(drop=True)


def against_reports(history: pd.DataFrame, printed: pd.DataFrame, delisted: set[str], until: pd.Timestamp) -> dict[str, Any]:
    """The number of shares in force on the last day of a report's period against the printed one, for reports up to ``until``.
    Rows that ended before a company's first report or between two reports are seen by none: ``of_these_a_report_could_see``."""
    stored = (history[history["effective_date"].notna() & (history["total_shares"] > 0)].sort_values(["effective_date", "notice_date"], kind="stable")
              .drop_duplicates(["symbol", "effective_date"], keep="last"))
    stored = stored.assign(row=np.arange(len(stored)), before=stored.groupby("symbol")["total_shares"].shift(1),
                           after=stored.groupby("symbol")["total_shares"].shift(-1), ended=stored.groupby("symbol")["effective_date"].shift(-1))
    asked = printed[printed["report_period"] <= until]
    found = pd.merge_asof(asked[asked["agree"]].sort_values("report_period", kind="stable"),
                          stored[["symbol", "effective_date", "total_shares", "before", "after", "row"]], left_on="report_period", right_on="effective_date", by="symbol")
    both = found[found["total_shares"].notna()]

    def apart(value: pd.Series) -> pd.Series:
        """How far a number lies outside the printed range, as a share of the number itself."""
        return np.maximum(np.maximum(both["low"] - value, value - both["high"]), 0) / value

    first = stored["symbol"].map(both.groupby("symbol")["report_period"].min())
    could = first.notna() & (stored["effective_date"] <= until) & (stored["ended"].isna() | (stored["ended"] > first))
    away = apart(both["total_shares"])
    wrong = away > MATERIAL
    older, newer = (wrong & (apart(both[column]) <= 1e-6) for column in ("before", "after"))
    gone, by_type = both["symbol"].isin(delisted), {str(kind): float(part.mean()) for kind, part in wrong.groupby(both["report_type"])}
    #: None where nothing was compared: that is not a pass.
    shares = {"all": float(wrong.mean()) if len(both) else None, "delisted": float(wrong[gone].mean()) if gone.any() else None, "type": max(by_type.values(), default=None)}
    return {"reports": len(both), "reports_without_a_stored_number": int(found["total_shares"].isna().sum()),
            "reports_whose_rows_contradict_each_other": int((~asked["agree"]).sum()), "stocks": int(both["symbol"].nunique()),
            "to_the_printed_digit": int((away <= 1e-6).sum()), "wrong": int(wrong.sum()), "wrong_means_more_than": MATERIAL,
            "of_these_the_number_before_the_change": int(older.sum()), "of_these_the_number_after_the_next_change": int((newer & ~older).sum()),
            "reports_of_delisted_companies": int(gone.sum()), "share_of_material_errors": {**shares, "each_type": by_type}, "at_most": RULE_A,
            "stored_rows_seen": int(both["row"].nunique()), "stored_rows": len(stored), "of_these_a_report_could_see": int(could.sum()),
            "passed": all(shares[name] is not None and shares[name] <= most for name, most in RULE_A.items())}


def early_industry_rows(table: pd.DataFrame) -> dict[str, int]:
    """Intervals of the industries that begin before the row was known, and intervals of one stock that overlap.
    What became known during a day counts from the next day on. Where the publisher's time is missing or later, the table
    takes 31 days after the inclusion date: ``by_assumption``."""
    known = table[["inclusion_date", "available_at"]].max(axis=1, skipna=False)
    day = known.dt.normalize()
    first = day.where(known == day, day + pd.Timedelta(days=1))
    ordered = table.sort_values(["symbol", "start_date"], kind="stable")
    ended = ordered.groupby("symbol")["end_date"].shift(1)
    follows = ordered["symbol"] == ordered["symbol"].shift(1)
    return {"rows": int((~(table["start_date"] >= first)).sum()), "of": len(table), "by_assumption": int(table["availability_basis"].eq("ASSUMED_31D").sum()),
            "overlapping": int((follows & ~(ordered["start_date"] > ended)).sum())}


__all__ = ["RULE_A", "against_reports", "early_industry_rows", "early_share_rows", "printed_totals"]
