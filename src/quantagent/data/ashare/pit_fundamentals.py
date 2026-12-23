"""The point-in-time fundamentals contract: which value was knowable when.

Two sources are combined per (symbol, report_period):

* the ORIGINAL periodic report (cninfo), which gives the first publication date and
  the five headline values as first reported;
* the vendor statements (Sina), full line-item detail but only the latest vintage.

A row of the PIT table is one publication of one period. ``value_vintage``:

``verified_first_reported``  the five headline values were read from the document
    published on ``ann_date``. Accepted vendor items (balance sheet) are
    attached only when every headline value agrees with the document; otherwise they
    are withheld and ``detail_withheld`` is True.
``restated``    the vendor's values differ from the first-reported ones, or a dated
    correction names this period. Usable only from the restatement: the session
    after the vendor's last publication date, or the latest correction if later.
``unverified``  no original value could be read. The row holds only the vendor
    fields the ENG_FV33 audit accepted (balance-sheet items), from the first
    announcement.
``no_value``    the report was published, and neither a filing value nor an accepted
    vendor value exists for that date. Everything is missing (only registered capital
    is kept). The row must exist: without it the previous period would stay "current",
    and which reports lack a row would depend on corrections published later.

A flow (revenue, profit, cash flow) without a filing value is MISSING in every row, at
every date: the audit rejected vendor flows, and a vendor flow is never put in the
place of an unread filing, not even after the vendor's own publication date. That is
stricter than the registered consequence. A vendor flow appears only as the dated
restatement of a figure whose first-reported value was read.

Rejected fields the filings were not read for (cost, expenses, capex, EPS) are left out
altogether. Matching headlines do not clear them: 97% of such vendor rows are copies
published a year later, in which costs may have been reclassified. Showing them only
from a restatement would make their presence a mark of companies that restated.

A filing that prints only 营业总收入 fills ``total_revenue`` and leaves ``revenue`` missing.

Nothing is joined on the original notice date unless it was proven, or measured, to
have been that day's information. Periods with no dated publication are excluded.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from quantagent.data.ashare.disclosures import next_session
from quantagent.fundamental.financial_features import pit_wide_merge_statements

CORE = {"revenue": "income", "net_profit_parent": "income", "operating_cash_flow": "cashflow",
        "total_assets": "balance", "equity_parent": "balance"}
VINTAGES = ("verified_first_reported", "restated", "unverified", "no_value")
KEYS = ["symbol", "report_period", "ann_date", "available_at"]
VENDOR_META = {"vendor_publish_date", "vendor_entry_time", "vendor_document", "consolidation",
               "currency", "audit_opinion", "source", "source_endpoint", "retrieved_at"}

#: Never withheld. Paid-in capital is the registered share capital at the period end:
#: a corporate fact that accounting restatements do not change. Withholding it would
#: blank market value exactly for companies that restate LATER, which is itself
#: look-ahead. ``par_ratio`` = (net profit / basic EPS) / paid-in capital, one vintage
#: throughout, tests that the par value is 1 yuan so that capital counts shares.
SHARE_FACTS = ("paid_in_capital", "par_ratio")

#: Vendor and document agree when they differ by no more than this (relative).
#: Documents print to the yuan or to 万元/百万元; the per-value rounding step is
#: applied on top by the caller through ``core_step``.
AGREE_REL = 1e-6


class PITContractError(ValueError):
    """A fundamentals table that would let a row be seen before it existed."""


def agree_source(vendor: pd.DataFrame, original: pd.DataFrame, field: str) -> pd.Series:
    """The vendor column that corresponds to what the document printed for ``field``."""
    if field != "revenue":
        return vendor[field]
    return vendor[field].where(~original["revenue_is_total"].fillna(False).astype(bool), vendor["total_revenue"])


def core_agreement(vendor: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """Per-field agreement of vendor and first-reported values, aligned on keys.

    ``original`` carries ``<field>`` and ``<field>_step`` (print resolution, CNY) and
    ``revenue_is_total`` where the document prints 营业总收入. Returns booleans with
    NA where either side is absent.
    """
    out = pd.DataFrame(index=original.index)
    for field in CORE:
        theirs = agree_source(vendor, original, field)
        ours, step = original[field], original[f"{field}_step"].fillna(0.0)
        tolerance = np.maximum(np.maximum(0.51 * step, 1.0), AGREE_REL * ours.abs())
        agree = (theirs - ours).abs() <= tolerance
        out[field] = agree.astype("boolean").where(theirs.notna() & ours.notna())
    return out


def par_ratio(income: pd.DataFrame, balance: pd.DataFrame) -> pd.Series:
    """(Net profit / basic EPS) / paid-in capital per period; both frames keyed alike."""
    income = income.reindex(balance.index)
    usable = income["basic_eps"].abs() >= 0.05      # below that the two-decimal EPS is mostly rounding
    capital = balance["paid_in_capital"].where(lambda c: c > 0)
    return (income["net_profit_parent"] / income["basic_eps"]).where(usable) / capital


def build_pit_statements(reports: pd.DataFrame, vendor: Mapping[str, pd.DataFrame],
                         original: pd.DataFrame, events: pd.DataFrame, sessions: Iterable,
                         accepted_fields: Iterable[str] = ()) -> tuple[pd.DataFrame, dict]:
    """Assemble the PIT table. Returns (table, exclusion and vintage counts).

    ``reports``   first publications (``disclosures.first_publications``)
    ``vendor``    {"income"|"balance"|"cashflow": latest-vintage frame}
    ``original``  first-reported headline values keyed by (symbol, report_period)
    ``accepted_fields`` vendor fields usable from the announcement date while unverified;
    every other vendor field is blank wherever no filing value was read
    """
    sessions = list(sessions)
    accepted = set(accepted_fields)
    base = reports[["symbol", "report_period", "report_type", "ann_date", "available_at"]]
    if base.duplicated(["symbol", "report_period"]).any():
        raise PITContractError("reports must hold one first publication per period")
    counts: dict[str, int] = {"reports": len(base),
                              "excluded_undatable": int(base["available_at"].isna().sum())}
    base = base[base["available_at"].notna()].set_index(["symbol", "report_period"]).sort_index()

    frames = {k: f.set_index(["symbol", "report_period"]) for k, f in vendor.items()}
    if "par_ratio" not in frames["balance"]:
        frames["balance"] = frames["balance"].assign(par_ratio=par_ratio(frames["income"], frames["balance"]))
    all_vendor = set().union(*(f.index for f in frames.values()))
    counts["excluded_vendor_period_without_announcement"] = len(all_vendor - set(base.index))
    aligned = {k: f.reindex(base.index) for k, f in frames.items()}
    allowed = {*accepted, *CORE, "total_revenue", *SHARE_FACTS}
    everything = pd.concat([f.drop(columns=[c for c in f if c in VENDOR_META]) for f in aligned.values()], axis=1)
    wide = everything[[c for c in everything if c in allowed]]
    frames = {k: f[[c for c in f if c in allowed or c in VENDOR_META]] for k, f in frames.items()}
    published = pd.concat([f["vendor_publish_date"] for f in aligned.values()], axis=1).max(axis=1)
    has_vendor = everything.notna().any(axis=1)

    doc = original.set_index(["symbol", "report_period"]).reindex(base.index)
    agree = core_agreement(wide, doc)
    has_doc = doc[list(CORE)].notna().any(axis=1)
    compared = agree.notna().sum(axis=1)
    differs = agree.eq(False).fillna(False).any(axis=1)

    later = events[events["report_period"].notna()
                   & events["event_kind"].isin(["corrected_version", "report_correction",
                                                "accounting_error_correction"])]
    last_event = later.groupby(["symbol", "report_period"])["ann_date"].max().reindex(base.index)
    # An accounting-error correction whose title names no period (Kangmei's 2019-04-30
    # notice is one) casts doubt on every report of the preceding three years.
    company = events[events["report_period"].isna()
                     & events["event_kind"].eq("accounting_error_correction")][["symbol", "ann_date"]]
    if len(company):
        near = base.reset_index()[["symbol", "report_period", "ann_date"]].merge(
            company.rename(columns={"ann_date": "event_date"}), on="symbol")
        near = near[(near["event_date"] > near["ann_date"])
                    & (near["event_date"] <= near["ann_date"] + pd.Timedelta(days=3 * 366))]
        last_company = near.groupby(["symbol", "report_period"])["event_date"].max().reindex(base.index)
        last_event = pd.concat([last_event, last_company], axis=1).max(axis=1)
    flagged = (last_event > base["ann_date"]).fillna(False)

    # A vendor row equals the first report only if every comparable headline value
    # does, at least three were comparable, and no later correction names the period
    # (a correction can change a line item and leave the headlines alone).
    confirmed = has_doc & has_vendor & (compared >= 3) & ~differs & ~flagged
    restated = has_vendor & (differs | flagged)
    unresolved = has_vendor & ~confirmed & ~restated
    # The vendor date is the last publication carrying the value; a later dated
    # correction can only push availability further out.
    vendor_date = pd.concat([published, last_event.where(flagged)], axis=1).max(axis=1)
    vendor_date = vendor_date.where(vendor_date >= base["ann_date"], base["ann_date"])

    pieces = []

    def piece(mask, values: pd.DataFrame, dates: pd.Series, vintage: str, withheld) -> None:
        if not mask.any():
            return
        part = values.loc[mask].copy()
        part["ann_date"] = dates.loc[mask]
        part["value_vintage"] = vintage
        part["detail_withheld"] = withheld if isinstance(withheld, bool) else withheld.loc[mask]
        part["report_type"] = base.loc[mask, "report_type"]
        part["first_ann_date"] = base.loc[mask, "ann_date"]
        pieces.append(part.reset_index())

    first_values = wide.where(confirmed, np.nan)
    total = doc["revenue_is_total"].fillna(False).astype(bool)
    for field in CORE:
        printed = doc[field]
        # The printed figure always wins, so a first-reported value never depends on
        # anything published later. A balance figure the parser missed is taken from the
        # vendor when the other headline values prove the vendor row original; a flow is not.
        counts[f"core_filled_from_confirmed_vendor_{field}"] = int(
            (field in accepted) and (doc[field].isna() & first_values[field].notna()).sum())
        ratio = (agree_source(wide, doc, field) / printed).abs()
        counts[f"far_from_vendor_{field}"] = int(((ratio > 300) | (ratio.between(0, 1 / 300, inclusive="neither"))).sum())
        first_values[field] = printed.fillna(first_values[field]) if field in accepted else printed
    first_values["total_revenue"] = doc["revenue"].where(total)
    first_values["revenue"] = doc["revenue"].where(~total)
    for fact in SHARE_FACTS:
        first_values[fact] = wide[fact]
    piece(has_doc, first_values, base["ann_date"], "verified_first_reported", ~confirmed)

    early = wide.copy()
    early[[c for c in early if c not in accepted and c not in SHARE_FACTS]] = np.nan
    admissible = unresolved & ~has_doc & early[[c for c in early if c not in SHARE_FACTS]].notna().any(axis=1)
    piece(admissible, early, base["ann_date"], "unverified", True)
    nothing = early.copy()
    nothing[[c for c in nothing if c not in SHARE_FACTS]] = np.nan
    piece(~has_doc & ~admissible, nothing, base["ann_date"], "no_value", True)
    late = vendor_date > base["ann_date"]
    later_values = wide.copy()
    for column in (c for c in (*CORE, "total_revenue") if c not in accepted):
        read = doc["revenue" if column == "total_revenue" else column].notna()
        if "revenue" in column:                 # the same line the filing printed
            read &= total if column == "total_revenue" else ~total
        later_values[column] = wide[column].where(read)
    counts["restated_reports_whose_flows_stay_missing"] = int((restated & late & ~has_doc).sum())
    piece(restated & late & later_values.drop(columns=[*SHARE_FACTS], errors="ignore").notna().any(axis=1),
          later_values, vendor_date, "restated", False)
    # Same-day conflict between vendor and document: the vendor is simply wrong or
    # reflects a same-day correction. It is never promoted to a dated restatement.
    counts["vendor_conflict_without_later_date"] = int((restated & ~late).sum())

    table = pd.concat(pieces, ignore_index=True)
    table["available_at"] = next_session(table["ann_date"], sessions)
    counts["excluded_beyond_calendar"] = int(table["available_at"].isna().sum())
    table = table[table["available_at"].notna()]
    order = table["value_vintage"].map({"no_value": 0, "verified_first_reported": 1, "unverified": 2, "restated": 3})
    table = table.assign(_o=order).sort_values([*KEYS[:2], "available_at", "_o"])
    clash = table.duplicated(["symbol", "report_period", "available_at"], keep=False)
    counts["same_session_rows_merged"] = int(clash.sum() - table[clash].drop_duplicates(
        ["symbol", "report_period", "available_at"]).shape[0])
    # both became visible in one session: the later publication is the state of knowledge
    table = table.drop_duplicates(["symbol", "report_period", "available_at"], keep="last").drop(columns="_o")

    merged = pit_wide_merge_statements(
        {name: table[[*KEYS, *[c for c in frames[name] if c not in VENDOR_META]]] for name in frames})
    meta = table[["symbol", "report_period", "available_at", "report_type", "first_ann_date",
                  "value_vintage", "detail_withheld"]]
    merged = merged.merge(meta, on=["symbol", "report_period", "available_at"], how="left", validate="one_to_one")
    counts.update({f"rows_{v}": int(merged["value_vintage"].eq(v).sum()) for v in VINTAGES})
    counts["reports_without_any_value"] = int((~has_vendor & ~has_doc).sum())
    counts["first_rows_with_detail_withheld"] = int(
        (merged["value_vintage"].eq("verified_first_reported") & merged["detail_withheld"]).sum())
    validate_pit_statements(merged)
    prefixed = {f"{name}_{c}" for name, f in frames.items() for c in f
                if c not in VENDOR_META and c not in accepted and c not in SHARE_FACTS}
    facts = {c for c in merged if c.endswith(SHARE_FACTS)}
    detail = {c for c in merged if c.startswith(tuple(f"{name}_" for name in frames))} - facts
    if merged.loc[merged["value_vintage"].eq("no_value"), sorted(detail)].notna().any().any():
        raise PITContractError("a no_value row holds a value")
    seen = merged.groupby(["symbol", "report_period"])["available_at"].min()
    if not seen.reindex(base.index).eq(base["available_at"]).all():
        raise PITContractError("a dated report has no row at its first notice")
    if merged.loc[merged["value_vintage"].eq("unverified"), sorted(prefixed & set(merged))].notna().any().any():
        raise PITContractError("a rejected vendor field stands in for an unread filing")
    return merged, counts


def validate_pit_statements(table: pd.DataFrame) -> None:
    """Fail closed on any row that would be visible before it was published."""
    missing = [c for c in [*KEYS, "first_ann_date", "value_vintage", "detail_withheld"] if c not in table]
    if missing:
        raise PITContractError(f"missing columns {missing}")
    if table[KEYS + ["first_ann_date", "value_vintage"]].isna().any().any():
        raise PITContractError("undated or unlabelled rows")
    if not table["value_vintage"].isin(VINTAGES).all():
        raise PITContractError("unknown value_vintage")
    if (table["available_at"] <= table["ann_date"]).any():
        raise PITContractError("available_at must be a session after ann_date")
    if (table["ann_date"] < table["first_ann_date"]).any() or \
            (table["first_ann_date"] <= table["report_period"]).any():
        raise PITContractError("a period was published before it ended or before its first report")
    if (table["value_vintage"].eq("restated") & (table["ann_date"] <= table["first_ann_date"])).any():
        raise PITContractError("restated values dated at the original announcement")
    if table.duplicated(["symbol", "report_period", "available_at"]).any():
        raise PITContractError("duplicate (symbol, report_period, available_at)")


def as_known_at(table: pd.DataFrame, when) -> pd.DataFrame:
    """The state of knowledge at ``when``: the latest visible row of every period."""
    seen = table[table["available_at"] <= pd.Timestamp(when)]
    return seen.sort_values("available_at").drop_duplicates(["symbol", "report_period"], keep="last")


def values_from_after(full: pd.DataFrame, known: pd.DataFrame, cut) -> pd.DataFrame:
    """Values the full table shows before ``cut`` that the table built at ``cut`` lacks.

    Per (vintage, column): ``checked`` values visible by ``cut`` in ``full`` and
    ``from_later`` of them that ``known`` does not hold identically, that is, values
    that can only have come from something published after the cut. The reverse (known
    has more) is not look-ahead: a later correction makes the table withhold a row.
    """
    keys = ["symbol", "report_period", "available_at"]
    seen = full[full["available_at"] <= pd.Timestamp(cut)].set_index(keys)
    then = known.set_index(keys)
    columns = [c for c in seen if c.startswith(("income_", "balance_", "cashflow_"))]
    then = then.reindex(seen.index)
    rows = []
    for column in columns:
        ours, theirs = seen[column], then[column]
        shown = ours.notna()
        same = (ours - theirs).abs() <= 1e-9 * ours.abs()
        for vintage, mask in shown.groupby(seen["value_vintage"]):
            index = mask.index[mask]
            rows.append((vintage, column, len(index), int((~same & shown)[seen["value_vintage"].eq(vintage)].sum())))
    return pd.DataFrame(rows, columns=["value_vintage", "column", "checked", "from_later"]).set_index(
        ["value_vintage", "column"])
