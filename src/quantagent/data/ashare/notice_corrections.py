"""What readers of the notices found wrong in the table of previews and flash results, laid over it when it is loaded.

The program that reads the notices is frozen, and the table it made is never changed. Rows it got wrong stand in a
second table with the words of the notice (gate G2b of EVENT_C33): one line per document and column, the value before
and after as text, nothing where there is none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantagent.data.ashare.earnings_events import READ, _place

ITEMS = ("kind", "report_period", "lower", "upper", "prior_profit")
PLACE = ["notice_number", "earlier_unclear", "is_revision", "is_first"]
#: the table begins in 2012 and was placed with the notices before it, which it does not hold: 105 rows up to 2012-07 follow
#: one. Earlier than this no notice becomes a first one by a correction.
PLACED_FROM = pd.Timestamp("2013-01-01")


def told(value: object) -> str:
    """A value of the table as a correction holds it."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return f"{value:%Y-%m-%d}"
    return value if isinstance(value, str) else repr(float(value))


def _meant(item: str, text: str) -> object:
    if item == "kind":
        return text
    if item == "report_period":
        return pd.Timestamp(text) if text else pd.NaT
    return float(text) if text else np.nan


def corrected(table: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """``table`` with every correction applied, and first notices and revisions told anew where a kind or a period changed."""
    out, given = table.reset_index(drop=True), corrections.reset_index(drop=True)
    if given.duplicated(["document_id", "item"]).any() or not given["item"].isin(ITEMS).all():
        raise ValueError("a correction is given twice, or for a column that is not corrected")
    rows = pd.Index(out["document_id"]).get_indexer(given["document_id"])
    if (rows < 0).any():
        raise ValueError(f"not in the table: {given.loc[rows < 0, 'document_id'].tolist()[:5]}")
    was_read = out["quality_status"].isin(READ)
    for row, item, old, new in zip(rows, given["item"], given["old"], given["new"]):
        if told(out.at[row, item]) != old:
            raise ValueError(f"{out.at[row, 'document_id']}: {item} is {told(out.at[row, item])!r} in this table, not {old!r}")
        out.at[row, item] = _meant(item, new)
    changed = np.unique(rows)
    bounds = out.loc[changed, ["lower", "upper"]]
    out.loc[changed, "middle"] = bounds.mean(axis=1, skipna=False)
    have = bounds.notna().sum(axis=1)
    status = out.loc[changed, "quality_status"].where((have == 0) & ~was_read[changed], have.map({0: "UNREADABLE", 1: "ONE_SIDED", 2: "OK"}))
    status = status.mask(out.loc[changed, "report_period"].isna() & status.isin(READ), "NO_PERIOD")
    out.loc[changed, "quality_status"] = status.mask(out.loc[changed, "kind"].eq("other"), "NOT_A_RESULT")
    moved = out.index.isin(rows[given["item"].isin(("kind", "report_period"))])
    if moved.any():
        before, after = (_place(frame.copy())[PLACE] for frame in (table.reset_index(drop=True), out))
        other = (before.fillna(-1).astype(int) != after.fillna(-1).astype(int)).any(axis=1)
        out["notice_number"] = out["notice_number"].astype("Int64")
        out.loc[other, PLACE] = after[other]
        early = out["ann_date"] < PLACED_FROM
        out.loc[early, "is_first"] &= table["is_first"].to_numpy()[early] & ~moved[early]
    return out
