"""ALPHA_C37: the files behind the hybrid model's inputs, whole and as they were on an evening (control 3)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.factors import fields
from quantagent.factors.fields import Fields
from quantagent.research.alpha_steps import FIRST_DAY, LAST_DAY
from quantagent.research.hybrid_inputs import Sources

HOLDERS = ["symbol", "report_period", "ann_date", "available_at", "holders", "ratio_to_previous", "same_number_quarters_ago", "quality_status"]
NOTICES = ["master_symbol", "available_at", "kind", "classes", "stage"]
NEWS = ["trade_date", "industry", "u28"]         # the name of the Shenwan level-1 industry
FLOWS = ("margin", "block_trades", "unusual", "institutions", "holders")


def _membership(data: Path) -> pd.DataFrame:
    return pd.read_parquet(data / "u0/pit/industry_sw/industry_sw.parquet")


def _names(membership: pd.DataFrame) -> pd.Index:
    """The industries in the order of their codes in ``Fields.industry``, as ``industry_codes`` numbers them."""
    return pd.Index(sorted(membership["industry"].astype(str).unique()))


def _listed(data: Path) -> pd.Series:
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "listing_date"]).drop_duplicates("symbol")
    return pd.to_datetime(master.set_index("symbol")["listing_date"])


def sources(data: Path, files: Mapping[str, Path]) -> Sources:
    """``files``: the tables of 丁 that take part, among ``holders``, ``notices`` and ``news``."""
    if more := set(files) - {"holders", "notices", "news"}:
        raise ValueError(f"no such table: {sorted(more)}")
    out = Sources(_listed(data))
    if "holders" in files:
        out = replace(out, holders=pd.read_parquet(files["holders"], columns=HOLDERS))
    if "notices" in files:
        table = pd.read_parquet(files["notices"], columns=NOTICES).rename(columns={"master_symbol": "symbol"})
        out = replace(out, notices=table[table["symbol"].notna()])
    if "news" in files:
        table, names = pd.read_parquet(files["news"], columns=NEWS), _names(_membership(data))
        code = names.get_indexer(table["industry"].astype(str))
        if (code < 0).any() or table.duplicated(["trade_date", "industry"]).any():
            raise ValueError("the evening news has an industry the membership does not know, or one twice on a day")
        out = replace(out, news=table.assign(industry=code))
    return sources_until(out, pd.Timestamp(LAST_DAY))


def sources_until(whole: Sources, day: pd.Timestamp) -> Sources:
    """What had been published by the evening of ``day``."""
    evening = day + fields.DECISION

    def known(table: pd.DataFrame | None, column: str) -> pd.DataFrame | None:
        return None if table is None else table[table[column] <= evening].reset_index(drop=True)

    return Sources(whole.listed[whole.listed <= evening], known(whole.holders, "available_at"), known(whole.notices, "available_at"), known(whole.news, "trade_date"))


def fields_until(data: Path, flows: Path, calendar: Path, day: pd.Timestamp) -> Fields:
    """The first round's fields, built by its own function from the rows that were public on the evening of ``day``. Industries keep the numbers they have in the whole table."""
    evening = day + fields.DECISION

    def public(path: Path) -> pd.DataFrame:
        return pd.read_parquet(path, filters=[("available_at", "<=", evening)])

    pit, whole, listed = data / "u0/pit", _membership(data), _listed(data)
    membership = whole[pd.to_datetime(whole["available_at"]) <= evening]
    sessions = pd.read_parquet(calendar, columns=["trade_date", "is_open"]).query("is_open")["trade_date"]
    out = fields.build(fields.panel_rows(data, FIRST_DAY, str(day.date()), fields.PANEL_COLUMNS), public(pit / "share_capital/share_capital.parquet"), membership, listed[listed <= evening],
                       pd.DatetimeIndex(sessions[sessions <= day]).sort_values().unique(), {name: public(flows / f"{name}.parquet") for name in FLOWS} | {"intraday": public(data / fields.MINUTES)})
    code = np.append(_names(whole).get_indexer(_names(membership)), -1)
    return replace(out, industry=code[out.industry].astype(out.industry.dtype))


def unlike(whole: Mapping[str, np.ndarray], known: Fields, symbols: pd.Index) -> dict[str, int]:
    """In how many cells each field up to the day is another number than in the store. A stock that was not there yet must have nothing in the store either."""
    last, row, out = len(known.sessions), symbols.get_indexer(known.symbols), {}
    later = np.setdiff1d(np.arange(len(symbols)), row)
    if (row < 0).any():
        raise ValueError("a stock of that day is not in the store")
    for name, x in {**known.values, "universe": known.universe}.items():
        stored = np.array(whole[name][:, :last])
        own, before = (stored, stored[:0]) if len(stored) == 1 else (stored[row], stored[later])
        same = own == x if x.dtype == bool else (own == x) | np.isnan(own) & np.isnan(x)
        if n := int((~same).sum()) + int((before if before.dtype == bool else np.isfinite(before)).sum()):
            out[name] = n
    there = np.isfinite(known.values["close"])
    if n := int((np.asarray(whole["industry"][:, :last])[row] != known.industry)[there].sum()):
        out["industry"] = n
    return out


__all__ = ["HOLDERS", "NEWS", "NOTICES", "fields_until", "sources", "sources_until", "unlike"]
