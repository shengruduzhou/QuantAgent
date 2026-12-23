"""Dated Shenwan level-1 industry membership, one interval per name and classification system.

Source: Shenwan Hongyuan Research's own change list (``StockClassifyUse_stock.xls``; symbol,
inclusion date, code, last-edit time; delisted names included) and its 2014 and 2021 code tables.

* **Availability.** The vendor refreshes the edit time without changing the code, so it is only
  an upper bound. A row is usable from the earlier of edit time and inclusion date + 31 days (an
  assumption). The 2021-07-30 reclassification of Shanghai/Shenzhen names is usable from
  2021-07-31, when Shenwan announced it.
* **Systems never mix.** All names move to the 2014 system on ``SWITCH_2014`` and to the 2021
  system on ``SWITCH_2021``. Industry names carry their system, and a code kept across a switch
  counts only if the new code table contains it.
* **Unknown stays unknown.** No interval is written where no dated, nameable row is in force.

Rules registered in ``ENG_RISK33_preregistration.md`` (amendment A3).
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from quantagent.data.ashare.http import HttpClient

BASE_URL = "https://www.swsresearch.com/swindex/pdf/SwClass2021/"
FILES = {"history": "StockClassifyUse_stock.xls", "SW2014": "SwClassCode_2014.xls",
         "SW2021": "SwClassCode_2021.xls"}
MAX_FILE_BYTES = 16 << 20              # the largest workbook has 1.2 MB
ASSUMED_LAG = pd.Timedelta(days=31)
RECLASSIFIED_2021, SWITCH_2021 = pd.Timestamp("2021-07-30"), pd.Timestamp("2021-07-31")
SWITCH_2014 = pd.Timestamp("2014-02-21") + ASSUMED_LAG
_DAY = pd.Timedelta(days=1)
COLUMNS = ["symbol", "industry", "industry_code", "system", "start_date", "end_date",
           "inclusion_date", "available_at", "availability_basis", "vendor_updated_at", "source",
           "source_endpoint", "retrieved_at", "quality_status"]


class IndustrySourceError(RuntimeError):
    """The vendor answer or a stored table is not a trustworthy dated history."""


def download(client: HttpClient, name: str) -> tuple[bytes, str]:
    """Raw bytes of one vendor workbook and the retrieval time."""
    outcome = client.get(BASE_URL + FILES[name], encoding="latin-1")   # lossless byte transport
    if not outcome.ok:
        raise IndustrySourceError(f"{FILES[name]}: {outcome.retry_class} {outcome.error}")
    return (outcome.text or "").encode("latin-1"), outcome.retrieved_at


def _workbook(content: bytes) -> pd.DataFrame:
    """The first sheet as text; only the old .xls format, which is what the vendor serves."""
    try:
        frame = pd.read_excel(io.BytesIO(content), dtype=str, engine="xlrd")
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - xlrd raises its own and struct/unicode errors
        raise IndustrySourceError(f"not a readable .xls workbook: {type(exc).__name__}: {exc}") from exc
    if frame.empty:
        raise IndustrySourceError("the workbook has no rows")
    return frame


def parse_history(content: bytes) -> pd.DataFrame:
    frame = _workbook(content)
    names = {"股票代码": "code", "计入日期": "inclusion", "行业代码": "industry_code", "更新日期": "updated"}
    if set(frame.columns) != set(names):
        raise IndustrySourceError(f"unexpected columns {list(frame.columns)}")
    frame = frame.rename(columns=names)[list(names.values())]
    for column in ("inclusion", "updated"):
        frame[column] = pd.to_datetime(frame[column])
    if frame.isna().any().any() or not frame["industry_code"].str.fullmatch(r"\d{6}").all():
        raise IndustrySourceError("rows with missing dates or malformed industry codes")
    if frame.duplicated(["code", "inclusion"]).any():
        raise IndustrySourceError("two industries for one name on one inclusion date")
    return frame


def parse_level1(content: bytes) -> dict[str, str]:
    """Industry code -> level-1 name of one classification system."""
    frame = _workbook(content)
    if "行业代码" not in frame or "一级行业名称" not in frame:
        raise IndustrySourceError(f"unexpected columns {list(frame.columns)}")
    if frame["行业代码"].duplicated().any() or frame["一级行业名称"].isna().any():
        raise IndustrySourceError("duplicate code or missing level-1 name")
    return dict(zip(frame["行业代码"], frame["一级行业名称"]))


def attach_availability(history: pd.DataFrame, assumed_lag: pd.Timedelta = ASSUMED_LAG) -> pd.DataFrame:
    """Add ``available_at``, its basis and the first calendar day whose close may use the row."""
    out = history.copy()
    assumed = out["inclusion"].dt.normalize() + assumed_lag
    edited = out["updated"] <= assumed
    out["available_at"] = out["updated"].where(edited, assumed)
    out["availability_basis"] = edited.map({True: "EDIT_TIME", False: f"ASSUMED_{assumed_lag.days}D"})
    announced = (out["inclusion"].dt.normalize() == RECLASSIFIED_2021) & ~out["symbol"].str.endswith(".BJ")
    out.loc[announced, "available_at"] = SWITCH_2021
    out.loc[announced, "availability_basis"] = "SHENWAN_NOTICE"
    known = out[["inclusion", "available_at"]].max(axis=1)
    day = known.dt.normalize()
    out["usable_from"] = day.where(known == day, day + _DAY)
    return out


def build_intervals(history: pd.DataFrame, level1: dict[str, dict[str, str]],
                    assumed_lag: pd.Timedelta = ASSUMED_LAG) -> pd.DataFrame:
    """Non-overlapping ``[start_date, end_date]`` rows (NaT = still open) from dated rows.

    ``history`` needs ``symbol, inclusion, industry_code, updated``. On any day the usable row with
    the latest inclusion date is in force. ``assumed_lag`` differs from the registered 31 days only in
    the sensitivity runs of amendment A6.
    """
    rows = []
    systems = (("SW2014", SWITCH_2014, SWITCH_2021), ("SW2021", SWITCH_2021, pd.NaT))
    for symbol, group in attach_availability(history, assumed_lag).groupby("symbol", sort=True):
        group = group.sort_values(["usable_from", "inclusion"], kind="mergesort")
        group = group[group["inclusion"] == group["inclusion"].cummax()]
        group = group.drop_duplicates("usable_from", keep="last")
        following = group["usable_from"].shift(-1)
        for row, until in zip(group.itertuples(index=False), following):
            for system, first, last in systems:
                start = max(row.usable_from, first)
                stop = min((x for x in (until, last) if pd.notna(x)), default=pd.NaT)
                name = level1[system].get(row.industry_code)
                if name is None or (pd.notna(stop) and stop <= start):
                    continue
                rows.append((symbol, f"{system}:{name}", row.industry_code, system, start,
                             stop - _DAY if pd.notna(stop) else pd.NaT, row.inclusion,
                             row.available_at, row.availability_basis, row.updated))
    return pd.DataFrame(rows, columns=COLUMNS[:10])


def industry_codes(membership: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index,
                   ) -> tuple[np.ndarray, tuple[str, ...]]:
    """Dated industry membership as ``(T, N)`` codes (``-1`` = unknown) plus industry names.

    ``membership`` needs ``symbol, industry, start_date, end_date`` (NaT = still open, else
    inclusive) and ``available_at``. A row applies from the later of start and availability, so
    a snapshot taken at one date says nothing about earlier dates. The old row stays in force until
    an adjoining successor is usable: ending it earlier would announce a change nobody knew of.
    """
    required = ["symbol", "industry", "start_date", "end_date", "available_at"]
    missing = [c for c in required if c not in membership.columns]
    if missing:
        raise IndustrySourceError(f"industry membership lacks {missing}; an undated map is look-ahead")
    table = membership[required].copy()
    for column in required[2:]:
        table[column] = pd.to_datetime(table[column])
    if table[["symbol", "industry", "start_date", "available_at"]].isna().any().any():
        raise IndustrySourceError("industry membership has rows without symbol, industry or dates")
    names = tuple(sorted(table["industry"].astype(str).unique()))
    out = np.full((len(dates), len(symbols)), -1, dtype=np.int16)
    table["code"] = pd.Index(names).get_indexer(table["industry"].astype(str))
    table["column"] = symbols.get_indexer(table["symbol"].astype(str))
    table["start"] = dates.searchsorted(table["start_date"].to_numpy())
    table["usable"] = dates.searchsorted(table[["start_date", "available_at"]].max(axis=1).to_numpy())
    table["stop"] = np.where(table["end_date"].isna(), len(dates),
                             dates.searchsorted(table["end_date"].to_numpy(), side="right"))
    for j, rows in table[table["column"] >= 0].groupby("column", sort=False):
        rows = rows.sort_values("start_date", kind="stable")
        ends, starts = rows["end_date"], rows["start_date"].shift(-1)
        if (starts.notna() & (ends.isna() | (ends > starts) | (rows["start_date"] == starts))).any():
            raise IndustrySourceError(f"{symbols[j]} has overlapping industry intervals")
        superseded = len(dates)                     # first session a later row is usable
        following = len(dates) + 1
        for row in rows.iloc[::-1].itertuples(index=False):
            adjoining = following <= row.stop
            out[row.usable:superseded if adjoining else min(row.stop, superseded), j] = row.code
            superseded, following = min(superseded, row.usable), row.start
    return out, names


__all__ = ["ASSUMED_LAG", "COLUMNS", "FILES", "IndustrySourceError", "SWITCH_2014", "SWITCH_2021",
           "attach_availability", "build_intervals", "download", "industry_codes", "parse_history",
           "parse_level1"]
