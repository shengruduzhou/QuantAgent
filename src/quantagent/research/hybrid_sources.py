"""ALPHA_C37: the files behind the hybrid model's inputs, whole and as they were on an evening (control 3)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.factors import fields
from quantagent.factors.fields import Fields
from quantagent.factors.library import library_ranks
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


# -- what the builders of the library and of 乙 gave from inputs cut on a day ------------------------------------

def proof(said: Mapping, folder: Path, columns: Sequence[str], registered: Mapping[str, str], repo: Path, days: Sequence[str]) -> Path:
    """The table of values that a builder made from cut inputs, if its result file is complete and about the files of the study; else an error that says what is wrong.

    ``said``: the result file, which lies in ``folder``. ``registered``: sha256 of the study's own inputs by their path under runtime/data. The file has
    ``passed``; ``days``; ``columns``, for each the ``cells`` compared; ``inputs`` and ``outputs`` (the stored files) with their sha256 by path; ``code``, the
    builder's files in the repository with theirs; ``values``, the ``file`` with symbol, trade_date and every column on the days, and its ``sha256``.
    """
    wrong = [] if said.get("passed") is True else ["it has not passed"]
    if sorted(said["days"]) != sorted(days):
        wrong.append(f"its days are {said['days']}")
    if lost := [name for name in columns if not said["columns"].get(name, {}).get("cells", 0) > 0]:
        wrong.append(f"no cell was compared of {lost}")
    if not said["inputs"] or not said["outputs"] or not said["code"]:
        wrong.append("it does not name its inputs, outputs and code")
    if other := sorted(name for name, digest in {**said["inputs"], **said["outputs"]}.items() if registered.get(name, digest) != digest):
        wrong.append(f"it was made with other files than the registered ones: {other}")
    if unknown := sorted(name for name in said["outputs"] if name not in registered):
        wrong.append(f"the study does not read what it was compared with: {unknown}")
    if other := sorted(name for name, digest in said["code"].items() if not (repo / name).exists() or hash_file(repo / name) != digest):
        wrong.append(f"the builder is not that of this checkout: {other}")
    values = folder / said["values"]["file"]
    if not values.exists() or hash_file(values) != said["values"]["sha256"]:
        wrong.append("its table of values is not the one it names")
    if wrong:
        raise ValueError("the proof that a builder does not look ahead cannot be used: " + "; ".join(wrong))
    return values


def gates_open(said: Mapping, table: Path) -> list[str]:
    """What is wrong with the result file of a table's gates; empty when it says that all of them have passed for the very file ``table``.

    The file has ``passed``; ``table``, the ``file`` (its name) and its ``sha256``; ``gates``, for each by its name ``passed``."""
    wrong = [] if said.get("passed") is True else ["it has not passed"]
    gates = said.get("gates") or {}
    if not gates or (shut := [name for name, one in gates.items() if one.get("passed") is not True]):
        wrong.append(f"these gates have not passed: {shut}" if gates else "it names no gate")
    about = said.get("table") or {}
    if Path(about.get("file") or "").name != table.name or about.get("sha256") != hash_file(table):
        wrong.append(f"it is about another table than {table.name}")
    return wrong


def grid_on(files: Mapping[Path, Sequence[str]], symbols: pd.Index, day: pd.Timestamp) -> np.ndarray:
    """Raw values of one session, columns x stocks, float32."""
    out = []
    for path, names in files.items():
        rows = pd.read_parquet(path, columns=["symbol", "trade_date", *names], filters=[("trade_date", "==", day)])
        if rows["symbol"].duplicated().any() or rows.empty:
            raise ValueError(f"{path} has no row on {day.date()}, or two for one stock")
        out.append(rows.set_index("symbol")[list(names)].reindex(symbols).to_numpy(dtype=np.float32).T)
    return np.concatenate(out)


def library_on(day: pd.Timestamp, files: Mapping[Path, Sequence[str]], values: Path, stored: np.ndarray, symbols: pd.Index, universe: np.ndarray) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Control 3 for the library: the ranks of ``values`` within the ``universe`` of the day, by the function the store was made with, factors x stocks x 1.

    ``files``: the factor files with their columns; ``stored``: the first round's ranks of that day. Said is which factors have another rank or are missing in other cells,
    and beside it which only have another raw value.
    """
    names = [name for of_file in files.values() for name in of_file]
    again = library_ranks({values: names}, symbols, pd.DatetimeIndex([day]), universe[:, None])
    then, now = grid_on(files, symbols, day), grid_on({values: names}, symbols, day)
    ranks = (again != stored).any((1, 2)) | ((np.isfinite(then) != np.isfinite(now)) & universe).any(1)
    raw = ~((then == now) | np.isnan(then) & np.isnan(now)).all(1)
    return again, {"another rank": [n for n, bad in zip(names, ranks) if bad], "another value, the same ranks": [n for n, bad, rank in zip(names, raw, ranks) if bad and not rank]}


__all__ = ["HOLDERS", "NEWS", "NOTICES", "fields_until", "gates_open", "grid_on", "library_on", "proof", "sources", "sources_until", "unlike"]
