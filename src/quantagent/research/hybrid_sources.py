"""ALPHA_C37: the files behind the hybrid model's inputs, whole and as they were on an evening (control 3)."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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

#: the program that makes each proof
BUILDERS = {"library": "scripts/u0_library_cuts.py", "company": "scripts/u0_company_items.py", "published": "scripts/u0_published_items.py"}
#: the gates of each table by the names its program gives them; those of 甲 are entered when its final program is merged, and until then nothing starts
GATES = {"published": ("P0", "P1", "P2", "P3", "P4", "P5", "P6"), "company": ()}


def proof(said: Mapping, folder: Path, columns: Sequence[str], reads: Mapping[str, str], registered: Mapping[str, str], days: Sequence[str], builder: str, then: Callable[[str], str | None]) -> Path:
    """The table of values that a builder made from cut inputs, if its result file is complete and about the files of the study; else an error that says what is wrong.

    ``said``: the result file, which lies in ``folder``. ``reads``: the stored files whose values the study takes, and ``registered``: all of its inputs, both sha256 by path under
    runtime/data. ``then``: sha256 of a file of the repository at the commit the proof is said to come from, None if that has no such file; what was changed since is
    for the caller to ask. The result file has ``passed``; ``days``; ``columns``, for each the ``cells`` compared; ``inputs`` and ``outputs`` (the stored files) with
    their sha256 by path; ``code``, the builder's files in the repository with theirs; ``values``, the ``file`` with symbol, trade_date and every column on the days, and its ``sha256``.
    """
    wrong = [] if said.get("passed") is True else ["it has not passed"]
    days_, compared, given, outputs, code, about = (said.get(part) or {} for part in ("days", "columns", "inputs", "outputs", "code", "values"))
    if sorted(days_) != sorted(days):
        wrong.append(f"its days are {days_}")
    if lost := [name for name in columns if not compared.get(name, {}).get("cells", 0) > 0]:
        wrong.append(f"no cell was compared of {lost}")
    if not given:
        wrong.append("it names no input")
    if other := sorted(name for name, digest in {**given, **outputs}.items() if registered.get(name, digest) != digest):
        wrong.append(f"it was made with other files than the registered ones: {other}")
    if not reads or (other := sorted(name for name, digest in reads.items() if outputs.get(name) != digest)):
        wrong.append(f"it was not compared with the files the study reads: {other if reads else 'none'}")
    if builder not in code:
        wrong.append(f"its code does not hold its own program {builder}")
    if other := sorted(name for name, digest in code.items() if Path(name).is_absolute() or ".." in Path(name).parts or then(name) != digest):
        wrong.append(f"these files of its builder are not those of the commit it names: {other}")
    values = folder / (about.get("file") or "none")
    if not values.is_file() or hash_file(values) != about.get("sha256"):
        wrong.append("its table of values is not the one it names")
    if wrong:
        raise ValueError("the proof that a builder does not look ahead cannot be used: " + "; ".join(wrong))
    return values


def gates_open(said: Mapping, table: Path, names: Sequence[str]) -> list[str]:
    """What is wrong with the result file of a table's gates; empty when it says that all of ``names``, and no others, have passed for the very file ``table``.

    The file has ``passed``; ``table``, the ``file`` (its name) and its ``sha256``; ``gates``, for each by its name ``passed``."""
    if not names:
        return ["this program does not know yet which gates it must have passed"]
    wrong, gates = [] if said.get("passed") is True else ["it has not passed"], said.get("gates") or {}
    if set(gates) != set(names):
        wrong.append(f"it lacks the gates {sorted(set(names) - set(gates))} and has {sorted(set(gates) - set(names))} besides")
    if shut := [name for name, one in gates.items() if one.get("passed") is not True]:
        wrong.append(f"these gates have not passed: {shut}")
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


__all__ = ["BUILDERS", "GATES", "HOLDERS", "NEWS", "NOTICES", "fields_until", "gates_open", "grid_on", "library_on", "proof", "sources", "sources_until", "unlike"]
