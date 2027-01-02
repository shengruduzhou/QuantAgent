"""Cuts the raw tables of an evening on a day into what was there by then and what came after, as if the second part were the files that go on with registered ones. For the tests and the proof on the real tables."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantagent.data.manifest import hash_file
from quantagent.factors.fields import DECISION, PANELS
from quantagent.research.hybrid_evening_tables import EVENT_FIELDS, EX_COLUMNS, EX_DAYS, TABLES, Raw, moments


def stated(panel: pd.DataFrame) -> pd.DataFrame:
    """A made-up panel that has only the flags, with what the panel says of each state beside them."""
    said = {"is_st": "st_status", "is_limit_up": "limit_up_status", "is_limit_down": "limit_down_status"}
    flags = {c: panel.get(c, pd.Series(False, index=panel.index)).astype(bool) for c in (*said, "is_suspended", "delisting_writeoff", "buy_excluded")}
    words = {word: np.where(flags[c], "TRUE", "FALSE") for c, word in said.items()} | {"suspension_status": np.where(flags["is_suspended"], "TRUE", "FALSE"), "buy_excluded_reason": np.where(flags["buy_excluded"], "delisting_period", "")}
    return panel.assign(**{c: x for c, x in {**flags, **words}.items() if c not in panel})


def _new(path: Path, out: Path) -> Path:
    """A file that is not there yet, in a folder that is really below ``out``: nothing may be written through a link into the tables that are being cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists() or not path.parent.resolve().is_relative_to(out.resolve()):
        raise FileExistsError(f"{path} is there already, or is a link to somewhere else")
    return path


def _write(target: Path, schema: pa.Schema, sources: list[Path], keep) -> int:
    """The rows of some files for which ``keep(frame of the times)`` is true, in one file with one schema."""
    rows = 0
    with pq.ParquetWriter(target, schema) as writer:
        for source in sources:
            for batch in pq.ParquetFile(source).iter_batches(1 << 20):
                inside = batch.filter(pa.array(keep(batch)))
                columns = [inside.column(f.name).cast(f.type) if f.name in inside.schema.names else pa.nulls(len(inside), f.type) for f in schema]
                writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
                rows += len(inside)
    return rows


def cut(whole: Raw, out: Path, end: pd.Timestamp, last: pd.Timestamp, names: tuple[str, ...] = tuple(TABLES), also: dict[str, tuple[Path, ...]] | None = None,
        beside: tuple[str, ...] = (PANELS["2012-01-04"],)) -> tuple[Raw, dict]:
    """``out/first`` has the tables up to ``end`` in their places and ``out/second`` the rest up to ``last``. Returns the raw tables of the first parts and what ``--more`` would name.
    ``also``: other registered files of a table, whose later rows go into the second part too; their first parts are written beside. ``beside``: registered files that end before the cut, which are copied, so that nothing here leads back to the real ones."""
    first, second, more = out / "first", out / "second", {}
    later, until = end + DECISION, last + DECISION
    for name in names:
        when, place, source = TABLES[name].when, first / TABLES[name].file, whole.path(name)
        if name == "panel" and "st_status" not in pq.read_schema(source).names:
            stated(pd.read_parquet(source)).to_parquet(source := _new(out / "stated.parquet", out), index=False)
        schema = pq.read_schema(source)

        def times(batch, when=when):
            return moments(batch.column(when).to_pandas()).to_numpy()

        if name == "master":                     # the day of a delisting is known when it comes
            master = pd.read_parquet(source)
            gone = master["delisting_date"].gt(end)
            pq.write_table(pa.Table.from_pandas(master[master["listing_date"] <= end].assign(delisting_date=lambda f: f["delisting_date"].where(~(f["delisting_date"] > end))), schema=schema, preserve_index=False), _new(place, out))
            pq.write_table(pa.Table.from_pandas(master[(master["listing_date"] > end) & (master["listing_date"] <= last) | gone], schema=schema, preserve_index=False), _new(second / name / "0.parquet", out))
        else:
            others = list((also or {}).get(name, ()))
            _write(_new(place, out), schema, [source], lambda b: times(b) <= later.to_datetime64())
            for path in others:
                _write(_new(first / path.relative_to(whole.data), out), pq.read_schema(path), [path], lambda b: times(b) <= later.to_datetime64())
            _write(_new(second / name / "0.parquet", out), schema, [source, *others], lambda b: (times(b) > later.to_datetime64()) & (times(b) <= until.to_datetime64()))
        if name == "industry":                   # that an industry ended is known with the next one
            table = pd.read_parquet(place)
            followed = (table.sort_values("start_date").groupby("symbol")["start_date"].shift(-1)).reindex(table.index).notna()
            pq.write_table(pa.Table.from_pandas(table.assign(end_date=table["end_date"].where(followed | ~(table["end_date"] > end))), schema=schema, preserve_index=False), place)
        path = second / name / "0.parquet"
        more[name] = {"files": [{"path": str(path), "sha256": hash_file(path)}] if pq.ParquetFile(path).metadata.num_rows else [], "fetched up to": at(until)} | ({"missing sessions": []} if name in EVENT_FIELDS else {"checked whole": at(until)} if name == "margin" else {})
    more[EX_DAYS] = ex_days(_new(second / EX_DAYS / "0.parquet", out)) | {"fetched up to": at(until)}
    for name in beside:                          # last, and only where no table of ours lies
        if (whole.data / name).exists():
            shutil.copyfile(whole.data / name, _new(first / name, out))
    return replace(whole, data=first, flows=first / "flows", end=end), more


def at(moment: pd.Timestamp) -> str:
    """A time in China as the notes of the later tables have it."""
    return f"{moment:%Y-%m-%dT%H:%M:%S}+08:00"


def ex_days(path: Path, rows: list[tuple] = ()) -> dict:
    """The table of ex-days without a step of the vendor, rows of (stock, day, what was done, and for a stand-in its size), and its entry among the later tables but for the time."""
    frame = pd.DataFrame([(*row, np.nan)[:4] for row in rows], columns=["symbol", "ex_date", "treated", "step_exchange"]).astype({"ex_date": "datetime64[ns]", "step_exchange": float}).reindex(columns=list(EX_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return {"files": [{"path": str(path), "sha256": hash_file(path)}]}


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.columns.equals(b.columns) and all(np.array_equal(a[c], b[c], equal_nan=a[c].dtype.kind == "f") for c in a)


def write_more(path: Path, more: dict) -> Path:
    path.write_text(json.dumps(more), encoding="utf-8")
    return path
