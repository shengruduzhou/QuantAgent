"""New versions of a large date-ordered panel without loading it whole.

Only the rows from a cut-off date on are held as a frame. Everything before it is
copied one row group at a time, and the result is compared with the source
before it takes the target's place: a writer states which rows it added and
which cells it changed, and any other difference refuses the version.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEYS = ["symbol", "trade_date"]
ROW_GROUP = 1 << 20


class PanelVersionError(RuntimeError):
    """The new version differs from its source in a way nobody declared."""


def sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_from(path: Any, start: Any) -> pd.DataFrame:
    """All columns of the rows with ``trade_date >= start``."""
    frame = pd.read_parquet(path, filters=[("trade_date", ">=", pd.Timestamp(start))])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame


def _before(path: Any, start: pd.Timestamp) -> Iterator[pa.Table]:
    """The rows before ``start``, one row group at a time."""
    file = pq.ParquetFile(path)
    column = file.schema_arrow.get_field_index("trade_date")
    limit = pa.scalar(start.to_pydatetime(), type=file.schema_arrow.field(column).type)
    for index in range(file.metadata.num_row_groups):
        stats = file.metadata.row_group(index).column(column).statistics
        if stats is not None and stats.has_min_max and stats.min >= start:
            continue
        table = file.read_row_group(index)
        if not (stats is not None and stats.has_min_max and stats.max < start):
            table = table.filter(pc.less(table["trade_date"], limit))
        if table.num_rows:
            yield table


def write_version(source: Any, target: Any, start: Any, tail: pd.DataFrame, *, source_sha: str,
                  added: pd.DataFrame, changed: pd.DataFrame) -> str:
    """Replace the rows from ``start`` on by ``tail``; atomic; returns the new sha256.

    ``added`` (symbol, trade_date) and ``changed`` (symbol, trade_date, column) are
    the declared differences. ``source_sha`` is the source as the caller read it.
    """
    source, target, start = Path(source), Path(target), pd.Timestamp(start)
    if (tail["trade_date"] < start).any():
        raise PanelVersionError(f"tail rows before {start.date()}")
    schema = pq.read_schema(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        with pq.ParquetWriter(tmp, schema) as writer:
            for table in _before(source, start):
                writer.write_table(table, row_group_size=ROW_GROUP)
            writer.write_table(pa.Table.from_pandas(tail[schema.names], schema=schema,
                                                    preserve_index=False), row_group_size=ROW_GROUP)
        _require_unchanged(source, source_sha)
        _verify(source, tmp, start, added, changed)
        _require_unchanged(source, source_sha)
        digest = sha256_file(tmp)
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        directory = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def _require_unchanged(source: Path, source_sha: str) -> None:
    if sha256_file(source) != source_sha:
        raise PanelVersionError("the panel changed while the new version was built; re-run")


def _verify(source: Path, new: Path, start: pd.Timestamp, added: pd.DataFrame,
            changed: pd.DataFrame) -> None:
    """Read the written file back: nothing but the declared differences."""
    old_head, new_head = _before(source, start), _before(new, start)
    for old in old_head:
        other = next(new_head, None)
        if other is None or not old.equals(other):
            raise PanelVersionError(f"rows before {start.date()} were not copied unchanged")
    if next(new_head, None) is not None:
        raise PanelVersionError(f"rows before {start.date()} appeared")
    old, fresh = (read_from(path, start).set_index(KEYS) for path in (source, new))
    if fresh.index.has_duplicates:
        raise PanelVersionError("duplicate (symbol, trade_date) rows")
    if set(fresh.index.difference(old.index)) != set(pd.MultiIndex.from_frame(added[KEYS])):
        raise PanelVersionError("the added rows are not the declared ones")
    if len(old.index.difference(fresh.index)):
        raise PanelVersionError("existing rows disappeared")
    fresh = fresh.loc[old.index]
    for column in old.columns:
        a, b = old[column], fresh[column]
        moved = old.index[~((a == b).fillna(False) | (a.isna() & b.isna())).to_numpy(dtype=bool)]
        declared = pd.MultiIndex.from_frame(changed.loc[changed["column"] == column, KEYS])
        if len(moved.difference(declared)):
            raise PanelVersionError(f"{len(moved.difference(declared))} undeclared changes in "
                                    f"{column}, e.g. {moved.difference(declared)[0]}")
