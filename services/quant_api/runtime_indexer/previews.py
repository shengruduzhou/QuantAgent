"""The first page of a runtime file: a table or a piece of text, bounded either way."""
from __future__ import annotations

import csv
from itertools import islice
import json
from pathlib import Path
from typing import Any, Callable

import polars as pl

MAX_COLUMNS = 50
MAX_TEXT = 20_000
#: A larger JSON file is shown as it is on disk instead of being parsed first.
MAX_JSON_BYTES = 5 * 1024 * 1024


def preview_file(path: Path, limit: int) -> dict[str, Any] | None:
    """``{columns, rows}`` or ``{text, truncated}``; None for a format nobody can read here."""
    reader = _READERS.get(path.suffix.lower())
    return reader(path, max(1, limit)) if reader else None


def tail_lines(path: Path, limit: int, chunk_size: int = 64 * 1024) -> list[str]:
    """The last lines of a log, reading no more of the file than they need."""
    chunks: list[bytes] = []
    newlines = 0
    with path.open("rb") as handle:
        position = handle.seek(0, 2)
        while position > 0 and newlines <= limit:
            read_size = min(chunk_size, position)
            position -= read_size
            handle.seek(position)
            chunk = handle.read(read_size)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    return b"".join(reversed(chunks)).decode("utf-8", errors="replace").splitlines()[-limit:]


def _table(columns: list[dict[str, str | None]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"columns": columns, "rows": rows}


def _parquet(path: Path, limit: int) -> dict[str, Any]:
    schema = pl.read_parquet_schema(path)
    rows = pl.scan_parquet(path).select(list(schema)[:MAX_COLUMNS]).head(limit).collect().to_dicts()
    return _table([{"name": name, "dtype": str(dtype)} for name, dtype in schema.items()], rows)


def _csv(path: Path, limit: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        lines = csv.reader(handle)
        names = next(lines, [])
        rows = [dict(zip(names[:MAX_COLUMNS], line)) for line in islice(lines, limit)]
    return _table([{"name": name, "dtype": None} for name in names], rows)


def _head(path: Path, limit: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        text = handle.read(MAX_TEXT + 1)
    return {"text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


def _json(path: Path, limit: int) -> dict[str, Any]:
    if path.stat().st_size > MAX_JSON_BYTES:
        return _head(path, limit)
    text = json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)
    return {"text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


def _tail(path: Path, limit: int) -> dict[str, Any]:
    text = "\n".join(tail_lines(path, limit))
    return {"text": text[-MAX_TEXT:], "truncated": len(text) > MAX_TEXT}


_READERS: dict[str, Callable[[Path, int], dict[str, Any]]] = {
    ".parquet": _parquet, ".csv": _csv, ".json": _json,
    ".jsonl": _tail, ".log": _tail, ".txt": _head, ".md": _head,
}
