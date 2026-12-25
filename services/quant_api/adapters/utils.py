from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import polars as pl

from services.quant_api.config import ApiSettings, project_relative, safe_project_path


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def in_words(text: str, wordings: Iterable[tuple[str, str]], names: Mapping[str, str] = {}) -> dict[str, str]:
    """A line a script wrote, in the reader's words; one nobody has worded is shown as it is."""
    for pattern, wording in wordings:
        match = re.search(pattern, text)
        if match:
            values = [f"{int(value):,}" if value.isdigit() else names.get(value, value) for value in match.groups()]
            return {"text": wording.format(*values), "raw": text}
    return {"text": text, "raw": text}


def minus(text: str) -> str:
    """A sentence with a minus sign before its negative figures, as the pages write them; dates keep their hyphens."""
    return re.sub(r"(?<![\w.])-(?=[\d.])", "−", text)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        frame = pl.read_csv(path, infer_schema_length=1_000, ignore_errors=True)
    except (OSError, pl.exceptions.PolarsError):
        return []
    return clean_records(frame.to_dicts())


def read_csv_columns(path: Path) -> list[str]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            return [str(name) for name in (csv.DictReader(handle).fieldnames or [])]
    except OSError:
        return []


def read_parquet_rows(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        lazy = pl.scan_parquet(path)
        schema = lazy.collect_schema()
        return clean_records(lazy.select([name for name in columns if name in schema]).collect().to_dicts())
    except (OSError, pl.exceptions.PolarsError):
        return []


def clean_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: clean_value(value) for key, value in row.items()} for row in records]


def clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        return {str(key): clean_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_value(item) for item in value]
    return value


def require_relative_path(settings: ApiSettings, path: Path) -> str:
    return project_relative(settings, safe_project_path(settings, path))


def page_slice(items: list[Any], page: int, page_size: int) -> dict[str, Any]:
    page = max(1, int(page))
    page_size = max(1, int(page_size))
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "items": items[start:end],
        "total": len(items),
        "page": page,
        "pageSize": page_size,
        "hasNext": end < len(items),
    }
