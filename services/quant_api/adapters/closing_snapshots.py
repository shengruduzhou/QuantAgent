"""The closing snapshots as they are published: one folder for a session, whose manifest holds the hash of each table."""
from __future__ import annotations

import hashlib
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd

SNAPSHOTS = Path("data/u0/eod_snapshots/published")


def published_days(runtime_root: Path) -> list[str]:
    """The sessions with a folder of closing snapshots, the newest first. A copy put beside them ("2026-12-21.bak") is no session."""
    def is_day(name: str) -> bool:
        try:
            return date.fromisoformat(name).isoformat() == name
        except ValueError:
            return False

    try:
        return sorted(filter(is_day, (folder.name for folder in (runtime_root / SNAPSHOTS).iterdir())), reverse=True)
    except OSError:
        return []


def read_published(manifest: Path, table: Path, columns: list[str]) -> pd.DataFrame | None:
    """A table of a closing snapshot; None when it is not the one its manifest recorded."""
    try:
        content = table.read_bytes()
        if hashlib.sha256(content).hexdigest() != json.loads(manifest.read_text(encoding="utf-8"))["files"][table.name]["sha256"]:
            return None
        return pd.read_parquet(io.BytesIO(content), columns=columns)
    except (OSError, ValueError, KeyError, TypeError):
        return None
