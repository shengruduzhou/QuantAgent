"""The only way a study reads the company items: one function that refuses whatever was not checked."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.factors.company_fields import COLUMNS, arrays
from quantagent.factors.fields import PANELS

FOLDER = "u0/fundamentals/daily_v2"              # under runtime/data
SHA256 = "ea056b8500f6e503c39f9b667b6f8f9258a072c0f875babd18f2c6861db236c4"      # of company_fields.parquet


def load(data: Path, symbols: pd.Index, sessions: pd.DatetimeIndex, asked: np.ndarray, panels: Mapping[str, str],
         folder: str = FOLDER, sha256: str = SHA256) -> dict[str, np.ndarray]:
    """``company_fields.arrays`` on the grid of a study, stocks x sessions.

    ``asked`` marks the stock-sessions the study uses: each needs a row, though its items may be missing. ``panels`` holds the
    sha256 of the study's own panels by their path under ``data`` (``fields.PANELS``); the table must be made from the same.
    """
    path = Path(data) / folder / "company_fields.parquet"
    if (found := hash_file(path)) != sha256:
        raise ValueError(f"{path} has sha256 {found}, not {sha256}")
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if sha256 not in manifest["content_hashes"].values():
        raise ValueError("the manifest is that of another table")
    built_from = {f"{p}": manifest["extra"]["inputs_sha256"].get(p) for p in PANELS.values()}
    if dict(panels) != built_from:
        raise ValueError(f"the table was built from {built_from}, the study reads {dict(panels)}")
    reading = path.with_name("g5_reading.json")
    said = json.loads(reading.read_text(encoding="utf-8")) if reading.exists() else {"status": "PARTLY READ"}
    if said["status"] != "PASS" or said.get("table_sha256") != sha256:
        raise ValueError(f"the reading gate says {said['status']} for {said.get('table_sha256')}")
    if sessions.tz is not None or not sessions.equals(sessions.normalize()):
        raise ValueError("sessions are days without a time zone")
    if symbols.has_duplicates or sessions.has_duplicates or asked.shape != (len(symbols), len(sessions)) or asked.dtype != bool:
        raise ValueError("the grid repeats a stock or a session, or is not that of the stock-sessions asked for")
    table = pd.read_parquet(path, columns=COLUMNS, filters=[("trade_date", ">=", sessions.min()), ("trade_date", "<=", sessions.max())])
    if table.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("the table repeats a stock-session")
    row, column = symbols.get_indexer(table["symbol"]), sessions.get_indexer(table["trade_date"])
    there = np.zeros(asked.shape, dtype=bool)
    there[row[(row >= 0) & (column >= 0)], column[(row >= 0) & (column >= 0)]] = True
    if lacking := int((asked & ~there).sum()):
        raise ValueError(f"{lacking} stock-sessions asked for have no row")
    return arrays(table, symbols, sessions)


__all__ = ["FOLDER", "SHA256", "load"]
