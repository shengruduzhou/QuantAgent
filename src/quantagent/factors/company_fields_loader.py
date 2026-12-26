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

FOLDER = "u0/fundamentals/daily_v4"              # under runtime/data
SHA256 = "7eb56bed2d42a5f0819aa31eacc6e6712e640673ef2b9e883037fb97bb1ff507"      # of company_fields.parquet
SHEET_SHA256 = "f1d36f351b0c6c6437989c4cb52fb82253b7c258366b62daf0a78ab26b635a2b"      # of reading/sheet.csv, the readings that two language models compared with the filings, each on its own
READING_SHA256 = "8697b3b565a71606a45e58a114d36c95662add90b5ef8ed731341c358b3c54d9"      # of g5_reading.json, the record of that comparison


def load(data: Path, symbols: pd.Index, sessions: pd.DatetimeIndex, asked: np.ndarray, panels: Mapping[str, str],
         folder: str = FOLDER, sha256: str = SHA256, sheet_sha256: str = SHEET_SHA256,
         reading_sha256: str | None = READING_SHA256) -> dict[str, np.ndarray]:
    """``company_fields.arrays`` on the grid of a study, stocks x sessions.

    ``asked`` marks the stock-sessions the study uses: each needs a row, though its items may be missing. ``panels`` holds the
    sha256 of the study's own panels by their path under ``data`` (``fields.PANELS``); the table must be made from the same.
    ``reading_sha256`` is None only for a table whose reading is not the pinned one, in a test.
    """
    path, sheet = Path(data) / folder / "company_fields.parquet", Path(data) / folder / "reading/sheet.csv"
    for file, pinned in ((path, sha256), (sheet, sheet_sha256)):
        if (found := hash_file(file)) != pinned:
            raise ValueError(f"{file} has sha256 {found}, not {pinned}")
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
    readers, answers, rows = said.get("readers") or [], said.get("answers_sha256") or {}, len(pd.read_csv(sheet, dtype=str))
    if (said.get("sheet_sha256") != sheet_sha256 or said.get("rows") != rows or len(set(readers)) != 2 or said.get("read") != dict.fromkeys(readers, rows)
            or set(answers) != set(readers) or len(set(answers.values()) - {None}) != 2):
        raise ValueError(f"the reading gate does not show two readings of all {rows} rows of the sheet")
    if reading_sha256 is not None and (found := hash_file(reading)) != reading_sha256:
        raise ValueError(f"the reading gate's record has sha256 {found}, not {reading_sha256}")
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


__all__ = ["FOLDER", "READING_SHA256", "SHA256", "SHEET_SHA256", "load"]
