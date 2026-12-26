"""The known price-volume factors as centred ranks on the signal days (ALPHA_C33): values only, never a label."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds


def library_ranks(files: Mapping[Path, Sequence[str]], symbols: pd.Index, days: pd.DatetimeIndex, universe: np.ndarray) -> np.ndarray:
    """Features x stocks x days, float32: rank among the stocks of ``universe`` that have a value, centred, 0 where missing.

    ``files`` maps each parquet file to its features. The order of the result is that of the features in ``files``.
    """
    out, wanted = [], pa.array(days.to_numpy().astype("datetime64[ns]"))
    for path, features in files.items():
        if any("return" in name or "label" in name or name.startswith("ret_fwd") for name in features):
            raise ValueError(f"{path}: a label is no factor")
        rows = ds.dataset(path).to_table(columns=["symbol", "trade_date", *features], filter=ds.field("trade_date").isin(wanted)).to_pandas()
        place, day = symbols.get_indexer(rows["symbol"]), days.get_indexer(pd.to_datetime(rows["trade_date"]))
        inside = place >= 0
        cells = place[inside] * len(days) + day[inside]
        if len(np.unique(cells)) != len(cells):
            raise ValueError(f"{path}: two rows for one stock and day")
        if len(lost := days[np.setdiff1d(np.arange(len(days)), day[inside])]):
            raise ValueError(f"{path} has no row on {lost[0].date()}")
        for name in features:
            grid = np.full(len(symbols) * len(days), np.nan, dtype=np.float32)
            grid[cells] = rows[name].to_numpy(dtype=np.float32)[inside]
            grid = grid.reshape(len(symbols), len(days))
            grid[~universe | ~np.isfinite(grid)] = np.nan
            out.append(_centred(grid))
    return np.stack(out)


def _centred(x: np.ndarray) -> np.ndarray:
    known = np.isfinite(x)
    rank = pd.DataFrame(x).rank(method="average").to_numpy(dtype=np.float32)
    count = known.sum(0)
    return np.where(known, rank / np.maximum(count, 1) - (count + 1) / (2 * np.maximum(count, 1)), 0.0).astype(np.float32)


__all__ = ["library_ranks"]
