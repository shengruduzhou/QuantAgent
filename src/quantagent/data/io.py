from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        try:
            return pd.read_parquet(path)
        except Exception:
            try:
                import polars as pl
            except ImportError:
                raise
            return pl.read_parquet(str(path)).to_pandas()
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"Unsupported data file type: {path}")
