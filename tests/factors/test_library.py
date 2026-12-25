"""The known factors as centred ranks: against a plain computation, and labels are refused."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantagent.factors.library import library_ranks

DAYS = pd.bdate_range("2020-01-01", periods=30)
SYMBOLS = pd.Index([f"{i:06d}.SZ" for i in range(40)])


@pytest.fixture
def files(tmp_path):
    g = np.random.default_rng(0)
    rows = pd.MultiIndex.from_product([SYMBOLS.append(pd.Index(["999999.SH"])), DAYS], names=["symbol", "trade_date"]).to_frame(index=False)
    rows = rows[g.random(len(rows)) > 0.1].reset_index(drop=True)
    for name in ("alpha001", "alpha002", "ret_1d"):
        rows[name] = g.integers(0, 12, len(rows)).astype(float)             # many ties
    rows.loc[g.random(len(rows)) < 0.1, "alpha001"] = np.nan
    rows.loc[5, "alpha002"] = np.inf
    rows["forward_return_5d"] = 1.0
    rows.drop(columns="ret_1d").to_parquet(tmp_path / "a.parquet")
    rows[["symbol", "trade_date", "ret_1d"]].to_parquet(tmp_path / "b.parquet")
    return tmp_path, rows


def test_every_feature_is_ranked_among_the_stocks_of_the_day(files):
    folder, rows = files
    days, universe = DAYS[::5], np.random.default_rng(1).random((len(SYMBOLS), 6)) > 0.2
    got = library_ranks({folder / "a.parquet": ["alpha002", "alpha001"], folder / "b.parquet": ["ret_1d"]}, SYMBOLS, days, universe)
    assert got.shape == (3, 40, 6) and got.dtype == np.float32
    for f, name in enumerate(("alpha002", "alpha001", "ret_1d")):
        wide = rows.pivot(index="symbol", columns="trade_date", values=name).reindex(index=SYMBOLS, columns=days).replace(np.inf, np.nan)
        rank = wide.where(universe).rank(pct=True)
        np.testing.assert_allclose(got[f], (rank - rank.mean()).fillna(0), atol=1e-6)


def test_a_label_or_a_doubled_row_is_refused(files):
    folder, rows = files
    everyone = np.ones((len(SYMBOLS), 1), dtype=bool)
    with pytest.raises(ValueError, match="no factor"):
        library_ranks({folder / "a.parquet": ["forward_return_5d"]}, SYMBOLS, DAYS[:1], everyone)
    pd.concat([rows, rows]).to_parquet(folder / "a.parquet")
    with pytest.raises(ValueError, match="two rows"):
        library_ranks({folder / "a.parquet": ["alpha001"]}, SYMBOLS, DAYS[:1], everyone)


def test_a_file_that_lacks_a_day_is_refused(files):
    folder, rows = files
    rows[rows["trade_date"] != DAYS[3]].to_parquet(folder / "a.parquet")
    with pytest.raises(ValueError, match=f"no row on {DAYS[3].date()}"):
        library_ranks({folder / "a.parquet": ["alpha001"]}, SYMBOLS, DAYS[:5], np.ones((len(SYMBOLS), 5), dtype=bool))
