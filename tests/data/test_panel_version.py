"""Cycle 33: a panel version is written without loading the panel, and compared
with its source before it replaces anything."""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
import pytest

from quantagent.data.ashare import panel_version as pv

DAYS = pd.bdate_range("2026-01-05", periods=40)
START = DAYS[25]
NONE = pd.DataFrame(columns=["symbol", "trade_date", "column"])


@pytest.fixture()
def source(tmp_path):
    frame = pd.DataFrame([{"symbol": s, "trade_date": d, "close": 10.0 + i, "flag": 0.0,
                           "note": None if i % 3 else "x"}
                          for i, d in enumerate(DAYS) for s in ("000001.SZ", "600000.SH")])
    path = tmp_path / "panel.parquet"
    frame.to_parquet(path, index=False, row_group_size=15)       # the cut splits a row group
    return path


def _write(source, tail, *, added=NONE, changed=NONE, sha=None):
    return pv.write_version(source, source, START, tail, added=added, changed=changed,
                            source_sha=sha or pv.sha256_file(source))


def test_only_the_declared_differences_reach_the_panel(source) -> None:
    before = pd.read_parquet(source)
    tail = pv.read_from(source, START)
    assert len(tail) == 30
    new = pd.DataFrame({"symbol": ["300001.SZ"], "trade_date": [DAYS[30]], "close": [5.0],
                        "flag": [1.0], "note": [pd.NA]})
    changed = pd.DataFrame({"symbol": ["600000.SH"], "trade_date": [DAYS[28]], "column": ["flag"]})
    tail.loc[(tail.symbol == "600000.SH") & (tail.trade_date == DAYS[28]), "flag"] = 1.0
    tail = pd.concat([tail, new]).sort_values(["trade_date", "symbol"])
    digest = _write(source, tail, added=new, changed=changed)
    after = pd.read_parquet(source)
    assert digest == pv.sha256_file(source) and len(after) == len(before) + 1
    assert after["trade_date"].is_monotonic_increasing
    old = after[after.symbol != "300001.SZ"].reset_index(drop=True)
    assert list(before.index[before["flag"] != old["flag"]]) == [57]
    pd.testing.assert_frame_equal(old.drop(columns="flag"), before.drop(columns="flag"))
    assert [p.name for p in source.parent.iterdir()] == ["panel.parquet"]


@pytest.mark.parametrize("damage, message", [
    (lambda t: t.assign(close=t["close"].where(t.index != t.index[3], 1.0)), "undeclared changes in close"),
    (lambda t: t.iloc[1:], "existing rows disappeared"),
    (lambda t: pd.concat([t, t.tail(1).assign(symbol="300001.SZ")]), "added rows"),
    (lambda t: pd.concat([t, t.tail(1)]), "duplicate"),
])
def test_an_undeclared_difference_refuses_the_version(source, damage, message) -> None:
    before = source.read_bytes()
    with pytest.raises(pv.PanelVersionError, match=message):
        _write(source, damage(pv.read_from(source, START)))
    assert source.read_bytes() == before and len(list(source.parent.iterdir())) == 1


def test_a_damaged_copy_of_the_old_rows_is_refused(source, monkeypatch) -> None:
    before, real, calls = source.read_bytes(), pv._before, []

    def lossy(path, start):
        calls.append(path)
        tables = list(real(path, start))
        return iter(tables[1:] if len(calls) == 1 else tables)
    monkeypatch.setattr(pv, "_before", lossy)
    with pytest.raises(pv.PanelVersionError, match="not copied unchanged"):
        _write(source, pv.read_from(source, START))
    assert source.read_bytes() == before


def test_a_panel_changed_by_someone_else_is_not_overwritten(source) -> None:
    tail, sha = pv.read_from(source, START), pv.sha256_file(source)
    other = pd.read_parquet(source)
    other.loc[0, "close"] = 99.0
    other.to_parquet(source, index=False)
    before = source.read_bytes()
    with pytest.raises(pv.PanelVersionError, match="panel changed"):
        _write(source, tail, sha=sha)
    assert source.read_bytes() == before


def test_rows_before_the_cut_are_streamed_by_row_group(source) -> None:
    groups = [t.num_rows for t in pv._before(source, START)]
    assert groups == [15, 15, 15, 5] and pq.ParquetFile(source).metadata.num_row_groups == 6
