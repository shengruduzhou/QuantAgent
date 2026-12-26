"""FUND_C33 sections 2 and 4: composite, cells, the 20/40 rule, and agreement with the power study."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.research import fund_c33 as R
from tests.research import fund_c33_data as data

ARCHIVE = Path("/home/shanhefu/QuantAgent/runtime/archives/audits/cycle33/fund_power")
MIN_CELL, SELECT, KEEP = 15, 0.20, 0.40


# Copied word for word from fund_power.py 85b175c2bb018db4, the audited power study.
def cells_of(ind, cap, ok):
    """industry x size terciles (halves / none when the industry is small), at least MIN_CELL names per cell."""
    cell = np.full(len(ind), -1); c = 0
    for g in np.unique(ind[ok]):
        idx = np.flatnonzero(ok & (ind==g)); idx = idx[np.argsort(cap[idx], kind="stable")]
        for part in np.array_split(idx, max(1, min(3, len(idx)//MIN_CELL))): cell[part] = c; c += 1
    return cell


def pick(cell, ok, score, held):
    """Top SELECT of every cell; a held name stays while inside the top KEEP."""
    idx = np.flatnonzero(ok); order = idx[np.lexsort((-score[idx], cell[idx]))]; cc = cell[order]
    start = np.r_[0, np.flatnonzero(np.diff(cc))+1]; n = np.diff(np.r_[start, len(cc)]); first = np.repeat(start, n); size = np.repeat(n, n)
    rank = np.arange(len(cc))-first; k = np.maximum(1, np.floor(SELECT*size+0.5))
    stay = held[order] & (rank < np.floor(KEEP*size+0.5))
    again = np.lexsort((rank, ~stay, cc)); pos = np.empty(len(cc), int); pos[again] = np.arange(len(cc));
    return order[(pos-first) < k]


@pytest.mark.skipif(not (ARCHIVE / "fund_power.py").exists(), reason="the audit archive is on the research host only")
def test_the_copies_above_are_the_audited_functions():
    sys.path.insert(0, str(ARCHIVE))
    try:
        import fund_power
    finally:
        sys.path.remove(str(ARCHIVE))
    for mine, theirs in ((cells_of, fund_power.cells_of), (pick, fund_power.pick)):
        assert [x.rstrip() for x in inspect.getsource(mine).splitlines()] == [x.rstrip() for x in inspect.getsource(theirs).splitlines()]


@pytest.mark.parametrize("seed", range(40))
def test_cells_and_names_equal_the_power_study(seed):
    """Random industries from 1 to 200 names, ties in value and score, random previous lists."""
    g = np.random.default_rng(seed)
    n = int(g.integers(40, 900))
    ind = g.choice(int(g.integers(1, 25)), n, p=None)
    cap, use = g.integers(1, 40, n).astype(float), g.random(n) < 0.8
    score, held = g.integers(0, 12, n) / 7.0, g.random(n) < 0.25
    cell = R.cells(ind, cap, use)
    assert (cell == cells_of(ind, cap, use)).all()
    assert set(R.select(cell, score, held)) == set(pick(cell, use, score, held))


@pytest.mark.parametrize("n, sizes", [(14, [14]), (29, [29]), (30, [15, 15]), (44, [22, 22]), (45, [15, 15, 15]), (100, [34, 33, 33])])
def test_an_industry_is_cut_by_value_into_at_most_three_groups(n, sizes):
    cap = np.random.default_rng(1).permutation(n).astype(float)
    cell = R.cells(np.zeros(n, int), cap, np.ones(n, bool))
    assert np.bincount(cell).tolist() == sizes
    assert all(cap[cell == k].max() < cap[cell == k + 1].min() for k in range(len(sizes) - 1))
    assert R.cells(np.zeros(n, int), cap, np.ones(n, bool), groups=1).max() == 0


def test_the_buffer_keeps_held_names_and_ties_go_to_the_lower_symbol():
    cell, score = np.zeros(20, int), np.arange(20, 0, -1.0)
    held = np.zeros(20, bool)
    assert R.select(cell, score, held).tolist() == [0, 1, 2, 3]
    held[[5, 7, 8]] = True                                      # 8 is outside the top 40%
    assert R.select(cell, score, held).tolist() == [0, 1, 5, 7]
    held[:] = True
    assert R.select(cell, score, held).tolist() == [0, 1, 2, 3]
    assert R.select(cell, np.zeros(20), np.zeros(20, bool)).tolist() == [0, 1, 2, 3]
    assert R.select(np.zeros(2, int), np.zeros(2), np.zeros(2, bool)).tolist() == [0]        # at least one


def test_the_composite_is_the_mean_cell_rank_of_the_items_present():
    items = np.array([[1.0, 2, 2, 4, 9], [4.0, 3, 2, np.nan, 9], [5.0, 5, 5, 5, 9]])
    score = R.composite(items, np.array([0, 0, 0, 0, 1]))
    assert score[0] == pytest.approx((-0.375 + 1 / 3 + 0) / 3)
    assert score[3] == pytest.approx((0.375 + 0) / 2)            # two items: their mean, not scaled
    assert score[1] == pytest.approx((0 + 0 + 0) / 3) and score[4] == 0


def test_equal_rank_sums_are_equal_scores():
    """1/n steps do not add up exactly; without rounding the order of addition would break ties."""
    g = np.random.default_rng(3)
    items = np.stack([g.permutation(45) for _ in range(3)]).astype(float)
    a = R.composite(items, np.zeros(45, int))
    b = R.composite(items[[2, 0, 1]], np.zeros(45, int))
    assert (a == b).all()
    steps = items.sum(axis=0)
    assert all(len(set(a[steps == s])) == 1 for s in steps)


def test_books_use_scored_names_only_and_carry_the_previous_list():
    m = data.market()
    items = R.placebo_items(m, 5, missing=0.1)
    lone = m.symbols.get_loc(sorted(data.NAMES)[100])
    items["roe_q"][:, lone] = items["roa_change_4q"][:, lone] = np.nan          # one item is not enough
    b = R.build_books(m, items)
    assert not b.use[:, lone].any() and (b.use <= m.eligible).all() and (b.chosen <= b.use).all()
    assert (b.items_held[b.use] >= 2).all() and np.isfinite(b.score[b.use]).all()
    held = np.zeros(len(m.symbols), bool)
    for t in range(len(m.signals)):
        cell = cells_of(m.industry[t], m.cap[t], b.use[t])
        chosen = pick(cell, b.use[t], np.nan_to_num(b.score[t]), held)
        assert (cell == b.cell[t]).all() and set(chosen) == set(np.flatnonzero(b.chosen[t]))
        held[:] = False
        held[chosen] = True
    names = b.names(m, "strategy")
    assert len(names) == b.chosen.sum() and set(names["trade_date"]) == set(m.signals)


def test_the_variants_of_the_secondary_runs():
    m = data.market()
    items = R.placebo_items(m, 5, missing=0.1)
    items["roe_q"][:, 3::7] = np.nan
    full = R.build_books(m, items)
    without = R.build_books(m, {k: v for k, v in items.items() if k != "earnings_yield_q"})
    assert without.use.sum() < full.use.sum() and (without.items_held[without.use] == 2).all()   # both must be there
    big = R.build_books(m, items, value_from=R.UPPER_HALF_FROM)
    for t in range(len(m.signals)):
        assert m.cap[t][big.use[t]].min() >= np.median(m.cap[t][full.use[t]])
        assert abs(2 * big.use[t].sum() - full.use[t].sum()) <= 1
    flat = R.build_books(m, items, groups=1)
    assert (flat.use == full.use).all() and flat.cell.max() == 1
    north = np.broadcast_to(m.symbols.str.endswith(".SZ"), full.use.shape)
    assert (R.build_books(m, items, within=north).use == (full.use & north)).all()


def test_panel_rows_land_on_their_day_and_name():
    m = data.market()
    keys = R.panel_keys(m).assign(x=lambda f: np.arange(len(f), dtype=float))
    grid = R.on_grid(m, keys.iloc[5:], ["x"])["x"]
    assert np.isnan(grid[0, :5]).all() and grid[0, 5] == 5 and grid[-1, -1] == len(keys) - 1
    with pytest.raises(ValueError, match="two panel rows"):
        R.on_grid(m, pd.concat([keys, keys.head(1)]), ["x"])
