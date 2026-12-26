"""The constrained list against brute force, and its limits."""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from quantagent.portfolio import limited_selection
from quantagent.portfolio.limited_selection import NoList, centred_percentile, select

HOW = dict(names=4, bonus=0.1, beta_range=(0.9, 1.1))


def _case(seed: int, stocks: int = 12):
    g = np.random.default_rng(seed)
    return (g.normal(size=stocks), g.random(stocks) < 0.3,
            {"industry": (g.integers(-1, 2, stocks), 0.3), "size": (np.arange(stocks) % 3, 0.25)}, g.normal(1, 0.3, stocks))


@pytest.mark.parametrize("seed", range(25))
def test_no_list_within_the_limits_scores_higher(seed):
    score, held, groups, beta = _case(seed)
    percentile = (np.argsort(np.argsort(score)) + 1) / len(score)
    best = -np.inf
    for chosen in combinations(range(len(score)), 4):
        chosen = list(chosen)
        near = all(abs((codes[chosen] == code).mean() - (codes == code).mean()) <= slack + 1e-9
                   for codes, slack in groups.values() for code in np.unique(codes))
        if near and 0.9 <= beta[chosen].mean() <= 1.1:
            best = max(best, percentile[chosen].sum() + 0.1 * held[chosen].sum())
    if np.isinf(best):
        with pytest.raises(NoList, match="within the limits"):
            select(score, held, groups, beta, **HOW)
        return
    got = select(score, held, groups, beta, **HOW)
    assert got.sum() == 4 and (percentile + 0.1 * held)[got].sum() == pytest.approx(best)


def test_a_stock_without_a_score_or_a_beta_is_not_bought_but_counts_in_the_benchmark():
    score, beta = np.arange(8.0), np.ones(8)
    score[7], beta[6] = np.nan, np.nan
    group = {"industry": (np.array([0, 0, 0, 0, 1, 1, 1, 1]), 0.0)}
    got = select(score, np.zeros(8, bool), group, beta, names=4, bonus=0.1, beta_range=(0.9, 1.1))
    assert np.flatnonzero(got).tolist() == [2, 3, 4, 5]                    # half of each industry, as in the benchmark
    with pytest.raises(ValueError, match="6 stocks with a score"):
        select(score, np.zeros(8, bool), group, beta, names=7, bonus=0.1, beta_range=(0.9, 1.1))


def test_a_group_is_not_filled_with_stocks_that_have_no_score():
    score = np.arange(8.0)
    score[6:] = np.nan
    with pytest.raises(NoList, match="within the limits"):
        select(score, np.zeros(8, bool), {"industry": (np.array([0] * 6 + [1] * 2), 0.0)}, np.ones(8), names=4, bonus=0.1, beta_range=(0.5, 1.5))


@pytest.mark.parametrize(("status", "message", "error"), [
    (1, "Time limit reached. (HiGHS Status 13: model_status is Time limit reached; primal_status is Infeasible)", RuntimeError),
    (4, "(HiGHS Status 4: model_status is Solve error; primal_status is Infeasible)", RuntimeError),
    (2, "(HiGHS Status 2: Model error)", RuntimeError), (2, "The problem is infeasible. (HiGHS Status 8: Infeasible)", NoList),
    (4, "The problem is unbounded or infeasible. (HiGHS Status 9: Primal infeasible or unbounded)", NoList)])
def test_a_solver_without_an_answer_is_not_a_missing_list(monkeypatch, status, message, error):
    monkeypatch.setattr(limited_selection, "milp", lambda *args, **how: SimpleNamespace(status=status, message=message))
    with pytest.raises(error):
        select(np.arange(4.0), np.zeros(4, bool), {}, np.ones(4), names=2, bonus=0.1, beta_range=(0.9, 1.1))


def test_a_held_stock_stays_until_another_is_ten_places_in_a_hundred_better():
    score, held, everyone = np.arange(100.0), np.zeros(100, bool), {"all": (np.zeros(100, int), 0.0)}
    held[90] = True
    keep = select(score, held, everyone, np.ones(100), names=5, bonus=0.1, beta_range=(0.9, 1.1))
    assert np.flatnonzero(keep).tolist() == [90, 96, 97, 98, 99]
    held[:] = False
    held[84] = True
    assert np.flatnonzero(select(score, held, everyone, np.ones(100), names=5, bonus=0.1, beta_range=(0.9, 1.1))).tolist() == [95, 96, 97, 98, 99]


def test_equal_scores_share_a_percentile():
    score = np.array([1.0, 1.0, 1.0, 2.0])
    got = select(score, np.array([False, True, False, False]), {"all": (np.zeros(4, int), 0.0)}, np.ones(4), names=2, bonus=0.01, beta_range=(0.9, 1.1))
    assert np.flatnonzero(got).tolist() == [1, 3]


def _tilts(seed: int, stocks: int, slack: float):
    g = np.random.default_rng([seed, 1])
    return {name: (np.where(g.random(stocks) < 0.1, np.nan, g.lognormal(size=stocks)), slack) for name in ("a", "b", "c")}


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("gap", [0.0, 0.01])
def test_tilts_hold_and_nothing_within_them_is_better_by_more_than_the_gap(seed, gap):
    (score, held, groups, beta), tilts = _case(seed), _tilts(seed, 12, 0.12)
    percentile = (np.argsort(np.argsort(score)) + 1) / len(score)
    places = {name: centred_percentile(values) for name, (values, _) in tilts.items()}
    best = -np.inf
    for chosen in combinations(range(12), 4):
        chosen = list(chosen)
        near = all(abs((codes[chosen] == code).mean() - (codes == code).mean()) <= slack + 1e-9 for codes, slack in groups.values() for code in np.unique(codes))
        if near and 0.9 <= beta[chosen].mean() <= 1.1 and all(abs(p[chosen].mean()) <= 0.12 + 1e-9 for p in places.values()):
            best = max(best, percentile[chosen].sum() + 0.1 * held[chosen].sum())
    if np.isinf(best):
        with pytest.raises(NoList):
            select(score, held, groups, beta, tilts=tilts, gap=gap, **HOW)
        return
    got = select(score, held, groups, beta, tilts=tilts, gap=gap, **HOW)
    assert got.sum() == 4 and all(abs(p[got].mean()) <= 0.12 + 1e-6 for p in places.values())
    assert best * (1 - gap) - 1e-6 <= (percentile + 0.1 * held)[got].sum() <= best + 1e-6


def test_a_large_list_with_tilts_meets_every_limit_and_loses_no_more_than_the_gap(monkeypatch):
    """600 stocks, the score against the tilts; the exact answer comes from the same call without a gap."""
    score, held, _, beta = _case(1, 600)
    groups, tilts = {"industry": (np.arange(600) % 7, 0.05)}, _tilts(1, 600, 0.05)
    score = -sum(centred_percentile(v) for v, _ in tilts.values()) + 0.1 * score
    how = dict(names=60, bonus=0.3, beta_range=(0.9, 1.1), tilts=tilts)
    value = centred_percentile(score) + 0.5 + 0.3 * held
    exact, calls, real = select(score, held, groups, beta, **how, gap=1e-5), [], limited_selection.milp
    monkeypatch.setattr(limited_selection, "milp", lambda c, **k: calls.append(len(c)) or real(c, **k))
    near = select(score, held, groups, beta, **how, gap=1e-3)
    assert calls == [limited_selection.OPEN]                              # only the smaller problem was solved
    assert near.sum() == 60 and value[near].sum() >= value[exact].sum() * (1 - 1e-3) - 1e-9
    assert np.array_equal(near, select(score, held, groups, beta, **how, gap=1e-3))
    for values, slack in tilts.values():
        assert abs(centred_percentile(values)[near].mean()) <= slack + 1e-6
    assert 0.9 - 1e-6 <= beta[near].mean() <= 1.1 + 1e-6
    free = select(score, held, groups, beta, names=60, bonus=0.3, beta_range=(0.9, 1.1))
    assert max(abs(centred_percentile(v)[free].mean()) for v, _ in tilts.values()) > 0.1             # the limits do bind here


def test_a_tilt_counts_places_not_sizes_and_a_missing_value_as_the_mean():
    assert centred_percentile(np.array([5.0, np.nan, 1.0, 9e9, 5.0])).tolist() == [0, 0, -0.375, 0.375, 0]
    assert centred_percentile(np.full(3, np.nan)).tolist() == [0, 0, 0]
