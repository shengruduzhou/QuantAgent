"""A fixed number of stocks at equal weight, best scores first, near the benchmark in industry, size and beta.

The benchmark holds every eligible stock at equal weight (R0 of ``docs/GOVERNANCE.md``). An integer programme picks the
names; when no list meets the limits it raises, and no limit is widened to get one. A solver that runs out of time says
nothing about the lists: that is another error, and the same call on a machine with less to do gives the answer.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_array, vstack


SECONDS = 600.0                                  # for one list
OPEN = 200                                       # stocks left to choose from after the relaxed problem, when a small loss is allowed


class NoList(ValueError):
    """No list meets the limits."""


def centred_percentile(values: np.ndarray) -> np.ndarray:
    """Percentile among the values that are known, less its mean; 0 where missing. Ties share their average."""
    known, out = np.isfinite(values), np.zeros(len(values))
    _, place, ties = np.unique(values[known], return_inverse=True, return_counts=True)
    n = max(int(known.sum()), 1)
    out[known] = ((np.cumsum(ties) - ties + (ties + 1) / 2) / n)[place] - (n + 1) / (2 * n)
    return out


def select(score: np.ndarray, held: np.ndarray, groups: dict[str, tuple[np.ndarray, float]], beta: np.ndarray, *, names: int,
           bonus: float, beta_range: tuple[float, float], tilts: Mapping[str, tuple[np.ndarray, float]] | None = None,
           gap: float = 0.0) -> np.ndarray:
    """Which of the eligible stocks to hold.

    ``score`` is any number, higher is better; its percentile counts, plus ``bonus`` for a stock already held.
    ``groups`` maps a name to (codes, slack): the share of each code in the list stays within ``slack`` of its share
    among all eligible stocks. An unknown code (-1) is a group like the others. A stock without a score or a beta is
    not eligible for the list but counts in the benchmark. ``tilts`` maps a name to (values, slack): the mean percentile of
    the values in the list stays within ``slack`` of the mean of all eligible stocks, and a missing value counts as that mean.
    ``gap``: how far the sum of percentiles may lie below the best possible one, as a share of it.
    """
    usable = np.isfinite(score) & np.isfinite(beta)
    if usable.sum() < names:
        raise NoList(f"{int(usable.sum())} stocks with a score and a beta, {names} wanted")
    order = np.where(usable, score, -np.inf)
    _, place, ties = np.unique(order[usable], return_inverse=True, return_counts=True)
    percentile = np.zeros(len(score))
    percentile[usable] = ((np.cumsum(ties) - ties + (ties + 1) / 2) / usable.sum())[place]       # ties share their average
    rows, low, high = [np.ones(len(score))], [names], [names]
    for codes, slack in groups.values():
        for code in np.unique(codes):
            member = codes == code
            share = member.mean()
            rows.append(member.astype(float))
            low.append(np.ceil(names * (share - slack) - 1e-9))
            high.append(np.floor(names * (share + slack) + 1e-9))
    for values, slack in (tilts or {}).values():
        rows.append(centred_percentile(values))
        low.append(-names * slack)
        high.append(names * slack)
    rows.append(np.where(usable, beta, 0.0))
    low.append(names * beta_range[0])
    high.append(names * beta_range[1])
    cost, limits = -(percentile + bonus * held), LinearConstraint(csr_array(np.stack(rows)), low, high)
    if gap and (near := _near_best(cost, usable.astype(float), limits, gap)) is not None:
        return near
    found = milp(cost, integrality=np.ones(len(score)), bounds=Bounds(0, usable.astype(float)),
                 constraints=limits, options={"time_limit": SECONDS, "mip_rel_gap": gap})
    # the start of the message, not the status (a model error is 2 as well) nor what follows ("primal_status is Infeasible" after any stop);
    # nothing here is unbounded
    if found.message.startswith(("The problem is infeasible.", "The problem is unbounded or infeasible.")):
        raise NoList(f"no list of {names} stocks within the limits: {found.message}")
    if found.status != 0:
        raise RuntimeError(f"no answer about the lists of {names} stocks: {found.message}")
    return found.x > 0.5


def _near_best(cost: np.ndarray, most: np.ndarray, limits: LinearConstraint, gap: float) -> np.ndarray | None:
    """A list within the limits whose sum is at most ``gap`` below that of the relaxed problem, so also below the best list; else None.

    The relaxed problem (parts of stocks allowed) leaves a handful of stocks in parts. The ``OPEN`` stocks nearest to being
    exchanged there are chosen again in whole numbers, the others stay as they are.
    """
    a, low, high = limits.A, np.asarray(limits.lb, float), np.asarray(limits.ub, float)
    parts = linprog(cost, A_ub=vstack([a, -a]), b_ub=np.concatenate([high, -low]), bounds=np.column_stack([np.zeros(len(cost)), most]), method="highs")
    if parts.status != 0:
        return None
    price = parts.ineqlin.marginals
    order = np.argsort(np.abs(cost - a.T @ (price[:len(high)] - price[len(high):])), kind="stable")
    free, rest, chosen = order[:OPEN], order[OPEN:], np.round(parts.x)
    if np.abs(parts.x - chosen)[rest].max(initial=0) > 1e-6:
        return None
    used, fixed = a[:, rest] @ chosen[rest], cost[rest] @ chosen[rest]
    share = gap * abs(parts.fun) / max(abs(parts.fun - fixed), 1e-9)
    found = milp(cost[free], integrality=np.ones(len(free)), bounds=Bounds(0, most[free]),
                 constraints=LinearConstraint(a[:, free], low - used, high - used), options={"time_limit": SECONDS, "mip_rel_gap": share / 2})
    if found.status != 0 or fixed + found.fun > parts.fun + gap * abs(parts.fun):
        return None
    chosen[free] = np.round(found.x)
    return chosen > 0.5


__all__ = ["NoList", "centred_percentile", "select"]
