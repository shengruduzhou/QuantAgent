"""A fixed number of stocks at equal weight, best scores first, near the benchmark in industry, size and beta.

The benchmark holds every eligible stock at equal weight (R0 of ``docs/GOVERNANCE.md``). An integer programme picks the
names; when no list meets the limits it raises, and no limit is widened to get one. A solver that runs out of time says
nothing about the lists: that is another error, and the same call on a machine with less to do gives the answer.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array


SECONDS = 600.0                                  # for one list


class NoList(ValueError):
    """No list meets the limits."""


def select(score: np.ndarray, held: np.ndarray, groups: dict[str, tuple[np.ndarray, float]], beta: np.ndarray, *, names: int,
           bonus: float, beta_range: tuple[float, float]) -> np.ndarray:
    """Which of the eligible stocks to hold.

    ``score`` is any number, higher is better; its percentile counts, plus ``bonus`` for a stock already held.
    ``groups`` maps a name to (codes, slack): the share of each code in the list stays within ``slack`` of its share
    among all eligible stocks. An unknown code (-1) is a group like the others. A stock without a score or a beta is
    not eligible for the list but counts in the benchmark.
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
    rows.append(np.where(usable, beta, 0.0))
    low.append(names * beta_range[0])
    high.append(names * beta_range[1])
    found = milp(-(percentile + bonus * held), integrality=np.ones(len(score)), bounds=Bounds(0, usable.astype(float)),
                 constraints=LinearConstraint(csr_array(np.stack(rows)), low, high), options={"time_limit": SECONDS, "mip_rel_gap": 0.0})
    # the start of the message, not the status (a model error is 2 as well) nor what follows ("primal_status is Infeasible" after any stop);
    # nothing here is unbounded
    if found.message.startswith(("The problem is infeasible.", "The problem is unbounded or infeasible.")):
        raise NoList(f"no list of {names} stocks within the limits: {found.message}")
    if found.status != 0:
        raise RuntimeError(f"no answer about the lists of {names} stocks: {found.message}")
    return found.x > 0.5


__all__ = ["NoList", "select"]
