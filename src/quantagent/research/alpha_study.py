"""What ALPHA_C33 does with the formulas a search has found: accept some of them, and blend them with the library.

Works on tensors only. Nothing here reads a file, so nothing here can meet a return before the study is registered.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from quantagent.factors.formula import parse
from quantagent.factors.judge import Judge
from quantagent.factors.search import FIRST_PART, Found, Search

#: sensitivity to the equally weighted market over 250 sessions; a stock without that history has none and is not bought
BETA = "ts_cov(ret1, market_ret1, 250) / (ts_std(market_ret1, 250) * ts_std(market_ret1, 250))"
#: what a formula must add to, besides the industries: size, volatility, turnover, beta, margin list
CONTROLS = ("market_cap", "ts_std(ret1, 60)", "ts_mean(turnover, 20)", BETA, "on_margin_list")
MOST_ALIKE, MOST_ACCEPTED = 0.7, 20
PENALTY = 1e-3                                   # of the ridge, as in E1_ECON_C32
LASTING = 0.5                                    # the last part keeps at least this share of the first part's correlation


def null_threshold(best: Sequence[float], place: int) -> float:
    """The ``place``-th largest of the best fitness of every repetition of the search on labels without information."""
    if len(best) < 20 * place or not np.isfinite(best).all():
        raise ValueError(f"{len(best)} repetitions are too few for place {place}, or one found nothing")
    return sorted(best, reverse=True)[place - 1]


@dataclass(frozen=True)
class Accepted:
    text: str
    direction: int
    fitness: float
    first: float                                 # mean daily correlation in the first and the last part, in the direction
    last: float


def accept(searches: Sequence[Found], search: Search, judge: Judge, library: torch.Tensor, above: float, *,
           most: int = MOST_ACCEPTED) -> tuple[list[Accepted], dict[str, int]]:
    """The formulas that pass every rule, best first, and how many each rule has turned away.

    ``library`` holds centred ranks as features x stocks x signal days, 0 where missing.
    """
    score: dict[str, float] = {}
    for found in searches:
        for text, value in found.judged.items():
            score[text] = max(value, score.get(text, -np.inf))
    turned_away = {"not above the null": 0, "does not last": 0, "too like another": 0}
    taken: list[Accepted] = []
    known = _unit(library)
    for text in sorted(score, key=lambda t: (-score[t], t)):
        if len(taken) == most:
            break
        if score[text] <= above:                 # sorted: all that follow are no better
            turned_away["not above the null"] = sum(1 for v in score.values() if v <= above)
            break
        daily = search.memory[text].daily
        head = int(FIRST_PART * len(daily))
        direction = int(np.sign(daily[:head].sum()))
        first, last = direction * float(daily[:head].mean()), direction * float(daily[head:].mean())
        if last < LASTING * first:
            turned_away["does not last"] += 1
            continue
        mine = _unit(judge.ranks(parse(text))[0][None])
        if float(torch.einsum("fsd,sd->fd", known, mine[0]).mean(1).abs().max()) > MOST_ALIKE:
            turned_away["too like another"] += 1
            continue
        taken.append(Accepted(text, direction, score[text], first, last))
        known = torch.cat([known, mine])
    return taken, turned_away


def _unit(x: torch.Tensor) -> torch.Tensor:
    """Each feature on each day at length one, so that a product over the stocks is a correlation."""
    return x / x.square().sum(1, keepdim=True).sqrt().clamp(min=1e-12)


def ridge_scores(x: torch.Tensor, y: torch.Tensor, train: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores of every stock on every day from a ridge fitted on the days in ``train``, and its weights.

    ``x`` holds centred ranks (features x stocks x days, 0 where missing), ``y`` centred label ranks, missing where a stock
    has no label. The penalty on a column is ``PENALTY`` times its sum of squares: the ridge of E1_ECON_C32, which gives
    every column the same spread and then takes ``PENALTY`` times the number of rows.
    """
    known = y.isfinite() & train
    if not known.any():
        raise ValueError("no labelled row on the training days")
    a, b = torch.zeros((len(x), len(x)), dtype=torch.float64, device=x.device), torch.zeros(len(x), dtype=torch.float64, device=x.device)
    for day in known.any(0).nonzero()[:, 0].tolist():
        part = x[:, known[:, day], day].double()
        a += part @ part.T
        b += part @ y[known[:, day], day].double()
    size = a.diagonal()
    weights = torch.linalg.solve(a + PENALTY * torch.diag(torch.where(size > 0, size, 1.0)), b)       # an empty column gets no weight
    return torch.einsum("f,fsd->sd", weights.to(x.dtype), x), weights


__all__ = ["Accepted", "BETA", "CONTROLS", "accept", "null_threshold", "ridge_scores"]
