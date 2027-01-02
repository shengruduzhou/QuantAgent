"""The twenty formulas of the kept model as an evening computes them: fifth supplement in section 12 of ALPHA_C37, points (1) and (2).

Three of them lie on an edge: in exact arithmetic many stocks have the same value there, and the rounding of single precision, which is another one on another card, processor or number of rows, decides the sign or the order.
For two of them a number that can only be rounding counts as 0, for the third values that only rounding can tell apart count as equal. The other formulas, and everywhere the missing values, are as the engine gives them.
Every place of an evening that needs the formulas takes them from here: the inputs, their comparison, the scores, the scores of the whole year and a later fit. Only the proof that the kept model gives the study's
scores uses the study's own calculation (``hybrid_model.formula_ranks``).
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import numpy as np
import torch

from quantagent.factors.formula import parse
from quantagent.factors.formula_engine import Engine
from quantagent.factors.judge import centred_ranks
from quantagent.research import hybrid_model as model
from quantagent.research.alpha_steps import Store
from quantagent.research.hybrid_evening_tables import Refused

F1 = "add(add(on_margin_list, sign(zscore(less_industry(zscore(unusual_sold))))), sign(less_industry(sign(largest_fall))))"
F2 = "sign(add(mul(less_industry(since(largest_fall, 20)), market_up), zscore(less_industry(unusual_sold))))"
F3 = "sub(rank(since(on_margin_list, 60)), add(rank(unusual_day), zscore(since(largest_fall, 250))))"
#: smaller than this in size the outer zscore of F1 and the zscore of F2 are 0; neighbours of F3 in order of size that differ by less than the second are one group; the same of two scores with the third (point (3))
NOUGHT, CLOSE, SAME_SCORE = 5e-6, 1e-5, 1e-6
#: by the sha256 of a model's formulas in their order, which of them lie on the edge. Whoever registers another model finds that out for its formulas and writes it here; until then nothing is computed with it
TWENTY = "c1fcc780943c81104d3e7008c481507af83dc2030af697887a8b409c2b5ca3e3"
ON_THE_EDGE: dict[str, tuple[str, ...]] = {TWENTY: (F1, F2, F3)}


def digest(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def on_the_edge(texts: Sequence[str]) -> tuple[str, ...]:
    """Which of the formulas of a model get the rule; refused for a model of which nobody has said it."""
    if (own := ON_THE_EDGE.get(digest(texts))) is None:
        raise Refused(f"these {len(texts)} formulas are not the twenty of the model for which the fifth supplement gives its rule (2), and nobody has said which of them rounding decides: whoever registers the model finds that out first and adds them "
                      "to quantagent.research.hybrid_evening_formulas")
    return own


def _sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x.isnan(), x, x.sign())


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(((a == b) | (a.isnan() & b.isnan())).all())


def _all_alike(engine: Engine, x: torch.Tensor) -> torch.Tensor:
    """Whose industry has one single value of ``x`` on the day: there ``less_industry`` is 0, and what the engine gives instead is rounding."""
    code = engine.at_signals(engine.industry)
    known = ~x.isnan() & (code >= 0)
    place, size = code.clamp(min=0).long(), int(engine.industry.max().clamp(min=0)) + 1
    low = torch.full((size, x.shape[1]), torch.inf, device=x.device).scatter_reduce_(0, place, torch.where(known, x, torch.inf), "amin")
    high = torch.full((size, x.shape[1]), -torch.inf, device=x.device).scatter_reduce_(0, place, torch.where(known, x, -torch.inf), "amax")
    return known & (low == high).gather(0, place)


def _without_noise(engine: Engine, text: str, inner: str, whole: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """``text`` with its ``zscore(less_industry(inner))`` taken for 0 where it is smaller than ``NOUGHT``; ``whole`` puts the formula together around that number.
    Both conditions of the rule are asked each time: without the bound the parts are the engine's own formula bit for bit, and the bound takes no number that is one."""
    z = engine.signals(parse(f"zscore(less_industry({inner}))"))
    if not _same(whole(z), engine.signals(parse(text))):
        raise Refused(f"put together from its parts this formula has other bits than the engine gives for it: {text}")
    small = z.abs() < NOUGHT                                                                # False where missing
    lost = small & ~_all_alike(engine, engine.signals(parse(inner))) & (engine.signals(parse(f"less_industry({inner})")) != 0)
    if lost.any():
        raise Refused(f"{int(lost.sum())} values of zscore(less_industry({inner})) are smaller than {NOUGHT:g} and are no rounding, the smallest {float(z[lost].abs().min()):g}: rule (2) of the fifth supplement says that there are none, somebody must look at it")
    return whole(torch.where(small, 0.0, z))


def _f1(engine: Engine) -> torch.Tensor:
    return _without_noise(engine, F1, "zscore(unusual_sold)", lambda z: engine.signals(parse("on_margin_list")) + _sign(z) + engine.signals(parse("sign(less_industry(sign(largest_fall)))")))


def _f2(engine: Engine) -> torch.Tensor:
    return _without_noise(engine, F2, "unusual_sold", lambda z: _sign(engine.signals(parse("mul(less_industry(since(largest_fall, 20)), market_up)")) + z))


def together(x: torch.Tensor, closer: float) -> torch.Tensor:
    """Down each column: neighbours in order of size that differ by less than ``closer`` are one group, and each of a group gets its smallest value. Missing stays missing."""
    row = x.T.contiguous()
    ordered, place = torch.where(row.isnan(), torch.inf, row).sort(-1)
    gap = ordered[:, 1:].double() - ordered[:, :-1].double()                                 # inf less inf is missing and no beginning
    begins = torch.cat([torch.ones_like(ordered[:, :1], dtype=torch.bool), gap >= closer], 1)
    first = torch.where(begins, torch.arange(row.shape[1], device=x.device), 0).cummax(1).values
    return torch.where(row.isnan(), torch.nan, torch.empty_like(row).scatter_(1, place, ordered.gather(1, first))).T


def values(engine: Engine, texts: Sequence[str]) -> torch.Tensor:
    """Formulas x stocks x signals, missing outside the universe. The value of F3 is the engine's: the rule is about its rank."""
    own = on_the_edge(texts)
    made = {F1: _f1, F2: _f2}
    out = [made[text](engine) if text in own and text in made else engine.signals(parse(text)) for text in texts]
    return torch.stack(out) if out else torch.zeros((0, *engine.at_signals(engine.universe).shape), device=engine.universe.device)


def ranks(engine: Engine, texts: Sequence[str]) -> torch.Tensor:
    """What the model is given, in the place of ``hybrid_model.formula_ranks``: the centred ranks within the universe of the day, 0 where missing."""
    own, universe = on_the_edge(texts), engine.at_signals(engine.universe)
    out = [centred_ranks(together(x, CLOSE) if text == F3 and text in own else x, universe)[0] for text, x in zip(texts, values(engine, texts), strict=True)]
    return torch.stack(out) if out else torch.zeros((0, *universe.shape), device=universe.device)


@contextmanager
def in_the_model() -> Iterator[None]:
    """As long as this lasts ``hybrid_model`` takes the formulas from here, in a fit as in its scores: the year's array of the evenings, and a later fit (point (5))."""
    was = model.formula_ranks
    model.formula_ranks = ranks
    try:
        yield
    finally:
        model.formula_ranks = was


def own_features(store: Store, first: int, last: int, every: int, texts: Sequence[str], device: str) -> torch.Tensor:
    """``hybrid_model.own_features``: the ranks of the library, and behind them these."""
    with in_the_model():
        return model.own_features(store, first, last, every, texts, device)


# -- the places of two sets of scores (point (3)) --------------------------------------------------------------

def places(score: np.ndarray) -> np.ndarray:
    """The place of each stock of one day, the highest score first; neighbours that differ by less than ``SAME_SCORE`` share the first place of their group."""
    x = together(torch.tensor(np.asarray(score, dtype=np.float64))[:, None], SAME_SCORE)[:, 0].numpy()
    return 1 + np.searchsorted(np.sort(-x), -x)


def moved(mine: np.ndarray, theirs: np.ndarray) -> dict[str, int]:
    """How many stocks of a day have another place in two sets of scores, and how far apart the two places are at most."""
    far = np.abs(places(mine) - places(theirs))
    return {"stocks": len(far), "stocks on another place": int((far > 0).sum()), "furthest move in places": int(far.max(initial=0))}


__all__ = ["CLOSE", "F1", "F2", "F3", "NOUGHT", "ON_THE_EDGE", "SAME_SCORE", "TWENTY", "digest", "in_the_model", "moved", "on_the_edge", "own_features", "places", "ranks", "together", "values"]
