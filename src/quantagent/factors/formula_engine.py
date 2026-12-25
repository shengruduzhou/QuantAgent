"""Values of the formulas of ``formula.py``: stocks x sessions tensors, on the graphics card when there is one.

``factors/expr.py`` is the reference the tests compare with. A value is missing when any of its inputs is; ``expr.py``
instead takes a missing term for 0 and a missing factor for 1.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

import torch
from torch.nn.functional import pad

from quantagent.factors.formula import ACROSS, OVER_TIME, Formula

NAN = float("nan")


def average_rank(x: torch.Tensor) -> torch.Tensor:
    """Rank in (0, 1] down each column, ties at their average, missing values left out."""
    row = x.T.contiguous()
    known = ~row.isnan()
    filled = torch.where(known, row, torch.inf)
    ordered = filled.sort(-1).values
    low, high = torch.searchsorted(ordered, filled), torch.searchsorted(ordered, filled, right=True)
    return torch.where(known, (low + high + 1) / (2 * known.sum(-1, keepdim=True)), NAN).T


class Engine:
    """Values of formulas on the signal sessions ``first, first + every, ...``.

    ``fields`` are float32 tensors of stocks x sessions, or 1 x sessions for a state of the market; ``universe`` says
    who is compared with whom on a session, ``industry`` holds codes from 0, -1 when unknown.
    """

    def __init__(self, fields: Mapping[str, torch.Tensor], universe: torch.Tensor, industry: torch.Tensor, *, first: int, every: int,
                 cache_bytes: int = 8 << 30, window_cells: int = 1 << 28):
        self.fields, self.universe, self.industry = fields, universe, industry
        self.first, self.every, self.cache_bytes, self.window_cells = first, every, cache_bytes, window_cells
        self._cache: OrderedDict[tuple[str, bool], torch.Tensor] = OrderedDict()
        self._held = 0

    def at_signals(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.first::self.every]

    def forget(self) -> None:
        """Give back the memory of the values kept for later formulas."""
        self._cache.clear()
        self._held = 0

    def signals(self, formula: Formula) -> torch.Tensor:
        """Stocks x signals; missing outside the universe."""
        x = self._value(formula, False).expand(self.universe.shape[0], -1)
        return torch.where(self.at_signals(self.universe), x, NAN)

    def _pick(self, x: torch.Tensor, daily: bool) -> torch.Tensor:
        return x if daily else self.at_signals(x)

    def _value(self, f: Formula, daily: bool) -> torch.Tensor:
        if not f.args:
            return self._pick(self.fields[f.op], daily)
        key = (f.text, daily)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if f.op in OVER_TIME:                    # only what lies under a window is needed for every session
            x = self._over_time(f.op, f.window, [self._value(a, True) for a in f.args], daily)
        else:
            x = [self._value(a, daily) for a in f.args]
            x = self._across(f.op, x[0], daily) if f.op in ACROSS else _elementwise(f.op, *x)
        x = torch.where(x.isfinite(), x, NAN)
        self._cache[key] = x
        self._held += x.nbytes
        while self._held > self.cache_bytes and len(self._cache) > 1:
            self._held -= self._cache.popitem(last=False)[1].nbytes
        return x

    def _across(self, op: str, x: torch.Tensor, daily: bool) -> torch.Tensor:
        universe = self._pick(self.universe, daily)
        x = torch.where(universe, x.expand(universe.shape), NAN)
        if op == "rank":
            return average_rank(x)
        known = ~x.isnan()
        if op == "less_industry":
            code = self._pick(self.industry, daily)
            known &= code >= 0
            place, size = code.clamp(min=0).long(), int(self.industry.max()) + 1
            # the graphics card adds in any order; in double precision that does not show in the result
            total = torch.zeros(size, x.shape[1], device=x.device, dtype=torch.float64).scatter_add_(0, place, torch.where(known, x, 0.0).double())
            count = torch.zeros_like(total).scatter_add_(0, place, known.double())
            return torch.where(known, x - (total / count).float().gather(0, place), NAN)
        n = known.sum(0)
        mean = torch.where(known, x, 0.0).sum(0) / n
        spread = (torch.where(known, x - mean, 0.0).square().sum(0) / (n - 1)).sqrt()
        return (x - mean) / torch.where(spread > 1e-6 * mean.abs(), spread, NAN)

    def _over_time(self, op: str, w: int, xs: list[torch.Tensor], daily: bool) -> torch.Tensor:
        x = xs[0]
        if op in ("delay", "delta", "change"):
            old = pad(x, (w, 0), value=NAN)[:, :x.shape[1]]
            return self._pick(old if op == "delay" else x - old if op == "delta" else x / torch.where(old == 0, NAN, old) - 1, daily)
        if op == "since":                        # sessions since the last value other than zero, at most the window
            day = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
            last = torch.where(x.nan_to_num() != 0, day, -torch.inf).cummax(1).values
            return self._pick(torch.where(x.isnan(), NAN, (day - last).clamp(max=w)), daily)
        xs = [pad(v.expand(max(v.shape[0] for v in xs), -1), (w - 1, 0), value=NAN) for v in xs]
        lost = sum(v.isnan() for v in xs).cumsum(1, dtype=torch.int32)
        complete = self._pick((lost[:, w - 1:] - pad(lost, (1, 0))[:, :-w]) == 0, daily)
        xs = [v.nan_to_num() for v in xs]
        if op not in ("ts_max", "ts_min", "ts_rank"):
            return torch.where(complete, _from_sums(op, w, xs, 0 if daily else self.first, 1 if daily else self.every).float(), NAN)
        view = self._pick(xs[0].unfold(1, w, 1), daily)
        step = max(1, self.window_cells // (view.shape[1] * w))
        return torch.where(complete, torch.cat([_order(op, view[i:i + step]) for i in range(0, view.shape[0], step)]), NAN)


def _elementwise(op: str, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    if op == "div":
        return x / torch.where(y == 0, NAN, y)
    if op == "log":
        return torch.where(x > 0, x, NAN).log()
    if op == "sign":                             # torch gives 0 for a missing value
        return torch.where(x.isnan(), NAN, x.sign())
    return {"add": torch.add, "sub": torch.sub, "mul": torch.mul}[op](x, y) if y is not None else getattr(torch, op)(x)


def _order(op: str, x: torch.Tensor) -> torch.Tensor:
    """Largest, smallest, or the place of the last value, for each window along the last axis."""
    if op != "ts_rank":
        return x.amax(-1) if op == "ts_max" else x.amin(-1)
    w = x.shape[-1]
    return (w + 1 - (x - x[..., -1:]).sign_().sum(-1)) / (2 * w)       # ties at their average


def _sliding_sum(x: torch.Tensor, w: int, first: int, every: int) -> torch.Tensor:
    """Sums of ``w`` neighbours in double precision, beginning at ``first, first + every, ...``.

    They are put together from sums of 1, 2, 4, ... neighbours, or groups of ``every``. Nothing is subtracted, so a value
    that has left the window leaves no trace.
    """
    if w % every:
        return _sliding_sum(x, w, 0, 1)[:, first::every]
    piece = x[:, first:].double()
    if every > 1:
        piece, w = piece[:, :piece.shape[1] // every * every].unflatten(1, (-1, every)).sum(-1), w // every
    size, total, done = 1, 0.0, 0
    while True:
        if w & size:
            total = total + piece if not done else total[:, :piece.shape[1] - done] + piece[:, done:]
            done += size
        if done == w:
            return total
        piece = piece[:, :-size] + piece[:, size:]
        size *= 2


def _from_sums(op: str, w: int, xs: list[torch.Tensor], first: int, every: int) -> torch.Tensor:
    """Mean, sum, weighted mean, deviation, covariance or correlation of each window that ``_sliding_sum`` gives."""
    def added(z: torch.Tensor) -> torch.Tensor:
        return _sliding_sum(z, w, first, every)

    x, y = xs[0].double(), xs[-1].double()
    total = added(x)
    if op in ("ts_sum", "ts_mean"):
        return total if op == "ts_sum" else total / w
    if op == "ts_decay":                         # weights 1 to w, the last session the heaviest
        day = torch.arange(x.shape[1], device=x.device, dtype=torch.float64)
        return (added(x * day) - (day[first::every][:total.shape[1]] - 1) * total) / (w * (w + 1) / 2)

    def spread(z: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        squares = added(z.square()) - total.square() / w
        return torch.where(squares > w * (1e-6 * total / w).square(), squares, 0.0)      # a constant window has no spread

    if op == "ts_std":
        return (spread(x, total) / (w - 1)).sqrt()
    other = added(y)
    both = added(x * y) - total * other / w
    size = (spread(x, total) * spread(y, other)).sqrt()                # 0 when one of the two is constant: what is left is rounding noise
    if op == "ts_cov":
        return torch.where(size > 0, both, 0.0) / (w - 1)
    return torch.where(size > 0, both / size, NAN).clamp(-1, 1)


__all__ = ["Engine", "average_rank"]
