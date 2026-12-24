"""Formula engine of the factor search (ALPHA_C33): stocks x sessions tensors, on the graphics card when there is one.

A formula is text such as ``rank(ts_corr(close, volume, 20))``. Operators look backward only, units must fit, and
windows run over market sessions, not over a stock's own rows. ``factors/expr.py`` is the reference the tests
compare with. A value is missing when any of its inputs is; ``expr.py`` instead takes a missing term for 0 and a
missing factor for 1.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

import torch
from torch.nn.functional import pad

NAN = float("nan")
WINDOWS = (5, 10, 20, 40, 60, 120, 250)
MAX_NODES, MAX_WINDOWS = 12, 3

# exponents of CNY and of adjusted shares. An adjusted price depends on the stock's dividend history: as a level it
# may be compared with the stock's own past, never with another stock.
PURE, PRICE, SHARES, MONEY = (0, 0), (1, -1), (0, 1), (1, 0)
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
ELEMENTWISE = {"add": 2, "sub": 2, "mul": 2, "div": 2, "abs": 1, "sign": 1, "log": 1}
ACROSS = {"rank": 1, "zscore": 1, "less_industry": 1}
OVER_TIME = {**dict.fromkeys(("ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min", "ts_rank", "ts_decay", "delay", "delta",
                              "change", "since"), 1), "ts_corr": 2, "ts_cov": 2}
ARGUMENTS = ELEMENTWISE | ACROSS | OVER_TIME
COMMUTATIVE = ("add", "mul", "ts_corr", "ts_cov")


class FormulaError(ValueError):
    """The text is no formula of this language, or its units do not fit."""


@dataclass(frozen=True)
class Formula:
    op: str                                     # an operator; without arguments the name of a field
    args: tuple["Formula", ...] = ()
    window: int = 0

    def __post_init__(self) -> None:
        if self.op in COMMUTATIVE:
            object.__setattr__(self, "args", tuple(sorted(self.args, key=lambda a: a.text)))

    @cached_property
    def text(self) -> str:
        inside = [a.text for a in self.args] + [str(self.window)] * bool(self.window)
        return f"{self.op}({', '.join(inside)})" if self.args else self.op

    def nodes(self) -> Iterator["Formula"]:
        yield self
        for argument in self.args:
            yield from argument.nodes()


def parse(text: str) -> Formula:
    """Read a formula; ``+ - * /`` may stand for their operators. Nothing is ever executed."""
    def read(node: ast.AST) -> Formula:
        if isinstance(node, ast.Name):
            return Formula(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return Formula(_BINARY[type(node.op)], (read(node.left), read(node.right)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ARGUMENTS and not node.keywords:
            op, given, window = node.func.id, list(node.args), 0
            if op in OVER_TIME and given and isinstance(given[-1], ast.Constant) and type(given[-1].value) is int:
                window = given.pop().value
            if len(given) == ARGUMENTS[op] and (window > 0) == (op in OVER_TIME):
                return Formula(op, tuple(read(a) for a in given), window)
        raise FormulaError(f"not a formula: {text}")
    try:
        return read(ast.parse(text, mode="eval").body)
    except (SyntaxError, RecursionError) as error:
        raise FormulaError(f"not a formula: {text}") from error


def units_of(formula: Formula, fields: Mapping[str, tuple[int, int]]) -> tuple[int, int]:
    """Units of the value; raises where they do not fit."""
    if not formula.args:
        if formula.op not in fields:
            raise FormulaError(f"unknown field {formula.op}")
        return fields[formula.op]
    of = [units_of(a, fields) for a in formula.args]
    one, other, op = of[0], of[-1], formula.op
    if op in ("add", "sub") and one != other:
        raise FormulaError(f"{formula.text}: the units differ")
    if op in ("rank", "zscore", "less_industry", "log") and one[1]:
        raise FormulaError(f"{formula.text}: a level per share says nothing beside another stock's")
    if op in ("mul", "ts_cov"):
        out = (one[0] + other[0], one[1] + other[1])
    elif op == "div":
        out = (one[0] - other[0], one[1] - other[1])
    else:
        out = PURE if op in ("rank", "zscore", "log", "sign", "ts_rank", "change", "since", "ts_corr") else one
    if max(map(abs, out)) > 2:
        raise FormulaError(f"{formula.text}: units {out}")
    return out


def check(formula: Formula, fields: Mapping[str, tuple[int, int]]) -> None:
    """The limits of the search: units that cancel, few nodes, few windows, windows of the list."""
    if units_of(formula, fields) != PURE:
        raise FormulaError(f"{formula.text}: the units do not cancel")
    nodes = list(formula.nodes())
    timed = [n.window for n in nodes if n.window]
    if len(nodes) > MAX_NODES or len(timed) > MAX_WINDOWS or not set(timed) <= set(WINDOWS):
        raise FormulaError(f"{formula.text}: too long, too many windows, or a window outside {WINDOWS}")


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

    def signals(self, formula: Formula) -> torch.Tensor:
        """Stocks x signals; missing outside the universe."""
        x = self._value(formula, False).expand(self.universe.shape[0], -1)
        return torch.where(self._pick(self.universe, False), x, NAN)

    def _pick(self, x: torch.Tensor, daily: bool) -> torch.Tensor:
        return x if daily else x[:, self.first::self.every]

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
            total = torch.zeros(size, x.shape[1], device=x.device).scatter_add_(0, place, torch.where(known, x, 0.0))
            count = torch.zeros_like(total).scatter_add_(0, place, known.float())
            return torch.where(known, x - (total / count).gather(0, place), NAN)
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
        views = [self._pick(v.nan_to_num().unfold(1, w, 1), daily) for v in xs]
        step = max(1, self.window_cells // (views[0].shape[1] * w))
        parts = [_reduce(op, *(v[i:i + step] for v in views)) for i in range(0, views[0].shape[0], step)]
        return torch.where(complete, torch.cat(parts), NAN)


def _elementwise(op: str, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    if op == "div":
        return x / torch.where(y == 0, NAN, y)
    if op == "log":
        return torch.where(x > 0, x, NAN).log()
    if op == "sign":                             # torch gives 0 for a missing value
        return torch.where(x.isnan(), NAN, x.sign())
    return {"add": torch.add, "sub": torch.sub, "mul": torch.mul}[op](x, y) if y is not None else getattr(torch, op)(x)


def _reduce(op: str, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
    """One number for each window along the last axis."""
    w = x.shape[-1]
    if op == "ts_max" or op == "ts_min":
        return x.amax(-1) if op == "ts_max" else x.amin(-1)
    if op == "ts_rank":
        last = x[..., -1:]
        return ((x < last).sum(-1) + ((x == last).sum(-1) + 1) / 2) / w
    if op == "ts_decay":
        weight = torch.arange(1, w + 1, device=x.device, dtype=x.dtype)
        return (x * (weight / weight.sum())).sum(-1)
    total = x.sum(-1)
    if op in ("ts_sum", "ts_mean"):
        return total if op == "ts_sum" else total / w
    mean = total / w
    dx = x - mean[..., None]
    spread = dx.square().sum(-1)
    spread = torch.where(spread > w * (1e-6 * mean).square(), spread, 0.0)        # a constant window has no spread
    if op == "ts_std":
        return (spread / (w - 1)).sqrt()
    mean = y.sum(-1) / w
    dy = y - mean[..., None]
    both = (dx * dy).sum(-1)
    if op == "ts_cov":
        return both / (w - 1)
    other = dy.square().sum(-1)
    other = torch.where(other > w * (1e-6 * mean).square(), other, 0.0)
    return (both / (spread * other).sqrt()).clamp(-1, 1)


__all__ = ["ACROSS", "ARGUMENTS", "COMMUTATIVE", "ELEMENTWISE", "MAX_NODES", "MAX_WINDOWS", "MONEY", "OVER_TIME", "PRICE", "PURE", "SHARES", "WINDOWS",
           "Engine", "Formula", "FormulaError", "average_rank", "check", "parse", "units_of"]
