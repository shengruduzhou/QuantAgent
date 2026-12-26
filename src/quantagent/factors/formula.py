"""The formula language of the factor search (ALPHA_C33): text such as ``rank(ts_corr(close, volume, 20))``.

Operators look backward only, units must fit, and windows run over market sessions, not over a stock's own rows.
``formula_engine.py`` computes the values.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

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


__all__ = ["ACROSS", "ARGUMENTS", "COMMUTATIVE", "ELEMENTWISE", "Formula", "FormulaError", "MAX_NODES", "MAX_WINDOWS", "MONEY", "OVER_TIME",
           "PRICE", "PURE", "SHARES", "WINDOWS", "check", "parse", "units_of"]
