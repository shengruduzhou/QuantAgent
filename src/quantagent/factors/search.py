"""Evolutionary search for formulas, and the same search on labels without information (ALPHA_C33 sections 4 and 5).

A formula is judged by its daily rank correlation with the labels beyond known controls (``judge.py``). Turning the
labels of a day round only turns the sign of that day's number, so one evaluation serves the real search and every
repetition of the null; the searches run side by side and share what they have computed.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from random import Random

import numpy as np

from quantagent.factors.formula import ACROSS, ARGUMENTS, ELEMENTWISE, OVER_TIME, WINDOWS, Formula, FormulaError, check, parse

FIRST_PART = 0.7                                 # of the window: decides the direction of a formula
NODE_PRICE, TURNOVER_PRICE = 0.05, 2.0
MIN_COVERAGE, MIN_STOCKS = 0.6, 300              # share with a value of those who could have one; stocks with one on every day
SIGN_BLOCK = 4                                   # neighbouring signal days of one sign in the null


@dataclass(frozen=True)
class Verdict:
    daily: np.ndarray                            # correlation on each signal day
    persistence: float                           # mean correlation of the ranks of neighbouring signal days
    coverage: float
    fewest: int                                  # stocks with a value on the poorest day


def fitness(daily: np.ndarray, nodes: np.ndarray, persistence: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """searches x formulas: t value in the direction of the window's first part, less the price of length and turnover.

    ``daily`` is formulas x days, ``signs`` searches x days: ones for the real labels, a random +-1 for the null.
    """
    days = daily.shape[1]
    head = int(FIRST_PART * days)
    mean, first = signs @ daily.T / days, signs[:, :head] @ daily[:, :head].T
    spread = np.sqrt(np.maximum((daily ** 2).sum(1) - days * mean ** 2, 1e-20) / (days - 1))
    return mean / spread * np.sqrt(days) * np.sign(first) - NODE_PRICE * nodes - TURNOVER_PRICE * (1 - persistence)


def random_signs(repetitions: int, days: int, seed: int) -> np.ndarray:
    blocks = np.random.default_rng(seed).choice([-1.0, 1.0], (repetitions, -(-days // SIGN_BLOCK)))
    return np.repeat(blocks, SIGN_BLOCK, axis=1)[:, :days]


class Breeder:
    """Random formulas and changed ones; only those the language allows are handed out."""

    def __init__(self, fields: Mapping[str, tuple[int, int]], seed: int, states: frozenset[str] = frozenset()):
        self.fields, self.names, self.random, self.states = fields, sorted(fields), Random(seed), states

    def fresh(self) -> Formula:
        return self._allowed(lambda: self._grow(self.random.choice((2, 3, 3, 4))))

    def child(self, one: Formula, other: Formula) -> Formula:
        """Part of ``other`` in the place of a part of ``one``, or ``one`` with a change."""
        if self.random.random() < 0.5:
            return self._allowed(lambda: self._replace(one, self._part(other)))
        return self._allowed(lambda: self._changed(one))

    def _allowed(self, make: Callable[[], Formula]) -> Formula:
        for _ in range(200):
            formula = make()
            try:
                check(formula, self.fields)
            except FormulaError:
                continue
            if formula.args and any(not node.args and node.op not in self.states for node in formula.nodes()):
                return formula                   # a state of the market alone cannot tell stocks apart
        return self.fresh()

    def _grow(self, depth: int) -> Formula:
        pick = self.random
        if depth == 0 or pick.random() < 0.15:
            return Formula(pick.choice(self.names))
        op = pick.choice(pick.choice((tuple(ELEMENTWISE), tuple(ACROSS), tuple(OVER_TIME), tuple(OVER_TIME))))
        return Formula(op, tuple(self._grow(depth - 1) for _ in range(ARGUMENTS[op])), pick.choice(WINDOWS) if op in OVER_TIME else 0)

    def _part(self, formula: Formula) -> Formula:
        return self.random.choice(list(formula.nodes()))

    def _replace(self, formula: Formula, new: Formula, at: int | None = None) -> Formula:
        """``formula`` with the node number ``at`` (in the order of ``nodes()``) replaced by ``new``."""
        at = self.random.randrange(sum(1 for _ in formula.nodes())) if at is None else at
        if at == 0:
            return new
        at, args = at - 1, []
        for argument in formula.args:
            size = sum(1 for _ in argument.nodes())
            args.append(self._replace(argument, new, at) if 0 <= at < size else argument)
            at -= size
        return Formula(formula.op, tuple(args), formula.window)

    def _changed(self, formula: Formula) -> Formula:
        pick, nodes = self.random, list(formula.nodes())
        at = pick.randrange(len(nodes))
        node, how = nodes[at], pick.random()
        if how < 0.25:
            new = self._grow(2)                                                      # another part
        elif how < 0.45:
            op = pick.choice(tuple(ACROSS) + tuple(o for o, n in OVER_TIME.items() if n == 1) + ("abs", "log", "sign"))
            new = Formula(op, (node,), pick.choice(WINDOWS) if op in OVER_TIME else 0)               # something around it
        elif how < 0.6 and node.args:
            return node if pick.random() < 0.5 else self._replace(formula, pick.choice(node.args), at)       # shorter
        elif not node.args:
            new = Formula(pick.choice(self.names))
        elif node.window and how < 0.85:
            new = Formula(node.op, node.args, pick.choice(WINDOWS))
        else:
            kin = [o for group in (ELEMENTWISE, ACROSS, OVER_TIME) if node.op in group for o in group if ARGUMENTS[o] == len(node.args)]
            new = Formula(pick.choice(kin), node.args, node.window)
        return self._replace(formula, new, at)


@dataclass
class Found:
    """One search: everything it has judged, in order, and who lives on."""
    seed: int
    signs: np.ndarray
    judged: dict[str, float] = field(default_factory=dict)
    alive: list[str] = field(default_factory=list)

    @cached_property
    def best(self) -> tuple[str, float]:
        name = max(self.judged, key=self.judged.__getitem__)
        return name, self.judged[name]


class Search:
    """Searches side by side. ``memory`` maps a formula's text to its verdict and may be kept for the next call."""

    def __init__(self, judge: Callable[[Formula], Verdict], fields: Mapping[str, tuple[int, int]], *, limit: int, population: int = 200,
                 brood: int = 200, tournament: int = 5, fresh: float = 0.1, alike: float = 0.9, states: frozenset[str] = frozenset(),
                 min_stocks: int = MIN_STOCKS):
        self.judge, self.fields, self.limit, self.states, self.min_stocks = judge, fields, limit, states, min_stocks
        self.population, self.brood, self.tournament, self.fresh, self.alike = population, brood, tournament, fresh, alike
        self.memory: dict[str, Verdict] = {}

    def run(self, seeds: Sequence[int], signs: np.ndarray, start: Sequence[str] = ()) -> list[Found]:
        """One search per seed and row of ``signs``; every search with the same seed begins with the same formulas."""
        searches = [Found(seed, row) for row in signs for seed in seeds]
        breeders = [Breeder(self.fields, search.seed, self.states) for search in searches]
        while any(len(s.judged) < self.limit for s in searches):
            broods = [self._brood(s, b, start) for s, b in zip(searches, breeders)]
            for text in dict.fromkeys(t for brood in broods for t in brood):
                if text not in self.memory:
                    self.memory[text] = self.judge(parse(text))
            for search, brood in zip(searches, broods):
                if brood:
                    self._select(search, brood)
        return searches

    def _brood(self, search: Found, breeder: Breeder, start: Sequence[str]) -> list[str]:
        room, brood, pick = min(self.brood if search.judged else self.population, self.limit - len(search.judged)), {}, breeder.random
        if not search.judged:
            brood = dict.fromkeys(list(start)[:room])
        while len(brood) < room:
            if not search.alive or pick.random() < self.fresh:
                formula = breeder.fresh()
            else:                                # ``alive`` is ordered, so the lowest place wins the tournament
                one, other = (parse(search.alive[min(pick.randrange(len(search.alive)) for _ in range(self.tournament))]) for _ in range(2))
                formula = breeder.child(one, other)
            if formula.text not in search.judged:
                brood[formula.text] = None
        return list(brood)

    def scores(self, texts: Sequence[str], signs: np.ndarray) -> np.ndarray:
        seen = [self.memory[t] for t in texts]
        out = fitness(np.stack([v.daily for v in seen]).astype(float), np.array([sum(1 for _ in parse(t).nodes()) for t in texts]),
                      np.array([v.persistence for v in seen]), signs)
        return np.where([v.coverage >= MIN_COVERAGE and v.fewest >= self.min_stocks for v in seen] & np.isfinite(out), out, -np.inf)

    def _select(self, search: Found, brood: list[str]) -> None:
        search.judged.update(zip(brood, self.scores(brood, search.signs[None])[0].tolist()))
        order = sorted({*search.alive, *brood}, key=lambda t: (-search.judged[t], t))
        daily = np.stack([self.memory[t].daily for t in order])
        unit = daily / np.maximum(np.linalg.norm(daily, axis=1, keepdims=True), 1e-12)
        kept: list[int] = []
        for i, text in enumerate(order):         # one of several formulas that are right and wrong on the same days
            if np.isfinite(search.judged[text]) and (not kept or np.abs(unit[kept] @ unit[i]).max() <= self.alike):
                kept.append(i)
                if len(kept) == self.population:
                    break
        search.alive = [order[i] for i in kept]


__all__ = ["Breeder", "Found", "Search", "Verdict", "fitness", "random_signs"]
