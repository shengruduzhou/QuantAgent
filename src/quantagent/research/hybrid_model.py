"""ALPHA_C37: from ranks to the scores of one test year: one target of three horizons, four learners, their simple mean, and the ablations (sections 5 and 8).

Ridge and trees are the functions of the first round, called and not copied. The first columns of every model are the first round's own (戊), so with these
alone and its two horizons the same lines give its scores again. What a step may read or write is decided in ``scripts/alpha_c37.py``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from zlib import crc32

import numpy as np
import torch

from quantagent.factors.fields import Fields
from quantagent.factors.formula import parse
from quantagent.factors.judge import centred_ranks
from quantagent.research import hybrid_nets as nets
from quantagent.research.alpha_second import LONG, SAME_AT_MOST, SAME_SHARE, WithItems, differences
from quantagent.research.alpha_steps import EVERY, Store, Window, formula_ranks, trees
from quantagent.research.alpha_study import ridge_scores
from quantagent.research.hybrid_inputs import COMPANY, FLOWS, INTRADAY, OWN, PUBLISHED, STATE_COLUMNS, Inputs

HORIZONS = (5, 20, LONG)
RIDGE, TREES, SMALL, GRU = LEARNERS = ("ridge", "trees", "small", "gru")
MAIN = "main"


@dataclass(frozen=True)
class Model:
    without: tuple[str, ...] = ()                # groups that are left out; flags and the age of the reports stay
    nets: bool = True


#: the main model and the five ablations of section 8
MODELS = {MAIN: Model(), "no_company": Model((COMPANY,)), "no_published": Model((PUBLISHED,)), "no_flows": Model((INTRADAY, FLOWS)), "no_own": Model((OWN,)), "no_nets": Model(nets=False)}


class Plain(WithItems):
    """The first round's store and, beside it, the 60-day label. Formulas see the first round's fields and nothing else."""

    def engine(self, first: int, last: int, every: int, device: str, names: Iterable[str] = ("close",)):
        return Store.engine(self, first, last, every, device, names)


def rank_target(labels: Sequence[torch.Tensor], among: torch.Tensor) -> torch.Tensor:
    """Mean of the centred ranks of the labels among the rows of ``among`` that have all of them; missing elsewhere."""
    for y in labels:
        among = among & y.isfinite()
    return torch.where(among, sum(centred_ranks(y, among)[0] for y in labels) / len(labels), float("nan"))


def own_features(store: Store, first: int, last: int, every: int, texts: Sequence[str], device: str) -> torch.Tensor:
    """戊: the library and the accepted formulas on the sessions ``first``, ``first + every``, ... ``last``, as the first round has them."""
    library = torch.tensor(store.library(np.arange(first, last + 1, every)), device=device)
    fields = {node.op for text in texts for node in parse(text).nodes() if not node.args} or {"close"}
    return torch.cat([library, formula_ranks(store.engine(first, last, every, device, fields), texts)])


class Known(Plain):
    """Control 3: the store as it was on the evening of session ``day``, on the same stocks. ``fields`` are built anew from the source files up to that day; a stock that came later is missing in them.

    ``ranks``: those of the library on that day, from values its builders made of cut inputs (``hybrid_sources.library_on``). The first round's own are never read here.
    ``beyond``, a seed: the sessions after the day are there as well, so that arrays can be as long as those of the study, and hold numbers drawn at random from the field's own.
    """

    def __init__(self, store: Plain, day: int, fields: Fields, ranks: np.ndarray | None = None, beyond: int | None = None):
        super().__init__(store.folder, store.more)
        if not fields.sessions.equals(store.sessions[:day + 1]):
            raise ValueError("the fields of the control do not end on its day")
        self.whole, self.sessions, self.symbols, self.ranks = store, fields.sessions if beyond is None else store.sessions, store.symbols, ranks
        self.day, self.beyond = day, beyond
        self.known, self.row = {**fields.values, "universe": fields.universe, "industry": fields.industry}, fields.symbols.get_indexer(store.symbols)
        if (store.symbols.get_indexer(fields.symbols) < 0).any():
            raise ValueError("the fields of the control have a stock that the store lacks")

    @property
    def windows(self) -> dict[int, Window]:
        """The plan of the study, which no data decide."""
        return self.whole.windows

    def library(self, days: np.ndarray) -> np.ndarray:
        if self.ranks is None or list(days) != [self.day] and (self.beyond is None or self.day not in days):
            raise ValueError("the library is known here on the day of the control alone")
        if self.beyond is None:
            return self.ranks
        out = np.random.default_rng([self.beyond, self.day]).random((*self.ranks.shape[:2], len(days)), dtype=np.float32) - np.float32(0.5)
        out[:, :, list(days).index(self.day)] = self.ranks[:, :, 0]
        return out

    def __getitem__(self, name: str) -> np.ndarray:
        x = self.known[name]                     # a name that is no field of that day, a label for one, is an error
        if len(x) > 1:
            gone = False if x.dtype == bool else -1 if name == "industry" else np.nan
            x = np.where((self.row >= 0)[:, None], x[np.maximum(self.row, 0)], np.asarray(gone, dtype=x.dtype))
        if self.beyond is None:
            return x
        return np.concatenate([x, _drawn_from(x, (len(x), len(self.sessions) - self.day - 1), np.random.default_rng([self.beyond, self.day, crc32(name.encode())]))], axis=1)


def _drawn_from(x: np.ndarray, shape: tuple[int, int], draw: np.random.Generator) -> np.ndarray:
    return x.ravel()[draw.integers(0, x.size, shape)]


def beside(window: Window, day: int) -> np.ndarray:
    """The sessions computed in one go with ``day``: its test year, or, for a day before the tests, as many from the first training day on. On the card the last bits of a formula
    depend on how many there are, so control 3 takes as many as the scores of the books were made from."""
    first, last = window.test
    days = np.arange(first, last + 1)
    days = days if first <= day <= last else days - first + window.first
    if day not in days:
        raise ValueError("the day of the control lies neither in the test year nor in the first year of training")
    return days


class Garbled(Plain):
    """Control 6: every label whose exit lies after ``cutoff`` is a random number."""

    def __init__(self, store: WithItems, cutoff: int, seed: int):
        super().__init__(store.folder, store.more)
        self.cutoff, self.seed = cutoff, seed

    def __getitem__(self, name: str) -> np.ndarray:
        x = super().__getitem__(name)
        if not (name[0] == "y" and name[1:].isdigit()):
            return x
        return np.where(super().__getitem__(f"exit{name[1:]}") > self.cutoff, np.random.default_rng(self.seed).normal(size=x.shape), x).astype(np.float32)


class Year:
    """The training window of one test year: its signals, the target, which rows each member of a net may see, and the inputs of every model.

    Labels count when all their exits lie at or before the cutoff; later sessions are in none of the arrays the learners are fitted with.
    """

    def __init__(self, store: Plain, year: int, texts: Sequence[str], inputs: Inputs | None, device: str = "cuda", horizons: tuple[int, ...] = HORIZONS):
        self.store, self.window, self.texts, self.inputs, self.device = store, store.windows[year], list(texts), inputs, device
        w = self.window
        days = np.arange(w.first, w.cutoff + 1, EVERY)
        exits = {h: np.array(store[f"exit{h}"][:, days]) for h in horizons}
        labels = [np.where(exits[h] <= w.cutoff, store[f"y{h}"][:, days], np.nan) for h in horizons]
        universe = np.array(store["universe"][:, days])
        labelled = (np.all([np.isfinite(y) for y in labels], axis=0) & universe).any(0)
        self.days = days[:int(np.flatnonzero(labelled)[-1]) + 1]                                     # the last ones have no label yet
        n = len(self.days)
        if not labelled[:n].all():
            raise ValueError("a training signal has no label at all")
        self.exits = {h: x[:, :n] for h, x in exits.items()}
        self.target = rank_target([torch.tensor(y[:, :n], dtype=torch.float32, device=device) for y in labels], torch.tensor(universe[:, :n], device=device))
        self.test_days = np.arange(w.test[0], w.test[1] + 1)

    @cached_property
    def names(self) -> list[str]:
        return list(self.inputs.place) if self.inputs else []

    def _beside(self, own: torch.Tensor, days: np.ndarray) -> torch.Tensor:
        """戊, then 甲 to 丁 with the flags, then 己."""
        if not self.inputs:
            return own
        universe = np.asarray(self.store["universe"][:, days])
        out, at = torch.empty((len(own) + len(self.names) + len(STATE_COLUMNS), *own.shape[1:]), dtype=own.dtype, device=self.device), len(own)
        out[:at] = own
        for n, name in enumerate(self.names):    # one at a time: a window of all of them takes 5 GB, and neither memory has room for it twice
            out[at + n] = torch.tensor(self.inputs.read(days, [name])[0], device=self.device)
        out[at + len(self.names):] = torch.tensor(self.inputs.states(days, universe), device=self.device)
        return out

    @cached_property
    def train(self) -> torch.Tensor:
        """Features x stocks x signals of the training window."""
        return self._beside(own_features(self.store, int(self.days[0]), int(self.days[-1]), EVERY, self.texts, self.device), self.days)

    @cached_property
    def test(self) -> torch.Tensor:
        return self.on(self.test_days)

    def on(self, days: np.ndarray) -> torch.Tensor:
        """The same features on consecutive ``days``, from data up to each."""
        return self._beside(own_features(self.store, int(days[0]), int(days[-1]), 1, self.texts, self.device), days)

    def columns(self, model: Model, states: bool) -> torch.Tensor:
        """Which of the features a learner of this model is given. The states of the market are for trees and nets only."""
        own = len(self.train) - len(self.names) - (len(STATE_COLUMNS) if self.inputs else 0)
        kept = set(self.inputs.without(*(g for g in model.without if g != OWN))) if self.inputs else set()
        take = [] if OWN in model.without else list(range(own))
        take += [own + n for n, name in enumerate(self.names) if name in kept]
        return torch.tensor(take + (list(range(own + len(self.names), len(self.train))) if states else []), device=self.device)


# -- the rows of the nets ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Rows:
    """Every labelled row of a window, and for each member the places of those it fits and those it stops on."""
    stock: torch.Tensor
    signal: torch.Tensor
    y: torch.Tensor                              # one line for each member
    sets: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    blocks: tuple[int, ...]


def rows_of(target: torch.Tensor, days: np.ndarray, exits: Mapping[int, np.ndarray], blocks: Sequence[int], garbled: int | None = None) -> Rows:
    """With ``garbled``, a seed, the labels that were cleared away for a member are random numbers in its line (control 6)."""
    stock, signal = target.isfinite().nonzero(as_tuple=True)
    own = nets.members(days, exits, target.isfinite().cpu().numpy(), blocks)
    masks = [tuple(torch.as_tensor(m, device=target.device)[stock, signal] for m in (one.fit, one.check)) for one in own]
    y = target[stock, signal].expand(len(own), -1)
    if garbled is not None:
        noise = torch.randn(y.shape, generator=torch.Generator().manual_seed(garbled)).to(y.device)
        y = torch.where(torch.stack([fit | check for fit, check in masks]), y, noise)
    return Rows(stock, signal, y, tuple(tuple(m.nonzero()[:, 0] for m in pair) for pair in masks), tuple(blocks))


def blind_to_late_labels(year: Year, seed: int, blocks: Sequence[int], features: bool = True) -> dict[str, int]:
    """Control 6 for one year and one net: everything its learners are handed, built once more from garbled labels, has the same bits.

    Returned is how many labels were garbled: those whose exit lies after the cutoff, and the rows cleared away for a member. Without any of either the control says nothing.
    """
    w, store = year.window, Garbled(year.store, year.window.cutoff, seed)
    other = Year(store, w.year, year.texts, year.inputs, year.device, tuple(year.exits))
    if not np.array_equal(year.days, other.days) or not torch.equal(year.target.isfinite(), other.target.isfinite()):
        raise ValueError(f"control 6: the labels after the cutoff of {w.year} decide which rows are fitted")
    differ = [] if torch.equal(year.target.nan_to_num(), other.target.nan_to_num()) else ["the target"]
    if features:
        for name in ("train", "test"):
            if not torch.equal(getattr(year, name), getattr(other, name)):
                differ.append(name)
            del other.__dict__[name]             # the card has no room for both windows twice
    else:
        differ += [name for name, x in bars(year.store, int(year.days[0]), int(year.test_days[-1]))[0].items() if not np.array_equal(x, bars(store, int(year.days[0]), int(year.test_days[-1]))[0][name], equal_nan=True)]
    own, again = (rows_of(one.target, one.days, one.exits, blocks, garbled) for one, garbled in ((year, None), (other, seed)))
    for m, block in enumerate(blocks):
        if not all(torch.equal(a, b) and torch.equal(own.y[m, a], again.y[m, b]) for a, b in zip(own.sets[m], again.sets[m])):
            differ.append(f"the rows of the member of block {block}")
    if differ:
        raise ValueError(f"control 6: with other labels after the cutoff of {w.year} the learners are handed something else: {differ}")
    days, late = np.arange(w.first, w.cutoff + 1, EVERY), 0
    for h in year.exits:
        a, b = (np.asarray(s[f"y{h}"][:, days]) for s in (year.store, store))
        late += int((np.isfinite(a) & (a != b)).sum())
    said = {"labels with an exit after the cutoff": late, "rows cleared away": int((own.y != again.y).sum())}
    if not all(said.values()):
        raise ValueError(f"control 6 garbled nothing in {w.year}: {said}")
    return said


# -- the learners -------------------------------------------------------------------------------------------

def ridge(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Weights of the first blend."""
    return ridge_scores(x, target, torch.ones(x.shape[2], dtype=torch.bool, device=x.device))[1]


def line(weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.einsum("f,fsd->sd", weights.to(x.dtype), x)


def forest(x: torch.Tensor, target: torch.Tensor, x_test: torch.Tensor) -> torch.Tensor:
    return torch.tensor(trees(x, target, x_test), device=x.device)


def small_net(x: torch.Tensor, rows: Rows, settings: nets.Settings) -> nets.Fitted:
    """``x``: features x stocks x signals."""
    flat = torch.empty((len(rows.stock), len(x)), device=x.device)
    for n, one in enumerate(x):                  # one feature at a time: the table is not in memory twice
        flat[:, n] = one[rows.stock, rows.signal]
    return nets.fit_small(flat, rows.y, rows.sets, rows.blocks, settings)


def gru(fields: Mapping[str, np.ndarray], days: np.ndarray, rows: Rows, device: str, settings: nets.GruSettings = nets.GruSettings()) -> nets.Fitted:
    """``fields``: the bars up to the last signal; ``days``: positions of the signals in them."""
    bars, day = nets.Bars(fields, device), torch.as_tensor(days, device=device)[rows.signal]
    found = [nets.fit_gru(bars, rows.stock, day, rows.y[m], rows.sets[m], block, settings) for m, block in enumerate(rows.blocks)]
    return nets.Fitted([state for state, _ in found], [story for _, story in found])


def bars(store: Store, first: int, last: int) -> tuple[dict[str, np.ndarray], int]:
    """The daily bars that the signals from ``first`` to ``last`` look at, and the session of the first bar."""
    start = first - nets.LOOK_BACK + 1
    return {name: np.array(store[name][:, start:last + 1]) for name in nets.BARS}, start


def _of(x: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
    return x if len(which) == len(x) else x[which]                                 # all of them: no second copy of several GB


def mean_rank(raw: Mapping[str, torch.Tensor], there: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """The centred rank of the day of each learner's output within the universe, and their simple mean; 0 outside."""
    lost = [name for name, x in raw.items() if not x[there].isfinite().all()]
    if lost:
        raise ValueError(f"a stock of the universe has no output of {lost}")
    ranks = {name: centred_ranks(x.float(), there)[0] for name, x in raw.items()}
    return ranks, sum(ranks.values()) / len(ranks)


# -- one test year --------------------------------------------------------------------------------------------

def gru_year(year: Year, blocks: Sequence[int], garbled: int | None = None, settings: nets.GruSettings = nets.GruSettings()) -> tuple[nets.Fitted, torch.Tensor]:
    """The GRU is the same in every model, so it is fitted once. Its raw output for every stock and session of the test year."""
    fields, start = bars(year.store, int(year.days[0]), int(year.days[-1]))
    fitted = gru(fields, year.days - start, rows_of(year.target, year.days, year.exits, blocks, garbled), year.device, settings)
    return fitted, gru_on(year.store, fitted, year.test_days, year.device, settings)


def gru_twice(year: Year, known: Mapping[str, np.ndarray], fitted: nets.Fitted, raw: torch.Tensor, day: int, settings: nets.GruSettings = nets.GruSettings()) -> int:
    """Control 3 for the GRU: the day alone, and the day within as many sessions as the stored ``raw`` was made from, every other number drawn at random.

    ``known``: the bars of the 60 sessions that end with ``day``, from the data of that day. Returned is on how many stocks the day alone gives other bits than the year; that decides nothing."""
    store, last, when = year.store, nets.LOOK_BACK - 1, year.store.sessions[day].date()
    if any(x.shape[1] != last + 1 for x in known.values()):
        raise ValueError("the bars of the control are not those of 60 sessions")
    alone = gru_on(store, fitted, np.array([day]), year.device, settings)
    if not torch.equal(alone, nets.score_gru(fitted, nets.Bars(known, year.device), [last], settings)):
        raise ValueError(f"control 3: from what was known on {when} the score of the GRU is another one")
    days, draw = beside(year.window, day), np.random.default_rng(day)
    at, (fields, start) = int(day - days[0]), bars(store, int(days[0]), int(days[-1]))
    stored = (raw if day in year.test_days else gru_on(store, fitted, days, year.device, settings))[:, at]
    for name, x in fields.items():
        x[:] = _drawn_from(x, x.shape, draw)
        x[:, day - start - last:day - start + 1] = known[name]
    if not torch.equal(stored, nets.score_gru(fitted, nets.Bars(fields, year.device), days - start, settings)[:, at]):
        raise ValueError(f"control 3: in arrays as long as the stored ones the score of the GRU on {when} is another one")
    return int((alone[:, 0] != stored).sum())


def gru_on(store: Store, fitted: nets.Fitted, days: np.ndarray, device: str, settings: nets.GruSettings = nets.GruSettings()) -> torch.Tensor:
    fields, start = bars(store, int(days[0]), int(days[-1]))
    return nets.score_gru(fitted, nets.Bars(fields, device), days - start, settings)


@dataclass(frozen=True)
class Twice:
    """Control 3 on one day: the features as they are stored and as they come out again from what was known then, features x stocks x 1, both computed for the day alone."""
    day: str
    stored: torch.Tensor
    again: torch.Tensor
    place: int | None = None                     # of the day in the test year; none where no book is scored on it
    together: torch.Tensor | None = None         # from what was known then as well, computed in arrays as long as the stored ones


def twice_on(year: Year, day: int, alone: torch.Tensor, together: torch.Tensor) -> tuple[Twice, dict]:
    """Control 3 for the inputs of one session. ``alone``: all of them, from what was known on its evening; ``together``: 戊 once more, computed with the other sessions of ``beside``.

    The latter have the very bits that the study reads, or nothing goes on. What the day alone gives instead is only told."""
    days, own, when = beside(year.window, day), len(together), str(year.store.sessions[day].date())
    at, within, stored = int(day - days[0]), day in year.test_days, year.on(np.array([day]))
    read = year.test[:, :, [at]] if within else torch.cat([own_features(year.store, int(days[0]), int(days[-1]), 1, year.texts, year.device)[:, :, [at]], stored[own:]])
    now = torch.cat([together, alone[own:]])
    if other := (read != now).any((1, 2)).nonzero()[:, 0].tolist():
        raise ValueError(f"control 3: in arrays as long as the stored ones these inputs of {when} are not what was known then: {other}")
    differ = (read != stored)
    return Twice(when, stored, alone, at if within else None, now), {"cells": int(differ.sum()), "inputs": int(differ.any((1, 2)).sum()), "largest": float((read - stored).abs().max())}


def _then_unknown(x: torch.Tensor, at: int) -> torch.Tensor:
    """``x`` with random numbers on every day after ``at``, in place."""
    draw, later = torch.Generator(x.device).manual_seed(at), x[..., at + 1:]
    later.random_(0, 2, generator=draw) if x.dtype == torch.bool else later.uniform_(-0.5, 0.5, generator=draw)
    return x


def _and_days(x: torch.Tensor, which: torch.Tensor, more: Sequence[torch.Tensor]) -> torch.Tensor:
    """The features ``which`` of ``x`` and, behind its days, of the single days ``more``."""
    if not more:
        return _of(x, which)
    out = torch.empty((len(which), x.shape[1], x.shape[2] + len(more)), dtype=x.dtype, device=x.device)
    for n, feature in enumerate(which.tolist()):                                   # one at a time: x is not in memory three times
        out[n] = torch.cat([x[feature], *(one[feature] for one in more)], dim=1)
    return out


def year_scores(year: Year, out_of_gru: torch.Tensor, settings: nets.Settings, blocks: Sequence[int], models: Mapping[str, Model] = MODELS, garbled: int | None = None,
                twice: Sequence[Twice] = ()) -> tuple[dict[str, np.ndarray], dict]:
    """The score of every model on every session of the test year, and the ranks of the main model's four learners as ``main_ridge`` and so on.

    ``twice``: days on which every fitted model of ``main`` is asked for both versions of the inputs, and every model for its score once more in an array of the whole year
    that ends, as far as anybody knew, with that day; other bits stop the study.
    """
    there = torch.tensor(np.asarray(year.store["universe"][:, year.test_days]), device=year.device)
    rows, out, story = rows_of(year.target, year.days, year.exits, blocks, garbled), {}, {}
    within, n = [t for t in twice if t.place is not None], len(year.test_days)
    every: list[dict[str, torch.Tensor]] = []                                      # what the learners say of the test year, and what they say once more for each day of ``within``
    of_main = every
    for name, model in models.items():
        plain, whole = year.columns(model, False), year.columns(model, True)
        if name == "no_nets" and MAIN in models:                                   # the same two learners on the same inputs
            every = [{k: raw[k] for k in (RIDGE, TREES)} for raw in of_main]
        else:
            weights = ridge(year.train[plain], year.target)
            asked = twice if name == MAIN else ()
            x, days = _of(year.train, whole), _and_days(year.test, whole, [*(v for t in asked for v in (t.stored, t.again)), *(t.together for t in within)])
            grown, test = forest(x, year.target, days), days[:, :, :n]
            every = [{RIDGE: line(weights, year.test[plain]), TREES: grown[:, :n]}]
            story[name] = {"features": len(plain)}
            if model.nets:
                fitted = small_net(x, rows, settings)
                every[0] |= {SMALL: nets.score_small(fitted, test), GRU: out_of_gru}
                story[name][SMALL] = fitted.story
            for k, t in enumerate(asked):
                both = [{RIDGE: line(weights, v[plain]), TREES: grown[:, [n + 2 * k + i]], SMALL: nets.score_small(fitted, v[whole])} for i, v in enumerate((t.stored, t.again))]
                if differ := [learner for learner, a in both[0].items() if not torch.equal(a, both[1][learner])]:
                    raise ValueError(f"control 3: from what was known on {t.day} the score is another one: {differ}")
                if t.place is not None:                                            # only told
                    story[name].setdefault("stocks with other bits when the day is computed alone", {})[t.day] = {learner: int((a[:, 0] != every[0][learner][:, t.place])[there[:, t.place]].sum()) for learner, a in both[0].items()}
            for k, t in enumerate(within):                                         # in the place of the features of the year, which the scores above were made from
                test[:, :, t.place] = t.together[whole, :, 0]
                _then_unknown(test, t.place)
                trees_ = grown[:, :n].clone()
                trees_[:, t.place] = grown[:, n + 2 * len(asked) + k]
                every.append({RIDGE: line(weights, test[:len(plain)].contiguous()), TREES: _then_unknown(trees_, t.place)})
                if model.nets:                                                     # of the GRU ``gru_twice`` has shown the day itself
                    every[-1] |= {SMALL: nets.score_small(fitted, test), GRU: _then_unknown(out_of_gru.clone(), t.place)}
            del x, days, test
        if name == MAIN:
            of_main = every
        (ranks, score), *again = (mean_rank(raw, _then_unknown(there.clone(), t.place) if t else there) for raw, t in zip(every, (None, *within)))
        for t, (own, mean) in zip(within, again):
            if differ := [what for what, a, b in (*((learner, ranks[learner], own[learner]) for learner in ranks), ("the mean", score, mean)) if not torch.equal(a[:, t.place], b[:, t.place])]:
                raise ValueError(f"control 3: in arrays of the whole year the score of {name} from what was known on {t.day} is another one: {differ}")
        out[name] = score.cpu().numpy()
        if name == MAIN:
            out |= {f"{MAIN}_{learner}": r.cpu().numpy() for learner, r in ranks.items()}
    return out, story


def as_the_first_round(store: Plain, year: int, texts: Sequence[str], before: Mapping[str, np.ndarray], device: str) -> dict:
    """Control 1: with 戊 alone and the 5- and 20-day target the ridge and the mean of ridge and trees are the ``before`` of the first round.

    The first round computed its inputs up to the last signal with a 5-day label, and the last of those have no target. That matters: on the card the last bits of
    a formula with ``zscore`` depend on how many sessions are computed together, stocks that are almost tied change places, and the trees split elsewhere.
    """
    own, theirs = (Year(store, year, texts, None, device, horizons) for horizons in ((5, 20), (5,)))
    train, there = theirs.train[:, :, :len(own.days)], torch.tensor(np.asarray(store["universe"][:, own.test_days]), device=device)
    ranks, score = mean_rank({RIDGE: line(ridge(train, own.target), own.test), TREES: forest(train, own.target, own.test)}, there)
    found = {RIDGE: differences(ranks[RIDGE].cpu().numpy(), before[RIDGE]), MAIN: differences(score.cpu().numpy(), before[MAIN])}
    if any(c["same"] < SAME_SHARE or not c["largest"] <= SAME_AT_MOST for c in found.values()):
        raise ValueError(f"control 1: with the first round's inputs the scores of {year} are not those of the first round: {found}")
    return found


__all__ = ["GRU", "Garbled", "HORIZONS", "Known", "LEARNERS", "MAIN", "MODELS", "Model", "Plain", "RIDGE", "Rows", "SMALL", "TREES", "Twice", "Year", "as_the_first_round", "bars", "beside", "blind_to_late_labels", "forest", "gru", "gru_on",
           "gru_twice", "gru_year", "line", "mean_rank", "own_features", "rank_target", "ridge", "rows_of", "small_net", "twice_on", "year_scores"]
