"""The hybrid model of ALPHA_C37 on one evening: a fitted model that is kept, the inputs of one day from what was known at 22:00 of it, and its scores with what each group of inputs gives.

The registered functions of ``hybrid_model``, ``hybrid_nets``, ``hybrid_inputs`` and ``hybrid_sources`` are called and none is changed; what they throw away, the fitted trees for one, is
taken where it is made (``taking``). No label, return or net value is read here but those that the registered fit itself reads. ``scripts/hybrid_evening.py`` has the commands.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from quantagent.factors import fields
from quantagent.factors.company_items import members_known
from quantagent.factors.fields import STATES, UNITS, Fields
from quantagent.factors.formula import parse
from quantagent.factors.formula_engine import Engine
from quantagent.factors.library import library_ranks
from quantagent.research import alpha_books as books
from quantagent.research import hybrid_evening_formulas as formulas
from quantagent.research import hybrid_evening_rules as rules
from quantagent.research import hybrid_inputs as inputs
from quantagent.research import hybrid_model as model
from quantagent.research import hybrid_nets as nets
from quantagent.research import hybrid_sources as files
from quantagent.research.alpha_steps import FIRST_DAY, TEST_YEARS, TRAINING_FROM, Store, Window
from quantagent.research.alpha_study import BETA
from quantagent.research.hybrid_evening_tables import EVENT_FIELDS, Incomplete, Raw, Refused, may_read

GROUPS = (inputs.COMPANY, inputs.PUBLISHED, inputs.INTRADAY, inputs.FLOWS, inputs.OWN, inputs.MARKET, inputs.FLAGS)
PATH, SAME = "the price path of sixty days", "the same for every stock"
MEANING = {
    "score": "the simple mean of the four ranks; what the model orders the stocks by",
    "rank of a learner": "the place of its output among the stocks of the universe on that day, (rank - 0.5) / n - 0.5: from -0.5, the lowest, to 0.5",
    "ridge": "exact: weight times input, summed over the group; the groups add up to the output of the ridge",
    "trees": f"LightGBM's own pred_contrib (SHAP values of the trees), summed over the group; with \"{SAME}\" the groups add up to the output of the trees",
    "small": "the output of the small nets less their output when every input of the group is 0; the groups need not add up to anything. For a number of a company or a price 0 is the middle, and what the model is given for a "
             f"missing value; for {inputs.FLAGS} (who lacks a value) and {inputs.MARKET} (states of the market) 0 is the middle only: it does not mean that nothing is known",
    "gru": "the output of the GRU less its output for a path of which nothing is known",
    "together": "each learner has its own unit, and the score is made from ranks, not from these outputs: the contributions must not be added across learners",
}


def digest(names: Sequence[str]) -> str:
    """Of the columns in their order."""
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


# -- the inputs as they were on the evening ---------------------------------------------------------------

def fields_on(raw: Raw, day: pd.Timestamp) -> Fields:
    """``hybrid_sources.fields_until`` with tables that may go on in other files: the first round's fields, built by its own function from the rows that were public on the evening.
    An industry that ended stays in force until the next one is known, as in the whole table that the study read (``members_known``). Where the source of an event table has not answered for a
    session, its fields are missing there and not 0."""
    evening, whole = day + fields.DECISION, raw.membership
    membership = members_known(whole, day, raw.sessions)
    flows = {name: raw.known(name, day) for name in (*files.FLOWS, "intraday")}
    out = fields.build(raw.panel(FIRST_DAY, day, fields.PANEL_COLUMNS), raw.shares(day), membership, raw.listed[raw.listed <= evening], raw.sessions[raw.sessions <= day], flows)
    if out.sessions[-1] != day:
        raise ValueError(f"the panels have no row on {day.date()}")
    code = np.append(names_of(whole).get_indexer(names_of(membership)), -1)
    silent = {name: where for table, where in raw.without_answer(out.sessions).items() if where.any() for name in EVENT_FIELDS[table]}
    return replace(out, industry=code[out.industry].astype(out.industry.dtype), values={name: np.where(silent[name], np.float32(np.nan), x) if name in silent else x for name, x in out.values.items()})


def sources_on(raw: Raw, whole: inputs.Sources, day: pd.Timestamp) -> inputs.Sources:
    """丁 as it was on the evening. ``whole``: what the registered program reads, which ends with the study."""
    if day > raw.end and (whole.notices is not None or whole.news is not None):
        raise Refused("the notices and the evening news do not go on in other files yet")
    known = files.sources_until(replace(whole, listed=raw.listed), min(day, raw.end))
    if whole.holders is None or day <= raw.end:
        return known
    return replace(known, listed=raw.listed[raw.listed <= day + fields.DECISION], holders=pd.concat([known.holders, *raw.later("holder_counts", day, files.HOLDERS)], ignore_index=True))


def names_of(membership: pd.DataFrame) -> pd.Index:
    """The industries in the order of their codes in ``Fields.industry``."""
    return pd.Index(sorted(membership["industry"].astype(str).unique()))


# -- what the model is given on an evening ---------------------------------------------------------------

@dataclass(frozen=True)
class Wanted:
    """What a fitted model reads, in its order: the factors of the library, the formulas, the columns of 甲 to 丁 with their flags as ``hybrid_inputs.build`` said them, and the states."""
    library: tuple[str, ...]
    texts: tuple[str, ...]
    columns: tuple[Mapping, ...]

    @property
    def names(self) -> list[str]:
        return [*self.library, *self.texts, *(c["name"] for c in self.columns), *inputs.STATE_COLUMNS]

    @property
    def groups(self) -> list[str]:
        return [inputs.OWN] * (len(self.library) + len(self.texts)) + [c["group"] for c in self.columns] + [inputs.MARKET] * len(inputs.STATE_COLUMNS)


def evening_store(known: Fields, ranks: np.ndarray | None) -> model.Known:
    """The store as it was on the evening, which ends with the day and has the stocks of that day and no others. A formula looks back as far as in the study."""
    first = int(known.sessions.searchsorted(TRAINING_FROM))
    plan = {TEST_YEARS[0]: Window(TEST_YEARS[0], len(known.sessions) - 1, first, (first, len(known.sessions) - 1))}      # of a plan an evening needs the first training day alone
    whole = SimpleNamespace(folder=None, more=None, sessions=known.sessions, symbols=known.symbols, windows=plan)
    return model.Known(whole, len(known.sessions) - 1, known, ranks)


def columns_on(store: Store, tables: inputs.Tables, sources: inputs.Sources, switches: Mapping[str, bool], columns: Sequence[Mapping]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``hybrid_inputs.as_known_on`` for a day that nobody has stored: the places of every column on the last session of ``store``, as they are packed; the values behind them; the states; and for
    each flag that stands for several columns which stocks lack only some of them, columns x stocks. By rule 3 of section 12 such a stock lacks them all: it has no place in any of them, and the flag is 1."""
    day = len(store.sessions) - 1
    universe, exchange = np.asarray(store["universe"][:, day:]), store.symbols.str[-2:].to_numpy()
    wanted, now, values, torn = {c["name"] for c in columns}, {}, {}, np.zeros((len(columns), len(store.symbols)), dtype=bool)
    together, given = {name for c in columns if len(c.get("of", ())) > 1 for name in c["of"]}, {}
    for column, x, group in inputs.every_value(store, tables, sources, switches, day, day):
        if column.name in wanted:
            now[column.name], values[column.name] = inputs.placed(column, x, group, universe, exchange), np.asarray(x, dtype=np.float32)
            if column.name in together:
                given[column.name] = column, x, group
    if absent := [name for c in columns for name in c.get("of", [c["name"]]) if name not in now]:
        raise ValueError(f"nobody computes these columns of the model: {absent}")
    for n, column in enumerate(columns):
        if column["group"] == inputs.FLAGS:
            each = np.stack([(now[name] == inputs.MISSING) & universe for name in column["of"]])
            lost = each.any(0)
            if (only_some := lost & ~each.all(0)).any():
                torn[n] = only_some[:, 0]
                for one, x, group in (given[name] for name in column["of"]):
                    now[one.name] = inputs.placed(one, np.where(lost, np.nan, x), group, universe, exchange)
            now[column["name"]], values[column["name"]] = inputs.packed(inputs.places(lost, universe)), lost.astype(np.float32)
    states = np.stack([inputs.terciles(store[name][0])[-1:] for name in sorted(STATES)])
    if not np.isfinite(states).all():
        raise Incomplete("a state of the market cannot be computed, and without all of them no evening is scored (rule 3)")
    return *(np.stack([of[c["name"]][:, 0] for c in columns]) for of in (now, values)), np.where(universe.T, states, 0).astype(np.float32), torn


def day_of(known: Fields, library: Path, tables: inputs.Tables, sources: inputs.Sources, switches: Mapping[str, bool], wanted: Wanted, device: str = "cpu", may_stay: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """Everything the model is given on the evening with which ``known`` ends, by stock. ``library``: a file with the values of its factors on that day; ``may_stay``: the stocks that stay on a list although they are not scored."""
    universe, at = known.universe[:, -1:], len(known.sessions) - 1
    names = {library: list(wanted.library)}
    ranks = library_ranks(names, known.symbols, known.sessions[-1:], universe)
    store = evening_store(known, ranks)
    own = formulas.own_features(store, at, at, 1, list(wanted.texts), device).cpu().numpy()[:, :, 0]
    places, values, states, torn = columns_on(store, tables, sources, switches, wanted.columns)
    bars = model.bars(store, at, at)[0]
    return {"symbols": known.symbols.to_numpy(dtype=str), "names": np.array(wanted.names, dtype=str), "universe": universe[:, 0], "industry": known.industry[:, -1], "own": own,
            "library_values": files.grid_on(names, known.symbols, known.sessions[-1]), "places": places, "values": values, "states": states,
            "bars": np.stack([bars[name] for name in nets.BARS]).astype(np.float32), "fields": np.stack([np.broadcast_to(store[name][:, -1], len(universe)) for name in UNITS]).astype(np.float32),
            "universe_before": known.universe[:, -1 - rules.EARLIER] if known.universe.shape[1] > rules.EARLIER else np.zeros(len(universe), dtype=bool),
            **about_the_evening(known, store, wanted, device), **for_the_list(store, device, known.symbols.isin(may_stay)), "torn": torn}


def about_the_evening(known: Fields, store: Store, wanted: Wanted, device: str) -> dict[str, np.ndarray]:
    """What rule 3 asks beside the inputs themselves: which formulas have a value, who is a margin stock, which of the last sessions have minute bars.
    ``margin_list``, the last list of the sessions before, is the denominator of the coverage in ``seen`` and is read nowhere else: the columns and flags of the model come from ``known``, where an exchange
    without a list has no value (fourth supplement, point (5))."""
    at, back = len(known.sessions) - 1, rules.LIST_BACK + 1
    values, taken = (of(store.engine(at, at, 1, device, leaves(wanted.texts)), wanted.texts)[:, :, 0].cpu().numpy() for of in (formulas.values, formulas.taken_for_0))
    return {"formula_values": values, "taken_for_0": taken, "margin_list": rules.last_list(known.values["on_margin_list"][:, -back:])[:, -1],
            "minutes": minutes_there(known)}


def minutes_there(known: Fields) -> np.ndarray:
    """Point (4) of the second supplement, for each of the last ``MINUTE_SESSIONS`` sessions: whether there are minute bars of 98% of the stocks that traded, in Shanghai and in Shenzhen; with fewer the session has none."""
    traded, have = (known.values[name][:, -rules.MINUTE_SESSIONS:] for name in ("amount", "twap"))
    traded, exchange, out = traded > 0, known.symbols.str[-2:].to_numpy(), []
    for of in ("SH", "SZ"):
        mine = traded[exchange == of]
        out.append(rules.part_of((mine & ~np.isfinite(have[exchange == of])).sum(0), np.maximum(mine.sum(0), 1)) <= rules.part_of(1 - rules.MINUTES_OF, 1))
    return np.logical_and.reduce(out) & traded.any(0)


def for_the_list(store: Store, device: str, stay: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """What the registered programme asks beside the scores: the benchmark's stocks (``alpha_books.eligible``), the beta of ``alpha_books.betas`` and the market value, on the last session.
    ``stay``: who stays on a list without a score; such a stock has a beta too, which the programme needs of it and which is missing for every other stock outside the universe."""
    at = len(store.sessions) - 1
    there = np.zeros(len(store.symbols), dtype=bool)
    there[books.eligible(store, at)] = True
    stay = np.zeros(len(there), dtype=bool) if stay is None else stay & ~np.asarray(store["universe"][:, at])
    beta = store.engine(at, at, 1, device, ("ret1", "market_ret1")).signals(parse(BETA)).cpu().numpy()[:, 0]
    if stay.any():
        every = store.engine(at, at, 1, device, ("ret1", "market_ret1"))
        every.universe = every.universe | True                                            # beta looks at a stock and the market alone; the universe only says of whom it is told
        beta = np.where(stay, every.signals(parse(BETA)).cpu().numpy()[:, 0], beta)
    return {"eligible": there, "may_stay": stay, "beta": beta, "market_cap": np.asarray(store["market_cap"][:, at])}


def leaves(texts: Sequence[str]) -> set[str]:
    """The fields that some formulas read."""
    return {node.op for text in texts for node in parse(text).nodes() if not node.args} or {"close"}


def formula_values(engine: Engine, texts: Sequence[str]) -> np.ndarray:
    """Formulas x stocks x signals. Their ranks do not tell a missing value from the middle."""
    return np.stack([engine.signals(parse(text)).cpu().numpy() for text in texts]) if texts else np.zeros((0, *engine.at_signals(engine.universe).shape), dtype=np.float32)


def of_the_holders_trades(wanted: Wanted) -> list[str]:
    """The columns that rest on the trades of large shareholders: those of 丁 and the formulas that read them."""
    return [*(c["name"] for c in wanted.columns if c["name"].startswith("holders_trades_")), *(text for text in wanted.texts if "holders_change" in leaves([text]))]


def changed_since(day: Mapping[str, np.ndarray], known: Fields, sources: inputs.Sources, switches: Mapping[str, bool], wanted: Wanted, device: str = "cpu") -> dict[str, int]:
    """Rule (10) of the supplement: of each column on the trades of large shareholders the stocks that have another value when the evening ``day`` is computed again from what ``known`` has of it now."""
    names, store, at = of_the_holders_trades(wanted), evening_store(known, None), len(known.sessions) - 1
    now = {column.name: np.asarray(x, dtype=np.float32)[:, 0] for column, x, _ in inputs.own_values(store, sources, switches, at, at) if column.name in names}
    if texts := [name for name in names if name in wanted.texts]:
        now |= dict(zip(texts, formula_values(store.engine(at, at, 1, device, leaves(texts)), texts)[:, :, 0]))
    own = [c["name"] for c in wanted.columns]
    was = {name: day["formula_values"][wanted.texts.index(name)] if name in texts else day["values"][own.index(name)] for name in names}
    place = pd.Index(day["symbols"]).get_indexer(known.symbols)
    if (place < 0).any() or len(place) != len(day["symbols"]):
        raise ValueError("other stocks than on that evening")
    return {name: int((~((was[name][place] == now[name]) | (np.isnan(was[name][place]) & np.isnan(now[name])))).sum()) for name in names}


def listed_only() -> set[str]:
    """The columns that only a margin stock can have, as the registered count of coverage has it."""
    return {name for name, column in inputs.columns(dict.fromkeys(inputs.GATED, True)).items() if column.listed}


#: the groups of the study by the kinds of ``rules.KINDS``; the factors of the library are published ones
KINDS = {inputs.COMPANY: "company", inputs.PUBLISHED: "published", inputs.INTRADAY: "minutes", inputs.FLOWS: "flows"}


def seen(day: Mapping[str, np.ndarray], when: pd.Timestamp, wanted: Wanted, still_different: Sequence[Mapping] = (), **about_the_sources: Mapping) -> rules.Seen:
    """What rule 3 looks at, from the inputs of an evening alone. ``about_the_sources``: what the inputs do not say, by the names of ``rules.Seen``."""
    universe, only, of = day["universe"], listed_only(), [c["group"] != inputs.FLAGS for c in wanted.columns]
    names = [*wanted.library, *wanted.texts, *(c["name"] for c, asked in zip(wanted.columns, of) if asked)]
    there = np.concatenate([np.isfinite(day["library_values"]), np.isfinite(day["formula_values"]), day["places"][of] != inputs.MISSING])
    coverage = {name: float(rules.coverage(x[:, None], (universe & day["margin_list"] if name in only else universe)[:, None])[0]) for name, x in zip(names, there, strict=True)}
    about_the_sources["kinds"] = dict.fromkeys(wanted.library, "published") | dict.fromkeys(wanted.texts, "formulas") | {c["name"]: KINDS[c["group"]] for c, asked in zip(wanted.columns, of) if asked}
    about_the_sources["taken_for_0"] = [(str(day["symbols"][stock]), float(one[stock])) for one in day["taken_for_0"] for stock in np.flatnonzero(np.isfinite(one))]
    scored = set(day["symbols"][universe])
    about_the_sources["still_different"] = [{**one, "scored": one["symbol"] in scored} for one in still_different]
    was = day["universe_before"]
    about_the_sources |= {"earlier": int(was.sum()), "left": day["symbols"][was & ~universe].tolist(), "new": day["symbols"][universe & ~was].tolist()}
    of_the_day = dict(zip(UNITS, day["fields"]))
    no_shares = ~np.isfinite(day["market_cap"]) | ~np.isfinite(of_the_day["turnover"])                                # the total is missing in the first, the listed A shares in the second; a scored stock was traded
    about_the_sources |= {name: day["symbols"][universe & gone].tolist() for name, gone in (("no_industry", day["industry"] < 0), ("no_shares", no_shares))}
    told, exchange = np.isfinite(of_the_day["on_margin_list"]), pd.Index(day["symbols"]).str[-2:]
    about_the_sources["no_margin_list"] = [name for name in rules.PLACES if (of := np.asarray(exchange == name) & universe).any() and not told[of].any()]
    return rules.Seen(when, int(universe.sum()), coverage, day["minutes"].tolist(), torn={c["name"]: day["symbols"][who].tolist() for c, who in zip(wanted.columns, day["torn"], strict=True) if who.any()}, **about_the_sources)


def features_of(day: Mapping[str, np.ndarray]) -> np.ndarray:
    """Features x stocks x 1 in the order of the model."""
    return np.concatenate([day["own"], inputs.unpacked(day["places"]), day["states"]])[:, :, None]


# -- against the study -----------------------------------------------------------------------------------

def unlike(a: np.ndarray, b: np.ndarray, names: Sequence[str]) -> dict:
    """Features x anything: how many cells differ, two missing values being equal, in which features, and by how much at most."""
    same = (a == b) | (np.isnan(a) & np.isnan(b) if a.dtype.kind == "f" else False)
    other = (~same).reshape(len(a), -1).sum(1)
    with np.errstate(invalid="ignore"):
        gap = np.abs(a.astype(np.float64) - b.astype(np.float64))[~same]
    return {"cells": int(a.size), "different": int(other.sum()), "largest": float(np.nanmax(gap, initial=0.0)) if np.isfinite(gap).any() else None if other.any() else 0.0,
            "by name": {name: int(n) for name, n in zip(names, other) if n}}


class Among(model.Plain):
    """The store of the study with some of its stocks only, as if nobody had stored the others."""

    def __init__(self, store: model.Plain, row: np.ndarray):
        super().__init__(store.folder, store.more)
        self.whole, self.row, self.symbols = store, row, store.symbols[row]

    def __getitem__(self, name: str) -> np.ndarray:
        x = self.whole[name]
        return x[self.row] if len(x) == len(self.whole.symbols) else x

    def library(self, days: np.ndarray) -> np.ndarray:
        return self.whole.library(days)[:, self.row]


def known_by(store: model.Plain, at: int) -> int:
    """How many stocks of the study had a price by session ``at``: as many as the evening must know."""
    return int(np.isfinite(store["close"][:, :at + 1]).any(1).sum())


#: what may differ (rule 1 of section 12): a formula, where the study's arrays hold other stocks or sessions beside the day; its last bits follow from them
MAY_DIFFER = ("formulas, in the year", "formulas, the day alone")


def not_allowed(found: Mapping[str, Mapping]) -> list[str]:
    """The parts of a comparison in which cells differ that may not, or in which not all were compared."""
    return [name for name, one in found.items() if one["different"] and name not in MAY_DIFFER or one["cells"] != one["expected"]]


def compare(day: Mapping[str, np.ndarray], when: pd.Timestamp, store: model.Plain, columns: inputs.Inputs, wanted: Wanted, device: str = "cpu") -> dict[str, dict]:
    """The inputs of an evening against what the study has stored for that day. ``wanted`` is what the study reads; a day with other columns or formulas, or in another order, is refused.
    Each part says how many cells were compared and how many the study has of them. A stock that the evening does not know must have nothing in the study either: it is in neither universe and its fields are missing.

    The study stores no value of a formula. They are computed here from its store, by the rule of the evenings (``hybrid_evening_formulas``): in one array with the sessions of their year, as the study has them (``in the year``), and for
    the day alone on the stocks of the study (``the day alone``) and on those of the evening (``the day and its stocks alone``). A number that is another only against the first comes from the
    sessions beside it in the arrays, one that is another against the second too from the stocks beside it; one that is another against the third has another cause."""
    at, row = int(store.sessions.get_loc(when)), store.symbols.get_indexer(pd.Index(day["symbols"]))
    if (row < 0).any():
        raise ValueError("the evening has a stock that the study lacks")
    if (mine := list(day["names"])) != wanted.names:
        raise ValueError(f"the evening has not the columns of the study in their order: it lacks {sorted(set(wanted.names) - set(mine))} and has {sorted(set(mine) - set(wanted.names))} besides")
    later, one = np.setdiff1d(np.arange(len(store.symbols)), row), np.array([at])
    universe, factors, names = np.asarray(store["universe"][:, at]), len(wanted.library), [c["name"] for c in wanted.columns]
    out = {"universe": unlike(universe[row][None], day["universe"][None], ["universe"]), "industry": unlike(np.asarray(store["industry"][:, at])[row][None], day["industry"][None], ["industry"]),
           "library": unlike(store.library(one)[:, row, 0], day["own"][:factors], wanted.library),
           "columns of 甲 to 丁 and flags": unlike(np.stack([columns.raw(one, name)[row, 0] for name in names]), day["places"], names),
           "states": unlike(columns.states(one, universe[:, None])[:, row, 0], day["states"], inputs.STATE_COLUMNS),
           "fields of the day": unlike(np.stack([np.broadcast_to(np.asarray(store[name])[:, at], len(store.symbols))[row] for name in UNITS]), day["fields"], list(UNITS)),
           "bars of sixty days": unlike(np.stack([x[row] for x in model.bars(store, at, at)[0].values()]), day["bars"], nets.BARS)}
    if wanted.texts:
        days = np.flatnonzero(store.sessions.year == when.year)
        for name, of, its, first, last in (("formulas, in the year", store, row, days[0], days[-1]), ("formulas, the day alone", store, row, at, at), ("formulas, the day and its stocks alone", Among(store, row), slice(None), at, at)):
            x = formulas.own_features(of, int(first), int(last), 1, list(wanted.texts), device)[factors:, :, at - int(first)].cpu().numpy()
            out[name] = unlike(x[:, its], day["own"][factors:], wanted.texts)
    there = int(universe[later].sum()) + int(np.isfinite(np.asarray(store["close"][:, at])[later]).sum())
    out["stocks the evening does not know"] = {"cells": len(later) * 2, "different": there, "largest": None, "by name": {}}
    lines = {"universe": 1, "industry": 1, "library": factors, "columns of 甲 to 丁 and flags": len(names), "states": len(inputs.STATE_COLUMNS), "fields of the day": len(UNITS), "bars of sixty days": len(nets.BARS) * nets.LOOK_BACK}
    known = known_by(store, at)
    return {name: {**one, "expected": (len(store.symbols) - known) * 2 if name.startswith("stocks") else known * lines.get(name, len(wanted.texts))} for name, one in out.items()}


# -- a fitted model that is kept ------------------------------------------------------------------------

@contextmanager
def taking(module: object, name: str, found: list) -> Iterator[None]:
    """As long as this lasts, what ``module.name`` returns is also put into ``found``."""
    was: Callable = getattr(module, name)

    def asked(*given: object, **more: object) -> object:
        found.append(was(*given, **more))
        return found[-1]

    setattr(module, name, asked)
    try:
        yield
    finally:
        setattr(module, name, was)


@dataclass
class Kept:
    """The four fitted learners of the main model of one test year."""
    wanted: Wanted
    weights: torch.Tensor                        # of the ridge, double; the states are not among its columns
    trees: object                                # lightgbm.Booster
    small: nets.Fitted
    gru: nets.Fitted
    gru_settings: nets.GruSettings

    def outputs(self, x: torch.Tensor, bars: nets.Bars, days: Sequence[int]) -> dict[str, torch.Tensor]:
        """What each learner says: stocks x days. ``x``: features x stocks x days; ``days``: positions in ``bars``."""
        grown = np.asarray(self.trees.predict(x.flatten(1).T.cpu().numpy()), dtype=float).reshape(x.shape[1:])
        return {model.RIDGE: model.line(self.weights, x[:len(self.weights)]), model.TREES: torch.tensor(grown, device=x.device), model.SMALL: nets.score_small(self.small, x),
                model.GRU: nets.score_gru(self.gru, bars, days, self.gru_settings)}

    def save(self, folder: Path) -> None:
        """Plain files: numbers in npz, the trees in LightGBM's own text, the columns and formulas in json."""
        np.savez(folder / "ridge.npz", weights=self.weights.cpu().numpy())
        (folder / "trees.txt").write_text(self.trees.model_to_string(num_iteration=-1), encoding="utf-8")
        for name, one in (("small", self.small), ("gru", self.gru)):
            np.savez(folder / f"{name}.npz", **{f"{n}/{what}": x.cpu().numpy() for n, state in enumerate(one.state) for what, x in state.items()})
        said = {"library": self.wanted.library, "formulas": self.wanted.texts, "columns of 甲 to 丁 and flags": self.wanted.columns, "names in order": self.wanted.names, "groups in order": self.wanted.groups,
                "sha256 of the names in order": digest(self.wanted.names), "members of the small net": self.small.story, "members of the GRU": self.gru.story, "settings of the GRU": vars(self.gru_settings)}
        (folder / "columns.json").write_text(json.dumps(said, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, device: str) -> Kept:
        import lightgbm

        said = json.loads((folder / "columns.json").read_text(encoding="utf-8"))
        wanted = Wanted(tuple(said["library"]), tuple(said["formulas"]), tuple(said["columns of 甲 to 丁 and flags"]))
        if said["names in order"] != wanted.names or said["sha256 of the names in order"] != digest(wanted.names):
            raise ValueError("the columns of this model are not in the order it was fitted with")

        def members(name: str) -> nets.Fitted:
            out: dict[int, dict[str, torch.Tensor]] = {}
            with np.load(folder / f"{name}.npz") as stored:
                for key in stored.files:
                    n, _, what = key.partition("/")
                    out.setdefault(int(n), {})[what] = torch.tensor(stored[key], device=device)
            return nets.Fitted([out[n] for n in range(len(out))], said["members of the small net" if name == "small" else "members of the GRU"])

        with np.load(folder / "ridge.npz") as stored:
            weights = torch.tensor(stored["weights"], device=device)
        if len(weights) != len(wanted.names) - len(inputs.STATE_COLUMNS):
            raise ValueError("the ridge has not one weight for each of its columns")
        return cls(wanted, weights, lightgbm.Booster(model_str=(folder / "trees.txt").read_text(encoding="utf-8")), members("small"), members("gru"), nets.GruSettings(**said["settings of the GRU"]))


def fit(store: model.Plain, columns: inputs.Inputs, library: Sequence[str], year: int, texts: Sequence[str], small: nets.Settings, small_blocks: Sequence[int], gru_blocks: Sequence[int], device: str,
        gru: nets.GruSettings = nets.GruSettings(), by_rule: bool = False) -> tuple[Kept, dict[str, np.ndarray], dict]:
    """The main model of a year fitted once more by the registered functions, and what it says of the year: as ``Study.refit`` does it, without the ablations. ``by_rule``: with the formulas of the evenings, as the
    fifth supplement, (5), wants the later fit; without, with those of the study, which is how the kept model is shown to be the study's."""
    import lightgbm

    fitted, of_gru = model.gru_year(model.Year(store, year, [], None, device), gru_blocks, settings=gru)
    window = model.Year(store, year, texts, columns, device)
    weights, trees, nets_ = [], [], []
    with taking(model, "ridge", weights), taking(model, "small_net", nets_), taking(lightgbm, "LGBMRegressor", trees), formulas.in_the_model() if by_rule else nullcontext():
        scores, _ = model.year_scores(window, of_gru, small, small_blocks, {model.MAIN: model.MODELS[model.MAIN]})
    if not len(weights) == len(trees) == len(nets_) == 1:
        raise ValueError(f"not one fit of each learner: {len(weights)} ridges, {len(trees)} forests, {len(nets_)} small nets")
    about = {"year": year, "last session of the training": str(store.sessions[window.window.cutoff].date()), "first training signal": str(store.sessions[window.days[0]].date()),
             "last training signal": str(store.sessions[window.days[-1]].date()), "training signals": len(window.days), "training rows": int(window.target.isfinite().sum())}
    kept = Kept(Wanted(tuple(library), tuple(texts), tuple(columns.said["columns"])), weights[0], trees[0].booster_, nets_[0], fitted, gru)
    if len(kept.wanted.names) != len(window.train) or len(weights[0]) != len(window.columns(model.MODELS[model.MAIN], False)):
        raise ValueError("the names are not those of the columns the learners were given")
    return kept, scores, about


def scores_of_year(kept: Kept, store: model.Plain, columns: inputs.Inputs, year: int, device: str, by_rule: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The mean and the four ranks on every session of a test year, under the names of the study's file, and the universe. ``by_rule``: with the formulas of the evenings instead of the study's own calculation."""
    window = model.Year(store, year, list(kept.wanted.texts), columns, device)
    days = window.test_days
    there = torch.tensor(np.asarray(store["universe"][:, days]), device=device)
    bars, start = model.bars(store, int(days[0]), int(days[-1]))
    with formulas.in_the_model() if by_rule else nullcontext():
        features = window.test
    ranks, mean = model.mean_rank(kept.outputs(features, nets.Bars(bars, device), days - start), there)
    return {model.MAIN: mean.cpu().numpy(), **{f"{model.MAIN}_{name}": x.cpu().numpy() for name, x in ranks.items()}}, there.cpu().numpy()


def ranks_of_the_study(kept: Kept, store: model.Plain, columns: inputs.Inputs, year: int, device: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """``scores_of_year`` by the study's own calculation, and the ranks that its model was given for the formulas on the edge, from the same run: formulas x stocks x sessions. Nobody stored them; that they are these is shown by the scores."""
    found: list[torch.Tensor] = []
    with taking(model, "formula_ranks", found):
        scores, there = scores_of_year(kept, store, columns, year, device)
    (whole,), texts = found, list(kept.wanted.texts)
    return scores, there, whole[[texts.index(text) for text in formulas.on_the_edge(texts)]].cpu().numpy()


class EachDay:
    """Every session of a test year as an evening sees it, for the two comparisons of the fifth supplement, (3): the formulas by the rule, computed for the day alone and on the stocks that had a price by then; the other inputs are the study's."""

    def __init__(self, kept: Kept, store: model.Plain, columns: inputs.Inputs, year: int, device: str):
        self.kept, self.store, self.device, texts = kept, store, device, list(kept.wanted.texts)
        self.edge, first, last = [texts.index(text) for text in formulas.on_the_edge(texts)], *store.windows[year].test
        self.days = np.arange(first, last + 1)
        self.there = np.asarray(store["universe"][:, self.days])
        self.raw, self.library, self.states = np.stack([columns.raw(self.days, name) for name in columns.place]), store.library(self.days), columns.states(self.days, self.there)

    def own(self, n: int) -> np.ndarray:
        """The ranks of the formulas on the day alone: formulas x stocks."""
        at, texts = int(self.days[n]), list(self.kept.wanted.texts)
        row = np.flatnonzero(np.isfinite(np.asarray(self.store["close"][:, :at + 1])).any(1))
        out = np.zeros((len(texts), len(self.store.symbols)), dtype=np.float32)
        out[:, row] = formulas.ranks(Among(self.store, row).engine(at, at, 1, self.device, leaves(texts)), texts)[:, :, 0].cpu().numpy()
        return out

    def scores(self, n: int, *owns: np.ndarray) -> list[np.ndarray]:
        """The mean of the four ranks of every stock on the day, with each of ``owns`` in the place of the formulas."""
        at, there, out = int(self.days[n]), torch.tensor(self.there[:, n:n + 1], device=self.device), []
        bars = nets.Bars(model.bars(self.store, at, at)[0], self.device)
        for own in owns:
            x = torch.tensor(np.concatenate([self.library[:, :, n], own, inputs.unpacked(self.raw[:, :, n]), self.states[:, :, n]]), device=self.device)[:, :, None]
            out.append(model.mean_rank(self.kept.outputs(x, bars, [nets.LOOK_BACK - 1]), there)[1][:, 0].cpu().numpy())
        return out


def against(mine: Mapping[str, np.ndarray], theirs: Mapping[str, np.ndarray], there: np.ndarray) -> dict[str, dict]:
    """In how many cells, and of them how many of the universe, two sets of scores differ, and by how much at most."""
    return {name: {"cells": int(x.size), "of the universe": int(there.sum()), "different": int((x != theirs[name]).sum()), "largest": float(np.abs(x - theirs[name]).max(initial=0.0))} for name, x in mine.items()}


#: what the manifest of a kept model holds against what, and the scores that each of them must have
HELD = ("what was read back against the study", "the fit itself against the study", "what was read back against the fit itself")
HELD_SCORES = (model.MAIN, *(f"{model.MAIN}_{name}" for name in model.LEARNERS))


def not_the_study(said: Mapping) -> list[str]:
    """Why a kept model is not that of its study; empty when every score of the year was compared and is the same, bit for bit (rule 1 of section 12)."""
    wrong = []
    for what in HELD:
        one = said.get(what) or {}
        wrong += [f"{what}, {name}: not compared" for name in HELD_SCORES if not (one.get(name) or {}).get("cells", 0) > 0]
        wrong += [f"{what}, {name}: {x['different']} of {x['cells']} scores differ, at most by {x['largest']:.3g}" for name, x in one.items() if x.get("different") != 0]
    return wrong


# -- the score of one evening, and where it comes from ----------------------------------------------------

def with_other_ranks(day: Mapping[str, np.ndarray], wanted: Wanted, symbols: pd.Index, ranks: np.ndarray) -> dict[str, np.ndarray]:
    """The inputs of a day with other ranks of the formulas on the edge. ``ranks``: formulas x stocks, the stocks being ``symbols``."""
    row = symbols.get_indexer(pd.Index(day["symbols"]))
    if (row < 0).any():
        raise ValueError("the other ranks lack a stock of the day")
    own, texts = day["own"].copy(), list(wanted.texts)
    own[[len(wanted.library) + texts.index(text) for text in formulas.on_the_edge(texts)]] = ranks[:, row]
    return {**day, "own": own}


def score_alone(kept: Kept, day: Mapping[str, np.ndarray], device: str = "cpu") -> np.ndarray:
    """The score of every stock of the universe in the order of the day, without the place and without where it comes from."""
    bars, there = nets.Bars(dict(zip(nets.BARS, day["bars"])), device), torch.tensor(day["universe"][:, None], device=device)
    return model.mean_rank(kept.outputs(torch.tensor(features_of(day), device=device), bars, [nets.LOOK_BACK - 1]), there)[1][:, 0].cpu().numpy()[day["universe"]]


def score(kept: Kept, day: Mapping[str, np.ndarray], device: str = "cpu") -> tuple[pd.DataFrame, pd.DataFrame]:
    """For each stock of the universe the score, its place and the rank of each learner; and what each group of inputs gives to the output of each learner (``MEANING``)."""
    if list(day["names"]) != kept.wanted.names:
        raise ValueError("these inputs were made for a model with other columns")
    x, there = torch.tensor(features_of(day), device=device), torch.tensor(day["universe"][:, None], device=device)
    bars = nets.Bars(dict(zip(nets.BARS, day["bars"])), device)
    last = [nets.LOOK_BACK - 1]
    outputs = kept.outputs(x, bars, last)
    ranks, mean = model.mean_rank(outputs, there)
    who = np.flatnonzero(day["universe"])
    table = pd.DataFrame({"symbol": day["symbols"][who], "score": mean[who, 0].cpu().numpy(), **{f"rank_{name}": r[who, 0].cpu().numpy() for name, r in ranks.items()},
                          **{f"output_{name}": o[who, 0].double().cpu().numpy() for name, o in outputs.items()}})
    table.insert(2, "place", table["score"].rank(ascending=False, method="min").astype(int))

    groups, parts = np.array(kept.wanted.groups), {}
    weighed = kept.weights.to(x.dtype)[:, None] * x[:len(kept.weights), who, 0]
    shap = np.asarray(kept.trees.predict(x[:, who, 0].T.cpu().numpy(), pred_contrib=True))
    parts[model.TREES, SAME] = shap[:, -1]
    for group in GROUPS:
        its = np.flatnonzero(groups == group)
        if not len(its):
            continue
        if len(own := its[its < len(kept.weights)]):
            parts[model.RIDGE, group] = weighed[own].double().sum(0).cpu().numpy()
        parts[model.TREES, group] = shap[:, its].sum(1)
        middle = x.clone()
        middle[its] = 0
        parts[model.SMALL, group] = (outputs[model.SMALL] - nets.score_small(kept.small, middle))[who, 0].double().cpu().numpy()
    nothing = nets.Bars({name: np.full_like(x_, np.nan) for name, x_ in zip(nets.BARS, day["bars"])}, device)
    parts[model.GRU, PATH] = (outputs[model.GRU] - nets.score_gru(kept.gru, nothing, last, kept.gru_settings))[who, 0].double().cpu().numpy()
    long = pd.concat([pd.DataFrame({"symbol": day["symbols"][who], "learner": learner, "group": group, "contribution": x_}) for (learner, group), x_ in parts.items()], ignore_index=True)
    return table.sort_values(["score", "symbol"], ascending=[False, True], ignore_index=True), long


__all__ = ["GROUPS", "HELD", "HELD_SCORES", "Kept", "MAY_DIFFER", "MEANING", "PATH", "Raw", "Refused", "SAME", "Wanted", "against", "changed_since", "columns_on", "compare", "day_of", "digest", "evening_store", "features_of", "fields_on", "fit", "for_the_list", "formula_values", "known_by", "leaves", "listed_only", "may_read", "names_of", "not_allowed", "not_the_study", "of_the_holders_trades", "score", "scores_of_year", "seen", "sources_on", "taking", "unlike"]
