"""ALPHA_C33: the training windows, the searches in them and the scores of the year after (sections 2 to 6 of the pre-registration).

``Store`` holds the inputs as one file per field. ``Training`` is one test year's training window on the graphics card and
ends with its last labelled signal: what comes later is not in its arrays. Whether a step may run at all is decided in
``scripts/alpha_c33.py``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quantagent.data.label_contract import read_labelled
from quantagent.factors import fields as market_fields
from quantagent.factors.fields import ON_LIST, STATES, UNITS, Fields
from quantagent.factors.formula import parse
from quantagent.factors.formula_engine import Engine
from quantagent.factors.judge import Judge, centred_ranks
from quantagent.factors.library import library_ranks
from quantagent.factors.search import Found, Search, random_signs
from quantagent.research.alpha_study import CONTROLS, MOST_ACCEPTED, Accepted, accept, null_threshold, ridge_scores

FIRST_DAY, LAST_DAY = "2012-01-04", "2025-08-29"
TRAINING_FROM = pd.Timestamp("2016-01-04")
TEST_YEARS = tuple(range(2019, 2026))
EVERY, EMBARGO, HISTORY = 5, 20, 250             # sessions
SEEDS = (1, 2, 3)
#: training windows whose null is computed; the place of the threshold among all repetitions up to a test year (section 5)
NULL_YEARS, PLACES = (2019, 2022, 2025), {2019: 3, 2020: 3, 2021: 3, 2022: 4, 2023: 4, 2024: 4, 2025: 5}
NULL_SEED = 20261226
PLANTED = "first_half_hour_ret"                  # what the artificial labels of a rehearsal know a little about
#: the fields every price-volume study has; the model "prices" may use only these and the states of the market
PRICES = ("open", "high", "low", "close", "vwap", "volume", "amount", "ret1", "overnight", "turnover", "market_cap", "limit_up", "limit_down")


@dataclass(frozen=True)
class Size:
    """How much is searched: the registered numbers, or fewer in a rehearsal."""
    formulas: int = 20_000                       # for each seed
    repetitions: tuple[int, ...] = (60, 20, 20)  # of the null, for NULL_YEARS
    batch: int = 10                              # repetitions side by side


@dataclass(frozen=True)
class Window:
    """Positions in the sessions of the store."""
    year: int
    cutoff: int                                  # last session of which training may know anything
    first: int                                   # first training signal; every EVERY-th session follows
    test: tuple[int, int]                        # first and last session of the test year on which a list may be drawn up


def windows(sessions: pd.DatetimeIndex) -> dict[int, Window]:
    first, out = int(sessions.searchsorted(TRAINING_FROM)), {}
    for year in TEST_YEARS:
        days = np.flatnonzero(sessions.year == year)
        out[year] = Window(year, int(days[0]) - EMBARGO, first, (int(days[0]), min(int(days[-1]), len(sessions) - 2)))
    return out


def label_rows(rows: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex, horizons: Sequence[int] = (5, 20)) -> dict[str, np.ndarray]:
    """The labels and the position of their exits as stocks x sessions; missing where the row is no training row.

    An exit is the later of the calendar's and the stock's own. Without an issued exit there is no label.
    """
    rows = rows[rows["eligible_for_training"].astype(bool) & rows["entry_feasible"].astype(bool)]
    place, day = symbols.get_indexer(rows["symbol"]), sessions.get_indexer(pd.to_datetime(rows["trade_date"]))
    inside, out = (place >= 0) & (day >= 0), {}
    cells = place[inside] * len(sessions) + day[inside]
    if len(np.unique(cells)) != len(cells):
        raise ValueError("two label rows for one stock and session")
    for h in horizons:
        own = sessions.searchsorted(pd.to_datetime(rows[f"label_end_{h}d"]).to_numpy())       # after the last session: beyond
        exit_ = np.where(rows[f"label_end_{h}d"].notna(), np.maximum(own, day + h + 1), len(sessions))
        label = np.where(exit_ < len(sessions), rows[f"forward_return_{h}d"].to_numpy(float), np.nan)
        for name, values, empty, kind in ((f"y{h}", label, np.nan, np.float32), (f"exit{h}", exit_, len(sessions), np.int32)):
            grid = np.full(len(symbols) * len(sessions), empty, dtype=kind)
            grid[cells] = values[inside]
            out[name] = grid.reshape(len(symbols), len(sessions))
    return out


class Store:
    """The inputs of the study in one folder: a file for each field, read only where they are needed."""

    def __init__(self, folder: Path):
        self.folder = folder

    def write(self, fields: Fields) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, x in {**fields.values, "universe": fields.universe, "industry": fields.industry}.items():
            np.save(self.folder / f"{name}.npy", x)
        fields.symbols.to_series().to_frame("symbol").to_parquet(self.folder / "symbols.parquet", index=False)
        fields.sessions.to_series().to_frame("session").to_parquet(self.folder / "sessions.parquet", index=False)

    def __getitem__(self, name: str) -> np.ndarray:
        return np.load(self.folder / f"{name}.npy", mmap_mode="r")

    @cached_property
    def symbols(self) -> pd.Index:
        return pd.Index(pd.read_parquet(self.folder / "symbols.parquet")["symbol"])

    @cached_property
    def sessions(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.read_parquet(self.folder / "sessions.parquet")["session"])

    @cached_property
    def windows(self) -> dict[int, Window]:
        return windows(self.sessions)

    def library(self, days: np.ndarray) -> np.ndarray:
        """Features x stocks x ``days`` from one file for each year."""
        years, out = self.sessions[days].year, []
        for year in np.unique(years):
            whole = np.load(self.folder / f"library_{year}.npy", mmap_mode="r")
            out.append(whole[:, :, days[years == year] - int(np.flatnonzero(self.sessions.year == year)[0])])
        return np.concatenate(out, axis=2)

    def engine(self, first: int, last: int, every: int, device: str, names: Iterable[str] = UNITS) -> Engine:
        """Formulas on the sessions ``first, first + every, ...`` up to ``last``; later sessions are not in the arrays."""
        start = min(first, self.windows[TEST_YEARS[0]].first) - HISTORY

        def put(name: str) -> torch.Tensor:
            return torch.tensor(self[name][:, start:last + 1], device=device)

        return Engine({name: put(name) for name in names}, put("universe"), put("industry").short(), first=first - start, every=every)


def fill(store: Store, data: Path, flows: Path, labels: Path, library: Mapping[Path, Sequence[str]], calendar: Path, seed: int | None = None) -> None:
    """Everything the searches read. With a ``seed`` the labels are artificial: noise and a little of one field."""
    market = market_fields.load(data, flows, FIRST_DAY, LAST_DAY, calendar)
    store.write(market)
    returns = ["forward_return_5d", "forward_return_20d"]
    rows = read_labelled(labels, ["symbol", "trade_date", "eligible_for_training", "entry_feasible", *returns],
                         filters=[("trade_date", "<=", pd.Timestamp(LAST_DAY))])
    if seed is not None:                         # before anything else sees them
        rows[returns] = np.random.default_rng(seed).normal(size=(len(rows), 2))
    grids = label_rows(rows, market.symbols, market.sessions)
    if seed is not None:
        known = np.where(market.universe, market.values[PLANTED], np.nan)
        known = 0.1 * (known - np.nanmean(known, 0)) / np.nanstd(known, 0)
        grids |= {name: grids[name] + known for name in ("y5", "y20")}
    for name, grid in grids.items():
        np.save(store.folder / f"{name}.npy", grid)
    for year in range(TRAINING_FROM.year, TEST_YEARS[-1] + 1):
        days = np.flatnonzero(market.sessions.year == year)
        np.save(store.folder / f"library_{year}.npy", library_ranks(library, market.symbols, market.sessions[days], market.universe[:, days]))


class Training:
    """The training window of one test year. Labels count when both their exits lie at or before the cutoff.

    ``horizons``: the target is the mean rank of these two labels, the shorter first."""

    def __init__(self, store: Store, year: int, device: str = "cuda", horizons: tuple[int, int] = (5, 20)):
        self.store, self.window, self.device = store, store.windows[year], device
        w = self.window
        days = np.arange(w.first, w.cutoff + 1, EVERY)
        labels = {name: store[name][:, days] for h in horizons for name in (f"y{h}", f"exit{h}")}
        y5, y20 = (np.where(labels[f"exit{h}"] <= w.cutoff, labels[f"y{h}"], np.nan) for h in horizons)
        labelled = np.isfinite(y5).any(0)
        self.days = days[:int(np.flatnonzero(labelled)[-1]) + 1]                            # the last ones have no label yet
        if not labelled[:len(self.days)].all():
            raise ValueError("a training signal has no label at all")
        self.engine = store.engine(w.first, int(self.days[-1]), EVERY, device)
        universe = self.engine.at_signals(self.engine.universe)
        y5, y20 = (torch.tensor(y[:, :len(self.days)], dtype=torch.float32, device=device) for y in (y5, y20))
        both = universe & y5.isfinite() & y20.isfinite()
        short, long = (centred_ranks(y, both)[0] for y in (y5, y20))
        self.target, short = (torch.where(both, y, float("nan")) for y in ((short + long) / 2, short))
        self.library = torch.tensor(store.library(self.days), device=device)
        # formulas are judged on 5 days: without a blend fitted to them, a new mixture of library factors would look like news
        every = torch.ones(len(self.days), dtype=torch.bool, device=device)
        self.known = [ridge_scores(self.library, y, every)[0] for y in (self.target, short)]
        self.judge = Judge(self.engine, y5, [*(self.engine.signals(parse(c)) for c in CONTROLS), *self.known], ON_LIST)

    def null(self, size: Size, batch: int) -> list[float]:
        """Best fitness of whole searches, all seeds together, on labels whose days are turned round at random."""
        signs = random_signs(size.batch, len(self.days), NULL_SEED + 1000 * self.window.year + batch)
        found = Search(self.judge, UNITS, limit=size.formulas, states=STATES).run(SEEDS, signs)
        return [max(f.best[1] for f in found[i:i + len(SEEDS)]) for i in range(0, len(found), len(SEEDS))]

    def search(self, size: Size, names: Sequence[str] = tuple(UNITS), start: Sequence[str] = ()) -> tuple[Search, list[Found]]:
        search = Search(self.judge, {n: UNITS[n] for n in names}, limit=size.formulas, states=STATES & set(names))
        return search, search.run(SEEDS, np.ones((1, len(self.days))), start)

    def accept(self, search: Search, found: Sequence[Found], above: float, before: Sequence[Accepted] = ()) -> tuple[list[Accepted], dict[str, int]]:
        """``before``: formulas already taken; they count towards the limit and nothing too like them is added."""
        library = torch.cat([self.library, *(self.judge.ranks(parse(a.text))[0][None] for a in before)])
        taken, turned_away = accept(found, search, self.judge, library, above, most=MOST_ACCEPTED - len(before))
        return [*before, *taken], turned_away

    def cards(self, cards: Mapping[str, int], repetitions: int = 1000) -> tuple[list[Accepted], dict[str, int]]:
        """Hypothesis cards (formula -> direction written down before) against the best of all cards on turned labels."""
        search, texts, days = Search(self.judge, UNITS, limit=0, states=STATES), list(cards), len(self.days)
        search.memory = {text: self.judge(parse(text)) for text in texts}
        best = search.scores(texts, random_signs(repetitions, days, NULL_SEED + self.window.year)).max(1)
        scores, passed = search.scores(texts, np.ones((1, days)))[0], Found(0, np.ones(days))
        for text, score in zip(texts, scores.tolist()):
            daily = search.memory[text].daily.astype(float)
            t = daily.mean() / daily.std(ddof=1) * days ** 0.5 if daily.any() else 0.0
            if t * cards[text] >= 3:
                passed.judged[text] = score
        taken, turned_away = self.accept(search, [passed], float(np.quantile(best, 0.95)))
        return taken, {"t below 3 or against its direction": len(texts) - len(passed.judged), **turned_away}

    def features(self, texts: Sequence[str]) -> torch.Tensor:
        """Library and formulas on the training signals: features x stocks x days."""
        return torch.cat([self.library, formula_ranks(self.engine, texts)])


def models(store: Store, year: int, null: Mapping[int, Sequence[float]], cards: Mapping[str, int], size: Size,
           device: str = "cuda") -> tuple[dict, dict[str, np.ndarray]]:
    """All models of one test year: what the searches in its training window found, and the scores for every session of the year."""
    training, above, everything = Training(store, year, device), threshold(null, year), tuple(UNITS)
    first, alone = training.cards(cards)
    found, texts = {"above": above, "cards alone": alone}, {"library": []}
    for model, names, start, before in (("main", everything, (), ()), ("prices", (*PRICES, *sorted(STATES)), (), ()),
                                        ("cards", everything, tuple(cards), first)):
        taken, turned_away = training.accept(*training.search(size, names, start), above, before)
        found[model], texts[model] = {"accepted": [asdict(a) for a in taken], "turned away": turned_away}, [a.text for a in taken]
    return found, scores(training, texts)


def formula_ranks(engine: Engine, texts: Sequence[str]) -> torch.Tensor:
    """Centred ranks among the universe, 0 where missing, as the library has them."""
    universe = engine.at_signals(engine.universe)
    out = [centred_ranks(engine.signals(parse(text)), universe)[0] for text in texts]
    return torch.stack(out) if out else torch.zeros((0, *universe.shape), device=universe.device)


def threshold(null: Mapping[int, Sequence[float]], year: int) -> float:
    """From all repetitions whose training window ends before the test year (section 5)."""
    pooled = [x for window, best in null.items() if window <= year for x in best]
    return null_threshold(pooled, PLACES[year])


def scoring_features(store: Store, year: int, texts: Sequence[str], device: str = "cuda") -> torch.Tensor:
    """Library and formulas on every session of the test year, from data up to that session."""
    w = store.windows[year]
    names = {node.op for text in texts for node in parse(text).nodes() if not node.args}
    engine, days = store.engine(*w.test, 1, device, names), np.arange(w.test[0], w.test[1] + 1)
    return torch.cat([torch.tensor(store.library(days), device=device), formula_ranks(engine, texts)])


def scores(training: Training, texts: Mapping[str, Sequence[str]]) -> dict[str, np.ndarray]:
    """Scores of each model on every session of the test year, 0 outside the universe: the mean of the centred ranks of two
    blends of the library and the model's formulas, a ridge and boosted trees. "ridge" is the first blend of "main" alone."""
    training.engine.forget()
    everything = list(dict.fromkeys(text for own in texts.values() for text in own))
    days = torch.ones(len(training.days), dtype=torch.bool, device=training.device)
    test, w, out = scoring_features(training.store, training.window.year, everything, training.device), training.window, {}
    there = torch.tensor(training.store["universe"][:, w.test[0]:w.test[1] + 1], device=training.device)
    for model, own in texts.items():
        x = training.features(own)
        weights = ridge_scores(x, training.target, days)[1]
        mine = test[[*range(len(training.library)), *(len(training.library) + everything.index(t) for t in own)]]
        blends = torch.einsum("f,fsd->sd", weights.to(x.dtype), mine), torch.tensor(trees(x, training.target, mine), device=training.device)
        line, forest = (centred_ranks(blend.float(), there)[0] for blend in blends)
        out[model] = ((line + forest) / 2).cpu().numpy()
        if model == "main":
            out["ridge"] = line.cpu().numpy()
    return out


def trees(x: torch.Tensor, y: torch.Tensor, x_test: torch.Tensor, threads: int = 8) -> np.ndarray:
    """The second blend: gradient-boosted trees on the same inputs, with the settings of ``model_comparison``."""
    from quantagent.research.model_comparison import ComparisonConfig, _gbm_fit_predict

    known = y.isfinite()
    flat = x_test.flatten(1).T.cpu().numpy()
    settings = ComparisonConfig(gbm_n_jobs=threads)                 # the fit does not depend on their number
    return _gbm_fit_predict(x[:, known].T.cpu().numpy(), y[known].cpu().numpy(), flat, settings).reshape(x_test.shape[1:])


__all__ = ["EVERY", "FIRST_DAY", "LAST_DAY", "NULL_YEARS", "PRICES", "SEEDS", "Size", "Store", "TEST_YEARS", "Training", "Window", "fill",
           "formula_ranks", "label_rows", "models", "scores", "scoring_features", "threshold", "trees", "windows"]
