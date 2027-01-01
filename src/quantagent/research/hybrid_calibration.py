"""ALPHA_C37, section 9: the settings of the small net, and control 2, from labels that are made up.

What enters is a ``World``: features, bars and the universe of 2016 to 2018. ``world`` fills it from a store that refuses every label
(``WithoutLabels``), and nothing after the last session of 2018 is in it. The signal is drawn from the features, the noise from a
random generator; no price after a signal day has a part in either.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
import torch

from quantagent.factors.evaluation import cross_sectional_rank_ic
from quantagent.factors.judge import centred_ranks
from quantagent.quant_math.performance import newey_west_t_stat
from quantagent.research import hybrid_model as model
from quantagent.research import hybrid_nets as nets
from quantagent.research.alpha_steps import EMBARGO, EVERY
from quantagent.research.hybrid_inputs import AGE, FLAGS, NEWS, OWN, Inputs

SEED = 37
LEVELS = (0.03, 0.06)
LINEAR, SQUARED = 5, 3                           # and one product of two: ten columns
FIRST, LAST = "2016-01-04", "2018-12-31"
SCORED = 2018                                    # the year that is scored; the two before are fitted
RATES, PENALTIES, BATCHES, PATIENCES = (0.001, 0.003, 0.01), (0.0, 1e-5, 1e-4), (2048, 8192), (5, 10)
GRID = tuple(nets.Settings(*one) for one in product(RATES, PENALTIES, BATCHES, PATIENCES))
CLOSE_CALL = 0.001
NOISE, AGAIN = tuple(range(1018, 1038)), tuple(range(1038, 1058))
MOST_T, LEAST_T = 2.5, 3.0
LAGS = max(model.HORIZONS) // EVERY              # 12 signals cover 60 sessions
BLEND = "blend"
ITEMS = (*model.LEARNERS, BLEND)
MOST_HOURS = 24                                  # on the card


class Unlabelled(model.Plain):
    """The features of the study: it gives no label and no exit."""

    def __getitem__(self, name: str) -> np.ndarray:
        if name.startswith(("y", "exit")):
            raise PermissionError(f"{name}: no label is read before the registration")
        return super().__getitem__(name)


class WithoutLabels(Unlabelled):
    """And nothing from after 2018: what the calibration is given."""

    def __getitem__(self, name: str) -> np.ndarray:
        return super().__getitem__(name)[:, :self.sessions.searchsorted(pd.Timestamp(LAST), side="right")]


@dataclass(frozen=True)
class World:
    """``x``: features x stocks x signals, then the states; ``bars``: stocks x sessions, whose first is ``start``; ``days``: positions of the signals."""
    x: torch.Tensor
    names: tuple[str, ...]                       # of the features
    groups: tuple[str, ...]
    states: torch.Tensor
    universe: torch.Tensor                       # stocks x signals
    bars: Mapping[str, np.ndarray]
    start: int
    days: np.ndarray
    scored: int                                  # first signal of the scored year
    cutoff: int                                  # last session of which the fit may know a label


def world(store: WithoutLabels, inputs: Inputs, device: str) -> World:
    if not isinstance(store, WithoutLabels):
        raise TypeError("the store of a calibration gives no label")
    sessions = store.sessions
    first, year, last = (int(sessions.searchsorted(pd.Timestamp(day))) for day in (FIRST, f"{SCORED}-01-01", f"{SCORED + 1}-01-01"))
    days = np.arange(first, last, EVERY)
    library = torch.tensor(store.library(days), device=device)
    names = list(inputs.place)
    x = torch.cat([library, torch.tensor(inputs.read(days, names), device=device)])
    universe = np.array(store["universe"][:, days])
    bars, start = model.bars(store, first, int(days[-1]))
    return World(x, (*(f"library {n}" for n in range(len(library))), *names), (*(OWN for _ in library), *(inputs.group[n] for n in names)),
                 torch.tensor(inputs.states(days, universe), device=device), torch.tensor(universe, device=device), bars, start, days, int(np.searchsorted(days, year)), year - EMBARGO)


# -- made-up labels -------------------------------------------------------------------------------------------

def _even(x: torch.Tensor, there: torch.Tensor) -> torch.Tensor:
    """Mean 0 and spread 1 within the universe of each day."""
    n = there.sum(0).clamp(min=1)
    x = torch.where(there, x, 0.0).double()
    x = torch.where(there, x - x.sum(0) / n, 0.0)
    return x / (x.square().sum(0) / n).sqrt().clamp(min=1e-12)


def drawn(names: Sequence[str], groups: Sequence[str], seed: int = SEED) -> list[int]:
    """Ten items: five that count as they are, three as squares, two as a product. Neither flags nor the age of the reports nor the evening news."""
    could = [n for n, (name, group) in enumerate(zip(names, groups)) if group != FLAGS and name != AGE and name not in NEWS]
    return np.random.default_rng(seed).choice(could, LINEAR + SQUARED + 2, replace=False).tolist()


def signal(w: World, seed: int = SEED) -> torch.Tensor:
    """What the ridge, the trees and the small net are to find: nine parts of equal weight."""
    x = [_even(w.x[n], w.universe) for n in drawn(w.names, w.groups, seed)]
    parts = [*x[:LINEAR], *(_even(v.square(), w.universe) for v in x[LINEAR:LINEAR + SQUARED]), _even(x[-2] * x[-1], w.universe)]
    return sum(parts)


def signal_of_bars(w: World) -> torch.Tensor:
    """What the GRU is to find: the return and the volatility of the last 20 sessions, as ranks of equal weight, both within the 60 sessions it sees."""
    close = torch.tensor(w.bars["close"], dtype=torch.float64, device=w.x.device)
    at = torch.as_tensor(w.days - w.start, device=w.x.device)
    step = close[:, 1:] / close[:, :-1] - 1
    spread = torch.stack([step[:, t - 20:t].std(1) for t in at.tolist()], dim=1)
    parts = [centred_ranks(v.float().nan_to_num(posinf=0.0), w.universe & v.isfinite())[0] for v in (close[:, at] / close[:, at - 20] - 1, spread)]
    return sum(_even(v, w.universe) for v in parts)


def noise(w: World, seed: int | Sequence[int]) -> list[torch.Tensor]:
    """For each horizon the sum of the daily shocks between buying and selling, so that labels of neighbouring signals share what they overlap."""
    first, longest = int(w.days[0]), max(model.HORIZONS)
    shocks = np.random.default_rng(seed).normal(size=(len(w.universe), int(w.days[-1]) - first + longest + 2))
    summed = np.concatenate([np.zeros((len(shocks), 1)), shocks.cumsum(1)], axis=1)
    at = w.days - first
    return [_even(torch.tensor(summed[:, at + h + 2] - summed[:, at + 2], device=w.x.device), w.universe) for h in model.HORIZONS]      # bought at the close of t + 1, sold at that of t + 1 + h


def exits(w: World) -> dict[int, np.ndarray]:
    return {h: np.broadcast_to(w.days + 1 + h, tuple(w.universe.shape)) for h in model.HORIZONS}


def daily(score: torch.Tensor, target: torch.Tensor, there: torch.Tensor) -> pd.Series:
    """Rank correlation of each day."""
    stock, day = (there & target.isfinite()).nonzero(as_tuple=True)
    return cross_sectional_rank_ic(pd.DataFrame({"trade_date": day.cpu().numpy(), "score": score[stock, day].cpu().numpy(), "label": target[stock, day].cpu().numpy()}), "score", "label", sort=True)


def planted(w: World, known: torch.Tensor, level: float, seed: int = SEED) -> tuple[torch.Tensor, float]:
    """The target in which ``known`` has the mean daily rank correlation ``level`` over all signals, and what it came to: the share of the signal is found by halving.

    It is measured against the finished target of three horizons. Each level has a noise of its own, the streams [37, 3] and [37, 6].
    """
    known, noises, low, high = _even(known, w.universe), noise(w, [seed, round(level * 100)]), 0.0, 1.0

    def made(share: float) -> tuple[torch.Tensor, float]:
        target = model.rank_target([share * known + (1 - share ** 2) ** 0.5 * n for n in noises], w.universe)
        return target, float(daily(known, target, w.universe).mean())

    for _ in range(20):
        middle = (low + high) / 2
        low, high = (middle, high) if made(middle)[1] < level else (low, middle)
    return made((low + high) / 2)


# -- fitting two years and scoring the third ----------------------------------------------------------------------

class Trial:
    """One target. Only labels whose exits lie at or before the cutoff are fitted; the scored year has its labels for the comparison alone."""

    def __init__(self, w: World, target: torch.Tensor):
        self.w, self.target = w, target
        ends = np.max(list(exits(w).values()), axis=0)[0]
        n = self.fitted = int((ends <= w.cutoff).sum())
        if not n < w.scored:
            raise ValueError("a fitted label would reach into the scored year")
        self.own, self.days = target[:, :n], w.days[:n]
        self.exits = {h: x[:, :n] for h, x in exits(w).items()}
        self.scored = slice(w.scored, len(w.days))
        self.whole = torch.cat([w.x, w.states])

    def correlations(self, raw: torch.Tensor) -> pd.Series:
        """Of an output on the signals of the scored year."""
        return daily(raw, self.target[:, self.scored], self.w.universe[:, self.scored])

    def rows(self, blocks: Sequence[int]) -> model.Rows:
        return model.rows_of(self.own, self.days, self.exits, blocks)

    def small(self, settings: nets.Settings, blocks: Sequence[int]) -> tuple[torch.Tensor, list[dict]]:
        fitted = model.small_net(self.whole[:, :, :self.fitted], self.rows(blocks), settings)
        return nets.score_small(fitted, self.whole[:, :, self.scored]), fitted.story

    def gru(self, blocks: Sequence[int], settings: nets.GruSettings = nets.GruSettings()) -> tuple[torch.Tensor, list[dict]]:
        w = self.w
        fitted = model.gru({name: x[:, :int(self.days[-1]) - w.start + 1] for name, x in w.bars.items()}, self.days - w.start, self.rows(blocks), str(w.x.device), settings)
        return nets.score_gru(fitted, nets.Bars(w.bars, str(w.x.device)), w.days[self.scored] - w.start, settings), fitted.story

    def ridge(self) -> torch.Tensor:
        return model.line(model.ridge(self.w.x[:, :, :self.fitted], self.own), self.w.x[:, :, self.scored])

    def trees(self) -> torch.Tensor:
        return model.forest(self.whole[:, :, :self.fitted], self.own, self.whole[:, :, self.scored])


def choose(results: Sequence[Mapping]) -> dict:
    """The settings of section 9 from one row for each setting: the highest mean of both levels; among those less than 0.001 below it the largest L1, and among these again the highest mean.

    ``results``: ``settings`` and ``correlations``, one for each of ``LEVELS``. Every setting of the grid must be there once.
    """
    given = [settings_of(r["settings"]) for r in results]
    if len(given) != len(GRID) or set(given) != set(GRID) or any(len(r["correlations"]) != len(LEVELS) or not np.isfinite(r["correlations"]).all() for r in results):
        raise ValueError("the grid is not complete")
    mean = {s: float(np.mean(r["correlations"])) for s, r in zip(given, results)}
    near = [s for s in GRID if mean[s] > max(mean.values()) - CLOSE_CALL]
    return asdict(max(near, key=lambda s: (s.l1, mean[s])))


def one_setting(w: World, targets: Sequence[torch.Tensor], settings: nets.Settings, blocks: Sequence[int]) -> dict:
    correlations, seconds, epochs, rows = [], [], [], 0
    for target in targets:
        trial = Trial(w, target)
        rows = len(trial.rows(blocks).stock)
        raw, story = trial.small(settings, blocks)
        correlations.append(float(trial.correlations(raw).mean()))
        seconds.append(max(s["seconds"] for s in story))
        epochs.append([s["epochs"] for s in story])
    return {"settings": asdict(settings), "correlations": correlations, "seconds": seconds, "epochs": epochs, "rows": rows}


# -- control 2 ----------------------------------------------------------------------------------------------------

def noise_run(w: World, seed: int, settings: nets.Settings, small_blocks: Sequence[int], gru_blocks: Sequence[int], gru: nets.GruSettings = nets.GruSettings(),
              only: Sequence[str] = ITEMS) -> dict[str, float]:
    """Every learner and their mean on labels that hold nothing: the mean daily rank correlation of the scored year. The second time ``only`` the items that were over 2.5."""
    trial = Trial(w, model.rank_target(noise(w, seed), w.universe))
    make = {model.RIDGE: trial.ridge, model.TREES: trial.trees, model.SMALL: lambda: trial.small(settings, small_blocks)[0], model.GRU: lambda: trial.gru(gru_blocks, gru)[0]}
    raw = {name: one() for name, one in make.items() if name in only or BLEND in only}
    if BLEND in only:
        raw[BLEND] = model.mean_rank(raw, w.universe[:, trial.scored])[1]
    return {name: float(trial.correlations(x).mean()) for name, x in raw.items() if name in only}


def t_of_runs(values: Sequence[float]) -> float:
    x = np.asarray(values, dtype=float)
    return float(x.mean() / (x.std(ddof=1) / len(x) ** 0.5))


def judge_noise(first: Mapping[int, Mapping[str, float]], again: Mapping[int, Mapping[str, float]]) -> dict:
    """``holds``: True or False, or None while the runs of ``AGAIN`` are needed. An item over 2.5 in the first twenty fails only if the second twenty say so again and in the same direction."""
    if set(first) != set(NOISE):
        raise ValueError("not the twenty seeds of the design")
    items: dict[str, dict] = {}
    for item in ITEMS:
        t = t_of_runs([first[seed][item] for seed in NOISE])
        said = items[item] = {"t": t, "holds": bool(abs(t) <= MOST_T)}
        if not said["holds"]:
            said["holds"] = None
            if set(again) == set(AGAIN):
                said["t again"] = t_of_runs([again[seed][item] for seed in AGAIN])
                said["holds"] = not (abs(said["t again"]) > MOST_T and said["t again"] * t > 0)
    every = [said["holds"] for said in items.values()]
    return {"items": items, "holds": False if False in every else None if None in every else True}


def _found(daily_: pd.Series) -> dict[str, float]:
    return {"mean": float(daily_.mean()), "t": newey_west_t_stat(daily_, max_lag=LAGS)}


def planted_run(w: World, settings: nets.Settings, small_blocks: Sequence[int], gru_blocks: Sequence[int], gru: nets.GruSettings = nets.GruSettings()) -> dict:
    """The strong signal must be found by each learner; the GRU has its own label, so there is no mean of the four here.

    0.06 is what a perfect learner reaches, and a line can find five of the nine parts, about 0.045 at most. A correct program can miss t = 3 by bad luck, so the t of the signal itself stands beside.
    """
    level, out = max(LEVELS), {}
    own = {"of the features": signal(w), "of the bars": signal_of_bars(w)}
    of_features, of_bars = (Trial(w, planted(w, known, level)[0]) for known in own.values())
    for name, trial, raw in ((model.RIDGE, of_features, of_features.ridge()), (model.TREES, of_features, of_features.trees()), (model.SMALL, of_features, of_features.small(settings, small_blocks)[0]),
                             (model.GRU, of_bars, of_bars.gru(gru_blocks, gru)[0])):
        out[name] = _found(trial.correlations(raw))
    itself = {name: _found(trial.correlations(known[:, trial.scored])) for (name, known), trial in zip(own.items(), (of_features, of_bars))}
    return {"items": out, "the signal itself": itself, "holds": all(said["t"] >= LEAST_T for said in out.values())}


# -- how long a study takes ------------------------------------------------------------------------------------------

def rows_of_study(universe: np.ndarray, windows: Mapping[int, object]) -> dict[int, int]:
    """Stock-days a training window can have at most: from the universe alone, without a label."""
    longest = max(model.HORIZONS)
    return {year: int(universe[:, np.arange(w.first, w.cutoff - longest, EVERY)].sum()) for year, w in windows.items()}


def hours(small: Mapping[str, float], gru: Mapping[str, float], rows: Mapping[int, int]) -> dict[str, float]:
    """The study's time on the card, from ``seconds`` and ``rows`` of one fit of all members on made-up labels, in proportion to the rows. The GRU is fitted once a year, the small net in five models, and
    2019 once more for control 6."""
    total = sum(rows.values()) + rows[min(rows)]
    fits = len(model.MODELS) - 1                 # one ablation has no net
    small_rows = sum(rows.values()) * fits + rows[min(rows)]
    out = {"small nets": small["seconds"] / small["rows"] * small_rows / 3600, "GRU": gru["seconds"] / gru["rows"] * total / 3600}
    return {**out, "together": sum(out.values())}


def of_members(time_of_gru: Mapping, blocks: Sequence[int]) -> dict[str, float]:
    """The GRUs are fitted one after another: without some of them the fit takes the seconds of the others."""
    return {"seconds": sum(time_of_gru["seconds"][str(block)] for block in blocks), "rows": time_of_gru["rows"]}


def of_nets(row: Mapping) -> dict[str, float]:
    """The small nets of a fit run side by side, so half of them need more than half the time: it is measured, not computed. The slower of the two levels counts."""
    return {"seconds": max(row["seconds"]), "rows": row["rows"]}


# -- the whole -------------------------------------------------------------------------------------------------------

def blocks(cost: Mapping[str, float]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The members of both nets: over 24 hours both have half as many, in every model."""
    both = nets.SMALL_BLOCKS, nets.GRU_BLOCKS
    return tuple(nets.HALVED[one] for one in both) if cost["together"] > MOST_HOURS else both


def items_of(names: Sequence[str], groups: Sequence[str]) -> list[str]:
    """The real items among the columns of the inputs. Flags follow from what is missing in these."""
    return [name for name, group in zip(names, groups) if group not in (FLAGS, OWN)]


def calibrate(w: World, rows: Mapping[int, int], saved: Callable[[str, Callable[[], dict]], dict], gru: nets.GruSettings = nets.GruSettings()) -> dict:
    """Section 9 from the grid to control 2. ``saved(name, make)`` gives what ``make`` returns, or what it returned before; ``rows``: of ``rows_of_study``."""
    targets = [planted(w, signal(w), level) for level in LEVELS]
    grid = [saved(f"grid_{n}", lambda s=s: one_setting(w, [target for target, _ in targets], s, nets.SMALL_BLOCKS)) for n, s in enumerate(GRID)]
    settings = settings_of(choose(grid))
    own = next(one for one in grid if settings_of(one["settings"]) == settings)

    def timed() -> dict:
        trial = Trial(w, planted(w, signal_of_bars(w), max(LEVELS))[0])
        return {"seconds": {str(s["block"]): s["seconds"] for s in trial.gru(nets.GRU_BLOCKS, gru)[1]}, "rows": len(trial.rows(nets.GRU_BLOCKS).stock)}

    time_of_gru = saved("time_of_gru", timed)
    small_blocks, gru_blocks = blocks(hours(of_nets(own), of_members(time_of_gru, nets.GRU_BLOCKS), rows))
    half = None if small_blocks == nets.SMALL_BLOCKS else saved("time_of_half", lambda: one_setting(w, [target for target, _ in targets], settings, small_blocks))
    first = {seed: saved(f"noise_{seed}", lambda seed=seed: noise_run(w, seed, settings, small_blocks, gru_blocks, gru)) for seed in NOISE}
    again: dict[int, dict] = {}
    if over := [item for item, one in judge_noise(first, again)["items"].items() if one["holds"] is None]:
        again = {seed: saved(f"noise_{seed}", lambda seed=seed: noise_run(w, seed, settings, small_blocks, gru_blocks, gru, over)) for seed in AGAIN}
    found = saved("planted", lambda: planted_run(w, settings, small_blocks, gru_blocks, gru))
    return {"items": items_of(w.names, w.groups), "drawn": [w.names[n] for n in drawn(w.names, w.groups)], "strength": [came for _, came in targets], "grid": grid, "time of the GRU": time_of_gru, "half the small nets": half,
            "rows of the study": {str(year): n for year, n in rows.items()}, "noise": {str(seed): one for seed, one in {**first, **again}.items()}, "planted": found}


def settings_of(given: Mapping) -> nets.Settings:
    return nets.Settings(**{**given, "hidden": tuple(given["hidden"])})


@dataclass(frozen=True)
class Chosen:
    """What the study takes from a calibration. Nothing in it is copied by hand: ``read`` applies the rules of section 9 to the results once more."""
    small: nets.Settings
    small_blocks: tuple[int, ...]
    gru_blocks: tuple[int, ...]
    cost: Mapping[str, float]                    # of the members that are left
    noise: Mapping
    problems: tuple[str, ...]


def read(said: Mapping, items: Sequence[str]) -> Chosen:
    """``items``: the real items of the study. One that only left the round since then changes nothing; a new one needs a new calibration. ``left out`` had too little coverage then, and has in the study."""
    small = settings_of(choose(said["grid"]))
    own = next(one for one in said["grid"] if settings_of(one["settings"]) == small)
    rows = {int(year): n for year, n in said["rows of the study"].items()}
    cost = hours(of_nets(own), of_members(said["time of the GRU"], nets.GRU_BLOCKS), rows)
    runs = {int(seed): one for seed, one in said["noise"].items()}
    noise_ = judge_noise({seed: runs[seed] for seed in NOISE if seed in runs}, {seed: runs[seed] for seed in AGAIN if seed in runs})
    halved, problems = blocks(cost), []
    if new := sorted(set(items) - set(said["items"]) - set(said["left out"])):
        problems.append(f"the calibration did not know these items: {new}")
    if noise_["holds"] is not True:
        problems.append(f"control 2: a learner finds something in pure noise: {[item for item, one in noise_['items'].items() if one['holds'] is not True]}")
    if weak := [name for name in model.LEARNERS if not said["planted"]["items"][name]["t"] >= LEAST_T]:
        problems.append(f"control 2: the planted signal is not found by {weak}")
    if halved[0] != nets.SMALL_BLOCKS:
        half = said.get("half the small nets")
        if not half or settings_of(half["settings"]) != small or any(len(epochs) != len(halved[0]) for epochs in half["epochs"]):
            problems.append("half the members are needed, and how long half the small nets take was not measured")
        else:
            cost = hours(of_nets(half), of_members(said["time of the GRU"], halved[1]), rows)
            if not cost["together"] <= MOST_HOURS:
                problems.append(f"with half the members the study still takes more than {MOST_HOURS} hours on the card")
    return Chosen(small, *halved, cost, noise_, tuple(problems))


__all__ = ["AGAIN", "BLEND", "Chosen", "GRID", "ITEMS", "LEVELS", "NOISE", "SEED", "Trial", "Unlabelled", "WithoutLabels", "World", "blocks", "calibrate", "choose", "daily", "drawn", "hours", "items_of", "judge_noise", "noise", "noise_run", "one_setting",
           "planted", "planted_run", "read", "rows_of_study", "settings_of", "signal", "signal_of_bars", "t_of_runs", "world"]
