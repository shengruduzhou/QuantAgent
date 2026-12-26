"""ALPHA_C34, the second round: what it adds to the first (section 6 of its pre-registration).

The three first-published company items enter the last stage beside the library and the formulas the first round accepted, each
as a rank and a flag that it is missing; nothing is searched. For one of the two designs there are also a target of 20 and 60 days and a
limit on three styles. The steps themselves are those of ``alpha_steps`` and ``alpha_books``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED
from quantagent.data.ashare.gold_bridge import build_labels, carry_no_trade_prices, no_trade_mask
from quantagent.data.ashare.slow_characteristics import ITEMS
from quantagent.data.label_contract import read_labelled
from quantagent.factors.fields import UNITS, panel_rows
from quantagent.factors.formula import parse
from quantagent.portfolio.limited_selection import centred_percentile
from quantagent.research.alpha_books import eligible, signal_days
from quantagent.research.alpha_steps import EVERY, LAST_DAY, TEST_YEARS, TRAINING_FROM, Store, Training, label_rows, scores

#: what the last stage receives: the place of each item, and whether it is missing
FLAGS = tuple(f"missing_{name}" for name in ITEMS)
INPUTS = (*ITEMS, *FLAGS)
#: a place among fewer than this many stocks says too little (its standard error is up to 0.5 / 30 ** 0.5 = 0.09): then the middle
SMALLEST = 30
COMPARED = 0.95                                  # least share of the registered values that must have a counterpart
#: relative difference allowed there: the daily table has the decimals that the registered panel lost at line ends (at most
#: 9e-6 of an item) and is kept in float32 (6e-8); a corrected report or another day's price moves an item by far more
DIGITS = 1e-5
LONG = 60                                        # sessions of the label that the first round does not have
#: a missing value counts as the mean of the eligible stocks
STYLES = {"volatility": "ts_std(ret1, 60)", "turnover": "ts_mean(turnover, 20)", "momentum": "delay(close, 20) / delay(close, 250)"}
RISE = {"rise of 20 days": "close / delay(close, 20)"}                    # not limited, only reported
STYLE_SLACK = 0.05                               # chosen by tracking errors alone (ALPHA_C34 section 6)
#: the scores of the first round must come out again: a rank is 1 / 5,000, so the first limit means the same order
SAME, SAME_SHARE, SAME_AT_MOST = 1e-5, 0.999, 0.01


@dataclass(frozen=True)
class Design:
    horizons: tuple[int, int]
    styles: bool                                 # whether the lists have the limit on the styles


#: verdict of the first round -> what is run; any other verdict has no second round here
DESIGNS = {"EFFECTIVE": Design((5, 20), False), "CANNOT TELL": Design((20, LONG), True)}


class WithItems(Store):
    """The store of the first round, never written to, and a folder of its own for what is added."""

    def __init__(self, folder: Path, more: Path):
        super().__init__(folder)
        self.more = more

    def __getitem__(self, name: str) -> np.ndarray:
        own = self.more / f"{name}.npy"
        return np.load(own, mmap_mode="r") if own.exists() else super().__getitem__(name)

    def engine(self, first: int, last: int, every: int, device: str, names: Iterable[str] = UNITS):
        return super().engine(first, last, every, device, dict.fromkeys([*names, *INPUTS]))

    def add(self, name: str, x: np.ndarray) -> None:
        self.more.mkdir(parents=True, exist_ok=True)
        np.save(self.more / f"{name}.npy", x)


def quarters(table: pd.DataFrame, symbols: pd.Index, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Number of the quarter of the newest report, stocks x sessions, missing before the first report."""
    row, column = symbols.get_indexer(table["symbol"]), sessions.get_indexer(table["trade_date"])
    inside, out = (row >= 0) & (column >= 0), np.full((len(symbols), len(sessions)), np.nan, np.float32)
    out[row[inside], column[inside]] = (table["report_period"].dt.year * 4 + table["report_period"].dt.quarter)[inside]
    return out


def add_items(store: WithItems, values: Mapping[str, np.ndarray], quarter: np.ndarray, registered: pd.DataFrame) -> dict:
    """The six inputs of the items, their coverage, and the proof that the values are the first published ones of their day.

    ``values`` come from ``company_fields_loader.load`` and ``quarter`` from ``quarters``, stocks x sessions. An item enters as its
    place among the stocks of the universe whose newest report is of the same quarter, (rank - 0.5) / n - 0.5: profits of a first
    and of a fourth quarter are not compared, and among fewer than ``SMALLEST`` stocks each is in the middle. Beside it stands a
    flag that the value is missing. ``registered`` is the monthly panel of FUND_C33: wherever both name the same report and have a value, the values
    must agree to ``DIGITS``, so a table that is a session late or holds restated values does not pass. There may be fewer
    values (an overdue report, total assets that doubled or halved) but none beside an overdue report.
    """
    if any((np.isfinite(values[name]) & (values["report_overdue"] != 0)).any() for name in ITEMS):
        raise ValueError("a value stands beside an overdue report")
    row, column = store.symbols.get_indexer(registered["symbol"]), store.sessions.get_indexer(registered["trade_date"])
    inside = (row >= 0) & (column >= 0)
    then, row, column = registered[inside], row[inside], column[inside]
    same_report = quarter[row, column] == (then["report_period"].dt.year * 4 + then["report_period"].dt.quarter).to_numpy()
    compared, there, moves = 0, int(then[list(ITEMS)].notna().sum().sum()), []
    for name in ITEMS:
        now, before = values[name][row, column].astype(float), then[name].to_numpy(float)
        both = np.isfinite(now) & np.isfinite(before) & same_report
        compared += int(both.sum())
        moves.append(np.abs(now - before)[both] / np.maximum(np.abs(before[both]), 1e-12))
    moved = np.concatenate(moves)
    if n := int((moved > DIGITS).sum()):
        raise ValueError(f"{n} values differ from the first published values of the registered test")
    if compared < COMPARED * there or not there:
        raise ValueError(f"only {compared} of {there} values of the registered test can be compared")

    universe = np.asarray(store["universe"])
    row, column = np.nonzero(universe)
    own = pd.DataFrame({name: values[name][row, column] for name in ITEMS})
    groups = own.groupby([column, quarter[row, column]])
    place, size = groups.rank(), groups.transform("count")
    small = {name: round(float((size[name] < SMALLEST)[own[name].notna()].mean()), 5) for name in ITEMS}
    for name in ITEMS:
        grid = np.full(universe.shape, np.nan, np.float32)
        grid[row, column] = ((place[name] - 0.5) / size[name] - 0.5).where((size[name] >= SMALLEST) | own[name].isna(), 0.0)
        store.add(name, grid)
        store.add(f"missing_{name}", np.where(universe, np.isnan(grid), np.nan).astype(np.float32))
    return {"values compared with the registered test": compared, "of": there, "largest relative difference": float(moved.max()), "share of the values in too small a group": small,
            "share with a value": coverage(store)}


def coverage(store: WithItems) -> dict[str, dict]:
    """Share of the universe with a value on the signal days from the first training day, by year, time since listing and industry."""
    days = np.arange(store.windows[TEST_YEARS[0]].first, len(store.sessions), EVERY)
    traded = np.isfinite(store["close"])
    age = days - np.where(traded[:, 0], -10_000, traded.argmax(1))[:, None]                          # sessions since the first price in the store
    universe = np.asarray(store["universe"][:, days])
    by = {"year": np.broadcast_to(store.sessions.year[days].to_numpy(), universe.shape), "years since listing, 3 for more": np.clip(age // 250, 0, 3),
          "industry": store["industry"][:, days]}
    out: dict[str, dict] = {}
    for name in ITEMS:
        value = np.isfinite(store[name][:, days])[universe]
        out[name] = {kind: {int(k): round(float(value[key[universe] == k].mean()), 4) for k in np.unique(key[universe])} for kind, key in by.items()}
    return out


def long_labels(bars: pd.DataFrame, stored: pd.DataFrame, horizon: int = LONG) -> pd.DataFrame:
    """``stored`` (rows of the certified labels) with the label of ``horizon`` sessions and its exit, by the same rule.

    ``bars`` holds the raw closes and adjustment factors of the execution panel up to the last day that may be read. The 20-day
    label is built beside it and must equal the stored one in every row.
    """
    bars = bars[bars["gap_classification"].isin([GAP_TRADED, GAP_NO_TRADE])].reset_index(drop=True)
    bars["close"] = bars["close"] * bars["adjust_factor"]
    bars = carry_no_trade_prices(bars, no_trade_mask(bars[["volume"]]))
    made, _ = build_labels(bars[["symbol", "trade_date", "close"]], horizons=tuple(dict.fromkeys((20, horizon))), allow_unmeasured_limit_up=True,
                           last_exit=pd.Timestamp(LAST_DAY))
    out = stored.merge(made.drop(columns=["entry_close_t1", "entry_feasible", "label_withheld"]), on=["symbol", "trade_date"], how="left",
                       suffixes=("", "_again"), validate="one_to_one", indicator=True)
    known = stored["label_end_20d"].notna().to_numpy() & stored["label_end_20d"].le(LAST_DAY).to_numpy()
    ends = out["label_end_20d_again"].eq(out["label_end_20d"]).to_numpy() == known
    values = np.isclose(out["forward_return_20d_again"], out["forward_return_20d"], rtol=1e-9, atol=1e-12, equal_nan=True)
    if n := int((~(ends & values)).sum()):
        raise ValueError(f"{n} of {len(out)} labels of 20 sessions differ from the stored ones")
    return out[[*stored.columns, *(c for c in (f"forward_return_{horizon}d", f"label_end_{horizon}d") if c not in stored)]]


def add_long_label(store: WithItems, data: Path, labels: Path, seed: int | None = None) -> dict[str, int]:
    """The 60-day label in the cells where the first round has its labels. With a ``seed`` it is noise, as in the store of a rehearsal."""
    columns = ["symbol", "trade_date", "close", "volume", "adjust_factor", "gap_classification"]
    bars = panel_rows(data, str(TRAINING_FROM.date()), LAST_DAY, columns)
    rows = read_labelled(labels, ["symbol", "trade_date", "eligible_for_training", "entry_feasible", "forward_return_20d"],
                         filters=[("trade_date", ">=", TRAINING_FROM), ("trade_date", "<=", pd.Timestamp(LAST_DAY))])
    rows = long_labels(bars, rows[rows["symbol"].isin(bars["symbol"].unique())].reset_index(drop=True))
    if seed is not None:
        rows[f"forward_return_{LONG}d"] = np.random.default_rng(seed).normal(size=len(rows))
    grids = label_rows(rows, store.symbols, store.sessions, (LONG,))
    for name, grid in grids.items():
        store.add(name, grid)
    return {"rows": len(rows), "with a label": int(np.isfinite(grids[f"y{LONG}"]).sum())}


def valued(store: Store, phase: int) -> pd.DatetimeIndex:
    """The sessions on which the evaluator values a book of this phase: from the session after its first signal to the one after its last."""
    signals = signal_days(store, phase)
    signals = signals[signals + 1 < len(store.sessions)]         # the list of the very last session is never traded
    return store.sessions[signals[0] + 1:signals[-1] + 2]


def differences(got: np.ndarray, want: np.ndarray) -> dict[str, float]:
    gap = np.abs(got - want)
    return {"same": float((gap <= SAME).mean()), "largest": float(gap.max())}


def year_scores(store: WithItems, year: int, accepted: Sequence[str], first: dict[str, np.ndarray], design: Design,
                device: str = "cuda") -> tuple[dict[str, np.ndarray], dict]:
    """The scores of one test year with the items (``main``) and with their missing flags alone (``flags``), and the control: the
    same code without either gives the ``first`` round's again.

    The flags mostly say that a stock was listed less than two years ago; without ``flags`` that would be booked as the
    contribution of the financial reports. ``accepted`` are the formulas the main model of the first round took for this year.
    """
    own, training = {"second": [*accepted, *INPUTS], "flags": [*accepted, *FLAGS]}, Training(store, year, device)
    out = scores(training, {"main": list(accepted)} | (own if design.horizons == (5, 20) else {}))
    control = {model: differences(out[model], first[model]) for model in ("main", "ridge")}
    if any(c["same"] < SAME_SHARE or not c["largest"] <= SAME_AT_MOST for c in control.values()):
        raise ValueError(f"without the items the scores of {year} are not those of the first round: {control}")
    if "second" not in out:
        del training                             # its memory is needed for the other one
        out |= scores(Training(store, year, device, design.horizons), own)
    return {"main": out["second"], "flags": out["flags"]}, control


def styles(store: Store, device: str = "cuda", of: Mapping[str, str] = STYLES) -> dict[str, np.ndarray]:
    """The values the style limit (or a report on a list) looks at, on the sessions of the test years, each known on the evening of its session."""
    first, last = store.windows[TEST_YEARS[0]].test[0], store.windows[TEST_YEARS[-1]].test[1]
    engine = Store.engine(store, first, last, 1, device, ("ret1", "turnover", "close"))
    return {name: engine.signals(parse(text)).cpu().numpy() for name, text in of.items()}


def tilts(store: Store, book: Mapping[int, np.ndarray], values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """For each style and day of the list its mean percentile less that of the eligible stocks."""
    first, out = store.windows[TEST_YEARS[0]].test[0], {name: [] for name in values}
    for t, at in book.items():
        there = eligible(store, t)
        for name, x in values.items():
            out[name].append(float(centred_percentile(x[there, t - first])[np.isin(there, at)].mean()))
    return {name: np.array(found) for name, found in out.items()}


def largest_tilts(store: Store, book: Mapping[int, np.ndarray], values: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The largest of them on any day, whatever its sign."""
    return {name: float(np.abs(found).max()) for name, found in tilts(store, book, values).items()}


__all__ = ["DESIGNS", "Design", "FLAGS", "INPUTS", "ITEMS", "LONG", "RISE", "SMALLEST", "STYLES", "STYLE_SLACK", "WithItems", "add_items", "add_long_label", "coverage", "differences", "largest_tilts", "long_labels",
           "quarters", "styles", "tilts", "valued", "year_scores"]
