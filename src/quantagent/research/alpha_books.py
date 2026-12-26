"""ALPHA_C33: from scores to lists of stocks, and what the lists look like (section 6 of the pre-registration)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.factors.formula import parse
from quantagent.portfolio.limited_selection import select
from quantagent.research.alpha_steps import EVERY, TEST_YEARS, Store
from quantagent.research.alpha_study import BETA

NAMES, BONUS, INDUSTRY_SLACK, SIZE_SLACK, BETA_RANGE = 250, 0.30, 0.05, 0.10, (0.9, 1.1)
TILT_GAP = 1e-3                                  # with limits on tilts the best list may take over ten minutes to prove; this costs at most 0.001 of the objective: the mean percentile of the list with the bonus for held stocks
PARTICIPATION, ADV_SESSIONS = 0.10, 20           # GOVERNANCE R4


def signal_days(store: Store, phase: int) -> np.ndarray:
    """Every fifth session of the test years, ``phase`` sessions after those of the main book; the list is traded a session later."""
    first = store.windows[TEST_YEARS[0]].first + phase
    days = np.arange(first, store.windows[TEST_YEARS[-1]].test[1] + 1, EVERY)
    return days[days >= store.windows[TEST_YEARS[0]].test[0]]


def eligible(store: Store, day: int) -> np.ndarray:
    """Positions of the benchmark's stocks: the universe without those at their upper limit, which the evaluator does not buy,
    and without those that have no measured turnover in ``ADV_SESSIONS`` sessions: how much of them can be bought is not known."""
    measured = (store["amount"][:, day - ADV_SESSIONS + 1:day + 1] > 0).any(axis=1)
    return np.flatnonzero(store["universe"][:, day] & (store["limit_up"][:, day] != 1) & measured)


def betas(store: Store, device: str = "cuda") -> np.ndarray:
    """Beta of every stock on the sessions of the test years, missing without 250 sessions of history."""
    first, last = store.windows[TEST_YEARS[0]].test[0], store.windows[TEST_YEARS[-1]].test[1]
    return store.engine(first, last, 1, device, ("ret1", "market_ret1")).signals(parse(BETA)).cpu().numpy()


def lists(store: Store, scores: np.ndarray, beta: np.ndarray, days: Sequence[int], *, names: int = NAMES,
          tilts: Mapping[str, np.ndarray] | None = None, slack: float = 0.0) -> dict[int, np.ndarray]:
    """Positions of the stocks to hold after each day, one list after the other. ``scores``, ``beta`` and each of ``tilts``:
    stocks x sessions of the test years. ``slack`` limits the tilts; the first round has none."""
    first, held, out = store.windows[TEST_YEARS[0]].test[0], np.zeros(len(scores), bool), {}
    industry, cap = store["industry"], store["market_cap"]
    for t in days:
        there = eligible(store, t)
        tercile = pd.qcut(pd.Series(cap[there, t]).rank(method="first"), 3, labels=False).to_numpy()
        chosen = select(scores[there, t - first], held[there], {"industry": (industry[there, t], INDUSTRY_SLACK), "size": (tercile, SIZE_SLACK)},
                        beta[there, t - first], names=names, bonus=BONUS, beta_range=BETA_RANGE,
                        tilts={name: (x[there, t - first], slack) for name, x in (tilts or {}).items()}, gap=TILT_GAP if tilts else 0.0)
        held = np.zeros(len(scores), bool)
        held[there[chosen]] = True
        out[int(t)] = there[chosen]
    return out


def as_rows(store: Store, book: dict[int, np.ndarray]) -> pd.DataFrame:
    """The file the evaluator reads."""
    return pd.DataFrame({"trade_date": np.repeat(store.sessions[list(book)], [len(v) for v in book.values()]),
                         "symbol": store.symbols[np.concatenate(list(book.values()))], "alpha_score": 0.0})


def not_bought(rows: pd.DataFrame, panel: Path) -> int:
    """How many listed names the evaluator would leave out: no row that day, or a state in which it does not buy."""
    states = ["is_suspended", "is_st", "is_limit_up", "buy_excluded"]
    there = pd.read_parquet(panel, columns=["symbol", "trade_date", *states], filters=[("trade_date", "in", list(rows["trade_date"].unique()))])
    found = rows[["symbol", "trade_date"]].merge(there, on=["symbol", "trade_date"], how="left")[states]
    return int((found.isna() | found.eq(True)).any(axis=1).sum())


def random_scores(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Scores that know nothing and change slowly from session to session, for a rehearsal."""
    news, out, kept = np.random.default_rng(seed).normal(size=shape), np.empty(shape), 0.96
    out[:, 0] = news[:, 0]
    for t in range(1, shape[1]):
        out[:, t] = kept * out[:, t - 1] + (1 - kept ** 2) ** 0.5 * news[:, t]
    return out


def shape(store: Store, book: dict[int, np.ndarray]) -> dict[str, float]:
    """What GOVERNANCE R4 limits, at the signals: the largest industry and name, the fewest names, and the capacity: on
    each day the capital at which the least traded name takes a tenth of its mean measured turnover of 20 sessions; of these
    the tenth percentile."""
    industry, amount, largest, capacity = store["industry"], store["amount"], [], []
    for t, at in book.items():
        largest.append(np.unique(industry[at, t], return_counts=True)[1].max() / len(at))
        capacity.append(np.nanmean(amount[at, t - ADV_SESSIONS + 1:t + 1], axis=1).min() * PARTICIPATION * len(at))
    sizes = [len(at) for at in book.values()]
    return {"industry": float(max(largest)), "name": 1 / min(sizes), "names": float(min(sizes)), "capacity": float(np.quantile(capacity, 0.1))}


__all__ = ["NAMES", "as_rows", "betas", "eligible", "lists", "not_bought", "random_scores", "shape", "signal_days"]
