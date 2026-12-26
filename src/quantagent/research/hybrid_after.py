"""ALPHA_C37, section 8, last paragraph: where the net excess of the judged book came from. Written before any verdict was known to its author;
it decides nothing, is no trial, and nothing it returns is read by another program.

Everything holds stocks as the book does: drawn up on a signal day, bought at the next session's close, left alone until the close after the next
signal day, no costs. A stock whose prices end keeps its last one.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from quantagent.research import alpha_result as result
from quantagent.research.alpha_books import eligible
from quantagent.research.alpha_steps import Store

#: the row of the item-by-item table (its list and number) that says which column is book equity over market value
BOOK_TO_MARKET = "HQZ B.2.2.1"
#: name -> what the eligible stocks are ordered by, and whether the fifth with the largest (1) or the smallest values (-1) is bought against the other end
STYLES = {"small size": ("market_cap", -1), "low volatility": ("ts_std(ret1, 60)", -1), "low turnover": ("ts_mean(turnover, 20)", -1),
          "reversal": ("close / delay(close, 20)", -1), "value": (BOOK_TO_MARKET, 1)}
PARTS, SIZES = 5, ("small", "middle", "large")
A_YEAR = result.SESSIONS * 100


def periods(days: Sequence[int], sessions: int) -> list[tuple[int, int, int]]:
    """Signal day, session of the purchase, last session held."""
    return [(int(t), int(t) + 1, min(int(later) + 1, sessions - 1)) for t, later in zip(days, [*days[1:], sessions]) if t + 1 < sessions - 1]


def worth(close: np.ndarray, at: np.ndarray, bought: int, last: int) -> np.ndarray:
    """Stocks x sessions from the purchase on: what one yuan in each has become."""
    prices = pd.DataFrame(np.asarray(close[:, bought - 1:last + 1])[at]).ffill(axis=1).to_numpy(float)[:, 1:]
    if not np.isfinite(prices).all():
        raise ValueError("a stock has no price on the signal day")
    return prices / prices[:, :1]


def style_returns(store: Store, days: Sequence[int], values: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Daily returns of one fifth less the other. ``values``: stocks x ``days``; a stock without a value is in neither."""
    close, out = store["close"], []
    for n, (t, bought, last) in enumerate(periods(days, len(store.sessions))):
        there, own = eligible(store, t), {}
        for name, x in values.items():
            known = there[np.isfinite(x[there, n])]
            order = known[np.argsort(x[known, n], kind="stable")]
            size = len(order) // PARTS
            if not size:
                raise ValueError(f"{name}: no values on {store.sessions[t].date()}")
            ends = [worth(close, part, bought, last).mean(0) for part in (order[-size:], order[:size])]
            top, bottom = (end[1:] / end[:-1] - 1 for end in ends)
            own[name] = STYLES[name][1] * (top - bottom)
        out.append(pd.DataFrame(own, store.sessions[bought + 1:last + 1]))
    return pd.concat(out)


def on_styles(excess: pd.Series, styles: pd.DataFrame) -> dict:
    """Least squares of the daily net excess on the five returns. What is left and what they explain add up to the net excess.

    Each interval comes from ``alpha_result.interval`` on the estimate plus its daily influence, so that the error of the slopes is in it."""
    x = styles.reindex(excess.index).fillna(0.0)                 # before the first purchase nobody holds anything
    if x.loc[styles.index[0]:].index.symmetric_difference(styles.index).size:
        raise ValueError("a style has a return on other days than the book")
    middle = x - x.mean()
    turn = np.linalg.inv(middle.T.to_numpy() @ middle.to_numpy() / len(x))
    slope = turn @ (middle.to_numpy() * excess.to_numpy()[:, None]).mean(0)
    rest = excess.to_numpy() - excess.mean() - middle.to_numpy() @ slope
    left = excess.mean() - x.mean().to_numpy() @ slope
    influence = rest[:, None] * (middle.to_numpy() @ turn)
    found = {"left without the styles, pp a year": result.interval(pd.Series(left + rest * (1 - middle.to_numpy() @ turn @ x.mean().to_numpy()), x.index)),
             "share of the variance explained": float(1 - rest.var() / excess.var(ddof=0)), "styles": {}}
    for n, name in enumerate(x):
        spread = result.interval(pd.Series(slope[n] + influence[:, n], x.index))
        found["styles"][name] = {"slope": {key: spread[key] / A_YEAR for key in ("estimate", "low", "high")}, "earned by the style, pp a year": float(x[name].mean() * A_YEAR),
                                 "explains, pp a year": float(slope[n] * x[name].mean() * A_YEAR)}
    return found


def by_size(store: Store, book: Mapping[int, np.ndarray], excess: pd.Series) -> dict:
    """The net excess by tercile of market value among the eligible stocks: for each the part from choosing stocks inside it, then the part from
    holding more or less of the terciles than there is, then what neither says: costs, whole lots, stocks that could not be traded."""
    close, cap, out = store["close"], store["market_cap"], []
    for t, bought, last in periods(list(book), len(store.sessions)):
        there, own = eligible(store, t), np.asarray(book[t])
        if not np.isin(own, there).all():
            raise ValueError(f"the list of {store.sessions[t].date()} holds stocks that are not eligible")
        third = pd.qcut(pd.Series(cap[there, t]).rank(method="first"), len(SIZES), labels=False).to_numpy()       # as the lists have it
        mine = worth(close, own, bought, last)
        everyone = worth(close, there, bought, last)
        share_of, rows = third[np.searchsorted(there, own)], {"sizes": 0.0}
        for n, name in enumerate(SIZES):
            own_part, whole_part = mine[share_of == n].sum(0), everyone[third == n].sum(0)
            weight, usual = (own_part / mine.sum(0))[:-1], (whole_part / everyone.sum(0))[:-1]
            theirs = whole_part[1:] / whole_part[:-1] - 1
            ours = own_part[1:] / own_part[:-1] - 1 if (share_of == n).any() else theirs
            rows |= {name: weight * (ours - theirs), f"{name}, share": weight}
            rows["sizes"] = rows["sizes"] + (weight - usual) * theirs
        out.append(pd.DataFrame(rows, store.sessions[bought + 1:last + 1]))
    daily = pd.concat(out)
    if not daily.index.isin(excess.index).all():
        raise ValueError("a list is held on a day on which the book has no value")
    daily = daily.reindex(excess.index).fillna(0.0)
    parts = daily[[*SIZES, "sizes"]].assign(rest=lambda d: excess - d.sum(axis=1))
    names = {**{name: f"chosen among the {name} third" for name in SIZES}, "sizes": "weights of the three thirds", "rest": "costs and all else"}
    return {"parts, pp a year": {text: result.interval(parts[name]) for name, text in names.items()},
            "mean share of the book": {name: float(daily.loc[out[0].index[0]:, f"{name}, share"].mean()) for name in SIZES},
            "parts by year, pp of that year": {int(year): {names[name]: float(own[name].sum() * 100) for name in names} | {"net excess": float(excess[own.index].sum() * 100)}
                                               for year, own in parts.groupby(parts.index.year)}}


__all__ = ["STYLES", "by_size", "on_styles", "periods", "style_returns", "worth"]
