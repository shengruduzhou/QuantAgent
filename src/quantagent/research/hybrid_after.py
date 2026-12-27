"""ALPHA_C37, section 8, last paragraph: where the net excess of the judged book came from. Written before any verdict was known to its author;
it decides nothing, is no trial, and nothing it returns is read by another program.

Everything holds stocks as the book does: drawn up on a signal day, bought at the next session's close, left alone until the close after the next
signal day, no costs. A stock whose prices end keeps its last one.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from quantagent.data.manifest import hash_file
from quantagent.research import alpha_result as result
from quantagent.research.alpha_books import eligible
from quantagent.research.alpha_steps import Store

#: the row of the item-by-item table (its list and number) that says which column is book equity over market value
BOOK_TO_MARKET = "HQZ B.2.2.1"
#: name -> what the eligible stocks are ordered by, and whether the fifth with the largest (1) or the smallest values (-1) is bought against the other end
STYLES = {"small size": ("market_cap", -1), "low volatility": ("ts_std(ret1, 60)", -1), "low turnover": ("ts_mean(turnover, 20)", -1),
          "reversal": ("close / delay(close, 20)", -1), "value": (BOOK_TO_MARKET, 1)}
#: what the list of price steps on which two sources differ must say of each stock and day; the last column names whom the third source supports
STEP_COLUMNS, THIRD = ("symbol", "trade_date", "step_ours", "step_second", "third_supports"), {"ours", "second", "none"}
#: verdicts of section 7, the better one first
BEST_FIRST = ("GOAL REACHED IN DEVELOPMENT", "EFFECTIVE", "CANNOT TELL", "CLOSED (this configuration)")
#: section 12, 2026-12-27, eleven readings, (6): the one row of the list of 2019-01 to 2025-08 to which the formula of the correction does not apply
NOT_FOR_THE_FORMULA = {("600145.SH", "2020-06-30"): "the panel books no share and no cash on that day, although the list has a step of ours; the stock was not traded from 2019-01-02 to 2020-06-29, so a book that "
                                                    "began in 2019 with cash cannot have bought it before. No number here depends on it"}
GATES_AS_JUDGED = "the gates were not computed again: the correction is added to the net excess, to both ends of its interval and to the difference of yearly growth, and nothing else changes"
PARTS, SIZES = 5, ("small", "middle", "large")
A_YEAR = result.SESSIONS * 100


def periods(days: Sequence[int], sessions: int) -> list[tuple[int, int, int]]:
    """Signal day, session of the purchase, last session held, which is that of the next purchase. The evaluator values a book up to its last purchase, so the last list has no period."""
    bought = [int(t) + 1 for t in days if t + 1 < sessions]
    return [(one - 1, one, later) for one, later in zip(bought, bought[1:])]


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


# -- known differences of the price steps (section 12) ----------------------------------------------------------

def step_differences(path: Path, manifest: Path) -> pd.DataFrame:
    """The complete list of the days on which the step of a stock's adjustment factor is another in the second source. ``manifest`` must name the very file. A row may lack a step, but not say something that is no step."""
    if hash_file(path) not in manifest.read_text(encoding="utf-8"):
        raise ValueError(f"{manifest} does not name this {path.name}")
    rows = pd.read_parquet(path)
    if lost := [name for name in STEP_COLUMNS if name not in rows]:
        raise ValueError(f"{path.name} lacks {lost}")
    rows = rows[list(STEP_COLUMNS)].assign(symbol=rows["symbol"].astype(str), trade_date=pd.to_datetime(rows["trade_date"]), **{name: rows[name].astype(float) for name in ("step_ours", "step_second")})
    if rows.empty or rows["trade_date"].isna().any() or rows.duplicated(["symbol", "trade_date"]).any() or not set(rows["third_supports"]) <= THIRD:
        raise ValueError(f"{path.name} is empty, has a stock twice on a day, a row without a day, or another word than {sorted(THIRD)}")
    steps = rows[["step_ours", "step_second"]]
    if not (steps.isna() | np.isfinite(steps) & (steps > 0)).all(axis=None):
        raise ValueError(f"{path.name} has a step that is no positive number")
    return rows.sort_values(["trade_date", "symbol"]).reset_index(drop=True)


def shares_brought(trades: pd.DataFrame, panel: pd.DataFrame, asked: pd.DataFrame) -> tuple[pd.Series, int]:
    """How many shares a book brought into each session of ``asked`` (symbol, trade_date), before its orders of that day and after what the day itself gave: the evaluator books a
    session in this order. Also how many shares the panel's bonus issues gave in all, a number that the evaluator wrote down as well.

    ``trades``: the orders of the evaluator. ``panel``: symbol, trade_date, ``ca_share_ratio``, ``delisting_writeoff`` of every stock in them."""
    filled = trades[trades["filled_quantity"] > 0]
    side = filled["side"].astype(str).str.lower().map({"buy": 1, "sell": -1})
    if side.isna().any():
        raise ValueError("an order that neither buys nor sells")
    given = panel[(panel["ca_share_ratio"] != 0) | panel["delisting_writeoff"].astype(bool)]
    asked = asked.reset_index(drop=True)
    events = pd.concat([pd.DataFrame({"symbol": given["symbol"], "day": given["trade_date"], "order": 0, "x": given["ca_share_ratio"].astype(float).where(~given["delisting_writeoff"].astype(bool), -1.0)}),
                        pd.DataFrame({"symbol": asked["symbol"], "day": asked["trade_date"], "order": 1, "x": asked.index.astype(float)}),
                        pd.DataFrame({"symbol": filled["symbol"], "day": pd.to_datetime(filled["trade_date"]), "order": 2, "x": side * filled["filled_quantity"]})]).sort_values(["symbol", "day", "order"], kind="stable")
    if not np.isfinite(events["x"]).all():
        raise ValueError("a share ratio or a quantity is missing")
    brought, bonus = np.zeros(len(asked)), 0
    for _, own in events.groupby("symbol", sort=False):
        held = 0
        for order, x in zip(own["order"], own["x"]):
            if order == 0 and x == -1.0:         # struck off: nothing is left
                held = 0
            elif order == 0:
                new = int(np.floor(held * x + 1e-9))
                held, bonus = held + new, bonus + new
            elif order == 1:
                brought[int(x)] = held
            else:
                held += int(x)
            if held < 0:
                raise ValueError("a book sold more than it had: these are not its orders, or not its panel")
    return pd.Series(brought, asked.index), bonus


def on_steps(rows: pd.DataFrame, nav: pd.Series, trades: pd.DataFrame, panel: pd.DataFrame, bonus_shares: int) -> dict:
    """What the known differences would change in the yearly return of one book: section 12, entry of 2026-12-27 on the price steps, (3).

    On every day of the list on which the third source does not support us ("none" included) and the book holds the stock: its weight that day x (step of the second source / ours - 1),
    added up over the days and put on a year as the net excess is. A step of ours that is too large gives a negative number. The weight is that of the shares brought into the day, those
    the step itself gave included, at the close, over the value of the book; what is bought at that close had no part in the step.

    A day on which the third source does not support us and the list lacks one of the two steps cannot be corrected: nobody knows by how much. It adds nothing to the number, is counted,
    and each one held is listed with its weight, so that a reader sees what the number leaves open.

    The panel books on a day of the list just what our step says, new shares or cash, and the formula rests on that. Of the 407 rows of 2019-01 to 2025-08 it holds for 406. One of them
    is 002017.SZ, 2019-02-28, which may look like an exception and is none: the cash of 2.2615 a share is our step at that day's ex-price of 11.58; only measured against the close of that
    day, 12.80, it seems to be 1.6 % off. The one row for which it does not hold is in ``NOT_FOR_THE_FORMULA``. ``bonus_shares``: what the evaluator wrote down; another number means other orders or another panel."""
    inside = rows[rows["trade_date"].between(nav.index[0], nav.index[-1])].reset_index(drop=True)
    if strange := sorted(set(inside["trade_date"]) - set(nav.index)):
        raise ValueError(f"the list has days on which the book has no value: {strange[:3]}")
    panel = panel[panel["trade_date"].isin(nav.index)]          # a session that the evaluator did not value gave nothing either
    shares, given = shares_brought(trades, panel, inside)
    if given != bonus_shares:
        raise ValueError(f"the bonus shares of the panel give this book {given}, the evaluator wrote down {bonus_shares}")
    close = panel.set_index(["symbol", "trade_date"])["close"].reindex(pd.MultiIndex.from_frame(inside[["symbol", "trade_date"]])).to_numpy(float)
    held = shares.to_numpy() > 0
    if not (np.isfinite(close[held]) & (close[held] > 0)).all():
        raise ValueError("a stock that is held has no price on a day of the list")
    weight = np.where(held, shares * np.where(held, close, 0.0), 0.0) / nav.reindex(inside["trade_date"]).to_numpy(float)
    against, known = (inside["third_supports"] != "ours").to_numpy(), inside[["step_ours", "step_second"]].notna().all(axis=1).to_numpy()
    each = np.where(held & against & known, weight * (inside["step_second"] / inside["step_ours"] - 1), 0.0)
    shown = inside.assign(trade_date=inside["trade_date"].dt.strftime("%Y-%m-%d"), weight=weight, correction=each)
    exception = pd.Series([NOT_FOR_THE_FORMULA.get(key) for key in zip(shown["symbol"], shown["trade_date"])], shown.index, dtype=object)
    return {"held, and the formula does not apply": shown[held & exception.notna()].to_dict("records"), "correction, pp a year": float(each.sum() * A_YEAR / len(nav)), "corrected": shown[held & against & known].to_dict("records"),
            "held, and the list lacks a step: not in the number": shown[held & against & ~known].drop(columns="correction").to_dict("records"),
            "rows": {"in the years of the book": len(inside), "the third source supports us": int((~against).sum()), "without one of the steps": int((against & ~known).sum()),
                     "with both steps, not held": int((against & known & ~held).sum()), "corrected": int((held & against & known).sum())}}


def with_correction(verdict: str, metrics: Mapping[str, object], book: Mapping[str, object], benchmark: Mapping[str, object]) -> dict:
    """The correction of the net excess, and whether the verdict of section 7 would be a worse one with it: then the conclusion has to say so. If it would be a better one only the
    number is given. The verdict stands either way. The number is added to the estimate, both ends of its interval and the difference of growth; the gates stay as they were judged.
    Worse goes from the goal to effective, to cannot tell, to closed. If a book held the stock to which the formula does not apply, there is no number to quote until the reason is known."""
    said = {"the gates": GATES_AS_JUDGED, "one row of the list is an exception": [f"{stock} {day}: {why}" for (stock, day), why in NOT_FOR_THE_FORMULA.items()], "main book": dict(book), "benchmark": dict(benchmark)}
    if held := [name for name, own in (("the main book", book), ("the benchmark", benchmark)) if own["held, and the formula does not apply"]]:
        return {"correction of the net excess, pp a year": None, **said, "the conclusion must say": f"no correction may be quoted: {' and '.join(held)} held a stock on a day to which the formula does not apply; find out why first"}
    more = book["correction, pp a year"] - benchmark["correction, pp a year"]
    own, gates_hold = metrics["net excess a year, pp"], all(gate["pass"] for gate in metrics["gates"].values())
    then = result.verdict(own["low"] + more, own["high"] + more, metrics["difference of yearly growth, pp"] + more, gates_hold)
    worse = BEST_FIRST.index(then) > BEST_FIRST.index(verdict)
    return {"correction of the net excess, pp a year": more, **said,
            "the conclusion must say": f"with this correction the verdict would be {then}, which is worse than {verdict}; the gates were not computed again" if worse else None}


__all__ = ["BEST_FIRST", "STEP_COLUMNS", "STYLES", "by_size", "on_steps", "on_styles", "periods", "shares_brought", "step_differences", "style_returns", "with_correction", "worth"]
