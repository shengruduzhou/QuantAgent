"""FUND_F33: what the two forward books are worth, from the committed lists. Rules only; no file is read here.

``docs/research/preregistrations/FUND_F33_preregistration.md`` sections 6, 8 and 11 fix every rule. Costs, fills,
dividends and taxes are those of the canonical evaluator, which is called and not repeated. This module holds what the
evaluator does not know: what a stock that left the market turned into, which gaps of the panel touch a book, and what
may be said about the distance of the two books after how many months. ``scripts/fund_forward_value.py`` runs it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date

import numpy as np
import pandas as pd

from quantagent.data.ashare import delisting_outcomes as outcomes_of
from quantagent.research import fund_c33_result as result

KEYS = ["symbol", "trade_date"]
SESSIONS_A_YEAR = 244                          # as the canonical evaluator annualises
TRACKING_ERROR = 5.2                           # section 8: the floor of sigma, percentage points a year
MIN_MONTHS_FOR_SIGMA = 6
TOO_EARLY_BEFORE = 0.25                        # years
LOOKS = {36: 2.188, 60: 1.695}                 # month of the look -> O'Brien-Fleming bound; together 5% one-sided
MISSED, WITHIN = 4, 12                         # this many lists missing within so many signals: the process has failed
MAX_FLAGGED = 0.01                             # of one list: names the evaluator drops on the signal day
ROUNDING = 0.02                                # CNY; a published previous close this near to ours is a rounding of the ex-day price
STUB = 0.01                                    # close of a stock on the day its cash is paid: the simulator refuses a zero

PASSED, CANNOT_TELL, CLOSED = "PASS", "CANNOT TELL", "CLOSED"
WORST_FIRST = (CLOSED, CANNOT_TELL, PASSED)

# -- readings of section 8, decided by the statistician on 2026-12-26 -------------------------------------------------
#: An upper limit of the anytime interval below zero ends the book, verdict CLOSED.
LOSS_BOUND_ENDS_THE_BOOK = True
#: A look is judged once: a panel corrected later changes the months, not the verdict; what the look would say now is shown beside it.
A_LOOK_IS_JUDGED_ONCE = True
#: Active return of the months before a book has its first list: both books are cash.
BEFORE_THE_FIRST_LIST = 0.0


class Unpriceable(ValueError):
    """A stock a book holds or wants cannot be priced. The message names stock, day and field, never a value."""


def consent(decision: Mapping | None, today: date) -> str | None:
    """The owner's yes to section 9 as a sentence for the access log, else ``None``."""
    if not decision or decision.get("answer") != "同意":
        return None
    try:
        day = date.fromisoformat(decision.get("answered") or "")
    except ValueError:
        return None
    return f"FUND_F33 section 9: the owner answered 同意 on {day}" if day <= today else None


def permission(decision: Mapping | None, today: date, month: int) -> str | None:
    """Why the value of the book's ``month`` (1 = its first) may be computed today, else ``None``."""
    if yes := consent(decision, today):
        return yes
    return f"FUND_F33 section 8: the planned look of month {month}" if month in LOOKS else None


# -- stocks that left the market -----------------------------------------------------------------------------------
def ratio_steps(outcome: pd.Series) -> list[tuple[pd.Timestamp, float]]:
    """(notice day, ratio) in order. Without ``ratio_steps`` the ratio counts from the first notice cited for it."""
    said = outcome.get("ratio_steps")
    if isinstance(said, list) and said:
        steps = sorted((pd.Timestamp(day), float(ratio)) for day, ratio in said)
        if steps[-1][1] != float(outcome["ratio"]) or not all(ratio > 0 for _, ratio in steps):
            raise Unpriceable(f"{outcome['symbol']}: ratio_steps do not end at the ratio of the outcome")
        return steps
    return [(min(pd.Timestamp(source["date"]) for source in outcome["sources"]), float(outcome["ratio"]))]


class LeavingNames:
    """The rows of a panel after the outcomes of section 11 have been written into it. The panel itself is not changed."""

    def __init__(self, panel: pd.DataFrame, outcomes: pd.DataFrame):
        self.panel, self.sessions = panel, pd.DatetimeIndex(np.sort(panel["trade_date"].unique()))
        self.outcomes = outcomes.set_index("symbol", drop=False)
        self.rows_of = panel.groupby("symbol").indices
        self.done: dict[str, pd.DataFrame] = {}
        self.treated: dict[str, dict] = {}

    def rows(self, symbol: str) -> pd.DataFrame:
        """Rows of one stock by day, with its outcome if it left inside the window."""
        if symbol not in self.done:
            own = self.panel.iloc[self.rows_of.get(symbol, [])].set_index("trade_date").sort_index()
            left = self.outcomes.loc[symbol] if symbol in self.outcomes.index else None
            if left is not None and len(own) and left["delisting_day"] >= self.sessions[0]:
                if left["kind"] == outcomes_of.ABSORBED:
                    own = self.absorbed(own, left)
                elif left["kind"] == outcomes_of.CASH_EXIT:
                    own = self.paid_out(own, left)
            self.done[symbol] = own
        return self.done[symbol]

    def absorbed(self, own: pd.DataFrame, left: pd.Series) -> pd.DataFrame:
        """Frozen after the last trading day, then a shadow of the acquirer: ``ratio`` of its shares under the old code."""
        symbol, by = left["symbol"], left["acquirer"]
        traded = own.index[~own["is_suspended"].astype(bool) & ~own["delisting_writeoff"].astype(bool)]
        last = left["last_trading_day"] if pd.notna(left["last_trading_day"]) else traded.max()
        if not (own.index <= last).any():
            raise Unpriceable(f"{symbol}: no row up to its last trading day {pd.Timestamp(last).date()}")
        if (traded > last).any():
            raise Unpriceable(f"{symbol}: traded after its last trading day {pd.Timestamp(last).date()}")
        after = self.sessions[self.sessions > last]
        if not len(after):
            return own
        theirs = self.rows(by)
        if theirs.empty:
            raise Unpriceable(f"{symbol}: its acquirer {by} has no row in the panel")
        shares_from = left["new_shares_trade_from"] if pd.notna(left["new_shares_trade_from"]) else pd.Timestamp.max
        kept = own.loc[own.index <= last]
        alive = own.loc[(own.index > last) & ~own["delisting_writeoff"].astype(bool)]
        frozen = pd.DataFrame([kept.iloc[-1]] * len(after), index=after).astype(own.dtypes.to_dict())
        frozen = frozen.assign(volume=0.0, amount=0.0, amount_measured=True, is_suspended=True, is_st=False, is_limit_up=False,
                               is_limit_down=False, suspension_status="TRUE", limit_up_status="NOT_TRADED", limit_down_status="NOT_TRADED",
                               gap_classification="SUSPENDED", ca_cash_per_share=0.0, ca_share_ratio=0.0, ca_basis="", delisting_writeoff=False)
        frozen["available_at"] = after + pd.Timedelta(hours=15)
        # its own dividends count until it is gone, the acquirer's from the day the new shares are there
        for column in ("ca_cash_per_share", "ca_share_ratio", "ca_basis"):
            frozen.loc[alive.index, column] = alive[column]
        last_close = alive["close"].reindex(after).ffill().fillna(kept["close"].iloc[-1])
        ratio = pd.Series(np.nan, index=after)
        for day, value in ratio_steps(left):
            ratio[after >= day] = value
        worth = (ratio * theirs["close"].reindex(self.sessions).ffill().reindex(after)).fillna(last_close)
        frozen[["open", "high", "low", "close"]] = np.repeat(worth.to_numpy()[:, None], 4, axis=1)
        there = after[after >= shares_from].intersection(theirs.index)
        shadow, factor = theirs.loc[there].copy(), ratio[there].to_numpy()
        for column in ("open", "high", "low", "close", "ca_cash_per_share"):
            shadow[column] = shadow[column] * factor
        shadow["volume"] = shadow["volume"] / factor
        out = pd.concat([kept, frozen.drop(there), shadow.assign(symbol=symbol)[own.columns]]).sort_index()
        self.treated[symbol] = {"kind": left["kind"], "acquirer": by, "frozen_from": str(after[0].date()),
                                "sessions_frozen": int(len(after) - len(there)), "shares_of_the_acquirer_from": str(there[0].date()) if len(there) else None}
        return out

    def paid_out(self, own: pd.DataFrame, left: pd.Series) -> pd.DataFrame:
        """The offered price as cash on the delisting day; what is left is written off the session after, as in every panel."""
        symbol, day = left["symbol"], left["delisting_day"]
        if left["currency"] != "CNY":
            raise Unpriceable(f"{symbol}: its cash exit is not in CNY")
        if day > self.sessions[-1]:
            return own
        paid = own.index[~own["delisting_writeoff"].astype(bool) & (own.index <= day)].max()
        if pd.isna(paid) or paid != self.sessions[self.sessions <= day][-1]:
            raise Unpriceable(f"{symbol}: no row on its delisting day {day.date()}")
        own = own.copy()
        own.loc[paid, "ca_cash_per_share"] += float(left["price"])
        own.loc[paid, "ca_basis"] = outcomes_of.CASH_EXIT
        own.loc[paid, ["open", "high", "low", "close"]] = STUB
        self.treated[symbol] = {"kind": left["kind"], "paid_on": str(paid.date())}
        return own

    def for_the_books(self, names: Collection[str]) -> pd.DataFrame:
        """Rows of ``names``, each as the evaluator shall see it."""
        # An acquirer's outcome is applied when it is asked for, so a chain of mergers ends at the last one.
        moved = [s for s in names if s in self.outcomes.index]
        for symbol in moved:
            self.rows(symbol)
        changed = [s for s in moved if s in self.treated]
        rest = self.panel[self.panel["symbol"].isin(set(names) - set(changed))]
        parts = [self.done[s].rename_axis("trade_date").reset_index()[self.panel.columns] for s in changed]
        return pd.concat([rest, *parts], ignore_index=True).sort_values(KEYS, kind="stable").reset_index(drop=True)

    def boundaries(self, declared: pd.DataFrame) -> pd.DataFrame:
        """The panel's changes of provider, and where a shadow begins."""
        ours = pd.DataFrame([{"symbol": s, "boundary_date": t["shares_of_the_acquirer_from"], "reason": f"shares of {t['acquirer']}"}
                             for s, t in self.treated.items() if t.get("shares_of_the_acquirer_from")])
        return pd.concat([declared.astype(object), ours], ignore_index=True).astype(str)


def wrong_write_offs(actions: pd.DataFrame, outcomes: pd.DataFrame) -> list[str]:
    """Write-offs of a held stock that no outcome of the kinds "worthless" or "cash exit" explains."""
    if not len(actions):
        return []
    gone = actions[actions["basis"].eq("delisting_writeoff")]
    kind = gone["symbol"].map(outcomes.set_index("symbol")["kind"]).fillna("not in the table")
    bad = ~kind.isin([outcomes_of.WORTHLESS, outcomes_of.CASH_EXIT])
    return [f"{s} {pd.Timestamp(d).date()} delisting outcome: {k}" for s, d, k in zip(gone["symbol"][bad], gone["trade_date"][bad], kind[bad])]


# -- lists -----------------------------------------------------------------------------------------------------------
def signals(lists: Mapping[pd.Timestamp, Collection[str]], last: pd.Timestamp, listed: pd.DataFrame) -> pd.DataFrame:
    """The evaluator's input for a value at the close of ``last``: every list before it, and the newest once more on ``last``.

    The evaluator values up to its last execution. The repeated list executes on the session after ``last``, which is
    cut off, and changes nothing before. ``listed``: the panel's rows of ``last``; the repeat leaves out who is gone.
    """
    days = sorted(day for day in lists if day < last)
    parts = [pd.DataFrame({"symbol": sorted(lists[day]), "trade_date": day}) for day in days]
    parts.append(pd.DataFrame({"symbol": sorted(set(lists[days[-1]]) & set(listed["symbol"])), "trade_date": last}))
    return pd.concat(parts, ignore_index=True).assign(alpha_score=0.0)


def flagged(rows: pd.DataFrame, lists: Mapping[pd.Timestamp, Collection[str]]) -> dict[str, list[str]]:
    """Names of each list that the evaluator will not buy, because the panel flags them on the signal day."""
    columns = [c for c in ("is_suspended", "is_st", "is_limit_up", "buy_excluded") if c in rows]
    out = {}
    for day, names in lists.items():
        today = rows[rows["trade_date"].eq(day) & rows["symbol"].isin(names)]
        if absent := sorted(set(names) - set(today["symbol"])):
            raise Unpriceable("; ".join(f"{s} {day.date()} no row on the signal day" for s in absent))
        if found := today.loc[today[columns].fillna(True).astype(bool).any(axis=1), "symbol"].tolist():
            out[str(day.date())] = found
    return out


def process_failed(expected: Sequence[pd.Timestamp], have: Collection[pd.Timestamp]) -> bool:
    missing = pd.Series([day not in have for day in expected], dtype=int)
    return bool(len(missing) and missing.rolling(WITHIN, min_periods=1).sum().max() >= MISSED)


# -- gaps of the panel that touch a book -------------------------------------------------------------------------------
def rounding_only(differences: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Differences from the published previous close that are the rounding of an ex-day price. On a day without a credit in
    our panel nothing was rounded: there a dividend is missing, however small."""
    credited = panel.loc[panel["ca_cash_per_share"].ne(0) | panel["ca_share_ratio"].ne(0), KEYS]
    booked = pd.MultiIndex.from_frame(differences[KEYS]).isin(pd.MultiIndex.from_frame(credited))
    apart = (pd.to_numeric(differences["ours"], errors="coerce") - pd.to_numeric(differences["published"], errors="coerce")).abs()
    return differences["check"].eq("previous_close") & apart.le(ROUNDING + 1e-9) & booked


def gaps_in_use(evidence: pd.DataFrame, held: pd.DataFrame, wanted: pd.DataFrame, ordered: pd.DataFrame, treated: Mapping[str, dict],
                last: pd.Timestamp) -> pd.DataFrame:
    """The rows of ``evidence`` (``symbol, trade_date, what``) that touch a book up to ``last``, with the reason in ``use``.

    ``held``: every day a book carried the stock into or out of; ``wanted``: signal and execution days of the lists;
    ``ordered``: days with an order. An undecided price limit matters on a day with an order only. A gap of an acquirer
    counts for the stock that stands for its shares; ``treated`` names an acquirer that left before those that depend on it.
    """
    e = evidence[evidence["trade_date"] <= last][[*KEYS, "what"]].assign(of=lambda t: t["symbol"])
    for symbol, how in treated.items():
        if by := how.get("acquirer"):
            theirs = e[e["symbol"].eq(by) & (e["trade_date"] >= pd.Timestamp(how["frozen_from"]))]
            e = pd.concat([e, theirs.assign(symbol=symbol)], ignore_index=True)
    def touches(days: pd.DataFrame) -> pd.Series:
        return pd.MultiIndex.from_frame(e[KEYS]).isin(pd.MultiIndex.from_frame(days[KEYS]))

    limit = e["what"].eq("limit_undecided").to_numpy()
    traded = touches(ordered)
    use = np.select([traded, ~limit & touches(held), ~limit & touches(wanted)], ["ordered", "held", "wanted"], "")
    return e.assign(use=use)[use != ""].reset_index(drop=True)


# -- what may be said ----------------------------------------------------------------------------------------------------
def by_month(returns: pd.DataFrame | None, months: pd.PeriodIndex) -> pd.Series:
    """``d_m`` for every month of the book. Months before the first list have none of their own."""
    if returns is None:
        return pd.Series(BEFORE_THE_FIRST_LIST, index=months)
    traded = months[months >= returns.index[0].to_period("M")]
    return result.monthly_active(returns, len(traded)).reindex(months, fill_value=BEFORE_THE_FIRST_LIST)


def distance(d: pd.Series, sessions: int) -> dict:
    """The main figure and the interval that holds at every time at once (section 8). Before a quarter of a year: only that."""
    years = sessions / SESSIONS_A_YEAR
    if years < TOO_EARLY_BEFORE:
        return {"too_early": True, "months": len(d)}
    realised = float(d.std(ddof=1) * 12 ** 0.5 * 100) if len(d) >= MIN_MONTHS_FOR_SIGMA else None
    sigma = max(TRACKING_ERROR, realised or 0.0)
    half = sigma * float(np.sqrt((2 * years + 1) / (2 * years ** 2) * np.log((2 * years + 1) / 0.01)))
    centre = float(d.mean() * 1200)
    return {"too_early": False, "months": len(d), "main_figure_pp_a_year": centre, "anytime_90": [centre - half, centre + half], "half_width": half,
            "sigma": sigma, "realised_tracking_error": realised, "years": years, "upper_limit_below_zero": centre + half < 0}


def look(d: pd.Series) -> dict:
    """The planned look at the month ``len(d)``: estimate, standard error, bounds and one of the three outcomes."""
    bound, floor = LOOKS[len(d)], TRACKING_ERROR / (len(d) / 12) ** 0.5
    drawn = result.standard_error(d)
    se, estimate = max(drawn, floor), float(d.mean() * 1200)
    low, high = estimate - bound * se, estimate + bound * se
    verdict = CLOSED if high < result.DELTA else PASSED if low > 0 else CANNOT_TELL
    return {"month": len(d), "estimate": estimate, "standard_error": se, "bootstrap_standard_error": drawn, "L": low, "U": high, "bound": bound,
            "verdict": verdict}


def distance_from(first: pd.Timestamp, ends: Sequence[pd.Timestamp], calendar: pd.DatetimeIndex) -> pd.Timestamp:
    """The month end from which the distance is shown to a book whose first orders are executed on ``first``."""
    return next(end for end in ends if ((calendar >= first) & (calendar <= end)).sum() / SESSIONS_A_YEAR >= TOO_EARLY_BEFORE)


def ended_by(one: dict) -> str | None:
    """The verdict of a look if it ends the book: closed, or the last look."""
    return one["verdict"] if one["verdict"] == CLOSED or one["month"] == max(LOOKS) else None


def look_rank(one: dict) -> tuple:
    return WORST_FIRST.index(one["verdict"]), one["estimate"]


def judge(d: pd.Series, sessions: int, failed: bool, counted: dict | None = None) -> dict:
    """One result: distance, the look if this is its month, and whether the book has ended with it.

    ``counted``: what this look said when it was judged. It stands; today's figures are ``look_recomputed``.
    A process that failed gives no verdict on the names, whatever a look says or said.
    """
    out = {"distance": distance(d, sessions), "process_failed": failed}
    if len(d) in LOOKS:
        out["look"] = look(d)
        if failed:
            out["look"]["verdict"] = CANNOT_TELL
        if counted:
            out |= {"look": counted, "look_recomputed": out["look"]}
    if failed:
        out["ended"] = CANNOT_TELL
    elif "look" in out and (verdict := ended_by(out["look"])):
        out["ended"] = verdict
    elif LOSS_BOUND_ENDS_THE_BOOK and out["distance"].get("upper_limit_below_zero"):
        out["ended"] = CLOSED
    return out


def worse(main: dict, other: dict) -> dict:
    """What counts when lists without an outside time are taken as missed (section 3): the worse of the two results."""
    def rank(one: dict) -> tuple:
        verdict = one.get("ended") or one.get("look", {}).get("verdict")
        return (WORST_FIRST.index(verdict) if verdict else len(WORST_FIRST), "ended" not in one, one["distance"].get("main_figure_pp_a_year", 0.0))
    return min(main, other, key=rank)


__all__ = ["BEFORE_THE_FIRST_LIST", "LOOKS", "LeavingNames", "MAX_FLAGGED", "Unpriceable", "by_month", "consent", "distance", "distance_from", "ended_by", "flagged", "gaps_in_use",
           "judge", "look", "look_rank", "permission", "process_failed", "ratio_steps", "rounding_only", "signals", "worse", "wrong_write_offs"]
