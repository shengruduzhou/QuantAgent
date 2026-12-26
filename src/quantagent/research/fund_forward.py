"""FUND_F33: the frozen rules of FUND_C33 applied to one signal day outside its sample.

``docs/research/preregistrations/FUND_F33_preregistration.md`` decides what this may be used for.
``fund_c33.build_market`` refuses every day after 2025-08-29 and keeps doing so. The market of a
forward signal is built here, from the twenty sessions that end on it, and nothing later. Cells,
score, selection and every threshold are those of ``fund_c33``; that both ways give the same names
is measured on the registered months (``scripts/fund_forward.py prove``), not assumed.

Nothing in this module computes a return.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from quantagent.data.ashare import slow_characteristics
from quantagent.data.ashare.eod_snapshot import HALTED
from quantagent.data.ashare.industry_sw import industry_codes
from quantagent.data.ashare.share_capital import shares_asof
from quantagent.research import fund_c33 as rules

WINDOW = 20                                    # sessions behind average turnover and days traded, FUND_C33 section 4.1
PRICE_COLUMNS = ["symbol", "trade_date", "close", "amount", "is_suspended", "is_st", "is_limit_up"]
OPENING_AUCTION = pd.Timedelta(hours=9, minutes=15)         # Shanghai time: orders of the next session start here
CLOSE = pd.Timedelta(hours=15)
SHANGHAI = "Asia/Shanghai"
#: The exchanges opened on 1990-12-19. The vendor prints 1970-01-01 for a name that is not listed yet.
FIRST_LISTING = pd.Timestamp("1990-12-19")
#: Section 4. The first two are those of gate 2 of FUND_C33; they look at coverage, never at the names chosen.
MIN_SCORED, MIN_SCORED_THIRD, EXPLAIN_BELOW = 0.85, 0.70, 0.97
MIN_SESSION_ROWS = 0.95                        # of the names listed on a session, in the rows used for it
MAX_SHARE_GAP = 0.01                           # share table of another day against the evening's capture


# -- the calendar ----------------------------------------------------------------------------
def next_session(day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    later = sessions[sessions > day]
    if day not in sessions or later.empty:
        raise ValueError(f"{day.date()} is not a trading session with a known successor")
    return later[0]


def deadline(day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """Up to this moment a list of ``day`` counts as made on time."""
    return (next_session(day, sessions) + OPENING_AUCTION).tz_localize(SHANGHAI)


def month_ends(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of every month; the calendar's last month is left out, it may be incomplete."""
    months = sessions.to_period("M")
    ends = pd.Series(sessions, index=sessions).groupby(months).max()
    return pd.DatetimeIndex(ends[ends.index < months[-1]])


def window(day: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return sessions[sessions <= day][-WINDOW:]


# -- rows in the shape of the certified panel --------------------------------------------------
def rows_of_capture(bars: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """One evening's published capture. A halted name is valued at its previous close.

    A price limit nobody printed blocks the name, as an unknown state does in the certified panel.
    """
    held = evidence.loc[evidence["trading_status"].eq(HALTED), ["symbol", "trade_date", "prev_close"]]
    halted = held.rename(columns={"prev_close": "close"}).assign(amount=0.0, is_suspended=True)
    rows = pd.concat([bars[["symbol", "trade_date", "close", "amount"]].assign(is_suspended=False), halted], ignore_index=True)
    if rows["symbol"].duplicated().any():
        raise ValueError("a name is both traded and halted in the capture")
    facts = evidence.set_index("symbol")
    if missing := sorted(set(rows["symbol"]) - set(facts.index)):
        raise ValueError(f"the capture has no evidence row for {missing[:5]}")
    limit = rows["symbol"].map(facts["limit_up"])
    return rows.assign(is_st=rows["symbol"].map(facts["risk_warning"]).astype(bool),
                       is_limit_up=~rows["is_suspended"] & ~(rows["close"] < limit - 1e-6))[PRICE_COLUMNS]


def rows_of_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Vendor bars of a session before the signal: only the turnover of such a session is used."""
    return bars[["symbol", "trade_date", "close", "amount"]].assign(is_suspended=False, is_st=False, is_limit_up=False)


def listing_dates(master: pd.DataFrame, instruments: pd.DataFrame) -> pd.DataFrame:
    """Listing date of every name: the security master's, else that of a dated vendor list.

    Placeholders are unknown, so the name stays out until a date is known.
    """
    vendor = instruments.loc[instruments["instrument_type"].eq("stock"), ["symbol", "code", "listing_date"]]
    both = pd.concat([master[["symbol", "code", "listing_date"]].assign(source="security_master"), vendor.assign(source="tickflow")])
    both["listing_date"] = pd.to_datetime(both["listing_date"]).where(lambda d: d >= FIRST_LISTING)
    both["unknown"] = both["listing_date"].isna()
    return (both.sort_values(["symbol", "unknown"], kind="stable").drop_duplicates("symbol")
            .drop(columns="unknown").reset_index(drop=True))


def rows_per_session(rows: pd.DataFrame, listing: pd.DataFrame, delisted: dict[str, pd.Timestamp]) -> dict[pd.Timestamp, float]:
    """Share of the names listed on each session that have a row for it: half a market is not a session."""
    since = pd.to_datetime(listing.loc[listing["symbol"].str.fullmatch(rules.A_SHARE)].set_index("symbol")["listing_date"]).dropna()
    until = pd.to_datetime(since.index.to_series().map(delisted))
    out = {}
    for day, names in rows.groupby("trade_date")["symbol"]:
        expected = since.index[(since <= day) & ~(until <= day)]
        out[day] = float(expected.isin(names).mean()) if len(expected) else 0.0
    return out


def unlike_the_capture(shares: pd.DataFrame, evidence: pd.DataFrame, signal: pd.Timestamp) -> list[str]:
    """Names whose total shares in the table differ by more than ``MAX_SHARE_GAP`` from the evening's."""
    seen = evidence.set_index("symbol")["total_shares"].dropna()
    ours = shares_asof(shares, pd.DatetimeIndex([signal]), seen.index, "total_shares")[0]
    return seen.index[np.abs(ours / seen.to_numpy(float) - 1) > MAX_SHARE_GAP].tolist()


def without_industry_row(market: rules.Market, listing: pd.DataFrame, industry: pd.DataFrame, vendor_codes: Iterable[str]) -> list[str]:
    """Listed names old enough for the book that the vendor classifies and our table does not know: a lost mapping."""
    since = pd.to_datetime(market.symbols.to_series().map(listing.set_index("symbol")["listing_date"]))
    old = (market.signals[0] - since).dt.days.ge(rules.MIN_AGE_DAYS).to_numpy()
    lost = market.symbols.str[:6].isin(list(vendor_codes)) & ~market.symbols.isin(industry["symbol"])
    return market.symbols[market.listed[0] & old & lost].tolist()


# -- one signal day ----------------------------------------------------------------------------
def day_market(rows: pd.DataFrame, signal: pd.Timestamp, execution: pd.Timestamp, listing: pd.DataFrame,
               industry: pd.DataFrame, shares: pd.DataFrame) -> rules.Market:
    """Section 4.1 of FUND_C33 for one day, from the rows of the ``WINDOW`` sessions that end on it."""
    f = rows[rows["symbol"].str.fullmatch(rules.A_SHARE)]
    sessions = pd.DatetimeIndex(np.sort(f["trade_date"].unique()))
    if len(sessions) != WINDOW or sessions[-1] != signal or execution <= signal:
        raise ValueError(f"the rows must hold the {WINDOW} sessions that end on {signal.date()}; they hold {len(sessions)}, "
                         f"the last is {sessions[-1].date() if len(sessions) else None}")
    if f.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("two rows for one name and day")
    symbols = pd.Index(np.sort(f["symbol"].unique()))
    i, j = sessions.get_indexer(f["trade_date"]), symbols.get_indexer(f["symbol"])

    def wide(values, fill, kind) -> np.ndarray:
        out = np.full((len(sessions), len(symbols)), fill, kind)
        out[i, j] = values
        return out

    listed = wide(True, False, bool)
    amount = np.nan_to_num(wide(f["amount"], 0.0, "f8"))
    suspended, st, limit_up = (wide(f[c].fillna(False).astype(bool), False, bool) for c in ("is_suspended", "is_st", "is_limit_up"))
    traded = listed & ~suspended & (amount > 0)
    day = pd.DatetimeIndex([signal])
    cap = shares_asof(shares, day, symbols, "total_shares")[0] * wide(f["close"], np.nan, "f8")[-1]
    code, names = industry_codes(industry, day, symbols)
    since = pd.to_datetime(listing.drop_duplicates("symbol").set_index("symbol")["listing_date"].reindex(symbols))
    age = (np.datetime64(signal) - since.to_numpy()) / np.timedelta64(1, "D")
    cut = pd.Series(np.where(listed[-1], cap, np.nan)).quantile(rules.SIZE_CUT)
    eligible = (traded[-1] & ~st[-1] & ~limit_up[-1] & (age >= rules.MIN_AGE_DAYS) & (cap >= cut)
                & (amount.mean(axis=0) >= rules.MIN_ADV) & (traded.sum(axis=0) >= rules.MIN_TRADED) & (code[0] >= 0))
    return rules.Market(day, pd.DatetimeIndex([execution]), symbols, cap[None], code, names, eligible[None], listed[-1:], sessions)


def day_items(market: rules.Market, reports: pd.DataFrame, readings: pd.DataFrame) -> dict[str, np.ndarray]:
    """The three characteristics, from what had been published by the signal day."""
    day = market.signals[0]
    known = [t[t["available_at"] <= day] for t in (reports, readings)]
    panel = slow_characteristics.signal_panel(rules.panel_keys(market), *known)
    if (panel["fundamentals_available_at"] > panel["trade_date"]).any():
        raise ValueError("a characteristic is dated before its report")
    return rules.on_grid(market, panel, rules.ITEMS)


def scored(market: rules.Market, items: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(names with a score, number of characteristics) before anything is chosen."""
    count = np.isfinite(np.stack([items[name][0] for name in rules.ITEMS])).sum(axis=0)
    use = market.eligible[0] & (count >= rules.MIN_ITEMS)
    return use, np.where(use, count, 0)


def day_books(market: rules.Market, items: dict[str, np.ndarray], held: Iterable[str]) -> rules.Books:
    """Sections 2 and 4 of FUND_C33 for one day; ``held`` names the previous list."""
    use, count = scored(market, items)
    if not use.any():
        raise ValueError(f"no scored name on {market.signals[0].date()}")
    cell = rules.cells(market.industry[0], market.cap[0], use)
    score = rules.composite(np.stack([items[name][0] for name in rules.ITEMS]), cell)
    chosen = np.zeros(len(use), bool)
    chosen[rules.select(cell, score, market.symbols.isin(list(held)))] = True
    return rules.Books(use[None], cell[None], score[None], chosen[None], count[None])


def _share(part: np.ndarray) -> float | None:
    return round(float(part.mean()), 4) if part.size else None


def coverage(market: rules.Market, items: dict[str, np.ndarray]) -> dict:
    """What a list of this day would rest on: counts and shares only, before any name is chosen."""
    eligible, (use, count) = market.eligible[0], scored(market, items)
    if eligible.sum() < 3:
        raise ValueError(f"only {int(eligible.sum())} eligible names on {market.signals[0].date()}")
    third = pd.qcut(market.cap[0, eligible], 3, labels=False)
    industry = np.array(market.industries)[market.industry[0, eligible]]
    by_industry = pd.Series(use[eligible]).groupby(industry).mean()
    out = {"listed": int(market.listed[0].sum()), "eligible": int(eligible.sum()), "scored": int(use.sum()),
           "scored_share": _share(use[eligible]), "scored_share_by_size_third": [_share(use[eligible][third == k]) for k in range(3)],
           "lowest_industry": [by_industry.idxmin(), round(float(by_industry.min()), 4)],
           "item_share": {name: _share(np.isfinite(items[name][0, eligible])) for name in rules.ITEMS},
           "two_items_only_share": _share(count[use] == 2)}
    if out["scored_share"] < EXPLAIN_BELOW:
        out["why_below_97_percent"] = {
            "without_a_score": int((eligible & ~use).sum()), "by_industry": pd.Series(industry[~use[eligible]]).value_counts().head(5).to_dict(),
            "lacking": {name: int((eligible & ~use & ~np.isfinite(items[name][0])).sum()) for name in rules.ITEMS}}
    return out


def too_thin(found: dict) -> list[str]:
    """Why no list may be made from this coverage (section 4); empty when it may."""
    problems = []
    if found["scored_share"] < MIN_SCORED:
        problems.append(f"{found['scored_share']:.1%} of the eligible names have a score; the floor is {MIN_SCORED:.0%}")
    problems += [f"size third {k + 1}: {share:.1%} have a score; the floor is {MIN_SCORED_THIRD:.0%}"
                 for k, share in enumerate(found["scored_share_by_size_third"]) if share < MIN_SCORED_THIRD]
    return problems


def chosen_facts(books: rules.Books) -> dict:
    count, chosen = books.items_held[0], books.chosen[0]
    return {"selected": int(chosen.sum()), "cells": int(books.cell[0].max() + 1), "two_items_only_share_selected": _share(count[chosen] == 2)}


__all__ = ["MIN_SESSION_ROWS", "PRICE_COLUMNS", "WINDOW", "chosen_facts", "coverage", "day_books", "day_items", "day_market", "deadline",
           "listing_dates", "month_ends", "next_session", "rows_of_bars", "rows_of_capture", "rows_per_session", "scored", "too_thin",
           "unlike_the_capture", "window", "without_industry_row"]
