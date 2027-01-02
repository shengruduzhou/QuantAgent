"""The ST state of a session from two vendors' name lists of that session (ENG_ST36).

Rules: ``docs/research/preregistrations/ENG_ST36_preregistration.md`` §3. Session D is described
by the closing capture of D and by the first morning list after D. Every
session stands on its own two lists; nothing is carried from one to the next. Pure functions;
files and commands are in ``scripts/u0_st_two_lists.py``.

``lists`` and ``capture`` hold ``symbol, name, taken`` (China time), ``evening``.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from quantagent.data.ashare import st_sz_backup as backup
from quantagent.data.ashare.st_announcements import STATE_UNKNOWN, Calendar

REGISTRATION = "ENG_ST36"
EVIDENCE_ID = f"two_lists_{REGISTRATION}"
SOURCE = f"{REGISTRATION}: closing capture (Tencent) and morning name list (TickFlow) show the same state"
#: Shenzhen rows of a register read on a morning on which cninfo did not answer (§3.3).
REGISTER_EVIDENCE_ID = f"szse_register_{REGISTRATION}"
REGISTER_SOURCE = f"{REGISTRATION}: SZSE short-name register, read while cninfo did not answer"
CLOSE = pd.Timedelta(hours=15)
#: A morning list is one taken from 05:00 to before 06:00 China time: a later one may already show that day's names.
LIST_FROM, LIST_BY = pd.Timedelta(hours=5), pd.Timedelta(hours=6)
CAPTURES_FROM = pd.Timestamp("2026-12-22")                # the first closing capture (ENG_EOD5)
REPLAY_FROM = pd.Timestamp("2026-11-24")
LAST_SESSION = pd.Timestamp("2027-03-31")      # longer only by a dated amendment (§3.3)
#: §5: with less than this the replay cannot tell.
ENOUGH = {"both_lists": {"sessions": 3, "changes": 1}, "morning_list": {"sessions": 15, "changes": 10}}
MAX_CHANGES_WITHOUT_ROW = 0.1
#: Sessions on which a stock that the catch-up needs may lack a row: one such stock stops the prices of all.
MAX_SESSIONS_SHORT = {"both_lists": 0, "morning_list": 1}
_BEFORE_THE_MARK, _MARK = re.compile(r"^(?:XD|XR|DR|N|C)(?=S?\*?ST)"), re.compile(r"S?\*?ST")


def plain(name: object) -> str:
    """A short name without spaces, full-width forms and what an exchange day puts before the ST mark.

    Empty, which is no evidence, if ST stands anywhere else in it: nobody knows that form.
    """
    bare = _BEFORE_THE_MARK.sub("", re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name))).upper())
    return "" if "ST" in bare and not _MARK.match(bare) else bare


def morning_list(lists: pd.DataFrame, session, calendar: Calendar) -> pd.DataFrame:
    """The first morning list after ``session``, at the latest that of the next session's day."""
    session, following = pd.Timestamp(session), calendar.next_session_after(session)
    if following is None:
        return lists.iloc[:0]
    clock = lists["taken"] - lists["taken"].dt.normalize()
    own = lists[clock.ge(LIST_FROM) & clock.lt(LIST_BY) & lists["taken"].ge(session + CLOSE)
                & lists["taken"].lt(following + LIST_BY)]
    return own[own["taken"].eq(own["taken"].min())]


def of_the_evening(capture: pd.DataFrame, session) -> bool:
    """Were the quotes taken after the close, on the day of ``session`` itself?"""
    session = pd.Timestamp(session)
    return bool(len(capture) and capture["taken"].between(session + CLOSE, session + pd.Timedelta(days=1),
                                                         inclusive="left").all())


def shown(named: pd.DataFrame, session, calendar: Calendar) -> pd.Series:
    """symbol → under an ST name, where every list of ``named`` names it and all agree."""
    marks = backup.list_marks(named.assign(name=named["name"].map(plain)), session, calendar)
    return marks[marks.index.isin(named.loc[named["evening"], "symbol"])] if named["evening"].any() else marks


def state_rows(sessions, covered, marks: dict) -> pd.DataFrame:
    """One row per session and covered security; UNKNOWN without an entry in ``marks[session]``."""
    out = pd.MultiIndex.from_product([sorted(covered), sessions], names=backup.KEYS).to_frame(index=False)
    states = [marks[s].map(backup._BOOL_STATE).rename("state").rename_axis("symbol").reset_index().assign(trade_date=s)
              for s in sessions if s in marks]
    if not states:
        return out.assign(state=STATE_UNKNOWN)
    out = out.merge(pd.concat(states), on=backup.KEYS, how="left")
    return out.assign(state=out["state"].fillna(STATE_UNKNOWN))


def covered_on(table: pd.DataFrame, settled) -> set[str]:
    """Securities with a row on ``settled`` in the table of the last complete read."""
    starts, ends = pd.to_datetime(table["start_date"]), pd.to_datetime(table["end_date"])
    return set(table.loc[starts.le(pd.Timestamp(settled)) & ends.ge(pd.Timestamp(settled)), "symbol"])


# --- the replay (§5) ---------------------------------------------------------

def score(truth: pd.DataFrame, marks: dict, demanded: dict, halted: dict) -> dict:
    """``marks`` against ``truth`` (``symbol, trade_date, truth``, from the session before the first on).

    ``truth`` is missing where the register has no state: such a row is counted, never judged, and
    a change whose day it hides is counted apart. ``demanded`` and ``halted``: per session, the
    stocks without which the catch-up stops, and those that did not trade.
    """
    ordered = truth.sort_values(backup.KEYS).astype({"truth": "boolean"}).reset_index(drop=True)
    last = ordered.groupby("symbol")["truth"].ffill().groupby(ordered["symbol"]).shift(1)
    known, dated = ordered["truth"].notna(), ordered["truth"].groupby(ordered["symbol"]).shift(1).notna()
    changed = (known & last.notna() & ordered["truth"].ne(last)).fillna(False).astype(bool)
    hidden = int((changed & ~dated).sum())                  # between two states lie sessions without one
    judged = ordered.assign(last=last, known=known, changes=changed & dated)
    judged = judged[judged["trade_date"].isin(list(marks))]
    rows = state_rows(sorted(marks), judged["symbol"].unique(), marks)
    judged = judged.merge(rows, on=backup.KEYS, how="left")
    none, known = judged["state"].eq(STATE_UNKNOWN), judged["known"]
    wrong = known & ~none & judged["state"].ne(judged["truth"].map(backup._BOOL_STATE, na_action="ignore"))
    moved = ~known & ~none & judged["last"].notna() & judged["state"].ne(
        judged["last"].map(backup._BOOL_STATE, na_action="ignore"))
    flags = judged.assign(rows=known, no_row=known & none, wrong=wrong, changes_without_row=judged["changes"] & none,
                          unknown=~known, unknown_with_row=~known & ~none, exchange=judged["symbol"].str[-2:])
    counts = ["rows", "wrong", "no_row", "changes", "changes_without_row", "unknown", "unknown_with_row"]
    resting = [symbol in halted.get(day, ()) for symbol, day in zip(judged["symbol"], judged["trade_date"])]

    def totals(which) -> dict:
        return {c: int(which[c].sum()) for c in counts}

    def named(which) -> list[list[str]]:
        return [[r.symbol, str(r.trade_date.date()), r.state] for r in judged[which].itertuples()]
    return {"sessions": len(marks), **totals(flags), "changes_without_a_day": hidden + int(moved.sum()),
            "by_exchange": {name: totals(own) for name, own in flags.groupby("exchange")}, "halted": totals(flags[resting]),
            "demanded": {str(s.date()): len(demanded[s]) for s in sorted(marks)},
            "demanded_without_row": {str(s.date()): short for s in sorted(marks)
                                     if (short := sorted(demanded[s] - set(marks[s].index)))},
            "wrong_rows": named(wrong), "change_rows": named(judged["changes"]), "without_row": named(flags["no_row"]),
            "unknown_rows": named(~known)}


def most_still_wrong(changes: int) -> float | None:
    """With none of ``changes`` wrong: the largest share of wrong ones that 95 % confidence still allows."""
    return round(1 - 0.05 ** (1 / changes), 2) if changes else None


def verdict(parts: dict) -> str:
    """PASS, FAIL or CANNOT_TELL by T1 to T3; one wrong row fails however little was seen."""
    if any(part["wrong"] for part in parts.values()):
        return "FAIL"
    if any(parts[name][what] < least for name, needs in ENOUGH.items() for what, least in needs.items()) \
            or any(part["changes_without_a_day"] for part in parts.values()):
        return "CANNOT_TELL"
    good = all(len(part["demanded_without_row"]) <= MAX_SESSIONS_SHORT[name]
               and part["changes_without_row"] <= MAX_CHANGES_WITHOUT_ROW * part["changes"] for name, part in parts.items())
    return "PASS" if good else "FAIL"
