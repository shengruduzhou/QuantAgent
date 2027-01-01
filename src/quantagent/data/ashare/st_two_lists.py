"""The ST state of a session from two vendors' name lists of that session (ENG_ST36).

Rules: ``docs/research/preregistrations/ENG_ST36_preregistration.md`` §3. Session D is described
by the closing capture of D and by the first full name list taken after D's close. Every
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
CLOSE = pd.Timedelta(hours=15)
LIST_BY = pd.Timedelta(hours=6)          # on the next session's day: a later list may already show that session's names
REPLAY_FROM = pd.Timestamp("2026-11-24")
#: §5: with less than this the replay cannot tell.
ENOUGH = {"both_lists": {"sessions": 3, "changes": 1}, "morning_list": {"sessions": 15, "changes": 10}}
MAX_NO_ROW, MAX_CHANGES_WITHOUT_ROW = 0.005, 0.1
_BEFORE_THE_MARK = re.compile(r"^(?:XD|XR|DR|N|C)(?=S?\*?ST)")


def plain(name: object) -> str:
    """A short name without spaces, full-width forms and what an exchange day puts before the ST mark."""
    return _BEFORE_THE_MARK.sub("", re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name))).upper())


def morning_list(lists: pd.DataFrame, session, calendar: Calendar) -> pd.DataFrame:
    """The first full list after the close of ``session`` and before 06:00 on the next session's day."""
    session, following = pd.Timestamp(session), calendar.next_session_after(session)
    if following is None:
        return lists.iloc[:0]
    own = lists[lists["taken"].ge(session + CLOSE) & lists["taken"].lt(following + LIST_BY)]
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

def score(truth: pd.DataFrame, marks: dict) -> dict:
    """``marks`` against ``truth`` (``symbol, trade_date, truth``, from the session before the first on)."""
    ordered = truth.sort_values(backup.KEYS)
    before = ordered.groupby("symbol")["truth"].shift(1)
    judged = ordered.assign(changed=before.notna() & ordered["truth"].ne(before))
    judged = judged[judged["trade_date"].isin(list(marks))]
    rows = state_rows(sorted(marks), judged["symbol"].unique(), marks)
    judged = judged.merge(rows, on=backup.KEYS, how="left")
    none = judged["state"].eq(STATE_UNKNOWN)
    wrong = ~none & judged["state"].ne(judged["truth"].map(backup._BOOL_STATE))
    flags = judged.assign(rows=True, no_row=none, wrong=wrong, changes=judged["changed"],
                          changes_without_row=judged["changed"] & none, exchange=judged["symbol"].str[-2:])
    counts = ["rows", "wrong", "no_row", "changes", "changes_without_row"]

    def named(which) -> list[list[str]]:
        return [[r.symbol, str(r.trade_date.date()), r.state] for r in judged[which].itertuples()]
    return {"sessions": len(marks), **{c: int(flags[c].sum()) for c in counts},
            "by_exchange": flags.groupby("exchange")[counts].sum().astype(int).to_dict("index"),
            "wrong_rows": named(wrong), "change_rows": named(judged["changed"]), "without_row": named(none)}


def verdict(parts: dict) -> str:
    """PASS, FAIL or CANNOT_TELL by T1 to T3; one wrong row fails however little was seen."""
    if any(part["wrong"] for part in parts.values()):
        return "FAIL"
    if any(parts[name][what] < least for name, needs in ENOUGH.items() for what, least in needs.items()):
        return "CANNOT_TELL"
    good = all(part["no_row"] <= MAX_NO_ROW * part["rows"]
               and part["changes_without_row"] <= MAX_CHANGES_WITHOUT_ROW * part["changes"] for part in parts.values())
    return "PASS" if good else "FAIL"
