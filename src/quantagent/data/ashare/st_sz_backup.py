"""ST rows for the few sessions in which the Shenzhen exchange's register cannot be read.

Rules: ``docs/research/preregistrations/ENG_ST33_preregistration.md`` §3, Amendments A3 and A4.
The rows of all three exchanges are those of the unchanged ENG_ST31 forward register
(``st_forward``). This module decides whether they may be used, joins them to the
evidence table, and compares them once the Shenzhen register answers. Pure functions but
for the reading of a switch; files and commands are in ``scripts/u0_st_sz_backup.py``.

``rows`` always means ``symbol, trade_date, state`` (TRUE / FALSE / UNKNOWN) and
``truth`` means ``symbol, trade_date, truth`` (bool) from a register.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantagent.data.ashare import st_forward as fwd
from quantagent.data.ashare.st_announcements import STATE_TRUE, STATE_UNKNOWN, Calendar

REGISTRATION = "ENG_ST33"
MAX_SESSIONS = 10
LAST_SESSION = pd.Timestamp("2027-03-31")
FIRST_SESSION = pd.Timestamp("2026-07-27")          # first session of the forward register
EVIDENCE_ID = f"sz_backup_{REGISTRATION}"
SOURCE = f"{REGISTRATION} backup while the SZSE register is not read (TickFlow names + cninfo)"
PRE_OPEN = pd.Timedelta(hours=9, minutes=25)
KEYS = ["symbol", "trade_date"]

UNCOMPARED = "UNCOMPARED"
CONFIRMED = "CONFIRMED"                 # by what the column ``compared_with`` names
CONTRADICTED = "CONTRADICTED"
_BOOL_STATE = {True: STATE_TRUE, False: "FALSE"}


def _shenzhen(frame: pd.DataFrame) -> pd.Series:
    return frame["symbol"].str.endswith(".SZ")


def china_time(instant) -> pd.Timestamp:
    """Naive China time of a timezone-aware instant (a naive one is refused)."""
    stamp = pd.Timestamp(instant)
    if stamp.tzinfo is None:
        raise ValueError(f"{instant!r} has no time zone")
    return stamp.tz_convert(fwd.CST).tz_localize(None)


def settled_session(read_at, calendar: Calendar) -> pd.Timestamp:
    """Last session whose state a register read at ``read_at`` can vouch for."""
    stamp = china_time(read_at)
    day = stamp.normalize()
    side = "right" if stamp - day >= PRE_OPEN else "left"
    return calendar.sessions[calendar.sessions.searchsorted(day, side=side) - 1]


def interruption(settled, as_of, calendar: Calendar) -> pd.DatetimeIndex:
    calendar.require_covers(as_of)
    days = calendar.sessions
    return days[(days > pd.Timestamp(settled)) & (days <= pd.Timestamp(as_of))]


# ---------------------------------------------------------------------------
# Conditions (§3). Each returns reasons to refuse; empty = the condition holds.
# ---------------------------------------------------------------------------

def limit_problems(sessions: pd.DatetimeIndex) -> list[str]:
    out = []
    if len(sessions) > MAX_SESSIONS:
        out.append(f"session {len(sessions)} without the register; the limit is {MAX_SESSIONS}")
    if len(sessions) and sessions[-1] > LAST_SESSION:
        out.append(f"{REGISTRATION} covers sessions up to {LAST_SESSION.date()}")
    return out


def name_list_problems(taken_at, now, last_session) -> list[str]:
    if taken_at is None:
        return ["there is no name list"]
    taken, today = china_time(taken_at), china_time(now)
    if taken.normalize() != today.normalize() or taken > today:
        return [f"the newest name list is from {taken}, not from today"]
    if taken < pd.Timestamp(last_session) + PRE_OPEN:
        return [f"the name list of {taken} was taken before session {pd.Timestamp(last_session).date()} opened"]
    return []


def crawl_problems(markers: dict[str, dict | None], now, seen: dict[str, list[str]] | None) -> list[str]:
    """Was every announcement query answered in full?

    ``markers``: per query and month the record of ``u0_st_announcements._crawl_windows``, plus
    ``totals`` (the count each stored page states) and ``ids`` (its notices). The record alone
    calls an answer without any content complete. ``seen``: the ids earlier runs stored.
    """
    today, out = china_time(now).normalize(), []
    if seen is None:
        out.append("announcements: no record from today of the notices earlier runs saw")
    months: dict[str, list] = {}
    for tag, record in sorted(markers.items()):
        try:
            months.setdefault(tag[-6:], []).extend(record["totals"])
            if not record["totals"] or any(type(total) is not int for total in record["totals"]):
                out.append(f"announcements {tag}: an answer does not say how many notices there are")
            lost = sorted(set((seen or {}).get(tag, [])) - set(record["ids"]))
            if lost:
                out.append(f"announcements {tag}: {len(lost)} notices of an earlier run are gone, e.g. {lost[0]}")
            read = china_time(record["retrieved_at"]).normalize()
            until = pd.Timestamp(record["window"][1])
            month_end = pd.Timestamp(record["window"][0]) + pd.offsets.MonthEnd(0)
            if record["complete"] is not True:
                out.append(f"announcements {tag}: incomplete answer")
            elif not (until == month_end and read > until) and not (read == today and until >= min(today, month_end)):
                out.append(f"announcements {tag}: read on {read.date()} up to {until.date()}")
        except (TypeError, KeyError, ValueError):
            out.append(f"announcements {tag}: no readable record")
    out += [f"announcements {month}: every query says there are none"
            for month, totals in months.items() if not any(totals)]
    return out


def lost_changes(before: pd.DataFrame, after: pd.DataFrame) -> int:
    """Name changes of one register read that the next one no longer contains."""
    columns = ["code", "change_date", "name_before", "name_after"]
    merged = before[columns].drop_duplicates().merge(after[columns].drop_duplicates(), how="left",
                                                     indicator=True)
    return int(merged["_merge"].eq("left_only").sum())


def contradictions(rows: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Rows with a state that is not the register's (UNKNOWN contradicts nothing)."""
    both = rows[rows["state"].ne(STATE_UNKNOWN)].merge(truth, on=KEYS, how="inner")
    return both[both["state"].eq(STATE_TRUE) != both["truth"]].reset_index(drop=True)


def agreement_problems(rows: pd.DataFrame, truth: pd.DataFrame, settled) -> list[str]:
    settled, out = pd.Timestamp(settled), []
    past = truth[truth["trade_date"].le(settled)]
    if rows.merge(past, on=KEYS).empty:
        return ["there is nothing to compare with the last complete read"]
    wrong = contradictions(rows, past)
    if len(wrong):
        out.append(f"{len(wrong)} forward rows contradict the last complete read, e.g. "
                   f"{wrong['symbol'][0]} {wrong['trade_date'][0].date()}")
    ordered = truth.sort_values(KEYS)
    before = ordered.groupby("symbol")["truth"].shift(1)
    ahead = ordered[before.notna() & ordered["truth"].ne(before) & ordered["trade_date"].gt(settled)]
    seen = ahead.merge(rows, on=KEYS, how="left")
    missing = seen[seen["state"].eq(STATE_TRUE) != seen["truth"]
                   | ~seen["state"].isin([STATE_TRUE, "FALSE"])]
    out += [f"the last read already lists a change of {r.symbol} on {r.trade_date.date()} "
            "that the backup rows lack" for r in missing.itertuples()]
    return out


def monitor_problems(rows: pd.DataFrame, truth: pd.DataFrame, settled, calendar: Calendar, checks) -> list[str]:
    """ENG_ST31 §7 on today's Shenzhen rows and the last complete read."""
    rows = rows[_shenzhen(rows)]
    settled, first = pd.Timestamp(settled), rows.groupby("symbol")["trade_date"].min()
    past = truth[truth["trade_date"].le(settled) & truth["trade_date"].ge(truth["symbol"].map(first))]
    found = fwd.acceptance(fwd.evaluate_forward(rows, past, calendar, window=(FIRST_SESSION, settled)))
    return [f"ENG_ST31 monitor {c}: {found[c]['value']}, required {found[c]['threshold']}"
            for c in checks if not found[c]["pass"]]


def changed_history(table: pd.DataFrame, rows: pd.DataFrame, calendar: Calendar, *, as_of) -> list[str]:
    """Shanghai and Beijing spans of the table in force that today's rows do not reproduce."""
    today = fwd.rows_to_intervals(rows[~_shenzhen(rows) & rows["trade_date"].le(pd.Timestamp(as_of))],
                                  calendar, as_of=as_of, source="")
    keys = ["symbol", "start_date", "end_date", "is_st"]
    old = table.loc[~_shenzhen(table), keys].astype({"start_date": "datetime64[ns]", "end_date": "datetime64[ns]"})
    today = today[keys].astype(old.dtypes.to_dict())
    gone = old.merge(today, how="left", indicator=True).query("_merge == 'left_only'")
    if gone.empty:
        return []
    return [f"{len(gone)} Shanghai/Beijing spans of the last table are no longer computed, e.g. "
            f"{gone['symbol'].iloc[0]} from {gone['start_date'].iloc[0].date()}"]


def withdrawn(journal: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Published backup rows that today's computation does not reproduce."""
    seen = journal.merge(rows, on=KEYS, how="left")
    state = seen["is_st"].map(_BOOL_STATE)
    return seen[seen["state"].ne(state)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def covered_securities(master: pd.DataFrame, settled) -> set[str]:
    """Shenzhen A-shares for which the register table has a row on ``settled``."""
    settled = pd.Timestamp(settled)
    gone = pd.to_datetime(master["delisting_date"])
    return set(master.loc[master["exchange"].eq("SZSE") & master["security_type"].eq("A_share")
                          & pd.to_datetime(master["listing_date"]).le(settled)
                          & (gone.isna() | gone.gt(settled)), "symbol"].astype(str))


def evening_names(evidence: pd.DataFrame) -> pd.DataFrame:
    """The names of a published evening capture, as rows for :func:`list_marks` (A4).

    On an ex-date the quote service prints XD, XR or DR in front of the name.
    """
    return pd.DataFrame({"symbol": evidence["symbol"],
                         "name": evidence["security_name"].astype(str).str.replace(r"^\s*(?:XD|XR|DR)", "", regex=True),
                         "taken": max(china_time(t) for t in evidence["retrieved_at"].unique()), "evening": True})


def list_marks(lists: pd.DataFrame, session, calendar: Calendar) -> pd.Series:
    """symbol → was it under an ST name in ``session``, by the name lists that describe it.

    ``lists``: ``symbol, name, taken`` (China time), ``evening`` (from an evening capture, not
    a full name list). The lists of a session are those taken from its pre-open to the next
    one's. A security is left out unless each full list names it and all that name it agree.
    Without a full list the capture decides, and for a security that it does not name the
    first full list after the session.
    """
    session = pd.Timestamp(session)
    after = lists[lists["taken"].ge(session + PRE_OPEN)]
    own = after[after["taken"].lt(calendar.next_session_after(session) + PRE_OPEN)]
    captured, full = own.loc[own["evening"], "symbol"], own.loc[~own["evening"], "taken"].nunique()
    if not full:
        later = after[~after["evening"] & ~after["symbol"].isin(captured)]
        first = after.loc[~after["evening"], "taken"].min()
        own = pd.concat([own, later[later["taken"].eq(first)]])
    named = own[~own["name"].astype(str).str.strip().str.lower().isin(["", "nan", "none"])]
    seen = named.assign(marked=named["name"].map(fwd.is_marked)).groupby("symbol").agg(
        marked=("marked", "first"), answers=("marked", "nunique"), lists=("taken", "nunique"))
    expected = full + seen.index.isin(captured) if full else 1
    return seen.loc[seen["answers"].eq(1) & seen["lists"].eq(expected), "marked"].astype(bool)


def confirmed_by_list(state: pd.Series, marks: pd.Series) -> pd.Series:
    """Is a security's computed state the one its name shows? UNKNOWN and unnamed: no."""
    return state.eq(marks.map(_BOOL_STATE).reindex(state.index))


def backup_rows(rows: pd.DataFrame, sessions: pd.DatetimeIndex, covered: set[str], lists: pd.DataFrame,
                calendar: Calendar, journal: pd.DataFrame | None = None) -> pd.DataFrame:
    """The rows of the interruption, all exchanges: one per session and security.

    ``covered`` lists the Shenzhen securities; Shanghai and Beijing have the rows ENG_ST31
    computes. A new row needs the name lists to show the computed state both of its own
    session and of the last one; otherwise it is UNKNOWN. Rows published earlier are kept.
    """
    grid = pd.MultiIndex.from_product([sorted(covered), sessions], names=KEYS).to_frame(index=False)
    others = rows.loc[~_shenzhen(rows) & rows["trade_date"].isin(sessions), KEYS]
    out = pd.concat([grid, others], ignore_index=True).merge(rows, on=KEYS, how="left")
    states = out.pivot(index="symbol", columns="trade_date", values="state")
    good = pd.DataFrame({s: confirmed_by_list(states[s], list_marks(lists, s, calendar)) for s in sessions})
    good = good.apply(lambda own: own & good[sessions[-1]])
    keep = good.stack().reindex(pd.MultiIndex.from_frame(out[KEYS])).to_numpy()
    out["state"] = out["state"].where(keep, STATE_UNKNOWN)
    if journal is not None and len(journal):
        out = out.merge(journal[[*KEYS, "is_st"]], on=KEYS, how="left")
        out["state"] = out.pop("is_st").map(_BOOL_STATE).fillna(out["state"])
    return out


def splice(table: pd.DataFrame, rows: pd.DataFrame, calendar: Calendar, *, as_of) -> pd.DataFrame:
    """The table of the last complete read up to the first backup session, ``rows`` from there on.

    ``rows`` carry ``source`` and ``evidence_id``; a run of one state ends where these change.
    """
    first, kept = rows["trade_date"].min(), table.copy()
    kept[["start_date", "end_date"]] = kept[["start_date", "end_date"]].apply(pd.to_datetime)
    kept = kept[kept["start_date"].lt(first)]
    kept["end_date"] = kept["end_date"].clip(upper=first - pd.Timedelta(days=1))
    newest, backup = rows["trade_date"].max(), []
    for (source, evidence_id), own in rows.groupby(["source", "evidence_id"]):
        last = own["trade_date"].max()
        until = as_of if last == newest else calendar.next_session_after(last) - pd.Timedelta(days=1)
        backup.append(fwd.rows_to_intervals(own, calendar, as_of=until, source=source).assign(evidence_id=evidence_id))
    return pd.concat([kept, *backup], ignore_index=True)


def compare(journal: pd.DataFrame, truth: pd.DataFrame, settled) -> pd.DataFrame:
    """Journal with every uncompared row up to ``settled`` judged by ``truth``.

    ``truth["source"]`` names what a row is compared with: the Shenzhen register, which has
    a state for every row, or for Shanghai and Beijing the ENG_ST31 register of the day the
    exchange answered. A Shanghai or Beijing row without a state there stays uncompared.
    """
    out = journal.merge(truth.rename(columns={"source": "judge"}), on=KEYS, how="left")
    due = out["quality_status"].eq(UNCOMPARED) & out["trade_date"].le(pd.Timestamp(settled))
    if (due & out["truth"].isna() & _shenzhen(out)).any():
        raise ValueError("the register read gives no state for a published backup row")
    due &= out["truth"].notna()
    truth_due = out.loc[due, "truth"].astype(bool)
    out.loc[due, "register_is_st"] = truth_due
    out.loc[due, "compared_with"] = out.loc[due, "judge"]
    same = out.loc[due, "is_st"].astype(bool).eq(truth_due)
    out.loc[due, "quality_status"] = same.map({True: CONFIRMED, False: CONTRADICTED})
    return out.drop(columns=["truth", "judge"])


def decision_in(path: Path, registration: str) -> str:
    """The owner's decision that turns a rule on for this registration; empty while it is off."""
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return ""
    if not isinstance(config, dict) or not isinstance(config.get("decision"), str):
        return ""
    on = config.get("enabled") is True and config.get("registration") == registration
    return config["decision"].strip() if on else ""


# ---------------------------------------------------------------------------
# Journal: one row per published backup row, kept with the register's verdict
# ---------------------------------------------------------------------------

def with_status(journal: pd.DataFrame, status: str) -> pd.DataFrame:
    return journal[journal["quality_status"].eq(status)] if len(journal) else journal


def wrong_rows(journal: pd.DataFrame, registration: str | None = None) -> pd.DataFrame:
    """Contradicted rows, all or those of one registration, whose backup they have ended."""
    wrong = with_status(journal, CONTRADICTED)
    return wrong[wrong["registration"].eq(registration)] if registration and len(wrong) else wrong


def uncorrected(panel_path, wrong: pd.DataFrame) -> pd.DataFrame:
    """The wrong backup rows that the panel still holds with the wrong state."""
    if not len(wrong):
        return wrong
    panel = pd.read_parquet(panel_path, columns=[*KEYS, "is_st"],
                            filters=[("trade_date", ">=", wrong["trade_date"].min())])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    held = wrong.merge(panel.rename(columns={"is_st": "panel_is_st"}), on=KEYS, how="inner")
    return held[held["panel_is_st"].astype(bool).ne(held["register_is_st"].astype(bool))]
