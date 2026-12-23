"""Shenzhen ST rows for the few sessions in which the exchange's register cannot be read.

Rules: ``docs/research/preregistrations/ENG_ST33_preregistration.md`` §3. The rows are
the Shenzhen part of the unchanged ENG_ST31 forward register (``st_forward``). This
module decides whether they may be used, joins them to the evidence table, and
compares them with the register once it answers. Pure functions; files and commands
are in ``scripts/u0_st_sz_backup.py``.

``rows`` always means ``symbol, trade_date, state`` (TRUE / FALSE / UNKNOWN) and
``truth`` means ``symbol, trade_date, truth`` (bool) from a register read.
"""
from __future__ import annotations

import pandas as pd

from quantagent.data.ashare import st_forward as fwd
from quantagent.data.ashare.st_announcements import STATE_TRUE, STATE_UNKNOWN, Calendar

REGISTRATION = "ENG_ST33"
MAX_SESSIONS = 10
LAST_SESSION = pd.Timestamp("2027-03-31")
FIRST_SESSION = pd.Timestamp("2026-07-27")          # first session of the forward register
EVIDENCE_ID = f"sz_backup_{REGISTRATION}"
SOURCE = f"{REGISTRATION} backup for the SZSE register (TickFlow names + cninfo)"
PRE_OPEN = pd.Timedelta(hours=9, minutes=25)
KEYS = ["symbol", "trade_date"]

UNCOMPARED = "UNCOMPARED"
CONFIRMED = "CONFIRMED_BY_REGISTER"
CONTRADICTED = "CONTRADICTED_BY_REGISTER"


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


def crawl_problems(markers: dict[str, dict | None], now) -> list[str]:
    """``markers``: one record of ``u0_st_announcements._crawl_windows`` per query and month."""
    today, out = china_time(now).normalize(), []
    for tag, record in sorted(markers.items()):
        try:
            read = china_time(record["retrieved_at"]).normalize()
            until = pd.Timestamp(record["window"][1])
            month_end = pd.Timestamp(record["window"][0]) + pd.offsets.MonthEnd(0)
            if record["complete"] is not True:
                out.append(f"announcements {tag}: incomplete answer")
            elif not (until == month_end and read > until) and not (read == today and until >= min(today, month_end)):
                out.append(f"announcements {tag}: read on {read.date()} up to {until.date()}")
        except (TypeError, KeyError, ValueError):
            out.append(f"announcements {tag}: no readable record")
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
    if past.empty or rows.empty:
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


def withdrawn(journal: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Published backup rows that today's computation does not reproduce."""
    seen = journal.merge(rows, on=KEYS, how="left")
    state = seen["is_st"].map({True: STATE_TRUE, False: "FALSE"})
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


def backup_rows(rows: pd.DataFrame, sessions: pd.DatetimeIndex, covered: set[str],
                listed: set[str], journal: pd.DataFrame | None = None) -> pd.DataFrame:
    """The rows of the interruption, one per covered security and session.

    UNKNOWN where the forward register does not know, and where the name list lacks
    the security, unless the row was published earlier.
    """
    out = pd.MultiIndex.from_product([sorted(covered), sessions], names=KEYS).to_frame(index=False)
    out = out.merge(rows, on=KEYS, how="left")
    out["state"] = out["state"].where(out["symbol"].isin(listed)).fillna(STATE_UNKNOWN)
    if journal is not None and len(journal):
        out = out.merge(journal[[*KEYS, "is_st"]], on=KEYS, how="left")
        out["state"] = out.pop("is_st").map({True: STATE_TRUE, False: "FALSE"}).fillna(out["state"])
    return out


def splice(evidence: pd.DataFrame, rows: pd.DataFrame, calendar: Calendar, *, as_of) -> pd.DataFrame:
    """Evidence table with the Shenzhen rows from the first backup session on replaced."""
    first = rows["trade_date"].min()
    shenzhen = evidence["symbol"].str.endswith(".SZ")
    register = evidence[shenzhen].copy()
    register[["start_date", "end_date"]] = register[["start_date", "end_date"]].apply(pd.to_datetime)
    register = register[register["start_date"].lt(first)]
    register["end_date"] = register["end_date"].clip(upper=first - pd.Timedelta(days=1))
    backup = fwd.rows_to_intervals(rows, calendar, as_of=as_of, source=SOURCE)
    backup["evidence_id"] = EVIDENCE_ID
    return pd.concat([register, evidence[~shenzhen], backup], ignore_index=True)


def compare(journal: pd.DataFrame, truth: pd.DataFrame, settled) -> pd.DataFrame:
    """Journal with every uncompared row up to ``settled`` judged by the register."""
    out = journal.merge(truth, on=KEYS, how="left")
    due = out["quality_status"].eq(UNCOMPARED) & out["trade_date"].le(pd.Timestamp(settled))
    if out.loc[due, "truth"].isna().any():
        raise ValueError("the register read gives no state for a published backup row")
    truth_due = out.loc[due, "truth"].astype(bool)
    out.loc[due, "register_is_st"] = truth_due
    same = out.loc[due, "is_st"].astype(bool).eq(truth_due)
    out.loc[due, "quality_status"] = same.map({True: CONFIRMED, False: CONTRADICTED})
    return out.drop(columns="truth")


# ---------------------------------------------------------------------------
# Journal: one row per published backup row, kept with the register's verdict
# ---------------------------------------------------------------------------

def with_status(journal: pd.DataFrame, status: str) -> pd.DataFrame:
    return journal[journal["quality_status"].eq(status)] if len(journal) else journal


def wrong_rows(journal: pd.DataFrame) -> pd.DataFrame:
    """Contradicted rows of this registration; any of them has ended the backup."""
    wrong = with_status(journal, CONTRADICTED)
    return wrong[wrong["registration"].eq(REGISTRATION)] if len(wrong) else wrong


def uncorrected(panel_path, wrong: pd.DataFrame) -> pd.DataFrame:
    """The wrong backup rows that the panel still holds with the wrong state."""
    if not len(wrong):
        return wrong
    panel = pd.read_parquet(panel_path, columns=[*KEYS, "is_st"],
                            filters=[("trade_date", ">=", wrong["trade_date"].min())])
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    held = wrong.merge(panel.rename(columns={"is_st": "panel_is_st"}), on=KEYS, how="inner")
    return held[held["panel_is_st"].astype(bool).ne(held["register_is_st"].astype(bool))]
