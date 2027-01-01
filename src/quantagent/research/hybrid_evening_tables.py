"""The raw tables behind an evening of the hybrid: the registered files up to the last day of the study, and after it other files that go on where they end.

A registered file counts up to the end of the study and no further, whatever it holds after it. What goes on is named in one file, ``{table: {"files": [{"path", "sha256"}], "fetched up to": "2027-01-07T22:04:00+08:00"}}``:
a file there has the columns and types of the registered one and only rows that came after its end. A day after that end is made only if every table is named and reaches it (``TABLES``), and with them the
small table of the ex-days that are not simply the vendor's (``EX_DAYS``); no builder falls back on an older state. An event table also names its ``"missing sessions"``, and the margin numbers say when
their last seventy days were ``"checked whole"``. Some sources may be behind: then what they would have said is missing on the day, and rule 3 of section 12 says whether it is scored.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quantagent.data.manifest import hash_file
from quantagent.factors import company_items, fields
from quantagent.research.alpha_steps import LAST_DAY

END = pd.Timestamp(LAST_DAY)


#: the first point of the third supplement to rule 3 of ALPHA_C37 section 12
DIVIDENDS = "当晚的分红送转表到次日 09:15 仍没有取全的，不打分"


class Refused(Exception):
    """Something that nobody has agreed to yet, or that is not there. ``code``: with what the program ends (``scripts/hybrid_evening.py``); 8 unless a class below says otherwise, somebody has to change something."""
    code = 8


class Incomplete(Refused):
    """The tables do not reach the day: it may be asked for again when they do."""
    code = 4


def _a_day(x: object) -> pd.Timestamp | None:
    """A calendar day written as 2026-12-31, and nothing else."""
    try:
        return pd.Timestamp(x) if isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x) else None
    except ValueError:
        return None


def may_read(day: pd.Timestamp, said: Mapping) -> None:
    """``said``: configs/hybrid_evening.json. Days up to the end of the study are free. A later one needs the owner's decision: the word "yes", a name in ``decided_by``, the days ``decided_on`` and ``up_to``
    written as 2026-12-31; and it lies within ``up_to``. Anything else is no decision."""
    if day <= pd.Timestamp(LAST_DAY):
        return
    who, until = said.get("decided_by"), _a_day(said.get("up_to"))
    if not (said.get("decision") == "yes" and isinstance(who, str) and who.strip() and _a_day(said.get("decided_on")) is not None and until is not None):
        raise Refused(f"{day.date()} lies after {LAST_DAY}: the owner has not decided that the hybrid may be given such a day")
    if day > until:
        raise Refused(f"{day.date()} lies after {until.date()}, the last day of the owner's decision")


@dataclass(frozen=True)
class Table:
    """One raw table. ``when``: the column by which a row belongs to the time before or after the end of the registered file. ``keys``: what names a row. ``sessions``: it has rows of every session.
    ``late``: the source may be behind, which makes values missing; without it a day cannot be made at all. It names the day on which a row was published or traded. ``read``: how the time of a fetch becomes the last day that it answers for (``answers_for``)."""
    file: str
    when: str
    keys: tuple[str, ...]
    sessions: bool = False
    late: str = ""
    read: str = "evening"


DAILY, EVENT = ("symbol", "trade_date"), "available_at"
REPORT = ("symbol", "report_period")
#: every table that the model rests on. ``flows/``: the folder of the flow tables, which may lie elsewhere. The trading calendar is not among them: the registered one runs to the end of 2027
TABLES: dict[str, Table] = {
    "panel": Table(fields.PANELS["2016-01-04"], "trade_date", DAILY, sessions=True, read="close"),                   # also the splits, from its column ca_share_ratio
    "bars": Table("u0/panel/daily_bars_raw.parquet", "trade_date", DAILY, sessions=True, read="close"),
    "adjust_factors": Table("u0/pit/adjust_factors.parquet", EVENT, ("symbol", "effective_date"), read="close"),
    "measured_turnover": Table("u0/second_source/measured_turnover.parquet", EVENT, DAILY, read="close"),
    "master": Table("u0/security_master.parquet", "listing_date", ("symbol",), read="close"),                        # a new stock, or an old one that was delisted after the end
    "shares": Table("u0/pit/share_capital/share_capital.parquet", EVENT, ("symbol", "effective_date"), read="monthly"),
    "industry": Table("u0/pit/industry_sw/industry_sw.parquet", EVENT, ("symbol", "start_date"), read="monthly"),
    "dividends": Table("u0/pit/corporate_actions.parquet", "ex_date", ("symbol", "ex_date")),
    "reports": Table("u0/fundamentals/v6_20261226a/periodic_reports.parquet", EVENT, REPORT, late="ann_date"),
    "readings": Table("u0/fundamentals/v6_20261226a/first_reported_values.parquet", EVENT, REPORT, late="ann_date"),
    "rests": Table("u0/fundamentals/rests_20261226b/figures.parquet", EVENT, ("announcementId", "field"), late="ann_date"),
    "margin": Table("flows/margin.parquet", EVENT, DAILY, late="trade_date", read="margin"),
    "block_trades": Table("flows/block_trades.parquet", EVENT, (*DAILY, "rank_of_day"), late="trade_date"),
    "unusual": Table("flows/unusual.parquet", EVENT, (*DAILY, "reason_code"), late="trade_date"),
    "institutions": Table("flows/institutions.parquet", EVENT, (*DAILY, "reason"), late="trade_date"),
    "holders": Table("flows/holders.parquet", EVENT, ("symbol", "notice_date", "first_trade", "last_trade", "holder", "direction", "shares"), late="notice_date"),
    "intraday": Table(fields.MINUTES, EVENT, DAILY, late="trade_date", read="close"),
    "holder_counts": Table("u0/fundamentals/holders_v5/holders.parquet", EVENT, REPORT, late="ann_date"),
}
#: the fields that say 0 where an event table has no row. They say it only of a session whose answer was fetched
EVENT_FIELDS = {"block_trades": ("block_amount", "block_discount", "block_institutions_bought", "block_institutions_sold"), "unusual": ("unusual_day", "unusual_bought", "unusual_sold"),
                "institutions": ("institutions_bought", "institutions_sold"), "holders": ("holders_change",)}
#: rule (5) of the supplement, China time: from when on a fetch counts for its own day. The margin numbers of a session are published before the next one opens
EVENING, CLOSE, MARGIN = pd.Timedelta(hours=22), pd.Timedelta(hours=15, minutes=30), pd.Timedelta(hours=9)
EVENT_SESSIONS = 60                             # the second supplement, point (2): the sessions in which the missing days of the event tables are counted, the evening's own among them
#: rule (7): one row per stock and ex-day after the end of the study for which the vendor had shown no step that evening. It replaces the one of the evening before
EX_DAYS = "ex_days"
EX_COLUMNS = ("symbol", "ex_date", "treated", "close_before", "reference_price", "step_exchange", "step_terms", "cash_per_share", "new_shares_per_share", "reason", "first_seen", "retrieved_at")
UNRESOLVED, KNOWN = "unresolved", "known since"
TREATED = ("stand-in", "stand-in after the fifth session", UNRESOLVED, KNOWN)


@dataclass(frozen=True)
class Later:
    """What goes on with one table: its files with their sha256, and the time in China up to which the source has been read completely: that at which the last complete fetch began, or an earlier one if
    it asked for earlier days only. For a table that is read whole once a month, that of the whole reading. ``missing``: of an event table the sessions that its source had not published, or not wholly.
    ``checked``: of the margin numbers when the last seventy days were last held against a new reading."""
    files: Mapping[Path, str]
    up_to: pd.Timestamp
    missing: tuple[pd.Timestamp, ...] = ()
    checked: pd.Timestamp | None = None


def _own_keys(name: str) -> set[str]:
    return {"files", "fetched up to"} | ({"missing sessions"} if name in EVENT_FIELDS else {"checked whole"} if name == "margin" else set())


def _some_days(x: object) -> tuple[pd.Timestamp, ...] | None:
    """Calendar days in their order, none of them twice."""
    days = [_a_day(one) for one in x] if isinstance(x, list) else [None]
    return tuple(days) if None not in days and days == sorted(set(days)) else None


def a_time(x: object) -> pd.Timestamp | None:
    """A time in China written as 2027-01-07T22:04:00+08:00, and nothing else: never a day alone, and never an hour of which nobody knows where."""
    try:
        return pd.Timestamp(x[:-6]) if isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00", x) else None
    except ValueError:
        return None


def read_more(said: Mapping) -> dict[str, Later]:
    """The file that ``--more`` names, by its form alone; nothing that it names is opened."""
    wrong, out = [f"{name}: no such table" for name in said if name not in (*TABLES, EX_DAYS)], {}
    for name in set(said) & {*TABLES, EX_DAYS}:
        one = said[name] if isinstance(said[name], Mapping) else {}
        listed, up_to = one.get("files"), a_time(one.get("fetched up to"))
        missing, checked = _some_days(one.get("missing sessions", [])), a_time(one.get("checked whole"))
        if missing is None or (name == "margin") != (checked is not None) or not isinstance(listed, list) or not all(isinstance(f, Mapping) and isinstance(f.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256"))) for f in listed) or up_to is None or set(one) != _own_keys(name):
            own = {"missing sessions": ', "missing sessions": ["2027-01-05"]', "checked whole": ', "checked whole": "2027-01-02T10:20:00+08:00"'}
            wrong.append(f'{name}: not {{"files": [{{"path", "sha256"}}], "fetched up to": "2027-01-07T22:04:00+08:00"{"".join(own[key] for key in own if key in _own_keys(name))}}}')
            continue
        out[name] = Later({Path(f["path"]): f["sha256"] for f in listed}, up_to, missing, checked)
        if len(out[name].files) != len(listed):
            wrong.append(f"{name}: a file is named twice")
    if wrong:
        raise Refused(f"the file of later tables cannot be used: {'; '.join(sorted(wrong))}")
    return out


def moments(x: pd.Series) -> pd.Series:
    """A column of times, which some tables keep as text."""
    return x if pd.api.types.is_datetime64_any_dtype(x) else pd.to_datetime(x, format="ISO8601")


def _joined(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    return parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class Raw:
    """The raw tables of the study up to ``end`` and, in ``more`` by the names of ``TABLES``, what goes on after it. Nothing in ``more`` is opened while the owner has not decided, and none of it is needed
    for a day up to ``end``."""
    data: Path
    flows: Path
    calendar: Path
    decision: Mapping
    more: Mapping[str, Later] = field(default_factory=dict)
    end: pd.Timestamp = END                      # another one only to prove that two parts of a table give what the whole one gives
    entered: pd.Timestamp | None = None          # until when the source had entered a row of the holders' trades; 22:00 of the day, and another time only to see what was entered late

    def path(self, name: str) -> Path:
        file = TABLES[name].file
        return self.flows / file.removeprefix("flows/") if file.startswith("flows/") else self.data / file

    def until(self, day: pd.Timestamp) -> pd.Timestamp:
        """22:00 of the last day on which a registered file counts."""
        return min(day, self.end) + fields.DECISION

    def rest(self, name: str) -> list[Path]:
        out = list(self.more[name].files) if name in self.more else []
        if out:
            may_read(self.end + pd.Timedelta(days=1), self.decision)
        return out

    def later(self, name: str, day: pd.Timestamp, columns: Sequence[str] | None = None) -> list[pd.DataFrame]:
        """The rows of the files that go on, up to ``day``: by the day of the row where that is what the table goes by, else by what was public at 22:00. Of a day for which the fetch does not answer
        (``answers_for``) none is read, even if some are there: what was not fetched completely counts as not fetched. Of the trades of large shareholders those that the source had entered by 22:00 (rule 10),
        so that a fetch of the next morning gives what one at 22:05 gave; where it does not say when, the time at which we read the row."""
        when, late, entry = TABLES[name].when, TABLES[name].late, ("vendor_entry", "retrieved_at") if name == "holders" else ()
        out = []
        for path in self.rest(name) if day > self.end else ():
            frame = pd.read_parquet(path, columns=None if columns is None else list(dict.fromkeys([*columns, when, *([late] if late else []), *entry])))
            frame = frame[moments(frame[when]) <= day + fields.DECISION]
            if late:
                frame = frame[moments(frame[late]) <= self.answers_for(name)]
            if entry:
                read = pd.to_datetime(frame["retrieved_at"], format="ISO8601", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
                frame = frame[moments(frame["vendor_entry"]).fillna(read) <= (self.entered or day + EVENING)]
            out.append(frame if columns is None else frame[list(columns)])
        return [x for x in out if len(x)]

    def known(self, name: str, day: pd.Timestamp, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """The rows of a table that were public at 22:00 of ``day``; for a table that goes by the day of its rows, those up to it."""
        may_read(day, self.decision)
        when = TABLES[name].when
        return _joined([pd.read_parquet(self.path(name), columns=columns, filters=[(when, "<=", self.until(day))]), *self.later(name, day, columns)])

    def panel(self, first: str, last: pd.Timestamp, columns: Sequence[str]) -> pd.DataFrame:
        """The rows of the certified panels from ``first`` to ``last``, by the registered reader, which refuses the quarantined windows, and behind them those of the panel that goes on."""
        may_read(last, self.decision)
        parts = [fields.panel_rows(self.data, first, str(min(last, self.end).date()), list(columns))] if pd.Timestamp(first) <= self.end else []
        for rows in self.later("panel", last, columns):
            parts.append(rows[rows["symbol"].str.fullmatch(fields.A_SHARE) & (rows["trade_date"] >= first)])
        return _joined(parts)

    def splits(self, day: pd.Timestamp) -> pd.DataFrame:
        """The ex-days with bonus or converted shares; the registered reader has those of the panels up to the end of the study."""
        known = company_items.read_splits(self.data)
        return _joined([known[known["trade_date"] <= self.end], *(x[x["ca_share_ratio"] > 0] for x in self.later("panel", day, list(known)))])

    @cached_property
    def membership(self) -> pd.DataFrame:
        """Every industry of every stock. Where the registered file ends with one that is still in force and a later row follows, it ends on the day before that one starts, as the builder of the table writes it."""
        known = pd.read_parquet(self.path("industry"))
        known = known[known["available_at"] <= self.until(self.end)]
        rest = [pd.read_parquet(p) for p in self.rest("industry")]
        if not rest:
            return known
        following = known["symbol"].map(pd.concat(rest).groupby("symbol")["start_date"].min())
        return _joined([known.assign(end_date=known["end_date"].where(known["end_date"].notna() | following.isna(), following - pd.Timedelta(days=1))), *rest])

    @cached_property
    def listed(self) -> pd.Series:
        """Listing days by stock, each of them the day on which it is known."""
        known = pd.read_parquet(self.path("master"), columns=["symbol", "listing_date"])
        known = known[known["listing_date"] <= self.end] if self.rest("master") else known
        master = _joined([known, *(pd.read_parquet(p, columns=["symbol", "listing_date"]) for p in self.rest("master"))]).drop_duplicates("symbol")
        return pd.to_datetime(master.set_index("symbol")["listing_date"])

    @cached_property
    def sessions(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.read_parquet(self.calendar, columns=["trade_date", "is_open"]).query("is_open")["trade_date"]).sort_values().unique()

    def newest(self) -> pd.Timestamp | None:
        """The last session in the daily bars that go on; None when there are none, which is so for every day of the study."""
        days = [pd.read_parquet(p, columns=["trade_date"])["trade_date"].max() for name in ("panel", "bars") for p in self.rest(name)]
        return max(days) if days else None

    def shares(self, day: pd.Timestamp) -> pd.DataFrame:
        return self.known("shares", day)

    def answers_for(self, name: str) -> pd.Timestamp:
        """The last day that the fetch of a later table answers for: its own day from the hour on that rule (5) names, else the day before; of the margin numbers the last session after which another has begun."""
        moment, read = self.more[name].up_to, TABLES[name].read if name in TABLES else "evening"
        day = moment.normalize()
        if read == "margin":
            return self.sessions[:-1][self.sessions[1:] + MARGIN <= moment][-1]
        return day if read == "monthly" or moment >= day + {"evening": EVENING, "close": CLOSE}[read] else day - pd.Timedelta(days=1)

    def behind(self, day: pd.Timestamp) -> dict[str, pd.Timestamp]:
        """The sources that do not answer for the evening, with the last day for which they do. The margin numbers of the session before are those of the evening."""
        if day <= self.end:
            return {}
        before = self.sessions[self.sessions < day][-1]
        return {name: last for name, table in TABLES.items() if table.late and name in self.more and (last := self.answers_for(name)) < (before if table.read == "margin" else day)}

    def read_whole(self, day: pd.Timestamp) -> dict[str, pd.Timestamp]:
        """Of the monthly tables the day of the last whole reading, and of the margin numbers that of the last check of seventy days; the rules say how old it may be."""
        if day <= self.end:
            return {}
        return {name: self.answers_for(name) for name, table in TABLES.items() if table.read == "monthly" and name in self.more} | {name: one.checked.normalize() for name, one in self.more.items() if one.checked is not None}

    def missing_days(self, day: pd.Timestamp) -> list[tuple[str, pd.Timestamp]]:
        """Each event table with each of the last ``EVENT_SESSIONS`` sessions, ``day`` the last, of which it says nothing."""
        last = self.sessions[self.sessions <= day][-EVENT_SESSIONS:]
        return [(name, session) for name, where in self.without_answer(last).items() for session in last[where]] if day > self.end else []

    def ex_days(self, day: pd.Timestamp) -> dict[str, list[str]]:
        """Rule (7): the stocks with an ex-day by ``day`` that is not simply the vendor's and not settled since, each with that day, by what was done with them."""
        if day <= self.end:
            return {}
        rows = pd.read_parquet(self.rest(EX_DAYS)[0], columns=["symbol", "ex_date", "treated"]).query("ex_date <= @day and treated != @KNOWN").sort_values(["ex_date", "symbol"])
        return {how: [f"{symbol} ({ex.date()})" for symbol, ex in zip(one["symbol"], one["ex_date"])] for how, one in rows.groupby("treated")}

    def without_answer(self, sessions: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        """Of each event table the sessions for which its source has not answered, or had not published them: there no row means nothing, and a row is not all of them."""
        return {name: np.asarray((sessions > self.end) & ((sessions > self.answers_for(name)) | sessions.isin(self.more[name].missing))) for name in EVENT_FIELDS if name in self.more}


# -- is everything there that a day after the end needs ----------------------------------------------------

def _faults(raw: Raw, name: str, path: Path, digest: str) -> list[str]:
    """Why a file cannot go on with the registered one."""
    table, who = TABLES[name], f"{name} ({path})"
    if not path.is_file():
        return [f"{who}: no such file"]
    if hash_file(path) != digest:
        return [f"{who}: not the file whose sha256 is named"]
    mine, theirs = pq.read_schema(path), pq.read_schema(raw.path(name))
    if [(f.name, f.type) for f in mine] != [(f.name, f.type) for f in theirs]:
        return [f"{who}: other columns or types than the registered file"]
    rows = pd.read_parquet(path, columns=list(dict.fromkeys([table.when, EVENT, *table.keys, *(["delisting_date"] if name == "master" else [])])))
    at, known, wrong = moments(rows[table.when]), moments(rows[EVENT]), []
    if at.isna().any() or known.isna().any():
        wrong.append(f"{who}: a row without a time")
    before = ~(at > (raw.end if table.when != EVENT else raw.until(raw.end)))
    if name == "master":
        before &= ~(rows["delisting_date"] > raw.end)
    if before.any():
        wrong.append(f"{who}: {int(before.sum())} rows from before the registered file ends")
    if table.when != EVENT and name != "dividends" and (known < at).any():
        wrong.append(f"{who}: a row that is known before its day")
    return wrong


def _twice(raw: Raw, name: str) -> list[str]:
    """Two rows with one name, among the files that go on or with the registered one."""
    table = TABLES[name]
    keys = pd.concat([pd.read_parquet(p, columns=list(table.keys)) for p in raw.rest(name)], ignore_index=True)
    out = [f"{name}: two rows of {n} names in the files that go on"] if (n := int(keys.duplicated().sum())) and name != "dividends" else []
    if table.when == EVENT and "trade_date" not in table.keys and name != "master":                        # a name could come again only where it says nothing about the time
        old = pd.read_parquet(raw.path(name), columns=[*table.keys, EVENT])
        old = old.loc[moments(old[EVENT]) <= raw.until(raw.end), list(table.keys)]
        if n := len(keys.merge(old, how="inner", on=list(table.keys))):
            out.append(f"{name}: {n} rows that the registered file has already")
    return out


def _seam(raw: Raw) -> list[str]:
    """The adjustment factor of the panel that goes on must be on the base of the registered one: a step between the two needs a reason in its own row, as everywhere else in the panel."""
    columns, n = ["symbol", "trade_date", "adjust_factor", "ca_basis"], 40
    old = pd.read_parquet(raw.path("panel"), columns=columns, filters=[("trade_date", "<=", raw.end), ("trade_date", ">", raw.end - pd.Timedelta(days=n))]).sort_values("trade_date").drop_duplicates("symbol", keep="last")
    new = pd.concat([pd.read_parquet(p, columns=columns) for p in raw.rest("panel")]).sort_values("trade_date").drop_duplicates("symbol")
    both = old.merge(new, on="symbol", suffixes=("", "_new"))
    both = both[both["trade_date_new"] <= raw.end + pd.Timedelta(days=n)]
    moved = ~np.isclose(both["adjust_factor"], both["adjust_factor_new"], rtol=1e-9, atol=0) & both["ca_basis_new"].fillna("").eq("")
    return [f"panel: the adjustment factor of {int(moved.sum())} stocks moves without a reason where the files meet, {both.loc[moved, 'symbol'].head(3).tolist()}"] if moved.any() else []


def _ex_days_faults(raw: Raw) -> list[str]:
    listed = raw.more[EX_DAYS].files
    if len(listed) != 1:
        return [f"{EX_DAYS}: {len(listed)} files instead of the one that replaces that of the evening before"]
    (path, digest), = listed.items()
    if not raw.rest(EX_DAYS)[0].is_file() or hash_file(path) != digest:
        return [f"{EX_DAYS} ({path}): not there, or not the file whose sha256 is named"]
    rows = pd.read_parquet(path)
    if tuple(rows) != EX_COLUMNS or not pd.api.types.is_datetime64_any_dtype(rows["ex_date"]) and len(rows):
        return [f"{EX_DAYS} ({path}): not the columns {', '.join(EX_COLUMNS)}, with a date as ex_date"]
    wrong = [what for what, some in ((f"treated otherwise than {', '.join(TREATED)}", ~rows["treated"].isin(TREATED)), ("without a stock or a day, or named twice", rows[["symbol", "ex_date"]].isna().any(axis=1) | rows.duplicated(["symbol", "ex_date"])),
                                     ("from before the end of the registered files", pd.to_datetime(rows["ex_date"]) <= raw.end)) if some.any()]
    return [f"{EX_DAYS} ({path}): rows {', '.join(wrong)}"] if wrong else []


def check(raw: Raw, day: pd.Timestamp) -> None:
    """Refuses a day after ``raw.end`` unless every table goes on to it. Nothing to ask for an earlier day: it needs the registered files alone."""
    may_read(day, raw.decision)
    if day <= raw.end:
        return
    if day not in raw.sessions:
        raise Refused(f"{day.date()} is no session of the calendar")
    if absent := [name for name in (*TABLES, EX_DAYS) if name not in raw.more]:
        raise Incomplete(f"{day.date()} lies after the last day of the registered files, {raw.end.date()}, and nobody names what goes on with: {', '.join(absent)}")
    wanted, wrong = raw.sessions[(raw.sessions > raw.end) & (raw.sessions <= day)], _ex_days_faults(raw)
    if raw.answers_for(EX_DAYS) < day:
        wrong.append(f"{EX_DAYS}: made from what was there at {raw.more[EX_DAYS].up_to}, which does not answer for this evening")
    for name, table in TABLES.items():
        if strangers := [str(d.date()) for d in raw.more[name].missing if d <= raw.end or d not in raw.sessions]:
            wrong.append(f"{name}: names as missing what is no session after the registered files, {strangers}")
        paths = raw.rest(name)
        if faults := [x for path in paths for x in _faults(raw, name, path, raw.more[name].files[path])]:
            wrong += faults
            continue
        if paths:
            wrong += _twice(raw, name)
        if table.sessions:
            there = pd.concat([pd.read_parquet(p, columns=["trade_date"])["trade_date"] for p in paths]).unique() if paths else []
            if len(lost := wanted.difference(pd.DatetimeIndex(there))):
                wrong.append(f"{name}: no row of {len(lost)} sessions, the last of them {lost[-1].date()}")
            elif name == "panel":
                wrong += _seam(raw)
            if raw.answers_for(name) < day:
                wrong.append(f"{name}: fetched only up to {raw.more[name].up_to}, before the prices of the day were complete")
        elif not table.late and table.read != "monthly" and raw.answers_for(name) < day:
            wrong.append(f"{name}: fetched only up to {raw.more[name].up_to}, which does not answer for this evening" + (f" (the rules, third supplement, (1): {DIVIDENDS})" if name == "dividends" else ""))
    if wrong:
        raise Incomplete(f"{day.date()} cannot be made, the tables do not go on to it: {'; '.join(wrong)}")


def hashes(raw: Raw, names: Sequence[str], day: pd.Timestamp) -> dict[str, str]:
    """sha256 of the files that go on with some tables, as they are now."""
    return {f"later {name}, {path}": hash_file(path) for name in names for path in raw.rest(name)} if day > raw.end else {}


__all__ = ["END", "EVENT_FIELDS", "EX_DAYS", "Incomplete", "Later", "Raw", "Refused", "TABLES", "Table", "UNRESOLVED", "a_time", "check", "hashes", "may_read", "moments", "read_more"]
