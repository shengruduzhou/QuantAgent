"""The raw tables behind an evening of the hybrid: the registered files up to the last day of the study, and after it other files that go on where they end.

A registered file counts up to the end of the study and no further, whatever it holds after it. What goes on is named in one file, ``{table: {"files": [{"path", "sha256"}], "fetched up to": "2027-01-07T22:04:00+08:00"}}``:
a file there has the columns and types of the registered one and only rows that came after its end. A day after that end is made only if every table is named and reaches it (``TABLES``), and with them the
small table of the ex-days that are not simply the vendor's (``EX_DAYS``); no builder falls back on an older state. An event table also names its ``"missing sessions"``, and the margin numbers say when
their last seventy days were ``"checked whole"``. Some sources may be behind: then what they would have said is missing on the day, and rule 3 of section 12 says whether it is scored.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quantagent.data.manifest import hash_file
from quantagent.factors import company_items, fields
from quantagent.research.alpha_steps import LAST_DAY
from quantagent.research.hybrid_evening_rules import off, part_of

END = pd.Timestamp(LAST_DAY)


#: the first point of the third supplement to rule 3 of ALPHA_C37 section 12
DIVIDENDS = "当晚的分红送转表到次日 09:15 仍没有取全的，不打分"


class Refused(Exception):
    """Something that nobody has agreed to yet, or that is not there. ``code``: with what the program ends (``scripts/hybrid_evening.py``); 8 unless a class below says otherwise, somebody has to change something. ``written``: the ledger of
    the lists has a line about it already."""
    code, written = 8, False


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
#: no stock of the three exchanges was listed earlier; the master has 1970-01-01 for a stock that had not been listed when it was made
MARKET_OPENS = pd.Timestamp("1990-12-19")
#: point (2) of the fourth supplement: an exchange with fewer stocks under risk warning on a session has not told them, and those of that session are unknown; an unknown stretch of up to so many sessions is
#: filled when the known days on both sides of it agree
FEWEST_WARNED, FILLED = 10, 20
EXCHANGES = ("SH", "SZ")
#: what the panel says of a state, and why a stock may not be bought; anything else is no state that this program knows
TRUE, FALSE, UNKNOWN, NOT_TRADED = "TRUE", "FALSE", "UNKNOWN", "NOT_TRADED"
WARNING_UNKNOWN = "st_unknown"
#: why a stock counts among those of which something is not known on a session, in the order in which the first counts: no daily bar, or no turnover, and no record of a halt; its risk warning; whether it stands at a price limit
BAR, WARNING, LIMIT = "bar", "risk warning", "price limit"
#: fifth supplement, (8): what the source has, or did not answer about, and our table lacks. The command that fetches the later tables says it in the manifest of the evening's folder, under ``LACKING``
INDUSTRY, SHARES, LACKING = "industry", "shares", "lacking though the source has it"
#: this one has no number of shares on any day of the study and was scored on each: whatever the list says of its shares, it is scored
NEVER_HAD_SHARES = "689009.SH"
#: fourth supplement, point (11): the words of each column by which a reader sorts rows or a rule counts. Another word, or none, is one that nobody has looked at: it would be read as "not that", without a sound
STATES = (TRUE, FALSE, UNKNOWN)
KINDS = ("annual", "semiannual", "q1", "q3")
#: Of the steps of the adjustment: one that the vendor does not show yet and the exchange's previous close gives (rule (7)), and one that the vendor has on another day than the exchange, with the vendor's day behind it
WITH_A_DAY = r"^(VENDOR_DATE) \d{4}-\d{2}-\d{2}$"
WORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "panel": {"adjustment_method": ("none",), "st_status": STATES, "suspension_status": STATES, "limit_up_status": (*STATES, NOT_TRADED), "limit_down_status": (*STATES, NOT_TRADED),
              "buy_excluded_reason": ("", WARNING_UNKNOWN, "delisting_period", "adjustment_unknown"), "ca_basis": ("", "corporate_action", "factor_value_equivalent")},
    "bars": {"quality_status": ("OK", "SUSPECT", "CORRECTED")}, "adjust_factors": {"adjustment_method": ("hfq",), "quality_status": ("OK", "STAND_IN", "VENDOR_DATE")}, "measured_turnover": {"quality_status": ("OK",)},
    "master": {"exchange": ("SSE", "SZSE", "BSE"), "security_type": ("A_share", "B_share"), "status": ("listed", "delisted")},
    "shares": {"quality_status": ("OK", "UNUSABLE")}, "industry": {"system": ("SW2014", "SW2021"), "quality_status": ("OK",)}, "dividends": {"action_type": ("dividend",), "quality_status": ("OK",)},
    "reports": {"report_type": KINDS, "doc_kind": ("full", "abstract"), "quality_status": ("OK", "FIRST_DOC_IS_REVISED")}, "readings": {"report_type": KINDS, "quality_status": ("OK", "PARTIAL", "NO_VALUE")},
    "rests": {"quality_status": ("OK", "LEFT")}, "holder_counts": {"report_type": KINDS, "quality_status": ("OK", "NO_VALUE")},
    **{name: {"quality_status": ("OK", "UNUSABLE")} for name in ("margin", "block_trades", "unusual", "institutions")}, "holders": {"direction": ("增持", "减持"), "quality_status": ("OK", "UNUSABLE")},
    "intraday": {"quality_status": ("OK", "NOT_IN_PANEL", "INCOMPLETE", "OTHER_VOLUME", "OTHER_PRICE", "OTHER_TURNOVER", "OTHER_RANGE")}}
#: a number in lots instead of shares is 100 times too small, one in thousands or ten thousands further off. The median of a day in these tables was never more than 13 times from that of the study's last year
#: (2025-09-01 to 2026-12-28), and for prices, volumes, shares and the margin numbers never more than 7
OTHER_UNIT, ENOUGH = 20, 20
MEASURED = ("panel", "bars", "shares", "margin", "block_trades", "unusual", "institutions", "intraday")
#: the exchanges that had a row on every one of the study's 1,616 days (second supplement, point (1)): without one the session was not published, and must be named as missing
ALWAYS = {"unusual": ("SH", "SZ"), "block_trades": ("SZ",), "institutions": ("SZ",)}
#: after more than a quarter these tables have a later row: every listed company reports in it
A_QUARTER, REPORTED = pd.Timedelta(days=92), ("shares", "dividends", "reports", "readings", "holder_counts")
EX_COLUMNS = ("symbol", "ex_date", "treated", "close_before", "reference_price", "step_exchange", "step_terms", "cash_per_share", "new_shares_per_share", "reason", "first_seen", "retrieved_at")
UNRESOLVED, KNOWN = "unresolved", "known since"
STANDS = ("stand-in", "stand-in after the fifth session")
TREATED = (*STANDS, UNRESOLVED, KNOWN)


@dataclass(frozen=True)
class Later:
    """What goes on with one table: its files with their sha256, and the time in China up to which the source has been read completely: that at which the last complete fetch began, or an earlier one if
    it asked for earlier days only. For a table that is read whole once a month, that of the whole reading. ``missing``: of an event table the sessions that its source had not published, or not wholly.
    ``checked``: of the margin numbers when the last seventy days were last held against a new reading. ``different``: of the share capital the stocks of which a number in the evening's closing list is
    still another one: {"symbol", "total": [the table's, the list's], "listed": [the same]}. ``disputed``: of the adjustment factors the ex-days on which the vendor's step and the exchange's have not the same size: stock, day, the vendor's and the exchange's."""
    files: Mapping[Path, str]
    up_to: pd.Timestamp
    missing: tuple[pd.Timestamp, ...] = ()
    checked: pd.Timestamp | None = None
    different: tuple[Mapping, ...] = ()
    disputed: tuple[tuple[str, pd.Timestamp, float, float], ...] = ()


#: the fourth supplement, point (4): a step that is so far off the exchange's is not settled and belongs among the ex-days, whatever the fetching program says of it
STEP_OFF = 0.05
#: what may stand beside a table and need not: without it there is nothing to say
MAY_STAND = {"shares": "still different", "adjust_factors": "size disputed"}


def _own_keys(name: str) -> set[str]:
    return {"files", "fetched up to"} | ({"missing sessions"} if name in EVENT_FIELDS else {"checked whole"} if name == "margin" else set())


def _some_days(x: object) -> tuple[pd.Timestamp, ...] | None:
    """Calendar days in their order, none of them twice."""
    days = [_a_day(one) for one in x] if isinstance(x, list) else [None]
    return tuple(days) if None not in days and days == sorted(set(days)) else None


def _some_stocks(x: object) -> tuple[str, ...] | None:
    """Codes of stocks, none of them twice."""
    return tuple(x) if isinstance(x, list) and all(isinstance(s, str) and re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", s) for s in x) and len(set(x)) == len(x) else None


def _numbers(x: object) -> bool:
    return all(type(one) in (int, float) and 0 < one < float("inf") for one in x)


def _some_shares(x: object) -> tuple[Mapping, ...] | None:
    """Stocks in their order, each with two pairs of numbers of shares of which one pair at least is not the same twice."""
    if not isinstance(x, list) or not all(isinstance(one, Mapping) and set(one) == {"symbol", "total", "listed"} for one in x):
        return None
    pairs = all(isinstance(pair, list) and len(pair) == 2 and _numbers(pair) for one in x for pair in (one["total"], one["listed"])) and all(one["total"][0] != one["total"][1] or one["listed"][0] != one["listed"][1] for one in x)
    names = [one["symbol"] for one in x]
    return tuple(x) if pairs and _some_stocks(names) is not None and names == sorted(names) else None


def _some_sizes(x: object) -> tuple[tuple[str, pd.Timestamp, float, float], ...] | None:
    """Ex-days with two sizes of their step, each stock and day once."""
    if not isinstance(x, list) or not all(isinstance(one, Mapping) and set(one) == {"symbol", "ex_date", "vendor", "exchange"} for one in x):
        return None
    sizes = all(_numbers((one["vendor"], one["exchange"])) for one in x)
    rows = [(one["symbol"], _a_day(one["ex_date"]), one["vendor"], one["exchange"]) for one in x]
    return tuple((s, d, float(a), float(b)) for s, d, a, b in rows) if sizes and all(_some_stocks([s]) and d is not None for s, d, *_ in rows) and len({row[:2] for row in rows}) == len(rows) else None


def a_time(x: object) -> pd.Timestamp | None:
    """A time in China written as 2027-01-07T22:04:00+08:00, and nothing else: never a day alone, and never an hour of which nobody knows where."""
    try:
        return pd.Timestamp(x[:-6]) if isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00", x) else None
    except ValueError:
        return None


def lacking_though(folder: Path, day: pd.Timestamp) -> dict[str, list[str]]:
    """Who lacks an industry, or a number of shares, in our tables although the source has it or has not answered: as the manifest in the folder of that evening's later tables says it, and no other."""
    path = folder / "manifest.json"
    said = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if said.get("day") != str(day.date()):
        raise Refused(f"{path} is not the manifest of the later tables of {day.date()}: it says who lacks an industry or a number of shares though the source has it, and without it nobody is scored")
    one = said.get(LACKING)
    if not isinstance(one, Mapping) or set(one) != {INDUSTRY, SHARES} or not all(isinstance(x, list) and all(isinstance(s, str) and re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", s) for s in x) for x in one.values()):
        raise Refused(f'{path} does not say "{LACKING}": {{"{INDUSTRY}": [symbols], "{SHARES}": [symbols]}}; it was made by an earlier commit of the program that fetches the later tables, and the day must be made again')
    return {INDUSTRY: sorted(set(one[INDUSTRY])), SHARES: sorted(set(one[SHARES]) - {NEVER_HAD_SHARES})}


def read_more(said: Mapping) -> dict[str, Later]:
    """The file that ``--more`` names, by its form alone; nothing that it names is opened."""
    wrong, out = [f"{name}: no such table" for name in said if name not in (*TABLES, EX_DAYS)], {}
    for name in set(said) & {*TABLES, EX_DAYS}:
        one = said[name] if isinstance(said[name], Mapping) else {}
        listed, up_to = one.get("files"), a_time(one.get("fetched up to"))
        missing, checked = _some_days(one.get("missing sessions", [])), a_time(one.get("checked whole"))
        different, disputed = _some_shares(one.get("still different", [])), _some_sizes(one.get("size disputed", []))
        if different is None or disputed is None or missing is None or (name == "margin") != (checked is not None) or not isinstance(listed, list) or not all(isinstance(f, Mapping) and isinstance(f.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256"))) for f in listed) or up_to is None or set(one) - {MAY_STAND.get(name)} != _own_keys(name):
            own = {"missing sessions": ', "missing sessions": ["2027-01-05"]', "checked whole": ', "checked whole": "2027-01-02T10:20:00+08:00"'}
            may = {"shares": ' and perhaps "still different": [{"symbol": "600001.SH", "total": [1.0e8, 1.1e8], "listed": [0.8e8, 0.8e8]}], by symbol, the number of the table first and that of the closing list second', "adjust_factors": ' and perhaps "size disputed": [{"symbol": "600001.SH", "ex_date": "2027-01-05", "vendor": 1.0123, "exchange": 1.0119}]'}
            wrong.append(f'{name}: not {{"files": [{{"path", "sha256"}}], "fetched up to": "2027-01-07T22:04:00+08:00"{"".join(own[key] for key in own if key in _own_keys(name))}}}{may.get(name, "")}')
            continue
        out[name] = Later({Path(f["path"]): f["sha256"] for f in listed}, up_to, missing, checked, different, disputed)
        if far := [f"{s} ({d.date()}: {a:g} / {b:g})" for s, d, a, b in disputed if off(a, b) >= STEP_OFF]:
            wrong.append(f'{name}: an error of the program that fetched them, steps that are {100 * STEP_OFF:g}% or more off the exchange\'s stand in "size disputed" and not among the ex-days as "{UNRESOLVED}": {", ".join(far)}')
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
    leave: tuple[pd.Timestamp, frozenset[str]] = (pd.NaT, frozenset())         # an evening, and who leaves its universe because something is not known of it that there should be (rule (3); fifth supplement, (8))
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

    def panel(self, first: str, last: pd.Timestamp, columns: Sequence[str], day: pd.Timestamp | None = None) -> pd.DataFrame:
        """The rows of the certified panels from ``first`` to ``last``, by the registered reader, which refuses the quarantined windows, and behind them those of the panel that goes on, with the risk warnings
        that were filled from both sides by ``day``, the evening (``last`` unless it is named). Whoever leaves the universe of an evening (``leave``) may not be bought on it. Every reader of an evening goes through
        here, so none sees another state than the next: the fields with the market's own numbers, the company columns and the published ones are all computed without that stock."""
        may_read(last, self.decision)
        parts = [fields.panel_rows(self.data, first, str(min(last, self.end).date()), list(columns))] if pd.Timestamp(first) <= self.end else []
        for rows in self.later("panel", last, columns):
            rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE) & (rows["trade_date"] >= first)]
            if asked := [c for c in ("is_st", "buy_excluded") if c in columns]:
                new = self.warnings(last if day is None else day).changed
                at = pd.MultiIndex.from_frame(new[["symbol", "trade_date"]]).get_indexer(pd.MultiIndex.from_frame(rows[["symbol", "trade_date"]]))
                rows = rows.assign(**{c: np.where(at >= 0, new[c].to_numpy()[at], rows[c]).astype(bool) for c in asked}) if len(new) else rows
            parts.append(rows)
        out, (evening, who) = _joined(parts), self.leave
        return out.assign(buy_excluded=out["buy_excluded"] | out["trade_date"].eq(evening) & out["symbol"].isin(who)) if who and "buy_excluded" in columns else out

    @cached_property
    def _warnings(self) -> dict[pd.Timestamp, Warnings]:
        return {}

    def warnings(self, day: pd.Timestamp) -> Warnings:
        """Point (2) of the fourth supplement, for the sessions after the study, from what stands in the tables up to ``day``."""
        if day not in self._warnings:
            self._warnings[day] = _warnings_of(self, day)
        return self._warnings[day]

    def states(self, day: pd.Timestamp, lacking: Mapping[str, Sequence[str]] | None = None) -> dict:
        """Of whom something that the rules ask for is not known: no daily bar or turnover and no record of a halt, no word on the risk warning, none on the price limit. ``of the day``: the stocks by what is not known, each once, and ``listed``, how many stocks are;
        ``before``: stock, what, first and last session of each stretch on the sessions between the study and the day; ``by session``: of those sessions that have such stocks, how many of how many listed ones;
        ``lacking``: who lacks an industry or a number of shares on the day though the source has it (``lacking_though``); they stand in ``of the day`` too, behind what else is not known.
        ``few warned``: exchange, session and number of stocks under risk warning where it is too small to be all; ``filled``: stock, state, first and last session of the risk warnings that were filled from both sides."""
        sessions = self.sessions[(self.sessions > self.end) & (self.sessions <= day)] if day > self.end else pd.DatetimeIndex([day])
        lost, should = self.lacking(sessions)
        code = np.where(lost, 1, 0)                                                                                  # 1: BAR, 2: WARNING, 3: LIMIT; a smaller one counts first
        if day > self.end:
            rows = _unknown(self, day)
            at = sessions.get_indexer(rows["trade_date"]), lost.columns.get_indexer(rows["symbol"])
            inside = (at[0] >= 0) & (at[1] >= 0)
            listed = _listed(self.pool, sessions)
            for number, name in ((3, LIMIT), (2, WARNING), (1, BAR)):
                here = inside & rows[name].to_numpy()
                code[at[0][here], at[1][here]] = number
            for number, name in ((5, SHARES), (4, INDUSTRY)):                                                     # of these the evening's own session alone
                here = lost.columns.isin((lacking or {}).get(name, ())) & ((code[-1] == 0) | (code[-1] == 5))
                code[-1, here] = number
            code = np.where(listed, code, 0)
        kinds, before = dict(enumerate((BAR, WARNING, LIMIT, INDUSTRY, SHARES), 1)), code[:-1] if day > self.end else code[:0]
        number = (before > 0).sum(1)
        said = self.warnings(day) if day > self.end else None
        return {"of the day": {name: lost.columns[code[-1] == n].tolist() for n, name in kinds.items()}, "listed": int(should.iloc[-1]), "before": _stretches(before, sessions, lost.columns, kinds),
                "by session": {str(sessions[n].date()): [int(number[n]), int(should.iloc[n])] for n in np.flatnonzero(number)},
                "few warned": [[name, str(d.date()), n] for name, d, n in said.few] if said else [], "filled": [list(x) for x in said.filled] if said else [], "without a listing day": self.without_a_listing_day(day)}

    def without_a_listing_day(self, day: pd.Timestamp) -> list[str]:
        """Who was traded on ``day`` and has no day of listing in the master: nobody knows how long it has been listed, and the study's rule leaves it out."""
        rows = self.panel(str(day.date()), day, ["symbol", "trade_date", "volume"])
        return sorted(set(rows.loc[(rows["trade_date"] == day) & rows["volume"].gt(0), "symbol"]) - set(self.listed.dropna().index))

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
        known = known[known["listing_date"].between(MARKET_OPENS, self.end)] if self.rest("master") else known         # the day of a stock that was listed later stands in the later rows
        master = _joined([known, *(pd.read_parquet(p, columns=["symbol", "listing_date"]) for p in self.rest("master"))]).drop_duplicates("symbol")
        return pd.to_datetime(master.set_index("symbol")["listing_date"])

    @cached_property
    def pool(self) -> pd.DataFrame:
        """symbol, listing_date and delisting_date of every stock that the panel has or should have."""
        whole = pd.concat([pd.read_parquet(p, columns=["symbol", "listing_date", "delisting_date"]) for p in (self.path("master"), *self.rest("master"))], ignore_index=True)
        whole = whole.drop_duplicates("symbol", keep="last")                      # a stock that was delisted after the end comes once more, and that row counts
        return whole[whole["symbol"].str.fullmatch(fields.A_SHARE) & (whole["listing_date"] >= MARKET_OPENS)].set_index("symbol").sort_index()

    def lacking(self, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
        """Sessions x stocks: who is listed, not delisted, and has no row in the panel, whatever other sessions have; and how many should have one. A stock that is halted has a row, which says so."""
        pool, should = self.pool, _listed(self.pool, sessions)
        rows = self.panel(str(sessions[0].date()), sessions[-1], ["symbol", "trade_date"])
        there = np.zeros(should.shape, dtype=bool)
        row, column = sessions.get_indexer(rows["trade_date"]), pool.index.get_indexer(rows["symbol"])
        there[row[(row >= 0) & (column >= 0)], column[(row >= 0) & (column >= 0)]] = True
        return pd.DataFrame(should & ~there, index=sessions, columns=pool.index), pd.Series(should.sum(1), index=sessions)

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

    def still_different(self, day: pd.Timestamp) -> list[dict]:
        """The stocks of which a number of shares in the monthly table is not that of the evening's closing list, with both numbers; a Beijing stock is never scored."""
        return [dict(one) for one in self.more["shares"].different if re.fullmatch(fields.A_SHARE, one["symbol"])] if day > self.end and "shares" in self.more else []

    def size_disputed(self, day: pd.Timestamp) -> list[list]:
        """The ex-days up to ``day`` on which the vendor and the exchange name two sizes: stock, day, the vendor's, the exchange's. The vendor's stands in the tables."""
        return [[s, str(d.date()), a, b] for s, d, a, b in sorted(self.more["adjust_factors"].disputed, key=lambda x: (x[1], x[0])) if d <= day] if day > self.end and "adjust_factors" in self.more else []

    def missing_days(self, day: pd.Timestamp) -> list[tuple[str, pd.Timestamp]]:
        """Each event table with each of the last ``EVENT_SESSIONS`` sessions, ``day`` the last, of which it says nothing."""
        last = self.sessions[self.sessions <= day][-EVENT_SESSIONS:]
        return [(name, session) for name, where in self.without_answer(last).items() for session in last[where]] if day > self.end else []

    def ex_days(self, day: pd.Timestamp) -> dict[str, list[str]]:
        """Rule (7): the stocks with an ex-day by ``day`` that is not simply the vendor's and not settled since, each with that day, by what was done with them."""
        if day <= self.end:
            return {}
        rows = pd.read_parquet(self.rest(EX_DAYS)[0], columns=["symbol", "ex_date", "treated"]).query("ex_date <= @day and treated != @KNOWN").sort_values(["ex_date", "symbol"])
        rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE)]                 # a Beijing stock is never scored
        return {how: [f"{symbol} ({ex.date()})" for symbol, ex in zip(one["symbol"], one["ex_date"])] for how, one in rows.groupby("treated")}

    def may_stay(self, day: pd.Timestamp) -> list[str]:
        """The stocks that cannot be scored on ``day`` for one reason alone: their ex-day is not settled. Everything else that the universe asks for holds: traded and not halted, known to be under no risk warning,
        not in a delisting period, listed for so many sessions. One that is on the last list stays on the new one."""
        if day <= self.end:
            return []
        table = pd.read_parquet(self.rest(EX_DAYS)[0], columns=["symbol", "ex_date", "treated"]).query("ex_date <= @day and treated == @UNRESOLVED")
        rows = _joined(self.later("panel", day, ["symbol", "trade_date", "volume", "is_suspended", "buy_excluded_reason", "delisting_writeoff"])).merge(self.warnings(day).rows, on=["symbol", "trade_date"])
        rows = rows[(rows["trade_date"] == day) & rows["symbol"].isin(table["symbol"]) & rows["volume"].gt(0) & rows["is_suspended"].eq(False) & rows["now"].eq(FALSE) & rows["buy_excluded_reason"].isin(("", WARNING_UNKNOWN, "adjustment_unknown"))
                    & ~rows["delisting_writeoff"].fillna(False).astype(bool)]
        listed = self.listed.reindex(rows["symbol"])
        age = self.sessions.get_loc(day) - self.sessions.searchsorted(listed.to_numpy(dtype="datetime64[ns]"))
        return sorted(rows.loc[listed.notna().to_numpy() & (age >= fields.SEASONING), "symbol"])

    def without_answer(self, sessions: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        """Of each event table the sessions for which its source has not answered, or had not published them: there no row means nothing, and a row is not all of them."""
        return {name: np.asarray((sessions > self.end) & ((sessions > self.answers_for(name)) | sessions.isin(self.more[name].missing))) for name in EVENT_FIELDS if name in self.more}


# -- what is not known of a stock ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Warnings:
    """``rows``: symbol, trade_date and ``now``, the risk warning that counts, of every row after the study; ``changed``: the rows whose is_st or buy_excluded is another one for it, with both;
    ``few``: exchange, session, number; ``filled``: symbol, state, first and last session."""
    rows: pd.DataFrame
    changed: pd.DataFrame
    few: tuple[tuple[str, pd.Timestamp, int], ...]
    filled: tuple[tuple[str, str, str, str], ...]


def _listed(pool: pd.DataFrame, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Sessions x stocks: who is listed and not delisted."""
    days = sessions.to_numpy()[:, None]
    return (pool["listing_date"].to_numpy()[None] <= days) & ~(pool["delisting_date"].to_numpy()[None] <= days)


def _stretches(code: np.ndarray, sessions: pd.DatetimeIndex, symbols: pd.Index, kinds: Mapping[int, str]) -> list[list[str]]:
    """Stock, what, first and last session of each stretch of one number that is not 0. ``code``: sessions x stocks."""
    out, padded = [], np.pad(code, ((1, 1), (0, 0)))
    begins, ends = ((padded[1:-1] != padded[:-2]) & (code > 0)), ((padded[1:-1] != padded[2:]) & (code > 0))
    for stock, (first, last) in zip(np.nonzero(begins.T)[0], zip(np.nonzero(begins.T)[1], np.nonzero(ends.T)[1])):
        out.append([symbols[stock], kinds[code[first, stock]], str(sessions[first].date()), str(sessions[last].date())])
    return out


def _warnings_of(raw: Raw, day: pd.Timestamp) -> Warnings:
    """First an exchange that names fewer than ``FEWEST_WARNED`` stocks on a session has not told its risk warnings of that session. Then a stretch of unknown sessions is filled when the nearest known ones before and after it
    say the same and it is not longer than ``FILLED``; the one before may be of the study, the one after the evening itself. A stock that is not settled stays one that cannot be bought."""
    columns = ["symbol", "trade_date", "st_status", "is_st", "buy_excluded", "buy_excluded_reason", "delisting_writeoff"]
    back = raw.sessions[raw.sessions <= raw.end][-FILLED - 1:]
    old = pd.read_parquet(raw.path("panel"), columns=["symbol", "trade_date", "st_status", "delisting_writeoff"], filters=[("trade_date", ">=", back[0]), ("trade_date", "<=", raw.end)])
    rows = _joined(raw.later("panel", day, columns))
    rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE) & ~rows["delisting_writeoff"].fillna(False).astype(bool)].reset_index(drop=True)
    sessions = raw.sessions[(raw.sessions > raw.end) & (raw.sessions <= day)]
    warned = rows["st_status"].eq(TRUE).groupby([rows["trade_date"], rows["symbol"].str[-2:]]).sum().unstack(fill_value=0).reindex(index=sessions, columns=list(EXCHANGES), fill_value=0)
    few = tuple((name, d, int(warned.at[d, name])) for d in sessions for name in EXCHANGES if warned.at[d, name] < FEWEST_WARNED)
    untold = pd.MultiIndex.from_frame(pd.DataFrame({"trade_date": rows["trade_date"], "of": rows["symbol"].str[-2:]})).isin([(d, name) for name, d, _ in few])
    both = pd.concat([old.loc[~old["delisting_writeoff"].fillna(False).astype(bool), ["symbol", "trade_date", "st_status"]].assign(own=-1),
                      rows[["symbol", "trade_date"]].assign(st_status=rows["st_status"].mask(untold, UNKNOWN), own=np.arange(len(rows)))]).sort_values(["symbol", "trade_date"], ignore_index=True)
    known = both["st_status"].isin([TRUE, FALSE])
    at = pd.Series(raw.sessions.get_indexer(both["trade_date"]).astype(float))
    state, place = (x.where(known).groupby(both["symbol"]) for x in (both["st_status"], at))
    before = state.ffill()
    fill = ~known & before.notna() & before.eq(state.bfill()) & (place.bfill() - place.ffill() - 1 <= FILLED)
    mine = both.assign(now=both["st_status"].mask(fill, before), fill=fill)[both["own"] >= 0].set_index("own").sort_index()
    rows["now"] = mine["now"].to_numpy()
    unsettled = pd.read_parquet(raw.rest(EX_DAYS)[0], columns=["symbol", "ex_date", "treated"]).query("treated == @UNRESOLVED").groupby("symbol")["ex_date"].min() if EX_DAYS in raw.more else pd.Series(dtype="datetime64[ns]")
    other = rows["buy_excluded"].fillna(True).astype(bool) & rows["buy_excluded_reason"].ne(WARNING_UNKNOWN) | (rows["symbol"].map(unsettled) <= rows["trade_date"])
    new = pd.DataFrame({"symbol": rows["symbol"], "trade_date": rows["trade_date"], "is_st": rows["now"].eq(TRUE), "buy_excluded": other | rows["now"].eq(UNKNOWN)})
    changed = (rows["now"] != rows["st_status"]).to_numpy()
    return Warnings(rows[["symbol", "trade_date", "now"]], new[changed].reset_index(drop=True), few, _filled(mine.loc[mine["fill"], ["symbol", "trade_date", "now"]], raw.sessions))


def _filled(rows: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[tuple[str, str, str, str], ...]:
    """Stock, state, first and last session of each stretch. ``rows``: symbol, trade_date, now."""
    rows = rows.sort_values(["symbol", "trade_date"])
    at = pd.Series(sessions.get_indexer(rows["trade_date"]), index=rows.index)
    new = rows["symbol"].ne(rows["symbol"].shift()) | rows["now"].ne(rows["now"].shift()) | at.diff().ne(1)
    return tuple((one["symbol"].iloc[0], one["now"].iloc[0], str(one["trade_date"].iloc[0].date()), str(one["trade_date"].iloc[-1].date())) for _, one in rows.groupby(new.cumsum()))


def _unknown(raw: Raw, day: pd.Timestamp) -> pd.DataFrame:
    """Every row of the panel after the study up to ``day``, with what is not known of it: a traded stock without a raw bar or a turnover lacks its bar, like one that did not trade and has no record of a halt."""
    columns = ["symbol", "trade_date", "volume", "suspension_status", "limit_up_status", "limit_down_status", "delisting_writeoff"]
    rows = _joined(raw.later("panel", day, columns))
    rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE) & ~rows["delisting_writeoff"].fillna(False).astype(bool)]
    rows = rows.merge(raw.warnings(day).rows, how="left", on=["symbol", "trade_date"], validate="one_to_one")
    bars = pd.concat([NO_ROWS.assign(amount=pd.Series(dtype=float)), *raw.later("bars", day, ["symbol", "trade_date", "amount"])], ignore_index=True)
    measured = pd.concat([NO_ROWS, *raw.later("measured_turnover", day, ["symbol", "trade_date"])], ignore_index=True)
    rows = rows.merge(bars, how="left", on=["symbol", "trade_date"], indicator="its bar").merge(measured.drop_duplicates(), how="left", on=["symbol", "trade_date"], indicator="its turnover")
    bare = rows["volume"].gt(0) & (rows["its bar"].eq("left_only") | rows["amount"].isna() & rows["its turnover"].eq("left_only"))
    return pd.DataFrame({"symbol": rows["symbol"], "trade_date": rows["trade_date"], BAR: bare | rows["suspension_status"].eq(UNKNOWN), WARNING: rows["now"].eq(UNKNOWN),
                         LIMIT: rows["limit_up_status"].eq(UNKNOWN) | rows["limit_down_status"].eq(UNKNOWN)})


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


#: in front of the rows that go on with a table, of which there may be none: the keys have their types all the same, or nothing can be joined to them
NO_ROWS = pd.DataFrame({"symbol": pd.Series(dtype=object), "trade_date": pd.Series(dtype="datetime64[ns]")})


def _twice(raw: Raw, name: str) -> list[str]:
    """Two rows with one name, among the files that go on or with the registered one."""
    table = TABLES[name]
    keys = pd.concat([pd.read_parquet(p, columns=list(table.keys)) for p in raw.rest(name)], ignore_index=True)
    out = [f"{name}: two rows of {n} names in the files that go on"] if (n := int(keys.duplicated().sum())) and name != "dividends" else []
    if name == "dividends":                      # a stock may pay twice on a day; the same row twice is a mistake
        rows = pd.concat([pd.read_parquet(p) for p in raw.rest(name)], ignore_index=True)
        if n := int(rows[[c for c in rows if c not in ("retrieved_at", "source_endpoint")]].duplicated().sum()):
            out.append(f"{name}: {n} rows stand twice")
    if table.when == EVENT and "trade_date" not in table.keys and name != "master":                        # a name could come again only where it says nothing about the time
        old = pd.read_parquet(raw.path(name), columns=[*table.keys, EVENT])
        old = old.loc[moments(old[EVENT]) <= raw.until(raw.end), list(table.keys)]
        if n := len(keys.merge(old, how="inner", on=list(table.keys))):
            out.append(f"{name}: {n} rows that the registered file has already")
    return out


def _before(rows: pd.DataFrame, level: str) -> pd.Series:
    """The factor in the stock's row before; missing for its first. ``rows``: by stock and day."""
    return rows.groupby("symbol")[level].shift()


def steps(raw: Raw, day: pd.Timestamp) -> pd.DataFrame:
    """Every step of the panel's factor after the study up to ``day``, the seam among them: symbol, trade_date, step, ca_basis. The row before the first later one may lie as far back as ``n`` days."""
    columns, n = ["symbol", "trade_date", "adjust_factor", "ca_basis"], 400
    old = pd.read_parquet(raw.path("panel"), columns=columns, filters=[("trade_date", "<=", raw.end), ("trade_date", ">", raw.end - pd.Timedelta(days=n))]).sort_values("trade_date").drop_duplicates("symbol", keep="last")
    rows = pd.concat([old, *raw.later("panel", day, columns)], ignore_index=True)
    rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE)].sort_values(["symbol", "trade_date"], ignore_index=True)
    rows = rows.assign(step=(rows["adjust_factor"] / _before(rows, "adjust_factor")).fillna(1.0))               # a stock's first row is no step
    return rows[(rows["trade_date"] > raw.end) & ~np.isclose(rows["step"], 1, rtol=1e-9, atol=0)].reset_index(drop=True)


def _first_row(raw: Raw, when: pd.DataFrame, by: str, day: pd.Timestamp) -> pd.Series:
    """For each stock and day of ``when`` the stock's first row in the later panel on or after it, where a step of that day shows; NaT without one."""
    rows = pd.concat([NO_ROWS, *raw.later("panel", day, ["symbol", "trade_date"])], ignore_index=True).sort_values("trade_date")
    asked = when[["symbol", by]].reset_index().sort_values(by)
    return pd.merge_asof(asked, rows.assign(row=rows["trade_date"]), left_on=by, right_on="trade_date", by="symbol", direction="forward").set_index("index")["row"].reindex(when.index)


def _factors(raw: Raw, day: pd.Timestamp) -> list[str]:
    """The adjustment goes on from the registered one. Each step of the panel has a reason in its own row, as everywhere else in it; and the table of factors, from which the library is made, has the same steps and no others.
    Before a stock's first row in that table its factor is 1, as the builder of the library takes it: 689009.SH has no page at the vendor, and its first row of all is the step of 2025-10-31."""
    mine, out = steps(raw, day), []
    if (bare := mine["ca_basis"].fillna("").eq("")).any():
        out.append(f"panel: the adjustment factor of {mine.loc[bare, 'symbol'].nunique()} stocks moves without a reason, {[f'{s} ({d.date()})' for s, d in mine.loc[bare, ['symbol', 'trade_date']].head(3).itertuples(index=False)]}")
    columns = ["symbol", "effective_date", "hfq_factor"]
    old = pd.read_parquet(raw.path("adjust_factors"), columns=[*columns, EVENT])
    old = old.loc[moments(old[EVENT]) <= raw.until(raw.end), columns].sort_values("effective_date").drop_duplicates("symbol", keep="last")
    rows = pd.concat([old, *raw.later("adjust_factors", day, columns)], ignore_index=True)
    rows = rows[rows["symbol"].str.fullmatch(fields.A_SHARE)].sort_values(["symbol", "effective_date"], ignore_index=True)
    theirs = rows.assign(step=rows["hfq_factor"] / _before(rows, "hfq_factor").fillna(1.0))[lambda x: (x["effective_date"] > raw.end) & ~np.isclose(x["step"], 1, rtol=1e-9, atol=0)]
    theirs = theirs.assign(trade_date=_first_row(raw, theirs, "effective_date", day)).dropna(subset="trade_date").groupby(["symbol", "trade_date"], as_index=False)["step"].prod()
    both = mine.merge(theirs, on=["symbol", "trade_date"], how="outer", suffixes=("", "_factors")).fillna({"step": 1.0, "step_factors": 1.0})
    if (other := ~np.isclose(both["step"], both["step_factors"], rtol=1e-6, atol=0)).any():
        out.append(f"adjust_factors: {int(other.sum())} steps are not those of the panel, {[f'{s} ({d.date()})' for s, d in both.loc[other, ['symbol', 'trade_date']].head(3).itertuples(index=False)]}")
    return out


def _unsettled(raw: Raw, day: pd.Timestamp) -> list[str]:
    """Rule (7) against the panel in hand: a stock that is not settled cannot be bought on ``day``, and a stand-in stands in the panel with the size that the table of ex-days names."""
    table = pd.read_parquet(raw.rest(EX_DAYS)[0], columns=["symbol", "ex_date", "treated", "step_exchange"])
    table, out = table[(table["ex_date"] <= day) & table["symbol"].str.fullmatch(fields.A_SHARE)], []
    states = pd.concat(raw.later("panel", day, ["symbol", "trade_date", "buy_excluded"]), ignore_index=True)
    free = states.loc[(states["trade_date"] == day) & ~states["buy_excluded"].fillna(False).astype(bool), "symbol"]
    if who := sorted(set(table.loc[table["treated"] == UNRESOLVED, "symbol"]) & set(free)):
        out.append(f"{EX_DAYS}: the panel lets {len(who)} stocks be bought whose ex-day is not settled, {who[:3]}")
    stands = table[table["treated"].isin(STANDS)]
    stands = stands.assign(trade_date=_first_row(raw, stands, "ex_date", day)).dropna(subset="trade_date").merge(steps(raw, day)[["symbol", "trade_date", "step"]], how="left", on=["symbol", "trade_date"])
    if (other := ~np.isclose(stands["step"], stands["step_exchange"].astype(float), rtol=1e-6, atol=0)).any():
        out.append(f"{EX_DAYS}: {int(other.sum())} stand-ins are not in the panel with their size, {[f'{s} ({d.date()})' for s, d in stands.loc[other, ['symbol', 'ex_date']].head(3).itertuples(index=False)]}")
    return out


def _holes(raw: Raw, day: pd.Timestamp) -> list[str]:
    """Event tables without a row of an exchange that always has some, on a session that is not named as missing; and tables that have said nothing for too long. Which stocks lack a bar or a state is counted in
    ``Raw.states``, and the rules say how many may."""
    out = []
    recent = raw.sessions[raw.sessions <= day][-EVENT_SESSIONS:]
    for name, exchanges in ALWAYS.items():
        answered = recent[(recent > raw.end) & (recent <= raw.answers_for(name)) & ~recent.isin(raw.more[name].missing)]
        rows = pd.concat([NO_ROWS, *raw.later(name, day, ["symbol", "trade_date"])], ignore_index=True)
        for exchange in exchanges:
            if len(empty := answered.difference(pd.DatetimeIndex(rows.loc[rows["symbol"].str.endswith(f".{exchange}"), "trade_date"]))):
                out.append(f"{name}: no row of {exchange} on {len(empty)} sessions that are not named as missing, the last of them {empty[-1].date()}. The exchange had some on every day of the study, so this program takes the session for not published. "
                           "The rule (second supplement, (1)) would let it count once a reading after the fifth session still says the same; if it does, this check is changed, through both reviews")
    if day > raw.end + A_QUARTER and (silent := [name for name in REPORTED if not raw.rest(name)]):
        out.append(f"{', '.join(silent)}: not one row in more than {A_QUARTER.days} days since the end of the registered files")
    return out


def _undated(raw: Raw, day: pd.Timestamp) -> list[str]:
    """Stocks with a row in the later panel of which neither the registered master nor a later row tells the day of listing (its 1970 is none). Nobody knows how long they have been listed, and the builders, one of them
    after half an hour, stop at their dividends."""
    rows = pd.concat([NO_ROWS, *raw.later("panel", day, ["symbol", "trade_date"])], ignore_index=True)
    who = sorted(s for s in set(rows["symbol"]) - set(raw.listed.dropna().index) if re.fullmatch(fields.A_SHARE, s))
    return [f"master: no day of listing of {len(who)} stocks that the later panel has: {', '.join(who)}"] if who else []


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


def not_from_the_future(more: Mapping[str, Later], now: pd.Timestamp) -> None:
    """``now``: in China, without a zone. A source cannot have been read later than it is: the clock or the note is wrong, and every rule on hours goes by them."""
    if late := sorted(name for name, one in more.items() if max(one.up_to, one.checked or one.up_to, *(d for d in one.missing)) > now):
        raise Refused(f"it is {now:%Y-%m-%d %H:%M} in China, and these tables say that they were read later: {', '.join(late)}")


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
            if raw.answers_for(name) < day:
                wrong.append(f"{name}: fetched only up to {raw.more[name].up_to}, before the prices of the day were complete")
        elif not table.late and table.read != "monthly" and raw.answers_for(name) < day:
            wrong.append(f"{name}: fetched only up to {raw.more[name].up_to}, which does not answer for this evening" + (f" (the rules, third supplement, (1): {DIVIDENDS})" if name == "dividends" else ""))
    if not wrong:                                # what follows reads them together, and each of them must be sound for that
        wrong = [*_holes(raw, day), *_undated(raw, day), *_factors(raw, day), *_unsettled(raw, day)]
    if wrong:
        raise Incomplete(f"{day.date()} cannot be made, the tables do not go on to it: {'; '.join(wrong)}")


def strangers(raw: Raw, day: pd.Timestamp) -> None:
    """Fourth supplement, point (11): what nobody has looked at stops the evening, and is not read as one of the things that are known. In the files that go on: a word that is not among ``WORDS`` in a column that decides
    something, a state of the panel that its own flag does not follow, and numbers that seem to have another unit. Which columns there are say the registered files; that the later ones have the same is asked in ``check``."""
    wrong = []
    for name, table in TABLES.items():
        schema, when = pq.read_schema(raw.path(name)), table.late or table.when
        columns = {c: words for c, words in WORDS[name].items() if c in schema.names}
        numbers = [f.name for f in schema if (pa.types.is_floating(f.type) or pa.types.is_integer(f.type))] if name in MEASURED else []
        rows = raw.later(name, day, list(dict.fromkeys([*columns, *numbers, when])))
        if not rows:
            continue
        rows = _joined(rows)
        for column, words in columns.items():
            if len(odd := rows.loc[~rows[column].replace(WITH_A_DAY, r"\1", regex=True).isin(words), column]):
                wrong.append(f"{name}: {len(odd)} rows with another {column} than {', '.join(w or 'none' for w in words)}, as {odd.iloc[0]!r}")
        if numbers:
            old = pd.read_parquet(raw.path(name), columns=list(dict.fromkeys([when, *numbers])), filters=[(when, ">", raw.end - pd.Timedelta(days=366)), (when, "<=", raw.end + fields.DECISION)])
            usual, by = old[numbers].abs().where(lambda x: x > 0).median(), moments(rows[when]).dt.normalize()
            apart = pd.DataFrame({c: part_of(x.median(), usual[c]).where(x.count() >= ENOUGH) for c in numbers for x in [rows[c].abs().where(rows[c] != 0).groupby(by)]})
            far = (apart >= OTHER_UNIT) | (apart <= 1 / OTHER_UNIT)
            wrong += [f"{name}: {column} seems to have another unit, on {far.index[far[column]][-1].date()} its median is {apart.loc[far.index[far[column]][-1], column]:.3g} times that of the study's last year" for column in numbers if far[column].any()]
    flags = {"is_st": "st_status", "is_suspended": "suspension_status", "is_limit_up": "limit_up_status", "is_limit_down": "limit_down_status"}
    for rows in raw.later("panel", day, ["symbol", "trade_date", *flags, *flags.values(), "buy_excluded"]):
        said = {f"{status} is TRUE and {flag} is not": rows[status].eq(TRUE) & ~rows[flag].fillna(False).astype(bool) for flag, status in flags.items()}
        said |= {f"{status} is FALSE and {flag} is set": rows[status].eq(FALSE) & rows[flag].fillna(True).astype(bool) for flag, status in flags.items() if flag != "is_suspended"}      # a day without a trade is marked as a halt, and its status is FALSE
        said["st_status is UNKNOWN and the stock may be bought"] = rows["st_status"].eq(UNKNOWN) & ~rows["buy_excluded"].fillna(False).astype(bool)
        wrong += [f"panel: {int(hit.sum())} rows in which {what}, as {rows.loc[hit, 'symbol'].iloc[0]} on {rows.loc[hit, 'trade_date'].iloc[0].date()}" for what, hit in said.items() if hit.any()]
    if wrong:
        raise Refused(f"the tables hold what this program does not know, and no evening is scored on a guess (fourth supplement, (11)): {'; '.join(wrong)}")


def hashes(raw: Raw, names: Sequence[str], day: pd.Timestamp) -> dict[str, str]:
    """sha256 of the files that go on with some tables, as they are now."""
    return {f"later {name}, {path}": hash_file(path) for name in names for path in raw.rest(name)} if day > raw.end else {}


__all__ = ["END", "EVENT_FIELDS", "EX_DAYS", "Incomplete", "Later", "Raw", "Refused", "TABLES", "Table", "UNRESOLVED", "a_time", "check", "hashes", "may_read", "moments", "not_from_the_future", "read_more", "steps", "strangers"]
