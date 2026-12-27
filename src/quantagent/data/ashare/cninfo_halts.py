"""Shenzhen's halts from cninfo's daily list, for days on which report 1798 was not read.

``www.cninfo.com.cn`` lists, per day, the halts that start and the resumptions
that take effect that day. It does **not** list who is halted: that is replayed
from a known state (report 1798, 2026-04 to 2026-06) through every session since,
and one unread session makes every later day unknown. ENG_EOD5 says when the
result may be compared with a closing capture.

These rules keep a missing record from passing as "nothing halted":

* an answer counts only if it has the known keys and labels, echoes the day asked
  for, reports no error, holds at least one Shenzhen row and was read after that
  day's close. A day whose Shenzhen part is empty while others are filled counts
  only when two readings at least twelve hours apart both show it;
* an answer that is empty altogether, date included, counts as a day without a new
  halt or resumption only when two such readings at least twelve hours apart were
  each followed, in the same run, by an answer for a neighbouring day already read
  that names that day and has Shenzhen rows, Shanghai's register was read to the
  day and shows no halt beginning or ending on it, and no reading with rows exists;
* a delisting ends a halt (the list never says so);
* a pause inside a session shows that the share traded that day and ends an
  older halt: the list leaves out some resumptions, among them those into the
  delisting period;
* trading ends a halt for the days after it only when the published capture and
  TickFlow both show it, and says so. The day itself keeps the name, so that the
  comparison of that day fails.

A label or a shape this module does not know makes the day unread: it is never
guessed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import pandas as pd

from quantagent.data.ashare import exchange_halts as eh
from quantagent.data.ashare.eod_reconcile import FIRST_COUNTED, register_sha256
from quantagent.data.ashare.symbols import BOARD_OTHER, SymbolError, identify

URL = "https://www.cninfo.com.cn/new/information/getSuspensionResumptions"
SOURCE = "cninfo.getSuspensionResumptions"
BASE_SOURCE = eh.SOURCE["SZSE"]
#: The first session for which Shenzhen's halts may be taken from here.
FIRST_SESSION = FIRST_COUNTED
#: Report 1798 was read completely for these months; the replay starts from it.
BASE_MONTHS = ("2026-04", "2026-05", "2026-06")
CHAIN_START = pd.Timestamp("2026-07-01")

CST = dt.timezone(dt.timedelta(hours=8))
FINAL_AFTER = dt.time(15, 30)              # a day's list is complete only after its close
SECOND_READING = dt.timedelta(hours=12)
SZ_GROUP = "szSRTbTrade0111"
LISTS = {"suspensionTbTrades": "halt", "resumptionTbTrades": "resume"}
#: Every key of the answers stored up to 2026-12-27 (336 of the chain and the probe, 144 of 2024).
GROUPS = ("szshSRTbTrade0111", "bjSRTbTrade0111", "szSRTbTrade0111", "szmbSRTbTrade0111", "szmeSRTbTrade0111",
          "szcnSRTbTrade0111", "shSRTbTrade0111", "shmbSRTbTrade0111", "shkcpSRTbTrade0111")
GROUP_KEYS = (*LISTS, "keepSuspensionTbTrades")
ROW_KEYS = frozenset((
    "f001d0111", "f002d0111", "f004v0111", "f005v0111", "f006v0111", "f007v0111", "f009v0111", "f010v0111",
    "lastMtime", "obIsvalid0111", "obMemo0111", "obModtime0111", "obObjectId", "obRectime0111", "obSecname0111",
    "obSeccode0111", "obSeqId", "tradeType"))
#: How the index line of an empty answer names the control request that followed it.
CONTROL_KEYS = ("day", "file", "sha256")
ONE_DAY = "停牌1天"
NOT_A_HALTED_DAY = ("停牌1小时", "停牌半天")
LABELS = {ONE_DAY, *NOT_A_HALTED_DAY, "停牌", "今起停牌", "连续停牌", "今起复牌", "取消停牌", "特停", None}
SESSION_OPEN = pd.Timedelta(hours=9, minutes=30)
AFTER_OPEN = SESSION_OPEN + pd.Timedelta(seconds=1)
STILL_OPEN = pd.Timestamp("2200-01-01")


class NotRead(RuntimeError):
    """The halted set of that day cannot be known from what was read."""


class UnknownShape(RuntimeError):
    """The answer holds something this module does not understand."""


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _when(value: Any) -> pd.Timestamp | None:
    """The vendor's milliseconds as China time without a zone; None where empty."""
    if value in (None, ""):
        return None
    return pd.Timestamp(dt.datetime.fromtimestamp(int(value) / 1000, CST).replace(tzinfo=None))


# --- one answer --------------------------------------------------------------
def classify(body: bytes, day: str) -> tuple[str, dict[str, Any] | None, str | None]:
    """``(state, payload, why it cannot be used)`` for one answer to ``day``.

    ``READ``: rows for the day, Shenzhen's among them. ``NO_SZ``: rows, none of
    Shenzhen's. ``EMPTY``: the date, the error and every group are empty.
    ``UNKNOWN``: the list's answer with a key, a label or a row not understood.
    ``FOREIGN``: not the list's answer to this day (a block page, another day, an
    error).
    """
    try:
        payload = json.loads(body)
    except ValueError:
        return "FOREIGN", None, "not JSON"
    if not isinstance(payload, dict) or not {"date", "error"} <= set(payload) or not set(GROUPS) & set(payload):
        return "FOREIGN", None, "not an answer of the list"
    if payload["error"] is not None:
        return "FOREIGN", None, f"the list reports an error: {str(payload['error'])[:80]}"
    if payload["date"] is not None and payload["date"] != day:
        return "FOREIGN", None, f"an answer for {str(payload['date'])[:20]}"
    try:
        _check_keys(payload)
        rows = rows_of(payload)
        for row in rows:
            if row["label"] not in LABELS:
                raise UnknownShape(f"unknown label {row['label']!r} for {row['code']}")
        for exchange in ("SZSE", "SSE", "BSE"):
            events_of(rows, exchange)
    except UnknownShape as why:
        return "UNKNOWN", None, str(why)
    if payload["date"] is None:
        return ("UNKNOWN", None, "rows without a date") if rows else ("EMPTY", payload, None)
    if not rows:
        return "UNKNOWN", None, "the day is named and nothing is listed"
    shenzhen_rows = any((payload[SZ_GROUP] or {}).get(key) for key in LISTS)
    return ("READ" if shenzhen_rows else "NO_SZ"), payload, None


def _check_keys(payload: Mapping[str, Any]) -> None:
    known = {"date", "error", *GROUPS}
    if set(payload) != known:
        raise UnknownShape(f"keys not known or missing: {sorted(set(payload) ^ known)}")
    for name in GROUPS:
        group = payload[name]
        if group is None:
            continue
        if not isinstance(group, dict) or not set(group) <= set(GROUP_KEYS):
            raise UnknownShape(f"{name} is not the group it was: {sorted(set(group) - set(GROUP_KEYS)) if isinstance(group, dict) else type(group).__name__}")
        for key, rows in group.items():
            if rows is None:
                continue
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise UnknownShape(f"{name}.{key} is not a list of rows")
            if strange := sorted({k for row in rows for k in row} - ROW_KEYS):
                raise UnknownShape(f"unknown row keys in {name}.{key}: {strange}")


def rows_of(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every distinct row of one answer, all boards and security types."""
    rows: dict[tuple, dict[str, Any]] = {}
    for group in payload.values():
        if not isinstance(group, dict):
            continue
        if group.get("keepSuspensionTbTrades"):
            raise UnknownShape("the list of continuing halts holds rows; it was empty in every answer seen")
        for key, kind in LISTS.items():
            for raw in group.get(key) or []:
                try:
                    row = {"code": str(raw["obSeccode0111"]), "list": kind,
                           "halt_start": _when(raw.get("f001d0111")), "resumption": _when(raw.get("f002d0111")),
                           "label": raw.get("f004v0111"), "reason": raw.get("f005v0111"),
                           "security_type": raw.get("f006v0111"), "vendor_written": _when(raw.get("obRectime0111")),
                           "vendor_changed": _when(raw.get("obModtime0111"))}
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise UnknownShape(f"unreadable row: {exc!r}") from exc
                rows[tuple(row[c] for c in ("code", "list", "halt_start", "resumption", "label", "reason"))] = row
    return list(rows.values())


def a_share(code: Any, exchange: str) -> str | None:
    """The symbol of an A share of that exchange; None for funds, bonds, B shares and other exchanges.

    The closing captures hold A shares only, so a halted B share would be a difference of its own making.
    """
    try:
        inst = identify(str(code).zfill(6))
    except SymbolError:
        return None
    suffix = {"SZSE": ".SZ", "SSE": ".SH", "BSE": ".BJ"}[exchange]
    keep = inst.board != BOARD_OTHER and inst.security_type == "A_share" and inst.symbol.endswith(suffix)
    return inst.symbol if keep else None


def events_of(rows: Iterable[Mapping[str, Any]], exchange: str) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """Of one exchange's shares: (halt and resumption events, halts of one stated day without a
    resumption, ``(symbol, day)`` of the pauses inside a session)."""
    events, single, pauses = [], [], []
    for row in rows:
        symbol = a_share(row["code"], exchange)
        if symbol is None:
            continue
        label, start, end = row["label"], row["halt_start"], row["resumption"]
        if label not in LABELS:
            raise UnknownShape(f"unknown label {label!r} for {symbol}")
        if label in NOT_A_HALTED_DAY:      # an hour or half a day: the share traded the rest of it
            if start is not None:
                pauses.append((symbol, start.normalize()))
            continue
        if label is None:                  # seen only on the pauses inside a session
            if start is None or end is None or start.date() != end.date():
                raise UnknownShape(f"a row without a label that is not a pause inside one session: {symbol}")
            pauses.append((symbol, start.normalize()))
            continue
        if (row["list"] == "halt" and start is None) or (row["list"] == "resume" and end is None):
            raise UnknownShape(f"a {row['list']} row of {symbol} without its own time")
        if row["list"] == "halt" and end is None and label == ONE_DAY:
            day = start.normalize()
            single.append((symbol, day if start <= day + SESSION_OPEN else day + pd.Timedelta(days=1)))
            continue
        if start is not None:
            events.append((start, True, symbol))
        if end is not None:
            events.append((end, False, symbol))
    return events, single, pauses


def base_events(records: Iterable[Mapping[str, Any]]) -> list[tuple]:
    """The events of report 1798 records, as ``exchange_halts.fold_szse`` reads them."""
    events = []
    for record in records:
        symbol = a_share(record.get("zqdm"), "SZSE")
        if symbol is None:
            continue
        for key, is_halt in (("tpkssj", True), ("fpkssj", False)):
            when = eh._szse_time(record.get(key))
            if when is not None:
                events.append((when, is_halt, symbol))
    return events


def intervals(events: Iterable[tuple], single: Iterable[tuple] = (),
              traded: Iterable[tuple] = ()) -> tuple[list[tuple], list[tuple]]:
    """(``(symbol, first, last)`` full halted days, halts ended by trading as ``(symbol, day)``).

    ``traded`` holds ``(symbol, session)`` of real trading: a halt in force at
    that open ends there. A halt that begins later that day stands.
    """
    ordered = [(when, is_halt, symbol, False) for when, is_halt, symbol in events]
    ordered += [(pd.Timestamp(day) + AFTER_OPEN, False, symbol, True) for symbol, day in traded]
    halted: dict[str, pd.Timestamp] = {}
    out, ended = [], []
    # at the same instant a resumption precedes the next halt
    for when, is_halt, symbol, by_trading in sorted(ordered):
        day = when.normalize()
        if is_halt and symbol not in halted:
            halted[symbol] = day if when <= day + SESSION_OPEN else day + pd.Timedelta(days=1)
        elif not is_halt and symbol in halted:
            start = halted.pop(symbol)
            if by_trading:
                if start > day:             # it has not begun: trading says nothing about it
                    halted[symbol] = start
                    continue
                ended.append((symbol, day))
            out.append((symbol, start, day - pd.Timedelta(days=1)))
    out += [(symbol, start, STILL_OPEN) for symbol, start in halted.items()]
    out += [(symbol, day, day) for symbol, day in single]
    return [row for row in out if row[2] >= row[1]], ended


def halted_on(rows: Iterable[tuple], session: Any) -> set[str]:
    session = pd.Timestamp(session)
    return {symbol for symbol, start, end in rows if start <= session <= end}


# --- the store ---------------------------------------------------------------
class Store:
    """``raw/<day>.json`` (then ``<day>.2.json``, never overwritten), ``raw/index.jsonl`` and ``base/``."""

    def __init__(self, root: Path):
        self.root, self.raw, self.base = Path(root), Path(root) / "raw", Path(root) / "base"
        self.index = self.raw / "index.jsonl"

    def records(self) -> list[dict[str, Any]]:
        """The index; a line that is no record (a write cut short) is named and its reading does not count."""
        if not self.index.exists():
            return []
        out = []
        for number, line in enumerate(self.index.read_text(encoding="utf-8", errors="replace").split("\n"), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not {"day", "file", "sha256", "http_status", "retrieved_at"} <= set(record):
                    raise ValueError("fields are missing")
            except (ValueError, TypeError) as exc:
                print(f"{self.index}: line {number} is no record, its reading does not count ({exc})", file=sys.stderr)
                continue
            out.append(record)
        return out

    def body(self, record: Mapping[str, Any]) -> bytes:
        body = (self.raw / record["file"]).read_bytes()
        if sha256(body) != record["sha256"]:
            raise NotRead(f"{record['file']} is not the answer that was stored")
        return body

    def append(self, day: str, body: bytes, *, retrieved_at: str, http_status: int, origin: str,
               run: str | None = None, control: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Keep one answer. ``control`` is the record of the request that followed an empty answer in ``run``."""
        self.raw.mkdir(parents=True, exist_ok=True)
        for number in range(1, 1000):
            name = f"{day}.json" if number == 1 else f"{day}.{number}.json"
            try:
                with open(self.raw / name, "xb") as handle:
                    handle.write(body)
                break
            except FileExistsError:
                continue
        else:
            raise NotRead(f"too many readings of {day}")
        state, _, why = classify(body, day) if http_status == 200 else ("FOREIGN", None, f"HTTP {http_status}")
        record = {"day": day, "file": name, "sha256": sha256(body), "bytes": len(body), "http_status": http_status,
                  "state": state, "retrieved_at": retrieved_at, "origin": origin,
                  **({"reason": why} if why else {}), **({"run": run} if run else {}),
                  **({"control": {key: control[key] for key in CONTROL_KEYS}} if control else {})}
        cut = self.index.exists() and self.index.stat().st_size and not self.index.read_bytes().endswith(b"\n")
        with open(self.index, "a", encoding="utf-8") as handle:     # one write: a cut line never takes the next
            handle.write(("\n" if cut else "") + json.dumps(record) + "\n")
            handle.flush()
        return record

    def confirmed(self, record: Mapping[str, Any], records: list[dict[str, Any]]) -> bool:
        """An empty answer whose run got, right after it, a neighbouring day's answer with Shenzhen rows."""
        control = record.get("control")
        if not control or not record.get("run"):
            return False
        for other in records:
            if all(other.get(key) == control.get(key) for key in CONTROL_KEYS):
                return (other["day"] != record["day"] and other.get("run") == record["run"] and other["http_status"] == 200
                        and other["retrieved_at"] >= record["retrieved_at"]
                        and classify(self.body(other), other["day"])[0] == "READ")
        return False

    def reading(self, day: str, records: list[dict[str, Any]], until: str | None = None) -> dict[str, Any] | None:
        """The reading that counts for ``day``: read after the close, and no later than ``until``.

        Answers with rows go before empty ones, and if the latest of them is not
        understood the day is unread.
        """
        closed = dt.datetime.combine(dt.date.fromisoformat(day), FINAL_AFTER, CST)
        final = sorted((r for r in records if r["day"] == day and r["http_status"] == 200
                        and dt.datetime.fromisoformat(r["retrieved_at"]) >= closed
                        and (until is None or r["retrieved_at"] <= until)), key=lambda r: r["retrieved_at"])
        states = [(r, classify(self.body(r), day)[0]) for r in final]
        listed = [(r, state) for r, state in states if state in ("READ", "NO_SZ", "UNKNOWN")]
        if listed:
            if listed[-1][1] == "UNKNOWN":
                return None
            read = [r for r, state in listed if state == "READ"]
            if read:
                return read[-1]
            same = [r for r, state in listed if state == "NO_SZ"]
        else:
            same = [r for r, state in states if state == "EMPTY" and self.confirmed(r, records)]
        if same and (dt.datetime.fromisoformat(same[-1]["retrieved_at"])
                     - dt.datetime.fromisoformat(same[0]["retrieved_at"])) >= SECOND_READING:
            return same[-1]
        return None

    def rows(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        return rows_of(json.loads(self.body(record)))

    def base_records(self) -> list[dict[str, Any]]:
        """Report 1798's records of the base months, each file as it was copied."""
        path = self.base / "manifest.json"
        if not path.exists():
            raise NotRead("the base months of report 1798 are not copied here yet")
        held, records = json.loads(path.read_text(encoding="utf-8"))["files"], []
        for month in BASE_MONTHS:
            name = f"szse_{month}.json"
            body = (self.base / name).read_bytes()
            if sha256(body) != held[name]:
                raise NotRead(f"base/{name} is not the file that was copied")
            records += json.loads(body)["records"]
        return records


def shanghai_quiet(spans: Iterable[tuple], read_to: Any,
                   delisted: Mapping[str, Any] | None = None) -> Callable[[pd.Timestamp, pd.Timestamp], bool]:
    """Whether Shanghai's register, read to ``day``, shows no A share halt beginning or ending on it."""
    spans = list(spans)

    def quiet(day: pd.Timestamp, previous: pd.Timestamp) -> bool:
        if read_to is None or day > pd.Timestamp(read_to):
            return False
        gone = {s for s, when in (delisted or {}).items() if pd.Timestamp(when) <= day}
        return halted_on(spans, day) - gone == halted_on(spans, previous) - gone

    return quiet


def shenzhen(store: Store, session: Any, sessions: Iterable[Any], *,
             traded: Mapping[pd.Timestamp, set[str]] | None = None,
             delisted: Mapping[str, Any] | None = None, until: str | None = None,
             quiet: Callable[[pd.Timestamp, pd.Timestamp], bool] | None = None) -> tuple[frozenset[str], dict[str, Any]]:
    """(Shenzhen A shares halted for the whole of ``session``, what they were derived from).

    ``traded`` maps an earlier session to the names that traded in its published
    capture and in TickFlow's bars. ``until`` takes only the readings made up to
    then, so that a recorded result can be derived again. ``quiet`` says whether
    Shanghai's register allows a day to be taken from an empty answer
    (``shanghai_quiet``). Raises ``NotRead`` while any session from 2026-07-01 to
    ``session`` is not read.
    """
    session = pd.Timestamp(session)
    calendar = sorted(map(pd.Timestamp, sessions))
    needed = [d for d in calendar if CHAIN_START <= d <= session]
    if not needed or needed[-1] != session:
        raise NotRead(f"{session.date()} is not a session after the base period")
    records = store.records()
    chosen = {d: store.reading(str(d.date()), records, until) for d in needed}
    missing = [str(d.date()) for d, record in chosen.items() if record is None]
    if missing:
        raise NotRead(f"{len(missing)} of {len(needed)} sessions not read, the first {missing[0]}")
    empty = [d for d, record in chosen.items() if classify(store.body(record), str(d.date()))[0] == "EMPTY"]
    for day in empty:
        earlier = [d for d in calendar if d < day]
        if quiet is None or not earlier or not quiet(day, earlier[-1]):
            raise NotRead(f"the empty answer for {day.date()} is not confirmed by Shanghai's register")
    events, single, pauses = base_events(store.base_records()), [], []
    for record in chosen.values():
        more, one, seen = events_of(store.rows(record), "SZSE")
        events, single, pauses = events + more, single + one, pauses + seen
    pauses += [(symbol, pd.Timestamp(day)) for day, names in (traded or {}).items()
               if CHAIN_START <= pd.Timestamp(day) < session for symbol in sorted(names)]
    spans, ended = intervals(events, single, pauses)
    gone = {s for s, day in (delisted or {}).items() if pd.Timestamp(day) <= session}
    names = frozenset(halted_on(spans, session) - gone)
    return names, {
        "source": SOURCE, "base": BASE_SOURCE, "sha256": register_sha256(names),
        "read_until": max(record["retrieved_at"] for record in chosen.values()), "sessions_read": len(needed),
        "days_taken_empty": [str(d.date()) for d in empty],
        "ended_by_trading": sorted([symbol, str(day.date())] for symbol, day in set(ended))}


def captures_in(published: Path) -> dict[pd.Timestamp, set[str]]:
    """Per published closing capture: the names with real trading in it."""
    out = {}
    for folder in sorted(Path(published).iterdir()) if Path(published).exists() else []:
        path = folder / "daily_bars.parquet"
        if not path.exists():
            continue
        if json.loads((folder / "manifest.json").read_text())["files"][path.name]["sha256"] != sha256(path.read_bytes()):
            raise NotRead(f"{path} is not the file that was published")
        bars = pd.read_parquet(path, columns=["symbol", "volume"])
        out[pd.Timestamp(folder.name)] = set(bars.loc[bars["volume"].gt(0), "symbol"])
    return out
