"""Shenzhen's halts from cninfo's daily list, for days on which report 1798 was not read.

``www.cninfo.com.cn`` lists, per day, the halts that start and the resumptions
that take effect that day. It does **not** list who is halted: that is replayed
from a known state (report 1798, 2026-04 to 2026-06) through every session since,
and one unread session makes every later day unknown. ENG_EOD4 (revision of
2026-12-27) says when the result may be compared with a closing capture.

Three rules keep a missing record from passing as "nothing halted":

* an answer counts only if it echoes the day asked for, reports no error, holds
  at least one Shenzhen row and was read after that day's close. A day whose
  Shenzhen part is empty while others are filled counts only when two readings
  at least twelve hours apart both show it;
* a delisting ends a halt (the list never says so);
* a pause inside a session shows that the share traded that day and ends an
  older halt: the list leaves out some resumptions, among them those into the
  delisting period;
* a capture that shows real trading ends a halt for the days after it, and says
  so. The day itself keeps the name, so that the comparison of that day fails.

A label or a shape this module does not know raises: it is never guessed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from quantagent.data.ashare import exchange_halts as eh
from quantagent.data.ashare.symbols import BOARD_OTHER, SymbolError, identify

URL = "https://www.cninfo.com.cn/new/information/getSuspensionResumptions"
SOURCE = "cninfo.getSuspensionResumptions"
BASE_SOURCE = eh.SOURCE["SZSE"]
#: The first session for which ENG_EOD4 may take Shenzhen's halts from here.
FIRST_SESSION = pd.Timestamp("2026-12-28")
#: Report 1798 was read completely for these months; the replay starts from it.
BASE_MONTHS = ("2026-04", "2026-05", "2026-06")
CHAIN_START = pd.Timestamp("2026-07-01")

CST = dt.timezone(dt.timedelta(hours=8))
FINAL_AFTER = dt.time(15, 30)              # a day's list is complete only after its close
SECOND_READING = dt.timedelta(hours=12)
SZ_GROUP = "szSRTbTrade0111"
LISTS = {"suspensionTbTrades": "halt", "resumptionTbTrades": "resume"}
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
def classify(body: bytes, day: str) -> tuple[str, dict[str, Any] | None]:
    """``("READ" | "NO_SZ" | "NOT_READ", payload)`` for one answer to ``day``."""
    try:
        payload = json.loads(body)
        if payload["date"] != day or payload["error"] is not None:
            return "NOT_READ", None
        counts = {name: sum(len(group.get(key) or []) for key in (*LISTS, "keepSuspensionTbTrades"))
                  for name, group in payload.items() if isinstance(group, dict)}
    except (ValueError, KeyError, TypeError, AttributeError):
        return "NOT_READ", None
    if not any(counts.values()):
        return "NOT_READ", None
    return ("READ" if counts.get(SZ_GROUP) else "NO_SZ"), payload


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


def traded_names(captures: Mapping[Any, tuple[set[str], str]]) -> list[tuple]:
    return [(symbol, day) for day, (names, _) in captures.items() for symbol in names]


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
        if not self.index.exists():
            return []
        return [json.loads(line) for line in self.index.read_text(encoding="utf-8").splitlines() if line.strip()]

    def body(self, record: Mapping[str, Any]) -> bytes:
        body = (self.raw / record["file"]).read_bytes()
        if sha256(body) != record["sha256"]:
            raise NotRead(f"{record['file']} is not the answer that was stored")
        return body

    def append(self, day: str, body: bytes, *, retrieved_at: str, http_status: int, origin: str) -> dict[str, Any]:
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
        record = {"day": day, "file": name, "sha256": sha256(body), "bytes": len(body), "http_status": http_status,
                  "state": classify(body, day)[0] if http_status == 200 else "NOT_READ",
                  "retrieved_at": retrieved_at, "origin": origin}
        with open(self.index, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    def reading(self, day: str, records: list[dict[str, Any]], until: str | None = None) -> dict[str, Any] | None:
        """The reading that counts for ``day``: read after the close, and no later than ``until``."""
        closed = dt.datetime.combine(dt.date.fromisoformat(day), FINAL_AFTER, CST)
        final = sorted((r for r in records if r["day"] == day and r["http_status"] == 200
                        and dt.datetime.fromisoformat(r["retrieved_at"]) >= closed
                        and (until is None or r["retrieved_at"] <= until)), key=lambda r: r["retrieved_at"])
        read = [r for r in final if classify(self.body(r), day)[0] == "READ"]
        if read:
            return read[-1]
        empty = [r for r in final if classify(self.body(r), day)[0] == "NO_SZ"]
        if empty and (dt.datetime.fromisoformat(empty[-1]["retrieved_at"])
                      - dt.datetime.fromisoformat(empty[0]["retrieved_at"])) >= SECOND_READING:
            return empty[-1]
        return None

    def rows(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        return rows_of(json.loads(self.body(record)))

    def base_records(self) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
        """(report 1798 records of the base months, the hash of each file)."""
        path = self.base / "manifest.json"
        if not path.exists():
            raise NotRead("the base months of report 1798 are not copied here yet")
        held, records, hashes = json.loads(path.read_text(encoding="utf-8"))["files"], [], []
        for month in BASE_MONTHS:
            name = f"szse_{month}.json"
            body = (self.base / name).read_bytes()
            if sha256(body) != held[name]:
                raise NotRead(f"base/{name} is not the file that was copied")
            records += json.loads(body)["records"]
            hashes.append((name, held[name]))
        return records, hashes


def shenzhen(store: Store, session: Any, sessions: Iterable[Any], *,
             captures: Mapping[pd.Timestamp, tuple[set[str], str]] | None = None,
             delisted: Mapping[str, Any] | None = None,
             until: str | None = None) -> tuple[frozenset[str], dict[str, Any]]:
    """(Shenzhen shares halted for the whole of ``session``, what they were derived from).

    ``captures`` maps an earlier session to (names with real trading in its
    published capture, hash of that file). ``until`` takes only the readings made
    up to then, so that a recorded result can be derived again. Raises
    ``NotRead`` while any session from 2026-07-01 to ``session`` is not read.
    """
    session = pd.Timestamp(session)
    needed = [d for d in map(pd.Timestamp, sessions) if CHAIN_START <= d <= session]
    if not needed or needed[-1] != session:
        raise NotRead(f"{session.date()} is not a session after the base period")
    records = store.records()
    chosen = {d: store.reading(str(d.date()), records, until) for d in needed}
    missing = [str(d.date()) for d, record in chosen.items() if record is None]
    if missing:
        raise NotRead(f"{len(missing)} of {len(needed)} sessions not read, the first {missing[0]}")
    base, hashes = store.base_records()
    events, single, pauses = base_events(base), [], []
    for record in chosen.values():
        more, one, seen = events_of(store.rows(record), "SZSE")
        events, single, pauses = events + more, single + one, pauses + seen
    earlier = {pd.Timestamp(d): held for d, held in (captures or {}).items() if CHAIN_START <= pd.Timestamp(d) < session}
    spans, ended = intervals(events, single, pauses + traded_names(earlier))
    gone = {s for s, day in (delisted or {}).items() if pd.Timestamp(day) <= session}
    used = [("base", name, digest) for name, digest in hashes]
    used += [("day", str(d.date()), record["sha256"]) for d, record in chosen.items()]
    used += [("capture", str(d.date()), digest) for d, (_, digest) in sorted(earlier.items())]
    return frozenset(halted_on(spans, session) - gone), {
        "source": SOURCE, "base": BASE_SOURCE, "sha256": sha256(json.dumps(used).encode()),
        "read_until": max(record["retrieved_at"] for record in chosen.values()), "sessions_read": len(needed),
        "ended_by_trading": sorted([symbol, str(day.date())] for symbol, day in ended)}


def captures_in(published: Path) -> dict[pd.Timestamp, tuple[set[str], str]]:
    """Per published closing capture: the names with real trading in it, and the hash of its bars file."""
    out = {}
    for folder in sorted(Path(published).iterdir()) if Path(published).exists() else []:
        path = folder / "daily_bars.parquet"
        if not path.exists():
            continue
        digest = sha256(path.read_bytes())
        if json.loads((folder / "manifest.json").read_text())["files"][path.name]["sha256"] != digest:
            raise NotRead(f"{path} is not the file that was published")
        bars = pd.read_parquet(path, columns=["symbol", "volume"])
        out[pd.Timestamp(folder.name)] = (set(bars.loc[bars["volume"].gt(0), "symbol"]), digest)
    return out
