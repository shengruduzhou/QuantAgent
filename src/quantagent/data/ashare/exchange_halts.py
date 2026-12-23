"""Dated trading halts from the exchanges' own registers.

Eastmoney's report keeps only the *latest* halt of each security, so every
earlier halt is overwritten and has to be caught on the day. The exchanges
publish complete, date-queryable registers instead:

``SZSE``  report 1798 停复牌提示: an event log. A halt is one record with a halt
          time and, if already known, a resumption time; a later "取消停牌"
          record carries only the resumption time.
``SSE``   GW_PL_JYTS_TFPXX 停复牌信息: one record per halt with its first and
          last halted day; the last day is blank while the halt is running.

Only full-session halts become intervals: intraday halts leave a bar. A halt
that is still open is closed at the last session the register was read for, so
it never explains a session nobody has looked at.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

import pandas as pd

from quantagent.data.ashare.symbols import BOARD_OTHER, SymbolError, identify

# HTTPS: the ST register refresh reads the same host over it every day at 06:00
SZSE_URL = "https://www.szse.cn/api/report/ShowReport/data"
SZSE_REFERER = "https://www.szse.cn/disclosure/memo/index.html"
SSE_URL = "https://query.sse.com.cn/commonSoaQuery.do"
SSE_REFERER = "https://www.sse.com.cn/disclosure/dealinstruc/suspension/stock/"
EVIDENCE = "exchange_halt_register"
SOURCE = {"SZSE": "szse.report_1798", "SSE": "sse.GW_PL_JYTS_TFPXX"}
ENDPOINT = {"SZSE": SZSE_URL, "SSE": SSE_URL}
SUFFIX = {"SZSE": "SZ", "SSE": "SH"}
SSE_PAGE_SIZE = 100
MAX_PAGES = 400
MAX_PAGE_BYTES = 8 << 20               # a page is some tens of kB
SESSION_OPEN = pd.Timedelta(hours=9, minutes=30)

INTERVAL_COLUMNS = ["symbol", "effective_start", "effective_end", "suspension_reason", "evidence",
                    "source", "source_endpoint", "retrieved_at", "available_at", "quality_status",
                    "halt_open", "source_hash"]


class HaltRegisterError(RuntimeError):
    """The register answered with something this parser does not understand."""


# --- retrieval ---------------------------------------------------------------
def fetch_szse(client, start: str, end: str) -> list[dict[str, Any]]:
    """Every register event dated in ``[start, end]`` (all security types)."""
    records: list[dict[str, Any]] = []
    page, pages, total = 1, 1, 0
    while page <= pages:
        out = client.get_json(SZSE_URL, params={
            "SHOWTYPE": "JSON", "CATALOGID": "1798", "TABKEY": "tab1", "txtKsrq": start,
            "txtZzrq": end, "PAGENO": page}, headers={"Referer": SZSE_REFERER})
        if not out.ok:
            raise ConnectionError(f"SZSE {start}..{end} page {page}: {out.retry_class} {out.error}")
        try:
            meta, data = out.payload[0]["metadata"], out.payload[0]["data"]
            pages, total = int(meta["pagecount"]), int(meta["recordcount"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise HaltRegisterError(f"SZSE payload shape changed: {exc!r}") from exc
        if pages > MAX_PAGES:
            raise HaltRegisterError(f"SZSE {start}..{end} has {pages} pages; narrow the window")
        records += data
        page += 1
    if len(records) != total:
        raise HaltRegisterError(f"SZSE {start}..{end}: read {len(records)} of {total} records")
    return records


def fetch_sse(client, start: str, end: str) -> list[dict[str, Any]]:
    """Every register halt overlapping ``[start, end]`` (all product types)."""
    records: list[dict[str, Any]] = []
    page, total = 1, None
    while total is None or len(records) < total:
        out = client.get_json(SSE_URL, params={
            "isPagination": "true", "sqlId": "GW_PL_JYTS_TFPXX", "pageHelp.pageSize": SSE_PAGE_SIZE,
            "pageHelp.pageNo": page, "productCode": "", "keyWords": "",
            "startStopDate": start.replace("-", ""), "endStopDate": end.replace("-", "")},
            headers={"Referer": SSE_REFERER})
        if not out.ok:
            raise ConnectionError(f"SSE {start}..{end} page {page}: {out.retry_class} {out.error}")
        try:
            total, data = int(out.payload["pageHelp"]["total"]), out.payload["result"] or []
        except (KeyError, TypeError, ValueError) as exc:
            raise HaltRegisterError(f"SSE payload shape changed: {exc!r}") from exc
        if not data and len(records) < total or page > MAX_PAGES:
            raise HaltRegisterError(f"SSE {start}..{end}: read {len(records)} of {total} records")
        records += data
        page += 1
    return records


FETCH = {"SZSE": fetch_szse, "SSE": fetch_sse}


# --- parsing -----------------------------------------------------------------
def _equity(code: Any, exchange: str) -> str | None:
    try:
        inst = identify(str(code).zfill(6))
    except SymbolError:
        return None
    if inst.board == BOARD_OTHER or not inst.symbol.endswith("." + SUFFIX[exchange]):
        return None                     # funds, bonds, another exchange's code
    return inst.symbol


def _szse_time(value: Any) -> pd.Timestamp | None:
    """Event time; "开市" is the 09:30 open, a blank cell is None."""
    text = str(value or "").strip()
    if not text:
        return None
    at_open = text.endswith("开市")
    stamp = pd.to_datetime(text.replace("开市", "").strip(), errors="coerce")
    if pd.isna(stamp):
        raise HaltRegisterError(f"unreadable SZSE time {value!r}")
    return stamp.normalize() + SESSION_OPEN if at_open else stamp


def _hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fold_szse(records: Iterable[dict[str, Any]], *, as_of: Any, retrieved_at: str) -> pd.DataFrame:
    """Replay each security's halt/resume events into full-session halt intervals.

    A halt lasts until the first later resumption of the security, whichever
    record carries it. The first and last day count only if no trading was
    possible on them: a halt that begins after the open starts the next day, and
    the day of any resumption is a trading day.
    """
    as_of = pd.Timestamp(as_of).normalize()
    events: dict[str, set[tuple]] = {}
    for record in records:
        symbol = _equity(record.get("zqdm"), "SZSE")
        if symbol is None:
            continue
        halt, resume = _szse_time(record.get("tpkssj")), _szse_time(record.get("fpkssj"))
        if halt is None and resume is None:
            raise HaltRegisterError(f"SZSE record without a date: {record}")
        reason, digest = str(record.get("tpyy") or ""), _hash(record)
        for when, kind in ((halt, "halt"), (resume, "resume")):
            if when is not None:
                # at the same instant a resumption precedes the next halt
                events.setdefault(symbol, set()).add((when, kind == "halt", reason, digest))
    rows = []
    for symbol, items in events.items():
        start = reason = digest = None
        for when, is_halt, why, sha in sorted(items):
            day = when.normalize()
            if is_halt and start is None:
                start = day if when <= day + SESSION_OPEN else day + pd.Timedelta(days=1)
                reason, digest = why, sha
            elif not is_halt and start is not None:
                rows.append((symbol, start, day - pd.Timedelta(days=1), reason, False, digest))
                start = None
        if start is not None:
            rows.append((symbol, start, as_of, reason, True, digest))
    return _frame(rows, "SZSE", retrieved_at)


def fold_sse(records: Iterable[dict[str, Any]], *, as_of: Any, retrieved_at: str) -> pd.DataFrame:
    """Full-day share halts; for a repeated halt the last record given wins."""
    as_of = pd.Timestamp(as_of).normalize()
    latest: dict[tuple, tuple] = {}
    for record in records:
        if record.get("controlType") != "TR":           # bond conversion / put notices
            continue
        stop_time = str(record.get("stopTime") or "")
        if stop_time not in ("", "WH"):                 # 9:30-10:30, morning, afternoon
            continue
        symbol = _equity(record.get("productCode"), "SSE")
        if symbol is None:
            continue
        start = pd.to_datetime(record.get("startStopDate"), format="%Y%m%d", errors="coerce")
        raw_end = str(record.get("endStopDate") or "")
        end = pd.to_datetime(raw_end, format="%Y%m%d", errors="coerce") if raw_end else as_of
        if pd.isna(start) or pd.isna(end):
            raise HaltRegisterError(f"SSE record with an unreadable date: {record}")
        if end < start:
            if raw_end:
                raise HaltRegisterError(f"SSE halt ends before it starts: {record}")
            continue                                    # announced, not started yet
        latest[(symbol, start)] = (symbol, start, min(end, as_of), str(record.get("stopReason") or ""),
                                   not raw_end, _hash(record))
    return _frame(list(latest.values()), "SSE", retrieved_at)


FOLD = {"SZSE": fold_szse, "SSE": fold_sse}
#: ``quality_status`` of register rows queried per security, not from a complete
#: read of the market: valid halts, but the absence of a security says nothing.
#: A refresh carries such rows unchanged until a complete read replaces them.
SEEDED = "SEEDED_PER_SECURITY_QUERY"
#: Keys every record carries (checked on all stored records, 2024-01..2026-12).
REQUIRED_KEYS = {"SZSE": {"zqdm", "tpkssj", "fpkssj"},
                 "SSE": {"productCode", "controlType", "startStopDate", "endStopDate"}}


def validate_month(exchange: str, records: list[dict[str, Any]], *, end: str,
                   retrieved_at: str) -> None:
    """Refuse one month's read unless it is non-empty and every record parses.

    No whole market goes a month without a halt or resumption, so an empty
    reply is a failed read, not evidence that nothing was halted.
    """
    if not records:
        raise HaltRegisterError(f"{exchange} returned no records for the month to {end}")
    for record in records:
        missing = REQUIRED_KEYS[exchange] - set(record)
        if missing:
            raise HaltRegisterError(f"{exchange} record without {sorted(missing)}: {record}")
    FOLD[exchange](records, as_of=end, retrieved_at=retrieved_at)


def refused_changes(exchange: str, existing: pd.DataFrame, new: pd.DataFrame, *, start: Any,
                    as_of: Any) -> list[dict[str, Any]]:
    """Known halts that a read of ``[start, as_of]`` contradicts, with old and new row.

    A read may add halts, extend a running one and record its end. It may not
    lose a halt, nor lengthen or reopen one that had ended when it was last read:
    a reply without the resumption record does exactly that. SZSE's event log
    shows a halt that began in the period, SSE's list every halt overlapping it.
    """
    old = existing[existing["source"] == SOURCE[exchange]]
    column = "effective_start" if exchange == "SZSE" else "effective_end"
    old = old[(pd.to_datetime(old[column]) >= pd.Timestamp(start))
              & (pd.to_datetime(old["effective_start"]) <= pd.Timestamp(as_of))]
    rows = {(r.symbol, pd.Timestamp(r.effective_start)): r for r in new.itertuples()}
    known = set(zip(existing["symbol"], pd.to_datetime(existing["effective_start"])))
    out = []
    for was in old.itertuples():
        now = rows.get((was.symbol, pd.Timestamp(was.effective_start)))
        ended = not was.halt_open and pd.Timestamp(was.effective_end) < register_as_of(was.retrieved_at)
        if now is None:
            problem = "missing"
        elif ended and (now.halt_open or pd.Timestamp(now.effective_end) > pd.Timestamp(was.effective_end)):
            problem = "ended halt reopened" if now.halt_open else "ended halt lengthened"
        else:
            continue
        out.append({"symbol": was.symbol, "start": str(pd.Timestamp(was.effective_start).date()),
                    "problem": problem, "old": _brief(was),
                    "new": [_brief(row) for key, row in rows.items() if row is now
                            or (now is None and key[0] == was.symbol and key not in known)]})
    return out


def _brief(row: Any) -> dict[str, Any]:
    return {
        "effective_start": str(pd.Timestamp(row.effective_start).date()),
        "effective_end": str(pd.Timestamp(row.effective_end).date()),
        "halt_open": bool(row.halt_open), "suspension_reason": row.suspension_reason}


def _frame(rows: list[tuple], exchange: str, retrieved_at: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "effective_start", "effective_end",
                                        "suspension_reason", "halt_open", "source_hash"])
    frame["evidence"] = EVIDENCE
    frame["source"] = SOURCE[exchange]
    frame["source_endpoint"] = ENDPOINT[exchange]
    frame["retrieved_at"] = retrieved_at
    frame["available_at"] = pd.to_datetime(frame["effective_start"]).dt.strftime("%Y-%m-%d")
    frame["quality_status"] = "OK"
    return (frame[frame["effective_end"] >= frame["effective_start"]]
            .sort_values(["symbol", "effective_start"]).reset_index(drop=True)[INTERVAL_COLUMNS])


def register_as_of(retrieved_at: Any) -> pd.Timestamp:
    """Last session day a register read can speak for.

    Before the open (09:30 CST) today's resumptions may still be missing, so the
    read only covers yesterday.
    """
    stamp = pd.Timestamp(retrieved_at)
    stamp = (stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp).tz_convert("Asia/Shanghai")
    day = stamp.tz_localize(None).normalize()
    return day if (stamp.hour, stamp.minute) >= (9, 30) else day - pd.Timedelta(days=1)
