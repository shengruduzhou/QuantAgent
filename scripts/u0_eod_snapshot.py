#!/usr/bin/env python3
"""Whole-market end-of-day snapshot: raw payload, bars, dated evidence, manifest.

  capture    take tonight's quotes (~15 requests), validate, publish one session;
  reconcile  compare a published session with TickFlow bars (rule ENG_EOD5) and
             append the result to the ledger;
  status     published sessions and the acceptance state derived from the ledger.

Layout under ``runtime/data/u0/eod_snapshots/``:

  captures/<session>/<HHMMSS>/   gzip vendor responses + manifest (never deleted,
                                 also kept when the capture is refused)
  published/<session>/           daily_bars.parquet, security_evidence.parquet,
                                 manifest.json; appears atomically or not at all
  refused/                       one JSON with every reason per run that published
                                 nothing on a trading day, crashes included
  reconciliation/                append-only ledger

A published session is immutable: rerunning verifies its hashes and makes no
request. The vendor's answers are stored before anything is judged, because a
session cannot be asked for again. Snapshot bars feed no panel until ENG_EOD5 is
ACCEPTED, and then only sessions that passed it themselves.

Exit codes: 0 published, already published or no session today; 2 network not
allowed; 4 refused, or reconciled without a pass; 5 published files or the ledger damaged; 73 another run holds the lock.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import fcntl
import functools
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.config.paths import quant_paths  # noqa: E402

U0 = quant_paths().data_root / "u0"

from quantagent.data.ashare import cninfo_halts, eod_reconcile, eod_snapshot as eod, exchange_halts  # noqa: E402
from quantagent.data.ashare.acquire import load_partitions, trading_day_cutoff  # noqa: E402
from quantagent.data.ashare.contracts import QUALITY_SUSPECT  # noqa: E402
from quantagent.data.ashare.env import redact  # noqa: E402
from quantagent.data.ashare.share_check import load_history  # noqa: E402

CST = dt.timezone(dt.timedelta(hours=8))
FILES = ("daily_bars.parquet", "security_evidence.parquet")
#: Published files are immutable; what is known against their rows since is added when they
#: are read: session -> symbol -> reason.
SUSPECT_SINCE = {"2026-12-22": dict.fromkeys(
    ("301073.SZ", "301611.SZ"), "halt not confirmed: the SZSE register was not read for the session")}


def _root() -> Path:
    return U0 / "eod_snapshots"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(payload: dict, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def open_sessions() -> pd.DatetimeIndex:
    calendar = pd.read_parquet(U0 / "pit/trading_calendar.parquet")
    return pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])).sort_values()


def published_sessions() -> list[pd.Timestamp]:
    # `.2026-12-22.tmp-123` is a publication that was killed, not a session.
    return sorted(pd.Timestamp(p.parent.name) for p in (_root() / "published").glob("*/manifest.json")
                  if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.parent.name))


def verify_published(session: pd.Timestamp) -> list[str]:
    folder = _root() / "published" / f"{session.date()}"
    try:
        recorded = {name: json.loads((folder / "manifest.json").read_text())["files"][name]["sha256"]
                    for name in FILES}
    except (OSError, ValueError, KeyError, TypeError):
        return ["manifest.json"]
    return [name for name in FILES if not (folder / name).exists() or _sha(folder / name) != recorded[name]]


def load_published(session: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    damaged = verify_published(session)
    if damaged:
        raise SystemExit(f"published {session.date()} fails its hashes: {damaged}")
    folder = _root() / "published" / f"{session.date()}"
    bars, evidence = (pd.read_parquet(folder / name) for name in FILES)
    reason = evidence["symbol"].map(SUSPECT_SINCE.get(str(session.date()), {}))
    evidence["quality_status"] = evidence["quality_status"].mask(reason.notna(), QUALITY_SUSPECT)
    return bars, evidence.assign(quality_reason=reason.fillna("").astype(str))


def published_hash(session: pd.Timestamp) -> str:
    """One hash over the published files as they are on disk now."""
    folder = _root() / "published" / f"{session.date()}"
    return hashlib.sha256("".join(_sha(folder / name) if (folder / name).exists() else "-"
                                  for name in FILES).encode()).hexdigest()


def missing_live(session: pd.Timestamp) -> dict[str, str]:
    """Names the capture of a published session asked for in vain, with the vendor's answer."""
    manifest = json.loads((_root() / "published" / f"{session.date()}" / "manifest.json").read_text())
    return manifest["validation"]["missing_live"]


@functools.lru_cache(maxsize=None)                # every later session asks for it again
def _names_shown(evidence: Path, written_ns: int) -> frozenset[str]:
    return frozenset(load_published(pd.Timestamp(evidence.parent.name))[1]["symbol"])


def live_before(session: pd.Timestamp) -> tuple[set[str], list[str]]:
    """(every name in an evidence table published for an earlier session, those sessions).

    Not only the last table: a name lost two evenings running is missing from that.
    """
    days = [str(d.date()) for d in published_sessions() if d < session]
    tables = [_root() / "published" / day / FILES[1] for day in days]
    return set().union(*(_names_shown(path, path.stat().st_mtime_ns) for path in tables)), days


def instrument_lists() -> list[tuple[pd.Timestamp, Path]]:
    files = sorted((U0 / "pit/_st_forward/instrument_snapshots").glob("instruments_*.parquet"))
    return [(pd.Timestamp(p.stem.split("_")[1][:8]), p) for p in files]


def expected_universe(session: pd.Timestamp, sessions: pd.DatetimeIndex
                      ) -> tuple[dict[str, str], set[str], pd.DataFrame | None, dict, list[str]]:
    """(expected names, previously live, previous evidence, provenance, problems).

    The newest dated instrument list makes new listings enter; the previous universe
    (live names and names already missing) keeps a name until its dated delisting. A
    list older than the previous session could miss a listing, so it is a problem. An
    unreadable one is reported and the previous universe stands in. Problems are
    returned, not raised: the quotes are captured and stored first.
    """
    problems, unreadable = [], None
    previous = sessions[sessions < session][-1]
    dated = [(day, p) for day, p in instrument_lists() if day <= session]
    if not dated or dated[-1][0] < previous:
        problems.append(f"no instrument list dated {previous.date()} or later "
                        f"(newest: {dated[-1][1].name if dated else None})")
    expected: dict[str, str] = {}
    if dated:
        try:
            listed = pd.read_parquet(dated[-1][1])
            listed = listed[listed["instrument_type"].eq("stock")]
            expected = dict(zip(listed["symbol"].astype(str), listed["name"].astype(str)))
            if not expected:
                raise ValueError("lists no stock")
        except Exception as exc:  # noqa: BLE001 - the evening is lost if this stops the capture
            unreadable = f"{dated[-1][1].name}: {type(exc).__name__}: {exc}"[:300]
    evidence, carried = None, set()
    before = [s for s in published_sessions() if s < session]
    if before and (damaged := verify_published(before[-1])):
        problems.append(f"previous published session {before[-1].date()} fails its hashes: {damaged}")
    elif before:
        evidence = load_published(before[-1])[1]
        manifest = json.loads((_root() / "published" / f"{before[-1].date()}" / "manifest.json").read_text())
        # `vanished` too: in the 2026-12-22 manifest `missing_live` leaves undated names out.
        carried = {*manifest["validation"]["missing_live"], *(manifest["validation"]["vanished"] or ())}
    if evidence is not None:
        reference, origin = set(evidence["symbol"]), f"published {before[-1].date()}"
    else:
        master = pd.read_parquet(U0 / "security_master.parquet")
        keep = master["status"].eq("listed") & master["security_type"].eq("A_share")
        reference, origin = set(master.loc[keep, "symbol"].astype(str)), "security_master 2026-07-26"
        if unreadable:
            problems.append(f"no published session to stand in for the instrument list {unreadable}")
    provenance = {"instrument_list": dated[-1][1].name if dated else None,
                  "instrument_list_same_day": bool(dated and dated[-1][0] == session),
                  "instrument_list_unreadable": unreadable, "instruments": len(expected), "reference": origin}
    for symbol in reference | carried:
        expected.setdefault(symbol, "")
    provenance["unplaceable"] = sorted(s for s in expected if not eod.placeable(s))
    for symbol in provenance["unplaceable"]:
        del expected[symbol]
    return expected, reference, evidence, provenance, problems


def delisting_dates() -> dict[str, pd.Timestamp]:
    """Dated delistings: the daily refreshed exchange registers over the July table."""
    out: dict[str, pd.Timestamp] = {}
    for path in (U0 / "pit/delisting_intervals.parquet", U0 / "pit/delisting_fresh/delisting_intervals.parquet"):
        if path.exists():
            table = pd.read_parquet(path)
            dates = pd.to_datetime(table["effective_start"], errors="coerce")
            out.update({str(s): d for s, d in zip(table["symbol"], dates) if pd.notna(d)})
    return out


def halt_register(session: pd.Timestamp) -> dict[str, frozenset[str]]:
    """Names halted on ``session`` per exchange whose register was completely read for it."""
    folder = U0 / "pit/suspension_exchange"
    if not (folder / "suspension_manifest.json").exists():
        return {}
    last_read = json.loads((folder / "suspension_manifest.json").read_text()).get("last_read", {})
    table = pd.read_parquet(folder / "suspension_intervals.parquet")
    active = table[pd.to_datetime(table["effective_start"]).le(session)
                   & pd.to_datetime(table["effective_end"]).ge(session)]
    return {exchange_halts.SUFFIX[exchange]: frozenset(
                active.loc[active["source"].eq(exchange_halts.SOURCE[exchange]), "symbol"])
            for exchange, day in last_read.items() if pd.Timestamp(day) >= session}


def shanghai_register() -> tuple[list[tuple], pd.Timestamp | None]:
    """(``(symbol, first, last)`` halts of A shares in the SSE register, the day it was read to)."""
    folder = U0 / "pit/suspension_exchange"
    if not (folder / "suspension_manifest.json").exists():
        return [], None
    held = json.loads((folder / "suspension_manifest.json").read_text()).get("last_read", {}).get("SSE")
    table = pd.read_parquet(folder / "suspension_intervals.parquet")
    table = table[table["source"].eq(exchange_halts.SOURCE["SSE"])]
    spans = [(r.symbol, pd.Timestamp(r.effective_start), pd.Timestamp(r.effective_end)) for r in table.itertuples()
             if cninfo_halts.a_share(r.symbol, "SSE")]
    return spans, None if held is None else pd.Timestamp(held)


def traded_in_both(captures: dict, bars: pd.DataFrame | None) -> dict[pd.Timestamp, set[str]]:
    """Per captured day, the names that traded in the published capture and in TickFlow's bars."""
    if bars is None:
        return {}
    shown = bars[bars["volume"].gt(0)]
    days = shown.groupby(pd.to_datetime(shown["trade_date"]))["symbol"].agg(set)
    return {day: names & days.get(day, set()) for day, names in captures.items()}


def register_for(session: pd.Timestamp, gone: set[str], recorded: dict | None = None,
                 bars: pd.DataFrame | None = None) -> tuple[dict[str, set[str]], dict | None]:
    """(names halted per exchange, delisted ones removed; which register each came from).

    The second is None before ``cninfo_halts.FIRST_SESSION``: such a session takes the
    exchange registers alone. ``recorded`` is what an entry of the ledger says it used, so
    that it is measured from the same readings; report 1798, read later with another set,
    takes over, and the entry no longer comes out again. ``bars`` is TickFlow's window of the
    comparison: without it no halt is ended by trading.
    """
    register = {suffix: set(names) - gone for suffix, names in halt_register(session).items()}
    if session < cninfo_halts.FIRST_SESSION:
        return register, None
    used = {suffix: {"source": exchange_halts.SOURCE[exchange], "sha256": eod_reconcile.register_sha256(register[suffix])}
            for exchange, suffix in exchange_halts.SUFFIX.items() if suffix in register}
    before = (recorded or {}).get("SZ", {})
    if "SZ" not in register or before.get("source") == cninfo_halts.SOURCE:
        delisted = delisting_dates()
        try:
            names, provenance = cninfo_halts.shenzhen(
                cninfo_halts.Store(U0 / "pit/halts_cninfo"), session, open_sessions(),
                traded=traded_in_both(cninfo_halts.captures_in(_root() / "published"), bars), delisted=delisted,
                until=before.get("read_until"), quiet=cninfo_halts.shanghai_quiet(*shanghai_register(), delisted))
        except (cninfo_halts.NotRead, cninfo_halts.UnknownShape) as why:
            print(f"cninfo's halts cannot stand in for {session.date()}: {why}", file=sys.stderr)
        else:
            if "SZ" not in register or {s for s in register["SZ"] if not eod_reconcile.is_b_share(s)} == names:
                register["SZ"], used["SZ"] = set(names), provenance
    return register, used


def status_evidence(session: pd.Timestamp, previous: pd.DataFrame | None) -> eod.StatusEvidence:
    halted = [] if previous is None else previous.loc[
        previous["trading_status"].isin([eod.HALTED, eod.TRADED_THEN_HALTED]), "symbol"]
    return eod.StatusEvidence(delisting_dates(), halt_register(session), frozenset(halted))


def write_raw(parts: list[eod.RawPart], session: pd.Timestamp, failed: list[str] = (),
              healed: list[str] = ()) -> Path:
    folder = _root() / "captures" / f"{session.date()}" / f"{dt.datetime.now(CST):%H%M%S}"
    tmp = folder.with_name(f".{folder.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    entries = []
    for index, part in enumerate(parts):
        name = f"part_{index:03d}.txt.gz"
        (tmp / name).write_bytes(gzip.compress(part.body, mtime=0))
        entries.append({"file": name, "sha256": hashlib.sha256(part.body).hexdigest(), "bytes": len(part.body),
                        "requested": list(part.requested), "retrieved_at": part.retrieved_at})
    _dump({"source": eod.SOURCE, "source_endpoint": eod.ENDPOINT, "encoding": "gbk",
           "failed_requests": list(failed), "healed_requests": list(healed), "parts": entries},
          tmp / "manifest.json")
    os.rename(tmp, folder)
    return folder


def read_raw(folder: Path) -> tuple[list[eod.RawPart], list[str], list[str]]:
    """(answers, failed requests, healed ones). Captures without a healed list count those as failed."""
    parts, manifest = [], json.loads((folder / "manifest.json").read_text())
    for entry in manifest["parts"]:
        body = gzip.decompress((folder / entry["file"]).read_bytes())
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise eod.SnapshotRefused([f"{folder / entry['file']} does not match its recorded hash"])
        parts.append(eod.RawPart(body, tuple(entry.get("requested", ())), entry["retrieved_at"]))
    return parts, manifest.get("failed_requests", []), manifest.get("healed_requests", [])


def publish(snapshot: eod.Snapshot, session: pd.Timestamp, raw: Path, universe: dict) -> Path:
    folder = _root() / "published" / f"{session.date()}"
    tmp = folder.with_name(f".{folder.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    files = {}
    for name, frame in zip(FILES, (snapshot.bars, snapshot.evidence)):
        frame.to_parquet(tmp / name, index=False)
        files[name] = {"rows": int(len(frame)), "sha256": _sha(tmp / name)}
    _dump({"dataset": "u0_eod_snapshot", "session": str(session.date()), "vendor": eod.SOURCE,
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "adjustment": "none", "volume_unit": "shares", "amount_unit": "CNY",
           "raw_capture": str(raw.relative_to(U0) if raw.is_relative_to(U0) else raw),
           "raw_manifest_sha256": _sha(raw / "manifest.json"), "files": files,
           "universe": universe, "validation": snapshot.report,
           "panel_use": "FORBIDDEN until ENG_EOD5 is ACCEPTED and this session passed it"}, tmp / "manifest.json")
    os.rename(tmp, folder)          # fails if the session already exists: immutable
    return folder


def _refuse(session: pd.Timestamp, now: dt.datetime, reasons: list[str], raw: Path | None = None,
            report: dict | None = None) -> int:
    """Every run that should have published and did not leaves a record."""
    folder = _root() / "refused"
    folder.mkdir(parents=True, exist_ok=True)
    reasons = [redact(reason) for reason in reasons]
    _dump({"session": str(session.date()), "reasons": reasons, "raw_capture": raw, "report": report or {},
           "at": now.isoformat(timespec="seconds")}, folder / f"{session.date()}_{now:%Y%m%dT%H%M%S}.json")
    print(f"REFUSED {session.date()}:")
    for reason in reasons:
        print(f"  - {reason[:400]}")
    return 4


def cmd_capture(args: argparse.Namespace) -> int:
    now = dt.datetime.now(CST)
    session = pd.Timestamp(args.session) if args.session else pd.Timestamp(now.date())
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / ".capture.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another capture holds the lock")
        return 73
    raw: list[Path] = []
    try:
        return _capture(args, session, now, raw)
    except eod.SnapshotRefused as exc:
        return _refuse(session, now, exc.reasons, raw[0] if raw else None, exc.report)
    except Exception as exc:  # noqa: BLE001 - a crash must leave a record like any other refusal
        return _refuse(session, now, [f"{type(exc).__name__}: {exc}"], raw[0] if raw else None)


def _capture(args: argparse.Namespace, session: pd.Timestamp, now: dt.datetime, raw: list[Path]) -> int:
    """``raw`` receives the stored capture, so that a later failure can name it."""
    sessions = open_sessions()
    if session > sessions[-1]:
        raise eod.SnapshotRefused([f"beyond the trading calendar ({sessions[-1].date()}); extend it"])
    if session not in sessions:
        print(f"{session.date()} is not a trading session; nothing to do")
        return 0
    for leftover in (_root() / "published").glob(".*.tmp-*"):     # killed runs; the lock is held
        shutil.rmtree(leftover)
    if (_root() / "published" / f"{session.date()}").exists():
        damaged = verify_published(session)
        print(f"{session.date()} already published; hashes {'DAMAGED ' + str(damaged) if damaged else 'verified'}")
        return 5 if damaged else 0
    if not args.from_raw:
        if not args.allow_network:
            print("refusing to capture: --allow-network was not confirmed")
            return 2
        clock = eod.check_capture_clock(session, [now.isoformat()])
        if clock:                           # do not spend requests on a capture that must be refused
            raise eod.SnapshotRefused(clock)
    expected, reference, previous, universe, problems = expected_universe(session, sessions)
    if args.from_raw:
        raw.append(Path(args.from_raw).resolve())
    else:
        parts, *requests = eod.TencentEodSource().capture(expected)
        raw.append(write_raw(parts, session, *requests))
    parts, failures, healed = read_raw(raw[0])
    universe.update(failed_requests=failures, healed_requests=healed)
    if problems:
        raise eod.SnapshotRefused([*problems, *failures])
    try:
        snapshot = eod.build_snapshot(parts, session, expected=expected, reference=reference,
                                      status=status_evidence(session, previous),
                                      share_history=load_history(U0))
    except eod.SnapshotRefused as exc:
        raise eod.SnapshotRefused([*exc.reasons, *failures], exc.report) from exc
    if failures:            # nothing is published, so a later run of the evening can still succeed
        raise eod.SnapshotRefused(failures, snapshot.report)
    folder = publish(snapshot, session, raw[0], universe)
    report = snapshot.report
    print(json.dumps({"published": str(folder), "session": report["session"], "states": report["states"],
                      "completeness": report["completeness"], "missing_live": report["missing_live"],
                      "halted": report["halted"], "halted_unconfirmed": report["halted_unconfirmed"],
                      "prev_close_off_limits": report["prev_close_off_limits"],
                      "limits_unchecked": report["limits_unchecked"],
                      "total_shares_unchecked": report["total_shares_unchecked"],
                      "failed_requests": failures, "healed_requests": healed,
                      "instrument_list_same_day": universe["instrument_list_same_day"],
                      "unplaceable": universe["unplaceable"],
                      "instrument_list_unreadable": universe["instrument_list_unreadable"],
                      "appeared": len(report["appeared"]),
                      "vanished": report["vanished"], "seconds": round((dt.datetime.now(CST) - now).total_seconds(), 1)},
                     ensure_ascii=False))
    return 0


def _ledger_path() -> Path:
    return _root() / "reconciliation" / f"{eod_reconcile.RULE_ID}_ledger.jsonl"


def _ledger() -> tuple[list[dict], list[dict]]:
    """(entries, lines that are not an entry). A half-written line may hold a failure, which
    is permanent, so while there is one no session is admitted; it is never repaired here."""
    entries, damaged = [], []
    lines = _ledger_path().read_bytes().split(b"\n") if _ledger_path().exists() else []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            entry = json.loads(line)
            if entry["rule"] != eod_reconcile.RULE_ID:
                raise ValueError(f"an entry of {entry['rule']}")
            if "refused" in entry:                              # quotes the date as it was typed
                entry["session"], entry["at"]
            else:
                eod_reconcile.judge(entry)                      # needs every field a verdict rests on
                entry["session"] = str(pd.Timestamp(entry["session"]).date())
            entries.append(entry)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            damaged.append({"line": number, "error": f"{type(exc).__name__}: {exc}", "starts": line[:120].decode("utf-8", "replace")})
    return entries, damaged


def _hashes() -> dict[pd.Timestamp, str]:
    return {d: published_hash(d) for d in published_sessions()}


def acceptance_state() -> dict:
    entries, damaged = _ledger()
    if damaged:
        return {"state": "LEDGER_DAMAGED", "rule": eod_reconcile.RULE_ID, "ledger": str(_ledger_path()),
                "damaged_lines": damaged}
    return eod_reconcile.acceptance(entries, open_sessions(), _hashes(), measure_again)


def passing_sessions(sessions) -> dict[pd.Timestamp, dict]:
    """Those of ``sessions`` that passed ENG_EOD5 themselves and still do when measured again."""
    entries, damaged = _ledger()
    return {} if damaged else eod_reconcile.passing_sessions(entries, _hashes(), measure_again, sessions)


def staging_window(staging: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    match = re.fullmatch(r"tickflow_ext_(\d{8})_(\d{8})", staging.name)
    if not match:
        raise SystemExit(f"{staging} is not a u0_extend_panel.py staging directory")
    return pd.Timestamp(match.group(1)), pd.Timestamp(match.group(2))


def closing_list_window(session: pd.Timestamp, sessions: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    """05:00 to 09:00 CST on the next session's day.

    New listings of a day appear at 05:00 the next session, never on the evening
    itself; the limit prices still belong to the session that closed.
    """
    following = sessions[sessions > session]
    if not len(following):
        raise SystemExit(f"the trading calendar ends at {sessions[-1].date()}; extend it")
    return following[0] + pd.Timedelta(hours=5), following[0] + pd.Timedelta(hours=9)


def closing_instrument_list(session: pd.Timestamp, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame | None, str | None]:
    """TickFlow's first readable list in ``closing_list_window``; one taken later changes no verdict."""
    opens, closes = closing_list_window(session, sessions)
    for day, path in instrument_lists():
        if day != opens.normalize():
            continue
        try:
            table = pd.read_parquet(path)
            taken = pd.Timestamp(table["retrieved_at"].iloc[0]).tz_convert("Asia/Shanghai").tz_localize(None)
        except (OSError, ValueError, KeyError, IndexError) as exc:      # another list may serve; without one: not full
            print(f"instrument list {path.name} cannot be read: {exc}", file=sys.stderr)
            continue
        if opens <= taken < closes:
            return table[table["instrument_type"].eq("stock")], path.name
    return None, None


@functools.lru_cache(maxsize=1)                   # neighbouring sessions share a window
def _staged(staging: Path) -> tuple[pd.DataFrame, pd.Series]:
    """(TickFlow bars, when each name was answered for in CST; NaT when that is not recorded).

    The time stands in the bars themselves, for an answer without rows in the ledger.
    """
    ledger = pd.read_csv(staging.with_name(f"{staging.name}_ledger.csv"))
    ledger = ledger[ledger["retry_class"].isin(["OK", "EMPTY"])].drop_duplicates("symbol", keep="last")
    bars = load_partitions(staging)
    asked = {**dict(zip(ledger["symbol"], ledger["recorded_at"])),
             **bars.assign(retrieved_at=bars["retrieved_at"].fillna("")).groupby("symbol")["retrieved_at"].min()}
    times = pd.to_datetime(pd.Series(asked, dtype=object), utc=True, errors="coerce", format="ISO8601")
    return bars, times.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def measure(session: pd.Timestamp, staging: Path, recorded: dict | None = None) -> dict:
    """ENG_EOD5 for one published session, from the files as they are now."""
    start, end = staging_window(staging)
    if not start < session <= end:
        # Names without a bar would look absent from TickFlow, and a failure is permanent.
        raise SystemExit(f"{staging.name} does not cover {session.date()} and the session before it")
    bars, answered = _staged(staging)
    # The vendor may not have had the session's bar yet: such a name counts as not fetched.
    asked = set(answered.index[answered >= closing_list_window(session, open_sessions())[0]])
    bars = bars[bars["symbol"].isin(asked)]
    gone = {s for s, day in delisting_dates().items() if day <= session}
    instruments, list_name = closing_instrument_list(session, open_sessions())
    seen, tables = live_before(session)
    register, used = register_for(session, gone, recorded, bars)
    result = eod_reconcile.reconcile_session(
        *load_published(session), bars, asked, instruments=instruments,
        missing=missing_live(session), live_before=seen, delisted=gone,
        register=register)
    # The tables searched are named, so one that disappears later is noticed when this is measured again.
    return {**result, "fetched_too_early": sorted(set(answered.index) - asked), "bars": str(staging), "instrument_list": list_name,
            "earlier_tables": tables, "snapshot_sha256": published_hash(session),
            **({} if used is None else {"register_source": used})}


def measure_again(entry: dict) -> dict | None:
    try:
        return measure(pd.Timestamp(entry["session"]), Path(entry["bars"]), entry.get("register_source"))
    except (SystemExit, OSError, ValueError, KeyError, cninfo_halts.NotRead, cninfo_halts.UnknownShape) as exc:
        print(f"{entry['session']} cannot be measured again: {exc}", file=sys.stderr)
        return None


def _append(record: dict) -> None:
    path = _ledger_path()
    path.parent.mkdir(exist_ok=True)
    cut = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    with open(path, "a") as handle:                # a half-written line must not swallow this one
        handle.write("\n" * bool(cut) + json.dumps(record, ensure_ascii=False) + "\n")


def cmd_reconcile(args: argparse.Namespace) -> int:
    """Every run that ends leaves a ledger line: a result, or the reason why nothing was judged."""
    bars = Path(args.bars).resolve()
    at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    try:
        session, sessions = pd.Timestamp(dt.date.fromisoformat(args.session)), open_sessions()
        opens, closes = closing_list_window(session, sessions)
        if closing_instrument_list(session, sessions)[1] is None and dt.datetime.now(CST).replace(tzinfo=None) < closes:
            raise SystemExit(f"the instrument list of {opens} is not here yet: it dates the day's new listings, "
                             "and a failure is permanent")
        run = bars.with_name(f"{bars.name}_run_manifest.json")
        remaining = json.loads(run.read_text())["remaining"] if run.exists() else "an unknown number of"
        if remaining != 0:
            raise SystemExit(f"{bars.name} is not fetched completely: {remaining} names remain")
        result = {**measure(session, bars), "at": at}
    except (SystemExit, Exception) as exc:  # noqa: BLE001 - recorded, whatever it was
        reason = redact(str(exc) if isinstance(exc, SystemExit) else f"{type(exc).__name__}: {exc}")
        _append({"rule": eod_reconcile.RULE_ID, "session": args.session, "refused": reason,
                 "bars": str(bars), "at": at})
        print(f"NOT JUDGED {args.session}: {reason}")
        return 4
    _append(result)
    state = acceptance_state()
    print(json.dumps({**result, "acceptance": state}, indent=2, ensure_ascii=False))
    return 5 if state["state"] == "LEDGER_DAMAGED" else 0 if result["passed"] else 4


def cmd_status(args: argparse.Namespace) -> int:
    sessions = open_sessions()
    done = published_sessions()
    state = acceptance_state()
    last = state.get("last_session")
    waiting = [str(d.date()) for d in sessions if done and d <= trading_day_cutoff()
               and (d > pd.Timestamp(last) if last else d >= done[0])]
    entries = _ledger()[0]
    verdicts = collections.Counter(e["session"] for e in entries if "refused" not in e)
    due = [str(d.date()) for d in sessions if done and done[0] <= d <= done[-1] and d not in done]
    print(json.dumps({"published": [str(d.date()) for d in done], "missing_between": due,
                      "damaged": {str(d.date()): bad for d in done if (bad := verify_published(d))},
                      "not_judged": [{k: e[k] for k in ("session", "at", "refused")}
                                     for e in entries if "refused" in e],
                      "judged_more_than_once": {s: n for s, n in verdicts.items() if n > 1},
                      "last_reconciled": last, "not_reconciled_since": waiting,
                      # One is normal: TickFlow's bars and closing limits arrive the next morning.
                      "warning": f"RECONCILIATION_BEHIND: {len(waiting)} closed sessions since {last or 'the first snapshot'}"
                                 " are not reconciled; the state below is that old" if len(waiting) > 1 else None,
                      "acceptance": state}, indent=2, ensure_ascii=False))
    return 5 if state["state"] == "LEDGER_DAMAGED" else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--allow-network", action="store_true")
    capture.add_argument("--session", type=dt.date.fromisoformat, default=None, help="default: today in Shanghai")
    capture.add_argument("--from-raw", default=None, help="validate a stored capture instead of calling the vendor")
    capture.set_defaults(func=cmd_capture)
    reconcile = sub.add_parser("reconcile")
    reconcile.add_argument("--session", required=True)
    reconcile.add_argument("--bars", required=True, help="u0_extend_panel.py staging directory")
    reconcile.set_defaults(func=cmd_reconcile)
    sub.add_parser("status").set_defaults(func=cmd_status)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
