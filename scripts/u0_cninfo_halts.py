#!/usr/bin/env python3
"""cninfo's daily list of halts and resumptions: read it, keep it, check it (ENG_EOD4, revision of 2026-12-27).

  read   one request per session not read yet, and the last three again (network);
  adopt  take in whole answers that a probe stored, with the times they were read;
  check  rebuild the table, the checks and the manifest from what is stored.

``u0/pit/halts_cninfo/``: ``raw/`` (answers, never overwritten) with its index,
``base/`` (report 1798 of 2026-04 to 06, copied once), ``halts.parquet`` and
``manifest.json``. At most one request a second; a 403, a 429 or five failures in
a row write the shared ``HOST_REFUSED.json`` and stop.

Exit codes: 0 done; 2 network not allowed; 4 read, but a session is still
missing or a check fails; 75 nothing may be sent now; 76 the host refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import u0_eod_snapshot as eod_program  # noqa: E402
from quantagent.config.paths import quant_paths  # noqa: E402
from quantagent.data.ashare import cninfo_halts as halts, exchange_halts as eh  # noqa: E402
from quantagent.data.ashare.eod_snapshot import HALTED  # noqa: E402
from quantagent.data.ashare.fetch_window import JST, paused_reason, record_refusal, refusal  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.ashare.symbols import identify  # noqa: E402

U0 = quant_paths().data_root / "u0"
CHECK_START = pd.Timestamp("2026-04-01")
PACE = 1.05
MAX_FAILURES = 5


def _root() -> Path:
    return U0 / "pit/halts_cninfo"


def _marker() -> Path:
    return U0 / "fundamentals/_raw/HOST_REFUSED.json"


def quiet_reason(now: dt.datetime) -> str | None:
    now = now.astimezone(JST)
    if now.weekday() < 5 and dt.time(5, 45) <= now.time() < dt.time(8, 0):
        return "weekday morning 05:45-08:00 Tokyo"
    return paused_reason(now)


def closed_sessions(now: dt.datetime, since: pd.Timestamp = CHECK_START) -> list[pd.Timestamp]:
    """The sessions from ``since`` whose close, plus the wait for the day's list, has passed."""
    now = now.astimezone(halts.CST)
    last = now.date() if now.time() >= halts.FINAL_AFTER else now.date() - dt.timedelta(days=1)
    return [d for d in eod_program.open_sessions() if since <= d <= pd.Timestamp(last)]


def ensure_base(store: halts.Store) -> None:
    """Copy the base months of report 1798 once; the daily program's cache may change later."""
    if (store.base / "manifest.json").exists():
        return
    source = U0 / "pit/suspension_exchange/_register"
    store.base.mkdir(parents=True, exist_ok=True)
    files = {}
    for month in halts.BASE_MONTHS:
        name = f"szse_{month}.json"
        body = (source / name).read_bytes()
        held = json.loads(body)
        if held["exchange"] != "SZSE" or not held["records"] or str(held["start"])[:7] != month:
            raise SystemExit(f"{source / name} is not the month of report 1798 it should be")
        shutil.copyfile(source / name, store.base / name)
        files[name] = halts.sha256(body)
    (store.base / "manifest.json").write_text(json.dumps({"copied_from": str(source), "files": files}, indent=2))


# --- reading -----------------------------------------------------------------
def fetch(client, store: halts.Store, days: list[str], *, gate=lambda: quiet_reason(dt.datetime.now(JST)),
          sleep=time.sleep) -> list[dict]:
    """One request per day, paced; stops at the first refusal."""
    out, failures = [], 0
    for number, day in enumerate(days):
        if held := refusal(_marker()):
            raise halts.NotRead(f"{_marker()}: {held.get('reason')}")
        if reason := gate():
            raise SystemExit(f"nothing may be sent now: {reason}")
        if number:
            sleep(PACE)
        answer = client.post(f"{halts.URL}?queryDate={day}", data={},
                             headers={"Referer": "https://www.cninfo.com.cn/new/index"})
        if answer.ok:
            record = store.append(day, (answer.text or "").encode("utf-8"), retrieved_at=answer.retrieved_at,
                                  http_status=200, origin="read")
            out.append(record)
            failures = 0
            print(f"{day} {record['state']}", flush=True)
            continue
        failures += 1
        print(f"{day} FAILED {failures}/{MAX_FAILURES} {answer.status_code} {answer.error}", flush=True)
        if answer.status_code in (403, 429) or failures >= MAX_FAILURES:
            _marker().parent.mkdir(parents=True, exist_ok=True)
            record_refusal(_marker(), f"cninfo-halts: HTTP {answer.status_code} {answer.error}")
            raise halts.NotRead(f"the host refused: HTTP {answer.status_code}; {_marker()} written")
    return out


def cmd_read(args: argparse.Namespace) -> int:
    if not args.allow_network:
        print("read needs --allow-network")
        return 2
    store = halts.Store(_root())
    ensure_base(store)
    sessions = closed_sessions(dt.datetime.now(dt.timezone.utc), pd.Timestamp(args.since or CHECK_START))
    records = store.records()
    days = [str(d.date()) for i, d in enumerate(sessions)
            if i >= len(sessions) - 3 or store.reading(str(d.date()), records) is None]
    print(f"{len(days)} sessions to read")
    try:
        fetch(HttpClient(timeout=30, max_attempts=1, follow_redirects=False, max_bytes=8 << 20), store, days)
    except halts.NotRead as exc:
        print(f"STOPPED {exc}")
        return 76
    except SystemExit as exc:
        print(exc)
        return 75
    return cmd_check(args)


def cmd_adopt(args: argparse.Namespace) -> int:
    """Answers a probe stored: ``requests.jsonl`` gives each file, its status and the time it was read."""
    folder, store = Path(args.folder), halts.Store(_root())
    ensure_base(store)
    have = {(r["day"], r["sha256"]) for r in store.records()}
    taken = 0
    for line in (folder / "requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        name = Path(request["name"]).name
        if request["status"] != 200 or not name.startswith("d_"):
            continue
        day, body = name[2:12], (folder / name).read_bytes()
        if not request["url"].endswith(f"queryDate={day}") or (day, halts.sha256(body)) in have:
            continue
        read_at = dt.datetime.fromtimestamp(request["t"], dt.timezone.utc).isoformat(timespec="seconds")
        store.append(day, body, retrieved_at=read_at, http_status=200, origin=f"adopted from {folder.name}")
        have.add((day, halts.sha256(body)))
        taken += 1
    print(f"adopted {taken} answers")
    return cmd_check(args)


# --- the table and the checks ------------------------------------------------
def table_of(store: halts.Store, chosen: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for day, record in sorted(chosen.items()):
        read_at = record["retrieved_at"]
        local = dt.datetime.fromisoformat(read_at).astimezone(halts.CST).replace(tzinfo=None)
        for row in store.rows(record):
            try:
                symbol = identify(row["code"]).symbol
            except ValueError:
                symbol = row["code"]
            rows.append({"symbol": symbol, **row, "query_date": pd.Timestamp(day), "retrieved_at": read_at,
                         "available_at": local, "source": halts.SOURCE, "source_endpoint": halts.URL,
                         "quality_status": "OK", "raw_sha256": record["sha256"]})
    return pd.DataFrame(rows)


def _compare(pairs: list[tuple[pd.Timestamp, set, set]]) -> dict:
    """Sessions equal and different, with every name of every difference."""
    different = {str(d.date()): {"only_first": sorted(a - b), "only_second": sorted(b - a)}
                 for d, a, b in pairs if a != b}
    return {"sessions": len(pairs), "equal": len(pairs) - len(different), "different": different,
            "verdict": None if not pairs else "PASS" if not different else "FAIL"}


def shanghai_check(store: halts.Store, chosen: dict[str, dict], sessions: list[pd.Timestamp], captures: dict,
                   gone: dict) -> dict:
    """Shanghai replayed from the halts open on 04-01 against the exchange's own register (names only here, there)."""
    folder = U0 / "pit/suspension_exchange"
    held = json.loads((folder / "suspension_manifest.json").read_text())["last_read"].get("SSE")
    table = pd.read_parquet(folder / "suspension_intervals.parquet")
    table = table[table["source"].eq(eh.SOURCE["SSE"])]
    spans = [(r.symbol, pd.Timestamp(r.effective_start), pd.Timestamp(r.effective_end)) for r in table.itertuples()
             if halts.a_share(r.symbol, "SSE")]
    events = [(a + halts.SESSION_OPEN, True, s) for s, a, b in spans if a < CHECK_START <= b]
    single, pauses, pairs, run = [], [], [], []
    for day in sessions:
        record = chosen.get(str(day.date()))
        if record is None or held is None or day > pd.Timestamp(held):
            break                                            # one unread session ends the replay
        more, one, seen = halts.events_of(store.rows(record), "SSE")
        events, single, pauses = events + more, single + one, pauses + seen
        run.append(day)
    spans_here, _ = halts.intervals(events, single, pauses + halts.traded_names(captures))
    for day in run:
        delisted = {s for s, when in gone.items() if when <= day}
        pairs.append((day, halts.halted_on(spans, day) - delisted, halts.halted_on(spans_here, day) - delisted))
    return {**_compare(pairs), "register_read_to": held,
            "first": str(run[0].date()) if run else None, "last": str(run[-1].date()) if run else None}


def quarter_check(store: halts.Store, chosen: dict[str, dict], sessions: list[pd.Timestamp]) -> dict:
    """2026-04 to 06, both replayed from nothing on 04-01: report 1798 against cninfo (names only there, here)."""
    months = [d for d in sessions if str(d.date())[:7] in halts.BASE_MONTHS]
    if not months or any(str(d.date()) not in chosen for d in months):
        return _compare([])
    register, _ = halts.intervals(halts.base_events(store.base_records()[0]))
    events, single, pauses = [], [], []
    for day in months:
        more, one, seen = halts.events_of(store.rows(chosen[str(day.date())]), "SZSE")
        events, single, pauses = events + more, single + one, pauses + seen
    here, _ = halts.intervals(events, single, pauses)
    return _compare([(d, halts.halted_on(register, d), halts.halted_on(here, d)) for d in months])


def capture_check(store: halts.Store, chosen: dict[str, dict], captures: dict, gone: dict) -> tuple[dict, dict]:
    """(Shenzhen: the capture's HALTED names against the replay; Beijing: both lists, nothing asked of them)."""
    pairs, beijing, not_read = [], {}, []
    events, single, pauses = [], [], []
    for _, record in sorted(chosen.items()):
        more, one, seen = halts.events_of(store.rows(record), "BSE")
        events, single, pauses = events + more, single + one, pauses + seen
    bse_spans, _ = halts.intervals(events, single, pauses)
    for day in eod_program.published_sessions():
        evidence = eod_program.load_published(day)[1]
        halted = set(evidence.loc[evidence["trading_status"].eq(HALTED), "symbol"])
        delisted = {s for s, when in gone.items() if when <= day}
        beijing[str(day.date())] = {"captured": sorted(s for s in halted if s.endswith(".BJ")),
                                    "cninfo": sorted(halts.halted_on(bse_spans, day) - delisted)}
        try:
            names, _ = halts.shenzhen(store, day, eod_program.open_sessions(), captures=captures, delisted=gone)
        except halts.NotRead as why:
            not_read.append(f"{day.date()}: {why}")
            continue
        pairs.append((day, {s for s in halted if s.endswith(".SZ")}, set(names)))
    return {**_compare(pairs), "not_derived": not_read}, beijing


def build(now: dt.datetime) -> dict:
    store = halts.Store(_root())
    records, sessions = store.records(), closed_sessions(now)
    chosen = {str(d.date()): r for d in sessions if (r := store.reading(str(d.date()), records)) is not None}
    captures = halts.captures_in(U0 / "eod_snapshots/published")
    gone = eod_program.delisting_dates()
    table = table_of(store, chosen)
    path = _root() / "halts.parquet"
    tmp = path.with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    missing = [str(d.date()) for d in sessions if str(d.date()) not in chosen]
    chain = [d for d in missing if pd.Timestamp(d) >= halts.CHAIN_START]
    shenzhen, beijing = capture_check(store, chosen, captures, gone)
    changed = []
    for day, record in chosen.items():
        seen = {json.dumps(sorted(map(str, halts.events_of(store.rows(r), "SZSE")[0])))
                for r in records if r["day"] == day and r["state"] == "READ"}
        changed += [day] if len(seen) > 1 else []
    manifest = {
        "dataset": "halts_cninfo", "source": halts.SOURCE, "source_endpoint": halts.URL,
        "generated_at": now.isoformat(timespec="seconds"), "row_count": int(len(table)),
        "start_date": min(chosen, default=None), "end_date": max(chosen, default=None),
        "sha256": halts.sha256(path.read_bytes()), "readings": len(records),
        "available_at": "the time we read the answer; for days before 2026-12-27 that is long after the day",
        "base": json.loads((store.base / "manifest.json").read_text())["files"],
        "sessions_not_read": missing,
        "days_without_shenzhen_rows": sorted(d for d, r in chosen.items() if r["state"] == "NO_SZ"),
        "days_read_differently_later": changed,
        "checks": {"gapless_since_2026_07": "PASS" if not chain else "FAIL",
                   "shanghai_against_sse": shanghai_check(store, chosen, sessions, captures, gone),
                   "shenzhen_2026q2_against_1798": quarter_check(store, chosen, sessions),
                   "shenzhen_against_captures": shenzhen},
        "beijing": beijing,
    }
    tmp = _root() / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    os.replace(tmp, _root() / "manifest.json")
    return manifest


def cmd_check(args: argparse.Namespace) -> int:
    manifest = build(dt.datetime.now(dt.timezone.utc))
    checks = manifest["checks"]
    print(json.dumps({"rows": manifest["row_count"], "from": manifest["start_date"], "to": manifest["end_date"],
                      "sessions_not_read": manifest["sessions_not_read"][:10],
                      "not_read": len(manifest["sessions_not_read"]),
                      "days_without_shenzhen_rows": manifest["days_without_shenzhen_rows"], "checks": checks},
                     indent=1, ensure_ascii=False))
    verdicts = [c if isinstance(c, str) else c["verdict"] for c in checks.values()]
    return 0 if not manifest["sessions_not_read"] and all(v == "PASS" for v in verdicts) else 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    read = sub.add_parser("read")
    read.add_argument("--allow-network", action="store_true")
    read.add_argument("--since", type=dt.date.fromisoformat, default=None, help="default: 2026-04-01")
    read.set_defaults(func=cmd_read)
    adopt = sub.add_parser("adopt")
    adopt.add_argument("--from", dest="folder", required=True)
    adopt.set_defaults(func=cmd_adopt)
    sub.add_parser("check").set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    _root().mkdir(parents=True, exist_ok=True)
    with open(_root() / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another run holds the lock")
            return 73
        return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
