#!/usr/bin/env python3
"""Whole-market end-of-day snapshot: raw payload, bars, dated evidence, manifest.

  capture    take tonight's quotes (~15 requests), validate, publish one session;
  reconcile  compare a published session with TickFlow bars (rule ENG_EOD1) and
             append the result to the ledger;
  status     published sessions and the acceptance state derived from the ledger.

Layout under ``runtime/data/u0/eod_snapshots/``:

  captures/<session>/<HHMMSS>/   gzip vendor responses + manifest (never deleted,
                                 also kept when the capture is refused)
  published/<session>/           daily_bars.parquet, security_evidence.parquet,
                                 manifest.json; appears atomically or not at all
  refused/                       one JSON with every reason per refused capture
  reconciliation/                append-only ledger

A published session is immutable: rerunning verifies its hashes and makes no
request. Snapshot bars feed no panel until ENG_EOD1 is ACCEPTED.

Exit codes: 0 published, already published or no session today; 2 network not
allowed; 4 refused; 5 published files damaged; 73 another run holds the lock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.config.paths import quant_paths  # noqa: E402

U0 = quant_paths().data_root / "u0"

from quantagent.data.ashare import eod_reconcile, eod_snapshot as eod  # noqa: E402
from quantagent.data.ashare.acquire import load_partitions  # noqa: E402

CST = dt.timezone(dt.timedelta(hours=8))
FILES = ("daily_bars.parquet", "security_evidence.parquet")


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
    return sorted(pd.Timestamp(p.parent.name) for p in (_root() / "published").glob("*/manifest.json"))


def verify_published(session: pd.Timestamp) -> list[str]:
    folder = _root() / "published" / f"{session.date()}"
    manifest = json.loads((folder / "manifest.json").read_text())
    return [name for name in FILES
            if not (folder / name).exists() or _sha(folder / name) != manifest["files"][name]["sha256"]]


def load_published(session: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    damaged = verify_published(session)
    if damaged:
        raise SystemExit(f"published {session.date()} fails its hashes: {damaged}")
    folder = _root() / "published" / f"{session.date()}"
    return tuple(pd.read_parquet(folder / name) for name in FILES)  # type: ignore[return-value]


def expected_universe(session: pd.Timestamp, sessions: pd.DatetimeIndex) -> tuple[dict[str, str], set[str], dict]:
    """Names on the newest dated instrument list plus everything live last time.

    The list is what makes new listings enter; the previous live set is what makes
    a silent disappearance visible. A list older than the previous session could
    miss a listing without anyone noticing, so it is refused.
    """
    files = sorted((U0 / "pit/_st_forward/instrument_snapshots").glob("instruments_*.parquet"))
    dated = [(pd.Timestamp(p.stem.split("_")[1][:8]), p) for p in files]
    dated = [(day, p) for day, p in dated if day <= session]
    previous = sessions[sessions < session][-1]
    if not dated or dated[-1][0] < previous:
        raise eod.SnapshotRefused([f"no instrument list dated {previous.date()} or later "
                                   f"(newest: {dated[-1][1].name if dated else None})"])
    day, path = dated[-1]
    listed = pd.read_parquet(path)
    listed = listed[listed["instrument_type"].eq("stock")]
    expected = dict(zip(listed["symbol"].astype(str), listed["name"].astype(str)))
    before = [s for s in published_sessions() if s < session]
    if before:
        evidence = load_published(before[-1])[1]
        reference, origin = set(evidence["symbol"]), f"published {before[-1].date()}"
    else:
        master = pd.read_parquet(U0 / "security_master.parquet")
        keep = master["status"].eq("listed") & master["security_type"].eq("A_share")
        reference, origin = set(master.loc[keep, "symbol"].astype(str)), "security_master 2026-07-26"
    for symbol in reference:
        expected.setdefault(symbol, "")
    return expected, reference, {"instrument_list": path.name, "instrument_list_same_day": bool(day == session),
                                 "instruments": int(len(listed)), "reference": origin}


def write_raw(parts: list[eod.RawPart], session: pd.Timestamp) -> Path:
    folder = _root() / "captures" / f"{session.date()}" / f"{dt.datetime.now(CST):%H%M%S}"
    tmp = folder.with_name(f".{folder.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    entries = []
    for index, part in enumerate(parts):
        name = f"part_{index:03d}.txt.gz"
        (tmp / name).write_bytes(gzip.compress(part.body, mtime=0))
        entries.append({"file": name, "sha256": hashlib.sha256(part.body).hexdigest(), "bytes": len(part.body),
                        "requested": list(part.requested), "retrieved_at": part.retrieved_at})
    _dump({"source": eod.SOURCE, "source_endpoint": eod.ENDPOINT, "encoding": "gbk", "parts": entries},
          tmp / "manifest.json")
    os.rename(tmp, folder)
    return folder


def read_raw(folder: Path) -> list[eod.RawPart]:
    parts = []
    for entry in json.loads((folder / "manifest.json").read_text())["parts"]:
        body = gzip.decompress((folder / entry["file"]).read_bytes())
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{folder / entry['file']} does not match its recorded hash")
        parts.append(eod.RawPart(body, tuple(entry.get("requested", ())), entry["retrieved_at"]))
    return parts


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
           "panel_use": "FORBIDDEN until ENG_EOD1 is ACCEPTED"}, tmp / "manifest.json")
    os.rename(tmp, folder)          # fails if the session already exists: immutable
    return folder


def cmd_capture(args: argparse.Namespace) -> int:
    now = dt.datetime.now(CST)
    today = pd.Timestamp(now.date())
    session = pd.Timestamp(args.session) if args.session else today
    sessions = open_sessions()
    if session > sessions[-1]:
        print(f"REFUSED: {session.date()} is beyond the trading calendar ({sessions[-1].date()}); extend it")
        return 4
    if session not in sessions:
        print(f"{session.date()} is not a trading session; nothing to do")
        return 0
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / ".capture.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another capture holds the lock")
        return 73
    if (root / "published" / f"{session.date()}" / "manifest.json").exists():
        damaged = verify_published(session)
        print(f"{session.date()} already published; hashes {'DAMAGED ' + str(damaged) if damaged else 'verified'}")
        return 5 if damaged else 0
    raw: Path | None = None
    try:
        expected, reference, universe = expected_universe(session, sessions)
        if args.from_raw:
            raw = Path(args.from_raw).resolve()
            parts = read_raw(raw)
        else:
            if not args.allow_network:
                print("refusing to capture: --allow-network was not confirmed")
                return 2
            clock = eod.check_capture_clock(session, [now.isoformat()])
            if clock:                       # do not spend requests on a capture that must be refused
                raise eod.SnapshotRefused(clock)
            parts = eod.TencentEodSource().capture(expected)
            raw = write_raw(parts, session)
        snapshot = eod.build_snapshot(parts, session, expected=expected, reference=reference)
    except eod.SnapshotRefused as exc:
        (root / "refused").mkdir(exist_ok=True)
        _dump({"session": str(session.date()), "reasons": exc.reasons, "raw_capture": raw, "report": exc.report,
               "at": now.isoformat(timespec="seconds")}, root / "refused" / f"{session.date()}_{now:%Y%m%dT%H%M%S}.json")
        print(f"REFUSED {session.date()}:")
        for reason in exc.reasons:
            print(f"  - {reason[:400]}")
        return 4
    folder = publish(snapshot, session, raw, universe)
    report = snapshot.report
    print(json.dumps({"published": str(folder), "session": report["session"], "states": report["states"],
                      "completeness": report["completeness"], "missing_live": report["missing_live"],
                      "halted": report["halted"], "appeared": len(report["appeared"]),
                      "vanished": report["vanished"], "seconds": round((dt.datetime.now(CST) - now).total_seconds(), 1)},
                     ensure_ascii=False))
    return 0


def _ledger() -> list[dict]:
    path = _root() / "reconciliation" / "ENG_EOD1_ledger.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def acceptance_state() -> dict:
    return eod_reconcile.acceptance(_ledger(), open_sessions())


def cmd_reconcile(args: argparse.Namespace) -> int:
    session = pd.Timestamp(args.session)
    snapshot, evidence = load_published(session)
    staging = Path(args.bars).resolve()
    ledger = pd.read_csv(staging.with_name(f"{staging.name}_ledger.csv"))
    bars = load_partitions(staging)
    # Only a request the vendor answered, with rows or explicitly without, is evidence of absence.
    asked = set(ledger.loc[ledger["retry_class"].isin(["OK", "EMPTY"]), "symbol"]) | set(bars["symbol"])
    result = eod_reconcile.reconcile_session(snapshot, evidence, bars, asked)
    result.update({"bars": str(staging), "snapshot_sha256": _sha(_root() / "published" / f"{session.date()}" / FILES[0]),
                   "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    folder = _root() / "reconciliation"
    folder.mkdir(exist_ok=True)
    with open(folder / "ENG_EOD1_ledger.jsonl", "a") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps({**result, "acceptance": acceptance_state()}, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 4


def cmd_status(args: argparse.Namespace) -> int:
    sessions = open_sessions()
    done = published_sessions()
    due = [str(d.date()) for d in sessions if done and done[0] <= d <= done[-1] and d not in done]
    print(json.dumps({"published": [str(d.date()) for d in done], "missing_between": due,
                      "damaged": {str(d.date()): bad for d in done if (bad := verify_published(d))},
                      "acceptance": acceptance_state()}, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--allow-network", action="store_true")
    capture.add_argument("--session", default=None, help="default: today in Shanghai")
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
