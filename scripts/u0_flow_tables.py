#!/usr/bin/env python3
"""Collect the dated capital-flow and trading-event tables (quantagent.data.ashare.flow_tables).

  fetch  store the vendor's answers, one file per session (margin) or month; continues where it stopped
  build  once every answer is there, write one table and its manifest to a new folder

  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py fetch --allow-network --start 2012-01-01 --end 2025-08-29
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py build --start 2012-01-01 --end 2025-08-29 --out runtime/data/u0/flows/v1

Rows of a quarantined window are neither requested nor built. Exit codes: 2 refused, 4 incomplete, 73 another run is fetching.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.backtest.quarantine import check_window, violation_message  # noqa: E402
from quantagent.data.ashare.calendar_notices import require_covers  # noqa: E402
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES, DatacenterError  # noqa: E402
from quantagent.data.ashare.flow_tables import TABLES, fetch, normalise, windows  # noqa: E402
from quantagent.data.ashare.http import HttpClient, utc_now  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402

RAW = REPO / "runtime/data/u0/flows/_raw"
CALENDAR = REPO / "runtime/data/u0/pit/trading_calendar.parquet"
#: A host that refuses is left alone: so many windows in a row may fail before the run ends.
MAX_FAILURES = 3


def store(path: Path, rows: list, table: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.tmp")
    answer = {"report": TABLES[table].report, "columns": list(TABLES[table].columns), "retrieved_at": utc_now(),
              "rows": [[row[name] for name in TABLES[table].columns] for row in rows]}
    partial.write_bytes(gzip.compress(json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode(), 6, mtime=0))
    os.replace(partial, path)


def answer_path(raw: Path, table: str, window: tuple[str, str]) -> Path:
    return raw / table / f"{'_'.join(dict.fromkeys(window))}.json.gz"


def fetch_all(names: list[str], sessions: pd.DatetimeIndex, start: str, end: str, raw: Path) -> int:
    client = HttpClient(timeout=30, max_attempts=3, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
    lost = 0
    for name in names:
        missing = [w for w in windows(TABLES[name], sessions, start, end) if not answer_path(raw, name, w).exists()]
        print(f"{name}: {len(missing)} answers to fetch", flush=True)
        failures = 0
        for done, window in enumerate(missing, 1):
            try:
                rows = fetch(client, TABLES[name], *window)
            except DatacenterError as exc:
                failures, lost = failures + 1, lost + 1
                print(f"{name} {window[0]}: {exc}", flush=True)
                if failures == MAX_FAILURES:
                    print(f"stopped after {failures} failures in a row", flush=True)
                    return 4
                continue
            failures = 0
            store(answer_path(raw, name, window), rows, name)
            if done % 100 == 0 or done == len(missing):
                print(f"{name}: {done} of {len(missing)}, now {window[0]}, {len(rows)} rows", flush=True)
    return 4 if lost else 0


def build(name: str, paths: list[Path], sessions: pd.DatetimeIndex, start: str, end: str, out: Path) -> None:
    table, parts, empty = TABLES[name], [], 0
    for path in paths:
        answer = json.loads(gzip.decompress(path.read_bytes()))
        if answer["report"] != table.report or answer["columns"] != list(table.columns):
            raise SystemExit(f"{path} answers another question than the program asks today")
        rows = [dict(zip(answer["columns"], row)) for row in answer["rows"]]
        empty += not rows
        if rows:
            parts.append(normalise(table, rows, sessions, answer["retrieved_at"]))
    frame = pd.concat(parts, ignore_index=True)
    target = out / f"{name}.parquet"
    frame.to_parquet(target, index=False)
    day = frame[table.columns[table.date]]
    build_manifest_for_frame(
        dataset_name=f"flow_{name}", vendor="eastmoney", frame=frame, output_paths=[target], start_date=start, end_date=end,
        symbols=sorted(frame["symbol"].dropna().unique()),
        extra={"file_sha256": hash_file(target), "answers": len(paths), "answers_without_rows": empty,
               "first_row": f"{day.min().date()}", "last_row": f"{day.max().date()}",
               "unusable_rows": int(frame["quality_status"].ne("OK").sum()),
               "sessions_the_vendor_lacks": [day for day in table.gaps if start <= day <= end],
               "vintage_note": "the vendor's rows of today; whether an old row was corrected later is not recorded",
               }).write(out / f"{name}_manifest.json")
    print(f"{name}: {len(frame)} rows, {frame['symbol'].nunique()} stocks, {day.min().date()} to {day.max().date()} -> {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["fetch", "build"])
    parser.add_argument("--table", action="append", choices=list(TABLES), help="default: all, the small ones first")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--calendar", type=Path, default=CALENDAR)
    parser.add_argument("--out", type=Path, help="new folder for the built tables")
    args = parser.parse_args()
    start, end = (f"{pd.Timestamp(day).date()}" for day in (args.start, args.end))
    if hit := check_window(start, end):
        parser.error(violation_message(start, end, hit))
    names = args.table or [*(name for name in TABLES if name != "margin"), "margin"]
    sessions = require_covers(pd.read_parquet(args.calendar), pd.Timestamp(end) + pd.Timedelta(days=15))
    if args.what == "build":
        if args.out is None or args.out.exists():
            parser.error("build needs --out, a folder that does not exist yet")
        paths = {name: [answer_path(args.raw, name, w) for w in sorted(windows(TABLES[name], sessions, start, end))]
                 for name in names}
        missing = [path for table in paths.values() for path in table if not path.exists()]
        if missing:
            print(f"{len(missing)} answers are missing, e.g. {missing[0].parent.name}/{missing[0].name}; nothing is built")
            return 4
        args.out.mkdir(parents=True)
        for name in names:
            build(name, paths[name], sessions, start, end, args.out)
        return 0
    if not args.allow_network:
        parser.error("refusing to touch the network without --allow-network")
    args.raw.mkdir(parents=True, exist_ok=True)
    with (args.raw / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another run is fetching")
            return 73
        return fetch_all(names, sessions, start, end, args.raw)


if __name__ == "__main__":
    raise SystemExit(main())
