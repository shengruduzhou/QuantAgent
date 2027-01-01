#!/usr/bin/env python3
"""Collect the dated capital-flow and trading-event tables (quantagent.data.ashare.flow_tables).

  fetch    store the vendor's answers, one file per session (margin) or month; continues where it stopped
  build    once every answer is there, write one table and its manifest to a new folder
  check    the data gates of ALPHA_C33 section 2 on a built folder: DIR/checks.json
  again    ask once more what --raw holds of a period (of margin twenty random sessions), store it under --out and count the
           rows that were added, removed or changed since: OUT/differences.json
  evening  what the session --day needs: its rows and again those of the five sessions before (margin: six), which may have come late.
           OUT/<Beijing day of the retrieval>/, nothing overwritten. A status file says for each table whether the source
           has published these sessions; only then does "no row" mean "no event". Complete are all five tables or none; notices
           of large holders are marked provisional, because some of them are entered later

For margin trading Shanghai's own files are fetched too: of the sessions the vendor lacks, and of 20 random others to compare.

  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py fetch --allow-network --start 2012-01-01 --end 2025-08-29
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py build --start 2012-01-01 --end 2025-08-29 --out runtime/data/u0/flows/v1
  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py check --start 2012-01-01 --end 2025-08-29 --out runtime/data/u0/flows/v1

  AI_quant_venv/bin/python3 scripts/u0_flow_tables.py evening --allow-network --day 2025-08-27 --out runtime/data/u0/flows/_raw_present/evenings

Rows of a quarantined window are neither requested nor built, unless --allow-quarantined gives the reason. The reason is
written to access_log.jsonl in the folder that the command writes to, before the first row is read. It does not go to the
project's own log: that one counts evaluations of the blinded period, and nothing is evaluated here. Exit
codes: 2 refused, 4 incomplete, a gate that did not pass or a day that is not published yet, 73 another run asks the vendor.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.backtest.quarantine import check_window, log_access, violation_message  # noqa: E402
from quantagent.data.ashare import flow_checks, http  # noqa: E402
from quantagent.data.ashare.calendar_notices import require_covers  # noqa: E402
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES, DatacenterError  # noqa: E402
from quantagent.data.ashare.flow_tables import (  # noqa: E402
    SHANGHAI_FILE, TABLES, days_outside, difference, fetch, fill_gap, final_from, normalise, published, shanghai_rows, windows)
from quantagent.data.ashare.http import RETRY_TRANSIENT, HttpClient, utc_now  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402
from quantagent.factors.fields import panel_hashes, panel_rows  # noqa: E402

RAW = REPO / "runtime/data/u0/flows/_raw"
CALENDAR = REPO / "runtime/data/u0/pit/trading_calendar.parquet"
#: sessions drawn at random whose rows are compared with the exchange's own
COMPARED, COMPARED_SEED = 20, 33
#: A host that refuses is left alone: so many windows in a row may fail before the run ends.
MAX_FAILURES = 3
REFUSED = re.compile(r"HTTP (3\d\d|401|403|429|501|555)\b")      # answers that mean: go away, or: ask elsewhere
PACE, AFTER_A_FAILURE = 1.0, 5.0                 # seconds between two requests to the vendor, and before the same question again
SHANGHAI_PAUSE = 3.0                             # seconds between two files of the exchange
#: one process at a time asks the vendor, whatever folder it writes to
HOST_LOCK = Path(tempfile.gettempdir()) / "quantagent-datacenter-web.eastmoney.com.lock"
#: how an access for collecting is marked: answers or inputs are stored, nothing is evaluated
INPUTS_ONLY = "input_collection_no_evaluation"
ACCESS = "access_log.jsonl"
#: sessions of margin that ``again`` asks for, and the sessions before the day that ``evening`` asks for once more
ASKED_AGAIN, LATE = 20, 5


def store(path: Path, rows: list, table: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} is there; an answer is never overwritten")
    partial = path.with_name(f".{path.name}.tmp")
    answer = {"report": TABLES[table].report, "columns": list(TABLES[table].columns), "retrieved_at": utc_now(),
              "rows": [[row[name] for name in TABLES[table].columns] for row in rows]}
    partial.write_bytes(gzip.compress(json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode(), 6, mtime=0))
    os.replace(partial, path)


def stored(path: Path, table: str) -> dict:
    """An answer as it was stored: ``rows`` by the vendor's names, and ``retrieved_at``."""
    answer = json.loads(gzip.decompress(path.read_bytes()))
    if answer["report"] != TABLES[table].report or answer["columns"] != list(TABLES[table].columns):
        raise SystemExit(f"{path} answers another question than the program asks today")
    return {**answer, "rows": [dict(zip(answer["columns"], row)) for row in answer["rows"]]}


def answer_path(raw: Path, table: str, window: tuple[str, str]) -> Path:
    return raw / table / f"{'_'.join(dict.fromkeys(window))}.json.gz"


def shanghai_days(sessions: pd.DatetimeIndex, start: str, end: str) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """(sessions to fill from the exchange's own file, sessions to compare with it)"""
    inside = sessions[(sessions >= start) & (sessions <= end)]
    lacking = inside.isin(pd.DatetimeIndex(TABLES["margin"].gaps))
    others = inside[~lacking]
    drawn = np.random.default_rng(COMPARED_SEED).choice(len(others), min(COMPARED, len(others)), replace=False)
    return list(inside[lacking]), list(others[np.sort(drawn)])


def shanghai_path(raw: Path, day: pd.Timestamp) -> Path:
    return raw / "shanghai" / f"{day:%Y%m%d}.xls"


def fetch_shanghai(client: HttpClient, days: list[pd.Timestamp], raw: Path) -> int:
    for day in (day for day in days if not shanghai_path(raw, day).exists()):
        answer = client.get(SHANGHAI_FILE.format(day=f"{day:%Y%m%d}"), encoding="latin-1")          # lossless for bytes
        try:
            content = (answer.text or "").encode("latin-1") if answer.ok else b""
            rows = shanghai_rows(content)
        except DatacenterError as exc:
            print(f"Shanghai {day.date()}: {answer.error or exc}; stopped", flush=True)
            return 4
        path = shanghai_path(raw, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(f".{path.name}.tmp").write_bytes(content)
        os.replace(path.with_name(f".{path.name}.tmp"), path)
        print(f"Shanghai {day.date()}: {len(rows)} rows", flush=True)
        time.sleep(SHANGHAI_PAUSE)
    return 0


class Stopped(DatacenterError):
    """The vendor refused, or nothing came three times in a row."""


class Vendor:
    """Asks a question again when the connection failed; stops at a refusal and at the last of ``most`` failures in a row."""

    def __init__(self, pace: float = PACE, most: int = MAX_FAILURES) -> None:
        http.HOST_MIN_INTERVAL["datacenter-web.eastmoney.com"] = pace
        self.most = most
        self.client = HttpClient(timeout=30, max_attempts=1, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
        self.failures = 0

    def ask(self, name: str, window: tuple[str, str], **how) -> list[dict]:
        while True:
            try:
                rows = fetch(self.client, TABLES[name], *window, **how)
            except DatacenterError as exc:
                self.failures += 1
                print(f"{name} {window[0]}: {exc}", flush=True)
                if REFUSED.search(str(exc)) or self.failures >= self.most:
                    raise Stopped(f"stopped after {self.failures} failures in a row, the last one: {exc}") from exc
                if RETRY_TRANSIENT not in str(exc):          # an answer, but not a whole one: another run may ask again
                    raise
                time.sleep(AFTER_A_FAILURE)
            else:
                self.failures = 0
                return rows


def fetch_all(names: list[str], wanted: dict[str, list[tuple[str, str]]], raw: Path, shanghai: list[pd.Timestamp], vendor: Vendor) -> int:
    lost = 0
    for name in names:
        missing = [w for w in wanted[name] if not answer_path(raw, name, w).exists()]
        print(f"{name}: {len(missing)} answers to fetch", flush=True)
        for done, window in enumerate(missing, 1):
            try:
                rows = vendor.ask(name, window)
            except Stopped as exc:
                print(exc, flush=True)
                return 4
            except DatacenterError:
                lost += 1
                continue
            store(answer_path(raw, name, window), rows, name)
            if done % 100 == 0 or done == len(missing):
                print(f"{name}: {done} of {len(missing)}, now {window[0]}, {len(rows)} rows", flush=True)
    if "margin" in names:
        lost += fetch_shanghai(vendor.client, shanghai, raw)
    return 4 if lost else 0


def again(names: list[str], start: str, end: str, raw: Path, out: Path, vendor: Vendor) -> int:
    """Asks what ``raw`` holds of the period once more and compares the two answers row by row."""
    wanted = {}
    for name in names:
        held = [tuple((path.name.removesuffix(".json.gz").split("_") * 2)[:2]) for path in sorted((raw / name).glob("*.json.gz"))]
        held = [window for window in held if window[0] >= start and window[1] <= end]
        if TABLES[name].by_session:
            held = [held[i] for i in np.sort(np.random.default_rng(COMPARED_SEED).choice(len(held), min(ASKED_AGAIN, len(held)), replace=False))]
        wanted[name] = held
    code = fetch_all(names, wanted, out, [], vendor)
    said = {name: difference(TABLES[name], [(stored(answer_path(raw, name, w), name), stored(answer_path(out, name, w), name))
                                            for w in wanted[name] if answer_path(out, name, w).exists()]) for name in names}
    (out / f"differences_{utc_now().replace(':', '')[:17]}.json").write_text(json.dumps(said, indent=1, ensure_ascii=False))
    for name, one in said.items():
        print(name, {key: value for key, value in one.items() if key != "examples"})
    return code


def evening(names: list[str], sessions: pd.DatetimeIndex, day: pd.Timestamp, out: Path, vendor: Vendor) -> int:
    """Everything a list of the evening of ``day`` needs from these tables, and for each whether it is there.

    Of margin one session more is asked for, by which the first is measured, and only the day itself may be empty."""
    here = sessions.get_loc(day)
    now = pd.Timestamp.now(tz="Asia/Shanghai")
    last, folder, stamp = f"{day.date()}", out / f"{now.date()}", f"{now:%H%M%S}"
    said, begun, stopped = {}, time.monotonic(), False
    for name in names:
        table, rows, lost = TABLES[name], [], []
        asked = sessions[here - LATE - table.by_session:here + 1]
        for window in [(f"{d.date()}",) * 2 for d in asked] if table.by_session else [(f"{asked[0].date()}", last)]:
            if stopped:
                lost.append(f"{window[0]}: not asked, the source failed before")
                continue
            try:
                found = vendor.ask(name, window, empty_ok=not table.by_session or window[0] == last)
            except DatacenterError as exc:
                stopped = isinstance(exc, Stopped)
                lost.append(f"{window[0]}: {exc}")
                continue
            store(folder / f"{last}_{name}_{'_'.join(dict.fromkeys(window))}_{stamp}.json.gz", found, name)
            rows += found
        said[name] = published(table, rows, asked, now)
        if lost:                                 # an answer that failed may hide the day or a part of it
            said[name] |= {"published": False, "not read": lost}
        one = said[name]
        print(f"{name}: {'NOT PUBLISHED' if not one['published'] else 'read, provisional' if one.get('provisional') else 'published'} "
              f"{one['lacking'] or ''} {lost or ''}", flush=True)
    absent = [name for name in TABLES if name not in said]
    complete = not absent and all(one["published"] for one in said.values())
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{last}_status_{stamp}.json").open("x") as file:
        json.dump({"day": last, "complete": complete, "provisional": [name for name, one in said.items() if one.get("provisional")], "not asked": absent,
                   "retrieved_at": utc_now(), "seconds": round(time.monotonic() - begun, 1), "tables": said},
                  file, indent=1, ensure_ascii=False)
    return 0 if complete else 4


def build(name: str, paths: list[Path], sessions: pd.DatetimeIndex, start: str, end: str, raw: Path, out: Path, access: dict | None) -> None:
    table, parts = TABLES[name], []
    for path in paths:
        answer = stored(path, name)
        if not answer["rows"]:                             # every month and session asked for has some
            raise SystemExit(f"{path} is an answer without rows")
        window = (path.name.removesuffix(".json.gz").split("_") * 2)[:2]
        if other := days_outside(table, answer["rows"], *window):
            raise SystemExit(f"{path} holds rows of other days, e.g. {other[0]}")
        if pd.Timestamp(answer["retrieved_at"]) < final_from(table, window[1], sessions):
            raise SystemExit(f"{path} was given before its last day was over: fetch it again into another folder")
        parts.append(normalise(table, answer["rows"], sessions, answer["retrieved_at"]))
    frame = pd.concat(parts, ignore_index=True)
    filled = shanghai_days(sessions, start, end)[0] if name == "margin" else []
    for day in filled:
        path = shanghai_path(raw, day)
        own = shanghai_rows(path.read_bytes()).assign(retrieved_at=pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat())
        frame = pd.concat([frame, fill_gap(frame, day, own, sessions)], ignore_index=True)
    target = out / f"{name}.parquet"
    frame.to_parquet(target, index=False)
    day = frame[table.columns[table.date]]
    build_manifest_for_frame(
        dataset_name=f"flow_{name}", vendor="eastmoney", frame=frame, output_paths=[target], start_date=start, end_date=end,
        symbols=sorted(frame["symbol"].dropna().unique()),
        extra={"file_sha256": hash_file(target), "answers": len(paths),
               "first_row": f"{day.min().date()}", "last_row": f"{day.max().date()}",
               "unusable_rows": int(frame["quality_status"].ne("OK").sum()),
               "sessions_the_vendor_lacks": [f"{day.date()}" for day in filled],
               "vintage_note": "the vendor's rows of today; whether an old row was corrected later is not recorded",
               **({"quarantine_access": access} if access else {})}).write(out / f"{name}_manifest.json")
    print(f"{name}: {len(frame)} rows, {frame['symbol'].nunique()} stocks, {day.min().date()} to {day.max().date()} -> {target}")


def other_panel(paths: list[Path], start: str, end: str) -> pd.DataFrame:
    """Daily rows of days that the certified panels do not reach or that are quarantined, from the tables named on the command line."""
    rows = pd.concat([pd.read_parquet(path, columns=["symbol", "trade_date", "close", "amount"]) for path in paths], ignore_index=True)
    if rows.duplicated(["symbol", "trade_date"]).any():
        raise SystemExit("the tables of --panel hold a stock-day twice")
    return rows[rows["trade_date"].between(start, end) & rows["symbol"].str.fullmatch(flow_checks.A_SHARE).fillna(False)]


def check(out: Path, data: Path, raw: Path, sessions: pd.DatetimeIndex, start: str, end: str, panels: list[Path] | None = None,
          access: dict | None = None) -> int:
    panel = other_panel(panels, start, end) if panels else panel_rows(data, start, end, ["symbol", "trade_date", "close", "amount"])
    master = pd.read_parquet(data / "u0/security_master.parquet", columns=["symbol", "delisting_date"])
    delisted = set(master.loc[master["delisting_date"].notna(), "symbol"])
    margin = pd.read_parquet(out / "margin.parquet")
    files = {day: shanghai_rows(shanghai_path(raw, day).read_bytes()) for day in shanghai_days(sessions, start, end)[1]
             if shanghai_path(raw, day).exists()}
    found = {"margin complete": flow_checks.margin_complete(margin, sessions[(sessions >= start) & (sessions <= end)]),
             "margin same as the exchange": flow_checks.same_as_exchange(margin, files)}
    for name in ("block_trades", "unusual", "institutions", "holders"):
        table = pd.read_parquet(out / f"{name}.parquet")
        table = table[table["quality_status"].eq("OK") & table["symbol"].str.fullmatch(flow_checks.A_SHARE).fillna(False)]
        if name != "holders":
            found[f"{name} same prices"] = flow_checks.same_prices(table, panel)
        found[f"{name} delisted present"] = flow_checks.delisted_present(table, TABLES[name].columns[TABLES[name].date], panel, delisted)
    passed = all(gate["passed"] for gate in found.values())
    (out / "checks.json").write_text(json.dumps({"passed": passed, "tables": {p.stem: hash_file(p) for p in sorted(out.glob("*.parquet"))},
                                                 "panels": {str(path): hash_file(path) for path in panels} if panels else panel_hashes(data),
                                                 **({"quarantine_access": access} if access else {}), "gates": found}, indent=1, ensure_ascii=False))
    for name, gate in found.items():
        print("PASS " if gate["passed"] else "FAIL ", name, {k: v for k, v in gate.items() if k != "passed"})
    return 0 if passed else 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["fetch", "build", "check", "again", "evening"])
    parser.add_argument("--table", action="append", choices=list(TABLES), help="default: all, the small ones first")
    parser.add_argument("--start", help="first day, for all but evening")
    parser.add_argument("--end", help="last day, for all but evening")
    parser.add_argument("--day", help="evening: the session")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--pace", type=float, default=PACE, help="seconds between two requests to the vendor, at least 1")
    parser.add_argument("--failures", type=int, choices=range(1, MAX_FAILURES + 1), default=MAX_FAILURES, help="failures in a row that end the run")
    parser.add_argument("--raw", type=Path, help=f"folder of the answers; default: {RAW.relative_to(REPO)}, never for days of a quarantined window")
    parser.add_argument("--calendar", type=Path, default=CALENDAR)
    parser.add_argument("--out", type=Path, help="new folder for the built tables, or the folder for the answers of again and evening")
    parser.add_argument("--data", type=Path, default=REPO / "runtime/data")
    parser.add_argument("--panel", type=Path, action="append", help="check: daily rows (symbol, trade_date, close, amount) instead of "
                        "the certified panels, which are never read inside a quarantined window; may be given again")
    parser.add_argument("--allow-quarantined", metavar="REASON", help="fetch or build days of a quarantined window "
                        f"(configs/quarantined_windows.json); needs a reason, kept in {ACCESS} beside what is written. Inputs only, nothing is evaluated")
    args = parser.parse_args()
    if not args.pace >= PACE:
        parser.error(f"--pace is at least {PACE:.0f} second")
    if (args.day is None) == (args.what == "evening") or (args.what != "evening" and None in (args.start, args.end)):
        parser.error("evening goes with --day, the others with --start and --end")
    start, end = (f"{pd.Timestamp(day).date()}" for day in ((args.day, args.day) if args.day else (args.start, args.end)))
    names = args.table or [*(name for name in TABLES if name != "margin"), "margin"]
    sessions = require_covers(pd.read_parquet(args.calendar), pd.Timestamp(end) + pd.Timedelta(days=15))
    if args.what == "evening":
        if pd.Timestamp(end) not in sessions:
            parser.error(f"{end} is no session")
        start = f"{sessions[sessions.get_loc(pd.Timestamp(end)) - LATE - 1].date()}"
    hit, reason = check_window(start, end), (args.allow_quarantined or "").strip()
    if hit and not reason:
        parser.error(violation_message(start, end, hit))
    if hit and args.raw is None and args.what != "evening":
        parser.error("days of a quarantined window need --raw: the default folder is the input of a registered study")
    args.raw = args.raw or RAW
    if args.what in ("fetch", "again"):          # an answer that is stored is taken as final
        for name in names:
            last = max(windows(TABLES[name], sessions, start, end), default=(None, end))[1]
            if pd.Timestamp.now(tz="Asia/Shanghai") < (known := final_from(TABLES[name], last, sessions)):
                parser.error(f"{name}: {last} is not final before {known:%Y-%m-%d %H:%M} in Beijing; ask for an earlier --end")
    if args.what in ("fetch", "again", "evening") and not args.allow_network:
        parser.error("refusing to touch the network without --allow-network")
    if args.what in ("again", "evening") and args.out is None:
        parser.error(f"{args.what} needs --out, the folder for its answers")
    if args.what == "again" and args.out.exists():
        parser.error("again needs --out, a folder that does not exist yet: answers that are there would not be asked for again")
    if args.what == "check" and (args.out is None or not args.out.is_dir()):
        parser.error("check needs --out, the folder of the built tables")
    if args.what == "check" and hit and not args.panel:
        parser.error("check needs --panel for days of a quarantined window")
    if args.what == "build" and (args.out is None or args.out.exists()):
        parser.error("build needs --out, a folder that does not exist yet")

    def written_down(folder: Path) -> dict | None:
        """The access to a quarantined window, beside what the command writes."""
        return log_access(hit, reason, start, end, log_path=(folder / ACCESS).resolve(), trust_class=INPUTS_ONLY) if hit else None

    if args.what == "check":
        return check(args.out, args.data, args.raw, sessions, start, end, args.panel, written_down(args.out))
    if args.what == "build":
        paths = {name: [answer_path(args.raw, name, w) for w in sorted(windows(TABLES[name], sessions, start, end))]
                 for name in names}
        own = [shanghai_path(args.raw, day) for day in shanghai_days(sessions, start, end)[0] if "margin" in names]
        missing = [path for table in [*paths.values(), own] for path in table if not path.exists()]
        if missing:
            print(f"{len(missing)} answers are missing, e.g. {missing[0].parent.name}/{missing[0].name}; nothing is built")
            return 4
        args.out.mkdir(parents=True)
        access = written_down(args.out)
        for name in names:
            build(name, paths[name], sessions, start, end, args.raw, args.out, access)
        return 0
    target = args.raw if args.what == "fetch" else args.out
    target.mkdir(parents=True, exist_ok=True)
    with HOST_LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another run is asking the vendor")
            return 73
        written_down(target)
        vendor = Vendor(args.pace, args.failures)
        if args.what == "evening":
            return evening(names, sessions, pd.Timestamp(end), args.out, vendor)
        if args.what == "again":
            return again(names, start, end, args.raw, args.out, vendor)
        fill, compare = shanghai_days(sessions, start, end)
        return fetch_all(names, {name: windows(TABLES[name], sessions, start, end) for name in names}, args.raw, fill + compare, vendor)


if __name__ == "__main__":
    raise SystemExit(main())
