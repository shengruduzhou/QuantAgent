"""PIT fundamentals for the full A-share universe: acquisition (resumable, cached).

  crawl-announcements  cninfo periodic reports, guidance and corrections, by window
  crawl-statements     Sina latest-vintage statements for every master symbol
  crawl-events         Eastmoney guidance/flash tables and analyst-report index

Raw responses are cached under ``<root>/_raw`` with a completeness record per
unit, so every command can be interrupted and re-run. Downstream builds are in
``scripts/u0_fundamentals_build.py``. Contract: ``docs/DATA.md`` (PIT 基本面).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from quantagent.data.ashare.cninfo_door import NotNow
from quantagent.data.ashare.fetch_window import JST, HostRefused, paused_reason
from quantagent.data.ashare.fundamental_sources import (
    CNINFO_CATEGORIES,
    CninfoDisclosureSource,
    EastmoneyDatacenter,
    EastmoneyReportSource,
    SinaStatementSource,
    month_windows,
)
from quantagent.data.ashare.http import utc_now

DEFAULT_ROOT = "/home/shanhefu/QuantAgent/runtime/data/u0/fundamentals"
DEFAULT_MASTER = "/home/shanhefu/QuantAgent/runtime/data/u0/security_master.parquet"

#: Title searches for restatements that companies file outside category 补充更正.
CORRECTION_KEYWORDS = ("会计差错更正", "追溯调整", "追溯重述")


def _write_gz(path: Path, payload: object) -> str:
    """Atomic gzip JSON write; returns the sha256 of the uncompressed bytes."""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_bytes(gzip.compress(raw, 6, mtime=0))
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def read_gz(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _run(jobs: list, worker, threads: int, label: str) -> int:
    """Run jobs, log progress, and return the number of failures (each printed)."""
    started, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(threads) as pool:
        for job, error in pool.map(lambda j: _guard(worker, j), jobs):
            done += 1
            if error:
                failed += 1
                print(f"FAILED {label} {job}: {error}", flush=True)
            if done % 100 == 0 or done == len(jobs):
                rate = done / max(time.time() - started, 1e-9)
                print(f"{utc_now()} {label} {done}/{len(jobs)} failed={failed} "
                      f"{rate:.2f}/s eta_min={(len(jobs) - done) / max(rate, 1e-9) / 60:.1f}",
                      flush=True)
    return failed


def _guard(worker, job):
    try:
        worker(job)
        return job, None
    except (HostRefused, NotNow):         # the others would not be answered either
        raise
    except Exception as exc:  # noqa: BLE001 - reported per job; the unit stays un-cached
        return job, f"{type(exc).__name__}: {str(exc)[:200]}"


def _announcement_window(source, out: Path, tag: str, query: dict, start: str, end: str) -> None:
    path = out / f"{tag}_{start}_{end}.json.gz"
    if path.exists():
        return
    rows, total = source.query_window(**query, start=start, end=end)
    if len(rows) < total and start != end:      # over the paging cap: halve the window
        lo, hi = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
        mid = lo + (hi - lo) / 2
        _announcement_window(source, out, tag, query, start, mid.isoformat())
        _announcement_window(source, out, tag, query,
                             (mid + dt.timedelta(days=1)).isoformat(), end)
        return
    if len(rows) < total:                       # one more try for a single day
        again, total = source.query_window(**query, start=start, end=end)
        rows = list({str(r["announcementId"]): r for r in [*rows, *again]}.values())
    _write_gz(path, {"query": query, "window": [start, end], "total": total,
                     "unique": len(rows), "complete": len(rows) >= total,
                     "endpoint": source.QUERY_URL, "retrieved_at": utc_now(),
                     "announcements": rows})


def cmd_crawl_announcements(args) -> int:
    out = Path(args.root) / "_raw" / "announcements"
    source = CninfoDisclosureSource()
    jobs = []
    for start, end in month_windows(args.start, args.end):
        jobs += [(name, {"category": cat}, start, end) for name, cat in CNINFO_CATEGORIES.items()]
        jobs += [(f"kw{i}", {"keyword": kw}, start, end)
                 for i, kw in enumerate(CORRECTION_KEYWORDS)]
    return _run(jobs, lambda j: _announcement_window(source, out, *j), args.threads, "announcements")


def cmd_crawl_statements(args) -> int:
    import pandas as pd

    out = Path(args.root) / "_raw" / "sina"
    source = SinaStatementSource()
    master = pd.read_parquet(args.master, columns=["symbol", "delisting_date"])
    # delisted names first: they are the reason this source is used at all
    master = master.sort_values("delisting_date", na_position="last")
    jobs = [(s, k) for s in master["symbol"] for k in source.STATEMENTS]

    def fetch(job) -> None:
        symbol, statement = job
        path = out / statement / f"{symbol}.json.gz"
        if path.exists():
            return
        outcome = source.fetch(symbol, statement)
        if not outcome.ok:
            raise RuntimeError(f"{outcome.retry_class} {outcome.error}")
        reports = ((outcome.payload["result"].get("data") or {}).get("report_list")) or {}
        # drop null items only: the raw shape is otherwise kept
        for report in reports.values():
            report["data"] = [[i["item_field"], i["item_title"], i["item_value"]]
                              for i in report.get("data") or [] if i.get("item_value") not in (None, "")]
        _write_gz(path, {"symbol": symbol, "statement": statement,
                         "endpoint": source.URL, "retrieved_at": outcome.retrieved_at,
                         "status": outcome.retry_class,
                         "response_sha256": hashlib.sha256((outcome.text or "").encode()).hexdigest(),
                         "report_list": reports})

    return _run(jobs, fetch, args.threads, "statements")


def cmd_crawl_events(args) -> int:
    out = Path(args.root) / "_raw"
    center, reports = EastmoneyDatacenter(), EastmoneyReportSource()
    periods = [f"{y}-{md}" for y in range(int(args.start[:4]) - 1, int(args.end[:4]) + 1)
               for md in ("03-31", "06-30", "09-30", "12-31")]
    tables = {"guidance": (center.GUIDANCE, "REPORT_DATE"), "flash": (center.FLASH, "REPORT_DATE"),
              "summary": (center.SUMMARY, "REPORTDATE")}
    jobs = [(kind, p) for kind in tables for p in periods]
    jobs += [("research", w) for w in month_windows(args.start, args.end)]

    def fetch(job) -> None:
        kind, unit = job
        tag = unit if isinstance(unit, str) else f"{unit[0]}_{unit[1]}"
        path = out / kind / f"{tag}.json.gz"
        if path.exists():
            return
        if kind == "research":
            rows, total = reports.window(*unit)
            endpoint = reports.URL
        else:
            table, date_column = tables[kind]
            rows, total = center.rows(table, f"({date_column}='{unit}')")
            endpoint = f"{center.URL}?reportName={table}"
        if len(rows) < total:
            raise RuntimeError(f"incomplete: {len(rows)} of {total}")
        _write_gz(path, {"unit": unit, "total": total, "endpoint": endpoint,
                         "retrieved_at": utc_now(), "rows": rows})

    return _run(jobs, fetch, args.threads, "events")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("crawl-announcements", cmd_crawl_announcements),
                       ("crawl-statements", cmd_crawl_statements),
                       ("crawl-events", cmd_crawl_events)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(func=func)
        cmd.add_argument("--threads", type=int, default=1 if func is cmd_crawl_announcements else 4)
        cmd.add_argument("--start", default="2007-01-01")
        cmd.add_argument("--end", default=dt.date.today().isoformat())
        cmd.add_argument("--master", default=DEFAULT_MASTER)
    args = parser.parse_args()
    if args.command == "crawl-announcements" and (reason := paused_reason(dt.datetime.now(JST))):
        raise SystemExit(f"not now: {reason}")        # cninfo belongs to the morning job
    try:
        return 1 if args.func(args) else 0
    except (HostRefused, NotNow) as exc:
        raise SystemExit(f"cninfo: {exc}; stopped, what has arrived is kept") from exc


if __name__ == "__main__":
    raise SystemExit(main())
