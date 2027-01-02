#!/usr/bin/env python3
"""Point-in-time interval tables sourced from real, dated vendor records.

Sub-commands (all resumable, all writing provenance with every row):

``calendar``    exchange trading calendar (Sina, 1990-12-19 onward), extended past
                the vendor's last year from the SSE closure notice or, until that
                is out, provisionally from the State Council holiday notice.
``factors``     cumulative backward-adjustment factor series per symbol (Sina).
                A factor step IS an ex-rights event, so this doubles as the
                machine-readable corporate-action identity.
``dividends``   dividend / bonus / rights records with announce, record and
                ex-dates (Sina F10).
``suspension``  Eastmoney halt records (Cycle 32: each query returns the LATEST halt per symbol as of retrieval, not a per-date snapshot, so per-date files barely gate anything and recall is unmeasured; see docs/DATA.md §5) from the Eastmoney suspension
                report, folded into ``(symbol, start, end)`` intervals. Each
                snapshot carries the halt's own start date, so intervals are
                vendor-dated rather than inferred from bar gaps.
``halts``       the exchanges' own dated halt registers (SZSE + SSE), complete per
                security where ``suspension`` only keeps the latest halt.
``delistings``  SSE + SZSE delisting registers.
``st``          risk-warning (ST / *ST) state. The current state comes from the
                exchange instrument name; dated episodes are folded out of the
                SZSE short-name register. Exchanges with no dated register are
                reported as blocked rather than assumed never-ST.

Outputs land in runtime/data/u0/pit/.

Usage:
  AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py calendar --allow-network
  AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py factors --allow-network --max-minutes 120 --out-dir runtime/data/u0/pit_<date>
  AI_quant_venv/bin/python3 scripts/u0_pit_intervals.py suspension --allow-network \\
      --start 2015-01-01 --max-minutes 90
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.data.ashare import calendar_notices, exchange_halts  # noqa: E402
from quantagent.data.ashare.env import load_repo_env  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.ashare.session_gaps import fold_suspension_snapshots  # noqa: E402
from quantagent.data.ashare.sources import SinaSource  # noqa: E402
from quantagent.data.ashare.symbols import SymbolError, identify  # noqa: E402

OUT = REPO / "runtime/data/u0/pit"
MASTER = REPO / "runtime/data/u0/security_master.parquet"
BLOCKED = "BLOCKED_BY_DATA"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_master() -> pd.DataFrame:
    if not MASTER.exists():
        raise SystemExit(f"missing {MASTER.relative_to(REPO)} — run u0_security_master.py first")
    return pd.read_parquet(MASTER)


# ---------------------------------------------------------------------------
#: cmd_calendar exit codes
EXIT_CALENDAR_CONFLICT = 4            # sources disagree; table untouched
EXIT_CALENDAR_NOTHING_FETCHED = 5     # neither the vendor nor a notice answered


def calendar_regression(existing: pd.DataFrame, new: pd.DataFrame) -> str | None:
    """A refresh may extend the calendar, never shrink or rewrite its past."""
    old = set(pd.to_datetime(existing["trade_date"]).dt.normalize())
    fresh = set(pd.to_datetime(new["trade_date"]).dt.normalize())
    if not fresh:
        return "vendor returned no dates"
    if max(fresh) < max(old):
        return f"new last date {max(fresh).date()} < existing {max(old).date()}"
    dropped = sorted(old - fresh)
    if dropped:
        return f"{len(dropped)} existing sessions would disappear, e.g. {dropped[0].date()}"
    added_past = sorted(d for d in fresh - old if d <= max(old))
    if added_past:
        return f"{len(added_past)} sessions inserted into the existing range, e.g. {added_past[0].date()}"
    return None


def _notice_years(calendar: pd.DataFrame, today: pd.Timestamp) -> list[int]:
    """Years a notice could still add or upgrade: everything after the confirmed
    rows, up to next year (official notices never look further ahead)."""
    confirmed = calendar.loc[~calendar_notices.is_derived(calendar), "trade_date"].max()
    return list(range(pd.Timestamp(confirmed).year + 1, today.year + 2))


def _official_notices(client, calendar: pd.DataFrame, today: pd.Timestamp,
                      raw_dir: Path) -> tuple[list, list[str]]:
    """Best available notice per year (exchange before State Council)."""
    notices, errors = [], []
    for year in _notice_years(calendar, today):
        for fetch in (calendar_notices.fetch_exchange_notice,
                      calendar_notices.fetch_state_council_notice):
            try:
                found = fetch(client, year)
            except (ConnectionError, calendar_notices.CalendarNoticeError) as exc:
                errors.append(f"{fetch.__name__}({year}): {type(exc).__name__}: {str(exc)[:200]}")
                continue
            if found is None:
                errors.append(f"{fetch.__name__}({year}): not published yet")
                continue
            notice, raw = found
            raw_dir.mkdir(parents=True, exist_ok=True)
            _atomic_text(raw, raw_dir / f"{notice.tier}_{year}_{notice.raw_sha256[:12]}.html")
            notices.append(notice)
            break
    return notices, errors


def cmd_calendar(args: argparse.Namespace) -> int:
    """Refresh the trading calendar: vendor (Sina) rows, then official notices.

    Confirmed rows are never rewritten. A disagreement between sources leaves the
    table untouched, is recorded in the manifest (``conflict``, read by the FRESH
    healthcheck) and exits non-zero.
    """
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "trading_calendar.parquet"
    source = Path(args.calendar) if getattr(args, "calendar", None) else OUT / "trading_calendar.parquet"
    existing = pd.read_parquet(source) if source.exists() else None
    today = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize()

    vendor, vendor_error = None, None
    try:
        import akshare as ak

        raw = ak.tool_trade_date_hist_sina()
        dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce").dropna()
        if not len(dates):
            raise ValueError("vendor returned no dates")
        vendor = pd.DataFrame({
            "trade_date": dates.values, "exchange": "SSE_SZSE", "is_open": True,
            "source": "akshare.tool_trade_date_hist_sina", "source_endpoint": "sina trading calendar",
            "retrieved_at": _now(), "available_at": dates.dt.strftime("%Y-%m-%d").values,
            "quality_status": "OK",
        }).sort_values("trade_date").reset_index(drop=True)
    except Exception as exc:  # noqa: BLE001 - the official notices do not depend on the vendor
        vendor_error = f"{type(exc).__name__}: {str(exc)[:200]}"
    if existing is None:
        if vendor is None:
            raise SystemExit(f"no calendar on disk and the vendor failed: {vendor_error}")
        existing, vendor = vendor, None

    conflict, actions, notices, errors = None, [], [], []
    table = existing
    try:
        table, actions = calendar_notices.merge_calendar(existing, vendor, [])
        notices, errors = _official_notices(HttpClient(timeout=25, max_attempts=3), table, today,
                                            out_dir / "_calendar_notices")
        table, more = calendar_notices.merge_calendar(table, None, notices)
        actions += more
    except (calendar_notices.CalendarConflict, calendar_notices.CalendarNoticeError) as exc:
        conflict, table, actions = f"{type(exc).__name__}: {exc}", existing, []
    regression = calendar_regression(existing, table)
    if regression and conflict is None:
        conflict, table, actions = f"regression: {regression}", existing, []

    if actions or not path.exists():
        if path.exists():
            backup = path.with_name(f"trading_calendar.pre_{datetime.now():%Y%m%dT%H%M%S}.parquet")
            _atomic_parquet(pd.read_parquet(path), backup)
        _atomic_parquet(table, path)
    payload = {
        "rows": int(len(table)), "first": str(table["trade_date"].min().date()),
        "last": str(table["trade_date"].max().date()),
        "source": " + ".join(sorted(table["source"].astype(str).unique())),
        "rows_by_quality": {str(k): int(v) for k, v in
                            table["quality_status"].value_counts().items()},
        "horizon": calendar_notices.calendar_horizon(table, today),
        "actions": actions, "conflict": conflict, "vendor_error": vendor_error,
        "notices": [n.summary() for n in notices], "notice_lookups": errors, "generated": _now(),
    }
    if not notices:      # keep the provenance of a year derived on an earlier run
        previous = out_dir / "trading_calendar_manifest.json"
        if previous.exists():
            payload["notices"] = json.loads(previous.read_text()).get("notices", [])
    _atomic_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 out_dir / "trading_calendar_manifest.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if conflict:
        print(f"CALENDAR_CONFLICT: {conflict}; the table was NOT changed", file=sys.stderr)
        return EXIT_CALENDAR_CONFLICT
    if vendor_error and not notices:
        return EXIT_CALENDAR_NOTHING_FETCHED
    return 0


# ---------------------------------------------------------------------------
#: factors/dividends exit codes
EXIT_PAGES_UNREAD = 4                 # --held: a page was not read; whole market: none was, though some are missing
EXIT_HELD_LOCKED = 73                 # another --held run is at work


def _staged(staging: Path, ledger_path: Path) -> tuple[dict[str, pd.DataFrame], set[str]]:
    """What earlier runs read, by symbol, and whose file is broken: set aside, and no longer listed as read."""
    found, lost = {}, set()
    for path in sorted(staging.glob("sym_*.parquet")):
        symbol = path.stem.replace("sym_", "").replace("_", ".")
        try:
            found[symbol] = pd.read_parquet(path)
        except (OSError, ValueError) as exc:
            if ledger_path.exists():
                ledger = pd.read_csv(ledger_path, dtype=str, keep_default_na=False)
                _atomic_text(ledger[ledger["symbol"] != symbol].to_csv(index=False), ledger_path)
            path.replace(path.with_suffix(".broken"))
            lost.add(symbol)
            print(f"set aside, to be read again: {path.name}: {str(exc)[:100]}")
    return found, lost


def _stock_names() -> list[str]:
    """The security master's names and every A share listed since it was made, from the newest dated TickFlow list."""
    from u0_extend_panel import extension_universe, newest_instrument_snapshot

    master = _load_master()
    listed, notes = extension_universe(master, pd.read_parquet(newest_instrument_snapshot()), pd.Timestamp.now().normalize())
    if notes["in_snapshot_but_unplaced"]:
        print("in the dated list, not asked for: " + " ".join(notes["in_snapshot_but_unplaced"]))
    return sorted({*master["symbol"].astype(str), *listed})


def _continued(folder: Path, kind: str) -> tuple[dict[str, pd.DataFrame], dict]:
    """The pages a finished run read, by symbol, each with the time it was read, and which table that was."""
    path = folder / f"{kind}.parquet"
    if json.loads(path.with_name(f"{kind}_manifest.json").read_text())["failed"]:
        raise SystemExit(f"{folder} has pages that failed; finish that run first")
    pages = {str(symbol): rows for symbol, rows in pd.read_parquet(path).groupby("symbol")}
    return pages, {"continues": path.parent.name, "continues_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "pages_taken_over": len(pages)}


def _per_symbol(args: argparse.Namespace, kind: str, asked: list[str] | None = None) -> int:
    out = Path(args.out_dir) if getattr(args, "out_dir", None) else OUT
    if out.resolve() == OUT.resolve() and (OUT / f"{kind}.parquet").exists():
        # A second run would skip every stock already there and write a table of mixed dates over the panels' input.
        print(f"refused: the certified panels were built from {OUT / kind}.parquet; "
              "fetch the whole market into a new folder with --out-dir runtime/data/u0/pit_<date>")
        return 2
    staging = out / f"_{kind}"
    staging.mkdir(parents=True, exist_ok=True)
    ledger_path = out / f"{kind}_ledger.csv"
    staged, lost = _staged(staging, ledger_path)
    taken, origin = _continued(Path(args.continues), kind) if getattr(args, "continues", None) else ({}, {})
    staged = {**taken, **staged}
    everyone = sorted({*asked} | lost) if asked else _stock_names()
    symbols = everyone[:args.limit] if args.limit else everyone
    done, empty = set() if asked else set(staged), 0
    if not asked and ledger_path.exists():       # a page that answered "none" was read; one that failed is asked again
        last = pd.read_csv(ledger_path, dtype=str).groupby("symbol")["retry_class"].last()
        none = set(last.index[last.eq("EMPTY")]) & set(symbols) - done
        done, empty = done | none, len(none)
    source = SinaSource(HttpClient(timeout=20, max_attempts=3))
    fetch = source.adjust_factors if kind == "adjust_factors" else source.dividends

    started = time.monotonic()
    deadline = started + args.max_minutes * 60
    ledger_rows, written, asked_empty, failed, late = [], 0, 0, 0, False
    for index, symbol in enumerate(symbols):
        if time.monotonic() > deadline:
            print(f"time budget reached after {index} symbols", flush=True)
            late = any(symbol not in done for symbol in symbols[index:])
            break
        if symbol in done:
            continue
        result = fetch(symbol)
        if result.rows:
            path = staging / f"sym_{symbol.replace('.', '_')}.parquet"
            _atomic_parquet(result.frame, path)
            staged[symbol] = pd.read_parquet(path)
            written += 1
        elif result.retry_class == "EMPTY":
            asked_empty += 1
        else:
            failed += 1
        ledger_rows.append({"symbol": symbol, "rows": result.rows,
                            "retry_class": result.retry_class, "detail": (result.error or "")[:160],
                            "recorded_at": _now()})
        if len(ledger_rows) >= 50:
            pd.DataFrame(ledger_rows).to_csv(ledger_path, mode="a", index=False,
                                             header=not ledger_path.exists())
            ledger_rows = []
            print(f"  {index + 1}/{len(symbols)} written={written} empty={asked_empty} failed={failed} "
                  f"{time.monotonic() - started:.0f}s", flush=True)
    if ledger_rows:
        pd.DataFrame(ledger_rows).to_csv(ledger_path, mode="a", index=False,
                                         header=not ledger_path.exists())

    if staged:
        combined = pd.concat([staged[symbol] for symbol in sorted(staged)], ignore_index=True)
        _atomic_parquet(combined, out / f"{kind}.parquet")
    else:
        combined = pd.DataFrame()
    payload = {"dataset": kind, "symbols_with_data": len(staged), "rows": int(len(combined)),
               "universe": len(everyone), "written_this_run": written, "empty": empty + asked_empty,
               "failed": failed, "source": "sina", **origin, "generated": _now()}
    _atomic_text(json.dumps(payload, indent=2, ensure_ascii=False), out / f"{kind}_manifest.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    nothing_read = written + asked_empty == 0
    return EXIT_PAGES_UNREAD if (late or failed) and (asked or nothing_read) else 0


def cmd_factors(args: argparse.Namespace) -> int:
    return _per_symbol(args, "adjust_factors")


def cmd_dividends(args: argparse.Namespace) -> int:
    if not getattr(args, "held", False):
        return _per_symbol(args, "corporate_actions")
    sys.path.insert(0, str(REPO))
    from services.quant_api.services.paper_market import HELD_DIVIDENDS, PaperMarket
    from services.quant_api.services.paper_orders import PaperOrderService

    runtime = OUT.parents[2]
    account = runtime / "paper_orders"
    # Reads only: the running workstation keeps the lock of the account.
    symbols = PaperOrderService(account, market_source=PaperMarket(runtime), acquire_writer_lock=False).dividends_to_read() \
        if (account / "canonical.jsonl").exists() else []
    if not symbols:
        print("nothing to read: no stock in the paper account went ex without a record that explains it")
        return 0
    args.out_dir = runtime / HELD_DIVIDENDS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another run is reading: {lock.name}")
            return EXIT_HELD_LOCKED
        return _per_symbol(args, "corporate_actions", symbols)


# ---------------------------------------------------------------------------
#: cmd_suspension exit codes (Cycle 32 review E)
EXIT_SUSPENSION_NOTHING_FETCHED = 3   # requested dates missing and no query succeeded
EXIT_SUSPENSION_PARTIAL = 75          # some requested dates still missing
EXIT_SUSPENSION_LOCKED = 73           # another refresh holds the out-dir lock


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def cmd_suspension(args: argparse.Namespace) -> int:
    """Eastmoney halt records folded into intervals (single writer per out-dir)."""
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".suspension.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        print(f"another suspension refresh holds {out_dir}/.suspension.lock; skipped")
        return EXIT_SUSPENSION_LOCKED
    try:
        return _cmd_suspension_locked(args, out_dir)
    finally:
        lock.close()


def _cmd_suspension_locked(args: argparse.Namespace, out_dir: Path) -> int:
    import akshare as ak

    calendar_path = (Path(args.calendar) if getattr(args, "calendar", None)
                     else OUT / "trading_calendar.parquet")
    if not calendar_path.exists():
        raise SystemExit("run `u0_pit_intervals.py calendar --allow-network` first")
    calendar = pd.read_parquet(calendar_path)
    today = pd.Timestamp.now().normalize()
    dates = calendar.loc[(calendar["trade_date"] >= pd.Timestamp(args.start)) &
                         (calendar["trade_date"] <= today), "trade_date"]
    dates = sorted(dates, reverse=True)          # newest first: most useful data lands early

    # --out-dir writes a NEW versioned artifact (staging + intervals + manifest)
    # instead of the live U0 tables; the calendar is still read from OUT.
    end = pd.Timestamp(args.end) if getattr(args, "end", None) else today
    # a calendar that ends early means "nothing left to fetch", not "refreshed"
    calendar_notices.require_covers(calendar, min(today, end))
    dates = [d for d in dates if d <= end]
    staging = out_dir / "_suspension"
    staging.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in staging.glob("*.parquet")}
    started = time.monotonic()
    deadline = started + args.max_minutes * 60
    fetched = empty = failed = 0
    for index, date in enumerate(dates):
        if time.monotonic() > deadline:
            print(f"time budget reached after {index} dates", flush=True)
            break
        stamp = date.strftime("%Y%m%d")
        if stamp in done:
            continue
        try:
            raw = ak.stock_tfp_em(date=stamp)
        except Exception as exc:  # noqa: BLE001 - throttling is expected and recorded
            failed += 1
            if failed % 20 == 0:
                print(f"  {stamp}: {type(exc).__name__} (failures={failed})", flush=True)
            time.sleep(2.0)
            continue
        if raw is None or not len(raw):
            _atomic_parquet(pd.DataFrame(columns=["code", "snapshot_date"]),
                            staging / f"{stamp}.parquet")
            empty += 1
            continue
        frame = pd.DataFrame({
            "code": raw["代码"].astype(str).str.zfill(6),
            "name": raw.get("名称", pd.Series([""] * len(raw))).astype(str),
            "suspend_start": pd.to_datetime(raw.get("停牌时间"), errors="coerce"),
            "suspend_end": pd.to_datetime(raw.get("停牌截止时间"), errors="coerce"),
            "suspension_reason": raw.get("停牌原因", pd.Series([""] * len(raw))).astype(str),
            "snapshot_date": date,
        })
        _atomic_parquet(frame, staging / f"{stamp}.parquet")
        fetched += 1
        if fetched % 25 == 0:
            print(f"  {fetched} snapshots · {stamp} · {time.monotonic() - started:.0f}s", flush=True)

    # fold every snapshot into (symbol, start, end) intervals
    files = sorted(staging.glob("*.parquet"))
    frames = [pd.read_parquet(p) for p in files]
    frames = [f for f in frames if len(f) and "suspend_start" in f.columns]
    intervals = pd.DataFrame()
    if frames:
        intervals = fold_suspension_snapshots(pd.concat(frames, ignore_index=True),
                                              retrieved_at=_now())
        _atomic_parquet(intervals, out_dir / "suspension_intervals.parquet")

    covered = sorted({p.stem for p in files})
    payload = {
        "dataset": "suspension_intervals",
        "snapshot_dates_on_disk": len(covered),
        "snapshot_date_range": [covered[0], covered[-1]] if covered else None,
        "requested_range": [args.start, str(end.date())],
        "trading_dates_in_range": int(len(dates)),
        "intervals": int(len(intervals)),
        "symbols_with_halts": int(intervals["symbol"].nunique()) if len(intervals) else 0,
        "fetched_this_run": fetched, "empty_snapshots": empty, "failed_requests": failed,
        "source": "akshare.stock_tfp_em (Eastmoney suspension report)",
        "coverage_note": ("Only trading dates whose snapshot is on disk contribute intervals; "
                          "dates outside snapshot_date_range are NOT claimed as halt-free."),
        "generated": _now(),
    }
    on_disk = {p.stem for p in staging.glob("*.parquet")}
    missing = sorted(d.strftime("%Y%m%d") for d in dates if d.strftime("%Y%m%d") not in on_disk)
    payload["requested_dates_missing"] = len(missing)
    payload["requested_dates_missing_sample"] = missing[:10]
    _atomic_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 out_dir / "suspension_manifest.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if missing and fetched + empty == 0:
        return EXIT_SUSPENSION_NOTHING_FETCHED
    if missing:
        return EXIT_SUSPENSION_PARTIAL
    return 0


# ---------------------------------------------------------------------------
#: A register window is final once it was read this many days after its end.
HALT_WINDOW_SETTLE_DAYS = 5


def _halt_windows(start: pd.Timestamp, today: pd.Timestamp) -> list[tuple[str, str]]:
    months = pd.period_range(start.to_period("M"), today.to_period("M"), freq="M")
    return [(str(m.start_time.date()), str(m.end_time.date())) for m in months]


def _acknowledge(args: argparse.Namespace, changes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split refused changes into those that stand and those the operator accepted.

    ``--accept-change SYMBOL@YYYY-MM-DD --reason TEXT`` accepts the change of that
    one row; every other change is still refused.
    """
    wanted = set(getattr(args, "accept_change", None) or [])
    stamp = {"reason": getattr(args, "reason", None), "accepted_at": _now()}
    keyed = [(f"{c['symbol']}@{c['start']}", c) for c in changes]
    return ([c for key, c in keyed if key not in wanted],
            [{**c, **stamp} for key, c in keyed if key in wanted])


def _unmatched(args: argparse.Namespace, accepted: list[dict]) -> list[str]:
    """Acknowledgements that accepted nothing (a typo, or no longer needed)."""
    used = {f"{c['symbol']}@{c['start']}" for c in accepted}
    return [f"--accept-change {key}: no accepted change for it"
            for key in getattr(args, "accept_change", None) or [] if key not in used]


def _describe_change(change: dict) -> str:
    return f"{change['symbol']}@{change['start']} {change['problem']}"


def _previous_acknowledgements(manifest: Path) -> list[dict]:
    return json.loads(manifest.read_text()).get("acknowledged", []) if manifest.exists() else []


def _settled_halt_month(path: Path, exchange: str, end: str) -> dict | None:
    """A stored month read after it closed; None if it must be asked for (again)."""
    if not path.exists():
        return None
    cached = json.loads(path.read_text())
    if pd.Timestamp(cached["retrieved_at"]).tz_localize(None) \
            < pd.Timestamp(end) + pd.Timedelta(days=HALT_WINDOW_SETTLE_DAYS):
        return None
    try:
        exchange_halts.validate_month(exchange, cached["records"], end=end,
                                      retrieved_at=cached["retrieved_at"])
    except exchange_halts.HaltRegisterError:
        return None
    return cached


def _reject_halt_months(raw_dir: Path, exchange: str, windows: list[tuple[str, str]],
                        refused: list[dict]) -> None:
    """Set aside the stored months that contradict a known halt, so they are read again."""
    # a halt or resumption may be announced some days before it takes effect
    margin = pd.Timedelta(days=10)
    first = min(pd.Timestamp(c["old"]["effective_start"]) for c in refused) - margin
    last = max(pd.Timestamp(c["old"]["effective_end"]) for c in refused) + margin
    for lo, hi in windows:
        path = raw_dir / f"{exchange.lower()}_{lo[:7]}.json"
        if pd.Timestamp(hi) >= first and pd.Timestamp(lo) <= last and path.exists():
            os.replace(path, path.with_suffix(".rejected.json"))


def cmd_halts(args: argparse.Namespace) -> int:
    """Exchange halt registers (SZSE + SSE) folded into dated halt intervals.

    One raw file per exchange and month; closed months are read once, the rest
    again on every run. A run asks for at most ``--months-per-run`` of them, so a
    long backlog fills over several days instead of getting this machine blocked
    (which also stops the daily ST check). An exchange that cannot be read, or whose read contradicts
    a halt the current table holds for the same period, keeps its previous
    intervals, and the run exits non-zero.
    """
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUT / "suspension_exchange"
    raw_dir = out_dir / "_register"
    raw_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".suspension.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        print(f"another halt-register refresh holds {out_dir}/.suspension.lock; skipped")
        return EXIT_SUSPENSION_LOCKED
    client = HttpClient(timeout=25, max_attempts=4, follow_redirects=False,
                        max_bytes=exchange_halts.MAX_PAGE_BYTES)
    today = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize()
    deadline = time.monotonic() + args.max_minutes * 60
    target = out_dir / "suspension_intervals.parquet"
    existing = pd.read_parquet(target) if target.exists() else None
    # a month this read cannot speak for yet (the 1st, before the open) is not asked
    windows = [(lo, hi) for lo, hi in _halt_windows(pd.Timestamp(args.start), today)
               if pd.Timestamp(lo) <= exchange_halts.register_as_of(_now())]
    frames, report, errors, accepted = [], {}, [], []
    for exchange, fetch in exchange_halts.FETCH.items():
        payloads, asked = [], 0
        for lo, hi in windows:
            path = raw_dir / f"{exchange.lower()}_{lo[:7]}.json"
            cached = _settled_halt_month(path, exchange, hi)
            if cached is None:
                try:
                    if time.monotonic() > deadline:
                        raise TimeoutError("time budget reached")
                    if asked == args.months_per_run:
                        raise TimeoutError(f"{asked} months read, the next run continues here")
                    asked += 1
                    cached = {"exchange": exchange, "start": lo, "end": hi, "retrieved_at": _now(),
                              "records": fetch(client, lo, hi)}
                    exchange_halts.validate_month(exchange, cached["records"], end=hi,
                                                  retrieved_at=cached["retrieved_at"])
                    _atomic_text(json.dumps(cached, ensure_ascii=False), path)
                except (ConnectionError, TimeoutError, exchange_halts.HaltRegisterError) as exc:
                    errors.append(f"{exchange} {lo[:7]}: {type(exc).__name__}: {str(exc)[:200]}")
                    break                 # a blocked host only stays blocked longer if hammered
            payloads.append(cached)
        if len(payloads) < len(windows) or not windows:
            continue                      # a hole in an event log cannot be replayed
        # an open halt is only known up to the oldest read of the newest window
        read_at = payloads[-1]["retrieved_at"]
        as_of = exchange_halts.register_as_of(read_at)
        payloads.sort(key=lambda p: p["retrieved_at"])
        records = [r for p in payloads for r in p["records"]]
        try:
            folded = exchange_halts.FOLD[exchange](records, as_of=as_of, retrieved_at=read_at)
        except exchange_halts.HaltRegisterError as exc:
            errors.append(f"{exchange} fold: {str(exc)[:200]}")
            continue
        if existing is not None:
            refused, granted = _acknowledge(args, exchange_halts.refused_changes(
                exchange, existing, folded, start=windows[0][0], as_of=as_of))
            if refused:
                errors.append(f"{exchange} refused: the read contradicts {len(refused)} known halts: "
                              + "; ".join(map(_describe_change, refused)))
                _reject_halt_months(raw_dir, exchange, windows, refused)
                continue
            accepted += granted
        frames.append(folded)
        report[exchange] = {"records": len(records), "intervals": int(len(folded)),
                            "open_halts": int(folded["halt_open"].sum()), "as_of": str(as_of.date()),
                            "window": [windows[0][0], str(as_of.date())]}
    if len(report) < len(exchange_halts.FETCH) and existing is not None:
        frames.append(existing[~existing["source"].isin([exchange_halts.SOURCE[e] for e in report])])
    intervals = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(intervals):
        _atomic_parquet(intervals, target)
        # An interval never runs past its own exchange's last read, so coverage up
        # to the newest read cannot turn an unread session into a halt.
        if report:
            covered = max(pd.Timestamp(r["as_of"]) for r in report.values())
            _atomic_parquet(pd.DataFrame({"trade_date": pd.date_range(args.start, covered)}),
                            out_dir / "covered_sessions.parquet")
    manifest = out_dir / "suspension_manifest.json"
    last_read = json.loads(manifest.read_text()).get("last_read", {}) if manifest.exists() else {}
    last_read.update({exchange: r["as_of"] for exchange, r in report.items()})
    errors += _unmatched(args, accepted)
    payload = {"dataset": "suspension_exchange", "exchanges": report, "errors": errors,
               "last_read": last_read,          # last complete register read per exchange
               "acknowledged": _previous_acknowledgements(manifest) + accepted,
               "intervals": int(len(intervals)), "generated": _now(),
               # from the rows, so exchange_halts.SEEDED stays visible while such rows remain
               "quality_status": {} if intervals.empty else {
                   source: {str(k): int(n) for k, n in status.value_counts().items()}
                   for source, status in intervals.groupby("source")["quality_status"]}}
    _atomic_text(json.dumps(payload, indent=2, ensure_ascii=False), manifest)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    lock.close()
    if not report:
        return EXIT_SUSPENSION_NOTHING_FETCHED
    return EXIT_SUSPENSION_PARTIAL if errors else 0


# ---------------------------------------------------------------------------
def delisting_changes(existing: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
    """Known delistings a refresh would drop or re-date; it may only add."""
    old = existing.set_index("symbol")["effective_start"].dropna().astype(str).str[:10]
    fresh = new.set_index("symbol")["effective_start"].dropna().astype(str).str[:10]
    old, fresh = old.groupby(level=0).max(), fresh.groupby(level=0).max()
    return [{"symbol": symbol, "start": day,
             "problem": f"re-dated to {fresh[symbol]}" if symbol in fresh.index else "missing",
             "old": {"effective_start": day},
             "new": {"effective_start": fresh[symbol]} if symbol in fresh.index else None}
            for symbol, day in old.items() if fresh.get(symbol) != day]


def _asked_again(call):
    """www.szse.cn now and then cuts the first connection (three mornings from 2026-12-30 on) and answers
    the next. Only a cut is asked again, twice at most: a connection refused, or an answer, never is."""
    for pause in (3, 8):
        try:
            return call()
        except requests.exceptions.ConnectionError as exc:
            if not isinstance(next(iter(exc.args), None), requests.packages.urllib3.exceptions.ProtocolError):
                raise
            print(f"the connection was cut, asked again in {pause} s: {str(exc)[:120]}")
            time.sleep(pause)
    return call()


def cmd_delistings(args: argparse.Namespace) -> int:
    """SSE + SZSE delisting registers (security, delisting date).

    The delisting date is the day the security leaves the board, not its last
    trading day: none of the 361 dated U0 names traded on it.

    If one exchange does not answer, its rows of the table in force stay, each with its own
    ``retrieved_at``; the manifest says which exchange was read when, and the age of the
    table (``accepted_at``) remains that of the older one.
    """
    import akshare as ak

    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUT / "delisting_fresh"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "delisting_intervals.parquet"
    in_force = pd.read_parquet(target) if target.exists() else None
    now, frames, unread = _now(), [], {}
    for name, call, column in (
            ("stock_info_sh_delist", lambda: ak.stock_info_sh_delist(symbol="全部"), "暂停上市日期"),
            ("stock_info_sz_delist", lambda: ak.stock_info_sz_delist(symbol="终止上市公司"),
             "终止上市日期")):
        try:
            raw = _asked_again(call)
            code = next(c for c in raw.columns if "代码" in c)
            dates = pd.to_datetime(raw[column], errors="coerce")
        except Exception as exc:  # noqa: BLE001 - put on record below
            print(f"{name} failed: {type(exc).__name__}: {str(exc)[:200]}")
            unread[f"akshare.{name}"] = type(exc).__name__
            continue
        frame = pd.DataFrame({"code": raw[code].astype(str).str.zfill(6), "effective_start": dates})
        frame["source"] = f"akshare.{name}"
        frames.append(frame.dropna(subset=["effective_start"]))
    kept = pd.DataFrame() if in_force is None else in_force[in_force["source"].isin(unread)]
    if not frames or set(unread) - set(kept.get("source", ())):      # a table that lacks an exchange is none
        return EXIT_SUSPENSION_NOTHING_FETCHED
    table = pd.concat(frames, ignore_index=True)
    symbols = []
    for value in table["code"]:
        try:
            symbols.append(identify(value).symbol)
        except SymbolError:
            symbols.append(None)
    table["symbol"] = symbols
    table = table.dropna(subset=["symbol"]).drop_duplicates(["symbol", "effective_start"])
    table["effective_start"] = table["effective_start"].dt.strftime("%Y-%m-%d")
    table["effective_end"], table["status"] = None, "delisted"
    table["available_at"], table["retrieved_at"] = table["effective_start"], now
    table["quality_status"] = "OK"
    if len(kept):
        table = pd.concat([table, kept[table.columns]], ignore_index=True)

    def read_at(rows: pd.DataFrame) -> dict[str, str]:
        return {str(k): str(v) for k, v in rows.groupby("source")["retrieved_at"].max().items()}
    problem, last_read = None, read_at(table)
    accepted: list[dict] = []
    if in_force is not None:
        refused, accepted = _acknowledge(args, delisting_changes(in_force, table))
        if refused:
            accepted, problem = [], (f"{len(refused)} known delistings contradicted: "
                                     + "; ".join(map(_describe_change, refused)))
            last_read = read_at(in_force)
    if problem is None:
        _atomic_parquet(table.sort_values(["effective_start", "symbol"]).reset_index(drop=True), target)
    payload = {"dataset": "delisting_intervals", "rows": int(len(table)),
               "last": str(table["effective_start"].max()), "refused": problem,
               "accepted_at": min(last_read.values()),      # the older read behind the table in force
               "last_read": last_read, "unread": unread,
               "sources": sorted(table["source"].unique()), "generated": now,
               "acknowledged": _previous_acknowledgements(out_dir / "delisting_manifest.json") + accepted}
    _atomic_text(json.dumps(payload, indent=2, ensure_ascii=False), out_dir / "delisting_manifest.json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    for message in _unmatched(args, accepted):
        print(message, file=sys.stderr)
        problem = problem or message
    if problem:
        print(f"delisting refresh incomplete: {problem}", file=sys.stderr)
        return EXIT_CALENDAR_CONFLICT
    return EXIT_SUSPENSION_PARTIAL if unread else 0


# ---------------------------------------------------------------------------
#: Risk-warning prefixes as they appear in exchange security short names.
#: Order matters — the longest marker must be tested first.
ST_PREFIXES: tuple[tuple[str, str], ...] = (
    ("S*ST", "s_star_st"),      # pre-2007: unreformed share structure + delisting risk
    ("*ST", "star_st"),         # delisting risk warning
    ("SST", "s_st"),            # pre-2007: unreformed + other risk
    ("ST", "st"),               # other risk warning
)


def _st_kind(name: str) -> str | None:
    """Return the risk-warning kind encoded in a security short name, or None."""
    cleaned = str(name).upper().replace(" ", "").replace("　", "")
    for marker, kind in ST_PREFIXES:
        if cleaned.startswith(marker):
            return kind
    return None


def _szse_name_history() -> tuple[pd.DataFrame, dict]:
    """Dated SZSE security short-name changes (the exchange's own register)."""
    import akshare as ak

    error = None
    for attempt in range(3):
        try:
            raw = ak.stock_info_sz_change_name(symbol="简称变更")
            break
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:120]}"
            raw = None
            time.sleep((3, 8, 15)[attempt])
    provenance = {"function": "akshare.stock_info_sz_change_name(简称变更)",
                  "endpoint": "https://www.szse.cn/api/report/ShowReport",
                  "rows": 0 if raw is None else int(len(raw)), "error": error}
    if raw is None or not len(raw):
        return pd.DataFrame(), provenance
    frame = pd.DataFrame({
        "code": raw["证券代码"].astype(str).str.zfill(6),
        "change_date": pd.to_datetime(raw["变更日期"], errors="coerce"),
        "name_before": raw["变更前简称"].astype(str),
        "name_after": raw["变更后简称"].astype(str),
    }).dropna(subset=["change_date"])
    return frame.sort_values(["code", "change_date"]), provenance


def _st_intervals_from_name_history(history: pd.DataFrame, master: pd.DataFrame,
                                    now: str) -> pd.DataFrame:
    """Fold a dated name history into closed ST episodes.

    A security is in a risk-warning state from the date its short name gains an
    ST marker until the date the name loses it. The episode that is still open
    at the end of the register stays open (``effective_end`` NaT), which is the
    honest representation of "still ST as far as the register shows".
    """
    code_to_symbol = dict(zip(master["code"].astype(str), master["symbol"].astype(str)))
    records: list[dict] = []
    for code, group in history.groupby("code"):
        symbol = code_to_symbol.get(code)
        if symbol is None:
            continue                      # a code the current master does not carry
        group = group.sort_values("change_date")
        # timeline: the name in force before the first change, then each change
        timeline = [(pd.NaT, group.iloc[0]["name_before"])]
        timeline += [(row.change_date, row.name_after) for row in group.itertuples()]
        open_start: pd.Timestamp | None = None
        open_name = open_kind = None
        for change_date, name in timeline:
            kind = _st_kind(name)
            if kind and open_start is None:
                if pd.isna(change_date):
                    continue              # ST before the register starts: undated, skipped
                open_start, open_name, open_kind = change_date, name, kind
            elif not kind and open_start is not None:
                records.append({"symbol": symbol, "effective_start": open_start,
                                "effective_end": change_date, "security_name": open_name,
                                "st_flag": True, "st_kind": open_kind})
                open_start = open_name = open_kind = None
        if open_start is not None:
            records.append({"symbol": symbol, "effective_start": open_start,
                            "effective_end": pd.NaT, "security_name": open_name,
                            "st_flag": True, "st_kind": open_kind})
    return pd.DataFrame(records, columns=["symbol", "effective_start", "effective_end",
                                          "security_name", "st_flag", "st_kind"])


def cmd_st(args: argparse.Namespace) -> int:
    """Risk-warning (ST / *ST) state: dated episodes where a register exists."""
    master = _load_master()
    master["code"] = master["code"].astype(str).str.zfill(6)
    now = _now()
    today = pd.Timestamp.now().normalize()
    OUT.mkdir(parents=True, exist_ok=True)

    # --- current snapshot (authoritative for today, from the instrument name) --
    current = master[master["current_st"].fillna(False).astype(bool)].copy()
    snapshot = pd.DataFrame({
        "symbol": current["symbol"],
        "observed_on": today,
        "security_name": current["name"],
        "st_kind": current["name"].astype(str).map(lambda n: _st_kind(n) or "st"),
        "source": "tickflow.exchanges.get_instruments (instrument name)",
        "retrieved_at": now, "available_at": today.strftime("%Y-%m-%d"), "quality_status": "OK",
    })
    snapshot.to_parquet(OUT / "st_current_snapshot.parquet", index=False)

    # --- dated episodes from the SZSE short-name register ---------------------
    history, provenance = (_szse_name_history() if args.allow_network
                           else (pd.DataFrame(), {"skipped": True}))
    intervals = pd.DataFrame()
    if len(history):
        intervals = _st_intervals_from_name_history(history, master, now)
        if len(intervals):
            intervals["source"] = "akshare.stock_info_sz_change_name (SZSE short-name register)"
            intervals["source_endpoint"] = provenance.get("endpoint", "")
            intervals["retrieved_at"] = now
            intervals["available_at"] = intervals["effective_start"].dt.strftime("%Y-%m-%d")
            intervals["quality_status"] = "OK"
            intervals.to_parquet(OUT / "st_intervals.parquet", index=False)

    covered_exchanges = sorted(
        master.loc[master["symbol"].isin(set(intervals["symbol"])), "exchange"].unique()
    ) if len(intervals) else []
    uncovered = sorted(set(master["exchange"].unique()) - set(covered_exchanges))
    payload = {
        "dataset": "st_intervals",
        "current_st_names": int(len(snapshot)),
        "dated_episodes": int(len(intervals)),
        "securities_with_dated_episodes": int(intervals["symbol"].nunique()) if len(intervals) else 0,
        "name_change_records": provenance.get("rows", 0),
        "episode_date_range": [str(intervals["effective_start"].min().date()),
                               str(intervals["effective_start"].max().date())] if len(intervals) else None,
        "exchanges_with_dated_history": covered_exchanges,
        "exchanges_without_dated_history": uncovered,
        "historical_intervals_status": "AVAILABLE" if len(intervals) else BLOCKED,
        "coverage_caveat": ("The SZSE publishes a dated short-name register, so Shenzhen main-board "
                            "and ChiNext episodes are exchange-sourced. No equivalent bulk register "
                            "was found for the SSE or the BSE, so risk-warning history for those "
                            f"exchanges ({', '.join(uncovered) or 'none'}) remains {BLOCKED}."),
        "sources_tested_for_history": [
            {"source": "akshare.stock_info_sz_change_name (简称变更)",
             "result": f"WORKS — {provenance.get('rows', 0)} dated SZSE short-name changes"},
            {"source": "query.sse.com.cn common-query name-change reports",
             "result": "no bulk dated short-name register found for the SSE"},
            {"source": "akshare.stock_info_change_name (Sina former names)",
             "result": "ordered former names WITHOUT change dates; cannot form intervals"},
            {"source": "akshare.stock_profile_cninfo (曾用简称)",
             "result": "former names without dates; empty for delisted names"},
            {"source": "akshare.stock_zh_a_st_em",
             "result": "Eastmoney current risk-warning board only, and IP-throttled here"},
            {"source": "TickFlow instrument listing",
             "result": "current name only — no name history in the entitled API"},
            {"source": "baostock query_history_k_data_plus (isST per trading day)",
             "result": "would cover every exchange, but baostock needs TCP 10030 and this "
                       "runtime only has 80/443 egress"},
        ],
        "why_not_inferred": ("A +/-5% limit signature would let ST days be guessed from bars, but a "
                             "guessed regulatory state is not a point-in-time fact and is never "
                             "written into a PIT table."),
        "provenance": provenance,
        "generated": now,
    }
    (OUT / "st_manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                                    default=str))
    print(json.dumps({k: payload[k] for k in
                      ("current_st_names", "dated_episodes", "securities_with_dated_episodes",
                       "name_change_records", "episode_date_range", "exchanges_with_dated_history",
                       "exchanges_without_dated_history", "historical_intervals_status")},
                     indent=2, ensure_ascii=False, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["calendar", "factors", "dividends", "suspension", "halts",
                                        "delistings", "st"])
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--months-per-run", type=int, default=3,
                        help="halts: unread months asked per exchange and run; www.szse.cn "
                             "refused this machine after about 100 requests")
    parser.add_argument("--accept-change", action="append", default=[], metavar="SYMBOL@YYYY-MM-DD",
                        help="halts/delistings: accept the refused change of exactly this row "
                             "(operator decision, needs --reason, recorded in the manifest)")
    parser.add_argument("--reason", default=None, help="why --accept-change is right")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=None, help="suspension: last snapshot date (default today)")
    parser.add_argument("--calendar", default=None,
                        help="trading calendar parquet to read (default runtime/data/u0/pit)")
    parser.add_argument("--out-dir", default=None,
                        help="calendar/factors/dividends/suspension/halts/delistings: write a new versioned "
                             "artifact here instead of the live tables")
    parser.add_argument("--continues", default=None, metavar="FOLDER",
                        help="factors/dividends: take over the pages this finished folder holds and read only the other names")
    parser.add_argument("--held", action="store_true",
                        help="dividends: only the stocks the paper account holds that went ex on a captured session "
                             "with no record that explains it; exit 4 when a page was not read")
    args = parser.parse_args()
    if args.held and (args.cmd != "dividends" or args.out_dir or args.limit):
        parser.error("--held is for dividends, reads every stock it has to, and has a folder of its own")
    if args.continues and (args.cmd not in ("factors", "dividends") or args.held or not args.out_dir):
        parser.error("--continues is for factors and dividends and needs --out-dir")
    if args.accept_change:
        if args.cmd not in ("halts", "delistings") or not (args.reason or "").strip():
            parser.error("--accept-change needs --reason and the halts or delistings command")
        if bad := [c for c in args.accept_change
                   if not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)@\d{4}-\d\d-\d\d", c)]:
            parser.error(f"--accept-change wants SYMBOL@YYYY-MM-DD, got {bad}")
    if not args.allow_network:
        print("refusing to run: --allow-network was not confirmed")
        return 2
    if args.cmd in ("factors", "dividends") and not args.held:
        import u0_extend_panel  # noqa: F401 - its folder is fixed here; the credentials below may name another one
    load_repo_env()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"calendar": cmd_calendar, "factors": cmd_factors, "dividends": cmd_dividends,
            "suspension": cmd_suspension, "halts": cmd_halts,
            "delistings": cmd_delistings, "st": cmd_st}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
