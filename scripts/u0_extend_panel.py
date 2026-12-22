#!/usr/bin/env python3
"""Extend the certified U0 raw panel forward with TickFlow daily bars.

The certified panel (``panel/daily_bars_raw.parquet``) stops at 2026-07-24 and is
never modified here. ``fetch`` downloads one window per security into a staging
directory named after the window; ``assemble`` proves continuity against the
certified panel on the overlap sessions and writes a NEW versioned directory
``panel/extended/<through>/`` with a manifest.

Fetch properties:

* one request per name, at most 8 per minute (the vendor allows 10 for the whole
  account), stopped before the 06:00 JST weekday catch-up needs the quota;
* resumable: finished partitions and their ledger survive, rerun the same command;
* the window end is part of the staging name, so a resume on a later day cannot
  mix partitions that end on different sessions;
* names are fetched in a seeded random order, so any prefix is a random sample
  (used for the pre-registered snapshot reconciliation).

Usage:
  AI_quant_venv/bin/python3 scripts/u0_extend_panel.py fetch --allow-network --through 2026-12-22
  AI_quant_venv/bin/python3 scripts/u0_extend_panel.py assemble --through 2026-12-22
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.config.paths import quant_paths  # noqa: E402

# Resolved before any credential file is loaded (it may set QUANTAGENT_DATA_ROOT).
U0 = quant_paths().data_root / "u0"

from quantagent.data.ashare.acquire import (  # noqa: E402
    BarAcquisition,
    ProviderSpec,
    completed_symbols,
    load_partitions,
    trading_day_cutoff,
    write_run_manifest,
)
from quantagent.data.ashare.env import load_repo_env  # noqa: E402
from quantagent.data.ashare.http import RETRY_EMPTY, RETRY_RATE_LIMITED  # noqa: E402
from quantagent.data.ashare.sources import TickFlowSource  # noqa: E402
from quantagent.data.ashare.symbols import SymbolError, identify  # noqa: E402
from quantagent.data.ashare.units import implied_vwap_in_band  # noqa: E402

CERTIFIED_LAST = pd.Timestamp("2026-07-24")
OVERLAP_START = pd.Timestamp("2026-07-20")   # five certified sessions re-fetched on purpose
ORDER_SEED = 20261222
MAX_PER_MINUTE = 8.0
JST = dt.timezone(dt.timedelta(hours=9))
#: Weekday window reserved for the 06:00 JST catch-up (needs all 10 requests/min).
RESERVED_JST = (dt.time(5, 45), dt.time(13, 10))
#: Other TickFlow users; the worker yields while one of them runs.
QUOTA_OWNERS = ("catchup_panel_chunked.py", "catchup_supervisor.sh", "fresh_blind_daily.py",
                "update_market_panel_daily.py")


def in_reserved_window(now: dt.datetime) -> bool:
    local = now.astimezone(JST)
    return local.weekday() < 5 and RESERVED_JST[0] <= local.time() < RESERVED_JST[1]


def minutes_until_reserved(now: dt.datetime) -> float:
    local = now.astimezone(JST)
    for offset in range(8):
        day = (local + dt.timedelta(days=offset)).date()
        start = dt.datetime.combine(day, RESERVED_JST[0], tzinfo=JST)
        if day.weekday() < 5 and start > local:
            return (start - local).total_seconds() / 60.0
    raise AssertionError("no weekday within eight days")


def quota_owner_running(proc: Path = Path("/proc")) -> str | None:
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        for arg in argv[:4]:
            name = arg.decode("utf-8", "replace").rsplit("/", 1)[-1]
            if name in QUOTA_OWNERS:
                return name
    return None


def newest_instrument_snapshot() -> Path:
    files = sorted((U0 / "pit/_st_forward/instrument_snapshots").glob("instruments_*.parquet"))
    if not files:
        raise SystemExit("no dated instrument snapshot; run scripts/u0_st_forward.py snapshot")
    return files[-1]


def extension_universe(master: pd.DataFrame, instruments: pd.DataFrame,
                       through: pd.Timestamp) -> tuple[list[str], dict]:
    """Every A-share that could have traded in the window, delisted ones included.

    The master contributes all names not delisted by the certified end; the dated
    instrument list contributes listings since. Neither alone is complete.
    """
    delisted = pd.to_datetime(master["delisting_date"], errors="coerce")
    alive = master[master["security_type"].eq("A_share")
                   & (delisted.isna() | (delisted > CERTIFIED_LAST))]
    base = set(alive["symbol"].astype(str))
    known = set(master["symbol"].astype(str))
    stock = instruments[instruments["instrument_type"].eq("stock")]
    listed = pd.to_datetime(stock["listing_date"], errors="coerce")
    fresh = stock[~stock["symbol"].isin(known) & (listed > CERTIFIED_LAST - pd.Timedelta(days=14))
                  & (listed <= through)]
    unknown = sorted(set(stock["symbol"]) - known - set(fresh["symbol"]))
    symbols = []
    for symbol in sorted(base | set(fresh["symbol"].astype(str))):
        try:
            symbols.append(identify(symbol).symbol)
        except SymbolError:
            unknown.append(symbol)
    return symbols, {"from_master": len(base), "listed_since_certified": len(fresh),
                     "in_snapshot_but_unplaced": unknown}


def shuffled(symbols: list[str]) -> list[str]:
    out = sorted(symbols)
    random.Random(ORDER_SEED).shuffle(out)
    return out


def staging_dir(through: pd.Timestamp) -> Path:
    return U0 / "bars" / f"tickflow_ext_{OVERLAP_START:%Y%m%d}_{through:%Y%m%d}"


def fetch_window(source: TickFlowSource, symbol: str, through: pd.Timestamp,
                 sleep=time.sleep):
    """One name, exactly ``[OVERLAP_START, through]``; one long back-off when throttled.

    The adapter's bounds are UTC midnights while bars are stamped at midnight in
    Shanghai, so a request can return one session too many at the end: the window
    is requested wide and cut here.
    """
    start = OVERLAP_START - pd.Timedelta(days=3)
    result = source.daily_bars(symbol, start, through)
    if result.retry_class == RETRY_RATE_LIMITED:
        sleep(65)
        result = source.daily_bars(symbol, start, through)
    if result.rows:
        keep = result.frame["trade_date"].between(OVERLAP_START, through)
        frame = result.frame[keep].reset_index(drop=True)
        result = replace(result, frame=frame, rows=len(frame),
                         retry_class=result.retry_class if len(frame) else RETRY_EMPTY)
    return result


def _universe(through: pd.Timestamp) -> tuple[list[str], dict]:
    snapshot = newest_instrument_snapshot()
    symbols, stats = extension_universe(pd.read_parquet(U0 / "security_master.parquet"),
                                        pd.read_parquet(snapshot), through)
    return symbols, {**stats, "instrument_snapshot": snapshot.name}


def cmd_fetch(args: argparse.Namespace) -> int:
    if not args.allow_network:
        print("refusing to acquire: --allow-network was not confirmed")
        return 2
    if not 0 < args.per_minute <= MAX_PER_MINUTE:
        raise SystemExit(f"--per-minute must be in (0, {MAX_PER_MINUTE:g}]")
    through = pd.Timestamp(args.through)
    if through > trading_day_cutoff():
        raise SystemExit(f"{through.date()} has not closed yet")
    now = dt.datetime.now(dt.timezone.utc)
    if in_reserved_window(now):
        raise SystemExit("inside the 05:45-13:10 JST window reserved for the catch-up")
    budget = min(args.max_minutes, minutes_until_reserved(now))
    staging = staging_dir(through)
    staging.mkdir(parents=True, exist_ok=True)
    lock = open(staging.parent / f"{staging.name}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another extension worker holds the lock")
        return 73
    if args.env_file:
        load_repo_env(Path(args.env_file))
    symbols, stats = _universe(through)
    order = shuffled(symbols)
    if args.limit:
        order = order[:args.limit]
    source = TickFlowSource()
    worker = BarAcquisition(
        staging, staging.parent / f"{staging.name}_ledger.csv",
        [ProviderSpec("tickflow", lambda s: fetch_window(source, s, through),
                      60.0 / args.per_minute)],
        cancel_file=staging.parent / f"{staging.name}.cancel", yield_check=quota_owner_running,
        log=lambda line: print(line, flush=True))
    print(f"universe {len(order)} · done {len(completed_symbols(staging))} · "
          f"budget {budget:.0f} min · {stats}", flush=True)
    report = worker.run(order, max_minutes=budget)
    done = completed_symbols(staging)
    payload = {"command": "u0_extend_panel fetch", "window": [str(OVERLAP_START.date()), str(through.date())],
               "universe": len(symbols), **stats, "partitions_on_disk": len(done & set(symbols)),
               "remaining": len(set(symbols) - done), "order_seed": ORDER_SEED,
               "per_minute": args.per_minute, **report.as_dict()}
    write_run_manifest(staging.parent / f"{staging.name}_run_manifest.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if not payload["remaining"] else 75


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--allow-network", action="store_true")
    fetch.add_argument("--through", required=True, help="last session of the window (YYYY-MM-DD)")
    fetch.add_argument("--per-minute", type=float, default=MAX_PER_MINUTE)
    fetch.add_argument("--max-minutes", type=float, default=1440.0)
    fetch.add_argument("--limit", type=int, default=0)
    fetch.add_argument("--env-file", default=None)
    fetch.set_defaults(func=cmd_fetch)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
