#!/usr/bin/env python3
"""Extend the certified U0 raw panel forward with TickFlow daily bars.

The certified panel (``panel/daily_bars_raw.parquet``) stops at 2026-07-24 and is
never modified here. ``fetch`` downloads one window per security into a staging
directory named after the window; ``assemble`` proves continuity against the
certified panel on the overlap sessions and writes a NEW versioned directory
``panel/extended/<through>/`` with a manifest. Its status is COMPLETE only when every
open session of every name has a bar, a dated halt or a dated delisting, and no
forward row has more volume than the company has shares. The file is
named ``forward_holdout_bars_raw.parquet`` because its last dates lie in the frozen
FRESH window: nothing that selects factors or models reads that name.
``execution`` turns the newest assembled bars into the execution panel a simulator needs
(dividends, adjustment steps, halts, price limits, ST, delistings), with the functions of
the certified panel, in a new folder ``panel/extended/<through>/execution_v<n>/``. It takes
the newest dated evidence by itself, fetches nothing and computes no return.

Fetch properties:

* one request per name, at most 8 per minute over all windows (the vendor allows 10
  for the whole account), stopped before the 06:00 JST weekday catch-up needs the quota;
* resumable: finished partitions and their ledger survive, rerun the same command;
* the window end is part of the staging name, so a resume on a later day cannot
  mix partitions that end on different sessions;
* names are fetched in a seeded random order, so any prefix is a random sample
  (used for the pre-registered snapshot reconciliation).

Usage:
  AI_quant_venv/bin/python3 scripts/u0_extend_panel.py fetch --allow-network --through 2026-12-22
  AI_quant_venv/bin/python3 scripts/u0_extend_panel.py assemble --through 2026-12-22
  AI_quant_venv/bin/python3 scripts/u0_extend_panel.py execution

Exit codes: 0 done; 2 network not allowed; 4 written but INCOMPLETE; 73 another
worker holds the quota; 75 names left to fetch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from quantagent.config.paths import quant_paths  # noqa: E402

# Resolved before any credential file is loaded (it may set QUANTAGENT_DATA_ROOT).
U0 = quant_paths().data_root / "u0"

from quantagent.data.ashare import forward_execution as forward  # noqa: E402
from quantagent.data.ashare.acquire import (  # noqa: E402
    BarAcquisition,
    ProviderSpec,
    completed_symbols,
    load_partitions,
    partition_path,
    trading_day_cutoff,
    write_run_manifest,
)
from quantagent.data.ashare.contracts import QUALITY_SUSPECT, SourceBoundary  # noqa: E402
from quantagent.data.ashare.eod_reconcile import align_to_tickflow  # noqa: E402
from quantagent.data.ashare.env import load_repo_env  # noqa: E402
from quantagent.data.ashare.http import RETRY_EMPTY, RETRY_PERMANENT, RETRY_RATE_LIMITED  # noqa: E402
from quantagent.data.ashare.sources import TickFlowSource  # noqa: E402
from quantagent.data.ashare.share_check import ABOVE, UNCHECKED, check_volume, history_end, load_history  # noqa: E402
from quantagent.data.ashare.symbols import SymbolError, identify  # noqa: E402
from quantagent.data.ashare.units import implied_vwap_in_band  # noqa: E402

CERTIFIED_LAST = pd.Timestamp("2026-07-24")
#: 670 names were fetched before the close of 2026-07-24, so the certified panel
#: ends one session earlier for them. Each name is extended from ITS last bar.
FIRST_NEW_SESSION = CERTIFIED_LAST
FORWARD_START = pd.Timestamp("2026-05-19")   # frozen FRESH window
OVERLAP_START = pd.Timestamp("2026-07-20")   # five certified sessions re-fetched on purpose
PANEL_FILE = "forward_holdout_bars_raw.parquet"
#: Daily volume includes after-hours trades until 15:30, and the final quotes measured
#: on 2026-12-22 were stamped 16:14-16:15; the certified panel's 15:00 is too early.
AVAILABLE_AT_CST = "16:30:00"
#: Halt evidence, strongest source first.
HALT_SOURCES = ("pit/suspension_exchange", "pit", "pit/suspension_fresh")
CORRECTIONS_FILE = "corrections.csv"          # panel/extended/: decided by hand, applied and proven here
QUALITY_CORRECTED = "CORRECTED"
ORDER_SEED = 20261222
MAX_PER_MINUTE = 8.0
JST = dt.timezone(dt.timedelta(hours=9))
#: Weekday window reserved for the 06:00 JST catch-up (needs all 10 requests/min).
RESERVED_JST = (dt.time(5, 45), dt.time(13, 10))
#: Other TickFlow users; the worker yields while one of them runs.
QUOTA_OWNERS = ("catchup_panel_chunked.py", "catchup_supervisor.sh", "fresh_blind_daily.py",
                "partial_bar_guard.py")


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
    import u0_eod_snapshot as eod_script      # before the credentials are loaded: they may name another data folder, and its paths are fixed here

    staging = staging_dir(through)
    staging.mkdir(parents=True, exist_ok=True)
    # One lock for every window: the request quota belongs to the account.
    lock = open(staging.parent / "tickflow_quota.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another TickFlow extension worker holds the quota lock")
        return 73
    if args.env_file:
        load_repo_env(Path(args.env_file))
    symbols, stats = _universe(through)
    # Old codes are not in the panel's universe, but a session is full only if TickFlow
    # answered for every name its capture lost.
    lost = {s for d in eod_script.published_sessions() if OVERLAP_START < d <= through
            for s in eod_script.missing_live(d)} - set(symbols)
    symbols, stats = [*symbols, *lost], {**stats, "lost_by_a_capture": len(lost)}
    order = shuffled(symbols)
    if args.limit:
        order = order[:args.limit]
    source = TickFlowSource(max_retries=0)      # the SDK's own retries escape the pacing
    source.client                               # a missing key stops here, not once per name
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
    ledger = staging.parent / f"{staging.name}_ledger.csv"
    last = pd.read_csv(ledger).groupby("symbol")["retry_class"].last() if ledger.exists() else pd.Series(dtype=str)
    # Without rows, or refused for good: answered, so nothing remains to be asked.
    settled = done | set(last.index[last.isin([RETRY_EMPTY, RETRY_PERMANENT])])
    payload = {"command": "u0_extend_panel fetch", "window": [str(OVERLAP_START.date()), str(through.date())],
               "universe": len(symbols), **stats, "partitions_on_disk": len(done & set(symbols)),
               "remaining": len(set(symbols) - settled), "order_seed": ORDER_SEED,
               "per_minute": args.per_minute, **report.as_dict()}
    write_run_manifest(staging.parent / f"{staging.name}_run_manifest.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if not payload["remaining"] else 75


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
PRICES = ("open", "high", "low", "close")


def continuity(certified: pd.DataFrame, fetched: pd.DataFrame) -> pd.DataFrame:
    """Do the re-fetched sessions up to each name's last certified bar match it?

    A name whose overlap disagrees (a restated price, a changed unit) must not be
    spliced onto the certified history, so its extension is withheld and listed.
    """
    fetched = fetched[fetched["trade_date"] <= fetched["symbol"].map(certified.groupby("symbol")["trade_date"].max())]
    pair = certified.merge(fetched, on=["symbol", "trade_date"], how="outer",
                           suffixes=("", "_new"), indicator=True)
    both = pair["_merge"].eq("both")
    price = pd.concat([(pair[c] - pair[f"{c}_new"]).abs() < 0.005 for c in PRICES], axis=1).all(axis=1)
    # Some certified providers publish no turnover; there is then nothing to compare.
    amount = ((pair["amount"] - pair["amount_new"]).abs()
              <= (pair["amount"].abs() * 1e-4).clip(lower=10_000.0)) | pair["amount"].isna()
    volume = (pair["volume"] - pair["volume_new"]).abs() <= 100.0
    pair["ok"] = both & price & volume & amount
    pair["reason"] = np.select([~both, ~price, ~volume, ~amount],
                               ["session present on one side only", "price", "volume", "amount"], "")
    out = pair.groupby("symbol").agg(overlap_sessions=("ok", "size"), agreeing=("ok", "sum"),
                                     reason=("reason", lambda r: ",".join(sorted(set(r) - {""})))).reset_index()
    out["continuous"] = out["overlap_sessions"].eq(out["agreeing"])
    return out


def split_quality(rows: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(usable rows, quarantined rows with a reason). Nothing is repaired.

    ``unit``: amount / volume leaves [low, high] and a factor of 100 explains it.
    Outside the range without that explanation (seen on the BSE, by 5-17%) the
    bar is kept as SUSPECT: its prices are valid and dropping it would fake a gap.
    """
    def in_band(scale: float) -> pd.Series:
        return implied_vwap_in_band(rows["volume"] * scale, rows["amount"], rows["low"], rows["high"])

    outside = in_band(1.0).eq(0.0)
    prices = rows[list(PRICES)]
    reason = pd.Series("", index=rows.index)
    checks = (
        ("not_a_session", ~rows["trade_date"].isin(sessions)),
        ("null_or_non_positive_price", prices.isna().any(axis=1) | prices.le(0).any(axis=1)),
        ("ohlc", (rows["high"] < prices.max(axis=1)) | (rows["low"] > prices.min(axis=1))),
        ("no_turnover", ~(rows["volume"].gt(0) & rows["amount"].gt(0))),
        ("unit", outside & (in_band(100.0).eq(1.0) | in_band(0.01).eq(1.0))),
        ("above_total_shares", rows["shares_check"].eq(ABOVE)),
    )
    for label, failed in checks:
        reason = reason.mask(reason.eq("") & failed, label)
    bad = reason.ne("")
    rows = rows.assign(quality_status=rows["quality_status"].mask(outside, QUALITY_SUSPECT))
    return rows[~bad], rows[bad].assign(quarantine_reason=reason[bad])


def split_corrections(corrections: pd.DataFrame, certified: pd.DataFrame,
                      fetched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(replacement rows with ``*_new`` columns, corrections not proven).

    A correction repairs one defect only: a certified volume 100 times too high. It is
    applied when TickFlow's bar has the same four prices, the table's old and new values
    are the ones in both sources, old / new is 100 within lot rounding, and the missing
    turnover is filled from the same bar, whose amount / volume lies inside its price
    range: that proves which of the two volumes is right. Every row needs a reason and
    evidence. Anything else leaves the name withheld.
    """
    keys = ["symbol", "trade_date"]
    new = fetched.rename(columns={c: f"{c}_new" for c in fetched.columns if c not in keys})
    if corrections.empty:
        return new.iloc[:0], corrections[keys]
    stated = corrections[["reason", "evidence"]].fillna("").astype(str).apply(lambda c: c.str.strip().ne(""))
    stated = stated.all(axis=1).groupby([corrections[k] for k in keys]).all().rename("stated")
    wide = corrections.pivot(index=keys, columns="field", values=["old_value", "new_value"])
    wide.columns = [f"{field}_{kind}" for kind, field in wide.columns]
    known = wide.columns.isin(["volume_old_value", "volume_new_value", "amount_old_value", "amount_new_value"]).all()
    wide = wide.reindex(columns=["volume_old_value", "volume_new_value", "amount_old_value", "amount_new_value"])
    pair = wide.join(stated).reset_index().merge(certified, on=keys, how="left").merge(new, on=keys, how="left")
    prices = pd.concat([(pair[c] - pair[f"{c}_new"]).abs() < 0.005 for c in PRICES], axis=1).all(axis=1)
    rounding = (pair["volume_new"] * 1e-3).clip(upper=100.0)          # TickFlow volume is in whole lots
    proven = (known & prices & pair["stated"]
              & implied_vwap_in_band(pair["volume_new"], pair["amount_new"], pair["low_new"], pair["high_new"]).eq(1.0)
              & pair["volume_old_value"].eq(pair["volume"]) & pair["volume_new_value"].eq(pair["volume_new"])
              & ((pair["volume"] / 100 - pair["volume_new"]).abs() <= rounding)
              & pair["amount_old_value"].isna() & pair["amount"].isna()
              & pair["amount_new_value"].eq(pair["amount_new"]))
    return pair.loc[proven, new.columns].reset_index(drop=True), pair.loc[~proven, keys].reset_index(drop=True)


def load_corrections() -> pd.DataFrame:
    path = U0 / "panel/extended" / CORRECTIONS_FILE
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "trade_date", "field", "old_value", "new_value", "reason", "evidence"])
    return pd.read_csv(path, parse_dates=["trade_date"], float_precision="round_trip")


def snapshot_rows(through: pd.Timestamp, snapshot_through: pd.Timestamp,
                  sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """(published EOD snapshots after ``through``, TickFlow's first-day bars they could not have).

    Refused unless ENG_EOD5 is ACCEPTED now and every one of these sessions has its
    own full pass: acceptance bounds the failure rate per day only below 14%.
    """
    import u0_eod_snapshot as eod_script

    state = eod_script.acceptance_state()
    if state["state"] != "ACCEPTED":
        raise SystemExit(f"--allow-snapshot-bars refused: ENG_EOD5 is {state}")
    wanted = sessions[(sessions > through) & (sessions <= snapshot_through)]
    if not len(wanted):
        raise SystemExit("--snapshot-through adds no session")
    passed = eod_script.passing_sessions(wanted)
    unproven = [str(d.date()) for d in wanted if d not in passed]
    if unproven:
        raise SystemExit(f"no full ENG_EOD5 pass for {unproven}")
    listed = [pd.read_parquet(partition_path(Path(passed[d]["bars"]), s))[lambda bars: bars["trade_date"].eq(d)]
              for d in wanted for s in passed[d]["first_day_only_in_tickflow"]]
    return (pd.concat([align_to_tickflow(eod_script.load_published(d)[0], passed[d]["convention"])
                       for d in wanted], ignore_index=True), listed)


def boundaries(serving_before: dict[str, str], extended: pd.DataFrame,
               snapshot: pd.DataFrame | None) -> pd.DataFrame:
    """One ``SourceBoundary`` per seam where the provider of a symbol changes."""
    seams = []
    for symbol, first in extended.groupby("symbol")["trade_date"].min().items():
        before = serving_before.get(symbol)
        if before is not None and not before.startswith("tickflow"):
            seams.append(SourceBoundary(symbol, str(first.date()), before, "tickflow",
                                        "forward extension; overlap sessions agree, corrected rows are marked"))
    if snapshot is not None:
        serving_before = {**serving_before, **dict.fromkeys(extended["symbol"], "tickflow")}
        for symbol, first in snapshot.groupby("symbol")["trade_date"].min().items():
            if symbol in serving_before:
                seams.append(SourceBoundary(symbol, str(first.date()), serving_before[symbol], "tencent_eod_snapshot",
                                            "explicit --allow-snapshot-bars; ENG_EOD5 full pass"))
    return pd.DataFrame([{k: v for k, v in asdict(s).items() if k != "metrics"} for s in seams],
                        columns=["symbol", "boundary_date", "provider_before", "provider_after", "reason"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_panel(certified_path: Path, extension: pd.DataFrame, target: Path,
                corrected: pd.DataFrame | None = None, batch: int = 400) -> int:
    """Certified rows plus the extension, sorted by (symbol, date); returns the row count.

    ``corrected`` replaces volume, amount and provenance of single certified rows, whose
    ``quality_status`` then reads ``CORRECTED``. Written in batches of symbols: the certified panel does not fit in memory twice.
    """
    import polars as pl
    import pyarrow.parquet as pq

    certified = pl.scan_parquet(certified_path)
    schema = certified.collect_schema()
    added = pl.from_pandas(extension).cast(schema)
    symbols = sorted(set(certified.select(pl.col("symbol").drop_nulls().unique()).collect(engine="streaming")["symbol"])
                     | set(extension["symbol"]))
    corrected = extension.iloc[:0] if corrected is None else corrected
    replaced = [c.removesuffix("_new") for c in corrected.columns
                if c.endswith("_new") and c.removesuffix("_new") not in PRICES]
    fixes = pl.from_pandas(corrected[["symbol", "trade_date", *(f"{c}_new" for c in replaced)]]).cast(
        {"trade_date": schema["trade_date"], **{f"{c}_new": schema[c] for c in replaced}}) if len(corrected) else None
    rows = kept = fixed = 0
    writer = None
    try:
        for start in range(0, len(symbols), batch):
            names = symbols[start:start + batch]
            old = certified.filter(pl.col("symbol").is_in(names)).collect(engine="streaming")
            if fixes is not None:
                old = old.join(fixes, on=["symbol", "trade_date"], how="left")
                hit = pl.col("volume_new").is_not_null()
                fixed += old.select(hit.sum()).item()
                old = old.with_columns(pl.when(hit).then(pl.col(f"{c}_new")).otherwise(pl.col(c)).alias(c)
                                       for c in replaced).select(schema.names())
            part = pl.concat([old, added.filter(pl.col("symbol").is_in(names))]).sort(["symbol", "trade_date"])
            if part.select(pl.struct("symbol", "trade_date").is_duplicated().any()).item():
                raise SystemExit("extension overlaps the certified panel")
            table = part.to_arrow()
            writer = writer or pq.ParquetWriter(target, table.schema, compression="zstd")
            writer.write_table(table)
            rows, kept = rows + part.height, kept + old.height
    finally:
        if writer is not None:
            writer.close()
    expected = pq.ParquetFile(certified_path).metadata.num_rows
    if kept != expected:
        raise SystemExit(f"{kept} of {expected} certified rows were copied")
    if fixed != len(corrected):
        raise SystemExit(f"{fixed} of {len(corrected)} corrections found their row")
    return rows


def certified_above_shares(certified_path: Path, history: pd.DataFrame, corrected: pd.DataFrame) -> pd.DataFrame:
    """Certified rows whose volume exceeds the shares in force, corrected rows excepted."""
    import polars as pl

    # No count of a name can bound a volume below that name's smallest one.
    least = history[history["quality_status"].eq("OK") & history["total_shares"].gt(0)].groupby(
        "symbol")["total_shares"].min().rename("least").reset_index()
    rows = (pl.scan_parquet(certified_path).select("symbol", "trade_date", "volume")
            .join(pl.from_pandas(least).lazy(), on="symbol").filter(pl.col("volume") > pl.col("least"))
            .collect(engine="streaming").to_pandas())
    rows = rows[check_volume(rows, history).eq(ABOVE)]
    fixed = pd.MultiIndex.from_frame(corrected[["symbol", "trade_date"]])
    return rows[~pd.MultiIndex.from_frame(rows[["symbol", "trade_date"]]).isin(fixed)]


def gap_anchors(symbols: list[str], ends: pd.Series, instruments: pd.DataFrame,
                sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """A date from which every name must have a bar or an explanation.

    The last certified bar, or for a later listing the session before it, whether or
    not the vendor returned anything: a name without an answer is a gap, not silence.
    """
    listed = pd.to_datetime(instruments.set_index("symbol")["listing_date"], errors="coerce")
    rows = []
    for symbol in symbols:
        day = ends.get(symbol)
        if day is None and pd.notna(listed.get(symbol)):
            earlier = sessions[sessions < listed[symbol]]
            day = earlier[-1] if len(earlier) else None
        if day is not None:
            rows.append((symbol, day))
    return pd.DataFrame(rows, columns=["symbol", "trade_date"])


def cmd_assemble(args: argparse.Namespace) -> int:
    import polars as pl

    from quantagent.data.ashare.session_gaps import (
        GAP_UNEXPLAINED, classify_session_gaps, find_session_gaps, load_suspension_evidence)

    through = pd.Timestamp(args.through)
    if bool(args.snapshot_through) != args.allow_snapshot_bars:
        raise SystemExit("--allow-snapshot-bars and --snapshot-through go together")
    certified_path = U0 / "panel/daily_bars_raw.parquet"
    certified_sha = _sha256(certified_path)
    recorded = json.loads((U0 / "panel/panel_manifest.json").read_text())["panel_sha256"]
    if not certified_sha.startswith(recorded):
        raise SystemExit(f"certified panel hash {certified_sha[:16]} is not the recorded {recorded}")
    staging = staging_dir(through)
    symbols, stats = _universe(through)
    partitions = load_partitions(staging)
    partitions = partitions[partitions["symbol"].isin(symbols)]
    ledger = pd.read_csv(staging.with_name(f"{staging.name}_ledger.csv"))
    last = ledger.groupby("symbol")["retry_class"].last()
    fetched = set(partitions["symbol"])
    empty = sorted(s for s in symbols if s not in fetched and last.get(s) == RETRY_EMPTY)
    pending = sorted(set(symbols) - fetched - set(empty))
    if pending and not args.allow_partial:
        raise SystemExit(f"{len(pending)} of {len(symbols)} names not fetched yet; resume `fetch` "
                         "(or --allow-partial for a delta-only preview)")

    calendar = pd.read_parquet(U0 / "pit/trading_calendar.parquet")
    sessions = pd.DatetimeIndex(pd.to_datetime(
        calendar.loc[calendar["is_open"].astype(bool), "trade_date"])).sort_values()
    if partitions.duplicated(["symbol", "trade_date"]).any():
        raise SystemExit("duplicate (symbol, trade_date) in the staging partitions")
    if not partitions["trade_date"].between(OVERLAP_START, through).all():
        raise SystemExit("a staging partition leaves the requested window")

    certified = pl.scan_parquet(certified_path)
    recent = (certified.filter(pl.col("trade_date") >= OVERLAP_START.to_pydatetime())
              .select("symbol", "trade_date", *PRICES, "volume", "amount").collect().to_pandas())
    ends = certified.group_by("symbol").agg(
        pl.col("serving_provider").first(), pl.col("trade_date").max(), first=pl.col("trade_date").min())
    ends = ends.collect(engine="streaming").to_pandas().set_index("symbol")
    last_certified, first_certified = ends["trade_date"], ends["first"]
    ends = ends[ends.index.isin(fetched)]
    serving = ends["serving_provider"].to_dict()
    table = load_corrections()
    corrected, unproven = split_corrections(table, recent, partitions.assign(
        serving_provider="tickflow", quality_status=QUALITY_CORRECTED,
        available_at=partitions["trade_date"].dt.strftime("%Y-%m-%d ") + AVAILABLE_AT_CST))
    fix = recent[["symbol", "trade_date"]].merge(corrected, on=["symbol", "trade_date"], how="left")
    for column in ("volume", "amount"):
        recent[column] = fix[f"{column}_new"].fillna(recent[column])
    # Corrected rows up to the certified end are TickFlow rows: the provider changes there.
    kept = recent[fix["volume_new"].isna()].groupby("symbol")["trade_date"].max()
    # A name whose certified rows are all corrected keeps none of the old provider's.
    serving = {s: p for s, p in serving.items() if s in kept.index or first_certified[s] < OVERLAP_START}
    switched = corrected[~(corrected["trade_date"] <= corrected["symbol"].map(kept))]
    seam = continuity(recent[recent["symbol"].isin(fetched)],
                      partitions[["symbol", "trade_date", *PRICES, "volume", "amount"]])
    # A name halted through the whole overlap has nothing to compare. Same vendor:
    # accepted and counted. Another vendor: an unproven splice, withheld.
    unanchored = ends[~ends.index.isin(seam["symbol"])]
    foreign = unanchored[~unanchored["serving_provider"].str.startswith("tickflow")]
    broken = pd.concat([seam.loc[~seam["continuous"], ["symbol", "reason"]],
                        pd.DataFrame({"symbol": foreign.index, "reason": "no overlap with another provider"})],
                       ignore_index=True)

    last_bar = partitions["symbol"].map(ends["trade_date"])
    new = partitions[(last_bar.isna() | (partitions["trade_date"] > last_bar))
                     & ~partitions["symbol"].isin(broken["symbol"])]
    snapshot, end, later = None, through, set()
    if args.allow_snapshot_bars:
        end = pd.Timestamp(args.snapshot_through)
        snapshot, first_days = snapshot_rows(through, end, sessions)
        new = pd.concat([new, *first_days], ignore_index=True)
        # Listed after `through`: not in `symbols`, but expected from their listing date all the same.
        later = {*snapshot["symbol"], *(s for bars in first_days for s in bars["symbol"])} - set(symbols)
    history = load_history(U0)
    new = new.assign(shares_check=check_volume(new, history))
    # Every name that traded by the end of the share table needs a count from it.
    unchecked = new[new["shares_check"].eq(UNCHECKED)].groupby("symbol")["trade_date"].min()
    first_bar = first_certified.reindex(unchecked.index).fillna(unchecked)
    shares_known_to = history_end(U0)
    uncovered = sorted(unchecked.index[~(first_bar > shares_known_to)])
    good, quarantined = (part.drop(columns="shares_check") for part in split_quality(new, sessions))
    above = certified_above_shares(certified_path, history, corrected)
    above_forward = above[above["trade_date"].ge(FORWARD_START)]      # older rows are listed, not blocking
    good = good.assign(serving_provider="tickflow",
                       available_at=good["trade_date"].dt.strftime("%Y-%m-%d ") + AVAILABLE_AT_CST)
    if snapshot is not None:
        snapshot = snapshot[~snapshot["symbol"].isin(broken["symbol"])].assign(serving_provider="tencent_eod_snapshot")
        good = pd.concat([good, snapshot[good.columns]], ignore_index=True)

    window = sessions[(sessions >= FIRST_NEW_SESSION) & (sessions <= end)]
    intervals, covered = load_suspension_evidence(
        [U0 / folder for folder in HALT_SOURCES])
    delistings = _delistings()
    if good["trade_date"].max() != window[-1]:
        raise SystemExit(f"no bar at all on the last session {window[-1].date()}")
    asked = sorted(set(symbols) - set(pending) | later)
    anchor = gap_anchors(asked, last_certified, pd.read_parquet(newest_instrument_snapshot()), sessions)
    gaps = classify_session_gaps(
        find_session_gaps(pd.concat([anchor, good[["symbol", "trade_date"]]], ignore_index=True),
                          sessions[sessions <= end], start=window[0]),
        suspension_intervals=intervals, snapshot_dates=covered, delisting_dates=delistings)
    unexplained = gaps.loc[gaps["classification"].eq(GAP_UNEXPLAINED)].groupby("symbol").size()
    no_bar = sorted(set(asked) - set(anchor["symbol"]) - set(good["symbol"]))
    left = delistings[delistings.index.isin(asked) & delistings.gt(CERTIFIED_LAST) & delistings.le(end)]
    last_bars = pd.concat([anchor, good[["symbol", "trade_date"]]]).groupby("symbol")["trade_date"].max()
    if pending:
        status = "PARTIAL_PREVIEW"
    elif (len(unexplained) or no_bar or len(broken) or len(unproven) or len(above_forward)
          or uncovered):
        status = "INCOMPLETE"
    else:
        status = "COMPLETE"
    per_session = good.groupby("trade_date")["symbol"].nunique().reindex(window, fill_value=0)

    target = U0 / "panel/extended" / (f"{end.date()}" + ("_partial" if pending else ""))
    if target.exists():
        raise SystemExit(f"{target} exists; versions are immutable")
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    columns = certified.collect_schema().names()
    good = good.sort_values(["symbol", "trade_date"])[columns]
    good.to_parquet(tmp / "extension_rows.parquet", index=False)
    quarantined.to_parquet(tmp / "quarantine.parquet", index=False)
    gaps.to_parquet(tmp / "session_gaps.parquet", index=False)
    table.to_csv(tmp / CORRECTIONS_FILE, index=False)
    above.to_parquet(tmp / "certified_rows_above_total_shares.parquet", index=False)
    seam.to_parquet(tmp / "continuity.parquet", index=False)
    extended = pd.concat([switched, good[good["serving_provider"].eq("tickflow")]])
    boundaries(serving, extended, snapshot).to_parquet(
        tmp / "source_boundaries.parquet", index=False)
    panel_rows = None if pending else write_panel(certified_path, good, tmp / PANEL_FILE, corrected)
    manifest = {
        "dataset": "u0_daily_bars_raw_extended", "status": status, "panel_rows": panel_rows,
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "base_panel": str(certified_path.relative_to(U0)), "base_panel_sha256": certified_sha,
        "adjustment_method": "none", "volume_unit": "shares", "amount_unit": "CNY",
        "extension_window": [str(window[0].date()), str(window[-1].date())], "sessions": len(window),
        "universe": {**stats, "size": len(symbols), "fetched": len(fetched), "vendor_empty": empty,
                     "not_fetched": len(pending)},
        "extension_rows": int(len(good)), "extension_symbols": int(good["symbol"].nunique()),
        "continuity": {"names_checked": int(len(seam)), "overlap_rows": int(seam["overlap_sessions"].sum()),
                       "agreeing_rows": int(seam["agreeing"].sum()),
                       "halted_through_overlap": sorted(set(unanchored.index) - set(foreign.index)),
                       "withheld": broken.to_dict("records")},
        "rows_filling_certified_last_session": int(good["trade_date"].eq(CERTIFIED_LAST).sum()),
        "quarantined_rows": quarantined["quarantine_reason"].value_counts().to_dict(),
        "corrected_rows": [{"symbol": r.symbol, "trade_date": str(r.trade_date.date())} for r in corrected.itertuples()],
        "corrections_not_proven": [{"symbol": r.symbol, "trade_date": str(r.trade_date.date())}
                                   for r in unproven.itertuples()],
        "certified_rows_above_total_shares": {str(s): int(n) for s, n in above.groupby("symbol").size().items()},
        "of_these_in_the_forward_window": int(len(above_forward)),
        "total_shares_known_to": str(shares_known_to),
        "total_shares_uncovered": uncovered,                       # should be in the table: blocks COMPLETE
        "total_shares_unchecked": sorted(unchecked.index),         # these and names listed since the table ends
        "suspect_rows": int(good["quality_status"].eq(QUALITY_SUSPECT).sum()),
        "session_gaps": gaps["classification"].value_counts().to_dict(),
        "unexplained_sessions_by_name": {str(s): int(n) for s, n in unexplained.items()},
        "names_without_any_bar": no_bar,
        "delisted_in_window": [
            {"symbol": s, "delisted": str(day.date()), "last_bar": str(last_bars[s].date()) if s in last_bars else None,
             "unexplained_sessions": int(unexplained.get(s, 0))} for s, day in left.sort_index().items()],
        "available_at": f"trade date {AVAILABLE_AT_CST} CST for extension rows",
        "names_per_session": {str(d.date()): int(n) for d, n in per_session.items()},
        "snapshot_bars": args.allow_snapshot_bars,
        "holdout_note": "2026-05-19 onward is the frozen FRESH window: data validation only",
        "missing_for_research": "no adjustment factors or corporate actions after 2026-07-26",
        "files": {p.name: _sha256(p) for p in sorted(tmp.iterdir())},
    }
    write_run_manifest(tmp / "manifest.json", manifest)
    os.rename(tmp, target)
    print(json.dumps({**manifest, "names_per_session": {
        "min": int(per_session.min()), "max": int(per_session.max())}, "written": str(target)},
        indent=2, ensure_ascii=False))
    return 4 if status == "INCOMPLETE" else 0


# ---------------------------------------------------------------------------
# Execution panel
# ---------------------------------------------------------------------------
def newest_bars() -> Path:
    folders = sorted(p.parent for p in (U0 / "panel/extended").glob(f"????-??-??/{PANEL_FILE}"))
    if not folders:
        raise SystemExit("no extended panel; run `assemble`")
    return folders[-1]


def execution_sources(bars: Path) -> dict[str, Path]:
    """Every file the execution panel is made from; the dated ones are the newest on disk."""
    from build_u0_full_universe_gold import INPUT_FILES

    def last(pattern: str) -> Path:
        found = sorted(U0.glob(pattern))
        if not found:
            raise SystemExit(f"no {U0 / pattern}")
        return found[-1]

    factors = last("pit_????-??-??*/adjust_factors.parquet")            # a letter after the day: a later one of that day
    _require_every_page(factors.parent, U0 / INPUT_FILES["adjust_factors"])
    certified = ("security_master", "st_evidence_sse", "measured_turnover", "factor_errata", "delisting_notices")
    halts = [U0 / folder / "suspension_intervals.parquet" for folder in HALT_SOURCES]
    return {
        "bars": bars / PANEL_FILE, "bars_manifest": bars / "manifest.json", "bars_boundaries": bars / "source_boundaries.parquet",
        **{name: U0 / INPUT_FILES[name] for name in certified},
        "instruments": newest_instrument_snapshot(), "trading_calendar": U0 / "pit/trading_calendar.parquet",
        "certified_factors": U0 / INPUT_FILES["adjust_factors"], "adjust_factors": factors,
        "certified_corporate_actions": U0 / INPUT_FILES["corporate_actions"],
        "corporate_actions": factors.with_name("corporate_actions.parquet"),
        "st_evidence": U0 / "pit/st_pit_evidence.parquet",
        "szse_short_names": last("pit/_st_announcements/szse_name_history_*.parquet"),
        "delistings": U0 / "pit/delisting_fresh/delisting_intervals.parquet",
        **{f"halts:{path.parent.name}": path for path in halts},
        "halt_sessions": U0 / "pit/suspension_exchange/covered_sessions.parquet",
        "halt_register": U0 / "pit/suspension_exchange/suspension_manifest.json",
    }


def _require_every_page(folder: Path, certified: Path) -> None:
    """Both page reads finished, asked for the same stocks, and left out none the certified factors have."""
    asked = set()
    for name in ("adjust_factors", "corporate_actions"):
        manifest = folder / f"{name}_manifest.json"
        said = json.loads(manifest.read_text()) if manifest.exists() else {}
        if said.get("failed") != 0 or said.get("symbols_with_data", -1) + said.get("empty", 0) != said.get("universe"):
            raise SystemExit(f"{manifest} does not say that every page was read; finish `u0_pit_intervals.py factors|dividends` there")
        asked.add(said["universe"])
    ledger = folder / "adjust_factors_ledger.csv"
    empty = pd.read_csv(ledger, dtype=str).query("retry_class == 'EMPTY'")["symbol"] if ledger.exists() else []
    known = set(pd.read_parquet(folder / "adjust_factors.parquet", columns=["symbol"])["symbol"]) | set(empty)
    left_out = sorted(set(pd.read_parquet(certified, columns=["symbol"])["symbol"]) - known)
    if left_out or len(asked) != 1:
        raise SystemExit(f"{folder} was not read for the whole market: universes {sorted(asked)}, {len(left_out)} certified stocks missing {left_out[:5]}")


def stocks_since(start: pd.Timestamp, through: pd.Timestamp, instruments: pd.DataFrame) -> pd.DataFrame:
    """The security master's A shares still listed at ``start`` and every listing since, with both dates."""
    from quantagent.research.fund_forward import listing_dates

    master = pd.read_parquet(U0 / "security_master.parquet")
    symbols, _ = extension_universe(master, instruments, through)
    new = pd.DataFrame({"symbol": sorted(set(symbols) - set(master["symbol"]))}).assign(
        security_type="A_share", status="listed", board=lambda t: [identify(s).board for s in t["symbol"]])
    stocks = pd.concat([master[master["security_type"].eq("A_share")], new], ignore_index=True)
    stocks["listing_date"] = stocks["symbol"].map(listing_dates(master, instruments).set_index("symbol")["listing_date"])
    delisted = _delistings().groupby(level=0).max()
    stocks["delisting_date"] = pd.to_datetime(stocks["symbol"].map(delisted))
    return stocks[~(stocks["delisting_date"] < start)].reset_index(drop=True)


def rows_since(path, stocks: pd.DataFrame, start: pd.Timestamp, through: pd.Timestamp) -> pd.DataFrame:
    """Bars from ``LIMIT_LOOKBACK_DAYS`` before ``start`` on; for a stock halted since longer, from its last trade on.

    ``path``: the file of the bars, or a lazy frame of several files with one row per stock and session."""
    import polars as pl

    from build_u0_full_universe_gold import LIMIT_LOOKBACK_DAYS
    from quantagent.data.ashare.gold_bridge import sessions_since_listing

    bars = (path if isinstance(path, pl.LazyFrame) else pl.scan_parquet(path)).filter(pl.col("symbol").is_in(stocks["symbol"].tolist()), pl.col("trade_date") <= through.to_pydatetime())
    days = bars.select("symbol", "trade_date").collect(engine="streaming").to_pandas()
    # Counted on the whole history: the first sessions of a listing have no price limit.
    days["sessions_since_listing"] = sessions_since_listing(days, stocks)
    early = (start - pd.Timedelta(days=LIMIT_LOOKBACK_DAYS)).to_pydatetime()
    traded = pl.col("trade_date").filter((pl.col("volume") > 0) & (pl.col("trade_date") < start.to_pydatetime())).max()
    since = bars.group_by("symbol").agg(since=traded).with_columns(pl.min_horizontal(pl.col("since"), pl.lit(early)).fill_null(early))
    rows = bars.join(since, on="symbol").filter(pl.col("trade_date") >= pl.col("since")).select(
        "symbol", "trade_date", *PRICES, "volume", "amount", "serving_provider", "available_at").collect(engine="streaming").to_pandas()
    rows["available_at"] = pd.to_datetime(rows["available_at"])
    return rows.merge(days, on=["symbol", "trade_date"]).sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)


def execution_inputs(source: dict[str, Path], start: pd.Timestamp, through: pd.Timestamp, sessions: pd.DatetimeIndex):
    """(inputs of the certified builder for this window, what the join of old and new evidence did).

    Evidence of the certified build holds up to ``start``; what was read later is used after it.
    Every ST spell comes with its state, so a day outside all spells is unknown on every exchange.
    """
    import build_u0_full_universe_gold as gold
    from quantagent.data.ashare import notice_distributions, panel_states
    from quantagent.data.ashare.session_gaps import classify_session_gaps, find_session_gaps, load_suspension_evidence

    table = {name: pd.read_parquet(path) for name, path in source.items()
             if path.suffix == ".parquet" and name not in ("bars", "st_evidence_sse")}
    stocks = stocks_since(start, through, table["instruments"])
    rows = gold.fill_measured_turnover(rows_since(source["bars"], stocks, start, through), table["measured_turnover"])
    factors, moved, doubtful = forward.continue_factors(table["certified_factors"], table["adjust_factors"], start)
    # A stock whose factor page is empty: its dividends come from its own notices, or nothing is known of them.
    dividends, searched = notice_distributions.load_notice_distributions()
    dividends, searched = dividends[dividends["ex_date"] <= through], searched[~searched.index.isin(factors["symbol"])]
    pages = notice_distributions.factor_pages(dividends, searched, rows.loc[rows["volume"] > 0, ["symbol", "trade_date", "close"]])
    factors = pd.concat([factors, pages], ignore_index=True) if len(pages) else factors
    records = forward.valued_records(table["certified_corporate_actions"], table["corporate_actions"], start)
    by_hand = dividends[dividends["symbol"].isin(pages["symbol"])]
    records = pd.concat([records[~records["symbol"].isin(pages["symbol"])], by_hand[["symbol", "ex_date", "cash_dividend_per_share"]].assign(
        stock_dividend_ratio=0.0, rights_ratio=0.0)], ignore_index=True) if len(pages) else records
    halts, covered = load_suspension_evidence([U0 / folder for folder in HALT_SOURCES])
    gaps = classify_session_gaps(find_session_gaps(rows, sessions[sessions <= through]),
                                 suspension_intervals=halts, snapshot_dates=covered)
    delisted = stocks.set_index("symbol")["delisting_date"]
    gaps = gaps[~(gaps["trade_date"] > gaps["symbol"].map(delisted))]
    st = pd.concat([gold.accepted_shanghai_evidence(source["st_evidence_sse"]), table["st_evidence"]], ignore_index=True)
    errata = pd.read_csv(source["factor_errata"])
    inputs = gold.Inputs(
        panel=rows, master=stocks, start=str(start.date()), end=str(through.date()), factors=factors,
        corporate_actions=records,
        session_gaps=gaps, suspension=halts,
        st=panel_states.st_spells(st.iloc[:0].rename(columns={"start_date": "effective_start", "end_date": "effective_end"}), st),
        st_complete=frozenset(),
        delisting_periods=panel_states.delisting_periods(
            table["szse_short_names"], source["delisting_notices"], delisted.dropna(), rows[rows["volume"] > 0]),
        limit_exceptions=panel_states.LIMIT_EXCEPTIONS, limits_inside_band=("BSE",),
        unknown_reference=pd.DataFrame({"symbol": errata["symbol"], "trade_date": pd.to_datetime(errata["ex_date"])}),
        notes={"halts_read_for": f"{len(covered)} sessions to {max(covered, default=pd.NaT).date()}",
               "factor_level_rescaled": {str(s): float(v) for s, v in moved.items()}, "factors_not_joined": doubtful.sort_index().to_dict(),
               "distributions_from_notices": {
                   "table": notice_distributions.TABLE.name, "table_sha256": _sha256(notice_distributions.TABLE),
                   "searched_at": {s: searched[s] for s in sorted(set(pages["symbol"]))},
                   "ex_days": {str(s): [str(d.date()) for d in days if start < d <= through] for s, days in by_hand.groupby("symbol")["ex_date"]}}})
    known = forward.known_until(table["certified_factors"], table["adjust_factors"])
    known[known.index.isin(doubtful.index)] = start
    # Known from its notices means known to the day of the last search, whatever an empty vendor page says.
    by_notices = notice_distributions.searched_until(searched[searched.index.isin(pages["symbol"])])
    return inputs, pd.concat([known.drop(by_notices.index, errors="ignore"), by_notices])


def one_vendor_seams(panel: pd.DataFrame) -> pd.DataFrame:
    """The seams inside one vendor's history: certified rows of TickFlow came from two fetch runs."""
    rows = panel[["symbol", "trade_date", "serving_provider"]]
    before = rows.groupby("symbol")["serving_provider"].shift()
    seam = rows[before.notna() & before.ne(rows["serving_provider"])].assign(provider_before=before)
    seam = seam[seam["provider_before"].str.startswith("tickflow") & seam["serving_provider"].str.startswith("tickflow")]
    return pd.DataFrame({"symbol": seam["symbol"], "boundary_date": seam["trade_date"].dt.strftime("%Y-%m-%d"),
                         "provider_before": seam["provider_before"], "provider_after": seam["serving_provider"],
                         "reason": "same vendor, another fetch run"})


def cmd_execution(args: argparse.Namespace) -> int:
    import build_u0_full_universe_gold as gold
    import u0_eod_snapshot as eod_script
    from quantagent.data.ashare import delisting_outcomes, execution_panel

    outcomes, outcomes_sha256 = delisting_outcomes.load_delisting_outcomes(), _sha256(delisting_outcomes.TABLE)
    bars = U0 / "panel/extended" / args.bars if args.bars else newest_bars()
    start, last = pd.Timestamp(args.start), pd.Timestamp(bars.name)
    through = pd.Timestamp(args.through) if args.through else last
    if through > last or start > through:
        raise SystemExit(f"{bars} holds sessions to {last.date()} only")
    if (start, through) != (CERTIFIED_LAST, last) and not args.out:
        raise SystemExit("another window than the forward one is a check: say with --out where it goes")
    source = execution_sources(bars)
    hashes = {name: _sha256(path) for name, path in source.items()}
    if hashes["bars"] != json.loads(source["bars_manifest"].read_text())["files"][PANEL_FILE]:
        raise SystemExit(f"{source['bars']} is not the file its manifest describes")
    calendar = pd.read_parquet(source["trading_calendar"])
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar["is_open"].astype(bool), "trade_date"])).sort_values()
    inputs, known = execution_inputs(source, start, through, sessions)
    boundaries = pd.concat([pd.read_parquet(source["bars_boundaries"]), one_vendor_seams(inputs.panel)], ignore_index=True)
    columns = [*gold.EXECUTION_INPUT_COLUMNS, "available_at"]
    traded = pd.concat([gold.masked_block(block, inputs)[columns] for block in gold.symbol_blocks(inputs.panel)], ignore_index=True)
    panel, stats = gold.execution_frame(traded, inputs, source_boundaries=boundaries)
    panel = forward.exclude_unknown_adjustment(panel, known)

    window = sessions[(sessions >= start) & (sessions <= through)]
    since = sessions[(sessions <= through)][-len(window) - 1:]                # one session more, to know which one is the first after a delisting
    expected = forward.expected_rows(inputs.master, since)
    delisted = inputs.master.set_index("symbol")["delisting_date"]
    missing = forward.missing_evidence(panel, expected[expected["trade_date"] >= start], delisted, known, inputs.corporate_actions)
    undated = sorted(inputs.master.loc[inputs.master["listing_date"].isna(), "symbol"])
    checked, differences = {}, []
    captured = eod_script.published_sessions()
    for previous, day in zip(window, window[1:]):
        if day in captured:
            evidence, origin = eod_script.load_published(day)[1], f"capture {eod_script.published_hash(day)}"
        else:
            evidence, origin = eod_script.closing_instrument_list(day, sessions)
            if evidence is None:
                continue
            evidence = evidence.rename(columns={"vendor_limit_up": "limit_up", "vendor_limit_down": "limit_down"})
        counts, found = forward.against_exchange(panel, evidence, day, previous)
        checked[str(day.date())] = {"origin": origin, **counts}
        differences.append(found)
    differences = (pd.concat(differences, ignore_index=True) if differences
                   else pd.DataFrame(columns=["symbol", "trade_date", "check", "ours", "published"]))
    changed = [name for name, path in source.items() if _sha256(path) != hashes[name]]
    if changed:
        raise SystemExit(f"{changed} changed while the panel was built; run again")

    delisted_now = delisted[delisted.between(start, through)]
    if other := delisting_outcomes.against_register(outcomes[outcomes["symbol"].isin(delisted_now.index)], delisted_now)["other_day"]:
        raise SystemExit(f"{delisting_outcomes.TABLE.name} and the register give different delisting days: {other}")
    bars_status = json.loads(source["bars_manifest"].read_text())["status"]
    # Every difference from what was published counts as a gap, however small; a session nobody could compare is only listed.
    gaps = forward.gaps(missing, differences, {"bars_status": bars_status, "without_listing_date": undated})
    status = "INCOMPLETE" if gaps else "COMPLETE"
    if args.out:
        target = Path(args.out)
    else:
        target = bars / f"execution_v{1 + max((int(p.name.removeprefix('execution_v')) for p in bars.glob('execution_v*')), default=0)}"
    if target.exists():
        raise SystemExit(f"{target} exists; versions are immutable")
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    panel.to_parquet(tmp / forward.PANEL_FILE, index=False)
    missing.to_parquet(tmp / forward.MISSING_FILE, index=False)
    differences.to_parquet(tmp / forward.DIFFERENCES_FILE, index=False)
    boundaries.to_parquet(tmp / "source_boundaries.parquet", index=False)
    manifest = {
        "dataset": forward.DATASET, "status": status, "gaps": {kind: len(names) for kind, names in gaps.items()}, "schema": execution_panel.EXECUTION_PANEL_SCHEMA,
        "content_hash": gold._frame_hash(panel), "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_commit": gold._source_commit(), "window": [str(start.date()), str(through.date())], "sessions": len(window),
        "holdout_note": "2026-05-19 onward is the frozen FRESH window: no study may open this file",
        "columns": list(panel.columns), "adjustment_method": "none",
        "inputs": {name: {"path": str(path.relative_to(U0)), "sha256": hashes[name]} for name, path in source.items()},
        "bars_status": bars_status, **inputs.notes,
        "missing": {str(what): _by_name(rows) for what, rows in missing.groupby("what")}, "without_listing_date": undated,
        "large_steps_without_record": [
            {"symbol": r.symbol, "ex_day": str(r.trade_date.date()), "step": round(float(r.step), 6)}
            for r in forward.large_steps_without_record(forward.factor_steps(panel)).itertuples()],
        "against_published": checked, "not_compared": [str(day.date()) for day in window if str(day.date()) not in checked],
        "published_differences": {str(check): _by_name(rows) for check, rows in differences.groupby("check")},
        "delisted_in_window": {s: str(d.date()) for s, d in delisted_now.sort_index().items()},
        # The panel closes a delisted position at zero, as the certified one does; this says what a share was really worth.
        "written_off": {"table": delisting_outcomes.TABLE.name, "table_sha256": outcomes_sha256, "by_name": delisting_outcomes.exit_values(
            outcomes, panel[panel["delisting_writeoff"]], panel.loc[~panel["delisting_writeoff"], ["symbol", "trade_date", "close"]])},
        "available_at": "trade date 15:00 CST for certified and gap rows, 16:30 for later bars",
        **{k: v for k, v in stats.items() if k not in ("schema", "symbols", "rows")}, "rows": len(panel), "symbols": int(panel["symbol"].nunique()),
        "files": {p.name: _sha256(p) for p in sorted(tmp.iterdir())},
    }
    write_run_manifest(tmp / forward.MANIFEST_FILE, manifest)
    try:
        os.rename(tmp, target)
    except OSError:
        shutil.rmtree(tmp)
        raise SystemExit(f"{target} was written by another build meanwhile; run again") from None
    print(json.dumps({**{k: v for k, v in manifest.items() if k not in ("inputs", "columns", "flag_policy")}, "written": str(target)},
                     indent=1, ensure_ascii=False, default=str))
    return 4 if status == "INCOMPLETE" else 0


def _by_name(rows: pd.DataFrame, most: int = 80) -> dict:
    """Rows and names of one kind; each name with its first and last session where they are few."""
    span = rows.groupby("symbol")["trade_date"].agg(["min", "max", "size"])
    named = {} if len(span) > most else {
        "by_name": {str(s): [str(r["min"].date()), str(r["max"].date()), int(r["size"])] for s, r in span.iterrows()}}
    return {"rows": len(rows), "names": len(span), "first": str(rows["trade_date"].min().date()),
            "last": str(rows["trade_date"].max().date()), **named}


def _delistings() -> pd.Series:
    """Dated delistings: the July master, overridden by the daily refreshed registers."""
    master = pd.read_parquet(U0 / "security_master.parquet", columns=["symbol", "delisting_date"])
    dates = pd.to_datetime(master.set_index("symbol")["delisting_date"], errors="coerce").dropna()
    path = U0 / "pit/delisting_fresh/delisting_intervals.parquet"
    if path.exists():
        fresh = pd.read_parquet(path)
        fresh = pd.to_datetime(fresh.set_index("symbol")["effective_start"], errors="coerce").dropna()
        dates = pd.concat([dates[~dates.index.isin(fresh.index)], fresh])
    return dates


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
    assemble = sub.add_parser("assemble")
    assemble.add_argument("--through", required=True)
    assemble.add_argument("--allow-partial", action="store_true", help="delta-only preview; never a full panel")
    assemble.add_argument("--allow-snapshot-bars", action="store_true",
                          help="append Tencent EOD snapshots after --through (default off; needs ENG_EOD5 ACCEPTED)")
    assemble.add_argument("--snapshot-through", default=None)
    assemble.set_defaults(func=cmd_assemble)
    execution = sub.add_parser("execution")
    execution.add_argument("--bars", default=None, help="folder of panel/extended (default: the newest)")
    execution.add_argument("--start", default=str(CERTIFIED_LAST.date()),
                           help="first session; certified factors and dividends hold up to it (earlier: a check against the certified panel)")
    execution.add_argument("--through", default=None, help="last session (default: that of the bars; earlier: a check)")
    execution.add_argument("--out", default=None, help="new folder of a check run")
    execution.set_defaults(func=cmd_execution)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
