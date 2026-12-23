#!/usr/bin/env python3
"""Acquire Shenwan's dated industry history and publish point-in-time level-1 intervals.

Writes ``<out>/industry_sw.parquet``, a DataManifest and the raw vendor workbooks. The vendor
serves one full file, so rows included or usable after ``--end`` are dropped after download.

  AI_quant_venv/bin/python3 scripts/u0_industry_sw.py --allow-network \\
      --end 2025-08-29 --out runtime/data/u0/pit/industry_sw --master runtime/data/u0/security_master.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.backtest.quarantine import check_window, violation_message  # noqa: E402
from quantagent.data.ashare.http import RETRY_OK, HttpClient  # noqa: E402
from quantagent.data.ashare.industry_sw import (  # noqa: E402
    ASSUMED_LAG, BASE_URL, COLUMNS, FILES, MAX_FILE_BYTES, build_intervals, download, parse_history,
    parse_level1)
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402

VENDOR_ROWS = 12_944        # of the 2026-12 vintage; the vendor's change list only grows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--end", required=True, help="last inclusion/usable date to keep")
    parser.add_argument("--master", required=True, type=Path, help="security master (code -> symbol)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", type=Path, help="rebuild from the _raw directory of a published vintage, no network")
    parser.add_argument("--assumed-lag-days", type=int, default=ASSUMED_LAG.days,
                        help="sensitivity runs only; the registered rule is 31")
    args = parser.parse_args()
    if not args.allow_network and args.raw is None:
        parser.error("refusing to touch the network without --allow-network (or --raw)")
    hit = check_window("1990-01-01", args.end)
    if hit is not None:
        parser.error(violation_message("1990-01-01", args.end, hit))
    if args.out.exists():
        parser.error(f"{args.out} exists; publish a new vintage to a new directory")
    end = pd.Timestamp(args.end)
    if args.raw is not None:
        stored = json.loads((args.raw.parent / "manifest.json").read_text())
        fetched = stored["extra"].get("retrieved_at", stored["fetch_time"])   # a rebuild keeps the original
        raw = {name: ((args.raw / file).read_bytes(), fetched) for name, file in FILES.items()}
        altered = [FILES[n] for n, (content, _) in raw.items()
                   if hashlib.sha256(content).hexdigest() != stored["extra"]["raw_sha256"][FILES[n]]]
        if altered:
            parser.error(f"stored workbooks differ from their manifest: {altered}")
    else:
        # Some of the vendor's servers present an incomplete TLS chain; retry, never skip verification.
        client = HttpClient(timeout=60, max_attempts=8, follow_redirects=False, max_bytes=MAX_FILE_BYTES)
        raw = {name: download(client, name) for name in FILES}

    history = parse_history(raw["history"][0])
    if args.raw is None and len(history) < VENDOR_ROWS:
        parser.error(f"the vendor served {len(history)} rows, fewer than the {VENDOR_ROWS} it had before; "
                     "nothing written")
    kept = history[history["inclusion"].dt.normalize() <= end]
    symbol = pd.read_parquet(args.master, columns=["symbol"])["symbol"].astype(str)
    lookup = dict(zip(symbol.str[:6], symbol))
    kept = kept.assign(symbol=kept["code"].map(lookup))
    unmatched = sorted(kept.loc[kept["symbol"].isna(), "code"].unique())
    table = build_intervals(kept.dropna(subset=["symbol"]),
                            {s: parse_level1(raw[s][0]) for s in ("SW2014", "SW2021")},
                            pd.Timedelta(days=args.assumed_lag_days))
    table = table[table["start_date"] <= end].reset_index(drop=True)
    # An interval closed by a row usable after --end was still open at --end.
    table["end_date"] = table["end_date"].where(table["end_date"] <= end)
    table["source"], table["source_endpoint"] = "swsresearch", BASE_URL + FILES["history"]
    table["retrieved_at"], table["quality_status"] = raw["history"][1], RETRY_OK

    (args.out / "_raw").mkdir(parents=True)
    for name, (content, _) in raw.items():
        (args.out / "_raw" / FILES[name]).write_bytes(content)
    target = args.out / "industry_sw.parquet"
    partial = target.with_suffix(".partial")
    table[COLUMNS].to_parquet(partial, index=False)
    partial.replace(target)
    manifest = build_manifest_for_frame(
        dataset_name="industry_sw", vendor="swsresearch", frame=table, output_paths=[target],
        start_date=str(table["start_date"].min().date()), end_date=args.end,
        symbols=sorted(table["symbol"].unique()),
        extra={"file_sha256": hash_file(target), "retrieved_at": raw["history"][1],
               "raw_sha256": {FILES[n]: hashlib.sha256(c).hexdigest() for n, (c, _) in raw.items()},
               "vendor_rows": len(history), "vendor_rows_kept": len(kept),
               "codes_not_in_master": unmatched, "assumed_lag_days": args.assumed_lag_days,
               "availability_basis": table["availability_basis"].value_counts().to_dict(),
               "rules": "docs/research/preregistrations/ENG_RISK33_preregistration.md#A3",
               "vintage_note": "current vendor vintage; an old row corrected later is not detectable"})
    manifest.write(args.out / "manifest.json")
    print(f"wrote {len(table)} intervals, {table['symbol'].nunique()} symbols -> {target}; "
          f"{len(unmatched)} vendor codes not in the master")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
