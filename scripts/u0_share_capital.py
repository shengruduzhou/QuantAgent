#!/usr/bin/env python3
"""Acquire the dated A-share share-capital history (point-in-time market cap input).

Writes ``<out>/share_capital.parquet`` + a DataManifest. Requests are bounded by
``--end`` so that no record effective inside a quarantined window is fetched. A published
vintage is referenced by its hash, so an existing ``--out`` is refused, never overwritten.

  AI_quant_venv/bin/python3 scripts/u0_share_capital.py --allow-network \\
      --end 2025-08-29 --out runtime/data/u0/pit/share_capital
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from quantagent.backtest.quarantine import check_window, violation_message  # noqa: E402
from quantagent.data.ashare.datacenter import MAX_PAGE_BYTES  # noqa: E402
from quantagent.data.ashare.http import HttpClient  # noqa: E402
from quantagent.data.ashare.share_capital import fetch_window  # noqa: E402
from quantagent.data.manifest import build_manifest_for_frame, hash_file  # noqa: E402

FIRST_DATE = "1984-01-01"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--end", required=True, help="last effective date to request")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not args.allow_network:
        parser.error("refusing to touch the network without --allow-network")
    hit = check_window(FIRST_DATE, args.end)
    if hit is not None:
        parser.error(violation_message(FIRST_DATE, args.end, hit))
    if args.out.exists():
        parser.error(f"{args.out} exists; publish a new vintage to a new directory")
    end = pd.Timestamp(args.end)
    years = range(2000, end.year + 1)
    windows = [(FIRST_DATE, "1999-12-31")] + [
        (f"{y}-01-01", min(pd.Timestamp(f"{y}-12-31"), end).strftime("%Y-%m-%d")) for y in years]
    client = HttpClient(timeout=30, max_attempts=4, follow_redirects=False, max_bytes=MAX_PAGE_BYTES)
    parts = []
    for start, stop in windows:
        part = fetch_window(client, start, stop)
        parts.append(part)
        print(f"{start}..{stop}: {len(part)} rows", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    # A record disclosed after --end was not public by then either.
    frame = frame[~(frame["notice_date"] > end)].reset_index(drop=True)
    args.out.mkdir(parents=True)
    target = args.out / "share_capital.parquet"
    partial = target.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    partial.replace(target)
    manifest = build_manifest_for_frame(
        dataset_name="share_capital", vendor="eastmoney", frame=frame, output_paths=[target],
        start_date=str(frame["effective_date"].min().date()), end_date=args.end,
        symbols=sorted(frame["symbol"].unique()),
        extra={"file_sha256": hash_file(target),
               "unusable_rows": int((frame["quality_status"] != "OK").sum()),
               "vintage_note": "current vendor vintage; later corrections of old rows are not dated"})
    manifest.write(args.out / "manifest.json")
    print(f"wrote {len(frame)} rows, {frame['symbol'].nunique()} symbols -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
