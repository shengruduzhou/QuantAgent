"""Compute the Alpha101 + GTJA-191 price-volume families on the certified panel.

The input is the ``scoring_panel.parquet`` of a certified panel (r33 and later): every
A-share row traded that day, adjusted prices, and average price and volume on the same scale.
``dataset.parquet`` is refused: it lacks the rows that were sealed at limit-up a day
later, so a rank computed on it already knows a little of tomorrow, and its average
price and volume are on the traded scale beside adjusted prices (ENG_PANEL33).

Two things this script must not do, both of which are measured repository
defects rather than hypotheticals
-------------------------------------------------------------------------
1. **Never batch by symbol.** Alpha101 is full of cross-sectional `rank`
   operators. Computing it on a symbol subset makes every rank a rank within
   that subset. That is not a subtle degradation: it silently corrupted 22
   alpha columns across an entire sleeve when a `--batch-symbols 300` flag was
   introduced, and the columns looked completely normal afterwards.

2. **Never truncate per-symbol history.** The longest look-back among these
   families is 250 sessions. Computing on a window shorter than that produces
   different numbers with no error: measured at 145d against 390d of warmup,
   58 of 101 alphas differed by more than 1e-9 and alpha072 differed by 396.8.

Both constraints point the same way: whole panel, whole history. What can be split
is the list of factors: Alpha101 is computed some factors at a time and the parts are
joined on disk, row group by row group.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantagent.factors.alpha101 import compute_alpha101  # noqa: E402
from quantagent.factors.gtja191 import compute_gtja191_factors, gtja191_names  # noqa: E402
from quantagent.factors.vwap import ADJUSTED_VOLUME, ADJUSTED_VWAP  # noqa: E402

BASE_COLUMNS = ["symbol", "trade_date", "open", "high", "low", "close", "volume", "amount",
                ADJUSTED_VWAP, ADJUSTED_VOLUME]
FAMILIES = {
    "alpha101": (compute_alpha101, tuple(f"alpha{i:03d}" for i in range(1, 102))),
    "gtja191": (compute_gtja191_factors, gtja191_names()),
}
#: Factors computed at once. GTJA computes all of its factors whatever is asked for.
FACTORS_AT_ONCE = {"alpha101": 26, "gtja191": 1000}
#: Factors that read the average price or the volume: under the same names they differ from
#: the files of ``gold/full_universe``, where neither was adjusted. A corrected factor is a new one.
READS_AVERAGE_PRICE = {
    "alpha101": tuple(f"alpha{i:03d}" for i in (
        5, 11, 25, 27, 32, 36, 41, 42, 47, 50, 57, 61, 62, 64, 65, 66, 70, 71, 72, 73, 74, 75, 77, 78,
        81, 83, 84, 86, 94, 96, 98)),
    "gtja191": ("gtja008", "gtja012", "gtja013", "gtja016", "gtja036"),
}
#: Volume does not change the values of alpha094, but decides where it is missing.
READS_VOLUME = {
    "alpha101": tuple(f"alpha{i:03d}" for i in (
        2, 3, 6, 7, 11, 12, 13, 14, 15, 16, 17, 21, 22, 25, 26, 27, 28, 29, 30, 31, 35, 36, 39, 40, 43, 44, 45, 47,
        50, 52, 55, 60, 61, 62, 64, 65, 68, 70, 71, 72, 74, 75, 77, 78, 81, 83, 85, 86, 88, 92, 94, 95, 96, 98,
        99)),
    "gtja191": tuple(f"gtja{i:03d}" for i in (
        1, 5, 9, 11, 16, 25, 29, 32, 36, 40, 42, 60, 62, 97, 100, 102, 111, 150, 168, 191)),
}
ROW_GROUP = 1 << 20


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _load_panel(path: Path, symbol_limit: int | None) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=BASE_COLUMNS)
    if symbol_limit is not None:
        # A SCALE probe, not a production build. Whole histories of a few names,
        # never a date slice: truncating history changes the numbers silently,
        # and the resulting cross-section is explicitly not comparable to the
        # full-panel run.
        keep = sorted(frame["symbol"].unique())[:symbol_limit]
        frame = frame[frame["symbol"].isin(keep)]
    frame = frame.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    return frame


def write_family(panel: pd.DataFrame, family: str, path: Path) -> dict:
    """Compute one family some factors at a time and write one file, in the row order of ``panel``.

    ``path`` appears only when it is complete, and an existing file is refused.
    """
    if path.exists():
        raise SystemExit(f"{path} exists already; a new version goes into a new folder")
    compute, names = FAMILIES[family]
    size = FACTORS_AT_ONCE[family]
    parts, share, unfinished = [], {}, path.with_suffix(".unfinished")
    try:
        for i in range(0, len(names), size):
            out = compute(panel, names=list(names[i:i + size]), wide=True)
            # Row alignment is an invariant, not a hope: a mismatch would silently
            # pair a factor with the wrong bar.
            if not (out["symbol"].equals(panel["symbol"]) and out["trade_date"].equals(panel["trade_date"])):
                raise RuntimeError(f"{family}: rows diverged from the input panel")
            share.update(out[list(names[i:i + size])].notna().mean().to_dict())
            parts.append(path.with_suffix(f".part{len(parts)}"))
            (out if i == 0 else out.drop(columns=["trade_date", "symbol"])).to_parquet(
                parts[-1], index=False, row_group_size=ROW_GROUP)
            del out
            gc.collect()
        files = [pq.ParquetFile(p) for p in parts]
        schema = pa.schema([f for file in files for f in file.schema_arrow])
        with pq.ParquetWriter(unfinished, schema) as writer:
            for group in range(files[0].num_row_groups):
                columns = [c for file in files for c in file.read_row_group(group).columns]
                writer.write_table(pa.table(columns, schema=schema))
        os.link(unfinished, path)  # like a rename, but it never replaces a file
    finally:
        for part in (*parts, unfinished):
            part.unlink(missing_ok=True)
    weakest = sorted(share, key=share.get)
    return {
        "factor_count": len(names),
        "finite_rate": round(sum(share.values()) / len(share), 6),
        "all_nan_columns": [c for c in names if share[c] == 0.0],
        "weakest": {c: round(share[c], 6) for c in weakest[:5]},
        "reads_average_price": list(READS_AVERAGE_PRICE[family]),
        "reads_volume": list(READS_VOLUME[family]),
        "corrected_factors": "average price and volume are on the scale of the adjusted prices: the factors that "
                             "read them differ from the files E1_ECON_C32 used, every reading of them is a new trial, "
                             "and no old reading or verdict is carried over",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="the scoring_panel.parquet of a certified panel")
    parser.add_argument(
        "--symbol-limit", type=int, default=None,
        help="SCALE PROBE ONLY. Whole histories of the first N symbols. Cross-sectional "
             "ranks are then ranks within that subset, so the output is not a "
             "production artifact and is written with a _probe suffix.",
    )
    parser.add_argument("--families", default="alpha101,gtja191")
    args = parser.parse_args()

    if not args.panel.exists():
        print(f"BLOCKED_BY_DATA: panel not found at {args.panel}", file=sys.stderr)
        return 2
    if missing := {ADJUSTED_VWAP, ADJUSTED_VOLUME} - set(pq.ParquetFile(args.panel).schema_arrow.names):
        print(f"{args.panel} has no {sorted(missing)}: give the scoring_panel.parquet of r33 or later", file=sys.stderr)
        return 2
    probe = args.symbol_limit is not None
    suffix = "_probe" if probe else ""
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    if unknown := sorted(set(families) - set(FAMILIES)):
        print(f"unknown families {unknown}", file=sys.stderr)
        return 2
    # Beside the panel and nowhere else; what is there already stays.
    paths = {family: args.panel.parent / f"factors_{family}{suffix}.parquet" for family in families}
    report_path = args.panel.parent / f"price_factor_build_report{suffix}.json"
    if there := [str(p) for p in (*paths.values(), report_path) if p.exists()]:
        print(f"{there} exist already; a new version goes into a new folder", file=sys.stderr)
        return 2

    t0 = time.time()
    panel = _load_panel(args.panel, args.symbol_limit)
    load_s = time.time() - t0
    rows = len(panel)
    symbols = panel["symbol"].nunique()
    print(
        f"[load] rows={rows:,} symbols={symbols:,} "
        f"span={panel['trade_date'].min().date()}..{panel['trade_date'].max().date()} "
        f"{load_s:.1f}s peak_rss={_peak_rss_gb():.2f}GB",
        flush=True,
    )

    report: dict = {
        "panel": str(args.panel),
        "rows": int(rows),
        "symbols": int(symbols),
        "probe": probe,
        "families": {},
    }

    for family in families:
        t = time.time()
        path = paths[family]
        stats = write_family(panel, family, path)
        wall = time.time() - t
        stats.update(
            {"wall_seconds": round(wall, 1),
             "peak_rss_gb": round(_peak_rss_gb(), 2),
             "output": str(path), "output_mb": round(path.stat().st_size / (1024 * 1024), 1)}
        )
        report["families"][family] = stats
        print(f"[{family}] {json.dumps(stats, ensure_ascii=False)}", flush=True)

    report["total_wall_seconds"] = round(time.time() - t0, 1)
    report["peak_rss_gb"] = round(_peak_rss_gb(), 2)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {report_path} total={report['total_wall_seconds']}s "
          f"peak_rss={report['peak_rss_gb']}GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
