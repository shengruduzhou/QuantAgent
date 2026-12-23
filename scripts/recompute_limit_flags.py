#!/usr/bin/env python3
"""Recompute the limit flags of the FRESH window under today's rules (dry run by default).

Every stored ``is_limit_up`` / ``is_limit_down`` since the FRESH start is derived
again from the raw close, the previous bar, the row's own ``is_st`` and the dated
board rules, with the limit price rounded half-up. Each difference is reported
with its cause:

``rounding``   the old code rounded the limit price half-to-even
``band``       the stored flag fits another band than the one in force (a 5%
               main-board ST band after 2026-07-06, or an ST state corrected later)
``reference``  neither explains the stored flag

A row is kept as stored, and listed, if its close lies outside the band (the first
day of a delisting period has no limit; an ex-rights day needs an adjusted
reference) or if an unexplained hole precedes it.

  recompute_limit_flags.py --report-dir D                        report only
  recompute_limit_flags.py --report-dir D --apply rounding,band  and write the panel

Applying changes what the blinded books may trade. It also writes
``limit_rule.json`` beside the panel, from which every writer of the window takes
its rounding rule. The file says "pending" while the panel is replaced: after an
interruption every writer refuses until the apply has been run again, with a new
report folder: the first one holds the only record of the flags it replaced.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import backfill_fresh_trailing_symbols as bf  # noqa: E402
import catchup_panel_chunked as cu  # noqa: E402
import repair_panel_holes as rh  # noqa: E402
from quantagent.data.ashare.panel_version import read_from, sha256_file, write_version  # noqa: E402
from quantagent.data.ashare.session_gaps import GAP_UNEXPLAINED  # noqa: E402
from quantagent.market_rules.ashare import half_up_cents, limit_price_cents  # noqa: E402
from quantagent.quant_math.ashare import board_price_limit_vector  # noqa: E402

FLAGS = ("is_limit_up", "is_limit_down")
CAUSES = ("rounding", "band", "reference")
BANDS = (0.05, 0.10, 0.20, 0.30)
EXIT_LOCKED = 73


def _write_marker(marker: Path, record: dict) -> None:
    tmp = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
    with open(tmp, "w") as handle:
        json.dump(record, handle, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, marker)


def _legacy(prev_close: pd.Series, close: pd.Series, ratio) -> tuple[pd.Series, pd.Series]:
    up, down = (prev_close * (1.0 + ratio)).round(2), (prev_close * (1.0 - ratio)).round(2)
    return close.round(2) >= up - 0.005, close.round(2) <= down + 0.005


def differences(panel: pd.DataFrame, holes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """(changes, kept rows, rows checked). ``panel`` reaches back before the window."""
    rows = panel.sort_values(["symbol", "trade_date"]).copy()
    by_symbol = rows.groupby("symbol")
    rows["prev_close"], rows["prev_date"] = by_symbol["close"].shift(1), by_symbol["trade_date"].shift(1)
    rows = rows[(rows["trade_date"] >= cu.COHORT_START) & rows["prev_close"].notna()
                & (rows["volume"] > 0)].reset_index(drop=True)
    rows["band"] = board_price_limit_vector(rows["symbol"], rows["is_st"].astype(bool),
                                            trade_dates=rows["trade_date"])
    up, down = limit_price_cents(rows["prev_close"], rows["band"])
    close = half_up_cents(rows["close"])
    rows["limit_up_price"], rows["limit_down_price"] = up / 100.0, down / 100.0
    new = {"is_limit_up": close == up, "is_limit_down": close == down}
    outside = (close > up) | (close < down)

    last_hole = pd.merge_asof(
        rows[["symbol", "trade_date"]].reset_index().sort_values("trade_date"),
        holes[["symbol", "trade_date"]].assign(hole=holes["trade_date"]).sort_values("trade_date"),
        on="trade_date", by="symbol").set_index("index")["hole"].reindex(rows.index)
    after_hole = (last_hole > rows["prev_date"]).to_numpy()
    rows["kept"] = np.where(after_hole, "after_unexplained_hole", np.where(outside, "outside_band", ""))

    stored = {flag: (rows[flag].astype(float) > 0).to_numpy() for flag in FLAGS}
    fits = {}
    for band in ("own", *BANDS):
        fitted = _legacy(rows["prev_close"], rows["close"], rows["band"] if band == "own" else band)
        fits[band] = np.logical_and(*(f.to_numpy() == stored[c] for f, c in zip(fitted, FLAGS)))
    other_band = np.logical_or.reduce([fits[b] for b in BANDS])
    rows["cause"] = np.where(fits["own"], "rounding", np.where(other_band, "band", "reference"))
    # the band the old code must have used (several may fit; the narrowest is shown)
    rows["stored_band"] = np.where(fits["own"], rows["band"], np.select(
        [fits[b] for b in BANDS], BANDS, default=np.nan))
    parts = [rows.assign(column=flag, before=stored[flag].astype(float), after=new[flag].astype(float))
             [stored[flag] != new[flag]] for flag in FLAGS]
    moved = pd.concat(parts, ignore_index=True).sort_values(["trade_date", "symbol", "column"])
    columns = ["symbol", "trade_date", "column", "before", "after", "cause", "close", "prev_close",
               "prev_date", "band", "stored_band", "limit_up_price", "limit_down_price", "is_st",
               "is_st_provenance", "source", "kept"]
    kept = pd.concat([rows[rows["kept"] != ""].assign(column="", before=np.nan, after=np.nan)])
    return (moved.loc[moved["kept"] == "", columns[:-1]].reset_index(drop=True),
            kept[["symbol", "trade_date", "kept", *FLAGS, *columns[6:-1]]].reset_index(drop=True),
            len(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=None, help="read runtime/ from this checkout")
    ap.add_argument("--panel", default=None, help="another panel version (dry run only)")
    ap.add_argument("--extra-halt-dir", action="append", default=[])
    ap.add_argument("--delisting-table", action="append", default=[])
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--apply", default=None, metavar="CAUSES",
                    help=f"write the live panel for these causes, of {','.join(CAUSES)}")
    args = ap.parse_args()
    causes = args.apply.split(",") if args.apply else []
    if set(causes) - set(CAUSES) or (causes and (args.panel or "rounding" not in causes)):
        ap.error(f"--apply takes causes of {CAUSES} including rounding, and only the live panel")
    out = Path(args.report_dir)
    if causes and (out / "changes.csv").exists():
        ap.error(f"{out} holds the report of an earlier run, the only record of the flags it replaced; "
                 "give an --apply its own folder")
    if args.repo_root:
        bf.rebind_repo(Path(args.repo_root))
    cu.DELISTINGS = [*cu.DELISTINGS, *map(Path, args.delisting_table)]
    path = Path(args.panel) if args.panel else cu.PANEL
    # the supervisor's lock keeps the chain and the coverage guard out, the staging
    # lock the 16:30 top-up; both are released when the process ends
    locks = [cu.try_lock(cu.SUPERVISOR_LOCK), cu._acquire_staging_lock(cu.STAGING)] if causes else []
    if None in locks:
        print("another writer of the panel is running; nothing changed")
        return EXIT_LOCKED

    panel_sha = sha256_file(path)
    start = cu.COHORT_START - pd.Timedelta(days=rh.CONTEXT_DAYS)
    panel = read_from(path, start)
    gaps = rh.find_holes(panel, pd.read_parquet(cu.CALENDAR), map(Path, args.extra_halt_dir))
    changes, kept, checked = differences(panel, gaps[gaps["classification"] == GAP_UNEXPLAINED])
    out.mkdir(parents=True, exist_ok=True)
    try:
        stored_rule = cu.window_limit_rule()
    except cu.LimitRulePending:
        stored_rule = "pending"
    changes.to_csv(out / "changes.csv", index=False)
    kept.to_csv(out / "kept_as_stored.csv", index=False)

    def counts(frame):
        kind = frame["column"] + np.where(frame["after"] > 0, " missed", " invented")
        return {str(k): int(v) for k, v in kind.value_counts().items()}
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "panel": str(path), "panel_sha256": panel_sha, "rows_checked": checked,
        "window": [str(cu.COHORT_START.date()), str(panel["trade_date"].max().date())],
        "stored_rule": stored_rule, "changes": len(changes),
        "rows_changed": int(len(changes.drop_duplicates(["symbol", "trade_date"]))),
        "by_cause": {cause: counts(own) for cause, own in changes.groupby("cause")},
        "last_change_by_cause": {c: str(d.date()) for c, d in
                                 changes.groupby("cause")["trade_date"].max().items()},
        "kept_as_stored": {str(k): int(v) for k, v in kept["kept"].value_counts().items()},
        "applied_causes": causes}
    if causes:
        applied = changes[changes["cause"].isin(causes)]
        keyed = panel.set_index(["symbol", "trade_date"])
        for flag, own in applied.groupby("column"):
            keyed.loc[pd.MultiIndex.from_frame(own[["symbol", "trade_date"]]), flag] = \
                own["after"].to_numpy()
        tail = keyed.reset_index().sort_values(["trade_date", "symbol"])
        marker = cu.PANEL.parent / "limit_rule.json"
        earlier = marker.read_text() if marker.exists() else None
        _write_marker(marker, {"rule": cu.HALF_UP, "pending": True, "source_sha256": panel_sha})
        try:
            summary["output_sha256"] = write_version(
                cu.PANEL, cu.PANEL, start, tail, source_sha=panel_sha,
                added=applied.iloc[:0], changed=applied)
        except Exception:
            if sha256_file(cu.PANEL) == panel_sha:         # refused: the panel is as it was
                marker.unlink() if earlier is None else marker.write_text(earlier)
            raise
        _write_marker(marker, {"rule": cu.HALF_UP, **summary})
        for lock in locks:
            lock.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
