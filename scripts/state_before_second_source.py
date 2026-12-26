#!/usr/bin/env python3
"""The blinded window with the ST state and limit flags from before the second source (EXPERIMENT_LEDGER.md D-F10).

Run once, after ``u0_second_source.py panel --apply`` and the rescore that follows it (docs/OPERATIONS.md):

  state_before_second_source.py --old BACKUP_OF_THE_PANEL

and again after each later rescore of the whole window, which may move scores of old sessions; the folder of the
first run is moved aside and gives the cells, because the panel has gone on since:

  state_before_second_source.py --again FOLDER

It writes, for the second result that the first read reports beside the main one:

  cells.csv        every ``is_st``, ``is_limit_up`` and ``is_limit_down`` that the repair changed, before and after
  added_bars.csv   the bars it added; they stay in this result too
  sleeve_scores.parquet, composite_forward.parquet
                   the window scored by the frozen scorer on today's panel with those cells put back, by the same
                   segments as the live scores (score_segments.py); they count on the sessions with a changed is_st,
                   elsewhere the live scores do
  manifest.json    sha256 of these files and what they were made from

Refused if the two panels differ in anything else, or if a session without a changed ``is_st`` gets another score
than it has now: the ST state of a session decides who is ranked in it and nothing else. Reads no return and prints none. No network.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import score_segments as segments  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402

PANEL = "runtime/data/v7/silver/market_panel/market_panel.parquet"
SCORES = REPO / "runtime/paper/fresh_blind/daily"
OUT = REPO / "runtime/archives/audits/cycle33/second_source_before"
FILES = ("cells.csv", "added_bars.csv", "composite_forward.parquet", "sleeve_scores.parquet")
KEYS = ["symbol", "trade_date"]
STATE = ["is_st", "is_limit_up", "is_limit_down"]
EVIDENCE = ["is_st_provenance", "st_evidence_sha256"]          # these change with the state; they decide nothing
#: the ``source`` of the bars that the repair adds: its mark in the panel
ADDED = "u0_certified_r29:tickflow"
START = pd.Timestamp("2026-05-19")
#: other rows in a batch move a score of the network by at most 1.5e-7 (trials of 2026-12-26)
SAME_SCORE = 1e-6
READ_FROM = segments.FIRST - segments.HISTORY - pd.Timedelta(days=5)


def changed_cells(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cells of ``STATE`` that differ and the bars that only ``new`` has. Raises on any other difference."""
    both = new.merge(old, on=KEYS, how="outer", suffixes=("", "_before"), indicator="side")
    added = both[both["side"] == "left_only"]
    if (both["side"] == "right_only").any() or not added["source"].eq(ADDED).all() or old["source"].eq(ADDED).any() or added.empty:
        raise ValueError("the panels differ by other rows than those of the second source")
    both, cells = both[both["side"] == "both"], []
    for column in [c for c in new.columns if c not in (*KEYS, *EVIDENCE)]:
        now, was = both[column], both[f"{column}_before"]
        rows = both[~((now == was) | (now.isna() & was.isna()))]
        if column not in STATE:
            if len(rows):
                raise ValueError(f"{len(rows)} values of {column} differ; the second source changes only {', '.join(STATE)}")
            continue
        cells.append(rows[KEYS].assign(column=column, before=rows[f"{column}_before"].astype(float), after=rows[column].astype(float)))
    cells = pd.concat(cells, ignore_index=True)
    if cells.empty or (cells["trade_date"] < START).any():
        raise ValueError("no state differs, or one before the window")
    return cells.sort_values([*KEYS, "column"], ignore_index=True), added[KEYS].reset_index(drop=True)


def put_back(rows: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with the cells as they were before. Raises unless every one of them is there and as the repair left it."""
    keys = pd.MultiIndex.from_frame(rows[KEYS])
    out = rows.copy()
    for column, own in cells.groupby("column"):
        at = keys.get_indexer(pd.MultiIndex.from_frame(own[KEYS]))
        if (at < 0).any() or (rows[column].to_numpy()[at].astype(float) != own["after"].to_numpy()).any():
            raise ValueError(f"the panel does not hold {column} as the second source left it")
        values = out[column].to_numpy(copy=True)
        values[at] = own["before"].astype(rows[column].dtype)
        out[column] = values
    return out


def kept(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cells and the added bars in a folder that this command wrote; raises when a file is not the one it wrote."""
    names = json.loads((folder / "manifest.json").read_text())["files"]
    if names != {name: hash_file(folder / name) for name in FILES}:
        raise ValueError(f"{folder}: a file is not the one its manifest names")
    return tuple(pd.read_csv(folder / name, parse_dates=["trade_date"]) for name in FILES[:2])


def score(panel: pd.DataFrame, folder: Path) -> None:
    """Score the window with the frozen scorer on ``panel`` instead of the live one, by segments, into ``folder``."""
    with tempfile.TemporaryDirectory(dir=folder) as tree:
        root = Path(tree)
        for name in ("runtime/reports", "runtime/data/v7/raw"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).symlink_to(REPO / name)
        (root / PANEL).parent.mkdir(parents=True)
        panel.to_parquet(root / PANEL, index=False)
        run = segments.score(lambda *args: subprocess.run(
            [sys.executable, str(REPO / "scripts/forward_daily_inference.py"), "--device", "cuda", *args],
            cwd=root, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")}),
            [folder / name for name in FILES[2:]], root / PANEL)
    if run.returncode:
        raise SystemExit(f"the scorer stopped: {(run.stderr.strip() or run.stdout.strip())[-600:]}")


def same_scores(mine: pd.DataFrame, live: pd.DataFrame, but: pd.Series) -> float:
    """The largest difference on the sessions that are not in ``but``; raises when it is more than ``SAME_SCORE``."""
    mine, live = (x[~x["trade_date"].isin(but.unique())].sort_values(KEYS).reset_index(drop=True)
                  .drop(columns=segments.SCORED_TO, errors="ignore") for x in (mine, live))      # the last segment grows every day
    names = [c for c in mine.columns if pd.api.types.is_float_dtype(mine[c])]
    if not mine.empty and mine.drop(columns=names).equals(live[mine.columns].drop(columns=names)):
        far = (mine[names] - live[names]).abs().to_numpy().max()             # a missing score makes this missing
        if far <= SAME_SCORE:
            return float(far)
    raise ValueError("sessions without a changed cell have other scores than the live ones: rescore the live window first")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    before = ap.add_mutually_exclusive_group(required=True)
    before.add_argument("--old", type=Path, help="the panel from before the repair")
    before.add_argument("--again", type=Path, help="a folder that this command wrote: its cells are used")
    ap.add_argument("--new", type=Path, help="a trial: another repaired panel than the live one; needs --out")
    ap.add_argument("--scores", type=Path, help="a trial: folder of the scores made on it; needs --out")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if (args.new or args.scores) and args.out.resolve() == OUT.resolve():
        raise SystemExit(f"refused: --new or --scores is a trial, and {OUT} belongs to the live panel; name another folder with --out")
    args.new, args.scores = args.new or REPO / PANEL, args.scores or SCORES
    partial = args.out.with_name(f"{args.out.name}.partial")
    if args.out.exists() or partial.exists():
        raise SystemExit(f"{args.out} or {partial.name} exists; nothing is overwritten")
    live = [args.scores / name for name in FILES[2:]]
    known = args.old or args.again / "cells.csv"
    if segments.not_by_segments(live, args.new) != 0:
        raise SystemExit(f"the scores in {args.scores} were not made by segments on this panel: rescore the live window first")
    made_from = {str(path): hash_file(path) for path in (known, args.new, *live)}
    new = pd.read_parquet(args.new, filters=[("trade_date", ">=", READ_FROM)])
    if args.old:
        old = pd.read_parquet(args.old, filters=[("trade_date", ">=", READ_FROM)])
        cells, added = changed_cells(old, new[new["trade_date"] <= old["trade_date"].max()])    # the rescore may have added a session
    else:
        cells, added = kept(args.again)
    partial.mkdir(parents=True)
    cells.to_csv(partial / "cells.csv", index=False)
    added.to_csv(partial / "added_bars.csv", index=False)
    score(put_back(new, cells), partial)
    others = cells.loc[cells["column"] == "is_st", "trade_date"]
    far = {path.name: same_scores(pd.read_parquet(partial / path.name), pd.read_parquet(path), others) for path in live}
    if made_from != {path: hash_file(Path(path)) for path in made_from}:
        raise SystemExit("a panel or the live scores changed meanwhile; move the .partial folder away and run again")
    manifest = {"registration": "D-F10", "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": {name: hash_file(partial / name) for name in FILES}, "made_from": made_from,
                "cells": cells["column"].value_counts().to_dict(), "added_bars": len(added),
                "sessions_with_other_scores": int(others.nunique()), "largest_difference_elsewhere": far}
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=1))
    partial.rename(args.out)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
