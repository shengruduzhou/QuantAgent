#!/usr/bin/env python3
"""Issue the exit date of every label of a certified gold build that lacks them.

A build made before ``build_labels`` wrote ``label_end_{h}d`` cannot show which
labels read a price inside a blinded period. This script takes the dates from
the raw daily bars the build was made from, by the same rule (the stock's own
(h+1)-th next row), and writes them to a separate file. The certified files are
only read. No price and no label value is written or printed.

It stops when the bars do not explain the build: every label with a value must
have an exit date, and every label without one must have none. That does not
notice bars with extra rows for a halted stock, so recompute the returns as well
before placing a file (done for both builds, every row, on 2026-12-24).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantagent.data import label_contract
from quantagent.data.ashare import gold_bridge


def issue(gold_dir: Path, bars_path: Path, output_dir: Path, *, horizons: tuple[int, ...]) -> dict[str, object]:
    ends_path = output_dir / label_contract.LABEL_ENDS_FILE
    manifest_path = output_dir / label_contract.LABEL_ENDS_MANIFEST
    if manifest_path.exists():  # written last, so dates without one were never issued
        raise FileExistsError(f"{manifest_path} exists; an issued file is never replaced")
    names = [f"forward_return_{h}d" for h in horizons]
    dataset = pd.read_parquet(gold_dir / "dataset.parquet", columns=["symbol", "trade_date", *names])
    bars = pd.read_parquet(bars_path, columns=["symbol", "trade_date"])
    bars = bars.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    bars = pd.concat([bars, gold_bridge.label_end_dates(bars, horizons=horizons)], axis=1)
    ends = dataset[["symbol", "trade_date"]].merge(
        bars, on=["symbol", "trade_date"], how="left", validate="one_to_one"
    )
    unexplained = {
        str(h): int((dataset[f"forward_return_{h}d"].notna() != ends[f"label_end_{h}d"].notna()).sum())
        for h in horizons
    }
    if any(unexplained.values()):
        raise ValueError(f"the bars do not match the labels of {gold_dir}; labels that disagree: {unexplained}")

    # The labels file repeats the dataset's labels unless another builder replaced it.
    issued_for = {"dataset.parquet": label_contract.file_sha256(gold_dir / "dataset.parquet")}
    certified = json.loads((gold_dir / "manifest.json").read_text(encoding="utf-8"))
    labels_sha = label_contract.file_sha256(gold_dir / "labels.parquet")
    if labels_sha == certified.get("labels_file_sha256"):
        issued_for["labels.parquet"] = labels_sha
    output_dir.mkdir(parents=True, exist_ok=True)
    ends.to_parquet(ends_path, index=False)
    manifest = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent, check=False
        ).stdout.strip(),
        "rule": "label_end_{h}d = trade_date of the stock's own (h+1)-th next row in the daily bars",
        "columns": [f"label_end_{h}d" for h in horizons],
        "rows": int(len(ends)),
        "issued_for": issued_for,
        "dataset_hash": certified.get("dataset_hash"),
        "bars_path": str(bars_path),
        "bars_sha256": label_contract.file_sha256(bars_path),
        "label_ends_sha256": label_contract.file_sha256(ends_path),
    }
    partial = manifest_path.with_suffix(".partial")
    partial.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(manifest_path)
    return manifest


def verify(gold_dir: Path) -> dict[str, object]:
    """Check a placed file: its own bytes, and the certified files it was issued for. Recomputes nothing."""
    manifest = json.loads((gold_dir / label_contract.LABEL_ENDS_MANIFEST).read_text(encoding="utf-8"))
    declared = {label_contract.LABEL_ENDS_FILE: manifest["label_ends_sha256"], **manifest["issued_for"]}
    files = {}
    for name, expected in declared.items():
        path = gold_dir / name
        actual = label_contract.file_sha256(path) if path.is_file() else None
        files[name] = {"expected": expected, "actual": actual, "ok": actual == expected}
    return {"gold_dir": str(gold_dir), "ok": all(f["ok"] for f in files.values()), "files": files}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--bars", type=Path, help="the build's u0/panel/daily_bars_raw.parquet")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--horizons", default="1,5,20")
    parser.add_argument(
        "--verify", action="store_true",
        help="only check the files placed in --gold-dir against their manifest; exit 1 when one differs",
    )
    args = parser.parse_args()
    if args.verify:
        report = verify(args.gold_dir)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    if args.bars is None or args.output_dir is None:
        parser.error("--bars and --output-dir are required to issue the file")
    horizons = tuple(int(h) for h in args.horizons.split(","))
    print(json.dumps(issue(args.gold_dir, args.bars, args.output_dir, horizons=horizons), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
