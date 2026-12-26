#!/usr/bin/env python3
"""Show a judged run on the workstation's backtest page.

    python scripts/publish_registered_run.py FUND_C33

A registered test prices its books in a sealed folder under runtime/archives, which no page reads. Once the verdict stands in
the trial ledger, this copies the judged books and the verdict to runtime/research/<experiment>/ in the form the page reads.
It computes nothing: every figure comes from the ledger or from the evaluator's own record. Without a verdict, or when a
net-value file is not the one that was judged, it refuses (exit 3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.research.trial_ledger import TrialLedger

VARIANT = "C_flags_eligible_delay1"


class Refused(SystemExit):
    def __init__(self, reason: str) -> None:
        print(f"refused: {reason}", file=sys.stderr)
        super().__init__(3)


def last(ledger: TrialLedger, family: str, kind: str) -> dict:
    rows = [row for row in ledger.read(family) if row["trial_id"].split("#")[0] == kind]
    if not rows:
        raise Refused(f"the trial ledger has no entry {kind}")
    return rows[-1]


def fund_c33(ledger: TrialLedger) -> tuple[Path, dict[str, str], dict]:
    """The folder of the judged books, the hash of each net-value file, and what the page says about them."""
    row = last(ledger, "slow_fundamentals", "FUND_C33:verdict")
    found, judged = row["metrics"], last(ledger, "slow_fundamentals", "FUND_C33:g0")["metrics"]
    if "estimate" not in found:
        raise Refused(f"the verdict is {row['verdict']}: there is no figure to show")
    dsr = {name.removeprefix("N="): value for name, value in found["deflated_sharpe"].items()}
    family, library = sorted(dsr, key=int)
    return Path(judged["folder"]), judged["nav_sha256"], {
        "verdict": "PASS" if row["verdict"] == "PASS" else "FAIL", "said": row["verdict"], "control": "benchmark",
        "window": [found["window"]["start"], found["window"]["end"]], "trust_class": found["trust_class"],
        "excess": {"point": found["estimate"] / 100, "ci95": [end / 100 for end in found["ci95"]]},
        "criteria": {
            "lower_end_above_0": {"pass": found["L"] - max(0.0, found["b"]) > 0, "pp": found["L"], "ci95": [end / 100 for end in found["ci95"]]},
            "upper_end_at_least_3": {"pass": found["U"] >= found["delta"], "pp": found["U"]},
            "dsr_of_the_next_gate": {"pass": min(dsr.values()) >= 0.95, "family": dsr[family], "library": dsr[library],
                                     "trials": {"family": int(family), "library": int(library)}},
        },
        "ledger": {"path": str(ledger.path), "record_hash": row["record_hash"], "git_hash": row["git_hash"]},
    }


RUNS = {"FUND_C33": fund_c33}


def book(sealed: Path, new: Path, names: Path, trust: str) -> None:
    """One priced book: the evaluator's record, the list it was given (``names`` once published), and its net value by day."""
    record = json.loads((sealed / "result.json").read_text(encoding="utf-8"))
    nav, kept = pd.read_parquet(sealed / "nav.parquet")["nav"], record["variants"][VARIANT]
    (new / "backtest").mkdir(parents=True)
    shutil.copyfile(record["predictions"], new / names.name)           # the page may not read runtime/archives
    write(new / "evaluator.json", {**record, "predictions": str(names), "predictions_judged": record["predictions"]})
    pd.DataFrame({"trade_date": pd.DatetimeIndex(nav.index).strftime("%Y-%m-%d"), "nav": nav.to_numpy()}).to_csv(new / "backtest/nav.csv", index=False)
    write(new / "backtest/metrics.json", {
        "start_date": record["start"], "end_date": record["end"], "variant": VARIANT, "total_return": kept["total"], "annualized_return": kept["ann"],
        "max_drawdown": kept["maxDD"], "sharpe": kept["sharpe"], "calmar": kept["ann"] / kept["maxDD"] if kept["maxDD"] else None,
        "benchmark_annualized_return": record["bench_ann"], "total_cost_cny": kept["total_cost_cny"], "slippage_cost_cny": kept["slippage_cost_cny"],
        "execution_timing_semantics": record["execution_timing_semantics"], "trust_class": trust})
    write(new / "backtest/run_config.json", {"initial_cash": record["initial_cash"]})
    # The page checks both files against this whenever it reads them.
    files = ("metrics.json", "nav.csv")
    DataManifest(dataset_name=f"judged run {new.parent.name.removeprefix('.new_')}/{new.name}", vendor="scripts/publish_registered_run.py",
                 fetch_time=utc_now_iso(), start_date=record["start"], end_date=record["end"], row_count=len(nav), output_paths=files,
                 raw_paths=(str(sealed / "result.json"), str(sealed / "nav.parquet")), quality_status="ok",
                 content_hashes={name: hash_file(new / "backtest" / name) for name in files}).write(new / "backtest/manifest.json")


def write(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(RUNS))
    experiment, ledger = parser.parse_args(argv).experiment, TrialLedger()
    sealed, hashes, verdict = RUNS[experiment](ledger)
    out = ledger.path.parent.parent / "research" / experiment
    if out.exists():
        shown = json.loads((out / "verdict.json").read_text(encoding="utf-8"))["ledger"]["record_hash"]
        if shown != verdict["ledger"]["record_hash"]:
            raise Refused(f"{out} shows another verdict; look at it before you remove it")
        print(f"already published: {out}")
        return
    for name, digest in hashes.items():
        if hash_file(sealed / name / "nav.parquet") != digest:
            raise Refused(f"the net values of {name} are not the ones that were judged")
    new = out.with_name(f".new_{experiment}")
    shutil.rmtree(new, ignore_errors=True)
    for name in hashes:
        book(sealed / name, new / name, out / name / "names.parquet", verdict["trust_class"].split(";")[0])
    write(new / "verdict.json", {"experiment": experiment, **verdict})
    new.rename(out)
    print(f"published: {out}")


if __name__ == "__main__":
    main()
