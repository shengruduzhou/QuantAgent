#!/usr/bin/env python3
"""Show a judged run on the workstation's backtest page.

    python scripts/publish_registered_run.py FUND_C33

A registered test prices its books in a sealed folder under runtime/archives, which no page reads. Once the verdict stands in
the trial ledger, this copies the judged books and the verdict to runtime/research/<experiment>/ in the form the page reads.
Every figure comes from the ledger or from the evaluator's own record. It refuses (exit 3) without a verdict, when a list or a
net-value file is not the one that was judged, when the net values reach into a blinded period, when the record's returns are not
those of its net values, and as long as configs/register.json, whose sentence the page shows, does not say what came out. The
record's costs and turnover cannot be checked against another file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

from quantagent.backtest.quarantine import check_window
from quantagent.backtest.strict_v8 import _compute_metrics
from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.research.trial_ledger import TrialLedger

VARIANT = "C_flags_eligible_delay1"
REGISTER = Path(__file__).resolve().parents[1] / "configs/register.json"
#: What the register may say of a question once its verdict is in.
SAID = {"PASS": {"passed"}, "FAIL": {"failed", "inconclusive"}}


class Refused(SystemExit):
    def __init__(self, reason: str) -> None:
        print(f"refused: {reason}", file=sys.stderr)
        super().__init__(3)


def last(ledger: TrialLedger, family: str, kind: str) -> dict:
    rows = [row for row in ledger.read(family) if row["trial_id"].split("#")[0] == kind]
    if not rows:
        raise Refused(f"the trial ledger has no entry {kind}")
    return rows[-1]


def fund_c33(ledger: TrialLedger) -> tuple[Path, dict[str, dict[str, str]], dict]:
    """The folder of the judged books, for each book its list and the hashes of list and net values, and what the page says."""
    row = last(ledger, "slow_fundamentals", "FUND_C33:verdict")
    found, judged = row["metrics"], last(ledger, "slow_fundamentals", "FUND_C33:g0")["metrics"]
    if "estimate" not in found:
        raise Refused(f"the verdict is {row['verdict']}: there is no figure to show")
    priced = last(ledger, "slow_fundamentals", "FUND_C33:attempt")["metrics"]
    books = {name: {"nav": digest, "names": priced["names"][name], "names_sha256": priced["sha256"][name]} for name, digest in judged["nav_sha256"].items()}
    dsr = {name.removeprefix("N="): value for name, value in found["deflated_sharpe"].items()}
    family, library = sorted(dsr, key=int)
    return Path(judged["folder"]), books, {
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


def checked(sealed: Path, book: dict[str, str]) -> tuple[dict, pd.Series]:
    """The evaluator's record and the net values of one priced book, once they are the ones that were judged."""
    if hash_file(sealed / "nav.parquet") != book["nav"] or hash_file(Path(book["names"])) != book["names_sha256"]:
        raise Refused(f"the net values or the list of {sealed.name} are not the ones that were judged")
    record = json.loads((sealed / "result.json").read_text(encoding="utf-8"))
    nav, kept = pd.read_parquet(sealed / "nav.parquet")["nav"], record["variants"][VARIANT]
    if blinded := check_window(nav.index.min(), nav.index.max()):
        raise Refused(f"the net values of {sealed.name} reach into the blinded period from {blinded.start.date()} on")
    own = _compute_metrics(nav, pd.DataFrame(), initial_nav=record["initial_cash"])
    figures = {"total": own.total_return, "ann": own.annualized_return, "maxDD": own.max_drawdown, "sharpe": own.sharpe}
    if wrong := [name for name, value in figures.items() if abs(kept[name] - value) > (5.1e-4 if name == "sharpe" else 5.1e-5)]:
        raise Refused(f"the record of {sealed.name} does not have the {', '.join(wrong)} of its net values")
    return record, nav


def publish(record: dict, nav: pd.Series, new: Path, names: Path, judged_names: str, trust: str) -> None:
    """One priced book in the page's form: the evaluator's record, the list it was given (``names`` once published), its net value by day."""
    kept = record["variants"][VARIANT]
    (new / "backtest").mkdir(parents=True)
    shutil.copyfile(judged_names, new / names.name)                    # the page may not read runtime/archives
    write(new / "evaluator.json", {**record, "predictions": str(names), "predictions_judged": judged_names})
    pd.DataFrame({"trade_date": pd.DatetimeIndex(nav.index).strftime("%Y-%m-%d"), "nav": nav.to_numpy()}).to_csv(new / "backtest/nav.csv", index=False)
    write(new / "backtest/metrics.json", {
        "start_date": record["start"], "end_date": record["end"], "variant": VARIANT, "total_return": kept["total"], "annualized_return": kept["ann"],
        "max_drawdown": kept["maxDD"], "sharpe": kept["sharpe"], "calmar": kept["ann"] / kept["maxDD"] if kept["maxDD"] else None,
        "benchmark_annualized_return": record["bench_ann"], "total_cost_cny": kept["total_cost_cny"], "slippage_cost_cny": kept["slippage_cost_cny"],
        "execution_timing_semantics": record["execution_timing_semantics"], "trust_class": trust})
    write(new / "backtest/run_config.json", {"initial_cash": record["initial_cash"]})


def write(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")


def seal(folder: Path, name: str, window: list[str]) -> None:
    """Every folder lists the checksums of its files: the page shows nothing of a run once one of them has changed."""
    files = sorted(path.name for path in folder.iterdir() if path.is_file())
    DataManifest(dataset_name=f"judged run {name}", vendor="scripts/publish_registered_run.py", fetch_time=utc_now_iso(), start_date=window[0], end_date=window[1],
                 output_paths=tuple(files), quality_status="ok", content_hashes={file: hash_file(folder / file) for file in files}).write(folder / "manifest.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(RUNS))
    experiment, ledger = parser.parse_args(argv).experiment, TrialLedger()
    folder, books, verdict = RUNS[experiment](ledger)
    out = ledger.path.parent.parent / "research" / experiment
    if out.exists():
        shown = json.loads((out / "verdict.json").read_text(encoding="utf-8"))["ledger"]["record_hash"]
        if shown != verdict["ledger"]["record_hash"]:
            raise Refused(f"{out} shows another verdict; look at it before you remove it")
        print(f"already published: {out}")
        return
    status = {row["id"]: row["status"] for row in json.loads(REGISTER.read_text(encoding="utf-8"))["questions"]}.get(experiment)
    if status not in SAID[verdict["verdict"]]:
        raise Refused(f"{REGISTER.name} says {status} for {experiment}, the verdict is {verdict['said']}: write down there what came out, with its limits")
    judged = {name: checked(folder / name, book) for name, book in books.items()}
    new = out.with_name(f".new_{experiment}")
    shutil.rmtree(new, ignore_errors=True)
    for name, (record, nav) in judged.items():
        publish(record, nav, new / name, out / name / "names.parquet", books[name]["names"], verdict["trust_class"].split(";")[0])
        seal(new / name / "backtest", f"{experiment}/{name}", verdict["window"])
        seal(new / name, f"{experiment}/{name}", verdict["window"])
    write(new / "verdict.json", {"experiment": experiment, **verdict})
    seal(new, experiment, verdict["window"])
    new.rename(out)
    print(f"published: {out}")


if __name__ == "__main__":
    main()
