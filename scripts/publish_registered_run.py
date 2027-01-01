#!/usr/bin/env python3
"""Show a judged run on the workstation's backtest page.

    python scripts/publish_registered_run.py FUND_C33 | ALPHA_C33 | ALPHA_C34 | ALPHA_C37
    python scripts/publish_registered_run.py ALPHA_C37 --add-where-from   # later, once scripts/alpha_c37.py after has run

A registered test prices its books in a sealed folder under runtime/archives, which no page reads. Once the verdict stands in
the trial ledger, this copies the judged books and the verdict to runtime/research/<experiment>/ in the form the page reads.
Every figure comes from the ledger or from the evaluator's own record. A round of the factor study that did not price its benchmark
again is shown beside the one of the round before, by the hash of that round's own verdict. Beside the verdict of such a
round it writes what its registration promises as a description (section 6 of ALPHA_C33, which the second round keeps): the judged books
beside three indexes, and with their market risk sold in index futures (against_indexes.json, from the tables of
scripts/u0_index_futures.py). For the hybrid (ALPHA_C37) verdict.json also has what each of five parts added and the difference to the
first round's model, and where_from.json says where the gain came from (styles, size), copied from after.json beside the sealed books;
without that file there is none, and --add-where-from adds it later, to an unchanged published run of the same verdict and to nothing else.
It refuses (exit 3) without a verdict or with two of them,
when the verdict of the factor study is not the one its own figures give, when a list or a net-value file is not the one that was judged, when the net values reach into a blinded period, when the record's returns are not
those of its net values, and as long as configs/register.json, whose sentence the page shows, does not say what came out. The
record's costs and turnover cannot be checked against another file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Callable

import pandas as pd

from quantagent.backtest.quarantine import check_window
from quantagent.backtest.strict_v8 import _compute_metrics
from quantagent.data.manifest import DataManifest, hash_file, utc_now_iso
from quantagent.research import alpha_result, index_hedge
from quantagent.research.trial_ledger import TrialLedger

VARIANT = "C_flags_eligible_delay1"
REGISTER = Path(__file__).resolve().parents[1] / "configs/register.json"
#: A verdict in the words of its registration -> what the register says of the question then, and the verdict the page knows.
OUTCOMES = {"PASS": ("passed", "PASS"), "FAIL": ("failed", "FAIL"), "CANNOT TELL": ("inconclusive", "FAIL"),
            "GOAL REACHED IN DEVELOPMENT": ("passed", "PASS"), "EFFECTIVE": ("effective", "EFFECTIVE"), "CLOSED (this configuration)": ("failed", "FAIL")}
#: The gates of ALPHA_C33 by their names in the ledger -> what the page calls them, and the factor to per cent or to millions.
GATES = {
    "R2 deflated Sharpe ratio of the excess": ("dsr", 1), "R2 share of losing years": ("losing_years", 100),
    "R2 other phases, median share of the main excess": ("other_days", 100), "R2 weaker of 2019-2021 and 2022-2025": ("both_halves", 1),
    "R3 growth lost from 8 to 15 bps": ("cost_decay", 100), "R3 growth above the benchmark at 15 bps": ("above_at_15_bps", 1),
    "R3 turnover a day": ("turnover", 100), "R3 sessions held": ("holding", 1), "R4 median fall within a year, %": ("median_fall", 1),
    "R4 worst fall within a year, %": ("worst_fall", 1), "R4 largest industry": ("industry", 100), "R4 largest name": ("name", 100),
    "R4 fewest names": ("names", 1), "R4 capacity, CNY": ("capacity", 1e-6)}


#: Index futures by their product -> the index they follow, and the two ways to sell the market risk: the second takes CSI 1000 futures once they exist.
FOLLOWS = {"IC": "000905", "IM": "000852"}
HEDGES = {"IC": ["IC"], "IM_then": ["IM", "IC"]}
BESIDE = ["000300", "000905", "000852"]
#: the hybrid's verdict entry (section 8 of its registration): the main model less each of five without a part, and less the first round's
CONTRIBUTIONS = "contribution of a group: main less the model without it, pp (decides nothing; they do not add up)"
WITHOUT = ("no_company", "no_published", "no_flows", "no_own", "no_nets")
LESS_FIRST = "less the main model of the first round, pp (decides nothing)"
LESS_NEWEST = "net excess less that of the newest round before, "
HYBRID, WHERE = "ALPHA_C37", "where_from.json"
#: section 12 of the hybrid's registration: the correction for the price steps is published together with the verdict
STEPS = "known differences of the price steps (section 12)"


class Refused(SystemExit):
    def __init__(self, reason: str) -> None:
        print(f"refused: {reason}", file=sys.stderr)
        super().__init__(3)


def last(ledger: TrialLedger, family: str, kind: str) -> dict:
    rows = [row for row in ledger.read(family) if row["trial_id"].split("#")[0] == kind]
    if not rows:
        raise Refused(f"the trial ledger has no entry {kind}")
    return rows[-1]


def fund_c33(ledger: TrialLedger) -> tuple[dict[str, dict[str, str]], dict]:
    """For each judged book its folder, its list and the hashes of list and net values, and what the page says."""
    row = verdict_of(ledger, "slow_fundamentals", "FUND_C33:verdict", "estimate")
    found, judged = row["metrics"], last(ledger, "slow_fundamentals", "FUND_C33:g0")["metrics"]
    priced = last(ledger, "slow_fundamentals", "FUND_C33:attempt")["metrics"]
    books = {name: {"folder": f"{judged['folder']}/{name}", "nav": digest, "names": priced["names"][name], "names_sha256": priced["sha256"][name]}
             for name, digest in judged["nav_sha256"].items()}
    dsr = {name.removeprefix("N="): value for name, value in found["deflated_sharpe"].items()}
    family, library = sorted(dsr, key=int)
    return books, {
        **said(ledger, row), "control": "benchmark", "window": [found["window"]["start"], found["window"]["end"]], "trust_class": found["trust_class"],
        "excess": {"point": found["estimate"] / 100, "ci95": [end / 100 for end in found["ci95"]]},
        "criteria": {
            "lower_end_above_0": {"pass": found["L"] - max(0.0, found["b"]) > 0, "pp": found["L"], "ci95": [end / 100 for end in found["ci95"]]},
            "upper_end_at_least_3": {"pass": found["U"] >= found["delta"], "pp": found["U"]},
            "dsr_of_the_next_gate": {"pass": min(dsr.values()) >= 0.95, "family": dsr[family], "library": dsr[library],
                                     "trials": {"family": int(family), "library": int(library)}},
        },
    }


def factor_round(run: str, trust_class: str, benchmark_of: str | None = None) -> Callable[[TrialLedger], tuple[dict[str, dict[str, str]], dict]]:
    """The same for a round of the factor study: its main model beside the equal-weight book of all eligible stocks, which
    ``benchmark_of`` priced where this round took it over. ``trust_class`` is the one its registration names."""
    def judged(ledger: TrialLedger, of: str, who: str) -> dict[str, str]:
        found, lists = verdict_of(ledger, "alpha_discovery", f"{of}:verdict", "net values")["metrics"], last(ledger, "alpha_discovery", f"{of}:books")["metrics"]["lists"]
        folder = Path(found["folder"])
        return {"folder": str(folder / f"{who}_0_8"), "nav": found["net values"][f"{who}_0_8"], "names": str(folder.parent / f"lists/{who}_0.parquet"), "names_sha256": lists[f"{who}_0"]}

    def read(ledger: TrialLedger) -> tuple[dict[str, dict[str, str]], dict]:
        row = verdict_of(ledger, "alpha_discovery", f"{run}:verdict", "net values")
        found = row["metrics"]
        needed(found, hybrid=run.startswith(f"{HYBRID}:"))
        excess, gap = found["net excess a year, pp"], found["difference of yearly growth, pp"]
        if unknown := found["gates"].keys() ^ GATES.keys():
            raise Refused(f"the conditions in the verdict entry are not the {len(GATES)} of the registration: {', '.join(sorted(unknown))}")
        own = alpha_result.verdict(excess["low"], excess["high"], gap, all(gate["pass"] for gate in found["gates"].values()))
        if own != row["verdict"]:
            raise Refused(f"the verdict is {row['verdict']}, its own figures give {own}")
        books = {"main_0_8": judged(ledger, run, "main"), "everyone_0_8": judged(ledger, benchmark_of or run, "everyone")}
        interval = [excess["low"] / 100, excess["high"] / 100]
        gates = {GATES[name][0]: {"pass": gate["pass"], "value": shown(gate["value"], GATES[name][1])} for name, gate in found["gates"].items()}
        if excess["estimate"] <= 0:              # the share of a loss says nothing; the ledger keeps the figure
            gates["other_days"].update(value=None, no_excess=True)
        return books, {
            **beyond(found), **said(ledger, row), "control": "everyone_0_8", "window": [row["window"]["start"], row["window"]["end"]], "trust_class": trust_class,
            "excess": {"point": excess["estimate"] / 100, "ci95": interval},
            "criteria": {"lower_end_95_above_0": {"pass": excess["low"] > 0, "value": excess["low"], "ci95": interval},
                         "growth_10_above": {"pass": gap >= 10, "value": gap}, **gates},
        }
    return read


def needed(found: dict, hybrid: bool) -> None:
    """Every figure the page says is there, before anything is computed from it or written: otherwise "refused: <the field>"."""
    def figure(value: object, field: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Refused(f"{field} is {value!r}, not a figure")

    def interval(one: object, field: str) -> None:
        for key in ("estimate", "low", "high"):
            figure(one.get(key) if isinstance(one, dict) else None, f"{field}: {key}")

    interval(found.get("net excess a year, pp"), "net excess a year, pp")
    figure(found.get("difference of yearly growth, pp"), "difference of yearly growth, pp")
    if not isinstance(found.get("gates"), dict):
        raise Refused("gates are missing")
    if not hybrid:
        return
    parts = found.get(CONTRIBUTIONS)
    for name in WITHOUT:
        interval(parts.get(name) if isinstance(parts, dict) else None, f"{CONTRIBUTIONS}: {name}")
    limits = found.get("limits of section 10")
    if not isinstance(limits, dict) or "kept" not in limits:          # null is a word of its own: not known
        raise Refused("limits of section 10: kept is missing")
    newest = [key for key in found if key.startswith(LESS_NEWEST)]
    if len(newest) != 1:
        raise Refused(f"{LESS_NEWEST}...: {len(newest)} entries, not one")
    interval(found[newest[0]], newest[0])
    if LESS_FIRST in found:
        interval(found[LESS_FIRST], LESS_FIRST)


def beyond(found: dict) -> dict:
    """What a verdict entry may say beside its verdict, in the units of ``excess``; nothing where the entry has none, so that the file of an
    earlier round stays as it was. None of it decides anything."""
    def units(one: dict) -> dict:
        return {"point": one["estimate"] / 100, "ci95": [one["low"] / 100, one["high"] / 100]}

    out = {}
    if (parts := found.get(CONTRIBUTIONS)) is not None:
        if unknown := parts.keys() ^ set(WITHOUT):
            raise Refused(f"the contributions in the verdict entry are not those of the {len(WITHOUT)} models of the registration: {', '.join(sorted(unknown))}")
        out["contributions"] = {name: units(parts[name]) for name in WITHOUT}
    if (one := found.get(LESS_FIRST)) is not None:
        out["less_first_round"] = units(one)
    if CONTRIBUTIONS in found:                    # the hybrid: also what section 10 and section 7 of its registration have it say
        if "limits of section 10" in found:
            out["limits_kept"] = found["limits of section 10"]["kept"]
        if "earlier verdicts" in found:
            out["earlier_verdicts"] = dict(found["earlier verdicts"])
        for key, one in found.items():
            if key.startswith(LESS_NEWEST):
                out["less_newest_round"] = units(one)
    return out


def where_from(books: dict[str, dict[str, str]], record_hash: str) -> dict | None:
    """Where the gain of the hybrid came from, as ``scripts/alpha_c37.py after`` wrote it down beside the sealed books (section 8 of its
    registration): the parts on styles and size, and the correction for the price steps that section 12 has published with the verdict.
    None as long as that command has not run."""
    path = Path(books["main_0_8"]["folder"]).parents[2] / "after.json"
    if not path.is_file():
        return None
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["verdict"]["record_hash"] != record_hash:
            raise Refused(f"{path} was written after another verdict than the one in the ledger")
        return {"decides": "nothing", "verdict": found["verdict"], "from": {"path": str(path), "sha256": hash_file(path)},
                "five styles": found["five styles"], "size": found["size"],
                STEPS: {key: found[STEPS][key] for key in ("correction of the net excess, pp a year", "the conclusion must say", "the gates")}}
    except (KeyError, TypeError, ValueError) as broken:
        raise Refused(f"{path} cannot be read: {broken!r}") from None


def shown(value: float | None, factor: float) -> float | int | None:
    """Counts and amounts without decimals; what could not be computed has no figure: the ledger writes it as null."""
    if value is None or not math.isfinite(value):
        return None
    value *= factor
    return int(value) if value >= 1000 or value == int(value) else value


def verdict_of(ledger: TrialLedger, family: str, kind: str, figure: str) -> dict:
    """The one verdict of a registered test: a second entry would judge the same question again, and must not win by being later."""
    row = last(ledger, family, kind)
    if (entries := sum(entry["trial_id"].split("#")[0] == kind for entry in ledger.read(family))) > 1:
        raise Refused(f"the trial ledger has {entries} entries {kind}; a registered test is judged once")
    if figure not in row["metrics"]:
        raise Refused(f"the verdict is {row['verdict']}: there is no figure to show")
    return row


def said(ledger: TrialLedger, row: dict) -> dict:
    status, verdict = OUTCOMES[row["verdict"]]
    return {"verdict": verdict, "said": row["verdict"], "inconclusive": status == "inconclusive",
            "ledger": {"path": str(ledger.path), "record_hash": row["record_hash"], "git_hash": row["git_hash"]}}


RUNS = {"FUND_C33": fund_c33, "ALPHA_C33": factor_round("ALPHA_C33:round1", "walk_forward_oos"),
        "ALPHA_C34": factor_round("ALPHA_C34:round2", "searched_validation", benchmark_of="ALPHA_C33:round1"),      # years the first round had used
        HYBRID: factor_round("ALPHA_C37:hybrid", "searched_validation", benchmark_of="ALPHA_C33:round1")}
DESCRIBED = {"ALPHA_C33", "ALPHA_C34", "ALPHA_C37"}


def checked(book: dict[str, str]) -> tuple[dict, pd.Series]:
    """The evaluator's record and the net values of one priced book, once they are the ones that were judged."""
    sealed = Path(book["folder"])
    if hash_file(sealed / "nav.parquet") != book["nav"] or hash_file(Path(book["names"])) != book["names_sha256"]:
        raise Refused(f"the net values or the list of {sealed.name} are not the ones that were judged")
    record = json.loads((sealed / "result.json").read_text(encoding="utf-8"))
    record = record.get("evaluator", record)
    nav, kept = pd.read_parquet(sealed / "nav.parquet")["nav"], record["variants"][VARIANT]
    if blinded := check_window(nav.index.min(), nav.index.max()):
        raise Refused(f"the net values of {sealed.name} reach into the blinded period from {blinded.start.date()} on")
    own = _compute_metrics(nav, pd.DataFrame(), initial_nav=record["initial_cash"])
    figures = {"total": own.total_return, "ann": own.annualized_return, "maxDD": own.max_drawdown, "sharpe": own.sharpe}
    if wrong := [name for name, value in figures.items() if abs(kept[name] - value) > (5.1e-4 if name == "sharpe" else 5.1e-5)]:
        raise Refused(f"the record of {sealed.name} does not have the {', '.join(wrong)} of its net values")
    return record, nav


def tables(home: Path, years: range) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Index levels and futures as they were built, with their hashes; every gate of the years and series that are used has passed."""
    found, hashes = {}, {}
    for name, used in (("indexes", BESIDE), ("futures", list(FOLLOWS))):
        path = home / f"data/u0/index_futures/v1/{name}.parquet"
        if not path.is_file():
            raise Refused(f"{path} is missing: scripts/u0_index_futures.py makes it")
        manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        hashes[name] = hash_file(path)
        if hashes[name] not in manifest["content_hashes"].values():
            raise Refused(f"{path} is not the table its manifest describes")
        gates = {(series, int(year)): gate["verdict"] for series, all_years in manifest["extra"]["gates"].items() for year, gate in all_years.items()}
        if wrong := [f"{series} {year}" for series in used for year in years if gates.get((series, year), "PASS" if series == "IM" and year < 2022 else "missing") != "PASS"]:
            raise Refused(f"the gates of {name} did not pass for {', '.join(wrong)}")
        found[name] = pd.read_parquet(path)
    return found, hashes


def described(home: Path, judged: dict[str, tuple[dict, pd.Series]]) -> dict:
    """The judged books beside the indexes and with their market risk sold: a description that decides nothing."""
    navs, cash = {name: nav for name, (_, nav) in judged.items()}, {name: record["initial_cash"] for name, (record, _) in judged.items()}
    first, last = min(nav.index.min() for nav in navs.values()), max(nav.index.max() for nav in navs.values())
    found, hashes = tables(home, range(first.year, last.year + 1))
    try:
        books = index_hedge.against_indexes(navs, cash, found["indexes"], found["futures"], FOLLOWS, BESIDE, HEDGES)
    except ValueError as why:
        raise Refused(f"no comparison with the indexes: {why}") from why
    return {"decides": "nothing", "tables": hashes, "rules": {"reserve": index_hedge.RESERVE, "fee": index_hedge.FEE, "beta_sessions": index_hedge.WINDOW, "left_before": index_hedge.LEFT_BEFORE},
            "books": books}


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
    files = sorted(path.name for path in folder.iterdir() if path.is_file() and path.name not in ("manifest.json", ".manifest.tmp"))          # sealed a second time, it is there
    DataManifest(dataset_name=f"judged run {name}", vendor="scripts/publish_registered_run.py", fetch_time=utc_now_iso(), start_date=window[0], end_date=window[1],
                 output_paths=tuple(files), quality_status="ok", content_hashes={file: hash_file(folder / file) for file in files}).write(folder / ".manifest.tmp")
    (folder / ".manifest.tmp").replace(folder / "manifest.json")               # never half a manifest, whenever the program is stopped


def measured(register: dict, asked: dict, verdict: dict) -> None:
    """The start page draws the newest test of returns from the register's own ``excess`` and ``comparison``: without them it would head an
    earlier round as the newest, and a mistyped one would stand there beside the verdict."""
    there, excess = asked.get("excess"), verdict["excess"]
    own = {"point": excess["point"], "low": excess["ci95"][0], "high": excess["ci95"][1]}
    goal = (register.get("goal") or {}).get("comparison")
    try:                                                   # the register has two decimals of a point
        same = all(abs(float(there[key]) - value * 100) <= 0.005 + 1e-9 for key, value in own.items())
    except (KeyError, TypeError, ValueError):
        same = False
    if not same:
        figures = ", ".join(f'"{key}": {value * 100:.2f}' for key, value in own.items())
        raise Refused(f"{REGISTER.name} says excess {there} for {HYBRID}, the verdict has {{{figures}}}")
    if not goal or asked.get("comparison") != goal:
        raise Refused(f"{REGISTER.name} says comparison {asked.get('comparison')!r} for {HYBRID}; the verdict was measured against that of the goal, {goal!r}")


def add_where_from(out: Path, books: dict[str, dict[str, str]], verdict: dict) -> None:
    """One more file in a published run, and its checksum. The run's files must be what they were: a new manifest must not vouch for a change."""
    try:
        hashes = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["content_hashes"]
        there = {path.name for path in out.iterdir() if path.is_file()} - {"manifest.json", ".manifest.tmp", WHERE}
        changed = sorted(there ^ (hashes.keys() - {WHERE})) or sorted(name for name in there if hash_file(out / name) != hashes[name])
    except (OSError, KeyError, ValueError) as broken:
        raise Refused(f"the manifest of {out} cannot be read: {broken!r}") from None
    if changed:
        raise Refused(f"{out} is not what was published: {', '.join(changed)}; nothing is added")
    if WHERE in hashes:
        print(f"{WHERE} is there already: {out}")
        return
    if not (gained := where_from(books, verdict["ledger"]["record_hash"])):
        raise Refused("there is no after.json beside the sealed books yet: run scripts/alpha_c37.py after first")
    write(out / WHERE, gained)
    seal(out, out.name, verdict["window"])
    print(f"added {WHERE}: {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(RUNS))
    parser.add_argument("--add-where-from", action="store_true", help=f"add {WHERE} to the published {HYBRID} and change nothing else")
    args, ledger = parser.parse_args(argv), TrialLedger()
    experiment = args.experiment
    if args.add_where_from and experiment != HYBRID:
        raise Refused(f"only {HYBRID} has a {WHERE}")
    books, verdict = RUNS[experiment](ledger)
    out = ledger.path.parent.parent / "research" / experiment
    if out.exists():
        shown = json.loads((out / "verdict.json").read_text(encoding="utf-8"))["ledger"]["record_hash"]
        if shown != verdict["ledger"]["record_hash"]:
            raise Refused(f"{out} shows another verdict; look at it before you remove it")
        if args.add_where_from:
            add_where_from(out, books, verdict)
        else:
            print(f"already published: {out}")
        return
    if args.add_where_from:
        raise Refused(f"{experiment} is not published yet; publishing it copies {WHERE} by itself")
    register = json.loads(REGISTER.read_text(encoding="utf-8"))
    asked = next((row for row in register["questions"] if row["id"] == experiment), {})
    status = asked.get("status")
    if status != OUTCOMES[verdict["said"]][0]:
        raise Refused(f"{REGISTER.name} says {status} for {experiment}, the verdict is {verdict['said']}: write down there what came out, with its limits")
    if experiment == HYBRID:
        measured(register, asked, verdict)
    judged = {name: checked(book) for name, book in books.items()}
    beside = described(ledger.path.parent.parent, judged) if experiment in DESCRIBED else None
    gained = where_from(books, verdict["ledger"]["record_hash"]) if experiment == HYBRID else None
    new = out.with_name(f".new_{experiment}")
    shutil.rmtree(new, ignore_errors=True)
    try:
        for name, (record, nav) in judged.items():
            publish(record, nav, new / name, out / name / "names.parquet", books[name]["names"], verdict["trust_class"].split(";")[0])
            seal(new / name / "backtest", f"{experiment}/{name}", verdict["window"])
            seal(new / name, f"{experiment}/{name}", verdict["window"])
        write(new / "verdict.json", {"experiment": experiment, **verdict})
        if beside:
            write(new / "against_indexes.json", beside)
        if gained:
            write(new / WHERE, gained)
        seal(new, experiment, verdict["window"])
        new.rename(out)
    finally:
        shutil.rmtree(new, ignore_errors=True)                         # the page would list half a run
    print(f"published: {out}")


if __name__ == "__main__":
    main()
