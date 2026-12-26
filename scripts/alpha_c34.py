#!/usr/bin/env python3
"""Runner of ALPHA_C34, the second round (docs/research/preregistrations/ALPHA_C34_preregistration.md).

  pin     after the verdict of the first round: write down which of its files this round reads, with their sha256
  check   say what keeps the study from running
  run     inputs, scores, lists, books, verdict, in the order and with the seals of scripts/alpha_c33.py. What is run follows
          from the first round's verdict in the ledger; there is no option for it
  twice   on a rehearsal only, before the registration: the control of section 5 in two processes a year, bit for bit

``--rehearsal SEED --ledger FILE --first DIR`` runs on a finished rehearsal of the first round with the same seed and ledger:
artificial labels, random lists, and before the verdict every day's return is turned round at random, so that no figure
shown is a mean return of anything.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cached_property
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]      # first, whatever PYTHONPATH names

import alpha_c33 as first  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import company_fields_loader as company  # noqa: E402
from quantagent.factors import fields  # noqa: E402
from quantagent.portfolio.limited_selection import NoList  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_result as result  # noqa: E402
from quantagent.research import alpha_second as second  # noqa: E402
from quantagent.research.alpha_steps import TEST_YEARS, Training, scores  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_SLOW_FUNDAMENTALS  # noqa: E402

guard, keep, keep_json, read_json = first.guard, first.keep, first.keep_json, first.read_json
DOC = REPO / "docs/research/preregistrations/ALPHA_C34_preregistration.md"
FIRST = first.DATA.parent / "archives/audits/cycle33/alpha_c33_run"
PINS = REPO / "configs/alpha_c34_first_round.json"
#: one line of this file, written before the first round's verdict, names the commit that holds the final text and program
NAMED, FINAL = "docs/research/ledgers/EXPERIMENT_LEDGER.md", r"^\W*ALPHA_C34 定稿提交：`([0-9a-f]{40})`"
#: sha256 of every file of the first round's store, written down while its searches were running, before any of its results
STORE = REPO / "configs/alpha_c34_store_of_the_first_round.json"
PROGRAM = (":(glob)src/**/*.py", "configs/alpha_c34_store_of_the_first_round.json", *(f"scripts/{name}.py" for name in ("alpha_c34", "alpha_c33", "fund_c33", "e1_econ_test", "baseline_protocol")))
FUND = first.DATA / "u0/fundamentals"
ITEMS, REGISTERED = first.DATA / company.FOLDER / "company_fields.parquet", FUND / "v6_20261226a/slow_characteristics.parquet"
READING, SHEET = ITEMS.with_name("g5_reading.json"), ITEMS.parent / "reading/sheet.csv"     # extreme values against the reports themselves, by two readers who did not build the table
MAIN, FLAGS, BEFORE, EVERYONE = "main", "flags", "first", first.EVERYONE
#: five phases of the main model, the first at 15 bps too, the model that has only the missing flags of the items, and the first
#: round's own list, which must earn to the last digit what it earned then
BOOKS = {name: book for name, book in first.BOOKS.items() if book[0] == MAIN} | {"flags_0_8": (FLAGS, 0, 8), "first_0_8": (BEFORE, 0, 8)}
REUSED = [*(name for name, book in first.BOOKS.items() if book[0] == EVERYONE), "main_0_8"]


def without_figures(text: str) -> str:
    """Every word with a digit in it is blotted out unless it names a book, a list or a step."""
    return re.sub(r"[\w.,+\-%]*\d[\w.,+\-%]*", lambda word: word[0] if re.fullmatch(r"(main|flags|first|everyone|year|control)(_\d+)+", word[0]) else "#", text)


def cause(log: Path) -> str:
    """The last exception of a sealed log, its type and the first line of its message, without figures: the log of a book also
    holds what the book earned, and a message may quote it."""
    last = log.read_text(errors="replace").rpartition("Traceback (most recent call last):\n") if log.exists() else ("", "", "")
    line = next((line for line in last[2].splitlines() if line[:1].strip()), "") if last[1] else ""
    return without_figures(line) or "no exception in its log"


class Study(first.Study):
    script, run_id, models, checks = "alpha_c34", "ALPHA_C34:round2", (MAIN, FLAGS), {}
    doc, wanted = property(lambda self: DOC), property(lambda self: BOOKS)

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.first, self.device = args.first.resolve(), args.device
        if self.real and (self.device != "cuda" or self.first != FIRST):
            raise guard.Refused("the study runs on the graphics card and on the first round's own folder")
        self.pins = PINS if self.real else self.first / "pins.json"
        self.store = second.WithItems(self.first / "store", self.out / "store")
        if self.device == "cpu":
            self.at_a_time = (1, 1)

    # -- what the study rests on ------------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        return {"first round": self.pins, "company items": ITEMS, "items of the registered test": REGISTERED, "labels": first.LABELS,
                **{f"panel from {day}": first.DATA / path for day, path in fields.PANELS.items()}, "quarantine": REPO / "configs/quarantined_windows.json"}

    def code(self) -> dict[str, str]:
        return {**super().code(), "scripts/alpha_c34.py": hash_file(REPO / "scripts/alpha_c34.py")}

    def problems(self) -> list[str]:
        found = [self.made_from["inputs"].get("company items"), *(hash_file(path) if path.exists() else None for path in (READING, SHEET))]     # seen now, not after the start
        return super().problems() + self.not_final() + ([] if found == [company.SHA256, company.READING_SHA256, company.SHEET_SHA256] else ["the company items, the record of their reading or its sheet are not what the loader names"])

    def not_final(self) -> list[str]:
        """In what the text or the program is not that of the commit named before the first round's verdict (section 1)."""
        def git(*command: str) -> str:
            return subprocess.run(["git", *command], cwd=REPO, capture_output=True, text=True, check=True).stdout

        named = re.findall(FINAL, git("show", f"HEAD:{NAMED}"), re.M)
        if len(named) != 1:
            return [f"{NAMED} names {len(named)} final commits, not one"]
        if subprocess.run(["git", "merge-base", "--is-ancestor", named[0], "HEAD"], cwd=REPO, capture_output=True).returncode:
            return [f"the final commit {named[0]} is not part of this history"]
        if pd.Timestamp(git("show", "-s", "--format=%cI", named[0]).strip()) >= pd.Timestamp(self.of_the_first("verdict")["recorded_at"]):
            return [f"the final commit {named[0]} is not older than the first round's verdict"]
        text, final = DOC.read_text(), git("show", f"{named[0]}:{DOC.relative_to(REPO)}")
        found = [f"section {n} is not that of the final commit" for n in range(1, 11) if guard.section(text, n) != guard.section(final, n)]
        return found + [f"{path} is not that of the final commit, and section 11 does not say why" for path in git("diff", "--name-only", named[0], "--", *PROGRAM).split()
                        if not re.search(rf"`{re.escape(path)}`：\S", guard.section(text, 11))]

    def basis(self, step: str) -> str:
        return first.config_hash(self.made_from)                                    # after a correction every step once more

    def of_the_first(self, kind: str) -> dict:
        found = [r for r in self.ledger.read(self.family) if r["trial_id"].split("#")[0] == f"{first.RUN_ID}:{kind}"]
        if not found:
            raise guard.Refused(f"the ledger holds no {kind} of the first round")
        return found[-1]

    @cached_property
    def design(self) -> second.Design:
        if not self.pins.exists():
            raise guard.Refused(f"no {self.pins}: run the command pin after the first round's verdict")
        entry, pinned = self.of_the_first("verdict"), read_json(self.pins)
        if [entry["verdict"], entry["record_hash"]] != [pinned["verdict"], pinned["record_hash"]]:
            raise guard.Refused("the files were pinned for another verdict of the first round")
        if entry["verdict"] not in second.DESIGNS:
            raise guard.Refused(f"after the verdict {entry['verdict']} this registration has no second round")
        return second.DESIGNS[entry["verdict"]]

    def pinned(self, name: str) -> Path:
        """A file of the first round, as it was when it was pinned."""
        path = self.first / name
        if hash_file(path) != read_json(self.pins)["files"][name]:
            raise guard.Refused(f"{name} of the first round is not the pinned one")
        return path

    def other_days(self, path: Path, phase: int) -> str:
        """In what the net values of a book differ from the sessions this round's book of that phase has; empty when in nothing. No value is told."""
        nav, want = pd.read_parquet(path)["nav"], second.valued(self.store, phase)
        if nav.index.dtype != want.dtype or not nav.index.equals(want):
            return f"{path.parent.name}: {len(nav)} rows of {nav.index.dtype} from {nav.index[0]} to {nav.index[-1]}, not {len(want)} of {want.dtype} from {want[0]} to {want[-1]}"
        bad = int((~(np.isfinite(nav) & (nav > 0))).sum())
        return f"{path.parent.name}: {bad} rows are no positive number" if bad else ""

    def pin(self) -> None:
        entry, order = self.of_the_first("verdict"), self.of_the_first("books")
        if "net values" not in entry["metrics"]:
            raise guard.Refused(f"the first round ended without books: {entry['verdict']}")
        if self.real and (other := self.not_final()):
            raise guard.Refused("; ".join(other))
        folder = Path(entry["metrics"]["folder"]).relative_to(self.first)
        values = {f"{folder}/{name}/nav.parquet": entry["metrics"]["net values"][name] for name in REUSED}
        names = [*(str(p.relative_to(self.first)) for p in sorted((self.first / "store").iterdir())), *(f"sealed/found/{y}.json" for y in TEST_YEARS),
                 *(f"sealed/scores/{y}.npz" for y in TEST_YEARS), "sealed/lists/main_0.parquet", *values]
        with ThreadPoolExecutor(6) as pool:
            files = dict(zip(names, pool.map(lambda name: hash_file(self.first / name), names)))
        said = {**values, "sealed/lists/main_0.parquet": order["metrics"]["lists"]["main_0"]}
        if wrong := [name for name, digest in said.items() if files[name] != digest]:
            raise guard.Refused(f"not the files the ledger names: {wrong}")
        store = {name.removeprefix("store/"): digest for name, digest in files.items() if name.startswith("store/")}
        if self.real and (wrong := sorted({name for name, _ in store.items() ^ read_json(STORE).items()})):
            raise guard.Refused(f"not the store the searches of the first round read: {wrong}")
        if other := [why for name in values if (why := self.other_days(self.first / name, first.BOOKS[Path(name).parent.name][1]))]:
            raise guard.Refused("the books of the first round cannot be set against those of this one: " + "; ".join(other))
        keep_json(self.pins, {"verdict": entry["verdict"], "record_hash": entry["record_hash"], "folder": str(folder), "files": files})

    # -- the whole ----------------------------------------------------------------------
    def run(self) -> None:
        self.design                              # refuses before anything is written
        super().run()

    def steps(self) -> Iterator[str]:
        yield from ("store", *(f"year_{year}" for year in TEST_YEARS), "lists")

    def command(self, what: str, name: str) -> list[str]:
        return [*super().command(what, name), "--first", str(self.first), "--device", self.device]

    def made(self, step: str) -> dict[str, str]:
        """What a step wrote, by its sha256."""
        what, _, year = step.partition("_")
        files = {"store": [self.out / "store.json", *(self.out / "store").glob("*")], "lists": (self.kept / "lists").glob("*"),
                 "year": (self.kept / f"found/{year}.json", self.kept / f"scores/{year}.npz"), "control": [self.kept / f"control/{year}.npz"]}[what]
        return {str(path.relative_to(self.out)): hash_file(path) for path in sorted(files) if path.exists()}

    def step(self) -> None:
        started = [*self.entries("start"), *self.entries("continue")]
        if self.real and (not started or started[-1]["config_hash"] != first.config_hash(self.made_from)):
            raise guard.NotAuthorised("the last start in the ledger was not made with this code and these inputs")
        super().step()

    def child(self, step: str) -> None:
        done = self.out / f"done/{step}.json"
        said = read_json(done) if done.exists() else {}
        if said.get("basis") == self.basis(step) and "made" in said and said["made"] != self.made(step):
            raise guard.Refused(f"what the step {step} wrote was changed or lost since")
        try:
            super().child(step)
            if "made" not in (said := read_json(done)):
                keep_json(done, {**said, "made": self.made(step)})
        except SystemExit as stop:
            if stop.code == 4:
                print("cause:", cause(max((self.out / "logs").glob(f"{step}_*"), key=lambda p: int(p.name.rpartition("_")[2])) / "log.txt"), flush=True)
            raise

    def price(self) -> Path:
        try:
            folder = super().price()
        except SystemExit:
            tried = self.kept / f"attempt{len(self.entries('books'))}"
            for name in BOOKS:
                if not (tried / name / "nav.parquet").exists():
                    print(f"cause of {name}:", cause(tried / name / "log.txt"), flush=True)
            raise
        if other := [why for name, (_, phase, _) in BOOKS.items() if (why := self.other_days(folder / name / "nav.parquet", phase))]:
            raise ValueError("the books have other days than their signals say: " + "; ".join(other))
        now, then = (pd.read_parquet(path)["nav"] for path in (folder / "first_0_8/nav.parquet", self.pinned(f"{read_json(self.pins)['folder']}/main_0_8/nav.parquet")))
        if n := int((now != then).sum()):
            raise ValueError(f"the evaluator is not that of the first round: its own list has another net value on {n} of {len(then)} days")
        return folder

    def twice(self) -> None:
        """Before the registration: whether two fits of the control on this machine agree to the last bit (section 5)."""
        if self.real or self.out.exists():
            raise guard.Refused("this is for a rehearsal, with a new --out")
        keep_json(self.out / "made_from.json", {**self.made_from, "files": self.files()})
        self.child("store")
        other = 0
        for year in TEST_YEARS:
            for n in (1, 2):
                self.child(f"control_{year}_{n}")
            with np.load(self.kept / f"control/{year}_1.npz") as one, np.load(self.kept / f"control/{year}_2.npz") as two:
                for model in (MAIN, "ridge"):
                    other += (n := int((one[model] != two[model]).sum()))
                    print(f"{year} {model}: {n} of {one[model].size} cells differ, at most by {np.abs(one[model] - two[model]).max():.2g}", flush=True)
        print("the control is the same bit for bit" if not other else "THE CONTROL IS NOT THE SAME TWICE: find out why before the registration")
        raise SystemExit(5 if other else 0)

    # -- the steps ------------------------------------------------------------------------
    def make_store(self) -> None:
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(self.pinned, read_json(self.pins)["files"]))
        symbols, sessions, given = self.store.symbols, self.store.sessions, self.made_from["inputs"]
        values = company.load(first.DATA, symbols, sessions, np.array(self.store["universe"]), {path: given[f"panel from {day}"] for day, path in fields.PANELS.items()})
        columns = ["symbol", "trade_date", "report_period"]
        said = {"items": second.add_items(self.store, values, second.quarters(pd.read_parquet(ITEMS, columns=columns), symbols, sessions),
                                          pd.read_parquet(REGISTERED, columns=[*columns, *second.ITEMS]))}
        if second.LONG in self.design.horizons:
            said["labels"] = second.add_long_label(self.store, first.DATA, first.LABELS, self.rehearsal)
        keep_json(self.out / "store.json", said)

    def make_year(self, year: int) -> None:
        accepted = [a["text"] for a in read_json(self.pinned(f"sealed/found/{year}.json"))[MAIN]["accepted"]]
        with np.load(self.pinned(f"sealed/scores/{year}.npz")) as own:
            before = {model: own[model] for model in (MAIN, "ridge")}
        scores, control = second.year_scores(self.store, year, accepted, before, self.design, self.device)
        keep_json(self.kept / f"found/{year}.json", {"accepted by the first round": accepted, "control": control})
        keep(self.kept / f"scores/{year}.npz", lambda p: np.savez(p, **scores))

    def make_control(self, year: int, n: int) -> None:
        """The main model of the first round, once alone as in its own round and once beside the models of this one."""
        texts = [a["text"] for a in read_json(self.pinned(f"sealed/found/{year}.json"))[MAIN]["accepted"]]
        out = scores(Training(self.store, year, self.device), {MAIN: texts} | ({"second": [*texts, *second.INPUTS]} if n == 2 else {}))
        keep(self.kept / f"control/{year}_{n}.npz", lambda p: np.savez(p, **{model: out[model] for model in (MAIN, "ridge")}))

    def scores(self, shape: tuple[int, int]) -> dict[str, np.ndarray]:
        """The first round's scores and the two new ones; in a rehearsal the random numbers its lists were made from, and others."""
        out, new = {}, lambda y: self.kept / f"scores/{y}.npz"
        for which, model, path in ((BEFORE, MAIN, lambda y: self.pinned(f"sealed/scores/{y}.npz")), (MAIN, MAIN, new), (FLAGS, FLAGS, new)):
            parts = []
            for year in TEST_YEARS:
                with np.load(path(year)) as own:
                    parts.append(own[model])
            out[which] = np.concatenate(parts, axis=1)
            if out[which].shape != shape or not np.isfinite(out[which]).all():
                raise ValueError("a score is missing")
        return out if self.real else {name: books.random_scores(shape, self.rehearsal + 100 * n) for n, name in enumerate(out)}

    def make_lists(self) -> None:
        beta, shapes = books.betas(self.store, self.device), {}
        whole, limits = self.scores(beta.shape), {}
        rise = second.styles(self.store, self.device, second.RISE)
        if self.design.styles:
            limits = {"tilts": second.styles(self.store, self.device), "slack": second.STYLE_SLACK}
        with ProcessPoolExecutor(6 if self.device == "cuda" else 4, mp_context=get_context("spawn")) as pool:
            again = pool.submit(books.lists, self.store, whole[BEFORE], beta, books.signal_days(self.store, 0))
            jobs = {f"{who}_{phase}": pool.submit(books.lists, self.store, whole[who], beta, books.signal_days(self.store, phase), **limits)
                    for who, phase in dict.fromkeys((who, phase) for who, phase, _ in BOOKS.values() if who != BEFORE)}
            rows = books.as_rows(self.store, again.result())
            if not rows.equals(pd.read_parquet(self.pinned("sealed/lists/main_0.parquet"))):
                raise ValueError("from its own scores the list of the first round does not come out again")
            keep(self.kept / f"lists/{BEFORE}_0.parquet", lambda p: rows.to_parquet(p, index=False))
            for name, job in jobs.items():
                try:
                    book = job.result()
                except NoList as impossible:
                    keep_json(self.kept / "no_list.json", {"book": name, "why": str(impossible)})
                    raise
                keep(self.kept / f"lists/{name}.parquet", lambda p, b=book: books.as_rows(self.store, b).to_parquet(p, index=False))
                shapes[name] = books.shape(self.store, book) | {f"mean tilt, {what}": float(x.mean()) for what, x in second.tilts(self.store, book, rise).items()}
                if limits:
                    tilts = second.largest_tilts(self.store, book, limits["tilts"])
                    shapes[name]["largest tilt"] = tilts
                    if max(tilts.values()) > second.STYLE_SLACK + 1e-6:
                        raise ValueError(f"a list lies outside the limit on the styles: {tilts}")
        keep_json(self.kept / "lists/shapes.json", shapes)

    # -- the verdict ------------------------------------------------------------------------------
    def judge(self, folder: Path) -> tuple[dict, str]:
        try:
            return self.weigh(folder)
        except Exception as error:               # nothing is in the ledger yet, so no figure may be on the console
            raise guard.Refused(f"the verdict was not reached\n{guard.places(error)}{without_figures(str(error))}") from None

    def weigh(self, folder: Path) -> tuple[dict, str]:
        def log(path: Path, who: str) -> pd.Series:
            return result.daily_log(pd.read_parquet(path)["nav"], first.CASH[EVERYONE if who == EVERYONE else "book"])

        before = read_json(self.pins)["folder"]
        r0 = {name: log(self.pinned(f"{before}/{name}/nav.parquet"), EVERYONE) for name in REUSED if name != "main_0_8"}
        own, earlier = {name: log(folder / name / "nav.parquet", who) for name, (who, _, _) in BOOKS.items() if who != BEFORE}, log(self.pinned(f"{before}/main_0_8/nav.parquet"), MAIN)
        if not self.real:                        # days turned round at random: the spread is real, the means say nothing
            def turned(daily: pd.Series, seed: int) -> pd.Series:
                return daily * np.random.default_rng([self.rehearsal, seed]).choice([-1.0, 1.0], len(daily))

            real, r0 = r0, {name: turned(daily, 1) for name, daily in r0.items()}
            beside = {name: f"{EVERYONE}_{phase}_{bps}" for name, (_, phase, bps) in BOOKS.items()}
            own = {name: r0[beside[name]] + turned(result.difference(daily, real[beside[name]]), 2) for name, daily in own.items()}
            earlier = r0[f"{EVERYONE}_0_8"] + turned(result.difference(earlier, real[f"{EVERYONE}_0_8"]), 3)
        strategy, everyone, trials = own["main_0_8"], r0[f"{EVERYONE}_0_8"], self.ledger.family_count(self.family)
        excess, also = result.difference(strategy, everyone), self.ledger.family_count(FAMILY_SLOW_FUNDAMENTALS)
        found, shapes = result.interval(excess), read_json(self.kept / "lists/shapes.json")
        gates = result.gates(strategy, everyone, dear=(own["main_0_15"], r0[f"{EVERYONE}_0_15"]), trials=trials, capital=first.CASH["book"],
                             phases={p: result.difference(own[f"main_{p}_8"], r0[f"{EVERYONE}_{p}_8"]) for p in first.PHASES[1:]},
                             turnover=read_json(folder / "main_0_8/result.json")["turnover"], lists=shapes["main_0"])
        growth_gap = result.yearly_growth(strategy) - result.yearly_growth(everyone)
        verdict = result.verdict(found["low"], found["high"], growth_gap, all(g["pass"] for g in gates.values()))
        return {"after the first round's verdict": read_json(self.pins)["verdict"], "net excess a year, pp": found,
                "difference of yearly growth, pp": growth_gap, "trials": trials, "gates": gates,
                "less the first round's main model, pp (decides nothing)": result.interval(result.difference(strategy, earlier)),
                "contribution of the items: less the model with their missing flags alone, pp (decides nothing)": result.interval(result.difference(strategy, own["flags_0_8"])),
                "described": {"main": result.describe(strategy, everyone), "flags": result.describe(own["flags_0_8"], everyone), "lists": shapes,
                              f"deflated Sharpe ratio at N = {trials + also}, with the trials on the company items": result.deflated(excess, trials + also)},
                "folder": str(folder), "net values": {name: hash_file(folder / name / "nav.parquet") for name in BOOKS}}, verdict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["pin", "check", "run", "twice", "step", "book"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path, default=FIRST, help="folder of the first round")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: for a rehearsal")
    parser.add_argument("--rehearsal", type=int, metavar="SEED")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--because", help="what error of the program was corrected since the start (section 10)")
    parser.add_argument("--name", help="step or book, for the child processes")
    parser.add_argument("--made-from", type=Path, help="hashes the parent has computed, for the child processes")
    args = parser.parse_args(argv)
    getattr(Study(args), args.command)()


if __name__ == "__main__":
    main()
