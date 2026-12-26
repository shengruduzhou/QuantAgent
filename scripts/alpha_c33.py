#!/usr/bin/env python3
"""Runner of ALPHA_C33 (docs/research/preregistrations/ALPHA_C33_preregistration.md).

  check   say what keeps the study from running
  run     all steps in order, each in a process of its own: inputs, null, searches, lists, books, verdict. A finished step
          is kept, so an interrupted run goes on where it stopped. After a corrected error of the program it goes on only with
          --because REASON, which the ledger keeps; twice at most. No figure is shown before the verdict is in the ledger, and
          nobody opens sealed/ before that: what the searches found in one training window tells of earlier test years

Until the pre-registration is REGISTERED with the hash of every input, only ``--rehearsal SEED --ledger FILE`` runs: labels
are artificial, searches small, and the books hold random lists, so that no formula meets a real return.
"""
from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from functools import cached_property
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]      # first, whatever PYTHONPATH names

from quantagent.research import alpha_steps as steps  # noqa: E402  first: what it loads is the code of the searches

SEARCH_CODE = {m.__file__ for name, m in list(sys.modules.items()) if name.split(".")[0] == "quantagent" and getattr(m, "__file__", None)}

import fund_c33 as guard  # noqa: E402  the same seals and checks as the fundamentals test
from e1_econ_test import ALPHA_FEATURES, BASE_FEATURES, GTJA_FEATURES  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import fields  # noqa: E402
from quantagent.factors.formula import parse  # noqa: E402
from quantagent.portfolio.limited_selection import NoList  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_result as result  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord, config_hash, current_git_hash  # noqa: E402

DATA = Path("/home/shanhefu/QuantAgent/runtime/data")
LEDGER = DATA.parent / "state/trial_ledger.jsonl"
FLOWS, PANEL = DATA / "u0/flows/v1", DATA / fields.PANELS["2016-01-04"]
GOLD = PANEL.parent                              # one version of the panel for prices, labels, library and evaluator
LABELS, CALENDAR = GOLD / "dataset.parquet", DATA / "u0/alpha_c33/trading_calendar.parquet"        # a copy: the daily job rewrites the original
FLOW_TABLES = ("margin", "block_trades", "unusual", "institutions", "holders")
CHECKS = {FLOWS / "checks.json": FLOW_TABLES, (DATA / fields.MINUTES).parent / "checks.json": ("minute bars",)}      # the data gates of section 2
LIBRARY = {GOLD / "scoring_panel.parquet": BASE_FEATURES, GOLD / "factors_alpha101.parquet": ALPHA_FEATURES, GOLD / "factors_gtja191.parquet": GTJA_FEATURES}
CARDS, MOST_CARDS = REPO / "configs/alpha_c33_cards.csv", 60
DOC = REPO / "docs/research/preregistrations/ALPHA_C33_preregistration.md"

RUN_ID = "ALPHA_C33:round1"
WINDOW = {"start": "2019-01-01", "end": steps.LAST_DAY}
MODELS = ("main", "prices", "library", "cards", "ridge")       # one trial each
EVERYONE, PHASES = "everyone", range(steps.EVERY)               # the benchmark; the main book is phase 0
CASH = {"book": 3e7, EVERYONE: 1e9}
CORRECTIONS = 2                                  # of the program, after the start
VARIANT = "C_flags_eligible_delay1"
#: name -> (whose list, rebalancing phase, slippage in bps)
BOOKS = {f"{who}_{phase}_{bps}": (who, phase, bps) for who, phase, bps in [
    *((who, 0, bps) for bps in (8, 15) for who in ("main", EVERYONE)), *((who, phase, 8) for phase in PHASES[1:] for who in ("main", EVERYONE)),
    *((who, 0, 8) for who in MODELS[1:])]}
REHEARSAL = steps.Size(formulas=250, batch=20)


def keep(path: Path, write: Callable[[Path], None]) -> None:
    """Whole or not at all: an interrupted step leaves nothing that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name("new_" + path.name)
    write(new)
    new.replace(path)


def keep_json(path: Path, content: object) -> None:
    keep(path, lambda p: p.write_text(json.dumps(content, indent=1, ensure_ascii=False, default=float)))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def cards() -> dict[str, int]:
    """Formula -> direction."""
    table = pd.read_csv(CARDS)
    out = {parse(text).text: int(way) for text, way in zip(table["formula"], table["direction"])}
    if len(table) > MOST_CARDS or len(out) < len(table) or not set(out.values()) <= {1, -1}:
        raise ValueError(f"at most {MOST_CARDS} different cards, each with direction 1 or -1")
    return out


class Study:
    #: what a later round has of its own (scripts/alpha_c34.py); the properties are read at every call
    script, run_id, models, at_a_time = "alpha_c33", RUN_ID, MODELS, (4, 2)    # a list takes 11 GB of memory, the benchmark 21
    doc, wanted, checks = property(lambda self: DOC), property(lambda self: BOOKS), property(lambda self: CHECKS)

    def __init__(self, args: argparse.Namespace):
        self.args, self.rehearsal, self.out = args, args.rehearsal, args.out.resolve()
        self.real = self.rehearsal is None
        self.size = steps.Size() if self.real else REHEARSAL
        self.store, self.kept = steps.Store(self.out / "store"), self.out / "sealed"
        if args.made_from and args.command not in ("step", "book"):
            raise guard.Refused("--made-from is for the child processes")
        if foreign := guard.foreign_modules():
            raise guard.Refused("modules from another checkout are loaded: " + ", ".join(foreign[:3]))
        if self.real:
            if args.ledger or (os.environ.get("QUANTAGENT_HOME") and args.command not in ("step", "book")):       # those have a home in the seal
                raise guard.Refused("the study uses the ledger of section 11: no --ledger, and QUANTAGENT_HOME unset")
            if guard.ledger_path(self.doc.read_text()) != LEDGER:
                raise guard.Refused(f"section 11 names another ledger than {LEDGER}")
            self.ledger = TrialLedger(LEDGER)
        elif not args.ledger or "runtime" in args.ledger.resolve().parts:
            raise guard.Refused("a rehearsal needs a --ledger file of its own, outside runtime")
        else:
            self.ledger = TrialLedger(args.ledger.resolve())
        self.family = FAMILY_ALPHA_DISCOVERY if self.real else FAMILY_ALPHA_DISCOVERY + "_rehearsal"

    # -- what the study rests on ------------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        pit = DATA / "u0/pit"
        return {**{f"panel from {day}": DATA / path for day, path in fields.PANELS.items()}, "labels": LABELS,
                "base features": GOLD / "scoring_panel.parquet", "alpha101": GOLD / "factors_alpha101.parquet", "gtja191": GOLD / "factors_gtja191.parquet",
                "share capital": pit / "share_capital/share_capital.parquet", "industry": pit / "industry_sw/industry_sw.parquet",
                "security master": DATA / "u0/security_master.parquet", "trading calendar": CALENDAR,
                **{name: FLOWS / f"{name}.parquet" for name in FLOW_TABLES},
                "minute bars": DATA / fields.MINUTES, "quarantine": REPO / "configs/quarantined_windows.json", "cards": CARDS}

    def files(self) -> dict[str, list[int]]:
        """Size and time of every input: whether one was changed since is seen without reading it again."""
        return {name: [path.stat().st_size, path.stat().st_mtime_ns] if path.exists() else [] for name, path in self.inputs().items()}

    def code(self) -> dict[str, str]:
        files = [*sorted((REPO / "src").rglob("*.py")), *(REPO / "scripts" / f"{n}.py" for n in ("alpha_c33", "fund_c33", "e1_econ_test", "baseline_protocol"))]
        return {str(path.relative_to(REPO)): hash_file(path) for path in files}

    @cached_property
    def made_from(self) -> dict:
        """Everything the results follow from. Hashing the inputs takes a minute, so the parent hands it to its children."""
        if self.args.made_from:
            given = read_json(self.args.made_from)
            if given.pop("files") != self.files() or given["code"] != self.code():
                raise guard.Refused("an input or the code was changed since the run was started")
            return given
        with ThreadPoolExecutor(6) as pool:
            hashes = dict(zip(self.inputs(), pool.map(lambda p: hash_file(p) if p.exists() else "", self.inputs().values())))
        return {"inputs": hashes, "code": self.code(), "size": asdict(self.size), "rehearsal": self.rehearsal,
                "library": [name for names in LIBRARY.values() for name in names],
                "versions": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "scipy", "pyarrow", "torch", "lightgbm")}}}

    def basis(self, step: str) -> str:
        """What must be the same for a finished step to be kept: for the searches all but the code they do not use."""
        code = self.made_from["code"]
        if step != "lists":
            here = [inspect.getsource(part) for part in (Study.make_store, Study.make_null, Study.make_year, cards, keep, keep_json)]
            code = {**{name: digest for name, digest in code.items() if str(REPO / name) in SEARCH_CODE}, "of this file": here}
        return config_hash({**self.made_from, "code": code})

    def problems(self) -> list[str]:
        """What keeps the study from running; empty when nothing does."""
        text, given = self.doc.read_text(), self.made_from["inputs"]
        found = guard.unregistered(text, given) + guard.ledger_continues(text, self.ledger)
        panels = {name: digest for name, digest in given.items() if name.startswith("panel")}
        for path, names in self.checks.items():
            said = read_json(path) if path.exists() else {}
            passed = said.get("tables", {}) if said.get("passed") is True and said.get("panels") == panels else {}
            found += [f"the data gates of section 2 have not passed for this file against these panels: {name}" for name in names if not given[name] or passed.get(name) != given[name]]
        if subprocess.run(["git", "status", "--porcelain", "--", str(self.doc), "src", "scripts", "configs", "tests"], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout:
            found.append("the text or the code has changes that are not committed")
        return found

    def entries(self, kind: str) -> list[dict]:
        return [r for r in self.ledger.read(self.family) if r["trial_id"].split("#")[0] == f"{self.run_id}:{kind}"]

    def log(self, kind: str, metrics: dict, outcome: str) -> None:
        self.ledger.record_trials([TrialRecord(self.family, f"{self.run_id}:{kind}#{len(self.entries(kind)) + 1}", f"scripts/{self.script}.py run", current_git_hash(),
                                               config_hash(self.made_from), WINDOW, metrics, outcome, trials=0)])

    # -- the whole ----------------------------------------------------------------------
    def check(self) -> None:
        for problem in self.problems():
            print("-", problem)

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = self.ledger.path.with_suffix(".alpha_c33.lock")                 # one run for each ledger, whatever its --out
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise guard.Refused("the study is running already") from None
            if self.entries("verdict"):
                raise guard.Refused("this round has its verdict in the ledger; there is no second run")
            files = self.files()                 # before the hashes, so that no change falls between the two
            if self.real and (problems := self.problems()):
                raise guard.Refused("the pre-registration does not allow this: " + "; ".join(problems))
            self.begin()
            keep_json(self.out / "made_from.json", {**self.made_from, "files": files})
            for step in self.steps():
                self.child(step)
            self.log("verdict", *self.judge(self.price()))
            verdict = self.entries("verdict")[-1]
            keep_json(self.out / "verdict.json", verdict)
            print(json.dumps({"verdict": verdict["verdict"], **verdict["metrics"]}, indent=1, ensure_ascii=False))

    def begin(self) -> None:
        """The first call reserves the trials; a later one needs the code and versions of the last, or a reason, and always the first one's text and inputs."""
        now, before, told = config_hash(self.made_from), [*self.entries("start"), *self.entries("continue")], self.entries("rules")
        changed = bool(before) and before[-1]["config_hash"] != now
        rules = config_hash({"text": [guard.section(self.doc.read_text(), n) for n in range(1, 11)], "inputs": self.made_from["inputs"]})
        if told and told[0]["metrics"]["sections 1 to 10 and inputs"] != rules:
            raise guard.Refused("sections 1 to 10 of the text or an input were changed after the start; only errors of the program may be corrected")
        if not told:                             # first: a run killed after its start must find them
            self.log("rules", {"sections 1 to 10 and inputs": rules}, "registered")
        if not before:
            self.ledger.begin_run(self.family, run_id=self.run_id, command=f"scripts/{self.script}.py run", git_hash=current_git_hash(), config_hash=now,
                                  window=WINDOW, planned_trials=len(self.models))
            return
        if changed and not self.args.because:
            raise guard.Refused("the code or the versions are not those the ledger names; after a corrected error of the program give --because REASON")
        elif changed and len(before) > CORRECTIONS:
            raise guard.Refused(f"the program was corrected {CORRECTIONS} times already")
        elif changed:
            self.log("continue", {"because": self.args.because, "instead of": before[-1]["config_hash"]}, "corrected")
        elif self.args.because:
            raise guard.Refused("nothing has changed since the last start")

    def steps(self) -> Iterator[str]:
        yield "store"
        for window, repetitions in zip(steps.NULL_YEARS, self.size.repetitions):
            yield from (f"null_{window}_{batch}" for batch in range(repetitions // self.size.batch))
        yield from (f"year_{year}" for year in steps.TEST_YEARS)
        yield "lists"

    def command(self, what: str, name: str) -> list[str]:
        rehearsal = [] if self.real else ["--rehearsal", str(self.rehearsal), "--ledger", str(self.ledger.path)]
        return [sys.executable, str(REPO / f"scripts/{self.script}.py"), what, "--name", name, "--out", str(self.out), "--made-from", str(self.out / "made_from.json"),
                *rehearsal]

    def child(self, step: str) -> None:
        """One step in its own process, which gives the graphics card back when it ends."""
        done = self.out / f"done/{step}.json"
        if done.exists():
            if read_json(done)["basis"] == self.basis(step):
                return
            self.set_aside(step, done)           # made before a correction: once more, and the old result stays
        if step == "lists":                      # what an earlier try found does not count for this one
            (self.kept / "no_list.json").unlink(missing_ok=True)
        began, number = time.time(), len(list((self.out / "logs").glob(f"{step}_*"))) + 1
        if code := guard.sealed(self.command("step", step), self.out / f"logs/{step}_{number}"):
            if step == "lists" and (why := self.kept / "no_list.json").exists():
                self.log("verdict", read_json(why), "BLOCKED")
                print("BLOCKED: no list meets the limits of section 6; this round has no verdict and its trials count")
                raise SystemExit(3)
            print(f"{step}: exit code {code}; see logs/{step}_{number}/log.txt", flush=True)
            raise SystemExit(4)
        keep_json(done, {"basis": self.basis(step), "seconds": round(time.time() - began)})
        print(f"{time.strftime('%m-%d %H:%M')} {step}: done in {time.time() - began:.0f} s", flush=True)

    def set_aside(self, step: str, done: Path) -> None:
        """What a step made before a correction, into a folder of its own: nothing is overwritten or lost."""
        what, _, number = step.partition("_")
        made = {"store": [], "null": [self.kept / f"null/{number}.json"], "year": [self.kept / f"found/{number}.json", self.kept / f"scores/{number}.npz"],
                "lists": sorted((self.kept / "lists").glob("*"))}[what]                   # the store follows from its inputs
        to = self.kept / "superseded" / read_json(done)["basis"][:12] / step
        to.mkdir(parents=True, exist_ok=True)
        for path in (*filter(Path.exists, made), done):
            path.replace(to / path.name)

    def step(self) -> None:
        if self.real and (not self.entries("start") or guard.unregistered(self.doc.read_text(), self.made_from["inputs"])):
            raise guard.NotAuthorised("the ledger holds no start of this round, or the text is not registered")
        what, *numbers = self.args.name.split("_")
        getattr(self, f"make_{what}")(*map(int, numbers))

    # -- the steps ------------------------------------------------------------------------
    def make_store(self) -> None:
        steps.fill(self.store, DATA, FLOWS, LABELS, LIBRARY, CALENDAR, self.rehearsal)

    def make_null(self, window: int, batch: int) -> None:
        keep_json(self.kept / f"null/{window}_{batch}.json", steps.Training(self.store, window).null(self.size, batch))

    def make_year(self, year: int) -> None:
        null: dict[int, list[float]] = {w: [] for w in steps.NULL_YEARS}
        for window, repetitions in zip(steps.NULL_YEARS, self.size.repetitions):
            for batch in range(repetitions // self.size.batch):
                null[window] += json.loads((self.kept / f"null/{window}_{batch}.json").read_text())
        found, scores = steps.models(self.store, year, null, cards(), self.size)
        keep_json(self.kept / f"found/{year}.json", found)
        keep(self.kept / f"scores/{year}.npz", lambda p: np.savez(p, **scores))

    def scores(self, shape: tuple[int, int]) -> dict[str, np.ndarray]:
        """What the lists are made from. In a rehearsal random numbers: no score that a formula has part in meets a real price."""
        parts: dict[str, list[np.ndarray]] = {model: [] for model in MODELS}
        for year in steps.TEST_YEARS:
            with np.load(self.kept / f"scores/{year}.npz") as own:
                for model in MODELS:
                    parts[model].append(own[model])
        whole = {model: np.concatenate(years, axis=1) for model, years in parts.items()}
        if any(s.shape != shape or not np.isfinite(s).all() for s in whole.values()):
            raise ValueError("a score is missing")
        return whole if self.real else {model: books.random_scores(shape, self.rehearsal + n) for n, model in enumerate(MODELS)}

    def make_lists(self) -> None:
        beta, first = books.betas(self.store), self.store.windows[steps.TEST_YEARS[0]].test[0]
        whole = self.scores(beta.shape)
        wanted, shapes = sorted({(who, phase) for who, phase, _ in BOOKS.values()}), {}
        with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
            jobs = {(who, phase): pool.submit(books.lists, self.store, whole[who], beta, books.signal_days(self.store, phase))
                    for who, phase in wanted if who != EVERYONE}
            for who, phase in wanted:
                try:
                    book = {int(t): books.eligible(self.store, t) for t in books.signal_days(self.store, phase)} if who == EVERYONE else jobs[who, phase].result()
                except NoList as impossible:
                    keep_json(self.kept / "no_list.json", {"book": f"{who}_{phase}", "why": str(impossible)})
                    raise
                keep(self.kept / f"lists/{who}_{phase}.parquet", lambda p, b=book: books.as_rows(self.store, b).to_parquet(p, index=False))
                shapes[f"{who}_{phase}"] = books.shape(self.store, book)
        keep_json(self.kept / "lists/shapes.json", {"first session": str(self.store.sessions[first].date()), **shapes})

    # -- pricing: a ledger entry first, then the child processes ------------------------------
    def price(self) -> Path:
        folder = self.kept / f"attempt{len(self.entries('books')) + 1}"
        folder.mkdir(parents=True, mode=0o700)
        self.log("books", {"folder": str(folder), "lists": {p.stem: hash_file(p) for p in sorted((self.kept / "lists").glob("*.parquet"))}}, "started")
        codes = {}
        for everyone, at_a_time in zip((False, True), self.at_a_time):
            names = [name for name, (who, _, _) in self.wanted.items() if (who == EVERYONE) is everyone]
            with ThreadPoolExecutor(at_a_time) as pool:
                codes |= dict(zip(names, pool.map(lambda name: guard.sealed(self.command("book", name), folder / name), names)))
        if any(codes.values()):
            print("a book was not priced; its output is sealed and no figure was shown:", {k: v for k, v in codes.items() if v})
            raise SystemExit(4)
        return folder

    def book(self) -> None:
        """Child process: one list through the canonical evaluator, variant C; everything goes to the sealed folder."""
        (who, phase, bps), order = self.wanted[self.args.name], self.entries("books")
        names = self.kept / f"lists/{who}_{phase}.parquet"
        if not order or order[-1]["config_hash"] != config_hash(self.made_from) or order[-1]["metrics"]["lists"].get(names.stem) != hash_file(names):
            raise guard.NotAuthorised("the last ledger entry does not name this list with these inputs and this code")
        if self.real and guard.unregistered(self.doc.read_text(), self.made_from["inputs"]):
            raise guard.NotAuthorised("the text is not registered")
        out = Path(order[-1]["metrics"]["folder"]) / self.args.name
        if (out / "nav.parquet").exists():
            raise guard.NotAuthorised(f"{out} was priced already")
        guard.only_to_the_log(out)
        import baseline_protocol

        rows = pd.read_parquet(names)
        if n := books.not_bought(rows, PANEL):
            raise RuntimeError(f"the evaluator would leave out {n} listed names")
        kept: dict = {}
        res = baseline_protocol.evaluate(str(names), top_k=None, start=str(rows["trade_date"].min().date()), end=steps.LAST_DAY, slippage_bps=float(bps),
                                         variants=[VARIANT], panel_path=str(PANEL), initial_cash=CASH[EVERYONE if who == EVERYONE else "book"], keep_results=kept)
        kept[VARIANT].trades.to_parquet(out / "trades.parquet")
        keep_json(out / "result.json", {"turnover": kept[VARIANT].metrics.turnover, "evaluator": json.loads(json.dumps(res, default=str))})
        kept[VARIANT].nav.rename("nav").to_frame().to_parquet(out / "nav.parquet")

    # -- the verdict ------------------------------------------------------------------------------
    def judge(self, folder: Path) -> tuple[dict, str]:
        log = {name: result.daily_log(pd.read_parquet(folder / name / "nav.parquet")["nav"], CASH[EVERYONE if who == EVERYONE else "book"])
               for name, (who, _, _) in BOOKS.items()}
        strategy, everyone, trials = log["main_0_8"], log[f"{EVERYONE}_0_8"], self.ledger.family_count(self.family)
        models = {model: result.difference(log[f"{model}_0_8"], everyone) for model in MODELS}
        found = result.interval(models["main"])
        gates = result.gates(strategy, everyone, dear=(log["main_0_15"], log[f"{EVERYONE}_0_15"]), trials=trials, capital=CASH["book"],
                             phases={p: result.difference(log[f"main_{p}_8"], log[f"{EVERYONE}_{p}_8"]) for p in PHASES[1:]},
                             turnover=read_json(folder / "main_0_8/result.json")["turnover"], lists=read_json(self.kept / "lists/shapes.json")["main_0"])
        growth_gap = result.yearly_growth(strategy) - result.yearly_growth(everyone)
        verdict = result.verdict(found["low"], found["high"], growth_gap, all(g["pass"] for g in gates.values()))
        sources = result.interval(result.difference(strategy, log["prices_0_8"]))
        formulas = {year: read_json(self.kept / f"found/{year}.json") for year in steps.TEST_YEARS}
        return {"net excess a year, pp": found, "difference of yearly growth, pp": growth_gap, "trials": trials, "gates": gates,
                "with the new sources less without, pp": {**sources, "useful": sources["low"] > 0},
                "described": {"main": result.describe(strategy, everyone), "probability of overfitting, five models": result.overfitting(models), "other models": {m: result.interval(models[m]) for m in MODELS[1:]},
                              "formulas accepted": {year: {m: len(f[m]["accepted"]) for m in ("main", "prices", "cards")} for year, f in formulas.items()}},
                "folder": str(folder), "net values": {name: hash_file(folder / name / "nav.parquet") for name in BOOKS}}, verdict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "run", "step", "book"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearsal", type=int, metavar="SEED")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--because", help="what error of the program was corrected since the start (section 10)")
    parser.add_argument("--name", help="step or book, for the child processes")
    parser.add_argument("--made-from", type=Path, help="hashes the parent has computed, for the child processes")
    args = parser.parse_args(argv)
    getattr(Study(args), args.command)()


if __name__ == "__main__":
    main()
