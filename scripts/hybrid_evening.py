#!/usr/bin/env python3
"""The hybrid model of ALPHA_C37 on one evening.

  keep     --study FOLDER --first FOLDER --calibration FILE --year 2025 --out NEW
           the four learners of the main model of that year, fitted once more from the study's own inputs by the registered functions, in plain files; before the manifest is written they are
           read back, score every day of the year, and are held against the study's own scores. Unless every score is the study's, bit for bit, there is no manifest.json but a
           manifest.refused.json with what differs, the program ends with 1, and nothing scores with that model
  inputs   --day 2025-08-29 (--model KEPT | --study FOLDER --year 2025) --out NEW [--more FILE]
           everything the model is given on that evening, from the raw tables as they were known at 22:00. --model or --study says which columns and formulas it reads. The builders run one after
           the other, each in a process of its own; one that has finished is not run again after a stop if its raw files and its code are still the same. For a day after the end
           of the registered files --more names what goes on with each raw table (``hybrid_evening_tables``); the day is refused if a table is not named or does not reach it.
           The manifest.json in the folder of FILE says who lacks an industry or a number of shares though the source has it (fifth supplement, (8)): they, and who lacks a bar or a state, are not scored.
           Such a day takes no --study, and as --model only the one that configs/hybrid_evening_model.json names; with --book a refusal is written down
  compare  --inputs DAY --study FOLDER --first FOLDER [--year 2025]
           that, cell by cell, against what the study has stored for the day, in the columns and formulas that the study itself names; the answer is compared.json in DAY. It ends with 1
           when something differs or is absent that rule 1 (ALPHA_C37 section 12) does not allow
  ask      --inputs DAY [--reference FILE] [--say FILE.json] [--rehearse]
           may this evening be scored? Rule 3 of section 12: score, score with marks, or no score, with the reasons in Chinese and English. An evening after the study is asked from 22:00 until 09:15 of
           the next session, China time, as often as one likes, and with --book: every try is written down. Once it has been scored it takes no other inputs. --say writes the answer into a new file, also
           when it is a refusal: day, rehearsal, score, against, marks, told, every sentence as a pair zh and en; inputs, score and list know it too. --rehearse answers for any session that the tables
           reach and at any hour, writes into no book and says that it is a rehearsal; no other command knows it or reads what it has written
  year     --model KEPT --study FOLDER --first FOLDER [--each-day] [--out NEW]
           before the first evening, on the card of the kept model: its scores of every day of its test year with the formulas as the evenings compute them (fifth supplement, (2)), and the ranks that the
           study's model was given for the formulas on the edge; first it shows that these are they, by the study's scores, bit for bit. They go beside the kept model, into KEPT_by_the_rule, and the sha256
           of the manifest there into configs/hybrid_evening_model.json. --each-day holds every day of that year, computed alone on this machine, against that file and against the study (points (3) and
           (4)): on the card of the kept model for rule 1, and again after a change of card or library. --out then takes the numbers; 1 at the end when a day is not within the limits
  score    --model KEPT --inputs DAY --out NEW [--study FOLDER --first FOLDER]
           score and ranks of each stock, and what each group of inputs gives to each learner, if rule 3 lets the evening be scored; with --study the two comparisons of the fifth supplement, (3), for the
           file of ``year`` must be there, and 1 at the end when more places have moved in one of them than rule 1 allows. What the rule itself changes against the study's scores is only told
  list     --model KEPT --inputs DAY --book FOLDER
           the 250 names of a signal day by the registered programme, going on from the last list of the book, in a folder that is written once and a line in the book's ledger.
           A stock of the last list that cannot be scored only because its ex-day is not settled stays without a score (``kept``); without a beta it
           leaves the list and is named (``not kept``). Only for the present evening: another day than the newest session of the tables, or one whose evening is over, is refused, and so is a day that is no signal day. A second time it computes the evening again:
           with the same files the ledger gets a line THE SAME AGAIN (among the tries), with another one the line VOID (among the lists): from then on the evening counts as one without a list
           Without THE SAME AGAIN it is no list for any reader. A second computation that the machine has cut short may be made after the evening, from the same inputs, until 22:00 of the next signal
           day; the list of that day writes VOID, with the reason, for an earlier evening that has neither by then
  late     --inputs DAY --more FILE --book FOLDER
           after the next complete fetch: for how many stocks the trades of large shareholders that were entered late change the columns of the evening of the last list; the list stays
  reference  --study FOLDER --first FOLDER --out NEW.json [--year 2025, whose formulas]
           the figures that rule 3 needs, from the study's own inputs: the lowest coverage of each column on its days, and where the days lie on which each report was first public

How inputs, ask, score and list end, for the command that runs the evening:
  0  done: the inputs are made; the evening may be scored; it is scored; its list is written, or was computed again, every bit as it was
  1  an error: nothing is known of the evening but that the program did not do what it should; the traceback or the last line says why
  2  the command line is wrong
  3  refused by rule 3; the evening may be asked again with more data until 09:15 of the next session
  4  refused for now: the tables do not go on to the evening or hold less than they should, files were replaced meanwhile,
     the card could not be opened, is full or reported an error before the score was written, the versions of the libraries could not be read, or it is not yet 22:00; the same again later
  5  refused, and the evening is over: it gets no score and no list any more, and the last list stays
  6  refused: no signal day; the last list stays
  7  list alone: scored, but no list is within the limits; this is written, and the last list stays
  8  refused until somebody changes something: no decision of the owner, or its last day is past; a text of the rules that is not there or that the program does not know; a rule of
     the book that is gone or reads otherwise; other reference figures, rules or model than those that were committed, or another model than an evening was scored with; no word beside the later tables on who
     lacks an industry or a number of shares though the source has it; another machine than that of the model; other registered files than those of its study; other inputs than those that were
     scored; the same inputs gave another result, and the evening is void; a time that is later than now; no book, another folder than <runtime>/paper/hybrid_evening, or one of whose folders and lines one is missing
128 + the signal (137, 143): a signal ended this program, or one that it had started, as the system does when memory runs out; the same again

Every refusal of an evening after the study is a line in the ledger of its book, but for one: a folder that may not be the book gets none.

Days after 2025-08-29 are refused unless the owner has decided (configs/hybrid_evening.json). Nothing of the study is written to, and no file of its registration is changed.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO)]      # first, whatever PYTHONPATH names

import alpha_c37 as runner  # noqa: E402  it sets what the card needs before it is first used
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from quantagent.data.manifest import hash_file, utc_now_iso  # noqa: E402
from quantagent.factors import company_items as ci  # noqa: E402
from quantagent.factors import published_items as pi  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from quantagent.research import hybrid_evening_card as cards  # noqa: E402
from quantagent.research import hybrid_evening_formulas as by_rule  # noqa: E402
from quantagent.research import hybrid_evening_list as lists  # noqa: E402
from quantagent.research import hybrid_evening_rules as rules  # noqa: E402
from quantagent.research import hybrid_evening_tables as tables  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research.alpha_steps import TEST_YEARS, TRAINING_FROM  # noqa: E402
from quantagent.research.trial_ledger import config_hash, current_git_hash  # noqa: E402
from scripts import u0_company_items as company  # noqa: E402
from scripts import u0_library_cuts as cuts  # noqa: E402
from scripts import u0_published_items as published  # noqa: E402
from scripts.u0_cut_days import aside, code_files, unchanged, usage, write_json  # noqa: E402

first, read_json, instead = runner.first, runner.read_json, runner.instead
DECISION, MODEL = REPO / "configs/hybrid_evening.json", REPO / "configs/hybrid_evening_model.json"
SCORES, COMPARED, MANIFEST, DAY = "scores.parquet", "compared.json", "manifest.json", "inputs.npz"
REFUSED, REFERENCE, PARTS_OF = "manifest.refused.json", REPO / "configs/hybrid_evening_reference.json", "contributions.parquet"
DOC = REPO / "docs/research/preregistrations/ALPHA_C37_preregistration.md"
#: what allows the lists of the evenings after the study: its status, and the model that it names
LIST_DOC, IN_FORCE = DOC.with_name("LIST_C37_preregistration.md"), "REGISTERED"
DAILY = first.DATA / "u0/pit/trading_calendar.parquet"          # the calendar that the daily job keeps; ``first.CALENDAR`` is the registered copy of it
IN_CHINA = "Asia/Shanghai"


def raw_tables(day: pd.Timestamp, more: Path | None = None) -> evening.Raw:
    """The registered tables and, for a day after their end alone, those that go on, with the calendar as it is now; refused unless they all reach the day."""
    raw = evening.Raw(first.DATA, first.FLOWS, first.CALENDAR, read_json(DECISION))
    evening.may_read(day, raw.decision)
    if day > raw.end:
        raw = replace(raw, calendar=DAILY, more=tables.read_more(read_json(more)) if more else {})
        tables.not_from_the_future(raw.more, now().tz_convert(IN_CHINA).tz_localize(None))
        registered = replace(raw, calendar=first.CALENDAR).sessions
        if not registered[registered <= raw.end].equals(raw.sessions[raw.sessions <= raw.end]):
            raise evening.Refused(f"{DAILY} has other sessions up to {raw.end.date()} than the registered copy")
    tables.check(raw, day)
    return raw


def after_the_study(said: Mapping) -> bool:
    """Whether the rules for an evening bind in full: by its day, and by the later tables that it was made from."""
    return pd.Timestamp(said["day"]) > tables.END or said["newest session of the later tables"] is not None


class Ended(SystemExit):
    """The end of the program with its own code; what it says goes to the error output."""

    def __init__(self, text: str, code: int):
        super().__init__(text)
        self.code = code


def not_by_a_signal(who: str, code: int, last: str = "") -> None:
    """Fourth supplement, (10): what a signal has ended, as the system does when memory runs out, is tried again. ``code``: of a program that we started, whether it was ended itself or says so of one of its own."""
    if code < 0 or code > 128:
        code = abs(code) % 128
        print(text := f"{who} was ended by signal {code}{': ' + last if last else ''}", file=sys.stderr, flush=True)
        raise Ended(text, 128 + code)


def committed(*paths: Path) -> None:
    """What binds an evening stands in the repository as it was last committed."""
    for path in paths:
        name = path.resolve().relative_to(REPO).as_posix() if path.resolve().is_relative_to(REPO) else None
        kept = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{name}"], capture_output=True) if name else None
        if kept:
            not_by_a_signal("git", kept.returncode)
        if kept is None or kept.returncode or kept.stdout != path.read_bytes():
            raise evening.Refused(f"{path} is not as it was committed")


@contextmanager
def alone(out: Path) -> Iterator[None]:
    """One program at a time writes ``out``: they would share its unfinished folder. The lock goes with the process, however that ends."""
    out.parent.mkdir(parents=True, exist_ok=True)
    path = out.with_name(f".{out.name}.lock")
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ours = path.stat().st_ino == os.fstat(lock.fileno()).st_ino                     # the one before us may just have taken the file away
        except OSError:
            ours = False
        if not ours:
            raise SystemExit(f"another run is writing {out}")
        try:
            yield
        finally:
            path.unlink()


# -- the builders of one evening ---------------------------------------------------------------------------

def append(target: Path, more: Sequence[Path], moment: pd.Timestamp) -> None:
    """Behind the rows of one table those of the files that go on with it, as far as they were known at ``moment``."""
    if not more:
        return
    whole = target.with_suffix(".whole")
    with pq.ParquetWriter(whole, pq.ParquetFile(target).schema_arrow) as writer:
        for source in (target, *more):
            for batch in pq.ParquetFile(source).iter_batches(1 << 20, columns=writer.schema.names):
                writer.write_batch(batch.filter(pa.array(cuts.known(batch.column("available_at"), moment))).cast(writer.schema))
    os.replace(whole, target)


#: the files of the panel builder from which values come, by their names there, with the tables that go on
OF_THE_LIBRARY = {"panel": "bars", "adjust_factors": "adjust_factors", "measured_turnover": "measured_turnover", "security_master": "master"}


def bars_as_registered(u0: Path) -> dict[str, str]:
    """sha256 of the four files that the values of the library come from, which must be the registered ones. The panel's other inputs give states only, and the daily jobs rewrite some of them."""
    registered = json.loads(cuts.gold.REGISTERED_INPUTS.read_text(encoding="utf-8"))["sha256"]
    found = {name: hash_file(u0 / cuts.gold.INPUT_FILES[name]) for name in cuts.CUT_FILES}
    if other := [name for name, digest in found.items() if digest != registered[name]]:
        raise SystemExit(f"not the registered inputs of the panel: {other}")
    return {f"u0/{cuts.gold.INPUT_FILES[name]}": digest for name, digest in found.items()}


def library_part(raw: evening.Raw, day: pd.Timestamp, work: Path) -> pd.DataFrame:
    """The 158 factors of every stock with a row on ``day``, by their builders, from raw bars, turnovers, factors and master that hold only what was known at 22:00 of it.
    Whole histories, as the builders want them; of the values only those of the day are kept, so the disk never holds the two families."""
    cuts.cut_inputs(raw.data / "u0", work / "u0", min(day, raw.end))
    if day > raw.end:
        for name, table in OF_THE_LIBRARY.items():
            append(work / "u0" / cuts.gold.INPUT_FILES[name], raw.rest(table), day + cuts.DECISION)
        path = work / "u0" / cuts.gold.INPUT_FILES["security_master"]
        master = pd.read_parquet(path)           # a stock that was delisted after the end comes once more, and that row counts
        master["delisting_date"] = master["delisting_date"].where(master["delisting_date"] <= day)
        master.drop_duplicates("symbol", keep="last").to_parquet(path, index=False)
    cuts.scoring_panel(work / "u0", path := work / "scoring_panel.parquet")
    shutil.rmtree(work / "u0")
    base = pd.read_parquet(path, columns=["symbol", "trade_date", *cuts.BASE_FEATURES], filters=[("trade_date", "==", day)])
    panel = cuts.library._load_panel(path, None)
    path.unlink()
    at = (panel["trade_date"] == day).to_numpy()
    parts = [base.drop(columns="trade_date").set_index("symbol").reindex(panel["symbol"][at])]
    for family, (compute, _) in cuts.library.FAMILIES.items():
        names, size = list(cuts.FACTORS[f"factors_{family}"]), cuts.library.FACTORS_AT_ONCE[family]
        for n in range(0, len(names), size):
            out = compute(panel, names=names[n:n + size], wide=True)
            if not (out["symbol"].equals(panel["symbol"]) and out["trade_date"].equals(panel["trade_date"])):
                raise ValueError(f"{family}: the rows are not those of the panel")
            parts.append(out.loc[at, ["symbol", *names[n:n + size]]].set_index("symbol"))
            del out
            gc.collect()
    found = pd.concat(parts, axis=1).rename_axis("symbol").reset_index()
    found.insert(1, "trade_date", day)
    return found


def company_part(raw: evening.Raw, day: pd.Timestamp) -> pd.DataFrame:
    """甲: the event table and the items of the day, by their builder, from what was known that evening (``u0_company_items.truncated``); and the quarter of the newest report."""
    with instead(company, LAST_DAY=raw.end):
        frames = company.accounts(raw.data)
    reports, readings = (raw.later(name, day, list(frames[name])) for name in ("reports", "readings"))
    if readings:
        readings = [company.with_rests(pd.concat(readings, ignore_index=True), pd.concat([pd.read_parquet(raw.path("rests")).iloc[:0], *raw.later("rests", day)], ignore_index=True))]
    frames |= {"reports": pd.concat([frames["reports"], *reports], ignore_index=True), "readings": pd.concat([frames["readings"], *readings], ignore_index=True), "splits": raw.splits(day)}
    frames["shares"] = raw.shares(day)[list(frames["shares"])]
    table = ci.events(**{k: f[f[company.PUBLIC[k]] <= day + cuts.DECISION] if k in company.PUBLIC else f for k, f in frames.items()})
    years = [(str(max(ci.FIRST_DAY, pd.Timestamp(y, 1, 1)).date()), min(day, pd.Timestamp(y, 12, 31))) for y in range(ci.FIRST_DAY.year, day.year + 1)]
    prices = ci.prices((raw.panel(a, b, ci._PANEL, day) for a, b in years), raw.shares(day), ci.members_known(raw.membership, day, raw.sessions), raw.listed, raw.sessions)
    if prices.sessions[-1] != day:
        raise ValueError(f"the panels have no row on {day.date()}")
    daily = ci.Daily(table, prices)
    known = table[["symbol", "available_at", "report_period"]].dropna()
    known = known[known["available_at"] <= day].sort_values("available_at", kind="stable").drop_duplicates(["symbol", "report_period"])
    sessions = prices.sessions[prices.sessions >= TRAINING_FROM]
    return pd.DataFrame({"symbol": prices.symbols, "trade_date": day, **{name: daily.item(name)[:, -1] for name in ci.ITEMS}, QUARTER: inputs.quarters(known, prices.symbols, sessions)[:, -1]})


class Pool:
    """The pool that the builder of 乙 asks for, which would wait for ever for the work of a process that was killed. This one notices, and then the part ends as that process did."""

    def __init__(self, workers: int):
        self.own = ProcessPoolExecutor(workers, multiprocessing.get_context("fork"))

    def imap_unordered(self, do: Callable, each: Sequence) -> Iterator:
        work, processes = [], []
        try:
            for one in each:
                work.append(self.own.submit(do, one))
                processes = processes or list(self.own._processes.values())
            for one in as_completed(work):
                yield one.result()
        except BrokenProcessPool:
            self.join()                                                     # the others are ended with TERM by then, and only after this all of them say how they ended
            not_by_a_signal("a process of the pool", min((one.exitcode for one in processes if one.exitcode not in (None, -signal.SIGTERM)), default=-signal.SIGTERM))
            raise

    def terminate(self) -> None:
        self.own.shutdown(wait=False, cancel_futures=True)

    def join(self) -> None:
        self.own.shutdown()


def published_part(raw: evening.Raw, day: pd.Timestamp) -> pd.DataFrame:
    """乙: the 64 measures of the day by their builder (``u0_published_items.from_truncated_files``), which computes that one session."""
    world = dict(panel=raw.panel(published.HISTORY, day, [*pi.COLUMNS, "available_at"]), shares=raw.shares(day), membership=raw.membership, listed=raw.listed, calendar=raw.sessions,
                 dividends=raw.known("dividends", day, ["symbol", "ex_date", "cash_dividend_per_share"]))
    world = published.until(world, day)
    p = pi.trading(**world)
    if p.sessions[-1] != day:
        raise ValueError(f"the panels have no row on {day.date()}")
    with instead(pi, multiprocessing=SimpleNamespace(get_context=lambda how: SimpleNamespace(Pool=Pool))):
        found = pi.compute(p, len(p.sessions) - 1, workers=WORKERS)
    return pd.DataFrame({"symbol": p.symbols, "trade_date": day, **{name: np.array(x[:, -1]) for name, x in found.items()}})


QUARTER, WORKERS = "quarter of the newest report", 6
#: of each part its builder, what says that the registered files are still these, and the tables it reads
PARTS: dict[str, tuple[Callable, Callable, tuple[str, ...]]] = {
    "library": (library_part, lambda raw: bars_as_registered(raw.data / "u0"), tuple(OF_THE_LIBRARY.values())),
    "company": (lambda raw, day, work: company_part(raw, day), lambda raw: company.inputs(raw.data), ("panel", "reports", "readings", "rests", "shares", "industry", "master")),
    "published": (lambda raw, day, work: published_part(raw, day), lambda raw: published.pinned(raw.data), ("panel", "shares", "industry", "master", "dividends"))}
OF_THE_FIELDS = ("panel", "shares", "industry", "master", *runner.files.FLOWS, "intraday", "holder_counts", tables.EX_DAYS)


#: the library looks at no universe; for the other two parts a stock that leaves it is another input
LEAVE = "who leaves the universe of the day"


def read_by(name: str, raw: evening.Raw, day: pd.Timestamp) -> dict[str, str]:
    """sha256 of every file that a part is made from."""
    _, registered, names = PARTS[name]
    return registered(raw) | tables.hashes(raw, names, day) | ({LEAVE: " ".join(sorted(raw.leave[1]))} if raw.leave[1] and name != "library" else {})


def of_the_evening(raw: evening.Raw, day: pd.Timestamp, more: Path | None) -> tuple[evening.Raw, dict, dict]:
    """The tables without those who leave the universe of the evening, of whom something is not known that there should be; what is not known of whom; and who lacks what the source has. Each builder finds this by itself, from the same files."""
    lacking = tables.lacking_though(more.parent, day) if day > raw.end else {}
    states = raw.states(day, lacking)
    return replace(raw, leave=(day, frozenset(symbol for who in states["of the day"].values() for symbol in who))), states, lacking


OURS = ".made by hybrid_evening"


def work_folder(path: Path) -> Path:
    """The folder of an unfinished day: a new one with our mark, or one that has it. No other one is written into."""
    if not path.exists():
        path.mkdir(parents=True)
        (path / OURS).touch()
    elif not (path / OURS).is_file():
        raise SystemExit(f"refusing to write into {path}: this program has not made it")
    return path


def cmd_part(args: argparse.Namespace) -> None:
    """One builder, in a process of its own, which gives its memory back. Its raw files and its code are looked at before and after."""
    started, day = time.perf_counter(), pd.Timestamp(args.day)
    raw, _, _ = of_the_evening(raw_tables(day, args.more), day, args.more)
    before, code = read_by(args.name, raw, day), code_files()
    with aside(args.out / f"work_{args.name}") as work:
        found = PARTS[args.name][0](raw, day, work)
    code = unchanged(before, lambda: read_by(args.name, raw, day), code)
    found.to_parquet(args.out / f"{args.name}.parquet", index=False)
    write_json(args.out / f"{args.name}.json", {"day": str(day.date()), "stocks": len(found), "columns": len(found.columns) - 2, "sha256": hash_file(args.out / f"{args.name}.parquet"), "inputs": before, "code": code,
                                                "runtime": usage(started)})
    print(args.name, found.shape, usage(started), flush=True)


def may_be_taken_over(work: Path, name: str, raw: evening.Raw, day: pd.Timestamp) -> bool:
    """Whether a part that lies there finished is what its builder would give now: of this day, as it was left, from the same raw files and by the same code."""
    if not (work / f"{name}.json").exists():
        return False
    said = read_json(work / f"{name}.json")
    code = said.get("code") or {}
    wrong = [what for what, same in (("day", said.get("day") == str(day.date())), ("values", said.get("sha256") == hash_file(work / f"{name}.parquet")),
                                     ("code", bool(code) and all((REPO / file).is_file() and hash_file(REPO / file) == digest for file, digest in code.items())),
                                     ("raw files", bool(said.get("inputs")) and said["inputs"] == read_by(name, raw, day))) if not same]
    if wrong:
        print(f"the finished part {name} in {work} is made anew: {', '.join(wrong)} not those of now", flush=True)
    return not wrong


def pins_of(study: Path) -> dict[str, str]:
    """sha256 by file of the first round that the study rests on. A rehearsal keeps them in its own folder; those of the real run are the registered file in configs. Either must be the one that the study was made from."""
    path = own if (own := study / "pins.json").exists() else runner.PINS
    if hash_file(path) != read_json(study / "made_from.json")["inputs"]["first round"]:
        raise SystemExit(f"{path} is not the list of the first round's files that {study} was made from")
    return read_json(path)["files"]


def formulas(study: Path, year: int, first_round: Path | None) -> list[str]:
    """Those the first round accepted for the window of a test year: as the study wrote them beside its scores or, while that year is not done, from the file of the first round that it pinned."""
    name = f"sealed/found/{year}.json"
    if (study / name).exists():
        return read_json(study / name)["accepted by the first round"]
    if first_round is None:
        raise SystemExit(f"{study / name} is not there yet: name the first round with --first")
    if hash_file(first_round / name) != pins_of(study).get(name):
        raise SystemExit(f"{first_round / name} is not the file that the study pinned")
    return [a["text"] for a in read_json(first_round / name)[model.MAIN]["accepted"]]


def wanted_by(args: argparse.Namespace) -> evening.Wanted:
    """Which columns and formulas: those of a kept model, or of a test year of the study."""
    if args.model:
        return evening.Kept.load(args.model, "cpu").wanted
    if not (args.study and args.year):
        raise SystemExit("name a kept model with --model, or a study with --study and --year")
    return evening.Wanted(library_names(), tuple(formulas(args.study, args.year, args.first)), tuple(read_json(args.study / "inputs/columns.json")["columns"]))


def library_names() -> tuple[str, ...]:
    return tuple(name for own in first.LIBRARY.values() for name in own)


def told_by(command: list[str]) -> tuple[int, str]:
    """How a program of ours ended, and the last line that it wrote to its error output, which goes on to ours as it comes. Whatever it has started and left behind may hold that output open: nobody waits for that."""
    last = [""]

    def pass_on() -> None:
        for line in one.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            last[0] = line.strip() or last[0]

    one = subprocess.Popen(command, stderr=subprocess.PIPE, text=True, errors="replace")                        # not closed here: that would wait for the reader
    (reader := threading.Thread(target=pass_on, daemon=True)).start()
    try:
        code = one.wait()
    except BaseException:
        one.kill()
        raise
    reader.join(5)
    return code, last[0]


def cmd_inputs(args: argparse.Namespace) -> None:
    """The parts first, each in a process of its own, then the fields, and from all of them the inputs of the day."""
    started, day = time.perf_counter(), pd.Timestamp(args.day)
    raw = raw_tables(day, args.more)
    if day > raw.end and args.book:
        the_book(args.book)
    about, wanted = the_one(args) if day > raw.end else None, wanted_by(args)
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    if day > raw.end:
        tables.strangers(raw, day)
    raw, states, lacking = of_the_evening(raw, day, args.more)
    if sum(len(who) for who in states["of the day"].values()) >= states["listed"]:
        raise tables.Incomplete(f"of not one stock the tables hold a daily bar and its states on {day.date()}: there is nobody to score, and nothing was computed")
    work = args.out.with_name(f"{args.out.name}.unfinished")
    work_folder(work)
    for name in PARTS:
        if not may_be_taken_over(work, name, raw, day):
            (work / f"{name}.json").unlink(missing_ok=True)
            code, last = told_by([sys.executable, str(Path(__file__).resolve()), "part", "--name", name, "--day", str(day.date()), "--out", str(work), *(["--more", str(args.more)] if args.more else [])])
            if code:
                not_by_a_signal(f"the builder of {name}", code, last)
                raise {4: tables.Incomplete, 8: evening.Refused}.get(code, RuntimeError)(f"the builder of {name} ended with {code}{': ' + last if last else ', without a word'}")
    parts = {name: read_json(work / f"{name}.json") for name in PARTS}
    if other := [name for name, one in parts.items() if one["day"] != str(day.date()) or one["sha256"] != hash_file(work / f"{name}.parquet")]:
        raise tables.Incomplete(f"these parts in {work} are of another day, or not as their builder left them: {', '.join(other)}; the next try makes them anew")
    if other := [name for name, one in parts.items() if one["inputs"] != read_by(name, raw, day)]:      # each builder has opened the tables by itself
        raise tables.Incomplete(f"these parts in {work} were made from other files than the tables in hand, which were replaced meanwhile: {', '.join(other)}; the next try makes them anew")
    read = {name: path for name, path in runner.features(proofs=False).items() if path not in first.LIBRARY}
    hashes = {name: hash_file(path) for name, path in read.items()} | tables.hashes(raw, OF_THE_FIELDS, day) | ({f"daily calendar, {DAILY}": hash_file(DAILY)} if day > raw.end else {})
    if about and (other := sorted(name for name in read if about["inputs of the study"].get(name) != hashes[name])):
        raise evening.Refused(f"these files are not those that the model of the study was fitted from: {other}")
    known = evening.fields_on(raw, day)
    given = evening.day_of(known, work / "library.parquet", tables_of(work, known.symbols, wanted), evening.sources_on(raw, runner.sources(), day), runner.switches(), wanted, args.device, [symbol for symbol in raw.may_stay(day) if symbol not in raw.leave[1]])
    given["industry_names"] = np.array([*evening.names_of(raw.membership), ""], dtype=str)      # by the codes of ``industry``; the unknown one is -1, the last
    if hashes != {name: hash_file(path) for name, path in read.items()} | tables.hashes(raw, OF_THE_FIELDS, day) | ({f"daily calendar, {DAILY}": hash_file(DAILY)} if day > raw.end else {}):
        raise tables.Incomplete("an input changed meanwhile; nothing was written")
    np.savez(work / DAY, **given)
    write_json(work / MANIFEST, {"day": str(day.date()), "known at": "22:00 of the day, by available_at", "stocks": len(known.symbols), "of the universe": int(given["universe"].sum()), "columns": len(wanted.names),
                                 "sha256 of the names in order": evening.digest(wanted.names), "formulas": wanted.texts, "columns of 甲 to 丁 and flags": wanted.columns, "device": args.device, "inputs": hashes, "parts": parts,
                                 "sources that were behind": {name: str(d.date()) for name, d in raw.behind(day).items()}, "tables last read whole": {name: str(d.date()) for name, d in raw.read_whole(day).items()}, "ex-days": raw.ex_days(day), "states that are not known": states, tables.LACKING: lacking,
                                 "share numbers that still differ": raw.still_different(day), "sizes of ex-days that are disputed": raw.size_disputed(day),
                                 "missing sessions": [[name, str(d.date())] for name, d in raw.missing_days(day)],
                                 "read completely up to, China time": {name: str(one.up_to) for name, one in raw.more.items()} if day > raw.end else {},
                                 "newest session of the later tables": None if (newest := raw.newest()) is None else str(newest.date()),
                                 "files": {p.name: hash_file(p) for p in sorted(work.glob("*.parquet")) + [work / DAY]}, "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
    (work / OURS).unlink()
    os.replace(work, args.out)
    print(f"{args.out}: {len(known.symbols)} stocks, {int(given['universe'].sum())} of them in the universe, {len(wanted.names)} columns", usage(started), flush=True)


def tables_of(folder: Path, symbols: pd.Index, wanted: evening.Wanted) -> inputs.Tables:
    """甲 and 乙 of one day on the stocks of the fields; a stock that the builder does not have is missing."""
    read = {inputs.COMPANY: pd.read_parquet(folder / "company.parquet").set_index("symbol").reindex(symbols), inputs.PUBLISHED: pd.read_parquet(folder / "published.parquet").set_index("symbol").reindex(symbols)}
    names = {group: [c["name"] for c in wanted.columns if c["group"] == group] for group in read}
    return inputs.Tables({group: {name: read[group][name].to_numpy(dtype=np.float32)[:, None] for name in own} for group, own in names.items()}, read[inputs.COMPANY][QUARTER].to_numpy(dtype=float)[:, None])


# -- against the study ----------------------------------------------------------------------------------------

def store_of(args: argparse.Namespace) -> model.Plain:
    return model.Plain(args.first / "store", args.study / "store")


def read_day(folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    said = read_json(folder / MANIFEST)
    if hash_file(folder / DAY) != said["files"][DAY]:
        raise evening.Refused(f"{folder / DAY} is not the file its manifest names")
    with np.load(folder / DAY) as stored:
        return said, dict(stored)


def cmd_compare(args: argparse.Namespace) -> None:
    """Which columns and formulas there must be says the study, never the day that is being examined."""
    started, (said, day) = time.perf_counter(), read_day(args.inputs)
    store, when = store_of(args), pd.Timestamp(said["day"])
    columns = inputs.Inputs(args.study / "inputs", store)
    wanted = evening.Wanted(library_names(), tuple(formulas(args.study, args.year or when.year, args.first)), tuple(columns.said["columns"]))
    found = evening.compare(day, when, store, columns, wanted, args.device)
    symbols, at = pd.Index(day["symbols"]), int(store.sessions.get_loc(when))
    found["library, the values themselves"] = evening.unlike(runner.files.grid_on(first.LIBRARY, symbols, when), day["library_values"], wanted.library)
    found["乙, the values themselves"] = published_values(args.inputs, symbols, when)
    there = evening.known_by(store, at)
    for name, lines in (("library, the values themselves", len(wanted.library)), ("乙, the values themselves", len(pi.ITEMS))):
        found[name]["expected"] = there * lines
    made = read_json(args.study / "made_from.json")["inputs"]
    other, wrong = sorted(name for name, digest in said["inputs"].items() if made.get(name) != digest), evening.not_allowed(found)
    write_json(args.inputs / COMPARED, {"day": said["day"], "study": str(args.study), "raw files that are others than the study's": other, "not allowed by rule 1": wrong, "found": found, "device": args.device,
                                        "runtime": usage(started), "made at": utc_now_iso()})
    for name, one in found.items():
        print(f"{name}: compared {one['cells']} of {one['expected']} expected, {one['different']} differ" + (f", at most by {one['largest']}, {one['by name']}" if one["different"] else ""), flush=True)
    print("raw files that are others than the study's:", other or "none", usage(started))
    if wrong:
        raise SystemExit(f"this is not the evening of the study: {wrong}")


def published_values(folder: Path, symbols: pd.Index, when: pd.Timestamp) -> dict:
    """The 64 measures before they are ranked, against the stored table, bit for bit."""
    table = runner.named()["published items"][0].parent
    row = pd.Index(pd.read_parquet(table / published.STOCKS)["symbol"]).get_indexer(symbols)
    column = pd.DatetimeIndex(pd.read_parquet(table / published.SESSIONS)["session"]).get_loc(when)
    mine = pd.read_parquet(folder / "published.parquet").set_index("symbol").reindex(symbols)[list(pi.ITEMS)].to_numpy(dtype=np.float32).T
    theirs = np.stack([np.where(row >= 0, np.load(table / f"{name}.npy", mmap_mode="r")[:, column][row], np.nan) for name in pi.ITEMS])
    return evening.unlike(theirs, mine, list(pi.ITEMS))


# -- the fitted model -----------------------------------------------------------------------------------------

def same_study(args: argparse.Namespace) -> dict:
    """The study, its first round, its calibration and the registered code are those its scores were made from, by sha256; else nothing is fitted.
    A code file that has changed since must be named with --other-code; the manifest says so, and what the change does to the fit is what the comparison with the study's scores shows."""
    made, pins, here = read_json(args.study / "made_from.json"), pins_of(args.study), {}
    changed = {name: hash_file(REPO / name) for name in runner.FITTED_BY if made["code"].get(name) != hash_file(REPO / name)}
    wrong = sorted(set(changed) ^ set(args.other_code))                  # one that is named and has not changed is a mistake too
    for step in ("store", "inputs", f"year_{args.year}", f"gru_{args.year}"):
        here |= {args.study / name: digest for name, digest in read_json(args.study / f"done/{step}.json")["made"].items()}
    here |= {args.first / name: digest for name, digest in pins.items() if name.startswith("store/")} | {args.calibration: made["inputs"]["calibration"]}
    wrong += [str(path) for path, digest in here.items() if not path.is_file() or hash_file(path) != digest]
    if wrong:
        raise SystemExit(f"these are not what the study was made from: {wrong}")
    return {"study": str(args.study), "first round": str(args.first), "files": {str(path): digest for path, digest in here.items()}, "inputs of the study": made["inputs"], "code of the study": {name: made["code"][name] for name in runner.FITTED_BY}, "code that has changed since, as told": changed, "versions of the study": made.get("versions")}


#: what makes a machine, by the names in the manifest of the kept model
MACHINE = ("device", "card", "versions", "driver")


def machine(device: str) -> dict:
    """What decides about the last bit of a score: the versions, the device, the card and its driver. Without the card's name there is no answer but a refusal for now."""
    told = Path("/proc/driver/nvidia/version")
    return {**cards.named(device, runner.machine), "driver": told.read_text().split("\n")[0] if device == "cuda" and told.is_file() else None}


def this_machine(args: argparse.Namespace) -> dict:
    """The machine, and this process has opened its card. Asked before the large reading and once in a run: the card that is open is the one that computes to the end."""
    if "machine" not in args:
        args.machine = machine(args.device)
        cards.opened(args.device)
    return args.machine


def cmd_keep(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    said, store = same_study(args), store_of(args)
    columns, library = inputs.Inputs(args.study / "inputs", store), library_names()
    chosen = runner.calibration.read(read_json(args.calibration), runner.calibration.items_of(list(columns.place), list(columns.group.values())))
    if chosen.problems:
        raise SystemExit("; ".join(chosen.problems))
    texts = formulas(args.study, args.year, args.first)
    this_machine(args)
    with aside(args.out) as work:
        kept, fitted, about = evening.fit(store, columns, library, args.year, texts, chosen.small, chosen.small_blocks, chosen.gru_blocks, args.device, model.nets.GruSettings())
        kept.save(work)
        del kept
        gc.collect()
        again, there = evening.scores_of_year(evening.Kept.load(work, args.device), store, columns, args.year, args.device)
        with np.load(args.study / f"sealed/scores/{args.year}.npz") as own:
            theirs = {name: own[name] for name in again}
        held = dict(zip(evening.HELD, (evening.against(again, theirs, there), evening.against(fitted, theirs, there), evening.against(again, fitted, there))))
        wrong = evening.not_the_study(held)
        write_json(work / (REFUSED if wrong else MANIFEST), {**about, **held, "longest way from the training in the study, sessions": max(w.test[1] - w.cutoff for w in store.windows.values()), "settings of the small nets": vars(chosen.small), "blocks of the small nets": chosen.small_blocks, "blocks of the GRU": chosen.gru_blocks, **said, **this_machine(args),
                                     "files": {p.name: hash_file(p) for p in sorted(work.iterdir())}, "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
        os.replace(work, args.out)
    for what, cells in held.items():
        for name, one in cells.items():
            print(f"{what}, {name}: {one['different']} of {one['cells']} cells differ, at most by {one['largest']:.3g}")
    print(args.out, about, usage(started), flush=True)
    if wrong:
        raise SystemExit(f"this is not the model of the study, and nothing may be scored with it: {'; '.join(wrong)}")


YEAR, BY_RULE = "year.npz", "sha256 of the manifest of its year by the rule"
TOP = 250


def year_folder(kept: Path) -> Path:
    return kept.with_name(f"{kept.name}_by_the_rule")


def stored_scores(args: argparse.Namespace, year: int) -> dict[str, np.ndarray]:
    """The study's own: the mean and the four ranks on every session of a test year."""
    with np.load(args.study / f"sealed/scores/{year}.npz") as own:
        return {name: own[name] for name in evening.HELD_SCORES}


def summed(days: Sequence[Mapping[str, int]]) -> dict:
    """Of the days of a year, each as ``by_rule.moved`` gives it: the worst of them, and how many are not within the limits."""
    return {"days": len(days), "days with a stock on another place": sum(one["stocks on another place"] > 0 for one in days), "most stocks on another place": max(one["stocks on another place"] for one in days),
            "furthest move in places": max(one["furthest move in places"] for one in days), "days beyond the limits of rule 1": sum(too_far(one) for one in days), "each day": list(days)}


def top(score: np.ndarray) -> set[int]:
    return set(np.lexsort((np.arange(len(score)), -score))[:TOP].tolist())


def cmd_year(args: argparse.Namespace) -> None:
    """The file that an evening's calculation is held against from now on, or with --each-day that comparison."""
    started, about = time.perf_counter(), checked(args)
    store, year = store_of(args), about["year"]
    columns, symbols, test = inputs.Inputs(args.study / "inputs", store), store.symbols.to_numpy(dtype=str), store.windows[year].test
    if args.each_day:
        return each_day(args, started, about, store, columns)
    same_machine(args, about, "its year by the rule is made on the machine of the kept model")
    with aside(args.out) as work:
        with cards.used(args.device):
            kept = evening.Kept.load(args.model, args.device)
            study, there, edge = evening.ranks_of_the_study(kept, store, columns, year, args.device)
            held = evening.against(study, stored_scores(args, year), there)
            if wrong := [f"{name}: {one['different']} of {one['cells']}" for name, one in held.items() if one["different"] or not one["cells"]]:
                raise evening.Refused(f"with the study's own calculation this machine does not give the study's scores, so the ranks of its formulas are not known either; that many differ: {', '.join(wrong)}")
            mine, _ = evening.scores_of_year(kept, store, columns, year, args.device, by_rule=True)
        np.savez(work / YEAR, **mine, edge=edge, there=there, symbols=symbols, sessions=store.sessions[test[0]:test[1] + 1].strftime("%Y-%m-%d").to_numpy(dtype=str))
        days = [(mine[model.MAIN][who, n], study[model.MAIN][who, n]) for n, who in enumerate(there.T)]
        others = [len(top(a) - top(b)) for a, b in days]
        write_json(work / MANIFEST, {"model": hash_file(args.model / MANIFEST), "year": year, "what": "the scores of the year with the formulas as an evening computes them (edge: the ranks that the study's model was given for the formulas on the edge)",
                                     "formulas on the edge, in the order of edge": by_rule.on_the_edge(kept.wanted.texts), "smaller than this is 0": by_rule.NOUGHT, "closer than this is equal": by_rule.CLOSE, "scores closer than this have one place": by_rule.SAME_SCORE,
                                     "the study's own calculation against its scores": held, "by the rule against the study, only told": {**summed([by_rule.moved(a, b) for a, b in days]), f"others among the first {TOP}": {"mean": float(np.mean(others)), "most": max(others)}},
                                     **this_machine(args), "files": {YEAR: hash_file(work / YEAR)}, "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
        os.replace(work, args.out)
    print(f"{args.out}: {len(days)} days; {sum(one['cells'] for one in held.values())} numbers of the study compared, 0 differ; of the first {TOP} by score on average {np.mean(others):.2f} others than in the study, at most {max(others)}", usage(started), flush=True)
    print(f'its entry in {MODEL}: "{BY_RULE}": "{hash_file(args.out / MANIFEST)}"', flush=True)


def the_year(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """That file, as the committed configuration names it."""
    where, digest = year_folder(args.model), read_json(MODEL).get(BY_RULE)
    if not isinstance(digest, str) or not (where / MANIFEST).is_file() or hash_file(where / MANIFEST) != digest:
        raise evening.Refused(f"{where} must hold the scores of the year by the rule, made by the command year on the machine of the kept model, with the sha256 of its manifest in {MODEL} under \"{BY_RULE}\"")
    said = read_json(where / MANIFEST)
    if said["model"] != hash_file(args.model / MANIFEST) or hash_file(where / YEAR) != said["files"][YEAR]:
        raise evening.Refused(f"{where} is of another model, or not as its manifest says")
    with np.load(where / YEAR) as stored:
        return said, dict(stored)


def each_day(args: argparse.Namespace, started: float, about: Mapping, store: model.Plain, columns: inputs.Inputs) -> None:
    """Fifth supplement, (3) and (4): both comparisons on every day of the year, each day computed alone."""
    (_, whole), study, found = the_year(args), stored_scores(args, about["year"])[model.MAIN], {"against the year by the rule": [], "with the study's ranks, against the study": []}
    this_machine(args)
    with aside(args.out) as work:
        with cards.used(args.device):
            each = evening.EachDay(evening.Kept.load(args.model, args.device), store, columns, about["year"], args.device)
            if list(store.symbols) != whole["symbols"].tolist() or not np.array_equal(each.there, whole["there"]):
                raise evening.Refused("the file of the year has other stocks than the study")
            for n in range(len(each.days)):
                own = each.own(n)
                other = own.copy()
                other[each.edge] = whole["edge"][:, :, n]
                for to, mine, theirs in zip(found.values(), each.scores(n, own, other), (whole[model.MAIN], study)):
                    to.append({"day": str(whole["sessions"][n]), **by_rule.moved(mine[each.there[:, n]], theirs[each.there[:, n], n])})
        told = {name: summed(days) for name, days in found.items()}
        write_json(work / "each_day.json", {"model": hash_file(args.model / MANIFEST), "year by the rule": hash_file(year_folder(args.model) / MANIFEST), "limits": {"share of the stocks": MOVED, "places": FURTHEST}, **told, **this_machine(args),
                                            "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
        os.replace(work, args.out)
    for name, one in told.items():
        print(f"{name}: " + ", ".join(f"{what} {x}" for what, x in one.items() if what != "each day"), flush=True)
    print(args.out, usage(started), flush=True)
    if any(one["days beyond the limits of rule 1"] for one in told.values()):
        raise SystemExit(f"a day is beyond what rule 1 allows, {100 * MOVED:g}% of the places and {FURTHEST} places: stop here and find the cause")


def wanted_in(said: Mapping) -> evening.Wanted:
    return evening.Wanted(library_names(), tuple(said["formulas"]), tuple(said["columns of 甲 to 丁 and flags"]))


#: what rule 3 asks of the manifest of an evening
ASKED = (tables.LACKING, "sources that were behind", "tables last read whole", "states that are not known", "ex-days", "share numbers that still differ", "sizes of ex-days that are disputed", "missing sessions", "read completely up to, China time")
OF_THE_DAY = ("universe_before", "may_stay", "taken_for_0")     # and of its arrays, those that not every version has written


def answer(args: argparse.Namespace, said: Mapping, day: Mapping[str, np.ndarray]) -> rules.Answer:
    """Rule 3 for these inputs. What is read is the day's file, what its manifest says of the sources, and the figures of the study's own days."""
    if absent := [name for name in ASKED if name not in said] + [name for name in OF_THE_DAY if name not in day]:
        raise evening.Refused(f"these inputs were made by another version of this program, they lack {', '.join(absent)}: make them again")
    wanted, when, figures = wanted_in(said), pd.Timestamp(said["day"]), read_json(args.reference)
    if list(day["names"]) != wanted.names:
        raise evening.Refused("the inputs do not hold the columns that their manifest names")
    behind, read_whole = ({name: pd.Timestamp(last) for name, last in said[what].items()} for what in ("sources that were behind", "tables last read whole"))
    if some := [behind[name] for name in rules.OF_THE_REPORTS if name in behind]:                                         # a report whose figures were not read has not been read
        behind[rules.REPORTS] = min(some)
    late = {name: behind[name] for name in (rules.REPORTS, rules.COUNTS) if name in behind and not rules.a_year(behind[name], when)}
    seen = evening.seen(day, when, wanted, states=said["states that are not known"], behind=behind, read_whole=read_whole, ex_days=said["ex-days"], still_different=said["share numbers that still differ"], size_disputed=said["sizes of ex-days that are disputed"],
                        missing_days=[(name, pd.Timestamp(d)) for name, d in said["missing sessions"]],
                        last_read={name: pd.Timestamp(moment) for name, moment in said["read completely up to, China time"].items()}, may_lack=may_lack(figures, late, when) if late else {})
    if absent := sorted(set(seen.coverage) - set(figures["lowest coverage"])):
        raise evening.Refused(f"{args.reference} was made from a study with other columns, it lacks {absent[:3]}{' ...' if absent[3:] else ''}: make it again with the command reference")
    return rules.may_be_scored(seen, figures["lowest coverage"])


def may_lack(figures: Mapping, late: Mapping[str, pd.Timestamp], when: pd.Timestamp) -> dict[str, float]:
    """Rule (2) of the supplement, from the days on which every report was first public and the universe of the study's days. The files are those that the reference names, by their sha256."""
    where = figures["reports and universe"]
    if other := [path for path, digest in {**where["reports"], **where["store"]}.items() if not Path(path).is_file() or hash_file(Path(path)) != digest]:
        raise evening.Refused(f"these files are not those that the reference figures name: {other}")
    return dict(zip(late, unread_since(where, list(late.values()), when)))


def unread_since(where: Mapping, answered: Sequence[pd.Timestamp], when: pd.Timestamp) -> list[float]:
    read = pd.concat([pd.read_parquet(path, columns=["symbol", "report_period", "available_at"]) for path in where["reports"]])
    public = read.groupby(["symbol", "report_period"], as_index=False)["available_at"].min()
    files = {Path(path).name: path for path in where["store"]}
    sessions, symbols = pd.DatetimeIndex(pd.read_parquet(files["sessions.parquet"]).iloc[:, 0]), pd.read_parquet(files["symbols.parquet"]).iloc[:, 0]
    kept = sessions >= f"{TEST_YEARS[0] - 1}-12-01"
    universe = pd.DataFrame(np.load(files["universe.npy"], mmap_mode="r")[:, kept].T, index=sessions[kept], columns=symbols)
    return [rules.published_between(public, universe, last, when, list(TEST_YEARS), tables.END) for last in answered]


#: what a refusal means for the evening, by the code with which the program ends; the program's own words stand behind it
MEANS = {4: ("现在还不能做，09:15 以前可以再试", "not yet; it may be tried again until 09:15"), 5: ("这一晚已经过去，不再打分，也没有名单，上一份名单不变", "the evening is over: no score and no list any more, the last list stays"),
         6: ("今天不是信号日，上一份名单不变", "no signal day, the last list stays"), 8: ("要有人改动之后才能再做", "not until somebody has changed something")}
REHEARSAL = rules.Reason("这是演练，不是某一晚的打分：没有写入任何账本，打分与名单的程序也不接受它。", "This is a rehearsal and not the answer for an evening: it stands in no book, and the commands that score and list do not accept it.")


def refusal(why: evening.Refused) -> rules.Answer:
    if isinstance(why, (lists.Void, cards.NoCard, cards.NoVersions, cards.InUse, cards.Stopped)):
        return rules.Answer((rules.Reason(**why.pair),), (), ())
    zh, en = MEANS[why.code]
    return rules.Answer((rules.Reason(f"{zh}。程序的原话：{why}", f"{en[0].upper()}{en[1:]}. In the program's words: {why}"),), (), ())


def write_answer(args: argparse.Namespace, day: str | None, found: rules.Answer) -> None:
    if args.say:
        write_json(args.say, {"day": day, "rehearsal": args.rehearse, **found.as_dict()})


class NotByRule3(evening.Refused):
    """The answer itself has been given already, and written down."""
    code, written = 3, True


def say(found: rules.Answer) -> None:
    print("可以打分 / score" if found.score else "今晚不打分 / no score tonight")
    for what, some in (("原因 / why", found.against), ("标明 / to be marked", found.marks), ("另外 / besides", found.told)):
        for one in some:
            print(f"  {what}: {one.zh}\n    {one.en}")


#: the titles of the entries, as they begin
RULES = ("**给某一个晚上打分的四条规则**", "**四条规则的补充**", "**四条规则的补充（二）**", "**四条规则的补充（三）**", "**四条规则的补充（四）**", "**四条规则的补充（五）**", "**说明补充里“不得买入，已持有的保留”的意思**")
#: how the title of every rule to come begins. A rule is one by its title: what a note says of the rules changes none
SUPPLEMENT = re.compile(r"\*\*\s*四条规则的补充\s*[（(]\s*[一二三四五六七八九十0-9０-９]+\s*[）)]")
SINCE = re.compile(r"- (\d{4}-\d{2}-\d{2})(?: (\d{1,2}:\d{2}))?")


def the_log() -> list[tuple[str, str]]:
    """The entries of section 12 of the registration in their order: the title, which is the first bold text of their first line, and the whole entry with what is indented below it."""
    log = re.search(r"^## 12\..*?(?=^## |\Z)", DOC.read_text(encoding="utf-8"), re.M | re.S)
    return [(title[0] if (title := re.search(r"\*\*.+?\*\*", one.split("\n")[0])) else "", one.strip()) for one in re.split(r"^(?=\S)", log[0] if log else "", flags=re.M) if one.startswith("- ")]


def rules_by_title() -> dict[str, str]:
    """The rules of an evening as they stand in the registration: of its log the entries, each a line with what is indented below it, whose titles are ``RULES``. An evening after the study needs each of them
    once. A title that begins as those of the supplements do and is none of them refuses every evening: somebody has changed the rules, and the program does not know it. Other entries may follow (``noted_since``)."""
    log = the_log()
    if strangers := sorted({title for title, _ in log if SUPPLEMENT.match(title) and title not in RULES}):
        raise evening.Refused(f"{DOC.name} holds rules of an evening that this program does not know: {', '.join(strangers)}")
    if absent := [title for title in RULES if sum(title == one for one, _ in log) != 1]:
        raise evening.Refused(f"{DOC.name} does not hold the rules of an evening and their supplements once each: {', '.join(absent)}")
    return {title: one for title, one in log if title in RULES}


def rules_text() -> str:
    return "\n".join(rules_by_title().values())


def noted_since() -> list[rules.Reason]:
    """The entries of the log that came after the newest rule that this program knows: nothing is done by them, and every evening says that they are there. By their days and not by their words: the log tells the
    verdict of the study too, and this text goes to people who must not read it."""
    log = the_log()
    when = [(found[1], (found[2] or "").zfill(5) if found[2] else "") if (found := SINCE.match(one)) else ("", "") for _, one in log]
    (day, hour), at = max((when[n], n) for n, (title, _) in enumerate(log) if title in RULES)

    def after(n: int) -> bool:
        """By its day, on the same day by its hour; where one of the two is not written, by its place."""
        mine, hours = when[n]
        return n > at if not mine or mine == day and not (hours and hour) else (mine, hours) > (day, hour) or (mine, hours) == (day, hour) and n > at

    since = [" ".join(when[n]).strip() or "without a day" for n, (title, _) in enumerate(log) if title not in RULES and after(n)]
    return [rules.Reason(f"登记文件第 12 节在本程序所知最新的一条规则之后，另有 {len(since)} 条记录（{'、'.join(since)}）。它们的标题不是“四条规则的补充（N）”，程序没有因此改变做法。",
                         f"After the newest rule that this program knows section 12 of the registration holds {len(since)} other {'entry' if len(since) == 1 else 'entries'} ({', '.join(since)}), not titled as a supplement to the rules, and the program does nothing otherwise because of them.")] if since else []


def registered() -> None:
    """Fourth supplement, point (11): the lists are shown under a registration of their own, which says that it is in force and names the one model that is kept for them."""
    text = LIST_DOC.read_text(encoding="utf-8") if LIST_DOC.is_file() else ""
    if (status := re.findall(r"\*\*状态：(.*?)\*\*", text)) != [IN_FORCE]:
        raise evening.Refused(f"the lists are not registered: {LIST_DOC} {'says ' + ', '.join(status) if status else 'is not there' if not text else 'says nothing of its status'}, and must say **状态：{IN_FORCE}** once. Until then an evening gets its inputs and no score")
    if not isinstance(digest := read_json(MODEL)["sha256 of its manifest.json"], str) or digest not in text:
        raise evening.Refused(f"{LIST_DOC} does not name the model that {MODEL} names, {str(digest)[:12]}")


def rule_3(args: argparse.Namespace, said: Mapping, day: Mapping[str, np.ndarray]) -> tuple[rules.Answer, lists.Book | None, dict]:
    """May this evening be scored? After the study only in its own hours and with a book, in which every try is written down. Gives the answer, the book, and what the folder says of the rules."""
    when, newest = pd.Timestamp(said["day"]), said["newest session of the later tables"]
    evening.may_read(when, read_json(DECISION))
    if later := after_the_study(said):
        if args.reference.resolve() != REFERENCE.resolve():
            raise evening.Refused(f"an evening after the study goes by {REFERENCE} and by no other figures")
        if not args.rehearse:                                                      # which scores nothing
            registered()
        committed(DECISION, MODEL, REFERENCE, DOC, *(() if args.rehearse else (LIST_DOC,)))
        if (made := pd.Timestamp(said["made at"])) > now():
            raise evening.Refused(f"these inputs say that they were made at {made.tz_convert(IN_CHINA):%Y-%m-%d %H:%M} in China, which is later than now: the clock is wrong")
    if args.rehearse:
        rules_by_title()
        found = answer(args, said, day)
        found = replace(found, told=(*found.told, *noted_since()))
        say(found := replace(found, told=(REHEARSAL, *found.told)))
        write_answer(args, said["day"], found)
        return found, None, {}
    if not later and args.command != "list":                                     # a day of the study
        say(found := answer(args, said, day))
        write_answer(args, said["day"], found)
        return found, None, {"reference figures": hash_file(args.reference)}
    lists.may_be_listed(when, sessions(), None if newest is None else pd.Timestamp(newest), now())
    if args.book is None:
        raise evening.Refused("an evening after the study needs --book: every try is written down there")
    digest, in_force = (lambda text: hashlib.sha256(text.encode()).hexdigest()), rules_by_title()
    book, by = the_book(args.book) if later else lists.Book(args.book), {"reference figures": hash_file(args.reference), "text of the rules": digest(rules_text()), lists.RULES: {title: digest(text) for title, text in in_force.items()},
                                                                         **({"model": hash_file(args.model / MANIFEST)} if args.model else {})}
    book.rules_go_on(by[lists.RULES])
    book.not_void(when)
    book.same_inputs(when, said["files"][DAY])
    if args.model:
        book.same_model(when, by["model"])
    found = answer(args, said, day)
    say(found := replace(found, told=(*found.told, *noted_since())))
    write_answer(args, said["day"], found)
    book.tried(when, now(), args.command, lists.ALLOWED if found.score else lists.REFUSED, current_git_hash(), {"inputs": said["files"][DAY], "raw": said["inputs"], "rule 3": found.as_dict(), **by})
    return found, book, by


def the_book(folder: Path) -> lists.Book:
    """Every evening after the study lies in one book, so that none has two lists."""
    one = lists.RUNTIME / lists.PLACE_OF_THE_BOOK
    if folder.resolve() != one.resolve():
        raise lists.NoBook(f"the lists of evenings after the study lie in {one} and in no other folder")
    book = lists.Book(folder)
    book.entries()
    book.not_later_than(now())
    return book


def end_what_is_open(folder: Path) -> None:
    """Whatever the program is asked for: when it meets, from 22:00 of the next signal day on, a list without its second computation, it writes that the evening is void. Only in the book of the evenings after the study."""
    if folder.resolve() == (lists.RUNTIME / lists.PLACE_OF_THE_BOOK).resolve() and folder.is_dir():
        for one in the_book(folder).end_what_is_open(now(), sessions(), current_git_hash()):
            print(f"{one}: no second computation was made in time, the evening is void", flush=True)


def cmd_ask(args: argparse.Namespace) -> None:
    if not rule_3(args, *read_day(args.inputs))[0].score:
        raise NotByRule3("rule 3 does not let this evening be scored")


def cmd_reference(args: argparse.Namespace) -> None:
    """Nothing but whether a value is there, and where the days lie on which a report was public: no score, label or return is opened."""
    started, store = time.perf_counter(), store_of(args)
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    made = read_json(args.study / "done/inputs.json")["made"]
    if other := [name for name, digest in made.items() if hash_file(args.study / name) != digest]:
        raise SystemExit(f"these inputs are not as the study left them: {other}")
    years, columns = list(TEST_YEARS), inputs.Inputs(args.study / "inputs", store)
    first_, last = store.windows[years[0]].test[0], store.windows[years[-1]].test[1]
    days, back = np.arange(first_, last + 1), rules.LIST_BACK
    universe = np.asarray(store["universe"][:, first_ - back:last + 1])
    could = {"": universe[:, back:], "margin": universe[:, back:] & rules.last_list(store["on_margin_list"][:, first_ - back:last + 1])[:, back:]}
    only, low, at_most, sessions_ = evening.listed_only(), {}, {}, store.sessions[days]

    def count(name: str, there: np.ndarray) -> None:
        share = rules.coverage(there, could["margin" if name in only else ""])
        low[name], at_most[name] = float(share.min()), str(sessions_[share.argmin()].date())

    for path, names in first.LIBRARY.items():
        for n in range(0, len(names), 10):
            rows = pd.read_parquet(path, columns=["symbol", "trade_date", *names[n:n + 10]], filters=[("trade_date", ">=", sessions_[0]), ("trade_date", "<=", sessions_[-1])])
            row, column = store.symbols.get_indexer(rows["symbol"]), sessions_.get_indexer(rows["trade_date"])
            inside = (row >= 0) & (column >= 0)
            for name in names[n:n + 10]:
                there = np.zeros((len(store.symbols), len(days)), dtype=bool)
                there[row[inside], column[inside]] = np.isfinite(rows[name].to_numpy(dtype=np.float32)[inside])
                count(name, there)
    print("library", usage(started), flush=True)
    texts = formulas(args.study, args.year or years[-1], args.first)
    engine = store.engine(first_, last, 1, args.device, evening.leaves(texts))
    for text in texts:
        count(text, np.isfinite(evening.formula_values(engine, [text])[0]))
    del engine
    print("formulas", usage(started), flush=True)
    for name, group in columns.group.items():
        if group != inputs.FLAGS:
            count(name, columns.raw(days, name) != inputs.MISSING)
    where = {"reports": {str(path): hash_file(path) for path in (first.DATA / p for p in company.REPORTS)}, "store": {str(path): hash_file(path) for path in (args.first / "store" / n for n in ("sessions.parquet", "symbols.parquet", "universe.npy"))}}
    shares = {f"read up to {a}, evening of {b}": round(unread_since(where, [pd.Timestamp(a)], pd.Timestamp(b))[0], 6) for a, b in EXAMPLES}
    read = {**where["reports"], **where["store"], **{str(path): hash_file(path) for path in first.LIBRARY}, **{f"{args.study.name}/{name}": digest for name, digest in made.items()},
            **{f"{args.first.name}/store/{name}.npy": hash_file(args.first / f"store/{name}.npy") for name in ("on_margin_list", *sorted(evening.leaves(texts)))}}
    write_json(args.out, {"what": "Figures for rule (3) of ALPHA_C37 section 12 and its supplement: on the worst of the study's own days, how many of the stocks that can be scored had a value of each column (margin items: of the margin "
                                  "stocks). And where the days lie on which each report was first public, from which, with the universe, the share of unread reports between two dates is counted; some of these shares are given to check it. "
                                  "No label and no return was read.",
                          "days": {"first": str(sessions_[0].date()), "last": str(sessions_[-1].date()), "number": len(days)}, "lowest coverage": low, "on": {name: day for name, day in at_most.items() if low[name] < rules.COVERED},
                          "reports and universe": where, "shares to check": shares, "formulas of": args.year or years[-1], "made from, sha256": read, "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
    print(args.out, len(low), "columns", sum(x < rules.COVERED for x in low.values()), "of them below 60% on some day,", shares, usage(started), flush=True)


#: last day read completely and evening, a day before and on which the share passes 1% and 10%; the supplement gives these dates
EXAMPLES = [(a, f"2027-{b}") for a, days in {"2026-12-31": ("02-26", "02-27", "03-21", "03-22"), "2027-06-30": ("07-22", "07-23", "08-11", "08-12"), "2027-09-30": ("10-17", "10-18", "10-23", "10-24")}.items() for b in days]


def the_one(args: argparse.Namespace) -> dict:
    """The manifest of the model that is named for the evenings after the study (``MODEL``); no other model is taken for one, whatever study it was kept from."""
    said = read_json(MODEL)
    if not isinstance(digest := said["sha256 of its manifest.json"], str):
        raise evening.Refused(f"nobody has named the model for the evenings after the study yet, in {MODEL}")
    if args.model is None or not (args.model / MANIFEST).is_file() or hash_file(args.model / MANIFEST) != digest:
        raise evening.Refused(f"for an evening after the study --model must be the kept model whose manifest has the sha256 {digest[:12]}, as {MODEL} names it")
    if (about := read_json(args.model / MANIFEST))["year"] != said["test year"]:
        raise evening.Refused(f"the model is that of the test year {about['year']}, not of {said['test year']}")
    if not isinstance(said.get(BY_RULE), str):
        raise evening.Refused(f"before the first evening the scores of {about['year']} by the rule are stored on the card of the kept model (fifth supplement, (4)): the command year makes them, and {MODEL} names them under \"{BY_RULE}\"")
    return about


def same_machine(args: argparse.Namespace, about: Mapping, why: str = "") -> None:
    """Rule (1), the fourth supplement, (10), and the fifth, (4): on the card and versions of the kept model the same inputs give the same bits; on others the procedure of the supplements comes first."""
    now_on = this_machine(args)
    if other := {name: f"{now_on.get(name)} instead of {about.get(name)}" for name in MACHINE if now_on.get(name) != about.get(name)}:
        raise evening.Refused(f"the model was kept on another machine: {other}. " + (why or "The rules ask for two things before anything is scored here (fourth supplement, (10), and fifth, (4)): `hybrid_evening.py year --each-day` on "
                              f"this machine, which holds every day of {about['year']} against the stored scores, and every earlier list computed again against its evening, all within {100 * MOVED:g}% of the places and {FURTHEST} places. There is no switch: the "
                              "program that computes the earlier lists again, and the place where a machine that has passed both is written down, have still to be built. The model itself stays as it is"))


def checked(args: argparse.Namespace, later: bool = False) -> dict:
    """The manifest of a kept model that is the study's and whose files are as it says; for an evening after the study the one that is named for it, on the machine that it was kept on."""
    if later:
        same_machine(args, the_one(args))
    if not (args.model / MANIFEST).is_file():
        raise evening.Refused(f"{args.model} has no {MANIFEST}: a model that was not finished, or whose scores were not those of the study")
    about = read_json(args.model / MANIFEST)
    if wrong := evening.not_the_study(about):
        raise evening.Refused(f"this model has not passed the comparison with its study: {'; '.join(wrong)}")
    if other := [name for name, digest in about["files"].items() if hash_file(args.model / name) != digest]:
        raise evening.Refused(f"these files of the model are not those of its manifest: {other}")
    return about


def is_second(book: lists.Book, when: pd.Timestamp) -> bool:
    """Fourth supplement, (8): after 09:15 and until 22:00 of the next signal day only the second computation of a written evening may still be made, which the machine had cut short. It says THE SAME AGAIN or VOID and nothing else."""
    return lists.is_over(when, sessions(), now()) and str(when.date()) in {e["window"]["signal"] for e in book.without_an_end()} and now().tz_convert(IN_CHINA).tz_localize(None) < lists.second_until(when, sessions())


def the_same_inputs(args: argparse.Namespace, said: Mapping, book: lists.Book) -> tuple[rules.Answer, lists.Book, dict]:
    """What a second computation after 09:15 asks instead of rule 3, which has spoken before the first: the inputs and the model of the first."""
    line, mine = book.of(pd.Timestamp(said["day"])), {"inputs": said["files"][DAY], "model": hash_file(args.model / MANIFEST)}
    if other := [name for name, digest in mine.items() if line["metrics"][name] != digest]:
        raise evening.Refused(f"the second computation of {said['day']} is made from what the first was made from, and not from other {' and another '.join(other)}")
    return rules.Answer((), (), ()), book, {}


def scored(args: argparse.Namespace, said: Mapping, day: Mapping[str, np.ndarray], folder: Path, cut_short: bool = False) -> tuple[rules.Answer, lists.Book | None, dict, pd.DataFrame]:
    """Rule 3 first; without its leave the model is not opened. The two tables go to ``folder``. An evening that has been scored before gives the same bits again, or nothing."""
    found, book, by = the_same_inputs(args, said, the_book(args.book) if after_the_study(said) else lists.Book(args.book)) if cut_short else rule_3(args, said, day)
    if not found.score:
        raise NotByRule3("rule 3 does not let this evening be scored; the list stays the one before. Until 09:15 of the next session it may be asked again with more data")
    this_machine(args)
    with cards.used(args.device):
        table, parts = evening.score(evening.Kept.load(args.model, args.device), day, args.device)
    table = table.merge(lists.groups_of(day), how="left", on="symbol")
    table.to_parquet(folder / SCORES, index=False)
    parts.to_parquet(folder / PARTS_OF, index=False)
    if book:
        when, own = pd.Timestamp(said["day"]), {name: hash_file(folder / name) for name in (SCORES, PARTS_OF)}
        if (theirs := book.same_inputs(when, said["files"][DAY])) not in (None, own):
            book.void(when, now(), args.command, current_git_hash(), theirs, own, {"inputs": said["files"][DAY], "model": hash_file(args.model / MANIFEST), **(book.rules_of(said["day"]) or {k: by[k] for k in (lists.RULES,) if k in by})})
        if theirs is None:
            lists.still(when, sessions(), now())
            book.tried(when, now(), args.command, lists.SCORED, current_git_hash(), {"inputs": said["files"][DAY], "raw": said["inputs"], "sha256": own, **by})
    return found, book, by, table


def cmd_score(args: argparse.Namespace) -> None:
    started, (said, day) = time.perf_counter(), read_day(args.inputs)
    evening.may_read(pd.Timestamp(said["day"]), read_json(DECISION))
    if args.out.exists():
        raise SystemExit(f"refusing to write: {args.out} is there")
    about = checked(args, after_the_study(said))
    with aside(args.out) as work:
        found, _, by, table = scored(args, said, day, work)
        two = by_rule_1(args, about, pd.Timestamp(said["day"]), table, day) if args.study else None
        write_json(work / "score.json", {"day": said["day"], "rule 1": two, "model of the test year": about["year"], "last session of its training": about["last session of the training"], "stocks": len(table), "what the numbers are": evening.MEANING,
                                         "against the study": against_the_study(args, about["year"], pd.Timestamp(said["day"]), table, day) if args.study else None, "model": about["files"], "inputs": said["files"],
                                         "rule 3": found.as_dict(), **by, **this_machine(args), "files": {p.name: hash_file(p) for p in sorted(work.iterdir())}, "code": code_files(), "made at": utc_now_iso(), "runtime": usage(started)})
        os.replace(work, args.out)
    held = read_json(args.out / "score.json")
    print(args.out, len(table), "stocks", json.dumps({name: held[name] for name in ("rule 1", "against the study")}, ensure_ascii=False), usage(started), flush=True)
    if isinstance(two, dict) and any(too_far(one) for one in two.values()):
        raise SystemExit(f"more has moved than rule 1 allows, {100 * MOVED:g}% of the places and {FURTHEST} places: stop here and find the cause")


#: fourth supplement, (9), word for word: what stands beside every list, for the model that it names, and wherever contributions are given. The page shows the sentences at its top by itself
LEARNT, AGE = "2024-12-04", rules.Reason("这个模型只学到 2024 年 12 月 4 日为止的数据；这份名单的日子离那一天，已经超过研究检验过的最长间隔（约一年）。",
                                         "This model has learned only from data up to 4 December 2024. The day of this list is further from that date than the longest gap the study tested (about one year).")
CONTRIBUTIONS = rules.Reason("贡献只说明分数在算术上来自哪些输入，不是股票涨跌的原因。四种方法各算各的，贡献不能相加。",
                             "A contribution only shows, as arithmetic, which inputs the score comes from. It is not a reason why a stock rises or falls. The four methods are calculated separately, and their contributions cannot be added together.")


#: fifth supplement, (6), word for word: it belongs to the model of the test year 2025, whose study read three formulas with the computer's rounding in them
ROUNDED, ROUNDING = 2025, rules.Reason("研究时，模型的三项输入在一部分股票上受到计算机微小计算误差的影响；这里已经去掉。按 2025 年 1 至 8 月逐日比较，得分最高的 250 只平均有 4 至 5 只与研究时不同，最多 15 只。",
                                       "In the study, tiny calculation errors made by the computer affected three of the model's inputs for some of the stocks; they are removed here. Compared day by day from January to August 2025, 4 to 5 of the 250 highest-scoring stocks differ from the study on average, and at most 15.")


#: fifth supplement, (8): of a stock of the last list that would stay although it cannot be scored
NO_BETA = rules.Reason("除权变动没有查明、当晚又没有 beta 的股票不再保留，离开名单", "Stocks whose ex-day is not settled and that have no beta this evening are not kept and leave the list")


def notes(about: Mapping, day: pd.Timestamp, sessions: pd.DatetimeIndex, before: str | None) -> list[rules.Reason]:
    """What stands on every list, whatever the verdict of the registered test (rules 2 and 4 of section 12)."""
    learnt = pd.Timestamp(about["last session of the training"])
    old = ((sessions > learnt) & (sessions <= day)).sum() > about["longest way from the training in the study, sessions"]
    if old and str(learnt.date()) != LEARNT:
        raise evening.Refused(f"the fixed sentence on the age of the model speaks of {LEARNT}, and this model has learned up to {learnt.date()}")
    days = lists.list_days(sessions)
    between = [str(d.date()) for d in days[(days > pd.Timestamp(before)) & (days < day)]] if before else []
    return [CONTRIBUTIONS, *([AGE] if old else []), *([ROUNDING] if about["year"] == ROUNDED else []),
            rules.Reason("供应商晚录的增减持未计入。", "Trades of large shareholders that the source enters late are not counted."),
            rules.Reason("第一份名单从空仓开始，没有加分，因此与研究里连续的账本不同。", "The first list starts from nothing held and without a bonus, so it differs from the study's continuous book.") if before is None else
            rules.Reason(f"接续 {before} 的名单。" + (f"其间没有名单的信号日：{'、'.join(between)}。" if between else ""), f"Goes on from the list of {before}." + (f" Signal days between without a list: {', '.join(between)}." if between else ""))]


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def sessions() -> pd.DatetimeIndex:
    """Of the calendar as the daily job keeps it: the hours of an evening go by the next session."""
    return tables.Raw(first.DATA, first.FLOWS, DAILY, {}).sessions


def cmd_list(args: argparse.Namespace) -> None:
    """Nothing but the try is written for an evening that rule 3 does not let be scored. When no list meets the limits this is written, and the names of the last list stay. An evening that has its list is
    computed again and held against it, bit for bit, and nothing of it is written anew."""
    started, (said, day) = time.perf_counter(), read_day(args.inputs)
    when = pd.Timestamp(said["day"])
    evening.may_read(when, read_json(DECISION))
    later = after_the_study(said)
    book = the_book(args.book) if later else lists.Book(args.book)
    if not (cut_short := is_second(book, when)):
        lists.may_be_listed(when, sessions(), None if (newest := said["newest session of the later tables"]) is None else pd.Timestamp(newest), now())
    about = checked(args, later)
    (before, held), there = book.last(when), book.of(when)
    with aside(args.book / "again") as work:
        found, _, by, table = scored(args, said, day, work, cut_short)
        verdict, why = lists.MADE, None
        try:
            names = lists.the_list(day, table, held)
            names.to_parquet(work / lists.LIST, index=False)
        except lists.NoList as impossible:
            verdict, why, names = lists.KEPT, {"zh": f"没有一份名单能满足全部限制，上一份名单不变。程序的原话：{impossible}", "en": f"No list is within all the limits, and the last one stays. In the program's words: {impossible}"}, None
        if there:
            was, again = {name: digest for name, digest in there["metrics"]["sha256"].items() if name != "list.json"}, {p.name: hash_file(p) for p in work.iterdir()}
            same = {"inputs": said["files"][DAY], "model": hash_file(args.model / MANIFEST), **book.rules_of(said["day"])}
            if again != was:
                book.void(when, now(), args.command, current_git_hash(), was, again, same)
            book.tried(when, now(), args.command, lists.SAME, current_git_hash(), {"sha256": again, **same})
            print(f"{book.at(said['day'])}: computed again, every bit as it was written", usage(started), flush=True)
            return ended(verdict)
        new = book.new(when)
        for path in sorted(work.iterdir()):
            os.replace(path, new / path.name)
    gone = [] if names is None else pd.Index(day["symbols"])[lists.staying(day, held)[1]].tolist()
    code, short = code_files(), {"names": len(held if names is None else names), "the list before": before, "last session of its training": about["last session of the training"], **by, "model": hash_file(args.model / MANIFEST), "inputs": said["files"][DAY]}
    write_json(new / "list.json", {"day": said["day"], "verdict": verdict, "why there is no list": why, "kept": [{"symbol": x, "why": lists.STAYS} for x in (() if names is None else names.loc[names["kept"], "symbol"])], "not kept": [{"symbol": x, "why": vars(NO_BETA)} for x in gone], **short, "model of the test year": about["year"], "to be said": [vars(x) for x in (*notes(about, when, sessions(), before), *([rules.Reason(f"{NO_BETA.zh}：{'、'.join(gone)}。", f"{NO_BETA.en}: {', '.join(gone)}.")] if gone else []))],
                                   "rule 3": found.as_dict(), "what the numbers are": evening.MEANING, "files of the model": about["files"],
                                   "inputs": {"files": said["files"], "raw": said["inputs"], "sources that were behind": said["sources that were behind"]}, **this_machine(args), "code": code, "made at": utc_now_iso(), "runtime": usage(started)})
    entry = book.add(when, verdict, "scripts/hybrid_evening.py list", current_git_hash(), config_hash({"model": about["files"], "code": code}), short, lambda: lists.still(when, sessions(), now()))       # it has taken a while
    print(f"{book.at(said['day'])}: {verdict}, {short['names']} names, line {entry['sequence']} of the ledger, {entry['record_hash']}", usage(started), flush=True)
    ended(verdict)


def ended(verdict: str) -> None:
    if verdict == lists.KEPT:
        raise Ended("no list is within the limits; the last one stays", 7)


def cmd_late(args: argparse.Namespace) -> None:
    """Rule (10) of the supplement: the trades of large shareholders that the source entered after the evening of the last list. That evening's columns are computed again from the next complete fetch; for how many
    stocks they changed is told and written down. The list stays as it is."""
    started, (said, day) = time.perf_counter(), read_day(args.inputs)
    when, book = pd.Timestamp(said["day"]), the_book(args.book) if after_the_study(said) else lists.Book(args.book)
    evening.may_read(when, read_json(DECISION))
    made = book.standing()
    if not made or made[-1]["window"]["signal"] != said["day"] or made[-1]["metrics"]["inputs"] != said["files"][DAY]:
        raise evening.Refused(f"these are not the inputs of the last list of this book{', ' + made[-1]['window']['signal'] if made else ''}")
    raw = raw_tables(when, args.more)
    raw = replace(raw, entered=raw.more["holders"].up_to, leave=(when, frozenset(symbol for who in said["states that are not known"]["of the day"].values() for symbol in who)))
    if raw.answers_for("holders") <= when:
        raise evening.Refused(f"the trades of large shareholders were read up to {raw.more['holders'].up_to} only: this is no later fetch than that of the evening")
    found = evening.changed_since(day, evening.fields_on(raw, when), evening.sources_on(raw, runner.sources(), when), runner.switches(), wanted_in(said), args.device)
    book.tried(when, now(), args.command, lists.LATE, current_git_hash(), {"stocks with another value": found, "raw": tables.hashes(raw, ("holders",), when), **book.rules_of(said["day"])})
    for name, n in found.items():
        print(f"{name}: {n} stocks have another value than on the evening of {said['day']}")
    print("the list stays as it is", usage(started), flush=True)


MOVED, FURTHEST = 0.01, 10                       # rule 1 of section 12, for the three days that the study has scored too


def too_far(one: Mapping) -> bool:
    return rules.part_of(one["stocks on another place"], one["stocks"]) > MOVED or one["furthest move in places"] > FURTHEST


def by_rule_1(args: argparse.Namespace, about: Mapping, when: pd.Timestamp, table: pd.DataFrame, day: Mapping[str, np.ndarray]) -> dict | str:
    """The two comparisons of the fifth supplement, (3), for a day whose inputs are all the evening's own. The first: its scores against those of the day in the array of the whole year, both with the formulas by the rule.
    The second: with the ranks that the study's model was given for the formulas on the edge, against the study's scores."""
    if isinstance(none := against_the_study(args, about["year"], when, table, day), str):
        return none
    _, whole = the_year(args)
    n, symbols = whole["sessions"].tolist().index(str(when.date())), pd.Index(whole["symbols"])
    kept, who = evening.Kept.load(args.model, args.device), day["symbols"][day["universe"]]
    row = symbols.get_indexer(pd.Index(who))
    with cards.used(args.device):
        other = evening.score_alone(kept, evening.with_other_ranks(day, kept.wanted, symbols, whole["edge"][:, :, n]), args.device)
    return {"against the year by the rule": by_rule.moved(table.set_index("symbol")["score"].loc[who].to_numpy(), whole[model.MAIN][row, n]),
            "with the study's ranks, against the study": by_rule.moved(other, stored_scores(args, about["year"])[model.MAIN][row, n])}


def against_the_study(args: argparse.Namespace, year: int, when: pd.Timestamp, table: pd.DataFrame, day: Mapping[str, np.ndarray]) -> dict | str:
    """The scores of the day against those of the study: what the rule on the formulas changes too, so it is told and has no limit (fifth supplement, (3))."""
    sessions, symbols = (pd.read_parquet(args.first / f"store/{name}.parquet").iloc[:, 0] for name in ("sessions", "symbols"))
    plan = model.Plain(args.first / "store", args.study / "store").windows[year].test
    if when.year != year:
        return f"the study scored this day with another model: it lies in {when.year}, and this is the model of the test year {year}"
    at = int(pd.DatetimeIndex(sessions).get_loc(when)) - plan[0]
    if not 0 <= at <= plan[1] - plan[0]:
        return "the study has no score of this day: its test year ends one session before its data, because a list needs a next day"
    with np.load(args.study / f"sealed/scores/{year}.npz") as own:
        theirs = pd.DataFrame({name: own[f"{model.MAIN}{end}"][:, at] for name, end in (("score", ""), *((f"rank_{one}", f"_{one}") for one in model.LEARNERS))}, index=symbols).loc[table["symbol"]]
    there = np.asarray(model.Plain(args.first / "store", args.study / "store")["universe"][:, plan[0] + at])
    if other := set(symbols[there]) ^ set(table["symbol"]):
        raise SystemExit(f"{len(other)} stocks were scored by only one of the evening and the study: {sorted(other)[:5]}")
    mine, out = table.set_index("symbol"), {}
    for name in theirs:
        a, b = mine[name], theirs[name]
        if name == "score":
            same_day = [_names(day, table.assign(score=table["symbol"].map(x))) for x in (a, b)]
        out[name] = {"stocks": len(a), "different": int((a.to_numpy() != b.to_numpy()).sum()), "largest": float(np.abs(a - b).max()), **by_rule.moved(a.to_numpy(), b.to_numpy())}
    out["score"]["names of the 250 that differ"] = None if None in same_day else len(same_day[0] - same_day[1])
    return out


def _names(day: Mapping[str, np.ndarray], table: pd.DataFrame) -> set[str] | None:
    """Who would be listed from nothing held; None when no list meets the limits."""
    try:
        return set(lists.the_list(day, table, [])["symbol"])
    except lists.NoList:
        return None


def turned_down(args: argparse.Namespace, why: evening.Refused) -> evening.Refused:
    """Every refusal is written down as a try, with the hour, the reason and what it was asked of (rule (4) of the supplement), and given to ``--say``; unless rule 3 has spoken, which does both by itself."""
    if why.written:
        return why
    said = read_json(args.inputs / MANIFEST) if args.inputs and (args.inputs / MANIFEST).is_file() else {}
    day = args.day or said.get("day")
    if isinstance(why, tables.Incomplete) and args.book is None and args.command == "inputs":
        why = tables.Incomplete(f"{why}; and without --book nobody writes this try down")
    if args.book and day and not isinstance(why, lists.NoBook):
        try:
            if isinstance(why, tables.Incomplete) and lists.is_over(pd.Timestamp(day), sessions(), now()) and not (args.command == "list" and is_second(lists.Book(args.book), pd.Timestamp(day))):      # there is no later try
                why = lists.Over(str(why))
            asked = {"inputs": hash_file(args.inputs / DAY), "raw": said["inputs"]} if said and (args.inputs / DAY).is_file() else {"raw": {name: one.get("files") for name, one in read_json(args.more).items()} if args.more else {}}
            lists.Book(args.book).tried(pd.Timestamp(day), now(), args.command, lists.REFUSED, current_git_hash(), {"why": str(why), "rule 3": refusal(why).as_dict(), **asked})
        except (evening.Refused, ValueError, RuntimeError, OSError, AttributeError) as other:
            print(f"this try could not be written down: {other}", file=sys.stderr, flush=True)
    write_answer(args, day, refusal(why))
    return why


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("keep", "year", "inputs", "compare", "ask", "score", "list", "late", "reference", "part"))
    parser.add_argument("--study", type=Path, help="folder of ALPHA_C37, or of a rehearsal of it")
    parser.add_argument("--first", type=Path, help="folder of its first round")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--year", type=int)
    parser.add_argument("--day")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--book", type=Path, help="list, late, and for an evening after the study ask, score and inputs: the folder of all the lists and of the ledger, in which every try is written down")
    parser.add_argument("--more", type=Path, help="inputs: the file that names what goes on with each raw table after the end of the study; beside it lies the manifest.json of its evening")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="ask and score: the figures of the study's own days")
    parser.add_argument("--name", choices=tuple(PARTS), help="part, for the child processes")
    parser.add_argument("--other-code", nargs="*", default=[], help="keep: files of the fitting code that are known to have changed since the study, by their path in the repository")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="keep, year, score and list: the card unless told otherwise; inputs and compare: the processor")
    parser.add_argument("--say", type=Path, help="inputs, ask, score and list: a new file for the answer of rule 3, or for the refusal")
    parser.add_argument("--each-day", action="store_true", help="year: hold every day of the year, computed alone on this machine, against the stored file and the study")
    parser.add_argument("--rehearse", action="store_true", help="ask alone: for any session and at any hour, in no book")
    args = parser.parse_args(argv)
    needed = {"keep": ("study", "first", "calibration", "year", "out"), "year": ("model", "study", "first", *(("out",) if args.each_day else ())), "inputs": ("day", "out"), "compare": ("inputs", "study", "first"), "ask": ("inputs",), "score": ("model", "inputs", "out"), "list": ("model", "inputs", "book"), "late": ("inputs", "more", "book"), "reference": ("study", "first", "out"), "part": ("name", "day", "out")}[args.command]
    if lost := [name for name in needed if getattr(args, name) is None]:
        parser.error(f"{args.command} needs {' '.join('--' + name for name in lost)}")
    if args.command == "year" and not args.each_day:
        args.out = args.out or year_folder(args.model)
    if args.command == "score" and args.study and not args.first:
        parser.error("score --study needs --first")
    if args.rehearse and (args.command != "ask" or args.book):
        parser.error("--rehearse is for ask alone, and without --book")
    if args.say and args.command not in ("inputs", "ask", "score", "list"):
        parser.error(f"{args.command} gives no answer to --say")
    if args.say and args.say.exists():
        raise SystemExit(f"refusing to write: {args.say} is there")
    args.device = args.device or ("cuda" if args.command in ("keep", "year", "score", "list") else "cpu")
    try:
        if args.book:
            lists.Book(args.book)                                                                          # refused before anything is written there
        in_book = alone(args.book / "book") if args.book and args.command != "inputs" else nullcontext()      # its lock lies inside it
        its_own = nullcontext() if args.command in ("list", "late") else alone(args.inputs if args.command in ("compare", "ask") else work_folder(args.out) / args.name if args.command == "part" else args.out)
        with its_own, in_book:
            if args.book and args.command != "inputs":
                end_what_is_open(args.book)
            elif args.book:                                                                                # ``inputs`` keeps nobody from the book for the time it takes: if another command has it now, that one writes the line
                with suppress(SystemExit), alone(args.book / "book"):
                    end_what_is_open(args.book)
            if args.device == "cuda" and args.command in ("compare", "late", "reference"):
                this_machine(args)
            {"keep": cmd_keep, "year": cmd_year, "inputs": cmd_inputs, "compare": cmd_compare, "ask": cmd_ask, "score": cmd_score, "list": cmd_list, "late": cmd_late, "reference": cmd_reference, "part": cmd_part}[args.command](args)
    except (evening.Refused, torch.cuda.OutOfMemoryError) as why:
        why = turned_down(args, why if isinstance(why, evening.Refused) else cards.InUse(str(why).split("\n")[0]))
        print(f"REFUSED: {why}", file=sys.stderr, flush=True)
        raise Ended(f"REFUSED: {why}", why.code) from None


if __name__ == "__main__":
    main()
