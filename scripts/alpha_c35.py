#!/usr/bin/env python3
"""Runner of ALPHA_C35: trading the next morning instead of at the next close (docs/research/preregistrations/ALPHA_C35_preregistration.md).

  one     question 1: the first round's own list and the benchmark, priced on the morning panel, against what they earned at the close
  two     question 2: the last round that has run, with labels, books and benchmark on the morning panel. Whether it may run
          follows from the verdicts in the ledger (section 5); there is no option for it
  check   say what keeps a question from running (with --question)

The evaluator is not changed. It is given another panel (scripts/u0_morning_panel.py). The order of the ledger, the seals, the
corrections and the steps in child processes are the code of scripts/alpha_c33.py and scripts/alpha_c34.py.

``--rehearsal SEED --ledger FILE --first DIR --world DIR`` runs on a made-up market (tests/research/alpha_c35_world.py): its two
panels are in DIR, so none of its figures is about a real stock, and they are shown.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import shutil
import sys
from collections.abc import Iterator, Mapping
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]      # first, whatever PYTHONPATH names

import alpha_c34 as earlier  # noqa: E402

from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED  # noqa: E402
from quantagent.data.ashare.gold_bridge import MASK_FALSE, MASK_TRUE, build_labels, carry_no_trade_prices, no_trade_mask  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import fields  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_result as result  # noqa: E402
from quantagent.research import alpha_second as second  # noqa: E402
from quantagent.research.alpha_steps import EVERY, LAST_DAY, TEST_YEARS, TRAINING_FROM, Store, Training, label_rows, scores  # noqa: E402

first, guard, keep, keep_json, read_json = earlier.first, earlier.guard, earlier.keep, earlier.keep_json, earlier.read_json
DOC = REPO / "docs/research/preregistrations/ALPHA_C35_preregistration.md"
FINAL = r"^\W*ALPHA_C35 定稿提交：`([0-9a-f]{40})`"
PROGRAM = (*earlier.PROGRAM, "scripts/alpha_c35.py", "scripts/u0_morning_panel.py")
MORNING = first.DATA / "u0/morning_execution/v1/execution_panel.parquet"
CHECKS = {MORNING.with_name("checks.json"): ("morning execution",)}
#: the lists hold only what the evaluator buys on the evening of the signal (checked for every list on the daily panel). Variant C
#: would look at the states of that day once more, and on this panel those are the states of the morning before the signal
VARIANT = "A_flags_raw"
EVERYONE, MAIN, FLAGS, BEFORE, BASE = first.EVERYONE, "main", "flags", earlier.BEFORE, "base"
#: question 1; the last book is priced at the close: only the panel may differ from the first round, so it must earn to the last digit what it earned then
ONE = {f"{who}_0_{bps}": (who, 0, bps) for bps in (8, 15) for who in (MAIN, EVERYONE)} | {"first_0_8": (BEFORE, 0, 8)}
BENCHMARK = {name: book for name, book in first.BOOKS.items() if book[0] == EVERYONE}
TWO = {name: book for name, book in first.BOOKS.items() if book[0] == MAIN} | BENCHMARK
WITH_ITEMS = TWO | {"flags_0_8": (FLAGS, 0, 8)}

GOAL, EFFECTIVE, UNSEEN, CLOSED = "GOAL REACHED IN DEVELOPMENT", "EFFECTIVE", "CANNOT TELL", "CLOSED (this configuration)"
BETTER, WORSE = "THE MORNING IS BETTER", "THE MORNING IS WORSE"
#: section 5: verdict of the last round that has run -> outcomes of question 1 after which question 2 runs
RUNS = {GOAL: (), EFFECTIVE: (BETTER, UNSEEN), UNSEEN: (BETTER, UNSEEN), CLOSED: (BETTER,)}
DISK_GB = 25                                     # both questions write about 18: every book keeps a record of each of its trades
SAME_LABELS = 0.9999                             # share of the training cells in which the label code gives the first round's again


@contextlib.contextmanager
def instead(module: object, **values: object) -> Iterator[None]:
    """The earlier rounds' code with other constants, as long as this lasts; the files themselves must stay as they are."""
    before = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in before.items():
            setattr(module, name, value)


class TooEarly(Exception):
    """The earlier rounds are not where a question of this one can start."""


class Stopped(SystemExit):
    """A control of section 10 does not hold: no answer. Exit code 4, as for the controls inside a step."""

    def __init__(self, why: str):
        print(f"STOPPED: {why}", flush=True)
        super().__init__(4)


def still_running(out: Path) -> list[int]:
    """Steps and books of this folder that a killed parent has left behind: they go on by themselves, with their memory."""
    found = []
    for place in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            words = (place / "cmdline").read_bytes().split(b"\0")
            if str(out).encode() in words and b"--made-from" in words:
                found.append(int(place.name))
    return sorted(found)


def outcome(low: float, high: float) -> str:
    if not np.isfinite([low, high]).all():
        raise ValueError("the interval is not a number")
    return BETTER if low > 0 else WORSE if high < 0 else UNSEEN


def by_period(daily: pd.Series) -> dict[str, float]:
    """The interval of ``alpha_result`` on the means of five sessions, from the eve of one trade to the eve of the next.

    The series starts on the first day of trading. A last period that is not whole is in the estimate and not in the interval.

    One book is worth its price at eleven, the other its price at the close: what moves between the two is in the difference of a day
    and leaves it again the next. Over a period it cancels but for its two ends, so the interval is about half as wide and still
    holds. The mean block of 21 is now 21 periods, 105 sessions.
    """
    whole = daily.to_numpy()[:len(daily) // EVERY * EVERY].reshape(-1, EVERY).mean(1)
    found = result.interval(pd.Series(whole))
    return {**found, "estimate": float(daily.mean() * result.SESSIONS * 100), "sessions": len(daily), "periods": len(whole)}


def label_grids(bars: pd.DataFrame, cannot: np.ndarray, store: Store, horizons: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Labels as the certified build makes them, from any panel of prices: bought at the stock's next row, sold ``h`` rows later.

    ``bars``: rows of the panel with raw prices; ``cannot``: whether the stock could not be bought on that row. The rows are those
    the certified labels count: sessions with a trade and vendor bars without one, no announced halt. A stock that cannot be sold
    at its exit counts with the price the panel has there.
    """
    own = bars["gap_classification"].isin([GAP_TRADED, GAP_NO_TRADE]).to_numpy()
    rows = bars.loc[own, ["symbol", "trade_date"]].assign(close=bars["close"][own] * bars["adjust_factor"][own], mask_limit_up=np.where(cannot[own], MASK_TRUE, MASK_FALSE))
    made, _ = build_labels(rows, horizons=horizons, last_exit=pd.Timestamp(LAST_DAY))
    return label_rows(made.assign(eligible_for_training=True), store.symbols, store.sessions, horizons)


class Layers(second.WithItems):
    """The first round's store, what the second round added to it, and what this one puts in the place of either. Only the last is written."""

    def __init__(self, folder: Path, between: Path | None, more: Path):
        super().__init__(folder, more)
        self.between = between

    def __getitem__(self, name: str) -> np.ndarray:
        inner = self.between / f"{name}.npy" if self.between else None
        return np.load(inner, mmap_mode="r") if inner and inner.exists() and not (self.more / f"{name}.npy").exists() else super().__getitem__(name)

    def engine(self, *args, **kwargs):
        return super().engine(*args, **kwargs) if self.between else Store.engine(self, *args, **kwargs)              # the items are in the second round's


class Study(earlier.Study):
    """What both questions share: the text, the panels, what an earlier round has left, and a book on the morning panel."""
    script, question, design = "alpha_c35", "", None
    doc, checks = property(lambda self: DOC), property(lambda self: CHECKS)

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        if self.real is bool(args.world):
            raise guard.Refused("a rehearsal needs a --world of made-up panels, and the study has none")
        self.daily, self.morning = (first.PANEL, MORNING) if self.real else ((args.world.resolve() / f"{name}.parquet") for name in ("close", "morning"))
        if not self.real and self.daily.is_relative_to(first.DATA):
            raise guard.Refused("the world of a rehearsal is made up, it does not lie among the real data")

    # -- what the study rests on ------------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        panels = {f"panel from {day}": first.DATA / path for day, path in fields.PANELS.items()} if self.real else {"daily panel": self.daily}
        return {**panels, "morning execution": self.morning, "quarantine": REPO / "configs/quarantined_windows.json"}

    def code(self) -> dict[str, str]:
        return {**super().code(), **{f"scripts/{name}.py": hash_file(REPO / f"scripts/{name}.py") for name in ("alpha_c35", "u0_morning_panel")}}

    def problems(self) -> list[str]:
        return first.Study.problems(self) + self.not_final() + ([why] if (why := self.not_yet()) else [])

    def not_final(self) -> list[str]:
        with instead(earlier, DOC=DOC, FINAL=FINAL, PROGRAM=PROGRAM):
            return super().not_final()

    def of(self, run: str, kind: str) -> dict | None:
        found = [r for r in self.ledger.read(self.family) if r["trial_id"].split("#")[0] == f"{run}:{kind}"]
        return found[-1] if found else None

    @cached_property
    def last_round(self) -> tuple[str, str]:
        """The last round that has run and its verdict: "ALPHA_C34:round2", or round one where the second did not run or ended without books."""
        one, two = self.of(first.RUN_ID, "verdict"), self.of(earlier.Study.run_id, "verdict")
        if one is None or one["verdict"] not in RUNS:
            raise TooEarly(f"the first round has no books: {one and one['verdict']}")
        # its control stops it without a verdict of its own; then a line in section 11 says so, which counts only for a round that has begun
        ended = self.of(earlier.Study.run_id, "start") is not None and bool(re.search(r"^第二轮 BLOCKED：\S", guard.section(DOC.read_text(), 11), re.M))
        if one["verdict"] not in second.DESIGNS or (two is None and ended) or (two and two["verdict"] == "BLOCKED"):
            if two and two["verdict"] != "BLOCKED":
                raise TooEarly("the ledger holds a second round that the first one's verdict does not allow")
            return first.RUN_ID, one["verdict"]
        if two is None or two["verdict"] not in RUNS:
            raise TooEarly("the second round comes first: the ledger holds no verdict of it")
        return earlier.Study.run_id, two["verdict"]

    def left_by(self, run: str, kind: str, name: str) -> Path:
        """A list or the net values an earlier round has left, only if they are what the ledger says."""
        entry, order = self.of(run, "verdict"), self.of(run, "books")
        folder = Path(entry["metrics"]["folder"])
        path, digest = ((folder.parent / f"lists/{name}.parquet", order["metrics"]["lists"][name]) if kind == "list" else
                        (folder / f"{name}/nav.parquet", entry["metrics"]["net values"][name]))
        if hash_file(path) != digest:
            raise guard.Refused(f"{name} of {run} is not what the ledger names")
        return path

    def log_of(self, path: Path, who: str) -> pd.Series:
        return result.daily_log(pd.read_parquet(path)["nav"], first.CASH[EVERYONE if who == EVERYONE else "book"])

    # -- the whole ------------------------------------------------------------------------
    def run(self) -> None:
        if why := self.not_yet():                # before anything is written
            raise guard.Refused(why)
        if left := still_running(self.out):
            raise guard.Refused(f"processes of an earlier start are still at work in this folder: {left}; stop their whole group first (section 9)")
        if (free := shutil.disk_usage(self.first).free / 1e9) < DISK_GB:
            raise guard.Refused(f"{free:.1f} GB of disk are free, {DISK_GB} are needed")
        first.Study.run(self)

    def command(self, what: str, name: str) -> list[str]:
        return [*super().command(what, name), "--question", self.question, *([] if self.real else ["--world", str(self.args.world.resolve())])]

    def price(self) -> Path:
        try:
            folder = first.Study.price(self)
        except SystemExit:
            tried = self.kept / f"attempt{len(self.entries('books'))}"
            for name in self.wanted:
                if not (tried / name / "nav.parquet").exists():
                    print(f"cause of {name}:", earlier.cause(tried / name / "log.txt"), flush=True)
            raise
        for name, (run, theirs) in self.again.items():
            now, then = (pd.read_parquet(path)["nav"] for path in (folder / name / "nav.parquet", self.left_by(run, "book", theirs)))
            if not now.index.equals(then.index) or (n := int((now != then).sum())):
                raise Stopped(f"the evaluator is not that of {run}: {theirs} has another net value" + (f" on {n} days" if now.index.equals(then.index) else ", and other days"))
        return folder

    def book(self) -> None:
        """Child process: as in the first round, but on the morning panel. That every listed name may be bought is asked of the daily panel."""
        who, phase, _ = self.wanted[self.args.name]
        if n := books.not_bought(pd.read_parquet(self.kept / f"lists/{who}_{phase}.parquet"), self.daily):
            raise RuntimeError(f"{n} listed names are none the evaluator would buy on the evening of the signal")
        with instead(first, PANEL=self.daily if who == BEFORE else self.morning, VARIANT=VARIANT), instead(books, not_bought=lambda rows, panel: 0):
            super().book()

    def weigh_round(self, folder: Path, shapes: Mapping) -> tuple[dict, str, dict[str, pd.Series]]:
        """The verdict and the gates of a round, by the first round's own functions."""
        log = {name: self.log_of(folder / name / "nav.parquet", who) for name, (who, _, _) in self.wanted.items()}
        strategy, everyone, trials = log["main_0_8"], log["everyone_0_8"], self.ledger.family_count(self.family)
        found = result.interval(result.difference(strategy, everyone))
        gates = result.gates(strategy, everyone, dear=(log["main_0_15"], log["everyone_0_15"]), trials=trials, capital=first.CASH["book"],
                             phases={p: result.difference(log[f"main_{p}_8"], log[f"everyone_{p}_8"]) for p in first.PHASES[1:]},
                             turnover=read_json(folder / "main_0_8/result.json")["turnover"], lists=shapes["main_0"])
        growth_gap = result.yearly_growth(strategy) - result.yearly_growth(everyone)
        verdict = result.verdict(found["low"], found["high"], growth_gap, all(g["pass"] for g in gates.values()))
        return {"net excess a year in the morning, pp": found, "difference of yearly growth, pp": growth_gap, "trials": trials, "gates": gates}, verdict, log


class One(Study):
    """Question 1: D = net excess of the first round's list in the morning less that at the close."""
    question, run_id, models = "one", "ALPHA_C35:one", tuple(name for name, book in ONE.items() if book[0] == MAIN)
    wanted, again = property(lambda self: ONE), {"first_0_8": (first.RUN_ID, "main_0_8")}

    def not_yet(self) -> str:
        try:
            self.last_round                      # so that the second round's trials are counted before these
        except TooEarly as error:
            return str(error)
        return ""

    def steps(self) -> Iterator[str]:
        yield "lists"

    def make_lists(self) -> None:
        for name, theirs in (("main_0", "main_0"), ("first_0", "main_0"), ("everyone_0", "everyone_0")):
            path = self.left_by(first.RUN_ID, "list", theirs)
            keep(self.kept / f"lists/{name}.parquet", lambda new, path=path: shutil.copyfile(path, new))

    def weigh(self, folder: Path) -> tuple[dict, str]:
        def pair(path_of) -> dict[str, pd.Series]:
            return {name: self.log_of(path_of(name), who) for name, (who, _, _) in ONE.items() if who != BEFORE}

        morning, close = pair(lambda name: folder / name / "nav.parquet"), pair(lambda name: self.left_by(first.RUN_ID, "book", name))
        gain = {name: result.difference(morning[name], close[name]) for name in morning}
        d = {bps: result.difference(gain[f"main_0_{bps}"], gain[f"everyone_0_{bps}"]) for bps in (8, 15)}
        excess = {name: result.difference(both["main_0_8"], both["everyone_0_8"]) for name, both in (("in the morning", morning), ("at the close", close))}
        found, alone = by_period(d[8]), by_period(gain["main_0_8"])
        return {"D, net excess a year in the morning less at the close, pp": found, "of D, the list alone": alone, "of D, the benchmark alone, which counts against it": by_period(gain["everyone_0_8"]),
                "the list itself": "earns more in the morning" if alone["low"] > 0 else "is not shown to earn more in the morning: D may come from the benchmark",
                "decides whether question 2 runs, with the verdict of": list(self.last_round),
                "trials": self.ledger.family_count(self.family),
                "described": {"D at 15 bps": by_period(d[15]), "D by day, the wider interval": result.interval(d[8]),
                              "net excess a year, pp": {name: result.interval(x) for name, x in excess.items()},
                              "list in the morning": result.describe(morning["main_0_8"], morning["everyone_0_8"]),
                              "turnover a day": read_json(folder / "main_0_8/result.json")["turnover"]},
                "folder": str(folder), "net values": {name: hash_file(folder / name / "nav.parquet") for name in ONE}}, outcome(found["low"], found["high"])


class Two(Study):
    """Question 2: the last round that has run, taught and traded in the morning."""
    question, run_id = "two", "ALPHA_C35:two"
    again = {"everyone_0_8": (One.run_id, "everyone_0_8")}

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        try:
            self.items = self.last_round[0] == earlier.Study.run_id
        except TooEarly as error:
            raise guard.Refused(str(error)) from None
        between = Path(self.of(earlier.Study.run_id, "verdict")["metrics"]["folder"]).parents[1] / "store" if self.items else None
        self.closes, self.store = Layers(self.first / "store", between, self.out / "nothing"), Layers(self.first / "store", between, self.out / "store")

    wanted = property(lambda self: WITH_ITEMS if self.items else TWO)
    models = property(lambda self: tuple(name for name, book in self.wanted.items() if book[0] != EVERYONE))

    @cached_property
    def design(self) -> second.Design:
        return second.DESIGNS[self.of(first.RUN_ID, "verdict")["verdict"]] if self.items else second.Design((5, 20), False)

    def not_yet(self) -> str:
        base, answer = self.last_round[1], self.of(One.run_id, "verdict")
        if not RUNS[base]:
            return f"after the verdict {base} question 2 does not run (section 5)"
        if answer is None:
            return "question 1 comes first"
        return "" if answer["verdict"] in RUNS[base] else f"after {base} and {answer['verdict']} question 2 does not run (section 5)"

    def pinned(self, name: str) -> Path:
        """A list of the first round by the ledger. Its formulas and the scores of both rounds follow from the controls: from them the
        ledger's own lists must come out again."""
        return self.left_by(first.RUN_ID, "list", Path(name).stem) if "/lists/" in name else self.first / name

    def steps(self) -> Iterator[str]:
        yield from ("store", *(f"year_{year}" for year in TEST_YEARS), "lists")

    def make_store(self) -> None:
        if self.real and (wrong := sorted(name for name, digest in read_json(earlier.STORE).items() if hash_file(self.first / "store" / name) != digest)):
            raise guard.Refused(f"not the store the searches of the first round read: {wrong}")
        horizons = tuple(sorted({5, 20, *self.design.horizons}))
        columns = ["symbol", "trade_date", "close", "volume", "adjust_factor", "gap_classification", "is_suspended", "is_limit_up"]
        when = [("trade_date", ">=", TRAINING_FROM), ("trade_date", "<=", pd.Timestamp(LAST_DAY))]
        read = {name: pd.read_parquet(path, columns=[*columns, *more], filters=when).query("symbol in @self.store.symbols").reset_index(drop=True)
                for name, path, more in (("close", self.daily, ["limit_up_status"]), ("morning", self.morning, []))}
        bars, said = carry_no_trade_prices(read["close"], no_trade_mask(read["close"][["volume"]])), {}
        cannot = bars["volume"].fillna(0).le(0) | bars["limit_up_status"].eq(MASK_TRUE) | bars["is_suspended"]
        again, there = label_grids(bars, cannot.to_numpy(bool), self.store, horizons), np.array(self.store["universe"])
        there[:, :self.store.windows[TEST_YEARS[0]].first] = False
        for h in horizons:
            stored, now = np.array(self.closes[f"y{h}"])[there], again[f"y{h}"][there]
            ends = np.where(np.isfinite(now), np.array(self.closes[f"exit{h}"])[there] == again[f"exit{h}"][there], True)
            said[f"y{h}"] = float((np.isclose(stored, now, rtol=1e-5, atol=1e-6, equal_nan=True) & ends).mean())
        if min(said.values()) < SAME_LABELS:
            raise ValueError(f"at the close this code does not give the labels of the earlier round: {said}")
        bars = read["morning"]
        grids = label_grids(bars, (bars["is_suspended"] | bars["is_limit_up"]).to_numpy(bool), self.store, horizons)
        for name, grid in grids.items():
            self.store.add(name, grid)
        keep_json(self.out / "store.json", {"labels at the close that come out again": said,
                                            "training cells with a label in the morning": {f"y{h}": int(np.isfinite(grids[f"y{h}"][there]).sum()) for h in horizons}})

    def of_the_base(self, model: str, year: int) -> np.ndarray:
        folder = Path(self.of(self.last_round[0], "verdict")["metrics"]["folder"]).parent
        with np.load(folder / f"scores/{year}.npz") as own:
            return own[model]

    def make_year(self, year: int) -> None:
        """First the scores of the last round once more, from its own labels; then the same with the labels of the morning."""
        accepted = [a["text"] for a in read_json(self.first / f"sealed/found/{year}.json")[MAIN]["accepted"]]
        if self.items:
            with np.load(self.first / f"sealed/scores/{year}.npz") as own:
                before = {model: own[model] for model in (MAIN, "ridge")}
            again, _ = second.year_scores(self.closes, year, accepted, before, self.design, self.device)
            wanted = {MAIN: [*accepted, *second.INPUTS], FLAGS: [*accepted, *second.FLAGS]}
        else:
            again, wanted = scores(Training(self.closes, year, self.device), {MAIN: accepted}), {MAIN: accepted}
        control = {model: second.differences(again[model], self.of_the_base(model, year)) for model in wanted}
        if any(c["same"] < second.SAME_SHARE or not c["largest"] <= second.SAME_AT_MOST for c in control.values()):
            raise ValueError(f"the scores of the last round do not come out again for {year}: {control}")
        found = scores(Training(self.store, year, self.device, self.design.horizons), wanted)
        keep_json(self.kept / f"found/{year}.json", {"accepted by the first round": accepted, "control": control})
        keep(self.kept / f"scores/{year}.npz", lambda p: np.savez(p, **{model: found[model] for model in wanted}))

    def scores(self, shape: tuple[int, int]) -> dict[str, np.ndarray]:
        def whole(part) -> np.ndarray:
            return np.concatenate([part(year) for year in TEST_YEARS], axis=1)

        def saved(folder: Path, model: str) -> np.ndarray:
            def one(year: int) -> np.ndarray:
                with np.load(folder / f"scores/{year}.npz") as own:
                    return own[model]
            return whole(one)
        out = {BEFORE: saved(self.first / "sealed", MAIN), BASE: whole(lambda year: self.of_the_base(MAIN, year)),
               **{model: saved(self.kept, model) for model in ((MAIN, FLAGS) if self.items else (MAIN,))}}
        if any(x.shape != shape or not np.isfinite(x).all() for x in out.values()):
            raise ValueError("a score is missing")
        return out

    def make_lists(self) -> None:
        """The second round's own step. From the scores of the last round its list must come out again under the same limits."""
        with instead(earlier, BOOKS={name: book for name, book in self.wanted.items() if book[0] != EVERYONE} | {"base_0_8": (BASE, 0, 8), "first_0_8": (BEFORE, 0, 8)}):
            super().make_lists()
        if not pd.read_parquet(self.kept / "lists/base_0.parquet").equals(pd.read_parquet(self.left_by(self.last_round[0], "list", "main_0"))):
            raise ValueError("from its own scores the list of the last round does not come out again")
        for phase in first.PHASES:
            path = self.left_by(first.RUN_ID, "list", f"{EVERYONE}_{phase}")
            keep(self.kept / f"lists/{EVERYONE}_{phase}.parquet", lambda new, path=path: shutil.copyfile(path, new))

    def weigh(self, folder: Path) -> tuple[dict, str]:
        shapes, (base, before) = read_json(self.kept / "lists/shapes.json"), self.last_round
        said, verdict, log = self.weigh_round(folder, shapes)
        at_close = {who: self.log_of(self.left_by(run, "book", f"{who}_0_8"), who) for who, run in ((MAIN, base), (EVERYONE, first.RUN_ID))}
        excess, theirs = result.difference(log["main_0_8"], log["everyone_0_8"]), result.difference(at_close[MAIN], at_close[EVERYONE])
        more = {"contribution of the items: less the model with their missing flags alone, pp (decides nothing)": result.interval(result.difference(log["main_0_8"], log["flags_0_8"]))} if self.items else {}
        return {"after": [base, before, self.of(One.run_id, "verdict")["verdict"]], **said, **more,
                "less the net excess of the last round at the close, pp (decides nothing)": by_period(result.difference(excess, theirs)),
                "the last round at the close": {"verdict": before, "net excess a year, pp": result.interval(theirs),
                                                "yearly growth, %": {who: result.yearly_growth(x) for who, x in at_close.items()}},
                "yearly growth of the benchmark in the morning, %": result.yearly_growth(log["everyone_0_8"]),
                "described": {"main": result.describe(log["main_0_8"], log["everyone_0_8"]), "lists": shapes},
                "folder": str(folder), "net values": {name: hash_file(folder / name / "nav.parquet") for name in self.wanted}}, verdict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["one", "two", "check", "step", "book"])
    parser.add_argument("--question", choices=["one", "two"], help="for check, and for the child processes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path, default=earlier.FIRST, help="folder of the first round")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: for a rehearsal")
    parser.add_argument("--rehearsal", type=int, metavar="SEED")
    parser.add_argument("--world", type=Path, help="for a rehearsal: folder of the made-up panels close.parquet and morning.parquet")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--because", help="what error of the program was corrected since the start (section 10)")
    parser.add_argument("--name", help="step or book, for the child processes")
    parser.add_argument("--made-from", type=Path, help="hashes the parent has computed, for the child processes")
    args = parser.parse_args(argv)
    question = args.command if args.command in ("one", "two") else args.question
    if question is None:
        parser.error(f"{args.command} needs --question")
    study = {"one": One, "two": Two}[question](args)
    getattr(study, "run" if args.command == question else args.command)()


if __name__ == "__main__":
    main()
