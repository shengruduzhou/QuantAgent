#!/usr/bin/env python3
"""Runner of ALPHA_C37, the hybrid model (docs/research/preregistrations/ALPHA_C37_preregistration.md).

  calibrate  before the registration, on made-up labels alone (section 9): the settings of the small net, the time on the card, control 2
  pin        after the verdict of the first round: write down which of its files this round reads, with their sha256
  check      say what keeps the study from running
  run        inputs, controls, scores, lists, books, verdict, in the order and with the seals of scripts/alpha_c33.py
  after      once the ledger holds the verdict: five styles, futures, terciles of size (section 8, last paragraph), and what the known differences of the price steps would
             change (section 12); one file that nothing reads
  twice      on a finished rehearsal only, before the registration: every fit once more, bit for bit (control 4), and a record of it that the registration names
  end        with --because REASON: this round does not run, or a control has failed for good (section 1). The ledger keeps the reason; nothing runs after it

Control 3: "For the 158 library factors and for 乙 the values of the four days come from their builders, run on inputs that hold only rows
known by 22:00 of that day. They are ranked here within that day's universe, must equal the stored ranks in every cell, missing cells
included, and are what the stored models score a second time. The result files name every column, the hashes of builder, inputs and
outputs, and the cells compared; a missing column, or a hash that is not the registered one, stops the study." It shows that nobody looks
ahead; it does not show that the rows of the panel were never revised. 甲 is treated in the same way (his second reading). The gates of the tables
of 甲 and 乙 must have passed for the very files that are read.

Control 6: "For all seven years the features, the target, and each member's rows with the target values on them are built from the garbled
labels and must equal the study's own bit for bit. The number of garbled labels is recorded, separately for exits after the cutoff and for
rows cleared away, and must be above zero for both in every year. For 2019, `main` is also fitted again with all four learners in a new
process on the garbled labels, and every learner's score on every session must have the same bits." If it has not, the true labels are fitted
once more: other bits again mean that the card does not repeat itself (control 4), the same bits that control 6 has failed.

Made-up labels: "The level is the mean daily rank correlation, over all signals of 2016-2018, between the planted signal and the finished
target of three horizons, set by bisection on the one draw. The ten columns are drawn with seed 37; the noise of the two levels comes from
two different streams, [37, 3] and [37, 6]. Drawn from are the real items in the registered input files, without flags, `days_since_report`
and the evening news. If an input file changes before registration, the whole calibration is repeated with the same seeds and the reason
recorded; if a group or item only leaves the round, nothing is drawn again."

``--rehearsal SEED --ledger FILE --first DIR --calibration FILE`` runs on a finished rehearsal of the first round, as in scripts/alpha_c34.py:
artificial labels, random lists, and before the verdict every day's return is turned round at random.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cached_property
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")                        # before the card is first used: the same bits twice
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]      # first, whatever PYTHONPATH names

import alpha_c35 as third  # noqa: E402

from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import alpha_result as result  # noqa: E402
from quantagent.research import alpha_second as second  # noqa: E402
from quantagent.research import hybrid_after  # noqa: E402
from quantagent.research import hybrid_calibration as calibration  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research import hybrid_sources as files  # noqa: E402
from quantagent.research.alpha_books import random_scores, signal_days  # noqa: E402
from quantagent.research.alpha_steps import TEST_YEARS, TRAINING_FROM  # noqa: E402
from quantagent.research.peak_memory import Watch  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_SLOW_FUNDAMENTALS, TrialRecord  # noqa: E402

earlier, first, instead = third.earlier, third.first, third.instead
guard, keep, keep_json, read_json = first.guard, first.keep, first.keep_json, first.read_json
DOC = REPO / "docs/research/preregistrations/ALPHA_C37_preregistration.md"
#: the commit whose sections 1 to 9 count; it is older than the first round's verdict, and stands in the ledger of experiments
FINAL = "c54f9a601932a5225c6a59903b8269e955458da1"
PINS = REPO / "configs/alpha_c37_first_round.json"
CALIBRATION = REPO / "configs/alpha_c37_calibration.json"
#: the record that ``twice`` leaves in the folder of the rehearsal, copied here for the registration
TWICE = REPO / "configs/alpha_c37_twice.json"
CATALOGUE = REPO / "configs/alpha_c37_catalogue.csv"
#: which gated items of 丁 take part, why, and the result of their own gates ("evidence"; null for an item that is off for another reason); the files behind them;
#: the three proofs of control 3, each with the commit whose program made it; the results of the gates of 甲 and 乙. All paths are under runtime/data
TAKES_PART = REPO / "configs/alpha_c37_takes_part.json"
#: the complete list of the price steps on which two sources differ, and its manifest (section 12). Only ``after`` reads them; no input, label or book is made from them
STEPS_DIFFER = {"price steps that differ": "u0/factor_step_differences_v1/steps.parquet", "price steps that differ, manifest": "u0/factor_step_differences_v1/manifest.json"}
LEARNED_BY = tuple(f"src/quantagent/{name}.py" for name in (
    "research/hybrid_nets", "research/hybrid_model", "research/hybrid_calibration", "research/hybrid_inputs", "research/hybrid_sources", "research/alpha_steps", "research/alpha_study", "research/alpha_second",
    "research/model_comparison", "factors/judge", "factors/fields", "factors/formula", "factors/formula_engine", "factors/library", "factors/company_fields", "factors/published_items", "factors/evaluation",
    "quant_math/performance", "data/ashare/slow_characteristics", "data/ashare/minute_bars", "data/ashare/industry_sw", "data/ashare/share_capital"))
#: what decides the scores: that, how labels are read and made, and this file. ``twice`` counts for these files alone, or section 11 says why the record may stand after a change of one
FITTED_BY = (*LEARNED_BY, "src/quantagent/data/label_contract.py", "src/quantagent/data/ashare/gold_bridge.py", "src/quantagent/data/ashare/execution_panel.py", "scripts/alpha_c37.py")
MAIN, BEFORE, EVERYONE = model.MAIN, earlier.BEFORE, first.EVERYONE
ABLATIONS = tuple(name for name in model.MODELS if name != MAIN)
#: eleven trials; the first round's own list must earn to the last digit what it earned then (control 5)
TRIALS = {name: book for name, book in first.BOOKS.items() if book[0] == MAIN} | {f"{name}_0_8": (name, 0, 8) for name in ABLATIONS}
#: rounds that must have ended before this one, each with its name in section 11, where the reason stands if one has no verdict
BEFORE_THIS = {"ALPHA_C34": earlier.Study.run_id, "ALPHA_C35 问题一": third.One.run_id, "ALPHA_C35 问题二": third.Two.run_id}
KNOWN = {"20160831": 2019, "20190426": 2019, "20211029": 2021, "20240430": 2024}            # control 3: the day, and whose model scores it
AGAIN = 2019                                     # the year that is fitted a second time, the smallest window
GARBLED = 6
DISK_GB = 20
PROOFS, GATES = tuple(files.BUILDERS), ("company", "published")
MOST_MEMORY, MOST_ON_THE_CARD, GRADE = 48, 20, "searched_validation"                 # GiB (section 10); section 7
NOT_THE_SAME = "两遍不逐位相同而无法改正："                                             # control 4: only a line of section 11 with this start lets such a study run (ALPHA_C34 section 5, 3)


def takes_part() -> dict:
    """What ``TAKES_PART`` says, once it says all of it; otherwise a refusal that names everything it lacks."""
    if not TAKES_PART.exists():
        raise guard.Refused(f"{TAKES_PART} is missing: it says which gated items take part, and why")
    said = read_json(TAKES_PART)
    items, own, proofs, gates = (said.get(part) or {} for part in ("items", "files", "proofs", "gates"))
    needed = {"holders" if name in inputs.HOLDERS else "notices" if name in inputs.NOTICES else "news" for name in inputs.GATED if items.get(name, {}).get("on") is True}
    lacking = [f"item {name}: \"on\", true or false" for name in inputs.GATED if type(items.get(name, {}).get("on")) is not bool]
    lacking += [f"item {name}: \"why\"" for name in inputs.GATED if not str(items.get(name, {}).get("why") or "").strip()]
    lacking += [f"item {name}: \"evidence\", the file with the result of its gates" for name in inputs.GATED
                if not (one := items.get(name, {})).get("evidence") and not (one.get("on") is False and "evidence" in one)]
    lacking += [f"file: {name}" for name in sorted(needed - set(own))] + [f"{kind}: {name}" for kind, names, there in (("proof", PROOFS, proofs), ("gates", GATES, gates)) for name in names if name not in there]
    lacking += [f"proof {name}: \"file\" and \"commit\", the whole number" for name, one in proofs.items() if not isinstance(one, dict) or set(one) != {"file", "commit"} or not re.fullmatch("[0-9a-f]{40}", str(one["commit"]))]
    paths = [*own.values(), *gates.values(), *(one["file"] for one in proofs.values() if isinstance(one, dict) and "file" in one), *(one["evidence"] for one in items.values() if one.get("evidence"))]
    lacking += [f"{path} is not under {first.DATA}" for path in dict.fromkeys(paths) if not (first.DATA / path).is_file()]
    surplus = [*(set(items) - set(inputs.GATED)), *(set(own) - needed), *(set(proofs) - set(PROOFS)), *(set(gates) - set(GATES)), *(set(said) - {"items", "files", "proofs", "gates"})]
    if lacking or surplus:
        raise guard.Refused(f"{TAKES_PART.name} lacks {lacking}" + (f"; and has what nobody asked for: {sorted(surplus)}" if surplus else ""))
    return said


def features(proofs: bool = True) -> dict[str, Path]:
    """Every file the inputs of the model are made from; with ``proofs`` also what shows that their builders do not look ahead and that the tables and the items of 丁 passed their gates, or did not."""
    from quantagent.factors import company_items, published_items

    said = takes_part()
    base = {name: path for name, path in first.Study.inputs(None).items() if name not in ("labels", "quarantine", "cards")}
    company, published = first.DATA / company_items.FOLDER, first.DATA / published_items.FOLDER
    return {**base, "company items": company / "company_events.parquet", "published items": published / "manifest.json",
            "corporate actions": first.DATA / "u0/pit/corporate_actions.parquet",                 # 乙 was made from it, and section 12 wants it registered
            "catalogue": CATALOGUE, "takes part": TAKES_PART,
            **{f"{name} of 丁": first.DATA / path for name, path in said["files"].items()},
            **({**{f"proof, {name}": first.DATA / one["file"] for name, one in said["proofs"].items()}, **{f"gates, {name}": first.DATA / path for name, path in said["gates"].items()},
                **{f"evidence, {name}": first.DATA / one["evidence"] for name, one in said["items"].items() if one["evidence"]}} if proofs else {})}


def shut_gates() -> list[str]:
    """The tables of 甲 and 乙 whose own gates have not passed for the file the study reads."""
    given = features()
    return [f"the gates of the {name} items: {why}" for name in GATES for why in files.gates_open(read_json(given[f"gates, {name}"]), given[f"{name} items"], files.GATES[name])]


def tables(store: model.Plain, last: int | None = None) -> inputs.Tables:
    """甲 and 乙 from the first training day to session ``last``."""
    start = int(store.sessions.searchsorted(TRAINING_FROM))
    return inputs.read_tables(first.DATA, inputs.catalogue(CATALOGUE), store.symbols, store.sessions[start:None if last is None else last + 1])


def sources() -> inputs.Sources:
    return files.sources(first.DATA, {name: first.DATA / path for name, path in takes_part()["files"].items()})


def switches() -> dict[str, bool]:
    return {name: takes_part()["items"][name]["on"] for name in inputs.GATED}


def learned_by() -> dict[str, str]:
    return {name: hash_file(REPO / name) for name in LEARNED_BY}


def git(*command: str) -> bytes:
    return subprocess.run(["git", *command], cwd=REPO, capture_output=True, check=True).stdout


def is_ancestor(commit: str) -> bool:
    return not subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO, capture_output=True).returncode


def file_at(commit: str, name: str) -> str | None:
    """sha256 of a file of the repository as it was at ``commit``."""
    try:
        return hashlib.sha256(git("cat-file", "blob", f"{commit}:{name}")).hexdigest()
    except subprocess.CalledProcessError:
        return None


def machine(device: str) -> dict:
    """On what something was computed. The card is asked for its name in a process of its own, which gives back what it holds of the card."""
    name = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name())"], capture_output=True, text=True).stdout.strip() if device == "cuda" else ""
    return {"device": device, "card": name or None, "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow", "torch", "lightgbm")}}


class Study(earlier.Study):
    script, run_id, models = "alpha_c37", "ALPHA_C37:hybrid", tuple(TRIALS)              # every book is a trial (section 7)
    doc, checks = property(lambda self: DOC), property(lambda self: first.CHECKS)
    of, left_by = third.Study.of, third.Study.left_by

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        if self.real and args.calibration != CALIBRATION:
            raise guard.Refused("the study takes its settings from the registered calibration")
        self.pins, self.calibration = PINS if self.real else self.out / "pins.json", args.calibration.resolve()
        self.store = model.Plain(self.first / "store", self.out / "store")

    # -- what the study rests on ------------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        whole = first.Study.inputs(self)
        return {"first round": self.pins, "calibration": self.calibration, "labels": whole["labels"], "quarantine": whole["quarantine"], **({"control 4": TWICE} if self.real else {}),
                **{name: first.DATA / path for name, path in STEPS_DIFFER.items()}, **features()}

    def code(self) -> dict[str, str]:
        return {**super().code(), **{f"scripts/{name}.py": hash_file(REPO / f"scripts/{name}.py") for name in ("alpha_c35", "alpha_c37")}}

    def problems(self) -> list[str]:
        return first.Study.problems(self) + self.not_final() + shut_gates() + self.not_proven() + self.not_calibrated() + self.not_twice() + self.not_listed() + ([why] if (why := self.not_yet()) else [])

    def not_final(self) -> list[str]:
        """In what sections 1 to 9 are not those of the commit named before the first round's verdict."""
        if not is_ancestor(FINAL):
            return [f"the final commit {FINAL} is not part of this history"]
        if pd.Timestamp(git("show", "-s", "--format=%cI", FINAL).decode().strip()) >= pd.Timestamp(self.of_the_first("verdict")["recorded_at"]):
            return [f"the final commit {FINAL} is not older than the first round's verdict"]
        text, final = DOC.read_text(), git("show", f"{FINAL}:{DOC.relative_to(REPO)}").decode()
        return [f"section {n} is not that of the final commit" for n in range(1, 10) if guard.section(text, n) != guard.section(final, n)]

    def changed_since(self, then: Mapping[str, str], what: str) -> list[str]:
        """Files that are others now and are not named in section 11: a line with `path`：what was changed and why it may stand. So a corrected error of the program does not end a round that has begun."""
        text = guard.section(DOC.read_text(), 11)
        return [f"{what} another {name}, and section 11 does not say why it may stand" for name, digest in then.items()
                if (not (REPO / name).is_file() or hash_file(REPO / name) != digest) and not re.search(rf"`{re.escape(name)}`：\S", text)]

    def not_proven(self) -> list[str]:
        """The three proofs of control 3, all of what ``make_known`` will ask of them: nothing may fail after the start that could have failed before."""
        found = []
        for which in PROOFS:
            try:
                self.proven(which)
            except (ValueError, OSError) as error:
                found.append(f"{which}: {error}")
            else:
                found += self.changed_since(read_json(first.DATA / takes_part()["proofs"][which]["file"])["code"], f"the proof of the {which} was made with")
        return found

    def not_listed(self) -> list[str]:
        """The list that ``after`` will read must be whole before the start."""
        try:
            hybrid_after.step_differences(*(first.DATA / path for path in STEPS_DIFFER.values()))
        except (ValueError, OSError) as error:
            return [f"the list of the price steps that differ cannot be used: {error}"]
        return []

    def not_yet(self) -> str:
        """The first round has its verdict, and each round after it a verdict or, in section 11, a line that says why it has none."""
        if self.of(first.RUN_ID, "verdict") is None:
            return "the first round has no verdict"
        text = guard.section(DOC.read_text(), 11)
        open_ = [name for name, run in BEFORE_THIS.items() if self.of(run, "verdict") is None and not re.search(rf"^{name} 没有裁决：\S", text, re.M)]
        return f"these rounds come first, or section 11 says why they have no verdict: {open_}" if open_ else ""

    def not_calibrated(self) -> list[str]:
        if not self.calibration.exists():
            return ["there is no calibration"]
        said = read_json(self.calibration)
        found, made = list(calibration.read(said, self.wanted_items()).problems), said["made on"]
        if made["device"] != "cuda":
            found.append(f"the calibration was made on {made['device']}, not on the card")
        if made["versions"] != (now := machine("cpu")["versions"]):
            found.append(f"the calibration was made with other versions: {sorted(name for name, one in now.items() if made['versions'].get(name) != one)}")
        store = {name.removeprefix("store/"): digest for name, digest in read_json(self.pins)["files"].items() if name.startswith("store/")} if self.pins.exists() else {}
        if other := sorted({name for name, _ in made["store"].items() ^ store.items() if not name.startswith(("y", "exit"))}):
            found.append(f"the calibration was made from another store: {other}")
        found += [f"the calibration was made with another file: {name}" for name, digest in said["inputs"].items() if name in self.inputs() and name != "takes part" and digest != self.made_from["inputs"][name]]
        if lost := sorted(set(LEARNED_BY) - set(said["code"])):
            found.append(f"the calibration does not say which code it was made with: {lost}")
        return found + self.changed_since({name: digest for name, digest in said["code"].items() if name in LEARNED_BY}, "the calibration was made with")

    def wanted_items(self) -> list[str]:
        """Every column that this study would build. One that the calibration did not know, neither among its items nor among what had too little coverage, needs a new calibration."""
        table = inputs.catalogue(CATALOGUE)
        return [*inputs.columns(switches()), *table[inputs.COMPANY], *table[inputs.PUBLISHED]]

    def not_twice(self) -> list[str]:
        """Control 4: the record of two runs on the card must be there, whole, and about this code and these inputs."""
        if not TWICE.exists():
            return ["there is no record that every fit gives the same bits twice on the card (the command twice, after a rehearsal)"]
        said, now = read_json(TWICE), machine("cuda" if self.device == "cuda" else "cpu")
        found = [f"the two runs were made on another {name}: {said.get(name)}" for name in ("device", "card", "versions") if said.get(name) != now[name]]
        if now["device"] != "cuda":
            found.append("control 4 is asked of the card")
        cells = said["cells"]
        if set(cells) != set(map(str, TEST_YEARS)) or any(set(one) != set(self.refitted()) or not all(n["compared"] > 0 for n in one.values()) for one in cells.values()):
            found.append("the record of the two runs does not hold every model of every year")
        if any(n["differ"] for one in cells.values() for n in one.values()) and not re.search(rf"^{NOT_THE_SAME}\S", guard.section(DOC.read_text(), 11), re.M):
            found.append(f"the two runs did not give the same bits, and section 11 has no line \"{NOT_THE_SAME}\" with the reason")
        mine = self.made_from["inputs"]          # the first round of a rehearsal is not the registered one; no score knows of the list of price steps
        found += [f"the two runs were made with another file: {name}" for name in sorted(set(mine) - {"first round", "control 4", *STEPS_DIFFER}) if said["inputs"].get(name) != mine[name]]
        if lost := sorted(set(FITTED_BY) - set(said["code"])):
            found.append(f"the record of the two runs does not say which code they were made with: {lost}")
        return found + self.changed_since({name: digest for name, digest in said["code"].items() if name in FITTED_BY}, "the two runs were made with")

    @staticmethod
    def refitted() -> list[str]:
        """What ``twice`` compares in each year."""
        return [*model.MODELS, *(f"{MAIN}_{learner}" for learner in model.LEARNERS)]

    def check(self) -> None:
        """What keeps the study from running, and what the registration rests on without judging it."""
        super().check()
        said, mine = takes_part(), set(map(str, self.inputs().values()))
        for name, one in said["items"].items():
            shown = f"{one['evidence']} {self.made_from['inputs'][f'evidence, {name}'][:12]}" if one["evidence"] else "no gate"
            print(f"  item {name}: {'on' if one['on'] else 'off'}, {one['why']}; {shown}")
        for which, one in said["proofs"].items():
            for name, digest in (read_json(first.DATA / one["file"]).get("inputs") or {}).items():
                if str(first.DATA / name) not in mine:
                    print(f"  the proof of the {which} rests on a file this study does not read: {name} {digest[:12]}")

    @cached_property
    def with_books(self) -> bool:
        """Whether the first round has a list and books. Without them this round prices the benchmark itself, and controls 1 and 5 go as far as there is something to compare with."""
        return read_json(self.pins)["folder"] is not None

    @cached_property
    def design(self) -> second.Design:
        entry, pinned = self.of_the_first("verdict"), read_json(self.pins) if self.pins.exists() else {}
        if [entry["verdict"], entry["record_hash"]] != [pinned.get("verdict"), pinned.get("record_hash")]:
            raise guard.Refused("the files of the first round are not pinned, or for another verdict of it")
        return second.Design((5, 20), False)     # of the lists: no limit on styles

    @property
    def wanted(self) -> dict[str, tuple[str, int, int]]:
        return TRIALS | ({"first_0_8": (BEFORE, 0, 8)} if self.with_books else {name: book for name, book in first.BOOKS.items() if book[0] == EVERYONE})

    def pin(self) -> None:
        entry = self.of_the_first("verdict")
        if "net values" in entry["metrics"]:
            super().pin()
            said = read_json(self.pins)          # the orders of the benchmark too: ``after`` needs what it held
            name = f"{said['folder']}/{EVERYONE}_0_8/trades.parquet"
            return keep_json(self.pins, {**said, "files": {**said["files"], name: hash_file(self.first / name)}})
        if self.real and (other := self.not_final()):
            raise guard.Refused("; ".join(other))
        left = [f"sealed/{what}/{y}.{kind}" for what, kind in (("found", "json"), ("scores", "npz")) for y in TEST_YEARS]
        names = [*(str(p.relative_to(self.first)) for p in sorted((self.first / "store").iterdir())), *(left if all((self.first / name).exists() for name in left) else [])]
        found = {name: hash_file(self.first / name) for name in names}
        store = {name.removeprefix("store/"): digest for name, digest in found.items() if name.startswith("store/")}
        if self.real and (wrong := sorted({name for name, _ in store.items() ^ read_json(earlier.STORE).items()})):
            raise guard.Refused(f"not the store the searches of the first round read: {wrong}")
        keep_json(self.pins, {"verdict": entry["verdict"], "record_hash": entry["record_hash"], "folder": None, "files": found})

    # -- the whole ----------------------------------------------------------------------
    def run(self) -> None:
        if self.real and (why := self.not_yet()):                                   # before anything is written
            raise guard.Refused(why)
        if left := third.still_running(self.out):
            raise guard.Refused(f"processes of an earlier start are still at work in this folder: {left}; stop their whole group first")
        if (free := shutil.disk_usage(self.first).free / 1e9) < DISK_GB:
            raise guard.Refused(f"{free:.1f} GB of disk are free, {DISK_GB} are needed")
        try:
            super().run()
        except (Exception, SystemExit) as error:                                    # section 1: every reason goes into the ledger, also that of a control that fails after the start
            if self.at and not self.entries("verdict"):
                self.log("stopped", {"at": self.at, "why": self.why or earlier.without_figures(f"{type(error).__name__}: {error}")}, "STOPPED")
            raise

    def log(self, kind: str, metrics: dict, outcome: str) -> None:
        super().log(kind, {"grade": GRADE, **metrics} if kind == "verdict" else metrics, outcome)

    at, why = "", ""                             # where a run that has begun is, and what it said when it stopped

    def begin(self) -> None:
        super().begin()
        self.at = "begin"

    def end(self) -> None:
        """Section 1: this round does not run, or does not go on. A person decides it; no figure has been shown."""
        if not (self.args.because or "").strip():
            raise guard.Refused("say why with --because REASON; section 1 names the cases")
        with self.ledger.path.with_suffix(".alpha_c33.lock").open("w") as handle:   # the one that a run holds
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise guard.Refused("the study is running") from None
            if self.entries("verdict"):
                raise guard.Refused("this round has its verdict in the ledger")
            begun = bool(self.entries("start"))
            # not ``log``: an input may be missing, and that may be the reason
            self.ledger.record_trials([TrialRecord(self.family, f"{self.run_id}:verdict#1", f"scripts/{self.script}.py end", first.current_git_hash(), first.config_hash({"text": hash_file(self.doc), "code": self.code()}),
                                                   first.WINDOW, {"grade": GRADE, "why": self.args.because, "stopped at": [one["metrics"] for one in self.entries("stopped")]}, "BLOCKED" if begun else "NOT RUN", trials=0)])
        print("the ledger says BLOCKED; the trials count" if begun else "the ledger says NOT RUN")

    @contextmanager
    def watched(self, step: str) -> Iterator[None]:
        """How much memory a step takes, of the machine and of the card, and how long; of several tries the most memory, and all of their time."""
        own, began = self.out / f"card/{step}.json", time.monotonic()
        own.unlink(missing_ok=True)
        with Watch() as seen:
            try:
                yield
            finally:
                path, seconds = self.out / "peaks.json", time.monotonic() - began
                peaks, card = read_json(path) if path.exists() else {}, read_json(own)["GiB"] if own.exists() else None
                before = peaks.get(step, {"machine, GiB": 0.0, "card, GiB": 0.0, "seconds": 0.0})
                peaks[step] = {"machine, GiB": round(max(before["machine, GiB"], seen.most / 2 ** 30), 2), "card, GiB": None if None in (card, before["card, GiB"]) else round(max(before["card, GiB"], card), 2),
                               "seconds": round(before["seconds"] + seconds, 1)}
                keep_json(path, peaks)

    def limits(self) -> dict:
        """Whether section 10 was kept: 48 GiB of memory, 20 GiB and 24 hours of the card. A step whose memory on the card is not known leaves the question open."""
        peaks = read_json(self.out / "peaks.json")
        card = {step: one["card, GiB"] for step, one in peaks.items() if step != "books"}                                   # the evaluator does not use the card
        machine_, hours = max(one["machine, GiB"] for one in peaks.values()), sum(one["seconds"] for step, one in peaks.items() if card.get(step) != 0 and step != "books") / 3600
        unknown = sorted(step for step, most in card.items() if most is None)
        kept_ = None if unknown else machine_ <= MOST_MEMORY and max(card.values()) <= MOST_ON_THE_CARD and hours <= calibration.MOST_HOURS
        return {"kept": kept_, "machine, GiB": machine_, "card, GiB": max((most for most in card.values() if most is not None), default=None), "hours of the steps on the card": round(hours, 2), "not known of": unknown, "of each step": peaks}

    def step(self) -> None:
        try:
            super().step()
        finally:
            torch = sys.modules.get("torch")
            keep_json(self.out / f"card/{self.args.name}.json", {"GiB": torch.cuda.max_memory_reserved() / 2 ** 30 if torch and torch.cuda.is_initialized() else 0.0})

    def child(self, step: str) -> None:
        self.at, tried = step, len(list((self.out / "logs").glob(f"{step}_*")))
        if (done := self.out / f"done/{step}.json").exists() and read_json(done).get("basis") == self.basis(step):
            return super().child(step)           # it is kept, or refused
        try:
            with self.watched(step):
                super().child(step)
        except SystemExit:
            if len(logs := sorted((self.out / "logs").glob(f"{step}_*"), key=lambda p: int(p.name.rpartition("_")[2]))) > tried:
                self.why = earlier.cause(logs[-1] / "log.txt")
            raise

    def steps(self) -> Iterator[str]:
        yield from ("store", "inputs", *(f"known_{day}" for day in KNOWN), *(f"gru_{year}" for year in TEST_YEARS), *(f"year_{year}" for year in TEST_YEARS), f"again_{AGAIN}", "lists")

    def command(self, what: str, name: str) -> list[str]:
        return [*super().command(what, name), "--calibration", str(self.calibration)]

    def files_of(self, step: str) -> list[Path]:
        what, _, number = step.partition("_")
        return {"store": [self.out / "store.json", *(self.out / "store").glob("*")], "inputs": [*(self.out / "inputs").glob("*")], "known": [self.kept / f"known/{number}.npz", self.kept / f"known/{number}.json"],
                "gru": [self.kept / f"gru/{number}.npz", self.kept / f"gru/{number}.json"], "year": [self.kept / f"found/{number}.json", self.kept / f"scores/{number}.npz"],
                "again": [self.kept / f"again/{number}.json"], "second": [self.kept / f"second/{number}.npz"], "lists": [*(self.kept / "lists").glob("*")]}[what]

    def made(self, step: str) -> dict[str, str]:
        return {str(path.relative_to(self.out)): hash_file(path) for path in sorted(self.files_of(step)) if path.exists()}

    def set_aside(self, step: str, done: Path) -> None:
        """What a step made before a correction, into a folder of its own. The store and the inputs follow from their sources and are written anew."""
        to = self.kept / "superseded" / read_json(done)["basis"][:12] / step
        to.mkdir(parents=True, exist_ok=True)
        for path in (*(p for p in ([] if step in ("store", "inputs") else self.files_of(step)) if p.exists()), done):
            path.replace(to / path.name)

    def price(self) -> Path:
        self.at, self.why = "books", ""
        try:
            with self.watched("books"):
                return self.priced()
        except SystemExit:
            tried = self.kept / f"attempt{len(self.entries('books'))}"
            self.why = "; ".join(f"{name}: {earlier.cause(tried / name / 'log.txt')}" for name in self.wanted if not (tried / name / "nav.parquet").exists())
            raise

    def priced(self) -> Path:
        if self.with_books:                      # control 5 stands there
            with instead(earlier, BOOKS=self.wanted):
                return super().price()
        folder = first.Study.price(self)
        if other := [why for name, (_, phase, _) in self.wanted.items() if (why := self.other_days(folder / name / "nav.parquet", phase))]:
            raise ValueError("the books have other days than their signals say: " + "; ".join(other))
        return folder

    def twice(self) -> None:
        """Control 4 before the registration: every fit of a finished rehearsal once more, in a process of its own."""
        if self.real or not (self.out / "done/lists.json").exists():
            raise guard.Refused("this is for a finished rehearsal")
        cells: dict[str, dict] = {}
        for year in TEST_YEARS:
            self.child(f"second_{year}")
            with np.load(self.kept / f"second/{year}.npz") as again, np.load(self.kept / f"scores/{year}.npz") as own:
                if set(own.files) != set(again.files) - {"gru"} or set(own.files) != set(self.refitted()):
                    raise ValueError("not the same models twice")
                cells[str(year)] = {name: {"compared": int(own[name].size), "differ": int((own[name] != again[name]).sum())} for name in own.files}
                for name, n in cells[str(year)].items():
                    print(f"{year} {name}: {n['differ']} of {n['compared']} cells differ, at most by {np.abs(own[name] - again[name]).max():.2g}", flush=True)
        other = sum(n["differ"] for one in cells.values() for n in one.values())
        keep_json(self.out / "twice.json", {**machine(self.device), "commit": first.current_git_hash(), "rehearsal": self.rehearsal, "inputs": self.made_from["inputs"], "code": self.made_from["code"], "cells": cells})
        print(f"for the registration: {self.out / 'twice.json'} as {TWICE.relative_to(REPO)}")
        print("every score is the same bit for bit" if not other else "THE CARD DOES NOT REPEAT ITSELF: find out why before the registration")
        raise SystemExit(5 if other else 0)

    # -- the steps ------------------------------------------------------------------------
    def of_that_year(self, what: str, year: int) -> Path | None:
        """The first round's formulas or scores of a year, if they are pinned."""
        name = {"found": f"sealed/found/{year}.json", "scores": f"sealed/scores/{year}.npz"}[what]
        return self.pinned(name) if name in read_json(self.pins)["files"] else None

    def texts(self, year: int) -> list[str]:
        """The formulas the first round accepted for ``main`` in this window, letter by letter."""
        path = self.of_that_year("found", year)
        return [a["text"] for a in read_json(path)[MAIN]["accepted"]] if path else []

    @cached_property
    def columns(self) -> inputs.Inputs:
        return inputs.Inputs(self.out / "inputs", self.store)

    @cached_property
    def chosen(self) -> calibration.Chosen:
        return calibration.read(read_json(self.calibration), calibration.items_of(list(self.columns.place), list(self.columns.group.values())))

    def make_store(self) -> None:
        for name in read_json(self.pins)["files"]:
            self.pinned(name)
        keep_json(self.out / "store.json", second.add_long_label(self.store, first.DATA, first.LABELS, self.rehearsal))

    def make_inputs(self) -> None:
        inputs.build(self.out / "inputs", self.store, tables(self.store), sources(), switches())
        if self.chosen.problems:
            raise ValueError("; ".join(self.chosen.problems))

    def make_known(self, day: int) -> None:
        """Control 3 for one day: everything the models are given, from what was known on its evening."""
        when, at = pd.Timestamp(str(day)), int(self.store.sessions.get_loc(pd.Timestamp(str(day))))
        fields = files.fields_until(first.DATA, first.FLOWS, first.CALENDAR, when)
        if wrong := files.unlike(self.store, fields, self.store.symbols):
            raise ValueError(f"control 3: these fields are not what was known on {when.date()}: {wrong}")
        universe = np.asarray(self.store["universe"][:, at])
        ranks, said = files.library_on(when, first.LIBRARY, self.proven("library"), self.store.library(np.array([at])), self.store.symbols, universe)
        if said["another rank"]:
            raise ValueError(f"control 3: these factors of the library are not what was known on {when.date()}: {said['another rank']}")
        known, own, built = model.Known(self.store, at, fields, ranks), tables(self.store, at), {}
        for group, which in ((inputs.COMPANY, "company"), (inputs.PUBLISHED, "published")):         # nothing of the stored tables: what their builders made of cut inputs
            names = list(own.values[group])
            built[group] = dict(zip(names, files.grid_on({self.proven(which): names}, self.store.symbols, when)[:, :, None]))
        now = inputs.Tables(built, own.quarter)
        x, states, differ = inputs.as_known_on(at, self.columns, known, now, files.sources_until(sources(), when), switches())
        if differ:
            raise ValueError(f"control 3: these inputs are not what was known on {when.date()}: {differ}")
        features_ = np.concatenate([model.own_features(known, at, at, 1, self.texts(KNOWN[str(day)]), self.device).cpu().numpy(), x, states])
        keep(self.kept / f"known/{day}.npz", lambda p: np.savez(p, features=features_, **model.bars(known, at, at)[0]))
        keep_json(self.kept / f"known/{day}.json", {"cells of each input": int(universe.sum()), "inputs": len(features_), "library": said})

    def proven(self, which: str) -> Path:
        about, wanted = takes_part()["proofs"][which], inputs.catalogue(CATALOGUE)
        if not is_ancestor(about["commit"]):
            raise ValueError(f"the commit {about['commit']} that made it is not part of this history")
        names = {"library": [name for own in first.LIBRARY.values() for name in own], "company": wanted[inputs.COMPANY], "published": wanted[inputs.PUBLISHED]}[which]
        given = {str(p.relative_to(first.DATA)): self.made_from["inputs"][name] for name, p in self.inputs().items() if p.is_relative_to(first.DATA)}
        tables_ = list(first.LIBRARY) if which == "library" else [self.inputs()[f"{which} items"]]                          # what the study reads; the manifest of 乙 names each of its files
        reads = {name: given[name] for name in (str(p.relative_to(first.DATA)) for p in tables_)}
        path = first.DATA / about["file"]
        return files.proof(read_json(path), path.parent, names, reads, given, [str(pd.Timestamp(day).date()) for day in KNOWN], files.BUILDERS[which], lambda name: file_at(about["commit"], name))

    def make_gru(self, year: int) -> None:
        window = model.Year(self.store, year, [], None, self.device)
        garbled = model.blind_to_late_labels(window, GARBLED, self.chosen.gru_blocks, features=False)
        fitted, raw = model.gru_year(window, self.chosen.gru_blocks)
        for day in (day for day, of in KNOWN.items() if of == year):
            with np.load(self.kept / f"known/{day}.npz") as known:
                model.gru_twice(self.store, {name: known[name] for name in model.nets.BARS}, fitted, int(self.store.sessions.get_loc(pd.Timestamp(day))), self.device)
        keep_json(self.kept / f"gru/{year}.json", {"control 6": garbled, "members": fitted.story})
        keep(self.kept / f"gru/{year}.npz", lambda p: np.savez(p, gru=raw.cpu().numpy()))

    def make_year(self, year: int) -> None:
        import torch

        texts, said, before = self.texts(year), {}, self.of_that_year("scores", year)
        if before:
            with np.load(before) as own:
                said["control 1"] = model.as_the_first_round(self.store, year, texts, {name: own[name] for name in (MAIN, "ridge")}, self.device)
        window = model.Year(self.store, year, texts, self.columns, self.device)
        said["control 6"], twice = model.blind_to_late_labels(window, GARBLED, self.chosen.small_blocks), []
        for day in (day for day, of in KNOWN.items() if of == year):
            with np.load(self.kept / f"known/{day}.npz") as known:
                twice.append(model.Twice(day, window.on(np.array([self.store.sessions.get_loc(pd.Timestamp(day))])), torch.tensor(known["features"], device=self.device)))
        with np.load(self.kept / f"gru/{year}.npz") as raw:
            of_gru = torch.tensor(raw["gru"], device=self.device)
        scores, story = model.year_scores(window, of_gru, self.chosen.small, self.chosen.small_blocks, twice=twice)
        keep_json(self.kept / f"found/{year}.json", {"accepted by the first round": texts, **said, "control 3": [t.day for t in twice], "fits": story})
        keep(self.kept / f"scores/{year}.npz", lambda p: np.savez(p, **scores))

    def refit(self, year: int, garbled: int | None, models: Mapping[str, model.Model]) -> dict[str, np.ndarray]:
        store = self.store if garbled is None else model.Garbled(self.store, self.store.windows[year].cutoff, garbled)
        window = model.Year(store, year, self.texts(year), self.columns, self.device)
        raw = model.gru_year(window, self.chosen.gru_blocks, garbled)[1]
        return {"gru": raw.cpu().numpy(), **model.year_scores(window, raw, self.chosen.small, self.chosen.small_blocks, models, garbled)[0]}

    def make_second(self, year: int) -> None:
        keep(self.kept / f"second/{year}.npz", lambda p: np.savez(p, **self.refit(year, None, model.MODELS)))

    def make_again(self, year: int) -> None:
        """Control 6 with a second fit, which is evidence for control 4 as well."""
        with np.load(self.kept / f"gru/{year}.npz") as raw, np.load(self.kept / f"scores/{year}.npz") as own:
            stored = {"gru": raw["gru"], **{name: own[name] for name in (MAIN, *(f"{MAIN}_{learner}" for learner in model.LEARNERS))}}

        def other(garbled: int | None) -> dict[str, int]:
            now = self.refit(year, garbled, {MAIN: model.MODELS[MAIN]})
            return {name: n for name, x in stored.items() if (n := int((x != now[name]).sum()))}

        if differ := other(GARBLED):
            if unsteady := other(None):          # the true labels, fitted a second time
                raise ValueError(f"control 4: the card does not repeat itself in {year}: {unsteady}")
            raise ValueError(f"control 6: other labels after the cutoff of {year} change the scores: {differ}")
        keep_json(self.kept / f"again/{year}.json", {"the same bits in every cell": {name: int(x.size) for name, x in stored.items()}})

    def scores(self, shape: tuple[int, int]) -> dict[str, np.ndarray]:
        """The first round's scores, then those of the six models; in a rehearsal the random numbers its lists were made from, and others."""
        def whole(path_of, name: str) -> np.ndarray:
            parts = []
            for year in TEST_YEARS:
                with np.load(path_of(year)) as own:
                    parts.append(own[name])
            return np.concatenate(parts, axis=1)

        out = {BEFORE: whole(lambda year: self.of_that_year("scores", year), MAIN)} if self.with_books else {}
        out |= {name: whole(lambda year: self.kept / f"scores/{year}.npz", name) for name in model.MODELS}
        if any(x.shape != shape or not np.isfinite(x).all() for x in out.values()):
            raise ValueError("a score is missing")
        return out if self.real else {name: random_scores(shape, self.rehearsal + 100 * n) for n, name in enumerate(out)}

    def make_lists(self) -> None:
        if self.with_books:
            with instead(earlier, BOOKS=self.wanted):
                super().make_lists()
        else:                                    # the first round's step makes the lists of the benchmark too
            with instead(first, BOOKS=self.wanted):
                first.Study.make_lists(self)

    # -- the verdict ------------------------------------------------------------------------------
    def weigh(self, folder: Path) -> tuple[dict, str]:
        def log(path: Path, who: str) -> pd.Series:
            return result.daily_log(pd.read_parquet(path)["nav"], first.CASH[EVERYONE if who == EVERYONE else "book"])

        everyone_books = [name for name, book in first.BOOKS.items() if book[0] == EVERYONE]
        before = read_json(self.pins)["folder"]
        r0 = {name: log(self.pinned(f"{before}/{name}/nav.parquet") if self.with_books else folder / name / "nav.parquet", EVERYONE) for name in everyone_books}
        own = {name: log(folder / name / "nav.parquet", who) for name, (who, _, _) in TRIALS.items()}
        past = {"the first round": log(self.pinned(f"{before}/main_0_8/nav.parquet"), MAIN)} if self.with_books else {}
        if not self.real:                        # days turned round at random: the spread is real, the means say nothing
            def turned(daily: pd.Series, seed: int) -> pd.Series:
                return daily * np.random.default_rng([self.rehearsal, seed]).choice([-1.0, 1.0], len(daily))

            true, r0 = r0, {name: turned(daily, 1) for name, daily in r0.items()}
            beside = {name: f"{EVERYONE}_{phase}_{bps}" for name, (_, phase, bps) in TRIALS.items()} | {"the first round": f"{EVERYONE}_0_8"}
            own = {name: r0[beside[name]] + turned(result.difference(daily, true[beside[name]]), 2) for name, daily in own.items()}
            past = {name: r0[beside[name]] + turned(result.difference(daily, true[beside[name]]), 3) for name, daily in past.items()}
        strategy, everyone, trials = own["main_0_8"], r0[f"{EVERYONE}_0_8"], self.ledger.family_count(self.family)
        excess, also = result.difference(strategy, everyone), self.ledger.family_count(FAMILY_SLOW_FUNDAMENTALS)
        found, shapes = result.interval(excess), read_json(self.kept / "lists/shapes.json")
        gates = result.gates(strategy, everyone, dear=(own["main_0_15"], r0[f"{EVERYONE}_0_15"]), trials=trials, capital=first.CASH["book"],
                             phases={p: result.difference(own[f"main_{p}_8"], r0[f"{EVERYONE}_{p}_8"]) for p in first.PHASES[1:]},
                             turnover=read_json(folder / "main_0_8/result.json")["turnover"], lists=shapes["main_0"])
        growth_gap = result.yearly_growth(strategy) - result.yearly_growth(everyone)
        verdict = result.verdict(found["low"], found["high"], growth_gap, all(g["pass"] for g in gates.values()))
        against = {f"less the main model of {name}, pp (decides nothing)": result.interval(result.difference(strategy, daily)) for name, daily in past.items()}
        return {"limits of section 10": self.limits(), "earlier verdicts": {name: (entry or {}).get("verdict", "none: see section 11") for name, run in {"ALPHA_C33": first.RUN_ID, **BEFORE_THIS}.items() for entry in [self.of(run, "verdict")]},
                "net excess a year, pp": found, "difference of yearly growth, pp": growth_gap, "trials": trials, "gates": gates, **against, **self.against_the_last(excess),
                "contribution of a group: main less the model without it, pp (decides nothing; they do not add up)": {name: result.interval(result.difference(strategy, own[f"{name}_0_8"])) for name in ABLATIONS},
                "described": {"main": result.describe(strategy, everyone), **{name: result.describe(own[f"{name}_0_8"], everyone) for name in ABLATIONS}, "lists": shapes,
                              f"deflated Sharpe ratio at N = {trials + also}, with the trials on the company items": result.deflated(excess, trials + also)},
                "folder": str(folder), "net values": {name: hash_file(folder / name / "nav.parquet") for name in self.wanted},
                "orders": {name: hash_file(folder / name / "trades.parquet") for name in self.wanted}}, verdict

    def against_the_last(self, excess: pd.Series) -> dict:
        """The newest round before this one that has a book of its own, each against the benchmark at its own time of trading. A morning book is set against ours over periods of
        five sessions: what moves between eleven o'clock and the close is in the difference of a day and leaves it again."""
        for name in ("ALPHA_C35 问题二", "ALPHA_C34") if self.real else ():
            entry = self.of(run := BEFORE_THIS[name], "verdict")
            if entry and "net values" in entry["metrics"]:
                morning = run == third.Two.run_id
                theirs, bench = (result.daily_log(pd.read_parquet(self.left_by(of, "book", f"{who}_0_8"))["nav"], first.CASH[EVERYONE if who == EVERYONE else "book"])
                                 for of, who in ((run, MAIN), (run if morning else first.RUN_ID, EVERYONE)))
                return {f"net excess less that of the newest round before, {name}, pp (decides nothing)": (third.by_period if morning else result.interval)(result.difference(excess, result.difference(theirs, bench)))}
        return {}

    def as_registered(self, name: str) -> Path:
        """An input, if it is still the file that section 11 names."""
        if not (path := self.inputs()[name]).is_file() or guard.registered(DOC.read_text()).get(name) != [hash_file(path)]:
            raise guard.Refused(f"{name} is not the registered file")
        return path

    # -- after the verdict ------------------------------------------------------------------------
    def after(self) -> None:
        """The last paragraph of section 8 for the main book. It writes one file beside the verdict and nothing into the ledger; no program reads the file."""
        if not self.real:
            raise guard.Refused("the returns of styles are real in a rehearsal too: there is nothing to rehearse them for")
        entries = self.entries("verdict")
        if len(entries) != 1 or "net values" not in entries[0]["metrics"]:
            raise guard.Refused(f"the ledger holds {len(entries)} verdicts of this round, or one without books")
        if (to := self.out / "after.json").exists():
            raise guard.Refused(f"{to} is there already")
        import publish_registered_run as published                                  # the first round's comparison with the futures: the same rules and gates

        def judged(name: str) -> dict[str, str]:
            """A book with its list and their hashes in the ledger. The benchmark's was priced by the first round if that had books."""
            who, phase, _ = first.BOOKS[name]
            run = first.RUN_ID if who == EVERYONE and self.with_books else self.run_id
            paths = self.left_by(run, "book", name), self.left_by(run, "list", f"{who}_{phase}")
            return dict(zip(("nav", "names_sha256"), map(hash_file, paths))) | {"folder": str(paths[0].parent), "names": str(paths[1])}

        def changed_by_steps(name: str) -> dict:
            """What the known differences of the price steps would change in one book, from its own orders."""
            path = Path(given[name]["folder"]) / "trades.parquet"
            if name in entries[0]["metrics"]["orders"]:
                if hash_file(path) != entries[0]["metrics"]["orders"][name]:
                    raise guard.Refused(f"the orders of {name} are not those of the verdict")
            else:                                # the benchmark that the first round priced
                self.pinned(str(path.relative_to(self.first)))
            trades, (record, nav) = pd.read_parquet(path), books[name]
            panel = pd.read_parquet(self.as_registered("panel from 2016-01-04"), columns=["symbol", "trade_date", "close", "ca_share_ratio", "delisting_writeoff"],
                                    filters=[("trade_date", ">=", nav.index[0]), ("trade_date", "<=", nav.index[-1])])
            credits_ = record["variants"][published.VARIANT]["corporate_action_credits_applied"]
            return hybrid_after.on_steps(steps, nav, trades, panel[panel["symbol"].isin(set(trades["symbol"]))], int(credits_.get("bonus_shares", 0)))

        steps = hybrid_after.step_differences(*(self.as_registered(name) for name in STEPS_DIFFER))
        given = {name: judged(name) for name in ("main_0_8", f"{EVERYONE}_0_8")}
        books = {name: published.checked(Path(book["folder"]), book) for name, book in given.items()}
        strategy, everyone = (result.daily_log(nav, record["initial_cash"]) for record, nav in books.values())
        excess = result.difference(strategy, everyone)
        for name in ("universe", "limit_up", "amount", "market_cap", "close", "ret1", "turnover"):
            self.pinned(f"store/{name}.npy")
        rows = pd.read_parquet(given["main_0_8"]["names"])
        book = {int(self.store.sessions.get_loc(day)): self.store.symbols.get_indexer(own) for day, own in rows.groupby("trade_date")["symbol"]}
        days, start = signal_days(self.store, 0), self.store.windows[TEST_YEARS[0]].test[0]
        if list(book) != list(days):
            raise ValueError("the list has other days than the study")
        values = {}
        for name, (what, _) in hybrid_after.STYLES.items():
            if what == hybrid_after.BOOK_TO_MARKET:
                x = self.columns.raw(days, inputs.column_of(CATALOGUE, what))
                values[name] = np.where(x == inputs.MISSING, np.nan, x)
            else:
                values[name] = self.store[what][:, days] if what == "market_cap" else second.styles(self.store, self.device, {name: what})[name][:, days - start]
        found = {"decides": "nothing", "verdict": {key: entries[0][key] for key in ("verdict", "record_hash", "git_hash")}, "judged": given, "net excess, pp a year": result.interval(excess),
                 "five styles": hybrid_after.on_styles(excess, hybrid_after.style_returns(self.store, days, values)), "size": hybrid_after.by_size(self.store, book, excess),
                 "indexes and futures": published.described(first.DATA.parent, books)}
        found["known differences of the price steps (section 12)"] = hybrid_after.with_correction(entries[0]["verdict"], entries[0]["metrics"], *map(changed_by_steps, given))
        keep_json(to, found)
        print(json.dumps(found, indent=1, ensure_ascii=False, default=float))


# -- before the registration ----------------------------------------------------------------------------------

class Opened:
    """What this process opens from now on. ``closed`` can not be opened at all, but for the features in ``store`` and what lies under ``own``; files under ``roots`` are written down.

    Files opened by Python are refused or recorded; a library that opens files itself is covered only where it is named here (``BY_THEMSELVES``), and only while the ``with`` lasts.
    """
    BY_THEMSELVES = (("pyarrow.parquet", "read_table"), ("pyarrow.dataset", "dataset"), ("polars", "read_parquet"), ("polars", "scan_parquet"))

    def __init__(self, store: Path, own: Path, closed: Sequence[Path], roots: Sequence[Path]):
        self.store, self.own, self.closed, self.roots, self.seen, self.on = store, own, (store.parent, *closed), (store, *roots), set(), False
        sys.addaudithook(lambda event, about: self.ask(about[0]) if event == "open" and self.on else None)                # stays until the process ends

    def __enter__(self) -> set[str]:
        self.on, self.before = True, [(module, name, getattr(module, name)) for where, name in self.BY_THEMSELVES for module in [import_module(where)]]
        for module, name, function in self.before:
            setattr(module, name, self.asking(function))
        return self.seen

    def __exit__(self, *_: object) -> None:
        self.on = False
        for module, name, function in self.before:
            setattr(module, name, function)

    def asking(self, function: Callable) -> Callable:
        def first_ask(*args: object, **more: object) -> object:
            for what in (*args, *more.values()):
                for one in what if isinstance(what, (list, tuple)) else (what,):
                    self.ask(one, whole=True)
            return function(*args, **more)
        return first_ask

    def ask(self, what: object, whole: bool = False) -> None:
        """``whole``: a folder stands for everything in it."""
        if not isinstance(what, (str, bytes, os.PathLike)):
            return
        named = Path(os.path.abspath(os.fsdecode(what)))
        for path in {named, Path(os.path.realpath(named))}:                          # a link is what it leads to as well
            fine = path.is_relative_to(self.own) or path.parent == self.store and not path.name.startswith(("y", "exit"))
            if not fine and any(path.is_relative_to(shut) or whole and shut.is_relative_to(path) for shut in self.closed):
                raise PermissionError(f"not to be opened before the registration: {path}")
        if any(named.is_relative_to(root) for root in self.roots):
            self.seen.add(str(named))


def calibrate(args: argparse.Namespace) -> None:
    """Section 9 on made-up labels. The store it is given refuses every label: that is the lock. ``Opened`` is a second one, with the limits it names, and the result says what was opened."""
    closed, store, out = (first.LABELS, first.LEDGER, earlier.FIRST.parent), args.first.resolve() / "store", args.out.resolve()
    if any(path.resolve().is_relative_to(out) for path in (store, *closed)) or out.is_relative_to(store.parent):
        raise guard.Refused("--out holds the first round or a closed file, or lies in the first round: everything under --out can be opened")
    if out.exists() and (not out.is_dir() or {path.name for path in out.iterdir()} - {"calibration", "inputs"}):
        raise guard.Refused("--out holds something that no calibration made; give it a new folder")
    with Opened(store, out, closed, (first.DATA,)) as opened:
        _calibrate(args, opened)


def _calibrate(args: argparse.Namespace, opened: set[str]) -> None:
    out, folder = args.out.resolve(), args.first.resolve() / "store"
    store, blind = calibration.Unlabelled(folder, out / "nothing"), calibration.WithoutLabels(folder, out / "nothing")
    if (free := shutil.disk_usage(args.first).free / 1e9) < DISK_GB:
        raise guard.Refused(f"{free:.1f} GB of disk are free, {DISK_GB} are needed")
    if folder == earlier.FIRST / "store" and (wrong := [name for name, digest in read_json(earlier.STORE).items() if not name.startswith(("y", "exit")) and hash_file(folder / name) != digest]):
        raise guard.Refused(f"not the features the searches of the first round read: {wrong}")
    if shut := shut_gates():
        raise guard.Refused("; ".join(shut))
    about = {"inputs": {name: hash_file(path) for name, path in features(proofs=False).items()}, "code": learned_by()}
    made = {**machine(args.device), "store": {path.name: hash_file(path) for path in sorted(folder.iterdir()) if not path.name.startswith(("y", "exit"))}}
    if (begun := out / "calibration/made_on.json").exists() and (other := [name for name, one in read_json(begun).items() if one != made[name]]):
        raise guard.Refused(f"this calibration was begun with another {', '.join(other)}: give a new --out")
    keep_json(begun, made)
    basis = first.config_hash({**about, "made on": made})

    def saved(name: str, make) -> dict:
        path = out / f"calibration/{name}.json"
        if not path.exists() or read_json(path)["basis"] != basis:
            keep_json(path, {"basis": basis, "found": make(), "opened": sorted(opened)})
            print(name, "done", flush=True)
        opened.update(read_json(path)["opened"])
        return read_json(path)["found"]

    built = saved("inputs", lambda: inputs.build(out / "inputs", store, tables(store), sources(), switches()))
    world = calibration.world(blind, inputs.Inputs(out / "inputs", store), args.device)
    said = calibration.calibrate(world, calibration.rows_of_study(np.asarray(store["universe"]), store.windows), saved)
    keep_json(args.calibration, {**about, "made on": made, **said, "left out": sorted(built["left out"]), "opened": sorted(opened)})
    chosen = calibration.read(read_json(args.calibration), calibration.items_of(world.names, world.groups))
    print(json.dumps({"small net": calibration.asdict(chosen.small), "blocks": [chosen.small_blocks, chosen.gru_blocks], "hours on the card": chosen.cost, "noise": chosen.noise, "planted": said["planted"],
                      "problems": chosen.problems}, indent=1, default=float))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["calibrate", "pin", "check", "run", "twice", "after", "end", "step", "book"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=Path, default=earlier.FIRST, help="folder of the first round")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION, help="written by calibrate, read by all others")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: for a rehearsal")
    parser.add_argument("--rehearsal", type=int, metavar="SEED")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--because", help="run: what error of the program was corrected since the start (section 10); end: why this round does not run or go on")
    parser.add_argument("--name", help="step or book, for the child processes")
    parser.add_argument("--made-from", type=Path, help="hashes the parent has computed, for the child processes")
    args = parser.parse_args(argv)
    calibrate(args) if args.command == "calibrate" else getattr(Study(args), args.command)()


if __name__ == "__main__":
    main()
