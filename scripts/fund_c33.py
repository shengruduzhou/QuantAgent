#!/usr/bin/env python3
"""Runner of FUND_C33 (docs/research/preregistrations/FUND_C33_preregistration.md).

  lists      build every list of names (main and secondary) from the score panel; no return is read
  gate N     data gate N of section 8, one ledger entry per attempt; gate 5 works in ``--answers``
  run        reserve the trial, price both books in sealed child processes, G0, verdict; shows nothing before the ledger has it all
  secondary  the 13 recomputations and the descriptions of section 9; the verdict is final by then
  opened     record that somebody opened a sealed file; before the result this ends the trial as BLOCKED

Usage: ``fund_c33.py COMMAND --out DIR``. With ``--placebo SEED --ledger FILE`` random scores take
the place of the real ones, no characteristic is read, and nothing reaches the real ledger.

Until the pre-registration is REGISTERED and holds the hash of every input, real scores
never meet a later price: gates 4 and 6, ``run`` and ``secondary`` refuse, and the child that prices
a list (``book``) works only for a ledger entry that names its lists, folder and fingerprint.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]      # first, whatever PYTHONPATH names

from quantagent.data.ashare.pit_fundamentals import validate_pit_statements  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_c33_gates as gates  # noqa: E402
from quantagent.research import fund_c33_report as report  # noqa: E402
from quantagent.research import fund_c33_result as result  # noqa: E402
from quantagent.research.trial_ledger import (  # noqa: E402
    FAMILY_SLOW_FUNDAMENTALS,
    TrialLedger,
    TrialLedgerWriteUnavailable,
    TrialRecord,
    config_hash,
    current_git_hash,
)

RUNTIME = Path("/home/shanhefu/QuantAgent/runtime")
DATA, POWER = RUNTIME / "data", RUNTIME / "archives/audits/cycle33/fund_power"
FUND = DATA / "u0/fundamentals" / rules.TABLES
DOC = REPO / "docs/research/preregistrations/FUND_C33_preregistration.md"
SEAL_TESTS = REPO / "tests/research/test_fund_c33_runner.py"
CORRECTIONS = REPO / "configs/fundamentals_corrections.csv"
LIBRARIES = ("numpy", "pandas", "scipy", "pyarrow")

RUN_ID = "FUND_C33"
WINDOW = {"start": rules.MAIN.first, "end": str(rules.LAST_DAY.date())}
TRUST = "research_certified_panel_st_incomplete; the sample had been looked at before (section 7)"
CASH = {"strategy": 2e8, "benchmark": 1e9}     # section 4.5
SLIPPAGE_BPS, HIGH_SLIPPAGE_BPS = 8.0, 15.0
MONTHS, EARLY_MONTHS = 115, 20
STOPPED = "NOT RUN: UNDERPOWERED"
SHORT_RUN = slice(35, 38)                      # signals of the placebo book that gate 6 prices
MAX_FIXES = 2                                  # section 5: a third defect ends the trial as BLOCKED
#: lists that need their own simulation, besides ``main``; the slippage run reuses the main lists
LISTS = ("restated", "one_day_later", "shenzhen", "no_loss_makers", "upper_half", "one_size_group",
         *(f"without_{item}" for item in rules.ITEMS), "early_2014_2015")
SECONDARY = (*LISTS, "slippage_15bps", "without_best_year", "without_2024_01_02")


class Refused(SystemExit):
    """The pre-registration does not allow this step now. Exit code 3."""

    def __init__(self, reason: str):
        print(f"REFUSED: {reason}", flush=True)
        super().__init__(3)


class NotAuthorised(SystemExit):
    """No ledger entry allows pricing this. Exit code 4."""

    def __init__(self, reason: str):
        print(f"NOT AUTHORISED: {reason}", flush=True)
        super().__init__(4)


def section(text: str, number: int) -> str:
    """One numbered section of the pre-registration."""
    found = re.search(rf"^## {number}\. .*?(?=^## {number + 1}\. |\Z)", text, re.M | re.S)
    if found is None:
        raise Refused(f"the pre-registration has no section {number}")
    return found[0]


def rows(text: str) -> list[list[str]]:
    """The cells of every table row."""
    return [[c.strip().strip("`") for c in line.strip().strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]


def registered(text: str) -> dict[str, list[str]]:
    """Section 11: name -> every value given for it."""
    out: dict[str, list[str]] = {}
    for cells in rows(section(text, 11)):
        if len(cells) == 2 and not set(cells[0]) <= set("-:"):
            out.setdefault(cells[0], []).append(cells[1])
    return {k: v for k, v in out.items() if k not in ("输入", "台账")}


def unregistered(text: str, hashes: dict[str, str]) -> list[str]:
    """What keeps this pre-registration from covering these inputs; empty when nothing does."""
    problems = [] if re.search(r"^\*\*状态：REGISTERED\*\*", text, re.M) else ["its status is not REGISTERED"]
    given = registered(text)
    for name, digest in hashes.items():
        if not digest or given.get(name) != [digest]:
            problems.append(f"section 11 does not give {name} once with its sha256 ({digest or 'file missing'})")
    problems += [f"section 11 names {name}, which this runner does not read"
                 for name in given if name not in hashes and name not in ("path", "entries", "last hash")]
    return problems


def ledger_path(text: str) -> Path:
    given = registered(text).get("path", [])
    if len(given) != 1 or not Path(given[0]).is_absolute():
        raise Refused("section 11 does not name the ledger")
    return Path(given[0])


def ledger_continues(text: str, ledger: TrialLedger) -> list[str]:
    """The entries that stood in the ledger at registration must be the first ones of the file."""
    given = registered(text)
    entries, last = given.get("entries", []), given.get("last hash", [])
    if len(entries) != 1 or not entries[0].isdigit() or int(entries[0]) < 1 or len(last) != 1:
        return ["section 11 does not say what the ledger held"]
    have = ledger.read()
    n = int(entries[0])
    ok = len(have) >= n and have[n - 1]["record_hash"] == last[0]
    return [] if ok else [f"{ledger.path} does not begin with the {n} entries of section 11"]


def foreign_modules() -> list[str]:
    """Loaded modules of this project that do not come from the checkout whose code is hashed."""
    out = []
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("quantagent", "services", "scripts", "baseline_protocol", "fund_c33"):
            places = [module.__file__] if getattr(module, "__file__", None) else list(getattr(module, "__path__", []))
            out += [f"{name} ({p})" for p in places if not Path(p).resolve().is_relative_to(REPO)]
    return out


def write_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str))


def places(error: BaseException) -> str:
    """Where an error and its causes arose, and their types. Not their messages: those could quote a return."""
    out: list[str] = []
    while error is not None:
        out = [*traceback.format_tb(error.__traceback__), f"{type(error).__name__}\n", *out]
        error = error.__cause__ or error.__context__
    return "".join(out)


def sealed(command: list[str], folder: Path) -> int:
    """Run a child whose every output goes to ``folder``; only the exit code comes back (section 5, G0 step 1)."""
    folder.mkdir(parents=True, mode=0o700)
    env = {**os.environ, "QUANTAGENT_HOME": str(folder / "home"), "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])}
    with (folder / "log.txt").open("wb") as log:
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=folder, env=env,
                              check=False).returncode


def only_to_the_log(folder: Path) -> None:
    """From here on nothing this process prints reaches a console: the seal also holds when a book is started by hand."""
    folder.mkdir(parents=True, exist_ok=True)
    log = os.open(folder / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    sys.stdout.flush()
    sys.stderr.flush()
    for stream in (1, 2):
        os.dup2(log, stream)
    os.close(log)


class Runner:
    def __init__(self, args):
        self.args, self.placebo, self.out = args, args.placebo, args.out.resolve()
        self.real = self.placebo is None
        if foreign := foreign_modules():
            raise Refused("modules from another checkout are loaded: " + ", ".join(foreign[:3]))
        pinned = ledger_path(DOC.read_text())
        if self.real:
            if args.ledger or (os.environ.get("QUANTAGENT_HOME") and args.command != "book"):
                raise Refused("real scores use the ledger of section 11: no --ledger, and QUANTAGENT_HOME unset")
            self.ledger = TrialLedger(pinned)
            if problems := ledger_continues(DOC.read_text(), self.ledger):
                raise Refused("; ".join(problems))
        else:
            if not args.ledger or args.ledger.resolve() == pinned.resolve():
                raise Refused("a placebo run needs its own --ledger file")
            self.ledger = TrialLedger(args.ledger.resolve())
        self.family = FAMILY_SLOW_FUNDAMENTALS if self.real else "slow_fundamentals_placebo"
        self.gates = (1, 2, 3, 4, 5, 6) if self.real else (2, 3, 4, 6)       # 1 and 5 look at real statements

    # -- what this run rests on ---------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        files = {"execution panel": DATA / rules.MAIN.panel, "2012-2016 panel": DATA / rules.EARLY.panel,
                 "industry": DATA / "u0/pit/industry_sw/industry_sw.parquet",
                 "share capital": DATA / "u0/pit/share_capital/share_capital.parquet",
                 "security master": DATA / "u0/security_master.parquet", "quarantine": REPO / "configs/quarantined_windows.json",
                 "restatement_events": FUND / "restatement_events.parquet", "placebo_gate4.py": POWER / "rev1/placebo_gate4.py",
                 "fund_power.py": POWER / "fund_power.py", "wide_r29.npz": POWER / "wide_r29.npz", "quarterly_model.json": POWER / "rev1/quarterly_model.json"}
        if self.real:
            files |= {name: FUND / f"{name}.parquet" for name in (
                "periodic_reports", "first_reported_values", "pit_statements", "slow_characteristics", "slow_characteristics_restated")}
            files |= {f"vendor_{k}": FUND / f"vendor_{k}_latest_vintage.parquet" for k in ("income", "balance")}
        return files

    @cached_property
    def built_from(self) -> dict:
        """Input files, code, seal tests and library versions: all that the lists follow from."""
        files = [*sorted((REPO / "src").rglob("*.py")), REPO / "scripts/fund_c33.py", REPO / "scripts/baseline_protocol.py",
                 *sorted((REPO / "tests/research").glob("*fund_c33*.py"))]
        versions = {"python": platform.python_version(), **{n: version(n) for n in LIBRARIES}}
        return {"inputs": {k: hash_file(p) if p.exists() else "" for k, p in self.inputs().items()},
                "code": {str(p.relative_to(REPO)): hash_file(p) for p in files}, "versions": versions, "placebo": self.placebo}

    @cached_property
    def fingerprint(self) -> dict:
        """What every gate and the run must share: the lists and all that they follow from."""
        lists = self.out / "lists/lists.json"
        if not lists.exists():
            raise Refused(f"no lists in {self.out}; run the lists command first")
        return {**self.built_from, "lists": json.loads(lists.read_text())}

    @cached_property
    def config(self) -> str:
        for name, digest in self.fingerprint["lists"]["files"].items():
            if hash_file(self.out / "lists" / name) != digest:
                raise Refused(f"{name} was changed after it was written")
        return config_hash(self.fingerprint)

    def require_fresh_lists(self) -> None:
        if self.fingerprint["lists"]["built_from"] != config_hash(self.built_from):
            raise Refused("the lists were built from other inputs, code or libraries; build them again in a new --out")

    @cached_property
    def rules_hash(self) -> str:
        """Sections 1 to 10 of the text. Sections 11 and 12 may still record hashes and fixes."""
        return config_hash({n: section(DOC.read_text(), n) for n in range(1, 11)})

    def require_registered(self) -> None:
        if not self.real:
            return
        problems = unregistered(DOC.read_text(), self.fingerprint["inputs"])
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(DOC), "src", "scripts", "configs", "tests"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout
        if dirty:
            problems.append("the text or the code has changes that are not committed")
        if problems:
            raise Refused("the pre-registration does not allow this: " + "; ".join(problems))

    # -- ledger -------------------------------------------------------------------
    def entries(self, kind: str) -> list[dict]:
        return [r for r in self.ledger.read(self.family) if r["trial_id"].split("#")[0] == f"{RUN_ID}:{kind}"]

    def log(self, *results: tuple[str, dict, str]) -> None:
        """One write for all (kind, metrics, verdict) given: they are in the ledger together or not at all."""
        self.ledger.record_trials([
            TrialRecord(self.family, f"{RUN_ID}:{kind}#{len(self.entries(kind)) + 1}", "scripts/fund_c33.py " + self.args.command,
                        current_git_hash(), self.config, WINDOW, metrics, verdict, trials=0) for kind, metrics, verdict in results])

    @contextmanager
    def alone(self):
        lock = self.ledger.path.with_suffix(".fund_c33.lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Refused("another FUND_C33 process is running") from None
            yield

    # -- lists --------------------------------------------------------------------
    @cached_property
    def market(self) -> rules.Market:
        return rules.load_market(DATA, rules.MAIN)

    @cached_property
    def master(self) -> pd.DataFrame:
        return pd.read_parquet(DATA / "u0/security_master.parquet")

    @cached_property
    def panel(self) -> pd.DataFrame:
        return self.read_panel("slow_characteristics")

    @staticmethod
    def read_panel(name: str) -> pd.DataFrame:
        f = pd.read_parquet(FUND / f"{name}.parquet", filters=[("trade_date", "<=", rules.LAST_DAY)])
        if (f["fundamentals_available_at"] > f["trade_date"]).any():
            raise ValueError("a characteristic is dated before its report")
        return f

    def items(self, market: rules.Market, restated: bool = False) -> dict[str, np.ndarray]:
        if not self.real:
            return rules.placebo_items(market, self.placebo + restated)
        panel = self.read_panel("slow_characteristics_restated") if restated else self.panel
        grid = rules.on_grid(market, panel, [*rules.ITEMS, "market_value"])
        if not np.allclose(grid.pop("market_value")[market.listed], market.cap[market.listed], equal_nan=True, rtol=1e-12):
            raise ValueError("the panel was built with other market values")
        return grid

    @cached_property
    def main_items(self) -> dict[str, np.ndarray]:
        return self.items(self.market)

    @cached_property
    def books(self) -> rules.Books:
        """The main books, rebuilt, and equal to the stored lists."""
        books = rules.build_books(self.market, self.main_items)
        for which in CASH:
            stored = pd.read_parquet(self.names_file("main", which))[["trade_date", "symbol"]]
            if not stored.equals(books.names(self.market, which)):
                raise ValueError("the stored lists are not the ones these inputs give")
        return books

    def names_file(self, name: str, which: str) -> Path:
        return self.out / "lists" / f"{name}_{which}.parquet"

    def loss_makers(self) -> np.ndarray:
        """Two years of losses in a row, or negative equity, as reported by then. Not known counts as no."""
        if not self.real:
            return np.random.default_rng(self.placebo).random(self.market.cap.shape) < 0.05
        flags = rules.on_grid(self.market, self.panel, ["loss_two_years", "negative_equity"])
        return (flags["loss_two_years"] == 1) | (flags["negative_equity"] == 1)

    def early_gap(self) -> str | None:
        """Section 3: without every filing from the 2012 annual report on, the 2014-2015 run is cancelled."""
        if not self.real:
            return None
        window = [("report_period", ">=", pd.Timestamp("2012-12-31")), ("report_period", "<=", pd.Timestamp("2013-09-30"))]
        reports, read = (pd.read_parquet(FUND / f"{n}.parquet", columns=["symbol", "report_period"], filters=window)
                         for n in ("periodic_reports", "first_reported_values"))
        reports = reports[reports["symbol"].str.endswith((".SH", ".SZ"))]
        missing = len(reports) - len(reports.merge(read, on=["symbol", "report_period"]))
        return f"{missing} of {len(reports)} filings of 2012-12-31 to 2013-09-30 were not read" if missing or reports.empty else None

    def lists(self) -> None:
        folder = self.out / "lists"
        if (folder / "lists.json").exists():
            raise Refused(f"{folder} already holds lists; use a new --out")
        built = self.build_lists(folder)
        write_new(folder / "lists.json", {**built, "built_from": config_hash(self.built_from)})
        print(json.dumps({"lists": len(built["files"]), "cancelled": built["cancelled"], "signals": len(self.market.signals)}, indent=1))

    def build_lists(self, folder: Path) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        m, items, files, cancelled = self.market, self.main_items, {}, {}

        def save(name: str, books: rules.Books, market: rules.Market, days: pd.DatetimeIndex | None = None) -> None:
            for which in CASH:
                path = folder / f"{name}_{which}.parquet"
                books.names(market, which, days).assign(alpha_score=0.0).to_parquet(path, index=False)
                files[path.name] = hash_file(path)

        main = rules.build_books(m, items)
        save("main", main, m)
        save("restated", rules.build_books(m, self.items(m, restated=True)), m)
        save("one_day_later", main, m, m.executions.where(m.signals != rules.NOT_MOVED_BY_THE_LATE_RUN, m.signals))
        save("shenzhen", rules.build_books(m, items, within=np.broadcast_to(m.symbols.str.endswith(".SZ"), m.cap.shape)), m)
        save("no_loss_makers", rules.build_books(m, items, within=~self.loss_makers()), m)
        save("upper_half", rules.build_books(m, items, value_from=rules.UPPER_HALF_FROM), m)
        save("one_size_group", rules.build_books(m, items, groups=1), m)
        for left_out in rules.ITEMS:
            rest = {k: v for k, v in items.items() if k != left_out}
            save(f"without_{left_out}", rules.build_books(m, rest, min_items=rules.LEAVE_ONE_OUT_MIN_ITEMS), m)
        if gap := self.early_gap():
            cancelled["early_2014_2015"] = gap
        else:
            early = rules.load_market(DATA, rules.EARLY)
            save("early_2014_2015", rules.build_books(early, self.items(early)), early)
        return {"files": files, "cancelled": cancelled}

    # -- gates --------------------------------------------------------------------
    def passed(self, number: int, config: str) -> dict | None:
        """The latest entry of a gate, if it is a PASS for exactly this fingerprint."""
        found = self.entries(f"gate{number}")
        return found[-1] if found and found[-1]["verdict"] == "PASS" and found[-1]["config_hash"] == config else None

    def gate(self, number: int) -> None:
        if number not in self.gates:
            raise Refused(f"gate {number} reads real statements; a placebo run has {self.gates}")
        if self.entries("start"):
            raise Refused("the trial has begun; gates may only be repeated before that")
        self.require_fresh_lists()
        for before in self.gates[:self.gates.index(number)]:
            # the comparison by hand of gate 5 comes before registration, and gate 4 after it
            if (number, before) != (5, 4) and not self.passed(before, self.config):
                raise Refused(f"gate {before} has not passed with these inputs, this code and these lists")
        if number in (4, 6):
            self.require_registered()
        found = getattr(self, f"gate{number}")()
        ok = found.pop("passed")
        self.log((f"gate{number}", found, "PASS" if ok else "BLOCKED"))
        write_new(self.out / f"gate{number}/{len(self.entries(f'gate{number}'))}.json", {"passed": ok, **found})
        print(json.dumps(found, indent=1, ensure_ascii=False, default=str))
        print(f"gate {number}: {'PASS' if ok else 'BLOCKED'}")
        if not ok:
            raise SystemExit(3)

    def gate1(self) -> dict:
        validate_pit_statements(pd.read_parquet(FUND / "pit_statements.parquet"))
        return gates.gate1_dates(FUND)

    def gate2(self) -> dict:
        return gates.gate2_coverage(self.market, self.books, self.main_items, self.master)

    def gate3(self) -> dict:
        return gates.gate3_missingness(self.market, self.books, pd.read_parquet(FUND / "restatement_events.parquet"))

    def gate4(self) -> dict:
        """The final universe through the audited placebo script, which refuses names outside the eligible universe."""
        assert not (self.books.use & ~self.market.eligible).any()
        folder, mask = self.out / f"gate4/run{len(self.entries('gate4')) + 1}", self.names_file("main", "benchmark")
        folder.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run([sys.executable, str(POWER / "rev1/placebo_gate4.py"), str(mask), str(self.args.jobs), str(folder)],
                              capture_output=True, text=True, env=env, check=False)
        if not (folder / "gate4.json").exists():
            return {"passed": False, "exit_code": done.returncode, "message": (done.stdout + done.stderr)[-500:]}
        found = json.loads((folder / "gate4.json").read_text())
        same = found["mask_sha256"] == hash_file(mask) and found["script_sha256"] == self.fingerprint["inputs"]["placebo_gate4.py"]
        return {"passed": done.returncode == 0 and found["gate4"] == "PASS" and same and found["not_in_power_study"] == 0, **found,
                "exit_code": done.returncode, "message": done.stderr[-500:]}      # an abort at exit blocks too: repeat the gate

    def gate5(self) -> dict:
        """Writes the list to compare by hand, without our values; run again once the answers lie beside it."""
        folder = (self.args.answers or self.out / "gate5").resolve()
        folder.mkdir(parents=True, exist_ok=True)
        readings = pd.read_parquet(FUND / "first_reported_values.parquet", filters=[("available_at", "<=", rules.LAST_DAY)])
        income, balance = (pd.read_parquet(FUND / f"vendor_{k}_latest_vintage.parquet", columns=["symbol", "report_period", *c])
                           for k, c in (("income", ["net_profit_parent"]), ("balance", ["equity_parent", "total_assets"])))
        table = gates.readings_table(readings, income, balance)
        by_hand = pd.read_csv(CORRECTIONS, dtype=str, keep_default_na=False)
        listed = gates.numbers_to_check(gates.readings_used(self.market, self.books, self.main_items, self.panel), table, by_hand)
        samples, drawn = self.samples(folder, table)
        everything = pd.concat([listed, *samples])
        everything.to_parquet(folder / "readings.parquet", index=False)      # our values: not for the checker
        ask = everything[gates.LIST_COLUMNS].drop_duplicates("row_id").sort_values("row_id")
        ask.to_csv(folder / "to_check.csv", index=False)
        known, checked = folder / "ever_listed.csv", folder / "checked.csv"
        ever = set(ask["row_id"]) | (set(pd.read_csv(known, dtype=str)["row_id"]) if known.exists() else set())
        pd.DataFrame({"row_id": sorted(ever)}).to_csv(known, index=False)
        if not checked.exists():
            print(f"{len(ask)} readings to look up in their filings: {folder / 'to_check.csv'}\n"
                  "the checker gets a copy of this file in a folder of its own: readings.parquet beside it holds our values\n"
                  f"answers go to {checked} with the columns {', '.join(gates.ANSWER_COLUMNS)}")
            raise SystemExit(2)                  # no answer yet: not an attempt
        content, kept = checked.read_bytes(), folder / "versions"            # every version that was ever judged stays
        digest = hashlib.sha256(content).hexdigest()
        kept.mkdir(exist_ok=True)
        (kept / f"{digest}.csv").write_bytes(content)
        for earlier in self.entries("gate5"):
            if not (path := kept / f"{earlier['metrics']['checked_sha256']}.csv").exists() or hash_file(path) != path.stem:
                raise Refused(f"{path}, an earlier version of the answers, is gone or was changed")
        answers = pd.read_csv(kept / f"{digest}.csv", dtype=str, keep_default_na=False)
        counted = [r["metrics"] for r in self.entries("gate5.count")]
        found = gates.gate5_numbers(listed, samples, table, answers, ever, counted, drawn, by_hand)
        if new := found["samples"][len(counted):]:                           # the first complete count of a sample stands
            self.log(*(("gate5.count", {**c, "checked_sha256": digest}, "COUNTED") for c in new))
        return {**found, "checked_sha256": digest, "corrections_sha256": hash_file(CORRECTIONS)}

    def samples(self, folder: Path, table: pd.DataFrame) -> tuple[list[pd.DataFrame], pd.DataFrame]:
        """The random samples drawn so far with the values they were drawn with, and the whole table of the last draw.

        The first is drawn at the first call, the second and last with ``--second-sample`` from rebuilt tables.
        """
        drawn, tables = self.entries("gate5.sample"), self.built_from["inputs"].get("first_reported_values")
        for number, entry in enumerate(drawn, 1):
            for name in ("sample", "table"):
                path = folder / f"{name}{number}.parquet"
                if not path.exists() or hash_file(path) != entry["metrics"][name]:
                    raise Refused(f"{path} is not the file the ledger names; give the folder of the first answers as --answers")
        have = [pd.read_parquet(folder / f"sample{n}.parquet") for n in range(1, len(drawn) + 1)]
        if self.args.second_sample and (len(drawn) != 1 or drawn[0]["metrics"]["first_reported_values"] == tables):
            raise Refused("a second sample is drawn once, after the first and from rebuilt tables; there is no third")
        if not drawn or self.args.second_sample:
            rest = table[~table["row_id"].isin([i for s in have for i in s["row_id"]])]
            number, (size, seed, _) = len(have) + 1, gates.SAMPLES[len(have)]
            have.append(gates.draw(rest, size, seed).assign(check=f"random_sample_{number}"))
            files = {"sample": folder / f"sample{number}.parquet", "table": folder / f"table{number}.parquet"}
            have[-1].to_parquet(files["sample"], index=False)
            table[gates.DRAWN_COLUMNS].to_parquet(files["table"], index=False)
            self.log(("gate5.sample", {"number": number, "rows": len(have[-1]), "first_reported_values": tables,
                                       **{name: hash_file(path) for name, path in files.items()}}, "DRAWN"))
        return have, pd.read_parquet(folder / f"table{len(have)}.parquet")

    def gate6(self) -> dict:
        """Cells and names equal the power study on shared placebo scores; both NAVs share dates; the seal is tested."""
        sys.path.insert(0, str(POWER))
        sys.dont_write_bytecode = True           # the audit archive stays as it is
        import fund_power

        m, power = self.market, fund_power.Market("r29", rules.MAIN.first)
        same = {"names": list(power.syms) == list(m.symbols), "signals": list(power.dates[power.sig]) == list(m.signals),
                "eligible": bool((power.ok[power.sig] == m.eligible).all()), "industry": bool((power.ind[power.sig] == m.industry).all()),
                "market_value": bool(np.array_equal(power.cap[power.sig], m.cap, equal_nan=True))}
        cells_differ = names_differ = 0
        for seed in range(10):
            books, held = rules.build_books(m, rules.placebo_items(m, 1000 + seed), within=self.books.use), np.zeros(len(m.symbols), bool)
            for t in range(len(m.signals)):
                cell = fund_power.cells_of(m.industry[t], m.cap[t], books.use[t])
                chosen = fund_power.pick(cell, books.use[t], np.nan_to_num(books.score[t]), held)     # held = the previous list
                held = np.zeros(len(m.symbols), bool)
                held[chosen] = True
                cells_differ += int((cell != books.cell[t]).any())
                names_differ += int((held != books.chosen[t]).any())
        number, days = len(self.entries("gate6")) + len(self.entries("priced.gate6")) + 1, m.signals[SHORT_RUN]
        folder, names = self.out / f"gate6/run{number}", {}
        folder.mkdir(parents=True, exist_ok=True)
        for which in CASH:                       # three signals of the last placebo book through the evaluator
            f = books.names(m, which)
            names[which] = folder / f"{which}.parquet"
            f[f["trade_date"].isin(days)].assign(alpha_score=0.0).to_parquet(names[which], index=False)
        codes = self.price("priced.gate6", folder / "sealed", names, SLIPPAGE_BPS, rules.MAIN.panel, m.executions[SHORT_RUN][-1])
        dates = [pd.read_parquet(folder / "sealed" / w / "nav.parquet").index for w in CASH] if not any(codes.values()) else []
        tests = self.seal_tests()
        same_dates = len(dates) == 2 and dates[0].equals(dates[1])
        return {"passed": all(same.values()) and cells_differ == names_differ == 0 and same_dates and tests.returncode == 0,
                "same_market": same, "signal_days_compared": 10 * len(m.signals), "days_cells_differ": cells_differ,
                "days_names_differ": names_differ, "exit_codes": codes, "same_nav_dates": same_dates,
                "seal_tests_exit_code": tests.returncode, "seal_tests": tests.stdout.strip().splitlines()[-1:]}

    @staticmethod
    def seal_tests() -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(SEAL_TESTS)], cwd=REPO, check=False,
                              capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])})

    # -- pricing: a ledger entry first, then the child processes ----------------------
    def price(self, kind: str, folder: Path, names: dict[str, Path], slippage: float, panel: str, end: pd.Timestamp) -> dict[str, int]:
        """Both books, one after the other: together they do not fit in the memory budget. Prints steps and exit codes."""
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        if any(folder.iterdir()):
            raise Refused(f"{folder} is not empty")
        self.log((kind, {"folder": str(folder), "names": {k: str(p) for k, p in names.items()},
                         "sha256": {k: hash_file(p) for k, p in names.items()}, "slippage_bps": slippage, "panel": panel,
                         "end": str(end.date())}, "started"))
        codes = {}
        for which in names:
            codes[which] = sealed(self.book_command(folder, which), folder / which)
            print(f"{kind}, {which}: exit code {codes[which]}", flush=True)
            if codes[which]:
                if (place := self.places_file(folder, which)).exists():
                    print(f"where it stopped: {place}")
                break
        return codes

    def places_file(self, folder: Path, step: str) -> Path:
        """Beside the sealed folders, for the diagnosis: nobody has to open one."""
        return self.out / "places" / f"{'_'.join(folder.relative_to(self.out).parts)}_{step}.txt"

    @contextmanager
    def noting_the_place(self, folder: Path, step: str):
        try:
            yield
        except (Exception, SystemExit) as error:
            path = self.places_file(folder, step)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(places(error))
            raise

    def book_command(self, folder: Path, which: str) -> list[str]:
        """The child learns only which entry it serves; list, cash, slippage and dates come from the ledger."""
        placebo = [] if self.real else ["--placebo", str(self.placebo), "--ledger", str(self.ledger.path)]
        return [sys.executable, str(Path(__file__).resolve()), "book", "--out", str(self.out), "--folder", str(folder), "--which", which, *placebo]

    def book(self) -> None:
        """Child process: one list through the canonical evaluator, variant C, all artifacts to the sealed folder."""
        folder, which = self.args.folder.resolve(), self.args.which
        order = [r for r in self.ledger.read(self.family) if r["metrics"].get("folder") == str(folder) and which in r["metrics"].get("names", {})]
        if not order or order[-1]["config_hash"] != self.config:
            raise NotAuthorised(f"the ledger holds no attempt for {folder} with these inputs, this code and these lists")
        order, out = order[-1]["metrics"], folder / which
        if (out / "nav.parquet").exists():
            raise NotAuthorised(f"{out} was priced already")
        names = Path(order["names"][which])
        if hash_file(names) != order["sha256"][which]:
            raise NotAuthorised(f"{names} is not the list of the ledger entry")
        self.require_registered()
        only_to_the_log(out)
        import baseline_protocol

        if foreign := foreign_modules():
            raise Refused("modules from another checkout are loaded: " + ", ".join(foreign[:3]))
        first = pd.read_parquet(names, columns=["trade_date"])["trade_date"].min()
        rules.guard(first, order["end"])
        kept: dict = {}
        res = baseline_protocol.evaluate(
            str(names), top_k=None, start=str(first.date()), end=order["end"], slippage_bps=order["slippage_bps"],
            variants=[report.VARIANT], panel_path=str(DATA / order["panel"]), initial_cash=CASH[which], keep_results=kept)
        if res["universe_restrictions"]["predictions_without_execution_row"]:
            raise RuntimeError("a listed name has no row in the execution panel")
        book = kept[report.VARIANT]
        book.trades.to_parquet(out / "trades.parquet")
        actions = book.corporate_action_audit
        (actions if actions is not None else pd.DataFrame()).to_parquet(out / "actions.parquet")
        write_new(out / "result.json", res)
        book.nav.rename("nav").to_frame().to_parquet(out / "nav.parquet")

    # -- the trial ----------------------------------------------------------------
    def begun_with(self) -> str | None:
        """Fingerprint under which the trial was reserved, that is, the one its gates passed with."""
        start = [r for r in self.ledger.read(self.family) if r["trial_id"] == f"{RUN_ID}:start"]
        return start[0]["config_hash"] if start else None

    def run(self) -> None:
        if self.entries("verdict") or self.entries("g0"):
            raise Refused("this trial has its result in the ledger; there is no second run")
        self.require_registered()
        if self.args.continue_after_fix:
            self.continue_after_fix(self.args.continue_after_fix)
        elif not self.begun_with():
            self.require_fresh_lists()
            for number in self.gates:
                if not self.passed(number, self.config):
                    raise Refused(f"gate {number} has not passed with these inputs, this code and these lists")
            # what a later repeat or fix is held against
            self.log(("plan", {"inputs": config_hash(self.fingerprint["inputs"]), "lists": self.fingerprint["lists"]["files"],
                               "rules": self.rules_hash}, "PLANNED"))
            self.ledger.begin_run(self.family, run_id=RUN_ID, command="scripts/fund_c33.py run", git_hash=current_git_hash(),
                                  config_hash=self.config, window=WINDOW, planned_trials=1)
        self.require_same_trial()
        folder = self.out / f"sealed/attempt{len(self.entries('attempt')) + 1}"
        names = {which: self.names_file("main", which) for which in CASH}
        if any(self.price("attempt", folder, names, SLIPPAGE_BPS, rules.MAIN.panel, rules.LAST_DAY).values()):
            print("stopped in a child process; its output is sealed. No number was shown.")
            raise SystemExit(4)
        with self.hidden(folder, "G0 and the verdict"):
            found = self.judge(folder)
        self.log(*found)                         # everything is in the ledger before anything is shown
        for kind, metrics, verdict in found:
            write_new(self.out / f"{kind}.json", {**metrics, "outcome": verdict})
            print(json.dumps({kind: verdict, **metrics}, indent=1, default=str))
        if found[-1][2] == STOPPED:
            raise SystemExit(3)

    def require_same_trial(self) -> None:
        """A repeat (trials=0) needs the fingerprint of the start, or of the last fix, the same rules and every earlier folder."""
        fixes = self.entries("fix")
        if self.config != (fixes[-1]["metrics"]["new"] if fixes else self.begun_with()):
            raise Refused("the trial began with other inputs, code, libraries or lists")
        if self.rules_hash != self.entries("plan")[-1]["metrics"]["rules"]:
            raise Refused("sections 1 to 10 of the pre-registration changed after the trial began")
        for row in self.entries("attempt"):
            if not Path(row["metrics"]["folder"]).is_dir():
                raise Refused(f"{row['metrics']['folder']} is gone; the trial may not be repeated")

    def continue_after_fix(self, commit: str) -> None:
        """Section 5: a repaired defect, before any number was shown. Same trial, same rules, inputs and lists."""
        old = self.begun_with()
        if old is None:
            raise Refused("the trial has not begun; run the gates again with the repaired code")
        fixes, problems = self.entries("fix"), self.undocumented(commit)
        if len(fixes) >= MAX_FIXES and not problems:          # a mistyped commit must not end the trial
            self.log(("verdict", {"reason": f"a defect after {MAX_FIXES} fixes"}, "BLOCKED"))
            raise Refused(f"{MAX_FIXES} fixes were made; the verdict is BLOCKED")
        plan = self.entries("plan")[-1]["metrics"]
        if config_hash(self.fingerprint["inputs"]) != plan["inputs"]:
            problems.append("the inputs changed")
        if self.rules_hash != plan["rules"]:
            problems.append("sections 1 to 10 changed: that is another test, not a fix")
        if self.fingerprint["lists"]["files"] != plan["lists"] or self.build_lists(
                self.out / f"lists_after_fix{len(fixes) + 1}")["files"] != plan["lists"]:
            problems.append("the lists changed")
        if not problems and self.seal_tests().returncode:
            problems.append("the seal tests fail")
        if problems:
            raise Refused("no fix of this trial: " + "; ".join(problems))
        self.log(("fix", {"commit": commit, "old": fixes[-1]["metrics"]["new"] if fixes else old, "new": self.config,
                          "given_up": [r["metrics"]["folder"] for r in self.entries("attempt")]}, "CONTINUED"))

    def opened(self) -> None:
        """Section 5: whoever opened a sealed file says so here. Before the result there is then none to come."""
        if not self.begun_with():
            raise Refused("the trial has not begun; nothing is sealed yet")
        ended = self.entries("g0") or self.entries("verdict")
        self.log(("opened", {"folders": [r["metrics"]["folder"] for r in self.entries("attempt")]}, "RECORDED"),
                 *([] if ended else [("verdict", {"reason": "a sealed file was opened before the result"}, "BLOCKED")]))
        print("recorded" + ("; the result stands" if ended else "; the trial ends as BLOCKED"))

    @staticmethod
    def undocumented(commit: str) -> list[str]:
        """The fix is committed, the code is unchanged since, and section 12 names it with both approvals."""
        def git(*command: str) -> bool:
            return subprocess.run(["git", *command], cwd=REPO, capture_output=True, check=False).returncode == 0

        if not re.fullmatch(r"[0-9a-f]{7,40}", commit) or not git("merge-base", "--is-ancestor", commit, "HEAD"):
            return [f"{commit} is not a commit of this branch"]
        problems = [] if git("diff", "--quiet", commit, "HEAD", "--", "src", "scripts", "tests", "configs") else ["code changed after that commit"]
        fits = [c for c in rows(section(DOC.read_text(), 12)) if len(c) == 6 and len(c[0]) >= 7 and commit.startswith(c[0])]
        if len(fits) != 1 or not (fits[0][1] and fits[0][2]) or fits[0][3:] != ["YES", "APPROVE", "APPROVE"]:
            problems.append("section 12 has no row for it with what stopped, what changed, YES for unopened sealed folders "
                            "and APPROVE from both auditors")
        return problems

    @contextmanager
    def hidden(self, folder: Path, step: str):
        """Output, warnings and tracebacks of the parent go to the sealed folder: each could quote a return."""
        failed = False
        with (folder / "parent.log").open("a") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                with self.noting_the_place(folder, "parent"):
                    yield
            except Exception:  # noqa: BLE001 - whatever it is, only the step and the place are named
                traceback.print_exc(file=log)
                failed = True
        if failed:
            print(f"stopped in: {step}. The place is in {self.places_file(folder, 'parent')}, the message is sealed. No number was shown.")
            raise SystemExit(4)

    def returns(self, folder: Path, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        nav = {k: pd.read_parquet(folder / k / "nav.parquet")["nav"] for k in CASH}
        return result.paired_returns(nav["strategy"], nav["benchmark"], tuple(CASH.values()), first, last)

    def judge(self, folder: Path) -> list[tuple[str, dict, str]]:
        """G0, and the verdict if G0 lets it through, as ledger entries. Shows nothing."""
        hashes = {k: hash_file(folder / k / "nav.parquet") for k in CASH}
        returns = self.returns(folder, self.market.executions[0], self.market.executions[-1])
        se = result.standard_error(result.monthly_active(returns, MONTHS))
        if not se > 0:
            raise result.NavError("the standard error is not a positive number")
        g0 = {"standard_error_pp": se, "limit_pp": result.MAX_SE, "folder": str(folder), "nav_sha256": hashes}
        if se > result.MAX_SE:
            return [("g0", g0, STOPPED)]
        out = result.main_result(returns, MONTHS, self.placebo_mean(), self.ledger.family_count(self.family))
        out |= {"descriptive": result.describe_returns(returns, MONTHS), "window": WINDOW,
                "trust_class": TRUST if self.real else "PLACEBO: random scores"}
        return [("g0", g0, "PASS"), ("verdict", out, out["verdict"])]

    def placebo_mean(self) -> float:
        """``b`` as the last gate 4 before the start fixed it."""
        return self.passed(4, self.begun_with())["metrics"]["b"]

    def main_folder(self) -> Path:
        g0 = self.entries("g0")[-1]["metrics"]
        folder = Path(g0["folder"])
        if {k: hash_file(folder / k / "nav.parquet") for k in CASH} != g0["nav_sha256"]:
            raise Refused("the NAV files are not the ones G0 read")
        return folder

    # -- section 9 ----------------------------------------------------------------
    def secondary(self) -> None:
        """Describes; it cannot change the verdict, which is already in the ledger and is only read here."""
        if not self.entries("verdict") or self.entries("verdict")[-1]["verdict"] == "BLOCKED":
            raise Refused("section 9 comes after the verdict")
        self.require_registered()
        if self.entries("attempt")[-1]["config_hash"] != self.config:
            raise Refused("the main test ran with other inputs, code, libraries or lists")
        main, m, table, failed = self.main_folder(), self.market, {}, []
        returns = self.returns(main, m.executions[0], m.executions[-1])
        for name in SECONDARY:
            if done := self.entries(f"secondary.{name}"):
                table[name] = done[-1]["metrics"]
                continue
            try:
                table[name], label = self.recompute(name, returns)
            except (OSError, ValueError, RuntimeError) as exc:
                failed.append(name)
                print(f"{name}: not computed ({exc})")
                continue
            self.log((f"secondary.{name}", table[name], label))
        if not self.entries("secondary.descriptions"):
            self.log(("secondary.descriptions", self.describe(main), "DESCRIPTIVE"))
        table["descriptions"] = self.entries("secondary.descriptions")[-1]["metrics"]
        write_new(self.out / "secondary.json", {"verdict_unchanged": self.entries("verdict")[-1]["verdict"], "not_computed": failed, **table})
        print(json.dumps({k: {x: v.get(x) for x in ("estimate", "L", "U", "months", "cancelled")} for k, v in table.items()
                          if k != "descriptions"}, indent=1))
        if failed:
            raise SystemExit(4)

    def recompute(self, name: str, returns: pd.DataFrame) -> tuple[dict, str]:
        if name in ("without_best_year", "without_2024_01_02"):
            d, removed = result.without(result.monthly_active(returns, MONTHS), "best_year" if name.endswith("year") else "2024")
            return {"estimate": float(d.mean() * 1200), "months": len(d), "removed": removed}, "DESCRIPTIVE"
        if reason := self.fingerprint["lists"]["cancelled"].get(name):
            return {"cancelled": reason}, "CANCELLED"
        lists, slippage = ("main", HIGH_SLIPPAGE_BPS) if name == "slippage_15bps" else (name, SLIPPAGE_BPS)
        sample = rules.EARLY if name == "early_2014_2015" else rules.MAIN
        kind = f"priced.{name}"
        folder = self.out / f"secondary/{name}_{len(self.entries(kind)) + 1}"
        if any(self.price(kind, folder, {w: self.names_file(lists, w) for w in CASH}, slippage, sample.panel, pd.Timestamp(sample.read_to)).values()):
            raise RuntimeError(f"a child process failed, see {folder}")
        first, last, months = self.market.executions[0], self.market.executions[-1], MONTHS
        if name == "one_day_later":
            first = self.market.sessions[self.market.sessions.get_loc(first) + 1]
        if name == "early_2014_2015":
            early = rules.load_market(DATA, rules.EARLY)
            first, last, months = early.executions[0], early.executions[-1], EARLY_MONTHS
        out = result.interval(result.monthly_active(self.returns(folder, first, last), months))
        note = {"trust_class": "uncertified 2012-2016 panel"} if name == "early_2014_2015" else {}
        return {**out, **note, "slippage_bps": slippage, "folder": str(folder)}, "DESCRIPTIVE"

    def describe(self, main: Path) -> dict:
        close, halted = report.prices(DATA / rules.MAIN.panel, self.market.executions, self.market.symbols)
        gone = gates.later_delisted(self.market, self.master)
        return {"books": {k: report.describe_book(main / k, k, self.market, self.books, close, halted, gone) for k in CASH},
                "universe": report.universe_against_master(self.market, self.master)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["lists", "gate", "run", "secondary", "opened", "book"])
    parser.add_argument("number", nargs="?", type=int, choices=range(1, 7))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--placebo", type=int, default=None, metavar="SEED")
    parser.add_argument("--ledger", type=Path, default=None, help="placebo runs only")
    parser.add_argument("--jobs", type=int, default=2, help="processes of gate 4")
    parser.add_argument("--answers", type=Path, help="gate 5: folder of the lists and answers, the same one after a rebuild of the tables")
    parser.add_argument("--second-sample", action="store_true", help="gate 5: draw the second and last sample from the rebuilt tables")
    parser.add_argument("--continue-after-fix", metavar="COMMIT", help="run: go on after a repaired defect, section 5")
    child = parser.add_argument_group("used by the runner for its child processes")
    child.add_argument("--folder", type=Path)
    child.add_argument("--which", choices=list(CASH))
    args = parser.parse_args(argv)
    if args.command == "gate" and args.number is None:
        parser.error("which gate? 1 to 6")
    if args.command == "book" and not (args.folder and args.which):
        parser.error("book needs --folder and --which")
    runner = Runner(args)
    if args.command == "book":                   # its parent holds the lock
        with runner.noting_the_place(args.folder.resolve(), args.which):
            runner.book()
        return 0
    try:
        with runner.alone():
            runner.gate(args.number) if args.command == "gate" else getattr(runner, args.command)()
    except TrialLedgerWriteUnavailable as exc:
        print(f"{exc}. Nothing was priced or shown after the last entry; the command may be repeated.")
        return 4
    return 0


if __name__ == "__main__":
    code = main()
    if sys.argv[1:2] == ["book"]:                # everything is on disk: a library thread that aborts at exit must not
        sys.stdout.flush()                       # turn a finished book into a crash
        os._exit(code)
    raise SystemExit(code)
