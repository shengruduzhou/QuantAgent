#!/usr/bin/env python3
"""Runner of FUND_C33 (docs/research/preregistrations/FUND_C33_preregistration.md).

  lists      build every list of names (main and secondary) from the score panel; no return is read
  gate N     data gate N of section 8, one ledger entry per attempt; each needs the one before it
  run        reserve the trial, evaluate both books in sealed child processes, G0, open, verdict
  secondary  the 13 recomputations and the descriptions of section 9; the verdict is final by then

Usage: ``fund_c33.py COMMAND --out DIR``. With ``--placebo SEED --ledger FILE`` random scores take
the place of the real ones, no characteristic is read, and nothing reaches the real ledger.

Until the pre-registration is REGISTERED and holds the hash of every input, real scores
never meet a later price: gates 4 and 6, ``run`` and ``secondary`` refuse.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from quantagent.data.ashare.pit_fundamentals import validate_pit_statements  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.research import fund_c33 as rules  # noqa: E402
from quantagent.research import fund_c33_gates as gates  # noqa: E402
from quantagent.research import fund_c33_report as report  # noqa: E402
from quantagent.research import fund_c33_result as result  # noqa: E402
from quantagent.research.trial_ledger import (  # noqa: E402
    FAMILY_SLOW_FUNDAMENTALS,
    TrialLedger,
    config_hash,
    current_git_hash,
    default_trial_ledger_path,
)

RUNTIME = Path("/home/shanhefu/QuantAgent/runtime")
DATA, POWER = RUNTIME / "data", RUNTIME / "archives/audits/cycle33/fund_power"
FUND = DATA / "u0/fundamentals/v2_20261223"
DOC = REPO / "docs/research/preregistrations/FUND_C33_preregistration.md"
SEAL_TESTS = REPO / "tests/research/test_fund_c33_runner.py"

RUN_ID = "FUND_C33"
WINDOW = {"start": rules.MAIN.first, "end": str(rules.LAST_DAY.date())}
TRUST = "research_certified_panel_st_incomplete; the sample had been looked at before (section 7)"
CASH = {"strategy": 2e8, "benchmark": 1e9}     # section 4.5
SLIPPAGE_BPS, HIGH_SLIPPAGE_BPS = 8.0, 15.0
MONTHS, EARLY_MONTHS = 115, 20
STOPPED = "NOT RUN: UNDERPOWERED"
#: lists that need their own simulation, besides ``main``; the slippage run reuses the main lists
LISTS = ("restated", "one_day_later", "shenzhen", "no_loss_makers", "upper_half", "one_size_group",
         *(f"without_{item}" for item in rules.ITEMS), "early_2014_2015")
SECONDARY = (*LISTS, "slippage_15bps", "without_best_year", "without_2024_01_02")


class Refused(SystemExit):
    """The pre-registration does not allow this step now. Exit code 3."""

    def __init__(self, reason: str):
        print(f"REFUSED: {reason}", flush=True)
        super().__init__(3)


def unregistered(text: str, hashes: dict[str, str]) -> list[str]:
    """What keeps this pre-registration from covering these inputs; empty when nothing does."""
    problems = [] if re.search(r"^\*\*状态：REGISTERED\*\*", text, re.M) else ["its status is not REGISTERED"]
    stamps = re.findall(r"\b([0-9a-f]{8,64})(?:…([0-9a-f]{4,}))?", text)
    for name, digest in hashes.items():
        if not digest or not any(digest.startswith(a) and digest.endswith(b) and (b or len(a) >= 16) for a, b in stamps):
            problems.append(f"it does not hold the sha256 of {name} ({digest or 'file missing'})")
    return problems


def write_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str))


def sealed(command: list[str], folder: Path) -> int:
    """Run a child whose every output goes to ``folder``; only the exit code comes back (section 5, G0 step 1)."""
    folder.mkdir(parents=True, mode=0o700)
    env = {**os.environ, "QUANTAGENT_HOME": str(folder / "home"), "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])}
    with (folder / "log.txt").open("wb") as log:
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=folder, env=env,
                              check=False).returncode


def book_command(names: Path, folder: Path, cash: float, slippage: float, panel: Path, end: pd.Timestamp) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), "book", "--names", str(names), "--out", str(folder), "--cash", repr(cash),
            "--slippage", repr(slippage), "--panel", str(panel), "--end", str(end.date())]


def book(args) -> None:
    """Child process: one list through the canonical evaluator, variant C, all artifacts to ``--out``."""
    import baseline_protocol

    first = pd.read_parquet(args.names, columns=["trade_date"])["trade_date"].min()
    rules.guard(first, args.end)
    kept: dict = {}
    out = baseline_protocol.evaluate(
        str(args.names), top_k=None, start=str(first.date()), end=args.end, slippage_bps=args.slippage,
        variants=[report.VARIANT], panel_path=str(args.panel), initial_cash=args.cash, keep_results=kept)
    if out["universe_restrictions"]["predictions_without_execution_row"]:
        raise RuntimeError("a listed name has no row in the execution panel")
    res = kept[report.VARIANT]
    res.nav.rename("nav").to_frame().to_parquet(args.out / "nav.parquet")
    res.trades.to_parquet(args.out / "trades.parquet")
    actions = res.corporate_action_audit
    (actions if actions is not None else pd.DataFrame()).to_parquet(args.out / "actions.parquet")
    write_new(args.out / "result.json", out)


class Runner:
    def __init__(self, args):
        self.args, self.placebo, self.out = args, args.placebo, args.out.resolve()
        self.real = self.placebo is None
        if self.real:
            if args.ledger or os.environ.get("QUANTAGENT_HOME"):
                raise Refused("real scores use the real ledger: no --ledger, and QUANTAGENT_HOME unset")
            self.ledger = TrialLedger()
        else:
            if not args.ledger or args.ledger.resolve() == default_trial_ledger_path().resolve():
                raise Refused("a placebo run needs its own --ledger file")
            self.ledger = TrialLedger(args.ledger)
        self.family = FAMILY_SLOW_FUNDAMENTALS if self.real else "slow_fundamentals_placebo"
        self.gates = (1, 2, 3, 4, 5, 6) if self.real else (2, 3, 4, 6)       # 1 and 5 look at real statements

    # -- what this run rests on ---------------------------------------------------
    def inputs(self) -> dict[str, Path]:
        files = {"execution panel": DATA / rules.MAIN.panel, "2012-2016 panel": DATA / rules.EARLY.panel,
                 "industry": DATA / "u0/pit/industry_sw/industry_sw.parquet",
                 "share capital": DATA / "u0/pit/share_capital/share_capital.parquet",
                 "security master": DATA / "u0/security_master.parquet", "quarantine": REPO / "configs/quarantined_windows.json",
                 "restatement_events": FUND / "restatement_events.parquet", "placebo_gate4.py": POWER / "rev1/placebo_gate4.py",
                 "fund_power.py": POWER / "fund_power.py", "quarterly_model.json": POWER / "rev1/quarterly_model.json"}
        if self.real:
            files |= {name: FUND / f"{name}.parquet" for name in (
                "periodic_reports", "first_reported_values", "pit_statements", "slow_characteristics", "slow_characteristics_restated")}
            files |= {f"vendor_{k}": FUND / f"vendor_{k}_latest_vintage.parquet" for k in ("income", "balance")}
        return files

    @cached_property
    def fingerprint(self) -> dict:
        """Input files, code and lists. Every gate and the run must share it."""
        code = {str(p.relative_to(REPO)): hash_file(p) for p in sorted((REPO / "src").rglob("*.py"))}
        code |= {f"scripts/{n}": hash_file(REPO / "scripts" / n) for n in ("fund_c33.py", "baseline_protocol.py")}
        lists = self.out / "lists/lists.json"
        if not lists.exists():
            raise Refused(f"no lists in {self.out}; run the lists command first")
        return {"inputs": {k: hash_file(p) for k, p in self.inputs().items()}, "code": config_hash(code),
                "lists": json.loads(lists.read_text()), "placebo": self.placebo}

    @cached_property
    def config(self) -> str:
        for name, digest in self.fingerprint["lists"]["files"].items():
            if hash_file(self.out / "lists" / name) != digest:
                raise Refused(f"{name} was changed after it was written")
        return config_hash(self.fingerprint)

    def require_registered(self) -> None:
        if not self.real:
            return
        problems = unregistered(DOC.read_text(), self.fingerprint["inputs"])
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(DOC), "src", "scripts", "configs"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout
        if dirty:
            problems.append("the text or the code has changes that are not committed")
        if problems:
            raise Refused("the pre-registration does not allow this: " + "; ".join(problems))

    # -- ledger -------------------------------------------------------------------
    def entries(self, kind: str) -> list[dict]:
        return [r for r in self.ledger.read(self.family) if r["trial_id"].split("#")[0] == f"{RUN_ID}:{kind}"]

    def log(self, kind: str, metrics: dict, verdict: str) -> None:
        number = len(self.entries(kind)) + 1
        self.ledger.record_trial(self.family, f"{RUN_ID}:{kind}#{number}", "scripts/fund_c33.py " + self.args.command, current_git_hash(),
                                 self.config, WINDOW, metrics, verdict, trials=0)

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
        folder.mkdir(parents=True, exist_ok=True)
        m, items, files, cancelled = self.market, self.main_items, {}, {}

        def save(name: str, books: rules.Books, market: rules.Market, days: pd.DatetimeIndex | None = None) -> None:
            for which in CASH:
                path = self.names_file(name, which)
                books.names(market, which, days).assign(alpha_score=0.0).to_parquet(path, index=False)
                files[path.name] = hash_file(path)

        main = rules.build_books(m, items)
        save("main", main, m)
        save("restated", rules.build_books(m, self.items(m, restated=True)), m)
        # one session later, except the extension: it would execute inside the quarantine
        save("one_day_later", main, m, m.executions[:-1].append(m.signals[-1:]))
        save("shenzhen", rules.build_books(m, items, within=np.broadcast_to(m.symbols.str.endswith(".SZ"), m.cap.shape)), m)
        save("no_loss_makers", rules.build_books(m, items, within=~self.loss_makers()), m)
        save("upper_half", rules.build_books(m, items, upper_half=True), m)
        save("one_size_group", rules.build_books(m, items, groups=1), m)
        for left_out in rules.ITEMS:             # at least two items: both of the remaining ones
            save(f"without_{left_out}", rules.build_books(m, {k: v for k, v in items.items() if k != left_out}), m)
        if gap := self.early_gap():
            cancelled["early_2014_2015"] = gap
        else:
            early = rules.load_market(DATA, rules.EARLY)
            save("early_2014_2015", rules.build_books(early, self.items(early)), early)
        write_new(folder / "lists.json", {"files": files, "cancelled": cancelled})
        print(json.dumps({"lists": len(files), "cancelled": cancelled, "signals": len(m.signals),
                          "names_first_last": [int(main.use[0].sum()), int(main.use[-1].sum())]}, indent=1))

    # -- gates --------------------------------------------------------------------
    def passed(self, number: int) -> dict | None:
        """The latest entry of a gate, if it is a PASS for exactly these inputs, code and lists."""
        rows = self.entries(f"gate{number}")
        return rows[-1] if rows and rows[-1]["verdict"] == "PASS" and rows[-1]["config_hash"] == self.config else None

    def gate(self, number: int) -> None:
        if number not in self.gates:
            raise Refused(f"gate {number} reads real statements; a placebo run has {self.gates}")
        if self.entries("start"):
            raise Refused("the trial has begun; gates may only be repeated before that")
        for before in self.gates[:self.gates.index(number)]:
            if not self.passed(before):
                raise Refused(f"gate {before} has not passed with these inputs, this code and these lists")
        if number in (4, 6):
            self.require_registered()
        found = getattr(self, f"gate{number}")()
        ok = found.pop("passed")
        self.log(f"gate{number}", found, "PASS" if ok else "BLOCKED")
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
        return {"passed": done.returncode == 0 and found["gate4"] == "PASS" and same and found["not_in_power_study"] == 0, **found}

    def gate5(self) -> dict:
        """Writes the list to compare by hand; run again once the filled-in copy lies beside it."""
        readings = pd.read_parquet(FUND / "first_reported_values.parquet", filters=[("available_at", "<=", rules.LAST_DAY)])
        income, balance = (pd.read_parquet(FUND / f"vendor_{k}_latest_vintage.parquet", columns=["symbol", "report_period", *c])
                           for k, c in (("income", ["net_profit_parent"]), ("balance", ["equity_parent", "total_assets"])))
        used = gates.readings_used(self.market, self.books, self.main_items, self.panel)
        prepared, without = gates.numbers_to_check(used, readings, income, balance)
        folder = self.out / "gate5"
        folder.mkdir(parents=True, exist_ok=True)
        todo, checked = folder / "to_check.csv", folder / "checked.csv"
        prepared.to_csv(todo, index=False)
        if not checked.exists():
            print(f"{len(prepared)} readings to compare with their filings: copy {todo} to {checked} and fill in filing_value (CNY)\n"
                  + prepared["check"].value_counts().to_string())
            raise SystemExit(2)                  # the comparison is not made yet: not an attempt
        found = gates.gate5_numbers(prepared, pd.read_csv(checked), len(used), without)
        return {**found, "checked_sha256": hash_file(checked)}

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
        folder, codes, dates = self.out / f"gate6/run{len(self.entries('gate6')) + 1}", {}, {}
        folder.mkdir(parents=True)
        for which in CASH:                       # three signals of the last placebo book through the evaluator
            names = books.names(m, which)
            days = m.signals[35:38]
            names[names["trade_date"].isin(days)].assign(alpha_score=0.0).to_parquet(folder / f"{which}.parquet", index=False)
            codes[which] = sealed(book_command(folder / f"{which}.parquet", folder / which, CASH[which], SLIPPAGE_BPS,
                                               DATA / rules.MAIN.panel, m.executions[37]), folder / which)
            dates[which] = pd.read_parquet(folder / which / "nav.parquet").index if codes[which] == 0 else None
        tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(SEAL_TESTS)], cwd=REPO, check=False,
                               capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)])})
        same_dates = all(c == 0 for c in codes.values()) and dates["strategy"].equals(dates["benchmark"])
        return {"passed": all(same.values()) and cells_differ == names_differ == 0 and same_dates and tests.returncode == 0,
                "same_market": same, "signal_days_compared": 10 * len(m.signals), "days_cells_differ": cells_differ,
                "days_names_differ": names_differ, "exit_codes": codes, "same_nav_dates": same_dates,
                "seal_tests": tests.stdout.strip().splitlines()[-1:]}

    # -- the trial ----------------------------------------------------------------
    def run(self) -> None:
        with self.alone():
            if self.entries("verdict"):
                raise Refused("the verdict is recorded; there is no second run")
            self.require_registered()
            if g0 := self.entries("g0"):
                if g0[-1]["verdict"] != "PASS":
                    raise Refused(f"G0 stopped this trial: {g0[-1]['verdict']}")
                self.reserve()
                self.open_and_judge(g0[-1])      # stopped between G0 and the verdict: nothing is simulated again
                return
            for number in self.gates:
                if not self.passed(number):
                    raise Refused(f"gate {number} has not passed with these inputs, this code and these lists")
            self.reserve()
            attempt = len(self.entries("attempt")) + 1
            folder = self.out / f"sealed/attempt{attempt}"
            folder.mkdir(parents=True, mode=0o700)
            self.log("attempt", {"folder": str(folder)}, "started")
            codes = self.evaluate("main", folder, SLIPPAGE_BPS)
            if any(codes.values()):
                print(f"a child process failed; its output is sealed in {folder}. Nothing was opened.")
                raise SystemExit(4)
            self.g0(folder)
            self.open_and_judge(self.entries("g0")[-1])

    def reserve(self) -> None:
        """begin_run before any child exists; after a stop only an unchanged, unopened trial may go on (trials=0)."""
        registered = config_hash({"run": self.config, "text": hash_file(DOC) if self.real else "placebo"})
        start = [r for r in self.ledger.read(self.family) if r["trial_id"] == f"{RUN_ID}:start"]
        if not start:
            self.ledger.begin_run(self.family, run_id=RUN_ID, command="scripts/fund_c33.py run", git_hash=current_git_hash(),
                                  config_hash=registered, window=WINDOW, planned_trials=1)
            return
        if start[0]["config_hash"] != registered:
            raise Refused("the trial began with another configuration, code, input or text")
        if self.entries("g0"):                   # nothing is repeated: the verdict is read from the NAVs G0 read
            return
        for row in self.entries("attempt"):
            folder = Path(row["metrics"]["folder"])
            if not folder.is_dir() or (folder / "OPENED").exists():
                raise Refused(f"{folder} was opened or is gone; the trial may not be repeated")

    def evaluate(self, name: str, folder: Path, slippage: float) -> dict[str, int]:
        """Both books of one list, one after the other: together they do not fit in the memory budget."""
        market = rules.EARLY if name == "early_2014_2015" else rules.MAIN
        end = pd.Timestamp(market.read_to)
        codes = {}
        for which, cash in CASH.items():
            names = self.names_file(name, which)
            codes[which] = sealed(book_command(names, folder / which, cash, slippage, DATA / market.panel, end), folder / which)
            print(f"{name} {which}: exit code {codes[which]}", flush=True)
            if codes[which]:
                break
        return codes

    def returns(self, folder: Path, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        nav = {k: pd.read_parquet(folder / k / "nav.parquet")["nav"] for k in CASH}
        return result.paired_returns(nav["strategy"], nav["benchmark"], tuple(CASH.values()), first, last)

    def g0(self, folder: Path) -> None:
        """Reads both NAVs by machine and gives out one number: the standard error."""
        try:
            nav_hashes = {k: hash_file(folder / k / "nav.parquet") for k in CASH}
            d = result.monthly_active(self.returns(folder, self.market.executions[0], self.market.executions[-1]), MONTHS)
            se = result.standard_error(d)
            if not se > 0:
                raise result.NavError("the standard error is not a positive number")
        except Exception as exc:  # noqa: BLE001 - a traceback could quote a return
            print(f"G0 could not be computed: {exc if isinstance(exc, result.NavError) else type(exc).__name__}. Nothing was opened.")
            raise SystemExit(4) from None
        ok = se <= result.MAX_SE
        write_new(self.out / "g0.json", {"standard_error_pp": se})
        self.log("g0", {"standard_error_pp": se, "folder": str(folder), "nav_sha256": nav_hashes}, "PASS" if ok else STOPPED)
        print(f"G0 standard error: {se:.4f} pp a year (limit {result.MAX_SE})")
        if not ok:
            print(STOPPED)
            raise SystemExit(3)

    def main_folder(self, g0: dict) -> Path:
        folder = Path(g0["metrics"]["folder"])
        if {k: hash_file(folder / k / "nav.parquet") for k in CASH} != g0["metrics"]["nav_sha256"]:
            raise Refused("the NAV files are not the ones G0 read")
        return folder

    def placebo_mean(self, g0: dict) -> float:
        """``b`` as gate 4 fixed it for the inputs, code and lists that G0 belongs to."""
        rows = [r for r in self.entries("gate4") if r["verdict"] == "PASS" and r["config_hash"] == g0["config_hash"]]
        return rows[-1]["metrics"]["b"]

    def open_and_judge(self, g0: dict) -> None:
        folder = self.main_folder(g0)
        b = self.placebo_mean(g0)
        (folder / "OPENED").touch()
        returns = self.returns(folder, self.market.executions[0], self.market.executions[-1])
        out = result.main_result(returns, MONTHS, b, self.ledger.family_count(self.family))
        out["descriptive"] = result.describe_returns(returns, MONTHS)
        out |= {"trust_class": TRUST if self.real else "PLACEBO: random scores", "window": WINDOW}
        write_new(self.out / "verdict.json", out)
        self.log("verdict", out, out["verdict"])
        print(json.dumps(out, indent=1))

    # -- section 9 ----------------------------------------------------------------
    def secondary(self) -> None:
        """Describes; it cannot change the verdict, which is already in the ledger and is only read here."""
        with self.alone():
            if not self.entries("verdict"):
                raise Refused("section 9 comes after the verdict")
            self.require_registered()
            verdict = self.entries("verdict")[-1]
            main = self.main_folder(self.entries("g0")[-1])
            m, table, failed = self.market, {}, []
            returns = self.returns(main, m.executions[0], m.executions[-1])
            for name in SECONDARY:
                if done := self.entries(f"secondary.{name}"):
                    table[name] = done[-1]["metrics"]
                    continue
                try:
                    table[name], label = self.recompute(name, main, returns)
                except (OSError, ValueError, RuntimeError) as exc:
                    failed.append(name)
                    print(f"{name}: not computed ({exc})")
                    continue
                self.log(f"secondary.{name}", table[name], label)
            if not self.entries("secondary.descriptions"):
                self.log("secondary.descriptions", self.describe(main), "DESCRIPTIVE")
            table["descriptions"] = self.entries("secondary.descriptions")[-1]["metrics"]
            write_new(self.out / "secondary.json", {"verdict_unchanged": verdict["verdict"], "not_computed": failed, **table})
            print(json.dumps({k: {x: v.get(x) for x in ("estimate", "L", "U", "months", "cancelled")} for k, v in table.items()
                              if k != "descriptions"}, indent=1))
            if failed:
                raise SystemExit(4)

    def recompute(self, name: str, main: Path, returns: pd.DataFrame) -> tuple[dict, str]:
        if name in ("without_best_year", "without_2024_01_02"):
            d, removed = result.without(result.monthly_active(returns, MONTHS), "best_year" if name.endswith("year") else "2024")
            return {"estimate": float(d.mean() * 1200), "months": len(d), "removed": removed}, "DESCRIPTIVE"
        if reason := self.fingerprint["lists"]["cancelled"].get(name):
            return {"cancelled": reason}, "CANCELLED"
        lists, slippage = ("main", HIGH_SLIPPAGE_BPS) if name == "slippage_15bps" else (name, SLIPPAGE_BPS)
        folder = self.out / "secondary" / f"{name}_{len(list((self.out / 'secondary').glob(f'{name}_*'))) + 1}"
        if any(self.evaluate(lists, folder, slippage).values()):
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
    parser.add_argument("command", choices=["lists", "gate", "run", "secondary", "book"])
    parser.add_argument("number", nargs="?", type=int, choices=range(1, 7))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--placebo", type=int, default=None, metavar="SEED")
    parser.add_argument("--ledger", type=Path, default=None, help="placebo runs only")
    parser.add_argument("--jobs", type=int, default=2, help="processes of gate 4")
    child = parser.add_argument_group("used by the runner for its child processes")
    child.add_argument("--names", type=Path)
    child.add_argument("--panel", type=Path)
    child.add_argument("--end")
    child.add_argument("--cash", type=float)
    child.add_argument("--slippage", type=float)
    args = parser.parse_args(argv)
    if args.command == "book":
        book(args)
        return 0
    runner = Runner(args)
    if args.command == "gate":
        if args.number is None:
            parser.error("which gate? 1 to 6")
        runner.gate(args.number)
    else:
        getattr(runner, args.command)()
    return 0


if __name__ == "__main__":
    code = main()
    if sys.argv[1:2] == ["book"]:                # everything is on disk: a library thread that aborts at exit must not
        sys.stdout.flush()                       # turn a finished book into a crash
        os._exit(code)
    raise SystemExit(code)
