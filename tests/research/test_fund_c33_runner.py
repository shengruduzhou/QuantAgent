"""FUND_C33 section 5: the order of the trial, the seal, G0, repeats after a crash, and what refuses to run.

The child processes are stand-ins that write a NAV and shout returns on both streams; the
marker they shout must never reach the console before G0. Gate 6 runs this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare.slow_characteristics import signal_panel
from quantagent.research import fund_c33 as R
from quantagent.research.trial_ledger import TrialLedger
from tests.research import fund_c33_data as data

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fund_c33 as runner  # noqa: E402

SECRET = "ann +12.34%"
CHILD = '''
import os, sys, numpy as np, pandas as pd
names, out, cash, end, noise, crash = sys.argv[1:]
print("{secret}"); print("{secret}", file=sys.stderr); sys.stdout.flush()
which = names.split("_")[-1][0]
if crash == which: raise RuntimeError("{secret} nav 123456789")
first = pd.read_parquet(names)["trade_date"].min()
days = pd.bdate_range(first + pd.offsets.BDay(1), end)
g = np.random.default_rng(5); market = g.normal(0, .01, len(days)); extra = g.normal(0, float(noise), len(days)) if which == "s" else 0
nav = pd.Series(float(cash) * np.exp(np.cumsum(market + extra)), days, name="nav")
if crash == "dates" and which == "s": nav = nav.drop(days[7])
nav.to_frame().to_parquet(out + "/nav.parquet")
sys.stdout.flush(); os._exit(7 if crash == which + "late" else 0)
'''.replace("{secret}", SECRET)


class Bench:
    """A runner on the synthetic market, with a scratch ledger and stand-in children."""

    def __init__(self, tmp_path, monkeypatch):
        self.out, self.path, self.noise, self.crash = tmp_path / "out", tmp_path / "ledger.jsonl", 0.0004, ""
        self.calls: list[list[str]] = []
        monkeypatch.setattr(R, "load_market", lambda root, sample=R.MAIN: data.market())
        monkeypatch.setattr(runner, "MONTHS", 11)
        monkeypatch.setattr(runner, "EARLY_MONTHS", 11)
        script = tmp_path / "child.py"
        script.write_text(CHILD)
        monkeypatch.setattr(runner.Runner, "inputs", lambda self: {"panel": script})

        def command(names, folder, cash, slippage, panel, end):
            self.calls.append([names.name, repr(cash), repr(slippage)])
            return [sys.executable, str(script), str(names), str(folder), repr(cash), str(data.SAMPLE.read_to), str(self.noise), self.crash]
        monkeypatch.setattr(runner, "book_command", command)

    @property
    def ledger(self):
        return TrialLedger(self.path)

    def __call__(self, *command, expect=0):
        argv = [*command, "--out", str(self.out), "--placebo", "3", "--ledger", str(self.path)]
        if expect == 0:
            assert runner.main(argv) == 0
            return
        with pytest.raises(SystemExit) as stop:
            runner.main(argv)
        assert stop.value.code == expect

    def ready(self, gates=(2, 3, 4, 6), verdict="PASS"):
        """Lists, and gate entries as if the gates had been passed with them."""
        self("lists")
        work = runner.Runner(type("A", (), dict(out=self.out, placebo=3, ledger=self.path, command="gate"))())
        for n in gates:
            work.log(f"gate{n}", {"b": 0.1} if n == 4 else {}, verdict)
        return self

    def kinds(self):
        return [(r["trial_id"].split(":")[1].split("#")[0], r["verdict"], r["trials"]) for r in self.ledger.read()]


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


# -- the seal --------------------------------------------------------------------

def before_g0(text: str) -> str:
    return text.split("G0 standard error")[0]


def test_no_return_reaches_the_console_before_g0(bench, capfd):
    bench.ready()
    capfd.readouterr()
    bench("run")
    out, err = capfd.readouterr()
    assert SECRET not in out + err and err == ""
    assert before_g0(out).split("\n") == ["main strategy: exit code 0", "main benchmark: exit code 0", ""]
    assert out.index("G0 standard error") < out.index('"verdict"')
    assert SECRET in (bench.out / "sealed/attempt1/strategy/log.txt").read_text()               # both streams went there
    assert (bench.out / "sealed/attempt1").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("crash", ["s", "b"])
def test_a_crashing_child_leaks_nothing_and_opens_nothing(bench, capfd, crash):
    bench.ready().crash = crash
    capfd.readouterr()
    bench("run", expect=4)
    out, err = capfd.readouterr()
    assert SECRET not in out + err and "123456789" not in out + err and "Traceback" not in out + err
    assert "exit code 1" in out and "G0 standard" not in out
    assert not (bench.out / "sealed/attempt1/OPENED").exists() and not (bench.out / "verdict.json").exists()
    assert "123456789" in (bench.out / "sealed/attempt1" / {"s": "strategy", "b": "benchmark"}[crash] / "log.txt").read_text()
    assert [k[0] for k in bench.kinds()[-2:]] == ["start", "attempt"]                                 # the trial is counted


@pytest.mark.parametrize("crash", ["slate", "blate"])
def test_navs_of_a_child_that_failed_after_writing_them_are_not_read(bench, capfd, crash):
    bench.ready().crash = crash
    bench("run", expect=4)
    out = capfd.readouterr().out
    assert "exit code 7" in out and "G0" not in out and "g0" not in [k[0] for k in bench.kinds()]


def test_g0_failing_on_the_navs_prints_no_number_of_theirs(bench, capfd, monkeypatch):
    bench.ready().crash = "dates"
    bench("run", expect=4)
    assert "the two NAV series have different dates" in capfd.readouterr().out
    monkeypatch.setattr(runner.result, "standard_error", lambda d: (_ for _ in ()).throw(KeyError("0.1234")))
    bench.crash = ""
    bench("run", expect=4)
    out, err = capfd.readouterr()
    assert "KeyError" in out and "0.1234" not in out + err and "Traceback" not in out + err


def test_the_real_child_command_is_the_evaluator_on_the_finished_list(tmp_path, monkeypatch):
    """Variant C, top_k=None, the registered cash and slippage; every artifact goes to the sealed folder."""
    import baseline_protocol

    seen, day = {}, pd.Timestamp("2025-07-31")
    nav = pd.Series([1.0, 1.1], pd.to_datetime(["2025-08-01", "2025-08-04"]))

    def evaluate(path, **kw):
        seen.update(kw, path=path)
        kw["keep_results"][runner.report.VARIANT] = type("R", (), dict(nav=nav, trades=pd.DataFrame({"a": [1]}), corporate_action_audit=None))
        return {"universe_restrictions": {"predictions_without_execution_row": seen.get("lost", 0)}}
    monkeypatch.setattr(baseline_protocol, "evaluate", evaluate)
    names = tmp_path / "main_strategy.parquet"
    pd.DataFrame({"trade_date": [day], "symbol": ["000001.SZ"], "alpha_score": 0.0}).to_parquet(names)
    argv = runner.book_command(names, tmp_path, 2e8, 8.0, Path("panel.parquet"), pd.Timestamp("2025-08-29"))[2:]
    assert runner.main(argv) == 0
    assert (seen["top_k"], seen["variants"], seen["initial_cash"], seen["slippage_bps"]) == (None, ["C_flags_eligible_delay1"], 2e8, 8.0)
    assert (seen["start"], seen["end"], seen["panel_path"]) == ("2025-07-31", "2025-08-29", "panel.parquet")
    assert pd.read_parquet(tmp_path / "nav.parquet")["nav"].tolist() == [1.0, 1.1]
    seen["lost"] = 1
    with pytest.raises(RuntimeError, match="no row"):
        runner.main(argv)
    with pytest.raises(runner.rules.QuarantineViolation):
        runner.main([*argv[:-1], "2025-09-01"])
    assert runner.CASH == {"strategy": 2e8, "benchmark": 1e9} and runner.CASH["benchmark"] * 0.2 == runner.CASH["strategy"]


# -- the order -------------------------------------------------------------------

def test_a_full_trial_counts_once_and_records_everything(bench):
    bench.ready()("run")
    assert [k for k in bench.kinds() if k[0] not in ("gate2", "gate3", "gate4", "gate6")] == [
        ("start", "started", 1), ("attempt", "started", 0), ("g0", "PASS", 0), ("verdict", json.loads(
            (bench.out / "verdict.json").read_text())["verdict"], 0)]
    assert bench.ledger.recorded_count("slow_fundamentals_placebo") == 1
    out = json.loads((bench.out / "verdict.json").read_text())
    assert out["b"] == 0.1 and out["family_n"] == 78 and out["trust_class"].startswith("PLACEBO")
    assert [c[1:] for c in bench.calls] == [["200000000.0", "8.0"], ["1000000000.0", "8.0"]]
    bench("run", expect=3)                                                                    # never a second time
    assert len(bench.calls) == 2


def test_g0_stops_a_noisy_trial_for_good(bench, capfd):
    bench.ready().noise = 0.02
    bench("run", expect=3)
    out = capfd.readouterr().out
    assert runner.STOPPED in out and SECRET not in out and '"verdict"' not in out
    assert not (bench.out / "sealed/attempt1/OPENED").exists() and not (bench.out / "verdict.json").exists()
    assert set(json.loads((bench.out / "g0.json").read_text())) == {"standard_error_pp"}
    assert bench.kinds()[-1] == ("g0", runner.STOPPED, 0)
    bench.noise = 0.0004
    bench("run", expect=3)
    bench("secondary", expect=3)
    assert len(bench.calls) == 2


def test_the_limit_of_g0_is_inclusive(bench, monkeypatch):
    monkeypatch.setattr(runner.result, "standard_error", lambda d: 1.5)
    bench.ready()("run")
    assert ("g0", "PASS", 0) in bench.kinds()


@pytest.mark.parametrize("gates, verdict", [((2, 3, 4), "PASS"), ((2, 3, 6), "PASS"), ((2, 3, 4, 6), "BLOCKED")])
def test_no_trial_without_every_gate(bench, gates, verdict):
    bench.ready(gates, verdict)("run", expect=3)
    assert not bench.calls and "start" not in [k[0] for k in bench.kinds()]


def test_a_gate_that_failed_after_it_passed_stops_the_trial(bench):
    bench.ready()
    work = runner.Runner(type("A", (), dict(out=bench.out, placebo=3, ledger=bench.path, command="gate"))())
    work.log("gate3", {}, "BLOCKED")
    bench("run", expect=3)
    assert not bench.calls


def test_gates_belong_to_their_lists_and_end_with_the_trial(bench, monkeypatch):
    bench.ready()
    monkeypatch.setattr(runner.Runner, "config", "another configuration")
    bench("run", expect=3)
    monkeypatch.undo()


def test_changed_lists_are_refused(bench):
    bench.ready()
    f = bench.out / "lists/main_strategy.parquet"
    pd.read_parquet(f).iloc[1:].to_parquet(f, index=False)
    bench("run", expect=3)
    assert not bench.calls


# -- repeats ---------------------------------------------------------------------

def test_after_a_crash_an_unopened_unchanged_trial_may_go_on_without_a_new_count(bench):
    bench.ready().crash = "b"
    bench("run", expect=4)
    bench.crash = ""
    bench("run")
    assert [k for k in bench.kinds() if k[0] in ("start", "attempt")] == [
        ("start", "started", 1), ("attempt", "started", 0), ("attempt", "started", 0)]
    assert bench.ledger.recorded_count("slow_fundamentals_placebo") == 1
    assert (bench.out / "sealed/attempt2/OPENED").exists()


@pytest.mark.parametrize("change", ["opened", "removed", "configuration"])
def test_a_crashed_trial_is_not_repeated_when_opened_or_changed(bench, monkeypatch, change):
    bench.ready().crash = "b"
    bench("run", expect=4)
    bench.crash, folder = "", bench.out / "sealed/attempt1"
    if change == "opened":
        (folder / "OPENED").touch()
    elif change == "removed":
        folder.rename(folder.with_name("elsewhere"))
    else:                                                    # e.g. another input: new gates pass, the trial stays the old one
        real = runner.Runner.fingerprint.func
        monkeypatch.setattr(runner.Runner, "fingerprint", property(lambda self: {**real(self), "inputs": "new"}))
        work = runner.Runner(type("A", (), dict(out=bench.out, placebo=3, ledger=bench.path, command="gate"))())
        for n in (2, 3, 4, 6):
            work.log(f"gate{n}", {"b": 0.1}, "PASS")
    bench("run", expect=3)
    assert len(bench.calls) == 2


def test_a_stop_between_g0_and_the_verdict_resumes_without_a_simulation(bench, monkeypatch):
    bench.ready()
    with monkeypatch.context() as broken:
        broken.setattr(runner.result, "main_result", lambda *a: (_ for _ in ()).throw(MemoryError()))
        with pytest.raises(MemoryError):
            bench("run")
    bench("run")
    assert len(bench.calls) == 2 and bench.kinds()[-1][0] == "verdict"


def test_the_code_may_not_change_between_g0_and_the_verdict(bench, monkeypatch):
    bench.ready()
    with monkeypatch.context() as broken:
        broken.setattr(runner.result, "main_result", lambda *a: (_ for _ in ()).throw(MemoryError()))
        with pytest.raises(MemoryError):
            bench("run")
    real = runner.Runner.fingerprint.func
    monkeypatch.setattr(runner.Runner, "fingerprint", property(lambda self: {**real(self), "code": "new"}))
    bench("run", expect=3)
    assert "verdict" not in [k[0] for k in bench.kinds()]


def test_navs_changed_after_g0_are_refused(bench, monkeypatch):
    bench.ready()
    with monkeypatch.context() as broken:
        broken.setattr(runner.result, "main_result", lambda *a: (_ for _ in ()).throw(MemoryError()))
        with pytest.raises(MemoryError):
            bench("run")
    f = bench.out / "sealed/attempt1/strategy/nav.parquet"
    (pd.read_parquet(f) * 1.01).to_parquet(f)
    bench("run", expect=3)


def test_two_processes_cannot_run_the_trial_together(bench):
    bench.ready()
    work = runner.Runner(type("A", (), dict(out=bench.out, placebo=3, ledger=bench.path, command="run"))())
    with work.alone():
        bench("run", expect=3)
    assert not bench.calls


# -- registration ----------------------------------------------------------------

HASH = {"panel": "ab" * 32, "table": "cd" * 32}
TEXT = "**状态：REGISTERED**（2026-12-30）\n`" + "ab" * 8 + "`，`cdcdcdcd…cdcd`"


def test_the_text_must_be_registered_and_hold_every_hash():
    assert runner.unregistered(TEXT, HASH) == []
    assert len(runner.unregistered(TEXT.replace("REGISTERED", "DRAFT"), HASH)) == 1
    assert len(runner.unregistered("状态：REGISTERED，见 **状态：DRAFT** `" + "ab" * 32 + "`", {"panel": "ab" * 32})) == 1
    assert "table" in runner.unregistered(TEXT, {**HASH, "table": "ef" * 32})[0]
    assert runner.unregistered(TEXT, {"panel": "ab" * 5 + "0" * 54})                        # eight digits are not enough
    assert "file missing" in runner.unregistered(TEXT, {"panel": ""})[0]


@pytest.fixture
def real(bench, tmp_path, monkeypatch):
    """Real mode with a scratch ledger, a stand-in panel, and a text of its own."""
    monkeypatch.delenv("QUANTAGENT_HOME")
    monkeypatch.setattr(runner, "TrialLedger", lambda path=None: TrialLedger(bench.path))
    monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
    monkeypatch.setattr(runner.Runner, "items", lambda self, m, restated=False: R.placebo_items(m, 3 + restated))
    monkeypatch.setattr(runner.Runner, "loss_makers", lambda self: np.zeros(data.market().cap.shape, bool))
    monkeypatch.setattr(runner.Runner, "early_gap", lambda self: "not read")
    git = runner.subprocess.run
    monkeypatch.setattr(runner.subprocess, "run", lambda c, **k: type("D", (), {"stdout": bench.dirty})() if c[0] == "git" else git(c, **k))
    bench.dirty = ""

    def call(*command, expect):
        try:
            code = runner.main([*command, "--out", str(bench.out)])
        except SystemExit as stop:
            code = stop.code
        assert code == expect
    call("lists", expect=0)
    work = runner.Runner(type("A", (), dict(out=bench.out, placebo=None, ledger=None, command="gate"))())
    for n in range(1, 7):
        work.log(f"gate{n}", {"b": 0.1}, "PASS")
    bench.call, bench.digest = call, runner.hash_file(tmp_path / "child.py")
    return bench


@pytest.mark.parametrize("status, stamp, dirty, code", [
    ("DRAFT", True, "", 3), ("REGISTERED", False, "", 3), ("REGISTERED", True, " M src/x.py", 3), ("REGISTERED", True, "", 0)])
def test_real_scores_meet_returns_only_when_registered(real, status, stamp, dirty, code, capfd):
    runner.DOC.write_text(f"**状态：{status}**\n`{real.digest if stamp else 'ab' * 32}`")
    real.dirty = dirty
    real.call("run", expect=code)
    assert bool(real.calls) is (code == 0)                   # no child was started otherwise
    assert ("start" in [k[0] for k in real.kinds()]) is (code == 0)
    if code:
        real.call("gate", "4", expect=3)
        real.call("gate", "6", expect=3)
        assert capfd.readouterr().out.count("does not allow this") == 3


def test_the_text_may_not_change_between_the_attempts(real):
    runner.DOC.write_text(f"**状态：REGISTERED**\n`{real.digest}`")
    real.crash = "b"
    real.call("run", expect=4)
    runner.DOC.write_text(f"**状态：REGISTERED**\n`{real.digest}` another limit")
    real.crash = ""
    real.call("run", expect=3)
    assert len(real.calls) == 2


def test_placebo_scores_stay_out_of_the_real_ledger_and_real_ones_in_it(tmp_path, monkeypatch):
    for more in ([], ["--ledger", str(runner.default_trial_ledger_path())]):
        with pytest.raises(runner.Refused):
            runner.main(["run", "--out", str(tmp_path), "--placebo", "1", *more])
    with pytest.raises(runner.Refused):                      # QUANTAGENT_HOME is set by the test suite
        runner.main(["run", "--out", str(tmp_path)])
    monkeypatch.delenv("QUANTAGENT_HOME")
    with pytest.raises(runner.Refused):
        runner.main(["run", "--out", str(tmp_path), "--ledger", str(tmp_path / "other.jsonl")])


# -- gates and section 9 ---------------------------------------------------------

def test_gates_run_in_order_and_a_failure_is_recorded(bench, monkeypatch):
    bench("lists")
    bench("gate", "3", expect=3)                             # gate 2 first
    bench("gate", "1", expect=3)                             # reads real statements
    assert bench.kinds() == []
    monkeypatch.setattr(runner.Runner, "gate2", lambda self: {"passed": False, "x": 1})
    bench("gate", "2", expect=3)
    monkeypatch.setattr(runner.Runner, "gate2", lambda self: {"passed": True, "x": 2})
    bench("gate", "2")
    assert bench.kinds() == [("gate2", "BLOCKED", 0), ("gate2", "PASS", 0)]
    monkeypatch.setattr(runner.Runner, "gate3", lambda self: {"passed": True})
    bench("gate", "3")
    bench.ledger.begin_run("slow_fundamentals_placebo", run_id="FUND_C33", command="x", git_hash="x", config_hash="x", window={}, planned_trials=1)
    bench("gate", "3", expect=3)                             # not after the trial has begun


def test_gate_4_hands_the_final_list_to_the_audited_script(bench, tmp_path, monkeypatch):
    """The mask is every selectable scored name of all signals; another script, mask or a lost name does not pass."""
    script = tmp_path / "power/rev1/placebo_gate4.py"
    script.parent.mkdir(parents=True)
    script.write_text('''
import hashlib, json, os, sys, pandas as pd
mask, jobs, out = sys.argv[1:]
f = pd.read_parquet(mask)
os.makedirs(out)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
verdict = os.environ["VERDICT"]
json.dump({"gate4": verdict, "b": 0.05, "signals": f.trade_date.nunique(), "rows": len(f), "mask_sha256": sha(mask),
           "script_sha256": sha(__file__), "not_in_power_study": int(os.environ["LOST"])}, open(out + "/gate4.json", "w"))
sys.exit(0 if verdict == "PASS" else 3)
''')
    monkeypatch.setattr(runner, "POWER", tmp_path / "power")
    monkeypatch.setattr(runner.Runner, "inputs", lambda self: {"placebo_gate4.py": script})
    bench.ready((2, 3))
    for verdict, lost, ok in (("PASS", "0", True), ("BLOCKED", "0", False), ("PASS", "1", False)):
        monkeypatch.setenv("VERDICT", verdict)
        monkeypatch.setenv("LOST", lost)
        bench("gate", "4", expect=0 if ok else 3)
    metrics = [r for r in bench.ledger.read() if ":gate4" in r["trial_id"]][0]["metrics"]
    main = pd.read_parquet(bench.out / "lists/main_benchmark.parquet")
    assert metrics["signals"] == len(data.market().signals) and metrics["rows"] == len(main) and metrics["b"] == 0.05
    script.write_text("raise SystemExit(1)")                                                  # refuses, or crashes: not a pass
    for n in (2, 3):
        runner.Runner(type("A", (), dict(out=bench.out, placebo=3, ledger=bench.path, command="gate"))()).log(f"gate{n}", {}, "PASS")
    bench("gate", "4", expect=3)


def test_gate_5_prepares_the_list_and_then_reads_it_back(real, tmp_path, monkeypatch, capfd):
    from tests.research.test_fund_c33_gates import statements

    f, m = statements(), data.market()
    panel = signal_panel(R.panel_keys(m), f, f)
    monkeypatch.setattr(runner, "FUND", tmp_path)
    f.to_parquet(tmp_path / "first_reported_values.parquet")
    for k in ("income", "balance"):
        f.to_parquet(tmp_path / f"vendor_{k}_latest_vintage.parquet")
    monkeypatch.setattr(runner.Runner, "panel", panel)
    items = R.on_grid(m, panel, R.ITEMS)
    monkeypatch.setattr(runner.Runner, "main_items", items)
    monkeypatch.setattr(runner.Runner, "books", R.build_books(m, items))
    attempts = len(real.kinds())
    real.call("gate", "5", expect=2)
    assert "to compare with their filings" in capfd.readouterr().out and len(real.kinds()) == attempts
    todo = pd.read_csv(real.out / "gate5/to_check.csv")
    todo.assign(filing_value=todo["value"]).to_csv(real.out / "gate5/checked.csv", index=False)
    real.call("gate", "5", expect=0)
    todo.assign(filing_value=todo["value"] / 1e4).to_csv(real.out / "gate5/checked.csv", index=False)
    real.call("gate", "5", expect=3)
    assert [k[1] for k in real.kinds()[-2:]] == ["PASS", "BLOCKED"]


def test_section_9_records_thirteen_runs_and_leaves_the_verdict_alone(bench, monkeypatch):
    bench.ready()
    bench("secondary", expect=3)                             # not before the verdict
    bench("run")
    before, verdict = bench.ledger.read(), (bench.out / "verdict.json").read_text()
    monkeypatch.setattr(runner.Runner, "describe", lambda self, main: {"x": 1})
    bench("secondary")
    rows = bench.ledger.read()
    assert rows[:len(before)] == before and (bench.out / "verdict.json").read_text() == verdict
    new = [r["trial_id"].split("#")[0].split("secondary.")[1] for r in rows[len(before):]]
    assert new == [*runner.SECONDARY, "descriptions"] and len(runner.SECONDARY) == 13
    assert all(r["trials"] == 0 and r["verdict"] == "DESCRIPTIVE" for r in rows[len(before):])
    assert bench.ledger.recorded_count("slow_fundamentals_placebo") == 1
    assert len(bench.calls) == 24                            # 2 + 11 x 2, section 10
    assert [c for c in bench.calls if c[2] == "15.0"] == [["main_strategy.parquet", "200000000.0", "15.0"],
                                                          ["main_benchmark.parquet", "1000000000.0", "15.0"]]
    bench("secondary")
    assert len(bench.calls) == 24 and bench.ledger.read() == rows


def test_a_failed_secondary_run_is_named_and_can_be_repeated(bench, capfd, monkeypatch):
    bench.ready()("run")
    monkeypatch.setattr(runner.Runner, "describe", lambda self, main: {"x": 1})
    bench.crash = "b"
    bench("secondary", expect=4)
    assert json.loads((bench.out / "secondary.json").read_text())["not_computed"] == [*runner.LISTS, "slippage_15bps"]
    bench.crash = ""
    bench("secondary")
    assert json.loads((bench.out / "secondary.json").read_text())["not_computed"] == []


def test_the_lists_of_the_secondary_runs(bench):
    bench("lists")
    m = data.market()
    read = lambda name, which="strategy": pd.read_parquet(bench.out / f"lists/{name}_{which}.parquet")  # noqa: E731
    main, late = read("main"), read("one_day_later")
    assert (late["symbol"] == main["symbol"]).all()
    moved = dict(zip(m.signals, m.executions))
    last = m.signals[-1]
    assert all(b == (a if a == last else moved[a]) for a, b in zip(main["trade_date"], late["trade_date"]))
    assert late["trade_date"].max() == pd.Timestamp("2025-08-28")                             # nothing executes in September
    assert read("shenzhen", "benchmark")["symbol"].str.endswith(".SZ").all()
    assert len(read("no_loss_makers", "benchmark")) < len(read("main", "benchmark"))
    assert read("one_size_group", "benchmark").equals(read("main", "benchmark"))
    assert (main["alpha_score"] == 0).all()                                                   # the list carries no score
    bench("lists", expect=3)
