"""FUND_C33 section 5: the order of the trial, the seal, G0, stops and fixes, and what refuses to run. Gate 6 runs this file."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from quantagent.research.trial_ledger import TrialLedger
from tests.research import fund_c33_data as data
from tests.research.fund_c33_bench import PLACEBO, SECRET, bench, real, runner  # noqa: F401

TRIAL = ("start", "attempt", "g0", "verdict", "fix")


def raising(error):
    def stop(*a, **k):
        raise error
    return stop


# -- the seal --------------------------------------------------------------------

def test_nothing_is_shown_before_everything_is_in_the_ledger(bench, capfd, monkeypatch):
    bench.ready()
    capfd.readouterr()
    write, shown = TrialLedger.record_trials, []

    def record(self, rows):
        shown.append("".join(capfd.readouterr()))
        return write(self, rows)
    monkeypatch.setattr(TrialLedger, "record_trials", record)
    bench("run")
    out, err = capfd.readouterr()
    assert len(shown) == 3 and "".join(shown) == "attempt, strategy: exit code 0\nattempt, benchmark: exit code 0\n"
    assert out.startswith('{\n "g0": "PASS"') and '"verdict"' in out and SECRET not in out + err and err == ""
    folder = bench.out / "sealed/attempt1"
    assert (folder / "strategy/log.txt").read_text().count(SECRET) == 2                          # both streams went there
    assert folder.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("crash, code", [("s", 1), ("b", 1), ("slate", 7), ("blate", 7)])
def test_a_failing_child_shows_nothing(bench, capfd, crash, code):
    """Before its NAV is written, or after: the exit code is all that comes out, and G0 is not computed."""
    bench.ready().crash = crash
    capfd.readouterr()
    bench("run", expect=4)
    out, err = capfd.readouterr()
    assert f"exit code {code}" in out and "No number was shown" in out and len(out.splitlines()) == (2 if crash[0] == "s" else 3)
    assert SECRET not in out + err and "123456789" not in out + err and "Traceback" not in out + err
    assert not (bench.out / "sealed/attempt1/parent.log").exists() and bench.kinds(*TRIAL) == [("start", "started", 1), ("attempt", "started", 0)]


@pytest.mark.parametrize("where", ["dates", "standard_error", "main_result", "describe_returns"])
def test_an_error_of_the_parent_shows_only_the_step(bench, capfd, monkeypatch, where):
    bench.ready()
    if where == "dates":
        bench.crash = "dates"
    else:
        monkeypatch.setattr(runner.result, where, lambda *a: (print("0.1234"), print("0.1234", file=sys.stderr), {}["0.1234"]))
    capfd.readouterr()
    bench("run", expect=4)
    out, err = capfd.readouterr()
    assert "stopped in: G0 and the verdict" in out and "0.1234" not in out + err and "Traceback" not in out + err
    assert "Traceback" in (bench.out / "sealed/attempt1/parent.log").read_text()
    place = (bench.out / "places/sealed_attempt1_parent.txt").read_text()                         # enough for a diagnosis, and no number
    assert "in judge" in place and place.endswith({"dates": "NavError\n"}.get(where, "KeyError\n")) and "'0.1234'" not in place.replace('{}["0.1234"]', "")
    assert not bench.kinds("g0", "verdict") and not list(bench.out.glob("*.json"))


# -- pricing needs an entry --------------------------------------------------------

@pytest.fixture
def evaluator(monkeypatch):
    """The canonical evaluator, replaced by a recorder."""
    import baseline_protocol

    seen, nav = [], pd.Series([1.0, 1.1], pd.to_datetime(["2025-08-01", "2025-08-04"]))

    def evaluate(path, **kw):
        seen.append({**kw, "path": path})
        kw["keep_results"][runner.report.VARIANT] = SimpleNamespace(nav=nav, trades=pd.DataFrame({"a": [1]}), corporate_action_audit=None)
        return {"universe_restrictions": {"predictions_without_execution_row": int(evaluate.lost)}}
    evaluate.lost = False
    monkeypatch.setattr(baseline_protocol, "evaluate", evaluate)
    console = {stream: os.dup(stream) for stream in (1, 2)}
    yield seen, evaluate
    for stream, saved in console.items():                    # a book turns both streams of its process to its log
        os.dup2(saved, stream)
        os.close(saved)


def order(bench, folder, **change):
    work = bench.work("run")
    names = {w: work.names_file("main", w) for w in runner.CASH}
    return ("attempt", {"folder": str(folder), "names": names, "sha256": {k: runner.hash_file(p) for k, p in names.items()}, "slippage_bps": 8.0,
                        "panel": "gold/panel.parquet", "end": "2025-08-29", **change}, "started")


def test_the_child_prices_exactly_what_the_ledger_entry_names(bench, evaluator):
    seen, evaluate = evaluator
    bench.ready()
    folder = bench.out / "sealed/attempt1"
    bench.work("run").log(order(bench, folder))
    for which, cash in (("strategy", 2e8), ("benchmark", 1e9)):
        bench("book", "--folder", str(folder), "--which", which)
        k = seen[-1]
        assert (k["top_k"], k["variants"], k["initial_cash"], k["slippage_bps"]) == (None, ["C_flags_eligible_delay1"], cash, 8.0)
        assert (k["start"], k["end"], k["panel_path"]) == ("2024-09-30", "2025-08-29", str(runner.DATA / "gold/panel.parquet"))
        assert k["path"].endswith(f"main_{which}.parquet") and (folder / which / "nav.parquet").exists()
    bench("book", "--folder", str(folder), "--which", "benchmark", expect=4)                      # once
    evaluate.lost = True
    bench.work("run").log(order(bench, folder / "x"))
    with pytest.raises(RuntimeError, match="no row"):
        bench("book", "--folder", str(folder / "x"), "--which", "strategy")
    place = (bench.out / "places/sealed_attempt1_x_strategy.txt").read_text()                     # outside the sealed folder
    assert "in book" in place and place.endswith("RuntimeError\n")
    bench.work("run").log(order(bench, folder / "y", end="2025-09-01"))
    with pytest.raises(runner.rules.QuarantineViolation):
        bench("book", "--folder", str(folder / "y"), "--which", "strategy")


BY_HAND = """
import sys
from pathlib import Path
import pytest
from tests.research.fund_c33_bench import SECRET, Bench, runner
import baseline_protocol

def evaluate(path, **how):
    print(SECRET, flush=True)
    print(SECRET, file=sys.stderr)
    raise RuntimeError(SECRET)

baseline_protocol.evaluate = evaluate
runner.main(Bench(Path(sys.argv[1]), pytest.MonkeyPatch()).argv("book", "--folder", sys.argv[2], "--which", "strategy"))
"""


def test_a_book_started_by_hand_shows_nothing_either(bench):
    """After a failed child its command can be typed again; the evaluator prints the yearly return."""
    bench.ready()
    folder = bench.out / "sealed/attempt1"
    bench.work("run").log(order(bench, folder))
    (folder / "strategy").mkdir(parents=True)
    (folder / "strategy/log.txt").write_text("of the failed child\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(runner.REPO / "src"), str(runner.REPO)])}
    done = subprocess.run([sys.executable, "-c", BY_HAND, str(bench.tmp), str(folder)], cwd=runner.REPO, env=env, capture_output=True, text=True)
    assert done.returncode == 1 and done.stdout == "" and SECRET not in done.stderr and "Traceback" not in done.stderr, done.stderr
    log = (folder / "strategy/log.txt").read_text()
    assert log.startswith("of the failed child\n") and log.count(SECRET) == 3 and "RuntimeError" in log


@pytest.mark.parametrize("lack", ["entry", "folder", "fingerprint", "list"])
def test_no_pricing_without_a_ledger_entry(bench, evaluator, monkeypatch, lack, capfd):
    bench.ready()
    folder = bench.out / "sealed/attempt1"
    if lack != "entry":
        bench.work("run").log(order(bench, folder / "other" if lack == "folder" else folder))
    if lack == "fingerprint":
        monkeypatch.setattr(runner.Runner, "config", "of other code")
    if lack == "list":
        f = bench.out / "lists/main_strategy.parquet"
        pd.read_parquet(f).iloc[1:].to_parquet(f)
        monkeypatch.setattr(runner.Runner, "config", bench.ledger.read()[-1]["config_hash"])
    bench("book", "--folder", str(folder), "--which", "strategy", expect=4)
    assert not evaluator[0] and "NOT AUTHORISED" in capfd.readouterr().out


def test_a_real_book_also_needs_the_registration(real, evaluator):
    real("lists")
    folder = real.out / "sealed/attempt1"
    real.work("run").log(order(real, folder))
    real.write_text(status="DRAFT")
    real("book", "--folder", str(folder), "--which", "strategy", expect=3)
    assert not evaluator[0]
    real.write_text(status="REGISTERED")
    real("book", "--folder", str(folder), "--which", "strategy")


@pytest.mark.parametrize("failing", [1, 2, 3])
def test_a_ledger_that_cannot_be_written_stops_before_pricing_and_allows_a_retry(bench, monkeypatch, failing, capfd):
    """1: the plan, 2: the reservation and 3: the attempt, whose folder exists by then."""
    bench.ready()
    write, count = runner.TrialLedger._append_locked, [0]

    def full(self, rows):
        count[0] += 1
        if count[0] == failing:
            raise runner.TrialLedgerWriteUnavailable("no space left")
        return write(self, rows)
    with monkeypatch.context() as disk:
        disk.setattr(runner.TrialLedger, "_append_locked", full)
        bench("run", expect=4)
    assert not bench.calls and "may be repeated" in capfd.readouterr().out
    bench("run")
    assert len(bench.calls) == 2 and bench.ledger.recorded_count(PLACEBO) == 1 and len(bench.kinds("attempt")) == 1


def test_a_result_that_cannot_be_recorded_is_not_shown(bench, monkeypatch, capfd):
    bench.ready()
    write = runner.TrialLedger.record_trials
    with monkeypatch.context() as disk:
        disk.setattr(runner.TrialLedger, "record_trials", lambda self, rows: raising(runner.TrialLedgerWriteUnavailable("full"))()
                     if ":g0" in rows[0].trial_id else write(self, rows))
        bench("run", expect=4)
    assert "standard_error" not in capfd.readouterr().out and not (bench.out / "g0.json").exists()
    bench("run")
    assert len(bench.kinds("attempt")) == 2 and len(bench.kinds("verdict")) == 1


# -- the order -------------------------------------------------------------------

def test_a_full_trial_counts_once_and_records_everything(bench):
    bench.ready(b=9.9).ready((4,))("run")                    # gate 4 was repeated: its last answer counts
    out = json.loads((bench.out / "verdict.json").read_text())
    assert bench.kinds(*TRIAL) == [("start", "started", 1), ("attempt", "started", 0), ("g0", "PASS", 0), ("verdict", out["verdict"], 0)]
    assert bench.ledger.recorded_count(PLACEBO) == 1
    assert out["b"] == 0.1 and out["family_n"] == 78 and out["trust_class"].startswith("PLACEBO")
    assert [c[1:] for c in bench.calls] == [["200000000.0", "8.0"], ["1000000000.0", "8.0"]]
    bench("run", expect=3)                                   # never a second time
    assert len(bench.calls) == 2


def test_g0_stops_a_noisy_trial_for_good(bench, capfd):
    bench.ready().noise = 0.02
    capfd.readouterr()
    bench("run", expect=3)
    out = capfd.readouterr().out
    assert runner.STOPPED in out and SECRET not in out and '"verdict"' not in out and '"estimate"' not in out
    assert not (bench.out / "verdict.json").exists() and bench.kinds()[-1] == ("g0", runner.STOPPED, 0)
    bench.noise = 0.0004
    bench("run", expect=3)
    bench("run", "--continue-after-fix", "abcdef1", expect=3)
    bench("secondary", expect=3)
    assert len(bench.calls) == 2


@pytest.mark.parametrize("error, code", [(1.5, 0), (1.5001, 3)])
def test_the_limit_of_g0_is_one_and_a_half_points(bench, monkeypatch, error, code):
    monkeypatch.setattr(runner.result, "standard_error", lambda d: error)
    bench.ready()("run", expect=code)
    assert bench.kinds("g0")[0][1] == ("PASS" if code == 0 else runner.STOPPED)


@pytest.mark.parametrize("gates, verdict", [((2, 3, 4), "PASS"), ((2, 3, 6), "PASS"), ((2, 3, 4, 6), "BLOCKED")])
def test_no_trial_without_every_gate(bench, gates, verdict):
    bench.ready(gates, verdict)("run", expect=3)
    assert not bench.calls and not bench.kinds("start")


def test_a_gate_that_failed_after_it_passed_stops_the_trial(bench):
    bench.ready().ready((3,), "BLOCKED")("run", expect=3)
    assert not bench.calls


def test_gates_count_only_for_their_own_fingerprint(bench, monkeypatch):
    bench.ready()
    monkeypatch.setattr(runner.Runner, "built_from", {"code": "another"})
    bench("run", expect=3)
    assert not bench.calls


def test_changed_lists_are_refused(bench):
    bench.ready()
    f = bench.out / "lists/main_strategy.parquet"
    pd.read_parquet(f).iloc[1:].to_parquet(f, index=False)
    bench("run", expect=3)
    assert not bench.calls


def test_the_fingerprint_covers_code_tests_libraries_inputs_and_lists(bench, tmp_path, monkeypatch):
    """Each file of a small checkout is changed in turn; every change gives another fingerprint."""
    work, repo = bench.work(), tmp_path / "repo"
    files = ["src/quantagent/a.py", "src/quantagent/b/c.py", "scripts/fund_c33.py", "scripts/baseline_protocol.py",
             "tests/research/test_fund_c33_runner.py", "tests/research/fund_c33_data.py"]
    for f in files:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("x = 1\n")
    monkeypatch.setattr(runner, "REPO", repo)

    def now():
        work.__dict__.pop("built_from", None)
        return runner.config_hash(work.built_from)
    seen = {now()}
    for f in files:
        (repo / f).write_text("x = 2\n")
        seen.add(now())
    bench.script.write_text("another input")
    seen.add(now())
    for library in ("numpy", "pandas", "scipy", "pyarrow"):
        monkeypatch.setattr(runner, "version", lambda n, changed=library: "0" if n == changed else "1")
        seen.add(now())
    monkeypatch.setattr(runner.platform, "python_version", lambda: "4.0")
    seen.add(now())
    assert len(seen) == 1 + len(files) + 1 + 4 + 1


def test_code_from_another_checkout_is_refused(bench, monkeypatch, tmp_path):
    bench("lists")
    monkeypatch.setitem(sys.modules, "quantagent.elsewhere", SimpleNamespace(__file__=str(tmp_path / "src/quantagent/elsewhere.py")))
    bench("run", expect=3)
    monkeypatch.setitem(sys.modules, "quantagent.elsewhere", SimpleNamespace(__file__=str(runner.REPO / "src/quantagent/x.py")))
    assert runner.foreign_modules() == []
    monkeypatch.setitem(sys.modules, "services", SimpleNamespace(__file__=None, __path__=[str(tmp_path)]))
    assert len(runner.foreign_modules()) == 1
    with pytest.raises(SystemExit):
        bench.work("run")


def test_a_folder_that_holds_something_is_never_priced_into(bench):
    left = bench.ready().out / "sealed/attempt1/left"
    left.parent.mkdir(parents=True)
    left.write_text("")
    bench("run", expect=3)
    assert not bench.calls and not bench.kinds("attempt")


# -- repeats and fixes -------------------------------------------------------------

def test_after_a_crash_an_unchanged_trial_starts_again_without_a_new_count(bench):
    bench.ready().crash = "b"
    bench("run", expect=4)
    bench.crash = ""
    bench("run")
    assert bench.kinds("start", "attempt") == [("start", "started", 1), ("attempt", "started", 0), ("attempt", "started", 0)]
    assert bench.ledger.recorded_count(PLACEBO) == 1 and len(bench.calls) == 4


@pytest.mark.parametrize("change", ["removed", "configuration"])
def test_a_crashed_trial_is_not_repeated_when_changed(bench, monkeypatch, change):
    bench.ready().crash = "b"
    bench("run", expect=4)
    bench.crash, folder = "", bench.out / "sealed/attempt1"
    if change == "removed":
        folder.rename(folder.with_name("elsewhere"))
    else:
        bench.script.write_text(bench.script.read_text() + "\n")
        bench.ready()                                        # new gates pass with the new input, the trial stays the old one
    bench("run", expect=3)
    assert len(bench.calls) == 2


def test_two_processes_cannot_work_on_the_trial_together(bench):
    bench.ready()
    with bench.work().alone():
        for command in (("run",), ("gate", "2"), ("secondary",)):
            bench(*command, expect=3)
    assert not bench.calls and [k[0] for k in bench.kinds()] == ["gate2", "gate3", "gate4", "gate6"]


@pytest.fixture
def broken(real, monkeypatch):
    """A registered trial that stopped in a child; ``fixed(commit)`` changes the code and writes the row of section 12."""
    real.ready().crash = "s"
    real("run", expect=4)
    real.crash = ""
    made = runner.Runner.built_from.func
    monkeypatch.setattr(runner.Runner, "seal_tests", staticmethod(lambda: SimpleNamespace(returncode=real.seal)))
    real.seal, real.git, git = 0, True, runner.subprocess.run
    monkeypatch.setattr(runner.subprocess, "run", lambda c, **k: SimpleNamespace(returncode=0 if real.git else 1)
                        if c[:2] in (["git", "merge-base"], ["git", "diff"]) else git(c, **k))

    def fixed(commit, row="| {} | child | one line | YES | APPROVE | APPROVE |"):
        monkeypatch.setattr(runner.Runner, "built_from", property(lambda self: {**made(self), "code": commit}))
        real.write_text(fixes=real.text["fixes"] + row.format(commit) + "\n")
    real.fixed = fixed
    return real


def test_a_fix_goes_on_with_the_same_trial(broken):
    first = broken.ledger.read(broken.family)[-1]["config_hash"]
    broken.fixed("abcdef1")
    broken("run", expect=3)                                  # changed code without the word
    broken("run", "--continue-after-fix", "abcdef1234")
    assert broken.kinds(*TRIAL)[:4] == [("start", "started", 1), ("attempt", "started", 0), ("fix", "CONTINUED", 0), ("attempt", "started", 0)]
    fix = [r for r in broken.ledger.read(broken.family) if ":fix" in r["trial_id"]][0]
    assert fix["metrics"]["old"] == first != fix["metrics"]["new"] == fix["config_hash"]
    assert broken.ledger.family_count(broken.family) == 78 and len(broken.calls) == 1 + 2
    assert json.loads((broken.out / "verdict.json").read_text())["b"] == 0.1                       # of the gates before the start
    broken("run", "--continue-after-fix", "abcdef1234", expect=3)                                   # numbers were shown


@pytest.mark.parametrize("wrong", ["undocumented", "one approval", "opened", "says nothing of the seal", "not committed", "inputs", "rules", "lists", "seal tests"])
def test_what_is_not_a_fix(broken, monkeypatch, wrong):
    row = {"undocumented": "| 9999999 | child | one line | YES | APPROVE | APPROVE |", "one approval": "| {} | child | one line | YES | APPROVE | REJECT |",
           "opened": "| {} | child | one line | NO | APPROVE | APPROVE |", "says nothing of the seal": "| {} | child | one line | APPROVE | APPROVE |"}
    broken.fixed("abcdef1", **({"row": row[wrong]} if wrong in row else {}))
    if wrong == "not committed":
        broken.git = False
    elif wrong == "inputs":
        broken.script.write_text(broken.script.read_text() + "\n")
        broken.write_text()
    elif wrong == "rules":
        broken.write_text(rules=broken.text["rules"].replace("rule 5", "rule five"))
    elif wrong == "lists":
        monkeypatch.setattr(runner.Runner, "items", lambda self, m, restated=False: runner.rules.placebo_items(m, 4 + restated))
    elif wrong == "seal tests":
        broken.seal = 1
    broken("run", "--continue-after-fix", "abcdef1", expect=3)
    assert len(broken.calls) == 1 and not broken.kinds("fix")


def test_the_third_defect_ends_the_trial(broken):
    broken.crash = "s"
    for commit in ("aaaaaa1", "bbbbbb2"):
        broken.fixed(commit)
        broken("run", "--continue-after-fix", commit, expect=4)
    broken.crash = ""
    broken.fixed("ccccccc")
    broken("run", "--continue-after-fix", "ccccccd", expect=3)                                      # a typing error ends nothing
    assert not broken.kinds("verdict")
    broken("run", "--continue-after-fix", "ccccccc", expect=3)
    assert broken.kinds("verdict") == [("verdict", "BLOCKED", 0)] and len(broken.calls) == 3
    broken("run", expect=3)
    broken("secondary", expect=3)


def test_who_opened_a_sealed_file_ends_the_trial(broken):
    broken("opened")
    assert broken.kinds("opened", "verdict") == [("opened", "RECORDED", 0), ("verdict", "BLOCKED", 0)]
    broken("run", expect=3)                                  # neither the unchanged repeat
    broken.fixed("abcdef1")
    broken("run", "--continue-after-fix", "abcdef1", expect=3)                                     # nor a fix
    broken("secondary", expect=3)
    assert len(broken.calls) == 1


def test_opening_after_the_result_is_recorded_and_changes_nothing(bench):
    bench("lists")
    bench("opened", expect=3)                                # nothing is sealed yet
    bench.ready()("run")
    bench("opened")
    assert bench.kinds("verdict", "opened")[-1] == ("opened", "RECORDED", 0) and len(bench.kinds("verdict")) == 1


def test_a_fix_before_the_start_is_not_one(real, monkeypatch):
    real.ready()("run", "--continue-after-fix", "abcdef1", expect=3)
    assert not real.kinds("fix", "start")


def test_the_rules_may_not_change_between_the_attempts(broken):
    broken.write_text(rules=broken.text["rules"].replace("rule 8", "rule eight"))
    broken("run", expect=3)
    broken.write_text(rules=broken.text["rules"].replace("rule eight", "rule 8"))
    broken("run")


# -- registration ----------------------------------------------------------------

@pytest.mark.parametrize("change, dirty", [
    ({"status": "DRAFT"}, ""), ({}, " M src/x.py"), ({"inputs": ""}, ""), ({"inputs": "| panel | " + "ab" * 32 + " |"}, ""),
    ({"inputs": "| another | {} |"}, ""), ({"inputs": "| panel | {} |\n| panel | {} |"}, ""),
    ({"inputs": "| panel | {} |\n| panel (do not use) | {} |"}, ""), ({"inputs": "panel {}"}, "")])
def test_real_scores_meet_returns_only_when_registered(real, change, dirty, capfd):
    real.ready()
    digest = runner.hash_file(real.script)
    real.write_text(**{k: v.replace("{}", digest) for k, v in change.items()})
    real.dirty = dirty
    for command in (("run",), ("gate", "4"), ("gate", "6")):
        real(*command, expect=3)
    assert not real.calls and not real.kinds("start") and capfd.readouterr().out.count("does not allow this") == 3
    real.dirty = ""
    real.text.pop("inputs", None)
    real.write_text(status="REGISTERED")
    real("run")
    assert len(real.calls) == 2


def test_two_hashes_in_each_others_place_are_refused():
    text = "**状态：REGISTERED**\n## 11. x\n| a | " + "aa" * 32 + " |\n| b | " + "bb" * 32 + " |\n"
    assert runner.unregistered(text, {"a": "aa" * 32, "b": "bb" * 32}) == []
    assert len(runner.unregistered(text, {"a": "bb" * 32, "b": "aa" * 32})) == 2
    assert "file missing" in runner.unregistered(text, {"a": "", "b": "bb" * 32})[0]


@pytest.mark.parametrize("change", [{"entries": 2}, {"last": "ab" * 32}, {"entries": "待填"}, {"ledger": "runtime/state/x.jsonl"}])
def test_the_ledger_must_be_the_one_of_the_registration(real, change):
    real.ready()
    text = runner.DOC.read_text()
    last = real.ledger.read()[0]["record_hash"]
    old = {"entries": "| entries | 1 |", "last": f"| last hash | {last} |", "ledger": f"| path | {real.path} |"}
    for key, value in change.items():
        text = text.replace(old[key], old[key].rsplit("|", 2)[0] + f"| {value} |")
    runner.DOC.write_text(text)
    real("run", expect=3)
    assert not real.calls


def test_another_checkout_uses_the_same_ledger(real, tmp_path, monkeypatch):
    real.ready()("run")
    monkeypatch.setattr("quantagent.research.trial_ledger._REPO_ROOT", tmp_path / "clone")
    real.out = tmp_path / "another"
    real("run", expect=3)
    assert len(real.calls) == 2


def test_placebo_scores_stay_out_of_the_real_ledger_and_real_ones_in_it(tmp_path, monkeypatch):
    pinned = runner.ledger_path(runner.DOC.read_text())
    assert str(pinned) == "/home/shanhefu/QuantAgent/runtime/state/trial_ledger.jsonl"
    for more in ([], ["--ledger", str(pinned)]):
        with pytest.raises(runner.Refused):
            runner.main(["run", "--out", str(tmp_path), "--placebo", "1", *more])
    with pytest.raises(runner.Refused):                      # QUANTAGENT_HOME is set by the test suite
        runner.main(["run", "--out", str(tmp_path)])
    monkeypatch.delenv("QUANTAGENT_HOME")
    with pytest.raises(runner.Refused):
        runner.main(["run", "--out", str(tmp_path), "--ledger", str(tmp_path / "other.jsonl")])


# -- section 9 -------------------------------------------------------------------

def test_section_9_records_thirteen_runs_and_leaves_the_verdict_alone(bench, monkeypatch):
    bench.ready()
    bench("secondary", expect=3)                             # not before the verdict
    bench("run")
    before, verdict = bench.ledger.read(), (bench.out / "verdict.json").read_text()
    monkeypatch.setattr(runner.Runner, "describe", lambda self, main: {"x": 1})
    bench("secondary")
    rows = bench.ledger.read()
    assert rows[:len(before)] == before and (bench.out / "verdict.json").read_text() == verdict
    new = [r["trial_id"].split("#")[0].split("secondary.")[1] for r in rows[len(before):] if ":secondary." in r["trial_id"]]
    assert new == [*runner.SECONDARY, "descriptions"] and len(runner.SECONDARY) == 13
    assert all(r["trials"] == 0 for r in rows[len(before):]) and bench.ledger.recorded_count(PLACEBO) == 1
    assert len(bench.calls) == 24 and sum(":priced." in r["trial_id"] for r in rows) == 11           # 2 + 11 x 2, section 10
    assert [c for c in bench.calls if c[2] == "15.0"] == [["main_strategy.parquet", "200000000.0", "15.0"],
                                                          ["main_benchmark.parquet", "1000000000.0", "15.0"]]
    bench("secondary")
    assert len(bench.calls) == 24 and bench.ledger.read() == rows


@pytest.mark.parametrize("change", ["code", "lists"])
def test_section_9_needs_the_code_inputs_and_lists_of_the_main_test(bench, monkeypatch, change):
    bench.ready()("run")
    if change == "code":
        made = runner.Runner.built_from.func
        monkeypatch.setattr(runner.Runner, "built_from", property(lambda self: {**made(self), "code": "another"}))
    else:
        bench.out, bench.placebo = bench.tmp / "other", 4
        bench("lists")
        bench.placebo = 3
    bench("secondary", expect=3)
    assert len(bench.calls) == 2


def test_navs_changed_after_the_verdict_are_refused(bench):
    bench.ready()("run")
    f = bench.out / "sealed/attempt1/strategy/nav.parquet"
    (pd.read_parquet(f) * 1.01).to_parquet(f)
    bench("secondary", expect=3)


def test_a_failed_secondary_run_is_named_and_can_be_repeated(bench, monkeypatch):
    monkeypatch.setattr(runner, "LISTS", runner.LISTS[:2])
    monkeypatch.setattr(runner, "SECONDARY", (*runner.LISTS[:2], "slippage_15bps"))
    bench.ready()("run")
    monkeypatch.setattr(runner.Runner, "describe", lambda self, main: {"x": 1})
    bench.crash = "b"
    bench("secondary", expect=4)
    assert json.loads((bench.out / "secondary.json").read_text())["not_computed"] == ["restated", "one_day_later", "slippage_15bps"]
    bench.crash = ""
    bench("secondary")
    assert json.loads((bench.out / "secondary.json").read_text())["not_computed"] == []


def test_the_market_of_these_tests_ends_before_the_quarantine():
    assert data.market().executions[-1] == pd.Timestamp("2025-08-29") == runner.rules.LAST_DAY
