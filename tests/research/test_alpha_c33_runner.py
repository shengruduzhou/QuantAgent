"""Runner of ALPHA_C33: what refuses to run, the order of the ledger, the seal, the verdict. The child processes are stand-ins."""
from __future__ import annotations

import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.factors.fields import UNITS  # noqa: E402
from quantagent.factors.formula import check, parse  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402
from quantagent.research.trial_ledger import TrialLedger  # noqa: E402
from tests.research.fund_c33_bench import TEXT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import alpha_c33 as runner  # noqa: E402

DAYS = pd.bdate_range("2019-01-09", "2025-08-29")


class Bench:
    """The study on one made-up input; ``extra`` is what the lists earn above the benchmark, per cent a year."""

    def __init__(self, tmp_path, monkeypatch, capfd):
        self.tmp, self.out, self.path, self.capfd = tmp_path, tmp_path / "out", tmp_path / "ledger.jsonl", capfd
        self.real, self.extra, self.fails, self.no_list, self.calls, self.shown, self.sealed = False, 20.0, "", False, [], [], self.out / "sealed"
        self.input, self.checks, self.dirty, self.rules = tmp_path / "input", tmp_path / "checks.json", "", "as it is"
        self.input.write_text("prices")
        monkeypatch.setattr(runner.Study, "inputs", lambda study: {"panel": self.input})
        monkeypatch.setattr(runner, "CHECKS", {self.checks: ("panel",)})
        monkeypatch.setattr(runner, "LEDGER", self.path)
        monkeypatch.setattr(runner, "SEARCH_CODE", {str(runner.REPO / "src/quantagent/factors/search.py")})     # here another test may have loaded more
        monkeypatch.setattr(runner.guard, "sealed", self.child)
        monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
        monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=self.dirty))
        monkeypatch.setattr(runner, "current_git_hash", lambda: "abc")
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)
        self.write_text(status="DRAFT")

    def write_text(self, status="REGISTERED", digest=None):
        if not self.path.exists():
            TrialLedger(self.path).record_trials([runner.TrialRecord("other", "x", "c", "g", "h", {}, {}, "not_used", trials=1)])
        first, digest = TrialLedger(self.path).read()[0]["record_hash"], digest or runner.hash_file(self.input)
        runner.keep_json(self.checks, {"passed": True, "tables": {"panel": digest}, "panels": {"panel": digest}})
        rules = "".join(f"\n## {n}. rule {n}\n\n{self.rules}\n" for n in range(1, 11))
        runner.DOC.write_text(TEXT.format(status=status, rules=rules, inputs=f"| panel | {digest} |", ledger=self.path, entries=1, last=first, fixes=""))

    def child(self, command, folder):
        what, name = command[2], command[4]
        self.calls.append((what, name))
        if what == "step":                       # the books run in threads, and what they print is looked at with the verdict
            self.shown.append(self.capfd.readouterr().out)
        kinds = [r["trial_id"].split(":")[-1].split("#")[0] for r in TrialLedger(self.path).read()[1:]]
        since = kinds[max(n for n, kind in enumerate(kinds) if kind in ("start", "continue")):]
        assert kinds[:2] == ["rules", "start"] and "verdict" not in kinds and (what == "step") == ("books" not in since)
        assert ("--rehearsal" in command) != self.real and "--made-from" in command
        if name == self.fails:
            return 1
        folder.mkdir(parents=True)
        if name.startswith("year_"):
            runner.keep_json(self.sealed / f"found/{name[5:]}.json", {m: {"accepted": [1, 2]} for m in ("main", "prices", "cards")})
            runner.keep(self.sealed / f"scores/{name[5:]}.npz", lambda p: p.write_text("scores"))
        if name == "lists" and self.no_list:
            runner.keep_json(self.sealed / "no_list.json", {"book": "main_0", "why": "infeasible"})
            return 1
        if name == "lists":
            for who, phase in {(who, phase) for who, phase, _ in runner.BOOKS.values()}:
                runner.keep(self.sealed / f"lists/{who}_{phase}.parquet", lambda p, w=who, n=phase: pd.DataFrame({"trade_date": DAYS[:2], "symbol": [w, str(n)]}).to_parquet(p))
            runner.keep_json(self.sealed / "lists/shapes.json", {"main_0": {"industry": 0.2, "name": 0.004, "names": 250, "capacity": 1e8}})
        if what == "book":
            self.nav(*runner.BOOKS[name]).rename("nav").to_frame().to_parquet(folder / "nav.parquet")
            runner.keep_json(folder / "result.json", {"turnover": 0.1})
        return 0

    def nav(self, who, phase, bps):
        market, own = np.random.default_rng(1).normal(0.0004, 0.01, len(DAYS)), np.random.default_rng(sum(map(ord, who)) + phase)
        gain = 0 if who == runner.EVERYONE else self.extra / 25_200 + own.normal(0, 0.003, len(DAYS)) - (bps - 8) * 1e-5
        return pd.Series((1e9 if who == runner.EVERYONE else 3e7) * np.exp(np.cumsum(market + gain)), DAYS)

    def __call__(self, *command):
        mode = [] if self.real else ["--rehearsal", "3", "--ledger", str(self.path)]
        runner.main([*command, "--out", str(self.out), *mode])

    def ledger(self):
        return TrialLedger(self.path).read()[1:]


@pytest.fixture
def bench(tmp_path, monkeypatch, capfd):
    return Bench(tmp_path, monkeypatch, capfd)


@pytest.mark.parametrize("command", [("run",), ("step", "--name", "store"), ("book", "--name", "main_0_8")])
def test_nothing_runs_before_the_registration(bench, command) -> None:
    bench.real = True
    with pytest.raises(SystemExit):
        bench(*command)
    bench.write_text(digest="0" * 64)                            # registered, but with another input
    with pytest.raises(SystemExit):
        bench(*command)
    bench.write_text()
    if command != ("run",):                                      # registered, but the ledger holds no start or no order
        with pytest.raises(SystemExit):
            bench(*command)
    assert bench.calls == [] and bench.ledger() == [] and not (bench.out / "store").exists()


def test_the_real_study_has_one_ledger_and_a_rehearsal_its_own(bench, monkeypatch, capfd) -> None:
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        runner.main(["run", "--out", str(bench.out), "--ledger", str(bench.path)])
    monkeypatch.setenv("QUANTAGENT_HOME", str(bench.tmp))
    with pytest.raises(runner.guard.Refused):
        runner.main(["run", "--out", str(bench.out)])
    for ledger in ([], ["--ledger", str(bench.tmp / "runtime/state/ledger.jsonl")]):
        with pytest.raises(runner.guard.Refused):
            runner.main(["run", "--out", str(bench.out), "--rehearsal", "1", *ledger])
    monkeypatch.delenv("QUANTAGENT_HOME")
    runner.main(["check", "--out", str(bench.out)])
    monkeypatch.setattr(runner, "LEDGER", bench.tmp / "the ledger of the house.jsonl")        # a copy made before the start would allow a second verdict
    with pytest.raises(runner.guard.Refused):
        runner.main(["check", "--out", str(bench.out)])
    assert "another ledger" in capfd.readouterr().out


@pytest.mark.parametrize("real, trials", [(False, 5), (True, 317)])
def test_the_order_of_a_round_and_nothing_shown_before_its_verdict(bench, capfd, real, trials) -> None:
    bench.real = real
    bench.write_text()
    bench("run")
    done = [name for what, name in bench.calls if what == "step"]
    size = steps.Size() if real else runner.REHEARSAL
    assert done[0] == "store" and done[-8:] == [*(f"year_{y}" for y in range(2019, 2026)), "lists"]
    assert sum(name.startswith("null_") for name in done) * size.batch == 100 and sorted(n for w, n in bench.calls if w == "book") == sorted(runner.BOOKS)
    assert all(line.split(": ")[1].startswith("done in") for line in "".join(bench.shown).splitlines())
    said, kinds = json.loads(capfd.readouterr().out[len(""):].split("s\n")[-1]), [(r["trial_id"].split(":")[-1].split("#")[0], r["trials"]) for r in bench.ledger()]
    assert kinds == [("rules", 0), ("start", 5), ("books", 0), ("verdict", 0)] and said["trials"] == trials
    assert said["verdict"] == bench.ledger()[-1]["verdict"] and len(said["gates"]) == 14
    assert 0 <= said["described"]["probability of overfitting, five models"] <= 1
    judged = bench.ledger()[-1]["metrics"]                           # later nobody can put other net values beside this verdict
    assert judged["net values"] == {name: runner.hash_file(Path(judged["folder"]) / name / "nav.parquet") for name in runner.BOOKS}
    assert abs(said["net excess a year, pp"]["estimate"] - 20) < 6 and said["net excess a year, pp"]["low"] > 0
    lost = {bps: runner.result.yearly_growth(np.log(bench.nav("main", 0, bps) / bench.nav("main", 0, bps).shift(1, fill_value=3e7))) for bps in (8, 15)}
    gates = {name.split(" ", 1)[1]: gate["value"] for name, gate in said["gates"].items()}
    assert gates["growth lost from 8 to 15 bps"] == pytest.approx(1 - lost[15] / lost[8]) and lost[15] < lost[8] - 1
    excess = [np.log(bench.nav("main", p, 8) / 3e7).iloc[-1] - np.log(bench.nav(runner.EVERYONE, p, 8) / 1e9).iloc[-1] for p in runner.PHASES]
    assert gates["other phases, median share of the main excess"] == pytest.approx(np.median(excess[1:]) / excess[0]) != 1
    with pytest.raises(runner.guard.Refused):
        bench("run")                                             # there is one verdict
    assert len(bench.ledger()) == 4


def test_a_stopped_round_goes_on_and_a_correction_needs_a_reason(bench, monkeypatch, capfd) -> None:
    bench.fails = "year_2021"
    with pytest.raises(SystemExit) as stop:
        bench("run")
    assert stop.value.code == 4 and "exit code 1" in capfd.readouterr().out
    before, bench.fails, bench.calls = len(bench.calls), "main_2_8", []
    with pytest.raises(runner.guard.Refused):
        bench("run", "--because", "nothing changed")
    code = runner.Study.made_from.func

    def changed(name):
        def made_from(study):
            out = code(study)
            return {**out, "code": {**out["code"], name: "other"}}
        prop = runner.cached_property(made_from)
        prop.__set_name__(runner.Study, "made_from")
        monkeypatch.setattr(runner.Study, "made_from", prop)

    changed("src/quantagent/research/alpha_result.py")           # comes after the searches
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert "--because" in capfd.readouterr().out and bench.calls == [] and len(bench.ledger()) == 2
    with pytest.raises(SystemExit):
        bench("run", "--because", "a gate read the wrong column")                                          # and now a book fails
    assert bench.calls[0] == ("step", "year_2021") and len(bench.calls) == 6 + len(runner.BOOKS) and before == 9
    assert "no figure was shown" in capfd.readouterr().out and bench.ledger()[-1]["verdict"] == "started"
    noted = bench.ledger()[2]
    assert noted["trial_id"] == "ALPHA_C33:round1:continue#1" and noted["metrics"]["because"] == "a gate read the wrong column" and noted["git_hash"] == "abc"
    assert noted["metrics"]["instead of"] == bench.ledger()[0]["config_hash"] != noted["config_hash"]
    bench.fails, bench.calls = "main_0_8", []
    changed("src/quantagent/factors/search.py")                  # the searches: every step once more
    with pytest.raises(SystemExit):
        bench("run", "--because", "an operator was wrong")
    assert bench.calls[0] == ("step", "store") and sum(what == "step" for what, _ in bench.calls) == before + 5
    old = [p.relative_to(bench.sealed / "superseded").parts[1:] for p in (bench.sealed / "superseded").rglob("*.*")]
    assert ("year_2019", "2019.json") in old and ("year_2019", "2019.npz") in old and ("lists", "shapes.json") in old and ("store", "store.json") in old
    bench.fails, bench.calls = "", []
    bench("run")                                                 # nothing changed since: no reason needed
    assert {what for what, _ in bench.calls} == {"book"} and [r["trials"] for r in bench.ledger()] == [0, 5, 0, 0, 0, 0, 0, 0]
    assert (bench.sealed / "attempt3/main_0_8/nav.parquet").exists()


def test_the_program_may_be_corrected_twice(bench, monkeypatch, capfd) -> None:
    bench.fails, code = "store", runner.Study.made_from.func
    for n in range(4):
        prop = runner.cached_property(lambda study, n=n: {**code(study), "fix": n})
        prop.__set_name__(runner.Study, "made_from")
        monkeypatch.setattr(runner.Study, "made_from", prop)
        with pytest.raises(SystemExit if n < 3 else runner.guard.Refused):
            bench("run", *(["--because", f"reason {n}"] if n else []))
    assert "corrected 2 times" in capfd.readouterr().out and [r["trial_id"].split(":")[-1].split("#")[0] for r in bench.ledger()] == ["rules", "start", "continue", "continue"]


def test_after_the_start_neither_the_rules_nor_an_input_may_change(bench, capfd) -> None:
    bench.real, bench.fails = True, "store"
    bench.write_text()
    with pytest.raises(SystemExit):
        bench("run")
    bench.rules = "easier"
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        bench("run", "--because", "a rule was too hard")
    bench.rules = "as it is"
    bench.input.write_text("better prices")
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        bench("run", "--because", "better data")
    assert capfd.readouterr().out.count("were changed after the start") == 2 and len(bench.ledger()) == 2


def test_a_start_that_was_killed_half_way_is_bound_to_its_rules(bench, monkeypatch, capfd) -> None:
    bench.real, begin = True, TrialLedger.begin_run
    bench.write_text()

    def killed(*args, **how):
        raise KeyboardInterrupt

    monkeypatch.setattr(TrialLedger, "begin_run", killed)
    with pytest.raises(KeyboardInterrupt):
        bench("run")
    monkeypatch.setattr(TrialLedger, "begin_run", begin)
    bench.rules = "easier"
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert "were changed after the start" in capfd.readouterr().out
    bench.rules = "as it is"
    bench.write_text()
    bench("run")
    assert [r["trial_id"].split(":")[-1].split("#")[0] for r in bench.ledger()] == ["rules", "start", "books", "verdict"]


@pytest.mark.parametrize("what, says", [("uncommitted", "not committed"), ("gates", "data gates of section 2"), ("another table", "data gates of section 2"),
                                        ("another panel", "against these panels"), ("no gates", "data gates of section 2"), ("ledger", "does not begin with the 1 entries"), ("no input", "file missing")])
def test_the_real_study_needs_everything_in_place(bench, capfd, what, says) -> None:
    bench.real = True
    bench.write_text()
    bench("check")
    assert capfd.readouterr().out == ""
    if what == "uncommitted":
        bench.dirty = " M src/quantagent/factors/search.py"
    elif what == "ledger":
        runner.DOC.write_text(runner.DOC.read_text().replace(TrialLedger(bench.path).read()[0]["record_hash"], "0" * 64))
    elif what in ("no gates", "no input"):
        (bench.checks if what == "no gates" else bench.input).unlink()
    else:
        held = {name: {"panel": "0" * 64 if what == name else runner.hash_file(bench.input)} for name in ("another table", "another panel")}
        runner.keep_json(bench.checks, {"passed": what != "gates", "tables": held["another table"], "panels": held["another panel"]})
    bench("check")
    assert says in capfd.readouterr().out
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert bench.calls == [] and bench.ledger() == []


def test_one_run_for_each_ledger_and_its_hashes_are_its_own(bench, capfd) -> None:
    with bench.path.with_suffix(".alpha_c33.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        for out in (bench.out, bench.tmp / "elsewhere"):
            bench.out = out
            with pytest.raises(runner.guard.Refused):
                bench("run")
    assert capfd.readouterr().out.count("running already") == 2 and bench.ledger() == []
    runner.keep_json(bench.tmp / "old.json", {})
    for command in ("run", "check"):
        with pytest.raises(runner.guard.Refused):
            bench(command, "--made-from", str(bench.tmp / "old.json"))
    assert capfd.readouterr().out.count("for the child processes") == 2


def test_a_child_stops_when_an_input_or_the_code_is_no_longer_the_parents(bench, monkeypatch, capfd) -> None:
    bench.fails = "store"
    with pytest.raises(SystemExit):
        bench("run")
    done, handed = [], ("step", "--name", "store", "--made-from", str(bench.out / "made_from.json"))
    monkeypatch.setattr(runner.Study, "make_store", lambda study: done.append(study.made_from["inputs"]))
    bench(*handed)
    assert done == [{"panel": runner.hash_file(bench.input)}]
    code = runner.Study.code
    monkeypatch.setattr(runner.Study, "code", lambda study: {**code(study), "src/quantagent/factors/search.py": "other"})
    with pytest.raises(runner.guard.Refused):
        bench(*handed)
    monkeypatch.setattr(runner.Study, "code", code)
    bench.input.write_text("prices, and more of them")
    with pytest.raises(runner.guard.Refused):
        bench(*handed)
    assert capfd.readouterr().out.count("changed since the run was started") == 2 and len(done) == 1


def test_a_step_needs_a_text_that_is_still_registered(bench, capfd) -> None:
    bench.real, bench.fails = True, "store"
    bench.write_text()
    with pytest.raises(SystemExit):
        bench("run")
    bench.write_text(status="DRAFT")
    with pytest.raises(runner.guard.NotAuthorised):
        bench("step", "--name", "store")
    assert "not registered" in capfd.readouterr().out


def test_the_whole_library_and_the_four_scripts_are_part_of_the_basis(bench, monkeypatch) -> None:
    study = runner.Study(SimpleNamespace(rehearsal=1, out=bench.out, ledger=bench.path, made_from=None, command="run"))
    code = study.code()
    assert {f"src/quantagent/{n}.py" for n in ("factors/formula_engine", "portfolio/limited_selection", "quant_math/performance", "backtest/engine")} < set(code)
    assert {n for n in code if n.startswith("scripts")} == {f"scripts/{n}.py" for n in ("alpha_c33", "fund_c33", "e1_econ_test", "baseline_protocol")}
    assert set(study.made_from["library"]) == {*runner.BASE_FEATURES, *runner.ALPHA_FEATURES, *runner.GTJA_FEATURES}
    before = {step: study.basis(step) for step in ("year_2019", "lists")}
    for owner, part in ((runner.Study, "make_store"), (runner.Study, "make_null"), (runner.Study, "make_year"), (runner, "cards"), (runner, "keep"), (runner, "keep_json")):
        with monkeypatch.context() as other:
            other.setattr(owner, part, lambda *args: {})
            assert study.basis("year_2019") != before["year_2019"] and study.basis("lists") == before["lists"], part


def test_the_code_of_the_searches_is_what_a_fresh_process_loads_for_them() -> None:
    say = "import sys; sys.path[:0] = ['src', 'scripts']; import alpha_c33 as r; print(*sorted(r.SEARCH_CODE), sep='\\n')"
    done = subprocess.run([sys.executable, "-c", say], cwd=runner.REPO, capture_output=True, text=True, check=True)
    held = {str(Path(line).relative_to(runner.REPO / "src/quantagent")) for line in done.stdout.split()}
    assert {"research/alpha_steps.py", "research/alpha_study.py", *(f"factors/{n}.py" for n in ("fields", "formula", "formula_engine", "judge", "library", "search"))} < held
    assert not held & {"research/alpha_books.py", "research/alpha_result.py", "portfolio/limited_selection.py"}


def test_a_rehearsal_lists_random_numbers_only(bench) -> None:
    g, shape = np.random.default_rng(99), (6, 3 * len(steps.TEST_YEARS))
    whole = {model: g.normal(size=shape) for model in runner.MODELS}
    for n, year in enumerate(steps.TEST_YEARS):
        runner.keep(bench.sealed / f"scores/{year}.npz", lambda p, at=slice(3 * n, 3 * n + 3): np.savez(p, **{m: s[:, at] for m, s in whole.items()}))
    bench.write_text()
    given = dict(out=bench.out, made_from=None, command="step")
    real = runner.Study(SimpleNamespace(rehearsal=None, ledger=None, **given)).scores(shape)
    assert all(np.array_equal(real[model], whole[model]) for model in runner.MODELS)
    made_up = runner.Study(SimpleNamespace(rehearsal=1, ledger=bench.path, **given)).scores(shape)
    every = np.vstack([*whole.values(), *made_up.values()])
    assert len(np.unique(every)) == every.size                                      # neither a searched score nor the same random one twice
    with pytest.raises(ValueError, match="a score is missing"):
        runner.Study(SimpleNamespace(rehearsal=1, ledger=bench.path, **given)).scores((6, 1))


def test_what_an_earlier_try_said_about_the_lists_does_not_end_the_round(bench) -> None:
    said = bench.sealed / "no_list.json"
    for bench.fails in ("year_2021", "lists"):                   # another step fails, or this one before it has looked for a list
        runner.keep_json(said, {"book": "main_0", "why": "an earlier try"})
        with pytest.raises(SystemExit) as stop:
            bench("run")
        assert stop.value.code == 4 and [r["trial_id"].split(":")[-1].split("#")[0] for r in bench.ledger()] == ["rules", "start"]
    assert not said.exists()


def test_without_a_list_within_the_limits_the_round_ends_blocked(bench, capfd) -> None:
    bench.no_list = True
    with pytest.raises(SystemExit) as stop:
        bench("run")
    assert stop.value.code == 3 and "BLOCKED" in capfd.readouterr().out
    assert [(r["verdict"], r["trials"]) for r in bench.ledger()][-1] == ("BLOCKED", 0) and bench.ledger()[-1]["metrics"]["why"] == "infeasible"
    with pytest.raises(runner.guard.Refused):
        bench("run")


def test_one_version_of_the_panel_feeds_labels_library_prices_and_evaluator() -> None:
    gold = {name: str(path.relative_to(runner.DATA)) for name, path in runner.Study.inputs(None).items() if "gold" in path.parts}
    early = gold.pop("panel from 2012-01-04")
    assert early.startswith("gold/risk_model_v1/panel_ext_2012_2016/") and set(gold) == {"panel from 2016-01-04", "labels", "base features", "alpha101", "gtja191"}
    assert {Path(p).parent.name for p in gold.values()} == {"full_universe_r33"} and runner.PANEL.parent.name == "full_universe_r33"
    assert {p.parent.name for p in runner.LIBRARY} == {"full_universe_r33"} and len(set(gold.values())) == 5


def test_a_book_is_priced_once_and_only_from_the_list_the_ledger_names(bench, monkeypatch, capfd) -> None:
    bench.fails = "main_0_8"
    with pytest.raises(SystemExit):
        bench("run")
    seen = {}

    def evaluate(names, **settings):
        seen.update(settings, names=names)
        nav = pd.Series(np.linspace(3e7, 4e7, len(DAYS)), DAYS)
        settings["keep_results"][runner.VARIANT] = SimpleNamespace(nav=nav, trades=pd.DataFrame({"a": [1]}), metrics=SimpleNamespace(turnover=0.1))
        return {"net": 1}
    monkeypatch.setitem(sys.modules, "baseline_protocol", SimpleNamespace(evaluate=evaluate))
    sealed = []
    monkeypatch.setattr(runner.guard, "only_to_the_log", lambda folder: sealed.append(folder) or folder.mkdir(parents=True))
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: 1)
    with pytest.raises(RuntimeError, match="leave out 1"):
        bench("book", "--name", "main_0_8")
    out = bench.out / "sealed/attempt1/main_0_8"
    out.rmdir()
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: 0)
    bench("book", "--name", "main_0_8")
    assert (out / "nav.parquet").exists() and seen["top_k"] is None and seen["slippage_bps"] == 8 and seen["initial_cash"] == 3e7
    assert seen["variants"] == ["C_flags_eligible_delay1"] and seen["end"] == "2025-08-29" and sealed == [out, out]
    shutil.rmtree(out.with_name("everyone_0_15"))
    bench("book", "--name", "everyone_0_15")
    assert seen["slippage_bps"] == 15 and seen["initial_cash"] == 1e9 and sealed[-1] == out.with_name("everyone_0_15")
    with pytest.raises(runner.guard.NotAuthorised):
        bench("book", "--name", "main_0_8")
    assert "was priced already" in capfd.readouterr().out
    pd.DataFrame({"trade_date": DAYS[:1], "symbol": ["another"]}).to_parquet(bench.sealed / "lists/main_1.parquet")
    with pytest.raises(runner.guard.NotAuthorised):
        bench("book", "--name", "main_1_8")
    code = runner.Study.code
    monkeypatch.setattr(runner.Study, "code", lambda study: {**code(study), "src/quantagent/backtest/engine.py": "other"})
    with pytest.raises(runner.guard.NotAuthorised):
        bench("book", "--name", "main_2_8")                      # the ledger ordered it with another code
    assert capfd.readouterr().out.count("does not name this list") == 2


def test_the_cards_are_written_down_whole() -> None:
    table = pd.read_csv(runner.CARDS)
    assert list(table.columns) == ["id", "formula", "direction", "sessions", "sources", "mechanism"] and table.notna().all(axis=None)
    assert table["id"].is_unique and len(runner.cards()) == len(table) <= 60 and set(table["sessions"]) <= {5, 10, 20}
    for text in table["formula"]:
        check(parse(text), UNITS)
