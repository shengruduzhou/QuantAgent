"""Runner of ALPHA_C33: what refuses to run, the order of the ledger, the seal, the verdict. The child processes are stand-ins."""
from __future__ import annotations

import json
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
        self.input = tmp_path / "input"
        self.input.write_text("prices")
        monkeypatch.setattr(runner.Study, "inputs", lambda study: {"panel": self.input})
        monkeypatch.setattr(runner.guard, "sealed", self.child)
        monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
        monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))         # nothing uncommitted
        monkeypatch.setattr(runner, "current_git_hash", lambda: "abc")
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)
        self.write_text(status="DRAFT")

    def write_text(self, status="REGISTERED", digest=None):
        if not self.path.exists():
            TrialLedger(self.path).record_trials([runner.TrialRecord("other", "x", "c", "g", "h", {}, {}, "not_used", trials=1)])
        first = TrialLedger(self.path).read()[0]["record_hash"]
        runner.DOC.write_text(TEXT.format(status=status, rules="", inputs=f"| panel | {digest or runner.hash_file(self.input)} |", ledger=self.path, entries=1,
                                          last=first, fixes=""))

    def child(self, command, folder):
        what, name = command[2], command[4]
        self.calls.append((what, name))
        self.shown.append(self.capfd.readouterr().out)
        kinds = [r["trial_id"].split(":")[-1].split("#")[0] for r in TrialLedger(self.path).read()[1:]]
        since = kinds[max(n for n, kind in enumerate(kinds) if kind in ("start", "continue")):]
        assert kinds[0] == "start" and "verdict" not in kinds and (what == "step") == ("books" not in since)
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
            who, phase, bps = runner.BOOKS[name]
            market, own = np.random.default_rng(1).normal(0.0004, 0.01, len(DAYS)), np.random.default_rng(sum(map(ord, who)) + phase)
            gain = 0 if who == runner.EVERYONE else self.extra / 25_200 + own.normal(0, 0.003, len(DAYS)) - (bps - 8) * 1e-5
            cash = runner.CASH[runner.EVERYONE if who == runner.EVERYONE else "book"]
            pd.DataFrame({"nav": cash * np.exp(np.cumsum(market + gain))}, index=DAYS).to_parquet(folder / "nav.parquet")
            runner.keep_json(folder / "result.json", {"turnover": 0.1})
        return 0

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


def test_the_real_study_has_one_ledger_and_a_rehearsal_its_own(bench, monkeypatch) -> None:
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        runner.main(["run", "--out", str(bench.out), "--ledger", str(bench.path)])
    monkeypatch.setenv("QUANTAGENT_HOME", str(bench.tmp))
    with pytest.raises(runner.guard.Refused):
        runner.main(["run", "--out", str(bench.out)])
    for ledger in ([], ["--ledger", str(bench.tmp / "runtime/state/ledger.jsonl")]):
        with pytest.raises(runner.guard.Refused):
            runner.main(["run", "--out", str(bench.out), "--rehearsal", "1", *ledger])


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
    assert kinds == [("start", 5), ("books", 0), ("verdict", 0)] and said["trials"] == trials
    assert said["verdict"] == bench.ledger()[-1]["verdict"] and len(said["gates"]) == 14
    assert 0 <= said["described"]["probability of overfitting, five models"] <= 1
    assert abs(said["net excess a year, pp"]["estimate"] - 20) < 6 and said["net excess a year, pp"]["low"] > 0
    with pytest.raises(runner.guard.Refused):
        bench("run")                                             # there is one verdict
    assert len(bench.ledger()) == 3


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
    assert "--because" in capfd.readouterr().out and bench.calls == [] and len(bench.ledger()) == 1
    with pytest.raises(SystemExit):
        bench("run", "--because", "a gate read the wrong column")                                          # and now a book fails
    assert bench.calls[0] == ("step", "year_2021") and len(bench.calls) == 6 + len(runner.BOOKS) and before == 9
    assert "no figure was shown" in capfd.readouterr().out and bench.ledger()[-1]["verdict"] == "started"
    noted = bench.ledger()[1]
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
    assert {what for what, _ in bench.calls} == {"book"} and [r["trials"] for r in bench.ledger()] == [5, 0, 0, 0, 0, 0, 0]
    assert (bench.sealed / "attempt3/main_0_8/nav.parquet").exists()


def test_the_program_may_be_corrected_twice(bench, monkeypatch, capfd) -> None:
    bench.fails, code = "store", runner.Study.made_from.func
    for n in range(4):
        prop = runner.cached_property(lambda study, n=n: {**code(study), "fix": n})
        prop.__set_name__(runner.Study, "made_from")
        monkeypatch.setattr(runner.Study, "made_from", prop)
        with pytest.raises(SystemExit if n < 3 else runner.guard.Refused):
            bench("run", *(["--because", f"reason {n}"] if n else []))
    assert "corrected 2 times" in capfd.readouterr().out and [r["trial_id"].split(":")[-1].split("#")[0] for r in bench.ledger()] == ["start", "continue", "continue"]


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
    monkeypatch.setattr(runner.guard, "only_to_the_log", lambda folder: folder.mkdir(parents=True))
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: 1)
    with pytest.raises(RuntimeError, match="leave out 1"):
        bench("book", "--name", "main_0_8")
    out = bench.out / "sealed/attempt1/main_0_8"
    out.rmdir()
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: 0)
    bench("book", "--name", "main_0_8")
    assert (out / "nav.parquet").exists() and seen["top_k"] is None and seen["slippage_bps"] == 8 and seen["initial_cash"] == 3e7
    assert seen["variants"] == ["C_flags_eligible_delay1"] and seen["end"] == "2025-08-29"
    with pytest.raises(runner.guard.NotAuthorised):
        bench("book", "--name", "main_0_8")
    assert "was priced already" in capfd.readouterr().out
    pd.DataFrame({"trade_date": DAYS[:1], "symbol": ["another"]}).to_parquet(bench.sealed / "lists/main_1.parquet")
    with pytest.raises(runner.guard.NotAuthorised):
        bench("book", "--name", "main_1_8")
    assert "does not name this list" in capfd.readouterr().out


def test_the_cards_are_written_down_whole() -> None:
    table = pd.read_csv(runner.CARDS)
    assert list(table.columns) == ["id", "formula", "direction", "sessions", "sources", "mechanism"] and table.notna().all(axis=None)
    assert table["id"].is_unique and len(runner.cards()) == len(table) <= 60 and set(table["sessions"]) <= {5, 10, 20}
    for text in table["formula"]:
        check(parse(text), UNITS)
