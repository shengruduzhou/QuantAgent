"""Runner of the hybrid model: what must be there before it starts, what stops it, and its own steps on a small made-up market.

The order of the ledger, the seals and the corrections are the code of the earlier rounds; see ``test_alpha_c33_runner`` and ``test_alpha_c34_runner``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from quantagent.research import alpha_steps as steps  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research import hybrid_nets as nets  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402
from tests.research.fund_c33_bench import TEXT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import alpha_c37 as runner  # noqa: E402

first, earlier, third = runner.first, runner.earlier, runner.third
DAYS, SEED = pd.bdate_range("2019-01-09", "2025-08-29"), 3
PHASES, YEARS = first.PHASES, runner.TEST_YEARS


class Bench:
    """A finished first round of stand-ins, a calibration, and children that write what the steps would."""

    def __init__(self, tmp_path, monkeypatch, capfd):
        self.tmp, self.out, self.first, self.path, self.capfd = tmp_path, tmp_path / "out", tmp_path / "first", tmp_path / "ledger.jsonl", capfd
        self.real, self.extra, self.fails, self.calls, self.unlike, self.problems, self.shut, self.other_price, self.lines = False, 20.0, "", [], [], [], [], 0, ""
        for module, name, value in ((first, "LEDGER", self.path), (first, "CHECKS", {}), (runner, "DOC", tmp_path / "text.md"), (earlier, "FIRST", self.first), (runner, "PINS", tmp_path / "pins_of_the_study.json"),
                                    (earlier, "STORE", tmp_path / "store.json"), (runner, "CALIBRATION", tmp_path / "calibration.json"), (runner, "features", lambda proofs=True: {"company items": tmp_path / "items"}),
                                    (runner, "shut_gates", lambda: self.shut), (runner, "learned_by", lambda: dict.fromkeys(runner.LEARNED_BY, "1")), (runner.second, "valued", lambda store, phase: DAYS), (runner.guard, "sealed", self.child),
                                    (runner.result, "DRAWS", 2_000), (first, "current_git_hash", lambda: "abc"), (third, "still_running", lambda out: [])):
            monkeypatch.setattr(module, name, value)
        self.not_final = runner.Study.not_final
        monkeypatch.setattr(runner.Study, "not_final", lambda study: self.unlike)
        monkeypatch.setattr(runner.calibration, "read", lambda said, items: SimpleNamespace(problems=self.problems))
        monkeypatch.setattr(first.Study, "inputs", lambda study: {"labels": tmp_path / "labels", "quarantine": tmp_path / "windows"})
        for name in ("items", "labels", "windows"):
            (tmp_path / name).write_text(name)
        first.keep_json(tmp_path / "calibration.json", {"inputs": {"company items": first.hash_file(tmp_path / "items"), "gone since": "7"}, "code": dict.fromkeys(runner.LEARNED_BY, "1")})
        run = first.subprocess.run
        monkeypatch.setattr(first.subprocess, "run", lambda c, **k: SimpleNamespace(stdout="") if c[:2] == ["git", "status"] else run(c, **k))
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)

    def first_round(self, verdict="EFFECTIVE", real=False, books=True):
        self.real, folder = real, self.first / "sealed/attempt1"
        self.family = FAMILY_ALPHA_DISCOVERY + ("" if real else "_rehearsal")
        for year in YEARS:
            first.keep_json(self.first / f"sealed/found/{year}.json", {"main": {"accepted": [{"text": "rank(ts_mean(ret1, 5))"}]}})
            first.keep(self.first / f"sealed/scores/{year}.npz", lambda p: np.savez(p, main=np.ones((4, 3)), ridge=np.zeros((4, 3))))
        first.keep(self.first / "store/close.npy", lambda p: p.write_text("prices"))
        first.keep_json(earlier.STORE, {"close.npy": first.hash_file(self.first / "store/close.npy")})
        ledger = TrialLedger(self.path)
        ledger.record_trials([TrialRecord("other", "x", "c", "g", "h", {}, {}, "not_used", trials=1)])
        ledger.begin_run(self.family, run_id=first.RUN_ID, command="c", git_hash="g", config_hash="h", window={}, planned_trials=5)
        if books:
            first.keep(self.first / "sealed/lists/main_0.parquet", lambda p: pd.DataFrame({"symbol": ["a"]}).to_parquet(p))
            for name in earlier.REUSED:
                first.keep(folder / name / "nav.parquet", lambda p, n=name: self.nav(*first.BOOKS[n], 10).to_parquet(p))
            self.entry(first.RUN_ID, "books", {"folder": str(folder), "lists": {"main_0": first.hash_file(self.first / "sealed/lists/main_0.parquet")}}, "started")
            self.entry(first.RUN_ID, "verdict", {"folder": str(folder), "net values": {n: first.hash_file(folder / n / "nav.parquet") for n in earlier.REUSED}}, verdict)
        else:
            self.entry(first.RUN_ID, "verdict", {"why": "no list"}, "BLOCKED")
        return self.write("草案")

    def entry(self, run, kind, metrics, said):
        TrialLedger(self.path).record_trials([TrialRecord(self.family, f"{run}:{kind}#1", "c", "g", "h", {}, metrics, said, trials=0)])
        self.before = len(TrialLedger(self.path).read())

    def ended(self, skip=()):
        for run in (r for name, r in runner.BEFORE_THIS.items() if name not in skip):
            self.entry(run, "verdict", {}, "BLOCKED")
        return self

    def write(self, status="REGISTERED", rule="as it is"):
        rows = {"first round": runner.PINS, "calibration": runner.CALIBRATION, "company items": self.tmp / "items", "labels": self.tmp / "labels", "quarantine": self.tmp / "windows"}
        last = TrialLedger(self.path).read()[0]["record_hash"]
        text = TEXT.format(status=status, rules="".join(f"\n## {n}. rule {n}\n\n{rule}\n" for n in range(1, 11)), ledger=self.path, entries=1, last=last, fixes="",
                           inputs="\n".join(f"| {name} | {first.hash_file(p) if p.exists() else '0' * 64} |" for name, p in rows.items()))
        runner.DOC.write_text(text.replace("## 12.", f"{self.lines}\n\n## 12."))
        return self

    def nav(self, who, phase, bps, extra):
        extra = 10 if who == "first" else extra - 6 * (who == "no_company")
        market, own = np.random.default_rng(1).normal(0.0004, 0.01, len(DAYS)), np.random.default_rng(phase + int(extra))
        gain = 0 if who == "everyone" else extra / 25_200 + own.normal(0, 0.003, len(DAYS)) - (bps - 8) * 1e-5
        return pd.DataFrame({"nav": (1e9 if who == "everyone" else 3e7) * np.exp(np.cumsum(market + gain))}, DAYS)

    def child(self, command, folder):
        what, name = command[2], command[4]
        self.calls.append(name)
        assert Path(command[1]).name == "alpha_c37.py" and command[command.index("--calibration") + 1] == str(self.tmp / "calibration.json")
        kinds = [r["trial_id"].split("#")[0].split(":", 1)[1] for r in TrialLedger(self.path).read()[self.before:]]
        assert kinds[:2] == ["hybrid:rules", "hybrid:start"] and "hybrid:verdict" not in kinds and (what == "book") == ("hybrid:books" in kinds)
        folder.mkdir(parents=True)
        if name == self.fails:
            (folder / "log.txt").write_text("Traceback (most recent call last):\nValueError: control 6: main_0 earned 23.47%\n")
            return 1
        study = self.study()
        if name == "lists":
            for one in {f"{who}_{phase}" for who, phase, _ in study.wanted.values()}:
                first.keep(self.out / f"sealed/lists/{one}.parquet", lambda p, n=one: pd.DataFrame({"symbol": [n]}).to_parquet(p))
            first.keep_json(self.out / "sealed/lists/shapes.json", {"main_0": {"industry": 0.2, "name": 0.004, "names": 250, "capacity": 1e8}})
        if what == "book":
            nav = self.nav(*study.wanted[name], extra=self.extra)
            nav.iloc[700] += self.other_price * (name == "first_0_8")
            nav.to_parquet(folder / "nav.parquet")
            first.keep_json(folder / "result.json", {"turnover": 0.1})
        return 0

    def study(self, **more):
        given = {"rehearsal": None if self.real else SEED, "ledger": None if self.real else self.path, "out": self.out, "first": self.first, "device": "cuda", "made_from": None, "command": "step", "because": None,
                 "name": None, "calibration": self.tmp / "calibration.json"}
        return runner.Study(SimpleNamespace(**{**given, **more}))

    def __call__(self, *command):
        mode = [] if self.real else ["--rehearsal", str(SEED), "--ledger", str(self.path)]
        runner.main([*command, "--out", str(self.out), "--first", str(self.first), "--calibration", str(self.tmp / "calibration.json"), *mode])

    def refused(self, *command):
        with pytest.raises(runner.guard.Refused):
            self(*command)
        return self.capfd.readouterr().out

    def new(self):
        return TrialLedger(self.path).read()[self.before:]


@pytest.fixture
def bench(tmp_path, monkeypatch, capfd):
    return Bench(tmp_path, monkeypatch, capfd)


STEPS = ["store", "inputs", "known_20160831", "known_20190426", "known_20211029", "known_20240430", *(f"gru_{y}" for y in YEARS), *(f"year_{y}" for y in YEARS), "again_2019", "lists"]


@pytest.mark.parametrize("verdict", ["GOAL REACHED IN DEVELOPMENT", "EFFECTIVE", "CANNOT TELL", "CLOSED (this configuration)"])
def test_the_same_study_runs_after_every_verdict(bench, verdict):
    bench.first_round(verdict, real=True).ended()("pin")
    bench.write()("run")
    assert bench.calls[:len(STEPS)] == STEPS and sorted(bench.calls[len(STEPS):]) == sorted([*runner.TRIALS, "first_0_8"])
    assert set(runner.TRIALS) == {"main_0_8", "main_0_15", *(f"main_{p}_8" for p in (1, 2, 3, 4)), *(f"no_{g}_0_8" for g in ("company", "published", "flows", "own", "nets"))}
    assert [(r["trial_id"].split(":")[-1].split("#")[0], r["trials"]) for r in bench.new()] == [("rules", 0), ("start", 11), ("books", 0), ("verdict", 0)]
    said = bench.new()[-1]["metrics"]
    # 306 trials that every ledger of this family begins with, five of the first round, eleven of this one
    assert said["trials"] == TrialLedger(bench.path).family_count(bench.family) and abs(said["net excess a year, pp"]["estimate"] - 20) < 6 and len(said["gates"]) == 14
    assert said["earlier verdicts"] == {"ALPHA_C33": verdict, "ALPHA_C34": "BLOCKED", "ALPHA_C35 问题一": "BLOCKED", "ALPHA_C35 问题二": "BLOCKED"}

    def gap(who, extra):
        return np.log(bench.nav("main", 0, 8, 20.0) / bench.nav(who, 0, 8, extra)).diff().mean().item() * 25_200

    assert said["less the main model of the first round, pp (decides nothing)"]["estimate"] == pytest.approx(gap("main", 10), abs=0.1)
    parts = said["contribution of a group: main less the model without it, pp (decides nothing; they do not add up)"]
    assert set(parts) == {"no_company", "no_published", "no_flows", "no_own", "no_nets"} and parts["no_company"]["estimate"] == pytest.approx(gap("no_company", 20.0), abs=0.1) and parts["no_own"]["estimate"] == 0
    assert set(said["net values"]) == {*runner.TRIALS, "first_0_8"} and any(f"N = {said['trials'] + 77}" in name or f"N = {said['trials']}" in name for name in said["described"])
    assert "no second run" in bench.refused("run")


def test_a_first_round_without_books(bench):
    """Then this round prices the benchmark too, and there is no list of the first round to price again."""
    bench.first_round(real=True, books=False).ended()("pin")
    bench.write()("run")
    everyone = {name for name, book in first.BOOKS.items() if book[0] == "everyone"}
    assert set(bench.calls[len(STEPS):]) == set(runner.TRIALS) | everyone and len(everyone) == 6
    said = bench.new()[-1]["metrics"]
    assert not any("less the main model" in name for name in said) and abs(said["net excess a year, pp"]["estimate"] - 20) < 6
    pins, study = first.read_json(runner.PINS), bench.study()
    assert pins["folder"] is None and "sealed/found/2019.json" in pins["files"] and study.texts(2020) == ["rank(ts_mean(ret1, 5))"]
    (bench.first / "sealed/found/2021.json").unlink()                                    # not every year has formulas: then none has
    runner.PINS.unlink()
    bench("pin")
    assert set(first.read_json(runner.PINS)["files"]) == {"store/close.npy"} and bench.study().texts(2020) == [] and bench.study().of_that_year("scores", 2020) is None


def test_the_rounds_before_come_first(bench):
    bench.first_round(real=True)("pin")
    assert "['ALPHA_C34', 'ALPHA_C35 问题一', 'ALPHA_C35 问题二']" in bench.write().refused("run")
    bench.ended(skip=("ALPHA_C35 问题二",))
    bench.lines = "ALPHA_C35 问题二 没有裁决："
    assert "['ALPHA_C35 问题二']" in bench.write().refused("run")
    bench.lines += "按它的 §5 不运行"
    bench.write()("run")
    assert bench.new()[-1]["metrics"]["earlier verdicts"]["ALPHA_C35 问题二"] == "none: see section 11"


def test_nothing_runs_without_a_verdict_pins_or_the_registration(bench, monkeypatch):
    bench.first_round(real=True).ended()
    assert "not pinned" in bench.write().refused("run")
    bench("pin")
    assert "not REGISTERED" in bench.write("草案").refused("run")
    bench.write()
    bench.unlike = ["section 5 is not that of the final commit"]
    assert "section 5" in bench.refused("run")
    bench.unlike = []
    bench.problems = ["control 2: a learner finds something in pure noise"]
    assert "pure noise" in bench.refused("run")
    bench.problems, bench.shut = [], ["the gates of the company items: it has not passed"]
    assert "gates of the company items" in bench.refused("run")
    bench.shut = []
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=19.9e9))
    assert "19.9 GB" in bench.refused("run")
    monkeypatch.undo()
    assert bench.calls == [] and bench.new() == []


def test_the_calibration_is_about_these_files_and_this_code(bench, monkeypatch):
    bench.first_round(real=True).ended()("pin")
    (bench.tmp / "items").write_text("corrected")
    assert "another file: company items" in bench.write().refused("run")
    (bench.tmp / "items").write_text("items")
    monkeypatch.setattr(runner, "learned_by", lambda: {**dict.fromkeys(runner.LEARNED_BY, "1"), runner.LEARNED_BY[1]: "2"})
    assert "another src/quantagent/research/hybrid_model.py" in bench.write().refused("run")
    bench.lines = "`src/quantagent/research/hybrid_model.py`：只改了说明文字"
    bench.write()("run")


def test_the_calibration_names_all_the_code_that_decides_it():
    own = {"hybrid_nets", "hybrid_model", "hybrid_calibration", "hybrid_inputs", "hybrid_sources", "alpha_steps", "alpha_study", "alpha_second", "model_comparison", "judge"}
    assert {Path(name).stem for name in runner.LEARNED_BY} == own and all(len(digest) == 64 for digest in runner.learned_by().values())


def test_another_folder_device_or_calibration_is_refused(bench):
    bench.first_round(real=True).ended()("pin")
    bench.write()
    for wrong in ({"device": "cpu"}, {"first": bench.tmp / "elsewhere"}, {"calibration": bench.tmp / "other.json"}):
        with pytest.raises(runner.guard.Refused):
            bench.study(**wrong)


@pytest.mark.parametrize("fails", ["known_20190426", "gru_2020", "year_2021", "again_2019"])
def test_a_control_that_does_not_hold_leaves_no_price(bench, fails):
    bench.first_round()("pin")
    bench.fails = fails
    with pytest.raises(SystemExit) as stop:
        bench("run")
    said = bench.capfd.readouterr().out
    assert stop.value.code == 4 and "cause: ValueError: control #: main_0 earned #" in said and not set(bench.calls) & set(runner.TRIALS)
    assert [r["trials"] for r in bench.new()] == [0, 11]
    bench.fails, bench.calls = "", []
    bench("run")
    assert bench.calls[0] == fails and len(bench.calls) == len(STEPS) - STEPS.index(fails) + 12                  # what was finished is not done again


def test_an_evaluator_that_prices_the_first_list_otherwise_stops_the_run(bench):
    bench.first_round(real=True).ended()("pin")
    bench.write()
    bench.other_price = 1e-7
    with pytest.raises(ValueError, match="another net value on 1 of"):
        bench("run")
    assert [r["trials"] for r in bench.new()] == [0, 11, 0]


def test_the_newest_round_with_a_book_is_set_beside(bench):
    bench.first_round(real=True).ended()
    study = bench.study()
    excess = pd.Series(0.001, DAYS)
    assert study.against_the_last(excess) == {}
    log = lambda who, extra: first.result.daily_log(bench.nav(who, 0, 8, extra)["nav"], first.CASH["everyone" if who == "everyone" else "book"])  # noqa: E731
    for name, extra in (("ALPHA_C34", 15), ("ALPHA_C35 问题二", 5)):
        run, folder = runner.BEFORE_THIS[name], bench.tmp / name / "sealed/attempt1"
        values = {}
        for who in ("main", "everyone"):
            first.keep(folder / f"{who}_0_8/nav.parquet", lambda p, w=who: bench.nav(w, 0, 8, extra).to_parquet(p))
            values[f"{who}_0_8"] = first.hash_file(folder / f"{who}_0_8/nav.parquet")
        bench.entry(run, "books", {"lists": {}}, "started")
        bench.entry(run, "verdict", {"folder": str(folder), "net values": values}, "CANNOT TELL")
        (key, found), = study.against_the_last(excess).items()
        assert name in key and found["estimate"] == pytest.approx(((excess - (log("main", extra) - log("everyone", 0))).mean()) * 25_200, abs=1e-6)
        assert ("periods" in found) == (name == "ALPHA_C35 问题二")
    (folder / "main_0_8/nav.parquet").write_bytes(b"x")
    with pytest.raises(runner.guard.Refused):
        study.against_the_last(excess)


def test_a_rehearsal_shows_no_mean_return(bench):
    bench.first_round()("pin")
    bench("run")
    assert abs(bench.new()[-1]["metrics"]["net excess a year, pp"]["estimate"]) < 5                              # of 20


# -- the text ------------------------------------------------------------------------------------------------------

def first_verdict(at: str) -> SimpleNamespace:
    return SimpleNamespace(of_the_first=lambda kind: {"recorded_at": at})


def test_the_text_is_that_of_the_commit_before_the_verdict(bench, monkeypatch, tmp_path):
    """On a repository of its own: GitHub fetches the newest commit alone."""
    repo, doc = tmp_path / "repo", tmp_path / "repo/docs/text.md"
    text = "# a study\n" + "".join(f"\n## {n}. rule {n}\n\nas agreed {n}\n" for n in range(1, 13))

    def git(*command: str) -> str:
        when = "2026-12-27T07:27:00+09:00"
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", *command], cwd=repo, check=True, capture_output=True, text=True,
                              env={**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}).stdout.strip()

    first.keep(doc, lambda p: p.write_text(text))
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "final")
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(runner, "DOC", doc)
    monkeypatch.setattr(runner, "FINAL", git("rev-parse", "HEAD"))
    doc.write_text(text.replace("as agreed 11", "filled in").replace("as agreed 12", "a log"))
    git("commit", "-q", "-am", "registered")
    late = first_verdict("2026-12-27T08:00:00+09:00")
    assert bench.not_final(late) == []
    for n in range(1, 10):
        doc.write_text(text.replace(f"as agreed {n}\n", "other\n"))
        assert bench.not_final(late) == [f"section {n} is not that of the final commit"]
    assert "not older than" in bench.not_final(first_verdict("2026-12-27T07:00:00+09:00"))[0]
    monkeypatch.setattr(runner, "FINAL", "a" * 40)
    assert "not part of this history" in bench.not_final(late)[0]


def test_the_real_text_is_that_of_the_final_commit(bench, monkeypatch):
    if subprocess.run(["git", "cat-file", "-e", f"{runner.FINAL}^{{commit}}"], cwd=runner.REPO, capture_output=True).returncode:
        pytest.skip("this checkout does not have the final commit")
    monkeypatch.setattr(runner, "DOC", REAL)
    assert runner.FINAL == "c54f9a601932a5225c6a59903b8269e955458da1" and bench.not_final(first_verdict("2026-12-27T08:00:00+09:00")) == []


REAL = runner.REPO / "docs/research/preregistrations/ALPHA_C37_preregistration.md"
OPEN, SHUT, LEDGER_ROWS = "状态：**草案，未登记**", "**状态：REGISTERED**", ("path", "entries", "last hash")


def as_registered(text: str) -> str:
    """What the registration does to a draft: the status and the two tables of section 11. A registered text stays as it is."""
    if re.search(rf"^{re.escape(SHUT)}", text, re.M):
        return text
    names = ["first round", "calibration", "labels", "quarantine", "company items"]
    rows = "\n".join(f"| {name} | {n:064x} |" for n, name in enumerate(names, 1))
    for old, new in ((OPEN, SHUT), ("| 输入 | sha256 |\n|---|---|\n", f"| 输入 | sha256 |\n|---|---|\n{rows}\n"), ("/state/trial_ledger.jsonl |\n", f"/state/trial_ledger.jsonl |\n| entries | 50 |\n| last hash | {'a' * 64} |\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


@pytest.mark.parametrize("state", ["as it stands now", "once it is registered"])
def test_the_real_text_as_a_draft_and_registered(bench, monkeypatch, state):
    """This holds before and after the registration: a draft is refused for what is open in it alone, and the registered text is accepted with the rows it has."""
    text = REAL.read_text()
    text = as_registered(text) if state == "once it is registered" else text
    draft = OPEN in text
    assert draft != bool(re.search(rf"^{re.escape(SHUT)}", text, re.M)) and runner.guard.ledger_path(text) == Path("/home/shanhefu/QuantAgent/runtime/state/trial_ledger.jsonl")
    bench.first_round(real=True).ended()("pin")
    if draft:
        assert set(runner.guard.registered(text)) == {"path"}
        runner.DOC.write_text(text.replace(str(runner.guard.ledger_path(text)), str(first.LEDGER)))
        said = bench.study().problems()
        assert said[0] == "its status is not REGISTERED" and "section 11 does not say what the ledger held" in said and all("section 11 does not" in one for one in said[1:])
        text = as_registered(text)
    given = {name: digests[0] for name, digests in runner.guard.registered(text).items() if name not in LEDGER_ROWS}
    ledger = runner.guard.registered(text)
    assert int(ledger["entries"][0]) > 0 and all(re.fullmatch("[0-9a-f]{64}", digest) for digest in (ledger["last hash"][0], *given.values()))
    assert {"first round", "calibration", "labels", "quarantine", "company items"} <= set(given)
    # the machine of the registration is not here: its files are taken to have the hashes the text names, and its ledger is that of the test
    monkeypatch.setattr(runner.Study, "made_from", {"inputs": given}, raising=False)
    first.keep_json(bench.tmp / "calibration.json", {**first.read_json(bench.tmp / "calibration.json"), "inputs": {"company items": given["company items"]}})
    for name, value in (("path", first.LEDGER), ("entries", 1), ("last hash", TrialLedger(bench.path).read()[0]["record_hash"])):
        text = text.replace(f"| {name} | {ledger[name][0]} |", f"| {name} | {value} |")
    runner.DOC.write_text(text)
    assert bench.study().problems() == []
    for old, new, why in ((SHUT, OPEN, "not REGISTERED"), ("## 12.", "| a source | its title |\n\n## 12.", "names a source"), (given["labels"], "0" * 64, "does not give labels")):
        runner.DOC.write_text(text.replace(old, new, 1))
        said = bench.study().problems()
        assert len(said) == 1 and why in said[0]


def test_what_section_8_wants_afterwards(bench, monkeypatch):
    """One file with the real net excess, only with a verdict, only once, and the ledger stays as it was."""
    import publish_registered_run as published

    bench.first_round(real=True).ended()("pin")
    bench.write()
    assert "0 verdicts" in bench.refused("after")
    bench("run")
    days = np.arange(0, len(DAYS) - 2, 5)
    rows = pd.DataFrame({"trade_date": DAYS[np.repeat(days, 2)], "symbol": ["a", "b"] * len(days)})
    lists = bench.out / "sealed/lists/main_0.parquet"
    rows.to_parquet(lists)
    first.keep(bench.first / "sealed/lists/everyone_0.parquet", lambda p: rows.to_parquet(p))
    names = [str(lists), str(bench.first / "sealed/lists/everyone_0.parquet")]
    asked, real_left_by = [], runner.Study.left_by

    def left_by(self, run, kind, name):
        asked.append((run, kind, name))
        return real_left_by(self, run, kind, name) if kind == "book" else Path(next(p for p in names if name in p))

    monkeypatch.setattr(runner.Study, "left_by", left_by)
    monkeypatch.setattr(published, "checked", lambda sealed, book: ({"initial_cash": first.CASH["everyone" if "everyone" in str(sealed) else "book"]}, pd.read_parquet(sealed / "nav.parquet")["nav"]))
    monkeypatch.setattr(published, "described", lambda home, books: {"books": sorted(books), "home": str(home)})
    monkeypatch.setattr(runner.Study, "pinned", lambda self, name: bench.first / name)
    store = SimpleNamespace(sessions=DAYS, symbols=pd.Index(["a", "b", "c"]), windows={2019: SimpleNamespace(test=(0, 0))})
    monkeypatch.setattr(runner.model, "Plain", lambda *folders: type("Made", (), {**vars(store), "__getitem__": lambda self, name: np.ones((3, len(DAYS)))})())
    monkeypatch.setattr(runner, "signal_days", lambda store, phase: days)
    monkeypatch.setattr(runner.Study, "columns", SimpleNamespace(raw=lambda days, name: np.array([[inputs.MISSING, 5, 7 if name == "bp" else 0]] * len(days)).T))
    monkeypatch.setattr(runner.second, "styles", lambda store, device, of: {name: np.arange(3 * len(DAYS)).reshape(3, -1) for name in of})
    given = {}
    monkeypatch.setattr(runner.hybrid_after, "style_returns", lambda store, days, values: given.update(values))
    monkeypatch.setattr(runner.hybrid_after, "on_styles", lambda excess, styles: {"mean": excess.mean()})
    monkeypatch.setattr(runner.hybrid_after, "by_size", lambda store, book, excess: {"days": len(book), "first": book[0].tolist()})
    before = bench.path.read_bytes()
    bench("after")
    said, verdict = first.read_json(bench.out / "after.json"), bench.new()[-1]
    assert bench.path.read_bytes() == before and said["net excess, pp a year"] == pytest.approx(verdict["metrics"]["net excess a year, pp"]) and said["verdict"]["record_hash"] == verdict["record_hash"]
    assert set(given) == set(runner.hybrid_after.STYLES) and np.isnan(given["value"][0]).all() and (given["value"][2] == 7).all()
    assert given["reversal"][1].tolist() == (len(DAYS) + days).tolist() and all(x.shape == (3, len(days)) for x in given.values())
    assert said["size"] == {"days": len(days), "first": [0, 1]} and said["indexes and futures"]["books"] == ["everyone_0_8", "main_0_8"]
    assert (runner.Study.run_id, "book", "main_0_8") in asked and (first.RUN_ID, "book", "everyone_0_8") in asked
    assert "there already" in bench.refused("after")


def test_a_rehearsal_has_no_afterwards(bench):
    bench.first_round()("pin")
    bench("run")
    assert "real in a rehearsal too" in bench.refused("after") and not (bench.out / "after.json").exists()


# -- what takes part ---------------------------------------------------------------------------------------------

def test_what_takes_part_is_said_with_a_reason(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(runner, "TAKES_PART", tmp_path / "part.json")
    monkeypatch.setattr(first, "DATA", tmp_path)
    with pytest.raises(runner.guard.Refused):
        runner.takes_part()
    assert "is missing" in capfd.readouterr().out
    for path in ("u0/h.parquet", "a", "b"):
        first.keep(tmp_path / path, lambda p: p.write_text("x"))
    good = {"items": {name: {"on": name in inputs.HOLDERS, "why": "gate"} for name in inputs.GATED}, "files": {"holders": "u0/h.parquet"}, "proofs": {"library": "a", "company": "a", "published": "b"}, "gates": {"company": "a", "published": "b"}}

    def ask(**more):
        runner.TAKES_PART.write_text(json.dumps({**good, **more}))
        return runner.takes_part()

    assert ask() == good and runner.switches() == {name: name in inputs.HOLDERS for name in inputs.GATED}
    items = good["items"]
    for wrong in ({"items": {**items, "inquiry": {"on": False, "why": " "}}}, {"items": {**items, "inquiry": {"on": 0, "why": "x"}}}, {"items": {**items, "new": {"on": True, "why": "x"}}},
                  {"items": {name: one for name, one in items.items() if name != "inquiry"}}, {"files": {}}, {"files": {"holders": "h", "news": "n"}}, {"proofs": {"library": "a", "published": "b"}}, {"gates": {"company": "a"}},
                  {"items": {**items, "inquiry": {"on": True, "why": "x"}}}):
        with pytest.raises(runner.guard.Refused):
            ask(**wrong)
    capfd.readouterr()
    with pytest.raises(runner.guard.Refused):                                            # everything it lacks at once
        ask(items={**{name: one for name, one in items.items() if name != "inquiry"}, "holders_change": {"on": True}}, files={}, proofs={"library": "gone"})
    said = capfd.readouterr().out
    assert all(what in said for what in ("item inquiry: \"on\"", "item inquiry: \"why\"", "file: holders", "proof: published", "proof: company", "gone is not under"))


def test_three_proofs_and_two_gates_are_read(tmp_path, monkeypatch):
    """Which columns each proof must name, which files it must be about, and that the gates are asked about the tables the study reads."""
    wanted = {inputs.COMPANY: ["bp", inputs.AGE], inputs.PUBLISHED: ["size"]}
    given = {"company items": tmp_path / "c/events.parquet", "published items": tmp_path / "p/manifest.json", "gates, company": tmp_path / "c/gates.json", "gates, published": tmp_path / "p/gates.json"}
    first.keep(given["company items"], lambda p: p.write_text("events"))
    first.keep_json(given["published items"], {"extra": {"file_sha256": {"size.npy": "9"}}})
    for name in runner.GATES:
        table = given[f"{name} items"]
        first.keep_json(given[f"gates, {name}"], {"passed": name == "company", "table": {"file": table.name, "sha256": first.hash_file(table)}, "gates": {"one": {"passed": True}}})
    for name in runner.PROOFS:
        first.keep_json(tmp_path / f"{name}.json", {"of": name})
    asked = []
    monkeypatch.setattr(first, "DATA", tmp_path)
    monkeypatch.setattr(first, "LIBRARY", {tmp_path / "f": ["factor"]})
    monkeypatch.setattr(runner, "features", lambda proofs=True: given)
    monkeypatch.setattr(runner, "takes_part", lambda: {"proofs": {name: f"{name}.json" for name in runner.PROOFS}})
    monkeypatch.setattr(inputs, "catalogue", lambda path: wanted)
    monkeypatch.setattr(runner.files, "proof", lambda said, folder, names, registered, repo, days: asked.append((said["of"], names, registered, days)))
    assert runner.shut_gates() == ["the gates of the published items: it has not passed"]
    study = SimpleNamespace(made_from={"inputs": {name: name for name in given}}, inputs=lambda: given)
    for name in runner.PROOFS:
        runner.Study.proven(study, name)
    assert [a[:2] for a in asked] == [("library", ["factor"]), ("company", ["bp", inputs.AGE]), ("published", ["size"])] and all(len(a[3]) == 4 for a in asked)
    assert asked[1][2]["c/events.parquet"] == "company items" and "p/size.npy" not in asked[1][2] and asked[2][2]["p/size.npy"] == "9"


def test_proofs_and_gates_are_inputs_of_the_study_and_not_of_the_calibration(tmp_path, monkeypatch):
    said = {"items": {}, "files": {}, "proofs": {name: f"{name}_proof.json" for name in runner.PROOFS}, "gates": {name: f"{name}_gates.json" for name in runner.GATES}}
    monkeypatch.setattr(runner, "takes_part", lambda: said)
    for name, file in (("company_items", "events"), ("published_items", "published")):
        monkeypatch.setitem(sys.modules, f"quantagent.factors.{name}", SimpleNamespace(FOLDER=file))
        monkeypatch.setattr(__import__("quantagent.factors", fromlist=["x"]), name, SimpleNamespace(FOLDER=file), raising=False)
    more = {name: path.name for name, path in runner.features().items() if name not in runner.features(proofs=False)}
    assert more == {"proof, library": "library_proof.json", "proof, company": "company_proof.json", "proof, published": "published_proof.json", "gates, company": "company_gates.json", "gates, published": "published_gates.json"}


@pytest.fixture
def opened(tmp_path):
    for name in ("run/store/close.npy", "run/store/y5.npy", "run/sealed/list", "other/book", "run/mine/new", "data/dataset.parquet", "data/panel.parquet"):
        first.keep(tmp_path / name, lambda p: pd.DataFrame({"a": [1]}).to_parquet(p))
    guard = runner.Opened(tmp_path / "run/store", tmp_path / "run/mine", (tmp_path / "other", tmp_path / "data/dataset.parquet"), (tmp_path / "data",))
    yield guard, tmp_path
    guard.on = False


def test_what_python_or_a_named_library_opens_is_refused_or_written_down(opened):
    import polars
    import pyarrow.dataset
    import pyarrow.parquet

    guard, folder = opened
    before = pyarrow.parquet.read_table, pyarrow.dataset.dataset, polars.read_parquet, polars.scan_parquet
    readers = [lambda p: p.read_bytes(), pd.read_parquet, lambda p: pyarrow.parquet.read_table(p), lambda p: pyarrow.dataset.dataset(str(p), format="parquet").to_table(), lambda p: polars.read_parquet(p),
               lambda p: polars.scan_parquet(p).collect(), lambda p: pyarrow.dataset.dataset(source=[str(p)], format="parquet")]
    (folder / "link").symlink_to(folder / "run/sealed/list")
    for read in readers:
        with guard as seen:
            for name in ("run/store/y5.npy", "run/sealed/list", "other/book", "data/dataset.parquet", "link"):
                with pytest.raises(PermissionError, match="before the registration"):
                    read(folder / name)
            seen.clear()
            for name in ("data/panel.parquet", "run/store/close.npy", "run/mine/new"):
                read(folder / name)
            assert seen == {str(folder / "data/panel.parquet"), str(folder / "run/store/close.npy")}
        read(folder / "other/book")                                                      # afterwards everything is as it was
    with guard, pytest.raises(PermissionError):
        pyarrow.dataset.dataset(str(folder / "data"))                                    # a folder with the labels in it
    assert before == (pyarrow.parquet.read_table, pyarrow.dataset.dataset, polars.read_parquet, polars.scan_parquet)


def test_the_calibration_closes_labels_ledger_and_every_audit_folder(tmp_path, monkeypatch):
    made = []

    def stop(*given):
        made.append(given)
        raise InterruptedError

    monkeypatch.setattr(runner, "Opened", stop)
    with pytest.raises(InterruptedError):
        runner.calibrate(SimpleNamespace(first=earlier.FIRST, out=tmp_path / "out"))
    assert made == [(earlier.FIRST.resolve() / "store", tmp_path / "out", (first.LABELS, first.LEDGER, earlier.FIRST.parent), (first.DATA,))] and earlier.FIRST.parent.name == "cycle33"


def test_the_folder_of_the_calibration_opens_nothing_else(tmp_path, monkeypatch, capfd):
    """Everything under --out is exempt from the guard, so nothing closed may lie there."""
    audits, data = tmp_path / "audits/cycle33", tmp_path / "data"
    for path in (audits / "first/store/x", audits / "first/sealed/y", audits / "second/sealed/y", data / "gold/labels", tmp_path / "state/ledger", audits / "mine/inputs/z"):
        first.keep(path, lambda p: p.write_text("x"))
    (tmp_path / "link").symlink_to(audits / "first")
    (tmp_path / "way").symlink_to(data)
    asked = []
    monkeypatch.setattr(first, "LABELS", tmp_path / "way/gold/labels")
    monkeypatch.setattr(first, "LEDGER", tmp_path / "state/ledger")
    monkeypatch.setattr(earlier, "FIRST", audits / "first")
    monkeypatch.setattr(runner, "_calibrate", lambda args, opened: asked.append(args.out))
    shut = [audits / "first", audits / "first/store", audits / "first/sealed", audits / "first/new", audits, tmp_path, data, data / "gold", tmp_path / "state", tmp_path / "link", audits / "first/../first"]
    others = [audits / "second", audits / "second/sealed", audits / "second/sealed/y"]
    for out in shut + others:
        with pytest.raises(runner.guard.Refused):
            runner.calibrate(SimpleNamespace(first=audits / "first", out=out))
        assert ("something that no calibration made" if out in others else "or a closed file") in capfd.readouterr().out
    fine = [audits / "new", audits / "mine", tmp_path / "elsewhere"]
    for out in fine:
        runner.calibrate(SimpleNamespace(first=audits / "first", out=out))
    assert asked == fine


# -- its own steps ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """The steps of the test year 2019 as the study runs them, on the processor, with small nets."""
    folder = tmp_path_factory.mktemp("steps")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inputs, "STATE_HISTORY", 200)
        made = world.study(folder / "first/store")
        days = {str(made.sessions[made.windows[2019].test[0] + n].date()).replace("-", ""): 2019 for n in (-170, 60)}
        for name in ("y60", "exit60"):
            (folder / "out/store").mkdir(parents=True, exist_ok=True)
            shutil.move(made.folder / f"{name}.npy", folder / f"out/store/{name}.npy")
        store, whole = model.Plain(made.folder, folder / "out/store"), world.sources(made)
        texts = ["rank(ts_mean(ret1, 5))"]
        before = steps.scores(steps.Training(steps.Store(made.folder), 2019, "cpu"), {"main": texts})
        first.keep_json(folder / "first/sealed/found/2019.json", {"main": {"accepted": [{"text": t} for t in texts]}})
        first.keep(folder / "first/sealed/scores/2019.npz", lambda p: np.savez(p, **before))
        pinned = {f"sealed/{name}": first.hash_file(folder / f"first/sealed/{name}") for name in ("found/2019.json", "scores/2019.npz")}

        def values(which):
            path = folder / f"{which}.parquet"
            if which == "library":
                pd.read_parquet(store.folder / "library.parquet", filters=[("trade_date", "in", [pd.Timestamp(day) for day in days])]).to_parquet(path)
                return path
            table = world.tables(store).values[inputs.PUBLISHED if which == "published" else inputs.COMPANY]
            names = list(table)
            start = int(store.sessions.searchsorted(runner.TRAINING_FROM))
            pd.concat([pd.DataFrame({"symbol": store.symbols, "trade_date": pd.Timestamp(day), **{n: table[n][:, store.sessions.get_loc(pd.Timestamp(day)) - start] for n in names}}) for day in days]).to_parquet(path)
            return path

        for module, name, value in ((runner, "KNOWN", days), (runner, "tables", lambda store, last=None: world.tables(store, last)), (runner, "sources", lambda: whole), (runner, "switches", lambda: world.ON),
                                    (runner.files, "fields_until", lambda data, flows, calendar, day: world.fields(store, int(store.sessions.get_loc(day)))), (first, "LIBRARY", {store.folder / "library.parquet": world.LIBRARY}),
                                    (runner.Study, "proven", lambda self, which: values(which)), (runner.Study, "problems", lambda self: []),
                                    (model.nets.GruSettings, "__init__", lambda self, layers=1, hidden=4, rate=1e-3, batch=400, epochs=2, patience=1, cut=3.0: self.__dict__.update(
                                        layers=layers, hidden=hidden, rate=rate, batch=batch, epochs=epochs, patience=patience, cut=cut))):
            patch.setattr(module, name, value)
        patch.setattr(model.gru_year, "__defaults__", (None, nets.GruSettings()))
        patch.setattr(model.gru_twice, "__defaults__", (nets.GruSettings(),))
        chosen = SimpleNamespace(small=nets.Settings(0.01, 1e-5, 512, 2, 3, (6, 4)), small_blocks=(1, 10), gru_blocks=(2, 10), problems=())
        patch.setattr(runner.Study, "chosen", chosen)

        def study(**more):
            args = SimpleNamespace(rehearsal=SEED, ledger=folder / "ledger.jsonl", out=folder / "out", first=folder / "first", device="cpu", made_from=None, command="step", because=None, name=None, calibration=folder / "none.json")
            out = runner.Study(SimpleNamespace(**{**vars(args), **more}))
            first.keep_json(out.pins, {"folder": "sealed/attempt1", "files": pinned})
            return out

        one = study()
        one.make_inputs()
        for day in days:
            one.make_known(int(day))
        one.make_gru(2019)
        one.make_year(2019)
        one.make_again(2019)
        yield study, folder / "out", days, patch


def test_the_steps_leave_their_controls_and_scores(small):
    study, out, days, _ = small
    found = first.read_json(out / "sealed/found/2019.json")
    assert set(found["control 1"]) == {"main", "ridge"} and found["control 3"] == list(days) and all(found["control 6"].values()) and set(found["fits"]) == set(model.MODELS) - {"no_nets"}
    assert all(first.read_json(out / "sealed/gru/2019.json")["control 6"].values())
    with np.load(out / "sealed/scores/2019.npz") as own:
        assert set(own.files) == {*model.MODELS, *(f"main_{learner}" for learner in model.LEARNERS)}
        cells = own["main"].size
    assert first.read_json(out / "sealed/again/2019.json") == {"the same bits in every cell": dict.fromkeys(["gru", "main", *(f"main_{learner}" for learner in model.LEARNERS)], cells)}
    assert set(study().made("year_2019")) == {"sealed/found/2019.json", "sealed/scores/2019.npz"} and len(study().made("inputs")) == 12
    study().make_second(2019)                                                            # every model a second time
    with np.load(out / "sealed/second/2019.npz") as again, np.load(out / "sealed/scores/2019.npz") as own:
        assert all(np.array_equal(own[name], again[name]) for name in own.files) and set(again.files) - set(own.files) == {"gru"}


def test_two_whole_fits_of_a_rehearsal_are_compared(small, monkeypatch, capfd):
    study, out, _, _ = small
    monkeypatch.setattr(runner, "TEST_YEARS", (2019,))
    done = []
    monkeypatch.setattr(runner.Study, "child", lambda self, step: done.append(step) or self.make_second(2019))
    with pytest.raises(runner.guard.Refused):
        study().twice()                                                                  # the rehearsal has not ended
    first.keep_json(out / "done/lists.json", {})
    with pytest.raises(SystemExit) as stop:
        study().twice()
    assert stop.value.code == 0 and done == ["second_2019"] and capfd.readouterr().out.count("0 of") == 10
    refit = runner.Study.refit
    monkeypatch.setattr(runner.Study, "refit", lambda self, *a: {name: x + (1e-7 if name == "no_own" else 0) for name, x in refit(self, *a).items()})
    with pytest.raises(SystemExit) as stop:
        study().twice()
    assert stop.value.code == 5 and "DOES NOT REPEAT ITSELF" in capfd.readouterr().out


def test_the_calibration_reads_no_label_and_can_be_resumed(small, monkeypatch, capfd, tmp_path):
    """The command itself, on a folder in which every label is a file that cannot be read as one."""
    study, out, _, _ = small
    folder = tmp_path / "first/store"
    folder.mkdir(parents=True)
    for path in study().store.folder.iterdir():
        (folder / path.name).write_text("not to be read") if path.name.startswith(("y", "exit")) else (folder / path.name).symlink_to(path)
    calls, make = [], runner.calibration.one_setting
    for name, value in (("GRID", tuple(nets.Settings(0.01, l1, 2048, 2, 2, (6, 4)) for l1 in (0.0, 1e-4))), ("NOISE", (1, 2, 3)), ("AGAIN", (4, 5, 6)),
                        ("one_setting", lambda *a: calls.append(1) or make(*a))):
        monkeypatch.setattr(runner.calibration, name, value)
    (tmp_path / "items").write_text("x")
    shut = ["the gates of the company items: it has not passed"]
    monkeypatch.setattr(runner, "shut_gates", lambda: shut)
    monkeypatch.setattr(runner, "features", lambda proofs=True: {"company items": tmp_path / "items"} | ({"proof, library": tmp_path / "none"} if proofs else {}))
    monkeypatch.setattr(nets, "GRU_BLOCKS", (2,))
    monkeypatch.setattr(nets, "SMALL_BLOCKS", (1, 10))
    monkeypatch.setattr(nets, "HALVED", {(2,): (2,), (1, 10): (1,)})
    monkeypatch.setattr(runner.calibration.calibrate, "__defaults__", (nets.GruSettings(),))
    command = ["calibrate", "--out", str(tmp_path / "out"), "--first", str(tmp_path / "first"), "--device", "cpu", "--calibration", str(tmp_path / "said.json")]
    with pytest.raises(runner.guard.Refused):
        runner.main(command)
    assert "gates of the company" in capfd.readouterr().out and not (tmp_path / "out").exists()
    shut.clear()
    runner.main(command)
    said = first.read_json(tmp_path / "said.json")
    assert calls == [1, 1] and set(said["inputs"]) == {"company items"} and set(said["code"]) == set(runner.LEARNED_BY) and len(said["drawn"]) == 10
    shown = capfd.readouterr().out
    assert "hours on the card" in shown and "the signal itself" in shown
    opened = {Path(path).name for path in said["opened"]}
    assert {"universe.npy", "library_2016.npy", "close.npy", "sessions.parquet"} <= opened and not any(name.startswith(("y", "exit")) for name in opened)
    assert {Path(path).parent for path in said["opened"]} == {folder}
    runner.main(command)
    assert calls == [1, 1] and first.read_json(tmp_path / "said.json") == said
    (tmp_path / "items").write_text("y")                                                 # a corrected input: everything once more
    runner.main(command)
    assert calls == [1] * 4


def test_what_was_not_known_then_stops_the_day(small, monkeypatch):
    study, out, days, _ = small
    day, fields = int(list(days)[1]), world.fields

    def wrong_fields(store, last, without=()):
        out = fields(store, last, without)
        out.values["vwap"][3, -2] += 1
        return out

    with monkeypatch.context() as patch:
        patch.setattr(world, "fields", wrong_fields)
        with pytest.raises(ValueError, match=r"control 3: these fields .*'vwap': 1"):
            study().make_known(day)
    with monkeypatch.context() as patch:
        library = runner.files.library_on
        patch.setattr(runner.files, "library_on", lambda *a: (library(*a)[0], {"another rank": ["factor_2"], "another value, the same ranks": []}))
        with pytest.raises(ValueError, match="these factors .*factor_2"):
            study().make_known(day)
    with monkeypatch.context() as patch:
        grid = runner.files.grid_on
        patch.setattr(runner.files, "grid_on", lambda files_, *a: -grid(files_, *a) if "published" in str(next(iter(files_))) else grid(files_, *a))
        with pytest.raises(ValueError, match=r"these inputs .*\['turnover_20', 'beta_250'\]"):
            study().make_known(day)
        patch.setattr(runner.files, "grid_on", lambda files_, *a: -grid(files_, *a) if "company" in str(next(iter(files_))) else grid(files_, *a))
        with pytest.raises(ValueError, match=r"these inputs .*'ep_ttm'"):
            study().make_known(day)


def test_a_second_fit_tells_an_unsteady_card_from_a_leak(small, monkeypatch):
    study, _, _, _ = small
    refit = runner.Study.refit

    def shifted(when):
        def one(self, year, garbled, models):
            now = refit(self, year, garbled, models)
            return {**now, "main_small": now["main_small"] + 1e-7} if when(garbled) else now
        return one

    for when, why in ((lambda garbled: garbled is not None, "control 6: other labels .*main_small"), (lambda garbled: True, "control 4: the card does not repeat itself")):
        monkeypatch.setattr(runner.Study, "refit", shifted(when))
        with pytest.raises(ValueError, match=why):
            study().make_again(2019)


def test_the_inputs_step_stops_on_another_calibration(small, monkeypatch):
    study, out, _, _ = small
    monkeypatch.setattr(runner.Study, "chosen", SimpleNamespace(problems=("the calibration did not know these items: ['x']",)))
    with pytest.raises(ValueError, match="did not know these items"):
        study().make_inputs()
