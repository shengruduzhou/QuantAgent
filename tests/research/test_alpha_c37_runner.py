"""Runner of the hybrid model: what must be there before it starts, what stops it, and its own steps on a small made-up market.

The order of the ledger, the seals and the corrections are the code of the earlier rounds; see ``test_alpha_c33_runner`` and ``test_alpha_c34_runner``.
"""
from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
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
CODE = {name: runner.digest_of(name) for name in (*runner.FITTED_BY, runner.OF_THIS_FILE)}
PRICES = hashlib.sha256(b"prices").hexdigest()
DAYS, SEED = pd.bdate_range("2019-01-09", "2025-08-29"), 3
ORDERS = pd.DataFrame({"trade_date": DAYS[1], "symbol": ["a", "b"], "side": "BUY", "filled_quantity": [10_000, 20_000]})
PHASES, YEARS = first.PHASES, runner.TEST_YEARS


class Bench:
    """A finished first round of stand-ins, a calibration, and children that write what the steps would."""

    def __init__(self, tmp_path, monkeypatch, capfd):
        self.tmp, self.out, self.first, self.path, self.capfd = tmp_path, tmp_path / "out", tmp_path / "first", tmp_path / "ledger.jsonl", capfd
        self.error = "ValueError: control 6: main_0 earned 23.47%"
        self.real, self.extra, self.fails, self.calls, self.unlike, self.problems, self.shut, self.unproven, self.other_price, self.lines, self.twice, self.not_named = False, 20.0, "", [], [], [], [], [], 0, "", {}, []
        for module, name, value in ((first, "LEDGER", self.path), (first, "CHECKS", {}), (runner, "DOC", tmp_path / "text.md"), (earlier, "FIRST", self.first), (runner, "PINS", tmp_path / "pins_of_the_study.json"),
                                    (earlier, "STORE", tmp_path / "store.json"), (runner, "CALIBRATION", tmp_path / "calibration.json"), (runner, "features", lambda proofs=True: {"company items": tmp_path / "items", "takes part": tmp_path / "part"}),
                                    (runner, "shut_gates", lambda: self.shut), (runner, "not_named", lambda given: self.not_named), (runner, "wanted_items", lambda: ["an item"]), (runner, "TWICE", tmp_path / "twice.json"), (runner, "machine", lambda device: {"device": device, "card": "a card" if device == "cuda" else None, "versions": {"numpy": "1"}}),
                                    (runner.second, "valued", lambda store, phase: DAYS), (runner.guard, "sealed", self.child),
                                    (runner.result, "DRAWS", 2_000), (first, "current_git_hash", lambda: "abc"), (third, "still_running", lambda out: [])):
            monkeypatch.setattr(module, name, value)
        self.not_final = runner.Study.not_final
        monkeypatch.setattr(runner.Study, "not_final", lambda study: self.unlike)
        monkeypatch.setattr(runner.Study, "not_proven", lambda study: self.unproven)
        monkeypatch.setattr(first, "DATA", tmp_path / "data")
        self.steps = [tmp_path / "data" / path for path in runner.STEPS_DIFFER.values()]
        rows = pd.DataFrame([("a", DAYS[50], 2.0, 1.5, "second"), ("b", DAYS[60], 2.0, 1.0, "ours"), ("b", DAYS[70], 1.0, np.nan, "none")], columns=list(runner.hybrid_after.STEP_COLUMNS))
        first.keep(self.steps[0], lambda p: rows.to_parquet(p))
        self.steps[1].write_text(first.hash_file(self.steps[0]))
        monkeypatch.setattr(runner.calibration, "read", lambda said, items: SimpleNamespace(problems=self.problems + ([] if items == ["an item"] else ["asked about other items"])))
        monkeypatch.setattr(first.Study, "inputs", lambda study: {"labels": tmp_path / "labels", "quarantine": tmp_path / "windows"})
        for name in ("items", "labels", "windows", "part"):
            (tmp_path / name).write_text(name)
        self.calibrated()
        run = first.subprocess.run
        monkeypatch.setattr(first.subprocess, "run", lambda c, **k: SimpleNamespace(stdout="") if c[:2] == ["git", "status"] else run(c, **k))
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)

    def calibrated(self, **more):
        """What ``calibrate`` leaves, made with the files that are there now."""
        said = {"inputs": {"company items": first.hash_file(self.tmp / "items"), "gone since": "7", "takes part": "written before the proofs were"}, "code": CODE, "made on": {**runner.machine("cuda"), "store": {"close.npy": PRICES}}}
        first.keep_json(self.tmp / "calibration.json", {**said, **more})

    def two_runs(self, inputs):
        cells = {str(year): {name: {"compared": 7, "differ": 0, "largest": 0.0} for name in runner.Study.refitted()} for year in YEARS}
        first.keep_json(runner.TWICE, {**runner.machine("cuda"), "commit": "abc", "store": {"close.npy": PRICES}, "inputs": inputs, "code": CODE, "cells": cells, **self.twice})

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
                ORDERS.to_parquet(folder / name / "trades.parquet")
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
        rows = {"first round": runner.PINS, "calibration": runner.CALIBRATION, "company items": self.tmp / "items", "takes part": self.tmp / "part", "labels": self.tmp / "labels", "quarantine": self.tmp / "windows"}
        self.two_runs({name: first.hash_file(p) for name, p in rows.items() if name != "first round"} | {"first round": "that of the rehearsal"})
        rows |= dict(zip(runner.STEPS_DIFFER, self.steps))
        rows["control 4"] = runner.TWICE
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
            (folder / "log.txt").write_text(f"Traceback (most recent call last):\n{self.error}\n")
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
            ORDERS.to_parquet(folder / "trades.parquet")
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
    assert set(said["net values"]) == {*runner.TRIALS, "first_0_8"} and said["grade"] == "searched_validation" and set(said["limits of section 10"]["of each step"]) == {*STEPS, "books"}
    more = TrialLedger(bench.path).family_count(runner.FAMILY_SLOW_FUNDAMENTALS)                                 # the trials on the company items, which every ledger begins with
    (name, wider), = ((name, x) for name, x in said["described"].items() if name.startswith("deflated"))
    log = lambda who: first.result.daily_log(bench.nav(who, 0, 8, 20.0)["nav"], first.CASH["everyone" if who == "everyone" else "book"])  # noqa: E731
    excess = first.result.difference(log("main"), log("everyone"))
    assert more >= 77 and f"N = {said['trials'] + more}," in name and wider == pytest.approx(first.result.deflated(excess, said["trials"] + more), abs=1e-12)
    assert wider < first.result.deflated(excess, said["trials"]) or wider == 1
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
    bench.shut, bench.not_named = [], ["published items is another file than alpha_c37_takes_part.json names"]
    assert "another file than" in bench.refused("run")
    bench.not_named, bench.unproven = [], ["library: the proof that a builder does not look ahead cannot be used"]
    assert "does not look ahead" in bench.refused("run")
    bench.unproven = []
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=19.9e9))
    assert "19.9 GB" in bench.refused("run")
    monkeypatch.undo()
    assert bench.calls == [] and bench.new() == []


def test_the_calibration_is_about_these_files_this_code_and_the_card(bench):
    bench.first_round(real=True).ended()("pin")
    said, name = first.read_json(bench.tmp / "calibration.json"), "src/quantagent/research/hybrid_model.py"
    made = said["made on"]
    for more, why in (({"inputs": {"company items": "7"}}, "another file: company items"), ({"code": {**CODE, name: "2"}}, f"another {name}, and section 11"), ({"made on": {**made, "device": "cpu", "card": None}}, "made on cpu, not on the card"),
                      ({"made on": {**made, "card": "another card"}}, "made on another card, not on the card of this study, a card"), ({"made on": {**made, "card": None}}, "made on cuda, not on the card of this study"),
                      ({"code": {**CODE, runner.OF_THIS_FILE: "2"}}, f"another {runner.OF_THIS_FILE}, and section 11"), ({"code": {n: d for n, d in CODE.items() if n != runner.OF_THIS_FILE}}, "which code it was made with"),
                      ({"made on": {**made, "versions": {"numpy": "2"}}}, "other versions: ['numpy']"), ({"made on": {**made, "store": {"close.npy": "7"}}}, "another store: ['close.npy']"),
                      ({"made on": {**made, "store": {}}}, "another store: ['close.npy']"), ({"code": {n: d for n, d in CODE.items() if n != name}}, f"which code it was made with: ['{name}']")):
        bench.calibrated(**more)
        assert why in bench.write().refused("run") and len(bench.study().problems()) == 1
    assert bench.new() == []                                                             # none of it after the start
    bench.calibrated(code={**CODE, name: "2"})
    for line, why in ((f"`{name}`：只改了说明文字，人造数据上改动前后得分逐位相同", "as it is now"), (f"`{name}`（{'0' * 12}）：只改了说明文字，得分逐位相同", "as it is now"), (f"`{name}`（{CODE[name][:12]}）：只改了说明文字", "same bits before and after"),
                      (f"`{name}`（{CODE[name][:12]}）：", "as it is now"), (f"照 `{name}`（{CODE[name][:12]}）：得分逐位相同", "as it is now")):
        bench.lines = line
        (found,) = bench.write().study().problems()
        assert why in found, line
    bench.lines = f"`{name}`（{CODE[name][:12]}）：只改了说明文字，人造数据上改动前后得分逐位相同"
    bench.write()("run")


def test_a_second_change_after_the_line_is_refused(bench, monkeypatch, tmp_path):
    """The line of section 11 excuses one file as it was read by who wrote it, no later one."""
    repo, name = tmp_path / "repo", "src/a.py"
    first.keep(repo / name, lambda p: p.write_text("one"))
    monkeypatch.setattr(runner, "REPO", repo)
    study, was = bench.first_round(real=True).ended().study(), first.hash_file(repo / name)

    def ask(scores=False):
        return study.changed_since({name: was}, "x was made with", scores=scores)

    def line(reason):
        bench.lines = f"`{name}`（{(first.hash_file(repo / name) if (repo / name).exists() else '不在了')[:12]}）：{reason}"
        bench.write()

    assert ask() == ask(scores=True) == []
    (repo / name).write_text("two")
    assert len(ask()) == 1
    line("改了一句说明")
    assert ask() == [] and "same bits" in ask(scores=True)[0]                            # what a calibration or two runs were made with wants more than a reason
    line("改了一句说明；人造数据上逐位相同")
    assert ask(scores=True) == []
    (repo / name).write_text("three")
    assert first.hash_file(repo / name)[:12] in ask()[0] and len(ask(scores=True)) == 1
    (repo / name).unlink()
    assert len(ask()) == 1
    line("已删去")
    assert ask() == []
    (repo / name).write_text("four")
    line("更正了程序的错误")
    bench.entry(runner.Study.run_id, "start", {}, "started")                             # after the start both are registered inputs: a corrected error needs its reason
    assert ask(scores=True) == []


def test_an_item_that_the_calibration_did_not_know_is_found_before_the_start(monkeypatch):
    """The columns that this study would build are those it asks the calibration about; what had too little coverage then is no news."""
    monkeypatch.setattr(runner, "switches", lambda: {**world.ON, "inquiry": False})
    monkeypatch.setattr(runner, "dropped", lambda: ["sue", "season_23"])
    monkeypatch.setattr(inputs, "catalogue", lambda path: {inputs.COMPANY: ["bp", "sue"], inputs.PUBLISHED: ["size", "season_23"]})
    wanted = runner.wanted_items()
    assert {"bp", "size", "news_u28", *inputs.columns({**world.ON, "inquiry": False})} == set(wanted) | {"news_u28"} and "inquiry" not in wanted


def test_the_calibration_names_all_the_code_that_decides_it():
    own = {"hybrid_nets", "hybrid_model", "hybrid_calibration", "hybrid_inputs", "hybrid_sources", "alpha_steps", "alpha_study", "alpha_second", "model_comparison", "judge", "fields", "formula", "formula_engine", "library", "company_fields",
           "published_items", "company_items", "evaluation", "performance", "slow_characteristics", "minute_bars", "industry_sw", "share_capital"}
    assert {Path(name).stem for name in runner.LEARNED_BY} == own and all(len(digest) == 64 for digest in runner.learned_by().values())
    assert set(runner.learned_by()) == {*runner.LEARNED_BY, runner.OF_THIS_FILE}
    assert {Path(name).stem for name in runner.FITTED_BY} - own == {"label_contract", "gold_bridge", "execution_panel", "alpha_c37"}


def test_nothing_starts_without_the_record_of_two_runs(bench, monkeypatch):
    """Control 4: on the card, whole, and for the code and the inputs of the registration."""
    bench.first_round(real=True).ended()("pin")
    bench.write()
    said, study = first.read_json(runner.TWICE), bench.study()
    assert study.problems() == [] and study.made_from["inputs"]["control 4"] == first.hash_file(runner.TWICE)

    def ask(**more):
        bench.twice = more
        bench.write()
        return bench.study().problems()

    cells, name = said["cells"], "scripts/alpha_c37.py"
    for more, why in (({"device": "cpu"}, "another device: cpu"), ({"card": "another"}, "another card"), ({"versions": {"numpy": "2"}}, "another versions"), ({"inputs": {**said["inputs"], "labels": "7"}}, "another file: labels"),
                      ({"inputs": {n: d for n, d in said["inputs"].items() if n != "calibration"}}, "another file: calibration"), ({"store": {"close.npy": "7"}}, "another store of the first round: ['close.npy']"), ({"store": None}, "another store of the first round: ['close.npy']"),
                      ({"store": {"close.npy": PRICES, "volume.npy": "7"}}, "another store of the first round: ['volume.npy']"), ({"cells": {y: one for y, one in cells.items() if y != "2020"}}, "every model of every year"),
                      ({"cells": {**cells, "2020": {n: one for n, one in cells["2020"].items() if n != "no_own"}}}, "every model of every year"), ({"cells": {**cells, "2020": {**cells["2020"], "main": {"compared": 0, "differ": 0, "largest": 0.0}}}}, "every model of"),
                      ({"code": {**CODE, name: "7"}}, f"another {name}, and section 11"), ({"code": {n: d for n, d in CODE.items() if n != name}}, f"which code they were made with: ['{name}']")):
        assert len(found := ask(**more)) == 1 and why in found[0], (more, found)
    bench.lines = f"`{name}`（{CODE[name][:12]}）：只改了一句打印的话，人造数据上得分逐位相同"
    assert ask(code={**CODE, name: "7"}) == []
    differs = {"compared": 7, "differ": 1, "largest": 1.23456e-7}
    bench.lines, unsteady = "", {"cells": {**cells, "2021": {**cells["2021"], "main_gru": differs, "main": {**differs, "differ": 3}}}}
    both = ["2021 年 main_gru 1 格不同（共 7 格），最大相差 1.2e-07", "2021 年 main 3 格不同（共 7 格），最大相差 1.2e-07"]
    assert set(runner.unsteady(unsteady["cells"])) == set(both)
    for line in ("", runner.NOT_THE_SAME, runner.NOT_THE_SAME + "GRU 的这一步没有可重复的实现", f"{runner.NOT_THE_SAME}{both[0]}；试过：另一种实现", f"{runner.NOT_THE_SAME}{both[0]}；{both[1].replace('3 格', '2 格')}；试过：另一种实现",
                 f"另有 {both[0]}；{both[1]}；试过：另一种实现"):                                                                        # each model, with its year, number and largest difference
        bench.lines = line
        (found,) = ask(**unsteady)
        assert "did not give the same bits" in found and "main" in found, line
    bench.lines = f"{runner.NOT_THE_SAME}{'；'.join(both)}；{runner.TRIED}"
    assert "what was tried" in ask(**unsteady)[0]
    bench.lines += "把这一步放到处理器上，结果仍不同"
    assert ask(**unsteady) == []
    bench.twice = {}
    bench.write()
    runner.TWICE.unlink()
    assert any("no record that every fit gives the same bits twice" in one for one in bench.study().problems())
    assert bench.new() == []


def test_a_file_of_the_first_round_that_is_another_one_now_is_refused(bench):
    """Every use of a file of the first round asks for its hash: formulas, scores, the benchmark's books, its list."""
    bench.first_round(real=True).ended()("pin")
    bench.write()
    study = bench.study()
    for name in ("sealed/found/2020.json", "sealed/scores/2020.npz", "store/close.npy", "sealed/attempt1/everyone_0_8/nav.parquet"):
        path = bench.first / name
        before = path.read_bytes()
        assert study.pinned(name) == path
        path.write_bytes(before + b" ")
        with pytest.raises(runner.guard.Refused):
            study.pinned(name)
        if "found" in name:
            with pytest.raises(runner.guard.Refused):
                study.texts(2020)
        if "close" in name:
            with pytest.raises(runner.guard.Refused):
                study.make_store()
        path.write_bytes(before)
    assert study.texts(2020) == ["rank(ts_mean(ret1, 5))"] and "sealed/attempt1/everyone_0_8/trades.parquet" in first.read_json(runner.PINS)["files"]


def test_the_list_of_price_steps_is_whole_before_the_start(bench):
    bench.first_round(real=True).ended()("pin")
    assert bench.write().study().problems() == []
    whole = bench.steps[0].read_bytes()
    bench.steps[0].write_bytes(whole + b" ")
    assert "does not give price steps that differ" in bench.refused("run") and "does not name this" in bench.write().refused("run")
    bench.steps[0].unlink()
    assert "cannot be used" in bench.write().refused("run") and bench.new() == []


def test_another_folder_device_or_calibration_is_refused(bench):
    bench.first_round(real=True).ended()("pin")
    bench.write()
    for wrong in ({"device": "cpu"}, {"first": bench.tmp / "elsewhere"}, {"calibration": bench.tmp / "other.json"}):
        with pytest.raises(runner.guard.Refused):
            bench.study(**wrong)


def test_a_machine_without_a_card_has_no_name_of_one(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    said = runner.machine("cuda")
    assert (said["device"], said["card"]) == ("cuda", None) and said["versions"]["torch"].split("+")[0] == torch.__version__.split("+")[0]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("fails", ["known_20190426", "gru_2020", "year_2021", "again_2019"])
def test_a_control_that_does_not_hold_leaves_no_price(bench, monkeypatch, fails):
    bench.first_round()("pin")
    bench.fails = fails
    with pytest.raises(SystemExit) as stop:
        bench("run")
    said = bench.capfd.readouterr().out
    assert stop.value.code == 4 and "cause: ValueError: control #: main_0 earned #" in said and not set(bench.calls) & set(runner.TRIALS)
    assert [(r["trials"], r["verdict"]) for r in bench.new()][1:] == [(11, bench.new()[1]["verdict"]), (0, "STOPPED")]
    assert bench.new()[-1]["metrics"] == {"at": fails, "why": "ValueError: control #: main_0 earned #"}                      # section 1: the ledger has the reason, without a figure
    bench.fails, bench.calls, kept = "", [], len(bench.new())
    assert "find its error, correct it" in bench.refused("run") and bench.calls == [] and len(bench.new()) == kept                    # section 12: not once more as it is
    code = runner.Study.code
    monkeypatch.setattr(runner.Study, "code", lambda study: {**code(study), "src/corrected.py": "1"})
    assert "give --because REASON" in bench.refused("run")
    bench("run", "--because", "对照 6 的比较写错了")
    assert bench.new()[kept]["verdict"] == "corrected" and bench.calls[0] == STEPS[0] and len(bench.calls) == len(STEPS) + 12        # after a correction every step once more


def test_what_has_nothing_to_do_with_the_result_is_started_again_as_it_is(bench):
    """Too little memory: section 12 lets the unchanged program go on, and what was finished is not done again."""
    bench.first_round()("pin")
    bench.fails, bench.error = "year_2021", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.1 GiB"
    with pytest.raises(SystemExit):
        bench("run")
    assert bench.new()[-1]["metrics"] == {"at": "year_2021", "why": "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate # GiB"}
    bench.fails, bench.calls = "", []
    bench("run")
    assert bench.calls[0] == "year_2021" and len(bench.calls) == len(STEPS) - STEPS.index("year_2021") + 12


@pytest.fixture
def heard():
    """No signal is ignored, though the tests themselves may run under nohup."""
    before = {number: signal.signal(number, own) for number, own in ((signal.SIGTERM, signal.SIG_DFL), (signal.SIGHUP, signal.SIG_DFL), (signal.SIGINT, signal.default_int_handler))}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)


@pytest.mark.usefixtures("heard")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT", "SIGKILL"])
def test_a_run_that_is_ended_from_outside_is_in_the_ledger(bench, monkeypatch, name):
    """The signal comes in the middle of a step. Who is killed outright cannot say so, the next start does: what lay on the disk in that moment is put back."""
    bench.first_round()("pin")
    child, then = bench.child, {}

    def ended(command, folder):
        if command[4] != "gru_2020":
            return child(command, folder)
        shutil.copytree(bench.out, bench.tmp / "then")
        then.update((path, path.read_bytes()) for path in bench.tmp.glob("ledger*") if path.is_file())
        os.kill(os.getpid(), signal.SIGTERM if name == "SIGKILL" else signal.Signals[name])
        time.sleep(5)

    monkeypatch.setattr(runner.guard, "sealed", ended)
    with pytest.raises(KeyboardInterrupt if name == "SIGINT" else runner.Ended):
        bench("run")
    if name == "SIGKILL":
        shutil.rmtree(bench.out)
        shutil.copytree(bench.tmp / "then", bench.out)
        for path, content in then.items():
            path.write_bytes(content)
        assert "STOPPED" not in [r["verdict"] for r in bench.new()] and (bench.out / "running.json").exists()
    else:
        assert not (bench.out / "running.json").exists()
    monkeypatch.setattr(runner.guard, "sealed", child)
    bench.calls = []
    bench("run")
    assert [r["metrics"] for r in bench.new() if r["verdict"] == "STOPPED"] == [{"at": "gru_2020", "why": {"SIGKILL": runner.NO_REASON, "SIGINT": "KeyboardInterrupt: "}.get(name, f"Ended: ended by {name}")}]
    assert not (bench.out / "running.json").exists() and bench.calls[0] == "gru_2020" and bench.new()[-1]["trial_id"] == "ALPHA_C37:hybrid:verdict#1"


def test_the_signals_are_as_before_afterwards_and_one_that_is_ignored_stays_so():
    before = signal.getsignal(signal.SIGTERM)
    hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with runner.ended_by_signals():
            os.kill(os.getpid(), signal.SIGHUP)                                          # as under nohup
            with pytest.raises(runner.Ended, match="SIGTERM"):
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(1)
        assert signal.getsignal(signal.SIGTERM) == before and signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, hup)


def test_a_file_that_the_verdict_needs_is_missed_before_the_books(bench, monkeypatch):
    """The books take hours; whether there is something to compare them with is asked before the start and once more before them."""
    bench.first_round(real=True).ended()("pin")
    run, folder = runner.BEFORE_THIS["ALPHA_C34"], bench.tmp / "second/sealed/attempt1"
    path = folder / "main_0_8/nav.parquet"
    first.keep(path, lambda p: bench.nav("main", 0, 8, 5).to_parquet(p))
    bench.entry(run, "verdict", {"folder": str(folder), "net values": {"main_0_8": first.hash_file(path)}}, "CANNOT TELL")
    bench.entry(run, "books", {"lists": {}}, "started")
    bench.write()
    assert bench.study().not_there() == [] and bench.study().last_with_a_book()[0] == "ALPHA_C34"
    whole = path.read_bytes()
    for lost in (lambda: path.unlink(), lambda: path.write_bytes(b"x")):
        lost()
        assert "a book of the newest round before this is missing or another one now" in bench.refused("run") and bench.new() == []
        path.write_bytes(whole)
    reached = runner.Study.reached
    own = bench.first / "sealed/attempt1/everyone_2_8/nav.parquet"

    def gone_meanwhile(study, where):
        reached(study, where)
        if where == "books":
            own.unlink()

    monkeypatch.setattr(runner.Study, "reached", gone_meanwhile)
    assert "everyone_2_8/nav.parquet of the first round is missing" in bench.refused("run") and not set(bench.calls) & {*runner.TRIALS, "first_0_8"}


def test_an_evaluator_that_prices_the_first_list_otherwise_stops_the_run(bench):
    bench.first_round(real=True).ended()("pin")
    bench.write()
    bench.other_price = 1e-7
    with pytest.raises(ValueError, match="another net value on 1 of"):
        bench("run")
    assert [r["trials"] for r in bench.new()] == [0, 11, 0, 0] and bench.new()[-1]["metrics"] == {"at": "books", "why": "ValueError: the evaluator is not that of the first round: its own list has another net value on # of # days"}


def test_the_ledger_keeps_why_a_book_was_not_priced(bench):
    bench.first_round()("pin")
    bench.fails = "no_own_0_8"
    with pytest.raises(SystemExit):
        bench("run")
    assert bench.new()[-1]["metrics"] == {"at": "books", "why": "no_own_0_8: ValueError: control #: main_0 earned #"}


def test_a_round_that_does_not_run_is_in_the_ledger_with_its_reason(bench, monkeypatch):
    """Section 1. Also when a table is missing, for that may be the reason."""
    bench.first_round(real=True).ended()("pin")

    def missing(proofs=True):
        raise runner.guard.Refused("no table")

    monkeypatch.setattr(runner, "features", missing)
    assert "--because" in bench.refused("end") and "--because" in bench.refused("end", "--because", " ") and bench.new() == []
    bench("end", "--because", "甲组整组没有通过审计")
    (entry,) = bench.new()
    assert entry["verdict"] == "NOT RUN" and entry["trials"] == 0 and entry["metrics"] == {"grade": "searched_validation", "why": "甲组整组没有通过审计", "stopped at": []}
    assert "has its verdict" in bench.refused("end", "--because", "again") and "no second run" in bench.refused("run")


def test_a_control_that_failed_for_good_ends_the_round(bench):
    bench.first_round()("pin")
    bench.fails = "year_2021"
    with pytest.raises(SystemExit):
        bench("run")
    bench("end", "--because", "对照 6 不过，查不出程序错误")
    said = bench.new()[-1]
    assert said["verdict"] == "BLOCKED" and said["metrics"]["stopped at"] == [{"at": "year_2021", "why": "ValueError: control #: main_0 earned #"}]
    assert "no second run" in bench.refused("run") and [r["trials"] for r in bench.new()] == [0, 11, 0, 0]


def test_who_ends_a_round_that_was_killed_says_where_it_was(bench):
    """No start will find it: the end is the last entry."""
    bench.first_round()("pin")
    bench.fails = "year_2021"
    with pytest.raises(SystemExit):
        bench("run")
    first.keep_json(bench.out / "running.json", {"at": "year_2022"})                     # started once more and killed outright
    bench("end", "--because", "the machine is needed")
    said = bench.new()[-1]
    assert said["verdict"] == "BLOCKED" and [one["at"] for one in said["metrics"]["stopped at"]] == ["year_2021", "year_2022"] and said["metrics"]["stopped at"][1]["why"] == runner.NO_REASON
    assert not (bench.out / "running.json").exists()


def test_nobody_ends_a_round_that_is_running(bench):
    bench.first_round()("pin")
    with bench.path.with_suffix(".alpha_c33.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert "is running" in bench.refused("end", "--because", "x")


def test_the_limits_of_section_10_are_judged_from_every_step(bench):
    study = bench.study()

    def ask(**more):
        steps_ = {"store": {"machine, GiB": 20.0, "card, GiB": 0.0, "seconds": 9e9}, "year_2020": {"machine, GiB": 7.0, "card, GiB": 17.0, "seconds": 3600 * 23}, "books": {"machine, GiB": 40.0, "card, GiB": None, "seconds": 9e9}}
        first.keep_json(bench.out / "peaks.json", {name: {**one, **more.get(name, {})} for name, one in steps_.items()})
        return study.limits()

    said = ask()
    assert said["kept"] is True and (said["machine, GiB"], said["card, GiB, what torch reserved and 0.5 of the driver"], said["hours of the steps on the card"], said["not known of"]) == (40.0, 17.5, 23.0, [])
    assert ask(year_2020={"card, GiB": 19.5})["kept"] is True and ask(year_2020={"card, GiB": 19.6})["kept"] is False                     # the driver's half is on top of what torch counts
    assert ask(books={"machine, GiB": 48.1})["kept"] is False and ask(year_2020={"card, GiB": 20.1})["kept"] is False and ask(year_2020={"seconds": 3600 * 24.1})["kept"] is False
    unknown = ask(year_2020={"card, GiB": None})
    assert unknown["kept"] is None and unknown["not known of"] == ["year_2020"]


def test_what_a_step_takes_is_kept_and_the_most_of_several_tries(bench, monkeypatch):
    study, held = bench.study(), [3 * 2 ** 30, 2 ** 30]

    class Seen:
        def __enter__(self):
            self.most = held.pop(0)
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(runner, "Watch", Seen)
    for card in (6.0, 5.0):
        with study.watched("year_2020"):
            first.keep_json(bench.out / "card/year_2020.json", {"GiB": card})
    kept = first.read_json(bench.out / "peaks.json")["year_2020"]
    assert kept["machine, GiB"] == 3.0 and kept["card, GiB"] == 6.0
    held.append(0)
    with study.watched("year_2020"):                                                     # killed before it could say: the old file does not count
        pass
    assert first.read_json(bench.out / "peaks.json")["year_2020"]["card, GiB"] is None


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
    names = ["first round", "calibration", "labels", "quarantine", "control 4", *runner.STEPS_DIFFER, "company items"]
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
    bench.calibrated(inputs={"company items": given["company items"]})
    bench.two_runs(given)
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
    record = {"variants": {published.VARIANT: {"corporate_action_credits_applied": {"credits": 1, "bonus_shares": 10_000}}}}
    signature = inspect.signature(published.checked)

    def checked(*asked_with):
        """Its record without the figures, asked for as the real one is."""
        book = signature.bind(*asked_with).arguments["book"]
        assert {"folder", "nav", "names", "names_sha256"} == set(book)
        return {"initial_cash": first.CASH["everyone" if "everyone" in book["folder"] else "book"], **record}, pd.read_parquet(Path(book["folder"]) / "nav.parquet")["nav"]

    monkeypatch.setattr(published, "checked", checked)
    panel = pd.MultiIndex.from_product([["a", "b", "z"], DAYS], names=["symbol", "trade_date"]).to_frame(index=False).assign(close=10.0, ca_share_ratio=0.0, delisting_writeoff=False)
    panel.loc[panel["symbol"].isin(["a", "z"]) & (panel["trade_date"] == DAYS[50]), "ca_share_ratio"] = 1.0
    panel.to_parquet(bench.tmp / "panel")
    asked_for, whole = [], runner.Study.as_registered
    monkeypatch.setattr(runner.Study, "as_registered", lambda self, name: asked_for.append(name) or (bench.tmp / "panel" if name.startswith("panel") else whole(self, name)))
    monkeypatch.setattr(published, "described", lambda home, books: {"books": sorted(books), "home": str(home)})
    monkeypatch.setattr(runner.Study, "pinned", lambda self, name, whole=runner.Study.pinned: bench.first / name if name.startswith("store/") else whole(self, name))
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
    orders = [bench.out / "sealed/attempt1/main_0_8/trades.parquet", bench.first / "sealed/attempt1/everyone_0_8/trades.parquet"]
    for path in (*orders, *bench.steps):                                                 # each must be the file that was judged, pinned or registered
        kept = path.read_bytes()
        path.write_bytes(kept + b" ")
        bench.refused("after")
        path.write_bytes(kept)
    bench("after")
    said, verdict = first.read_json(bench.out / "after.json"), bench.new()[-1]
    assert bench.path.read_bytes() == before and said["net excess, pp a year"] == pytest.approx(verdict["metrics"]["net excess a year, pp"]) and said["verdict"]["record_hash"] == verdict["record_hash"]
    more, navs = said["known differences of the price steps (section 12)"], [pd.read_parquet(p.with_name("nav.parquet"))["nav"] for p in orders]
    weights = [2 * 10_000 * 10 / nav.iloc[50] for nav in navs]
    ours, theirs = (-w / 4 * 25_200 / len(DAYS) for w in weights)
    assert more["main book"]["correction, pp a year"] == pytest.approx(ours) and more["benchmark"]["correction, pp a year"] == pytest.approx(theirs) and more["correction of the net excess, pp a year"] == pytest.approx(ours - theirs)
    assert len(more["main book"]["held, and the list lacks a step: not in the number"]) == 1 and more["the conclusion must say"] is None and set(asked_for) == {*runner.STEPS_DIFFER, "panel from 2016-01-04"}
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
    for path in ("u0/h.parquet", "a", "b", "gate"):
        first.keep(tmp_path / path, lambda p: p.write_text("x"))
    proofs = {name: {"file": path, "commit": "a" * 40} for name, path in (("library", "a"), ("company", "a"), ("published", "b"))}
    one = lambda path: {"file": path, "sha256": "1" * 64}  # noqa: E731
    tables = {"company items": one("t/events.parquet"), "company manifest": one("t/events.manifest.json"), "published items": one("b")}
    for path in ("t/events.parquet", "t/events.manifest.json", "u0/n.parquet"):
        first.keep(tmp_path / path, lambda p: p.write_text("x"))
    good = {"items": {name: {"on": name in inputs.HOLDERS, "why": "gate", "evidence": "gate" if name in inputs.HOLDERS else None} for name in inputs.GATED}, "files": {"holders": one("u0/h.parquet")}, "proofs": proofs,
            "gates": {"company": one("a"), "published": one("b")}, "tables": tables}

    def ask(**more):
        runner.TAKES_PART.write_text(json.dumps({**good, **more}))
        return runner.takes_part()

    assert ask() == good and runner.switches() == {name: name in inputs.HOLDERS for name in inputs.GATED}
    assert runner.named() == {"company items": (tmp_path / "t/events.parquet", "1" * 64), "company manifest": (tmp_path / "t/events.manifest.json", "1" * 64), "published items": (tmp_path / "b", "1" * 64),
                              "holders of 丁": (tmp_path / "u0/h.parquet", "1" * 64), "gates, company": (tmp_path / "a", "1" * 64), "gates, published": (tmp_path / "b", "1" * 64)}
    given = {name: digest for name, (_, digest) in runner.named().items()}
    assert runner.not_named(given) == [] and "published items is another file than part.json names: 222222222222, not 111111111111" in runner.not_named({**given, "published items": "2" * 64})[0]
    assert "holders of 丁 is another file than part.json names: none" in runner.not_named({name: digest for name, digest in given.items() if "丁" not in name})[0]
    items, held = good["items"], next(iter(inputs.HOLDERS))
    failed = {**items, "inquiry": {"on": False, "why": "its gate failed", "evidence": "gate"}}
    assert ask(items=failed)["items"]["inquiry"]["evidence"] == "gate"
    # an item of the notices that passes later: this file alone changes
    on = {"items": {**items, "inquiry": {"on": True, "why": "x", "evidence": "gate"}}, "files": {**good["files"], "notices": one("u0/n.parquet")}, "gates": {**good["gates"], "notices": one("a"), "notice classes": one("b")}}
    assert ask(**on)["items"]["inquiry"]["on"] is True and {"notices of 丁", "gates, notices", "gates, notice classes"} <= set(runner.features())
    for wrong in ({"items": {**items, "inquiry": {"on": False, "why": " ", "evidence": None}}}, {"items": {**items, "inquiry": {"on": 0, "why": "x", "evidence": None}}}, {"items": {**items, "new": {"on": True, "why": "x", "evidence": "gate"}}},
                  {"items": {name: own for name, own in items.items() if name != "inquiry"}}, {"files": {}}, {"files": {"holders": one("gone")}}, {"files": {**good["files"], "news": one("b")}}, {"proofs": {name: own for name, own in proofs.items() if name != "company"}},
                  {"gates": {"company": one("a")}}, {"items": on["items"]}, {**on, "gates": good["gates"]}, {**on, "gates": {**good["gates"], "notices": one("a")}}, {"gates": on["gates"]},
                  {"tables": {name: own for name, own in tables.items() if name != "company manifest"}}, {"tables": {**tables, "another": one("a")}}, {"tables": {**tables, "company manifest": one("b")}}, {"tables": {**tables, "published items": "b"}},
                  {"tables": {**tables, "published items": {"file": "b"}}}, {"tables": {**tables, "published items": {"file": "b", "sha256": "1" * 12}}}, {"files": {"holders": "u0/h.parquet"}},
                  {"items": {**items, held: {"on": True, "why": "x", "evidence": None}}}, {"items": {**items, "inquiry": {"on": False, "why": "x"}}}, {"items": {**items, held: {"on": True, "why": "x", "evidence": "gone"}}},
                  {"proofs": {**proofs, "library": "a"}}, {"proofs": {**proofs, "library": {"file": "a"}}}, {"proofs": {**proofs, "library": {"file": "a", "commit": "abc"}}}, {"proofs": {**proofs, "library": {"file": "gone", "commit": "a" * 40}}}):
        with pytest.raises(runner.guard.Refused):
            ask(**wrong)
    capfd.readouterr()
    with pytest.raises(runner.guard.Refused):                                            # everything it lacks at once
        ask(items={**{name: own for name, own in items.items() if name != "inquiry"}, "holders_change": {"on": True}}, files={}, proofs={"library": {"file": "gone", "commit": "1"}})
    said = capfd.readouterr().out
    assert all(what in said for what in ("item inquiry: \"on\"", "item inquiry: \"why\"", "item inquiry: \"evidence\"", "file: holders", "proof: published", "proof: company", "the whole number", "gone is not under"))


def test_the_items_left_out_are_those_of_both_gate_files(tmp_path, monkeypatch):
    paths = {"gates, company": tmp_path / "c.json", "gates, published": tmp_path / "p.json"}
    first.keep_json(paths["gates, company"], {"gates": {"coverage of the scoring universe by year": {"passed": True, "drop_out": {"sue": {"2016": 0.5}}}}})
    first.keep_json(paths["gates, published"], {"gates": {"P3": {"passed": True, "drop_out": ["beta_ret"]}}})
    monkeypatch.setattr(runner, "named", lambda: {name: (path, "-") for name, path in paths.items()})
    monkeypatch.setattr(inputs, "catalogue", lambda path: {inputs.COMPANY: ["bp", "sue"], inputs.PUBLISHED: ["beta_ret", "size"]})
    monkeypatch.setattr(runner, "switches", lambda: world.ON)
    assert runner.dropped() == ["sue", "beta_ret"] and set(runner.wanted_items()) == {*inputs.columns(world.ON), "bp", "size"}


@pytest.fixture
def proofs(tmp_path, monkeypatch):
    """The three proofs and two gate files as the builders write them, in a repository of its own."""
    repo, data = tmp_path / "repo", tmp_path / "data"
    for name in (*runner.files.BUILDERS.values(), "src/shared.py"):
        first.keep(repo / name, lambda p, n=name: p.write_text(f"# {n}\n"))

    def git(*command):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", *command], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    code, commit = {str(p.relative_to(repo)): first.hash_file(p) for p in repo.rglob("*.py")}, git("rev-parse", "HEAD")
    tables = {"library": data / "gold/f.parquet", "company": data / "c/events.parquet", "published": data / "p/manifest.json"}
    first.keep(data / "c/events.manifest.json", lambda p: p.write_text("m"))
    given = {"library factors": tables["library"], "company items": tables["company"], "company manifest": data / "c/events.manifest.json", "published items": tables["published"], **{f"gates, {name}": data / f"{name}_gates.json" for name in runner.GATES}}
    columns = {"library": ["factor"], "company": ["bp", inputs.AGE], "published": ["size"]}
    for name, path in tables.items():
        first.keep(path, lambda p, n=name: p.write_text(n))
        first.keep(data / f"{name}/values.parquet", lambda p: p.write_text("values"))
        key = str(path.relative_to(data))
        first.keep_json(data / f"{name}/proof.json", {"passed": True, "days": [str(pd.Timestamp(day).date()) for day in runner.KNOWN], "columns": {c: {"cells": 5} for c in columns[name]}, "inputs": {"raw/x": "7"},
                                                      "outputs": {key: first.hash_file(path)}, "code": code, "values": {"file": "values.parquet", "sha256": first.hash_file(data / f"{name}/values.parquet")}})
    monkeypatch.setattr(runner.files, "GATES", {"company": ("G1",), "published": ("P0", "P1")})
    for name in runner.GATES:
        first.keep_json(given[f"gates, {name}"], {"passed": True, "table": {"file": tables[name].name, "sha256": first.hash_file(tables[name])}, "gates": {gate: {"passed": True} for gate in runner.files.GATES[name]}})
    part = {"proofs": {name: {"file": f"{name}/proof.json", "commit": commit} for name in runner.PROOFS}, "items": {"inquiry": {"on": False, "why": "too few", "evidence": None}}}
    monkeypatch.setattr(first, "DATA", data)
    monkeypatch.setattr(first, "LIBRARY", {tables["library"]: ["factor"]})
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(runner, "DOC", repo / "text.md")
    runner.DOC.write_text("## 11. x\n\n## 12. y\n")
    monkeypatch.setattr(runner, "features", lambda proofs=True: given)
    monkeypatch.setattr(runner, "takes_part", lambda: part)
    monkeypatch.setattr(runner, "switches", lambda: dict.fromkeys(inputs.GATED, False))
    monkeypatch.setattr(runner, "named", lambda: {name: (path, first.hash_file(path)) for name, path in given.items() if name != "library factors"})
    monkeypatch.setattr(inputs, "catalogue", lambda path: {inputs.COMPANY: columns["company"], inputs.PUBLISHED: columns["published"]})

    class Asked(runner.Study):
        def __init__(self):
            self.made_from = {"inputs": {name: first.hash_file(path) for name, path in given.items()}}

        def inputs(self):
            return given

    return SimpleNamespace(study=Asked, repo=repo, data=data, part=part, git=git, given=given, commit=commit)


def test_three_proofs_are_read_before_the_start(proofs):
    study = proofs.study()
    assert study.not_proven() == [] and [study.proven(name).parent.name for name in runner.PROOFS] == list(runner.PROOFS)
    for name in runner.PROOFS:                                                           # each on its own, and what ``make_known`` would say
        path = proofs.data / f"{name}/proof.json"
        said = first.read_json(path)
        for more, why in (({"passed": None}, "has not passed"), ({"columns": {}}, "no cell was compared"), ({"outputs": {}}, "not compared with the files the study reads"), ({"outputs": {"other": "1"}}, "not compared with the files"),
                          ({"code": {n: d for n, d in said["code"].items() if n != runner.files.BUILDERS[name]}}, "does not hold its own program"), ({"code": {**said["code"], "/etc/x.py": "1"}}, "not those of the commit"),
                          ({"code": {**said["code"], "../x.py": "1"}}, "not those of the commit"), ({"days": []}, "its days are")):
            first.keep_json(path, {**said, **more})
            (found,) = proofs.study().not_proven()
            assert found.startswith(name) and why in found
            with pytest.raises(ValueError, match="cannot be used"):
                proofs.study().proven(name)
        first.keep_json(path, said)
    (proofs.data / "library/values.parquet").write_text("x")
    assert "table of values" in proofs.study().not_proven()[0]


def test_a_corrected_file_of_a_builder_is_named_and_does_not_undo_the_proof(proofs):
    """The code of a proof is that of its commit; section 11 says why what was changed since alters nothing."""
    (proofs.repo / "src/shared.py").write_text("# corrected\n")
    proofs.git("commit", "-qam", "two")
    study = proofs.study()
    assert [text for which in runner.PROOFS for text in runner.other_builder(which)] == study.not_proven()
    assert len(found := study.not_proven()) == 3 and all("another src/shared.py, and section 11 does not say why it may stand" in one for one in found)
    assert [study.proven(name).name for name in runner.PROOFS] == ["values.parquet"] * 3                         # a run that has begun goes on
    now = first.hash_file(proofs.repo / "src/shared.py")[:12]
    runner.DOC.write_text(f"## 11. x\n\n`src/shared.py`（{now}）：只改了一句说明\n\n## 12. y\n")
    assert study.not_proven() == []
    runner.DOC.write_text(f"## 11. x\n\n`src/shared.py`（{now}）：\n\n## 12. y\n`src/shared.py`（{now}）：not here\n")
    assert len(study.not_proven()) == 3
    other = proofs.git("rev-parse", "HEAD")
    proofs.part["proofs"]["library"]["commit"] = other                                   # not the commit whose program made it
    assert "are not those of the commit it names: ['src/shared.py']" in study.not_proven()[0]
    proofs.part["proofs"]["library"]["commit"] = "b" * 40
    assert "not part of this history" in study.not_proven()[0]
    proofs.git("checkout", "-q", "--orphan", "elsewhere")
    proofs.git("commit", "-q", "-m", "another history")
    proofs.part["proofs"]["library"]["commit"] = proofs.commit
    assert all("not part of this history" in one for one in study.not_proven())


def test_each_gate_is_asked_for_by_its_name(proofs, monkeypatch):
    assert runner.shut_gates() == []
    path = proofs.given["gates, published"]
    said = first.read_json(path)
    first.keep_json(path, {**said, "gates": {"P0": {"passed": True}}})
    assert runner.shut_gates() == ["the gates of the published items: it lacks the gates ['P1'] and has [] besides"]
    first.keep_json(path, said)
    monkeypatch.setitem(runner.files.GATES, "company", ())
    assert runner.shut_gates() == ["the gates of the company items: this program does not know yet which gates it must have passed"]


def test_check_prints_what_the_proofs_rest_on_and_the_evidence(proofs, monkeypatch, capfd):
    monkeypatch.setattr(earlier.Study, "check", lambda self: None)
    study = proofs.study()
    proofs.part["items"]["holders_change"] = {"on": True, "why": "passed", "evidence": "gate.json"}
    study.made_from["inputs"]["evidence, holders_change"] = "e" * 64
    study.check()
    said = capfd.readouterr().out
    assert said.count("rests on a file this study does not read: raw/x 7") == 3
    assert f"item inquiry: off, too few; no gate\n" in said and f"item holders_change: on, passed; gate.json {'e' * 12}\n" in said


def test_proofs_and_evidence_are_inputs_of_the_study_and_not_of_the_calibration(tmp_path, monkeypatch):
    said = {"items": {"inquiry": {"evidence": None}, "holders_change": {"evidence": "h_gate.json"}}, "files": {}, "proofs": {name: {"file": f"{name}_proof.json", "commit": "1"} for name in runner.PROOFS},
            "gates": {name: {"file": f"{name}_gates.json", "sha256": "1"} for name in runner.GATES}, "tables": {name: {"file": name, "sha256": "1"} for name in runner.TABLES}}
    monkeypatch.setattr(runner, "takes_part", lambda: said)
    more = {name: path.name for name, path in runner.features().items() if name not in runner.features(proofs=False)}
    assert more == {"proof, library": "library_proof.json", "proof, company": "company_proof.json", "proof, published": "published_proof.json",
                    "evidence, holders_change": "h_gate.json"}
    assert {*runner.TABLES, "gates, company", "gates, published"} <= set(runner.features(proofs=False))          # the gates say which items of the tables are in the calibration
    assert runner.features(proofs=False)["corporate actions"] == first.DATA / "u0/pit/corporate_actions.parquet"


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


@pytest.fixture
def first_round(tmp_path, monkeypatch):
    """A first round of one year in a folder of its own, beside what stays closed."""
    made, folder, texts = world.study(tmp_path / "first/store"), tmp_path / "first", ["rank(ts_mean(ret1, 5))"]
    for name in ("y60", "exit60"):
        (made.folder / f"{name}.npy").unlink()
    first.keep_json(folder / "sealed/found/2019.json", {"main": {"accepted": [{"text": t} for t in texts]}})
    scores = steps.scores(steps.Training(steps.Store(made.folder), 2019, "cpu"), {"main": texts})
    for name in ("sealed/lists/main_0.parquet", "sealed/attempt1/main_0_8/nav.parquet"):
        first.keep(folder / name, lambda p: p.write_text("closed"))
    first.keep(tmp_path / "data/inputs.parquet", lambda p: p.write_text("closed"))
    monkeypatch.setattr(runner, "TEST_YEARS", (2019,))
    monkeypatch.setattr(first, "DATA", tmp_path / "data")

    def run(scores=scores, out="again"):
        with open(folder / "sealed/scores.npz", "wb") as file:
            np.savez(file, **scores)
        (folder / "sealed/scores").mkdir(exist_ok=True)
        (folder / "sealed/scores.npz").replace(folder / "sealed/scores/2019.npz")
        with pytest.raises(SystemExit) as ended:
            runner.main(["first-again", "--first", str(folder), "--out", str(tmp_path / out), "--device", "cpu"])
        return ended.value.code, first.read_json(tmp_path / out / "first_again.json")

    return run, folder, scores, monkeypatch


def test_control_1_by_itself_says_one_word_a_year(first_round, capfd):
    run, folder, scores, _ = first_round
    code, said = run()
    assert code == 0 and said["years"] == {"2019": "same"} and capfd.readouterr().out == "2019 same\n"
    assert said["commit"] == first.current_git_hash() and said["code"] == runner.learned_by()
    assert set(said["files"]) == {*(f"store/{path.name}" for path in (folder / "store").iterdir()), "sealed/found/2019.json", "sealed/scores/2019.npz"}
    code, said = run({**scores, "ridge": -scores["ridge"]}, "other")
    assert code == 5 and said["years"] == {"2019": "another"} and capfd.readouterr() == ("2019 another\n", "")                 # and no figure anywhere
    assert set(said) == {"commit", "code", "device", "card", "versions", "first round", "files", "years"}


def test_control_1_by_itself_opens_nothing_of_this_round_and_no_book(first_round, tmp_path):
    run, folder, _, patch = first_round
    whole, also = model.as_the_first_round, (tmp_path / "ledger.jsonl", tmp_path / "audits/another_round/verdict.json")
    patch.setattr(first, "LEDGER", also[0])
    patch.setattr(earlier, "FIRST", tmp_path / "audits/alpha_c33_run")
    for path in also:
        first.keep(path, lambda p: p.write_text("closed"))
    for closed in (folder / "sealed/lists/main_0.parquet", folder / "sealed/attempt1/main_0_8/nav.parquet", tmp_path / "data/inputs.parquet", *also):
        patch.setattr(model, "as_the_first_round", lambda *given: [closed.read_bytes(), whole(*given)][1])
        with pytest.raises(PermissionError, match="not to be opened"):
            run(out=f"out_{closed.name}")

    def stops(*given):
        raise ValueError("a stock of the universe has no output")

    patch.setattr(model, "as_the_first_round", stops)
    with pytest.raises(ValueError, match="has no output"):                                # that is no answer to the question
        run(out="stopped")
    assert not (tmp_path / "stopped/first_again.json").exists()
    for out in (folder / "sealed/new", tmp_path, folder):
        with pytest.raises(runner.guard.Refused):
            runner.main(["first-again", "--first", str(folder), "--out", str(out)])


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
def built(tmp_path_factory):
    """The steps of the test year 2019 as the study runs them, on the processor, with small nets; and what was replaced for them, which ``small`` puts in place for one test."""
    folder, replaced = tmp_path_factory.mktemp("steps"), []
    with pytest.MonkeyPatch.context() as context:
        def put(*what):
            replaced.append(what)
            context.setattr(*what)

        patch = SimpleNamespace(setattr=put)
        patch.setattr(inputs, "STATE_HISTORY", 200)
        made = world.study(folder / "first/store")
        days = {str(made.sessions[made.windows[2019].test[0] + n].date()).replace("-", ""): 2019 for n in (-320, 60)}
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

        for module, name, value in ((runner, "KNOWN", days), (runner, "tables", lambda store, last=None: world.tables(store, last)), (runner, "sources", lambda: whole), (runner, "switches", lambda: world.ON), (runner, "dropped", lambda: []), (runner, "not_named", lambda given: []),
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
    return study, folder / "out", days, replaced


@pytest.fixture
def small(built, monkeypatch):
    study, out, days, replaced = built
    for what in replaced:
        monkeypatch.setattr(*what)
    return study, out, days, monkeypatch


def test_the_small_study_leaves_the_runner_as_it_was(built):
    assert runner.Study.problems.__name__ == "problems" and set(runner.KNOWN) == {"20160831", "20190426", "20211029", "20240430"} and nets.GruSettings() == nets.GruSettings(2, 64, 1e-3, 800, 200, 20, 3.0)
    assert isinstance(vars(runner.Study)["chosen"], runner.cached_property) and model.gru_year.__defaults__[1].hidden == 64 and inputs.STATE_HISTORY > 200


def test_the_steps_leave_their_controls_and_scores(small):
    study, out, days, _ = small
    found = first.read_json(out / "sealed/found/2019.json")
    assert set(found["control 1"]) == {"main", "ridge"} and found["control 3"]["compared with what the study reads"] == [str(pd.Timestamp(day).date()) for day in days] and all(found["control 6"].values()) and set(found["fits"]) == set(model.MODELS) - {"no_nets"}
    assert all(first.read_json(out / "sealed/gru/2019.json")["control 6"].values())
    with np.load(out / "sealed/scores/2019.npz") as own:
        assert set(own.files) == {*model.MODELS, *(f"main_{learner}" for learner in model.LEARNERS)}
        cells = own["main"].size
    assert first.read_json(out / "sealed/again/2019.json") == {"the same bits in every cell": dict.fromkeys(["gru", "main", *(f"main_{learner}" for learner in model.LEARNERS)], cells)}
    assert set(study().made("year_2019")) == {"sealed/found/2019.json", "sealed/scores/2019.npz"} and len(study().made("inputs")) == 12
    study().make_second(2019)                                                            # every model a second time
    with np.load(out / "sealed/second/2019.npz") as again, np.load(out / "sealed/scores/2019.npz") as own:
        assert all(np.array_equal(own[name], again[name]) for name in own.files) and set(again.files) - set(own.files) == {"gru"}


def test_control_3_is_computed_in_arrays_of_the_whole_year(small, tmp_path, monkeypatch):
    """With formulas that depend on the length of their arrays, as on the card: the year passes, and a day before the tests too; what the day alone gives is told and stops nothing."""
    _, out, days, _ = small
    study = lambda: small[0](out=tmp_path / "out")
    shutil.copytree(out, tmp_path / "out")
    ranks = model.formula_ranks
    monkeypatch.setattr(model, "formula_ranks", lambda engine, texts: ranks(engine, texts) + engine.universe.shape[1] / 2 ** 14)
    monkeypatch.setattr(model, "as_the_first_round", lambda *given: {})
    for day in days:
        study().make_known(int(day))
    study().make_gru(2019)
    study().make_year(2019)
    alone = first.read_json(tmp_path / "out/sealed/found/2019.json")["control 3"]["what the day computed alone gives instead"]
    assert set(alone) == set(days) and all(one["inputs"] == 1 and one["cells"] == world.STOCKS and one["largest"] > 0 for one in alone.values())
    assert first.read_json(tmp_path / "out/sealed/gru/2019.json")["stocks with other bits when the day is computed alone"] == dict.fromkeys(days, 0)
    known, file = {}, tmp_path / f"out/sealed/known/{list(days)[1]}.npz"
    with np.load(file) as stored:
        known |= stored
    assert known["together"].shape == known["features"][:world.FACTORS + 1].shape and (known["together"] != known["features"][:world.FACTORS + 1]).any()
    np.savez(file, **known | {"together": known["features"][:world.FACTORS + 1]})
    with pytest.raises(ValueError, match="as long as the stored ones these inputs"):
        study().make_year(2019)


def test_two_whole_fits_of_a_rehearsal_are_compared(small, monkeypatch, capfd):
    study, out, _, _ = small
    monkeypatch.setattr(runner, "TEST_YEARS", (2019,))
    (out.parent / "one input").write_text("x")
    monkeypatch.setattr(runner.Study, "inputs", lambda self: {"one": out.parent / "one input"})
    done = []
    monkeypatch.setattr(runner.Study, "child", lambda self, step: done.append(step) or self.make_second(2019))
    with pytest.raises(runner.guard.Refused):
        study().twice()                                                                  # the rehearsal has not ended
    first.keep_json(out / "done/lists.json", {})
    of_the_study, store = out.parent / "store.json", {"close.npy": "1", "y5.npy": "2"}
    monkeypatch.setattr(earlier, "STORE", of_the_study)

    def pinned():
        one = study()
        said = first.read_json(one.pins)
        first.keep_json(one.pins, {**said, "files": {**said["files"], **{f"store/{name}": digest for name, digest in store.items()}}})
        return one

    for other in ({"close.npy": "3"}, {}, {**store, "volume.npy": "4"}):                 # a rehearsal differs from the study in its labels alone
        first.keep_json(of_the_study, other)
        with pytest.raises(runner.guard.Refused):
            pinned().twice()
        assert "nothing was fitted" in capfd.readouterr().out and done == []
    first.keep_json(of_the_study, {**store, "y5.npy": "another draw"})
    with pytest.raises(SystemExit) as stop:
        pinned().twice()
    assert stop.value.code == 0 and done == ["second_2019"] and capfd.readouterr().out.count("0 of") == 10
    said, now = first.read_json(out / "twice.json"), pinned()
    cells = first.read_json(out / "sealed/again/2019.json")["the same bits in every cell"]["main"]
    assert said["cells"] == {"2019": {name: {"compared": cells, "differ": 0, "largest": 0.0} for name in runner.Study.refitted()}} and len(runner.Study.refitted()) == 10
    assert said["inputs"] == now.made_from["inputs"] and set(runner.FITTED_BY) <= set(said["code"]) and (said["device"], said["card"]) == ("cpu", None) and "torch" in said["versions"] and said["rehearsal"] == SEED
    refit = runner.Study.refit
    monkeypatch.setattr(runner.Study, "refit", lambda self, *a: {name: x + (1e-7 if name == "no_own" else 0) for name, x in refit(self, *a).items()})
    with pytest.raises(SystemExit) as stop:
        pinned().twice()
    said, shown = first.read_json(out / "twice.json"), capfd.readouterr().out
    largest = said["cells"]["2019"]["no_own"].pop("largest")
    assert stop.value.code == 5 and "DOES NOT REPEAT ITSELF" in shown and said["cells"]["2019"]["no_own"] == {"compared": cells, "differ": cells} and 0.9e-7 < largest < 1.3e-7
    assert f"\n{runner.NOT_THE_SAME}2019 年 no_own {cells} 格不同（共 {cells} 格），最大相差 {largest:.2g}；试过：\n" in shown and said["store"] == {"close.npy": "1"}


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
    monkeypatch.setattr(runner, "other_builder", lambda which: [])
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
    with monkeypatch.context() as patch:
        patch.setattr(runner, "not_named", lambda given: [f"company items is another file than was named: {given['company items'][:12]}"])
        with pytest.raises(runner.guard.Refused):
            runner.main(command)
    assert "another file than was named" in capfd.readouterr().out and not (tmp_path / "out").exists()
    with monkeypatch.context() as patch:
        patch.setattr(runner, "other_builder", lambda which: ["the proof of the company was made with another file"] if which == "company" else [])
        with pytest.raises(runner.guard.Refused):
            runner.main(command)
    assert "made with another file" in capfd.readouterr().out and not (tmp_path / "out").exists()
    runner.main(command)
    said = first.read_json(tmp_path / "said.json")
    assert calls == [1, 1] and set(said["inputs"]) == {"company items"} and set(said["code"]) == {*runner.LEARNED_BY, runner.OF_THIS_FILE} and len(said["drawn"]) == 10
    shown = capfd.readouterr().out
    assert "hours on the card" in shown and "the signal itself" in shown
    opened = {Path(path).name for path in said["opened"]}
    assert {"universe.npy", "library_2016.npy", "close.npy", "sessions.parquet"} <= opened and not any(name.startswith(("y", "exit")) for name in opened)
    assert {Path(path).parent for path in said["opened"]} == {folder}
    assert said["made on"]["device"] == "cpu" and said["made on"]["card"] is None and set(said["made on"]["versions"]) == {"numpy", "pandas", "scipy", "pyarrow", "torch", "lightgbm"} and said["left out"] == ["block_discount_60"]
    assert said["made on"]["store"]["close.npy"] == first.hash_file(folder / "close.npy") and not any(name.startswith(("y", "exit")) for name in said["made on"]["store"])
    runner.main(command)
    assert calls == [1, 1] and first.read_json(tmp_path / "said.json") == said
    machine = runner.machine
    with monkeypatch.context() as patch:                                                 # half of it on another machine is no calibration
        patch.setattr(runner, "machine", lambda device: {**machine(device), "versions": {"torch": "other"}})
        with pytest.raises(runner.guard.Refused):
            runner.main(command)
        assert "begun with another versions" in capfd.readouterr().out
    whole = (folder / "volume.npy").resolve()
    (folder / "volume.npy").unlink()
    np.save(folder / "volume.npy", np.load(whole) * 2)
    with pytest.raises(runner.guard.Refused):
        runner.main(command)
    assert "begun with another store" in capfd.readouterr().out and calls == [1, 1]
    (folder / "volume.npy").unlink()
    (folder / "volume.npy").symlink_to(whole)
    (tmp_path / "items").write_text("y")                                                 # a corrected input: everything once more
    runner.main(command)
    assert calls == [1] * 4


@pytest.mark.parametrize("what", ["def _calibrate(", "def takes_part(", "def named(", "def features(", "def dropped(", "def tables(", "def sources(", "def switches(", "def wanted_items("])
def test_a_calibration_knows_the_functions_of_this_file_that_shape_it(tmp_path, monkeypatch, what):
    text, before, copy = Path(runner.__file__).read_text(encoding="utf-8"), runner.digest_of(runner.OF_THIS_FILE), tmp_path / "copy.py"
    monkeypatch.setattr(runner, "__file__", str(copy))
    at = text.index("\n    ", text.index(f"\n{what}"))
    copy.write_text(text[:at] + "\n    pass" + text[at:])
    assert runner.digest_of(runner.OF_THIS_FILE) != before
    copy.write_text(text.replace("DISK_GB = 20", "DISK_GB = 21").replace("def limits(self) -> dict:", "def limits(self) -> dict:\n        pass"))
    assert runner.digest_of(runner.OF_THIS_FILE) == before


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


def test_the_registered_file_says_all_of_what_takes_part(tmp_path, monkeypatch, capsys):
    """Not the hashes: they change with the tables, and the program asks for them against the files themselves."""
    said = json.loads((runner.REPO / "configs/alpha_c37_takes_part.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(first, "DATA", tmp_path)
    paths = [one["file"] for part in ("tables", "gates", "proofs", "files") for one in said[part].values()] + [one["evidence"] for one in said["items"].values() if one["evidence"]]
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    assert runner.TAKES_PART == runner.REPO / "configs/alpha_c37_takes_part.json" and runner.takes_part() == said
    assert not said["items"]["industry_attention"]["on"] and "sessions_words" in said["items"]["industry_attention"]["evidence"] and all(said["items"][name]["on"] for name in inputs.HOLDERS)
    (tmp_path / said["items"]["report_earlier"]["evidence"]).unlink()
    with pytest.raises(runner.guard.Refused):
        runner.takes_part()
    assert "holder_items_gates.json is not under" in capsys.readouterr().out                             # nothing is calibrated before that file is made


def test_the_study_leaves_out_what_the_gates_name(small, monkeypatch):
    study = small[0]()
    given = []
    monkeypatch.setattr(runner, "dropped", lambda: ["sue"])
    monkeypatch.setattr(runner.inputs, "build", lambda folder, store, tables, sources, switches, dropped: given.append(dropped))
    monkeypatch.setattr(type(study), "chosen", SimpleNamespace(problems=()))
    study.make_inputs()
    assert given == [["sue"]]


def test_the_notices_are_asked_for_only_when_an_item_of_them_takes_part(proofs, monkeypatch):
    own, asked, on = runner.named(), [], {**world.ON, **dict.fromkeys(inputs.HOLDERS, False), "inquiry": True, "investigation": False, "reduction_running": False, "company_buying": False}
    monkeypatch.setattr(runner, "named", lambda: own | {name: (Path(name), "0") for name in ("gates, notices", "gates, notice classes", "notices of 丁")})
    monkeypatch.setattr(runner.files, "notices_open", lambda verdict, classes, table, items: asked.append((str(verdict), str(classes), str(table), items)) or ["shut"])
    monkeypatch.setattr(runner, "switches", lambda: on)
    proofs.part["files"] = {"notices": {"file": "n.parquet", "sha256": "1" * 64}}
    proofs.part["gates"] = {"notices": {"file": "verdict.json", "sha256": "2" * 64}, "notice classes": {"file": "read.json", "sha256": "3" * 64}}
    proofs.part["items"] = {item: {"on": item == "inquiry", "evidence": "n_gates.json"} for item in inputs.NOTICES}
    said = {"table": {"sha256": "1" * 64}, "verdict": {"sha256": "2" * 64}, "notice classes": {"sha256": "3" * 64}, "items": {"inquiry": {"passed": True}, "investigation": {"passed": False}}}

    def ask(content):
        first.keep_json(proofs.data / "n_gates.json", content)
        return runner.shut_gates()

    assert ask(said) == ["shut"] and asked == [("gates, notices", "gates, notice classes", "notices of 丁", ["inquiry"])]
    why = "the gates of inquiry: its evidence"                                                  # its own evidence besides, and about each of the three files
    assert ask({**said, "items": {"inquiry": {"passed": False}, "investigation": {"passed": True}}}) == [f"{why} does not say that it has passed", "shut"]
    for part in ("table", "verdict", "notice classes"):
        for other in ({"sha256": "4" * 64}, {"sha256": None}, {}, None):
            assert ask({**said, part: other}) == [f"{why} is about another {part} than {runner.TAKES_PART.name} names", "shut"]
    assert len(ask([])) == 5
    on["inquiry"], asked[:] = False, []
    assert runner.shut_gates() == [] == asked


def test_an_item_of_the_shareholders_takes_part_only_with_its_own_gates(proofs, monkeypatch):
    name, other, said = "value_per_holder", "report_earlier", {"passed": True, "table": {"sha256": "1" * 64}, "items": {item: {"passed": True} for item in inputs.HOLDERS}}
    monkeypatch.setattr(runner, "switches", lambda: {**dict.fromkeys(inputs.GATED, False), name: True, other: True})
    proofs.part |= {"files": {"holders": {"file": "h.parquet", "sha256": "1" * 64}}, "items": {item: {"on": item in (name, other), "evidence": "h_gates.json"} for item in inputs.HOLDERS}}

    def ask(content):
        first.keep_json(proofs.data / "h_gates.json", content)
        return runner.shut_gates()

    assert ask(said) == [] == ask({**said, "items": {**said["items"], "holders_number_change": {"passed": False}}})             # one that is off is not asked
    failed = [f"the gates of {name}: its evidence does not say that it has passed"]
    for passed in ({"passed": False}, {"passed": "yes"}, {}, None):
        assert ask({**said, "items": {**said["items"], name: passed}}) == failed
    about = f"its evidence is about another table than {runner.TAKES_PART.name} names"
    assert ask({**said, "table": {"sha256": "2" * 64}}) == [f"the gates of {item}: {about}" for item in (name, other)]
    for unrelated in ({"passed": True, "gates": {}}, [1], {}):
        assert len(ask(unrelated)) == 4
