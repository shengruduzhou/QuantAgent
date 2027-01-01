"""Runner of ALPHA_C35: what may run after which verdict, which panel a book meets, the difference and its interval, the labels.

The order of the ledger, the seals and the corrections are the code of the first two rounds, with their own tests. The whole, on a
made-up market with and without an advantage of the morning, is the rehearsal of ``alpha_c35_world``.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402
from tests.research.fund_c33_bench import TEXT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import alpha_c35 as runner  # noqa: E402

from tests.research import alpha_c35_world as world  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "docs/research/preregistrations/ALPHA_C35_preregistration.md"

DAYS = pd.bdate_range("2019-01-09", "2025-08-29")
FAMILY = FAMILY_ALPHA_DISCOVERY + "_rehearsal"
FIRST, SECOND = runner.first.RUN_ID, runner.earlier.Study.run_id


@pytest.fixture(autouse=True)
def room_enough(monkeypatch):
    """The program refuses to start on a full disk. How much the computer of the tests has left is no matter of these tests."""
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=100e9))


class Bench:
    """Finished rounds of stand-ins, and children that write net values: ``gain`` is what the morning adds to the list, per cent a year."""

    def __init__(self, tmp_path, monkeypatch, capfd):
        self.tmp, self.out, self.path, self.capfd = tmp_path, tmp_path / "out", tmp_path / "ledger.jsonl", capfd
        self.gain, self.gain_at_15, self.unlike, self.other_benchmark, self.calls, self.said = 6.0, None, False, 0.0, [], None
        monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
        monkeypatch.setattr(runner.guard, "sealed", self.child)
        monkeypatch.setattr(runner.first, "current_git_hash", lambda: "abc")
        log = runner.Study.log

        def looked_at(study, kind, metrics, said):
            """What was on the screen until the verdict went into the ledger."""
            if kind == "verdict":
                self.said = capfd.readouterr().out
            log(study, kind, metrics, said)
        monkeypatch.setattr(runner.Study, "log", looked_at)
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)
        for name in ("close", "morning"):
            runner.keep(tmp_path / f"world/{name}.parquet", lambda p, n=name: p.write_text(n))
        self.new_ledger().text()

    def new_ledger(self):
        for path in (self.path, self.path.with_suffix(".head.json")):
            path.unlink(missing_ok=True)
        TrialLedger(self.path).record_trials([TrialRecord("other", "x", "c", "g", "h", {}, {}, "not_used", trials=1)])
        return self

    def text(self, note=""):
        rules = "".join(f"\n## {n}. rule {n}\n\nas it is\n" for n in range(1, 11))
        whole = TEXT.format(status="草案", rules=rules, inputs="|  |  |", ledger=self.path, entries=1, last="0", fixes="")
        runner.DOC.write_text(whole.replace("\n## 12.", f"\n{note}\n\n## 12.", 1))
        return self

    def told(self, run, verdict, folder, names):
        """An earlier round with its lists and books."""
        lists = {"main_0": "main", **{f"everyone_{p}": "everyone" for p in runner.first.PHASES}}
        for name, what in lists.items():
            runner.keep(folder / f"sealed/lists/{name}.parquet", lambda p, w=what: pd.DataFrame({"symbol": [w]}).to_parquet(p))
        attempt = folder / "sealed/attempt1"
        for name in names:
            runner.keep(attempt / name / "nav.parquet", lambda p, n=name: self.nav(*runner.first.BOOKS[n]).to_parquet(p))
        ledger = TrialLedger(self.path)
        ledger.begin_run(FAMILY, run_id=run, command="c", git_hash="g", config_hash="h", window={}, planned_trials=5 if run == FIRST else 2)
        if verdict == "STARTED":                     # and stopped by its own control
            return self
        given = {"folder": str(attempt), "net values": {n: runner.hash_file(attempt / n / "nav.parquet") for n in names}} if verdict != "BLOCKED" else {"why": "no list"}
        order = {"folder": str(attempt), "lists": {n: runner.hash_file(folder / f"sealed/lists/{n}.parquet") for n in lists}}
        ledger.record_trials([TrialRecord(FAMILY, f"{run}:{kind}#1", "c", "g", "h", {}, said, name, trials=0) for kind, said, name in (("books", order, "started"), ("verdict", given, verdict))])
        return self

    def rounds(self, one=runner.CLOSED, two=None):
        self.told(FIRST, one, self.tmp / "first", ["main_0_8", "main_0_15", "everyone_0_8", "everyone_0_15"])
        return self.told(SECOND, two, self.tmp / "second", ["main_0_8"]) if two else self

    def nav(self, who, phase, bps, gain=0.0):
        market, own = np.random.default_rng(1).normal(0.0004, 0.01, len(DAYS)), np.random.default_rng(phase + 7).normal(0.0002, 0.003, len(DAYS))
        between = np.diff(np.random.default_rng(3).normal(0, 0.003, len(DAYS)), prepend=0.0)                        # what moves from eleven to the close, and back out
        daily = market if who == runner.EVERYONE else market + own + (gain / 25_200 + between if gain else 0)
        return pd.Series(runner.first.CASH[runner.EVERYONE if who == runner.EVERYONE else "book"] * np.exp(np.cumsum(daily - (bps - 8) * 1e-6)), DAYS, name="nav").to_frame()

    def child(self, command, folder):
        what, name, question = command[2], command[4], command[command.index("--question") + 1]
        self.calls.append(name)
        assert Path(command[1]).name == "alpha_c35.py" and command[command.index("--world") + 1] == str(self.tmp / "world")
        folder.mkdir(parents=True)
        out = Path(command[command.index("--out") + 1])
        if what == "step" and question == "one":
            self.study(name=name, made_from=out / "made_from.json", command="step").step()
        elif name == "lists":                    # of question 2; its steps have tests of their own
            for who, phase, _ in self.study("two").wanted.values():
                runner.keep(out / f"sealed/lists/{who}_{phase}.parquet", lambda p, w=who: pd.DataFrame({"symbol": [w]}).to_parquet(p))
            runner.keep_json(out / "sealed/lists/shapes.json", {"main_0": {"industry": 0.2, "name": 0.004, "names": 250, "capacity": 1e8}})
        elif what == "book":
            who, phase, bps = (runner.ONE if question == "one" else self.study("two").wanted)[name]
            gain = self.gain if bps == 8 or self.gain_at_15 is None else self.gain_at_15
            nav = self.nav(who, phase, bps, {"main": gain, "flags": gain - 2}.get(who, 0.0))
            nav.iloc[500] += self.unlike * (who == "first") + self.other_benchmark * (question == "two" and name == "everyone_0_8")
            nav.to_parquet(folder / "nav.parquet")
            runner.keep_json(folder / "result.json", {"turnover": 0.1})
        return 0

    def study(self, question="one", **more):
        given = {"rehearsal": 3, "ledger": self.path, "out": self.out if question == "one" else self.tmp / "two", "first": self.tmp / "first", "world": self.tmp / "world", "device": "cpu", "made_from": None,
                 "command": question, "because": None, "name": None}
        return {"one": runner.One, "two": runner.Two}[question](SimpleNamespace(**{**given, **more}))

    def answered(self, said):
        TrialLedger(self.path).record_trials([TrialRecord(FAMILY, f"{runner.One.run_id}:verdict#1", "c", "g", "h", {}, {}, said, trials=0)])
        return self


@pytest.fixture
def bench(tmp_path, monkeypatch, capfd):
    return Bench(tmp_path, monkeypatch, capfd)


@pytest.mark.parametrize("one, two, note, base", [
    (runner.GOAL, None, "", (FIRST, runner.GOAL)), (runner.CLOSED, None, "", (FIRST, runner.CLOSED)),
    (runner.EFFECTIVE, runner.EFFECTIVE, "", (SECOND, runner.EFFECTIVE)), (runner.UNSEEN, runner.CLOSED, "", (SECOND, runner.CLOSED)),
    (runner.EFFECTIVE, runner.GOAL, "", (SECOND, runner.GOAL)), (runner.UNSEEN, "BLOCKED", "", (FIRST, runner.UNSEEN)),
    (runner.EFFECTIVE, "STARTED", "第二轮 BLOCKED：its control failed on 2021", (FIRST, runner.EFFECTIVE)),
    (runner.EFFECTIVE, None, "第二轮 BLOCKED：nobody has started it", "second round comes first"),
    (runner.EFFECTIVE, "STARTED", "", "second round comes first"),
    (runner.EFFECTIVE, None, "", "second round comes first"), (runner.UNSEEN, None, "第二轮 BLOCKED：", "second round comes first"), ("BLOCKED", None, "", "has no books"),
    (runner.CLOSED, runner.EFFECTIVE, "", "does not allow"),
])
def test_the_last_round_that_has_run(bench, one, two, note, base) -> None:
    study = bench.rounds(one, two).text(note).study()
    if isinstance(base, tuple):
        assert study.last_round == base and study.not_yet() == ""
    else:
        assert base in study.not_yet()
        with pytest.raises(runner.guard.Refused):
            study.run()
        assert not bench.calls


def test_the_table_of_section_5_is_the_one_of_the_program() -> None:
    text = REAL.read_text()
    table = {row[0]: [cell.strip("*") == "运行" for cell in row[1:]] for row in runner.guard.rows(runner.guard.section(text, 5)) if len(row) == 4}
    for said, verdict in (("达到目标（开发期）", runner.GOAL), ("有效", runner.EFFECTIVE), ("无法判定", runner.UNSEEN), ("关闭", runner.CLOSED)):
        assert table[said] == [answer in runner.RUNS[verdict] for answer in (runner.BETTER, runner.UNSEEN, runner.WORSE)]
    said = {runner.result.verdict(*given) for given in ((1, 9, 11, True), (1, 9, 5, True), (-1, 9, 5, True), (-1, 2, 1, True))}
    assert said == set(runner.RUNS)                              # the words of the first round's own function


@pytest.mark.parametrize("base", list(runner.RUNS))
@pytest.mark.parametrize("answer", [runner.BETTER, runner.UNSEEN, runner.WORSE, None])
def test_question_two_runs_only_where_the_table_says(bench, base, answer) -> None:
    bench.rounds(runner.UNSEEN, base)
    if answer:
        bench.answered(answer)
    why = bench.study("two").not_yet()
    assert (why == "") == (answer in runner.RUNS[base])
    if why:
        with pytest.raises(runner.guard.Refused):
            bench.study("two").run()


def test_the_books_and_trials_of_question_two_follow_the_last_round(bench) -> None:
    with_items = bench.rounds(runner.UNSEEN, runner.EFFECTIVE).study("two")
    assert with_items.items and with_items.design == runner.second.DESIGNS["CANNOT TELL"] and len(with_items.models) == 7 and "flags_0_8" in with_items.wanted
    assert with_items.store.between == bench.tmp / "second/store"
    alone = bench.new_ledger().rounds(runner.CLOSED).study("two")
    assert "flags_0_8" not in alone.wanted and not alone.items and alone.design == runner.second.Design((5, 20), False) and len(alone.models) == 6 and alone.store.between is None
    assert {name for name, book in alone.wanted.items() if book[0] == runner.EVERYONE} == {"everyone_0_8", "everyone_0_15", *(f"everyone_{p}_8" for p in (1, 2, 3, 4))}


@pytest.mark.parametrize("one, two, note, more", [(runner.UNSEEN, runner.EFFECTIVE, "", 2 + 2 + 7), (runner.CLOSED, None, "", 2 + 6),
                                                  (runner.UNSEEN, "STARTED", "第二轮 BLOCKED：its control failed", 2 + 2 + 6)])
def test_the_count_of_trials_is_the_one_of_the_text(bench, one, two, note, more) -> None:
    """The first round makes them 317: then 328, 325 and 327."""
    bench.told(FIRST, one, bench.tmp / "first", ["main_0_8", "main_0_15", "everyone_0_8", "everyone_0_15"])
    after_the_first = TrialLedger(bench.path).family_count(FAMILY)
    if two:
        bench.told(SECOND, two, bench.tmp / "second", ["main_0_8"])
    bench.text(note).study().run()
    question_two = bench.study("two")
    assert question_two.not_yet() == "" and TrialLedger(bench.path).family_count(FAMILY) + len(question_two.models) - after_the_first == more
    assert str(317 + more) in REAL.read_text()


def test_a_blocked_question_one_keeps_question_two_from_running(bench) -> None:
    assert "question 2 does not run" in bench.rounds(runner.UNSEEN, runner.EFFECTIVE).answered("BLOCKED").study("two").not_yet()


@pytest.mark.parametrize("gain, says", [(6.0, runner.BETTER), (-6.0, runner.WORSE), (0.01, runner.UNSEEN)])
def test_question_one_from_the_lists_to_its_answer(bench, gain, says) -> None:
    bench.rounds().gain = gain
    before = TrialLedger(bench.path).family_count(FAMILY)
    bench.study().run()
    entry = bench.study().of(runner.One.run_id, "verdict")
    d = entry["metrics"]["D, net excess a year in the morning less at the close, pp"]
    assert entry["verdict"] == says and d["low"] < gain < d["high"] and d["estimate"] == pytest.approx(gain, abs=0.6)
    assert entry["metrics"]["of D, the list alone"]["estimate"] == pytest.approx(gain, abs=0.6)
    assert (entry["metrics"]["the list itself"] == "earns more in the morning") is (says == runner.BETTER)
    assert bench.calls[0] == "lists" and sorted(bench.calls[1:]) == sorted(runner.ONE) and TrialLedger(bench.path).family_count(FAMILY) == before + 2
    assert pd.read_parquet(bench.out / "sealed/lists/first_0.parquet").equals(pd.read_parquet(bench.tmp / "first/sealed/lists/main_0.parquet"))
    with pytest.raises(runner.guard.Refused):
        bench.study().run()
    assert "no second run" in bench.capfd.readouterr().out


def test_another_evaluator_stops_question_one_before_an_answer(bench) -> None:
    bench.rounds().unlike = True
    with pytest.raises(runner.Stopped) as stop:
        bench.study().run()
    assert stop.value.code == 4 and "not that of ALPHA_C33:round1: main_0_8 has another net value on 1 days" in bench.capfd.readouterr().out
    assert bench.study().of(runner.One.run_id, "verdict") is None


def test_the_books_at_8_bps_decide(bench) -> None:
    bench.rounds().gain_at_15 = -6.0
    bench.study().run()
    entry = bench.study().of(runner.One.run_id, "verdict")
    assert entry["verdict"] == runner.BETTER and entry["metrics"]["described"]["D at 15 bps"]["high"] < 0


ONLY_STEPS = re.compile(r"(\d\d-\d\d \d\d:\d\d \w+: done in \d+ s\n)*")


@pytest.mark.parametrize("two, more", [(runner.EFFECTIVE, 7), ("BLOCKED", 6)])
def test_question_two_from_its_steps_to_its_verdict(bench, two, more) -> None:
    bench.rounds(runner.UNSEEN, two).study().run()
    assert bench.said and ONLY_STEPS.fullmatch(bench.said)                       # nothing of a result before it stands in the ledger
    bench.capfd.readouterr()                     # and the verdict after it
    trials, bench.gain, bench.calls, bench.said = TrialLedger(bench.path).family_count(FAMILY), 12.0, [], None
    bench.study("two").run()
    assert bench.said and ONLY_STEPS.fullmatch(bench.said) and '"verdict"' in bench.capfd.readouterr().out
    entry, wanted = bench.study("two").of(runner.Two.run_id, "verdict"), bench.study("two").wanted
    said = entry["metrics"]
    assert TrialLedger(bench.path).family_count(FAMILY) == trials + more == said["trials"] and "N = " + str(trials + more) in str(said["gates"])
    assert bench.calls[:9] == ["store", *(f"year_{y}" for y in steps.TEST_YEARS), "lists"] and sorted(bench.calls[9:]) == sorted(wanted) == sorted(said["net values"])
    log = {name: runner.result.daily_log(pd.read_parquet(Path(said["folder"]) / name / "nav.parquet")["nav"], runner.first.CASH[runner.EVERYONE if name.startswith(runner.EVERYONE) else "book"])
           for name in ("main_0_8", "everyone_0_8")}
    assert said["net excess a year in the morning, pp"] == runner.result.interval(log["main_0_8"] - log["everyone_0_8"])
    assert said["after"] == [SECOND if two == runner.EFFECTIVE else FIRST, two if two == runner.EFFECTIVE else runner.UNSEEN, runner.BETTER]
    items = said.get("contribution of the items: less the model with their missing flags alone, pp (decides nothing)")
    assert (items is not None) == (more == 7) and (items is None or items["low"] < 2 < items["high"])
    with pytest.raises(runner.guard.Refused):
        bench.study("two").run()


def test_another_benchmark_than_that_of_question_one_stops_question_two(bench) -> None:
    bench.rounds(runner.UNSEEN, runner.EFFECTIVE).study().run()
    bench.other_benchmark = 1.0
    with pytest.raises(runner.Stopped):
        bench.study("two").run()
    assert "not that of ALPHA_C35:one: everyone_0_8" in bench.capfd.readouterr().out and bench.study("two").of(runner.Two.run_id, "verdict") is None


@pytest.fixture
def market(bench, monkeypatch):
    """Twelve made-up stocks with both panels and the first round's store, for the steps of question 2."""
    bench.rounds(runner.UNSEEN, "BLOCKED").answered(runner.BETTER)
    symbols, knows, prices = world.panels(bench.tmp / "world", 12, 0.0, 1)
    monkeypatch.setattr(world, "FEATURES", 2)
    world.store(bench.tmp / "first/store", bench.tmp / "world", symbols, knows, prices, 1)
    return bench


def test_the_labels_of_question_two_are_those_of_the_morning_panel(market) -> None:
    study = market.study("two")
    study.make_store()
    bars = pd.read_parquet(market.tmp / "world/morning.parquet").query("trade_date >= @steps.TRAINING_FROM").reset_index(drop=True)
    want = runner.label_grids(bars, (bars["is_suspended"] | bars["is_limit_up"]).to_numpy(), study.store, (5, 20))
    for name in ("y5", "exit5", "y20", "exit20"):
        assert np.array_equal(np.array(study.store[name]), want[name], equal_nan=True)
    assert not np.array_equal(np.array(study.store["y5"]), np.array(study.closes["y5"]), equal_nan=True)
    assert min(runner.read_json(study.out / "store.json")["labels at the close that come out again"].values()) == 1


@pytest.mark.parametrize("name", ["y5", "exit20"])
def test_labels_at_the_close_that_do_not_come_out_again_stop_question_two(market, name) -> None:
    path = market.tmp / f"first/store/{name}.npy"
    grid = np.load(path)
    grid[:, 2000:2100] += 1                      # about one row in twenty
    np.save(path, grid)
    with pytest.raises(ValueError, match="does not give the labels of the earlier round"):
        market.study("two").make_store()
    assert not (market.tmp / "two/store").exists()


@pytest.mark.parametrize("off", [0.0, 0.02])
def test_scores_of_the_last_round_that_do_not_come_out_again_stop_question_two(bench, monkeypatch, off) -> None:
    study, own = bench.rounds(runner.UNSEEN, "BLOCKED").answered(runner.BETTER).study("two"), np.random.default_rng(0).normal(size=(4, 9))
    runner.keep_json(bench.tmp / "first/sealed/found/2019.json", {"main": {"accepted": [{"text": "ret1"}]}})
    runner.keep(bench.tmp / "first/sealed/scores/2019.npz", lambda p: np.savez(p, main=own, ridge=own))
    monkeypatch.setattr(runner, "Training", lambda store, year, device, horizons=None: "the close" if store is study.closes else "the morning")
    monkeypatch.setattr(runner, "scores", lambda training, wanted: {m: own + off if training == "the close" else own + 1 for m in wanted})
    if off:
        with pytest.raises(ValueError, match="do not come out again for 2019"):
            study.make_year(2019)
        assert not (study.kept / "scores/2019.npz").exists()
    else:
        study.make_year(2019)
        assert np.array_equal(np.load(study.kept / "scores/2019.npz")["main"], own + 1)


@pytest.mark.parametrize("again", ["main", "another"])
def test_a_list_of_the_last_round_that_does_not_come_out_again_stops_question_two(bench, monkeypatch, again) -> None:
    study = bench.rounds(runner.UNSEEN, "BLOCKED").answered(runner.BETTER).study("two")
    monkeypatch.setattr(runner.earlier.Study, "make_lists",
                        lambda study: runner.keep(study.kept / "lists/base_0.parquet", lambda p: pd.DataFrame({"symbol": [again]}).to_parquet(p)))
    if again == "main":
        study.make_lists()
        assert len(list((study.kept / "lists").glob("everyone_*.parquet"))) == 5
    else:
        with pytest.raises(ValueError, match="does not come out again"):
            study.make_lists()


def test_the_real_text_is_registered_with_each_input_once() -> None:
    """The program finds each input of section 11 once and nothing it does not know; under any other status it refuses."""
    text = REAL.read_text()
    given = runner.guard.registered(text)
    names = ["panel from 2012-01-04", "panel from 2016-01-04", "morning execution", "quarantine"]
    assert [*given] == [*names, "path", "entries", "last hash"] and all(len(values) == 1 for values in given.values())
    assert all(re.fullmatch("[0-9a-f]{64}", given[n][0]) for n in [*names, "last hash"]) and int(given["entries"][0]) > 0
    assert runner.guard.unregistered(text, {n: given[n][0] for n in names}) == []
    draft = re.sub(r"^\*\*状态：REGISTERED\*\*", "状态：**草案，未登记**", text, flags=re.M)
    assert runner.guard.unregistered(draft, {n: given[n][0] for n in names}) == ["its status is not REGISTERED"]


def test_a_start_beside_what_an_earlier_one_has_left_running_is_refused(bench) -> None:
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--out", str(bench.out), "--made-from", "x"])
    try:
        with pytest.raises(runner.guard.Refused):
            bench.rounds().study().run()
        assert f"still at work in this folder: [{left.pid}]" in bench.capfd.readouterr().out and not bench.calls
    finally:
        left.kill()
        left.wait()
    bench.study().run()


def test_a_start_without_room_on_the_disk_is_refused(bench, monkeypatch) -> None:
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda path: SimpleNamespace(free=24.6e9))
    with pytest.raises(runner.guard.Refused):
        bench.rounds().study().run()
    assert "24.6 GB of disk are free, 25 are needed" in bench.capfd.readouterr().out and not bench.calls


@pytest.mark.parametrize("what", ["sealed/lists/main_0.parquet", "sealed/attempt1/everyone_0_8/nav.parquet"])
def test_a_file_that_is_not_the_ledgers_is_refused(bench, what) -> None:
    (bench.rounds().tmp / "first" / what).write_bytes(b"other")
    with pytest.raises((runner.guard.Refused, SystemExit)):
        bench.study().run()
    assert bench.study().of(runner.One.run_id, "verdict") is None


def test_a_book_meets_the_morning_panel_and_the_control_the_daily_one(bench, monkeypatch) -> None:
    seen, asked = [], []
    monkeypatch.setattr(runner.earlier.Study, "book", lambda study: seen.append((study.args.name, runner.first.PANEL, runner.first.VARIANT, runner.books.not_bought(None, None))), raising=False)
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: asked.append(panel) or 0)
    for name in ("main_0", "everyone_0", "first_0"):
        runner.keep(bench.out / f"sealed/lists/{name}.parquet", lambda p: pd.DataFrame({"symbol": ["a"]}).to_parquet(p))
    before, close, morning = (runner.first.PANEL, runner.first.VARIANT), bench.tmp / "world/close.parquet", bench.tmp / "world/morning.parquet"
    for name in runner.ONE:
        bench.study(name=name, command="book").book()
    assert seen == [(name, close if name == "first_0_8" else morning, "A_flags_raw", 0) for name in runner.ONE]
    assert asked == [close] * 5 and (runner.first.PANEL, runner.first.VARIANT) == before                       # what may be bought is asked of the evening of the signal
    monkeypatch.setattr(runner.books, "not_bought", lambda rows, panel: 2)
    with pytest.raises(RuntimeError, match="2 listed names"):
        bench.study(name="main_0_8", command="book").book()
    assert len(seen) == 5


def test_other_constants_last_only_as_long_as_they_are_needed() -> None:
    place = SimpleNamespace(a=1)
    with pytest.raises(KeyError), runner.instead(place, a=2):
        assert place.a == 2
        raise KeyError
    assert place.a == 1


def test_the_study_takes_no_world_and_a_rehearsal_no_real_panel(bench, monkeypatch) -> None:
    with pytest.raises(runner.guard.Refused):
        bench.study(world=None)
    assert "needs a --world" in bench.capfd.readouterr().out
    monkeypatch.setattr(runner.first, "DATA", bench.tmp)
    with pytest.raises(runner.guard.Refused):
        bench.study()
    assert "made up" in bench.capfd.readouterr().out


def test_the_interval_by_period_holds_and_is_narrower_when_noise_leaves_the_next_day() -> None:
    g, n = np.random.default_rng(4), 1611
    between = np.diff(g.normal(0, 0.003, n), prepend=0.0)
    daily = pd.Series(2 / 25_200 + between + np.where(np.arange(n) % 5 == 0, g.normal(0, 0.001, n), 0), pd.bdate_range("2019-01-09", periods=n))
    by, day = runner.by_period(daily), runner.result.interval(daily)
    assert by["estimate"] == pytest.approx(day["estimate"]) and by["periods"] == 322 and by["sessions"] == 1611
    assert by["low"] < 2 < by["high"] and by["standard_error"] < 0.7 * day["standard_error"]
    assert [runner.outcome(*x) for x in ((0.1, 2), (-2, -0.1), (-1, 1), (0.0, 1), (-1, 0.0))] == [runner.BETTER, runner.WORSE, runner.UNSEEN, runner.UNSEEN, runner.UNSEEN]
    with pytest.raises(ValueError):
        runner.outcome(np.nan, 1)


def test_a_label_starts_at_the_next_morning_one_can_buy() -> None:
    days = pd.bdate_range("2025-07-01", "2025-08-29")
    n, price = len(days), 10 * 1.01 ** np.arange(len(days))
    bars = pd.concat([pd.DataFrame({"symbol": s, "trade_date": days, "close": price, "adjust_factor": 1.0, "gap_classification": GAP_TRADED}) for s in ("a", "b")], ignore_index=True)
    bars.loc[20:n - 1, "close"] /= 2                             # a bonus of one for one
    bars.loc[20:n - 1, "adjust_factor"] = 2.0
    bars.loc[n + 7, "gap_classification"] = GAP_NO_TRADE         # a morning without a trade is a row, an announced halt is none
    bars.loc[n + 9, "gap_classification"] = "SUSPENDED"
    cannot = np.zeros(len(bars), bool)
    cannot[[4, n + 7]] = True
    got = runner.label_grids(bars, cannot, SimpleNamespace(symbols=pd.Index(["a", "b"]), sessions=days), (5,))
    assert np.isnan(got["y5"][0, 3]) and got["y5"][0, [0, 2, 4, 15]] == pytest.approx(1.01 ** 5 - 1)          # day 4 cannot be bought; the bonus between is no loss
    assert np.isnan(got["y5"][1, 6]) and got["exit5"][1, 0] == 6 and got["exit5"][1, 5] == 12                # the halted day 9 does not count
    assert got["y5"][1, 5] == pytest.approx(1.01 ** 6 - 1) and np.isnan(got["y5"][0, -6:]).all() and np.isfinite(got["y5"][0, -7])


def test_the_new_labels_cover_the_old_ones_and_nothing_else(tmp_path) -> None:
    for folder, value in (("first", 1.0), ("second", 2.0), ("own", 3.0)):
        (tmp_path / folder).mkdir()
        for name in {"first": ("close", "y5", "roe_q"), "second": ("y5", "roe_q"), "own": ("y5",)}[folder]:
            np.save(tmp_path / folder / f"{name}.npy", np.array([value]))
    both, one = runner.Layers(tmp_path / "first", tmp_path / "second", tmp_path / "own"), runner.Layers(tmp_path / "first", None, tmp_path / "own")
    assert [float(both[name][0]) for name in ("close", "roe_q", "y5")] == [1, 2, 3] and [float(one[name][0]) for name in ("close", "roe_q", "y5")] == [1, 1, 3]
