"""Runner of the second round: what follows from which verdict, what it may read of the first round, the control before any price.

The order of the ledger, the seals and the corrections are the first round's own code; its tests are in ``test_alpha_c33_runner``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.research import alpha_steps as steps  # noqa: E402
from quantagent.research.trial_ledger import FAMILY_ALPHA_DISCOVERY, TrialLedger, TrialRecord  # noqa: E402
from tests.research.fund_c33_bench import TEXT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import alpha_c34 as runner  # noqa: E402

DAYS = pd.bdate_range("2019-01-09", "2025-08-29")
SEED = 3
#: what the evaluator prints, and an exception that quotes a figure
LOG = """C_flags_eligible_delay1      ann  +23.47% | excess   +8.43% | sharpe  1.65 | maxDD 22.83%
Traceback (most recent call last):
  File "/x/evaluator.py", line 12, in run
    raise KeyError("growth 23.47")
KeyError: 'growth 23.47'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/x/scripts/evaluator.py", line 34, in run
    raise ValueError(f"main_0_8 earned {x}")
quantagent.errors.BadBook: main_0_8 earned 23.47% (np.float64(-0.2347), 2.347e-01, x23.47) up to 2025-08-29
 more: 8.43
"""


class Bench:
    """A finished first round of stand-ins; ``extra`` is what the lists of this round earn above the benchmark, per cent a year."""

    def __init__(self, tmp_path, monkeypatch, capfd):
        self.tmp, self.out, self.first, self.path, self.capfd = tmp_path, tmp_path / "out", tmp_path / "first", tmp_path / "ledger.jsonl", capfd
        self.real, self.extra, self.fails, self.calls, self.rules, self.days = False, 20.0, "", [], "as it is", len(DAYS)
        self.unlike, self.other_price = [], 0
        monkeypatch.setattr(runner.first, "LEDGER", self.path)
        monkeypatch.setattr(runner, "DOC", tmp_path / "text.md")
        monkeypatch.setattr(runner, "FIRST", self.first)
        monkeypatch.setattr(runner, "PINS", tmp_path / "pins_of_the_study.json")
        self.items, self.reading = tmp_path / "items", tmp_path / "g5_reading.json"
        self.items.write_text("items")
        self.reading.write_text("read")
        self.sheet = tmp_path / "sheet.csv"
        self.sheet.write_text("sheet")
        monkeypatch.setattr(runner, "READING", self.reading)
        monkeypatch.setattr(runner, "SHEET", self.sheet)
        monkeypatch.setattr(runner, "STORE", tmp_path / "store.json")
        monkeypatch.setattr(runner.company, "SHEET_SHA256", runner.hash_file(self.sheet))
        monkeypatch.setattr(runner.company, "SHA256", runner.hash_file(self.items))
        monkeypatch.setattr(runner.company, "READING_SHA256", runner.hash_file(self.reading))
        monkeypatch.setattr(runner.Study, "inputs", lambda study: {"first round": study.pins, "company items": self.items})
        monkeypatch.setattr(runner.second, "valued", lambda store, phase: DAYS)
        self.not_final = runner.Study.not_final
        monkeypatch.setattr(runner.Study, "not_final", lambda study: self.unlike)
        monkeypatch.setattr(runner.guard, "sealed", self.child)
        monkeypatch.setattr(runner.first, "current_git_hash", lambda: "abc")
        run = runner.first.subprocess.run
        monkeypatch.setattr(runner.first.subprocess, "run", lambda c, **k: SimpleNamespace(stdout="") if c[:2] == ["git", "status"] else run(c, **k))
        monkeypatch.delenv("QUANTAGENT_HOME", raising=False)

    def first_round(self, verdict="EFFECTIVE", real=False):
        self.real, folder = real, self.first / "sealed/attempt1"
        self.family = FAMILY_ALPHA_DISCOVERY + ("" if real else "_rehearsal")
        for year in steps.TEST_YEARS:
            runner.keep_json(self.first / f"sealed/found/{year}.json", {"main": {"accepted": [{"text": f"rank(ts_mean(ret1, {n}))"} for n in (5, 10)]}})
            runner.keep(self.first / f"sealed/scores/{year}.npz", lambda p: np.savez(p, main=np.ones((4, 3)), ridge=np.zeros((4, 3))))
        runner.keep(self.first / "store/close.npy", lambda p: p.write_text("prices"))
        runner.keep_json(runner.STORE, {"close.npy": runner.hash_file(self.first / "store/close.npy")})
        runner.keep(self.first / "sealed/lists/main_0.parquet", lambda p: pd.DataFrame({"symbol": ["a"]}).to_parquet(p))
        for name in runner.REUSED:
            runner.keep(folder / name / "nav.parquet", lambda p, n=name: self.nav(*runner.first.BOOKS[n], extra=10).rename("nav").to_frame().to_parquet(p))
        ledger = TrialLedger(self.path)
        ledger.record_trials([TrialRecord("other", "x", "c", "g", "h", {}, {}, "not_used", trials=1)])
        ledger.begin_run(self.family, run_id=runner.first.RUN_ID, command="c", git_hash="g", config_hash="h", window={}, planned_trials=5)
        books = {"folder": str(folder), "lists": {"main_0": runner.hash_file(self.first / "sealed/lists/main_0.parquet")}}
        given = {"folder": str(folder), "net values": {n: runner.hash_file(folder / n / "nav.parquet") for n in runner.REUSED}} if verdict != "BLOCKED" else {"why": "no list"}
        ledger.record_trials([TrialRecord(self.family, f"{runner.first.RUN_ID}:{kind}#1", "c", "g", "h", {}, metrics, said, trials=0)
                              for kind, metrics, said in (("books", books, "started"), ("verdict", given, verdict))])
        self.before = len(ledger.read())
        return self.write_text("草案")

    def write_text(self, status="REGISTERED"):
        first = TrialLedger(self.path).read()[0]["record_hash"]
        rules = "".join(f"\n## {n}. rule {n}\n\n{self.rules}\n" for n in range(1, 11))
        digest = runner.hash_file(runner.PINS) if runner.PINS.exists() else "0" * 64
        runner.DOC.write_text(TEXT.format(status=status, rules=rules, inputs=f"| first round | {digest} |\n| company items | {runner.hash_file(self.items)} |", ledger=self.path, entries=1, last=first, fixes=""))
        return self

    def nav(self, who, phase, bps, extra):
        extra = 10 if who == "first" else extra - 6 * (who == "flags")
        market, own = np.random.default_rng(1).normal(0.0004, 0.01, len(DAYS)), np.random.default_rng(phase + int(extra))
        gain = 0 if who == runner.EVERYONE else extra / 25_200 + own.normal(0, 0.003, len(DAYS)) - (bps - 8) * 1e-5
        return pd.Series((1e9 if who == runner.EVERYONE else 3e7) * np.exp(np.cumsum(market + gain)), DAYS)

    def child(self, command, folder):
        what, name = command[2], command[4]
        self.calls.append(name)
        assert Path(command[1]).name == "alpha_c34.py" and command[command.index("--first") + 1] == str(self.first)
        assert command[command.index("--device") + 1] == "cuda" and ("--rehearsal" in command) != self.real
        kinds = [r["trial_id"].split("#")[0].split(":", 1)[1] for r in TrialLedger(self.path).read()[self.before:]]
        assert kinds[:2] == ["round2:rules", "round2:start"] and "round2:verdict" not in kinds and (what == "book") == ("round2:books" in kinds)
        folder.mkdir(parents=True)
        if name == self.fails:
            (folder / "log.txt").write_text(LOG)
            return 1
        if name == "lists":
            for name in (*(f"main_{phase}" for phase in runner.first.PHASES), "flags_0", "first_0"):
                runner.keep(self.out / f"sealed/lists/{name}.parquet", lambda p, n=name: pd.DataFrame({"symbol": [n]}).to_parquet(p))
            runner.keep_json(self.out / "sealed/lists/shapes.json", {"main_0": {"industry": 0.2, "name": 0.004, "names": 250, "capacity": 1e8}})
        if what == "book":
            nav = self.nav(*runner.BOOKS[name], extra=self.extra)
            nav.iloc[700] += self.other_price * (name == "first_0_8")
            nav.iloc[:self.days].rename("nav").to_frame().to_parquet(folder / "nav.parquet")
            runner.keep_json(folder / "result.json", {"turnover": 0.1})
        return 0

    def __call__(self, *command):
        mode = [] if self.real else ["--rehearsal", str(SEED), "--ledger", str(self.path)]
        runner.main([*command, "--out", str(self.out), "--first", str(self.first), *mode])

    def study(self, **more):
        given = {"rehearsal": None if self.real else SEED, "ledger": None if self.real else self.path, "out": self.out, "first": self.first, "device": "cuda",
                 "made_from": None, "command": "step", "because": None, "name": None}
        return runner.Study(SimpleNamespace(**{**given, **more}))

    def new(self):
        return TrialLedger(self.path).read()[self.before:]


@pytest.fixture
def bench(tmp_path, monkeypatch, capfd):
    return Bench(tmp_path, monkeypatch, capfd)


@pytest.mark.parametrize("verdict, horizons, styles", [("EFFECTIVE", (5, 20), False), ("CANNOT TELL", (20, 60), True)])
def test_what_is_run_follows_from_the_verdict_in_the_ledger(bench, verdict, horizons, styles) -> None:
    bench.first_round(verdict, real=True)
    bench("pin")
    bench.write_text()
    bench("run")
    assert (bench.study().design.horizons, bench.study().design.styles) == (horizons, styles)
    assert bench.calls[:9] == ["store", *(f"year_{y}" for y in range(2019, 2026)), "lists"] and sorted(bench.calls[9:]) == sorted(runner.BOOKS)
    assert set(runner.BOOKS) == {"main_0_8", "main_0_15", "main_1_8", "main_2_8", "main_3_8", "main_4_8", "flags_0_8", "first_0_8"}
    said = bench.new()[-1]
    assert [(r["trial_id"].split(":")[-1].split("#")[0], r["trials"]) for r in bench.new()] == [("rules", 0), ("start", 2), ("books", 0), ("verdict", 0)]
    result = said["metrics"]
    assert result["trials"] == 319 and result["after the first round's verdict"] == verdict and len(result["gates"]) == 14
    assert abs(result["net excess a year, pp"]["estimate"] - 20) < 6 and said["verdict"] in ("GOAL REACHED IN DEVELOPMENT", "EFFECTIVE")
    gap = np.log(bench.nav("main", 0, 8, 20.0) / bench.nav("main", 0, 8, 10)).diff().mean() * 25_200
    assert result["less the first round's main model, pp (decides nothing)"]["estimate"] == pytest.approx(gap, abs=0.1)
    gap = np.log(bench.nav("main", 0, 8, 20.0) / bench.nav("flags", 0, 8, 20.0)).diff().mean() * 25_200
    assert result["contribution of the items: less the model with their missing flags alone, pp (decides nothing)"]["estimate"] == pytest.approx(gap, abs=0.1)
    excess = np.log(bench.nav("main", 0, 8, 20.0) / bench.nav(runner.EVERYONE, 0, 8, 0) / 0.03)
    excess = excess.diff().fillna(excess.iloc[0])                # the 77 of the test of the items too; its own entry is not in this ledger
    also = next(value for name, value in result["described"].items() if "N = 396" in name)
    assert also == pytest.approx(runner.result.deflated(excess, 396), rel=1e-9) and also < runner.result.deflated(excess, 319)
    with pytest.raises(runner.guard.Refused):
        bench("run")                                             # one verdict
    assert len(bench.new()) == 4


@pytest.mark.parametrize("verdict", ["GOAL REACHED IN DEVELOPMENT", "CLOSED (this configuration)", "BLOCKED"])
def test_other_verdicts_have_no_second_round_here(bench, capfd, verdict) -> None:
    bench.first_round(verdict, real=True)
    if verdict == "BLOCKED":
        with pytest.raises(runner.guard.Refused):
            bench("pin")
    else:
        bench("pin")
    bench.write_text()
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert bench.calls == [] and bench.new() == [] and "REFUSED" in capfd.readouterr().out


def test_nothing_runs_before_the_registration_or_with_another_first_round(bench, capfd) -> None:
    bench.first_round(real=True)
    with pytest.raises(runner.guard.Refused):
        bench("run")                                             # nothing is pinned
    bench("pin")
    bench.write_text("草案")
    with pytest.raises(runner.guard.Refused):
        bench("run")
    for wrong in ({"device": "cpu"}, {"first": bench.tmp / "elsewhere"}):
        with pytest.raises(runner.guard.Refused):
            bench.study(**wrong)
    bench.write_text()
    for file, was in ((bench.items, "items"), (bench.reading, "read"), (bench.sheet, "sheet")):
        file.write_text("another")
        with pytest.raises(runner.guard.Refused):
            bench("run")
        assert "not what the loader names" in capfd.readouterr().out
        file.write_text(was)
    entry = TrialLedger(bench.path).read()[-1]
    TrialLedger(bench.path).record_trials([TrialRecord(bench.family, f"{runner.first.RUN_ID}:verdict#2", "c", "g", "h", {}, entry["metrics"], "CANNOT TELL", trials=0)])
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert "pinned for another verdict" in capfd.readouterr().out and bench.calls == []


def test_only_the_files_the_ledger_names_are_pinned_and_read(bench, capfd) -> None:
    bench.first_round()
    bench("pin")
    pins, study = runner.read_json(bench.first / "pins.json"), bench.study()
    assert {"store/close.npy", "sealed/found/2019.json", "sealed/scores/2025.npz", "sealed/lists/main_0.parquet", "sealed/attempt1/everyone_4_8/nav.parquet"} < set(pins["files"])
    assert study.pinned("store/close.npy") == bench.first / "store/close.npy"
    (bench.first / "store/close.npy").write_text("other prices")
    with pytest.raises(runner.guard.Refused):
        study.pinned("store/close.npy")
    with pytest.raises(runner.guard.Refused):
        study.make_store()                                       # looks at every file before it makes anything
    nav = bench.first / "sealed/attempt1/everyone_0_8/nav.parquet"
    bench.nav(runner.EVERYONE, 1, 8, 0).mul(1.01).rename("nav").to_frame().to_parquet(nav)
    with pytest.raises(runner.guard.Refused):
        bench("pin")
    assert "not the files the ledger names" in capfd.readouterr().out


def test_the_store_is_the_one_the_searches_of_the_first_round_read(bench, capfd) -> None:
    listed = json.loads((runner.REPO / "configs/alpha_c34_store_of_the_first_round.json").read_text())
    assert len(listed) == 80 and {"close.npy", "y5.npy", "y20.npy", "exit20.npy", "universe.npy", "library_2025.npy", "sessions.parquet", "symbols.parquet"} < set(listed)
    bench.first_round(real=True)
    for name, text in (("close.npy", "other"), ("more.npy", "x")):
        (bench.first / f"store/{name}").write_text(text)
        with pytest.raises(runner.guard.Refused):
            bench("pin")
        assert f"['{name}']" in capfd.readouterr().out and not runner.PINS.exists()
        (bench.first / "store/close.npy").write_text("prices")
    (bench.first / "store/more.npy").unlink()
    (bench.first / "store/close.npy").rename(bench.first / "store/shut.npy")
    with pytest.raises(runner.guard.Refused):
        bench("pin")
    (bench.first / "store/shut.npy").rename(bench.first / "store/close.npy")
    bench("pin")


def test_a_step_by_hand_needs_the_code_of_the_last_start(bench) -> None:
    bench.first_round(real=True)
    bench("pin")
    bench.write_text()
    with pytest.raises(runner.guard.NotAuthorised):
        bench.study(name="nothing").step()                       # no start
    bench("run")
    made = bench.out / "made_from.json"
    with pytest.raises(AttributeError, match="make_nothing"):    # allowed: it goes on to the step itself
        bench.study(name="nothing", made_from=made).step()
    study = bench.study(name="nothing", made_from=made)
    study.made_from["code"]["scripts/alpha_c34.py"] = "another"
    with pytest.raises(runner.guard.NotAuthorised):
        study.step()


def test_what_a_finished_step_wrote_is_looked_at_before_it_is_used_again(bench, capfd) -> None:
    bench.first_round()
    bench("pin")
    bench.fails = "main_2_8"
    with pytest.raises(SystemExit):
        bench("run")
    path = bench.out / "sealed/lists/main_3.parquet"
    assert runner.read_json(bench.out / "done/lists.json")["made"]["sealed/lists/main_3.parquet"] == runner.hash_file(path)
    was, bench.fails, bench.calls = path.read_bytes(), "", []
    path.write_bytes(was + b" ")
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert bench.calls == [] and "what the step lists wrote was changed" in capfd.readouterr().out
    path.write_bytes(was)
    bench("run")
    assert set(bench.calls) == set(runner.BOOKS)


def test_a_verdict_that_fails_shows_where_and_no_figure(bench, capfd, monkeypatch) -> None:
    bench.first_round(real=True)
    bench("pin")
    bench.write_text()

    def gates(*args, **how):
        raise KeyError(f"excess {1234 / 100} of main_0_8")

    monkeypatch.setattr(runner.result, "gates", gates)
    with pytest.raises(runner.guard.Refused) as stop:
        bench("run")
    said = capfd.readouterr().out
    assert "in weigh" in said and "'excess # of main_0_8'" in said and "12.34" not in said and stop.value.__suppress_context__
    assert [r["trials"] for r in bench.new()] == [0, 2, 0]


def test_a_step_that_fails_leaves_no_price(bench, capfd) -> None:
    bench.first_round()
    bench("pin")
    for bench.fails in ("year_2021", "lists"):                   # the control stands in these steps
        bench.calls = []
        with pytest.raises(SystemExit) as stop:
            bench("run")
        assert stop.value.code == 4 and not set(bench.calls) & set(runner.BOOKS)
    assert [r["trials"] for r in bench.new()] == [0, 2]
    bench.fails, bench.calls = "", []
    bench("run")
    assert set(bench.calls) == {"lists", *runner.BOOKS}          # what was finished is not done again


@pytest.mark.parametrize("fails", ["year_2021", "main_2_8"])
def test_a_failed_step_or_book_tells_its_cause_without_a_figure(bench, capfd, fails) -> None:
    bench.first_round(real=True)
    bench("pin")
    bench.write_text()
    bench.fails = fails
    with pytest.raises(SystemExit) as stop:
        bench("run")
    said = capfd.readouterr().out
    assert stop.value.code == 4 and "quantagent.errors.BadBook: main_0_8 earned # (#(#), # #) up to #\n" in said
    assert not any(figure in said for figure in ("23.47", "2347", "2.347", "8.43", "1.65", "KeyError", "excess", "more"))
    assert runner.without_figures("earned23 int64 year_2021 up_3 main_0") == "# # year_2021 # main_0"
    assert runner.cause(bench.tmp / "none.txt") == "no exception in its log"
    (bench.tmp / "killed.txt").write_text("ann +23.47%\n")
    assert runner.cause(bench.tmp / "killed.txt") == "no exception in its log"


def test_books_of_other_days_stop_the_pin_before_any_fit(bench, capfd, monkeypatch) -> None:
    bench.first_round(real=True)
    for wrong in (DAYS[1:], DAYS[:-1], DAYS.astype("datetime64[us]"), DAYS.tz_localize("UTC")):
        monkeypatch.setattr(runner.second, "valued", lambda store, phase, days=wrong: days if phase == 3 else DAYS)
        with pytest.raises(runner.guard.Refused):
            bench("pin")
        said = capfd.readouterr().out
        assert f"everyone_3_8: {len(DAYS)} rows of datetime64[ns]" in said and "everyone_2_8" not in said and not runner.PINS.exists()
    monkeypatch.setattr(runner.second, "valued", lambda store, phase: DAYS)
    monkeypatch.setattr(runner.pd, "read_parquet", lambda path, read=pd.read_parquet: read(path).where(np.arange(len(DAYS))[:, None] != 5) if "everyone_1" in str(path) else read(path))
    with pytest.raises(runner.guard.Refused):
        bench("pin")
    assert "everyone_1_8: 1 rows are no positive number" in capfd.readouterr().out


def test_an_own_book_of_other_days_stops_before_the_verdict(bench) -> None:
    bench.first_round()
    bench("pin")
    bench.days = len(DAYS) - 2
    with pytest.raises(ValueError, match="other days than their signals say: main_0_8: "):
        bench("run")
    assert [r["trials"] for r in bench.new()] == [0, 2, 0]                                 # rules, start, books: no verdict


def test_an_evaluator_that_prices_the_first_list_otherwise_stops_the_run_before_the_verdict(bench) -> None:
    bench.first_round(real=True)
    bench("pin")
    bench.write_text()
    bench.other_price = 1e-7                                     # of thirty million
    with pytest.raises(ValueError, match=rf"another net value on 1 of {len(DAYS)} days"):
        bench("run")
    assert [r["trials"] for r in bench.new()] == [0, 2, 0]


def test_text_and_program_are_those_of_the_commit_named_before_the_verdict(bench, monkeypatch, capfd) -> None:
    repo, original = bench.tmp / "repo", bench.not_final
    doc, named, code = repo / "docs/text.md", repo / runner.NAMED, repo / "src/quantagent/x.py"
    text = lambda rule="r", fix="", status="草案": f"# T\n{status}\n" + "".join(f"\n## {n}. t\n\n{rule}\n" for n in range(1, 11)) + f"\n## 11. i\n\n{fix}\n\n## 12. h\n"  # noqa: E731

    def git(*command, day="2026-12-26T21:00:00+09:00"):
        env = {**os.environ, "GIT_COMMITTER_DATE": day, "GIT_AUTHOR_DATE": day}
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *command], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout.strip()

    def commit(path, content, **when):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        git("add", "-A")
        git("commit", "-qm", "c", **when)
        return git("rev-parse", "HEAD")

    repo.mkdir()
    git("init", "-q")
    commit(code, "x = 1\n")
    final = commit(doc, text())
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(runner, "DOC", doc)
    monkeypatch.setattr(runner, "PROGRAM", (runner.PROGRAM[0],))
    verdict = {"recorded_at": "2026-12-27T00:00:00+00:00"}
    study = SimpleNamespace(of_the_first=lambda kind: verdict)
    commit(named, "nothing\n")
    assert "names 0 final commits" in original(study)[0]
    commit(named, f"- ALPHA_C34 定稿提交：`{final}`（说明）\n")
    assert original(study) == []
    commit(repo / "src/readme.txt", "other")
    commit(doc, text(fix="| first round | 1 |", status="REGISTERED"))
    assert original(study) == []                                 # the status and section 11 are filled in later
    commit(doc, text(rule="another"))
    assert len(original(study)) == 10
    commit(doc, text())
    commit(code, "x = 2\n")
    assert original(study) == ["src/quantagent/x.py is not that of the final commit, and section 11 does not say why"]
    commit(doc, text(fix="- 更正 `src/quantagent/x.py`："))
    assert len(original(study)) == 1
    commit(doc, text(fix="- 更正 `src/quantagent/x.py`：除以零"))
    assert original(study) == []
    verdict["recorded_at"] = "2026-12-26T12:00:00+00:00"         # the same second as the commit
    assert "not older than" in original(study)[0]
    late = commit(doc, text(rule="chosen after"), day="2026-12-27T10:00:00+09:00")
    verdict["recorded_at"] = "2026-12-27T00:00:00+00:00"
    commit(named, f"ALPHA_C34 定稿提交：`{late}`\n")
    assert "not older than" in original(study)[0]
    commit(named, f"ALPHA_C34 定稿提交：`{late}`\nALPHA_C34 定稿提交：`{final}`\n")
    assert "names 2 final commits" in original(study)[0]
    commit(named, f"ALPHA_C34 定稿提交：`{'a' * 40}`\n")
    assert "not part of this history" in original(study)[0]


def test_nothing_is_pinned_or_run_when_the_text_is_not_the_final_one(bench, capfd) -> None:
    bench.first_round(real=True)
    bench.unlike = ["section 6 is not that of the final commit"]
    with pytest.raises(runner.guard.Refused):
        bench("pin")
    assert not runner.PINS.exists()
    bench.unlike = []
    bench("pin")
    bench.write_text()
    bench.unlike = ["section 6 is not that of the final commit"]
    with pytest.raises(runner.guard.Refused):
        bench("run")
    assert bench.new() == [] and capfd.readouterr().out.count("section 6 is not that of the final commit") == 2


@pytest.mark.parametrize("other", [0.0, 1e-7])
def test_the_control_is_made_twice_and_compared_to_the_last_bit(bench, monkeypatch, capfd, other) -> None:
    bench.first_round()
    bench("pin")
    made = []

    def scores(training, texts):
        made.append(tuple(texts))
        return {"main": np.ones((4, 3)) + other * (len(made) == 6), "ridge": np.zeros((4, 3))}

    monkeypatch.setattr(runner, "Training", lambda store, year, device: year)
    monkeypatch.setattr(runner, "scores", scores)
    monkeypatch.setattr(runner.Study, "make_store", lambda study: None)
    monkeypatch.setattr(runner.guard, "sealed", lambda command, folder: bench.study(name=command[4], made_from=Path(command[command.index("--made-from") + 1])).step())
    with pytest.raises(SystemExit) as stop:
        bench("twice")
    said = capfd.readouterr().out
    assert stop.value.code == (5 if other else 0) and made == [("main",), ("main", "second")] * 7
    assert ("2021 main: 12 of 12 cells differ, at most by 1e-07" in said) == bool(other) and said.count(" 0 of 12 ") == 14 - bool(other)
    with pytest.raises(runner.guard.Refused):
        bench("twice")                                           # a folder with results
    bench.real = True
    with pytest.raises(runner.guard.Refused):
        bench.study(command="twice", out=bench.tmp / "new").twice()


def test_a_rehearsal_shows_no_mean_of_a_real_return(bench) -> None:
    """The books of a rehearsal earn 25 a year here; with every day turned at random nothing of it is left, only its spread."""
    bench.extra = 25.0
    bench.first_round()
    bench("pin")
    bench("run")
    said = bench.new()[-1]["metrics"]
    assert abs(said["net excess a year, pp"]["estimate"]) < 8 and abs(said["less the first round's main model, pp (decides nothing)"]["estimate"]) < 10
    assert said["described"]["main"]["tracking_error_pct"] == pytest.approx(0.003 * 252 ** 0.5 * 100, rel=0.1) and said["trials"] == 7
    numbers = json.dumps(said)
    real = np.log(bench.nav(runner.EVERYONE, 0, 8, 0) / 1e9)
    assert f"{float(np.expm1(real.iloc[-1] / ((DAYS[-1] - DAYS[0]).days + 1) * 365.25) * 100):.3f}"[:5] not in numbers


def test_the_lists_of_the_first_round_come_out_again_or_nothing_goes_on(bench, monkeypatch) -> None:
    """In this process, with a list maker that says what it was given."""
    bench.first_round("CANNOT TELL")
    given = []

    class Pool:
        def __init__(self, *args, **how): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False

        def submit(self, work, *args, **how):
            given.append(how)
            return SimpleNamespace(result=lambda: work(*args, **how))

    days = pd.bdate_range("2019-01-01", periods=9)
    shape = (4, 9)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(runner.books, "betas", lambda store, device: np.ones(shape))
    monkeypatch.setattr(runner.second, "styles", lambda store, device, of=None: {name: np.zeros(shape) for name in of or ["volatility"]})
    monkeypatch.setattr(runner.second, "tilts", lambda store, book, values: {name: np.array([0.1, 0.3]) for name in values})
    monkeypatch.setattr(runner.books, "signal_days", lambda store, phase: [phase])
    monkeypatch.setattr(runner.books, "shape", lambda store, book: {})
    monkeypatch.setattr(runner.books, "as_rows", lambda store, book: pd.DataFrame({"trade_date": days[list(book)], "stock": [int(v[0]) for v in book.values()]}))
    monkeypatch.setattr(runner.books, "lists", lambda store, scores, beta, on, **how: {t: np.array([scores[:, t].argmax()]) for t in on})
    tilts = {"volatility": 0.04}
    monkeypatch.setattr(runner.second, "largest_tilts", lambda store, book, values: tilts)
    monkeypatch.setattr(runner.Study, "scores", lambda study, shape: {"first": np.eye(4, 9), "main": np.eye(4, 9)[::-1], "flags": np.eye(4, 9)[::-1]})
    write = lambda stock: pd.DataFrame({"trade_date": days[[0]], "stock": [stock]}).to_parquet(bench.first / "sealed/lists/main_0.parquet")  # noqa: E731

    def pinned():
        study = bench.study()
        runner.keep_json(study.pins, {"verdict": "CANNOT TELL", "record_hash": TrialLedger(bench.path).read()[-1]["record_hash"],
                                      "files": {"sealed/lists/main_0.parquet": runner.hash_file(bench.first / "sealed/lists/main_0.parquet")}})
        return study

    write(1)
    with pytest.raises(ValueError, match="does not come out again"):
        pinned().make_lists()
    assert not (bench.out / "sealed/lists").exists()
    write(0)
    pinned().make_lists()
    assert given[-7] == {} and all(how["slack"] == runner.second.STYLE_SLACK and set(how["tilts"]) == {"volatility"} for how in given[-6:])     # the control has no limit
    assert len(list((bench.out / "sealed/lists").glob("*.parquet"))) == 7
    assert runner.read_json(bench.out / "sealed/lists/shapes.json")["main_3"] == {"mean tilt, rise of 20 days": pytest.approx(0.2), "largest tilt": tilts}
    tilts["volatility"] = runner.second.STYLE_SLACK + 0.001
    with pytest.raises(ValueError, match="outside the limit"):
        pinned().make_lists()


def test_real_scores_are_used_and_a_rehearsal_has_random_ones(bench) -> None:
    bench.first_round(real=True)
    bench("pin")
    shape = (4, 3 * len(steps.TEST_YEARS))
    for n, year in enumerate(steps.TEST_YEARS):
        runner.keep(bench.out / f"sealed/scores/{year}.npz", lambda p, v=n: np.savez(p, main=np.full((4, 3), v), flags=np.full((4, 3), -v)))
    got = bench.study().scores(shape)
    assert (got["first"] == 1).all() and got["main"][0].tolist() == np.repeat(range(7), 3).tolist()
    assert np.array_equal(got["flags"], -got["main"])
    bench.real, bench.path = False, bench.tmp / "another.jsonl"
    (bench.first / "pins.json").write_text(runner.PINS.read_text())
    made_up = bench.study().scores(shape)
    assert np.array_equal(made_up["first"], runner.books.random_scores(shape, SEED)) and not np.isin(made_up["main"], [*got["main"].ravel(), *made_up["first"].ravel()]).any()


def test_the_text_names_the_ledger_before_anything_is_pinned() -> None:
    assert runner.guard.ledger_path(runner.DOC.read_text()) == runner.first.LEDGER


def test_the_program_of_this_round_is_part_of_its_basis(bench) -> None:
    bench.first_round()
    bench("pin")
    study = bench.study()
    assert {"scripts/alpha_c34.py", "scripts/alpha_c33.py", "src/quantagent/research/alpha_second.py"} < set(study.code())
    assert runner.FIRST == bench.first and runner.Study.run_id != runner.first.Study.run_id
