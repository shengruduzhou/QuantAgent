"""The commands of scripts/hybrid_evening.py on made-up tables: each builder gives the day that its table has, and the four commands hold together."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import hybrid_evening as program  # noqa: E402

from quantagent.data.ashare.slow_characteristics import quarter_number  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from tests.data.test_panel_build import store  # noqa: E402, F401
from tests.factors import test_company_items as companies  # noqa: E402
from tests.factors import test_published_items as measures  # noqa: E402
from tests.factors.test_library_cuts import data, ready  # noqa: E402, F401
from tests.research import hybrid_cut  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402
from tests.test_label_end_dates import register_inputs  # noqa: E402
from tests.research.test_alpha_c37_runner import built, small  # noqa: E402, F401
from tests.research import test_hybrid_evening_more as later  # noqa: E402

company_world, measure_files, measure_world, measures_built = companies.world, measures.files, measures.world, measures.built
keep_json, hash_file = program.first.keep_json, program.hash_file
NOBODY = {"decision": None}
NOBODY_LACKS = {"of the day": {}, "listed": 90, "before": [], "by session": {}, "few warned": [], "filled": [], "without a listing day": []}


@pytest.fixture(autouse=True)
def nobody_has_decided(tmp_path_factory, monkeypatch):
    """Whatever the owner has decided meanwhile: the tests have a file of their own, and it is empty."""
    path = tmp_path_factory.mktemp("decision") / "hybrid_evening.json"
    keep_json(path, NOBODY)
    monkeypatch.setattr(program, "DECISION", path)
    return path


def _raw(data, **more):
    return evening.Raw(data, data / "flows", data / program.published.CALENDAR, NOBODY, **more)


# -- the builders ----------------------------------------------------------------------------------------

def test_the_library_of_a_day_is_that_of_the_stored_files(ready, tmp_path):  # noqa: F811
    day = pd.Timestamp("2025-03-31")
    found = program.library_part(_raw(ready), day, tmp_path)
    assert list(found) == ["symbol", "trade_date", *(n for some in program.cuts.FACTORS.values() for n in some)] and len(found) == 14 and list(tmp_path.iterdir()) == []
    for file, names in program.cuts.FACTORS.items():
        stored = pd.read_parquet(ready / program.cuts.PANEL / f"{file}.parquet", columns=["symbol", *names], filters=[("trade_date", "==", day)]).set_index("symbol")
        pd.testing.assert_frame_equal(found.set_index("symbol")[names], stored.loc[found["symbol"]], check_exact=True)


def test_only_the_files_behind_the_values_must_be_the_registered_ones(ready, tmp_path, monkeypatch):  # noqa: F811
    """A daily job rewrites the notices of delistings, which give states and no value."""
    shutil.copytree(ready / "u0", tmp_path / "u0")
    register_inputs(tmp_path / "u0", monkeypatch)
    names = program.cuts.gold.INPUT_FILES
    (tmp_path / "u0" / names["delisting_notices"]).write_bytes(b"another")
    assert set(program.bars_as_registered(tmp_path / "u0")) == {f"u0/{names[name]}" for name in program.cuts.CUT_FILES}
    (tmp_path / "u0" / names["adjust_factors"]).write_bytes(b"another")
    with pytest.raises(SystemExit, match="adjust_factors"):
        program.bars_as_registered(tmp_path / "u0")


@pytest.fixture(scope="module", name="world_of_companies")
def _world_of_companies():
    return companies.world.__wrapped__()


@pytest.mark.parametrize("day", ["2018-06-08", "2019-05-06"])
def test_the_company_figures_of_a_day_are_those_of_the_table(world_of_companies, monkeypatch, day):
    daily, _, (reports, readings, panel, shares, member, listed) = world_of_companies
    when, script = pd.Timestamp(day), program.company
    monkeypatch.setattr(script, "accounts", lambda data: {"reports": reports, "readings": readings, "shares": shares, "splits": companies._splits(panel), "per_share_from": program.ci.SPLITS_KNOWN})
    raw = SimpleNamespace(data=None, end=program.tables.END, splits=lambda d: companies._splits(panel), later=lambda *a: [], shares=lambda d: shares[shares["available_at"] <= d + program.cuts.DECISION], membership=member, listed=listed, sessions=companies.CALENDAR,
                          panel=lambda a, b, columns, day: panel.loc[panel["trade_date"].between(a, b), columns])
    found = program.company_part(raw, when).set_index("symbol")
    at = daily.prices.sessions.get_loc(when)
    for name in program.ci.ITEMS:
        np.testing.assert_array_equal(found[name], daily.item(name)[daily.prices.symbols.get_indexer(found.index), at], err_msg=name)
    newest = quarter_number(reports[reports["available_at"] <= when].groupby("symbol")["report_period"].max())
    assert found[program.QUARTER].notna().sum() == len(newest) > 5 and (found[program.QUARTER].dropna() == newest.reindex(found[program.QUARTER].dropna().index)).all()


@pytest.fixture(scope="module", name="world_of_measures")
def _world_of_measures():
    w = measures._world()
    return w, measures._built(w)


@pytest.mark.parametrize("day", [measures.IN_THE_HALT, "2016-08-31"])
def test_the_measures_of_a_day_are_those_of_the_table(world_of_measures, tmp_path, monkeypatch, day):
    w, (p, items) = world_of_measures
    at = measures.files.__wrapped__(tmp_path, w, monkeypatch)
    monkeypatch.setattr(program, "WORKERS", 2)
    raw = _raw(at.data)
    found = program.published_part(raw, pd.Timestamp(day)).set_index("symbol")
    column = measures.SESSIONS[measures.FIRST:].get_loc(day)
    for name, x in items.items():
        np.testing.assert_array_equal(found[name], x[p.symbols.get_indexer(found.index), column], err_msg=name)


@pytest.mark.parametrize("day", [measures.IN_THE_HALT, "2016-08-31"])
def test_who_leaves_the_universe_leaves_it_for_the_published_columns_too(world_of_measures, tmp_path, monkeypatch, day):
    """Finding 1 of the fourth review. As if the panel itself forbade to buy these two on that day, which is what the builder's own universe goes by; the others' places among the stocks of the day move."""
    w, when = world_of_measures[0], pd.Timestamp(day)
    monkeypatch.setattr(program, "WORKERS", 1)
    whole = _raw(measures.files.__wrapped__(tmp_path / "whole", w, monkeypatch).data)
    plain, there = program.published_part(whole, when), whole.panel(day, when, ["symbol", "trade_date", "buy_excluded"])
    who = frozenset(there.loc[~there["buy_excluded"], "symbol"][:2])
    panel = w["panel"].assign(buy_excluded=lambda x: x["buy_excluded"] | x["trade_date"].eq(when) & x["symbol"].isin(who))
    marked = program.published_part(_raw(measures.files.__wrapped__(tmp_path / "marked", {**w, "panel": panel}, monkeypatch).data), when)
    mine = program.published_part(program.replace(whole, leave=(when, who)), when)
    pd.testing.assert_frame_equal(mine, marked, check_exact=True)
    assert len(who) == 2 and not mine.equals(plain) and not mine[~mine["symbol"].isin(who)].equals(plain[~plain["symbol"].isin(who)])
    pd.testing.assert_frame_equal(program.published_part(program.replace(whole, leave=(when, frozenset())), when), plain, check_exact=True)
    pd.testing.assert_frame_equal(program.published_part(program.replace(whole, leave=(when - pd.Timedelta(days=4000), who)), when), plain, check_exact=True)


# -- the commands ----------------------------------------------------------------------------------------------

def _without(known, leave):
    universe = known.universe.copy()
    universe[known.symbols.isin(list(leave)), -1] = False
    return program.replace(known, universe=universe)


@pytest.fixture
def study(small, tmp_path, monkeypatch):  # noqa: F811
    """A finished small study as the registered program leaves it, with the record of what it was made from."""
    _, out, _, _ = small
    first_round = out.parent / "first"
    shutil.copytree(out, tmp_path / "study")
    study, calibration = tmp_path / "study", tmp_path / "calibration.json"
    calibration.write_text("{}")
    made = {step: {name: hash_file(study / name) for name in names} for step, names in (
        ("store", ["store/y60.npy", "store/exit60.npy"]), ("inputs", [f"inputs/{p.name}" for p in (study / "inputs").iterdir()]), ("year_2019", ["sealed/scores/2019.npz", "sealed/found/2019.json"]), ("gru_2019", ["sealed/gru/2019.npz"]))}
    for step, names in made.items():
        keep_json(study / f"done/{step}.json", {"made": names})
    keep_json(study / "pins.json", {"files": {f"store/{p.name}": hash_file(p) for p in (first_round / "store").iterdir()} | {f"sealed/found/{p.name}": hash_file(p) for p in (first_round / "sealed/found").glob("*.json")}})
    keep_json(study / "made_from.json", {"inputs": {"calibration": hash_file(calibration), "first round": hash_file(study / "pins.json")}, "code": {name: hash_file(program.REPO / name) for name in program.runner.FITTED_BY}, "versions": {"numpy": "1"}})
    monkeypatch.setattr(program.runner.calibration, "read", lambda said, items: vars(program.runner.Study)["chosen"])
    return SimpleNamespace(study=study, first=first_round, calibration=calibration, tmp=tmp_path)


def _keep(s, out, *more):
    program.main(["keep", *more, "--study", str(s.study), "--first", str(s.first), "--calibration", str(s.calibration), "--year", "2019", "--out", str(out), "--device", "cpu"])


def as_the_real_run(s, monkeypatch) -> None:
    """The folder of the registered run differs from a rehearsal's: its list of the first round's files lies in configs and not in the folder, it has files that nobody here may open, and all of it is read-only."""
    pins = s.study / "pins.json"
    monkeypatch.setattr(program.runner, "PINS", s.tmp / "configs_first_round.json")
    shutil.move(pins, program.runner.PINS)
    (s.study / "twice.json").unlink(missing_ok=True)
    for name in ("after.json", "verdict.json", "verdict_audit.md", "broker_logs_packed.sha256"):
        (s.study / name).unlink(missing_ok=True)
        (s.study / name).write_text("who reads this fails")
    for folder in (s.study, s.first):
        for path in folder.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)


@pytest.fixture(params=["a rehearsal", "the real run"])
def either_form(study, request, monkeypatch):
    if request.param == "the real run":
        as_the_real_run(study, monkeypatch)
    yield study
    for folder in (study.study, study.first):
        for path in folder.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)


def test_a_model_is_kept_from_a_rehearsal_and_from_the_real_run(either_form):
    """And the formulas of a year are found in both, also of one that is not done yet; nothing is written into the folders."""
    s = either_form
    before = {path: path.stat().st_mtime_ns for folder in (s.study, s.first) for path in folder.rglob("*")}
    _keep(s, s.tmp / "kept")
    said = program.read_json(s.tmp / "kept/manifest.json")
    assert said["year"] == 2019 and str(s.first / "store/universe.npy") in said["files"] | program.same_study(SimpleNamespace(study=s.study, first=s.first, year=2019, calibration=s.calibration, other_code=[]))["files"]
    assert before == {path: path.stat().st_mtime_ns for folder in (s.study, s.first) for path in folder.rglob("*")}
    args = SimpleNamespace(model=None, study=s.study, year=2019, first=s.first)
    done, other = program.wanted_by(args).texts, s.tmp / "not done"
    other.mkdir()
    for name in ("made_from.json", "pins.json"):
        if (s.study / name).exists():
            shutil.copyfile(s.study / name, other / name)
    assert tuple(program.formulas(other, 2019, s.first)) == done


def test_other_pins_than_those_of_the_study_are_refused(either_form):
    s = either_form
    path = s.study / "pins.json" if (s.study / "pins.json").exists() else program.runner.PINS
    path.chmod(0o644)
    path.write_text(path.read_text() + " ")
    with pytest.raises(SystemExit, match="is not the list of the first round's files that"):
        _keep(s, s.tmp / "kept")
    assert not (s.tmp / "kept").exists()


@pytest.fixture
def evening_of(study, monkeypatch):
    """A day of the small study as its builders would leave it, and what the commands read beside it. The year's model is not fitted: the columns come from the study."""
    s = study
    s.states = program.tables.Raw.states
    store = s.store = model.Plain(s.first / "store", s.study / "store")
    whole, at = world.sources(store), store.windows[2019].test[0] + 60
    day, work, table = store.sessions[at], s.tmp / "day.unfinished", world.tables(store, at)
    program.work_folder(work)
    world.values(store, at, work / "library.parquet")
    for name, group in (("company", program.inputs.COMPANY), ("published", program.inputs.PUBLISHED)):
        x = pd.DataFrame({"symbol": store.symbols, **{n: v[:, -1] for n, v in table.values[group].items()}, **({program.QUARTER: table.quarter[:, -1]} if name == "company" else {})})
        x.to_parquet(work / f"{name}.parquet", index=False)
    for name in program.PARTS:
        keep_json(work / f"{name}.json", {"day": str(day.date()), "sha256": hash_file(work / f"{name}.parquet"), "inputs": {"raw": name}, "code": {"scripts/hybrid_evening.py": hash_file(Path(program.__file__))}})
    monkeypatch.setattr(program, "PARTS", {name: (None, lambda raw, name=name: {"raw": name}, ()) for name in program.PARTS})
    raw, stored = s.tmp / "a raw file", s.tmp / "stored 乙"
    raw.write_text("x")
    monkeypatch.setattr(program.first, "DATA", s.tmp / "data")               # nothing of this computer's own tables is read: the names of the industries and the sessions come from here
    table_of = program.evening.Raw(program.first.DATA, None, None, NOBODY).path("industry")
    table_of.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": store.symbols[:5], "industry": [f"SW2021:{code}" for code in range(5)], "start_date": store.sessions[0], "end_date": pd.NaT, "available_at": store.sessions[0]}).to_parquet(table_of, index=False)
    monkeypatch.setattr(program.first, "CALENDAR", s.tmp / "calendar.parquet")
    pd.DataFrame({"trade_date": store.sessions, "is_open": True}).to_parquet(program.first.CALENDAR, index=False)
    stored.mkdir()
    for name, x in table.values[program.inputs.PUBLISHED].items():             # the table of 乙 as its builder stores it: every session of the study
        np.save(stored / f"{name}.npy", x)
    store.symbols.to_frame(index=False, name="symbol").to_parquet(stored / program.published.STOCKS, index=False)
    store.sessions[at + 1 - x.shape[1]:at + 1].to_frame(index=False, name="session").to_parquet(stored / program.published.SESSIONS, index=False)
    for module, name, value in ((program.runner, "features", lambda proofs=True: {"raw": raw}), (program.evening, "fields_on", lambda raw, d: _without(world.fields(store, at), raw.leave[1])),
                                (program.runner, "sources", lambda: whole), (program.evening, "sources_on", lambda raw, of, d: world.known(of, d)),
                                (program.tables.Raw, "states", lambda raw, d, lacking=None: NOBODY_LACKS), (program.runner, "named", lambda: {"published items": (stored / "manifest.json", "")}), (program.pi, "ITEMS", dict.fromkeys(table.values[program.inputs.PUBLISHED]))):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(program.rules, "CHANGED", 0.10)                       # in five sessions 3 of these 87 stocks come and 3 go
    s.reference = s.tmp / "reference.json"
    some = [*program.library_names(), *program.read_json(s.study / "sealed/found/2019.json")["accepted by the first round"], *(c["name"] for c in program.read_json(s.study / "inputs/columns.json")["columns"])]
    keep_json(s.reference, {"lowest coverage": dict.fromkeys(some, 0.0)})
    was = program.main
    monkeypatch.setattr(program, "main", lambda argv: was([*argv, "--reference", str(s.reference)]))
    s.day, s.out, s.stored = str(day.date()), s.tmp / "day", stored
    s.build = lambda *more: program.main(["inputs", "--day", s.day, *(more or ("--study", str(s.study), "--first", str(s.first), "--year", "2019")), "--out", str(s.out)])
    s.compare = lambda: program.main(["compare", "--inputs", str(s.out), "--study", str(s.study), "--first", str(s.first)])
    return s


def test_from_the_study_to_the_scores_of_a_day(evening_of, capsys, monkeypatch):
    s, read = evening_of, program.read_json
    kept, out, scored = s.tmp / "kept", s.out, s.tmp / "scored"
    _keep(s, kept)
    said = read(kept / "manifest.json")
    for what in ("what was read back against the study", "the fit itself against the study", "what was read back against the fit itself"):
        assert {name: one["different"] for name, one in said[what].items()} == dict.fromkeys(["main", *(f"main_{x}" for x in model.LEARNERS)], 0)
    assert set(said["files"]) == {"ridge.npz", "trees.txt", "small.npz", "gru.npz", "columns.json"} and said["year"] == 2019 and said["code of the study"] and said["device"] == "cpu"
    with pytest.raises(SystemExit, match="refusing to write"):
        _keep(s, kept)

    s.build("--model", str(kept))
    assert not (s.tmp / "day.unfinished").exists() and read(out / "manifest.json")["inputs"] == {"raw": hash_file(s.tmp / "a raw file")}
    capsys.readouterr()
    s.compare()
    compared = read(out / "compared.json")
    assert {name: one["different"] for name, one in compared["found"].items()} == dict.fromkeys(compared["found"], 0) and compared["raw files that are others than the study's"] == ["raw"]
    assert all(one["cells"] == one["expected"] for one in compared["found"].values()) and compared["found"]["乙, the values themselves"]["cells"] == 2 * world.STOCKS and compared["not allowed by rule 1"] == []
    columns = len(read(s.study / "inputs/columns.json")["columns"])
    assert f"columns of 甲 to 丁 and flags: compared {columns * world.STOCKS} of {columns * world.STOCKS} expected, 0 differ" in capsys.readouterr().out
    beside = ["--model", str(kept), "--study", str(s.study), "--first", str(s.first), "--device", "cpu"]
    with pytest.raises(SystemExit, match="must hold the scores of the year by the rule") as ended:                      # nobody has made it
        program.main(["score", "--inputs", str(out), "--out", str(scored), *beside])
    assert ended.value.code == 8 and not scored.exists()
    monkeypatch.setattr(program, "MODEL", s.tmp / "model.json")
    program.main(["year", *beside])
    keep_json(program.MODEL, {program.BY_RULE: hash_file(s.tmp / "kept_by_the_rule/manifest.json")})
    program.main(["score", "--inputs", str(out), "--out", str(scored), *beside])
    told = read(scored / "score.json")
    assert set(told["rule 1"]) == {"against the year by the rule", "with the study's ranks, against the study"} and all(one == {"stocks": told["stocks"], "stocks on another place": 0, "furthest move in places": 0} for one in told["rule 1"].values())
    assert set(told["against the study"]) == {"score", *(f"rank_{x}" for x in model.LEARNERS)} and all(one["largest"] < 1e-6 for one in told["against the study"].values())
    assert {k: v for k, v in told["rule 3"].items() if k != "told"} == {"score": True, "against": [], "marks": []} and len(told["rule 3"]["told"]) == 1 and "5 个交易日以前的打分宇宙" in told["rule 3"]["told"][0]["zh"] and told["reference figures"] == hash_file(s.reference)
    assert told["what the numbers are"] == evening.MEANING and told["stocks"] == len(pd.read_parquet(scored / "scores.parquet")) and told["model of the test year"] == 2019
    assert list(pd.read_parquet(scored / "contributions.parquet")) == ["symbol", "learner", "group", "contribution"]

    (kept / "trees.txt").write_text((kept / "trees.txt").read_text() + "\n")
    with pytest.raises(SystemExit, match="not those of its manifest"):
        program.main(["score", "--model", str(kept), "--inputs", str(out), "--out", str(s.tmp / "again"), "--device", "cpu"])
    with (out / "inputs.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="is not the file its manifest names"):
        s.compare()


def _say(s, **other):
    keep_json(s.out / "manifest.json", program.read_json(s.out / "manifest.json") | other)


def test_what_there_must_be_says_the_study_and_not_the_day(evening_of):
    """A day that lacks a column of the study, has other formulas or none, or holds them in another order: not one of them is "0 differ"."""
    s = evening_of
    s.build()
    said = program.read_json(s.out / "manifest.json")
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    factors, texts = world.FACTORS, len(said["formulas"])
    lost = factors + texts + 3                                                                                       # a column of 甲 to 丁
    others = {"lacks": ({"columns of 甲 to 丁 and flags": said["columns of 甲 to 丁 and flags"][:3] + said["columns of 甲 to 丁 and flags"][4:]},
                        {"names": np.delete(day["names"], lost), "places": np.delete(day["places"], 3, 0), "values": np.delete(day["values"], 3, 0)}),
              "no formula": ({"formulas": []}, {"names": np.delete(day["names"], slice(factors, factors + texts)), "own": day["own"][:factors]}),
              "another formula": ({"formulas": ["rank(close)", *said["formulas"][1:]]}, {"names": np.where(np.arange(len(day["names"])) == factors, "rank(close)", day["names"])}),
              "another order": ({}, {"names": day["names"][::-1]})}
    assert texts
    for what, (manifest, arrays) in others.items():
        np.savez(s.out / "inputs.npz", **{**day, **arrays})
        _say(s, **{**said, **manifest, "files": {**said["files"], "inputs.npz": hash_file(s.out / "inputs.npz")}})
        with pytest.raises(ValueError, match="not the columns of the study in their order"):
            s.compare()
            pytest.fail(what)


def test_a_cell_that_may_not_differ_ends_the_comparison_with_1(evening_of):
    s = evening_of
    s.build()
    x = np.load(s.stored / "beta_250.npy")
    x[7, -1] += 1                                                                                                     # in the stored table of 乙 alone: the place is the same file
    np.save(s.stored / "beta_250.npy", x)
    with pytest.raises(SystemExit, match="not the evening of the study.*乙, the values themselves") as ended:
        s.compare()
    compared = program.read_json(s.out / "compared.json")
    assert ended.value.code not in (0, None) and compared["not allowed by rule 1"] == ["乙, the values themselves"] and compared["found"]["乙, the values themselves"]["by name"] == {"beta_250": 1}


def test_a_model_whose_scores_are_not_those_of_the_study_is_not_left_to_be_used(evening_of, capsys):
    """Here the study says the opposite of what the year's model says, and the record of what it made names that file, so that only the comparison can find it."""
    s = evening_of
    path = s.study / "sealed/scores/2019.npz"
    with np.load(path) as stored:
        scores = {name: -x for name, x in stored.items()}
    np.savez(path, **scores)
    made = program.read_json(s.study / "done/year_2019.json")["made"]
    keep_json(s.study / "done/year_2019.json", {"made": made | {"sealed/scores/2019.npz": hash_file(path)}})
    with pytest.raises(SystemExit, match="not the model of the study.*read back against the study, main: [1-9][0-9]* of [0-9]+ scores differ, at most by 0.*the fit itself against the study, main_gru") as ended:
        _keep(s, s.tmp / "kept")
    assert isinstance(ended.value.code, str) and not (s.tmp / "kept/manifest.json").exists()                      # a text as the code is the 1 of the shell
    said = program.read_json(s.tmp / "kept/manifest.refused.json")
    assert said[evening.HELD[0]]["main"]["different"] > 1000 and said[evening.HELD[2]]["main"]["different"] == 0
    s.build()
    score = ["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--out", str(s.tmp / "scored"), "--device", "cpu"]
    with pytest.raises(SystemExit, match="has no manifest.json"):
        program.main(score)
    shutil.copy(s.tmp / "kept/manifest.refused.json", s.tmp / "kept/manifest.json")                             # under the name of a good one it still says what it is
    with pytest.raises(SystemExit, match="has not passed the comparison with its study"):
        program.main(score)
    assert not (s.tmp / "scored").exists()


def test_a_model_passes_only_when_every_score_was_compared():
    good = {what: {name: {"cells": 10, "different": 0, "largest": 0.0} for name in evening.HELD_SCORES} for what in evening.HELD}
    assert evening.not_the_study(good) == []
    assert evening.not_the_study({}) != [] and len(evening.not_the_study({what: one for what, one in good.items() if what != evening.HELD[0]})) == 5
    assert evening.not_the_study(good | {evening.HELD[1]: good[evening.HELD[1]] | {"main_trees": {"cells": 0, "different": 0, "largest": 0.0}}}) == [f"{evening.HELD[1]}, main_trees: not compared"]
    assert evening.not_the_study(good | {evening.HELD[1]: good[evening.HELD[1]] | {"main_trees": {"cells": 10, "different": 1, "largest": 1e-9}}})


@pytest.mark.parametrize("what", ["inputs", "scores", "store", "calibration", "code"])
def test_nothing_is_fitted_from_other_files_than_the_study_was(study, monkeypatch, what):
    s = study
    monkeypatch.setattr(program.evening, "fit", lambda *a: pytest.fail("fitted"))
    if what == "code":
        made = program.read_json(s.study / "made_from.json")
        keep_json(s.study / "made_from.json", made | {"code": made["code"] | {"scripts/alpha_c37.py": "0"}})
    elif what == "store":
        pins = program.read_json(s.study / "pins.json")
        keep_json(s.study / "pins.json", {"files": pins["files"] | {"store/close.npy": "0"}})
        made = program.read_json(s.study / "made_from.json")
        keep_json(s.study / "made_from.json", made | {"inputs": made["inputs"] | {"first round": hash_file(s.study / "pins.json")}})
    else:
        with {"inputs": s.study / "inputs/states.npy", "scores": s.study / "sealed/scores/2019.npz", "calibration": s.calibration}[what].open("ab") as f:
            f.write(b"x")
    with pytest.raises(SystemExit, match="not what the study was made from.*" + {"store": "close", "code": "alpha_c37"}.get(what, what)):
        _keep(s, s.tmp / "kept")
    assert not (s.tmp / "kept").exists()


def test_a_changed_file_of_the_fitting_code_must_be_named_and_is_written_down(study):
    name = "src/quantagent/data/ashare/minute_bars.py"
    args = SimpleNamespace(study=study.study, first=study.first, calibration=study.calibration, year=2019, other_code=[name])
    with pytest.raises(SystemExit, match="not what the study was made from.*minute_bars"):                       # named, but it is the registered one
        program.same_study(args)
    made = program.read_json(study.study / "made_from.json")
    keep_json(study.study / "made_from.json", made | {"code": made["code"] | {name: "0"}})
    assert program.same_study(args)["code that has changed since, as told"] == {name: hash_file(program.REPO / name)}


def test_a_later_day_is_refused_by_every_way_in(study, capsys):
    for command in (["inputs", "--day", "2025-09-01", "--study", str(study.study), "--year", "2019", "--out", str(study.tmp / "day")], ["part", "--name", "library", "--day", "2026-06-01", "--out", str(study.tmp / "parts")]):
        with pytest.raises(SystemExit, match="REFUSED.*has not decided"):
            program.main(command)
    assert not (study.tmp / "day").exists() and not list(study.tmp.glob(".*")) and not list(study.tmp.glob("*unfinished*"))


def test_a_day_after_the_last_of_the_decision_is_refused_by_every_way_in(study, nobody_has_decided, monkeypatch):
    days = pd.DataFrame({"trade_date": pd.bdate_range("2025-08-01", "2026-06-30"), "is_open": True})
    for where, name in ((program.first, "CALENDAR"), (program, "DAILY")):
        days.to_parquet(study.tmp / f"{name}.parquet", index=False)
        monkeypatch.setattr(where, name, study.tmp / f"{name}.parquet")
    keep_json(nobody_has_decided, {"decision": "yes", "decided_by": "the owner", "decided_on": "2026-01-01", "up_to": "2026-05-29"})
    for command in (["inputs", "--day", "2026-06-01", "--study", str(study.study), "--year", "2019", "--out", str(study.tmp / "day")], ["part", "--name", "library", "--day", "2026-06-01", "--out", str(study.tmp / "parts")]):
        with pytest.raises(SystemExit, match="REFUSED.*2026-06-01 lies after 2026-05-29, the last day of the owner's decision"):
            program.main(command)
    with pytest.raises(SystemExit, match="REFUSED.*nobody names what goes on with"):                                # the last day itself is allowed, and then the tables are asked for
        program.main(["part", "--name", "library", "--day", "2026-05-29", "--out", str(study.tmp / "parts")])


def test_a_closed_day_is_not_scored_even_if_its_inputs_are_there(evening_of, monkeypatch):
    s = evening_of
    s.build()
    _say(s, day="2026-05-19")
    monkeypatch.setattr(program.evening.Kept, "load", lambda *a: pytest.fail("the model was opened"))
    with pytest.raises(SystemExit, match="REFUSED.*has not decided"):
        program.main(["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--out", str(s.tmp / "scored"), "--device", "cpu"])


def test_an_evening_that_rule_3_does_not_let_be_scored_has_no_score(evening_of, monkeypatch, capsys):
    """A column that no stock has today, and that every day of the study had."""
    s = evening_of
    s.build()
    said = program.read_json(s.out / "manifest.json")
    name = said["columns of 甲 to 丁 and flags"][0]["name"]
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    day["places"][0] = program.inputs.MISSING
    np.savez(s.out / "inputs.npz", **day)
    _say(s, files={**said["files"], "inputs.npz": hash_file(s.out / "inputs.npz")})
    reference = program.read_json(s.reference)
    program.main(["ask", "--inputs", str(s.out)])
    keep_json(s.reference, {"lowest coverage": {**reference["lowest coverage"], name: 0.95}})
    capsys.readouterr()
    with pytest.raises(SystemExit) as ended:
        program.main(["ask", "--inputs", str(s.out)])
    out = capsys.readouterr().out
    assert ended.value.code == 3 and "今晚不打分 / no score tonight" in out and f"{name} 0.00% / 95.00%" in out
    keep_json(s.reference, {"lowest coverage": {k: v for k, v in reference["lowest coverage"].items() if k != name}})
    with pytest.raises(SystemExit, match="made from a study with other columns.*make it again"):
        program.main(["ask", "--inputs", str(s.out)])
    keep_json(s.reference, {"lowest coverage": {**reference["lowest coverage"], name: 0.95}})
    _accepted(s, monkeypatch)
    with pytest.raises(SystemExit, match="rule 3 does not let this evening be scored"):
        program.main(["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--out", str(s.tmp / "scored"), "--device", "cpu"])
    assert not (s.tmp / "scored").exists()


def _accepted(s, monkeypatch):
    """A kept model whose manifest says that it is the study's; what it would say is not asked here."""
    (s.tmp / "kept").mkdir()
    keep_json(s.tmp / "kept/manifest.json", {"files": {}, "year": 2019, **{what: {name: {"cells": 1, "different": 0, "largest": 0.0} for name in evening.HELD_SCORES} for what in evening.HELD}})
    monkeypatch.setattr(program.evening.Kept, "load", lambda *a: pytest.fail("the model was opened"))


@pytest.fixture
def list_of(evening_of, monkeypatch):
    """The evening of the small study as if it were the present one and a signal day, with a model kept of it; 30 names of the 90 stocks, and a beta that the limits can meet."""
    s = evening_of
    _keep(s, s.tmp / "kept")
    s.build("--model", str(s.tmp / "kept"))
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    day["beta"] = np.ones(len(day["symbols"]))
    np.savez(s.out / "inputs.npz", **day)
    said = program.read_json(s.out / "manifest.json")
    assert said["newest session of the later tables"] is None
    _say(s, files={**said["files"], "inputs.npz": hash_file(s.out / "inputs.npz")}, **{"newest session of the later tables": s.day, "made at": f"{s.day}T13:50:00+00:00"})
    at = s.store.sessions.get_loc(pd.Timestamp(s.day))
    real, s.names = program.lists.the_list, 30
    monkeypatch.setattr(program.lists, "the_list", lambda day, table, held: real(day, table, held, names=s.names))
    monkeypatch.setattr(program.lists, "FIRST_SIGNAL_DAY", s.store.sessions[at - 10])
    monkeypatch.setattr(program, "sessions", lambda: s.store.sessions)
    monkeypatch.setattr(program, "now", lambda: pd.Timestamp(f"{s.day} 22:30", tz="Asia/Shanghai"))
    s.doc = s.tmp / "rules.md"
    s.doc.write_text("## 12. 修订记录\n- 另一条\n- 某日，**给某一个晚上打分的四条规则**。\n  （1）一\n- 某日，**四条规则的补充**。\n  （1）二\n- 又一条\n- 某日，**四条规则的补充（二）**。\n  （1）三\n- 某日，**四条规则的补充（三）**。\n\n  （1）四\n\n- 某日，**四条规则的补充（四）**。\n  （1）五\n- 某日，**四条规则的补充（五）**。\n  （1）七\n- 某日，**最后的预演**\n  照补充（二）第（2）条\n- 某日，**说明补充里“不得买入，已持有的保留”的意思**。六\n\n## 13. 出处\n- **四条规则的补充**\n", encoding="utf-8")
    monkeypatch.setattr(program, "DOC", s.doc)
    monkeypatch.setattr(program, "REFERENCE", s.reference)
    s.asked = []
    monkeypatch.setattr(program, "committed", lambda *paths: s.asked.append(paths))
    monkeypatch.setattr(program, "MODEL", s.tmp / "model.json")
    monkeypatch.setattr(program.lists, "RUNTIME", s.tmp / "runtime")
    keep_json(program.MODEL, {"test year": 2019, "sha256 of its manifest.json": hash_file(s.tmp / "kept/manifest.json"), program.BY_RULE: "0" * 64})
    s.list_doc = s.tmp / "list.md"
    monkeypatch.setattr(program, "LIST_DOC", s.list_doc)
    s.registers = lambda: s.list_doc.write_text(f"**状态：REGISTERED**（某日）\n4. 模型 {hash_file(s.tmp / 'kept/manifest.json')}\n", encoding="utf-8")
    s.registers()
    s.before, s.book = [str(s.store.sessions[at - n].date()) for n in (10, 5)], s.tmp / "runtime/paper/hybrid_evening"
    s.first_evening = lambda: {"reference figures": hash_file(s.reference), "text of the rules": program.hashlib.sha256(program.rules_text().encode()).hexdigest(), program.lists.RULES: {title: program.hashlib.sha256(one.encode()).hexdigest() for title, one in program.rules_by_title().items()}, "model": hash_file(s.tmp / "kept/manifest.json"), "inputs": "i"}
    s.list = lambda: program.main(["list", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cpu"])
    return s


def test_the_list_of_a_signal_day(list_of):
    s, read = list_of, program.read_json
    s.list()
    folder = s.book / "lists" / s.day
    names, about, scores = pd.read_parquet(folder / "list.parquet"), read(folder / "list.json"), pd.read_parquet(folder / "scores.parquet")
    assert sorted(p.name for p in folder.iterdir()) == ["contributions.parquet", "list.json", "list.parquet", "scores.parquet"]
    assert list(names) == ["symbol", "score", "place", *(f"rank_{x}" for x in model.LEARNERS), "on_the_last_list", "kept", "industry", "size_third"] and len(names) == 30 and not names["on_the_last_list"].any()
    assert about["verdict"] == "LIST" and about["the list before"] is None and "从空仓开始" in about["to be said"][2]["zh"] and "供应商晚录的增减持未计入。" == about["to be said"][1]["zh"] and about["to be said"][0] == vars(program.CONTRIBUTIONS)
    learnt = read(s.tmp / "kept/manifest.json")["last session of the training"]
    assert about["last session of its training"] == learnt and about["rule 3"]["score"] and about["inputs"]["files"]["inputs.npz"] == hash_file(s.out / "inputs.npz")
    (line,) = program.lists.Book(s.book).entries()
    assert line["metrics"]["sha256"] == {p.name: hash_file(p) for p in folder.iterdir()} and line["window"] == {"signal": s.day} and len(scores) == about_universe(s)
    assert about["reference figures"] == hash_file(s.reference) == line["metrics"]["reference figures"] and about["text of the rules"] == line["metrics"]["text of the rules"] == program.hashlib.sha256(program.rules_text().encode()).hexdigest()
    assert len(about["to be said"]) == 3 and vars(program.AGE) not in about["to be said"]                            # no older than the study has tested
    assert s.asked == [(program.DECISION, program.MODEL, program.REFERENCE, program.DOC, program.LIST_DOC)] and about["model"] == line["metrics"]["model"] == hash_file(s.tmp / "kept/manifest.json")
    assert program.rules_text() == "- 某日，**给某一个晚上打分的四条规则**。\n  （1）一\n- 某日，**四条规则的补充**。\n  （1）二\n- 某日，**四条规则的补充（二）**。\n  （1）三\n- 某日，**四条规则的补充（三）**。\n\n  （1）四\n- 某日，**四条规则的补充（四）**。\n  （1）五\n- 某日，**四条规则的补充（五）**。\n  （1）七\n- 某日，**说明补充里“不得买入，已持有的保留”的意思**。六"


def _inputs(s, **arrays):
    """Other inputs of the same evening, with the manifest that belongs to them."""
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    np.savez(s.out / "inputs.npz", **day | arrays)
    _say(s, files={**program.read_json(s.out / "manifest.json")["files"], "inputs.npz": hash_file(s.out / "inputs.npz")})


def test_a_missing_day_of_an_event_table_goes_from_the_notes_to_the_answer(list_of, capsys):
    s = list_of
    ask = ["ask", "--inputs", str(s.out), "--book", str(s.book)]
    _say(s, **{"missing sessions": [["unusual", s.day]], "read completely up to, China time": {"unusual": f"{s.day} 22:31:00"}})
    with pytest.raises(SystemExit) as ended:
        program.main(ask)
    assert ended.value.code == 3 and f"龙虎榜缺 {s.day}，就是当天" in capsys.readouterr().out
    _say(s, **{"read completely up to, China time": {"unusual": str(pd.Timestamp(s.day) + pd.Timedelta(days=1, hours=8))}})
    program.main(ask)
    assert f"标明 / to be marked: 龙虎榜缺 {s.day}，来源没有公布，记为缺失。" in capsys.readouterr().out


def _twice(s, day) -> None:
    """The line that the list of an evening came out the same again."""
    book = program.lists.Book(s.book)
    book.tried(pd.Timestamp(day), pd.Timestamp(f"{day} 23:00", tz="Asia/Shanghai"), "list", "THE SAME AGAIN", "git", {"sha256": book.of(pd.Timestamp(day))["metrics"]["sha256"]})


def _tries(s) -> list:
    return [(e["command"].split()[-1], e["verdict"]) for e in program.lists.Book(s.book).tries(pd.Timestamp(s.day))]


def test_an_evening_with_a_list_is_computed_again_and_gives_every_bit(list_of, monkeypatch, capsys):
    """Rule (4): the same inputs as often as one likes, and nothing is written but the try; other inputs never."""
    s = list_of
    s.list()
    folder = s.book / "lists" / s.day
    was = {p.name: hash_file(p) for p in folder.iterdir()}
    capsys.readouterr()
    s.list()
    assert "every bit as it was written" in capsys.readouterr().out and {p.name: hash_file(p) for p in folder.iterdir()} == was and len(program.lists.Book(s.book).entries()) == 1
    program.main(["ask", "--inputs", str(s.out), "--book", str(s.book)])
    assert _tries(s) == [("list", "MAY BE SCORED"), ("list", "SCORED"), ("list", "MAY BE SCORED"), ("list", "THE SAME AGAIN"), ("ask", "MAY BE SCORED")]
    (same,) = [e for e in program.lists.Book(s.book).tries(pd.Timestamp(s.day)) if e["verdict"] == "THE SAME AGAIN"]
    assert same["metrics"] == {"sha256": {name: digest for name, digest in was.items() if name != "list.json"}, "inputs": hash_file(s.out / "inputs.npz"), "model": hash_file(s.tmp / "kept/manifest.json"), program.lists.RULES: s.first_evening()[program.lists.RULES]}
    assert sorted(p.name for p in s.book.iterdir() if p.is_dir()) == ["lists"]                                       # what was made for the comparison is gone
    with np.load(s.out / "inputs.npz") as stored:
        _inputs(s, beta=stored["beta"] * 1.01)
    for command in (["ask"], ["score", "--model", str(s.tmp / "kept"), "--out", str(s.tmp / "scored"), "--device", "cpu"], ["list", "--model", str(s.tmp / "kept"), "--device", "cpu"]):
        with pytest.raises(SystemExit, match="has been scored with other inputs"):
            program.main([*command, "--inputs", str(s.out), "--book", str(s.book)])
    assert {p.name: hash_file(p) for p in folder.iterdir()} == was and not (s.tmp / "scored").exists()


def _other_scores(patch):
    """The last bit of one number of the second computation is another one."""
    def score(*a, real=program.evening.score):
        table, parts = real(*a)
        first_ = table["score"].to_numpy().copy()
        first_[0] = np.nextafter(first_[0], 9)
        return table.assign(score=first_), parts

    patch.setattr(program.evening, "score", score)


def _another_list(patch):
    patch.setattr(program.lists, "the_list", lambda day, table, held, real=program.lists.the_list: real(day, table, held).iloc[::-1])


def _no_list(patch):
    patch.setattr(program.lists, "the_list", lambda *a: (_ for _ in ()).throw(program.lists.NoList("none")))


@pytest.mark.parametrize(("change", "differ", "first_"), [(_other_scores, ["scores.parquet"], "LIST"), (_another_list, ["list.parquet"], "LIST"), (_no_list, ["list.parquet"], "LIST"), (_other_scores, ["scores.parquet"], "NO LIST WITHIN THE LIMITS")])
def test_a_second_computation_with_another_result_makes_the_evening_void(list_of, monkeypatch, change, differ, first_):
    """Rule (1): not the same means void. The files of the first stay, one line behind the list's says so, nothing takes it back, and the next list goes on from the one before."""
    s, say = list_of, list_of.tmp / "say.json"
    with monkeypatch.context() as patch:
        if first_ != "LIST":
            _no_list(patch)
            with pytest.raises(SystemExit) as ended:
                s.list()
            assert ended.value.code == 7
        else:
            s.list()
        folder = s.book / "lists" / s.day
        was = {p.name: hash_file(p) for p in folder.iterdir()}
        change(patch)
        with pytest.raises(SystemExit, match="gave another result .*is void") as ended:
            program.main(["list", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cpu", "--say", str(say)])
    book = program.lists.Book(s.book)
    made, void = book.entries()
    told = void["metrics"]
    assert ended.value.code == 8 and [made["verdict"], void["verdict"]] == [first_, "VOID"] and void["window"] == made["window"] == {"signal": s.day} and void["previous_hash"]
    assert set(told) == {"sha256", "again", "which differ", "why", "inputs", "model", program.lists.RULES} and told["sha256"] == was == {p.name: hash_file(p) for p in folder.iterdir()} and told["which differ"] == differ
    assert {name for name in {*was, *told["again"]} - {"list.json"} if told["again"].get(name) != was.get(name)} >= set(differ) and told["again"]["contributions.parquet"] == was["contributions.parquet"]
    assert set(told["why"]) == {"zh", "en"} and "同一份输入" in told["why"]["zh"] and program.read_json(say)["against"] == [told["why"]] and told["inputs"] == hash_file(s.out / "inputs.npz")
    assert book.of(pd.Timestamp(s.day))["verdict"] == "VOID" and book.last(s.store.sessions[s.store.sessions > s.day][4]) == (None, [])
    assert _tries(s)[-1] == ("list", "REFUSED") and not list(s.book.glob(".again*"))
    for command in (["list", "--model", str(s.tmp / "kept"), "--device", "cpu"], ["score", "--model", str(s.tmp / "kept"), "--out", str(s.tmp / "scored"), "--device", "cpu"], ["ask"]):           # a third time, and the first result again
        with pytest.raises(SystemExit, match="is void: the same inputs, computed once more, had given another result") as ended:
            program.main([*command, "--inputs", str(s.out), "--book", str(s.book)])
        assert ended.value.code == 8
    assert [e["verdict"] for e in program.lists.Book(s.book).entries()] == [first_, "VOID"] and was == {p.name: hash_file(p) for p in folder.iterdir()} and "THE SAME AGAIN" not in [v for _, v in _tries(s)]


def _second(s, monkeypatch, hour, *more):
    monkeypatch.setattr(program, "now", lambda: pd.Timestamp(hour, tz="Asia/Shanghai"))
    program.main(["list", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cpu", *more])


@pytest.mark.parametrize("how", ["the same", "another result", "too late", "other inputs", "a full card"])
def test_a_second_computation_that_was_cut_short_may_be_made_until_the_next_signal_day(list_of, monkeypatch, how):
    """Point (8) of the fourth supplement: after 09:15 it asks rule 3 nothing, and says THE SAME AGAIN or VOID and nothing else."""
    s, say = list_of, list_of.tmp / "say.json"
    s.list()
    folder, book = s.book / "lists" / s.day, program.lists.Book(s.book)
    was, next_ = {p.name: hash_file(p) for p in folder.iterdir()}, s.store.sessions[s.store.sessions > s.day][4]
    assert book.standing() == [] and len(book.without_an_end()) == 1
    monkeypatch.setattr(program, "rules_by_title", lambda: pytest.fail("the rules were asked again"))
    end = lambda *more: _second(s, monkeypatch, f"{next_.date()} 21:59" if how != "too late" else f"{next_.date()} 22:00", *more)  # noqa: E731
    with monkeypatch.context() as patch:
        if how == "another result":
            _other_scores(patch)
        if how == "a full card":
            patch.setattr(program.evening, "score", lambda *a: (_ for _ in ()).throw(program.torch.cuda.OutOfMemoryError("CUDA out of memory.")))
        if how == "other inputs":
            with np.load(s.out / "inputs.npz") as stored:
                _inputs(s, beta=stored["beta"] * 1.01)
        if how == "the same":
            end()
        else:
            with pytest.raises(SystemExit, match={"another result": "gave another result .*is void", "too late": "lasts from 22:00 to 09:15", "other inputs": "not from other inputs", "a full card": "in use by another program"}[how]) as ended:
                end("--say", str(say))
            assert ended.value.code == {"another result": 8, "too late": 5, "other inputs": 8, "a full card": 4}[how] and not program.read_json(say)["score"]
    assert {p.name: hash_file(p) for p in folder.iterdir()} == was and not list(s.book.glob(".again*"))
    assert [e["verdict"] for e in book.entries()] == ["LIST", *(["VOID"] if how in ("another result", "too late") else [])]                 # too late: it is written at once, whoever asks and len(book.standing()) == (how == "the same")
    assert [v for _, v in _tries(s)] == ["MAY BE SCORED", "SCORED", "THE SAME AGAIN" if how == "the same" else "REFUSED"]
    if how == "the same":                                     # it is done: once more there is nothing to do
        with pytest.raises(SystemExit, match="lasts from 22:00 to 09:15"):
            _second(s, monkeypatch, f"{next_.date()} 21:59")
    if how == "too late":
        assert book.entries()[1]["metrics"]["why"]["zh"].endswith(program.lists.COUNTS_AS["zh"])
    if how == "a full card":
        end()
        assert len(book.standing()) == 1


def test_the_next_list_calls_an_evening_void_that_was_not_computed_twice(list_of):
    """It goes on from the last list that is not void."""
    s, book = list_of, program.lists.Book(list_of.book)
    for day, names in zip(s.before, (["a", "b"], ["c", "d"])):
        pd.DataFrame({"symbol": names}).to_parquet(book.new(pd.Timestamp(day)) / "list.parquet")
        book.add(pd.Timestamp(day), "LIST", "test", "git", "config", s.first_evening())
        if day == s.before[0]:
            _twice(s, day)
    s.list()
    assert [(e["window"]["signal"], e["verdict"]) for e in book.entries()] == [(s.before[0], "LIST"), (s.before[1], "LIST"), (s.before[1], "VOID"), (s.day, "LIST")]
    assert program.read_json(s.book / "lists" / s.day / "list.json")["the list before"] == s.before[0]


@pytest.mark.parametrize("what", ["ask", "inputs", "inputs beside another command"])
def test_whoever_meets_an_open_evening_ends_it(list_of, monkeypatch, what):
    """The third review, 9 e: also an evening that is only asked and refused writes that the one before it is void, and ``inputs`` too, unless another command has the book, which then writes it."""
    s, book = list_of, program.lists.Book(list_of.book)
    pd.DataFrame({"symbol": ["a", "b"]}).to_parquet(book.new(pd.Timestamp(s.before[1])) / "list.parquet")
    book.add(pd.Timestamp(s.before[1]), "LIST", "test", "git", "config", s.first_evening())
    monkeypatch.setattr(program.rules, "may_be_scored", lambda *a: program.rules.Answer((program.rules.Reason("缺", "missing"),), (), ()))
    monkeypatch.setattr(program, "raw_tables", lambda *a: (_ for _ in ()).throw(program.evening.Refused("the tables cannot be used")))
    keep_json(s.tmp / "more.json", {"margin": {"files": [{"path": "x", "sha256": "0"}]}})
    command = ["ask", "--inputs", str(s.out)] if what == "ask" else ["inputs", "--day", s.day, "--model", str(s.tmp / "kept"), "--more", str(s.tmp / "more.json"), "--out", str(s.tmp / "other")]
    with program.alone(s.book / "book") if what.endswith("command") else nullcontext():
        with pytest.raises(SystemExit) as ended:
            program.main([*command, "--book", str(s.book)])
    assert ended.value.code == (3 if what == "ask" else 8) and len(_tries(s)) == 1
    assert [e["verdict"] for e in book.entries()] == ["LIST", *([] if what.endswith("command") else ["VOID"])]


def test_another_evening_may_have_another_model_and_other_figures_and_says_which(list_of):
    """Both are asked of the committed configuration and of the registration; the book does not hold them to its first evening."""
    s, book = list_of, program.lists.Book(list_of.book)
    pd.DataFrame({"symbol": ["a", "b"]}).to_parquet(book.new(pd.Timestamp(s.before[1])) / "list.parquet")
    book.add(pd.Timestamp(s.before[1]), "LIST", "test", "git", "config", s.first_evening() | {"model": "0" * 64, "reference figures": "0" * 64})
    _twice(s, s.before[1])
    s.list()
    line = book.entries()[-1]["metrics"]
    assert line["model"] == hash_file(s.tmp / "kept/manifest.json") and line["reference figures"] == hash_file(s.reference) and line[program.lists.RULES] == s.first_evening()[program.lists.RULES]
    _inputs(s)
    keep_json(s.tmp / "kept/manifest.json", program.read_json(s.tmp / "kept/manifest.json") | {"a note": "another model"})
    keep_json(program.MODEL, {"test year": 2019, "sha256 of its manifest.json": hash_file(s.tmp / "kept/manifest.json"), program.BY_RULE: "0" * 64})
    s.registers()
    with pytest.raises(SystemExit, match="has been scored with another model") as ended:
        s.list()
    assert ended.value.code == 8 and [e["verdict"] for e in book.entries()] == ["LIST", "LIST"]


def test_an_evening_that_was_only_scored_can_be_void_too(list_of, monkeypatch):
    """There is no line of a list behind which it could stand; then it stands among the tries, and the evening gets no list."""
    s = list_of
    score = lambda out: program.main(["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--out", str(s.tmp / out), "--device", "cpu"])  # noqa: E731
    score("one")
    with monkeypatch.context() as patch:
        _other_scores(patch)
        with pytest.raises(SystemExit, match="gave another result .*is void"):
            score("two")
    (void,) = [e for e in program.lists.Book(s.book).tries(pd.Timestamp(s.day)) if e["verdict"] == "VOID"]
    assert set(void["metrics"]) == {"sha256", "again", "which differ", "why", "inputs", "model", program.lists.RULES} and void["metrics"]["which differ"] == ["scores.parquet"] and not (s.tmp / "two").exists()
    with pytest.raises(SystemExit, match="is void") as ended:
        s.list()
    assert ended.value.code == 8 and program.lists.Book(s.book).entries() == [] and program.lists.Book(s.book).of(pd.Timestamp(s.day)) is None


def test_a_run_that_is_stopped_after_the_line_void_leaves_the_evening_void(list_of, monkeypatch):
    """Killed before it could say so: the line is there, and the next run reads it."""
    s = list_of
    s.list()
    with monkeypatch.context() as patch:
        _other_scores(patch)
        patch.setattr(program, "turned_down", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            s.list()
    assert [e["verdict"] for e in program.lists.Book(s.book).entries()] == ["LIST", "VOID"] and _tries(s)[-1] == ("list", "MAY BE SCORED")
    with pytest.raises(SystemExit, match="is void") as ended:
        s.list()
    assert ended.value.code == 8 and _tries(s)[-1] == ("list", "REFUSED") and len(program.lists.Book(s.book).entries()) == 2


def test_a_refused_evening_may_be_asked_again_with_more_data(list_of):
    s = list_of
    with np.load(s.out / "inputs.npz") as stored:
        minutes = stored["minutes"]
    _inputs(s, minutes=minutes & False)
    early = hash_file(s.out / "inputs.npz")
    with pytest.raises(SystemExit, match="rule 3 does not let"):
        s.list()
    _inputs(s, minutes=minutes)
    s.list()
    assert _tries(s) == [("list", "REFUSED"), ("list", "MAY BE SCORED"), ("list", "SCORED")] and hash_file(s.out / "inputs.npz") != early
    told, *_ = program.lists.Book(s.book).tries(pd.Timestamp(s.day))
    assert told["window"]["China time"] == f"{s.day}T22:30:00+08:00" and told["metrics"]["inputs"] == early and "分钟线" in told["metrics"]["rule 3"]["against"][0]["zh"] and told["metrics"]["raw"] == program.read_json(s.out / "manifest.json")["inputs"]


def test_a_score_alone_binds_the_evening_too(list_of):
    s = list_of
    score = ["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--out", str(s.tmp / "scored"), "--device", "cpu"]
    with pytest.raises(SystemExit, match="REFUSED: an evening after the study needs --book"):
        program.main(score)
    program.main([*score, "--book", str(s.book)])
    told = program.read_json(s.tmp / "scored/score.json")
    assert told["text of the rules"] and told["reference figures"] == hash_file(s.reference) and _tries(s) == [("score", "MAY BE SCORED"), ("score", "SCORED")]
    s.list()
    assert hash_file(s.book / "lists" / s.day / "scores.parquet") == hash_file(s.tmp / "scored/scores.parquet") and _tries(s)[2:] == [("list", "MAY BE SCORED")]


@pytest.mark.parametrize(("now", "why"), [("21:59", "lasts from 22:00 to 09:15"), ("next 09:15", "lasts from 22:00 to 09:15"), ("next 09:14", None)])
def test_an_evening_is_asked_in_its_own_hours_only(list_of, monkeypatch, now, why):
    s = list_of
    later = str(s.store.sessions[s.store.sessions > s.day][0].date())
    monkeypatch.setattr(program, "now", lambda: pd.Timestamp(f"{later if 'next' in now else s.day} {now[-5:]}", tz="Asia/Shanghai"))
    for command in (["ask"], ["score", "--model", str(s.tmp / "kept"), "--out", str(s.tmp / "scored"), "--device", "cpu"]):
        if why is None:
            program.main([*command, "--inputs", str(s.out), "--book", str(s.book)])
            continue
        with pytest.raises(SystemExit, match=why):
            program.main([*command, "--inputs", str(s.out), "--book", str(s.book)])
    assert [v for _, v in _tries(s)] == (["MAY BE SCORED", "MAY BE SCORED", "SCORED"] if why is None else ["REFUSED"] * 2)


def test_rules_that_are_not_written_down_or_have_moved_refuse_the_evening(list_of):
    s = list_of
    book = program.lists.Book(s.book)
    pd.DataFrame({"symbol": ["a", "b"]}).to_parquet(book.new(pd.Timestamp(s.before[0])) / "list.parquet")
    book.add(pd.Timestamp(s.before[0]), "LIST", "test", "git", "config", s.first_evening() | {program.lists.RULES: s.first_evening()[program.lists.RULES] | {program.RULES[3]: "0" * 64}})
    with pytest.raises(SystemExit, match="the text of these rules is not that of the newest line of this book that names them: .*补充（三）"):
        s.list()
    for title in program.RULES:
        whole = s.doc.read_text(encoding="utf-8")
        s.doc.write_text(whole.replace(title, "**另一条**", 1), encoding="utf-8")
        with pytest.raises(SystemExit, match="does not hold the rules of an evening and their supplements once each"):
            s.list()
        s.doc.write_text(whole, encoding="utf-8")
    assert _tries(s) == [("list", "REFUSED")] * 8


@pytest.mark.parametrize("title", ["四条规则的补充（六）", "四条规则的补充 (6) ", "四条规则的补充（12）：又一件事", "四条规则的补充（四）第（4）条的意思"])
def test_a_supplement_that_the_program_does_not_know_refuses_the_evening(list_of, title):
    s = list_of
    s.doc.write_text(s.doc.read_text(encoding="utf-8").replace("\n## 13.", f"\n- 某日，**{title}**。\n  （1）六\n\n## 13."), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"REFUSED.*that this program does not know: .*{re.escape(title)}"):
        s.list()
    assert _tries(s) == [("list", "REFUSED")]


def test_a_note_on_the_rules_stops_no_evening_and_is_named(list_of, monkeypatch, capsys):
    """The third review, 9 c. What merely mentions a supplement is no rule; but that it is there is said, by its day and never by its words."""
    s = list_of
    ask = ["ask", "--inputs", str(s.out), "--book", str(s.book)]
    assert program.noted_since() == []
    whole = s.doc.read_text(encoding="utf-8")
    s.doc.write_text(whole.replace("- 某日，**说明", "- 2027-01-02 09:44（东京时间），**说明").replace("- 某日，**四条规则的补充（三）**", "- 2027-01-02，**四条规则的补充（三）**").replace("\n- 另一条\n", "\n- 2027-01-03，**秘密一**\n- 2027-01-01 23:00，**旧的**\n- 2027-01-02 9:50，**秘密二**\n- 2027-01-02 09:40，**旧的**\n- 2027-01-02，**旧的**\n").replace(
        "\n## 13.", "\n- 2027-01-02，**四条规则的更正**\n  照四条规则的补充（九）\n- 2027-01-01，**旧的**\n- **秘密三**。\n\n## 13.") + "\n## 14. 又一节\n某日，四条规则的补充 (9) 见别处。\n- **四条规则的补充（九）**\n", encoding="utf-8")
    program.main(ask)
    out = capsys.readouterr().out
    assert "另有 4 条记录（2027-01-03、2027-01-02 09:50、2027-01-02、without a day）" in out and "holds 4 other entries (2027-01-03, 2027-01-02 09:50, 2027-01-02, without a day)" in out
    assert "秘密" not in out and "更正" not in out
    assert "另有 4 条记录" in str(program.lists.Book(s.book).tries(pd.Timestamp(s.day))[-1]["metrics"]["rule 3"])


@pytest.mark.parametrize("after", ["", "\n- 某日，**别的事**。\n  照四条规则的补充（二）\n", "\n## 13. 出处\n- x\n", "\n一段话\n\n### 12.1 小节\n- y\n"])
def test_the_rules_do_not_depend_on_where_the_document_ends(tmp_path, monkeypatch, after):
    own = "\n".join(f"- 某日，{title}。\n  （1）规则" for title in program.RULES)
    (tmp_path / "rules.md").write_text(f"## 12. 修订记录\n{own}{after}", encoding="utf-8")
    monkeypatch.setattr(program, "DOC", tmp_path / "rules.md")
    assert program.rules_text() == own


def test_the_registration_holds_the_rules_that_the_program_names():
    if "**四条规则的补充（五）**" not in program.DOC.read_text(encoding="utf-8"):                # until it is published no evening after the study is scored
        with pytest.raises(program.evening.Refused, match="once each: \\*\\*四条规则的补充（五）\\*\\*$"):
            program.rules_text()
        pytest.skip("the fifth supplement is not in the registration yet")
    text = program.rules_text()
    assert [text.count(title) for title in program.RULES] == [1] * 7 and text.count("\n- ") == 6 and program.tables.DIVIDENDS in text
    assert "更正上一条" not in text and "## " not in text
    assert program.hashlib.sha256(program.rules_by_title()["**四条规则的补充（五）**"].encode()).hexdigest() == "994cc7589721f1a67b31ce88ad38bffd9c11ad64637f1d2e1de53fbb019b38e8"


def test_tables_that_do_not_reach_the_evening_are_a_try_too(list_of, monkeypatch):
    s = list_of
    monkeypatch.setattr(program, "raw_tables", lambda *a: (_ for _ in ()).throw(program.tables.Incomplete("margin is not there")))
    keep_json(s.tmp / "more.json", {"margin": {"files": [{"path": "x", "sha256": "0"}]}})
    build = ["inputs", "--day", s.day, "--model", str(s.tmp / "kept"), "--more", str(s.tmp / "more.json"), "--out", str(s.tmp / "other")]
    with pytest.raises(SystemExit, match="margin is not there; and without --book nobody writes this try down"):
        program.main(build)
    with pytest.raises(SystemExit, match="REFUSED: margin is not there$"):
        program.main([*build, "--book", str(s.book)])
    (told,) = program.lists.Book(s.book).tries(pd.Timestamp(s.day))
    assert told["verdict"] == "REFUSED" and told["metrics"]["why"] == "margin is not there" and told["metrics"]["raw"] == {"margin": [{"path": "x", "sha256": "0"}]}
    (why,) = told["metrics"]["rule 3"]["against"]
    assert not told["metrics"]["rule 3"]["score"] and "09:15 以前可以再试" in why["zh"] and why["en"].endswith("margin is not there")


def test_late_entries_are_told_for_the_last_list_alone(list_of, monkeypatch, capsys):
    s, day = list_of, pd.Timestamp(list_of.day)
    late = ["late", "--inputs", str(s.out), "--more", str(s.tmp / "more.json"), "--book", str(s.book), "--device", "cpu"]
    with pytest.raises(SystemExit, match="not the inputs of the last list"):
        program.main(late)
    s.list()
    with pytest.raises(SystemExit, match="not the inputs of the last list"):           # computed once it is no list yet
        program.main(late)
    s.list()
    fetched, seen, said = [day + pd.Timedelta(hours=22)], [], program.read_day
    monkeypatch.setattr(program, "read_day", lambda folder: (lambda one, arrays: ({**one, "states that are not known": {**one["states that are not known"], "of the day": {"bar": ["a"], "industry": ["b"]}}}, arrays))(*said(folder)))
    real = program.raw_tables

    def raw_tables(when, more):
        return program.replace(real(when), more={"holders": program.tables.Later({}, fetched[0])})

    monkeypatch.setattr(program, "raw_tables", raw_tables)
    monkeypatch.setattr(program.evening, "fields_on", lambda raw, when: seen.append((raw.entered, when, raw.leave)))
    monkeypatch.setattr(program.evening, "sources_on", lambda *a: None)
    monkeypatch.setattr(program.runner, "sources", lambda: None)
    monkeypatch.setattr(program.evening, "changed_since", lambda *a: {"holders_trades_20": 3})
    with pytest.raises(SystemExit, match="no later fetch than that of the evening"):
        program.main(late)
    fetched[0] = day + pd.Timedelta(days=5, hours=22)
    capsys.readouterr()
    program.main(late)
    assert "holders_trades_20: 3 stocks" in capsys.readouterr().out and seen == [(fetched[0], day, (day, {"a", "b"}))] and _tries(s)[-1] == ("late", "LATE ENTRIES")
    assert program.lists.Book(s.book).tries(day)[-1]["metrics"]["stocks with another value"] == {"holders_trades_20": 3} and len(program.lists.Book(s.book).entries()) == 1


def about_universe(s) -> int:
    return program.read_json(s.out / "manifest.json")["of the universe"]


def test_a_later_list_goes_on_from_the_last_and_names_the_days_without_one(list_of):
    s = list_of
    book = program.lists.Book(s.book)
    work, held = book.new(pd.Timestamp(s.before[0])), list(s.store.symbols[::3])
    pd.DataFrame({"symbol": held}).to_parquet(work / "list.parquet")
    book.add(pd.Timestamp(s.before[0]), "LIST", "test", "git", "config", s.first_evening())
    _twice(s, s.before[0])
    s.list()
    names, about = pd.read_parquet(s.book / "lists" / s.day / "list.parquet"), program.read_json(s.book / "lists" / s.day / "list.json")
    assert names["on_the_last_list"].tolist() == names["symbol"].isin(held).tolist() and names["on_the_last_list"].sum() > 10
    assert about["to be said"][2] == {"zh": f"接续 {s.before[0]} 的名单。其间没有名单的信号日：{s.before[1]}。", "en": f"Goes on from the list of {s.before[0]}. Signal days between without a list: {s.before[1]}."}


def _unsettled(s, n):
    """``n`` stocks of the last list cannot be scored this evening, because their ex-day is not settled."""
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    who = np.flatnonzero(day["eligible"])[:n]
    day["universe"][who], day["universe_before"][who], day["eligible"][who], day["may_stay"][who] = False, False, False, True
    _inputs(s, **day)
    names = day["symbols"][who].tolist()
    book = program.lists.Book(s.book)
    pd.DataFrame({"symbol": [*names, "a"]}).to_parquet(book.new(pd.Timestamp(s.before[1])) / "list.parquet")
    book.add(pd.Timestamp(s.before[1]), "LIST", "test", "git", "config", s.first_evening())
    _twice(s, s.before[1])
    return sorted(names)


def test_a_held_stock_whose_ex_day_is_not_settled_stays_and_says_why(list_of):
    s = list_of
    who = _unsettled(s, 2)
    s.list()
    s.list()                                                                 # bit for bit, with the missing values too
    folder = s.book / "lists" / s.day
    names, about = pd.read_parquet(folder / "list.parquet"), program.read_json(folder / "list.json")
    assert len(names) == 30 and names["symbol"].tail(2).tolist() == who and names["kept"].tolist() == [False] * 28 + [True] * 2 and names.tail(2)[["score", "place", *(f"rank_{x}" for x in model.LEARNERS)]].isna().all(axis=None)
    assert about["kept"] == [{"symbol": x, "why": {"zh": "保留：除权变动还没有查明，不是按得分选的。", "en": "Kept: its ex-rights step is not settled yet; it was not chosen by its score."}} for x in who]
    assert not any(set(who) & set(pd.read_parquet(folder / name)["symbol"]) for name in ("scores.parquet", "contributions.parquet")) and "THE SAME AGAIN" in [v for _, v in _tries(s)]
    assert set(who) < set(program.lists.Book(s.book).last(s.store.sessions[s.store.sessions > s.day][4])[1])       # the next evening holds them too


def test_a_held_stock_without_a_beta_is_not_kept_and_is_named(list_of):
    """Fifth supplement, (8): the evening is not refused for it."""
    s = list_of
    who = _unsettled(s, 3)
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    _inputs(s, beta=np.where(day["symbols"] == who[1], np.nan, day["beta"]))
    s.list()
    folder = s.book / "lists" / s.day
    names, about = pd.read_parquet(folder / "list.parquet"), program.read_json(folder / "list.json")
    assert len(names) == 30 and names.loc[names["kept"], "symbol"].tolist() == [who[0], who[2]] and who[1] not in set(names["symbol"]) and [one["symbol"] for one in about["kept"]] == [who[0], who[2]]
    assert about["not kept"] == [{"symbol": who[1], "why": vars(program.NO_BETA)}]
    assert about["to be said"][-1] == {"zh": f"除权变动没有查明、当晚又没有 beta 的股票不再保留，离开名单：{who[1]}。", "en": f"Stocks whose ex-day is not settled and that have no beta this evening are not kept and leave the list: {who[1]}."}


def test_too_many_that_stay_end_an_evening_without_a_list(list_of):
    s = list_of
    _unsettled(s, 31)
    with pytest.raises(SystemExit) as ended:
        s.list()
    about = program.read_json(s.book / "lists" / s.day / "list.json")
    assert ended.value.code == 7 and about["verdict"] == "NO LIST WITHIN THE LIMITS" and about["kept"] == [] and "31 that stay, 30 wanted" in about["why there is no list"]["en"]


def test_without_a_list_within_the_limits_the_last_one_stays(list_of):
    s = list_of
    book = program.lists.Book(s.book)
    pd.DataFrame({"symbol": ["a", "b"]}).to_parquet(book.new(pd.Timestamp(s.before[0])) / "list.parquet")
    book.add(pd.Timestamp(s.before[0]), "LIST", "test", "git", "config", s.first_evening())
    _twice(s, s.before[0])
    s.names = 1000
    for _ in range(2):                                                       # computed again it ends in the same way
        with pytest.raises(SystemExit) as ended:
            s.list()
        assert ended.value.code == 7
    about, later = program.read_json(s.book / "lists" / s.day / "list.json"), s.store.sessions[s.store.sessions > s.day][4]
    assert about["verdict"] == "NO LIST WITHIN THE LIMITS" and all("1000 wanted" in about["why there is no list"][tongue] for tongue in ("zh", "en")) and about["names"] == 2 and not (s.book / "lists" / s.day / "list.parquet").exists()
    assert book.last(later) == (s.before[0], ["a", "b"])


@pytest.mark.parametrize("what", ["past", "older tables", "no signal day", "rule 3", "model"])
def test_an_evening_that_may_have_no_list_leaves_nothing_behind(list_of, monkeypatch, what):
    s = list_of
    if what == "past":
        monkeypatch.setattr(program, "now", lambda: pd.Timestamp("2027-01-07 22:30", tz="Asia/Shanghai"))
    elif what == "older tables":
        _say(s, **{"newest session of the later tables": str(s.store.sessions[s.store.sessions > s.day][0].date())})
    elif what == "no signal day":
        monkeypatch.setattr(program.lists, "FIRST_SIGNAL_DAY", s.store.sessions[s.store.sessions.get_loc(pd.Timestamp(s.day)) - 9])
    elif what == "rule 3":
        monkeypatch.setattr(program.rules, "may_be_scored", lambda *a: program.rules.Answer((program.rules.Reason("缺", "missing"),), (), ()))
    else:
        (s.tmp / "kept/trees.txt").write_text("x")
    with pytest.raises(SystemExit, match={"past": "lasts from 22:00 to 09:15", "older tables": "not the newest session", "no signal day": "no signal day", "rule 3": "rule 3 does not let", "model": "not those of its manifest"}[what]):
        s.list()
    assert not (s.book / "lists").exists() and _tries(s) == [("list", "REFUSED")] and not list(s.book.glob(".again*"))
    (line,) = program.lists.Book(s.book).tries(pd.Timestamp(s.day))
    assert line["metrics"]["inputs"] == hash_file(s.out / "inputs.npz") and line["metrics"]["raw"] and not line["metrics"]["rule 3"]["score"]        # every refusal is written down, with its reason and what it was asked of


def test_every_end_of_an_evening_has_its_own_code_and_a_pair_of_sentences(list_of, monkeypatch, capsys):
    """The table in the head of the script. ``--say`` holds the answer whether there is a score or not."""
    s, n = list_of, iter(range(99))
    later = str(s.store.sessions[s.store.sessions > s.day][0].date())
    with np.load(s.out / "inputs.npz") as stored:
        minutes = stored["minutes"]

    def end(*command, at=f"{s.day} 22:30"):
        monkeypatch.setattr(program, "now", lambda: pd.Timestamp(at, tz="Asia/Shanghai"))
        for name in ("ledger.jsonl", "ledger.head.json"):                       # one evening after the other, and not one whose clock goes back
            (s.book / name).unlink(missing_ok=True)
        say, code = s.tmp / f"say_{next(n)}.json", 0
        try:
            program.main([*command, "--say", str(say)])
        except SystemExit as ended:
            code = ended.code
        told = program.read_json(say)
        assert told["day"] == s.day and told["rehearsal"] is False and told["score"] is (not told["against"]) and all(x["zh"] and x["en"] for name in ("against", "marks", "told") for x in told[name])
        return code, told

    inputs_, book = ["--inputs", str(s.out)], ["--book", str(s.book)]
    ask, model_ = ["ask", *inputs_, *book], ["--model", str(s.tmp / "kept"), *inputs_, *book, "--device", "cpu"]
    for command in (ask, ["score", *model_, "--out", str(s.tmp / "scored")], ["list", *model_]):
        assert end(*command, at=f"{s.day} 21:59")[0] == 4 and end(*command, at=f"{later} 09:15")[0] == 5
        _inputs(s, minutes=minutes & False)
        code, told = end(*command)
        assert code == 3 and "分钟线" in told["against"][0]["zh"]
        _inputs(s, minutes=minutes)
        s.doc.rename(s.tmp / "moved")
        s.doc.write_text("nothing", encoding="utf-8")
        assert end(*command)[0] == 8
        (s.tmp / "moved").rename(s.doc)
    assert end("ask", *inputs_)[0] == 8 and "REFUSED: an evening after the study needs --book" in capsys.readouterr().err
    assert end(*ask)[0] == 0
    with monkeypatch.context() as patch:
        patch.setattr(program.lists, "FIRST_SIGNAL_DAY", s.store.sessions[s.store.sessions.get_loc(pd.Timestamp(s.day)) - 9])
        assert end(*ask)[0] == 6
    monkeypatch.setattr(program, "raw_tables", lambda *a: (_ for _ in ()).throw(program.tables.Incomplete("margin is not there")))
    build = ["inputs", "--day", s.day, "--model", str(s.tmp / "kept"), "--out", str(s.tmp / "other"), *book]
    assert end(*build)[0] == 4
    code, told = end(*build, at=f"{later} 09:15")
    assert code == 5 and "这一晚已经过去" in told["against"][0]["zh"]
    with pytest.raises(SystemExit, match="refusing to write"):
        program.main([*ask, "--say", str(s.tmp / "say_0.json")])


def test_the_code_reaches_whoever_called_the_program(tmp_path):
    def run(*command):
        return subprocess.run([sys.executable, str(program.REPO / "scripts/hybrid_evening.py"), *command], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})

    done = run("ask", "--inputs", str(tmp_path), "--book", str(tmp_path / "x"), "--say", str(tmp_path / "say.json"))
    assert done.returncode == 1                                                                                            # no inputs there: an error, and no answer
    assert not (tmp_path / "say.json").exists() and run("score").returncode == 2
    refused = run("inputs", "--day", "2031-01-02", "--study", str(tmp_path), "--year", "2025", "--out", str(tmp_path / "day"), "--say", str(tmp_path / "say.json"))
    assert refused.returncode == 8 and refused.stderr.count("REFUSED: 2031-01-02 lies after") == 1 and program.read_json(tmp_path / "say.json")["day"] == "2031-01-02"


def test_a_list_that_is_ready_after_the_evening_is_not_written(list_of, monkeypatch):
    s = list_of
    real, later = program.evening.score, str(s.store.sessions[s.store.sessions > s.day][0].date())

    def slowly(*a):
        monkeypatch.setattr(program, "now", lambda: pd.Timestamp(f"{later} 09:15", tz="Asia/Shanghai"))
        return real(*a)

    monkeypatch.setattr(program.evening, "score", slowly)
    with pytest.raises(SystemExit, match="was not ready before 09:15") as ended:
        s.list()
    assert ended.value.code == 5 and not (s.book / "lists").exists() and program.lists.Book(s.book).entries() == [] and _tries(s) == [("list", "MAY BE SCORED"), ("list", "REFUSED")]
    monkeypatch.setattr(program.evening, "score", real)
    scored = ["score", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--out", str(s.tmp / "scored"), "--device", "cpu"]
    for command in (s.list, lambda: program.main(scored)):                       # the score was ready in time, and the clock strikes before the line about the list, or the score
        monkeypatch.setattr(program, "now", lambda: pd.Timestamp(f"{s.day} 22:30", tz="Asia/Shanghai"))
        (s.book / "ledger.jsonl").unlink()
        (s.book / "ledger.head.json").unlink()
        which, was = ((program.lists, "the_list"), program.lists.the_list) if command is s.list else ((program.evening, "score"), real)

        def strikes(*a, was=was, **k):
            monkeypatch.setattr(program, "now", lambda: pd.Timestamp(f"{later} 09:15", tz="Asia/Shanghai"))
            return was(*a, **k)

        with monkeypatch.context() as patch:
            patch.setattr(*which, strikes)
            with pytest.raises(SystemExit, match="was not ready before 09:15") as ended:
                command()
        assert ended.value.code == 5 and program.lists.Book(s.book).entries() == [] and not [p for p in (s.book / "lists").glob("*")] and not (s.tmp / "scored").exists()
        assert [verdict for _, verdict in _tries(s)] == ["MAY BE SCORED", *(["SCORED"] if command is s.list else []), "REFUSED"]


def test_a_rehearsal_answers_at_any_hour_and_is_nothing_to_the_other_commands(list_of, monkeypatch, capsys):
    s = list_of
    monkeypatch.setattr(program, "now", lambda: pd.Timestamp("2027-03-01 12:00", tz="Asia/Shanghai"))
    monkeypatch.setattr(program.lists, "FIRST_SIGNAL_DAY", s.store.sessions[s.store.sessions.get_loc(pd.Timestamp(s.day)) - 9])
    before = sorted(s.tmp.rglob("*"))
    program.main(["ask", "--inputs", str(s.out), "--rehearse", "--say", str(s.tmp / "say.json")])
    told = program.read_json(s.tmp / "say.json")
    assert told["rehearsal"] is True and told["score"] and told["day"] == s.day and "这是演练" in told["told"][0]["zh"] and "这是演练" in capsys.readouterr().out
    assert set(s.tmp.rglob("*")) - set(before) == {s.tmp / "say.json"} and not s.book.exists()
    monkeypatch.setattr(program.rules, "may_be_scored", lambda *a: program.rules.Answer((program.rules.Reason("缺", "missing"),), (), ()))
    with pytest.raises(SystemExit) as ended:
        program.main(["ask", "--inputs", str(s.out), "--rehearse"])
    assert ended.value.code == 3
    s.doc.write_text(s.doc.read_text(encoding="utf-8").replace("\n## 13.", "\n- **四条规则的补充（六）**\n\n## 13."), encoding="utf-8")               # what would stop the evening stops its rehearsal
    with pytest.raises(SystemExit, match="does not know"):
        program.main(["ask", "--inputs", str(s.out), "--rehearse"])
    for command in (["score", "--model", "m", "--inputs", "i", "--out", "o"], ["list", "--model", "m", "--inputs", "i", "--book", "b"], ["late", "--inputs", "i", "--more", "m", "--book", "b"],
                    ["inputs", "--day", s.day, "--out", "o"], ["ask", "--inputs", "i", "--book", "b"]):
        with pytest.raises(SystemExit) as ended:
            program.main([*command, "--rehearse"])
        assert ended.value.code == 2 and "--rehearse is for ask alone, and without --book" in capsys.readouterr().err


def test_a_rehearsed_day_after_the_study_needs_the_owners_decision_too(list_of):
    s = list_of
    _say(s, day="2026-06-01")
    with pytest.raises(SystemExit, match="has not decided") as ended:
        program.main(["ask", "--inputs", str(s.out), "--rehearse"])
    assert ended.value.code == 8


def test_every_file_of_an_evening_has_the_form_that_the_page_reads(list_of):
    s, pair = list_of, {"zh", "en"}
    s.list()
    folder, out = s.book / "lists" / s.day, {}
    about = program.read_json(folder / "list.json")
    for name in ("list", "scores", "contributions"):
        out[name] = pd.read_parquet(folder / f"{name}.parquet")
    listed, every, parts = out["list"], out["scores"], out["contributions"]
    numbers = ["symbol", "score", "place", "rank_ridge", "rank_trees", "rank_small", "rank_gru"]
    assert list(listed) == [*numbers, "on_the_last_list", "kept", "industry", "size_third"] and list(every) == [*numbers, *(f"output_{x}" for x in ("ridge", "trees", "small", "gru")), "industry", "size_third"]
    assert listed.merge(every, how="left", on=["symbol", "score", "place", "industry", "size_third"])["output_gru"].notna().all() and set(listed["size_third"]) == {"small", "middle", "large"} and listed["industry"].str.len().gt(0).all()
    assert all(x["score"].is_monotonic_decreasing for x in (listed, every)) and every["place"].min() == 1 and every.filter(like="rank_").abs().max().max() <= 0.5
    assert list(parts) == ["symbol", "learner", "group", "contribution"] and set(parts["learner"]) == {"ridge", "trees", "small", "gru"} and set(parts["symbol"]) == set(every["symbol"])
    assert about["day"] == s.day and about["verdict"] == "LIST" and about["why there is no list"] is None and about["names"] == 30 and about["the list before"] is None and pd.Timestamp(about["made at"]).tz is not None
    assert all(set(x) == pair for x in about["to be said"]) and set(about["rule 3"]) == {"score", "against", "marks", "told"} and set(about["what the numbers are"]) >= {"score", "rank of a learner", "ridge", "trees", "small", "gru"}
    lines = [json.loads(line) for line in (s.book / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["family"], x["verdict"]) for x in lines] == [("hybrid_evening_tries", "MAY BE SCORED"), ("hybrid_evening_tries", "SCORED"), ("hybrid_evening_lists", "LIST")]
    assert all(x["window"]["signal"] == s.day for x in lines) and lines[0]["window"]["China time"].endswith("+08:00") and lines[0]["metrics"]["rule 3"] == about["rule 3"]
    assert sorted(p.name for p in s.book.iterdir() ) == ["ledger.head.json", "ledger.jsonl", "ledger.jsonl.lock", "lists"]


def test_what_moves_further_than_rule_1_allows_stops_the_program():
    fine = {"stocks": 500, "stocks on another place": 5, "furthest move in places": 10}
    assert not program.too_far(fine) and program.too_far({**fine, "stocks on another place": 6}) and program.too_far({**fine, "furthest move in places": 11})


def test_the_reference_figures_come_from_what_was_there_on_the_days_of_the_study(evening_of, monkeypatch):
    s, store = evening_of, evening_of.store
    data = s.tmp / "data"
    window = [store.windows[y].test for y in program.TEST_YEARS]
    rows = pd.DataFrame({"symbol": store.symbols[:6], "report_period": pd.Timestamp("2018-12-31"), "available_at": pd.Timestamp("2019-02-01")})
    for path in (*program.company.REPORTS, program.tables.TABLES["holder_counts"].file):
        (data / path).parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(data / path, index=False)
    days = np.arange(window[0][0], window[-1][1] + 1)
    grid = pd.MultiIndex.from_product([store.symbols, store.sessions[days]], names=["symbol", "trade_date"]).to_frame(index=False)
    library = {}
    for n, (path, names) in enumerate(program.first.LIBRARY.items()):
        x = grid.assign(**{name: 1.0 for name in names})
        x.loc[x["symbol"].isin(store.symbols[:40]) & x["trade_date"].isin(store.sessions[days[:60]]), names[0]] = np.nan
        x.to_parquet(data / f"{n}.parquet", index=False)
        library[data / f"{n}.parquet"] = names
    for name, value in (("DATA", data), ("LIBRARY", library)):
        monkeypatch.setattr(program.first, name, value)
    program.main(["reference", "--study", str(s.study), "--first", str(s.first), "--year", "2019", "--out", str(s.tmp / "figures.json")])
    found, universe = program.read_json(s.tmp / "figures.json"), np.asarray(store["universe"][:, days])
    names, low = next(iter(library.values())), found["lowest coverage"]
    missing = np.zeros_like(universe)
    missing[:40, :60] = True
    share = (universe & ~missing).sum(0) / universe.sum(0)
    assert low[names[0]] == share.min() < 1 == low[names[1]] and found["on"][names[0]] == str(store.sessions[days[share.argmin()]].date()) and set(found["on"]) == {name for name, x in low.items() if x < 0.6}
    columns = program.inputs.Inputs(s.study / "inputs", store)
    some = (columns.raw(days, "bp") != program.inputs.MISSING) & universe
    assert low["bp"] == (some.sum(0) / universe.sum(0)).min() and not [name for name in low if name.startswith("missing_")] and found["days"]["number"] == len(days)

    where, when, february = found["reports and universe"], pd.Timestamp("2027-02-01"), universe[:, store.sessions[days].searchsorted(pd.Timestamp("2019-02-01"), side="right") - 1]
    assert set(where) == {"reports", "store"} and all(hash_file(Path(path)) == digest for of in where.values() for path, digest in of.items())
    late = {"reports": pd.Timestamp("2027-01-31"), "holder_counts": when}
    assert program.may_lack(found, late, when) == {"reports": pytest.approx(february[:6].sum() / february.sum()), "holder_counts": 0.0} and february[:6].any()
    rows.iloc[1:].to_parquet(data / program.company.REPORTS[0], index=False)
    with pytest.raises(evening.Refused, match="are not those that the reference figures name"):
        program.may_lack(found, late, when)


def _with_three_formulas(s) -> list[str]:
    """The small study as if it had found two formulas more: its scores are those of the model that is then fitted, and nothing else of it changes."""
    texts = [*program.read_json(s.study / "sealed/found/2019.json")["accepted by the first round"], "ts_corr(close, volume, 20)", "rank(ts_mean(ret1, 20))"]
    path, done = s.study / "sealed/found/2019.json", s.study / "done/year_2019.json"
    keep_json(path, {**program.read_json(path), "accepted by the first round": texts})
    said = program.read_json(done)

    def finished():
        keep_json(done, {**said, "made": {**said["made"], **{name: hash_file(s.study / name) for name in ("sealed/found/2019.json", "sealed/scores/2019.npz")}}})

    finished()
    with pytest.raises(SystemExit, match="this is not the model of the study"):
        _keep(s, s.tmp / "another")
    scores, _ = evening.scores_of_year(evening.Kept.load(s.tmp / "another", "cpu"), s.store, program.inputs.Inputs(s.study / "inputs", s.store), 2019, "cpu")
    with np.load(s.study / "sealed/scores/2019.npz") as own:
        whole = {**own, **scores}
    np.savez(s.study / "sealed/scores/2019.npz", **whole)
    finished()
    keep_json(s.reference, {"lowest coverage": {**program.read_json(s.reference)["lowest coverage"], **dict.fromkeys(texts, 0.0)}})
    return texts


def test_the_year_by_the_rule_and_what_is_held_against_it(evening_of, monkeypatch, capsys):
    """Fifth supplement, (3) and (4). Three formulas of the small study are taken for those on the edge, as the real one has three, and by the rule all have other ranks than in the study: the first comparison has the rule on both sides, the second the
    study on both, and only between the two are there stocks on another place."""
    s, read = evening_of, program.read_json
    texts = _with_three_formulas(s)
    monkeypatch.setattr(program.by_rule, "ON_THE_EDGE", {program.by_rule.digest(texts): (edges := tuple(texts))})
    real = program.by_rule.ranks

    def other(engine, its, noise=0.0):
        x = real(engine, its)
        x[-3:] = -x[-3:]
        x[-1] += noise * torch.arange(x.shape[1])[:, None]
        return x

    monkeypatch.setattr(program.by_rule, "ranks", other)
    monkeypatch.setattr(program, "MODEL", s.tmp / "model.json")
    keep_json(program.MODEL, {"test year": 2019})
    _keep(s, s.tmp / "kept")
    where, beside = s.tmp / "kept_by_the_rule", ["--model", str(s.tmp / "kept"), "--study", str(s.study), "--first", str(s.first), "--device", "cpu"]
    before = {p: hash_file(p) for p in (s.tmp / "kept").iterdir()}
    for name, value, why in (("numpy", "another", "made on the machine of the kept model"),):
        with monkeypatch.context() as patch:
            patch.setattr(program.runner, "machine", lambda device, was=program.runner.machine: {**was(device), "versions": {**was(device)["versions"], name: value}})
            with pytest.raises(SystemExit, match=why) as ended:
                program.main(["year", *beside])
            assert ended.value.code == 8 and not where.exists()
    capsys.readouterr()
    program.main(["year", *beside])
    said, entry = read(where / "manifest.json"), hash_file(where / "manifest.json")
    assert f'"{program.BY_RULE}": "{entry}"' in capsys.readouterr().out and {p: hash_file(p) for p in (s.tmp / "kept").iterdir()} == before
    with np.load(where / "year.npz") as stored, np.load(s.study / "sealed/scores/2019.npz") as own:
        year, study_ = dict(stored), own["main"]
    first_, last = s.store.windows[2019].test
    days, there = last - first_ + 1, np.asarray(s.store["universe"][:, first_:last + 1])
    assert list(year) == [*evening.HELD_SCORES, "edge", "there", "symbols", "sessions"] and np.array_equal(year["there"], there) and year["edge"].shape == (3, len(there), days) and year["sessions"][[0, -1]].tolist() == [str(s.store.sessions[n].date()) for n in (first_, last)]
    assert said["model"] == hash_file(s.tmp / "kept/manifest.json") and said["formulas on the edge, in the order of edge"] == list(edges) and (said["smaller than this is 0"], said["closer than this is equal"], said["scores closer than this have one place"]) == (5e-6, 1e-5, 1e-6)
    assert all(one["different"] == 0 and one["cells"] == there.size for one in said["the study's own calculation against its scores"].values()) and set(said["the study's own calculation against its scores"]) == set(evening.HELD_SCORES)
    told = said["by the rule against the study, only told"]
    assert told["days"] == days == len(told["each day"]) and told["days with a stock on another place"] == days and (year["main"] != study_).any() and "others among the first 250" in told
    whole = model.own_features(s.store, first_, last, 1, texts, "cpu")[-3:].numpy()
    assert np.array_equal(year["edge"], whole) and all((whole[a] != whole[b]).any() for a, b in ((0, 1), (1, 2), (0, 2)))                                                                  # what the study's model was given, not what the rule gives

    def each_day(name):
        program.main(["year", "--each-day", *beside, "--out", str(s.tmp / name)])

    with pytest.raises(SystemExit, match="must hold the scores of the year by the rule") as ended:
        each_day("one")
    assert ended.value.code == 8
    keep_json(program.MODEL, {"test year": 2019, program.BY_RULE: entry})
    with monkeypatch.context() as patch:                                                                           # on another machine too: that is what it is for
        patch.setattr(program.runner, "machine", lambda device, was=program.runner.machine: {**was(device), "versions": {"numpy": "another"}})
        each_day("one")
    found = read(s.tmp / "one/each_day.json")
    for name in ("against the year by the rule", "with the study's ranks, against the study"):
        assert found[name]["days"] == days and found[name]["days beyond the limits of rule 1"] == found[name]["most stocks on another place"] == 0 and [one["day"] for one in found[name]["each day"]] == year["sessions"].tolist()
        assert [one["stocks"] for one in found[name]["each day"]] == there.sum(0).tolist()
    assert found["versions"] == {"numpy": "another"} and found["year by the rule"] == entry and found["limits"] == {"share of the stocks": 0.01, "places": 10}

    with monkeypatch.context() as patch:                                                                           # a day alone that has other ranks by the rule is beyond the limits in the first comparison alone
        patch.setattr(program.by_rule, "ranks", lambda engine, its: other(engine, its, 0.01))
        with pytest.raises(SystemExit, match="a day is beyond what rule 1 allows") as ended:
            each_day("two")
        assert ended.value.code not in (0, 3, 4, 5, 6, 7, 8)
    found = read(s.tmp / "two/each_day.json")
    assert found["against the year by the rule"]["days beyond the limits of rule 1"] > 0 == found["with the study's ranks, against the study"]["days beyond the limits of rule 1"]
    s.build("--model", str(s.tmp / "kept"))
    with monkeypatch.context() as patch:                                                                           # and a score of a check day
        program.main(["score", "--inputs", str(s.out), "--out", str(s.tmp / "scored"), *beside])
        good = read(s.tmp / "scored/score.json")
        assert [one["stocks on another place"] for one in good["rule 1"].values()] == [0, 0] and good["against the study"]["score"]["stocks on another place"] > 0
        edge = year["edge"].copy()
        edge[2] = edge[2, ::-1]
        np.savez(where / "year.npz", **{**year, "edge": edge})
        with pytest.raises(SystemExit, match="of another model, or not as its manifest says"):
            program.main(["score", "--inputs", str(s.out), "--out", str(s.tmp / "scored again"), *beside])
        keep_json(where / "manifest.json", {**said, "files": {"year.npz": hash_file(where / "year.npz")}})
        with pytest.raises(SystemExit, match="must hold the scores of the year by the rule"):                            # whole in itself, and not the one that is named
            program.main(["score", "--inputs", str(s.out), "--out", str(s.tmp / "scored again"), *beside])
        keep_json(program.MODEL, {"test year": 2019, program.BY_RULE: hash_file(where / "manifest.json")})
        with pytest.raises(SystemExit, match="more has moved than rule 1 allows"):
            program.main(["score", "--inputs", str(s.out), "--out", str(s.tmp / "scored again"), *beside])
        bad = read(s.tmp / "scored again/score.json")["rule 1"]
        assert bad["against the year by the rule"]["stocks on another place"] == 0 < bad["with the study's ranks, against the study"]["stocks on another place"]


def test_a_card_that_does_not_give_the_studys_scores_makes_no_year(evening_of, monkeypatch):
    s = evening_of
    _keep(s, s.tmp / "kept")
    with np.load(s.study / "sealed/scores/2019.npz") as own:
        scores = dict(own)
    scores["main_ridge"][3, 7] = np.nextafter(scores["main_ridge"][3, 7], 9)
    np.savez(s.study / "sealed/scores/2019.npz", **scores)
    with pytest.raises(SystemExit, match="does not give the study's scores.*: main_ridge: 1 of ") as ended:
        program.main(["year", "--model", str(s.tmp / "kept"), "--study", str(s.study), "--first", str(s.first), "--device", "cpu"])
    assert ended.value.code == 8 and not (s.tmp / "kept_by_the_rule").exists()


def test_what_the_scores_of_a_day_are_held_against(study, monkeypatch):
    """Another year has another model, the last session of the data has no score, a stock that the evening left out is told and not passed over, and of the list the names that differ are counted."""
    args, store = SimpleNamespace(first=study.first, study=study.study), model.Plain(study.first / "store", study.study / "store")
    first_, last = store.windows[2019].test
    with np.load(study.study / "sealed/scores/2019.npz") as own:
        scores = {name: own[name][:, 5] for name in own.files}
    there = np.asarray(store["universe"][:, first_ + 5])
    table = pd.DataFrame({"symbol": store.symbols, "score": scores["main"], "place": 1, **{f"rank_{x}": scores[f"main_{x}"] for x in model.LEARNERS}})[there]
    day = {"symbols": store.symbols.to_numpy(dtype=str), "eligible": there, "may_stay": ~there, "industry": store["industry"][:, first_ + 5], "industry_names": np.array([*map(str, range(store["industry"].max() + 1)), ""]), "market_cap": store["market_cap"][:, first_ + 5], "beta": np.ones(len(there))}

    def held(when=first_ + 5, table=table):
        return program.against_the_study(args, 2019, store.sessions[when], table, day)

    found = held()
    assert all(one["different"] == 0 and one["stocks"] == there.sum() for one in found.values()) and found["score"]["names of the 250 that differ"] is None        # no 250 among 90 stocks
    real = program.lists.the_list
    monkeypatch.setattr(program.lists, "the_list", lambda day, table, held: real(day, table, held, names=30))
    assert held()["score"]["names of the 250 that differ"] == 0 and held(table=table.assign(score=-table["score"]))["score"]["names of the 250 that differ"] > 5
    with pytest.raises(SystemExit, match="1 stocks were scored by only one"):
        held(table=table.iloc[1:])
    assert program.by_rule_1(args, {"year": 2019}, store.sessions[first_ - 1], table, day) == held(first_ - 1)
    assert "another model: it lies in 2018, and this is the model of the test year 2019" in held(first_ - 1)


@pytest.mark.parametrize("what", ["nothing", "day", "values", "code", "code that is gone", "no code", "raw files"])
def test_a_finished_part_is_taken_over_only_if_it_would_come_out_the_same(evening_of, monkeypatch, what):
    s, ran = evening_of, []
    work = s.tmp / "day.unfinished"
    path = work / "published.json"
    said = program.read_json(path)
    now = (work / "published.parquet").read_bytes()

    def again(command):                                                                                             # the builder in its own process
        ran.append(command[command.index("--name") + 1])
        assert not path.exists()
        (work / "published.parquet").write_bytes(now)
        keep_json(path, said)
        return 0, ""

    monkeypatch.setattr(program, "told_by", again)
    if what == "values":
        (work / "published.parquet").write_bytes(b"another")
    else:
        keep_json(path, said | {"nothing": {}, "day": {"day": "2019-01-04"}, "code": {"code": {"scripts/hybrid_evening.py": "0"}}, "code that is gone": {"code": {"scripts/gone.py": "0"}}, "no code": {"code": {}}, "raw files": {"inputs": {"raw": "0"}}}[what])
    s.build()
    assert ran == ([] if what == "nothing" else ["published"]) and (s.out / "inputs.npz").exists()


def test_a_part_made_while_a_stock_was_in_the_universe_is_not_taken_over_when_it_leaves(evening_of, monkeypatch):
    """Finding 1 of the fourth review: a number of shares that is found, or lost, between two tries changes no file that the part was made from. The library looks at no universe."""
    s, ran = evening_of, []
    files = {name: program.read_json(s.tmp / f"day.unfinished/{name}.json") for name in program.PARTS}

    def again(command):
        name = command[command.index("--name") + 1]
        ran.append(name)
        with pytest.MonkeyPatch.context() as patch:                                                                  # the builder finds by itself who leaves
            patch.setattr(program, "PARTS", {name: (lambda raw, day, work: pd.read_parquet(s.tmp / f"day.unfinished/{name}.parquet").assign(trade_date=day), lambda raw: {"raw": name}, ())})
            program.main(command[2:])
        return 0, ""

    who = s.store.symbols[np.flatnonzero(s.store["universe"][:, s.store.sessions.get_loc(pd.Timestamp(s.day))])[:2]].tolist()
    monkeypatch.setattr(program.tables.Raw, "states", lambda raw, day, lacking=None: {**NOBODY_LACKS, "listed": 90, "of the day": {"bar": who[:1], "industry": [], "shares": who[1:]}})
    monkeypatch.setattr(program, "told_by", again)
    s.build()
    parts = program.read_json(s.out / "manifest.json")["parts"]
    assert ran == ["company", "published"] and parts["library"]["inputs"] == files["library"]["inputs"]
    assert all(parts[name]["inputs"] == {"raw": name, program.LEAVE: " ".join(sorted(who))} for name in ran)


def test_raw_files_that_change_under_a_builder_leave_no_part(tmp_path, monkeypatch):
    hashes = iter([{"a": "1"}, {"a": "2"}])
    monkeypatch.setattr(program.tables.Raw, "states", lambda raw, day, lacking: NOBODY_LACKS)
    monkeypatch.setattr(program, "PARTS", {**program.PARTS, "company": (lambda raw, day, work: pd.DataFrame({"symbol": ["a"], "trade_date": [day], "x": [1.0]}), lambda raw: next(hashes), ())})
    with pytest.raises(SystemExit, match="an input changed during the run"):
        program.main(["part", "--name", "company", "--day", "2020-01-02", "--out", str(tmp_path / "day.unfinished")])
    assert {p.name for p in (tmp_path / "day.unfinished").iterdir()} <= {program.OURS, ".company.lock"}


def test_a_raw_file_that_changes_while_the_day_is_joined_leaves_no_day(evening_of, monkeypatch):
    s, was = evening_of, program.evening.fields_on

    def meanwhile(raw, day):
        (s.tmp / "a raw file").write_text("another")
        return was(raw, day)

    monkeypatch.setattr(program.evening, "fields_on", meanwhile)
    with pytest.raises(SystemExit, match="an input changed meanwhile"):
        s.build()
    assert not s.out.exists()


def test_two_runs_do_not_write_one_folder(evening_of):
    s = evening_of
    with program.alone(s.out):
        with pytest.raises(SystemExit, match="another run is writing"):
            s.build()
        assert (s.tmp / "day.unfinished/library.json").exists()
    s.build()
    assert (s.out / "manifest.json").exists() and not list(s.tmp.glob(".*.lock"))


def test_the_formulas_come_from_the_file_that_the_study_pinned(tmp_path):
    keep_json(tmp_path / "first/sealed/found/2025.json", {"main": {"accepted": [{"text": "close"}]}})
    keep_json(tmp_path / "study/pins.json", {"files": {"sealed/found/2025.json": hash_file(tmp_path / "first/sealed/found/2025.json")}})
    keep_json(tmp_path / "study/made_from.json", {"inputs": {"first round": hash_file(tmp_path / "study/pins.json")}})
    assert program.formulas(tmp_path / "study", 2025, tmp_path / "first") == ["close"]
    with pytest.raises(SystemExit, match="--first"):
        program.formulas(tmp_path / "study", 2025, None)
    keep_json(tmp_path / "first/sealed/found/2025.json", {"main": {"accepted": []}})
    with pytest.raises(SystemExit, match="pinned"):
        program.formulas(tmp_path / "study", 2025, tmp_path / "first")
    keep_json(tmp_path / "study/sealed/found/2025.json", {"accepted by the first round": ["open"]})
    assert program.formulas(tmp_path / "study", 2025, None) == ["open"]


# -- an evening after the study -----------------------------------------------------------------------------------

@pytest.fixture
def after(list_of, monkeypatch):
    """Later tables in miniature, which reach the day of the small study; the three builders and the grids of a few stocks are made up, all the rest is the program's own."""
    s = list_of
    at = s.store.sessions.get_loc(pd.Timestamp(s.day))
    s.days = s.store.sessions[at - 20:at + 5]
    whole, s.more = later.miniature(s.tmp / "later/whole", s.days, s.store.sessions)
    for name, value in (("DATA", whole.data), ("FLOWS", whole.flows), ("CALENDAR", whole.calendar)):
        monkeypatch.setattr(program.first, name, value)
    monkeypatch.setattr(program, "DAILY", s.tmp / "daily.parquet")
    shutil.copyfile(whole.calendar, program.DAILY)
    monkeypatch.setattr(program.evening, "Raw", lambda *a: program.tables.Raw(*a, end=s.days[10]))
    monkeypatch.setattr(program.tables.Raw, "states", s.states)
    monkeypatch.setattr(program.tables, "FEWEST_WARNED", 0)
    keep_json(program.DECISION, later.AGREED)
    builders = {name: (None, lambda raw, name=name: {"raw": name}, names) for name, names in (("library", ("panel",)), ("company", ("shares",)), ("published", ("dividends",)))}
    monkeypatch.setattr(program, "PARTS", builders)
    about = program.read_json(s.tmp / "kept/manifest.json")
    keep_json(s.tmp / "kept/manifest.json", {**about, "inputs of the study": {**about["inputs of the study"], "raw": hash_file(program.runner.features()["raw"])}})
    keep_json(program.MODEL, {"test year": 2019, "sha256 of its manifest.json": hash_file(s.tmp / "kept/manifest.json"), program.BY_RULE: "0" * 64})
    s.registers()
    s.evening = s.tmp / "evening"
    monkeypatch.setattr(program, "utc_now_iso", lambda: f"{s.day}T14:20:00+00:00")

    def prepare(day, more, lacking=None):
        """The parts as the builders would leave them, for the tables that ``more`` names, and the manifest beside them. ``lacking``: with it some stocks leave the universe of the evening, and the builders know it."""
        hybrid_cut.write_more(s.tmp / "more.json", more)
        keep_json(s.tmp / "manifest.json", {"day": str(pd.Timestamp(day).date()), program.tables.LACKING: lacking or {"industry": [], "shares": []}})
        work = s.evening.with_name("evening.unfinished")
        shutil.rmtree(work, ignore_errors=True)
        program.work_folder(work)
        raw = program.raw_tables(pd.Timestamp(day), s.tmp / "more.json")
        if lacking:
            raw, _, _ = program.of_the_evening(raw, pd.Timestamp(day), s.tmp / "more.json")
        for name in builders:
            shutil.copyfile(s.out / f"{name}.parquet", work / f"{name}.parquet")
            keep_json(work / f"{name}.json", {"day": str(pd.Timestamp(day).date()), "sha256": hash_file(work / f"{name}.parquet"), "inputs": program.read_by(name, raw, pd.Timestamp(day)), "code": program.code_files()})
        return work

    s.prepare = prepare
    s.inputs = lambda day=s.day, *more: program.main(["inputs", "--day", str(pd.Timestamp(day).date()), "--model", str(s.tmp / "kept"), "--more", str(s.tmp / "more.json"), "--book", str(s.book), "--out", str(s.evening), *more])
    return s


def _panel(s, more, change):
    path = s.tmp / f"panel_{len(list(s.tmp.glob('panel_*')))}.parquet"
    change(pd.read_parquet(more["panel"]["files"][0]["path"])).to_parquet(path, index=False)
    more["panel"]["files"] = [{"path": str(path), "sha256": hash_file(path)}]


def test_a_whole_run_when_every_table_that_may_has_nothing_new(after):
    """The normal evening of some of them, here of all at once: no later file at all."""
    s, more = after, json.loads(json.dumps(after.more))
    for name in later.MAY_BE_EMPTY:
        more[name]["files"] = []
    _panel(s, more, lambda f: f[f["symbol"] != "688999.SH"])                                                       # nobody was listed either
    s.prepare(s.day, more)
    s.inputs()
    said = program.read_json(s.evening / "manifest.json")
    assert said["day"] == said["newest session of the later tables"] == s.day and "measured_turnover" in later.MAY_BE_EMPTY and not any(name.startswith("later measured_turnover") for name in said["inputs"])


def test_whoever_lacks_something_leaves_the_universe_of_the_evening(after, monkeypatch):
    """The third review, 9 a, and the fifth supplement, (8): whatever is not known of it that there should be, it is not scored and not kept either, and stands by name in the manifest. ``evening_of`` stands in for the
    fields; that they are computed without the stock is tested with their builder."""
    s, more = after, json.loads(json.dumps(after.more))
    with np.load(s.out / "inputs.npz") as stored:
        there = stored["symbols"][stored["universe"]].tolist()
    who = dict(zip(("bar", "risk warning", "price limit", "industry", "shares"), ([x] for x in there[3:8])))
    monkeypatch.setattr(program.tables.Raw, "states", lambda raw, day, lacking: {**NOBODY_LACKS, "listed": 90, "of the day": {**who, **{name: lacking[name] for name in ("industry", "shares")}}})
    monkeypatch.setattr(program.tables.Raw, "may_stay", lambda raw, day: [there[3], there[5], there[8]])
    lacking = {name: who[name] for name in ("industry", "shares")}
    s.prepare(s.day, more, lacking)
    with pytest.raises(SystemExit, match="earlier commit of the program that fetches") as ended:
        keep_json(s.tmp / "manifest.json", {"day": s.day})
        s.inputs()
    assert ended.value.code == 8 and not s.evening.exists()
    keep_json(s.tmp / "manifest.json", {"day": s.day, program.tables.LACKING: lacking})
    asked = []
    monkeypatch.setattr(program.evening, "day_of", lambda *a, was=program.evening.day_of: asked.append(a[-1]) or was(*a))
    s.inputs()
    said = program.read_json(s.evening / "manifest.json")
    with np.load(s.evening / "inputs.npz") as stored:
        assert sorted(stored["symbols"][stored["universe"]]) == sorted(set(there) - set(there[3:8])) and asked == [[there[8]]]
    assert said["states that are not known"]["of the day"] == who and said[program.tables.LACKING] == {name: who[name] for name in ("industry", "shares")}


@pytest.mark.parametrize(("text", "why"), [(None, "is not there"), ("**状态：____**（登记于 ____）\n{digest}", "says ____, and must say"), ("{digest}", "says nothing of its status"), ("**状态：REGISTERED**\n**状态：ENDED**\n{digest}", "says REGISTERED, ENDED"),
                                         ("**状态：REGISTERED**\n" + "0" * 64, "does not name the model")])
def test_without_the_registration_of_the_lists_there_are_inputs_and_no_score(after, monkeypatch, text, why):
    """Point (11) of the fourth supplement; a rehearsal scores nothing and goes on."""
    s, asked = after, []
    monkeypatch.setattr(program, "committed", lambda *paths: asked.append(paths))
    s.list_doc.unlink() if text is None else s.list_doc.write_text(text.replace("{digest}", hash_file(s.tmp / "kept/manifest.json")), encoding="utf-8")
    s.prepare(s.day, s.more)
    s.inputs()
    monkeypatch.setattr(program.evening.Kept, "load", lambda *a: pytest.fail("the model was opened"))
    for command in (["ask"], ["score", "--out", str(s.tmp / "scored"), "--device", "cpu"], ["list", "--device", "cpu"]):
        with pytest.raises(SystemExit, match=why) as ended:
            program.main([*command, "--model", str(s.tmp / "kept"), "--inputs", str(s.evening), "--book", str(s.book)])
        assert ended.value.code == 8
    assert _tries(s)[-3:] == [("ask", "REFUSED"), ("score", "REFUSED"), ("list", "REFUSED")] and not (s.book / "lists").exists() and not asked
    monkeypatch.setattr(program, "answer", lambda *a: program.rules.Answer((), (), ()))
    program.main(["ask", "--inputs", str(s.evening), "--rehearse"])
    assert asked == [(program.DECISION, program.MODEL, program.REFERENCE, program.DOC)]


@pytest.mark.parametrize("what", ["states that are not known", program.tables.LACKING, "universe_before", "may_stay"])
def test_inputs_of_another_version_of_the_program_are_refused_by_name(list_of, what):
    s = list_of
    said = program.read_json(s.out / "manifest.json")
    if what in said:
        del said[what]
        keep_json(s.out / "manifest.json", said)
    else:
        with np.load(s.out / "inputs.npz") as stored:
            np.savez(s.out / "inputs.npz", **{name: x for name, x in dict(stored).items() if name != what})
        _say(s, files={**said["files"], "inputs.npz": hash_file(s.out / "inputs.npz")})
    with pytest.raises(SystemExit, match=f"made by another version of this program, they lack {what}: make them again") as ended:
        s.list()
    assert ended.value.code == 8 and _tries(s) == [("list", "REFUSED")]


def test_a_word_that_nobody_knows_stops_the_inputs_before_anything_is_computed(after):
    s, more = after, json.loads(json.dumps(after.more))
    _panel(s, more, lambda f: f.assign(suspension_status=f["suspension_status"].mask(f["trade_date"].eq(pd.Timestamp(s.day)), "HALTED")))
    s.prepare(s.day, more)
    with pytest.raises(SystemExit, match="another suspension_status than TRUE, FALSE, UNKNOWN, as 'HALTED'") as ended:
        s.inputs()
    assert ended.value.code == 8 and not s.evening.exists() and _tries(s) == [("inputs", "REFUSED")]


def test_an_evening_of_which_no_state_is_known_is_refused_before_anything_is_computed(after):
    """30 December 2026: the exchanges' registers were not there, and every stock's risk warning was unknown."""
    s, more = after, json.loads(json.dumps(after.more))
    _panel(s, more, lambda f: f.assign(st_status=f["st_status"].mask(f["trade_date"].eq(pd.Timestamp(s.day)), "UNKNOWN"), buy_excluded=f["buy_excluded"] | f["trade_date"].eq(pd.Timestamp(s.day))))
    s.prepare(s.day, more)
    with pytest.raises(SystemExit) as ended:
        s.inputs()
    assert ended.value.code == 4 and "of not one stock the tables hold" in str(ended.value) and not s.evening.exists()
    assert "of not one stock" in program.lists.Book(s.book).tries(pd.Timestamp(s.day))[-1]["metrics"]["why"]


def test_a_whole_run_for_a_day_after_the_study(after, capsys):
    """A source that is behind, missing sessions, ex-days of all four kinds and readings that are some days old: each has its place in the manifest, and from there in the answer."""
    s, more, days, names = after, json.loads(json.dumps(after.more)), after.days, later.NAMES
    _panel(s, more, lambda f: f.assign(adjust_factor=f["adjust_factor"].where(~(f["symbol"].eq(names[1]) & (f["trade_date"] >= days[16])), 1.25), ca_basis=f["ca_basis"].where(~(f["symbol"].eq(names[1]) & (f["trade_date"] == days[16])), "corporate_action"),
                                       buy_excluded=f["symbol"].eq(names[2])))
    factors = pd.read_parquet(more["adjust_factors"]["files"][0]["path"])
    pd.concat([factors, factors.tail(1).assign(symbol=names[1], effective_date=days[16], available_at=str(days[16].date()), hfq_factor=1.25)]).to_parquet(s.tmp / "factors.parquet", index=False)
    more["adjust_factors"]["files"] = [{"path": str(s.tmp / "factors.parquet"), "sha256": hash_file(s.tmp / "factors.parquet")}]
    more["ex_days"].update(hybrid_cut.ex_days(s.tmp / "ex.parquet", [(names[1], days[16], "stand-in", 1.25), (names[2], days[20], "unresolved"), (names[3], days[19], "known since")]))
    more["margin"].update({"fetched up to": hybrid_cut.at(days[19] + pd.Timedelta(hours=8)), "checked whole": hybrid_cut.at(days[18] + pd.Timedelta(hours=8))})
    more["unusual"]["missing sessions"] = [str(days[17].date())]
    more["shares"]["still different"] = [later.SHARES]
    more["adjust_factors"]["size disputed"] = [{"symbol": names[1], "ex_date": str(days[16].date()), "vendor": 1.25, "exchange": 1.24}]
    more["shares"]["fetched up to"] = hybrid_cut.at(days[15] + pd.Timedelta(hours=22))
    s.prepare(s.day, more)
    s.inputs()
    said, panel = program.read_json(s.evening / "manifest.json"), more["panel"]["files"][0]["sha256"]
    assert said["sources that were behind"] == {"margin": str(days[17].date())}                            # read before 09:00 of the twentieth: the numbers of the nineteenth were not out
    assert said["missing sessions"] == [["unusual", str(days[17].date())]]
    assert said["ex-days"] == {"stand-in": [f"{names[1]} ({days[16].date()})"], "unresolved": [f"{names[2]} ({days[20].date()})"]}
    assert said["tables last read whole"] == {"shares": str(days[15].date()), "industry": s.day, "margin": str(days[18].date())}
    assert said["read completely up to, China time"] == {name: str(pd.Timestamp(one["fetched up to"][:19])) for name, one in more.items()}
    assert said["newest session of the later tables"] == s.day == said["day"]
    assert said["share numbers that still differ"] == [later.SHARES] and said["sizes of ex-days that are disputed"] == [[names[1], str(days[16].date()), 1.25, 1.24]]
    assert panel in said["inputs"].values() and hash_file(program.DAILY) in said["inputs"].values() and said["parts"]["library"]["inputs"]["raw"] == "library" and panel in said["parts"]["library"]["inputs"].values()
    assert program.OURS not in {p.name for p in s.evening.iterdir()}
    assert said["states that are not known"] == {"of the day": {"bar": [], "risk warning": [], "price limit": [], "industry": [], "shares": []}, "listed": 6, "before": [], "by session": {}, "few warned": [], "filled": [], "without a listing day": []}
    capsys.readouterr()
    with pytest.raises(SystemExit) as ended:                                     # one stock of ninety is more than 1%
        program.main(["ask", "--inputs", str(s.evening), "--rehearse", "--say", str(s.tmp / "say.json")])
    assert ended.value.code == 3
    told = " ".join(x["zh"] for part in ("against", "marks", "told") for x in program.read_json(s.tmp / "say.json")[part])
    assert f"龙虎榜缺 {days[17].date()}" in told and f"{names[1]} ({days[16].date()})" in told and f"{names[2]} ({days[20].date()})" in told and "其中可打分的 0 只，占 0.00%（上限 5%），照用股本表的数。相差多少：600002.SH (9.09%)。" in told and "1.25 / 1.24" in told and f"融资融券只取到 {days[17].date()}" in told, told


def test_an_ex_day_of_the_fourth_kind_and_a_day_before_the_newest(after):
    s, days, names = after, after.days, later.NAMES
    more = json.loads(json.dumps(s.more))
    _panel(s, more, lambda f: f.assign(adjust_factor=f["adjust_factor"].where(~(f["symbol"].eq(names[1]) & (f["trade_date"] >= days[16])), 1.25), ca_basis=f["ca_basis"].where(~(f["symbol"].eq(names[1]) & (f["trade_date"] == days[16])), "corporate_action")))
    factors = pd.read_parquet(more["adjust_factors"]["files"][0]["path"])
    pd.concat([factors, factors.tail(1).assign(symbol=names[1], effective_date=days[16], available_at=str(days[16].date()), hfq_factor=1.25)]).to_parquet(s.tmp / "factors.parquet", index=False)
    more["adjust_factors"]["files"] = [{"path": str(s.tmp / "factors.parquet"), "sha256": hash_file(s.tmp / "factors.parquet")}]
    more["ex_days"].update(hybrid_cut.ex_days(s.tmp / "ex.parquet", [(names[1], days[16], "stand-in after the fifth session", 1.25)]))
    s.prepare(days[19], more)
    s.inputs(days[19])
    said = program.read_json(s.evening / "manifest.json")
    assert said["ex-days"] == {"stand-in after the fifth session": [f"{names[1]} ({days[16].date()})"]} and said["day"] == str(days[19].date()) and said["newest session of the later tables"] == s.day


def test_the_parts_must_come_from_the_tables_in_hand(after, monkeypatch):
    """The reviewer's: the later tables are replaced by newer ones while the builders run, and the parts are of two states."""
    s = after
    work = s.prepare(s.day, s.more)
    panel = program.read_json(work / "library.json")
    keep_json(work / "library.json", {**panel, "inputs": {**panel["inputs"], "raw": "other"}})
    monkeypatch.setattr(program, "may_be_taken_over", lambda *a: True)
    with pytest.raises(SystemExit, match="made from other files than the tables in hand.*: library;") as ended:
        s.inputs()
    assert ended.value.code == 4 and not s.evening.exists() and _tries(s) == [("inputs", "REFUSED")]


def test_a_registered_file_must_be_the_one_that_the_model_was_fitted_from(after):
    s = after
    s.prepare(s.day, s.more)
    program.runner.features()["raw"].write_text("another")
    with pytest.raises(SystemExit, match=r"not those that the model of the study was fitted from: \['raw'\]") as ended:
        s.inputs()
    assert ended.value.code == 8 and not s.evening.exists() and _tries(s) == [("inputs", "REFUSED")]


@pytest.mark.parametrize(("code", "ends"), [(4, 4), (8, 8)])
def test_a_builder_that_refuses_gives_its_code_on(after, monkeypatch, code, ends):
    s = after
    s.prepare(s.day, s.more)
    monkeypatch.setattr(program, "may_be_taken_over", lambda *a: False)
    monkeypatch.setattr(program, "told_by", lambda command: (code, "REFUSED: why"))
    with pytest.raises(SystemExit, match=f"the builder of library ended with {code}: REFUSED: why") as ended:
        s.inputs()
    assert ended.value.code == ends and _tries(s) == [("inputs", "REFUSED")]


@pytest.mark.parametrize(("what", "code", "last"), [("print('x'); print('a\\nb', file=sys.stderr); raise ValueError('the panel enters another')", 1, "ValueError: the panel enters another"), ("sys.exit('REFUSED: one')", 1, "REFUSED: one"), ("print('why', file=sys.stderr); print(file=sys.stderr)", 0, "why"),
                                                   ("sys.exit(4)", 4, ""), ("sys.stderr.write('no end'); sys.stderr.flush(); os.kill(os.getpid(), 9)", -9, "no end")])
def test_the_last_line_of_a_builder_is_known_and_all_of_it_goes_on(capsys, what, code, last):
    assert program.told_by([sys.executable, "-c", f"import os, sys; {what}"]) == (code, last)
    said = capsys.readouterr().err
    assert said.strip().endswith(last) and ("a\nb\n" in said) == ("nb" in what)


def test_nobody_waits_for_what_a_builder_has_left_behind():
    """A process of its own that still holds the error output, as those of a pool do when the builder was killed."""
    started = time.monotonic()
    left = "import subprocess, sys; one = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(25)']); print(one.pid, file=sys.stderr)"
    code, pid = program.told_by([sys.executable, "-c", left])
    assert code == 0 and time.monotonic() - started < 15
    os.kill(int(pid), 9)


@pytest.mark.parametrize(("how", "ends"), [("os.kill(os.getpid(), 9)", 137), ("os.kill(os.getpid(), 15)", 143), ("sys.exit(137)", 137)])
def test_a_builder_that_a_signal_ended_gives_its_end_on(after, monkeypatch, capsys, how, ends):
    """Point (10) of the fourth supplement: the command repeats only such an end. The third is a builder of which a process of its own was killed."""
    s, was = after, program.told_by
    s.prepare(s.day, s.more)
    monkeypatch.setattr(program, "may_be_taken_over", lambda *a: False)
    monkeypatch.setattr(program, "told_by", lambda command: was([sys.executable, "-c", f"import os, sys; print('at work', file=sys.stderr, flush=True); {how}"]))
    with pytest.raises(SystemExit) as ended:
        s.inputs()
    assert ended.value.code == ends and not s.evening.exists() and _tries(s) == [] and f"the builder of library was ended by signal {ends - 128}: at work" in capsys.readouterr().err


def _ends_itself(n):
    return n if n != 3 else os.kill(os.getpid(), 9)


def test_a_process_of_the_pool_that_is_killed_ends_the_builder_and_nobody_waits():
    """``multiprocessing.Pool`` starts another one in its place and waits for ever for the work that is lost."""
    pool = program.Pool(2)
    with pytest.raises(SystemExit) as ended:
        list(pool.imap_unordered(_ends_itself, range(9)))
    pool.terminate()
    pool.join()
    assert ended.value.code == 137
    whole = program.Pool(2)
    assert sorted(whole.imap_unordered(_ends_itself, [0, 1, 2, 4])) == [0, 1, 2, 4]
    whole.terminate()
    whole.join()


def test_a_git_that_was_killed_says_nothing_of_a_file(monkeypatch):
    monkeypatch.setattr(program.subprocess, "run", lambda *a, **k: program.SimpleNamespace(returncode=-9, stdout=b""))
    with pytest.raises(SystemExit) as ended:
        program.committed(program.REFERENCE)
    assert ended.value.code == 137


def test_a_builder_that_fails_says_why_in_the_last_line(after, monkeypatch):
    s = after
    s.prepare(s.day, s.more)
    monkeypatch.setattr(program, "may_be_taken_over", lambda *a: False)
    monkeypatch.setattr(program, "told_by", lambda command: (1, "ValueError: the panel enters another dividend than the table has"))
    with pytest.raises(RuntimeError, match="^the builder of library ended with 1: ValueError: the panel enters another dividend than the table has$"):
        s.inputs()
    assert not s.evening.exists()


@pytest.mark.parametrize("what", ["nobody has named it", "another one", "none at all", "another year", "its year is not stored"])
def test_an_evening_after_the_study_takes_only_the_model_that_is_named(after, what):
    s, said = after, program.read_json(program.MODEL)
    s.prepare(s.day, s.more)
    keep_json(program.MODEL, {**said, **{"nobody has named it": {"sha256 of its manifest.json": None}, "another one": {"sha256 of its manifest.json": "0" * 64}, "none at all": {}, "its year is not stored": {program.BY_RULE: None}, "another year": {"test year": 2020}}[what]})
    with pytest.raises(SystemExit, match={"nobody has named it": "nobody has named the model", "another year": "the test year 2019, not of 2020", "its year is not stored": "before the first evening the scores of 2019 by the rule are stored"}.get(what, "must be the kept model whose manifest")) as ended:
        program.main(["inputs", "--day", s.day, "--study", str(s.study), "--first", str(s.first), "--year", "2019", "--more", str(s.tmp / "more.json"), "--book", str(s.book), "--out", str(s.evening)]) if what == "none at all" else s.inputs()
    assert ended.value.code == 8 and _tries(s) == [("inputs", "REFUSED")]
    if what != "none at all":
        for command in (["score", "--out", str(s.tmp / "scored")], ["list"]):
            with pytest.raises(SystemExit) as ended:
                program.main([*command, "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cpu"])
            assert ended.value.code == 8
        assert not (s.book / "lists").exists() and not (s.tmp / "scored").exists()


def test_the_file_of_the_model_has_its_form():
    said = json.loads((program.REPO / "configs/hybrid_evening_model.json").read_text(encoding="utf-8"))
    assert list(said) == ["what", "used for", "test year", "sha256 of its manifest.json", program.BY_RULE] and said["test year"] == 2025 and said["used for"] == "lists shown before ALPHA_F37 is registered"
    for digest in (said["sha256 of its manifest.json"], said[program.BY_RULE]):
        assert digest is None or len(digest) == 64 and set(digest) <= set("0123456789abcdef")


def _a_card(patch, name, opened=lambda: None):
    """The side process answers with this name, and the main process opens a card that is the processor; told is the order of both and of the first use."""
    told = []
    real = program.runner.machine
    patch.setattr(program.runner, "machine", lambda device: told.append("asked") or {**real("cpu"), "device": device, "card": name})
    patch.setattr(program.cards, "opened", lambda device: (told.append("opened"), opened())[0])
    patch.setattr(program.cards, "room", lambda always=False: None)
    patch.setattr(program.cards.time, "sleep", lambda seconds: None)
    return told


def _shut():
    raise program.cards.NoCard("CUDA driver initialization failed")


@pytest.mark.parametrize("what", ["no name", "shut for this process"])
def test_nothing_is_kept_when_the_card_cannot_be_opened(study, monkeypatch, what):
    """Neither a manifest without the card's name nor one that was fitted after half an hour for nothing."""
    s = study
    monkeypatch.setattr(program.evening, "fit", lambda *a: pytest.fail("fitted"))
    told = _a_card(monkeypatch, *((None,) if what == "no name" else ("a card", _shut)))
    with pytest.raises(SystemExit, match="the card could not be opened") as ended:
        program.main(["keep", "--study", str(s.study), "--first", str(s.first), "--calibration", str(s.calibration), "--year", "2019", "--out", str(s.tmp / "kept"), "--device", "cuda"])
    assert ended.value.code == 4 and not (s.tmp / "kept").exists() and told == (["asked"] * 5 if what == "no name" else ["asked", "opened"])


def test_the_card_is_open_before_the_years_are_read_and_its_name_is_in_the_manifest(study, monkeypatch):
    s, fit, load, again = study, program.evening.fit, program.evening.Kept.load, program.evening.scores_of_year
    told = _a_card(monkeypatch, "a card")
    on = lambda a: ["cpu" if x == "cuda" else x for x in a]  # noqa: E731
    monkeypatch.setattr(program.evening, "fit", lambda *a: told.append("fitted") or fit(*on(a)))
    monkeypatch.setattr(program.evening.Kept, "load", lambda *a: load(*on(a)))
    monkeypatch.setattr(program.evening, "scores_of_year", lambda *a: again(*on(a)))
    program.main(["keep", "--study", str(s.study), "--first", str(s.first), "--calibration", str(s.calibration), "--year", "2019", "--out", str(s.tmp / "kept"), "--device", "cuda"])
    said = program.read_json(s.tmp / "kept/manifest.json")
    assert told == ["asked", "opened", "fitted"] and (said["card"], said["device"]) == ("a card", "cuda")


def test_a_card_that_is_full_while_it_computes_is_a_refusal_for_now(list_of, monkeypatch):
    """Nothing is written before the card has done its part: no file, no line that it was scored; an hour later the list is made."""
    s, say = list_of, list_of.tmp / "say.json"
    command = lambda *more: program.main([*more, "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cpu"])  # noqa: E731
    with monkeypatch.context() as patch:
        patch.setattr(program.evening, "score", lambda *a: (_ for _ in ()).throw(program.torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.10 GiB.")))
        with pytest.raises(SystemExit, match="in use by another program, nothing was kept") as ended:
            command("list", "--say", str(say))
        assert ended.value.code == 4 and program.read_json(say)["against"] == [program.cards.InUse("").pair]
        with pytest.raises(SystemExit, match="in use by another program") as ended:
            command("score", "--out", str(s.tmp / "scored"))
        assert ended.value.code == 4 and not (s.tmp / "scored").exists()
    assert [verdict for _, verdict in _tries(s) if verdict != "MAY BE SCORED"] == ["REFUSED"] * 2 and program.lists.Book(s.book).entries() == [] and not any((s.book / "lists").glob("2*"))
    s.list()
    assert [e["verdict"] for e in program.lists.Book(s.book).entries()] == ["LIST"]


def test_a_card_that_reports_an_error_while_it_computes_is_a_refusal_for_now(list_of, monkeypatch):
    """The same inputs are taken again, also when the program was killed after it had been let score: what it left behind counts for nothing."""
    s, real = list_of, program.evening.Kept.load
    with monkeypatch.context() as patch:
        _a_card(patch, "a card")
        keep_json(s.tmp / "kept/manifest.json", {**program.read_json(s.tmp / "kept/manifest.json"), "device": "cuda", "card": "a card", "driver": program.machine("cuda")["driver"]})
        keep_json(program.MODEL, {"test year": 2019, "sha256 of its manifest.json": hash_file(s.tmp / "kept/manifest.json"), program.BY_RULE: "0" * 64})
        s.registers()
        command = lambda *more: program.main([*more, "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cuda"])  # noqa: E731
        patch.setattr(program.evening.Kept, "load", lambda folder, device: (_ for _ in ()).throw(RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR")))
        with pytest.raises(SystemExit, match="the card stopped while it computed, nothing was kept") as ended:
            command("list")
        assert ended.value.code == 4 and _tries(s) == [("list", "MAY BE SCORED"), ("list", "REFUSED")]
        patch.setattr(program.evening.Kept, "load", lambda folder, device: (_ for _ in ()).throw(KeyboardInterrupt()))
        for what in (("list",), ("score", "--out", str(s.tmp / "scored"))):
            with pytest.raises(KeyboardInterrupt):
                command(*what)
        for folder in (s.book / "lists" / f".{s.day}.unfinished", s.tmp / ".scored.unfinished", s.book / ".again.unfinished"):                # as a process leaves them that is killed
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "scores.parquet").write_text("half")
        for lock in (s.tmp / ".scored.lock", s.book / ".book.lock"):
            lock.touch()
        patch.setattr(program.evening.Kept, "load", lambda folder, device: real(folder, "cpu"))
        patch.setattr(program.evening, "score", lambda kept, day, device, was=program.evening.score: was(kept, day, "cpu"))
        command("score", "--out", str(s.tmp / "scored"))
        command("list")
    assert [e["verdict"] for e in program.lists.Book(s.book).entries()] == ["LIST"] and [v for _, v in _tries(s)].count("SCORED") == 1


@pytest.mark.parametrize("what", ["no name", "shut for this process"])
def test_an_evening_whose_card_cannot_be_opened_may_be_tried_again(list_of, monkeypatch, what):
    """It is not another machine: the program ends with 4, writes the try down, and the next run makes the list."""
    s, say = list_of, list_of.tmp / "say.json"
    with monkeypatch.context() as patch:
        _a_card(patch, *((None,) if what == "no name" else ("a card", _shut)))
        with pytest.raises(SystemExit, match="the card could not be opened") as ended:
            program.main(["list", "--model", str(s.tmp / "kept"), "--inputs", str(s.out), "--book", str(s.book), "--device", "cuda", "--say", str(say)])
    (why,) = program.read_json(say)["against"]
    assert ended.value.code == 4 and "another machine" not in why["en"] and why["zh"].startswith("显卡现在打不开") and _tries(s) == [("list", "REFUSED")] and program.lists.Book(s.book).entries() == []
    s.list()
    assert [e["verdict"] for e in program.lists.Book(s.book).entries()] == ["LIST"]


@pytest.mark.parametrize("what", ["driver", "card", "versions"])
def test_another_machine_than_that_of_the_model_scores_nothing(list_of, monkeypatch, what):
    s, real = list_of, program.machine
    monkeypatch.setattr(program, "machine", lambda device: {**real(device), what: "another"})
    with pytest.raises(SystemExit, match=f"kept on another machine: .*{what}.*every earlier list computed again.*There is no switch") as ended:
        s.list()
    assert ended.value.code == 8 and _tries(s) == [("list", "REFUSED")]


def test_every_refusal_of_an_evening_is_a_line_with_what_it_was_asked_of(list_of, monkeypatch):
    """Those that the review found without one: other inputs after a score, a file that was changed, other reference figures, inputs of tomorrow, a clock that goes back."""
    s, n = list_of, 0

    def refused(match, *command):
        nonlocal n
        with pytest.raises(SystemExit, match=match) as ended:
            program.main([*(command or ["ask"]), "--inputs", str(s.out), "--book", str(s.book)])
        n += 1
        last = program.lists.Book(s.book).tries(pd.Timestamp(s.day))[-1]
        assert ended.value.code == 8 and last["verdict"] == "REFUSED" and last["metrics"]["why"] in str(ended.value) and last["metrics"]["inputs"] == hash_file(s.out / "inputs.npz") and last["window"]["China time"].endswith("+08:00")

    with monkeypatch.context() as patch:
        patch.setattr(program, "REFERENCE", s.tmp / "the committed one")
        refused("goes by .*the committed one and by no other figures")
    made = program.read_json(s.out / "manifest.json")["made at"]
    _say(s, **{"made at": f"{s.day}T14:31:00+00:00"})
    refused("made at .* 22:31 in China, which is later than now")
    _say(s, **{"made at": made})
    with np.load(s.out / "inputs.npz") as stored:
        day = dict(stored)
    was = (s.out / "inputs.npz").read_bytes()
    np.savez(s.out / "inputs.npz", **day | {"beta": day["beta"] * 2})
    refused("is not the file its manifest names")
    (s.out / "inputs.npz").write_bytes(was)
    s.list()
    _inputs(s, beta=day["beta"] * 1.01)
    refused("has been scored with other inputs")
    (s.out / "inputs.npz").write_bytes(was)
    _say(s, files={**program.read_json(s.out / "manifest.json")["files"], "inputs.npz": hash_file(s.out / "inputs.npz")})
    s.doc.write_text(s.doc.read_text(encoding="utf-8").replace("（1）一", "（1）另一条"), encoding="utf-8")
    refused("the text of these rules is not that of the newest line of this book that names them: .*给某一个晚上打分的四条规则")
    with monkeypatch.context() as patch:
        patch.setattr(program, "now", lambda: pd.Timestamp(f"{s.day} 22:29", tz="Asia/Shanghai"))
        refused("the clock is wrong")
    assert len([v for _, v in _tries(s) if v == "REFUSED"]) == n == 6


def test_the_lists_of_evenings_after_the_study_lie_in_one_book(list_of):
    """In a second one the same evening could have a second list."""
    s, other = list_of, list_of.tmp / "another"
    for command in (["ask"], ["score", "--model", str(s.tmp / "kept"), "--out", str(s.tmp / "scored"), "--device", "cpu"], ["list", "--model", str(s.tmp / "kept"), "--device", "cpu"], ["late", "--more", "x"]):
        with pytest.raises(SystemExit, match="lie in .*paper/hybrid_evening and in no other folder") as ended:
            program.main([*command, "--inputs", str(s.out), "--book", str(other)])
        assert ended.value.code == 8 and not [p for p in other.glob("*") if p.name != ".book.lock" and not p.name.startswith(".")]


def test_what_binds_is_what_was_committed(tmp_path, monkeypatch):
    def git(*command):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *command], check=True, capture_output=True)

    one = tmp_path / "configs/one.json"
    keep_json(one, {"a": 1})
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(program, "REPO", tmp_path)
    program.committed(one)
    keep_json(tmp_path / "configs/two.json", {"a": 1})
    for path in (tmp_path / "configs/two.json", tmp_path.parent / "outside.json"):
        with pytest.raises(program.evening.Refused, match="is not as it was committed"):
            keep_json(path, {"a": 1})
            program.committed(path)
    keep_json(one, {"a": 2})
    with pytest.raises(program.evening.Refused, match="one.json is not as it was committed"):
        program.committed(one)


def test_a_builder_writes_into_no_folder_that_this_program_did_not_make(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "raw_tables", lambda *a: None)
    (tmp_path / "somebody's").mkdir()
    with pytest.raises(SystemExit, match="this program has not made it"):
        program.main(["part", "--name", "library", "--day", "2025-08-29", "--out", str(tmp_path / "somebody's")])
    assert not list((tmp_path / "somebody's").iterdir())
    program.work_folder(tmp_path / "ours")
    program.work_folder(tmp_path / "ours")


@pytest.mark.parametrize("oldest", ["reports", "readings", "rests"])
def test_the_oldest_of_the_three_tables_of_the_company_reports_counts(list_of, monkeypatch, oldest):
    s, seen = list_of, []
    monkeypatch.setattr(program, "may_lack", lambda figures, late, when: seen.append(late) or {"reports": 0.0})
    behind = {name: str((pd.Timestamp(s.day) - pd.Timedelta(days=20 if name == oldest else 5)).date()) for name in ("reports", "readings", "rests")}
    _say(s, **{"sources that were behind": behind})
    program.main(["ask", "--inputs", str(s.out), "--book", str(s.book)])
    assert seen and seen[-1]["reports"] == pd.Timestamp(behind[oldest])


def test_the_fixed_words_stand_on_every_list_as_the_rule_has_them():
    """Point (9) of the fourth supplement, word for word in Chinese; the age once, and only when it is true."""
    rule, days = program.DOC.read_text(encoding="utf-8"), pd.bdate_range("2019-01-01", "2027-12-31")
    about = {"year": 2025, "last session of the training": "2024-12-04", "longest way from the training in the study, sessions": 262}
    own = program.notes(about, pd.Timestamp("2027-01-07"), days, None)
    assert program.AGE.zh in rule and program.CONTRIBUTIONS.zh in rule and [one.zh for one in own].count(program.AGE.zh) == 1 and own[0] == program.CONTRIBUTIONS
    assert program.AGE.en == "This model has learned only from data up to 4 December 2024. The day of this list is further from that date than the longest gap the study tested (about one year)."
    assert program.CONTRIBUTIONS.en == ("A contribution only shows, as arithmetic, which inputs the score comes from. It is not a reason why a stock rises or falls. The four methods are calculated separately, "
                                        "and their contributions cannot be added together.")
    assert own[1:3] == [program.AGE, program.ROUNDING] and program.ROUNDING not in program.notes({**about, "year": 2026}, pd.Timestamp("2027-01-07"), days, None)
    assert program.ROUNDING.zh == "研究时，模型的三项输入在一部分股票上受到计算机微小计算误差的影响；这里已经去掉。按 2025 年 1 至 8 月逐日比较，得分最高的 250 只平均有 4 至 5 只与研究时不同，最多 15 只。"
    assert program.ROUNDING.en == ("In the study, tiny calculation errors made by the computer affected three of the model's inputs for some of the stocks; they are removed here. Compared day by day from January to August 2025, "
                                   "4 to 5 of the 250 highest-scoring stocks differ from the study on average, and at most 15.")
    assert program.ROUNDING.zh in rule or "**四条规则的补充（五）**" not in rule                                  # as soon as it is published
    assert not any("交易日；研究里" in one.zh or "不是交易建议" in one.zh for one in own)
    assert program.AGE not in program.notes(about, pd.Timestamp("2025-08-29"), days, None)
    with pytest.raises(program.evening.Refused, match="speaks of 2024-12-04, and this model has learned up to 2023-12-04"):
        program.notes({**about, "last session of the training": "2023-12-04"}, pd.Timestamp("2027-01-07"), days, None)
