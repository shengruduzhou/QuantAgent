"""The commands of scripts/hybrid_evening.py on made-up tables: each builder gives the day that its table has, and the four commands hold together."""
from __future__ import annotations

import shutil
import sys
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
from tests.research import hybrid_world as world  # noqa: E402
from tests.test_label_end_dates import register_inputs  # noqa: E402
from tests.research.test_alpha_c37_runner import built, small  # noqa: E402, F401

company_world, measure_files, measure_world, measures_built = companies.world, measures.files, measures.world, measures.built
keep_json, hash_file = program.first.keep_json, program.hash_file
NOBODY = {"decision": None}


# -- the builders ----------------------------------------------------------------------------------------

def test_the_library_of_a_day_is_that_of_the_stored_files(ready, tmp_path):  # noqa: F811
    day = pd.Timestamp("2025-03-31")
    found = program.library_part(ready / "u0", day, tmp_path)
    assert list(found) == ["symbol", "trade_date", *(n for some in program.cuts.FACTORS.values() for n in some)] and len(found) == 14 and list(tmp_path.iterdir()) == []
    for file, names in program.cuts.FACTORS.items():
        stored = pd.read_parquet(ready / program.cuts.PANEL / f"{file}.parquet", columns=["symbol", *names], filters=[("trade_date", "==", day)]).set_index("symbol")
        pd.testing.assert_frame_equal(found.set_index("symbol")[names], stored.loc[found["symbol"]], check_exact=True)


def test_bars_that_go_on_in_another_file_give_the_same_library(ready, tmp_path):  # noqa: F811
    day, name = pd.Timestamp("2025-03-31"), program.cuts.gold.INPUT_FILES["panel"]
    whole = pd.read_parquet(ready / "u0" / name)
    shutil.copytree(ready / "u0", tmp_path / "u0")
    (tmp_path / "work").mkdir()
    whole[whole["trade_date"] <= "2025-01-31"].to_parquet(tmp_path / "u0" / name, index=False)
    whole[whole["trade_date"] > "2025-01-31"].to_parquet(tmp_path / "later.parquet", index=False)
    found = program.library_part(tmp_path / "u0", day, tmp_path / "work", [tmp_path / "later.parquet"])
    (tmp_path / "again").mkdir()
    pd.testing.assert_frame_equal(found, program.library_part(ready / "u0", day, tmp_path / "again"), check_exact=True)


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
    raw = SimpleNamespace(data=None, rest=lambda name: [], shares=lambda d: shares[shares["available_at"] <= d + program.cuts.DECISION], membership=member, listed=listed, sessions=companies.CALENDAR,
                          panel=lambda a, b, columns: panel.loc[panel["trade_date"].between(a, b), columns])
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
    monkeypatch.setattr(program, "WORKERS", 1)
    raw = evening.Raw(at.data, at.data, at.data / program.published.CALENDAR, NOBODY)
    found = program.published_part(raw, pd.Timestamp(day)).set_index("symbol")
    column = measures.SESSIONS[measures.FIRST:].get_loc(day)
    for name, x in items.items():
        np.testing.assert_array_equal(found[name], x[p.symbols.get_indexer(found.index), column], err_msg=name)


# -- the commands ----------------------------------------------------------------------------------------------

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
    keep_json(study / "pins.json", {"files": {f"store/{p.name}": hash_file(p) for p in (first_round / "store").iterdir()}})
    keep_json(study / "made_from.json", {"inputs": {"calibration": hash_file(calibration)}, "code": {name: hash_file(program.REPO / name) for name in program.runner.FITTED_BY}, "versions": {"numpy": "1"}})
    monkeypatch.setattr(program.runner.calibration, "read", lambda said, items: vars(program.runner.Study)["chosen"])
    return SimpleNamespace(study=study, first=first_round, calibration=calibration, tmp=tmp_path)


def _keep(s, out, *more):
    program.main(["keep", *more, "--study", str(s.study), "--first", str(s.first), "--calibration", str(s.calibration), "--year", "2019", "--out", str(out), "--device", "cpu"])


def test_from_the_study_to_the_scores_of_a_day(study, monkeypatch, capsys):
    s, read = study, program.read_json
    store, whole = model.Plain(s.first / "store", s.study / "store"), world.sources(model.Plain(s.first / "store", s.study / "store"))
    kept, out, scored = s.tmp / "kept", s.tmp / "day", s.tmp / "scored"
    _keep(s, kept)
    said = read(kept / "manifest.json")
    for what in ("what was read back against the study", "the fit itself against the study", "what was read back against the fit itself"):
        assert {name: one["different"] for name, one in said[what].items()} == dict.fromkeys(["main", *(f"main_{x}" for x in model.LEARNERS)], 0)
    assert set(said["files"]) == {"ridge.npz", "trees.txt", "small.npz", "gru.npz", "columns.json"} and said["year"] == 2019 and said["code of the study"] and said["device"] == "cpu"
    with pytest.raises(SystemExit, match="refusing to write"):
        _keep(s, kept)

    at = store.windows[2019].test[0] + 60
    day = store.sessions[at]
    work = s.tmp / "day.unfinished"
    work.mkdir()
    table, first_ = world.tables(store, at), int(store.sessions.searchsorted(program.TRAINING_FROM))
    world.values(store, at, work / "library.parquet")
    for name, group in (("company", program.inputs.COMPANY), ("published", program.inputs.PUBLISHED)):
        x = pd.DataFrame({"symbol": store.symbols, **{n: v[:, -1] for n, v in table.values[group].items()}, **({program.QUARTER: table.quarter[:, -1]} if name == "company" else {})})
        x.to_parquet(work / f"{name}.parquet", index=False)
    for name in program.PARTS:
        keep_json(work / f"{name}.json", {"day": str(day.date()), "sha256": hash_file(work / f"{name}.parquet")})
    raw = s.tmp / "a raw file"
    raw.write_text("x")
    for module, name, value in ((program.runner, "features", lambda proofs=True: {"raw": raw}), (program.evening, "fields_on", lambda raw, d: world.fields(store, at)),
                                (program.runner, "sources", lambda: whole), (program.runner.files, "sources_until", lambda of, d: world.known(of, d)),
                                (program, "published_values", lambda *a: evening.unlike(np.zeros((1, 1)), np.zeros((1, 1)), ["x"]))):
        monkeypatch.setattr(module, name, value)
    assert first_ < at
    program.main(["inputs", "--day", str(day.date()), "--model", str(kept), "--out", str(out)])
    assert not work.exists() and read(out / "manifest.json")["inputs"] == {"raw": hash_file(raw)}
    capsys.readouterr()
    program.main(["compare", "--inputs", str(out), "--study", str(s.study), "--first", str(s.first)])
    compared = read(out / "compared.json")
    assert {name: one["different"] for name, one in compared["found"].items()} == dict.fromkeys(compared["found"], 0) and compared["raw files that are others than the study's"] == ["raw"]
    assert "columns of 甲 to 丁 and flags: 0 of" in capsys.readouterr().out
    program.main(["score", "--model", str(kept), "--inputs", str(out), "--out", str(scored), "--study", str(s.study), "--first", str(s.first), "--device", "cpu"])
    told = read(scored / "score.json")
    assert set(told["against the study"]) == {"score", *(f"rank_{x}" for x in model.LEARNERS)} and all(one["largest"] < 1e-6 for one in told["against the study"].values())
    assert told["what the numbers are"] == evening.MEANING and told["stocks"] == len(pd.read_parquet(scored / "scores.parquet")) and told["model of the test year"] == 2019
    assert list(pd.read_parquet(scored / "contributions.parquet")) == ["symbol", "learner", "group", "contribution"]

    (kept / "trees.txt").write_text((kept / "trees.txt").read_text() + "\n")
    with pytest.raises(SystemExit, match="not those of its manifest"):
        program.main(["score", "--model", str(kept), "--inputs", str(out), "--out", str(s.tmp / "again"), "--device", "cpu"])
    with (out / "inputs.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="is not the file its manifest names"):
        program.main(["compare", "--inputs", str(out), "--study", str(s.study), "--first", str(s.first)])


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
    for command in (["inputs", "--day", "2025-09-01", "--study", str(study.study), "--year", "2019", "--out", str(study.tmp / "day")], ["part", "--name", "library", "--day", "2026-06-01", "--out", str(study.tmp)]):
        with pytest.raises(SystemExit, match="REFUSED.*has not decided"):
            program.main(command)
    assert not (study.tmp / "day").exists() and not list(study.tmp.glob("*unfinished*"))


def test_a_part_of_another_day_is_not_taken(study, monkeypatch):
    work = study.tmp / "day.unfinished"
    work.mkdir()
    for name in program.PARTS:
        (work / f"{name}.parquet").write_text(name)
        keep_json(work / f"{name}.json", {"day": "2020-01-02", "sha256": hash_file(work / f"{name}.parquet")})
    with pytest.raises(SystemExit, match="of another day"):
        program.main(["inputs", "--day", "2020-01-03", "--study", str(study.study), "--year", "2019", "--out", str(study.tmp / "day")])


def test_the_formulas_come_from_the_file_that_the_study_pinned(tmp_path):
    keep_json(tmp_path / "first/sealed/found/2025.json", {"main": {"accepted": [{"text": "close"}]}})
    keep_json(tmp_path / "study/pins.json", {"files": {"sealed/found/2025.json": hash_file(tmp_path / "first/sealed/found/2025.json")}})
    assert program.formulas(tmp_path / "study", 2025, tmp_path / "first") == ["close"]
    with pytest.raises(SystemExit, match="--first"):
        program.formulas(tmp_path / "study", 2025, None)
    keep_json(tmp_path / "first/sealed/found/2025.json", {"main": {"accepted": []}})
    with pytest.raises(SystemExit, match="pinned"):
        program.formulas(tmp_path / "study", 2025, tmp_path / "first")
    keep_json(tmp_path / "study/sealed/found/2025.json", {"accepted by the first round": ["open"]})
    assert program.formulas(tmp_path / "study", 2025, None) == ["open"]
