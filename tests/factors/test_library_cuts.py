"""The cut-day proof of the 158 library factors, on made-up stocks: it passes for the builders as they are and sees a planted look-ahead."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import u0_library_cuts as cuts
from tests.data.test_panel_build import _build, store  # noqa: F401  the raw store and the panel builder's own run
from tests.test_label_end_dates import register_inputs

DAYS = ("2024-11-29", "2025-03-31")
SCORING, ALPHA, GTJA = (f"{name}.parquet" for name in cuts.STORED)


def _library(folder, patch) -> None:
    patch.setattr("sys.argv", ["x", "--panel", str(folder / SCORING)])
    assert cuts.library.main() == 0


@pytest.fixture(scope="module")
def data(store, tmp_path_factory):  # noqa: F811
    """Raw files with the time each row became known, and the three stored files, made from all of them by the real commands."""
    root = tmp_path_factory.mktemp("cuts") / "data"
    shutil.copytree(store, root / "u0")
    for name, day in (("panel", "trade_date"), ("measured_turnover", "trade_date"), ("adjust_factors", "effective_date"), ("security_master", "listing_date")):
        path = root / "u0" / cuts.gold.INPUT_FILES[name]
        frame = pd.read_parquet(path)
        if name == "panel":                      # an average price beside the close, inside the day's range
            average = frame["close"] * np.random.default_rng(5).uniform(0.996, 1.004, len(frame))
            frame["amount"] = (average.clip(frame["low"], frame["high"]) * frame["volume"]).where(frame["amount"].notna())
        if name == "measured_turnover":          # also one of each cut day
            frame = pd.concat([frame, *(frame.iloc[:1].assign(trade_date=pd.Timestamp(cut)) for cut in DAYS)], ignore_index=True)
        times = frame[day] + pd.Timedelta(hours=15 if day == "trade_date" else 0)
        frame.assign(available_at=times if name in ("measured_turnover", "security_master") else times.astype(str)).to_parquet(path, index=False)
    with pytest.MonkeyPatch.context() as patch:
        assert _build(root / "u0", root / cuts.PANEL, patch) == 0
        _library(root / cuts.PANEL, patch)
    return root


@pytest.fixture
def ready(data, monkeypatch):
    register_inputs(data / "u0", monkeypatch)
    monkeypatch.setattr(cuts, "START", "2023-07-03")
    monkeypatch.setattr(cuts.cut_days, "CUTS", DAYS)
    monkeypatch.setattr(cuts, "code_state", lambda: {"commit": "none"})
    return data


def _copy(data, tmp_path, *changed):
    """The same folder with files of its own where they will be changed."""
    root = tmp_path / "data"
    (root / cuts.PANEL).mkdir(parents=True)
    (root / "u0").symlink_to(data / "u0")
    for name in (SCORING, ALPHA, GTJA):
        (shutil.copy if name in changed else lambda a, b: b.symlink_to(a))(data / cuts.PANEL / name, root / cuts.PANEL / name)
    return root


def _proof(tmp_path) -> dict:
    return json.loads((tmp_path / "out" / cuts.PROOF).read_text())


def _command(monkeypatch, *words) -> int:
    monkeypatch.setattr("sys.argv", ["x", *map(str, words)])
    try:
        cuts.main()
    except SystemExit as stopped:
        return stopped.code
    return 0


def _run(data, tmp_path, monkeypatch) -> tuple[int, dict, pd.DataFrame]:
    monkeypatch.setattr(cuts, "STORED", {name: cuts.hash_file(data / cuts.PANEL / f"{name}.parquet") for name in cuts.STORED})
    out, there = tmp_path / "out", ("--data", data, "--work", tmp_path / "work")
    for day in DAYS:
        assert _command(monkeypatch, "day", "--day", day, *there) == 0
    code = _command(monkeypatch, "collect", "--out", out, *there)
    assert not (tmp_path / "work").exists()
    return code, json.loads((out / cuts.RESULT).read_text()), pd.read_parquet(out / cuts.REBUILT)


def _different(result, name="factors") -> dict[str, int]:
    """Factor -> number of cells that differ, over the days."""
    found: dict[str, int] = {}
    for day in result["cuts"].values():
        for file in (day[name].values() if name == "factors" else (day[name],)):
            for factor, x in file["different"].items():
                found[factor] = found.get(factor, 0) + x["cells"]
    return found


def test_the_factors_are_the_158_of_the_first_round():
    names = [n for some in cuts.FACTORS.values() for n in some]
    assert len(names) == len(set(names)) == 158 and [len(x) for x in cuts.FACTORS.values()] == [15, 83, 60]
    assert set(cuts.BASE_FEATURES) == set(cuts.gold.FEATURE_COLUMNS)
    assert all(set(cuts.FACTORS[f"factors_{family}"]) <= set(everything) for family, (_, everything) in cuts.library.FAMILIES.items())


def _without_the_empty_ones(monkeypatch) -> None:
    """Fourteen stocks are too few to give these two a value on one of the days."""
    for file, name in (("factors_alpha101", "alpha096"), ("factors_gtja191", "gtja032")):
        monkeypatch.setitem(cuts.FACTORS, file, [n for n in cuts.FACTORS[file] if n != name])


def test_the_builders_as_they_are_pass(ready, tmp_path, monkeypatch):
    _without_the_empty_ones(monkeypatch)
    code, result, values = _run(ready, tmp_path, monkeypatch)
    assert result["different_factors"] == [] and _different(result, "read_by_the_libraries") == {}
    assert all(day["passed"] for day in result["cuts"].values())
    assert (code, result["result"], result["columns_without_any_value"]) == (0, "PASS", [])
    assert result["cells_compared"] == 2 * 60 * 14 * 156 and len(values) == 28 and values.columns.tolist() == ["symbol", "trade_date", *result["columns"]]
    assert result["rebuilt_values"]["sha256"] == cuts.hash_file(tmp_path / "out" / cuts.REBUILT) and list(result)[-1] == "limit"
    keys = ["symbol", "trade_date"]
    for file, factors in zip((SCORING, ALPHA, GTJA), cuts.FACTORS.values()):
        stored = values[keys].merge(pd.read_parquet(ready / cuts.PANEL / file, columns=[*keys, *factors]), how="left")
        pd.testing.assert_frame_equal(stored, values[[*keys, *factors]], check_exact=True)
    assert result["cuts"][DAYS[0]]["input_rows"]["panel"]["kept"] < result["cuts"][DAYS[1]]["input_rows"]["panel"]["kept"] < result["cuts"][DAYS[1]]["input_rows"]["panel"]["rows"]
    assert set(result["inputs"]["raw_inputs"]) == set(cuts.gold.INPUT_FILES) and {"src/quantagent/factors/alpha101.py", "scripts/build_u0_full_universe_gold.py"} <= set(result["code_sha256"])
    proof = _proof(tmp_path)
    assert list(proof) == ["passed", "days", "columns", "inputs", "outputs", "code", "values"] and proof["passed"] is True and proof["days"] == list(DAYS)
    assert proof["columns"] == {name: {"cells": 2 * 60 * 14} for name in result["columns"]} and proof["code"] == result["code_sha256"]
    assert proof["outputs"] == {f"{cuts.PANEL}/{name}.parquet": sha for name, sha in cuts.STORED.items()} and proof["values"] == {k: result["rebuilt_values"][k] for k in ("file", "sha256")}
    assert len(proof["inputs"]) == 15 and all(cuts.hash_file(ready / path) == sha for path, sha in {**proof["inputs"], **proof["outputs"]}.items())
    assert "refusing" in _command(monkeypatch, "collect", "--data", ready, "--work", tmp_path / "work", "--out", tmp_path / "out")
    _the_study_takes_it(proof, tmp_path / "out", result["columns"])


def test_the_proof_does_not_hang_on_the_program_of_the_published_items():
    """A proof names every file of the repository that was loaded, and is good for as long as they stay the same."""
    asked = "from scripts import u0_library_cuts as cuts; print(*cuts.code_files())"
    loaded = subprocess.run([sys.executable, "-c", asked], cwd=Path(cuts.__file__).resolve().parents[1], check=True, capture_output=True, text=True).stdout.split()
    assert "scripts/u0_cut_days.py" in loaded and not [name for name in loaded if "published_items" in name]


def _the_study_takes_it(proof, folder, columns) -> None:
    """By the reader of ALPHA_C37 itself, where the repository has it."""
    sources = pytest.importorskip("quantagent.research.hybrid_sources")
    registered = {f"{cuts.PANEL}/{name}.parquet": sha for name, sha in cuts.STORED.items()}
    how = registered, registered, DAYS, sources.BUILDERS["library"], proof["code"].get
    assert sources.proof(proof, folder, columns, *how) == folder / cuts.REBUILT
    for wrong in ({"passed": False}, {"days": [DAYS[0]]}, {"code": {**proof["code"], "scripts/u0_cut_days.py": "another"}}, {"outputs": dict(list(proof["outputs"].items())[1:])}):
        with pytest.raises(ValueError):
            sources.proof({**proof, **wrong}, folder, columns, *how)


def test_a_factor_without_any_value_proves_nothing(ready, tmp_path, monkeypatch):
    code, result, _ = _run(ready, tmp_path, monkeypatch)
    assert (code, result["result"], result["columns_without_any_value"], result["different_factors"]) == (3, "FAIL", ["alpha096", "gtja032"], [])


def _gtja_with(change):
    compute, names = cuts.library.FAMILIES["gtja191"]

    def faulty(frame, names, wide):
        out = compute(frame, names=names, wide=wide)
        change(frame, out)
        return out
    return faulty, names


def _tomorrow(frame, out):
    close = frame.groupby("symbol")["close"]
    out["gtja088"] = close.shift(-1) / close.shift(19) - 1


def _whole_sample(frame, out):
    out["gtja014"] = out["gtja014"] / out["gtja014"].std()


@pytest.mark.parametrize("change,expected", [(_tomorrow, {"gtja088": 28}), (_whole_sample, {"gtja014": 2 * 60 * 14})])
def test_a_library_factor_that_looks_ahead_is_caught(ready, tmp_path, monkeypatch, change, expected):
    monkeypatch.setitem(cuts.library.FAMILIES, "gtja191", _gtja_with(change))
    data = _copy(ready, tmp_path)
    (data / cuts.PANEL / GTJA).unlink()
    (data / cuts.PANEL / "price_factor_build_report.json").unlink(missing_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.argv", ["x", "--families", "gtja191", "--panel", str(data / cuts.PANEL / SCORING)])
        assert cuts.library.main() == 0
    code, result, values = _run(data, tmp_path, monkeypatch)
    assert (code, result["result"], _proof(tmp_path)["passed"]) == (3, "FAIL", False) and _different(result) == expected
    assert len(values) == 28                     # kept all the same: the ranks decide
    if change is _tomorrow:
        found = [day["factors"]["factors_gtja191"]["different"]["gtja088"] for day in result["cuts"].values()]
        assert [(x["on_the_day"], x["missing_only_rebuilt"]) for x in found] == [(14, 14), (14, 14)]


def test_a_base_feature_that_looks_ahead_is_caught(ready, tmp_path, monkeypatch):
    honest = cuts.gold.build_features

    def faulty(panel):
        out = honest(panel)
        return out.assign(gap_open=out.groupby("symbol")["open"].shift(-1) / out["close"] - 1)
    monkeypatch.setattr(cuts.gold, "build_features", faulty)
    data = _copy(ready, tmp_path, SCORING)
    path = data / cuts.PANEL / SCORING
    stored = pd.read_parquet(path)
    faulty(stored).to_parquet(path, index=False)
    code, result, _ = _run(data, tmp_path, monkeypatch)
    assert code == 3 and _different(result) == {"gap_open": 28}


def test_a_price_scale_that_knows_the_last_factor_is_caught(ready, tmp_path, monkeypatch):
    """Volumes over the newest factor: the panel to the end and the panel of the day have another one."""
    honest = cuts.gold.scoring_rows

    def faulty(featured):
        rows = honest(featured)
        return rows.assign(adjusted_volume=rows["volume"] / rows.groupby("symbol")["adjust_factor"].transform("last"))
    monkeypatch.setattr(cuts.gold, "scoring_rows", faulty)
    data = _copy(ready, tmp_path, SCORING)
    path = data / cuts.PANEL / SCORING
    stored = pd.read_parquet(path)
    last = stored.groupby("symbol")["adjust_factor"].transform("last") * np.where(stored["symbol"] == "600004.SH", 2.0, 1.0)   # an ex-day after the last cut
    stored.assign(adjusted_volume=stored["volume"] / last).to_parquet(path, index=False)
    code, result, _ = _run(data, tmp_path, monkeypatch)
    assert code == 3 and set(_different(result, "read_by_the_libraries")) == {"adjusted_volume"}
    assert not result["cuts"][DAYS[0]]["passed"]


def test_the_smallest_difference_a_hole_and_a_lost_row_are_named(ready, tmp_path, monkeypatch):
    data = _copy(ready, tmp_path, ALPHA, GTJA)
    path = data / cuts.PANEL / ALPHA
    frame = pd.read_parquet(path)
    at = frame.index[(frame["symbol"] == "600003.SH") & (frame["trade_date"] == "2025-03-28")][0]
    frame.loc[at, "alpha101"] = np.nextafter(frame.loc[at, "alpha101"], 1.0)
    frame.loc[at + 1, "alpha042"] = np.nan
    frame.to_parquet(path, index=False)
    path = data / cuts.PANEL / GTJA
    frame = pd.read_parquet(path)
    frame.drop(index=at).to_parquet(path, index=False)
    code, result, _ = _run(data, tmp_path, monkeypatch)
    early, late = (result["cuts"][day]["factors"] for day in DAYS)
    assert code == 3 and _proof(tmp_path)["passed"] is False and not any(x["different"] for x in early.values())
    one, hole = late["factors_alpha101"]["different"].pop("alpha101"), late["factors_alpha101"]["different"].pop("alpha042")
    assert late["factors_alpha101"]["different"] == {} and one["first_cells"][0][:2] == ["600003.SH", "2025-03-28"] and 0 < one["largest"] < 1e-14
    assert (one["cells"], one["on_the_day"]) == (1, 0) and (hole["cells"], hole["on_the_day"], hole["missing_only_stored"]) == (1, 1, 1)
    assert late["factors_gtja191"]["only_rebuilt"] == {"rows": 1, "first": [["600003.SH", "2025-03-28"]]}
    assert set(late["factors_gtja191"]["different"]) == set(cuts.GTJA_FEATURES)


@pytest.mark.parametrize("change,passed", [
    ({}, True), ({"identical": False}, False), ({"cells": {"a": 5}}, False), ({"cells": {"a": 5, "b": 4}}, False), ({"cells": {"a": 5, "b": 5, "c": 5}}, False),
    ({"cells": {}, "planned": {}}, False), ({"cells": {"a": 5, "b": 0}, "planned": {"a": 5, "b": 0}}, False), ({"days": [DAYS[0]]}, False), ({"outputs": {}}, False), ({"inputs": {}}, False), ({"code": {}}, False)])
def test_a_missing_column_cell_or_day_makes_the_proof_fail(tmp_path, monkeypatch, change, passed):
    monkeypatch.setattr(cuts.cut_days, "CUTS", DAYS)
    (tmp_path / cuts.REBUILT).write_bytes(b"values")
    right = {"identical": True, "cells": {"a": 5, "b": 5}, "planned": {"a": 5, "b": 5}, "days": list(DAYS), "inputs": {"y": "0"}, "outputs": {"x": "0"}, "code": {"z": "0"}}
    assert cuts.write_proof(tmp_path, **{**right, **change}) is passed
    assert json.loads((tmp_path / cuts.PROOF).read_text())["passed"] is passed


def test_a_row_that_became_known_after_22_o_clock_is_not_read(tmp_path):
    day = pd.Timestamp("2024-05-06")
    for times in ([day, day + pd.Timedelta(hours=22), day + pd.Timedelta(hours=22, seconds=1), pd.NaT], ["2024-05-06", "2024-05-06 22:00:00", "2024-05-06 22:00:01", None]):
        pd.DataFrame({"available_at": times, "x": range(4)}).to_parquet(tmp_path / "all.parquet")
        assert cuts.cut_file(tmp_path / "all.parquet", tmp_path / "cut.parquet", day + cuts.DECISION) == {"rows": 4, "kept": 2}
        assert pd.read_parquet(tmp_path / "cut.parquet")["x"].tolist() == [0, 1]


def test_the_builders_get_nothing_later_than_the_day(ready, tmp_path):
    day = pd.Timestamp(DAYS[0])
    cuts.cut_inputs(ready / "u0", tmp_path / "u0", day)
    read = {name: pd.read_parquet(tmp_path / "u0" / cuts.gold.INPUT_FILES[name]) for name in cuts.CUT_FILES}
    assert set(cuts.CUT_FILES) == {"panel", "security_master", "adjust_factors", "measured_turnover"}
    assert all(len(x) and pd.to_datetime(x["available_at"], format="mixed").max() <= day + cuts.DECISION for x in read.values()) and read["measured_turnover"]["trade_date"].max() == day
    assert read["panel"]["trade_date"].max() == day and read["adjust_factors"]["effective_date"].max() <= day
    assert read["security_master"]["delisting_date"].isna().all()                      # one stock is delisted seven months later


def test_what_the_libraries_read_is_compared_over_the_whole_history(ready, tmp_path, monkeypatch):
    data = _copy(ready, tmp_path, SCORING)
    path = data / cuts.PANEL / SCORING
    stored = pd.read_parquet(path)
    stored.loc[stored.index[stored["symbol"] == "600003.SH"][0], "low"] += 1e-9          # its first day, far before the last 60 sessions
    stored.to_parquet(path, index=False)
    code, result, _ = _run(data, tmp_path, monkeypatch)
    assert code == 3 and _different(result, "read_by_the_libraries") == {"low": 2} and _different(result) == {}


@pytest.mark.parametrize("skip", ["a factor", "rows of the factors", "early rows of the prices"])
def test_what_was_not_compared_makes_the_proof_fail(ready, tmp_path, monkeypatch, skip):
    """The number of cells to compare is counted beforehand, not taken from the comparison."""
    _without_the_empty_ones(monkeypatch)
    honest = cuts.compared

    def careless(ours, stored, names, first, day):
        prices = names == cuts.READ_BY_THE_LIBRARIES
        if skip == "a factor" and not prices:
            names = names[:-1]
        if skip == ("early rows of the prices" if prices else "rows of the factors"):
            first = day
        return honest(ours, stored, names, first, day)
    monkeypatch.setattr(cuts, "compared", careless)
    code, result, _ = _run(ready, tmp_path, monkeypatch)
    assert (code, result["result"], _proof(tmp_path)["passed"], result["different_factors"]) == (3, "FAIL", False, [])


def test_other_files_than_the_registered_ones_stop_it(ready, tmp_path, monkeypatch):
    assert "not the registered files" in _command(monkeypatch, "day", "--day", DAYS[0], "--data", ready, "--work", tmp_path / "work")
    assert not (tmp_path / "work").exists()


def test_a_day_that_was_stopped_is_done_again_and_four_days_must_belong_together(ready, tmp_path, monkeypatch):
    monkeypatch.setattr(cuts, "STORED", {name: cuts.hash_file(ready / cuts.PANEL / f"{name}.parquet") for name in cuts.STORED})
    there, honest = ("--data", ready, "--work", tmp_path / "work"), cuts.one_day
    collect = lambda: _command(monkeypatch, "collect", "--out", tmp_path / "out", *there)  # noqa: E731
    left = tmp_path / "work" / f".{DAYS[0]}.unfinished"
    left.mkdir(parents=True)                     # as after a kill
    (left / "scoring_panel.parquet").write_bytes(b"half")

    def changes_an_input(data, work, day):
        found = honest(data, work, day)
        monkeypatch.setitem(cuts.STORED, "factors_gtja191", "another")
        return found
    monkeypatch.setattr(cuts, "one_day", changes_an_input)
    assert "not the registered files" in _command(monkeypatch, "day", "--day", DAYS[0], *there) and list((tmp_path / "work").iterdir()) == []
    monkeypatch.setattr(cuts, "one_day", honest)
    monkeypatch.setattr(cuts, "STORED", {name: cuts.hash_file(ready / cuts.PANEL / f"{name}.parquet") for name in cuts.STORED})
    assert _command(monkeypatch, "day", "--day", DAYS[0], *there) == 0 and DAYS[1] in collect()
    monkeypatch.setattr(cuts, "code_state", lambda: {"commit": "another"})
    assert _command(monkeypatch, "day", "--day", DAYS[1], *there) == 0
    assert "another version of the code" in collect() and not (tmp_path / "out").exists()
    assert "refusing" in _command(monkeypatch, "day", "--day", DAYS[1], *there)
