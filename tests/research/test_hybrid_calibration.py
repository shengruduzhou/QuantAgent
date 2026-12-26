"""The made-up labels of the hybrid model: no real label can be read, the signal and the noise are what the design says, and the rules that choose and judge."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from quantagent.research import hybrid_calibration as trial  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research import hybrid_nets as nets  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402

SMALL = nets.Settings(rate=0.01, l1=1e-5, batch=512, patience=3, epochs=8, hidden=(8, 4))
TINY = nets.GruSettings(layers=1, hidden=8, batch=200, epochs=6, patience=3, rate=0.005)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calibration")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inputs, "STATE_HISTORY", 200)
        store = world.study(folder / "store", stocks=150)
        inputs.build(folder / "inputs", store, world.tables(store), world.sources(store), world.ON)
        blind = trial.WithoutLabels(store.folder, folder / "more")
        yield store, blind, trial.world(blind, inputs.Inputs(folder / "inputs", store), "cpu"), folder


def test_no_label_and_nothing_after_2018_can_be_read(made):
    store, blind, w, folder = made
    for name in ("y5", "y20", "y60", "exit5", "exit20", "exit60"):
        with pytest.raises(PermissionError, match="no label"):
            blind[name]
    with pytest.raises(TypeError, match="gives no label"):
        trial.world(store, inputs.Inputs(folder / "inputs", store), "cpu")
    assert store.sessions[:blind["close"].shape[1]][-1].year == 2018 and store.sessions[w.days[-1]].year == 2018 and store.sessions[w.days[w.scored]].year == 2018 > store.sessions[w.days[w.scored - 1]].year
    assert w.bars["close"].shape[1] == w.days[-1] - w.start + 1


def test_a_run_reads_no_label_file(made, monkeypatch):
    """The whole calibration in a folder that has no label at all, and every file it opens is written down."""
    _, blind, w, folder = made
    opened, load = [], np.load
    monkeypatch.setattr(np, "load", lambda path, *a, **k: opened.append(str(path)) or load(path, *a, **k))
    again = trial.world(blind, inputs.Inputs(folder / "inputs", blind), "cpu")
    trial.one_setting(again, [trial.planted(again, trial.signal(again), 0.06)[0]], SMALL, (1, 10))
    names = {path.rsplit("/", 1)[1] for path in opened}
    assert names and not any(name.startswith(("y", "exit")) for name in names) and not any("2019" in name or "202" in name for name in names)
    assert torch.equal(again.x, w.x)


def test_ten_items_are_drawn_and_never_a_flag_the_age_or_the_news(made):
    w = made[2]
    assert any(g == inputs.FLAGS for g in w.groups) and inputs.AGE in w.names and "industry_attention" in w.names
    for seed in range(300):
        got = trial.drawn(w.names, w.groups, seed)
        assert len(set(got)) == 10 and not {w.names[n] for n in got} & {inputs.AGE, "industry_attention"} and inputs.FLAGS not in {w.groups[n] for n in got}
    assert trial.drawn(w.names, w.groups) == trial.drawn(w.names, w.groups, 37) != trial.drawn(w.names, w.groups, 38)


def test_the_signal_has_five_lines_three_squares_and_a_product(made):
    w = made[2]
    there = w.universe[:, 7]
    x = [w.x[n][there, 7].double() for n in trial.drawn(w.names, w.groups)]

    def even(v):
        return (v - v.mean()) / v.std(correction=0)

    z = [even(v) for v in x]
    want = sum(z[:5]) + sum(even(v ** 2) for v in z[5:8]) + even(z[8] * z[9])
    torch.testing.assert_close(trial.signal(w)[there, 7], want)


def test_the_signal_of_the_bars(made):
    w = made[2]
    t, there = 9, w.universe[:, 9].numpy()
    at = w.days[t] - w.start
    close = pd.DataFrame(w.bars["close"].T.astype(float))
    rise, spread = close.iloc[at] / close.iloc[at - 20] - 1, close.pct_change().iloc[at - 19:at + 1].std()
    want = sum((r - r.mean()) / r.std(ddof=0) for r in (rise[there].rank(), spread[there].rank()))
    np.testing.assert_allclose(trial.signal_of_bars(w)[torch.tensor(there), t], want, atol=1e-5)


def test_noise_overlaps_as_labels_do(made):
    """Signals five sessions apart share h - 5 of h days, those further apart than h none."""
    w = made[2]
    whole = [trial.noise(w, seed) for seed in range(1, 9)]
    for n, h in enumerate(model.HORIZONS):
        for apart in (1, 4, 12):
            shared = float(np.mean([(x[n][:, apart:] * x[n][:, :-apart]).mean() for x in whole]))       # the universe leaves out one stock in fifty
            assert abs(shared - 0.96 * max(0, 1 - 5 * apart / h)) < 0.03, (h, apart, shared)


@pytest.mark.parametrize("level", trial.LEVELS)
def test_the_signal_is_as_strong_as_the_design_says(made, level):
    w = made[2]
    known = trial.signal(w)
    target, found = trial.planted(w, known, level)
    assert abs(found - level) < 2e-4 and np.isclose(float(trial.daily(known, target, w.universe).mean()), found)
    assert (target.isfinite() == w.universe).all()


def test_two_years_are_fitted_and_the_third_is_scored(made):
    store, _, w, _ = made
    got = trial.Trial(w, trial.planted(w, trial.signal(w), 0.06)[0])
    year = int(np.flatnonzero(store.sessions.year == 2018)[0])
    assert got.days[-1] + 61 <= year - 20 < got.days[-1] + 66 and got.scored.start == w.scored
    other = got.target.clone()
    other[:, got.fitted:] = torch.randn(other[:, got.fitted:].shape)                                  # labels of the scored year
    again = trial.Trial(w, other)
    assert torch.equal(got.ridge(), again.ridge()) and torch.equal(got.trees(), again.trees())
    assert torch.equal(got.small(SMALL, (1, 10))[0], again.small(SMALL, (1, 10))[0]) and torch.equal(got.gru((2,), TINY)[0], again.gru((2,), TINY)[0])


def test_a_strong_signal_is_found_and_noise_is_not(made):
    w = made[2]
    known = trial.signal(w)
    got = trial.Trial(w, trial.planted(w, known, 0.5)[0])
    assert got.correlations(got.ridge()).mean() > 0.1 and got.correlations(got.trees()).mean() > 0.1 and got.correlations(got.small(SMALL, (1, 5, 10))[0]).mean() > 0.1
    raw = trial.noise_run(w, 1018, SMALL, (1,), (2,), TINY)
    assert set(raw) == {*model.LEARNERS, "blend"} and all(abs(v) < 0.1 for v in raw.values())
    assert raw == trial.noise_run(w, 1018, SMALL, (1,), (2,), TINY) != trial.noise_run(w, 1019, SMALL, (1,), (2,), TINY)


def test_each_learner_must_find_the_planted_signal(made, monkeypatch):
    w = made[2]
    monkeypatch.setattr(trial, "LEVELS", (0.3, 0.6))
    found = trial.planted_run(w, SMALL, (1, 10), (2,), TINY)
    assert set(found["items"]) == set(model.LEARNERS) and found["items"]["ridge"]["t"] > 3
    assert found["holds"] == all(v["t"] >= 3 for v in found["items"].values())
    monkeypatch.setattr(trial.Trial, "trees", lambda self: torch.randn(self.whole[0, :, self.scored].shape, generator=torch.Generator().manual_seed(1)))
    assert trial.planted_run(w, SMALL, (1, 10), (2,), TINY)["holds"] is False


# -- the rule that chooses ------------------------------------------------------------------------------------

def _results(of):
    return [{"settings": trial.asdict(s), "correlations": of(s)} for s in trial.GRID]


def test_the_grid_is_that_of_the_design():
    assert {(s.rate, s.l1, s.batch, s.patience) for s in trial.GRID} == set(product((0.001, 0.003, 0.01), (0, 1e-5, 1e-4), (2048, 8192), (5, 10))) and len(trial.GRID) == 36
    assert {(s.hidden, s.epochs) for s in trial.GRID} == {((32, 16, 8), 100)}


def test_the_highest_mean_wins_and_a_close_call_goes_to_the_larger_l1():
    a, b, c = trial.GRID[3], next(s for s in trial.GRID if s.l1 == 1e-4 and s.batch == 8192), next(s for s in trial.GRID if s.l1 == 1e-5)
    assert a.l1 == 0 and trial.choose(_results(lambda s: [0.02, 0.05] if s == a else [0.02, 0.04])) == trial.asdict(a)
    assert trial.choose(_results(lambda s: [0.02, 0.05] if s == a else [0.02, 0.0485] if s == b else [0.02, 0.0495] if s == c else [0, 0])) == trial.asdict(b)
    assert trial.choose(_results(lambda s: [0.02, 0.05] if s == a else [0.02, 0.048] if s == b else [0, 0])) == trial.asdict(a)              # 0.001 is no longer less than 0.001
    with pytest.raises(ValueError, match="not complete"):
        trial.choose(_results(lambda s: [0.02, 0.05])[1:])
    with pytest.raises(ValueError, match="not complete"):
        trial.choose(_results(lambda s: [0.02, np.nan] if s == a else [0.02, 0.04]))


# -- control 2 --------------------------------------------------------------------------------------------------

def _runs(seeds, t=0.0, item="gru"):
    """Twenty runs whose mean is ``t`` standard errors from 0 for one item and nothing for the others."""
    x = np.where(np.arange(20) % 2, 1.0, -1.0)
    size = x.std(ddof=1) / 20 ** 0.5
    return {seed: {name: v + (t * size if name == item else 0) for name in (*model.LEARNERS, "blend")} for seed, v in zip(seeds, x)}


def test_the_t_is_that_of_the_twenty_runs():
    assert np.isclose(trial.t_of_runs([r["gru"] for r in _runs(trial.NOISE, 2.0).values()]), 2.0)
    assert trial.NOISE == tuple(range(1018, 1038)) and trial.AGAIN == tuple(range(1038, 1058))


@pytest.mark.parametrize(("first", "again", "holds"), [(2.4, None, True), (-2.4, None, True), (2.6, None, None), (2.6, 2.6, False), (2.6, 2.4, True), (2.6, -2.6, True), (-2.6, -9, False)])
def test_an_item_fails_only_twice_in_the_same_direction(first, again, holds):
    got = trial.judge_noise(_runs(trial.NOISE, first), {} if again is None else _runs(trial.AGAIN, again))
    assert got["holds"] is holds and got["items"]["gru"]["holds"] is holds and got["items"]["blend"]["holds"] is True


def test_other_seeds_are_refused():
    with pytest.raises(ValueError, match="twenty seeds"):
        trial.judge_noise(_runs(range(20)), {})
    assert trial.judge_noise(_runs(trial.NOISE, 3), _runs(range(20), 3))["holds"] is None


def test_the_time_of_a_study_follows_its_rows(made):
    store = made[0]
    rows = trial.rows_of_study(np.asarray(store["universe"]), store.windows)
    assert list(rows) == sorted(rows) and rows[2019] < rows[2025]
    got = trial.hours({"seconds": 36, "rows": 100}, {"seconds": 360, "rows": 100}, {2019: 100, 2020: 300})
    assert np.isclose(got["small nets"], 0.36 * (5 * 400 + 100) / 3600) and np.isclose(got["GRU"], 3.6 * 500 / 3600) and np.isclose(got["together"], got["small nets"] + got["GRU"])
