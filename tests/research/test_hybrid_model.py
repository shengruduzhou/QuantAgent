"""From the inputs to the scores of a test year: the first round's own scores come out again, what is left out leaves no trace, and nothing after the cutoff is seen."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from quantagent.research import alpha_steps as steps  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research import hybrid_nets as nets  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402

TEXTS = ["rank(ts_mean(ret1, 5))", "ts_corr(close, volume, 20)"]
SMALL = nets.Settings(rate=0.01, l1=1e-5, batch=512, patience=2, epochs=3, hidden=(6, 4))
TINY = nets.GruSettings(layers=1, hidden=4, batch=400, epochs=2, patience=1)
BLOCKS = (1, 10)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inputs, "STATE_HISTORY", 200)
        store = model.Plain(world.study(folder / "store").folder, folder / "more")
        store.more.mkdir()
        for name in ("y60", "exit60"):           # as in the study: the first round's store has no such label
            shutil.move(store.folder / f"{name}.npy", store.more / f"{name}.npy")
        sources, tables = world.sources(store), world.tables(store)
        inputs.build(folder / "inputs", store, tables, sources, world.ON, ())
        yield store, inputs.Inputs(folder / "inputs", store), sources, folder


def _year(store, own, year=2019, texts=TEXTS):
    return model.Year(store, year, texts, own, "cpu")


def _scores(store, own, garbled=None, models=("main",), **more):
    year = _year(store, own)
    fitted, raw = model.gru_year(year, BLOCKS, garbled, TINY)
    return model.year_scores(year, raw, SMALL, BLOCKS, {name: model.MODELS[name] for name in models}, garbled, **more)[0], fitted


@pytest.fixture(scope="module")
def whole(made):
    out, fitted = _scores(made[0], made[1], models=tuple(model.MODELS))
    return out, fitted, model.gru_on(made[0], fitted, _year(*made[:2]).test_days, "cpu", TINY)


def test_the_window_ends_with_its_last_whole_label(made):
    year, w = _year(*made[:2]), made[0].windows[2019]
    assert year.days[0] == w.first and year.days[-1] <= w.cutoff - 61 and (np.diff(year.days) == 5).all()
    known = year.target.isfinite().numpy()
    assert all((x[known] <= w.cutoff).all() for x in year.exits.values()) and known.any(0).all()
    three = np.all([np.isfinite(made[0][f"y{h}"][:, year.days]) & (made[0][f"exit{h}"][:, year.days] <= w.cutoff) for h in (5, 20, 60)], axis=0) & made[0]["universe"][:, year.days]
    assert (known == three).all()
    t = 7
    want = np.mean([inputs.places(made[0][f"y{h}"][:, year.days[t:t + 1]], three[:, t:t + 1])[:, 0] for h in (5, 20, 60)], axis=0)
    np.testing.assert_allclose(year.target[:, t][known[:, t]], want[known[:, t]], atol=1e-6)


def test_the_first_round_comes_out_again(made):
    store = made[0]
    before = steps.scores(steps.Training(steps.Store(store.folder), 2019, "cpu"), {"main": TEXTS})
    found = model.as_the_first_round(store, 2019, TEXTS, before, "cpu")
    assert all(c["same"] == 1 and c["largest"] < 1e-5 for c in found.values()) and set(found) == {"main", "ridge"}
    with pytest.raises(ValueError, match="control 1"):
        model.as_the_first_round(store, 2019, TEXTS[:1], before, "cpu")


def test_the_first_round_comes_out_again_whatever_the_width_of_its_arrays_does(made, monkeypatch):
    """Its inputs end with its last 5-day label, three signals after the last with a target. On the card ``zscore`` rounds otherwise in arrays that end elsewhere; a processor
    does not at so small a difference, so here the formulas are made to depend on the end of the arrays."""
    def by_width(engine, texts, whole=steps.formula_ranks):
        return whole(engine, texts).roll(engine.universe.shape[1] % 7, dims=1)

    monkeypatch.setattr(steps, "formula_ranks", by_width)
    monkeypatch.setattr(model, "formula_ranks", by_width)
    training = steps.Training(steps.Store(made[0].folder), 2019, "cpu")
    assert len(training.days) > len(model.Year(made[0], 2019, TEXTS, None, "cpu", (5, 20)).days)
    found = model.as_the_first_round(made[0], 2019, TEXTS, steps.scores(training, {"main": TEXTS}), "cpu")
    assert all(c == {"same": 1, "largest": 0} for c in found.values())


def test_what_each_learner_of_each_model_is_given(made):
    store, own, _, _ = made
    year = _year(store, own)
    whole = world.FACTORS + len(TEXTS)
    names = [*(f"own {n}" for n in range(whole)), *own.place, *inputs.STATE_COLUMNS]
    assert len(year.train) == len(year.test) == len(names) == whole + len(own.place) + 6
    given = {name: ([names[n] for n in year.columns(m, False)], [names[n] for n in year.columns(m, True)]) for name, m in model.MODELS.items()}
    for plain, every in given.values():
        assert every == [*plain, *inputs.STATE_COLUMNS]                                                # the states of the market are for trees and nets only
    assert given["main"][1] == names and given["no_nets"] == given["main"]
    assert set(names) - set(given["no_own"][1]) == {f"own {n}" for n in range(whole)}
    assert set(names) - set(given["no_company"][1]) == {"ep_ttm", "bp", "sue"}
    assert set(names) - set(given["no_published"][1]) == {"turnover_20", "beta_250"}
    assert set(names) - set(given["no_flows"][1]) == {n for n, g in own.group.items() if g in (inputs.INTRADAY, inputs.FLOWS)}


def test_the_score_is_the_plain_mean_of_four_ranks(made, whole):
    out, store = whole[0], made[0]
    w = store.windows[2019]
    there = np.asarray(store["universe"][:, w.test[0]:w.test[1] + 1])
    parts = [out[f"main_{learner}"] for learner in model.LEARNERS]
    np.testing.assert_allclose(out["main"], np.mean(parts, axis=0), atol=1e-6)
    np.testing.assert_allclose(out["no_nets"], np.mean(parts[:2], axis=0), atol=1e-6)
    assert set(model.MODELS) < set(out) and all((x[~there] == 0).all() and np.isfinite(x).all() for x in out.values())
    assert all(np.abs(x[there]).max() <= 0.5 for x in parts)
    signal = store[f"y{5}"][:, w.test[0]:w.test[1] + 1]
    assert np.corrcoef(out["main"][there], signal[there])[0, 1] > 0.1


def test_each_learner_in_the_blend_is_itself(made, whole):
    """The four outputs, made here one by one, have the ranks that stand under their names."""
    store, own, _, _ = made
    year = _year(store, own)
    there = torch.tensor(np.asarray(store["universe"][:, year.test_days]))
    rows, raw = model.rows_of(year.target, year.days, year.exits, BLOCKS), model.gru_on(store, whole[1], year.test_days, "cpu", TINY)
    alone = {"ridge": model.line(model.ridge(year.train[year.columns(model.MODELS["main"], False)], year.target), year.test[year.columns(model.MODELS["main"], False)]), "trees": model.forest(year.train, year.target, year.test),
             "small": nets.score_small(model.small_net(year.train, rows, SMALL), year.test), "gru": raw}
    assert tuple(alone) == model.LEARNERS
    ranks, _ = model.mean_rank(alone, there)
    for name, x in ranks.items():
        assert np.array_equal(whole[0][f"main_{name}"], x.numpy()), name
    assert len({x.numpy().tobytes() for x in ranks.values()}) == 4
    for name in ("no_company", "no_published", "no_flows", "no_own"):                    # their GRU is the main model's, with their own three others
        assert not np.allclose(whole[0][name], whole[0]["main"])


def test_a_missing_output_is_refused():
    x, there = torch.zeros(3, 2), torch.tensor([[True, True], [True, False], [True, True]])
    x[1, 1] = torch.nan
    model.mean_rank({"ridge": x}, there)
    x[1, 0] = torch.nan
    with pytest.raises(ValueError, match="no output of"):
        model.mean_rank({"ridge": x}, there)


def _bits(a, b, names):
    return all(np.array_equal(a[name], b[name]) for name in names)


def test_labels_from_after_the_cutoff_and_those_cleared_away_leave_no_trace(made, whole):
    """Control 6, in every learner; and that it would see such a label."""
    store, own, _, _ = made
    garbled = model.Garbled(store, store.windows[2019].cutoff, 8)
    late = store["exit20"][:, :] > store.windows[2019].cutoff
    assert (garbled["y20"][late] != store["y20"][late]).mean() > 0.99 and np.array_equal(garbled["y20"][~late], store["y20"][~late])
    out, fitted = _scores(garbled, own, garbled=8)
    assert _bits(out, whole[0], ["main", *(f"main_{learner}" for learner in model.LEARNERS)])
    assert all(torch.equal(a[name], b[name]) for a, b in zip(fitted.state, whole[1].state) for name in a)
    seen = model.Garbled(store, store.windows[2019].cutoff - 90, 8)
    assert not _bits(_scores(seen, own)[0], whole[0], ["main_ridge"])


@pytest.mark.parametrize("year", [2019, 2022, 2025])
def test_every_year_is_handed_the_same_from_garbled_labels(made, year):
    """Control 6 without a fit, for the years that are not fitted again."""
    one = _year(made[0], made[1], year)
    for blocks, features in ((BLOCKS, True), ((2,), False)):
        said = model.blind_to_late_labels(one, 6, blocks, features)
        assert all(n > 50 for n in said.values()) and len(said) == 2


def test_control_6_sees_what_leaks(made, monkeypatch):
    one = _year(*made[:2])
    late, true = one.window.cutoff - 30, model.Garbled
    with monkeypatch.context() as patch:                                       # as if labels were read that the window may not know
        patch.setattr(model, "Garbled", lambda store, cutoff, seed: true(store, late, seed))
        with pytest.raises(ValueError, match="handed something else: .*the target.*member of block 10"):
            model.blind_to_late_labels(one, 6, BLOCKS)
    with monkeypatch.context() as patch:
        rows = model.rows_of
        patch.setattr(model, "rows_of", lambda *a, **k: rows(*a[:4]))
        with pytest.raises(ValueError, match="garbled nothing"):
            model.blind_to_late_labels(one, 6, BLOCKS)
    with monkeypatch.context() as patch:
        features = model.own_features
        patch.setattr(model, "own_features", lambda store, *a: features(store, *a) + (store["y5"][0, 9].item() if isinstance(store, true) else 0))
        with pytest.raises(ValueError, match=r"something else: \['train', 'test'\]"):
            model.blind_to_late_labels(_year(*made[:2]), 6, BLOCKS)


def test_a_group_that_is_left_out_leaves_no_trace(made, whole, tmp_path):
    """Other numbers in 甲 move the main model and not the one without 甲, bit for bit."""
    store, own, _, folder = made
    shutil.copytree(folder / "inputs", tmp_path / "inputs")
    for path in (tmp_path / "inputs").glob("hybrid_*.npy"):
        x = np.load(path)
        for name in ("ep_ttm", "bp", "sue"):
            x[own.place[name]] = np.where(x[own.place[name]] == inputs.MISSING, inputs.MISSING, -x[own.place[name]] // 2)
        np.save(path, x)
    out, _ = _scores(store, inputs.Inputs(tmp_path / "inputs", store), models=("main", "no_company"))
    assert _bits(out, whole[0], ["no_company"]) and not _bits(out, whole[0], ["main"])


def test_a_score_knows_nothing_of_the_days_after_it(made, whole, tmp_path):
    store, own, _, folder = made
    w = store.windows[2019]
    day, last = w.test[0] + 40, len(store.sessions)
    shutil.copytree(store.folder, tmp_path / "store")
    shutil.copytree(folder / "inputs", tmp_path / "inputs")
    for path in (tmp_path / "store").glob("*.npy"):
        x = np.load(path)
        if x.shape[-1] == last and path.stem != "universe" and x.dtype == np.float32:
            x[:, day + 1:] = np.random.default_rng(0).permutation(x[:, day + 1:], axis=0)
            np.save(path, x)
    for name in ("hybrid", "library"):
        path = tmp_path / ("inputs" if name == "hybrid" else "store") / f"{name}_2019.npy"
        x = np.load(path)
        x[:, :, 41:] = 0
        np.save(path, x)
    other = model.Plain(tmp_path / "store", store.more)
    out, _ = _scores(other, inputs.Inputs(tmp_path / "inputs", other))
    np.testing.assert_allclose(out["main"][:, :41], whole[0]["main"][:, :41], atol=2e-3)                  # the last bits of a product may move with what stands beside it
    assert np.abs(out["main"][:, 41:] - whole[0]["main"][:, 41:]).max() > 0.1


ALONE = "stocks with other bits when the day is computed alone"


@pytest.fixture(scope="module")
def evening(made, tmp_path_factory):
    """What was known on the evening of a day of the test year: its features, 戊 computed in arrays of the whole year, and its bars."""
    store, own, sources, _ = made
    day, path = store.windows[2019].test[0] + 60, tmp_path_factory.mktemp("evening") / "values.parquet"
    cut = world.cut(store, day, library=world.values(store, day, path))
    x, states, differ = inputs.as_known_on(day, own, cut, world.tables(store, day), world.known(sources, store.sessions[day]), world.ON)
    assert differ == []
    alone = torch.cat([model.own_features(cut, day, day, 1, TEXTS, "cpu"), torch.tensor(x), torch.tensor(states)])
    return day, alone, lambda texts=TEXTS: _together(store, day, cut.ranks, texts), model.bars(cut, day, day)[0], cut


def _together(store, day, ranks, texts):
    days, longer = model.beside(store.windows[2019], day), model.Known(store, day, world.fields(store, day), ranks, beyond=5)
    return model.own_features(longer, int(days[0]), int(days[-1]), 1, texts, "cpu")[:, :, [day - days[0]]]


def _rounds_a_day_alone_otherwise(monkeypatch):
    """What the card always does and some processors do: what is computed for one day alone has other last bits than within a year. Here every third stock has the next number."""
    def put(where, name, alone, plain):
        def other(*given):
            x = plain(*given)
            return torch.where((torch.arange(x.shape[-2]) % 3 == 0)[:, None], torch.nextafter(x, torch.tensor(torch.inf)), x) if alone(*given, x) else x
        monkeypatch.setattr(where, name, other)

    for where, name in ((model, "formula_ranks"), (model, "line"), (nets, "score_small"), (nets, "score_gru")):
        put(where, name, lambda *given: given[-1].shape[-1] == 1, getattr(where, name))


@pytest.mark.parametrize("rounds", ["as it does", "a day alone otherwise"])
def test_control_3_asks_the_fitted_models_twice(made, whole, evening, monkeypatch, rounds):
    """What decides compares arrays of one length, and has to agree to the last bit on every processor: a fault raises. What a day computed alone gives instead of the year is only told,
    because the last bits of a product depend on the length of the arrays, on the card and on some processors: of these counts only the form is asked here, never that they are 0."""
    store, own, _, _ = made
    day, alone, together, bars, cut = evening
    if other := rounds != "as it does":
        _rounds_a_day_alone_otherwise(monkeypatch)
        alone = torch.cat([model.own_features(cut, day, day, 1, TEXTS, "cpu"), alone[world.FACTORS + len(TEXTS):]])
    year, scored = _year(store, own), int(np.asarray(store["universe"][:, day]).sum())
    fine, said = model.twice_on(year, day, alone, together())                                              # raises unless the inputs in arrays of one length are the same bits
    assert fine.place == 60 and set(said) == {"cells", "inputs", "largest"} and type(said["cells"]) is type(said["inputs"]) is int
    assert 0 <= said["inputs"] <= len(TEXTS) and said["inputs"] <= said["cells"] <= said["inputs"] * world.STOCKS and (said["largest"] > 0) == (said["cells"] > 0)      # only a formula is computed; the rest is read
    out, story = model.year_scores(year, whole[2], SMALL, BLOCKS, {"main": model.MODELS["main"]}, twice=[fine])      # raises unless every learner says the same of both
    told, gru = story["main"][ALONE], model.gru_twice(year, bars, whole[1], whole[2], day, TINY)
    assert list(told) == [fine.day] and list(told[fine.day]) == ["ridge", "trees", "small"]
    assert all(type(n) is int and 0 <= n <= scored for n in told[fine.day].values()) and type(gru) is int and 0 <= gru <= world.STOCKS
    if other:
        assert said["cells"] and told[fine.day]["ridge"] and told[fine.day]["small"] and gru                # the imitation is at work
    assert _bits(out, whole[0], ["main"])                                                              # and what was asked beside leaves the scores as they are
    with pytest.raises(ValueError, match="what was known on .* of the GRU is another one"):
        model.gru_twice(year, bars | {"high": bars["high"] * 1.01}, whole[1], whole[2], day, TINY)
    wrong = alone.clone()
    wrong[0] = -wrong[0]
    with pytest.raises(ValueError, match="control 3: from what was known on 20.* the score is another one.*ridge"):
        _scores(store, own, twice=[fine, model.Twice(fine.day, fine.stored, wrong)])
    with pytest.raises(ValueError, match="not those of 60 sessions"):
        model.gru_twice(year, model.bars(cut, day - 1, day)[0], whole[1], whole[2], day, TINY)


def test_control_3_takes_arrays_as_long_as_those_the_books_are_scored_from(made, whole, evening, monkeypatch):
    """On the card a formula has other last bits in arrays of another length. Here it has, on a processor: what is computed for the day alone is then another number and only told, and arrays
    that are one session short stop the study."""
    store, own, _, _ = made
    day, _, together, bars, cut = evening
    ranks, gru = model.formula_ranks, nets.score_gru
    monkeypatch.setattr(model, "formula_ranks", lambda engine, texts: ranks(engine, texts) + engine.universe.shape[1] / 2 ** 14)
    monkeypatch.setattr(nets, "score_gru", lambda fitted, own, days, *more: gru(fitted, own, days, *more) + own.x.shape[2] / 2 ** 14)
    year = _year(store, own)
    alone = torch.cat([model.own_features(cut, day, day, 1, TEXTS, "cpu"), evening[1][world.FACTORS + len(TEXTS):]])
    fine, said = model.twice_on(year, day, alone, together())
    assert said["inputs"] == len(TEXTS) and said["largest"] > 0
    _, story = model.year_scores(year, whole[2], SMALL, BLOCKS, {"main": model.MODELS["main"]}, twice=[fine])
    assert story["main"][ALONE][fine.day]["ridge"] == int(np.asarray(store["universe"][:, day]).sum())
    raw = model.gru_on(store, whole[1], year.test_days, "cpu", TINY)
    assert model.gru_twice(year, bars, whole[1], raw, day, TINY) == world.STOCKS
    monkeypatch.setattr(model, "beside", lambda window, day, all_=model.beside: all_(window, day)[:-1])
    with pytest.raises(ValueError, match="as long as the stored ones these inputs"):
        model.twice_on(year, day, alone, together())
    with pytest.raises(ValueError, match="as long as the stored ones the score of the GRU"):
        model.gru_twice(year, bars, whole[1], raw, day, TINY)


def test_control_3_sees_a_later_day(made, whole, evening, monkeypatch):
    """A formula, a learner or the GRU that looks one session ahead looks at nothing when the day is the last of its arrays; here the next one holds random numbers."""
    store, own, _, _ = made
    day, alone, together, bars, _ = evening
    year, late = _year(store, own), lambda x: x + torch.cat([x[..., 1:], x[..., -1:]], dim=-1)
    fine, _ = model.twice_on(year, day, alone, together())
    with monkeypatch.context() as patch:
        patch.setattr(model, "formula_ranks", lambda engine, texts, ranks=model.formula_ranks: late(ranks(engine, texts)))
        other = _year(store, own)
        with pytest.raises(ValueError, match="as long as the stored ones these inputs"):
            model.twice_on(other, day, alone, together())
    for where, name in ((model, "line"), (nets, "score_small")):
        with monkeypatch.context() as patch:
            patch.setattr(where, name, lambda fitted, x, plain=getattr(where, name): late(plain(fitted, x)))
            with pytest.raises(ValueError, match="in arrays of the whole year the score of main"):
                _scores(store, own, twice=[fine])
    for ranks in (lambda x, there, plain=model.centred_ranks: tuple(late(a) for a in plain(x, there)),
                  lambda x, there, plain=model.centred_ranks: (plain(x, there)[0] + late(there.float()), there)):                # the ranks of the next day, or who is scored on it
        with monkeypatch.context() as patch:
            patch.setattr(model, "centred_ranks", ranks)
            with pytest.raises(ValueError, match="in arrays of the whole year the score of main"):
                _scores(store, own, twice=[fine])
    with monkeypatch.context() as patch:
        patch.setattr(nets, "score_gru", lambda *given, plain=nets.score_gru: late(plain(*given)))
        raw = model.gru_on(store, whole[1], year.test_days, "cpu", TINY)
        with pytest.raises(ValueError, match="as long as the stored ones the score of the GRU"):
            model.gru_twice(year, bars, whole[1], raw, day, TINY)


def test_control_3_asks_every_model_and_each_learner(made, evening):
    store, own, _, _ = made
    day, alone, together, _, _ = evening
    year = _year(store, own)
    fine, _ = model.twice_on(year, day, alone, together())
    wrong = model.Twice(fine.day, fine.stored, fine.again, fine.place, -fine.together)
    for name, one in model.MODELS.items():
        learners = ".*".join(model.LEARNERS[:3] if one.nets else model.LEARNERS[:2])                  # the GRU has a control of its own
        with pytest.raises(ValueError, match=f"the score of {name} from what was known .*{learners}.*the mean"):
            _scores(store, own, models=[name], twice=[wrong])
    scored, _ = _scores(store, own, models=list(model.MODELS), twice=[fine])
    assert set(model.MODELS) < set(scored)


def test_a_day_before_the_tests_has_a_year_of_training_beside_it(made):
    window = made[0].windows[2019]
    first, last = window.test
    assert list(model.beside(window, first)) == list(model.beside(window, last)) == list(range(first, last + 1))
    early = model.beside(window, window.first + 9)
    assert early[0] == window.first and len(early) == last - first + 1
    with pytest.raises(ValueError, match="neither in the test year"):
        model.beside(window, window.first - 1)


def test_the_store_of_the_control_ends_on_its_day_and_knows_no_label(made, tmp_path):
    store, day = made[0], made[0].windows[2019].test[0] + 3
    known = world.cut(store, day, without=(5,))
    assert known["close"].shape == (world.STOCKS, day + 1) and np.isnan(known["close"][5]).all() and not known["universe"][5].any() and (known["industry"][5] == -1).all()
    np.testing.assert_array_equal(known["close"][6], store["close"][6, :day + 1])
    assert known["market_ret1"].shape == (1, day + 1) and known.windows == store.windows
    for name in ("y5", "exit60"):
        with pytest.raises(KeyError):
            known[name]
    fields = model.Known(store, day, world.fields(store, day)).known
    assert "close" in fields
    for one, days in ((known, [day]), (world.cut(store, day, library=world.values(store, day, tmp_path / "v.parquet")), [day - 1])):
        with pytest.raises(ValueError, match="on the day of the control alone"):                      # never the first round's own ranks
            one.library(np.array(days))
    ranks = world.cut(store, day, library=world.values(store, day, tmp_path / "v.parquet")).ranks
    longer = model.Known(store, day, world.fields(store, day, (5,)), ranks, beyond=5)                       # the same up to the day, and then as many sessions as the study has, of random numbers
    for name in ("close", "universe", "industry", "market_ret1"):
        assert longer[name].dtype == known[name].dtype and longer[name].shape == store[name].shape
        np.testing.assert_array_equal(longer[name][:, :day + 1], known[name])
        assert (longer[name][:, day + 1:] != store[name][:, day + 1:]).any()
    got = longer.library(np.arange(day - 2, day + 3))
    np.testing.assert_array_equal(got[:, :, 2], ranks[:, :, 0])
    assert np.abs(got).max() <= 0.5 and not np.isin(got[:, :, 3], store.library(np.array([day + 1]))[:, :, 0]).all()
    with pytest.raises(ValueError, match="on the day of the control alone"):
        longer.library(np.array([day + 1]))
    with pytest.raises(ValueError, match="do not end"):
        model.Known(store, day - 1, world.fields(store, day))
