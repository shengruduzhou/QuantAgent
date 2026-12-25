"""Training windows, searches, scores and lists of ALPHA_C33 on a small made-up market."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from quantagent.factors.fields import STATES, UNITS, Fields  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402

STOCKS, FEATURES, A_YEAR = 360, 4, 72
SMALL = steps.Size(formulas=40, repetitions=(60, 20, 20), batch=2)


def _sessions() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.concatenate([pd.bdate_range(f"{y}-01-04", periods=A_YEAR) for y in range(2012, 2026)]))


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> steps.Store:
    g, sessions = np.random.default_rng(1), _sessions()
    shape = (STOCKS, len(sessions))
    values = {name: g.normal(size=(1, shape[1]) if name in STATES else shape).astype(np.float32) for name in UNITS}
    values["market_ret1"] = 0.01 * values["market_ret1"]
    values["ret1"] = (g.uniform(0.8, 1.2, (STOCKS, 1)) * values["market_ret1"] + 0.01 * values["ret1"]).astype(np.float32)
    for name in ("market_cap", "turnover", "amount", "volume", "close"):
        values[name] = np.exp(values[name])
    values["on_margin_list"] = np.ones(shape, np.float32)
    values["limit_up"] = (g.random(shape) < 0.01).astype(np.float32)
    symbols = pd.Index([f"{i:06d}.S{'HZ'[i % 2]}" for i in range(STOCKS)])
    out = steps.Store(tmp_path_factory.mktemp("store"))
    out.write(Fields(symbols, sessions, values, g.random(shape) < 0.97, np.tile(np.arange(STOCKS)[:, None] % 5, (1, shape[1])).astype(np.int16),
                     tuple("abcde")))
    for year in range(2016, 2026):
        np.save(out.folder / f"library_{year}.npy", g.normal(size=(FEATURES, STOCKS, A_YEAR)).astype(np.float32))
    day = np.arange(shape[1])
    late = g.integers(0, 3, shape) * (g.random(shape) < 0.05)                                   # some exits come later: a halt
    signal = values["first_half_hour_ret"] - values["twap"] * 0                                 # one field knows something
    for h, noise in ((5, 1.0), (20, 1.5)):
        np.save(out.folder / f"y{h}.npy", (0.5 * signal + noise * g.normal(size=shape)).astype(np.float32))
        np.save(out.folder / f"exit{h}.npy", np.minimum(day + h + 1 + late, shape[1]).astype(np.int32))
    return out


def test_every_test_year_follows_its_training_after_a_gap() -> None:
    sessions = _sessions()
    plan = steps.windows(sessions)
    assert list(plan) == list(range(2019, 2026)) and all(sessions[w.first] == pd.Timestamp("2016-01-04") for w in plan.values())
    for year, w in plan.items():
        assert w.test[0] - w.cutoff == steps.EMBARGO and sessions[w.test[0]].year == year and sessions[w.test[0] - 1].year == year - 1
        assert sessions[w.test[1]].year == year
    assert plan[2025].test[1] == len(sessions) - 2 and plan[2024].test[1] + 1 == plan[2025].test[0]      # the last session can no longer be traded


def test_labels_go_to_their_cells_with_the_later_exit() -> None:
    sessions, symbols = pd.bdate_range("2024-01-01", periods=40), pd.Index(["A", "B"])
    rows = pd.DataFrame({"symbol": ["A", "A", "B", "B", "A", "C"], "trade_date": sessions[[0, 1, 0, 1, 30, 0]], "forward_return_5d": [1.0, 2, 3, 4, 5, 6],
                         "forward_return_20d": [10.0, 20, 30, 40, 50, 60], "eligible_for_training": [True, True, True, False, True, True],
                         "entry_feasible": [True] * 6, "label_end_5d": sessions[[6, 9, 6, 7, 36, 6]], "label_end_20d": sessions[[21, 22, 21, 22, 39, 21]]})
    rows.loc[2, "label_end_20d"] = pd.NaT
    got = steps.label_rows(rows, symbols, sessions)
    assert got["exit5"][0, :2].tolist() == [6, 9] and got["y5"][0, :2].tolist() == [1, 2]                # its own exit is later than the calendar's
    assert np.isnan(got["y5"][1, 1]) and got["y5"][1, 0] == 3                                          # not a training row
    assert np.isnan(got["y20"][1, 0]) and got["exit20"][1, 0] == len(sessions)                         # no exit was issued
    assert np.isnan(got["y20"][0, 30]) and got["y5"][0, 30] == 5                                       # its exit lies after the last session
    with pytest.raises(ValueError, match="two label rows"):
        steps.label_rows(pd.concat([rows, rows.iloc[:1]]), symbols, sessions)


def _found(training: steps.Training):
    search, found = training.search(SMALL)
    return {f.seed: f.judged for f in found}, training.known, training.target


def test_nothing_after_the_cutoff_touches_the_training(store, tmp_path) -> None:
    want, cutoff = _found(steps.Training(store, 2020, "cpu")), store.windows[2020].cutoff
    later = steps.Store(shutil.copytree(store.folder, tmp_path / "later"))
    for name in [*UNITS, "universe", "industry"]:
        x = np.load(later.folder / f"{name}.npy")
        x[:, cutoff + 1:] = 1 if x.dtype != bool else ~x[:, cutoff + 1:]
        np.save(later.folder / f"{name}.npy", x)
    for h in (5, 20):
        y, exit_ = np.load(later.folder / f"y{h}.npy"), np.load(later.folder / f"exit{h}.npy")
        y[exit_ > cutoff] = 1e6
        np.save(later.folder / f"y{h}.npy", y)
    for year in range(2020, 2026):
        np.save(later.folder / f"library_{year}.npy", np.full((FEATURES, STOCKS, A_YEAR), 9, np.float32))
    got = _found(steps.Training(later, 2020, "cpu"))
    assert got[0] == want[0] and torch.equal(got[1], want[1]) and torch.equal(got[2].nan_to_num(9), want[2].nan_to_num(9))


def test_the_target_needs_both_labels_and_the_days_end_with_the_first(store) -> None:
    training = steps.Training(store, 2019, "cpu")
    w, known = training.window, training.target.isfinite()
    assert training.days[-1] + 6 <= w.cutoff < training.days[-1] + 6 + steps.EVERY and (np.diff(training.days) == steps.EVERY).all()
    late = training.days + 21 > w.cutoff
    assert not known[:, late].any() and known[:, ~late].any(0).all()
    assert training.target[:, 0][known[:, 0]].mean().abs() < 1e-6


def test_the_scores_of_a_day_do_not_know_the_days_after(store, tmp_path) -> None:
    texts, w = ["rank(ts_mean(first_half_hour_ret, 5))", "ts_corr(close, volume, 20)"], store.windows[2021]
    want = steps.scoring_features(store, 2021, texts, "cpu")
    assert want.shape == (FEATURES + 2, STOCKS, w.test[1] - w.test[0] + 1)
    cut = w.test[0] + 30
    later = steps.Store(shutil.copytree(store.folder, tmp_path / "later"))
    for name in ("first_half_hour_ret", "close", "volume"):
        x = np.load(later.folder / f"{name}.npy")
        x[:, cut + 1:] = 5
        np.save(later.folder / f"{name}.npy", x)
    got = steps.scoring_features(later, 2021, texts, "cpu")
    assert torch.equal(got[:, :, :31], want[:, :, :31]) and not torch.equal(got, want)
    training = steps.Training(store, 2022, "cpu")                                       # the same day seen from the training side
    at = np.flatnonzero(training.days >= w.test[0])[0]
    torch.testing.assert_close(training.features(texts)[:, :, at], want[:, :, training.days[at] - w.test[0]])


def test_a_card_counts_only_in_the_direction_it_was_written_down(store) -> None:
    training = steps.Training(store, 2021, "cpu")
    right, turned = {"first_half_hour_ret": 1, "ts_mean(closing_amount / amount, 5)": 1}, {"first_half_hour_ret": -1}
    taken, away = training.cards(right, 100)
    assert [(a.text, a.direction) for a in taken] == [("first_half_hour_ret", 1)] and away["t below 3 or against its direction"] == 1
    assert training.cards(turned, 100)[0] == []
    search, found = training.search(SMALL, start=list(right))
    more, _ = training.accept(search, found, above=-9.0, before=taken)
    assert more[0] == taken[0] and "first_half_hour_ret" not in [a.text for a in more[1:]] and len(more) <= 20     # nothing too like it


def test_the_null_gives_one_number_for_each_repetition_and_the_place_grows(store) -> None:
    training = steps.Training(store, 2019, "cpu")
    best = training.null(SMALL, 0)
    assert len(best) == SMALL.batch and np.isfinite(best).all() and best != training.null(SMALL, 1) and best == training.null(SMALL, 0)
    null = {2019: list(np.arange(60.0)), 2022: list(np.arange(100.0, 120)), 2025: list(np.arange(200.0, 220))}
    assert [steps.threshold(null, y) for y in steps.TEST_YEARS] == [57, 57, 57, 116, 116, 116, 215]


def test_the_price_model_uses_no_other_field(store) -> None:
    names = (*steps.PRICES, *STATES)
    assert len(steps.PRICES) == 13 and set(names) <= set(UNITS)
    search, _ = steps.Training(store, 2019, "cpu").search(SMALL, names)
    used = {node.op for text in search.memory for node in steps.parse(text).nodes() if not node.args}
    assert used <= set(names) and used & set(steps.PRICES)


def test_trees_learn_from_known_rows_and_score_every_cell() -> None:
    pytest.importorskip("lightgbm")
    g = torch.Generator().manual_seed(3)
    x = torch.randn(3, 200, 30, generator=g)
    y = x[0] + 0.1 * torch.randn(200, 30, generator=g)
    y[torch.rand(200, 30, generator=g) < 0.2] = float("nan")
    test = torch.randn(3, 200, 4, generator=g)
    got = steps.trees(x, y, test, threads=1)
    assert got.shape == (200, 4) and np.corrcoef(got.ravel(), test[0].ravel())[0, 1] > 0.9


def test_lists_keep_their_limits_and_their_shape_is_measured(store) -> None:
    first, g = store.windows[2019].test[0], np.random.default_rng(5)
    beta = books.betas(store, "cpu")
    assert beta.shape == (STOCKS, store.windows[2025].test[1] - first + 1)
    days = books.signal_days(store, 0)
    assert (days[0] - store.windows[2019].first) % steps.EVERY == 0 and days[0] - first < steps.EVERY
    assert books.signal_days(store, 2)[0] >= first and (books.signal_days(store, 2)[0] - days[0]) % steps.EVERY == 2
    score = np.repeat(g.normal(size=(STOCKS, 1)), beta.shape[1], 1) + 0.3 * g.normal(size=beta.shape)
    book = books.lists(store, score, beta, days[:12], names=60)
    for t, at in book.items():
        there = books.eligible(store, t)
        assert len(at) == 60 and set(at) <= set(there) and not (store["limit_up"][there, t] == 1).any()
        mine, all_ = (np.bincount(store["industry"][s, t], minlength=5) / len(s) for s in (at, there))
        assert np.abs(mine - all_).max() <= 0.05 + 1e-9 and 0.9 <= beta[at, t - first].mean() <= 1.1
    kept = [len(set(a) & set(b)) for a, b in zip(list(book.values()), list(book.values())[1:])]
    assert min(kept) > 30                                                                # held names have a bonus
    shape = books.shape(store, book)
    assert shape["names"] == 60 and shape["name"] == 1 / 60 and shape["industry"] <= 0.26 and shape["capacity"] > 0
    north = store.symbols.str.endswith(".SZ")
    assert north[np.concatenate(list(books.lists(store, score, beta, days[:3], north, names=40).values()))].all()
    rows = books.as_rows(store, book)
    assert len(rows) == 720 and rows["trade_date"].nunique() == 12 and list(rows.columns) == ["trade_date", "symbol", "alpha_score"]
