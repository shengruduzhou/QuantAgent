"""Training windows, searches, scores and lists of ALPHA_C33 on a small made-up market."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from quantagent.data.label_contract import GOLD_DELAY1, write_labels_parquet  # noqa: E402
from quantagent.factors.fields import STATES, UNITS, Fields  # noqa: E402
from quantagent.factors.search import Verdict  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402

STOCKS, FEATURES, A_YEAR = 360, 4, 72
SMALL = steps.Size(formulas=40, repetitions=(60, 20, 20), batch=2)


def _sessions() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.concatenate([pd.bdate_range(f"{y}-01-04", periods=A_YEAR) for y in range(2012, 2026)]))


def _market(g: np.random.Generator) -> Fields:
    sessions = _sessions()
    shape = (STOCKS, len(sessions))
    values = {name: g.normal(size=(1, shape[1]) if name in STATES else shape).astype(np.float32) for name in UNITS}
    values["market_ret1"] = 0.01 * values["market_ret1"]
    values["ret1"] = (g.uniform(0.8, 1.2, (STOCKS, 1)) * values["market_ret1"] + 0.01 * values["ret1"]).astype(np.float32)
    for name in ("market_cap", "turnover", "amount", "volume", "close"):
        values[name] = np.exp(values[name])
    values["on_margin_list"] = np.ones(shape, np.float32)
    values["limit_up"] = (g.random(shape) < 0.01).astype(np.float32)
    symbols = pd.Index([f"{i:06d}.S{'HZ'[i % 2]}" for i in range(STOCKS)])
    return Fields(symbols, sessions, values, g.random(shape) < 0.97, np.tile(np.arange(STOCKS)[:, None] % 5, (1, shape[1])).astype(np.int16))


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> steps.Store:
    g = np.random.default_rng(1)
    market, out = _market(g), steps.Store(tmp_path_factory.mktemp("store"))
    values, shape = market.values, market.universe.shape
    out.write(market)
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


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    """The store made from files: the true returns count stock and session, so that every value can be told apart."""
    market, folder = _market(np.random.default_rng(2)), tmp_path_factory.mktemp("files")
    days = market.sessions[market.sessions >= "2016-01-04"]
    rows = pd.MultiIndex.from_product([market.symbols, days.append(pd.bdate_range("2025-09-01", periods=30))], names=["symbol", "trade_date"]).to_frame(index=False)
    number = market.symbols.get_indexer(rows["symbol"]) + rows["trade_date"].dt.dayofyear / 1000
    later = rows["trade_date"] > steps.LAST_DAY
    table = rows.assign(eligible_for_training=True, entry_feasible=True, **{f"forward_return_{h}d": np.where(later, 1e9, number + h) for h in (5, 20)},
                        **{f"label_end_{h}d": rows["trade_date"] + pd.offsets.BDay(h + 1) for h in (5, 20)})
    write_labels_parquet(table, folder / "labels.parquet", convention=GOLD_DELAY1)
    rows.assign(f1=number, f2=-number).to_parquet(folder / "library.parquet")
    patch, seen = pytest.MonkeyPatch(), []
    patch.setattr(steps.market_fields, "load", lambda data, flows, first, last, calendar: calendar.name == "days.parquet" and market)
    keep = steps.label_rows
    patch.setattr(steps, "label_rows", lambda rows, *a: seen.append(rows) or keep(rows, *a))
    out = {}
    for name, seed in (("real", None), ("made up", 3)):
        out[name] = steps.Store(folder / name.replace(" ", "_"))
        steps.fill(out[name], folder, folder, folder / "labels.parquet", {folder / "library.parquet": ["f1", "f2"]}, folder / "days.parquet", seed)
    patch.undo()
    return market, out, seen


def test_the_store_holds_the_labels_up_to_the_last_day_only(filled) -> None:
    market, stores, seen = filled
    assert seen[0]["trade_date"].max() <= pd.Timestamp(steps.LAST_DAY) and len(seen[0]) == STOCKS * (market.sessions >= "2016-01-04").sum()
    y5, day = stores["real"]["y5"], int(market.sessions.searchsorted(pd.Timestamp("2020-02-03")))
    assert np.allclose(y5[:, day], np.arange(STOCKS) + market.sessions[day].dayofyear / 1000 + 5) and np.isnan(y5[:, 0]).all()
    assert stores["real"].symbols.equals(market.symbols) and stores["real"].sessions.equals(market.sessions)
    ranks = stores["real"].library(np.array([day]))
    assert ranks.shape == (2, STOCKS, 1) and np.array_equal(np.argsort(ranks[0, :, 0], kind="stable")[-5:] > STOCKS // 2, [True] * 5)
    assert (ranks[:, ~market.universe[:, day], 0] == 0).all()


def test_a_rehearsal_holds_no_real_return(filled) -> None:
    market, stores, seen = filled
    assert seen[1][["forward_return_5d", "forward_return_20d"]].abs().max(axis=None) < 10           # the true ones run to 380
    y, known = stores["made up"]["y5"], np.where(market.universe, market.values[steps.PLANTED], np.nan)
    days = np.flatnonzero(np.isfinite(y).any(0))
    links = [pd.Series(y[:, d]).corr(pd.Series(known[:, d])) for d in days]
    assert 0.06 < np.mean(links) < 0.14


def test_one_year_gives_five_models_with_a_score_in_every_cell(store, monkeypatch) -> None:
    inputs = []
    monkeypatch.setattr(steps, "trees", lambda x, y, test: inputs.append(len(x)) or test[0].numpy())
    null = {2019: [0.0] * 60, 2022: [9.0] * 20, 2025: [9.0] * 20}                                # what comes from later windows would let nothing through
    found, scores = steps.models(store, 2020, null, {"first_half_hour_ret": 1, "ts_mean(closing_amount / amount, 5)": 1}, SMALL, "cpu")
    w = store.windows[2020]
    assert set(scores) == {"main", "prices", "library", "cards", "ridge"} and found["above"] == 0.0
    assert {s.shape for s in scores.values()} == {(STOCKS, w.test[1] - w.test[0] + 1)} and all(np.isfinite(s).all() for s in scores.values())
    texts = {m: [a["text"] for a in found[m]["accepted"]] for m in ("main", "prices", "cards")}
    assert texts["cards"][0] == "first_half_hour_ret" and all(len(t) <= 20 for t in texts.values())
    assert inputs == [FEATURES + n for n in (0, len(texts["main"]), len(texts["prices"]), len(texts["cards"]))]
    there = store["universe"][:, w.test[0]:w.test[1] + 1]
    first = pd.DataFrame(np.where(there, store.library(np.arange(w.test[0], w.test[1] + 1))[0], np.nan)).rank().to_numpy()
    first = np.nan_to_num(first / there.sum(0) - (there.sum(0) + 1) / (2 * there.sum(0)))            # what the stand-in for the trees says
    assert np.allclose(2 * scores["main"] - scores["ridge"], first, atol=1e-5) and (scores["main"][~there] == 0).all()
    signal = store["first_half_hour_ret"][:, w.test[0]:w.test[1] + 1]
    links = {m: np.mean([np.corrcoef(s[:, d], signal[:, d])[0, 1] for d in range(s.shape[1])]) for m, s in scores.items()}
    assert links["cards"] > 0.55 and abs(links["library"]) < 0.1                                     # the known one uses it, the other cannot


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
    assert got[0] == want[0] and all(map(torch.equal, got[1], want[1])) and torch.equal(got[2].nan_to_num(9), want[2].nan_to_num(9))


def test_a_mixture_of_library_factors_is_no_news(store) -> None:
    """Formulas are judged on 5 days: what the library says of 5 days, and of both horizons together, is taken out first."""
    training = steps.Training(store, 2019, "cpu")
    judge, (both, short) = training.judge, training.known
    for blend in (both, short):
        ranks = steps.centred_ranks(blend, judge.scored)[0]
        left = ranks - torch.einsum("dsk,dk->sd", judge.base, torch.einsum("dsk,sd->dk", judge.base, ranks))
        assert ranks.abs().max() > 0.4 and left.abs().max() < 1e-3
    assert not torch.allclose(both, short, rtol=0.05)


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


def test_the_null_searches_as_much_as_the_search_itself(store, monkeypatch) -> None:
    calls = []

    class Watched(steps.Search):
        def __init__(self, judge, names, *, limit, states):
            super().__init__(judge, names, limit=limit, states=states)
            calls.append([limit, sorted(names), sorted(states)])

        def run(self, seeds, signs, start=()):
            calls[-1] += [tuple(seeds), signs.shape, tuple(start)]
            return [steps.Found(seed, row, {"rank(ret1)": 1.0}) for row in signs for seed in seeds]

    monkeypatch.setattr(steps, "Search", Watched)
    training = steps.Training(store, 2019, "cpu")
    training.null(steps.Size(), 0)
    training.search(steps.Size())
    days = len(training.days)
    assert calls[0][:4] == calls[1][:4] == [20_000, sorted(UNITS), sorted(STATES), (1, 2, 3)] and calls[0][5] == calls[1][5] == ()
    assert calls[0][4] == (10, days) and calls[1][4] == (1, days)


def test_a_card_needs_a_t_value_of_three(store) -> None:
    training = steps.Training(store, 2019, "cpu")
    days, g = len(training.days), np.random.default_rng(3)
    noise = g.normal(size=days)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    level = {"rank(ret1)": 2.9, "rank(turnover)": 3.1, "rank(volume)": -3.1}                 # its t value; the last is written down the other way
    training.judge = lambda formula: steps_verdict(noise / days ** 0.5 + level[formula.text] / days)
    monkeyed = []
    training.accept = lambda search, found, above: (monkeyed.append(sorted(found[0].judged)) or [], {})
    training.cards({"rank(ret1)": 1, "rank(turnover)": 1, "rank(volume)": -1})
    assert monkeyed == [["rank(turnover)", "rank(volume)"]]


def steps_verdict(daily):
    return Verdict(daily.astype(np.float32), 0.99, 1.0, 360)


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
    shape = books.shape(store, book)
    assert shape["names"] == 60 and shape["name"] == 1 / 60 and shape["industry"] <= 0.26
    least = [np.nanmean(store["amount"][at, t - 19:t + 1], axis=1).min() * 0.1 * 60 for t, at in book.items()]
    assert shape["capacity"] == pytest.approx(np.quantile(least, 0.1)) and shape["capacity"] < np.median(least)
    slow = books.random_scores((400, 50), 1)
    assert np.array_equal(slow, books.random_scores((400, 50), 1)) and 0.9 < np.corrcoef(slow[:, 20], slow[:, 21])[0, 1] < 0.99 and abs(slow.std() - 1) < 0.05
    rows = books.as_rows(store, book)
    assert len(rows) == 720 and rows["trade_date"].nunique() == 12 and list(rows.columns) == ["trade_date", "symbol", "alpha_score"]


def test_a_list_knows_its_own_day_only_and_prefers_what_is_held(store) -> None:
    g, beta = np.random.default_rng(6), books.betas(store, "cpu")
    first, days = store.windows[2019].test[0], books.signal_days(store, 0)[:8]
    score = g.normal(size=beta.shape)                                                       # another order every day
    book = books.lists(store, score, beta, days, names=60)
    others = np.setdiff1d(np.arange(beta.shape[1]), days - first)
    changed = [x.copy() for x in (score, beta)]
    changed[0][:, others], changed[1][:, others] = g.normal(size=(STOCKS, len(others))), np.nan
    again = books.lists(store, *changed, days, names=60)
    assert all(np.array_equal(book[t], again[t]) for t in book)
    kept = [len(set(a) & set(b)) for a, b in zip(list(book.values()), list(book.values())[1:])]
    assert np.mean(kept) > 20                                                               # without the bonus 60 of 350 meet 10 times by chance


def test_a_stock_without_a_measured_turnover_is_in_no_list(store, tmp_path) -> None:
    other = steps.Store(shutil.copytree(store.folder, tmp_path / "other"))
    day = int(books.signal_days(other, 0)[3])
    there, amount = books.eligible(other, day), np.load(other.folder / "amount.npy")
    never, nothing, once = there[:3]
    amount[never, day - 19:day + 1] = amount[once, day - 19:day] = np.nan
    amount[nothing, day - 19:day + 1] = 0
    np.save(other.folder / "amount.npy", amount)
    now = books.eligible(other, day)
    assert set(there) - set(now) == {never, nothing} and np.isfinite(books.shape(other, {day: now})["capacity"])


def test_a_name_the_evaluator_would_drop_is_counted(tmp_path) -> None:
    days = pd.bdate_range("2024-01-01", periods=2)
    panel = pd.DataFrame({"symbol": list("ABCDE") * 2, "trade_date": np.repeat(days, 5), "is_suspended": False, "is_st": False, "is_limit_up": False,
                          "buy_excluded": [False, True, False, False, False] * 2})
    panel.loc[2, "is_limit_up"], panel.loc[8, "is_st"] = True, True                       # C on the first day, D on the second
    panel.to_parquet(tmp_path / "with.parquet")
    rows = pd.DataFrame({"symbol": list("ABCDEF"), "trade_date": days[0]})
    assert books.not_bought(rows, tmp_path / "with.parquet") == 3                          # B, C and F, which has no row
    assert books.not_bought(rows.iloc[[0, 3, 4]], tmp_path / "with.parquet") == 0
    panel.drop(columns="buy_excluded").to_parquet(tmp_path / "without.parquet")            # a panel that does not say it is no panel for the study
    with pytest.raises(Exception, match="buy_excluded"):
        books.not_bought(rows, tmp_path / "without.parquet")
