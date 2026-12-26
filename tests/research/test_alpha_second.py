"""The second round of the factor study: the items, the long label, the control without them and the limit on the styles."""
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

from quantagent.data.ashare.execution_panel import GAP_NO_TRADE, GAP_TRADED  # noqa: E402
from quantagent.data.ashare.gold_bridge import build_labels, carry_no_trade_prices, no_trade_mask  # noqa: E402
from quantagent.factors.company_fields import arrays  # noqa: E402
from quantagent.portfolio.limited_selection import NoList, centred_percentile  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import alpha_second as second  # noqa: E402
from quantagent.research import alpha_steps as steps  # noqa: E402
from tests.research.test_alpha_steps import FEATURES, STOCKS, store  # noqa: E402,F401  the made-up market of the first round

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import alpha_c34 as runner  # noqa: E402

A, B = second.DESIGNS["EFFECTIVE"], second.DESIGNS["CANNOT TELL"]
ACCEPTED = ["first_half_hour_ret", "rank(ts_mean(twap / close, 5))"]


@pytest.fixture
def table(store):  # noqa: F811
    """Company items as in the daily table: one row for each stock and session, every value of its own."""
    g, (stocks, sessions) = np.random.default_rng(11), store["universe"].shape
    rows = pd.MultiIndex.from_product([store.symbols, store.sessions], names=["symbol", "trade_date"]).to_frame(index=False)
    for name in second.ITEMS:
        rows[name] = np.where(g.random(len(rows)) < 0.1, np.nan, g.normal(size=len(rows)))
    quarter = pd.to_datetime(g.choice(["2015-03-31", "2015-12-31", "2016-03-31"], len(rows), p=[0.3, 0.3, 0.4]))       # one quarter of two years
    return rows.assign(report_period=quarter, report_overdue=0.0, days_since_report=1.0)


def add(out, table, registered):
    return second.add_items(out, arrays(table, out.symbols, out.sessions), second.quarters(table, out.symbols, out.sessions), registered)


@pytest.fixture
def more(store, table, tmp_path):  # noqa: F811
    out = second.WithItems(store.folder, tmp_path / "more")
    said = add(out, table, month_ends(table))
    assert said["values compared with the registered test"] == said["of"] == month_ends(table)[list(second.ITEMS)].notna().sum().sum()
    shape = store["universe"].shape
    late, day = np.random.default_rng(12).integers(0, 3, shape), np.arange(shape[1])
    out.add("y60", (2 * out["roe_q"] + np.random.default_rng(13).normal(size=shape)).astype(np.float32))
    out.add("exit60", np.minimum(day + 61 + late, shape[1]).astype(np.int32))
    return out


def month_ends(table: pd.DataFrame) -> pd.DataFrame:
    last = table.groupby(table["trade_date"].dt.to_period("M"))["trade_date"].max()
    return table[table["trade_date"].isin(last)].sample(frac=1, random_state=1).reset_index(drop=True)


def first_round(store, year):  # noqa: F811
    return steps.scores(steps.Training(store, year, "cpu"), {"main": ACCEPTED})


def test_without_the_items_the_scores_of_the_first_round_come_out_again(store, more, tmp_path) -> None:  # noqa: F811
    before = first_round(store, 2020)
    got, control = second.year_scores(more, 2020, ACCEPTED, before, A, "cpu")
    assert control == {m: {"same": 1.0, "largest": 0.0} for m in ("main", "ridge")} and set(got) == {"main", "flags"}
    assert got["main"].shape == before["main"].shape and np.abs(got["main"] - before["main"]).max() > 0.01        # the items do change them
    assert np.abs(got["flags"] - before["main"]).max() > 0.001 and np.abs(got["flags"] - got["main"]).max() > 0.01
    other = second.WithItems(more.folder, shutil.copytree(more.more, tmp_path / "other"))
    for name in second.ITEMS:
        other.add(name, np.where(np.isfinite(more[name]), -np.asarray(more[name]), np.nan).astype(np.float32))
    again, _ = second.year_scores(other, 2020, ACCEPTED, before, A, "cpu")
    assert np.array_equal(again["flags"], got["flags"]) and not np.array_equal(again["main"], got["main"])         # it sees no value of an item
    for model in before:                                         # one of the two blends is enough to stop
        other = {**before, model: np.roll(before[model], 1, axis=0)}
        with pytest.raises(ValueError, match="not those of the first round"):
            second.year_scores(more, 2020, ACCEPTED, other, A, "cpu")
    with pytest.raises(ValueError, match="not those of the first round"):                                         # another formula
        second.year_scores(more, 2020, ACCEPTED[:1], before, A, "cpu")


def test_the_constants_are_the_registered_ones() -> None:
    assert (second.STYLE_SLACK, second.SMALLEST, books.TILT_GAP) == (0.05, 30, 1e-3)
    assert second.DESIGNS == {"EFFECTIVE": second.Design((5, 20), False), "CANNOT TELL": second.Design((20, 60), True)}
    assert (second.SAME, second.SAME_SHARE, second.SAME_AT_MOST, second.DIGITS, second.COMPARED) == (1e-5, 0.999, 0.01, 1e-5, 0.95)


def test_each_model_gets_the_columns_the_text_names(monkeypatch) -> None:
    given, same = [], np.zeros((4, 3))
    monkeypatch.setattr(second, "Training", lambda store, year, device, horizons=(5, 20): horizons)
    monkeypatch.setattr(second, "scores", lambda training, texts: given.append((training, {k: list(v) for k, v in texts.items()})) or dict.fromkeys([*texts, "ridge"], same))
    places, flags = ["earnings_yield_q", "roe_q", "roa_change_4q"], ["missing_earnings_yield_q", "missing_roe_q", "missing_roa_change_4q"]
    control, own = {"main": ACCEPTED}, {"second": [*ACCEPTED, *places, *flags], "flags": [*ACCEPTED, *flags]}
    for design in (A, B):
        second.year_scores(None, 2020, ACCEPTED, {"main": same, "ridge": same}, design, "cpu")
    assert given == [((5, 20), control | own), ((5, 20), control), ((20, 60), own)]


def test_a_few_cells_a_rank_apart_are_the_same_scores_and_more_are_not() -> None:
    want, few = np.zeros((1000, 10)), np.zeros((1000, 10))
    few[0, :9] = 2e-4
    assert second.differences(few, want)["same"] >= second.SAME_SHARE and second.differences(few, want)["largest"] <= second.SAME_AT_MOST
    few[1] = 2e-4
    assert second.differences(few, want)["same"] < second.SAME_SHARE


def test_the_second_design_learns_from_the_long_labels_and_still_has_the_control(store, more) -> None:  # noqa: F811
    before = first_round(store, 2021)
    short, _ = second.year_scores(more, 2021, ACCEPTED, before, A, "cpu")
    long, control = second.year_scores(more, 2021, ACCEPTED, before, B, "cpu")
    assert control["main"]["largest"] == 0.0
    w = store.windows[2021]
    item = more["roe_q"][:, w.test[0]:w.test[1] + 1]
    there = store["universe"][:, w.test[0]:w.test[1] + 1] & np.isfinite(item)
    link = {k: np.mean([np.corrcoef(s["main"][there[:, d], d], item[there[:, d], d])[0, 1] for d in range(item.shape[1])]) for k, s in (("5, 20", short), ("20, 60", long))}
    assert link["20, 60"] > 0.4 and abs(link["5, 20"]) < 0.25                               # only the long label knows this item


def test_nothing_after_the_cutoff_or_after_the_day_touches_the_scores(store, more, tmp_path) -> None:  # noqa: F811
    w, before = store.windows[2021], first_round(store, 2021)
    want, _ = second.year_scores(more, 2021, ACCEPTED, before, B, "cpu")
    later, cut = second.WithItems(store.folder, shutil.copytree(more.more, tmp_path / "later")), w.test[0] + 30
    for name in second.ITEMS:
        x = np.array(later[name])
        later.add(f"missing_{name}", np.where(np.arange(x.shape[1]) <= cut, later[f"missing_{name}"], 0).astype(np.float32))
        x[:, w.cutoff + 1:w.test[0]] = 7
        x[:, cut + 1:] = np.random.default_rng(4).normal(size=x[:, cut + 1:].shape)
        later.add(name, x)
    y = np.array(later["y60"])
    y[np.asarray(later["exit60"]) > w.cutoff] = 1e6
    later.add("y60", y)
    got, _ = second.year_scores(later, 2021, ACCEPTED, before, B, "cpu")
    assert np.array_equal(got["main"][:, :31], want["main"][:, :31]) and not np.array_equal(got["main"], want["main"])
    training = steps.Training(more, 2021, "cpu", B.horizons)
    known = training.target.isfinite().numpy()
    exits = np.maximum(more["exit20"][:, training.days], more["exit60"][:, training.days])
    assert known.any(0)[:-20].all() and exits[known].max() <= w.cutoff and training.days[known.any(0)][-1] + 61 <= w.cutoff


def test_an_item_is_a_place_among_reports_of_the_same_quarter_beside_a_flag(more, table) -> None:
    w = more.windows[2020]
    x, flag = steps.scoring_features(more, 2020, ["roe_q", "missing_roe_q"], "cpu")[FEATURES:].numpy()
    for d in (0, 40):
        day = table[table["trade_date"].eq(more.sessions[w.test[0] + d])].set_index("symbol").loc[more.symbols]
        there, known = more["universe"][:, w.test[0] + d], day["roe_q"].notna().to_numpy()
        place = pd.Series(np.nan, day.index)
        for _, own in day[there & known].groupby("report_period"):
            place[own.index] = (own["roe_q"].rank() - 0.5) / len(own) - 0.5
        assert np.allclose(x[there & known, d], centred_percentile(place.to_numpy()[there & known]), atol=1e-6)
        assert (x[~(there & known), d] == 0).all() and (flag[~there, d] == 0).all()
        assert len(np.unique(flag[there & ~known, d])) == 1 and flag[there & ~known, d].min() > 0.4 > 0 > flag[there & known, d].max()


def test_too_small_a_group_is_in_the_middle_and_large_values_count_by_their_order(store, tmp_path, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(second, "SMALLEST", 4)
    day, u = store.sessions[-3], store["universe"][:, -3]
    names, (row, column) = store.symbols[u][:6], np.nonzero(store["universe"])
    table = pd.DataFrame({"symbol": store.symbols[row], "trade_date": store.sessions[column], "report_period": pd.NaT, "report_overdue": np.nan, "days_since_report": 1.0, **dict.fromkeys(second.ITEMS, np.nan)})
    known = table["trade_date"].eq(day) & table["symbol"].isin(names)
    table.loc[known, "report_period"] = pd.to_datetime(["2025-03-31"] * 5 + ["2025-06-30"]).to_numpy()
    table.loc[known, "report_overdue"] = 0.0
    for n in second.ITEMS:
        table.loc[known, n] = [1.0, 2.0, 5000.0, -9000.0, np.nan, 7.0]
    out, five = second.WithItems(store.folder, tmp_path / "few"), second.WithItems(store.folder, tmp_path / "five")
    add(out, table, table)
    at = store.symbols.get_indexer(names)
    assert out["roe_q"][at, -3].tolist()[:4] == [-0.125, 0.125, 0.375, -0.375] and np.isnan(out["roe_q"][at[4], -3]) and out["roe_q"][at[5], -3] == 0
    assert out["missing_roe_q"][at, -3].tolist() == [0, 0, 0, 0, 1, 0] and np.isnan(out["missing_roe_q"][~u, -3]).all()
    share = second.coverage(out)["roe_q"]
    monkeypatch.setattr(second, "SMALLEST", 5)                    # four values are too few now: the middle, and not missing
    said = add(five, table, table)["share of the values in too small a group"]
    assert five["roe_q"][at, -3].tolist()[:4] == [0, 0, 0, 0] and np.isnan(five["roe_q"][at[4], -3]) and five["missing_roe_q"][at, -3].tolist() == [0, 0, 0, 0, 1, 0]
    assert said["roe_q"] == 1.0
    assert set(share) == {"year", "years since listing, 3 for more", "industry"} and share["year"][2024] == 0


def test_an_overdue_report_has_no_values_and_blanks_are_no_difference(store, table, tmp_path) -> None:  # noqa: F811
    late = np.random.default_rng(3).random(len(table)) < 0.02
    flagged, folder = table.assign(report_overdue=late.astype(float)), store.folder
    with pytest.raises(ValueError, match="overdue"):
        add(second.WithItems(folder, tmp_path / "one"), flagged, month_ends(table))
    flagged.loc[late, list(second.ITEMS)] = np.nan
    said = add(second.WithItems(folder, tmp_path / "two"), flagged, month_ends(table))
    assert 0.95 * said["of"] < said["values compared with the registered test"] < said["of"]
    flagged.loc[np.random.default_rng(4).random(len(table)) < 0.1, list(second.ITEMS)] = np.nan      # too much is gone to say anything
    with pytest.raises(ValueError, match="can be compared"):
        add(second.WithItems(folder, tmp_path / "three"), flagged, month_ends(table))


def _late(table):
    return table.assign(**{c: table.groupby("symbol")[c].shift(1) for c in second.ITEMS})


def _early(table):
    return table.assign(**{c: table.groupby("symbol")[c].shift(-1) for c in second.ITEMS})


def _restated(table):
    """One company's return on equity as it was corrected later, on the days of one report."""
    of = table["symbol"].eq(table["symbol"].iloc[0]) & table["trade_date"].between("2019-01-01", "2019-04-30")
    return table.assign(roe_q=table["roe_q"].where(~of, table["roe_q"] * 0.9))


@pytest.mark.parametrize("wrong", [_late, _early, _restated])
def test_an_item_of_another_session_or_a_restated_one_is_refused(store, table, tmp_path, wrong) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="values differ from the first published values"):
        add(second.WithItems(store.folder, tmp_path / "wrong"), wrong(table), month_ends(table))


def test_a_last_digit_is_no_other_value_and_a_ten_thousandth_is(store, table, tmp_path) -> None:  # noqa: F811
    more = [second.WithItems(store.folder, tmp_path / n) for n in "ab"]
    said = add(more[0], table.assign(roe_q=table["roe_q"] * (1 + 9e-6)), month_ends(table))
    assert 8e-6 < said["largest relative difference"] < second.DIGITS
    with pytest.raises(ValueError, match="values differ"):
        add(more[1], table.assign(roe_q=table["roe_q"] * (1 + 1e-4)), month_ends(table))


# -- labels --------------------------------------------------------------------------------------

def _bars() -> pd.DataFrame:
    """Four stocks: one simple, one with a split and days without a trade, one with a halt that left no bars, one that leaves the exchange."""
    days, g = pd.bdate_range("2025-01-02", "2025-12-31"), np.random.default_rng(5)
    parts = []
    for n, symbol in enumerate(("000001.SZ", "000002.SZ", "600003.SH", "600004.SH")):
        f = pd.DataFrame({"symbol": symbol, "trade_date": days, "close": 10 * np.exp(np.cumsum(g.normal(0, 0.02, len(days)))), "volume": 1e6, "adjust_factor": 1.0,
                          "gap_classification": GAP_TRADED})
        if n == 1:
            f.loc[f.index >= 50, "adjust_factor"] = 2.0
            f.loc[48:52, ["volume", "gap_classification"]] = [0.0, GAP_NO_TRADE]
        if n == 2:
            f.loc[30:44, ["volume", "gap_classification"]] = [np.nan, "SUSPENDED"]                 # the panel fills these in; they are no rows of the labels
        parts.append(f if n < 3 else f.iloc[:100])
    return pd.concat(parts, ignore_index=True)


def _stored(bars: pd.DataFrame) -> pd.DataFrame:
    """As the certified build makes them, from every bar it has, whatever its date."""
    own = bars[bars["gap_classification"].ne("SUSPENDED")].reset_index(drop=True)
    own["close"] *= own["adjust_factor"]
    own = carry_no_trade_prices(own, no_trade_mask(own[["volume"]]))
    made, _ = build_labels(own[["symbol", "trade_date", "close"]], horizons=(5, 20), allow_unmeasured_limit_up=True, last_exit=pd.Timestamp(steps.LAST_DAY))
    return made.loc[made["trade_date"] <= steps.LAST_DAY, ["symbol", "trade_date", "forward_return_20d", "label_end_20d"]].iloc[::3].reset_index(drop=True)


def test_the_long_label_follows_the_rule_of_the_stored_ones() -> None:
    bars = _bars()
    stored, readable = _stored(bars), bars[bars["trade_date"] <= steps.LAST_DAY]
    same = second.long_labels(readable, stored, 20)
    pd.testing.assert_frame_equal(same, stored)                                                    # the horizon the build has too
    got = second.long_labels(readable, stored)
    assert list(got.columns) == [*stored.columns, "forward_return_60d", "label_end_60d"] and got[stored.columns].equals(stored)
    for symbol, own in bars[bars["gap_classification"].ne("SUSPENDED")].groupby("symbol"):
        own = own.reset_index(drop=True)
        price = (own["close"] * own["adjust_factor"]).where(own["volume"] > 0).ffill()
        for row in got[got["symbol"].eq(symbol)].itertuples():
            r = int(own.index[own["trade_date"].eq(row.trade_date)][0])
            if r + 61 < len(own) and own["trade_date"][r + 61] <= pd.Timestamp(steps.LAST_DAY):
                assert row.label_end_60d == own["trade_date"][r + 61] and row.forward_return_60d == pytest.approx(price[r + 61] / price[r + 1] - 1)
            else:                                                # it would end after the last day that may be read, or the stock has left
                assert np.isnan(row.forward_return_60d) and pd.isna(row.label_end_60d)
    assert got["forward_return_60d"].notna().any() and got["forward_return_60d"].isna().sum() > stored["forward_return_20d"].isna().sum()


def test_a_stored_label_that_does_not_come_out_again_stops_the_step() -> None:
    bars = _bars()
    stored, readable = _stored(bars), bars[bars["trade_date"] <= steps.LAST_DAY]
    wrong = {"value": stored.assign(forward_return_20d=stored["forward_return_20d"].where(stored.index != 7, 0.5)),
             "exit": stored.assign(label_end_20d=stored["label_end_20d"].where(stored.index != 7, stored["label_end_20d"][8])),
             "one more": pd.concat([stored, stored.iloc[:1].assign(trade_date=pd.Timestamp("2025-01-04"))], ignore_index=True)}
    for name, frame in wrong.items():
        with pytest.raises(ValueError, match="labels of 20 sessions differ"):
            second.long_labels(readable, frame)
    for kind in ("SUSPENDED", GAP_NO_TRADE):                     # a row too many or too few moves every exit
        other = readable.assign(gap_classification=readable["gap_classification"].where(~readable["gap_classification"].eq(kind), GAP_TRADED if kind == "SUSPENDED" else "SUSPENDED"))
        with pytest.raises(ValueError, match="labels of 20 sessions differ"):
            second.long_labels(other, stored)


def test_the_days_of_a_book_run_from_the_session_after_the_first_signal_to_the_one_after_the_last(store, monkeypatch) -> None:  # noqa: F811
    last = len(store.sessions) - 1
    for signals, ends in (([100, 105, 110], (101, 111)), ([100, last - 6, last - 1], (101, last)), ([100, last - 5, last], (101, last - 4))):       # the last one is not traded
        monkeypatch.setattr(second, "signal_days", lambda store, phase, found=signals: np.array(found) if phase == 2 else None)
        assert second.valued(store, 2).equals(store.sessions[ends[0]:ends[1] + 1])


# -- the limit on the styles -------------------------------------------------------------------------

def test_every_list_keeps_the_limit_on_the_styles(store) -> None:  # noqa: F811
    first, days, beta = store.windows[2019].test[0], books.signal_days(store, 0)[:10], books.betas(store, "cpu")
    values = second.styles(store, "cpu")
    assert set(values) == {"volatility", "turnover", "momentum"} and all(x.shape == beta.shape for x in values.values())
    end = store.windows[2019].test[0] + 3
    returns = store["ret1"][:, end - 59:end + 1].astype(float)
    assert np.allclose(values["volatility"][:, 3], np.where(store["universe"][:, end], returns.std(1, ddof=1), np.nan), equal_nan=True, rtol=1e-4)
    assert np.allclose(values["momentum"][:, 3], np.where(store["universe"][:, end], store["close"][:, end - 20] / store["close"][:, end - 250], np.nan), equal_nan=True, rtol=1e-5)
    score = -sum(np.column_stack([centred_percentile(x[:, d]) for d in range(x.shape[1])]) for x in values.values())             # leans on all three
    free = books.lists(store, score, beta, days, names=60)
    kept = books.lists(store, score, beta, days, names=60, tilts=values, slack=0.10)
    assert min(second.largest_tilts(store, free, values).values()) > 0.15
    tilts = second.largest_tilts(store, kept, values)
    daily = second.tilts(store, kept, values)
    assert all(len(daily[name]) == len(kept) and np.abs(daily[name]).max() == tilts[name] for name in tilts)
    assert 0.09 < max(tilts.values()) <= 0.10 + 1e-9
    for t, at in kept.items():                                   # counted again by hand, for one of them
        there = books.eligible(store, t)
        rank = pd.Series(values["turnover"][there, t - first]).rank(pct=True)
        assert abs(rank[np.isin(there, at)].mean() - rank.mean()) <= 0.10 + 1e-9 and len(at) == 60
    with pytest.raises(NoList):
        books.lists(store, score, beta, days, names=60, tilts={"one": np.where(np.arange(STOCKS)[:, None] < 350, 0.0, 1.0) * np.ones(beta.shape), "other": -values["turnover"]},
                    slack=-0.01)


def test_a_verdict_has_one_design() -> None:
    assert second.DESIGNS == {"EFFECTIVE": second.Design((5, 20), False), "CANNOT TELL": second.Design((20, 60), True)}


# -- the steps of the runner on the made-up market ---------------------------------------------------

@pytest.mark.parametrize("seed", [None, 5])
def test_the_store_and_a_year_are_made_from_what_the_loader_gives(store, table, tmp_path, monkeypatch, seed) -> None:  # noqa: F811
    """``make_store`` and ``make_year`` themselves; only the readers of the real files are replaced. ``seed`` None: the labels of the study."""
    first, asked, year = tmp_path / "first", [], 2020
    shutil.copytree(store.folder, first / "store")
    runner.keep_json(first / f"sealed/found/{year}.json", {"main": {"accepted": [{"text": t} for t in ACCEPTED]}, "prices": {"accepted": [{"text": "rank(ret1)"}]}})
    runner.keep(first / f"sealed/scores/{year}.npz", lambda p: np.savez(p, **first_round(store, year), prices=np.ones(3)))
    names = [str(p.relative_to(first)) for p in first.rglob("*") if p.is_file()]
    runner.keep_json(first / "pins.json", {"verdict": "CANNOT TELL", "record_hash": "r", "files": {name: runner.hash_file(first / name) for name in names}})
    for name, rows in (("ITEMS", table), ("REGISTERED", month_ends(table))):
        monkeypatch.setattr(runner, name, tmp_path / f"{name}.parquet")
        rows.to_parquet(tmp_path / f"{name}.parquet")
    inputs = {f"panel from {day}": f"sha of {day}" for day in runner.fields.PANELS}
    monkeypatch.setattr(runner.Study, "made_from", {"inputs": inputs})
    monkeypatch.setattr(runner.Study, "design", B)
    monkeypatch.setattr(runner.company, "load", lambda *args, **how: asked.append((args, how)) or arrays(table, args[1], args[2]))
    g = np.random.default_rng(6)
    bars = table.loc[table["trade_date"] >= steps.TRAINING_FROM, ["symbol", "trade_date"]].assign(volume=1e6, adjust_factor=1.0, gap_classification=GAP_TRADED)
    bars["close"] = 10 * np.exp(pd.Series(g.normal(0, 0.02, len(bars)), bars.index).groupby(bars["symbol"]).cumsum())
    labels = _stored(bars.reset_index(drop=True))
    asked_for = []
    monkeypatch.setattr(second, "panel_rows", lambda data, start, end, columns: asked_for.append((start, end)) or bars[columns].reset_index(drop=True))
    monkeypatch.setattr(second, "read_labelled", lambda path, columns, filters: labels.assign(eligible_for_training=True, entry_feasible=True))
    study = runner.Study(SimpleNamespace(rehearsal=5, ledger=tmp_path / "ledger.jsonl", out=tmp_path / "out", first=first, device="cpu", made_from=None, command="step", because=None, name=None))
    study.rehearsal = seed

    study.make_store()
    (args, how), = asked                                          # every sha256 is the loader's own: none is handed over, and none is switched off
    assert how == {} and len(args) == 5 and args[0] == runner.first.DATA and args[1].equals(store.symbols) and args[2].equals(store.sessions)
    assert np.array_equal(args[3], store["universe"]) and args[4] == {path: f"sha of {day}" for day, path in runner.fields.PANELS.items()}
    want = second.WithItems(store.folder, tmp_path / "want")
    add(want, table, month_ends(table))
    for name in second.INPUTS:
        assert np.array_equal(study.store[name], want[name], equal_nan=True)
    assert asked_for == [("2016-01-04", steps.LAST_DAY)] and set(runner.read_json(tmp_path / "out/store.json")) == {"items", "labels"}
    real = steps.label_rows(second.long_labels(bars.reset_index(drop=True), labels).assign(eligible_for_training=True, entry_feasible=True), store.symbols, store.sessions, (60,))
    known = np.isfinite(real["y60"])
    assert known.sum() > 50_000 and np.array_equal(np.isfinite(study.store["y60"]), known) and np.array_equal(study.store["exit60"], real["exit60"])
    link = np.corrcoef(study.store["y60"][known], real["y60"][known])[0, 1]
    assert link == pytest.approx(1) if seed is None else abs(link) < 0.02                              # a rehearsal never sees a true label

    study.make_year(year)                                        # with the formulas of "prices" the control would stop it
    kept = runner.read_json(tmp_path / f"out/sealed/found/{year}.json")
    assert kept["accepted by the first round"] == ACCEPTED and kept["control"]["main"] == {"same": 1.0, "largest": 0.0}
    want, _ = second.year_scores(study.store, year, ACCEPTED, first_round(store, year), B, "cpu")
    with np.load(tmp_path / f"out/sealed/scores/{year}.npz") as own:
        assert set(own) == {"main", "flags"} and all(np.array_equal(own[model], want[model]) for model in own)
    (first / "store/close.npy").write_bytes(b"other")
    with pytest.raises(runner.guard.Refused):
        study.make_store()


def test_both_rounds_end_before_the_blinded_days():
    """scripts/alpha_c34.py calls no exclusion function: this end is its reason in test_every_training_entry_point_excludes_blinded_data.py."""
    assert second.LAST_DAY is steps.LAST_DAY and steps.LAST_DAY <= "2025-08-31"
