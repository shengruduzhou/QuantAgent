"""One evening of the hybrid: what is kept of a fit scores again like the study, a day is built from what was known then, and the parts of a score add up where they must."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from quantagent.factors import fields as F  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from quantagent.research import hybrid_model as model  # noqa: E402
from quantagent.research import hybrid_nets as nets  # noqa: E402
from quantagent.research import hybrid_sources as files  # noqa: E402
from tests.factors.test_fields import DAYS, _world  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402
from tests.research.test_hybrid_sources import _write  # noqa: E402

TEXTS = ["rank(ts_mean(ret1, 5))", "ts_corr(close, volume, 20)"]
SMALL = nets.Settings(rate=0.01, l1=1e-5, batch=512, patience=2, epochs=3, hidden=(6, 4))
TINY = nets.GruSettings(layers=1, hidden=4, batch=400, epochs=2, patience=1)
BLOCKS, CONFIG = (1, 10), Path(__file__).resolve().parents[2] / "configs/hybrid_evening.json"
AGREED = {"decision": "yes", "decided_by": "the owner", "decided_on": "2030-01-01", "up_to": "2030-12-31"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("evening")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inputs, "STATE_HISTORY", 200)
        store = model.Plain(world.study(folder / "store").folder, folder / "more")
        store.more.mkdir()
        for name in ("y60", "exit60"):
            shutil.move(store.folder / f"{name}.npy", store.more / f"{name}.npy")
        sources = world.sources(store)
        inputs.build(folder / "inputs", store, world.tables(store), sources, world.ON, ())
        columns = inputs.Inputs(folder / "inputs", store)
        kept, scores, about = evening.fit(store, columns, world.LIBRARY, 2019, TEXTS, SMALL, BLOCKS, BLOCKS, "cpu", TINY)
        (folder / "kept").mkdir()
        kept.save(folder / "kept")
        yield store, columns, sources, folder, scores, about


@pytest.fixture(scope="module")
def day(made, tmp_path_factory):
    """A day of the test year as it was known that evening. One stock is not listed yet, and the study knows nothing of it that day."""
    store, columns, sources, *_ = made
    at = store.windows[2019].test[0] + 60
    path = world.values(store, at, tmp_path_factory.mktemp("day") / "library.parquet")
    given = evening.day_of(world.fields(store, at), path, world.tables(store, at), world.known(sources, store.sessions[at]), world.ON, evening.Kept.load(made[3] / "kept", "cpu").wanted)
    return at, given, path


# -- keep --------------------------------------------------------------------------------------------------

def test_what_is_kept_scores_every_day_of_the_year_like_the_study(made):
    store, columns, _, folder, scores, about = made
    year = model.Year(store, 2019, TEXTS, columns, "cpu")
    raw = model.gru_year(year, BLOCKS, None, TINY)[1]
    study = model.year_scores(year, raw, SMALL, BLOCKS, {"main": model.MODELS["main"]})[0]                    # as the registered program does it
    again, there = evening.scores_of_year(evening.Kept.load(folder / "kept", "cpu"), store, columns, 2019, "cpu")
    assert set(again) == set(study) == {"main", *(f"main_{name}" for name in model.LEARNERS)}
    assert all(one["different"] == 0 and one["cells"] == there.size for one in evening.against(again, study, there).values())
    assert all(one["different"] == 0 for one in evening.against(scores, study, there).values())
    assert about["training signals"] == len(year.days) and about["training rows"] == int(year.target.isfinite().sum())
    other = evening.against(again | {"main": again["main"] + (there & (np.cumsum(there, 1) == 1)) * 0.25}, study, there)["main"]
    assert 0 < other["different"] <= len(there) and other["largest"] == 0.25


def test_only_plain_files_are_kept(made):
    folder = made[3] / "kept"
    assert {p.name for p in folder.iterdir()} == {"ridge.npz", "trees.txt", "small.npz", "gru.npz", "columns.json"}
    for name in ("ridge", "small", "gru"):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as stored:
            assert all(stored[key].dtype.kind == "f" for key in stored.files)
    with np.load(folder / "gru.npz") as stored:
        assert {key.split("/")[0] for key in stored.files} == {"0", "1"} and stored["0/middle"].shape == stored["0/spread"].shape == (6, 60)
    said = json.loads((folder / "columns.json").read_text())
    assert said["formulas"] == TEXTS and said["sha256 of the names in order"] == evening.digest(said["names in order"]) and len(said["groups in order"]) == len(said["names in order"])


def test_scores_are_the_same_or_they_are_not():
    """There is no tolerance: the next number that a double can hold is another one."""
    one, there = np.array([[0.25, -0.25]]), np.ones((1, 2), bool)
    found = evening.against({"main": np.nextafter(one, 1)}, {"main": one}, there)["main"]
    assert found["different"] == 2 and 0 < found["largest"] < 1e-15 and evening.against({"main": one.copy()}, {"main": one}, there)["main"]["different"] == 0


def test_a_model_whose_columns_moved_is_refused(made, tmp_path):
    shutil.copytree(made[3] / "kept", tmp_path / "kept")
    said = json.loads((tmp_path / "kept/columns.json").read_text())
    said["formulas"] = said["formulas"][::-1]
    (tmp_path / "kept/columns.json").write_text(json.dumps(said))
    with pytest.raises(ValueError, match="not in the order"):
        evening.Kept.load(tmp_path / "kept", "cpu")


def test_what_a_function_returns_is_taken_and_the_function_is_back_afterwards():
    found, was = [], model.ridge
    with pytest.raises(ZeroDivisionError), evening.taking(model, "ridge", found):
        assert model.ridge is not was
        raise ZeroDivisionError
    assert model.ridge is was and found == []


# -- the inputs of a day -----------------------------------------------------------------------------------

def test_the_inputs_of_an_evening_are_those_of_the_study(made, day):
    store, columns, *_ = made
    at, given, _ = day
    wanted = evening.Kept.load(made[3] / "kept", "cpu").wanted
    found = evening.compare(given, store.sessions[at], store, columns, wanted)
    assert {name: one["different"] for name, one in found.items()} == dict.fromkeys(found, 0) and all(one["cells"] for name, one in found.items() if "does not know" not in name)
    assert found["columns of 甲 to 丁 and flags"]["cells"] == len(columns.place) * world.STOCKS and found["formulas, in the year"]["cells"] == 2 * world.STOCKS
    assert evening.not_allowed(found) == [] and all(one["cells"] == one["expected"] for one in found.values())
    year = model.Year(store, 2019, TEXTS, columns, "cpu")
    assert torch.equal(torch.tensor(evening.features_of(given)), year.test[:, :, [60]])
    wrong = {name: x.copy() for name, x in given.items()}
    wrong["places"][3, 5] += 1
    wrong["bars"][0, 0, 0] *= 2
    wrong["own"][world.FACTORS, 0] += 0.5
    told = evening.compare(wrong, store.sessions[at], store, columns, wanted)
    assert {name: one["different"] for name, one in told.items() if one["different"]} == {"columns of 甲 to 丁 and flags": 1, "bars of sixty days": 1, "formulas, in the year": 1, "formulas, the day alone": 1, "formulas, the day and its stocks alone": 1}
    assert list(told["columns of 甲 to 丁 and flags"]["by name"]) == [list(columns.place)[3]] and evening.not_allowed(told) == ["columns of 甲 to 丁 and flags", "bars of sixty days", "formulas, the day and its stocks alone"]
    with pytest.raises(ValueError, match="columns of the study in their order.*lacks.*ts_corr"):
        evening.compare({**given, "names": np.array([name for name in given["names"] if name != TEXTS[1]])}, store.sessions[at], store, columns, wanted)


def test_a_stock_that_is_not_there_yet_is_looked_up_in_the_study(made, day):
    """The evening has the stocks of that day alone; the study must know nothing of the others then."""
    store, columns, sources, folder, *_ = made
    at, _, path = day
    known = world.fields(store, at, without=(4,))
    rows = np.setdiff1d(np.arange(world.STOCKS), 4)
    t = world.tables(store, at)
    cut = inputs.Tables({group: {name: x[rows] for name, x in of.items()} for group, of in t.values.items()}, t.quarter[rows])
    wanted = evening.Kept.load(folder / "kept", "cpu").wanted
    given = evening.day_of(known, path, cut, world.known(sources, store.sessions[at]), world.ON, wanted)
    found = evening.compare(given, store.sessions[at], store, columns, wanted)
    assert len(given["symbols"]) == world.STOCKS - 1 and found["stocks the evening does not know"]["different"] == 2                    # in the universe of the study, and with a price
    assert found["formulas, the day alone"]["different"] > 0 == found["formulas, the day and its stocks alone"]["different"]           # which names the cause
    assert found["library"]["different"] > 0 and found["fields of the day"]["different"] == 0                                          # its rank is missing among the others
    assert found["library"]["cells"] == found["library"]["expected"] - world.FACTORS and "library" in evening.not_allowed(found)


def test_a_stock_that_lacks_some_columns_of_a_flag_lacks_them_all(made, day):
    """Rule 3: none of them has a place for it, its flag is 1, and how many such stocks there are is told. Everybody else has the place that he has without them."""
    store, columns, sources, folder, *_ = made
    at, given, path = day
    wanted = evening.Kept.load(folder / "kept", "cpu").wanted
    assert not given["torn"].any()
    names, flag = [c["name"] for c in wanted.columns], next(c for c in wanted.columns if c["group"] == inputs.FLAGS and "bp" in c["of"])
    assert set(flag["of"]) >= {"ep_ttm", "bp"}
    there = np.flatnonzero(given["universe"] & (given["places"][names.index("bp")] != inputs.MISSING))[:3]

    def with_gaps(*some):
        t = world.tables(store, at)
        for name in some:
            t.values[inputs.COMPANY][name][there, -1] = np.nan
        return evening.day_of(world.fields(store, at), path, t, world.known(sources, store.sessions[at]), world.ON, wanted)

    torn, whole = with_gaps("bp"), with_gaps(*flag["of"])
    assert torn["torn"][names.index(flag["name"])].sum() == 3 == torn["torn"].sum() and not whole["torn"].any()
    np.testing.assert_array_equal(torn["places"], whole["places"])
    assert (torn["places"][[names.index(name) for name in flag["of"]]][:, there] == inputs.MISSING).all() and (torn["values"][names.index(flag["name"]), there] == 1).all()
    seen = evening.seen(torn, store.sessions[at], wanted)
    assert seen.torn == {flag["name"]: torn["symbols"][torn["torn"].any(0)].tolist()} and len(seen.torn[flag["name"]]) == 3 and seen.coverage["bp"] == seen.coverage["ep_ttm"] < evening.seen(given, store.sessions[at], wanted).coverage["bp"]


def test_a_stock_that_stays_has_a_beta_and_every_other_one_outside_the_universe_has_none(made, day):
    store, _, sources, folder, *_ = made
    at, given, path = day
    wanted, known = evening.Kept.load(folder / "kept", "cpu").wanted, world.fields(store, at)
    a, b = np.flatnonzero(known.universe[:, -1] & np.isfinite(given["beta"]))[:2]
    universe = known.universe.copy()
    universe[[a, b], -1] = False
    found = evening.day_of(replace(known, universe=universe), path, world.tables(store, at), world.known(sources, store.sessions[at]), world.ON, wanted, "cpu", [known.symbols[a], *known.symbols[given["universe"]][-1:]])
    assert np.flatnonzero(found["may_stay"]).tolist() == [a] and found["beta"][a] == given["beta"][a] and np.isnan(found["beta"][b]) and not found["eligible"][[a, b]].any() and not given["may_stay"].any()
    same = np.arange(len(universe)) != b
    np.testing.assert_array_equal(found["beta"][same], given["beta"][same])


def test_scored_stocks_without_an_industry_or_a_number_of_shares_are_named(made, day):
    """Of the two numbers the total is in the market value and the listed A shares are in the turnover."""
    store, _, _, folder, *_ = made
    at, given, _ = day
    wanted, (a, b, c), out = evening.Kept.load(folder / "kept", "cpu").wanted, np.flatnonzero(given["universe"])[:3], np.flatnonzero(~given["universe"])[:1]
    own = given["fields"].copy()
    own[list(evening.UNITS).index("turnover"), [c, *out]] = np.nan
    found = evening.seen({**given, "fields": own, "industry": np.where(np.isin(np.arange(len(given["industry"])), [a, *out]), -1, np.maximum(given["industry"], 0)), "market_cap": np.where(np.arange(len(given["industry"])) == b, np.nan, 1.0)}, store.sessions[at], wanted)
    assert found.no_industry == [given["symbols"][a]] and found.no_shares == given["symbols"][[b, c]].tolist()


def test_the_universe_before_is_that_of_the_fifth_session_back(made, day):
    store, _, _, folder, *_ = made
    at, given, _ = day
    wanted, known = evening.Kept.load(folder / "kept", "cpu").wanted, world.fields(store, at)
    np.testing.assert_array_equal(given["universe_before"], known.universe[:, -6])
    (a, b), c = np.flatnonzero(given["universe"])[:2], np.flatnonzero(~given["universe"])[0]
    was = given["universe"].copy()
    was[[a, b]], was[c] = False, True
    found = evening.seen({**given, "universe_before": was}, store.sessions[at], wanted)
    assert found.earlier == given["universe"].sum() - 1 and found.left == [given["symbols"][c]] and found.new == given["symbols"][[a, b]].tolist()


@pytest.mark.parametrize("exchange", ["SH", "SZ"])
def test_the_last_list_of_margin_stocks_fills_nothing(made, day, exchange):
    """Point (5) of the fourth supplement: where an exchange has no list of the day, the list of a session before says how many could have a value. Whether a stock is a margin stock and every other column stay missing for it, and the flags say so."""
    store, columns, sources, folder, *_ = made
    at, given, path = day
    wanted, known = evening.Kept.load(folder / "kept", "cpu").wanted, world.fields(store, at)
    mine, listed = known.symbols.str.endswith(exchange), [*evening.fields.ON_LIST, "on_margin_list"]
    values = {name: x.copy() if name in listed else x for name, x in known.values.items()}
    for name in listed:
        values[name][mine, -1] = np.nan
    found = evening.day_of(replace(known, values=values), path, world.tables(store, at), world.known(sources, store.sessions[at]), world.ON, wanted)
    there = mine & found["universe"]
    assert (found["margin_list"] & there).sum() == (given["margin_list"] & there).sum() > 0                          # the last list still names them
    names = [c["name"] for c in wanted.columns]
    of_the_list = [n for n, c in enumerate(wanted.columns) if c["name"] == "on_margin_list" or c["name"] in ("loans", "shorts")]
    flags = [n for n, c in enumerate(wanted.columns) if c["group"] == inputs.FLAGS and {names[m] for m in of_the_list} & set(c["of"])]
    assert of_the_list and flags and (found["places"][of_the_list][:, there] == inputs.MISSING).all() and np.isnan(found["values"][of_the_list][:, there]).all() and (found["values"][flags][:, there] == 1).all()
    assert np.isnan(found["fields"][list(evening.UNITS).index("on_margin_list"), mine]).all() and "margin_list" not in names
    np.testing.assert_array_equal(evening.features_of(found), evening.features_of(found | {"margin_list": ~found["margin_list"]}))
    assert evening.seen(found, store.sessions[at], wanted).no_margin_list == [exchange] and evening.seen(given, store.sessions[at], wanted).no_margin_list == []


def test_what_rule_3_looks_at_is_in_the_inputs_of_the_evening(made, day):
    store, columns, sources, folder, *_ = made
    at, given, path = day
    wanted = evening.Kept.load(folder / "kept", "cpu").wanted
    seen = evening.seen(given, store.sessions[at], wanted, behind={"margin": store.sessions[at - 1]}, unread={"reports": 2}, still_different=[{"symbol": s} for s in (given["symbols"][given["universe"]][0], given["symbols"][~given["universe"]][0])])
    assert [one["scored"] for one in seen.still_different] == [True, False]
    its = {**dict.fromkeys(wanted.library, "published"), **dict.fromkeys(wanted.texts, "formulas"), **{c["name"]: {"甲": "company", "乙": "published", "丙": "minutes", "丁": "flows"}[c["group"]] for c in wanted.columns if c["group"] != "标志"}}
    assert seen.kinds == its and set(its.values()) == set(evening.rules.KINDS) and seen.taken_for_0 == [] and given["taken_for_0"].shape == (2, len(given["symbols"]))
    small = given["taken_for_0"].copy()
    small[1, 3] = -2e-6
    assert evening.seen({**given, "taken_for_0": small}, store.sessions[at], wanted).taken_for_0 == [(given["symbols"][3], pytest.approx(-2e-6))]
    there, only = np.asarray(store["universe"][:, at]), evening.listed_only()
    assert (seen.universe, seen.minutes, seen.unread) == (there.sum(), [True] * 5, {"reports": 2}) and list(seen.behind) == ["margin"]
    assert list(seen.coverage) == [*wanted.library, *wanted.texts, *(c["name"] for c in wanted.columns if c["group"] != inputs.FLAGS)] and only >= {"loans", "shorts", "loans_net_20"} and "on_margin_list" not in only
    for name in ("bp", "loans", "twap_to_close", "loans_net_20"):
        if name in columns.place:
            could = there & (evening.rules.last_list(store["on_margin_list"][:, at - 5:at + 1])[:, -1] if name in only else True)
            assert seen.coverage[name] == ((columns.raw(np.array([at]), name)[:, 0] != inputs.MISSING) & could).sum() / could.sum()
    known = world.fields(store, at)
    for name, x in known.values.items():
        known.values[name] = x.copy()
    gone = int(np.flatnonzero(known.universe[:, -2] & known.universe[:, -1])[0])
    known.values["close"][gone, -1], known.universe[gone, -1], known.values["twap"][:, -3] = np.nan, False, np.nan
    other = evening.about_the_evening(known, evening.evening_store(known, None), wanted, "cpu")
    assert other["minutes"].tolist() == [True, True, False, True, True]
    values = evening.formula_values(store.engine(at, at, 1, "cpu", evening.leaves(TEXTS)), TEXTS)[:, :, 0]
    np.testing.assert_array_equal(values, given["formula_values"])


@pytest.mark.parametrize(("of", "without", "there"), [("SH", 1, True), ("SH", 2, False), ("SZ", 1, True), ("SZ", 2, False)])
def test_a_session_has_minute_bars_when_98_of_100_traded_stocks_have_them_in_each_exchange(of, without, there):
    """Point (4) of the second supplement; a stock that did not trade is not asked. 60 stocks of each exchange, of which 50 trade: one without is 98% to the last digit, and enough."""
    symbols = pd.Index([f"{600000 + n}.SH" for n in range(60)] + [f"{n:06d}.SZ" for n in range(60)])
    amount, twap = np.ones((120, 9)), np.ones((120, 9))
    mine = np.flatnonzero(symbols.str.endswith(of))
    amount[mine[5:15], -2], twap[mine[5:15], -2] = 0, np.nan                      # halted
    twap[mine[:without], -2] = np.nan
    known = SimpleNamespace(symbols=symbols, values={"amount": amount, "twap": twap})
    assert evening.minutes_there(known).tolist() == [True, True, True, there, True]


def test_late_entries_are_counted_in_the_columns_that_rest_on_them(made, day):
    """Rule (10): two stocks whose trades of large shareholders are others now, one of them in a formula alone; nothing else is looked at."""
    store, columns, sources, folder, *_ = made
    at, _, path = day
    kept = evening.Kept.load(folder / "kept", "cpu").wanted
    wanted = evening.Wanted(kept.library, (*kept.texts, "abs(holders_change)", "add(close, holders_change)"), kept.columns)
    known, given_sources = world.fields(store, at), world.known(sources, store.sessions[at])
    given = evening.day_of(known, path, world.tables(store, at), given_sources, world.ON, wanted)
    names = evening.of_the_holders_trades(wanted)
    assert names == ["holders_trades_20", "holders_trades_60", "abs(holders_change)", "add(close, holders_change)"]
    assert evening.changed_since(given, known, given_sources, world.ON, wanted) == dict.fromkeys(names, 0)
    who = np.flatnonzero(given["universe"])[:2]
    x = known.values["holders_change"].copy()
    x[who[0], -1], x[who[1], -30] = np.nan_to_num(x[who[0], -1]) + 0.01, np.nan_to_num(x[who[1], -30]) + 0.01
    known.values["holders_change"], known.values["close"] = x, known.values["close"]
    assert evening.changed_since(given, known, given_sources, world.ON, wanted) == dict(zip(names, (1, 2, 1, 1)))
    with pytest.raises(ValueError, match="other stocks"):
        evening.changed_since({**given, "symbols": given["symbols"][1:]}, known, given_sources, world.ON, wanted)


def test_what_is_unlike_is_counted():
    a = np.array([[1.0, np.nan, 2.0], [np.nan, 0.0, 1.0]])
    assert evening.unlike(a, a.copy(), ["x", "y"]) == {"cells": 6, "different": 0, "largest": 0.0, "by name": {}}
    b = np.array([[1.0, 0.0, 2.5], [np.nan, 0.0, 1.0]])
    assert evening.unlike(a, b, ["x", "y"]) == {"cells": 6, "different": 2, "largest": 0.5, "by name": {"x": 2}}
    assert evening.unlike(np.array([[True, False]]), np.array([[True, True]]), ["x"])["different"] == 1


# -- which days ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    _write(folder, _world())
    return folder


def _raw(folder):
    return evening.Raw(folder, folder / "flows", folder / "calendar.parquet", {"decision": None})


def test_the_file_of_the_owners_decision_holds_none_or_a_whole_one():
    """Empty it refuses every day after the study. A decision in it has all four parts and ends; what it allows stands beside it in either case."""
    said = json.loads(CONFIG.read_text(encoding="utf-8"))
    parts = [said[name] for name in ("decision", "up_to", "decided_by", "decided_on")]
    assert said["limits"] == ["only to compute the inputs of the day", "never whether a stock rose or fell afterwards", "never to change or to choose a model", "every reading leaves a record beside its output"]
    if said["decision"] is None:
        assert parts == [None] * 4
    else:
        evening.may_read(pd.Timestamp(said["up_to"]), said)
        assert pd.Timestamp(said["decided_on"]) <= pd.Timestamp(said["up_to"])
        with pytest.raises(evening.Refused, match="last day of the owner's decision"):
            evening.may_read(pd.Timestamp(said["up_to"]) + pd.Timedelta(days=1), said)


def test_as_long_as_the_owner_has_not_decided_a_later_day_is_refused(raw):
    said = {"decision": None}
    evening.may_read(pd.Timestamp("2025-08-29"), said)
    for day in ("2025-09-01", "2026-05-19", "2027-01-04"):
        with pytest.raises(evening.Refused, match="has not decided"):
            evening.may_read(pd.Timestamp(day), said)
        for ask in (lambda: evening.fields_on(_raw(raw), pd.Timestamp(day)), lambda: _raw(raw).panel("2020-01-01", pd.Timestamp(day), ["close"]), lambda: _raw(raw).shares(pd.Timestamp(day))):
            with pytest.raises(evening.Refused):
                ask()
    for lacks in ("decision", "decided_by", "decided_on", "up_to"):
        with pytest.raises(evening.Refused):
            evening.may_read(pd.Timestamp("2026-01-05"), AGREED | {lacks: None})
    for other in ({"decision": "no"}, {"decision": "Yes, but ask me first"}, {"decision": True}, {"decided_by": " "}, {"decided_by": 1}, {"decided_on": "soon"}, {"decided_on": "2030-02-31"}, {"up_to": "2030"}, {"up_to": 20301231}, {"up_to": "2030-12-31T09:00"}):
        with pytest.raises(evening.Refused, match="has not decided"):
            evening.may_read(pd.Timestamp("2026-01-05"), AGREED | other)
    evening.may_read(pd.Timestamp("2026-01-05"), AGREED)
    with pytest.raises(evening.Refused, match="last day of the owner's decision"):
        evening.may_read(pd.Timestamp("2031-01-02"), AGREED)


@pytest.mark.parametrize("t", [25, 60, 119])
def test_the_fields_are_those_of_the_registered_reader(raw, t):
    mine, theirs = evening.fields_on(_raw(raw), DAYS[t]), files.fields_until(raw, raw / "flows", raw / "calendar.parquet", DAYS[t])
    assert mine.sessions.equals(theirs.sessions) and mine.symbols.equals(theirs.symbols) and np.array_equal(mine.industry, theirs.industry) and np.array_equal(mine.universe, theirs.universe)
    assert all(np.array_equal(x, theirs.values[name], equal_nan=True) for name, x in mine.values.items())


def test_who_leaves_the_universe_of_a_day_is_in_none_of_its_numbers(raw):
    """Fifth supplement, (8), and the fourth, (2): not scored on the evening and no part of the market's own numbers of it; the sessions before, its bars and everybody else stay as they are."""
    t = 60
    whole = evening.fields_on(_raw(raw), DAYS[t])
    who = whole.symbols[whole.universe[:, -1]][[1, 4]]
    mine, gone = evening.fields_on(replace(_raw(raw), leave=(DAYS[t], frozenset(who))), DAYS[t]), whole.symbols.isin(who)
    assert not mine.universe[gone, -1].any() and np.array_equal(mine.universe[~gone], whole.universe[~gone]) and np.array_equal(mine.universe[:, :-1], whole.universe[:, :-1])
    left = mine.universe[:, -1]
    assert mine.values["market_ret1"][0, -1] == np.float32(np.nanmean(mine.values["ret1"][left, -1].astype(float))) != whole.values["market_ret1"][0, -1]
    for name, x in mine.values.items():
        assert np.array_equal(x if len(x) > 1 else x[:, :-1], whole.values[name] if len(x) > 1 else whole.values[name][:, :-1], equal_nan=True), name


def test_who_leaves_an_evening_may_not_be_bought_on_it_for_every_reader(raw):
    """Finding 1 of the fourth review: it stands in the rows that all of them read, on that day alone, and without such a stock the rows are what they were."""
    day, columns = DAYS[60], ["symbol", "trade_date", "close", "buy_excluded"]
    plain = _raw(raw).panel("2020-01-01", day, columns)
    who = frozenset(plain.loc[plain["trade_date"].eq(day) & ~plain["buy_excluded"], "symbol"][[True, False, True] + [False] * (int((plain["trade_date"].eq(day) & ~plain["buy_excluded"]).sum()) - 3)])
    left = replace(_raw(raw), leave=(day, who))
    found = left.panel("2020-01-01", day, columns)
    assert len(who) == 2 and found.drop(columns="buy_excluded").equals(plain.drop(columns="buy_excluded")) and found["buy_excluded"].equals(plain["buy_excluded"] | plain["trade_date"].eq(day) & plain["symbol"].isin(who))
    assert found["buy_excluded"].sum() == plain["buy_excluded"].sum() + 2 and found.dtypes.equals(plain.dtypes)
    assert left.panel("2020-01-01", DAYS[59], columns).equals(_raw(raw).panel("2020-01-01", DAYS[59], columns)) and left.panel("2020-01-01", day, ["symbol", "close"]).equals(_raw(raw).panel("2020-01-01", day, ["symbol", "close"]))
    assert replace(_raw(raw), leave=(day, frozenset())).panel("2020-01-01", day, columns).equals(plain)


# -- the score -----------------------------------------------------------------------------------------------

def test_a_day_is_scored_like_its_year_and_the_parts_add_up(made, day):
    store, _, _, folder, scores, _ = made
    at, given, _ = day
    kept = evening.Kept.load(folder / "kept", "cpu")
    table, parts = evening.score(kept, given)
    there = np.asarray(store["universe"][:, at])
    theirs = pd.DataFrame({"score": scores["main"][:, 60], **{f"rank_{name}": scores[f"main_{name}"][:, 60] for name in model.LEARNERS}}, index=store.symbols)
    mine = table.set_index("symbol")
    assert set(mine.index) == set(store.symbols[there])
    for name in theirs:
        np.testing.assert_allclose(mine[name], theirs[name].loc[mine.index], atol=1e-6)
    assert table["score"].is_monotonic_decreasing and table["place"].iloc[0] == 1
    total = {learner: of.groupby("symbol")["contribution"].sum() for learner, of in parts.groupby("learner")}
    for learner in ("ridge", "trees"):
        np.testing.assert_allclose(total[learner].loc[mine.index], mine[f"output_{learner}"], atol=1e-6)
    found = {learner: set(of["group"]) for learner, of in parts.groupby("learner")}
    assert found == {"ridge": set(evening.GROUPS) - {inputs.MARKET}, "trees": {*evening.GROUPS, evening.SAME}, "small": set(evening.GROUPS), "gru": {evening.PATH}}
    assert len(parts) == len(table) * sum(map(len, found.values())) and parts["contribution"].notna().all()


def test_a_group_in_the_middle_gives_nothing(made, day):
    """Where every input of a group is the middle already, its part is zero for the ridge and the nets, and a path of which nothing is known says what the GRU says without one."""
    _, given, _ = day
    kept, groups = evening.Kept.load(made[3] / "kept", "cpu"), None
    groups = np.array(kept.wanted.groups)
    flat = {name: x.copy() for name, x in given.items()}
    inside = groups[len(kept.wanted.library) + len(TEXTS):-len(inputs.STATE_COLUMNS)] == inputs.INTRADAY
    assert inside.sum() == 54
    flat["places"][inside] = inputs.MISSING
    flat["bars"][:] = np.nan
    parts = evening.score(kept, flat)[1]
    zero = parts[(parts["group"].eq(inputs.INTRADAY) & parts["learner"].isin(["ridge", "small"])) | parts["learner"].eq("gru")]
    assert len(zero) and (zero["contribution"] == 0).all()
    assert (parts.loc[parts["learner"].eq("small") & parts["group"].eq(inputs.OWN), "contribution"] != 0).any()


def test_inputs_for_another_model_are_refused(made, day):
    given = {**day[1], "names": day[1]["names"][::-1]}
    with pytest.raises(ValueError, match="other columns"):
        evening.score(evening.Kept.load(made[3] / "kept", "cpu"), given)


def test_what_the_numbers_are_is_said():
    assert set(model.LEARNERS) < set(evening.MEANING) and "must not be added across learners" in evening.MEANING["together"]
    assert f"for {inputs.FLAGS} (who lacks a value) and {inputs.MARKET} (states of the market) 0 is the middle only" in evening.MEANING["small"]


def test_the_part_of_a_group_is_the_output_less_that_without_all_of_its_columns(made, day):
    """All columns of a group are put in the middle together: one at a time would be another number."""
    _, given, _ = day
    kept = evening.Kept.load(made[3] / "kept", "cpu")
    x, its = torch.tensor(evening.features_of(given)), np.flatnonzero(np.array(kept.wanted.groups) == inputs.COMPANY)
    who, parts = np.flatnonzero(given["universe"]), evening.score(kept, given)[1]
    assert len(its) > 1

    def without(columns):
        middle = x.clone()
        middle[columns] = 0
        return (evening.nets.score_small(kept.small, x) - evening.nets.score_small(kept.small, middle))[who, 0].double().numpy()

    told = parts[parts["learner"].eq("small") & parts["group"].eq(inputs.COMPANY)].set_index("symbol")["contribution"].loc[given["symbols"][who]].to_numpy()
    np.testing.assert_array_equal(told, without(its))
    assert not np.allclose(told, without(its[:1])) and not np.allclose(told, sum(without([i]) for i in its), atol=1e-4)


def test_the_states_are_those_of_the_day_and_not_of_the_day_before(made, day):
    """On a session on which a state of the market changes."""
    store, columns, sources, folder, *_ = made
    window = store.windows[2019].test
    days = np.arange(window[0] + 40, window[1])
    states = np.stack([columns.states(np.array([t]), np.ones((world.STOCKS, 1), bool))[:, 0, 0] for t in days])
    changes = days[1:][(states[1:] != states[:-1]).any(1)]
    assert len(changes)
    at = int(changes[0])
    given = evening.columns_on(evening.evening_store(world.fields(store, at), None), world.tables(store, at), world.known(sources, store.sessions[at]), world.ON, evening.Kept.load(folder / "kept", "cpu").wanted.columns)[2]
    there = np.asarray(store["universe"][:, at])
    assert (given[:, there] == states[at - days[0]][:, None]).all() and (states[at - days[0]] != states[at - days[0] - 1]).any()
