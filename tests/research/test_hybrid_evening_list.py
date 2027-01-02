"""Rule 4 of ALPHA_C37 section 12: which evenings have a list, which 250 names are on it, and that nothing written is written again."""
from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

import hybrid_world as world  # noqa: E402
from quantagent.research import alpha_books as books  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from quantagent.research import hybrid_evening_list as lists  # noqa: E402
from quantagent.research.hybrid_evening_tables import Refused  # noqa: E402

#: weekdays on which the exchanges are closed, from the last signal day of the study on
CLOSED = pd.to_datetime(["2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08", "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-23", "2026-04-06",
                         "2026-05-01", "2026-05-04", "2026-05-05", "2026-06-19", "2026-09-25", "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07", "2027-01-01", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12"])
SESSIONS = pd.bdate_range("2025-08-27", "2027-02-26").difference(CLOSED)
NIGHT = pd.Timestamp("2027-01-07 22:30", tz=lists.PLACE)
REAL = Path("/home/shanhefu/QuantAgent/runtime/archives/audits/cycle33/hybrid_trial/first/store/sessions.parquet")
CALENDAR = Path("/home/shanhefu/QuantAgent/runtime/data/u0/alpha_c33/trading_calendar.parquet")


@pytest.fixture
def counted(monkeypatch):
    """The count goes on from the study's last signal day, 2025-08-27."""
    monkeypatch.setattr(lists, "FIRST_SIGNAL_DAY", pd.Timestamp("2025-08-27"))


def test_the_signal_days_of_the_coming_weeks(counted):
    days = lists.list_days(SESSIONS)
    assert [str(d.date()) for d in days[days >= "2027"]] == ["2027-01-07", "2027-01-14", "2027-01-21", "2027-01-28", "2027-02-04", "2027-02-19", "2027-02-26"]


@pytest.mark.skipif(not (REAL.exists() and CALENDAR.exists()), reason="the study and the calendar are on the research machine only")
def test_they_go_on_with_the_signal_days_of_the_study():
    calendar = pd.DatetimeIndex(pd.read_parquet(CALENDAR).query("is_open")["trade_date"]).sort_values()
    store = type("Sessions", (), {"sessions": pd.DatetimeIndex(pd.read_parquet(REAL).iloc[:, 0]), "windows": None})()
    from quantagent.research.alpha_steps import windows
    store.windows = windows(store.sessions)
    theirs, mine = store.sessions[books.signal_days(store, 0)], lists.list_days(calendar)
    assert mine[:len(theirs)].equals(theirs) and str(theirs[-1].date()) == "2025-08-27"
    assert calendar[(calendar >= SESSIONS[0]) & (calendar <= SESSIONS[-1])].equals(SESSIONS)
    assert [str(d.date()) for d in mine[(mine >= "2027-01-01") & (mine < "2027-03-01")]] == ["2027-01-07", "2027-01-14", "2027-01-21", "2027-01-28", "2027-02-04", "2027-02-19", "2027-02-26"]


@pytest.mark.parametrize(("day", "newest", "now", "why"), [
    ("2027-01-07", "2027-01-07", "2027-01-07 22:30", None), ("2027-01-07", "2027-01-07", "2027-01-08 09:14", None), ("2027-01-28", "2027-01-28", "2027-01-28 22:00", None), ("2027-02-04", "2027-02-04", "2027-02-14 20:00", None),
    ("2027-01-08", "2027-01-08", "2027-01-08 22:30", "is no signal day"), ("2027-01-07", "2027-01-08", "2027-01-07 22:30", "not the newest session"), ("2027-01-07", None, "2027-01-07 22:30", "not the newest session"),
    ("2027-01-07", "2027-01-07", "2027-01-08 09:15", "past evening"), ("2027-01-07", "2027-01-07", "2027-01-07 21:59", "lasts from 22:00 to 09:15"), ("2026-12-30", "2026-12-30", "2027-01-07 22:30", "past evening")])
def test_only_the_present_evening_of_a_signal_day_has_a_list(counted, day, newest, now, why):
    asked = (pd.Timestamp(day), SESSIONS, None if newest is None else pd.Timestamp(newest), pd.Timestamp(now, tz=lists.PLACE).tz_convert("Asia/Tokyo"))
    if why is None:
        return lists.may_be_listed(*asked)
    with pytest.raises(Refused, match=why):
        lists.may_be_listed(*asked)


# -- the names -----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return world.study(tmp_path_factory.mktemp("lists") / "store")


def _alone(store, at):
    """What ``day_of`` would say of a session, from a store that ends with it."""
    known = world.fields(store, at)
    return {"symbols": known.symbols.to_numpy(dtype=str), "industry": known.industry[:, -1], "industry_names": np.array([*(f"SW:{n}" for n in range(known.industry.max() + 1)), ""]),
            **evening.for_the_list(evening.evening_store(known, None), "cpu")}


def _table(store, at, score):
    who = np.flatnonzero(store["universe"][:, at])
    table = pd.DataFrame({"symbol": store.symbols[who], "score": score[who], "rank_ridge": score[who], "output_ridge": 0.0})
    table.insert(2, "place", table["score"].rank(ascending=False, method="min").astype(int))
    return table.sort_values(["score", "symbol"], ascending=[False, True], ignore_index=True)


def test_one_day_alone_gives_the_list_of_the_registered_function(store):
    """Six signal days one after the other, each from a store that ends with it: the same stocks, the same beta to the last bit, and the same names, going on from the list before."""
    first = store.windows[books.TEST_YEARS[0]].test[0]
    days, beta = books.signal_days(store, 0)[:6], books.betas(store, "cpu")
    scores = np.round(books.random_scores((len(store.symbols), store.windows[books.TEST_YEARS[-1]].test[1] - first + 1), 3), 1)                     # rounded, so that some are tied
    for t in days:
        np.testing.assert_array_equal(_alone(store, t)["beta"], beta[:, t - first])
    near = 1 + 0.2 * np.tanh(np.nan_to_num(beta))                                                                                              # the made-up market has nothing to do with its stocks
    theirs, held = books.lists(store, scores, near, days, names=30), []
    for t in days:
        alone = _alone(store, t) | {"beta": near[:, t - first]}
        np.testing.assert_array_equal(np.flatnonzero(alone["eligible"]), books.eligible(store, t))
        mine = lists.the_list(alone, _table(store, t, scores[:, t - first]), held, names=30)
        assert set(mine["symbol"]) == set(store.symbols[theirs[int(t)]]) and len(mine) == 30
        assert mine["on_the_last_list"].tolist() == mine["symbol"].isin(held).tolist() and mine["score"].is_monotonic_decreasing
        held = mine["symbol"].tolist()
    assert list(mine) == ["symbol", "score", "place", "rank_ridge", "on_the_last_list", "kept", "industry", "size_third"] and mine["on_the_last_list"].any() and not mine["kept"].any()
    without = lists.the_list(alone, _table(store, t, scores[:, t - first]), [], names=30)
    assert set(without["symbol"]) != set(mine["symbol"])                                                                                       # the bonus is at work


def test_a_benchmark_stock_without_a_market_value_is_in_no_third_and_stops_no_list(store):
    """On 2025-08-27 there was one. The registered programme takes it as it is; what the list says of its size is nothing."""
    t = books.signal_days(store, 0)[0]
    day = _alone(store, t)
    who = np.flatnonzero(day["eligible"])[3]
    day |= {"market_cap": np.where(np.arange(len(day["symbols"])) == who, np.nan, day["market_cap"]), "beta": np.ones(len(day["symbols"]))}
    scores = np.linspace(0, 1, len(store.symbols))
    scores[who] = 2.0
    mine = lists.the_list(day, _table(store, t, scores), [], names=30).set_index("symbol")
    there = np.flatnonzero(day["eligible"])
    chosen = lists.choose(there, scores[store.symbols.get_indexer(day["symbols"])], np.zeros(len(day["symbols"]), dtype=bool), day["industry"], day["market_cap"], day["beta"], 30)
    assert set(mine.index) == set(day["symbols"][chosen]) and mine["size_third"].drop(day["symbols"][who], errors="ignore").notna().all()
    found = lists.groups_of(day).set_index("symbol")["size_third"]
    assert found[day["symbols"][who]] is None and found.iloc[there].isna().sum() == 1


def test_the_thirds_and_industries_are_those_that_the_programme_uses(store):
    t = books.signal_days(store, 0)[0]
    day = _alone(store, t)
    day["eligible"][np.flatnonzero(day["eligible"])[:2]] = False
    day["industry"] = day["industry"].copy()
    day["industry"][5] = -1
    found, there = lists.groups_of(day).set_index("symbol"), np.flatnonzero(day["eligible"])
    thirds = pd.qcut(pd.Series(day["market_cap"][there]).rank(method="first"), 3, labels=["small", "middle", "large"]).astype(str)
    assert found["size_third"].iloc[there].tolist() == thirds.tolist() and found["size_third"].isna().sum() == len(found) - len(there) > 0
    assert day["market_cap"][there][(thirds == "small").to_numpy()].max() <= day["market_cap"][there][(thirds == "large").to_numpy()].min()
    assert found["industry"].iloc[5] == "" and found["industry"].iloc[4] == f"SW:{day['industry'][4]}"


def _evening(store, seed=0):
    """A signal day on which the limits can be met, with a score of every stock."""
    t = books.signal_days(store, 0)[0]
    day = _alone(store, t)
    draw = np.random.default_rng(seed)
    return day | {"beta": draw.uniform(0.7, 1.3, len(day["symbols"]))}, draw.normal(size=len(day["symbols"])).round(1)


def _kept(store, day, score, stay, names=30):
    """The list of an evening on which the stocks at ``stay`` are on the last one and cannot be scored, and another one could stay but is not held."""
    day = {**day, "eligible": day["eligible"].copy(), "may_stay": np.zeros(len(day["symbols"]), dtype=bool)}
    other = np.flatnonzero(day["eligible"] & ~np.isin(np.arange(len(score)), stay))
    day["eligible"][[*stay, other[-1]]], day["may_stay"][[*stay, other[-1]]] = False, True
    who = np.flatnonzero(day["eligible"])
    table = pd.DataFrame({"symbol": day["symbols"][who], "score": score[who], "place": 1, "rank_ridge": score[who]}).sort_values(["score", "symbol"], ascending=[False, True], ignore_index=True)
    return day, lists.the_list(day, table, [*day["symbols"][stay], day["symbols"][other[0]]], names=names)


@pytest.mark.parametrize("seed", range(4))
def test_when_nobody_stays_the_places_are_those_of_the_registered_function(store, seed):
    day, score = _evening(store, seed)
    there, held = np.flatnonzero(day["eligible"]), np.random.default_rng(seed).random(len(score)) < 0.3
    asked = (there, score, held, day["industry"], day["market_cap"], day["beta"], 30)
    a, b = lists.choose(*asked), lists.choose_beside(np.array([], dtype=int), *asked)
    worth = lambda x: (pd.Series(score[there], there).rank(pct=True) + books.BONUS * held[there])[x].sum()  # noqa: E731
    assert len(a) == len(b) == 30 and worth(a) == pytest.approx(worth(b), abs=1e-9)


def test_a_held_stock_whose_ex_day_is_not_settled_stays_without_a_score(store):
    """It takes one of the places, and the limits count it; it stands behind the others, by symbol."""
    day, score = _evening(store)
    there = np.flatnonzero(day["eligible"])
    stay = there[[40, 3, 17]]
    now, mine = _kept(store, day, score, stay)
    last = mine.tail(3)
    assert len(mine) == 30 == mine["symbol"].nunique() and last["symbol"].tolist() == sorted(day["symbols"][stay]) and last["kept"].all() and last["on_the_last_list"].all() and not mine["kept"].iloc[:-3].any()
    assert last[["score", "place", "rank_ridge"]].isna().all(axis=None) and last[["industry", "size_third"]].notna().all(axis=None) and mine["score"].iloc[:-3].is_monotonic_decreasing and mine["kept"].dtype == bool
    row, of = pd.Index(day["symbols"]).get_indexer(mine["symbol"]), np.flatnonzero(now["eligible"])
    assert 0.9 - 1e-9 <= day["beta"][row].mean() <= 1.1 + 1e-9
    for code in np.unique(day["industry"][of]):
        assert abs((day["industry"][row] == code).mean() - (day["industry"][of] == code).mean()) <= books.INDUSTRY_SLACK + 1e-9
    assert all(abs((mine["size_third"] == third).mean() - 1 / 3) <= books.SIZE_SLACK + 0.5 / len(of) for third in lists.SIZES)
    cap = day["market_cap"]
    assert lists.third_of(of, cap, of).tolist() == lists.thirds(of, cap).tolist() and np.isnan(lists.third_of(of, np.where(np.arange(len(cap)) == stay[0], np.nan, cap), stay[:1]))


@pytest.mark.parametrize("towards", ["many of its industry", "few of its industry", "much beta", "little beta"])
def test_the_limits_count_those_that_stay(store, towards):
    """The scores press against one limit, on which the list without its kept stock would stand already."""
    day, score = _evening(store)
    there = np.flatnonzero(day["eligible"])
    code = pd.Series(day["industry"][there]).value_counts().index[0]
    member = day["industry"] == code
    if "industry" in towards:
        score, stay = member * (1.0 if "many" in towards else -1.0), there[member[there]][:2]
    else:
        score = day["beta"] * (1 if "much" in towards else -1)
        stay = there[np.argsort(-score[there])[:2]]
    now, mine = _kept(store, day, score, stay)
    row, of = pd.Index(day["symbols"]).get_indexer(mine["symbol"]), np.flatnonzero(now["eligible"])
    wide, mean = member[of].mean(), day["beta"][row].mean()
    low, high = np.ceil(30 * (wide - books.INDUSTRY_SLACK) - 1e-9), np.floor(30 * (wide + books.INDUSTRY_SLACK) + 1e-9)
    assert mine["kept"].sum() == 2 and low <= member[row].sum() <= high and 0.9 - 1e-9 <= mean <= 1.1 + 1e-9
    assert {"many of its industry": member[row].sum() == high, "few of its industry": member[row].sum() == low, "much beta": mean > 1.09, "little beta": mean < 0.91}[towards]


def test_one_that_stays_needs_a_beta(store):
    """Fifth supplement, (8): without one it leaves the list, its place goes to another stock, and the other ones stay."""
    day, score = _evening(store)
    there = np.flatnonzero(day["eligible"])
    now, mine = _kept(store, day | {"beta": np.where(np.arange(len(score)) == there[3], np.nan, day["beta"])}, score, there[[3, 5]])
    held = [*day["symbols"][there[[3, 5]]], "nobody"]
    assert mine.loc[mine["kept"], "symbol"].tolist() == [day["symbols"][there[5]]] and day["symbols"][there[3]] not in set(mine["symbol"]) and len(mine) == 30
    assert [x.tolist() for x in lists.staying(now, held)] == [[there[5]], [there[3]]] and [len(x) for x in lists.staying(now, [])] == [0, 0]


def test_too_many_that_stay_leave_no_list(store):
    """More of one industry than the limit allows, more than there are places; no limit is widened for them."""
    day, score = _evening(store)
    there = np.flatnonzero(day["eligible"])
    code = pd.Series(day["industry"][there]).value_counts().index[-1]
    same = there[day["industry"][there] == code]
    with pytest.raises(lists.NoList, match="more than the limits allow|within the limits with"):
        _kept(store, day, score, same)
    with pytest.raises(lists.NoList, match="that stay, 2 wanted"):
        _kept(store, day, score, there[:3], names=2)


def test_limits_that_cannot_be_met_are_not_loosened(store):
    t = books.signal_days(store, 0)[0]
    with pytest.raises(lists.NoList):
        lists.the_list(_alone(store, t) | {"beta": np.full(len(store.symbols), 3.0)}, _table(store, t, np.arange(len(store.symbols), dtype=float)), [], names=30)


# -- the folder and the ledger ------------------------------------------------------------------------------------

def _write(book, day, names, verdict=lists.MADE, twice=True):
    work = book.new(pd.Timestamp(day))
    if names:
        pd.DataFrame({"symbol": names}).to_parquet(work / lists.LIST)
    (work / "list.json").write_text(json.dumps({"day": day}))
    line = book.add(pd.Timestamp(day), verdict, "test", "git", "config", {"names": len(names), "inputs": "i", "model": "m"})
    if twice:
        _again(book, day)
    return line


def _again(book, day):
    """The second computation gave the same files."""
    book.tried(pd.Timestamp(day), NIGHT, "list", lists.SAME, "git", {"sha256": {name: digest for name, digest in book.of(pd.Timestamp(day))["metrics"]["sha256"].items() if name != "list.json"}})


def test_a_list_goes_on_from_the_last_one_that_was_made(tmp_path):
    book = lists.Book(tmp_path / "book")
    assert book.last(pd.Timestamp("2027-01-07")) == (None, [])
    one = _write(book, "2027-01-07", ["a", "b"])
    two = _write(book, "2027-01-14", [], lists.KEPT)
    assert book.last(pd.Timestamp("2027-01-21")) == ("2027-01-07", ["a", "b"])
    assert two["previous_hash"] == book.tries(pd.Timestamp("2027-01-07"))[-1]["record_hash"] != one["record_hash"] and two["trials"] == 0 and sorted(p.name for p in (tmp_path / "book/lists").iterdir()) == ["2027-01-07", "2027-01-14"]
    assert book.last(pd.Timestamp("2027-01-14")) == ("2027-01-07", ["a", "b"]) and book.of(pd.Timestamp("2027-01-14")) == two and book.of(pd.Timestamp("2027-01-21")) is None       # the newest evening may be computed again
    for day in ("2027-01-07", "2027-01-12", "2026-12-30"):                              # an older one not, nor one that has no line of its own
        with pytest.raises(Refused, match="what is written stays"):
            book.last(pd.Timestamp(day))


def test_every_try_is_written_down_and_a_scored_evening_takes_no_other_inputs(tmp_path):
    book, day = lists.Book(tmp_path), pd.Timestamp("2027-01-07")
    assert book.tries(day) == [] and book.same_inputs(day, "a") is None
    one = book.tried(day, NIGHT.tz_convert("Asia/Tokyo"), "ask", lists.REFUSED, "git", {"inputs": "a", "why": "minute bars"})
    assert one["window"] == {"signal": "2027-01-07", "China time": "2027-01-07T22:30:00+08:00"} and one["trials"] == 0 and book.same_inputs(day, "b") is None
    two = book.tried(day, NIGHT, "list", lists.SCORED, "git", {"inputs": "b", "sha256": {"scores.parquet": "1"}})
    assert two["previous_hash"] == one["record_hash"] and [e["verdict"] for e in book.tries(day)] == [lists.REFUSED, lists.SCORED] and book.tries(pd.Timestamp("2027-01-14")) == []
    assert book.same_inputs(day, "b") == {"scores.parquet": "1"}
    with pytest.raises(Refused, match="has been scored with other inputs"):
        book.same_inputs(day, "a")
    assert book.entries() == [] and book.last(day) == (None, [])                        # a try is no list


def test_what_may_change_from_one_evening_to_the_next(tmp_path):
    """The third review, 9 b: the evening goes on from the newest line, not for ever from the first. A rule stays word for word, a new one may come, none goes."""
    book, day = lists.Book(tmp_path), pd.Timestamp("2027-01-07")
    book.rules_go_on({"a": "1"})                                                           # no line yet
    book.tried(day, NIGHT, "ask", lists.ALLOWED, "git", {"inputs": "i", lists.RULES: {"a": "1", "b": "2"}})
    book.rules_go_on({"a": "1", "b": "2"})
    book.rules_go_on({"b": "2", "new": "3", "a": "1"})
    for rules, why in (({"a": "1"}, "no longer in the registration: b$"), ({"a": "1", "b": "other"}, "is not that of the newest line of this book that names them: b\\."), ({}, "a, b$")):
        with pytest.raises(Refused, match=why):
            book.rules_go_on(rules)
    (book.new(day) / "list.json").write_text("{}")
    book.add(day, lists.KEPT, "test", "git", "config", {lists.RULES: {"a": "1", "b": "2", "new": "3"}, "model": "m"})
    book.tried(day, NIGHT, "list", lists.REFUSED, "git", {"why": "another cause"})             # names no rules, so the one before it counts
    with pytest.raises(Refused, match="no longer in the registration: new$"):
        book.rules_go_on({"a": "1", "b": "2"})
    book.tried(pd.Timestamp("2026-12-31"), NIGHT, "late", lists.LATE, "git", {lists.RULES: {"a": "1", "b": "2"}})    # the newest line of all, about an evening that had no third rule
    for rules, why in (({"a": "1", "b": "2"}, "no longer in the registration: new$"), ({"a": "1", "b": "2", "new": "other"}, "names them: new\\.")):
        with pytest.raises(Refused, match=why):
            book.rules_go_on(rules)
    book.rules_go_on({"a": "1", "b": "2", "new": "3"})
    assert book.rules_of("2027-01-07") == {lists.RULES: {"a": "1", "b": "2", "new": "3"}} and book.rules_of("2027-01-14") == {}


@pytest.mark.parametrize("where", ["tries", "lists"])
def test_another_model_only_for_another_evening(tmp_path, where):
    book, day = lists.Book(tmp_path), pd.Timestamp("2027-01-07")
    book.same_model(day, "m")
    if where == "tries":
        book.tried(day, NIGHT, "score", lists.SCORED, "git", {"inputs": "i", "model": "m", "sha256": {}})
    else:
        (book.new(day) / "list.json").write_text("{}")
        book.add(day, lists.KEPT, "test", "git", "config", {"model": "m"})
    book.same_model(day, "m")
    book.same_model(pd.Timestamp("2027-01-14"), "another")
    with pytest.raises(Refused, match="2027-01-07 has been scored with another model \\(m, not another\\)"):
        book.same_model(day, "another")


def test_the_last_session_of_the_calendar_has_no_known_end():
    with pytest.raises(Refused, match="is the last session of the trading calendar"):
        lists.is_over(SESSIONS[-1], SESSIONS, NIGHT)


def _void(book, day, again=None):
    book.void(pd.Timestamp(day), NIGHT, "list", "git", {"list.parquet": "1"}, {"list.parquet": "2"} if again is None else again, {})


def test_the_next_list_goes_on_from_the_newest_that_is_not_void(tmp_path):
    book = lists.Book(tmp_path)
    _write(book, "2027-01-07", ["a", "b"])
    _write(book, "2027-01-14", ["a", "c"])
    with pytest.raises(lists.Void) as why:
        _void(book, "2027-01-14")
    assert why.value.code == 8 and "结果不同（名单）" in why.value.pair["zh"] and "another result (the list)" in why.value.pair["en"] and all(why.value.pair[x].endswith(lists.COUNTS_AS[x]) for x in ("zh", "en")) and book.of(pd.Timestamp("2027-01-14"))["metrics"]["which differ"] == ["list.parquet"] and str(why.value) == why.value.pair["en"]
    assert book.last(pd.Timestamp("2027-01-21")) == ("2027-01-07", ["a", "b"]) and book.of(pd.Timestamp("2027-01-14"))["verdict"] == "VOID" and book.of(pd.Timestamp("2027-01-07"))["verdict"] == "LIST"
    assert [e["window"]["signal"] for e in book.standing()] == ["2027-01-07"]
    _write(book, "2027-01-21", ["a", "d"])
    assert book.last(pd.Timestamp("2027-01-28")) == ("2027-01-21", ["a", "d"])
    for day, void in (("2027-01-07", False), ("2027-01-14", True), ("2027-01-28", False)):
        with pytest.raises(lists.Void, match="2027-01-14 is void") if void else nullcontext():
            book.not_void(pd.Timestamp(day))


def test_what_differs_is_told_in_words_and_kept_by_its_file(tmp_path):
    book = lists.Book(tmp_path)
    _write(book, "2027-01-07", ["a", "b"])
    with pytest.raises(lists.Void) as why:
        _void(book, "2027-01-07", dict.fromkeys(lists.IN_WORDS, "2"))
    assert "结果不同（分数构成、说明、名单、分数）" in why.value.pair["zh"] and "(the parts of the scores, the record, the list, the scores)" in why.value.pair["en"] and ".parquet" not in "".join(why.value.pair.values())
    assert set(book.of(pd.Timestamp("2027-01-07"))["metrics"]["which differ"]) == set(lists.IN_WORDS)


@pytest.mark.parametrize("lines", [["VOID"], ["LIST", "LIST"], ["LIST", "VOID", "VOID"], ["LIST", "VOID", "LIST"]])
def test_an_evening_has_one_line_and_at_most_one_more_that_it_is_void(tmp_path, lines):
    book = lists.Book(tmp_path)
    (tmp_path / "lists/2027-01-07").mkdir(parents=True)
    for n, verdict in enumerate(lines):
        book.ledger.record_trial(lists.FAMILY, f"x{n}", "test", "git", "config", {"signal": "2027-01-07"}, {"sha256": {}}, verdict, trials=0)
    with pytest.raises(Refused, match="2027-01-07 has the lines"):
        book.entries()


def test_a_line_written_later_than_now_shows_that_the_clock_is_wrong(tmp_path):
    book = lists.Book(tmp_path)
    book.not_later_than(NIGHT)
    book.tried(pd.Timestamp("2027-01-07"), NIGHT, "ask", lists.REFUSED, "git", {})
    book.not_later_than(NIGHT)
    with pytest.raises(Refused, match="the clock is wrong"):
        book.not_later_than(NIGHT - pd.Timedelta(seconds=1))


@pytest.mark.parametrize("lost", ["a line", "the ledger"])
def test_a_folder_whose_line_is_gone_refuses_everything(tmp_path, lost):
    """The review's two: a ledger cut by one line, with the file that tells its length gone too, and no ledger at all."""
    book = lists.Book(tmp_path)
    _write(book, "2027-01-07", ["a", "b"])
    _write(book, "2027-01-14", ["a", "c"])
    path = tmp_path / "ledger.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    (tmp_path / "ledger.head.json").unlink()
    path.write_text("".join(lines[:2])) if lost == "a line" else path.unlink()
    for ask in (lambda: lists.Book(tmp_path).entries(), lambda: lists.Book(tmp_path).last(pd.Timestamp("2027-01-21")), lambda: lists.Book(tmp_path).rules_go_on({})):
        with pytest.raises(Refused, match="2027-01-14, and no line of the ledger names it"):
            ask()


def test_a_list_that_is_refused_in_the_last_moment_leaves_no_line_and_no_file(tmp_path):
    book, day = lists.Book(tmp_path), pd.Timestamp("2027-01-07")
    (book.new(day) / "list.json").write_text("{}")

    def too_late():
        raise lists.Over("it is 09:15")

    with pytest.raises(lists.Over):
        book.add(day, lists.MADE, "test", "git", "config", {}, too_late)
    assert book.entries() == [] and list((tmp_path / "lists").iterdir()) == []


def test_what_was_written_and_changed_since_is_found(tmp_path):
    book = lists.Book(tmp_path)
    _write(book, "2027-01-07", ["a", "b"])
    _write(book, "2027-01-14", ["a", "c"])
    later, path = pd.Timestamp("2027-01-21"), tmp_path / "lists/2027-01-07" / lists.LIST
    was = path.read_bytes()
    pd.DataFrame({"symbol": ["a", "z"]}).to_parquet(path)
    with pytest.raises(Refused, match="2027-01-07 is not what the ledger names"):
        book.last(later)
    path.write_bytes(was)
    (path.parent / "another").write_text("x")
    with pytest.raises(Refused, match="is not what the ledger names"):
        book.last(later)
    (path.parent / "another").unlink()
    assert book.last(later)[0] == "2027-01-14"
    lines = (tmp_path / lists.LEDGER).read_text()
    for other in (lines.replace('"names":2', '"names":3', 1).replace('"names": 2', '"names": 3', 1), lines.splitlines(keepends=True)[1], lines.splitlines(keepends=True)[0]):
        assert other != lines
        (tmp_path / lists.LEDGER).write_text(other)
        with pytest.raises(RuntimeError):
            book.last(later)


def test_an_evening_that_was_stopped_halfway(tmp_path, monkeypatch):
    """Before its line it counts for nothing and may be made; after its line it is finished as it was."""
    book, day, later = lists.Book(tmp_path), pd.Timestamp("2027-01-07"), pd.Timestamp("2027-01-14")
    (book.new(day) / "half").write_text("x")
    assert book.last(day) == (None, [])
    with monkeypatch.context() as patch:
        patch.setattr(lists.os, "replace", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
        # the ledger's own head file is put in place by its own module, which has the same ``os``; the line is there all the same
        with pytest.raises(KeyboardInterrupt):
            _write(book, "2027-01-07", ["a", "b"])
    assert not book.at("2027-01-07").exists()
    _again(lists.Book(tmp_path), "2027-01-07")
    assert lists.Book(tmp_path).last(later) == ("2027-01-07", ["a", "b"]) and [p.name for p in book.at("2027-01-07").parent.iterdir()] == ["2027-01-07"]


def test_a_folder_that_no_line_names_is_not_overwritten_and_runtime_is_closed(tmp_path, monkeypatch):
    book = lists.Book(tmp_path)
    book.at("2027-01-07").mkdir(parents=True)
    with pytest.raises(Refused, match="no line of the ledger names it"):
        _write(book, "2027-01-07", ["a"])
    runtime = tmp_path / "runtime"                                                                 # a made-up one: nothing is written into the real one
    (runtime / "paper/other").mkdir(parents=True)
    (tmp_path / "link").symlink_to(runtime)
    for real in (lists.RUNTIME, runtime):
        monkeypatch.setattr(lists, "RUNTIME", real)
        for folder in (real, real / "anything", real / "paper", real / "paper/other", real / "paper/hybrid_evening/inside", real / "paper/hybrid_evening2", *([tmp_path / "link/paper/other"] if real == runtime else [])):
            with pytest.raises(Refused, match="no list is written below"):
                lists.Book(folder)
    _write(lists.Book(tmp_path / "link/paper/hybrid_evening"), "2027-01-07", ["a"])
    assert lists.Book(runtime / "paper/hybrid_evening").last(pd.Timestamp("2027-01-14")) == ("2027-01-07", ["a"])
    shutil.rmtree(runtime / "paper/hybrid_evening")
    (runtime / "paper/hybrid_evening").symlink_to(runtime / "paper/other")                          # under the right name another folder
    with pytest.raises(Refused, match="no list is written below"):
        lists.Book(runtime / "paper/hybrid_evening")


def test_a_list_without_its_second_computation_is_no_list_for_any_reader(tmp_path, counted):
    """Point (8) of the fourth supplement: until it came out the same again it counts for nothing, and on the next signal day it is void, by one line with the reason."""
    book, later, at = lists.Book(tmp_path), pd.Timestamp("2027-01-21"), lambda text: pd.Timestamp(text, tz="Asia/Shanghai")
    _write(book, "2027-01-07", ["a", "b"])
    _write(book, "2027-01-14", ["a", "c"], twice=False)
    assert [e["window"]["signal"] for e in book.standing()] == ["2027-01-07"] and book.last(later) == ("2027-01-07", ["a", "b"]) and [e["window"]["signal"] for e in book.without_an_end()] == ["2027-01-14"]
    book.tried(pd.Timestamp("2027-01-14"), NIGHT, "list", lists.SAME, "git", {"sha256": {lists.LIST: "of another list"}})
    assert len(book.standing()) == 1 and book.end_what_is_open(at("2027-01-14 23:00"), SESSIONS, "git") == [] and book.end_what_is_open(at("2027-01-21 21:59"), SESSIONS, "git") == []
    assert book.end_what_is_open(at("2027-01-21 22:00"), SESSIONS[SESSIONS <= "2027-01-20"], "git") == []                                          # the calendar does not know the next signal day, so nobody says that it is over
    assert book.end_what_is_open(at("2027-01-21 22:00"), SESSIONS, "git") == ["2027-01-14"] and book.end_what_is_open(at("2027-01-21 22:00"), SESSIONS, "git") == [] and book.last(later) == ("2027-01-07", ["a", "b"])
    made, void = [e for e in book.entries() if e["window"]["signal"] == "2027-01-14"]
    assert void["verdict"] == "VOID" and void["metrics"] == {"sha256": made["metrics"]["sha256"], "again": {}, "which differ": [], "why": void["metrics"]["why"], "inputs": "i", "model": "m"}
    assert "第二遍到下一个信号日 22:00 还没有做成" in void["metrics"]["why"]["zh"] and "had not been made by 22:00 of the next signal day" in void["metrics"]["why"]["en"]
    assert all(void["metrics"]["why"][x].endswith(lists.COUNTS_AS[x]) for x in ("zh", "en"))
    with pytest.raises(lists.Void, match="had not been made by 22:00"):
        book.not_void(pd.Timestamp("2027-01-14"))
    _write(book, "2027-01-28", [], lists.KEPT, twice=False)
    assert book.end_what_is_open(at("2027-02-04 22:00"), SESSIONS, "git") == ["2027-01-28"] and book.last(pd.Timestamp("2027-02-04")) == ("2027-01-07", ["a", "b"])


def test_the_second_computation_has_until_22_of_the_next_signal_day(counted):
    assert [str(lists.second_until(pd.Timestamp(day), SESSIONS)) for day in ("2027-01-07", "2027-02-04")] == ["2027-01-14 22:00:00", "2027-02-19 22:00:00"]
    with pytest.raises(Refused, match="has no signal day after"):
        lists.second_until(pd.Timestamp("2027-02-26"), SESSIONS)
