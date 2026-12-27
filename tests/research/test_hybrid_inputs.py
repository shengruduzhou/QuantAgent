"""The inputs of the hybrid model: each column against a slow second way, what is compared with whom, flags, coverage, and that nothing comes from later."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.research import hybrid_inputs as inputs  # noqa: E402
from tests.research import hybrid_world as world  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hybrid")
    store = world.store(folder / "store")
    sources, tables = world.sources(store), world.tables(store)
    said = inputs.build(folder / "inputs", store, tables, sources, world.ON, ())
    return store, sources, tables, inputs.Inputs(folder / "inputs", store), said


def test_the_groups_have_the_numbers_of_the_design():
    every = inputs.columns(world.ON).values()
    count = {group: sum(c.group == group for c in every) for group in (inputs.INTRADAY, inputs.FLOWS)}
    assert count == {inputs.INTRADAY: 54, inputs.FLOWS: 22 + 7 + 1} and len(inputs.STATE_COLUMNS) == 6
    off = inputs.columns({**world.ON, "inquiry": False})
    assert "inquiry" not in off and len(off) == 83
    for switches in ({}, {**world.ON, "inquiry": 1}, {**world.ON, "another": True}):
        with pytest.raises(ValueError, match="switches"):
            inputs.columns(switches)


def test_the_table_of_definitions_is_that_of_the_code():
    kept = pd.read_csv(REPO / "configs/alpha_c37_own_columns.csv")
    pd.testing.assert_frame_equal(kept, inputs.definitions())
    assert set(kept["column"]) == {*inputs.columns(world.ON), *inputs.STATE_COLUMNS, "normalised_layers", "bars"} and not kept["column"].duplicated().any() and not kept.isna().any().any()


def test_an_item_is_found_by_its_row(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("list,no,verdict,columns\nHQZ,1,in,a\nHQZ,2,in,b c\nHQZ,3,same,a\n")
    assert inputs.column_of(path, "HQZ 1") == "a" and inputs.column_of(REPO / "configs/alpha_c37_catalogue.csv", "HQZ B.2.2.1") == "bp"
    for wrong in ("HQZ 2", "HQZ 3", "HQZ 4"):
        with pytest.raises(ValueError, match="not one column"):
            inputs.column_of(path, wrong)


def test_a_window_against_its_formula_by_hand():
    draw = np.random.default_rng(5)
    f = {name: draw.lognormal(size=(3, 90)) for name in ("loan_purchases", "loan_repayments", "amount", "twap", "close", "volume", "block_discount", "block_amount")}
    f["loan_purchases"][0, 50:54], f["amount"][1, 60:66], f["volume"][2, 80] = np.nan, np.nan, 0
    f["loan_purchases"][0, 70] = np.nan
    got = inputs.over_window(inputs.WINDOWS["loans_net_20"], f)
    for stock in range(3):
        for t in range(90):
            days = [d for d in range(t - 19, t + 1) if d >= 0 and np.isfinite(f["loan_purchases"][stock, d]) and np.isfinite(f["amount"][stock, d])]
            want = np.nan
            if t >= 19 and len(days) >= 15:
                want = sum(f["loan_purchases"][stock, d] - f["loan_repayments"][stock, d] for d in days) / sum(f["amount"][stock, d] for d in days)
            np.testing.assert_allclose(got[stock, t], want, rtol=1e-12)
    assert np.isnan(got[1, 65:69]).all() and np.isfinite(got[1, 80])
    price = inputs.over_window(inputs.WINDOWS["twap_5"], f)
    days = [77, 78, 79, 81]                      # the day without a trade has no average price
    np.testing.assert_allclose(price[2, 81], np.mean([f["twap"][2, d] / f["close"][2, d] - 1 for d in days]))
    f["block_discount"][:], f["block_amount"][:] = 0, 0
    f["block_discount"][0, 40], f["block_amount"][0, 40], f["block_discount"][0, 45], f["block_amount"][0, 45] = 2, 98, -1, 51
    blocks = inputs.over_window(inputs.WINDOWS["block_discount_60"], f)
    np.testing.assert_allclose(blocks[0, 89], 1 / 150)
    assert np.isnan(blocks[1:]).all()


def test_a_ratio_of_shares_does_not_move_on_a_split():
    """Adjusted shares fall and the adjusted price stays when old and new shares are put on one scale; the money is the same."""
    f = {"short_balance": np.full((1, 30), 100.0), "close": np.full((1, 30), 5.0), "market_cap": np.full((1, 30), 1e4), "loan_balance": np.full((1, 30), 10.0)}
    out = inputs.balances(f)
    assert (out["shorts"] == 0.05).all() and np.isnan(out["shorts_change_20"][:, :20]).all() and (out["shorts_change_20"][:, 20:] == 0).all()


def test_the_evening_news_count_from_2018_and_have_no_flag(tmp_path):
    store = world.store(tmp_path / "store", last="2019-03-29", stocks=40)
    sources = world.sources(store)
    only = {name: name == "industry_attention" for name in inputs.GATED}
    silent = sources.news[(sources.news["industry"] != 2) | (sources.news["trade_date"] < "2019-01-01")]           # an industry without a word
    said = inputs.build(tmp_path / "a", store, inputs.Tables({}, np.empty(0)), inputs.Sources(sources.listed, news=silent), only, ())
    column = next(c for c in said["columns"] if c["name"] == "industry_attention")
    assert set(column["coverage"]) == {2018, 2019} and not any("industry_attention" in c.get("of", ()) for c in said["columns"])
    got = inputs.Inputs(tmp_path / "a", store)
    first = int(store.sessions.searchsorted(pd.Timestamp("2018-01-01")))
    x = got.read(np.array([first - 1, first, len(store.sessions) - 1]), ["industry_attention"])[0]
    assert (x[:, 0] == 0).all() and x[:, 1].any() and (x[np.asarray(store["industry"][:, -1]) == 2, 2] == 0).all() and x[:, 2].any()
    few = silent[(silent["industry"] == 1) | (silent["trade_date"] < "2019-01-01")]
    assert "industry_attention" in inputs.build(tmp_path / "b", store, inputs.Tables({}, np.empty(0)), inputs.Sources(sources.listed, news=few), only, ())["left out"]


def test_places_are_those_of_the_text():
    x = np.array([[1.0], [2], [2], [9], [np.nan], [5]])
    got = inputs.places(x, np.array([[True]] * 5 + [[False]]))
    np.testing.assert_allclose(got[:, 0], [0.5 / 4 - 0.5, 2 / 4 - 0.5, 2 / 4 - 0.5, 3.5 / 4 - 0.5, np.nan, np.nan])
    group = np.array([[1], [1], [1], [2], [1], [1]])
    got = inputs.places(x, np.ones((6, 1), bool), group, smallest=2)
    np.testing.assert_allclose(got[:, 0], [-0.375, 0, 0, 0, np.nan, 0.375])
    assert np.isnan(inputs.places(x, np.ones((6, 1), bool), np.where(group == 2, np.nan, group), smallest=2)[3, 0])       # no report: missing, not the middle
    many = np.random.default_rng(0).normal(size=(5400, 1))
    got = inputs.packed(inputs.places(many, np.ones((5400, 1), bool)))
    assert len(np.unique(got)) == 5400 and (np.argsort(got[:, 0]) == np.argsort(many[:, 0])).all()                       # no two places become one


def test_a_small_group_is_in_the_middle():
    x, group = np.random.default_rng(0).normal(size=(59, 1)), np.repeat([[1], [2]], [29, 30], axis=0)
    got = inputs.places(x, np.ones((59, 1), bool), group)
    assert (got[:29] == 0).all() and len(np.unique(got[29:])) == 30


def test_the_value_per_holder_is_compared_within_quarter_and_tenth(tmp_path):
    store = world.store(tmp_path / "store", stocks=500)
    day, first = len(store.sessions) - 1 - 185, int(store.sessions.searchsorted(pd.Timestamp("2016-01-04")))          # the middle of April
    sources = inputs.Sources(pd.Series(pd.Timestamp("2005-01-04"), index=store.symbols), world.reports(store.symbols[60:], store.sessions))      # the first 60 have none
    off = {name: name in inputs.HOLDERS for name in inputs.GATED}
    x, group = next((x, group) for column, x, group in inputs.own_values(store, sources, off, day, day) if column.name == "value_per_holder")
    universe, cap = np.asarray(store["universe"][:, day]), np.asarray(store["market_cap"][:, day], dtype=float)
    tenth = np.full(len(cap), -1)
    tenth[np.flatnonzero(universe)[np.argsort(cap[universe])]] = (np.arange(universe.sum()) + 0.5) * 10 // universe.sum()         # of the whole universe, whatever the quarter
    quarter = inputs.quarters(sources.holders, store.symbols, store.sessions[day:day + 1])[:, 0]
    assert day > first and len(np.unique(quarter[60:])) == 2
    got, sizes = inputs.places(x, universe[:, None], group)[:, 0], []
    assert np.isnan(got[:60]).all()
    for stock in np.flatnonzero(universe & np.isfinite(quarter)):
        beside = universe & (quarter == quarter[stock]) & (tenth == tenth[stock])
        sizes.append(beside.sum())
        want = 0 if beside.sum() < 30 else ((x[beside, 0] < x[stock, 0]).sum() + 0.5) / beside.sum() - 0.5
        np.testing.assert_allclose(got[stock], want, atol=1e-12)
    assert min(sizes) < 30 <= max(sizes)


def test_tenths_are_drawn_in_the_whole_universe():
    cap, universe = np.arange(100.0)[:, None], np.ones((100, 1), bool)
    universe[::2] = False
    assert np.bincount(inputs.tenths(cap, universe)[universe]).tolist() == [5] * 10 and (inputs.tenths(cap, universe)[~universe] == -1).all()


def test_an_event_is_measured_against_its_own_exchange():
    x, exchange = np.array([[1.0], [0], [0], [0]]), np.array(["SH", "SH", "SZ", "SZ"])
    np.testing.assert_allclose(inputs.less_exchange(x, np.array([[True], [True], [True], [False]]), exchange)[:, 0], [0.5, -0.5, 0, np.nan])


def test_terciles():
    draw = np.random.default_rng(6)
    state = draw.normal(size=900)
    got, mean = inputs.terciles(state), pd.Series(state).rolling(20).mean()
    assert np.isnan(got[:768]).all() and np.isfinite(got[768:]).all()
    assert set(got[768:]) == {-1, 0, 1}
    for t in range(768, 900):
        place = (mean[t - 749:t + 1].rank().iloc[-1] - 0.5) / 750
        assert got[t] == (-1 if place < 1 / 3 else 1 if place > 2 / 3 else 0)
    later = state.copy()
    later[850:] += 100
    assert (inputs.terciles(later)[768:850] == got[768:850]).all()


SESSIONS = pd.bdate_range("2015-01-01", "2016-12-30")


def _report(period, told, holders, ratio=np.nan, copied=pd.NA, status="OK", symbol="600001.SH"):
    known = SESSIONS[SESSIONS.searchsorted(pd.Timestamp(told), side="right")]
    return {"symbol": symbol, "report_period": pd.Timestamp(period), "ann_date": pd.Timestamp(told), "available_at": known, "holders": holders, "ratio_to_previous": ratio,
            "same_number_quarters_ago": copied, "quality_status": status}


def _holders(*rows, listed="2010-01-04"):
    symbols = pd.Index(["600001.SH"])
    values, quarter = inputs.holder_items(pd.DataFrame(rows), np.full((1, len(SESSIONS)), 1e9), pd.Series(pd.Timestamp(listed), index=symbols), symbols, SESSIONS)
    return {name: pd.Series(x[0], index=SESSIONS) for name, x in {**values, "quarter": quarter}.items()}


def test_items_of_the_shareholders():
    got = _holders(_report("2014-12-31", "2015-03-20", 1000), _report("2015-03-31", "2015-04-20", 1100, 1.1), _report("2015-06-30", "2015-08-20", 1210, 1.1),
                   _report("2015-12-31", "2016-03-10", 2420, 2.0), _report("2015-09-30", "2016-03-20", 5000, 4.0))
    change, size, early = got["holders_number_change"], got["value_per_holder"], got["report_earlier"]
    assert np.isnan(change["2015-04-20"]) and np.isclose(change["2015-04-21"], np.log(1.1)) and np.isclose(size["2015-04-21"], np.log(1e9 / 1100))
    assert np.isfinite(size["2015-10-30"]) and np.isnan(size["2015-11-02"])                          # the third quarter was due on 31 October
    assert np.isclose(size["2016-03-11"], np.log(1e9 / 2420)) and np.isclose(early["2016-03-11"], 79 - 70)
    assert np.isclose(size["2016-03-25"], np.log(1e9 / 2420))                                       # an older report that comes later changes nothing
    assert np.isnan(size["2016-05-03"]) and got["quarter"]["2016-05-03"] == 2015 * 4 + 3


def test_what_makes_the_change_missing():
    first, second = _report("2015-03-31", "2015-04-20", 1000), _report("2015-06-30", "2015-08-20", 1100, 1.1)
    day = "2015-08-21"
    assert np.isfinite(_holders(first, second)["holders_number_change"][day])
    assert np.isnan(_holders({**first, "same_number_quarters_ago": 1}, second)["holders_number_change"][day])
    assert np.isnan(_holders(first, {**second, "same_number_quarters_ago": 1})["holders_number_change"][day])
    assert np.isnan(_holders(first, second, listed="2014-09-01")["holders_number_change"][day])
    assert np.isnan(_holders({**first, "report_period": pd.Timestamp("2014-09-30")}, second)["holders_number_change"][day])
    lost = _holders(first, {**second, "quality_status": "NO_VALUE", "holders": pd.NA})
    assert np.isnan(lost["value_per_holder"][day])                                                  # not the number of the report before
    with pytest.raises(ValueError, match="two reports"):
        _holders(first, first)


def test_the_report_before_is_one_that_was_public_by_then():
    """The third quarter of 2015 came ten days after the year: the year was compared with the half-year, and nobody could know the late one."""
    half, year, late = _report("2015-06-30", "2015-08-20", 1000), _report("2015-12-31", "2016-03-10", 2000, 2.0), _report("2015-09-30", "2016-03-20", 4000, 4.0, copied=2)
    first, day, after = _report("2015-03-31", "2015-04-20", 1000), "2016-03-11", "2016-03-25"
    for rows in ((half, year, late), (half, year)):                                       # the late one has a mark of its own, which is not the mark of the half-year
        change = _holders(*rows)["holders_number_change"]
        assert change[day] == change[after] == np.log(2.0)
    assert np.isnan(_holders({**half, "same_number_quarters_ago": 1}, year, late)["holders_number_change"][day])
    assert np.isnan(_holders(first, year, late)["holders_number_change"][day])            # 275 days back, however near the late one
    lost = {**late, "report_period": pd.Timestamp("2015-09-30"), "ann_date": pd.Timestamp("2016-03-21"), "available_at": SESSIONS[-1]}
    two_late = {**half, "available_at": SESSIONS[-2]}                                     # two late ones: the search goes on behind both
    assert np.isnan(_holders(first, two_late, lost, year)["holders_number_change"][day])
    found = inputs.before_it(pd.DataFrame([first, two_late, lost, year]).assign(symbol="600001.SH"))
    assert found["report_period"].iloc[-1] == pd.Timestamp("2015-03-31") and found["report_period"].isna().tolist() == [True, False, False, False]
    before, now = _report("2015-06-30", "2016-08-25", 1000), _report("2016-06-30", "2016-08-20", 1000)         # last year's half-year comes after this year's
    assert np.isnan(_holders(before, now)["report_earlier"]["2016-08-30"]) and _holders({**before, "ann_date": pd.Timestamp("2015-08-30"), "available_at": SESSIONS[200]}, now)["report_earlier"]["2016-08-30"] == 10


def test_items_of_the_notices():
    def of(*rows):
        frame = pd.DataFrame(rows, columns=["available_at", "classes", "stage"]).assign(symbol="600001.SH", kind="notice")
        frame["available_at"] = pd.to_datetime(frame["available_at"], format="mixed")
        return {name: pd.Series(x[0], index=SESSIONS) for name, x in inputs.notice_items(frame, pd.Index(["600001.SH"]), SESSIONS).items()}

    plan = ("2015-03-02 18:00", "reduction_plan", "")
    running = of(plan)["reduction_running"]
    assert running["2015-03-02"] == 0 and running["2015-03-03"] == 1 and running.sum() == 125
    assert of(plan, ("2015-04-01", "reduction_done", "result"))["reduction_running"].sum() == 22    # until the day after the result
    assert of(plan, ("2015-04-01", "reduction_done", "progress"))["reduction_running"].sum() == 125
    assert of(plan, ("2015-03-02", "reduction_done", "ended"))["reduction_running"].sum() == 125     # the same day is not after it
    assert of(plan, ("2015-04-01", "reduction_done", "ended"), ("2015-04-10", "reduction_plan", ""))["reduction_running"]["2015-04-13"] == 1
    buying = of(("2015-03-02", "buyback_plan||other", ""), ("2015-05-01", "buyback_plan", "ended"))["company_buying"]
    assert buying.sum() == 125                                                                       # a later end does not undo a plan
    assert of(("2015-03-02", "exchange_inquiry", ""))["inquiry"].sum() == 250 and of(("2015-03-02", "investigation_penalty", ""))["investigation"].sum() == 250


def test_what_is_kept_and_which_columns_share_a_flag(made):
    store, _, tables, got, said = made
    assert set(said["left out"]) == {"block_discount_60", "industry_attention"}, "a rare event is dropped, the margin list is not"      # this world ends before the news begin
    flags = {c["name"]: c["of"] for c in said["columns"] if c["group"] == inputs.FLAGS}
    shared = next(names for names in flags.values() if "ep_ttm" in names)
    assert shared == ["ep_ttm", "bp"]                                                                # the same cells, one flag; sue has its own
    assert next(names for names in flags.values() if "sue" in names) == ["sue"]
    assert all(name in {n for names in flags.values() for n in names} for name in ("loans", "loans_net_20"))
    assert not any(name in names for names in flags.values() for name in ("inquiry", "close_20", "turnover_20"))
    days = np.arange(got.first, len(store.sessions), 7)
    universe = np.asarray(store["universe"][:, days])
    lost = np.isnan(tables.values[inputs.COMPANY]["ep_ttm"][:, days - got.first]) & universe
    flag = got.read(days, [next(name for name, names in flags.items() if "ep_ttm" in names)])[0]
    for t in range(len(days)):
        there = universe[:, t]
        assert (flag[:, t][~there] == 0).all() and abs(flag[there, t].mean()) < 1e-4
        assert not lost[:, t].any() or flag[lost[:, t], t].min() > flag[there & ~lost[:, t], t].max()


def test_missing_is_zero_when_read_and_stays_apart_when_stored(made):
    store, _, tables, got, _ = made
    days = np.array([got.first, got.first + 3, len(store.sessions) - 1])
    x, raw = got.read(days, ["sue", "turnover_20"]), got.raw(days, "sue")
    gone = np.isnan(tables.values[inputs.COMPANY]["sue"][:, days - got.first]) | ~np.asarray(store["universe"][:, days])
    assert (x[0][gone] == 0).all() and (raw[gone] == inputs.MISSING).all() and (raw[~gone] != inputs.MISSING).all()
    want = inputs.places(tables.values[inputs.PUBLISHED]["turnover_20"][:, days - got.first], np.asarray(store["universe"][:, days]))
    np.testing.assert_allclose(x[1], np.nan_to_num(want), atol=1 / inputs.SCALE)


def test_the_age_of_the_reports_is_ranked_in_the_whole_universe(made):
    store, _, tables, got, _ = made
    days = np.array([got.first + 75])            # the middle of April: some have told the first quarter, some only the year
    universe = np.asarray(store["universe"][:, days])
    quarter = tables.quarter[:, days - got.first]
    assert len(np.unique(quarter[universe])) > 1
    for name, group in ((inputs.AGE, None), ("sue", quarter)):
        want = inputs.places(tables.values[inputs.COMPANY][name][:, days - got.first], universe, group)
        np.testing.assert_allclose(got.read(days, [name])[0], np.nan_to_num(want), atol=1 / inputs.SCALE)


def test_what_stays_when_a_group_is_left_out(made):
    got = made[3]
    without = set(got.place) - set(got.without(inputs.COMPANY))
    assert without == {"ep_ttm", "bp", "sue"}                                                        # the age and every flag stay
    assert {got.group[n] for n in set(got.place) - set(got.without(inputs.INTRADAY, inputs.FLOWS))} == {inputs.INTRADAY, inputs.FLOWS}
    assert got.without() == list(got.place)
    with pytest.raises(ValueError, match="no such group"):
        got.without("flows")


def test_states_are_the_same_for_every_stock_of_the_universe(made):
    store, _, _, got, _ = made
    days = np.array([got.first + 5, got.first + 6])
    universe = np.asarray(store["universe"][:, days])
    x = got.states(days, universe)
    assert x.shape == (6, *universe.shape) and set(np.unique(x)) <= {-1, 0, 1} and (x[:, ~universe] == 0).all()
    assert all(len(np.unique(x[k][universe[:, t], t])) == 1 for k in range(6) for t in range(2))


def test_a_day_is_the_same_from_what_was_known_then(made):
    store, sources, _, got, _ = made
    for day in (got.first, got.first + 131):
        cut = world.cut(store, day)
        x, states, differ = inputs.as_known_on(day, got, cut, world.tables(store, day), world.known(sources, store.sessions[day]), world.ON)
        at = np.array([day])
        assert differ == [] and np.array_equal(x, got.read(at, list(got.place))) and np.array_equal(states, got.states(at, np.asarray(store["universe"][:, at])))


def test_a_value_from_later_is_seen_by_the_control(made):
    """Planted fault: a report that the stored inputs knew a day too early, and a field that was changed since."""
    store, sources, tables, got, _ = made
    day = got.first + 131
    cut, known = world.cut(store, day), world.known(sources, store.sessions[day])
    latest = known.holders["available_at"].max()
    late = inputs.Sources(known.listed, known.holders[known.holders["available_at"] < latest], known.notices, known.news)
    quarterly = inputs.Tables(world.tables(store, day).values, tables.quarter[:, :132])
    assert "value_per_holder" in inputs.as_known_on(day, got, cut, quarterly, late, world.ON)[2]
    changed = inputs.Tables({**quarterly.values, inputs.PUBLISHED: {n: x + (np.arange(len(x)) == 4)[:, None] * 9 for n, x in quarterly.values[inputs.PUBLISHED].items()}}, quarterly.quarter)
    assert set(inputs.as_known_on(day, got, cut, changed, known, world.ON)[2]) == {"turnover_20", "beta_250"}
    with pytest.raises(ValueError, match="do not end"):
        inputs.as_known_on(day, got, store, quarterly, known, world.ON)


def test_a_flag_that_differs_by_group_stops_the_control(made):
    """Planted fault: a column that shares a flag with another is missing where the other is not."""
    store, sources, _, got, _ = made
    day = got.first + 131
    given = world.tables(store, day)
    broken = {n: x.copy() for n, x in given.values[inputs.COMPANY].items()}
    broken["bp"][np.flatnonzero(np.isfinite(broken["bp"][:, -1]) & np.asarray(store["universe"][:, day]))[0], -1] = np.nan
    with pytest.raises(ValueError, match="no longer missing together"):
        inputs.as_known_on(day, got, world.cut(store, day), inputs.Tables({**given.values, inputs.COMPANY: broken}, given.quarter), world.known(sources, store.sessions[day]), world.ON)


def test_an_item_without_its_table_is_refused(made, tmp_path):
    store, sources, tables, _, _ = made
    with pytest.raises(ValueError, match="no table for"):
        inputs.build(tmp_path / "x", store, tables, inputs.Sources(sources.listed, None, sources.notices, sources.news), world.ON, ())


def test_the_items_of_the_two_tables_are_left_out_by_name_and_counted_again(made, tmp_path):
    """The gates of the tables say which items are out; the study's own count of the coverage may only agree with them."""
    store, sources, tables, whole, said = made
    thin = {group: {name: x.copy() for name, x in own.items()} for group, own in tables.values.items()}
    for group, name in ((inputs.COMPANY, "sue"), (inputs.PUBLISHED, "beta_250")):
        thin[group][name][:, ::2] = np.nan                                               # half of the days: under 60 % of 2016
    given = inputs.Tables(thin, tables.quarter)
    out = inputs.build(tmp_path / "a", store, given, sources, world.ON, ["beta_250", "sue"])
    assert set(out["left out"]) == {"sue", "beta_250", *said["left out"]} and out["left out"]["sue"]["group"] == inputs.COMPANY
    assert [c["name"] for c in out["columns"] if c["group"] == inputs.COMPANY] == ["ep_ttm", "bp", inputs.AGE] and not any("sue" in c.get("of", ()) for c in out["columns"])
    got = inputs.Inputs(tmp_path / "a", store)
    days = np.arange(got.first, len(store.sessions), 7)
    assert np.array_equal(got.read(days, ["bp", "turnover_20"]), whole.read(days, ["bp", "turnover_20"]))
    for tables_, dropped, why in ((given, ["beta_250"], "'sue': 0.4"), (given, [], "'beta_250': 0.4"), (tables, ["sue"], "'sue': 0.8"), (tables, ["an item"], r"\['an item'\]"), (tables, ["loans"], r"\['loans'\]")):
        with pytest.raises(ValueError, match="not those of the gates.*" + why):
            inputs.build(tmp_path / "b", store, tables_, sources, world.ON, dropped)
        assert not (tmp_path / "b/columns.json").exists()                                # nothing that a later step could take for finished


def test_a_value_outside_the_universe_is_not_used(made, tmp_path):
    store, sources, tables, whole, _ = made
    first = whole.first
    outside = ~np.asarray(store["universe"][:, first:])
    changed = inputs.Tables({group: {name: np.where(outside, np.float32(1e6), x).astype(np.float32) for name, x in own.items()} for group, own in tables.values.items()}, tables.quarter)
    inputs.build(tmp_path / "a", store, changed, sources, world.ON, ())
    got, days = inputs.Inputs(tmp_path / "a", store), np.arange(first, len(store.sessions))
    assert outside.sum() > 100 and list(got.place) == list(whole.place) and all(np.array_equal(got.raw(days, name), whole.raw(days, name)) for name in whole.place)


CATALOGUE = 'list,no,name,name_zh,verdict,columns,group,formula,changed,reason\nHQZ,1,a,a,in,ep_ttm ep_q,甲,x,,\nLWZ,1,a,a,same,ep_ttm,甲,,,same\nHQZ,2,b,b,in,beta_250,乙,x,,\nHQZ,3,c,c,out,,,,,no costs\n'


def test_the_catalogue_decides_the_columns(tmp_path):
    path = tmp_path / "catalogue.csv"
    path.write_text(CATALOGUE)
    assert inputs.catalogue(path) == {inputs.COMPANY: ["ep_ttm", "ep_q", inputs.AGE], inputs.PUBLISHED: ["beta_250"]}
    for wrong, why in ((CATALOGUE.replace("beta_250,乙", "ep_q,乙"), "two groups"), (CATALOGUE.replace("beta_250,乙", "beta_250,"), "no group"), (CATALOGUE.replace("beta_250", ""), "no group"),
                       (CATALOGUE.replace(",out,", ",maybe,"), "no such verdict")):
        path.write_text(wrong)
        with pytest.raises(ValueError, match=why):
            inputs.catalogue(path)


def test_a_table_without_a_column_of_the_catalogue_is_refused(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from quantagent import factors

    days, symbols = pd.bdate_range("2016-01-04", periods=5), pd.Index(["a", "b"])
    company, published = ModuleType("quantagent.factors.company_items"), ModuleType("quantagent.factors.published_items")
    company.ITEMS, company.FOLDER, published.ITEMS, published.FOLDER = {"ep_ttm": 0, inputs.AGE: 0}, "c", {"beta_250": 0}, "p"
    loaded = []
    company.load = lambda data, symbols, sessions, items, folder, sha256: loaded.append((data / folder / "company_events.parquet", sha256)) or {n: np.zeros((2, 5)) for n in items}
    published.load = lambda folder, pinned, name: loaded.append((folder / name, pinned)) or type("Items", (), {"symbols": pd.Index(["b", "c", "a"]), "sessions": days, "values": {"beta_250": np.arange(15.0).reshape(3, 5)}})
    for name, module in (("company_items", company), ("published_items", published)):
        monkeypatch.setitem(sys.modules, f"quantagent.factors.{name}", module)
        monkeypatch.setattr(factors, name, module, raising=False)
    (tmp_path / "c/r9").mkdir(parents=True)
    named = {inputs.COMPANY: (tmp_path / "c/r9/company_events.parquet", "1" * 64), inputs.PUBLISHED: (tmp_path / "p/manifest.json", "2" * 64)}
    pd.DataFrame({"symbol": ["a", "a"], "available_at": [days[2], days[4]], "report_period": pd.to_datetime(["2015-12-31", "2016-03-31"])}).to_parquet(tmp_path / "c/r9/company_events.parquet")
    wanted = {inputs.COMPANY: ["ep_ttm", inputs.AGE], inputs.PUBLISHED: ["beta_250"]}
    got = inputs.read_tables(tmp_path, named, wanted, symbols, days)
    assert got.values[inputs.PUBLISHED]["beta_250"][:, 0].tolist() == [10, 0] and np.isnan(got.quarter[0, 1]) and got.quarter[0, 2] == 2015 * 4 + 3
    assert loaded == [named[inputs.COMPANY], named[inputs.PUBLISHED]]                       # the folders and hashes that were named, whatever the modules say of themselves
    seen, quarters = [], inputs.quarters
    monkeypatch.setattr(inputs, "quarters", lambda rows, *a: seen.append(len(rows)) or quarters(rows, *a))
    early = inputs.read_tables(tmp_path, named, wanted, symbols, days[:4])                       # a table that ends earlier shows nothing of what came later
    assert seen == [1] and early.quarter[0, 3] == got.quarter[0, 3] == 2015 * 4 + 3 and got.quarter[0, 4] == 2016 * 4 and all(x.dtype == np.float32 for x in early.values[inputs.COMPANY].values())
    for group, name in ((inputs.COMPANY, "bp"), (inputs.PUBLISHED, "beta_60")):
        with pytest.raises(ValueError, match="it lacks"):
            inputs.read_tables(tmp_path, named, {**wanted, group: [*wanted[group], name]}, symbols, days)
    with pytest.raises(ValueError, match=r"has \['ep_ttm'\] besides"):
        inputs.read_tables(tmp_path, named, {**wanted, inputs.COMPANY: [inputs.AGE]}, symbols, days)
    with pytest.raises(ValueError, match="lacks stocks"):
        inputs.read_tables(tmp_path, named, wanted, pd.Index(["a", "z"]), days)
    with pytest.raises(ValueError, match="not other.parquet"):
        inputs.read_tables(tmp_path, {**named, inputs.COMPANY: (tmp_path / "c/r9/other.parquet", "1" * 64)}, wanted, symbols, days)
