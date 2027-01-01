"""The rows that go on with a registered table, rule by rule, on made-up tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from quantagent.data.ashare import later_tables as later
from quantagent.data.ashare import share_capital

D = pd.Timestamp
END, TO = D("2025-06-04"), D("2025-06-06")


def test_a_row_belongs_to_the_evening_on_which_it_was_public():
    table = pd.DataFrame({"symbol": list("abcd"), "available_at": ["2025-06-04 22:00:00", "2025-06-04 22:00:01", "2025-06-06 22:00:00", "2025-06-06 22:00:01"]})
    assert later.after(table, "available_at", END, TO)["symbol"].tolist() == ["b", "c"]
    assert later.after(table.assign(available_at=pd.to_datetime(table["available_at"])), "available_at", END, TO)["symbol"].tolist() == ["b", "c"]


def test_a_row_that_is_there_is_not_written_again():
    rows = pd.DataFrame({"symbol": ["a", "a", "b"], "effective_date": [D("2025-01-01"), D("2025-02-01"), D("2025-01-01")]})
    fresh, had = later.without(rows, rows.iloc[[0]], ["symbol", "effective_date"])
    assert had == 1 and fresh.index.tolist() == [0, 1] and fresh["symbol"].tolist() == ["a", "b"]


def test_a_file_has_the_columns_and_the_types_of_the_registered_one():
    schema = pa.schema([("symbol", pa.string()), ("day", pa.timestamp("ns")), ("n", pa.int64()), ("gone", pa.float64())])
    frame = pd.DataFrame({"gone": [None, None], "n": [1.0, 2.0], "symbol": ["a", "b"], "day": pd.DatetimeIndex(["2025-06-05", None]).astype("datetime64[us]")})
    table = later.conform(frame, schema)
    assert table.schema.equals(schema) and table.column("gone").null_count == 2
    with pytest.raises(ValueError, match="other columns.*more"):
        later.conform(frame.assign(more=1), schema)
    with pytest.raises(ValueError, match="other columns.*gone"):
        later.conform(frame.drop(columns="gone"), schema)
    with pytest.raises(pa.ArrowInvalid):
        later.conform(frame.assign(n=[1.0, 2.5]), schema)


def test_a_comparison_counts_every_kind_of_difference():
    theirs = pd.DataFrame({"symbol": list("abcde"), "x": [1.0, 2.0, np.nan, 4.0, 5.0], "why": ["", None, "k", "k", "k"], "source": "one"})
    ours = pd.DataFrame({"symbol": list("abcdf"), "x": [1.0 + 1e-12, 2.0, np.nan, 4.1, 5.0], "why": ["", None, "k", "k", "k"], "source": "two"})
    said = later.compare(ours, theirs, ["symbol"], apart=["source"])
    assert {k: said[k] for k in ("equal", "different", "missing", "additional")} == {"equal": 3, "different": 1, "missing": 1, "additional": 1}
    assert said["by column"] == {"x": 1, "source": 4} and said["names"] == {"different": ["d"], "missing": ["e"], "additional": ["f"]}
    assert later.compare(ours, theirs, ["symbol"])["different"] == 4
    assert later.compare(ours.assign(x=[1.0, 2.0, 0.0, 4.0, 5.0]), theirs, ["symbol"], apart=["source"])["different"] == 1                # a value where the other has none
    lists = pd.DataFrame({"symbol": ["a", "b"], "v": [[1, 2], [3]]})
    assert later.compare(lists.assign(v=[[1, 2], [4]]), lists, ["symbol"])["different"] == 1


# -- industries -----------------------------------------------------------------------------------------------

def industries() -> tuple[pd.DataFrame, pd.DataFrame]:
    early, late = D("2020-01-01"), D("2025-06-05")
    registered = pd.DataFrame({"symbol": ["a", "b"], "start_date": early, "end_date": pd.NaT, "available_at": early})
    whole = pd.DataFrame({"symbol": ["a", "a", "b", "a"], "start_date": [early, late, early, D("2025-06-09")], "end_date": [D("2025-06-04"), D("2025-06-08"), pd.NaT, pd.NaT],
                          "available_at": [early, late, early, D("2025-06-09")]})
    return registered, whole


def test_a_membership_that_ended_later_was_in_force_on_the_evening():
    registered, whole = industries()
    rows = later.industry_after(whole, END, TO)
    assert len(rows) == 1 and rows["start_date"][0] == D("2025-06-05") and pd.isna(rows["end_date"][0])
    assert later.industry_after(whole, END, D("2025-06-09"))["end_date"].tolist()[0] == D("2025-06-08")
    assert later.closed_otherwise(registered, whole, END) == []


def test_an_old_membership_that_does_not_end_before_its_successor_is_named():
    registered, whole = industries()
    whole.loc[0, "end_date"] = D("2025-06-02")
    assert later.closed_otherwise(registered, whole, END) == ["a"]
    registered, whole = industries()
    whole.loc[2, "end_date"] = D("2025-06-05")                     # ended, and nothing followed
    assert later.closed_otherwise(registered, whole, END) == ["b"]


# -- the register of stocks -----------------------------------------------------------------------------------

def register(**more) -> pd.DataFrame:
    rows = pd.DataFrame({"symbol": ["600001.SH", "600002.SH", "600003.SH"], "name": ["A", "B", "C"], "status": "listed", "listing_date": D("2010-01-04"), "delisting_date": pd.NaT,
                         "security_type": "A_share", "exchange": "SSE", "origin": "x", "source": "x", "available_at": D("2010-01-04"), "total_shares": 1.0, "current_st": False, "bse_legacy_code": False})
    return rows.assign(**more)


def listing(*rows) -> pd.DataFrame:
    return pd.DataFrame([dict(zip(("symbol", "name", "listing_date"), r)) | {"source": "list", "read_at": "2025-07-01"} for r in rows], columns=["symbol", "name", "listing_date", "source", "read_at"])


def test_new_stocks_come_from_the_list_and_delistings_from_the_register():
    listed = listing(("301609.SZ", "N", D("2025-06-05")), ("688999.SH", "later", D("2025-06-09")), ("920001.BJ", "no day", pd.NaT), ("301610.SZ", "no bar", D("2025-06-05")))
    first = pd.Series({"301609.SZ": D("2025-06-05"), "688999.SH": D("2025-06-09"), "920001.BJ": D("2025-06-06"), "300999.SZ": D("2025-06-06")})
    delisted = pd.Series({"600002.SH": D("2025-06-06"), "600003.SH": D("2025-06-20")})
    rows, unsure = later.master_after(register(), listed, delisted, END, TO, first)
    rows = rows.set_index("symbol")
    assert sorted(rows.index) == ["301609.SZ", "600002.SH", "920001.BJ"]                            # one listed after the evening and one without a bar are not there
    assert rows.loc["600002.SH", "delisting_date"] == D("2025-06-06") and rows.loc["600002.SH", "status"] == "delisted"
    assert rows.loc["301609.SZ", "available_at"] == rows.loc["301609.SZ", "listing_date"] == D("2025-06-05") and pd.isna(rows.loc["301609.SZ", "total_shares"])
    assert rows.loc["920001.BJ", "listing_date"] == D("2025-06-06")
    assert unsure == {"listed on the day of their first bar": ["920001.BJ"], "listed before the end and not in the registered file": [], "bars without a stock": ["300999.SZ"]}
    old = later.master_after(register(), listing(("000009.SZ", "old", D("1995-01-04"))), delisted, END, TO, pd.Series({"000009.SZ": TO}))
    assert old[1]["listed before the end and not in the registered file"] == ["000009.SZ"] and "000009.SZ" not in set(old[0]["symbol"])


def test_a_stock_that_left_later_is_listed_on_the_evening():
    told = register(delisting_date=[D("2025-06-20"), D("2025-06-05"), pd.NaT], status=["delisted", "delisted", "listed"])
    seen = later.known_stocks(pd.concat([register(), told]), TO)
    assert len(seen) == 3 and seen["status"].tolist() == ["listed", "delisted", "listed"] and seen["delisting_date"].isna().tolist() == [True, False, True]


def test_a_stock_is_written_off_once_and_on_the_first_session_after_it_left():
    previous, day = D("2025-06-05"), D("2025-06-06")
    stocks = register(delisting_date=[D("2025-06-05"), D("2025-05-20"), D("2025-05-20")])
    before = pd.DataFrame({"symbol": ["600001.SH", "600002.SH"], "delisting_writeoff": [False, False]})
    kept, late = later.leaving_days(stocks, before, previous, day)
    assert kept["symbol"].tolist() == ["600001.SH", "600002.SH"] and late == ["600002.SH"]          # the third left long ago, and nobody held a row of it
    assert kept["delisting_date"].tolist() == [previous, previous]
    kept, _ = later.leaving_days(stocks, before.assign(delisting_writeoff=True), previous, day)
    assert not len(kept)
    assert later.leaving_days(register(listing_date=D("2025-06-09")), before, previous, day)[0].empty


# -- what a source gave ---------------------------------------------------------------------------------------

def stored(n, **other):
    return pd.DataFrame({"symbol": [f"60000{i}.SH" for i in range(n)], "ex_date": D("2025-06-02")} | other)


@pytest.mark.parametrize("gone, again, why, named", [(0, 0, "", 0), (3, 0, "", 0), (3, 3, "", 3), (4, 4, "4 rows of the last 70 days are gone", 4), (2, 1, "two readings lack other rows, 2 and 1", 1)])
def test_up_to_three_rows_may_be_gone_when_two_readings_agree(gone, again, why, named):
    asked = []
    reading = later.read_twice(stored(6).iloc[gone:], lambda names: asked.append(names) or stored(6).iloc[again:].assign(reading=2), stored(6), ["symbol", "ex_date"], "ex_date", TO)
    assert (reading.why, len(reading.gone)) == (why, named) and [len(a) for a in asked] == ([gone] if gone else [])
    assert ("reading" in reading.frame) == bool(gone) and (not named or reading.gone[0] == "600000.SH 2025-06-02")


def test_only_the_rows_of_the_last_70_days_are_looked_for():
    rows = stored(3).assign(ex_date=[TO - pd.Timedelta(days=70), TO - pd.Timedelta(days=69), TO + pd.Timedelta(days=1)])
    assert later.no_longer_there(rows, rows.iloc[:0], ["symbol", "ex_date"], "ex_date", TO) == ["600001.SH 2025-03-29"]
    assert later.no_longer_there(rows, rows.assign(number=9), ["symbol", "ex_date"], "ex_date", TO) == []                  # another number is no other row


# -- the closing capture --------------------------------------------------------------------------------------

UNTIL = D("2025-06-09 09:15")


def capture(day=TO, at="2025-06-06 17:13:00"):
    evidence = pd.DataFrame({"symbol": ["600001.SH", "600002.SH", "900957.SH"], "trade_date": day, "trading_status": ["TRADED", "HALTED", "TRADED"], "available_at": at})
    return pd.DataFrame({"symbol": ["600001.SH", "900957.SH"], "trade_date": day, "available_at": at}), evidence


def test_a_capture_is_of_the_day_of_its_evening_and_of_a_shares():
    bars, evidence = later.night_bars(*capture(), TO, UNTIL)
    assert bars["symbol"].tolist() == ["600001.SH"] and evidence["symbol"].tolist() == ["600001.SH", "600002.SH"]
    for at in ("2025-06-06 15:30:00", "2025-06-09 09:15:00"):                     # the closing prices stay what they are until the next session
        later.night_bars(*capture(at=at), TO, UNTIL)
    for at in ("2025-06-06 15:29:59", "2025-06-09 09:15:01"):
        with pytest.raises(ValueError, match="not made between 15:30 and 2025-06-09 09:15"):
            later.night_bars(*capture(at=at), TO, UNTIL)
    with pytest.raises(ValueError, match="one row per stock of 2025-06-06"):
        later.night_bars(*capture(day=D("2025-06-05")), TO, UNTIL)
    bars, evidence = capture()
    with pytest.raises(ValueError, match="one row per stock"):
        later.night_bars(pd.concat([bars, bars]), evidence, TO, UNTIL)
    with pytest.raises(ValueError, match="traded in the evidence and not in the bars.*600002"):
        later.night_bars(bars, evidence.assign(trading_status="TRADED"), TO, UNTIL)


def test_what_the_capture_does_not_say_stays_unknown():
    evidence = pd.DataFrame({"symbol": list("abc"), "trading_status": ["HALTED", "TRADED", "TRADED"], "risk_warning": [True, False, None], "delisting_period": [False, True, False]})
    states = later.states_of_tonight(evidence, TO)
    assert states["halts"]["symbol"].tolist() == ["a"] and states["halts"]["effective_end"].tolist() == [TO]
    assert dict(zip(states["st"]["symbol"], states["st"]["state"])) == {"a": "TRUE", "b": "FALSE"}
    assert states["delisting_periods"]["symbol"].tolist() == ["b"]


# -- ex-days --------------------------------------------------------------------------------------------------

PREVIOUS = D("2025-06-05")


def prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    before = pd.DataFrame({"symbol": ["a", "b", "c", "gone"], "close": [10.0, 20.0, 30.0, 1.0], "delisting_writeoff": [False, False, False, True]})
    return before, pd.DataFrame({"symbol": ["a", "b", "c", "new"], "prev_close": [10.0, 19.5, 30.0, 8.0]})


def factors(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["symbol", "effective_date", "hfq_factor"]).astype({"effective_date": "datetime64[ns]"})


def before_tonight(steps=None, still_open=None) -> later.Before:
    steps = steps if steps is not None else factors(("a", D("2020-01-01"), 2.0), ("b", D("2020-01-01"), 3.0), ("c", D("2020-01-01"), 1.0))
    return later.Before(PREVIOUS, prices()[0], pd.DataFrame(), steps, pd.DataFrame(), still_open or {})


def test_the_vendor_is_asked_for_a_moved_price_an_announcement_a_first_session_and_an_open_stock():
    pair = later.references(*prices())
    assert dict(zip(pair["symbol"], pair["moved"])) == {"a": False, "b": True, "c": False, "new": False}
    records = pd.DataFrame({"symbol": ["c", "a", "a"], "ex_date": [TO, PREVIOUS, D("2025-06-09")]})
    assert later.to_ask(pair, records, {"z": "2025-06-03"}, PREVIOUS, TO) == {"the previous close moved": ["b"], "first session": ["new"], "announced for today": ["c"], "open since an earlier day": ["z"]}


def test_a_step_is_put_on_the_level_of_the_panel():
    pair = later.references(*prices())
    page = factors(("b", D("2020-01-01"), 6.0), ("b", TO, 6.0 * 20 / 19.5), ("b", D("2025-06-10"), 9.0))                   # the vendor is on another level, and knows of a day to come
    steps, known, said = later.steps_of_tonight(before_tonight(), page, pair, ["b"], TO)
    assert steps["effective_date"].tolist() == [TO] and steps["hfq_factor"].tolist() == pytest.approx([3.0 * 20 / 19.5])
    assert known.eq(TO).all() and not said["open"] and said["steps against the exchange's price"]["largest relative difference"] == pytest.approx(0, abs=1e-12)
    far = later.steps_of_tonight(before_tonight(), factors(("b", D("2020-01-01"), 3.0), ("b", TO, 3.3)), pair, ["b"], TO)[2]
    assert far["steps against the exchange's price"]["over one in a thousand"] == 1


def test_a_step_of_tonight_that_was_known_before_is_a_step_of_tonight():
    """A later reading of the pages, as a proof uses it, holds the step already: it must not count as the level of the session before."""
    known = factors(("b", D("2020-01-01"), 3.0), ("b", TO, 3.0 * 20 / 19.5))
    steps, _, said = later.steps_of_tonight(before_tonight(known), known, later.references(*prices()), ["b"], TO)
    assert len(steps) == 1 and not said["open"]


@pytest.mark.parametrize("page", [factors(("b", D("2020-01-01"), 3.0)), factors()])
def test_a_page_without_the_step_leaves_the_stock_open(page):
    steps, known, said = later.steps_of_tonight(before_tonight(), page, later.references(*prices()), ["b"], TO)
    assert steps.empty and list(said["open"]) == ["b"] and known["b"] == PREVIOUS and known.drop("b").eq(TO).all()


def test_an_open_stock_stays_open_until_its_evenings_are_made_again():
    page = factors(("b", D("2020-01-01"), 3.0), ("b", TO, 3.1))
    _, known, said = later.steps_of_tonight(before_tonight(still_open={"b": "2025-06-05"}), page, later.references(*prices()), ["b"], TO)
    assert said["open"] == {"b": "open since 2025-06-05"} and known["b"] == PREVIOUS


# -- shares ---------------------------------------------------------------------------------------------------

def share_table() -> pd.DataFrame:
    rows = [("a", "2024-01-01", "2024-01-02", 100, 80), ("a", "2025-06-06", "2025-06-05", 120, 90), ("a", "2025-06-01", "2025-06-07", 999, 999), ("b", "2024-01-01", "2024-01-02", 50, 50), ("b", "2025-01-01", "2025-01-01", 0, 60)]
    frame = pd.DataFrame(rows, columns=["symbol", "effective_date", "notice_date", "total_shares", "listed_a_shares"])
    frame[["effective_date", "notice_date"]] = frame[["effective_date", "notice_date"]].apply(pd.to_datetime)
    return frame.assign(available_at=frame[["effective_date", "notice_date"]].max(axis=1), quality_status="OK")


def test_the_shares_of_an_evening_are_those_of_the_registered_rule():
    rng, names = np.random.default_rng(1), pd.Index(["a", "b", "c", "d"])
    days = pd.date_range("2025-05-20", "2025-06-10")
    many = pd.DataFrame({"symbol": rng.choice(names[:3], 60), "effective_date": rng.choice(days, 60), "notice_date": rng.choice(days, 60), "total_shares": rng.integers(0, 9, 60) * 1.0, "listed_a_shares": rng.integers(0, 9, 60) * 1.0})
    many = many.assign(available_at=many[["effective_date", "notice_date"]].max(axis=1), quality_status=rng.choice(["OK", "EMPTY"], 60, p=[0.9, 0.1]))
    for table in (share_table(), many):
        for column in ("total_shares", "listed_a_shares"):
            theirs = share_capital.shares_asof(table, days + later.LATEST, names, column)
            ours = np.array([later.shares_on(table, day, column).reindex(names).to_numpy() for day in days])
            np.testing.assert_array_equal(ours, theirs)


def test_a_question_is_asked_once_for_a_difference():
    evidence = pd.DataFrame({"symbol": ["a", "b"], "total_shares": [120.4, 50.0], "float_shares": [90.0, 55.0]})
    names, found = later.share_questions(share_table(), evidence, TO, {})
    assert names == ["b"] and found == {"b": [50.0, 55.0, 50.0, 60.0]}                                # 120.4 is 120, rounded
    assert later.share_questions(share_table(), evidence, TO, found)[0] == []
    assert later.share_questions(share_table(), evidence.assign(float_shares=[90.0, 56.0]), TO, found)[0] == ["b"]
    assert later.share_questions(share_table(), evidence.assign(float_shares=[90.0, np.nan]), TO, {})[0] == []
