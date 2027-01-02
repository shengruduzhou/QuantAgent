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
    assert unsure == {"listed on the day of their first bar": ["920001.BJ"], "listed before the end and not in the registered file": [], "bars without a stock": ["300999.SZ"],
                      "the first bar on another session than the listing day of the list": [], "a listing day from the first bar for which the list now has another": []}
    old = later.master_after(register(), listing(("000009.SZ", "old", D("1995-01-04"))), delisted, END, TO, pd.Series({"000009.SZ": TO}))
    assert old[1]["listed before the end and not in the registered file"] == ["000009.SZ"] and "000009.SZ" not in set(old[0]["symbol"])


PLACEHOLDER = D("1970-01-01")


@pytest.mark.parametrize("registered", [PLACEHOLDER, pd.NaT, D("1990-12-18")])
@pytest.mark.parametrize("in_the_list, day, guessed", [(D("2025-06-05"), D("2025-06-05"), False), (pd.NaT, D("2025-06-06"), True), (None, D("2025-06-06"), True)])
def test_a_registered_stock_without_a_listing_day_is_as_good_as_a_new_one(registered, in_the_list, day, guessed):
    """It gets the day of the list, or that of its first bar where the list has none or does not have the stock; once in the rows, also when it has left since, and only when it has a bar."""
    table = pd.concat([register(), register().iloc[:2].assign(symbol=["301609.SZ", "301610.SZ"], name=["N", "no bar"], listing_date=registered)], ignore_index=True)
    listed = listing(("301610.SZ", "no bar", D("2025-06-05")), *([("301609.SZ", "N of the list", in_the_list)] if in_the_list is not None else []))
    for delisted in (pd.Series(dtype="datetime64[ns]"), pd.Series({"301609.SZ": D("2025-06-06")})):
        rows, unsure = later.master_after(table, listed, delisted, END, TO, pd.Series({"301609.SZ": D("2025-06-06")}))
        row, = rows.itertuples()
        assert row.symbol == "301609.SZ" and row.listing_date == row.available_at == day and row.name == ("N" if in_the_list is None else "N of the list") and pd.isna(row.total_shares) and row.status == ("delisted" if len(delisted) else "listed")
        assert unsure == {"listed on the day of their first bar": ["301609.SZ"] * guessed, "listed before the end and not in the registered file": [], "bars without a stock": [],
                          "the first bar on another session than the listing day of the list": [] if guessed else [{"symbol": "301609.SZ", "listed": "2025-06-05", "first bar": "2025-06-06"}],
                          "a listing day from the first bar for which the list now has another": []}


EARLIER = D("2025-06-02")


@pytest.mark.parametrize("in_the_list, day, named", [
    (D("2025-06-03"), D("2025-06-03"), {"the list": "2025-06-03", "taken": True}), (D("2025-06-05"), D("2025-06-05"), {"the list": "2025-06-05", "taken": True}), (D("2011-01-04"), D("2025-06-04"), {"the list": "2011-01-04", "taken": False}),
    (EARLIER, D("2025-06-04"), {"the list": str(EARLIER.date()), "taken": False}), (D("2025-06-04"), D("2025-06-04"), None), (pd.NaT, D("2025-06-04"), None), (TO + pd.Timedelta(days=3), D("2025-06-04"), None), (None, D("2025-06-04"), None)])
@pytest.mark.parametrize("left", [False, True])
def test_a_day_from_the_first_bar_gives_way_as_soon_as_the_list_has_one(in_the_list, day, named, left):
    """A day that came from a list before stays, as does that of a registered stock."""
    bar, gone = D("2025-06-04"), pd.Series({"301609.SZ": TO} if left else {}, dtype="datetime64[ns]")
    before = later.master_after(register(source_timestamp="x"), listing(("301609.SZ", "N", pd.NaT), ("301610.SZ", "M", bar)), pd.Series(dtype="datetime64[ns]"), EARLIER, bar, pd.Series({"301609.SZ": bar, "301610.SZ": bar}))[0]
    whole, moved = pd.concat([register(source_timestamp="x"), before], ignore_index=True), D("2025-06-05")
    listed = listing(("301610.SZ", "M", moved), ("600001.SH", "A", moved), *([("301609.SZ", "N", in_the_list)] if in_the_list is not None else [])).assign(read_at="2025-06-06 09:00:00")
    rows, unsure = later.master_after(whole, listed, gone, EARLIER, TO, pd.Series(dtype="datetime64[ns]"))
    made = rows.set_index("symbol")
    assert sorted(rows["symbol"]) == ["301609.SZ", "301610.SZ"] and made.loc["301610.SZ", "listing_date"] == bar
    assert made.loc["301609.SZ", "listing_date"] == made.loc["301609.SZ", "available_at"] == day and made.loc["301609.SZ", "status"] == ("delisted" if left else "listed")
    assert unsure["a listing day from the first bar for which the list now has another"] == ([{"symbol": "301609.SZ", "first bar": "2025-06-04"} | named] if named else [])
    assert not unsure["listed before the end and not in the registered file"] and not unsure["listed on the day of their first bar"] and not unsure["bars without a stock"]
    from_the_list = pd.notna(in_the_list) and EARLIER < in_the_list <= TO
    assert made.loc["301609.SZ", ["origin", "source_timestamp"]].tolist() == (["tickflow_live", "2025-06-06 09:00:00"] if from_the_list else [later.FIRST_BAR, before.set_index("symbol").loc["301609.SZ", "source_timestamp"]])
    assert rows.dtypes.to_dict() == before.dtypes.to_dict()
    again = later.master_after(pd.concat([whole, rows], ignore_index=True).drop_duplicates("symbol", keep="last"), listed, gone, EARLIER, TO, pd.Series(dtype="datetime64[ns]"))
    assert not from_the_list or again[1]["a listing day from the first bar for which the list now has another"] == []                     # named on the evening of the change


def test_a_stock_without_a_listing_day_in_either_file_is_named():
    """Its symbol stands in the register, its day does not: the list says a day from before the study's end, which the rows that go on cannot hold."""
    table = register().assign(listing_date=[PLACEHOLDER, D("2010-01-04"), D("1990-12-01")], delisting_date=[pd.NaT, pd.NaT, END])
    rows, unsure = later.master_after(table, listing(("600001.SH", "A", D("2011-01-04"))), pd.Series(dtype="datetime64[ns]"), END, TO, pd.Series({"600001.SH": TO, "600002.SH": TO, "600003.SH": TO}))
    assert not len(rows) and unsure["listed on the day of their first bar"] == [] and unsure["bars without a stock"] == ["600001.SH"]                         # the third was traded before the market opened officially, and has left


@pytest.mark.parametrize("end, named", [(TO, []), (TO - pd.Timedelta(days=1), ["600001"]), (pd.NaT, [])])
def test_an_industry_holds_on_its_last_day(end, named):
    history = pd.DataFrame({"code": ["600001"], "inclusion": D("2020-01-01"), "industry_code": "110000", "updated": D("2020-01-01")})
    table = pd.DataFrame({"symbol": ["600001.SH"], "start_date": D("2020-01-01"), "end_date": [end]}).astype({"end_date": "datetime64[ns]"})
    assert sum(later.not_taken(history, table, {"600001"}, r"60\d{4}", TO).values(), []) == named


@pytest.mark.parametrize("one, other, limit", [(1.134, 1.08, 0.05), (1.176, 1.12, 0.05), (1.2075, 1.15, 0.05), (1.0605, 1.01, 0.05), (1.0261, 1.08, 0.05 - 1e-9), (1.1055, 1.1, 0.005), (1.1011, 1.1, 0.001)])
def test_a_ratio_is_rounded_before_a_limit_sees_it(one, other, limit):
    """Exactly on the limit by the decimal numbers, whatever binary makes of them."""
    far = later.off_by(one, other)
    assert far == pytest.approx(round(limit, 9), abs=1e-12) if limit != 0.05 - 1e-9 else far == 0.049907407
    assert later.off_by(pd.Series([one]), pd.Series([other])).tolist() == [far]
    assert not later.off_by(np.nan, other) >= 0 and later.too_far(one, other) == (limit == 0.05)


EXACT = [(1.134, 1.08), (1.176, 1.12), (1.2075, 1.15)]


@pytest.mark.parametrize("vendor, exchange", EXACT)
def test_a_step_exactly_five_percent_off_is_unresolved_and_no_dispute(vendor, exchange):
    assert later.too_far(vendor, exchange) and later.too_far(pd.Series([vendor]), pd.Series([exchange])).all() and not later.too_far(vendor - 1e-6, exchange)


def test_terms_exactly_five_percent_off_give_no_stand_in():
    assert "another step, 5.0% away" in later.stand_in(9.3, 5.25, (4.3, 0.0))[2] and later.stand_in(9.3, 5.25, (4.299, 0.0))[2] == ""


def test_an_earlier_step_exactly_a_thousandth_off_is_the_same():
    """Third supplement, (3): more than 0.1%. Fourth, (4): a mended size is less than 0.5% from the exchange's."""
    day = D("2025-05-20")
    for have, now, disputed, changed in ((1.02, 1.02102, {}, False), (1.02, 1.02103, {}, True), (1.3, 1.01505, {day: 1.01}, True), (1.3, 1.01504, {day: 1.01}, False)):
        own = pd.DataFrame({"effective_date": [day], "source": "vendor"})
        got = later._changed(pd.Series({day: now}), pd.Series({day: have}), own, [], [], [], disputed)
        assert bool(got) == changed, (have, now)


def test_the_market_opens_on_one_day():
    pytest.importorskip("torch")                           # the evening's tables stand on a module of the study that loads it
    from quantagent.research import hybrid_evening_tables
    assert later.MARKET_OPENS == hybrid_evening_tables.MARKET_OPENS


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


@pytest.mark.parametrize("gone, again, why, named", [(0, 0, "", 0), (3, 0, "", 0), (3, 3, "", 3), (4, 4, "4 rows of the last 70 days are gone since 2025-06-06", 4), (2, 1, "two readings lack other rows, 2 and 1", 1)])
def test_up_to_three_rows_may_be_gone_when_two_readings_agree(gone, again, why, named):
    asked = []
    reading = later.read_twice(stored(6).iloc[gone:], lambda names: asked.append(names) or stored(6).iloc[again:].assign(reading=2), stored(6), ["symbol", "ex_date"], "ex_date", TO)
    assert (reading.why, len(reading.gone)) == (why, named) and [len(a) for a in asked] == ([gone] if gone else [])
    assert ("reading" in reading.frame) == bool(gone) and (not named or reading.gone[0] == "600000.SH 2025-06-02")


def lost_rows(*rows):
    return pd.DataFrame(rows, columns=["name", "day", "since"]).astype(later.nothing_lost().dtypes.to_dict())


def test_rows_that_earlier_evenings_lost_count_for_the_ten_and_not_for_the_three_of_tonight():
    keys, since = ["symbol", "ex_date"], D("2025-06-03")
    whole, asked = stored(9), []
    before = lost_rows(*((f"60000{n}.SH 2025-06-02", D("2025-06-02"), since) for n in range(3)), ("600009.SH 2025-06-02", D("2025-06-02"), since), ("600010.SH 2025-03-28", D("2025-03-28"), D("2025-03-31")))
    for left, unasked, why in ((whole.iloc[3:], 0, "4 rows of the last 70 days are gone since 2025-06-03"), (whole.iloc[3:], 5, None), (whole.iloc[6:], 5, None), (whole.iloc[6:], 6, None)):
        others = lost_rows(*((f"30000{n}.SZ 2025-05-0{n + 1}", D(f"2025-05-0{n + 1}"), D(f"2025-05-1{n}")) for n in range(unasked)))
        mine = before if why else before.drop(index=3)
        reading = later.read_twice(left, lambda names: asked.append(names) or left, whole, keys, "ex_date", TO, mine, others)
        number = 9 - len(left) + unasked + bool(why)
        assert reading.why == (why or ("12 rows of the last 70 days are gone together" if number == 12 else "11 rows of the last 70 days are gone together" if number == 11 else "")) and len(reading.lost) == number
        assert len(reading.gone) == 6 - len(left) and "600010.SH 2025-03-28" not in set(reading.lost["name"])                     # older than 70 days
        assert reading.lost.set_index("name")["since"].reindex([f"60000{n}.SH 2025-06-02" for n in range(3)]).eq(since).all()
    assert [len(x) for x in asked] == [3, 3]                                                                                        # only what is gone for the first time is asked for twice
    back = later.read_twice(whole.iloc[1:], lambda names: whole.iloc[1:], whole, keys, "ex_date", TO, before)
    assert back.lost["name"].tolist() == ["600000.SH 2025-06-02", "600009.SH 2025-06-02"] and back.why == ""
    written = later.read_twice(whole.iloc[6:], lambda names: whole.iloc[6:], whole, keys, "ex_date", TO, before, None, {f"60000{n}.SH 2025-06-02" for n in (0, 4, 5)})
    assert (written.why, written.gone, len(written.lost)) == ("", ("600003.SH 2025-06-02",), 4)


@pytest.mark.parametrize("read, now, gone", [("2025-06-01T15:59:00+00:00", "2025-06-10", 0), ("2025-06-01T16:00:00+00:00", "2025-06-10", 1), ("2025-05-20T00:00:00+00:00", "2025-06-01", 0), ("2025-05-20T00:00:00+00:00", "2025-05-20", 1), ("2025-05-20T00:00:00+00:00", None, 1)])
def test_a_distribution_that_changed_before_its_ex_day_is_not_lost(read, now, gone):
    """It was read while its ex-day lay ahead, and the source has it on another day now that lay ahead too. One that vanished without a new row is lost; so is one that was read on its ex-day, or that is replaced by a row of the past."""
    rows = stored(2, retrieved_at=read)
    page = pd.concat([rows.iloc[1:], rows.iloc[:1].assign(ex_date=D(now))]) if now else rows.iloc[1:]
    found = [later.no_longer_there(rows, page, ["symbol", "ex_date"], "ex_date", TO, ahead) for ahead in (True, False)]
    assert [len(x) for x in found] == [gone, 1]
    both = pd.concat([rows, rows.iloc[:1].assign(retrieved_at="2025-06-02T14:00:00+00:00")])
    assert len(later.no_longer_there(both, page, ["symbol", "ex_date"], "ex_date", TO, True)) == 1                              # read once more on its day
    other = pd.concat([rows.iloc[1:], rows.iloc[1:].assign(ex_date=D("2025-06-10"))])
    assert len(later.no_longer_there(rows, other, ["symbol", "ex_date"], "ex_date", TO, True)) == 1                             # a new row of another stock


def test_only_the_rows_of_the_last_70_days_are_looked_for():
    rows = stored(3).assign(ex_date=[TO - pd.Timedelta(days=70), TO - pd.Timedelta(days=69), TO + pd.Timedelta(days=1)])
    assert later.no_longer_there(rows, rows.iloc[:0], ["symbol", "ex_date"], "ex_date", TO) == {"600001.SH 2025-03-29": D("2025-03-29")}
    assert later.no_longer_there(rows, rows.assign(number=9), ["symbol", "ex_date"], "ex_date", TO) == {}                  # another number is no other row


# -- states that nobody knows -----------------------------------------------------------------------------------

def test_unknown_states_are_counted_by_session_each_stock_once():
    state = {"st_status": "FALSE", "suspension_status": "FALSE", "limit_up_status": "FALSE", "limit_down_status": "FALSE", "gap_classification": "TRADED", "delisting_writeoff": False}
    cases = [{}, {"st_status": "UNKNOWN"}, {"st_status": "UNKNOWN", "limit_up_status": "UNKNOWN"}, {"limit_down_status": "UNKNOWN"}, {"gap_classification": "MISSING_UNEXPLAINED", "suspension_status": "UNKNOWN", "limit_up_status": "UNKNOWN"},
             {"gap_classification": "SUSPENDED", "suspension_status": "TRUE", "limit_up_status": "UNKNOWN"}, {"gap_classification": "NO_TRADE_ZERO_VOLUME"}, {"st_status": "UNKNOWN", "delisting_writeoff": True}]
    rows = pd.DataFrame([state | {"symbol": f"60000{n}.SH", "trade_date": TO} | one for n, one in enumerate(cases)] + [state | {"symbol": "920001.BJ", "trade_date": TO, "st_status": "UNKNOWN"}, state | {"symbol": "000001.SZ", "trade_date": END}])
    found = later.unknown_states(rows, r"60\d{4}\.SH|00\d{4}\.SZ")
    assert found.to_dict("index") == {TO: {"risk warning": 2, "no bar and no halt on record": 1, "price limits": 2, "together": 4, "stocks": 7}, END: {"risk warning": 0, "no bar and no halt on record": 0, "price limits": 0, "together": 0, "stocks": 1}}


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
    for halted in ("600001.SH", "nobody"):
        with pytest.raises(ValueError, match="the evidence does not call them traded.*600001"):
            later.night_bars(bars, evidence.assign(trading_status="HALTED") if halted == "600001.SH" else evidence.iloc[1:], TO, UNTIL)


def test_a_stock_halted_during_the_session_has_its_bar_and_one_with_an_unproven_volume_is_missing():
    bars, evidence = capture()
    kept = later.night_bars(bars, evidence.assign(trading_status=["TRADED_THEN_HALTED", "TRADED", "TRADED"]), TO, UNTIL)
    assert kept[0]["symbol"].tolist() == kept[1]["symbol"].tolist() == ["600001.SH"] and not len(later.states_of_tonight(kept[1].assign(risk_warning=False, delisting_period=False), TO)["halts"])


def test_what_the_capture_does_not_say_stays_unknown():
    evidence = pd.DataFrame({"symbol": list("abc"), "trading_status": ["HALTED", "TRADED", "TRADED"], "risk_warning": [True, False, None], "delisting_period": [False, True, False]})
    states = later.states_of_tonight(evidence, TO)
    assert states["halts"]["symbol"].tolist() == ["a"] and states["halts"]["effective_end"].tolist() == [TO]
    assert dict(zip(states["st"]["symbol"], states["st"]["state"])) == {"a": "TRUE", "b": "FALSE"}
    assert states["delisting_periods"]["symbol"].tolist() == ["b"]


# -- events ---------------------------------------------------------------------------------------------------

DAYS = pd.bdate_range("2025-06-02", "2025-06-13")


def test_a_weekends_notice_belongs_to_the_session_after_it():
    dates = pd.Series(pd.to_datetime(["2025-06-05", "2025-06-06", "2025-06-07", "2025-06-09", "2025-06-10"]))
    assert later.days_read(dates, pd.DatetimeIndex(["2025-06-05", "2025-06-09"]), D("2025-06-05"), DAYS).tolist() == [True, False, True, True, False]
    assert later.days_read(dates, pd.DatetimeIndex(["2025-06-09"]), D("2025-06-08"), DAYS).tolist() == [False, False, False, True, False]                      # the Saturday was not asked for


def test_what_a_table_lacks_is_carried_from_evening_to_evening():
    end, last = D("2025-06-03"), D("2025-06-11")
    told = {D("2025-06-05"): True, D("2025-06-10"): False, D("2025-06-11"): True}
    assert later.lacking([D("2025-06-04"), D("2025-06-05")], D("2025-06-06"), told, last, DAYS, end) == [D("2025-06-04"), D("2025-06-09"), D("2025-06-10")]             # still, never read, not published; the fifth was found
    far = pd.bdate_range("2025-01-01", "2025-12-31")
    assert later.lacking(list(far[:10]), far[-62], {}, far[-1], far, end) == list(far[-60:])                            # older than sixty sessions: no longer named
    assert later.lacking([D("2025-06-02")], D("2025-06-02"), dict.fromkeys(DAYS, True), last, DAYS, end) == []                                                  # the study's own days are whole


def test_few_rows_are_not_published_until_the_fifth_session_after():
    def rows(**counts) -> pd.Series:
        return pd.Series({(d, place): n for d in DAYS for place, n in ({"SH": 7, "SZ": 17} | counts).items()})

    late = D("2025-06-14 09:00")
    assert later.not_published("unusual", rows(), late, DAYS) == [] and later.not_published("unusual", rows(SH=6), late, DAYS) == later.not_published("unusual", rows(SZ=16), late, DAYS) == list(DAYS[-5:])
    assert later.not_published("block_trades", rows(SH=0, SZ=3), late, DAYS) == [] and later.not_published("block_trades", rows(SH=0, SZ=3), D("2025-06-14 07:29"), DAYS) == [DAYS[-1]]
    assert later.not_published("institutions", rows(SZ=1), late, DAYS) == list(DAYS[-5:]) and later.not_published("institutions", pd.Series(dtype=int), late, DAYS[:2]) == list(DAYS[:2])


def test_rows_go_by_what_they_say():
    stored = pd.DataFrame({"k": [1, 2, 3], "v": [1.0, np.nan, 3.0], "read": "then"})
    now = pd.DataFrame({"k": [1, 2, 4, 5], "v": [1.0, np.nan, 3.0, 9.0], "read": "now"})
    fresh, old = later.renewed(stored, now, ["k"], ["read"])
    assert fresh["k"].tolist() == [4, 5] and old["k"].tolist() == [3]


# -- ex-days --------------------------------------------------------------------------------------------------

PREVIOUS = D("2025-06-05")


def prices() -> tuple[pd.Series, pd.DataFrame]:
    """(last closes, what the capture says of tonight): b fell by half a yuan before the day began."""
    return pd.Series({"a": 10.0, "b": 20.0, "c": 30.0}), pd.DataFrame({"symbol": ["a", "b", "c", "new"], "prev_close": [10.0, 19.5, 30.0, 8.0]})


def factors(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["symbol", "effective_date", "hfq_factor"]).astype({"effective_date": "datetime64[ns]", "hfq_factor": float}).assign(source="x", quality_status="OK")


NIGHTS = pd.bdate_range("2025-05-20", "2025-06-30")


def before_tonight(steps=None, ex_days=None, published=None, again=None) -> later.Before:
    steps = steps if steps is not None else factors(("a", D("2020-01-01"), 2.0), ("b", D("2020-01-01"), 3.0), ("c", D("2020-01-01"), 1.0))
    return later.Before(PREVIOUS, pd.DataFrame({"symbol": ["a", "b", "c"], "close": [10.0, 19.0, 30.0]}), pd.DataFrame(), steps, pd.DataFrame(), ex_days if ex_days is not None else later.no_ex_days(),
                        published if published is not None else pd.Series(dtype=float), again if again is not None else later.nothing_open())


def paid(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "cash_dividend_per_share", "stock_dividend_ratio"]).assign(rights_ratio=0.0).astype({"ex_date": "datetime64[ns]", "cash_dividend_per_share": float, "stock_dividend_ratio": float})


def made_up(*rows, source: str) -> pd.DataFrame:
    """Steps that no page of the vendor has."""
    return factors(*rows).rename(columns={"hfq_factor": "step"}).assign(source=source)


def tonight(before: later.Before, page: pd.DataFrame, asked=("b",), unread=None, given=None, terms=(("b", "2025-06-06", 0.5, 0.0),), incomplete: str = "", settled=(), closes=None) -> later.Steps:
    return later.steps_of_tonight(before, page, unread or {}, given if given is not None else made_up(source="x"), later.references(*(closes or prices())), list(asked), paid(*terms), incomplete, TO, NIGHTS, "captured", "read",
                                  pd.DataFrame(list(settled), columns=["symbol", "ex_date"]).astype({"ex_date": "datetime64[ns]"}))


#: every ex-day of 2017 to 2025 on which our vendor's step is not that of the exchange: (stock, ex-day, last close, reference price of the exchange, cash and new shares per share in our dividend table)
CASES = {
    "treasury": [('000409.SZ', '2017-04-24', 13.55, 12.54, 0.0, 0.112982), ('300125.SZ', '2019-03-13', 25.8, 17.2, 0.0, 0.50925), ('603278.SH', '2019-04-16', 18.03, 12.89, 0.11, 0.4),
        ('300421.SZ', '2019-04-24', 20.86, 10.89, 0.4, 0.9), ('600681.SH', '2019-04-25', 13.78, 9.56, 0.5, 0.4), ('300346.SZ', '2019-05-09', 12.55, 8.41, 0.04, 0.5),
        ('000718.SZ', '2019-05-14', 3.84, 3.56, 0.3, 0.0), ('002559.SZ', '2019-05-29', 9.16, 5.94, 0.3, 0.5), ('002602.SZ', '2019-06-06', 17.59, 11.03, 0.1, 0.6),
        ('603879.SH', '2019-06-06', 11.41, 8.16, 0.07, 0.4), ('600346.SH', '2019-06-27', 16.85, 11.91, 0.3, 0.4), ('600468.SH', '2019-06-28', 6.19, 4.48, 0.0, 0.4),
        ('600699.SH', '2019-07-29', 21.83, 15.94, 0.0, 0.4), ('002599.SZ', '2019-08-02', 8.91, 5.27, 0.0, 0.7), ('603858.SH', '2019-08-19', 27.06, 19.78, 1.614, 0.3),
        ('002326.SZ', '2019-09-30', 9.66, 8.98, 0.0, 0.120619), ('300617.SZ', '2020-03-30', 36.4, 27.77, 0.5, 0.3), ('300234.SZ', '2020-04-21', 13.49, 7.6, 0.062972, 0.812539),
        ('600963.SH', '2020-05-13', 4.96, 3.81, 0.047, 0.3), ('000718.SZ', '2020-05-18', 3.47, 3.2, 0.3, 0.0), ('300497.SZ', '2020-05-18', 29.15, 18.23, 0.2, 0.6),
        ('300664.SZ', '2020-05-27', 13.19, 8.84, 0.065, 0.5), ('300417.SZ', '2020-06-04', 33.48, 19.48, 0.8, 0.7), ('600025.SH', '2020-06-19', 3.66, 3.51, 0.18, 0.0),
        ('603819.SH', '2020-06-24', 14.08, 10.66, 0.3, 0.3), ('603879.SH', '2020-07-10', 14.77, 10.59, 0.05, 0.4), ('600641.SH', '2020-07-27', 24.93, 20.98, 0.0, 0.2),
        ('300563.SZ', '2021-04-16', 29.7, 15.64, 0.15, 0.9), ('300723.SZ', '2021-04-29', 50.5, 28.16, 0.25, 0.8), ('603500.SH', '2021-05-06', 12.38, 8.75, 0.2, 0.4),
        ('002020.SZ', '2021-05-28', 11.07, 9.05, 0.35, 0.2)],
    "missing cash": [('689009.SH', '2025-10-31', 60.03, 59.61, 0.42073, 0.0)],
    "rights": [('300374.SZ', '2017-12-27', 17.13, 15.88, 0.0, 0.0), ('002017.SZ', '2019-02-28', 13.84, 11.64, 0.0, 0.0), ('002500.SZ', '2020-06-29', 6.39, 6.1, 0.0, 0.0)],
    "restructuring": [('000564.SZ', '2021-12-31', 4.28, 1.8, 0.0, 2.20357), ('600815.SH', '2019-12-23', 2.94, 2.84, 0.0, 0.85), ('600186.SH', '2020-01-21', 2.58, 2.38, 0.0, 0.299334),
        ('600179.SH', '2020-12-07', 5.42, 5.09, 0.0, 1.935), ('600518.SH', '2021-12-15', 4.58, 4.3, 0.0, 1.8), ('300278.SZ', '2021-12-31', 3.91, 3.63, 0.0, 0.0),
        ('002321.SZ', '2022-01-04', 3.08, 2.97, 0.0, 2.992)],
}


def test_the_cases_are_all_there():
    assert {k: len(v) for k, v in CASES.items()} == {"treasury": 31, "missing cash": 1, "rights": 3, "restructuring": 7}


@pytest.mark.parametrize("case", CASES["treasury"] + CASES["missing cash"], ids=lambda c: f"{c[0]} {c[1]}")
def test_a_payment_that_treasury_shares_do_not_get_is_stood_in_for(case):
    """Shares of the company's own get nothing, so the exchange lowers the price by less than the terms say, by up to 4.2 per cent: the exchange's price is the step."""
    _, _, close, reference, cash, new = case
    step, by_terms, why = later.stand_in(close, reference, (cash, new))
    assert not why and step == close / reference and abs(by_terms / step - 1) < 0.0418


@pytest.mark.parametrize("case", CASES["restructuring"] + CASES["rights"], ids=lambda c: f"{c[0]} {c[1]}")
def test_new_shares_that_a_holder_does_not_get_are_not_stood_in_for(case):
    """In a restructuring they go to the creditors: the price falls and a holder got nothing. A rights issue stands in no dividend table."""
    _, _, close, reference, cash, new = case
    step, by_terms, why = later.stand_in(close, reference, (cash, new))
    assert ("has no distribution of this day" in why) if (cash, new) == (0, 0) else ("the terms give another step" in why and by_terms / step - 1 > 0.19)


def test_the_bounds_of_a_stand_in():
    for published, moved in ((9.995, True), (9.996, False), (10.005, True)):
        pair = later.references(pd.Series({"b": 10.0}), pd.DataFrame({"symbol": ["b"], "prev_close": [published]}))
        assert pair["moved"].tolist() == [moved]
    assert later.stand_in(10.0, 9.5, (0.95, 0.0))[2] == "" and "another step, 5.1% away" in later.stand_in(10.0, 9.5, (0.9614, 0.0))[2]
    assert later.stand_in(10.0, float("nan"), (0.5, 0.0))[2] == "the exchange gave no previous close" and "is not complete: two pages" in later.stand_in(10.0, 9.5, (0.5, 0.0), "two pages")[2]
    assert later.stand_in(10.0, 9.5, (10.0, 0.0))[2] == "the terms give no step" and "has no distribution" in later.stand_in(10.0, 9.5, None)[2]


def test_the_price_of_a_halted_stock_is_the_one_that_the_exchange_gave_last():
    closes = pd.DataFrame({"symbol": ["a", "b", "c", "d"], "trade_date": [PREVIOUS, D("2025-05-20"), D("2025-05-20"), D("2025-05-20")], "close": [10.0, 20.0, 31.0, 5.0]})
    prices_now = later.last_prices(closes, before_tonight(published=pd.Series({"a": 7.0, "b": 19.5})))
    assert prices_now.to_dict() == {"a": 10.0, "b": 19.5, "c": 30.0, "d": 5.0}                                 # traded; kept from the evening before; carried by the panel; known to nobody else
    evidence = pd.DataFrame({"symbol": ["a", "b", "c"], "prev_close": [10.0, 19.5, np.nan]})
    assert later.published_during_a_halt(pd.Series({"c": 30.0, "e": 1.0, "b": 2.0}), evidence, pd.DataFrame({"symbol": ["a"]})).to_dict() == {"b": 19.5, "c": 30.0, "e": 1.0}


def test_the_vendor_is_asked_for_a_moved_price_an_announcement_a_first_session_and_what_is_not_settled():
    closes, evidence = prices()
    pair = later.references(closes, evidence, ["z"])
    assert dict(zip(pair["symbol"], pair["moved"])) == {"a": False, "b": True, "c": False, "new": False, "z": False}
    records = pd.DataFrame({"symbol": ["c", "a", "a"], "ex_date": [TO, PREVIOUS, D("2025-06-09")]})
    ex = ex_rows(("a", "2025-06-02", "stand-in"), ("c", "2025-05-27", "known since"), ("b", "2025-05-26", "no change after the fifth session"), ("gone", "2025-05-26", "unresolved"))
    steps = again_rows(("c", "2025-06-04", later.SIZE), ("a", PREVIOUS, later.NO_TERMS), ("gone", PREVIOUS, later.NO_TERMS))
    again = later.asked_again(ex, steps, ["new"], ["gone"], TO)
    assert later.to_ask(pair, records, again, PREVIOUS, TO, NIGHTS) == {"the previous close moved": ["b"], "first session": ["new", "z"], "no previous close": [], "announced for today": ["c"], later.NO_STEP: ["a", "b"], later.SIZE: ["c"], later.NO_TERMS: ["a"]}
    assert set(again["symbol"]) == {"a", "b", "c", "new"} and again.loc[again["why"].eq(later.OTHER_SHARES), ["symbol", "first_seen"]].values.tolist() == [["new", TO]] and list(again) == later.AGAIN_COLUMNS


def test_a_step_of_another_size_is_asked_for_on_five_sessions_and_a_day_without_a_step_until_it_is_settled():
    """Evening by evening after an ex-day; a weekend is no session."""
    ex_day = NIGHTS[0]
    pair = pd.DataFrame({"symbol": ["a", "b", "c"], "close": 1.0, "prev_close": 1.0, "moved": False})
    none = pd.DataFrame({"symbol": [], "ex_date": []}).astype({"ex_date": "datetime64[ns]"})
    again = pd.concat([again_rows(("a", ex_day, later.SIZE), ("b", ex_day, later.NO_TERMS)), again_rows(("c", ex_day, later.NO_STEP))], ignore_index=True)
    asked = [later.to_ask(pair, none, again, before, day, NIGHTS) for before, day in zip(NIGHTS[:7], NIGHTS[1:8])]
    assert [[len(one[why]) for why in (later.SIZE, later.NO_TERMS, later.NO_STEP)] for one in asked] == [[1, 1, 1]] * 5 + [[0, 0, 1]] * 2
    shares = later.asked_again(later.no_ex_days(), later.nothing_open(), ["a"], [], ex_day)
    assert later.asked_next(shares, NIGHTS[7], NIGHTS).tolist() == [True]


def test_a_page_is_read_for_a_stock_that_the_capture_gives_no_previous_close():
    closes, evidence = prices()
    pair = later.references(closes, evidence.assign(prev_close=evidence["prev_close"].mask(evidence["symbol"].eq("c"))))
    assert later.to_ask(pair, pd.DataFrame({"symbol": [], "ex_date": []}).astype({"ex_date": "datetime64[ns]"}), later.nothing_open(), PREVIOUS, TO, NIGHTS)["no previous close"] == ["c"]


def test_the_terms_of_a_day_are_all_that_is_paid_on_it():
    """Two distributions of one ex-day, and new shares out of profit and out of reserves, are one fall of the price."""
    records = paid(("b", TO, 0.3, 0.1), ("b", TO, 0.2, 0.0)).assign(rights_ratio=[0.3, np.nan])
    assert later.terms_of(records).loc[("b", TO)].tolist() == pytest.approx([0.5, 0.4])
    made = tonight(before_tonight(), factors(("b", D("2020-01-01"), 3.0)), terms=(("b", "2025-06-06", 0.3, 0.0), ("b", "2025-06-06", 0.2, 0.0)))
    assert made.ex_days["treated"].tolist() == ["stand-in"] and made.ex_days["cash_per_share"].tolist() == [0.5]


def test_the_steps_of_a_stock_are_known_up_to_its_oldest_open_ex_day():
    open_days = ex_rows(("b", "2025-06-04", "unresolved"), ("b", "2025-06-03", "unresolved"))
    made = tonight(before_tonight(ex_days=open_days), factors(("b", D("2020-01-01"), 3.0)), closes=STILL, terms=())
    assert made.known["b"] == D("2025-06-02") and made.known["a"] == TO


def test_a_new_ex_day_of_the_same_size_is_not_the_one_of_the_day_before():
    """The stand-in of yesterday goes on, and the step that the vendor shows today is that of today: the exchange moved the price again."""
    made = tonight(before_tonight(factors(("b", D("2020-01-01"), 3.0), ("b", PREVIOUS, 3.0 * 20.5 / 20)).assign(source=["x", "exchange previous close"]), ex_rows(("b", PREVIOUS, "stand-in", 20.5 / 20))),
                   factors(("b", D("2020-01-01"), 1.0), ("b", TO, 20 / 19.5)))
    assert made.factors.set_index("effective_date")["hfq_factor"].to_dict() == pytest.approx({TO: 3.0 * 20.5 / 19.5}) and made.ex_days["treated"].tolist() == ["stand-in"] and made.known["b"] == TO


def ex_rows(*rows) -> pd.DataFrame:
    """(stock, ex-day, treated[, step]) of earlier evenings."""
    table = pd.DataFrame([{"symbol": r[0], "ex_date": r[1], "treated": r[2], "step_exchange": r[3] if len(r) > 3 else 1.1, "reason": "x", "first_seen": r[1], "retrieved_at": "before"} for r in rows])
    return table.reindex(columns=later.EX_COLUMNS).astype(later.no_ex_days().dtypes.to_dict())


def again_rows(*rows) -> pd.DataFrame:
    """(stock, ex-day, why[, last close, previous close of the exchange]) of the evening before."""
    table = pd.DataFrame([{"symbol": r[0], "ex_date": D(r[1]), "why": r[2], "close_before": r[3] if len(r) > 3 else np.nan, "reference_price": r[4] if len(r) > 3 else np.nan, "exchange": r[3] / r[4] if len(r) > 3 else np.nan, "vendor": np.nan, "first_seen": D(r[1])} for r in rows])
    return table.reindex(columns=later.AGAIN_COLUMNS).astype(later.nothing_open().dtypes.to_dict())


def test_a_step_is_put_on_the_level_of_the_panel():
    page = factors(("b", D("2020-01-01"), 6.0), ("b", TO, 6.0 * 20 / 19.5), ("b", D("2025-06-10"), 9.0))                   # the vendor is on another level, and knows of a day to come
    made = tonight(before_tonight(), page)
    assert made.factors["effective_date"].tolist() == [TO] and made.factors["hfq_factor"].tolist() == pytest.approx([3.0 * 20 / 19.5])
    assert made.known.eq(TO).all() and not len(made.ex_days) and not made.since and made.said["steps against the exchange's price"]["largest relative difference"] == pytest.approx(0, abs=1e-12)
    far = tonight(before_tonight(), factors(("b", D("2020-01-01"), 3.0), ("b", TO, 3.1)))
    assert far.said["steps against the exchange's price"]["over one in a thousand"] == 1 and not len(far.ex_days)                # the vendor's step is used when there is one


def test_a_step_of_tonight_that_was_known_before_is_a_step_of_tonight():
    """A later reading of the pages, as a proof uses it, holds the step already: it must not count as the level of the session before."""
    known = factors(("b", D("2020-01-01"), 3.0), ("b", TO, 3.0 * 20 / 19.5))
    made = tonight(before_tonight(known), known)
    assert len(made.factors) == 1 and not len(made.ex_days)


@pytest.mark.parametrize("page", [factors(("b", D("2020-01-01"), 3.0)), factors()])
def test_a_page_without_the_step_has_the_price_of_the_exchange_stand_in(page):
    """Also where the vendor's page is empty: that is a page that shows no step."""
    steps = None if len(page) else factors(("a", D("2020-01-01"), 2.0))
    level = 3.0 if len(page) else 1.0
    made = tonight(before_tonight(steps), page)
    assert made.factors["hfq_factor"].tolist() == pytest.approx([level * 20 / 19.5]) and made.factors["source"].tolist() == ["exchange previous close"] and made.known.eq(TO).all()
    nothing = tonight(before_tonight(steps), page, terms=())
    assert nothing.factors.empty and nothing.ex_days["treated"].tolist() == ["unresolved"] and nothing.known["b"] == PREVIOUS and nothing.known.drop("b").eq(TO).all()


@pytest.mark.parametrize("page, unread, why", [
    (factors(("b", D("2020-01-01"), 3.0), ("b", D("2025-05-01"), 3.3)), {}, "the page is not what was stored: 2025-05-01 is new"), (factors(("b", TO, 3.3)), {}, "no level at the join"),
    (factors(("b", D("2020-01-01"), -3.0)), {}, "no positive number"), (factors(), {"b": "not read: HTTP 502"}, "not read: HTTP 502")])
def test_a_page_that_cannot_follow_our_steps_gives_neither_a_step_nor_a_stand_in(page, unread, why):
    made = tonight(before_tonight(), page, unread=unread)
    assert made.factors.empty and made.ex_days["treated"].tolist() == ["unresolved"] and why in made.ex_days["reason"].iloc[0] and why in made.said["page not joined"]["b"]


def test_an_announced_payment_that_moves_no_price_is_remembered():
    """Else a step that the vendor enters later would never be seen, and its page would not follow ours at the next ex-day."""
    page = factors(("c", D("2020-01-01"), 1.0))
    for cash in (0.002, 0.0):
        made = tonight(before_tonight(), page, asked=("c",), terms=(("c", TO, cash, 0.0),))
        assert made.ex_days["treated"].tolist() == ["the price did not move"] and made.factors.empty and made.known["c"] == TO
    day = NIGHTS[NIGHTS < TO][-6]
    late = tonight(before_tonight(ex_days=ex_rows(("c", day, "the price did not move"))), page, asked=("c",), terms=())
    assert late.ex_days["treated"].tolist() == ["the price did not move"] and late.known["c"] == TO
    there = tonight(before_tonight(ex_days=ex_rows(("c", day, "the price did not move"))), factors(("c", D("2020-01-01"), 1.0), ("c", day, 1.0002)), asked=("c",), terms=())
    assert there.ex_days["treated"].tolist() == ["known since"] and there.factors["hfq_factor"].tolist() == [1.0002] and there.since == {"c": day}


EX = D("2025-06-03")
OURS = factors(("b", D("2020-01-01"), 3.0), ("b", EX, 3.3)).assign(source=["x", "exchange previous close"])


def test_the_vendors_step_moves_every_later_step_to_its_level():
    """A stand-in of an earlier day, then a second ex-day tonight: both come out on the level of the vendor."""
    page = factors(("b", D("2020-01-01"), 1.0), ("b", EX, 1.08), ("b", TO, 1.08 * 20 / 19.5))
    made = tonight(before_tonight(OURS, ex_rows(("b", EX, "stand-in"))), page)
    assert made.factors["effective_date"].tolist() == [EX, TO] and made.factors["hfq_factor"].tolist() == pytest.approx([3.24, 3.24 * 20 / 19.5]) and made.since == {"b": EX}
    assert made.ex_days["treated"].tolist() == ["known since"] and made.ex_days["reason"].iloc[0] == f"the vendor has the step since {TO.date()}, before that: stand-in"


def test_a_stand_in_goes_on_below_a_step_of_the_vendor():
    page = factors(("b", D("2020-01-01"), 1.0), ("b", TO, 20 / 19.5))
    made = tonight(before_tonight(OURS, ex_rows(("b", EX, "stand-in"))), page)
    assert made.factors["effective_date"].tolist() == [TO] and made.factors["hfq_factor"].tolist() == pytest.approx([3.3 * 20 / 19.5]) and not made.since
    assert made.ex_days[["treated", "first_seen", "retrieved_at"]].values.tolist() == [["stand-in", EX, "read"]]


STILL = pd.Series({"a": 10.0, "b": 19.5, "c": 30.0}), prices()[1]                                                          # an evening on which no previous close of b moved
NEXT = NIGHTS[NIGHTS > EX][0]
LAST = NIGHTS[NIGHTS < EX][-1]
CALM = {"closes": STILL, "terms": ()}


def waiting(*pages, steps=OURS, treated="stand-in", **how) -> later.Steps:
    """The evening of TO with a stand-in of 10 per cent for the ex-day EX, and a page of the vendor."""
    return tonight(before_tonight(steps, ex_rows(("b", EX, treated))), factors(("b", D("2020-01-01"), 1.0), *(("b", d, x) for d, x in pages)), **CALM | how)


@pytest.mark.parametrize("day", [LAST, NEXT])
def test_a_step_on_the_session_beside_the_ex_day_is_the_same_event(day):
    """Third supplement, (2): the date is the exchange's, the size the vendor's, and it counts once."""
    made = waiting((day, 1.08))
    assert made.factors[["effective_date", "quality_status"]].values.tolist() == [[EX, f"VENDOR_DATE {day.date()}"]] and made.factors["hfq_factor"].tolist() == pytest.approx([3.24]) and made.since == {"b": EX}
    assert made.ex_days["treated"].tolist() == ["known since"] and made.known["b"] == TO and made.said["the vendor has the step on another day"] == {f"b {EX.date()}": str(day.date())}


@pytest.mark.parametrize("pages, terms, settles", [
    (((NIGHTS[NIGHTS > EX][1], 1.1),), (), False), (((NIGHTS[NIGHTS < EX][-2], 1.1),), (), False),                            # two sessions away
    (((NEXT, 1.0449),), (), False), (((NEXT, 1.045),), (), False), (((NEXT, 1.0451),), (), True), (((NEXT, 1.155),), (), False), (((NEXT, 1.1549),), (), True),                                                          # 5 per cent of the stand-in
    (((NEXT, 1.1),), (("b", NEXT, 0.0, 0.0),), False),                                                                      # the dividend table has an ex-day of its own there
    (((LAST, 1.1), (NEXT, 1.21)), (), False)])                                                                              # both sessions beside it
def test_a_step_on_another_day_counts_as_the_same_only_within_the_bounds(pages, terms, settles):
    made = waiting(*pages, terms=terms)
    assert (made.ex_days["treated"].tolist() == ["known since"]) == settles and (made.known["b"] == TO) == settles
    if not settles:
        assert made.factors.empty and not made.since and "unresolved" in made.ex_days["treated"].tolist()                    # the stand-in stays and nothing of the vendor's is counted


def test_a_step_beside_the_ex_day_is_not_the_same_while_the_dividend_table_is_not_complete():
    assert waiting((NEXT, 1.1), incomplete="a page").ex_days["treated"].tolist() == ["unresolved"]


def test_the_vendor_may_have_tonights_step_on_the_session_before_or_after():
    for day in (PREVIOUS, D("2025-06-09")):
        made = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", day, 20 / 19.4)))
        assert made.factors[["effective_date", "quality_status"]].values.tolist() == [[TO, f"VENDOR_DATE {day.date()}"]] and made.factors["hfq_factor"].tolist() == pytest.approx([3.0 * 20 / 19.4])
        assert made.ex_days["treated"].tolist() == ["known since"] and made.ex_days["reason"].tolist() == [f"the vendor has the step on {day.date()}"]
    other = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", PREVIOUS, 1.2)))
    assert other.factors["source"].tolist() == ["exchange previous close"] and other.ex_days["treated"].tolist() == ["unresolved"] and other.known["b"] == PREVIOUS             # the stand-in counts, and nobody buys
    bare = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", PREVIOUS, 20 / 19.5)), terms=())
    assert bare.factors.empty and "there is no stand-in to compare it with" in bare.ex_days["reason"].iloc[0]


def test_a_step_of_tonight_without_a_move_of_the_price_waits():
    """The vendor has the step a session before the exchange: tonight it does not count, tomorrow it is the exchange's."""
    early = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", TO, 1.1)), **CALM)
    assert early.factors.empty and early.ex_days[["ex_date", "treated"]].values.tolist() == [[TO, "unresolved"]] and "did not move" in early.ex_days["reason"].iloc[0]
    for size, waits in ((1.0006, True), (1.0004, False)):                                                                 # of 19.50 a little over and a little under a fen
        edge = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", TO, size)), **CALM)
        assert edge.ex_days["treated"].tolist() == ["unresolved"] * waits and edge.factors.empty == waits
    small = tonight(before_tonight(), factors(("b", D("2020-01-01"), 1.0), ("b", TO, 1.0002)), **CALM)
    assert small.factors["hfq_factor"].tolist() == pytest.approx([3.0006]) and not len(small.ex_days)                      # less than a fen: no price shows it
    before = later.Before(TO, *(getattr(before_tonight(ex_days=early.ex_days), x) for x in ("rows", "master", "factors", "dividends", "ex_days")))
    page = factors(("b", D("2020-01-01"), 1.0), ("b", TO, 20 / 19.5))
    made = later.steps_of_tonight(before, page, {}, made_up(source="x"), later.references(*prices()), ["b"], paid(("b", "2025-06-09", 0.5, 0.0)), "", D("2025-06-09"), NIGHTS, "captured", "read")
    assert made.factors["effective_date"].tolist() == [D("2025-06-09")] and made.ex_days["treated"].tolist() == ["known since"] * 2 and made.known["b"] == D("2025-06-09")


MOVED_HERE = factors(("b", D("2020-01-01"), 3.0), ("b", EX, 3.24)).assign(source="x", quality_status=["OK", f"VENDOR_DATE {NEXT.date()}"])
STORED = factors(("b", D("2020-01-01"), 3.0), ("b", D("2024-06-03"), 3.3), ("b", EX, 3.63))


def page_of(*steps) -> pd.DataFrame:
    level, rows = 1.0, [("b", D("2020-01-01"), 1.0)]
    for day, step in steps:
        level *= step
        rows.append(("b", D(day), level))
    return factors(*rows)


@pytest.mark.parametrize("page, what", [
    (page_of(("2024-06-03", 1.1)), "2025-06-03 is gone"), (page_of(("2024-06-03", 1.1), ("2024-09-02", 1.05), ("2025-06-03", 1.1)), "2024-09-02 is new"),
    (page_of(("2024-06-03", 1.1012), ("2025-06-03", 1.1)), "2024-06-03 has another size"), (page_of(("2024-06-03", 1.0988), ("2025-06-03", 1.1)), "2024-06-03 has another size"), (page_of(("2024-06-03", 1.1), ("2025-06-03", 1.1 * 1.0012)), "2025-06-03 has another size")])
def test_a_page_that_changed_in_the_past_leaves_the_stock_unresolved_until_the_errata_say_why(page, what):
    """Third supplement, (3): also when the vendor has the step of tonight. What is stored stays, every evening."""
    full = pd.concat([page, factors(("b", TO, page["hfq_factor"].iloc[-1] * 20 / 19.5))], ignore_index=True)
    made = tonight(before_tonight(STORED), full)
    assert made.factors.empty and not made.since and made.known["b"] == PREVIOUS and made.ex_days[["ex_date", "treated", "reason"]].values.tolist() == [[TO, "unresolved", f"the page is not what was stored: {what}"]]
    quiet = tonight(before_tonight(STORED), page, **CALM)
    assert quiet.ex_days["treated"].tolist() == ["unresolved"] and quiet.known["b"] == PREVIOUS                            # also on an evening without an ex-day
    day = NIGHTS[NIGHTS < TO][-8]
    mark = quiet.ex_days.assign(ex_date=day, first_seen=day)
    assert tonight(before_tonight(STORED, mark), page, **CALM).ex_days[["ex_date", "treated"]].values.tolist() == [[day, "unresolved"]]                 # no fifth session ends it
    settled = tonight(before_tonight(STORED, mark), page, settled=[("b", what[:10])], **CALM)
    assert settled.ex_days["treated"].tolist() == ["known since"] and settled.known["b"] == TO
    again = tonight(before_tonight(STORED, mark), page_of(("2024-06-03", 1.1), ("2025-06-03", 1.1)), **CALM)
    assert again.ex_days["treated"].tolist() == ["known since"] and again.factors.empty                                    # the page is again what it was


def test_what_is_no_change_of_the_past():
    near = tonight(before_tonight(STORED), page_of(("2024-06-03", 1.1009), ("2025-06-03", 1.1), (TO, 20 / 19.5)))
    assert not len(near.ex_days) and near.factors["hfq_factor"].tolist() == pytest.approx([3.63 * 20 / 19.5])               # less than one in a thousand
    for day in (EX, NEXT):                                                                                                  # a date that was moved to the ex-day, and the vendor that corrects it
        moved = tonight(before_tonight(MOVED_HERE), page_of((day, 1.08), (TO, 20 / 19.5)))
        assert not len(moved.ex_days) and moved.factors["hfq_factor"].tolist() == pytest.approx([3.24 * 20 / 19.5])
    filled = waiting((EX, 1.08), treated="no change after the fifth session", steps=factors(("b", D("2020-01-01"), 3.0)))
    assert filled.ex_days["treated"].tolist() == ["known since"] and filled.factors["hfq_factor"].tolist() == pytest.approx([3.24])                  # an ex-day for which the vendor was still asked


def test_a_step_that_is_gone_beside_an_ex_day_of_the_errata_is_no_change():
    """The vendor moved it to the day that the errata name: what is stored stays, and the stock goes on."""
    for near in (LAST, NEXT):
        made = tonight(before_tonight(STORED), page_of(("2024-06-03", 1.1)), settled=[("b", near)], **CALM)
        assert not len(made.ex_days) and made.factors.empty and made.known["b"] == TO
    assert "is gone" in tonight(before_tonight(STORED), page_of(("2024-06-03", 1.1)), settled=[("b", NIGHTS[NIGHTS > EX][1])], **CALM).ex_days["reason"].iloc[0]


def test_a_step_put_on_the_exchanges_day_is_known_from_that_day():
    """The evening's program refuses a row that was public before its day."""
    told = lambda frame: frame.assign(available_at=frame["effective_date"].dt.strftime("%Y-%m-%d"))  # noqa: E731
    made = tonight(before_tonight(told(OURS), ex_rows(("b", EX, "stand-in"))), told(factors(("b", D("2020-01-01"), 1.0), ("b", LAST, 1.08))), **CALM)
    assert made.factors[["effective_date", "available_at"]].values.tolist() == [[EX, str(EX.date())]]


def test_a_page_with_the_neighbouring_day_and_the_ex_day_gives_one_row_for_each():
    """The vendor corrected the date and kept the old row: the second step is new, and nobody knows what it is."""
    made = tonight(before_tonight(MOVED_HERE), page_of((EX, 1.08), (NEXT, 1.05), (TO, 20 / 19.5)))
    assert made.ex_days[["ex_date", "treated"]].values.tolist() == [[TO, "unresolved"]] and f"{NEXT.date()} is new" in made.ex_days["reason"].iloc[0] and made.factors.empty
    settled = tonight(before_tonight(MOVED_HERE), page_of((EX, 1.08), (NEXT, 1.05), (TO, 20 / 19.5)), settled=[("b", NEXT)])
    assert settled.factors["effective_date"].tolist() == [TO] and settled.factors["hfq_factor"].tolist() == pytest.approx([3.24 * 20 / 19.5])


def test_an_errata_step_takes_the_place_of_one_that_the_vendor_has_wrong():
    given = made_up(("b", EX, 1.05), source="factor_errata.csv").assign(over=True)
    page = page_of(("2024-06-03", 1.1), ("2025-06-03", 1.2), (TO, 20 / 19.5))
    made = tonight(before_tonight(STORED), page, given=given, settled=[("b", EX)])
    assert made.factors["source"].tolist() == ["factor_errata.csv", "x"] and made.factors["hfq_factor"].tolist() == pytest.approx([3.3 * 1.05, 3.3 * 1.05 * 20 / 19.5]) and made.since == {"b": EX} and made.known["b"] == TO
    stored = pd.concat([STORED.iloc[:2], made.factors.iloc[:1]], ignore_index=True)
    after = tonight(before_tonight(stored), page, given=given, settled=[("b", EX)])
    assert after.factors["hfq_factor"].tolist() == pytest.approx([3.3 * 1.05 * 20 / 19.5]) and not after.since and not len(after.ex_days)


def test_five_sessions_do_not_end_what_the_vendor_shows_beside_the_ex_day():
    """Third supplement, (2), last sentence. Without such a step they do; and when it is gone, or in the errata, the stock goes on."""
    far = NIGHTS[NIGHTS < TO][-7]
    for steps, treated, kept, alone in ((factors(("b", D("2020-01-01"), 3.0)), "unresolved", 3.0, "no change after the fifth session"), (factors(("b", D("2020-01-01"), 3.0)), "no change after the fifth session", 3.0, "no change after the fifth session"),
                                        (factors(("b", D("2020-01-01"), 3.0), ("b", far, 3.3)).assign(source=["x", "exchange previous close"]), "stand-in after the fifth session", 3.3, "stand-in after the fifth session")):
        before = before_tonight(steps, ex_rows(("b", far, treated)))
        shown = page_of((NIGHTS[NIGHTS > far][0], 1.2))
        made = tonight(before, shown, **CALM)
        assert made.ex_days["treated"].tolist() == ["unresolved"] and made.known["b"] < far and made.factors.empty and not made.since
        then = before_tonight(steps, made.ex_days)
        assert tonight(then, page_of(), **CALM).ex_days["treated"].tolist() == [alone] and tonight(then, shown, **CALM).ex_days["treated"].tolist() == ["unresolved"]
        given = made_up(("b", far, 1.08), source="factor_errata.csv")
        settled = tonight(then, shown, given=given, settled=[("b", far)], **CALM)
        assert settled.ex_days["treated"].tolist() == ["known since"] and settled.known["b"] == TO and settled.factors[["effective_date", "source"]].values.tolist() == [[far, "factor_errata.csv"]]
        assert settled.factors["hfq_factor"].tolist() == pytest.approx([3.24])


def test_a_step_that_the_vendor_has_is_not_taken_from_the_errata():
    page = factors(("b", D("2020-01-01"), 1.0), ("b", EX, 1.08), ("b", TO, 1.08 * 20 / 19.5))
    made = tonight(before_tonight(ex_days=ex_rows(("b", EX, "unresolved"))), page, given=made_up(("b", EX, 1.2), source="factor_errata.csv"))
    assert made.factors["hfq_factor"].tolist() == pytest.approx([3.24, 3.24 * 20 / 19.5]) and made.factors["source"].tolist() == ["x", "x"] and made.ex_days["reason"].iloc[0].startswith("the vendor has")
    unread = tonight(before_tonight(ex_days=ex_rows(("b", EX, "unresolved"))), factors(), unread={"b": "not read: x"}, given=made_up(("b", EX, 1.2), source="factor_errata.csv"))
    assert unread.factors["source"].tolist() == ["factor_errata.csv"] and unread.ex_days["treated"].tolist() == ["known since", "unresolved"]


def test_a_replaced_step_of_the_same_size_takes_the_origin_of_the_errata():
    """Otherwise the row would say for good that the vendor is its source, and the stock would be asked for on every evening."""
    own = factors(("b", D("2020-01-01"), 3.0), ("b", EX, 3.3))
    made = tonight(before_tonight(own), factors(("b", D("2020-01-01"), 1.0), ("b", EX, 1.1)), given=made_up(("b", EX, 1.1), source="factor_errata.csv").assign(over=True), **CALM)
    assert made.factors[["effective_date", "source"]].values.tolist() == [[EX, "factor_errata.csv"]] and made.since == {"b": EX}


def test_two_steps_beside_an_ex_day_are_both_named():
    made = waiting((LAST, 1.1), (NEXT, 1.21))
    assert f"{LAST.date()} and {NEXT.date()}" in made.ex_days["reason"].iloc[0]


def test_an_errata_step_on_the_last_session_counts_once():
    own = factors(("b", D("2020-01-01"), 3.0), ("b", PREVIOUS, 3.6)).assign(source=["x", "factor_errata.csv"])
    made = tonight(before_tonight(own), factors(("b", D("2020-01-01"), 1.0), ("b", TO, 20 / 19.5)), given=made_up(("b", PREVIOUS, 1.2), source="factor_errata.csv"))
    assert made.factors["hfq_factor"].tolist() == pytest.approx([3.6 * 20 / 19.5]) and not made.since


def test_waiting_ends_with_the_fifth_session_after_the_ex_day():
    fifth, fourth = NIGHTS[NIGHTS < TO][-5], NIGHTS[NIGHTS < TO][-4]
    for day, kept, given_up in ((fifth, "stand-in after the fifth session", "no change after the fifth session"), (fourth, "stand-in", "unresolved")):
        steps = factors(("a", D("2020-01-01"), 2.0), ("c", D("2020-01-01"), 1.0), ("c", day, 1.1)).assign(source=["x", "x", "exchange previous close"])
        ex = ex_rows(("a", day, "unresolved"), ("c", day, "stand-in"))
        pages = factors(("a", D("2020-01-01"), 2.0), ("c", D("2020-01-01"), 1.0))
        made = tonight(before_tonight(steps, ex), pages, asked=("a", "c"), terms=())
        assert made.ex_days.set_index("symbol")["treated"].to_dict() == {"a": given_up, "c": kept} and (made.known["a"] == TO) == (day == fifth) and made.factors.empty
        unread = tonight(before_tonight(steps, ex), pages.iloc[:0], asked=("a", "c"), terms=(), unread={"a": "not read: x", "c": "not read: x"})
        assert unread.ex_days.set_index("symbol")[["treated", "retrieved_at"]].values.tolist() == [["unresolved", "before"], ["stand-in", "before"]]


def test_a_step_of_the_errata_settles_an_ex_day_and_a_stock_without_a_vendor_goes_on():
    """689009.SH: its page is always empty. Its steps are its own, of the errata and of its notices, and tonight's is put on them."""
    own = factors(("b", D("2024-05-24"), 1.01)).assign(source="company notices")
    made = tonight(before_tonight(own, ex_rows(("b", EX, "unresolved"))), factors(), given=pd.concat([made_up(("b", EX, 1.2), source="factor_errata.csv"), made_up(("b", TO, 20 / 19.5), source="company notices")]))
    assert made.factors[["effective_date", "source"]].values.tolist() == [[EX, "factor_errata.csv"], [TO, "company notices"]] and made.factors["hfq_factor"].tolist() == pytest.approx([1.212, 1.212 * 20 / 19.5])
    assert made.ex_days["reason"].tolist() == [f"factor_errata.csv has the step since {TO.date()}, before that: unresolved"] and made.since == {"b": EX} and made.known["b"] == TO


def test_a_step_is_another_size_when_rounding_to_a_fen_cannot_make_it():
    """The exchange publishes the price after the step to a fen: half a fen is its rounding, in either direction."""
    for close, published, step, other in ((20.0, 19.5, 20 / 19.505, False), (20.0, 19.5, 20 / 19.495, False), (20.0, 19.5, 20 / 19.506, True), (20.0, 19.5, 20 / 19.494, True), (20.0, np.nan, 2.0, False), (np.nan, 19.5, 2.0, False)):
        assert later.other_size(step, close, published) == other
        made = tonight(before_tonight(), page_of((TO, step)), closes=(pd.Series({"b": close}), pd.DataFrame({"symbol": ["b"], "prev_close": [published]})))
        assert (made.open["why"].tolist() == [later.SIZE]) == other and len(made.factors) == 1
    made = tonight(before_tonight(), page_of((TO, 1.3)))
    assert made.open[["symbol", "ex_date", "vendor", "exchange", "first_seen"]].values.tolist() == [["b", TO, pytest.approx(1.3), pytest.approx(20 / 19.5), TO]]


def test_a_step_that_is_ours_or_a_settled_one_is_not_disputed():
    for source in ("exchange previous close", "factor_errata.csv", "company notices"):
        rows = factors(("b", D("2020-01-01"), 1.0), ("b", EX, 1.3)).assign(source=["x", source])
        assert later.open_steps("b", rows, {EX: {"close_before": 20.0, "reference_price": 19.5, "first_seen": EX}}, later.terms_of(paid()), ()) == []
    rows = rows.assign(source="x")
    look = {EX: {"close_before": 20.0, "reference_price": 19.5, "first_seen": EX}}
    assert [x["why"] for x in later.open_steps("b", rows, look, later.terms_of(paid()), ())] == [later.SIZE, later.NO_TERMS] and later.open_steps("b", rows, look, later.terms_of(paid()), (EX,)) == []
    assert [x["why"] for x in later.open_steps("b", rows, look, later.terms_of(paid(("b", EX, 0.0, 0.3))), ())] == [later.SIZE]


def test_only_the_disputed_size_may_change():
    """The vendor mends the day that was not the exchange's. Another day that changes with it is still a page that is not what was stored."""
    again = again_rows(("b", EX, later.SIZE, 20.0, 19.0))
    made = tonight(before_tonight(STORED, again=again), page_of(("2024-06-03", 1.1), (EX, 20 / 19.0)), terms=(("b", EX, 1.0, 0.0),), closes=STILL)
    assert made.since == {"b": EX} and made.factors["hfq_factor"].tolist() == pytest.approx([3.3 * 20 / 19.0]) and not len(made.ex_days) and made.open.empty
    made = tonight(before_tonight(STORED, again=again), page_of(("2024-06-03", 1.2), (EX, 20 / 19.0)), **CALM)
    assert made.factors.empty and "2024-06-03 has another size" in made.ex_days["reason"].iloc[0] and "2025-06-03" not in made.ex_days["reason"].iloc[0] and made.open["why"].tolist() == [later.SIZE, later.NO_TERMS]
    wrong_again = tonight(before_tonight(STORED, again=again), page_of(("2024-06-03", 1.1), (EX, 1.4)), **CALM)
    assert wrong_again.factors.empty and "2025-06-03 has another size" in wrong_again.ex_days["reason"].iloc[0] and wrong_again.open[["why", "vendor", "first_seen"]].values.tolist() == [[later.SIZE, pytest.approx(1.1), EX], [later.NO_TERMS, pytest.approx(1.1), EX]]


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


def test_a_stock_is_asked_for_while_its_numbers_differ():
    evidence = pd.DataFrame({"symbol": ["a", "b"], "total_shares": [120.4, 50.0], "float_shares": [90.0, 55.0]})
    assert later.share_differences(share_table(), evidence, TO) == {"b": [50.0, 55.0, 50.0, 60.0]}                                # 120.4 is 120, rounded
    assert later.share_differences(share_table(), evidence.assign(float_shares=[90.0, np.nan]), TO) == {}
