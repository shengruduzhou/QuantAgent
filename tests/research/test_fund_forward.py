"""FUND_F33: the forward program gives the registered lists, and no late, unregistered or altered list counts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantagent.research import fund_c33 as rules
from quantagent.research import fund_forward as F
from scripts import fund_forward as app
from tests.research import fund_c33_data as D

DAYS = pd.DatetimeIndex(["2025-05-30", "2025-06-30", "2025-07-31"])


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """The synthetic panel with halts, ST names, limit-ups and thin names, so that every rule bites."""
    f, g = D.panel(3), np.random.default_rng(3)
    for column, share in (("is_suspended", 0.02), ("is_st", 0.02), ("is_limit_up", 0.02)):
        f[column] = g.random(len(f)) < share
    f.loc[f["is_suspended"], "amount"] = 0.0
    f.loc[f["symbol"].isin(D.NAMES[:4]), "amount"] /= 10
    return f


def test_one_day_at_a_time_gives_the_registered_market_and_lists(panel):
    whole = D.market(panel)
    items = rules.placebo_items(whole, 5)
    books, held = rules.build_books(whole, items), set()
    calendar = pd.DatetimeIndex(np.sort(panel["trade_date"].unique()))
    for t, day in enumerate(whole.signals):
        rows = panel[panel["trade_date"].isin(F.window(day, calendar))]
        one = F.day_market(rows, day, whole.executions[t], D.master(), D.industry(), D.shares())
        assert one.symbols.equals(whole.symbols)
        assert (one.eligible[0] == whole.eligible[t]).all()
        assert np.array_equal(one.cap[0], whole.cap[t], equal_nan=True)
        mine = F.day_books(one, {name: values[t][None] for name, values in items.items()}, held)
        assert set(mine.names(one, "strategy")["symbol"]) == set(whole.symbols[books.chosen[t]])
        assert set(mine.names(one, "benchmark")["symbol"]) == set(whole.symbols[books.use[t]])
        held = set(mine.names(one, "strategy")["symbol"])
    assert 0 < whole.eligible.mean() < 1


def test_the_registered_market_still_refuses_a_forward_day(panel):
    with pytest.raises(Exception, match="QUARANTINE|after"):
        rules.guard("2026-12-01", "2026-12-31")


def test_a_window_with_a_missing_session_or_a_later_price_is_refused(panel):
    calendar = pd.DatetimeIndex(np.sort(panel["trade_date"].unique()))
    day = DAYS[1]
    span = F.window(day, calendar)
    others = (F.next_session(day, calendar), D.master(), D.industry(), D.shares())
    with pytest.raises(ValueError, match="20 sessions"):
        F.day_market(panel[panel["trade_date"].isin(span[1:])], day, *others)
    with pytest.raises(ValueError, match="20 sessions"):
        F.day_market(panel[panel["trade_date"].isin([*span[1:], others[0]])], day, *others)


def capture() -> tuple[pd.DataFrame, pd.DataFrame]:
    day = pd.Timestamp("2026-12-31")
    evidence = pd.DataFrame({"symbol": ["A", "B", "C", "D"], "trade_date": day, "trading_status": ["TRADED", "TRADED", "HALTED", "TRADED"],
                             "prev_close": [10.0, 10.0, 7.0, 5.0], "limit_up": [11.0, 11.0, 7.7, np.nan], "risk_warning": [False, True, False, False]})
    bars = pd.DataFrame({"symbol": ["A", "B", "D"], "trade_date": day, "close": [11.0, 10.99, 5.1], "amount": [1.0, 2.0, 3.0]})
    return bars, evidence


def test_a_capture_becomes_panel_rows():
    rows = F.rows_of_capture(*capture()).set_index("symbol")
    assert rows["is_limit_up"].to_dict() == {"A": True, "B": False, "C": False, "D": True}      # D: nobody printed a limit
    assert rows["is_st"].to_dict() == {"A": False, "B": True, "C": False, "D": False}
    assert rows.loc["C"].to_dict() | {"trade_date": 0} == {"trade_date": 0, "close": 7.0, "amount": 0.0, "is_suspended": True, "is_st": False, "is_limit_up": False}


def test_a_placeholder_listing_date_is_unknown_and_the_dated_list_fills_it():
    master = pd.DataFrame({"symbol": ["A", "B", "C"], "code": ["1", "2", "3"], "listing_date": pd.to_datetime(["1970-01-01", "1998-05-19", "1970-01-01"])})
    vendor = pd.DataFrame({"symbol": ["A", "B", "N", "E"], "code": ["1", "2", "4", "5"], "instrument_type": ["stock", "stock", "stock", "etf"],
                           "listing_date": pd.to_datetime(["2026-08-04", "1999-06-09", "2026-09-01", "2020-01-01"])})
    dates = F.listing_dates(master, vendor).set_index("symbol")["listing_date"]
    assert dates["A"] == pd.Timestamp("2026-08-04") and dates["B"] == pd.Timestamp("1998-05-19") and dates["N"] == pd.Timestamp("2026-09-01")
    assert pd.isna(dates["C"]) and "E" not in dates


CALENDAR = pd.DatetimeIndex([*pd.bdate_range("2026-11-02", "2026-12-31"), *pd.bdate_range("2027-01-04", "2027-02-05")])


def test_month_ends_and_the_deadline():
    assert [str(d.date()) for d in F.month_ends(CALENDAR)] == ["2026-11-30", "2026-12-31", "2027-01-29"]
    assert F.deadline(pd.Timestamp("2026-12-31"), CALENDAR) == pd.Timestamp("2027-01-04 09:15", tz="Asia/Shanghai")


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A book in a temporary folder whose document is registered for the present code, with a proof."""
    doc = tmp_path / "doc.md"
    doc.write_text("**状态：REGISTERED**\n" + "\n".join(app.hash_file(p) for p in app.CODE[:3]))
    monkeypatch.setattr(app, "BOOK", tmp_path / "book")
    monkeypatch.setattr(app, "DOC", doc)
    monkeypatch.setattr(app, "uncommitted", lambda: "")
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2026-12-31 21:00", tz="Asia/Shanghai"))
    app.record("proof", "1", app.config_hash(app.fingerprint()), {}, {}, "PASS")
    return doc


DAY = pd.Timestamp("2026-12-31")


def test_a_list_counts_only_when_everything_holds(desk):
    assert app.may_count(DAY, CALENDAR) == []


@pytest.mark.parametrize(("change", "reason"), [
    ("draft", "not REGISTERED"), ("other code", "sha256"), ("dirty", "not committed"), ("no proof", "prove"), ("late", "opened"),
    ("mid-month", "last session of a month"), ("second", "holds a list")])
def test_what_keeps_a_list_from_counting(desk, monkeypatch, change, reason):
    day = DAY
    if change == "draft":
        desk.write_text(desk.read_text().replace("**状态：REGISTERED**", "状态：**草案，未登记**，之后提交为 `**状态：REGISTERED**`"))
    if change == "other code":
        desk.write_text("**状态：REGISTERED**\n")
    if change == "dirty":
        monkeypatch.setattr(app, "uncommitted", lambda: " M src/x.py")
    if change == "no proof":
        monkeypatch.setattr(app, "fingerprint", lambda: {"code": "another"})
    if change == "late":
        monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2027-01-04 09:15", tz="Asia/Shanghai"))
    if change == "mid-month":
        day = pd.Timestamp("2026-12-30")
        monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2026-12-30 21:00", tz="Asia/Shanghai"))
    if change == "second":
        app.record("list", "2026-12-31", "c", {"signal": "2026-12-31"}, {}, "MADE ON TIME")
    problems = app.may_count(day, CALENDAR)
    assert len(problems) == (3 if change == "other code" else 1) and reason in problems[0]


def test_the_real_document_is_a_draft_and_nothing_counts_yet_or_it_names_this_code():
    text = app.DOC.read_text()
    if "**状态：REGISTERED**" in text.splitlines():
        assert all(app.hash_file(p) in text for p in app.CODE[:3])


def test_held_names_come_from_the_last_list_made_on_time(desk):
    for day, names in (("2026-10-30", ["A"]), ("2026-11-30", ["B", "C"]), ("2027-01-29", ["Z"])):
        folder = app.BOOK / "lists" / day
        folder.mkdir(parents=True)
        pd.DataFrame({"symbol": names}).to_parquet(folder / "strategy.parquet")
        app.record("list", day, "c", {"signal": day}, {"folder": f"lists/{day}", "sha256": {"strategy": app.hash_file(folder / "strategy.parquet")}}, "MADE ON TIME")
    app.record("practice", "2026-12-24", "c", {"signal": "2026-12-24"}, {}, "PRACTICE", practice=True)
    assert app.previous_list(DAY) == ("2026-11-30", {"B", "C"})
    pd.DataFrame({"symbol": ["X"]}).to_parquet(app.BOOK / "lists/2026-11-30/strategy.parquet")
    with pytest.raises(SystemExit):
        app.previous_list(DAY)


def test_an_input_is_written_once_whole_and_a_changed_file_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "U0", tmp_path)
    folder = tmp_path / "pit_2026-12-31_fund_forward"

    def broken(out):
        (out / "a.txt").write_text("half")
        raise RuntimeError("the vendor hung up")

    with pytest.raises(RuntimeError):
        app.step(folder, "industry", broken)
    assert not any(folder.iterdir())
    app.step(folder, "industry", lambda out: (out / "a.txt").write_text("1") and {})
    app.step(folder, "industry", broken)                       # already there: not built again
    path, manifest, age = app.newest("industry", DAY)
    assert path == folder / "industry" and list(manifest["files"]) == ["a.txt"]
    (path / "a.txt").write_text("2")
    with pytest.raises(SystemExit):
        app.newest("industry", DAY)


def test_an_old_table_serves_for_35_days_and_a_later_one_never(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "U0", tmp_path)
    for day, taken in (("2026-11-30", "2026-11-26T12:00:00+00:00"), ("2027-01-29", "2027-01-29T12:00:00+00:00")):
        folder = tmp_path / f"pit_{day}_fund_forward/shares"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"retrieved_at": taken, "files": {}}))
    assert app.newest("shares", DAY)[2] == 35
    with pytest.raises(SystemExit):
        app.newest("shares", pd.Timestamp("2027-01-04"))
