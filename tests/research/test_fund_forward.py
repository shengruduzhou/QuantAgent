"""FUND_F33: the forward program gives the registered lists, and no late, unregistered or altered list counts."""
from __future__ import annotations

import io
import json
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import fetch_window
from quantagent.data.ashare.http import FetchOutcome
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


def test_a_lost_industry_is_named_only_when_the_name_could_be_chosen():
    """600001 is old and lost; 600002 is young, 600003 has a row, 600004 is not in the vendor's file, 600005 is not listed."""
    names = pd.Index([f"60000{i}.SH" for i in range(1, 6)])
    market = SimpleNamespace(symbols=names, signals=pd.DatetimeIndex(["2026-12-31"]), listed=np.array([[True, True, True, True, False]]))
    dates = pd.DataFrame({"symbol": names, "listing_date": pd.to_datetime(["2020-01-01", "2026-06-01", "2020-01-01", "2020-01-01", "2020-01-01"])})
    known = pd.DataFrame({"symbol": ["600003.SH"]})
    assert F.without_industry_row(market, dates, known, ["600001", "600002", "600003", "600005"]) == ["600001.SH"]


CALENDAR = pd.DatetimeIndex([*pd.bdate_range("2026-11-02", "2026-12-31"), *pd.bdate_range("2027-01-04", "2027-02-05")])


def test_month_ends_and_the_deadline():
    assert [str(d.date()) for d in F.month_ends(CALENDAR)] == ["2026-11-30", "2026-12-31", "2027-01-29"]
    assert F.deadline(pd.Timestamp("2026-12-31"), CALENDAR) == pd.Timestamp("2027-01-04 09:15", tz="Asia/Shanghai")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No test reaches the network, also when the guard it is about has been removed."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail(f"the test asked the network for {a[0]}"))


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A book in a temporary folder whose document is registered for the present code, with a proof."""
    doc = tmp_path / "doc.md"
    doc.write_text("**状态：REGISTERED**\n" + "\n".join(app.hash_file(p) for p in app.CODE[:3]))
    monkeypatch.setattr(app, "BOOK", tmp_path / "book")
    monkeypatch.setattr(app, "DOC", doc)
    monkeypatch.setattr(app, "uncommitted", lambda: "")
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2026-12-31 21:00", tz="Asia/Shanghai"))
    app.record("proof", "1", app.config_hash(app.fingerprint()), {}, app.fingerprint(), "PASS")
    app.record("check.count", "1", "c", {}, {}, "PASS")
    return doc


DAY = pd.Timestamp("2026-12-31")


def test_a_list_counts_only_when_everything_holds(desk):
    assert app.may_count(DAY, CALENDAR) == []


@pytest.mark.parametrize(("change", "reason"), [
    ("draft", "not REGISTERED"), ("other code", "sha256"), ("dirty", "not committed"), ("no proof", "prove"), ("late", "opened"),
    ("mid-month", "last session of a month"), ("second", "holds a list"), ("no check", "400 readings"), ("failed check", "FAIL")])
def test_what_keeps_a_list_from_counting(desk, monkeypatch, change, reason):
    day = DAY
    if change == "draft":
        desk.write_text(desk.read_text().replace("**状态：REGISTERED**", "状态：**草案，未登记**，之后提交为 `**状态：REGISTERED**`"))
    if change == "other code":
        desk.write_text("**状态：REGISTERED**\n")
    if change == "dirty":
        monkeypatch.setattr(app, "uncommitted", lambda: " M src/x.py\n?? scripts/y.py")
    if change == "no proof":
        monkeypatch.setattr(app, "fingerprint", lambda: {"code": {"src/x.py": "another"}, "versions": {"numpy": "9"}})
    if change == "failed check":
        app.record("check.count", "2", "c", {}, {}, "FAIL")
    if change == "no check":
        monkeypatch.setattr(app, "entries", lambda kind, practice=False, read=app.entries: [] if kind == "check.count" else read(kind, practice))
    if change == "late":
        monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2027-01-04 09:15", tz="Asia/Shanghai"))
    if change == "mid-month":
        day = pd.Timestamp("2026-12-30")
        monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2026-12-30 21:00", tz="Asia/Shanghai"))
    if change == "second":
        app.record("list", "2026-12-31", "c", {"signal": "2026-12-31"}, {}, "MADE ON TIME")
    problems = app.may_count(day, CALENDAR)
    assert len(problems) == 1 and reason in problems[0]
    named = {"other code": "scripts/fund_forward.py", "dirty": "src/x.py, scripts/y.py", "no proof": "src/x.py, numpy (", "second": "2026-12-31"}
    assert named.get(change, "") in problems[0]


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


# -- the whole path, on synthetic files ---------------------------------------------------------
SIGNAL = pd.Timestamp("2025-07-31")


@pytest.fixture
def store(desk, tmp_path, monkeypatch, panel):
    """Everything ``list`` reads for one signal day: 18 sessions of vendor bars, two evening captures, dated tables."""
    u0 = tmp_path / "u0"
    monkeypatch.setattr(app, "U0", u0)
    monkeypatch.setattr(app.industry_sw, "parse_history", lambda content: pd.read_parquet(io.BytesIO(content)))
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2025-07-31 21:00", tz="Asia/Shanghai"))
    days = pd.DatetimeIndex(np.sort(panel["trade_date"].unique()))
    span = F.window(SIGNAL, days)
    (u0 / "pit").mkdir(parents=True)
    pd.DataFrame({"trade_date": days, "is_open": True}).to_parquet(u0 / "pit/trading_calendar.parquet")
    traded = panel[~panel["is_suspended"]]
    extended = u0 / "panel/extended/2025-07-29"
    extended.mkdir(parents=True)
    traded.loc[traded["trade_date"] < span[-2], ["symbol", "trade_date", "close", "amount"]].to_parquet(
        extended / "forward_holdout_bars_raw.parquet", index=False)
    for day in span[-2:]:
        f = panel[panel["trade_date"] == day].reset_index(drop=True)
        folder = u0 / f"eod_snapshots/published/{day.date()}"
        folder.mkdir(parents=True)
        f.loc[~f["is_suspended"], ["symbol", "trade_date", "close", "amount"]].to_parquet(folder / "daily_bars.parquet", index=False)
        evidence = pd.DataFrame({
            "symbol": f["symbol"], "trade_date": day, "trading_status": np.where(f["is_suspended"], "HALTED", "TRADED"), "prev_close": f["close"],
            "limit_up": f["close"].where(f["is_limit_up"], f["close"] + 1), "risk_warning": f["is_st"], "delisting_period": False,
            "total_shares": f["symbol"].map(D.shares().set_index("symbol")["total_shares"]), "quality_status": "OK"})
        evidence.to_parquet(folder / "security_evidence.parquet", index=False)
        files = {n: {"sha256": app.hash_file(folder / n)} for n in ("daily_bars.parquet", "security_evidence.parquet")}
        (folder / "manifest.json").write_text(json.dumps({"files": files}))
    register = pd.DataFrame({"symbol": D.NAMES, "start_date": SIGNAL, "end_date": SIGNAL, "is_st": False})
    periods, g = pd.date_range("2023-12-31", "2025-03-31", freq="QE"), np.random.default_rng(1)
    reports = pd.DataFrame([(s, p, p + pd.Timedelta(days=45)) for s in D.NAMES for p in periods], columns=["symbol", "report_period", "available_at"])
    readings = reports.assign(net_profit_parent=g.normal(1e7, 5e7, len(reports)), equity_parent=1e9, total_assets=2e9)
    folder, root = app.input_folder(SIGNAL), app.statement_root(SIGNAL)
    for where, name, tables in (
            (folder, "listing", {"listing_dates": D.master()}), (folder, "st", {"st_pit_evidence": register}),
            (folder, "industry", {"industry_sw": D.industry()}), (folder, "shares", {"share_capital": D.shares()}),
            (root, "tables", {"periodic_reports": reports, "first_reported_values": readings})):
        def build(out, tables=tables):
            for file, table in tables.items():
                table.to_parquet(out / f"{file}.parquet", index=False)
            if "industry_sw" in tables:
                (out / "_raw").mkdir()
                pd.DataFrame({"code": [n[:6] for n in D.NAMES]}).to_parquet(out / "_raw" / app.industry_sw.FILES["history"])
            return {"base": f"fundamentals/{app.BASE_TABLES}", "covered_to": "2025-07-30", "reports_added": 0, "with_a_net_profit": 0, "documents_of_another_company": []}
        app.step(where, name, build)
    return u0


def test_a_list_on_disk_equals_the_registered_way_and_is_written_once(store, panel):
    app.main(["list", "--signal", "2025-07-31"])
    entry = app.entries("list")[0]
    folder = app.BOOK / entry["metrics"]["folder"]
    made = {w: pd.read_parquet(folder / f"{w}.parquet") for w in app.BOOKS}
    whole, tables = D.market(panel), app.statement_root(SIGNAL) / "tables"
    reports, readings = (pd.read_parquet(tables / f"{n}.parquet") for n in ("periodic_reports", "first_reported_values"))
    from quantagent.data.ashare.slow_characteristics import signal_panel
    items = rules.on_grid(whole, signal_panel(rules.panel_keys(whole), reports, readings), rules.ITEMS)
    t = whole.signals.get_loc(SIGNAL)
    alone = rules.Market(whole.signals[[t]], whole.executions[[t]], whole.symbols, whole.cap[[t]], whole.industry[[t]], whole.industries,
                         whole.eligible[[t]], whole.listed[[t]], whole.sessions)
    books = rules.build_books(alone, {k: v[[t]] for k, v in items.items()})         # the first list holds nothing yet
    for which in app.BOOKS:
        assert made[which]["symbol"].tolist() == books.names(alone, which)["symbol"].tolist()
        assert list(made[which]) == ["trade_date", "symbol", "alpha_score"]
        assert app.hash_file(folder / f"{which}.parquet") == entry["metrics"]["sha256"][which]
    assert entry["verdict"] == "MADE ON TIME" and entry["metrics"]["facts"]["sessions_from_captures"] == 2
    assert entry["metrics"]["sessions_read"][1] == "2025-07-31" and entry["metrics"]["facts"]["held_from"] is None
    with pytest.raises(SystemExit):
        app.main(["list", "--signal", "2025-07-31"])
    app.main(["list", "--signal", "2025-07-31", "--practice"])
    assert len(app.entries("list")) == 1 and app.entries("practice", True)[0]["verdict"].startswith("PRACTICE")
    app.main(["status"])


def test_a_session_without_turnover_or_a_missing_input_gives_no_list(store):
    (store / "panel/extended/2025-07-29/forward_holdout_bars_raw.parquet").unlink()
    with pytest.raises(SystemExit):
        app.main(["list", "--signal", "2025-07-31", "--practice"])
    assert not app.entries("practice", True) and not (app.BOOK / "practice").exists()


def test_no_network_without_the_switch(store, capsys):
    with pytest.raises(SystemExit) as stop:
        app.main(["inputs", "--signal", "2025-07-31"])
    assert stop.value.code == 2


NEXT = pd.Timestamp("2025-08-29")
KEPT = ["announcementId", "symbol", "secCode", "orgId", "secName", "category", "ann_date", "title", "doc_kind", "is_revised", "is_cancelled",
        "adjunctUrl", "adjunctSize", "retrieved_at"]


def announcement(number: int, name: str, title: str, day: str) -> dict:
    return {"announcementId": str(number), "secCode": name[:6], "orgId": f"org{name[:6]}", "secName": name, "announcementTitle": title,
            "announcementTime": int(pd.Timestamp(day, tz="Asia/Shanghai").timestamp() * 1000), "adjunctUrl": f"{number}.PDF", "adjunctSize": 1,
            "adjunctType": "PDF"}


def write_base(folder, value: float) -> None:
    """Statement tables that know one report, announced on 2025-07-25."""
    folder.mkdir(parents=True, exist_ok=True)
    old = app.disclosures.normalise_announcements([STORED], "semiannual").assign(symbol=D.NAMES[0], retrieved_at="2025-08-01T00:00:00+00:00")
    old[KEPT].to_parquet(folder / "announcements.parquet", index=False)
    first = app.fundamentals_build.first_reports(old, app.sessions())[1]
    first.to_parquet(folder / "periodic_reports.parquet", index=False)
    first[["symbol", "report_period", "available_at"]].assign(announcementId="1", net_profit_parent=value).to_parquet(
        folder / "first_reported_values.parquet", index=False)


STORED = announcement(1, D.NAMES[0], "2025年半年度报告", "2025-07-25")
NEW = announcement(2, D.NAMES[1], "2025年半年度报告", "2025-08-27")


@pytest.fixture
def cninfo(store, monkeypatch):
    """The vendor: ``rows`` per category are what it lists, ``total`` what it declares; every PDF arrives unless ``pdf`` is off."""
    vendor = SimpleNamespace(rows={"semiannual": [STORED, NEW]}, total=None, pdf=True, asked=[])
    monkeypatch.setattr(app, "BASE_COVERED", "2025-07-30")
    monkeypatch.setattr(app, "paused_reason", lambda moment, stop_at: None)
    write_base(store / "fundamentals" / app.BASE_TABLES, 5.0)
    shutil.rmtree(app.statement_root(SIGNAL))                   # start from the base, not from the tables of the month before
    kinds, stored = {code: name for name, code in app.CNINFO_CATEGORIES.items()}, []

    def query_page(self, *, category="", keyword="", start, end, page=1, stock=""):
        vendor.asked.append((kinds[category], start, end))
        rows = vendor.rows.get(kinds[category], [])
        return FetchOutcome(True, "query", "OK", payload={"totalAnnouncement": len(rows) if vendor.total is None else vendor.total, "announcements": rows or None})

    monkeypatch.setattr(app.CninfoDisclosureSource, "query_page", query_page)
    monkeypatch.setattr(app.fundamentals_build, "guarded_fetch", lambda args, jobs, path: stored.extend(jobs if vendor.pdf else []))
    monkeypatch.setattr(app.fundamentals_build, "read_documents", lambda args, need, by_hand: (
        need[need["announcementId"].isin([j[0] for j in stored])][["symbol", "report_period", "available_at", "announcementId"]].assign(net_profit_parent=7.0), []))
    vendor.read = lambda: app.step(app.statement_root(NEXT), "tables", app.fetch_statements(NEXT, app.statement_root(NEXT), listing(), 1))
    return vendor


def listing() -> pd.DataFrame:
    return D.master().assign(code=[n[:6] for n in D.NAMES])


def test_new_reports_are_added_and_old_rows_stay(cninfo):
    cninfo.read()
    root = app.statement_root(NEXT)
    assert set(cninfo.asked) == {(name, "2025-05-21", "2025-08-28") for name in app.PERIODIC}
    assert pd.read_parquet(root / "tables/first_reported_values.parquet")["net_profit_parent"].tolist() == [5.0, 7.0]
    reports = pd.read_parquet(root / "tables/periodic_reports.parquet")
    assert reports["symbol"].tolist() == D.NAMES[:2] and reports["available_at"].iloc[1] == pd.Timestamp("2025-08-28")


def test_a_report_that_cannot_be_downloaded_is_named(cninfo, capsys):
    cninfo.pdf = False
    with pytest.raises(SystemExit):
        cninfo.read()
    assert not app.finished(app.statement_root(NEXT)) and f"{D.NAMES[1]} 2025-06-30 2.PDF" in capsys.readouterr().out


def test_no_new_report_is_an_answer_only_when_the_source_counts_zero(cninfo, capsys):
    cninfo.rows = {"semiannual": [STORED]}                      # the other three categories: an explicit zero
    cninfo.read()
    assert json.loads((app.statement_root(NEXT) / "tables/manifest.json").read_text())["reports_added"] == 0
    shutil.rmtree(app.statement_root(NEXT))
    for total, said in (("0", "not a count"), (9, "fewer announcements than it declared")):       # neither leaves a window behind
        cninfo.total = total
        with pytest.raises((SystemExit, RuntimeError), match=said):
            cninfo.read()
        assert not list((app.statement_root(NEXT) / "_raw/announcements").glob("*"))
    cninfo.total = None
    cninfo.read()                                               # and the next try goes through


def test_an_answer_without_what_is_stored_is_not_believed(cninfo, capsys):
    cninfo.rows = {}
    with pytest.raises(SystemExit):
        cninfo.read()
    assert "1 of the 1 stored announcements" in (out := capsys.readouterr().out) and f"1 {D.NAMES[0][:6]} 2025年半年度报告" in out
    cninfo.rows = {"semiannual": [STORED, NEW]}
    cninfo.read()


def test_a_document_that_cninfo_replaced_or_withdrew(cninfo):
    """Replaced on the same day: accepted and named, and the old reading stays. Gone: only when a person says so."""
    cninfo.rows = {"semiannual": [STORED | {"announcementId": "9"}, NEW]}
    cninfo.read()
    tables = app.statement_root(NEXT) / "tables"
    notes = json.loads((tables / "manifest.json").read_text())
    assert [x.split()[0] for x in notes["replaced_or_withdrawn_by_cninfo"]] == ["1"]
    assert pd.read_parquet(tables / "first_reported_values.parquet")["net_profit_parent"].tolist() == [5.0, 7.0]
    assert pd.read_parquet(tables / "periodic_reports.parquet")["announcementId"].astype(str).tolist() == ["1", "2"]
    shutil.rmtree(tables.parent)
    cninfo.rows = {"semiannual": [NEW]}
    with pytest.raises(SystemExit):
        cninfo.read()
    app.step(app.statement_root(NEXT), "tables", app.fetch_statements(NEXT, app.statement_root(NEXT), listing(), 1, ("1",)))
    assert json.loads((tables / "manifest.json").read_text())["withdrawn_according_to_a_person"] == ["1"]


@pytest.mark.parametrize("title", ["2025年半年度报告（更正后）", "2025年半年度报告摘要", "关于2025年半年度报告的更正公告"])
def test_another_document_of_the_day_is_not_the_report_that_is_gone(cninfo, capsys, title):
    """The abstract is put up on the same day as the report, and in April so are corrections."""
    other = announcement(9, D.NAMES[0], title, "2025-07-25")
    cninfo.rows = {"semiannual": [other, NEW]}
    with pytest.raises(SystemExit):
        cninfo.read()
    assert "1 of the 1 stored announcements" in capsys.readouterr().out
    cninfo.rows = {"semiannual": [STORED | {"announcementId": "8"}, other, NEW]}       # the report itself, renumbered
    cninfo.read()


def test_the_list_is_told_when_cninfo_may_not_be_asked(store, monkeypatch):
    monkeypatch.setattr(app, "missing_inputs", lambda signal: ["statements"])
    monkeypatch.setattr(app.cninfo_door, "LIMITS", {"morning": 0, "other": 0})
    stops, _ = app.blockers(SIGNAL, app.sessions(), pd.Timestamp("2025-08-01 09:00", tz="Asia/Shanghai"))
    assert any("today's 0 requests to cninfo are used up" in stop for stop in stops)


def test_an_incomplete_window_of_an_earlier_try_is_asked_again(cninfo):
    raw = app.statement_root(NEXT) / "_raw/announcements"
    raw.mkdir(parents=True)
    path = raw / "semiannual_2025-05-21_2025-08-28.json.gz"
    app.u0_fundamentals._write_gz(path, {"complete": False, "announcements": [], "retrieved_at": "x"})
    cninfo.read()
    assert app.fundamentals_build.read_gz(path)["complete"]


def test_a_corrected_base_changes_the_next_tables(cninfo, store, monkeypatch):
    cninfo.read()
    before = app.statement_root(NEXT)
    write_base(store / "fundamentals/v7", 6.0)
    monkeypatch.setattr(app, "BASE_TABLES", "v7")
    after = app.statement_root(NEXT)                             # the tables of the old base are not used and not touched
    assert after.name == before.name + "b" and not app.finished(after)
    assert app.statements_base(app.statement_root(pd.Timestamp("2025-09-30")))[0] == store / "fundamentals/v7"
    cninfo.read()
    assert app.statement_root(NEXT) == after
    assert [pd.read_parquet(r / "tables/first_reported_values.parquet")["net_profit_parent"].tolist() for r in (before, after)] == [[5.0, 7.0], [6.0, 7.0]]
    assert app.statements_base(app.statement_root(pd.Timestamp("2025-09-30")))[0] == after / "tables"


# -- the guards: each of these fails when its guard is taken out --------------------------------
def make(*more: str) -> None:
    app.main(["list", "--signal", "2025-07-31", *more])


def no_list_was_made() -> bool:
    return not app.entries("list") and not (app.BOOK / "lists").exists()


def replace(store, day: str, change) -> None:
    """Another content of a published capture, with its hashes."""
    folder = store / f"eod_snapshots/published/{day}"
    for name in ("daily_bars.parquet", "security_evidence.parquet"):
        change(pd.read_parquet(folder / name)).to_parquet(folder / name, index=False)
    files = {n: {"sha256": app.hash_file(folder / n)} for n in ("daily_bars.parquet", "security_evidence.parquet")}
    (folder / "manifest.json").write_text(json.dumps({"files": files}))


def test_the_second_check_before_writing(store, monkeypatch):
    """The next session opens while the list is being made."""
    times = iter([pd.Timestamp("2025-07-31 23:59", tz="Asia/Shanghai")])
    monkeypatch.setattr(app, "now", lambda: next(times, pd.Timestamp("2025-08-01 09:15", tz="Asia/Shanghai")))
    with pytest.raises(SystemExit):
        make()
    assert no_list_was_made()


def test_only_one_run_at_a_time(store):
    with app.alone(), pytest.raises(SystemExit) as stop:
        make()
    assert stop.value.code == 73 and no_list_was_made()


def test_the_capture_of_the_signal_day_is_required(store, capsys):
    shutil.rmtree(store / "eod_snapshots/published/2025-07-31")
    with pytest.raises(SystemExit):
        make()
    assert no_list_was_made() and "no published capture of 2025-07-31" in capsys.readouterr().out


def test_no_practice_list_of_a_month_end_before_its_counted_one(store):
    with pytest.raises(SystemExit):
        make("--practice")
    assert not app.entries("practice", True)


def test_half_a_market_is_not_a_session(store, capsys):
    replace(store, "2025-07-30", lambda f: f[f["symbol"].str.endswith(".SZ")])
    with pytest.raises(SystemExit):
        make()
    assert no_list_was_made() and "2025-07-30" in capsys.readouterr().out


@pytest.mark.parametrize(("lost", "said"), [(0.5, "the floor is 85%"), (0.05, None)])
def test_the_floor_of_the_scored_share(store, capsys, lost, said):
    tables = app.statement_root(SIGNAL) / "tables"
    readings = pd.read_parquet(tables / "first_reported_values.parquet")
    names = np.random.default_rng(0).permutation(D.NAMES)[:int(lost * len(D.NAMES))]
    readings[~readings["symbol"].isin(names)].to_parquet(tables / "first_reported_values.parquet", index=False)
    manifest = json.loads((tables / "manifest.json").read_text())
    manifest["files"]["first_reported_values.parquet"] = app.hash_file(tables / "first_reported_values.parquet")
    (tables / "manifest.json").write_text(json.dumps(manifest))
    if said:
        with pytest.raises(SystemExit):
            make()
        assert no_list_was_made() and said in capsys.readouterr().out
    else:                                                          # between 85% and 97%: made, with the reason
        make()
        why = app.entries("list")[0]["metrics"]["facts"]["why_below_97_percent"]
        assert why["without_a_score"] > 0 and sum(why["by_industry"].values()) == why["without_a_score"]


def test_one_thin_size_third_is_enough_to_refuse():
    fine = {"scored_share": 0.9, "scored_share_by_size_third": [0.7, 1.0, 1.0]}
    assert F.too_thin(fine) == []
    assert len(F.too_thin(fine | {"scored_share_by_size_third": [0.69, 1.0, 1.0]})) == len(F.too_thin(fine | {"scored_share": 0.849})) == 1


def test_a_share_table_of_another_day_is_held_against_the_capture(store):
    wrong = D.NAMES[-3:]
    replace(store, "2025-07-31", lambda f: f.assign(total_shares=f["total_shares"].mask(f["symbol"].isin(wrong), f["total_shares"] * 1.02))
            if "total_shares" in f else f)
    folder = app.input_folder(SIGNAL) / "shares"
    manifest = json.loads((folder / "manifest.json").read_text())
    for taken, unknown in (("2025-07-31T07:00:00+00:00", None), ("2025-07-31T06:59:59+00:00", wrong)):      # 15:00 in Shanghai
        (folder / "manifest.json").write_text(json.dumps(manifest | {"retrieved_at": taken}))
        market, *_, facts, _ = app.prepared(SIGNAL, app.sessions(), app.statement_root(SIGNAL))
        assert facts.get("shares_unknown_because_unlike_the_capture") == (sorted(unknown) if unknown else None)
        assert np.isnan(market.cap[0, market.symbols.isin(wrong)]).all() == bool(unknown)


def test_a_name_the_vendor_classifies_and_our_table_lost_stops_the_list(store, capsys):
    folder = app.input_folder(SIGNAL) / "industry"
    D.industry()[1:].to_parquet(folder / "industry_sw.parquet", index=False)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"]["industry_sw.parquet"] = app.hash_file(folder / "industry_sw.parquet")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit):
        make()
    assert no_list_was_made() and D.NAMES[0] in capsys.readouterr().out


def test_a_new_name_gets_its_industry_from_the_listing_dates_of_the_day(store, tmp_path, monkeypatch):
    """The security master ends in July 2026; a name listed later is mapped all the same."""
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"trade_date": [SIGNAL], "symbol": D.NAMES[0]}).to_parquet(run / "main_benchmark.parquet")
    old = store / "pit/industry_sw"
    old.mkdir()
    D.industry().to_parquet(old / "industry_sw.parquet")
    (old / "manifest.json").write_text(json.dumps({"extra": {"vendor_rows": 2}}))
    rows = pd.DataFrame({"code": ["600000", "601999"], "inclusion": pd.Timestamp("2021-08-02"), "industry_code": "1", "updated": pd.Timestamp("2021-08-02")})
    monkeypatch.setattr(app, "REGISTERED_RUN", run)
    monkeypatch.setattr(app, "network_free", lambda: None)
    monkeypatch.setattr(app.industry_sw, "download", lambda client, name: (b"x", "2025-08-29T12:00:00+00:00"))
    monkeypatch.setattr(app.industry_sw, "parse_history", lambda content: rows)
    monkeypatch.setattr(app.industry_sw, "parse_level1", lambda content: {"1": "A"})
    folder = app.input_folder(NEXT)
    app.step(folder, "listing", lambda out: pd.DataFrame({"symbol": ["600000.SH", "601999.SH"]}).to_parquet(out / "listing_dates.parquet") or {})
    app.step(folder, "industry", app.fetch_industry)
    assert set(pd.read_parquet(folder / "industry/industry_sw.parquet")["symbol"]) == {"600000.SH", "601999.SH"}
    (old / "manifest.json").write_text(json.dumps({"extra": {"vendor_rows": 3}}))
    shutil.rmtree(folder / "industry")
    with pytest.raises(SystemExit):                                # fewer rows than the vendor had before
        app.step(folder, "industry", app.fetch_industry)


def test_fewer_share_records_than_before_are_refused_and_the_pause_is_seen_between_the_years(store, tmp_path, monkeypatch):
    folder = store / "pit/share_capital"
    folder.mkdir()
    D.shares().to_parquet(folder / "share_capital.parquet")
    asked, free = [], [None] * 5 + ["the morning job"] * 99
    monkeypatch.setattr(app, "paused_reason", lambda moment, stop_at: free.pop(0))
    monkeypatch.setattr(app.share_capital, "fetch_window", lambda client, start, end: asked.append(start) or D.shares()[:1])
    with pytest.raises(SystemExit):
        app.fetch_shares(NEXT)(tmp_path)
    assert len(asked) == 5
    monkeypatch.setattr(app, "paused_reason", lambda moment, stop_at: None)
    with pytest.raises(SystemExit):                                # 27 rows after 120
        app.fetch_shares(NEXT)(tmp_path)


def test_the_pause_of_the_morning_stops_every_network_step(cninfo, monkeypatch, capsys):
    monkeypatch.setattr(app, "paused_reason", lambda moment, stop_at: "the morning job")
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2025-08-29 21:00", tz="Asia/Shanghai"))
    monkeypatch.setattr(app, "copy_listing", lambda out: listing().to_parquet(out / "listing_dates.parquet") or {})
    monkeypatch.setattr(app, "copy_st", lambda out: {})
    with pytest.raises(SystemExit):
        app.main(["inputs", "--signal", "2025-08-29", "--allow-network"])
    out = capsys.readouterr().out
    assert "no result for ['industry', 'shares', 'statements']" in out and out.count("REFUSED: the network belongs") == 3
    assert not cninfo.asked and app.missing_inputs(NEXT) == ["industry", "shares", "statements"]


@pytest.mark.parametrize(("hour", "ended", "locked", "free"), [
    (6, "ABORT", False, False), (12, "ABORT", False, False), (12, "end", False, True), (21, "ABORT", False, True), (21, None, True, False), (3, None, False, True)])
def test_when_the_network_is_free(tmp_path, monkeypatch, hour, ended, locked, free):
    """In the evening a morning run that broke off does not count, one that still holds its lock does."""
    moment = datetime(2026, 12, 31, hour, tzinfo=app.JST)
    (tmp_path / "catchup_supervisor.log").write_text(
        "=== catchup supervisor start 2026-12-31T06:00:01+09:00 (x) ===\n--- iter 1 x\n" * (ended is not None)
        + (f"=== catchup supervisor {ended} 2026-12-31T06:05:00+09:00 ===\n" if ended else "=== catchup supervisor start 2026-12-31T17:03:00+09:00 (x) ===\n"))
    monkeypatch.setattr(fetch_window, "lock_is_held", lambda lock, table: locked)
    monkeypatch.setattr(app, "datetime", SimpleNamespace(now=lambda zone: moment))
    assert (app.paused_reason(moment, stop_at=app.pause_from(), folder=tmp_path) is None) == free
    assert app.Download(root=tmp_path).stop_at == app.pause_from()


def test_before_the_close_only_listing_dates_and_reports(store, monkeypatch):
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2025-08-29 14:59", tz="Asia/Shanghai"))
    with pytest.raises(SystemExit):
        app.main(["inputs", "--signal", "2025-08-29", "--allow-network"])
    assert not app.input_folder(NEXT).exists()


def test_a_source_that_fails_does_not_stop_the_others(cninfo, monkeypatch):
    def broken(out):
        raise RuntimeError("no answer")

    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2025-08-29 21:00", tz="Asia/Shanghai"))
    monkeypatch.setattr(app, "copy_listing", lambda out: listing().to_parquet(out / "listing_dates.parquet") or {})
    monkeypatch.setattr(app, "copy_st", lambda out: {})
    monkeypatch.setattr(app, "fetch_industry", broken)
    monkeypatch.setattr(app, "fetch_shares", lambda signal: lambda out: {})
    with pytest.raises(SystemExit):
        app.main(["inputs", "--signal", "2025-08-29", "--allow-network"])
    assert app.missing_inputs(NEXT) == ["industry"]


def test_a_full_disk_is_seen_first(store, monkeypatch):
    monkeypatch.setattr(app.shutil, "disk_usage", lambda path: SimpleNamespace(free=4e9))
    for command in (["list", "--signal", "2025-07-31"], ["inputs", "--signal", "2025-07-31", "--allow-network"]):
        with pytest.raises(SystemExit):
            app.main(command)
    assert no_list_was_made()


def test_the_files_are_on_the_disk_before_the_ledger_names_them(store, monkeypatch):
    done, record = [], app.record
    monkeypatch.setattr(app, "settle", lambda folder: done.append(sorted(p.name for p in folder.iterdir())))
    monkeypatch.setattr(app, "record", lambda *a, **k: done.append("entry") or record(*a, **k))
    make()
    assert done[:2] == [["benchmark.parquet", "scores.parquet", "strategy.parquet"], "entry"]


def test_a_torn_ledger_line_is_refused_with_the_way_out(store, capsys):
    path = app.BOOK / "ledger.jsonl"
    path.write_text(path.read_text() + '{"half')
    with pytest.raises(SystemExit):
        app.main(["status"])
    assert "docs/OPERATIONS.md" in capsys.readouterr().out


@pytest.mark.parametrize("wrong", ["twice", "both", "no evidence"])
def test_a_capture_that_contradicts_itself_is_refused(wrong):
    bars, evidence = capture()
    if wrong == "twice":
        bars = pd.concat([bars, bars[:1]])
    if wrong == "both":
        bars.loc[len(bars)] = ["C", bars["trade_date"][0], 7.0, 1.0]
    if wrong == "no evidence":
        evidence = evidence[1:]
    with pytest.raises(ValueError):
        F.rows_of_capture(bars, evidence)


def test_two_rows_for_one_name_and_day_and_a_reading_of_tomorrow(panel):
    calendar = pd.DatetimeIndex(np.sort(panel["trade_date"].unique()))
    rows, others = panel[panel["trade_date"].isin(F.window(SIGNAL, calendar))], (pd.Timestamp("2025-08-01"), D.master(), D.industry(), D.shares())
    with pytest.raises(ValueError, match="two rows"):
        F.day_market(pd.concat([rows, rows[-1:]]), SIGNAL, *others)
    market = F.day_market(rows, SIGNAL, *others)
    reports = pd.DataFrame([(s, p, p + pd.Timedelta(days=45)) for s in D.NAMES for p in pd.date_range("2023-12-31", "2025-03-31", freq="QE")],
                           columns=["symbol", "report_period", "available_at"])
    late = pd.DataFrame({"symbol": D.NAMES, "report_period": pd.Timestamp("2025-06-30"), "available_at": pd.Timestamp("2025-08-01")})
    values = {"net_profit_parent": 1e7, "equity_parent": 1e9, "total_assets": 2e9}
    known = F.day_items(market, reports, reports.assign(**values))
    more = F.day_items(market, pd.concat([reports, late]), pd.concat([reports.assign(**values), late.assign(**dict.fromkeys(values, 9e12))]))
    assert all(np.array_equal(known[n], more[n], equal_nan=True) for n in known)


# -- the evening in one command, and the outside time -------------------------------------------
@pytest.mark.parametrize("moment", ["2025-07-30 21:00", "2025-07-31 14:59", "2025-08-01 02:00"])
def test_month_end_does_nothing_on_any_other_evening(store, monkeypatch, capsys, moment):
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp(moment, tz="Asia/Shanghai"))
    assert app.main(["month-end", "--allow-network"]) == 0
    out = capsys.readouterr().out
    assert "nothing to do" in out and no_list_was_made() and ("no counted list yet" in out) == (moment[5:7] == "08")


def test_month_end_runs_inputs_list_and_status_in_order_and_stops_at_a_failure(store, monkeypatch, capsys):
    steps, make_list = [], app.cmd_list
    monkeypatch.setattr(app, "cmd_status", lambda args: steps.append("status"))
    monkeypatch.setattr(app, "cmd_list", lambda args: steps.append("list") or make_list(args))
    monkeypatch.setattr(app, "cmd_inputs", lambda args: steps.append(args.only))
    monkeypatch.setattr(app, "missing_inputs", lambda signal: ["shares"])
    monkeypatch.setattr(app, "standing", lambda: ["the document is not REGISTERED"])
    with pytest.raises(SystemExit):
        app.main(["month-end", "--allow-network"])
    assert steps == [["shares"], "list"] and no_list_was_made()
    monkeypatch.setattr(app, "standing", lambda: [])
    monkeypatch.setattr(app, "missing_inputs", lambda signal: [])
    steps.clear()
    app.main(["month-end", "--allow-network"])
    assert steps == ["list", "status"] and len(app.entries("list")) == 1
    app.main(["month-end", "--allow-network"])                       # a second time: already made
    assert len(app.entries("list")) == 1


def test_month_end_names_a_missing_capture_of_the_evening(store, capsys):
    shutil.rmtree(store / "eod_snapshots/published/2025-07-31")
    with pytest.raises(SystemExit) as stop:
        app.main(["month-end", "--allow-network"])
    assert stop.value.code == 3 and "this evening's capture (2025-07-31) is missing" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        app.main(["month-end"])
    assert stop.value.code == 2


def test_the_remote_time_of_a_push_goes_into_the_next_entry(store, monkeypatch):
    make()
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2099-01-01", tz="Asia/Shanghai"))
    entry = app.entries("list")[0]
    push = ["pushed", "--signal", "2025-07-31", "--run-id", "77", "--created-at"]
    for wrong in ("2000-01-01T00:00:00Z", "2098-01-01T00:00:00"):       # before the list; without a zone
        with pytest.raises(SystemExit):
            app.main([*push, wrong])
    app.main([*push, "2098-01-01T00:00:00Z"])
    told = app.entries("pushed")[0]
    assert told["metrics"]["list_hash"] == entry["record_hash"] and told["verdict"] == "OUTSIDE TIME AFTER THE OPENING"
    with pytest.raises(SystemExit):
        app.main([*push, "2098-01-01T00:00:00Z"])


def test_status_names_everything_that_would_stop_the_next_list(store, monkeypatch, capsys):
    monkeypatch.setattr(app, "uncommitted", lambda: "?? scripts/stray.py")
    monkeypatch.setattr(app, "paused_reason", lambda moment, stop_at: "the morning job")
    monkeypatch.setattr(app, "now", lambda: pd.Timestamp("2025-08-20 21:00", tz="Asia/Shanghai"))
    monkeypatch.setattr(app, "sessions", lambda days=app.sessions(): days.append(pd.bdate_range("2025-09-01", "2025-10-31")))
    write_base(store / "fundamentals" / app.BASE_TABLES, 5.0)
    root = app.statement_root(NEXT)
    (root / "_raw").mkdir(parents=True)
    (root / "_raw/HOST_REFUSED.json").write_text(json.dumps({"at": "x", "reason": "403"}))
    app.main(["status"])
    out = capsys.readouterr().out
    for part in ("next signal 2025-08-29", "scripts/stray.py", "no turnover for 2025-08-04", "HOST_REFUSED.json", "the morning job",
                 "evening captures of 2025-08-20", "coverage of the inputs at the last captured session 2025-07-31"):
        assert part in out, part


def test_the_program_ends_with_its_exit_code():
    """As a program of its own, with a calendar of its own: a machine without the data folder has none."""
    say = ("import runpy, sys, pandas as pd; sys.path[:0] = ['scripts', 'src']; import u0_eod_snapshot; "
           "u0_eod_snapshot.open_sessions = lambda: pd.DatetimeIndex(['2026-12-31']); "
           "sys.argv = ['fund_forward.py', 'inputs', '--signal', '1990-01-01']; runpy.run_path('scripts/fund_forward.py', run_name='__main__')")
    done = subprocess.run([sys.executable, "-c", say], cwd=app.REPO, capture_output=True, text=True, check=False)
    assert done.returncode == 3 and "REFUSED: 1990-01-01 is not a trading session" in done.stdout, done.stderr


@pytest.mark.parametrize(("case", "verdict"), [("", "PASS"), ("wrong name", "NOT A PROOF"), ("23 days", "NOT A PROOF"), ("edited", None), ("dirty", None), ("lists", None)])
def test_a_proof_needs_the_same_names_and_code_that_did_not_change(desk, tmp_path, monkeypatch, case, verdict):
    """Signal days whose lists are stubbed. A wrong name or too few days are no proof; with an edit during the run, changes
    that are not committed, or other lists than the registered ones nothing is written."""
    wrong, edited, days = case == "wrong name", case == "edited", pd.bdate_range("2025-01-02", periods=23 if case == "23 days" else 24)
    run = tmp_path / "run"
    run.mkdir()
    for which in app.BOOKS:
        pd.DataFrame({"trade_date": days, "symbol": "A"}).to_parquet(run / f"main_{which}.parquet")
    (run / "lists.json").write_text(json.dumps({"files": {f"main_{w}.parquet": app.hash_file(run / f"main_{w}.parquet") for w in app.BOOKS}}))
    if case == "lists":
        pd.DataFrame({"trade_date": days, "symbol": "B"}).to_parquet(run / "main_strategy.parquet")
    if case == "dirty":
        monkeypatch.setattr(app, "uncommitted", lambda: " M src/x.py")
    empty = tmp_path / "data/u0"
    for name in ("pit/industry_sw/industry_sw", "pit/share_capital/share_capital", "security_master",
                 f"fundamentals/{rules.TABLES}/periodic_reports", f"fundamentals/{rules.TABLES}/first_reported_values"):
        (empty / name).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"available_at": days[:1]}).to_parquet(empty / f"{name}.parquet")
    panel = tmp_path / "data" / rules.MAIN.panel
    panel.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({c: [days[0]] if c == "trade_date" else [0] for c in F.PRICE_COLUMNS}).to_parquet(panel)

    class Lists:
        def names(self, market, which):
            return pd.DataFrame({"symbol": ["B" if wrong else "A"]})

    calls = iter([{"code": 1}, {"code": 2}])
    monkeypatch.setattr(app, "REGISTERED_RUN", run)
    monkeypatch.setattr(app, "DATA", tmp_path / "data")
    monkeypatch.setattr(app, "U0", empty)
    monkeypatch.setattr(app, "sessions", lambda: pd.bdate_range("2024-11-01", "2025-06-30"))
    monkeypatch.setattr(app.forward, "day_market", lambda *a, **k: None)
    monkeypatch.setattr(app.forward, "day_items", lambda *a: None)
    monkeypatch.setattr(app.forward, "day_books", lambda *a: Lists())
    before = len(app.entries("proof"))
    if edited:
        monkeypatch.setattr(app, "fingerprint", lambda: next(calls))
    if verdict == "PASS":
        app.main(["prove"])
    else:
        with pytest.raises(SystemExit):
            app.main(["prove"])
    written = app.entries("proof")[before:]
    assert [e["verdict"] for e in written] == ([verdict] if verdict else [])
