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


# -- the whole path, on synthetic files ---------------------------------------------------------
SIGNAL = pd.Timestamp("2025-07-31")


@pytest.fixture
def store(desk, tmp_path, monkeypatch, panel):
    """Everything ``list`` reads for one signal day: 18 sessions of vendor bars, two evening captures, dated tables."""
    u0 = tmp_path / "u0"
    monkeypatch.setattr(app, "U0", u0)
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
    folder, root = app.input_folders(SIGNAL)
    for where, name, tables in (
            (folder, "listing", {"listing_dates": D.master()}), (folder, "st", {"st_pit_evidence": register}),
            (folder, "industry", {"industry_sw": D.industry()}), (folder, "shares", {"share_capital": D.shares()}),
            (root, "tables", {"periodic_reports": reports, "first_reported_values": readings})):
        def build(out, tables=tables):
            for file, table in tables.items():
                table.to_parquet(out / f"{file}.parquet", index=False)
            return {"base": "v", "covered_to": "2025-07-30", "reports_added": 0, "with_a_net_profit": 0, "documents_of_another_company": []}
        app.step(where, name, build)
    return u0


def test_a_list_on_disk_equals_the_registered_way_and_is_written_once(store, panel):
    app.main(["list", "--signal", "2025-07-31"])
    entry = app.entries("list")[0]
    folder = app.BOOK / entry["metrics"]["folder"]
    made = {w: pd.read_parquet(folder / f"{w}.parquet") for w in app.BOOKS}
    whole, tables = D.market(panel), app.input_folders(SIGNAL)[1] / "tables"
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


def test_new_reports_are_added_and_old_rows_stay(store, tmp_path, monkeypatch):
    """A report announced since the last tables is read once; nothing older changes; a missing document stops the step."""
    signal, build = pd.Timestamp("2025-08-29"), app.fundamentals_build
    base = app.input_folders(SIGNAL)[1] / "tables"
    kept = ["announcementId", "symbol", "secCode", "orgId", "secName", "category", "ann_date", "title", "doc_kind", "is_revised", "is_cancelled",
            "adjunctUrl", "adjunctSize", "retrieved_at"]

    def announcement(number: int, name: str, title: str, day: str, category: str) -> dict:
        return {"announcementId": str(number), "secCode": name[:6], "orgId": f"org{name[:6]}", "secName": name, "announcementTitle": title,
                "announcementTime": int(pd.Timestamp(day, tz="Asia/Shanghai").timestamp() * 1000), "adjunctUrl": f"{number}.PDF",
                "adjunctSize": 1, "adjunctType": "PDF"}

    def normal(rows: list[dict], category: str) -> pd.DataFrame:
        return app.disclosures.normalise_announcements(rows, category).assign(retrieved_at="2025-08-01T00:00:00+00:00")

    old = normal([announcement(1, D.NAMES[0], "2025年第一季度报告", "2025-04-25", "q1")], "q1").assign(symbol=D.NAMES[0])
    old[kept].to_parquet(base / "announcements.parquet", index=False)
    calendar = app.sessions()
    first = build.first_reports(old, calendar)[1]
    first.to_parquet(base / "periodic_reports.parquet", index=False)
    values = first[["symbol", "report_period", "available_at"]].assign(announcementId="1", net_profit_parent=5.0)
    values.to_parquet(base / "first_reported_values.parquet", index=False)
    manifest = json.loads((base / "manifest.json").read_text())
    manifest["files"] = {n.name: app.hash_file(n) for n in base.glob("*.parquet")}
    (base / "manifest.json").write_text(json.dumps(manifest))

    asked, stored = [], []

    def window(source, out, tag, query, start, end):
        asked.append((tag, start, end))
        rows = [announcement(2, D.NAMES[1], "2025年半年度报告", "2025-08-27", "semiannual"),
                announcement(1, D.NAMES[0], "2025年第一季度报告", "2025-04-25", "q1")] if tag == "semiannual" else []
        out.mkdir(parents=True, exist_ok=True)
        u0_fundamentals_write(out / f"{tag}_{start}_{end}.json.gz", {"complete": True, "announcements": rows, "retrieved_at": "2025-08-29T00:00:00+00:00"})

    u0_fundamentals_write = app.u0_fundamentals._write_gz
    monkeypatch.setattr(app.u0_fundamentals, "_announcement_window", window)
    monkeypatch.setattr(app, "paused_reason", lambda moment: None)
    monkeypatch.setattr(build, "guarded_fetch", lambda args, jobs, path: stored.extend(jobs))
    monkeypatch.setattr(build, "read_documents", lambda args, need, by_hand: (
        need[["symbol", "report_period", "available_at", "announcementId"]].assign(net_profit_parent=7.0)[:len(stored)], []))
    listing = D.master().assign(code=[n[:6] for n in D.NAMES])
    root = app.input_folders(signal)[1]
    app.step(root, "tables", app.fetch_statements(signal, root, listing, 1))
    assert {(a, b) for _, a, b in asked} == {("2025-07-20", "2025-08-28")} and len(asked) == 4
    assert [j[0] for j in stored] == ["2"]
    after = pd.read_parquet(root / "tables/first_reported_values.parquet")
    assert after["net_profit_parent"].tolist() == [5.0, 7.0]
    reports = pd.read_parquet(root / "tables/periodic_reports.parquet")
    assert reports["symbol"].tolist() == D.NAMES[:2] and reports["available_at"].iloc[1] == pd.Timestamp("2025-08-28")
    # the same step when a document did not arrive
    (root / "tables").rename(tmp_path / "elsewhere")
    stored.clear()
    monkeypatch.setattr(build, "guarded_fetch", lambda args, jobs, path: None)
    with pytest.raises(SystemExit):
        app.step(root, "tables", app.fetch_statements(signal, root, listing, 1))
    assert not (root / "tables").exists()


@pytest.mark.parametrize(("wrong", "edited", "verdict"), [(False, False, "PASS"), (True, False, "NOT A PROOF"), (False, True, None)])
def test_a_proof_needs_the_same_names_and_code_that_did_not_change(desk, tmp_path, monkeypatch, wrong, edited, verdict):
    """24 signal days whose lists are stubbed: one wrong name fails it, and an edit during the run voids it."""
    days = pd.bdate_range("2025-01-02", periods=24)
    run = tmp_path / "run"
    run.mkdir()
    for which in app.BOOKS:
        pd.DataFrame({"trade_date": days, "symbol": "A"}).to_parquet(run / f"main_{which}.parquet")
    (run / "lists.json").write_text(json.dumps({"files": {f"main_{w}.parquet": app.hash_file(run / f"main_{w}.parquet") for w in app.BOOKS}}))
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
