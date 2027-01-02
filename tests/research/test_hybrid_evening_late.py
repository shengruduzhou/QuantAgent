"""What each builder of an evening may not see: for every raw table a row that was public on the evening changes the day, and the same row, published one day later, is as if it were not there."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import hybrid_evening as program  # noqa: E402

from quantagent.factors import fields as F  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from tests.data.test_panel_build import store  # noqa: E402, F401
from tests.factors import test_company_items as companies  # noqa: E402
from tests.factors import test_published_items as measures  # noqa: E402
from tests.factors.test_fields import DAYS, NAMES, _world  # noqa: E402
from tests.factors.test_library_cuts import data, ready  # noqa: E402, F401
from tests.research.test_hybrid_sources import _write  # noqa: E402

LATER = pd.Timedelta(days=1)
SHARES, INDUSTRY, MASTER = "u0/pit/share_capital/share_capital.parquet", "u0/pit/industry_sw/industry_sw.parquet", "u0/security_master.parquet"


def _seen(build, without, punctual, late) -> None:
    """``build`` gives the day from a table: one that lacks the row, one that has it in time, and one that has it a day late."""
    absent, there, missed = build(without), build(punctual), build(late)
    assert not there.equals(absent), "the row changes nothing, so this test would see nothing"
    pd.testing.assert_frame_equal(missed, absent, check_exact=True)


# -- the fields ------------------------------------------------------------------------------------------------

DAY, EVENING = DAYS[60], DAYS[60] + F.DECISION
STOCK = "600004.SH"
ROWS = {
    "share capital": dict(path=SHARES, effective_date=DAY, notice_date=DAY, total_shares=3e7, listed_a_shares=2e7),
    "margin": dict(path="flows/margin.parquet", trade_date=DAYS[59], loan_balance=7e6),
    "block trades": dict(path="flows/block_trades.parquet", trade_date=DAY, amount=5e6),
    "unusual trading": dict(path="flows/unusual.parquet", trade_date=DAY, seats_bought=3e6),
    "seats of institutions": dict(path="flows/institutions.parquet", trade_date=DAY, bought=3e6),
    "holders' changes": dict(path="flows/holders.parquet", notice_date=DAY, shares=5e5),
    "minutes": dict(path=F.MINUTES, trade_date=DAY, twap=12.0),
}


def _fields(folder: Path) -> pd.DataFrame:
    """Every field, the industry and the universe of the day, and the values of sixty days before it."""
    said = evening.fields_on(evening.Raw(folder, folder / "flows", folder / "calendar.parquet", {}), DAY)
    return pd.DataFrame({**{name: np.broadcast_to(x, (len(said.symbols), x.shape[1])).ravel() for name, x in said.values.items()}, "universe": said.universe.ravel(), "industry": said.industry.ravel()})


@pytest.mark.parametrize("table", ROWS)
def test_the_fields_do_not_see_a_row_of_the_next_day(tmp_path, table):
    _write(tmp_path, _world())
    told = dict(ROWS[table])
    path = tmp_path / told.pop("path")
    whole = pd.read_parquet(path)
    when = [c for c in ("trade_date", "notice_date", "effective_date") if c in told]
    others = whole[~(whole["symbol"].eq(STOCK) & np.logical_and.reduce([whole[c].eq(told[c]) for c in when]))]
    template = (whole[whole["symbol"].eq(STOCK)] if whole["symbol"].eq(STOCK).any() else whole).iloc[[0]].assign(symbol=STOCK, quality_status="OK", **told)

    def build(at):
        pd.concat([others, *([] if at is None else [template.assign(available_at=at)])], ignore_index=True).to_parquet(path, index=False)
        return _fields(tmp_path)

    for late in (EVENING + pd.Timedelta(minutes=1), DAY + LATER):
        _seen(build, None, DAY if table == "share capital" else EVENING, late)                                    # a share count that is told during a day counts from the next


def test_the_fields_know_an_industry_from_the_evening_on_which_it_was_told(tmp_path):
    """And until then the one before it stays in force, as in the table of the study, which was made from the whole file."""
    w = _world()

    def build(at):
        old = w["membership"].copy()
        if at is not None:
            old.loc[old["symbol"].eq(STOCK), "end_date"] = DAYS[49]
            old = pd.concat([old, pd.DataFrame({"symbol": [STOCK], "industry": "a", "start_date": DAYS[50], "end_date": pd.NaT, "available_at": at})], ignore_index=True)
        _write(tmp_path, {**w, "membership": old})
        found, whole = _fields(tmp_path), F.build(**{**w, "membership": old})
        row, last = list(whole.symbols).index(STOCK), DAYS.get_loc(DAY)
        assert (found["industry"].to_numpy().reshape(len(whole.symbols), -1)[row] == whole.industry[row, :last + 1]).all()
        return found

    _seen(build, None, DAYS[55], DAY + LATER)


def test_the_fields_know_a_listing_only_when_it_is_there(tmp_path):
    """A stock of whose listing nothing is known is never in the universe; neither is one that has not been listed for sixty sessions, so that the cut itself changes nothing here."""
    w = _world()
    for when in (DAY, DAY + LATER):
        _write(tmp_path, {**w, "listed": w["listed"].where(w["listed"].index != STOCK, when)})
        raw = evening.Raw(tmp_path, tmp_path / "flows", tmp_path / "calendar.parquet", {})
        said = evening.fields_on(raw, DAY)
        assert not said.universe[list(said.symbols).index(STOCK)].any()


@pytest.mark.parametrize("looser", ["flows", "listed", "membership"])
def test_what_the_first_cut_of_the_fields_would_let_through_the_second_removes(tmp_path, monkeypatch, looser):
    """Three of the cuts in ``fields_on`` stand twice: the registered builder places every row on the session on which it was public. Given rows from beyond the evening it gives the same fields."""
    w, more = _world(), []
    w["flows"] = {**w["flows"], **{name: pd.concat([w["flows"][name], pd.DataFrame([{**w["flows"][name].iloc[0].to_dict(), "symbol": STOCK, **told, "available_at": at} for told, at in rows])], ignore_index=True) for name, rows in
                                   {"unusual": [({"trade_date": DAYS[61]}, DAYS[61] + F.DECISION), ({"trade_date": DAY}, DAY + LATER)], "holders": [({"notice_date": DAY}, DAY + LATER)]}.items()}}
    w["membership"] = pd.concat([w["membership"].assign(end_date=w["membership"]["end_date"].mask(w["membership"]["symbol"].eq(STOCK), DAYS[57])), pd.DataFrame({"symbol": [STOCK], "industry": "a", "start_date": DAYS[58], "end_date": pd.NaT, "available_at": DAYS[61]})], ignore_index=True)
    w["listed"] = pd.concat([w["listed"].where(w["listed"].index != "000001.SZ", DAYS[61]), pd.Series({"688009.SH": DAYS[62]})])
    _write(tmp_path, w)
    raw = evening.Raw(tmp_path, tmp_path / "flows", tmp_path / "calendar.parquet", {})
    build, days = evening.fields.build, pd.DatetimeIndex(DAYS)

    def twice(panel, shares, membership, listed, sessions, flows):
        day = sessions[-1]
        later = days[days.get_loc(day) + 3]
        given = {"flows": {name: raw.known(name, later) for name in flows}, "listed": raw.listed, "membership": evening.members_known(raw.membership, later, raw.sessions)}[looser]
        mine = {"flows": flows, "listed": listed, "membership": membership}
        more.append(sum(len(x) for x in given.values()) - sum(len(x) for x in flows.values()) if looser == "flows" else len(given) - len(mine[looser]))
        strict, loose = build(panel, shares, membership, listed, sessions, flows), build(panel, shares, *({**mine, looser: given}[name] for name in ("membership", "listed")), sessions, {**mine, looser: given}["flows"])
        assert strict.symbols.equals(loose.symbols) and np.array_equal(strict.universe, loose.universe)
        where = [np.append(evening.names_of(x).to_numpy(object), "")[code] for x, code in ((membership, strict.industry), (given if looser == "membership" else membership, loose.industry))]
        assert np.array_equal(*where) and all(np.array_equal(x, loose.values[name], equal_nan=True) for name, x in strict.values.items())
        return strict

    monkeypatch.setattr(evening.fields, "build", twice)
    for day in DAYS[57:63]:
        evening.fields_on(raw, day)
    assert max(more) > 0, "nothing came from beyond the evening, so this test would see nothing"


# -- the library -------------------------------------------------------------------------------------------------

LIBRARY_DAY = pd.Timestamp("2025-03-31")


@pytest.mark.parametrize("table", ["panel", "adjust_factors", "measured_turnover", "security_master"])
def test_the_library_does_not_see_a_row_of_the_next_day(ready, tmp_path, table):  # noqa: F811
    shutil.copytree(ready / "u0", tmp_path / "u0")
    path = tmp_path / "u0" / program.cuts.gold.INPUT_FILES[table]
    whole = pd.read_parquet(path)
    stock = "600002.SH"
    bars = pd.read_parquet(tmp_path / "u0" / program.cuts.gold.INPUT_FILES["panel"])
    assert ((bars["symbol"] == stock) & (bars["trade_date"] == LIBRARY_DAY)).any()
    if table == "panel":
        its = whole["symbol"].eq(stock) & whole["trade_date"].eq(LIBRARY_DAY)
        row = whole[its]
    elif table == "security_master":
        its = whole["symbol"].eq(stock)          # of the master the values need which stocks are no A shares; one without a row stays
        row = whole[its].assign(security_type="B_share")
    elif table == "adjust_factors":
        its, row = pd.Series(False, index=whole.index), whole.iloc[[0]].assign(symbol=stock, effective_date=LIBRARY_DAY, hfq_factor=9.0)
    else:                                        # the turnover of a bar that has none of its own
        name = tmp_path / "u0" / program.cuts.gold.INPUT_FILES["panel"]
        empty = bars["symbol"].eq(stock) & bars["trade_date"].eq(LIBRARY_DAY)
        bars.loc[empty, "amount"] = np.nan
        bars.to_parquet(name, index=False)
        one = bars[empty].iloc[0]
        its = whole["symbol"].eq(stock) & whole["trade_date"].eq(LIBRARY_DAY)
        row = whole.iloc[[0]].assign(symbol=stock, trade_date=LIBRARY_DAY, amount=(one["high"] + one["low"]) / 2 * one["volume"])
    kind = whole["available_at"].dtype

    def build(at):
        more = [] if at is None else [row.assign(available_at=str(at) if not pd.api.types.is_datetime64_any_dtype(kind) else at)]
        pd.concat([whole[~its], *more], ignore_index=True).to_parquet(path, index=False)
        work = tmp_path / "work"
        work.mkdir()
        found = program.library_part(evening.Raw(tmp_path, tmp_path, tmp_path, {}), LIBRARY_DAY, work)
        work.rmdir()
        return found

    _seen(build, None, LIBRARY_DAY + pd.Timedelta(hours=15), LIBRARY_DAY + LATER)


# -- 甲 ----------------------------------------------------------------------------------------------------------

COMPANY = "600010.SH"


@pytest.fixture(scope="module")
def of_companies():
    reports, readings, panel, shares, member, listed = companies._world()
    return SimpleNamespace(reports=reports, readings=readings, panel=panel, shares=shares, member=member, listed=listed, splits=companies._splits(panel))


def _company(w, patch, day, **other) -> pd.DataFrame:
    w = SimpleNamespace(**{**vars(w), **other})
    patch.setattr(program.company, "accounts", lambda data: {"reports": w.reports, "readings": w.readings, "shares": w.shares, "splits": w.splits, "per_share_from": program.ci.SPLITS_KNOWN})
    raw = SimpleNamespace(data=None, end=program.tables.END, splits=lambda d: w.splits, later=lambda *a: [], shares=lambda d: w.shares[w.shares["available_at"] <= d + program.cuts.DECISION], membership=w.member, listed=w.listed,
                          sessions=companies.CALENDAR, panel=lambda a, b, columns, day: w.panel.loc[w.panel["trade_date"].between(a, b), columns])
    return program.company_part(raw, day)


@pytest.mark.parametrize("table", ["report", "share capital", "industry", "bonus shares"])
def test_the_company_figures_do_not_see_a_row_of_the_next_day(of_companies, monkeypatch, table):
    w, day = of_companies, pd.Timestamp("2019-05-10")
    if table == "report":
        its = w.reports["symbol"].eq(COMPANY) & (w.reports["ann_date"] <= day)
        last = w.reports.loc[its, "report_period"].max()
        report, reading = (f["symbol"].eq(COMPANY) & f["report_period"].eq(last) for f in (w.reports, w.readings))
        assert report.sum() == reading.sum() == 1

        def build(at):
            if at is None:
                return _company(w, monkeypatch, day, reports=w.reports[~report], readings=w.readings[~reading])
            told = dict(ann_date=at, available_at=at if at == day else companies.CALENDAR[companies.CALENDAR.searchsorted(at, side="right")])
            return _company(w, monkeypatch, day, reports=w.reports.assign(**{c: w.reports[c].mask(report, x) for c, x in told.items()}), readings=w.readings.assign(**{c: w.readings[c].mask(reading, x) for c, x in told.items()}))

        _seen(build, None, day - LATER, day + LATER)
        return
    if table == "share capital":
        row = w.shares[w.shares["symbol"].eq(COMPANY)].tail(1).assign(effective_date=day, notice_date=day, total_shares=9e9, listed_a_shares=5e9)
        build = lambda at: _company(w, monkeypatch, day, **({} if at is None else {"shares": pd.concat([w.shares, row.assign(available_at=at)], ignore_index=True)}))  # noqa: E731
        _seen(build, None, day, day + LATER)
    elif table == "industry":
        start = companies.SESSIONS[companies.SESSIONS.get_loc(day) - 30]

        def build(at):
            if at is None:
                return _company(w, monkeypatch, day)
            old = w.member.assign(end_date=w.member["end_date"].mask(w.member["symbol"].eq(COMPANY), start - LATER))
            new = old[old["symbol"].eq(COMPANY)].assign(industry="SW2014:C", industry_code="340301", start_date=start, end_date=pd.NaT, available_at=at)
            return _company(w, monkeypatch, day, member=pd.concat([old, new], ignore_index=True))

        _seen(build, None, start, day + LATER)
    else:
        quarter = w.splits.iloc[[0]].assign(symbol=COMPANY, ca_share_ratio=1.0)
        build = lambda at: _company(w, monkeypatch, day, **({} if at is None else {"splits": pd.concat([w.splits, quarter.assign(trade_date=at)], ignore_index=True)}))  # noqa: E731
        _seen(build, None, companies.SESSIONS[companies.SESSIONS.get_loc(day) - 60], day + LATER)


def test_what_the_first_cut_of_the_company_reports_would_let_through_the_items_remove(of_companies, monkeypatch):
    """The table of events may hold reports of the future: each item asks for the newest one that was public on the session."""
    w, later = of_companies, 0
    for day in map(pd.Timestamp, ("2019-04-29", "2019-04-30", "2019-05-10")):
        later += int((w.reports[program.company.PUBLIC["reports"]] > day + program.cuts.DECISION).sum())
        cut = _company(w, monkeypatch, day)
        with monkeypatch.context() as patch:
            patch.setattr(program.company, "PUBLIC", {})
            pd.testing.assert_frame_equal(_company(w, monkeypatch, day), cut, check_exact=True)
    assert later > 0


# -- 乙 ----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def of_measures():
    return measures._world()


@pytest.mark.parametrize("table", ["share capital", "industry", "dividend", "price", "listing"])
def test_the_measures_do_not_see_a_row_of_the_next_day(of_measures, tmp_path, monkeypatch, table):
    w, t = of_measures, measures.SESSIONS.get_loc("2016-08-31")
    day, stock = measures.SESSIONS[t], measures.FILED if table == "listing" else measures.PLAIN
    monkeypatch.setattr(program, "WORKERS", 1)

    def read(**other):
        shutil.rmtree(tmp_path / "data", ignore_errors=True)
        folder = measures.files.__wrapped__(tmp_path, {**w, **other}, monkeypatch).data
        return program.published_part(evening.Raw(folder, folder, folder / program.published.CALENDAR, {}), day)

    if table == "share capital":
        row = w["shares"][w["shares"]["symbol"].eq(stock)].tail(1).assign(effective_date=day, notice_date=day, total_shares=9e9, listed_a_shares=5e9)
        _seen(lambda at: read(**({} if at is None else {"shares": pd.concat([w["shares"], row.assign(available_at=at)], ignore_index=True)})), None, day, day + LATER)
    elif table == "industry":
        start, its = measures.SESSIONS[t - 30], w["membership"]["symbol"].eq(stock)

        def build(at):
            if at is None:
                return read()
            old = w["membership"].assign(end_date=w["membership"]["end_date"].mask(its, start - LATER))
            return read(membership=pd.concat([old, old[its].assign(industry="SW:C", start_date=start, end_date=pd.NaT, available_at=at)], ignore_index=True))

        _seen(build, None, start, day + LATER)
    elif table == "dividend":
        row = pd.DataFrame({"symbol": [stock], "cash_dividend_per_share": [3.0]})
        _seen(lambda at: read(**({} if at is None else {"dividends": pd.concat([w["dividends"], row.assign(ex_date=at)], ignore_index=True)})), None, day, day + LATER)
    elif table == "price":
        its = w["panel"]["symbol"].eq(stock) & w["panel"]["trade_date"].eq(day)
        _seen(lambda at: read(panel=w["panel"][~its] if at is None else w["panel"].assign(available_at=w["panel"]["available_at"].mask(its, at))), None, day + pd.Timedelta(hours=15), day + LATER)
    else:                                        # a day of listing that is not there yet is none
        _seen(lambda at: read(listed=w["listed"].where(w["listed"].index != stock, at)), pd.NaT, measures.SESSIONS[t - 100], day + LATER)
