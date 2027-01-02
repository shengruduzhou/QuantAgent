"""Raw tables that go on in other files: two parts give the day that the whole table gives, and a day is refused, with the name of the table, when one of them does not reach it."""
from __future__ import annotations

import json
import shutil
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute  # noqa: F401  pa.compute
import pyarrow.parquet as pq
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import hybrid_evening as program  # noqa: E402

from quantagent.data.ashare import later_tables  # noqa: E402
from quantagent.data.manifest import hash_file  # noqa: E402
from quantagent.factors import fields as F  # noqa: E402
from quantagent.research import hybrid_evening as evening  # noqa: E402
from quantagent.research import hybrid_evening_tables as tables  # noqa: E402
from quantagent.research import hybrid_sources  # noqa: E402
from tests.data.test_panel_build import store  # noqa: E402, F401
from tests.factors import test_company_items as companies  # noqa: E402
from tests.factors import test_published_items as measures  # noqa: E402
from tests.factors.test_fields import DAYS, NAMES, _world  # noqa: E402
from tests.factors.test_library_cuts import data, ready  # noqa: E402, F401
from tests.research import hybrid_cut  # noqa: E402
from tests.research.test_hybrid_sources import _write  # noqa: E402

AGREED = {"decision": "yes", "decided_by": "the owner", "decided_on": "2030-01-01", "up_to": "2030-12-31"}


@pytest.fixture(autouse=True)
def few_stocks(monkeypatch):
    """These worlds have a few stocks, and seldom one under risk warning."""
    monkeypatch.setattr(tables, "FEWEST_WARNED", 0)


def _put(folder: Path, frames: dict[str, pd.DataFrame]) -> Path:
    for name, frame in frames.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / name, index=False)
    return folder


def _parts(whole: tables.Raw, out: Path, end, last, names) -> tables.Raw:
    """The same tables in two parts each, cut on ``end``."""
    raw, more = hybrid_cut.cut(whole, out, end, last, names)
    assert all(more[name]["files"] for name in names), [name for name in names if not more[name]["files"]]
    return replace(raw, more=tables.read_more(more))


# -- each builder from two parts ----------------------------------------------------------------------------------

def test_the_fields_of_two_parts_are_those_of_the_whole(tmp_path):
    w = _world()
    old = w["membership"].assign(end_date=w["membership"]["end_date"].mask(w["membership"]["symbol"].eq("600004.SH"), DAYS[99]))
    w["membership"] = pd.concat([old, pd.DataFrame({"symbol": ["600004.SH"], "industry": "Z", "start_date": DAYS[100], "end_date": pd.NaT, "available_at": DAYS[101]})], ignore_index=True)
    w["shares"] = pd.concat([w["shares"], w["shares"].iloc[[0]].assign(effective_date=DAYS[95], notice_date=DAYS[95], available_at=DAYS[95], listed_a_shares=3e7)], ignore_index=True)
    w["panel"] = w["panel"].assign(ca_basis="")
    flows = {name: pd.concat([x, x.tail(2).assign(**{c: DAYS[98] for c in ("trade_date", "notice_date") if c in x}, available_at=DAYS[98] + pd.Timedelta(hours=21))], ignore_index=True) if name not in ("margin", "intraday") else x for name, x in w["flows"].items()}
    w["listed"] = pd.concat([w["listed"], pd.Series({"688007.SH": DAYS[90]})])
    flows["holders"] = _entered(flows["holders"])
    _write(tmp_path / "whole", {**w, "flows": flows})
    master = tmp_path / "whole/u0/security_master.parquet"
    pd.read_parquet(master).assign(delisting_date=pd.NaT).to_parquet(master)
    whole, day = tables.Raw(tmp_path / "whole", tmp_path / "whole/flows", tmp_path / "whole/calendar.parquet", {}), DAYS[110]
    names = ("panel", "shares", "industry", "master", *evening.files.FLOWS, "intraday")
    raw, theirs = _parts(whole, tmp_path, DAYS[80], DAYS[115], names), evening.fields_on(whole, day)
    for t in (80, 81, 99, 100, 101, 110):
        mine, theirs = evening.fields_on(raw, DAYS[t]), evening.fields_on(whole, DAYS[t])
        assert mine.sessions.equals(theirs.sessions) and mine.symbols.equals(theirs.symbols) and np.array_equal(mine.industry, theirs.industry) and np.array_equal(mine.universe, theirs.universe)
        assert all(np.array_equal(x, theirs.values[name], equal_nan=True) for name, x in mine.values.items())
    for name in names[4:]:                       # this one was last read at 21:59: what it would say of the evening is missing, whatever its file holds
        late = evening.fields_on(replace(raw, more={**raw.more, name: replace(raw.more[name], up_to=DAYS[109] + pd.Timedelta("21:59:00"))}), DAYS[109]).values
        there = evening.fields_on(whole, DAYS[109]).values
        other = {field for field, x in late.items() if not np.array_equal(x, there[field], equal_nan=True)}
        if name == "intraday":
            assert np.array_equal(late["twap"], there["twap"], equal_nan=True)                                       # the exchanges close at 15:00
            continue
        if name == "margin":                     # and the lenders' numbers of the session before are out at 09:00
            assert not other
            continue
        assert other == set(tables.EVENT_FIELDS[name])
        for field in other:
            assert np.isnan(late[field][:, -1]).all() and np.array_equal(late[field][:, :-1], there[field][:, :-1], equal_nan=True) and np.isfinite(late[field][:, -2]).any()


ONE_OF = {"block_trades": "blocks_20", "unusual": "unusual_days_20", "institutions": "institutions_net_20", "holders": "holders_trades_20"}


def _column(of, name: str) -> tuple:
    """A column of 20 sessions on the last of them, with the two rows of numbers from which it is made."""
    window = evening.inputs.WINDOWS[name]
    grids = {field: np.broadcast_to(x, (len(of.symbols), x.shape[1])).astype(float) for field, x in of.values.items()}
    bottom = np.ones_like(grids["amount"]) if window.bottom is None else window.bottom(grids)
    return evening.inputs.over_window(window, grids)[:, -1], window.top(grids)[:, -20:], bottom[:, -20:]


def test_a_day_that_a_source_had_not_published_is_missing_and_never_zero(tmp_path):
    """Point (2) of the second supplement: on that session alone, for every stock and whatever rows are there; the columns go by the nineteen days that were measured."""
    w = _world()
    w["panel"] = w["panel"].assign(ca_basis="")
    w["flows"]["holders"] = _entered(w["flows"]["holders"])
    _write(tmp_path / "whole", w)
    master = tmp_path / "whole/u0/security_master.parquet"
    pd.read_parquet(master).assign(delisting_date=pd.NaT).to_parquet(master)
    whole, day, lost = tables.Raw(tmp_path / "whole", tmp_path / "whole/flows", tmp_path / "whole/calendar.parquet", {}), DAYS[110], DAYS[100]
    raw, more = hybrid_cut.cut(whole, tmp_path, DAYS[80], DAYS[115], ("panel", "shares", "industry", "master", *evening.files.FLOWS, "intraday"))
    raw, there, at = replace(raw, more=tables.read_more(more)), evening.fields_on(whole, day), -11
    for name, own in tables.EVENT_FIELDS.items():
        cut = replace(raw, more={**raw.more, name: replace(raw.more[name], missing=(lost,))})
        found = evening.fields_on(cut, day)
        assert cut.missing_days(day) == [(name, lost)] and cut.behind(day) == {} and found.sessions[at] == lost
        for field, x in found.values.items():
            theirs = there.values[field].copy()
            if field in own:
                assert np.isfinite(theirs[:, at]).any()
                theirs[:, at] = np.nan
            np.testing.assert_array_equal(x, theirs)
        for table, column in ONE_OF.items():
            (now, *_), (before, top, bottom) = _column(found, column), _column(there, column)
            if table != name:
                np.testing.assert_array_equal(now, before)
                continue
            top, bottom = (np.delete(x, 20 + at, axis=1) for x in (top, bottom))
            both = np.isfinite(top) & np.isfinite(bottom)
            enough = (both.sum(1) >= 15) & (np.where(both, bottom, 0).sum(1) > 0)
            np.testing.assert_allclose(now[enough], np.where(both, top, 0).sum(1)[enough] / np.where(both, bottom, 0).sum(1)[enough], rtol=1e-9)
            assert enough.any() and np.isnan(now[~enough]).all()


def _entered(holders: pd.DataFrame) -> pd.DataFrame:
    """Each row entered by the vendor at 20:00 of the day of its notice."""
    return holders.assign(vendor_entry=holders["notice_date"] + pd.Timedelta(hours=20), retrieved_at="2026-12-24T08:08:14+00:00")


def test_a_trade_of_a_large_shareholder_counts_from_the_evening_on_which_the_vendor_had_it(tmp_path):
    """Rule (10): a run at 08:00 of the next morning sees what one at 22:05 saw; the next evening has the late row, on the day of its notice. A row without an hour of entry: when we read it, in China."""
    day, after = DAYS[85], DAYS[86]
    rows = pd.DataFrame({"symbol": ["a", "b", "c", "d"], "notice_date": day, "available_at": day + pd.Timedelta(hours=21), "vendor_entry": [day + pd.Timedelta(hours=22), day + pd.Timedelta("22:00:01"), pd.NaT, pd.NaT],
                         "retrieved_at": ["2031-01-01T00:00:00+00:00"] * 2 + [f"{day.date()}T14:00:00+00:00", f"{day.date()}T14:00:01+00:00"]})
    _put(tmp_path, {"more.parquet": rows, tables.TABLES["holders"].file: rows.iloc[:0], "calendar.parquet": pd.DataFrame({"trade_date": DAYS, "is_open": True})})
    raw = tables.Raw(tmp_path, tmp_path / "flows", tmp_path / "calendar.parquet", {}, {"holders": tables.Later({tmp_path / "more.parquet": ""}, after + pd.Timedelta(hours=8))}, CUT)
    assert raw.known("holders", day)["symbol"].tolist() == ["a", "c"] and raw.known("holders", day, ["symbol"]).columns.tolist() == ["symbol"]
    assert raw.known("holders", after)["symbol"].tolist() == ["a", "b", "c", "d"]
    assert replace(raw, entered=after + pd.Timedelta(hours=22)).known("holders", day)["symbol"].tolist() == ["a", "b", "c", "d"]
    early = replace(raw, more={"holders": replace(raw.more["holders"], up_to=day + pd.Timedelta("21:59:59"))})
    assert early.known("holders", day).empty                                                                         # not read completely is not read


def test_the_measures_of_two_parts_are_those_of_the_whole(tmp_path, monkeypatch):
    w = measures._world()
    w["listed"] = pd.concat([w["listed"], pd.Series({"688999.SH": pd.Timestamp("2016-06-01")})])
    folder = measures.files.__wrapped__(tmp_path, w, monkeypatch).data
    monkeypatch.setattr(program, "WORKERS", 1)
    _put(folder, {"u0/security_master.parquet": pd.read_parquet(folder / "u0/security_master.parquet").assign(delisting_date=pd.NaT)})
    whole = tables.Raw(folder, folder, folder / program.published.CALENDAR, {})
    end, day = pd.Timestamp("2016-02-26"), pd.Timestamp("2016-10-20")
    raw = _parts(whole, tmp_path / "cut", end, pd.Timestamp("2016-10-31"), ("panel", "shares", "industry", "master", "dividends"))
    assert hybrid_cut.same(program.published_part(raw, day), program.published_part(whole, day))
    with pytest.raises(ValueError, match="another dividend than the table has"):
        program.published_part(replace(raw, more={name: one for name, one in raw.more.items() if name != "dividends"}), day)


def test_the_company_figures_of_two_parts_are_those_of_the_whole(tmp_path, monkeypatch):
    reports, readings, panel, shares, member, listed = companies._world()
    readings, rests = readings.assign(announcementId=np.arange(len(readings)).astype(str)), []
    for n in (readings.index[readings["available_at"] > "2019-05-01"][:3]):          # three figures of which the first reading took a part
        rests.append({"announcementId": str(n), "field": "total_assets", "printed": 1.0, "value": 12345.0 + n, "available_at": readings.loc[n, "available_at"], "quality_status": "OK"})
        readings.loc[n, "total_assets"] = 1.0
    early, rests = panel["trade_date"] < "2016-01-01", pd.DataFrame(rests)
    member.loc[member["symbol"].eq("600009.SH"), "end_date"] = pd.Timestamp("2019-05-05")
    member = pd.concat([member, member[member["symbol"].eq("600009.SH")].assign(industry="SW2014:C", start_date=pd.Timestamp("2019-05-06"), end_date=pd.NaT, available_at=pd.Timestamp("2019-05-06"))], ignore_index=True)
    more = companies._splits(panel).iloc[[0]].assign(symbol="600010.SH", trade_date=companies.SESSIONS[companies.SESSIONS.searchsorted(pd.Timestamp("2019-05-15"))])
    at = panel["symbol"].eq("600010.SH") & panel["trade_date"].eq(more["trade_date"].iloc[0])
    panel.loc[at, ["ca_share_ratio", "ca_basis"]] = [1.0, "corporate_action"]
    listed = pd.concat([listed, pd.Series({"688999.SH": pd.Timestamp("2019-05-20")})])
    shares = pd.concat([shares, shares.tail(1).assign(effective_date=pd.Timestamp("2019-05-22"), notice_date=pd.Timestamp("2019-05-22"), available_at=pd.Timestamp("2019-05-22"), total_shares=5e8)], ignore_index=True)
    reports, readings, rests = (x.assign(ann_date=pd.to_datetime(x["available_at"]).dt.normalize() - pd.Timedelta(days=1)) for x in (reports, readings, rests))
    folder = _put(tmp_path / "whole", {F.PANELS["2012-01-04"]: panel[early].drop(columns="buy_excluded"), F.PANELS["2016-01-04"]: panel[~early], "u0/pit/share_capital/share_capital.parquet": shares, "u0/pit/industry_sw/industry_sw.parquet": member,
                                       "u0/security_master.parquet": listed.rename("listing_date").rename_axis("symbol").reset_index().assign(delisting_date=pd.NaT),
                                       tables.TABLES["reports"].file: reports, tables.TABLES["readings"].file: readings, tables.TABLES["rests"].file: rests,
                                       "calendar.parquet": pd.DataFrame({"trade_date": companies.CALENDAR, "is_open": True})})

    def accounts(data):                          # as the registered loader: up to its last day, and each reading with what was found later
        on = [("available_at", "<=", program.company.LAST_DAY)]
        frames = {name: pd.read_parquet(data / tables.TABLES[name].file, filters=on) for name in ("reports", "readings")}
        frames["readings"] = program.company.with_rests(frames["readings"], pd.read_parquet(data / tables.TABLES["rests"].file))
        return {**frames, "shares": shares.iloc[:0], "splits": None, "per_share_from": program.ci.SPLITS_KNOWN}

    monkeypatch.setattr(program.company, "accounts", accounts)
    whole = tables.Raw(folder, folder, folder / "calendar.parquet", {})
    end, day, names = pd.Timestamp("2019-04-30"), pd.Timestamp("2019-09-30"), ("panel", "shares", "industry", "master", "reports", "readings", "rests")
    raw = _parts(whole, tmp_path, end, pd.Timestamp("2019-10-31"), names)
    theirs = program.company_part(whole, day)
    assert hybrid_cut.same(program.company_part(raw, day), theirs)
    for name in ("reports", "readings", "rests", "shares", "industry"):
        assert not hybrid_cut.same(program.company_part(replace(raw, more={n: one for n, one in raw.more.items() if n != name}), day), theirs), name


def test_the_library_of_two_parts_is_that_of_the_whole(ready, tmp_path, monkeypatch):  # noqa: F811
    day, end = pd.Timestamp("2025-03-31"), pd.Timestamp("2025-01-27")
    folder = tmp_path / "whole"
    program.shutil.copytree(ready / "u0", folder / "u0")
    names = program.cuts.gold.INPUT_FILES
    factors = pd.read_parquet(folder / "u0" / names["adjust_factors"])
    step = factors.iloc[[0]].assign(symbol="600002.SH", effective_date=pd.Timestamp("2025-03-03"), hfq_factor=4.0, available_at="2025-03-03")
    master = pd.read_parquet(folder / "u0" / names["security_master"])
    gone = master["symbol"].eq("600003.SH")
    master.loc[gone, "delisting_date"] = pd.Timestamp("2025-03-10")
    _put(folder / "u0", {names["adjust_factors"]: pd.concat([factors, step], ignore_index=True), names["security_master"]: master})
    whole = tables.Raw(folder, folder, folder, {})
    raw = _parts(whole, tmp_path, end, pd.Timestamp("2025-04-30"), tuple(program.OF_THE_LIBRARY.values()))
    for name, file in names.items():
        if name not in program.cuts.CUT_FILES and (folder / "u0" / file).exists():
            (raw.data / "u0" / file).parent.mkdir(parents=True, exist_ok=True)
            (raw.data / "u0" / file).symlink_to(folder / "u0" / file)
    evidence = Path(names["st_evidence_sse"]).with_name("st_evidence_sse.manifest.json")
    (raw.data / "u0" / evidence).symlink_to(folder / "u0" / evidence)
    found = []
    for n, of in enumerate((raw, whole, replace(raw, more={name: one for name, one in raw.more.items() if name != "adjust_factors"}))):
        (tmp_path / f"work{n}").mkdir()
        with monkeypatch.context() as patch:
            seen = []
            patch.setattr(program.cuts, "scoring_panel", lambda u0, path, was=program.cuts.scoring_panel: (seen.append(pd.read_parquet(u0 / names["security_master"]).sort_values("symbol", ignore_index=True)), was(u0, path)))
            found.append((program.library_part(of, day, tmp_path / f"work{n}"), seen[0]))
    assert hybrid_cut.same(found[0][0], found[1][0]) and not hybrid_cut.same(found[2][0], found[1][0])
    pd.testing.assert_frame_equal(found[0][1], found[1][1])                                                     # the master as the builder reads it, with the stock that was delisted meanwhile


def test_the_shareholder_counts_go_on_too(tmp_path):
    day = pd.Timestamp("2025-06-13")
    counts = pd.DataFrame({name: pd.Series(dtype=object) for name in evening.files.HOLDERS})
    rows = pd.DataFrame({"symbol": "a", "report_period": pd.to_datetime(["2024-12-31", "2025-03-31", "2025-06-30"]), "available_at": pd.to_datetime(["2025-04-01", "2025-05-06", "2025-08-01"]), "ann_date": pd.to_datetime(["2025-03-31", "2025-05-05", "2025-07-31"]), "holders": [1, 2, 3], "quality_status": "OK"}).reindex(columns=list(counts))
    _put(tmp_path, {"u0/security_master.parquet": pd.DataFrame({"symbol": ["a", "b", "c"], "listing_date": pd.to_datetime(["2000-01-04", "2025-06-13", "2025-06-16"])}), tables.TABLES["holder_counts"].file: rows[:1], "second.parquet": rows[1:]})
    raw = tables.Raw(tmp_path, tmp_path, tmp_path, {}, {"holder_counts": tables.Later({tmp_path / "second.parquet": ""}, day + pd.Timedelta(hours=22))}, pd.Timestamp("2025-04-30"))
    whole = evening.inputs.Sources(raw.listed, holders=rows)                                                    # the registered loader has read more than counts here
    found = evening.sources_on(raw, whole, day)
    assert found.holders["holders"].tolist() == [1, 2] and list(found.listed.index) == ["a", "b"]
    assert evening.sources_on(raw, whole, pd.Timestamp("2025-04-30")).holders["holders"].tolist() == [1]
    with pytest.raises(evening.Refused, match="do not go on"):
        evening.sources_on(raw, replace(whole, notices=rows), day)


def test_the_cut_never_writes_into_the_tables_it_cuts(tmp_path):
    """A table that is also named as one to be linked: its link is refused and the file stays as it was."""
    folder = _put(tmp_path / "whole", {tables.TABLES["shares"].file: pd.DataFrame({"symbol": ["a", "a"], "effective_date": DAYS[[1, 9]], "available_at": DAYS[[1, 9]]})})
    path = folder / tables.TABLES["shares"].file
    was, whole = hash_file(path), tables.Raw(folder, folder, folder, {})
    with pytest.raises(FileExistsError):
        hybrid_cut.cut(whole, tmp_path / "out", DAYS[5], DAYS[9], ("shares",), beside=(tables.TABLES["shares"].file,))
    (tmp_path / "linked").mkdir()
    (tmp_path / "linked/first").symlink_to(folder)
    with pytest.raises(FileExistsError):
        hybrid_cut.cut(whole, tmp_path / "linked", DAYS[5], DAYS[9], ("shares",))
    assert hash_file(path) == was


# -- is everything there ----------------------------------------------------------------------------------------

CUT, LAST = DAYS[80], DAYS[90]


def miniature(folder: Path, days: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> tuple[tables.Raw, dict]:
    """Every table in miniature, with rows before the cut, the eleventh of 25 sessions, and after it up to the twenty-first. One stock is delisted on the fifteenth and one listed on the sixteenth."""
    long_ago = days[0] - pd.Timedelta(days=200)
    grid = pd.MultiIndex.from_product([NAMES, days], names=["symbol", "trade_date"]).to_frame(index=False)
    events = pd.DataFrame({"symbol": NAMES[0], "trade_date": days, "available_at": days + pd.Timedelta(hours=21)})
    dated = pd.DataFrame({"symbol": NAMES[0], "available_at": days, "x": 1.0})
    grid = pd.concat([grid, pd.DataFrame({"symbol": "688999.SH", "trade_date": days[days >= days[15]]})], ignore_index=True)           # listed after the cut
    frames = {"panel": grid.assign(volume=100.0, adjust_factor=1.0, ca_basis="", ca_share_ratio=0.0, buy_excluded=False, available_at=grid["trade_date"] + pd.Timedelta(hours=15)), "bars": grid.assign(close=1.0, quality_status="OK", amount=1.0, available_at=grid["trade_date"].astype(str)),
              "adjust_factors": pd.concat([dated.assign(effective_date=days), pd.DataFrame({"symbol": NAMES[1:], "x": 1.0, "effective_date": days[0], "available_at": days[0]})], ignore_index=True).assign(hfq_factor=1.0, available_at=lambda f: f["effective_date"].astype(str)), "measured_turnover": events.assign(amount=1.0),
              "master": pd.DataFrame({"symbol": [*NAMES, "688999.SH"], "listing_date": [long_ago] * 6 + [days[15]], "delisting_date": [days[14]] + [pd.NaT] * 6, "available_at": [long_ago] * 6 + [days[15]]}),
              "shares": dated.assign(effective_date=days), "industry": dated.assign(industry="SW2021:银行", start_date=days, end_date=pd.NaT), "dividends": dated.assign(ex_date=days, available_at=(days - pd.Timedelta(days=3)).astype(str)),
              "reports": dated.assign(report_period=days, ann_date=days), "readings": dated.assign(report_period=days, ann_date=days), "rests": dated.assign(ann_date=days, announcementId=days.astype(str), field="revenue"),
              "margin": events, "block_trades": events.assign(rank_of_day=1.0), "unusual": pd.concat([events, events.assign(symbol="600004.SH")], ignore_index=True).assign(reason_code="1"), "institutions": events.assign(reason="1"),
              "holders": events.rename(columns={"trade_date": "notice_date"}).assign(first_trade=pd.NaT, last_trade=pd.NaT, holder="h", direction="增持", shares=1.0).pipe(_entered), "intraday": grid.assign(twap=1.0, available_at=grid["trade_date"] + pd.Timedelta(hours=21)),
              "holder_counts": dated.assign(report_period=days, ann_date=days)}
    assert set(frames) == set(tables.TABLES)
    _put(folder, {tables.TABLES[name].file: frame for name, frame in frames.items()} | {"calendar.parquet": pd.DataFrame({"trade_date": calendar, "is_open": True})})
    return hybrid_cut.cut(tables.Raw(folder, folder / "flows", folder / "calendar.parquet", {}), folder.parent, days[10], days[20])


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    return miniature(tmp_path_factory.mktemp("complete") / "whole", DAYS[70:95], pd.bdate_range("2019-01-01", "2020-12-31"))


def _asked(complete, change=None, day=LAST, **other) -> tables.Raw:
    raw, more = complete
    more = json.loads(json.dumps(more))
    if change:
        change(more)
    raw = replace(raw, more=tables.read_more(more), **other)
    tables.check(raw, day)
    return raw


def test_a_day_is_made_when_every_table_goes_on_to_it(complete):
    raw = _asked(complete)
    assert raw.behind(LAST) == {} and set(tables.hashes(raw, ("panel", "bars"), LAST)) == {f"later {name}, {path}" for name in ("panel", "bars") for path in raw.rest(name)}
    assert tables.hashes(raw, ("panel",), CUT) == {} and _asked(complete, day=CUT).later("panel", CUT) == []
    _asked(complete, lambda more: more["shares"].update(files=[]))                                               # a source that was asked and had nothing new


#: tables that must go on with rows: of every session, or of an exchange that always has some; the ex-days are always one file. All others may have nothing new, and that is the normal evening of some
NEVER_EMPTY = sorted({name for name, table in tables.TABLES.items() if table.sessions} | {*tables.ALWAYS, tables.EX_DAYS})
MAY_BE_EMPTY = sorted({*tables.TABLES} - {*NEVER_EMPTY})


def _nothing_new(tmp_path, names, how: str):
    """No file at all, or one without a row, for some tables."""
    def change(more):
        for name in names:
            files = []
            if how == "no row":
                path = tmp_path / f"{name}_without_rows.parquet"
                pq.write_table(pq.read_table(more[name]["files"][0]["path"]).slice(0, 0), path)
                files = [{"path": str(path), "sha256": hash_file(path)}]
            more[name]["files"] = files
    return change


@pytest.mark.parametrize("how", ["no file", "no row"])
@pytest.mark.parametrize("names", [*([name] for name in MAY_BE_EMPTY), MAY_BE_EMPTY], ids=lambda names: names[0] if len(names) == 1 else "all")
def test_a_table_with_nothing_new_is_read_like_any_other(complete, tmp_path, names, how):
    """Every bar here has an amount, so no turnover is measured elsewhere: a whole evening came to grief on that alone."""
    assert {"measured_turnover", "shares", "industry", "master", "adjust_factors", "dividends", "reports", "readings", "rests", "holders", "holder_counts"} <= {*MAY_BE_EMPTY}
    empty, rest = _nothing_new(tmp_path, names, how), _with(tmp_path, "panel", lambda f: f[f["symbol"] != "688999.SH"], complete)      # without a later master nobody has been listed since
    raw = _asked(complete, lambda more: (empty(more), "master" in names and rest(more)))
    for name in names:
        assert raw.later(name, LAST) == []
        if name in (*hybrid_sources.FLOWS, "intraday", "shares", "dividends"):                      # what the program reads by ``known``
            assert len(raw.known(name, LAST)) == len(raw.known(name, CUT))
    assert len(raw.lacking(raw.sessions[raw.sessions <= LAST][-6:])[1]) == 6 and len(raw.membership) and len(raw.listed) and raw.ex_days(LAST) is not None and raw.behind(LAST) == {}
    tables.hashes(raw, tuple(tables.TABLES), LAST)


@pytest.mark.parametrize("how", ["no file", "no row"])
@pytest.mark.parametrize("name", NEVER_EMPTY)
def test_a_table_that_always_has_something_new_is_refused_without_it(complete, tmp_path, name, how):
    if (name, how) == (tables.EX_DAYS, "no row"):                # no ex-day since the study: the panel has no step either
        _asked(complete, _nothing_new(tmp_path, [name], how))
        return
    with pytest.raises(tables.Refused, match=f"{name}"):
        _asked(complete, _nothing_new(tmp_path, [name], how))


@pytest.mark.parametrize("name", [*tables.TABLES, tables.EX_DAYS])
def test_a_table_that_is_left_out_is_named(complete, name):
    with pytest.raises(tables.Refused, match=f"nobody names what goes on with: {name}$"):
        _asked(complete, lambda more: more.pop(name))


def _at(name, moment):
    return lambda more: more[name].update({"fetched up to": hybrid_cut.at(moment)})


#: rule (5): from which time on a fetch answers for the evening of ``LAST``
HOURS = {"evening": "22:00:00", "close": "15:30:00", "margin": "09:00:00"}


@pytest.mark.parametrize("name", [*tables.TABLES, tables.EX_DAYS])
def test_a_table_that_was_fetched_too_early_stops_the_day_or_is_told(complete, name):
    """One second decides, and the day before counts: what is then missing is told for the sources that may be behind, and every other table stops the evening."""
    table = tables.TABLES.get(name)
    read = table.read if table else "evening"
    assert _asked(complete, _at(name, LAST + pd.Timedelta(hours=33))).behind(LAST) == {}                                # a fetch of the next morning
    if read == "monthly":
        last = LAST - pd.Timedelta(days=300)
        raw = _asked(complete, _at(name, last + pd.Timedelta(hours=10)))
        assert raw.behind(LAST) == {} and raw.read_whole(LAST)[name] == last and set(raw.read_whole(LAST)) == {"shares", "industry", "margin"} and raw.read_whole(CUT) == {}
        return
    enough = LAST + pd.Timedelta(HOURS[read])
    early = _at(name, enough - pd.Timedelta(seconds=1))
    assert _asked(complete, _at(name, enough)).behind(LAST) == {}
    if table and table.late:
        raw = _asked(complete, early)
        assert raw.behind(LAST) == {name: DAYS[88] if read == "margin" else LAST - pd.Timedelta(days=1)} and raw.behind(CUT) == {}
    else:
        with pytest.raises(tables.Incomplete, match=f"{name}: (fetched only up to|made from what was there at) {(enough - pd.Timedelta(seconds=1))}"):
            _asked(complete, early)
    if table and table.sessions:                 # the rows are looked at too, and not the note alone
        with pytest.raises(tables.Incomplete, match=f"{name}: no row of 1 sessions, the last of them {DAYS[91].date()}"):
            _asked(complete, _at(name, DAYS[91] + pd.Timedelta(hours=22)), day=DAYS[91])


def _with(tmp_path, name, change, complete):
    """Another later file of a table, with its own sha256."""
    path = tmp_path / f"{name}.parquet"
    change(pd.read_parquet(complete[1][name]["files"][0]["path"])).to_parquet(path, index=False)
    return lambda more: more[name].update(files=[{"path": str(path), "sha256": hash_file(path)}])


def _but(name: str, day) -> object:
    return lambda f: f[~((f["trade_date"] == day) & (f["symbol"] == name))]


def _stepped(f, symbol, day, times, reason=None):
    after = f["symbol"].eq(symbol) & (f["trade_date"] >= day)
    f = f.assign(adjust_factor=f["adjust_factor"].where(~after, f["adjust_factor"] * times))
    return f if reason is None else f.assign(ca_basis=f["ca_basis"].where(~(after & (f["trade_date"] == day)), reason))


@pytest.mark.parametrize(("name", "change", "why"), [
    ("panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 2.0), "panel: the adjustment factor of 1 stocks moves without a reason"),
    ("panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 1.01), "panel: the adjustment factor of 1 stocks moves without a reason"),
    ("panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 2.0, "corporate_action"), "adjust_factors: 1 steps are not those of the panel"),
    ("adjust_factors", lambda f: f.assign(hfq_factor=f["hfq_factor"] * 7), "adjust_factors: 1 steps are not those of the panel"),
    ("unusual", lambda f: f[f["symbol"].str.endswith(".SZ") | (f["trade_date"] != DAYS[88])], "unusual: no row of SH on 1 sessions that are not named as missing, the last of them"),
    ("unusual", lambda f: f[f["symbol"].str.endswith(".SH")], "unusual: no row of SZ on 10 sessions.*after the fifth session still says the same.*through both reviews"), ("block_trades", lambda f: f.assign(symbol="600004.SH"), "block_trades: no row of SZ on 10 sessions"),
    ("institutions", lambda f: f[f["trade_date"] != LAST], "institutions: no row of SZ on 1 sessions"),
    ("dividends", lambda f: pd.concat([f, f.tail(1)]), "dividends: 1 rows stand twice")])
def test_tables_that_hold_less_than_they_say_are_refused(complete, tmp_path, name, change, why):
    """Cases of the review: each was taken before. Who lacks a bar is counted in ``Raw.states``."""
    with pytest.raises(tables.Incomplete, match=why):
        _asked(complete, _with(tmp_path, name, change, complete))


def test_what_is_known_to_be_missing_is_not_refused(complete, tmp_path):
    for name, change, note in (("unusual", lambda f: f[f["trade_date"] != DAYS[88]], {"missing sessions": [str(DAYS[88].date())]}), ("unusual", lambda f: f[f["trade_date"] < DAYS[88]], {"fetched up to": hybrid_cut.at(DAYS[87] + pd.Timedelta(hours=22))})):
        put = _with(tmp_path, name, change, complete)
        _asked(complete, lambda more: (put(more), more[name].update(note)))


def test_a_step_that_stands_in_both_tables_goes_on(complete, tmp_path):
    """With its reason in the panel. That of a halt shows on the next row; and two dividends of one day are two."""
    panel = _with(tmp_path, "panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 1.25, "corporate_action"), complete)
    rows = lambda f: pd.concat([f, f.tail(1).assign(symbol=NAMES[1], effective_date=DAYS[86], available_at=str(DAYS[86].date()), hfq_factor=1.25)])  # noqa: E731
    factors, twice = _with(tmp_path, "adjust_factors", rows, complete), _with(tmp_path, "dividends", lambda f: pd.concat([f, f.tail(1).assign(x=2.0)]), complete)
    raw = _asked(complete, lambda more: (panel(more), factors(more), twice(more)))
    assert tables.steps(raw, LAST)[["symbol", "trade_date", "step", "ca_basis"]].values.tolist() == [[NAMES[1], DAYS[86], 1.25, "corporate_action"]] and tables.steps(raw, DAYS[85]).empty


@pytest.mark.parametrize("first", [1.25, 1.0])
def test_before_its_first_row_in_the_table_of_factors_a_stock_has_the_factor_one(complete, tmp_path, first):
    """A stock without a page at the vendor is not in the registered table; the first row that it gets is the step itself, and it must be that of the panel."""
    raw, _ = complete
    alone = tmp_path / "data"
    shutil.copytree(raw.data, alone)
    path = alone / tables.TABLES["adjust_factors"].file
    old = pq.read_table(path)
    pq.write_table(old.filter(pa.compute.not_equal(old["symbol"], NAMES[1])), path)
    panel = _with(tmp_path, "panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 1.25, "corporate_action"), complete)
    factors = _with(tmp_path, "adjust_factors", lambda f: pd.concat([f, f.tail(1).assign(symbol=NAMES[1], effective_date=DAYS[86], available_at=str(DAYS[86].date()), hfq_factor=first)]), complete)
    with nullcontext() if first == 1.25 else pytest.raises(tables.Incomplete, match=rf"adjust_factors: 1 steps are not those of the panel, \['{NAMES[1]}"):
        _asked(complete, lambda more: (panel(more), factors(more)), data=alone)


@pytest.mark.parametrize("at_the_seam", [DAYS[81], DAYS[84]])
def test_a_step_where_the_files_meet_needs_a_reason_too(complete, tmp_path, at_the_seam):
    """Also of a stock that has its first later row only some sessions after the seam."""
    def change(f):
        return _stepped(f[~(f["symbol"].eq(NAMES[1]) & (f["trade_date"] < at_the_seam))], NAMES[1], at_the_seam, 1.05)

    with pytest.raises(tables.Incomplete, match="moves without a reason"):
        _asked(complete, _with(tmp_path, "panel", change, complete))
    raw = replace(complete[0], more=tables.read_more(json.loads(json.dumps(complete[1]))), decision=AGREED)
    path = tmp_path / "panel.parquet"
    found = tables._factors(replace(raw, more={**raw.more, "panel": replace(raw.more["panel"], files={path: hash_file(path)})}), LAST)
    assert len(found) == 2 and f"{NAMES[1]} ({at_the_seam.date()})" in found[0]


def test_who_lacks_a_bar_is_counted_from_the_pool_and_not_from_the_session_before(complete, tmp_path):
    """Point (6): a stock whose bars end two sessions before the evening was not counted. The master's 1970 is no listing day."""
    raw = _asked(complete)
    gone = lambda f: f[~(f["symbol"].eq(NAMES[2]) & (f["trade_date"] >= DAYS[89]))]  # noqa: E731
    path = tmp_path / "panel.parquet"
    gone(pd.read_parquet(raw.rest("panel")[0])).to_parquet(path, index=False)
    short = replace(raw, more={**raw.more, "panel": replace(raw.more["panel"], files={path: hash_file(path)})})
    found = short.states(LAST)
    assert found["of the day"]["bar"] == [NAMES[2]] and found["before"] == [[NAMES[2], "bar", *[str(DAYS[89].date())] * 2]] and found["by session"] == {str(DAYS[89].date()): [1, 6]}
    assert not any(raw.states(LAST)["of the day"].values()) and not raw.states(LAST)["before"]
    lost, should = raw.lacking(raw.sessions[raw.sessions.slice_indexer(DAYS[83], DAYS[86])])
    assert not lost.any(axis=None) and should.tolist() == [6, 5, 6, 6]                       # one delisted on 84, one listed on 85
    master = pd.read_parquet(raw.path("master"))
    later = pd.read_parquet(raw.rest("master")[0])
    folder = tmp_path / "first"
    (folder / "u0").mkdir(parents=True)
    pd.concat([master, master.iloc[[0]].assign(symbol="001232.SZ", listing_date=pd.Timestamp("1970-01-01")), master.iloc[[0]].assign(symbol="301677.SZ", listing_date=pd.Timestamp("1970-01-01"))]).to_parquet(folder / "u0/security_master.parquet")
    pd.concat([later, later.iloc[[0]].assign(symbol="001232.SZ", listing_date=DAYS[88], delisting_date=pd.NaT)]).to_parquet(tmp_path / "master.parquet")
    placeholders = replace(raw, data=folder, more={**raw.more, "master": replace(raw.more["master"], files={tmp_path / "master.parquet": ""})})
    assert "301677.SZ" not in placeholders.pool.index and placeholders.listed["001232.SZ"] == DAYS[88] == placeholders.pool.loc["001232.SZ", "listing_date"]


def _of(name, *days, **other):
    """A change of the panel: the rows of a stock on some sessions say something else."""
    return lambda f: f.assign(**{c: f[c].mask(f["symbol"].eq(name) & f["trade_date"].isin(list(days)), x) for c, x in other.items()})


NO_WORD = {"st_status": "UNKNOWN", "is_st": False, "buy_excluded": True, "buy_excluded_reason": "st_unknown"}
SAID = {"st_status": "TRUE", "is_st": True}


@pytest.mark.parametrize(("name", "change", "what"), [
    ("panel", lambda f: f.assign(st_status=f["st_status"].where(f["symbol"] != NAMES[1], "ST")), "panel: 10 rows with another st_status than TRUE, FALSE, UNKNOWN, as 'ST'"),
    ("panel", lambda f: f.assign(limit_up_status=f["limit_up_status"].where(f["trade_date"] != LAST, None)), "another limit_up_status than .*, as None"),
    ("panel", lambda f: f.assign(buy_excluded_reason=f["buy_excluded_reason"].where(f["trade_date"] != LAST, "new_listing")), "another buy_excluded_reason than none, st_unknown.*as 'new_listing'"),
    ("bars", lambda f: f.assign(quality_status=f["quality_status"].where(f["trade_date"] != LAST, "GOOD")), "bars: 7 rows with another quality_status than OK"),
    ("panel", lambda f: f.assign(st_status=f["st_status"].where(f["symbol"] != NAMES[1], "TRUE")), "10 rows in which st_status is TRUE and is_st is not, as " + NAMES[1]),
    ("panel", lambda f: f.assign(is_limit_up=f["is_limit_up"] | f["symbol"].eq(NAMES[1])), "limit_up_status is FALSE and is_limit_up is set"),
    ("panel", lambda f: f.assign(st_status=f["st_status"].where(f["symbol"] != NAMES[1], "UNKNOWN")), "st_status is UNKNOWN and the stock may be bought"),
    ("panel", lambda f: f.assign(suspension_status=f["suspension_status"].where(f["symbol"] != NAMES[1], "TRUE")), "suspension_status is TRUE and is_suspended is not"),
    ("panel", lambda f: f.assign(volume=f["volume"].where(f["trade_date"] != LAST, f["volume"] / 100)), f"panel: volume seems to have another unit, on {LAST.date()} its median is 0.01 times"),
    ("bars", lambda f: f.assign(amount=f["amount"] * 1000), "bars: amount seems to have another unit, .* 1e\\+03 times"),
    ("panel", lambda f: f.assign(is_suspended=f["is_suspended"] | f["symbol"].eq(NAMES[1])), None), ("bars", lambda f: f.assign(amount=f["amount"] * 15), None)])
def test_what_nobody_has_looked_at_is_refused(complete, tmp_path, monkeypatch, name, change, what):
    """Point (11) of the fourth supplement. A day without a trade is marked as a halt and its status is FALSE: that is known, and so is a market in which 15 times as much is traded."""
    monkeypatch.setattr(tables, "ENOUGH", 5)
    raw = _asked(complete, _with(tmp_path, name, change, complete))
    if what is None:
        return tables.strangers(raw, LAST)
    with pytest.raises(tables.Refused, match=what) as why:
        tables.strangers(raw, LAST)
    assert why.value.code == 8


def test_a_stock_that_is_traded_without_a_listing_day_is_named(complete, tmp_path):
    raw = _asked(complete)
    assert raw.states(LAST)["without a listing day"] == []
    known = pd.read_parquet(raw.path("master")).assign(listing_date=lambda f: f["listing_date"].mask(f["symbol"].eq(NAMES[1]), pd.Timestamp("1970-01-01")))
    (tmp_path / "data/u0").mkdir(parents=True)
    for one in raw.data.rglob("*.parquet"):
        (to := tmp_path / "data" / one.relative_to(raw.data)).parent.mkdir(parents=True, exist_ok=True)
        to.symlink_to(one)
    (here := tmp_path / "data" / tables.TABLES["master"].file).unlink()
    known.to_parquet(here, index=False)
    assert replace(raw, data=tmp_path / "data").states(LAST)["without a listing day"] == [NAMES[1]]


@pytest.mark.parametrize(("name", "day", "told"), [(NAMES[1], LAST, True), ("200002.SZ", LAST, False), (None, LAST, False)])
def test_a_stock_of_the_later_panel_without_a_listing_day_stops_the_evening_at_once(complete, tmp_path, name, day, told):
    """Before any builder: one of them stopped at its dividend after half an hour. 1970 is no day, a later row may tell it, and B shares are nobody's."""
    raw = complete[0]
    (tmp_path / "data/u0").mkdir(parents=True)
    for one in raw.data.rglob("*.parquet"):
        (to := tmp_path / "data" / one.relative_to(raw.data)).parent.mkdir(parents=True, exist_ok=True)
        to.symlink_to(one)
    master, here = pd.read_parquet(raw.path("master")), tmp_path / "data" / tables.TABLES["master"].file
    here.unlink()
    master.assign(listing_date=master["listing_date"].mask(master["symbol"].eq(NAMES[1]), pd.Timestamp("1970-01-01"))).to_parquet(here, index=False)
    dated = lambda f: pd.concat([f, f.iloc[[0]].assign(symbol=NAMES[1], listing_date=DAYS[82], available_at=DAYS[82], delisting_date=pd.NaT)], ignore_index=True)  # noqa: E731
    more = _with(tmp_path, "master", dated, complete) if name != NAMES[1] else _with(tmp_path, "panel", lambda f: f[f["symbol"].ne(NAMES[1]) | f["trade_date"].le(DAYS[83])], complete)          # the last one still has a row, an early one
    other = _with(tmp_path, "panel", lambda f: pd.concat([f, f.iloc[[0]].assign(symbol="200002.SZ")], ignore_index=True), complete) if name == "200002.SZ" else lambda m: None
    with pytest.raises(tables.Incomplete, match=f"master: no day of listing of 1 stocks that the later panel has: {NAMES[1]}") if told else nullcontext():
        _asked(complete, lambda m: (more(m), other(m)), day=day, data=tmp_path / "data")


@pytest.mark.skipif(not (real := tables.Raw(Path("/home/shanhefu/QuantAgent/runtime/data"), Path("/home/shanhefu/QuantAgent/runtime/data/u0/flows/v1"), Path(), {})).path("panel").is_file(), reason="no data here")
def test_every_column_whose_words_are_asked_is_in_the_registered_tables():
    assert set(tables.WORDS) == set(tables.TABLES)
    for name, columns in tables.WORDS.items():
        schema = pq.read_schema(real.path(name))
        assert set(columns) <= set(schema.names), name


@pytest.mark.parametrize(("name", "change", "what"), [
    ("panel", _but(NAMES[1], DAYS[85]), "bar"), ("panel", _of(NAMES[1], DAYS[85], volume=0.0, suspension_status="UNKNOWN"), "bar"), ("bars", _but(NAMES[1], DAYS[85]), "bar"), ("bars", _of(NAMES[1], DAYS[85], amount=np.nan), "bar"),
    ("panel", _of(NAMES[1], DAYS[85], **NO_WORD), None), ("panel", _of(NAMES[1], DAYS[85], limit_down_status="UNKNOWN"), "price limit"), ("panel", _of(NAMES[1], DAYS[85], volume=0.0, suspension_status="TRUE"), None)])
def test_who_lacks_a_bar_or_a_state_is_counted_on_every_session_since_the_study(complete, tmp_path, name, change, what):
    """Point (2) of the fourth supplement: no row, no trade without a record of a halt, a trade without its raw bar or its turnover, a state that nobody told. A halt that is told is nothing missing, nor a state that is filled. The program goes on with all of them; the rules decide."""
    found = _asked(complete, _with(tmp_path, name, change, complete)).states(LAST)
    assert found["before"] == ([[NAMES[1], what, *[str(DAYS[85].date())] * 2]] if what else []) and found["by session"] == ({str(DAYS[85].date()): [1, 6]} if what else {})
    assert found["of the day"] == {"bar": [], "risk warning": [], "price limit": [], "industry": [], "shares": []}


def test_a_stock_that_lacks_two_things_counts_once(complete, tmp_path):
    change = _of(NAMES[1], LAST, volume=0.0, suspension_status="UNKNOWN", limit_up_status="UNKNOWN", **NO_WORD)
    raw = _asked(complete, _with(tmp_path, "panel", lambda f: _of(NAMES[2], LAST, **NO_WORD)(change(f)), complete))
    assert raw.states(LAST)["of the day"] == {"bar": [NAMES[1]], "risk warning": [NAMES[2]], "price limit": [], "industry": [], "shares": []}


def test_who_lacks_what_the_source_has_is_counted_with_the_others_and_once(complete, tmp_path):
    """Fifth supplement, (8). It is about the evening's own session; a stock that is not listed, or that no master knows, is nobody's loss."""
    raw = _asked(complete, _with(tmp_path, "panel", _of(NAMES[1], LAST, volume=0.0, suspension_status="UNKNOWN"), complete))
    found = raw.states(LAST, {"industry": [NAMES[1], NAMES[2], "600123.SH"], "shares": [NAMES[2], NAMES[3], NAMES[0]]})                    # NAMES[0] was delisted before
    assert found["of the day"] == {"bar": [NAMES[1]], "risk warning": [], "price limit": [], "industry": [NAMES[2]], "shares": [NAMES[3]]} and not found["before"] and not found["by session"]


LACKS = tables.LACKING


@pytest.mark.parametrize(("said", "why"), [(None, "is not the manifest of the later tables of"), ({}, "is not the manifest"), ({"day": "2027-01-06", LACKS: {"industry": [], "shares": []}}, "is not the manifest"), ({"day": str(LAST.date())}, "earlier commit"),
                                         ({"day": str(LAST.date()), LACKS: {"industry": []}}, "does not say"), ({"day": str(LAST.date()), LACKS: {"industry": [], "shares": "600001.SH"}}, "does not say"),
                                         ({"day": str(LAST.date()), LACKS: {"industry": ["600001"], "shares": []}}, "does not say")])
def test_without_word_on_who_lacks_what_the_source_has_nobody_is_scored(tmp_path, said, why):
    if said is not None:
        (tmp_path / "manifest.json").write_text(json.dumps(said))
    with pytest.raises(tables.Refused, match=why) as ended:
        tables.lacking_though(tmp_path, LAST)
    assert ended.value.code == 8


def test_the_one_that_never_had_a_number_of_shares_is_scored_without_it(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"day": str(LAST.date()), LACKS: {"industry": ["689009.SH", "600001.SH"], "shares": ["689009.SH", "600002.SH", "600002.SH"]}}))
    assert tables.lacking_though(tmp_path, LAST) == {"industry": ["600001.SH", "689009.SH"], "shares": ["600002.SH"]}


def _states_of(raw, name, first=DAYS[70], last=LAST):
    rows = raw.panel(str(first.date()), last, ["symbol", "trade_date", "is_st", "buy_excluded"]).query("symbol == @name").set_index("trade_date")
    return rows["is_st"], rows["buy_excluded"]


def _flags(raw):
    """The panel's flags as every reader gets them, one letter a session of NAMES[1]: w under risk warning, x not to be bought, and . neither."""
    st, out = _states_of(raw, NAMES[1], DAYS[80])
    return "".join("w" if a else "x" if b else "." for a, b in zip(st, out))


@pytest.mark.parametrize(("change", "flags", "filled"), [
    (lambda f: f, "...........", False), (_of(NAMES[1], *DAYS[83:86], **NO_WORD), "...........", True), (_of(NAMES[1], *DAYS[81:84], **NO_WORD), "...........", True),              # both sides say no; the one before is of the study
    (lambda f: _of(NAMES[1], *DAYS[82:91], **SAID)(f).pipe(_of(NAMES[1], DAYS[85], DAYS[86], **NO_WORD)), "..wwwwwwwww", True),                                     # both say yes
    (lambda f: _of(NAMES[1], *DAYS[87:91], **SAID)(f).pipe(_of(NAMES[1], DAYS[85], DAYS[86], **NO_WORD)), ".....xxwwww", False),                                     # they say different things
    (_of(NAMES[1], *DAYS[89:91], **NO_WORD), ".........xx", False), (_of(NAMES[1], *DAYS[88:90], **NO_WORD), "...........", True)])                                       # nothing after it; only the evening after it
def test_an_unknown_risk_warning_is_filled_when_both_sides_agree(complete, tmp_path, change, flags, filled):
    raw = _asked(complete, _with(tmp_path, "panel", change, complete))
    assert _flags(raw) == flags
    unknown, found = flags.count("x"), raw.states(LAST)
    assert len(found["of the day"]["risk warning"]) == (flags[-1] == "x") and sum(n for n, _ in found["by session"].values()) == unknown - (flags[-1] == "x")
    assert bool(found["filled"]) == filled


def test_a_reader_of_an_earlier_year_sees_what_the_evening_knows(complete, tmp_path):
    """The company figures read the panel year by year: the side after the gap may lie in the next part. And nobody sees a side that came after the evening."""
    raw = _asked(complete, _with(tmp_path, "panel", _of(NAMES[1], *DAYS[84:88], **NO_WORD), complete))
    part = lambda **day: raw.panel(str(DAYS[81].date()), DAYS[86], ["symbol", "trade_date", "buy_excluded"], **day).query("symbol == @NAMES[1]")["buy_excluded"].tolist()  # noqa: E731
    assert part(day=LAST) == [False] * 6 and part(day=DAYS[87]) == part() == [False] * 3 + [True] * 3
    assert raw.states(LAST)["filled"] == [[NAMES[1], "FALSE", str(DAYS[84].date()), str(DAYS[87].date())]] and raw.states(DAYS[87])["filled"] == []


@pytest.mark.parametrize(("last", "filled"), [(6, True), (9, True), (11, False)])
def test_the_side_before_a_gap_may_lie_far_back_in_the_study(complete, tmp_path, last, filled):
    """A stock that nobody told of on the study's last sessions: the nearest known one is behind them, and counts as long as the gap is no longer than ``FILLED``. Here the study's last eleven sessions are there."""
    raw = complete[0]
    (tmp_path / "data/u0").mkdir(parents=True)
    for one in raw.data.rglob("*.parquet"):
        (to := tmp_path / "data" / one.relative_to(raw.data)).parent.mkdir(parents=True, exist_ok=True)
        to.symlink_to(one)
    (here := tmp_path / "data" / tables.TABLES["panel"].file).unlink()
    _of(NAMES[1], *DAYS[81 - last:81], st_status="UNKNOWN")(pd.read_parquet(raw.path("panel")).assign(st_status="FALSE")).to_parquet(here, index=False)
    raw = _asked(complete, _with(tmp_path, "panel", _of(NAMES[1], *DAYS[81:85], **NO_WORD), complete), data=tmp_path / "data")
    _, out = _states_of(raw, NAMES[1], DAYS[81])
    assert out.tolist() == [not filled] * 4 + [False] * 6


@pytest.mark.parametrize(("longest", "filled"), [(4, True), (3, False)])
def test_a_gap_is_filled_up_to_a_length(complete, tmp_path, monkeypatch, longest, filled):
    """Counted in sessions of the calendar: one on which the stock has no row belongs to the gap."""
    assert tables.FILLED == 20
    monkeypatch.setattr(tables, "FILLED", longest)
    change = lambda f: _but(NAMES[1], DAYS[85])(_of(NAMES[1], *DAYS[84:88], **NO_WORD)(f))  # noqa: E731
    raw = _asked(complete, _with(tmp_path, "panel", change, complete))
    assert _flags(raw) == ("." * 10 if filled else "....xxx...")


def test_what_is_filled_stays_one_that_cannot_be_bought_for_another_reason(complete, tmp_path):
    """The panel names one reason alone: behind an unknown risk warning may stand an ex-day that is not settled."""
    given = _with(tmp_path, "panel", lambda f: _of(NAMES[1], LAST, buy_excluded=True, buy_excluded_reason="adjustment_unknown")(_of(NAMES[1], *DAYS[84:88], **NO_WORD)(f)), complete)
    raw = _asked(complete, lambda more: (given(more), more["ex_days"].update(hybrid_cut.ex_days(tmp_path / "ex.parquet", [(NAMES[1], DAYS[86], "unresolved")]))))
    assert _flags(raw) == "......xx..x"


@pytest.mark.parametrize(("warned", "told"), [(1, False), (2, True)])
def test_an_exchange_that_names_too_few_stocks_has_told_nothing(complete, tmp_path, monkeypatch, warned, told):
    """NAMES[1] and the other stocks of Shanghai: on one session fewer of them stand under risk warning than an exchange ever had."""
    monkeypatch.setattr(tables, "FEWEST_WARNED", 2)
    mine = [s for s in NAMES if s.endswith(".SH") and s != NAMES[0]][:2]
    both = lambda f: _of(mine[1], *DAYS[81:91], **SAID)(_of(mine[0], *DAYS[81:91], **SAID)(f))  # noqa: E731
    raw = _asked(complete, _with(tmp_path, "panel", lambda f: both(f) if warned == 2 else _of(mine[0], LAST, st_status="FALSE", is_st=False)(both(f)), complete))
    found = raw.states(LAST)
    there = sorted({*NAMES[1:], "688999.SH"})                                    # NAMES[0] was delisted
    shanghai = [s for s in there if s.endswith(".SH")]
    assert ["SH", str(LAST.date()), 1] not in found["few warned"] if told else ["SH", str(LAST.date()), 1] in found["few warned"]
    assert found["of the day"]["risk warning"] == [s for s in there if s.endswith(".SZ") or not told] and len(shanghai) > 2
    assert raw.panel(str(LAST.date()), LAST, ["symbol", "trade_date", "buy_excluded", "is_st"]).set_index("symbol").loc[shanghai, "buy_excluded"].all() != told


def test_a_registered_file_that_runs_on_gives_no_industry_from_after_the_study(complete, tmp_path):
    raw = _asked(complete)
    shutil.copytree(raw.data, tmp_path / "first")
    longer = replace(raw, data=tmp_path / "first")
    known = pd.read_parquet(longer.path("industry"))
    pd.concat([known, known.tail(1).assign(symbol=NAMES[1], start_date=DAYS[83], available_at=DAYS[83])], ignore_index=True).to_parquet(longer.path("industry"), index=False)
    assert NAMES[1] not in set(raw.membership["symbol"])
    pd.testing.assert_frame_equal(longer.membership, raw.membership)


def test_the_panel_goes_on_with_a_shares_alone(complete, tmp_path):
    others = _with(tmp_path, "panel", lambda f: pd.concat([f, *(f[f["symbol"].eq(NAMES[1])].assign(symbol=s) for s in ("200002.SZ", "900901.SH", "830001.BJ"))], ignore_index=True), complete)
    rows = _asked(complete, others).panel(str(DAYS[81].date()), LAST, ["symbol", "trade_date", "adjust_factor"])
    assert set(rows["symbol"]) == {*NAMES, "688999.SH"}


@pytest.mark.parametrize(("rows", "why"), [
    ([(NAMES[1], DAYS[85], "unresolved")], "the panel lets 1 stocks be bought whose ex-day is not settled"),
    ([(NAMES[1], LAST, "stand-in", 1.25)], "1 stand-ins are not in the panel with their size"), ([(NAMES[1], DAYS[82], "stand-in after the fifth session")], "1 stand-ins are not in the panel")])
def test_the_table_of_ex_days_is_held_against_the_panel(complete, tmp_path, rows, why):
    def given(more):
        more[tables.EX_DAYS].update(hybrid_cut.ex_days(tmp_path / "ex.parquet", rows))

    with pytest.raises(tables.Incomplete, match=why):
        _asked(complete, given)


@pytest.mark.parametrize(("size", "taken"), [(1.25, True), (1.26, False)])
def test_a_stand_in_must_stand_in_the_panel_with_its_size(complete, tmp_path, size, taken):
    panel = _with(tmp_path, "panel", lambda f: _stepped(f, NAMES[1], DAYS[86], 1.25, "corporate_action"), complete)
    factors = _with(tmp_path, "adjust_factors", lambda f: pd.concat([f, f.tail(1).assign(symbol=NAMES[1], effective_date=DAYS[86], available_at=str(DAYS[86].date()), hfq_factor=1.25)]), complete)
    shut = lambda f: f.assign(buy_excluded=f["symbol"].eq(NAMES[2]))  # noqa: E731
    rows = [(NAMES[1], DAYS[86], "stand-in", size), (NAMES[2], DAYS[86], "unresolved"), ("830001.BJ", DAYS[86], "unresolved")]

    def given(more):
        panel(more)
        shut(pd.read_parquet(more["panel"]["files"][0]["path"])).to_parquet(tmp_path / "shut.parquet", index=False)
        more["panel"]["files"] = [{"path": str(tmp_path / "shut.parquet"), "sha256": hash_file(tmp_path / "shut.parquet")}]
        factors(more)
        more[tables.EX_DAYS].update(hybrid_cut.ex_days(tmp_path / "ex.parquet", rows))

    if not taken:
        with pytest.raises(tables.Incomplete, match="stand-ins are not in the panel with their size"):
            _asked(complete, given)
        return
    assert _asked(complete, given).ex_days(LAST) == {"stand-in": [f"{NAMES[1]} ({DAYS[86].date()})"], "unresolved": [f"{NAMES[2]} ({DAYS[86].date()})"]}


def test_a_table_that_says_nothing_for_more_than_a_quarter_is_refused(complete, monkeypatch):
    assert tables.A_QUARTER == pd.Timedelta(days=92)
    monkeypatch.setattr(tables, "A_QUARTER", LAST - CUT - pd.Timedelta(days=1))
    _asked(complete)
    with pytest.raises(tables.Incomplete, match="shares, reports: not one row in more than"):
        _asked(complete, lambda more: [more[name].update(files=[]) for name in ("shares", "reports")])


def test_nothing_was_read_later_than_it_is(complete):
    raw = _asked(complete)
    now = max(one.up_to for one in raw.more.values())
    tables.not_from_the_future(raw.more, now)
    for other in ({"up_to": now + pd.Timedelta(seconds=1)}, {"checked": now + pd.Timedelta(seconds=1)}, {"missing": (now + pd.Timedelta(days=1),)}):
        with pytest.raises(tables.Refused, match="say that they were read later: margin"):
            tables.not_from_the_future({**raw.more, "margin": replace(raw.more["margin"], **other)}, now)


def test_dividends_that_were_not_read_completely_refuse_the_evening_in_the_words_of_the_rules(complete):
    with pytest.raises(tables.Incomplete, match="dividends: fetched only up to .*third supplement.*分红送转表到次日 09:15 仍没有取全的，不打分"):
        _asked(complete, _at("dividends", LAST + pd.Timedelta(hours=21, minutes=59)))


def test_the_missing_days_of_the_event_tables_are_counted_over_sixty_sessions(complete):
    def lacks(**days):
        return lambda more: [more[name].update({"missing sessions": [str(d.date()) for d in some]}) for name, some in days.items()]

    assert _asked(complete, lacks(unusual=[DAYS[82], LAST], holders=[DAYS[85]])).missing_days(LAST) == [("unusual", DAYS[82]), ("unusual", LAST), ("holders", DAYS[85])]
    raw = _asked(complete, lacks(unusual=[DAYS[82]]))
    sessions = raw.sessions
    assert raw.missing_days(CUT) == [] and replace(raw, more={"unusual": replace(raw.more["unusual"], up_to=pd.Timestamp("2021-01-01"))}).missing_days(sessions[sessions.get_loc(DAYS[82]) + 59]) == [("unusual", DAYS[82])]
    assert replace(raw, more={"unusual": replace(raw.more["unusual"], up_to=pd.Timestamp("2021-01-01"))}).missing_days(sessions[sessions.get_loc(DAYS[82]) + 60]) == []
    late = _asked(complete, _at("unusual", DAYS[89]))                                                                    # a table that does not answer for a day lacks it too
    assert late.missing_days(LAST) == [("unusual", DAYS[89]), ("unusual", LAST)]
    for day in (CUT, LAST + pd.Timedelta(days=(5 - LAST.dayofweek) % 7)):
        with pytest.raises(tables.Refused, match="unusual: names as missing what is no session"):
            _asked(complete, lacks(unusual=[day]))


def test_the_margin_numbers_say_when_their_seventy_days_were_checked(complete):
    raw = _asked(complete, lambda more: more["margin"].update({"checked whole": hybrid_cut.at(DAYS[82] + pd.Timedelta(hours=10))}))
    assert raw.read_whole(LAST)["margin"] == DAYS[82] and raw.behind(LAST) == {} and raw.read_whole(CUT) == {}


def test_what_was_asked_up_to_the_end_of_a_day_answers_for_that_day(complete):
    """For a source that was asked for earlier days only the note is 00:00 of the next one."""
    raw = _asked(complete, _at("unusual", DAYS[88]))
    assert raw.behind(LAST) == {"unusual": DAYS[88] - pd.Timedelta(days=1)}
    assert raw.without_answer(DAYS[85:91])["unusual"].tolist() == [False, False, False, True, True, True]


def test_the_ex_days_without_a_step_of_the_vendor(complete, tmp_path):
    def given(rows):
        return lambda more: more[tables.EX_DAYS].update(hybrid_cut.ex_days(tmp_path / "ex.parquet", rows))

    rows = [(NAMES[3], LAST, "stand-in"), (NAMES[1], DAYS[85], "unresolved"), (NAMES[0], LAST, "unresolved"), (NAMES[2], DAYS[86], "known since"), (NAMES[4], DAYS[91], "stand-in"), (NAMES[4], DAYS[82], "stand-in after the fifth session")]
    more = json.loads(json.dumps(complete[1]))
    given(rows)(more)
    raw = replace(complete[0], more=tables.read_more(more))                          # by itself; what the panel must say to it is another test
    assert raw.ex_days(LAST) == {"stand-in": [f"{NAMES[3]} ({LAST.date()})"], "unresolved": [f"{NAMES[1]} ({DAYS[85].date()})", f"{NAMES[0]} ({LAST.date()})"], "stand-in after the fifth session": [f"{NAMES[4]} ({DAYS[82].date()})"]}
    assert raw.ex_days(CUT) == {} and _asked(complete).ex_days(LAST) == {} and set(tables.TREATED) == {*evening.rules.EX_DAYS, "known since"} and tables.UNRESOLVED == evening.rules.UNRESOLVED
    for wrong, why in (([(NAMES[0], LAST, "replaced")], "treated otherwise"), ([rows[0], rows[0]], "named twice"), ([(NAMES[0], CUT, "stand-in")], "from before the end")):
        with pytest.raises(tables.Incomplete, match=f"ex_days .*{why}"):
            _asked(complete, given(wrong))
    with pytest.raises(tables.Incomplete, match="ex_days: 0 files instead of the one"):
        _asked(complete, lambda more: more[tables.EX_DAYS].update(files=[]))
    with pytest.raises(tables.Incomplete, match="ex_days .*not the file whose sha256"):
        _asked(complete, lambda more: more[tables.EX_DAYS]["files"][0].update(sha256="0" * 64))


def _other(complete, tmp_path, name, change, match):
    """The file of a table, changed, with its own sha256."""
    path = tmp_path / "other.parquet"
    frame = pd.read_parquet(complete[1][name]["files"][0]["path"])
    change(frame).to_parquet(path, index=False)
    with pytest.raises(tables.Refused, match=match):
        _asked(complete, lambda more: more[name].update(files=[{"path": str(path), "sha256": hash_file(path)}]))


@pytest.mark.parametrize(("name", "change", "match"), [
    ("panel", lambda f: f[f["trade_date"] != DAYS[85]], f"panel: no row of 1 sessions, the last of them {DAYS[85].date()}"),
    ("margin", lambda f: f.drop(columns="quality_status", errors="ignore").assign(more=1), "margin .*other columns or types"),
    ("shares", lambda f: f.assign(x=1), "shares .*other columns or types"),
    ("shares", lambda f: f.assign(available_at=f["available_at"].mask(f.index == 0, DAYS[70])), "shares .*1 rows from before the registered file ends"),
    ("dividends", lambda f: f.assign(ex_date=f["ex_date"].mask(f.index == 0, CUT)), "dividends .*1 rows from before"),
    ("bars", lambda f: f.assign(available_at=f["available_at"].mask(f.index == 0)), "bars .*a row without a time"),
    ("bars", lambda f: f.assign(available_at=str(CUT.date())), "bars .*known before its day"),
    ("unusual", lambda f: pd.concat([f, f.head(1)]), "unusual: two rows of 1 names"),
    ("reports", lambda f: f.assign(report_period=f["report_period"].mask(f.index == 0, DAYS[75])), "reports: 1 rows that the registered file has already"),
    ("master", lambda f: f.assign(listing_date=DAYS[0], delisting_date=pd.NaT), "master .*rows from before"),
    ("panel", lambda f: f.assign(adjust_factor=f["adjust_factor"].where(f["symbol"] != NAMES[2], 2.0)), f"panel: the adjustment factor of 1 stocks moves without a reason.*{NAMES[2]} .{DAYS[81].date()}"),
])
def test_a_file_that_cannot_go_on_is_refused(complete, tmp_path, name, change, match):
    _other(complete, tmp_path, name, change, match)


def test_a_file_must_be_the_one_that_is_named(complete, tmp_path):
    with pytest.raises(tables.Refused, match="shares .*not the file whose sha256 is named"):
        _asked(complete, lambda more: more["shares"]["files"][0].update(sha256="0" * 64))
    with pytest.raises(tables.Refused, match="shares .*no such file"):
        _asked(complete, lambda more: more["shares"]["files"][0].update(path=str(tmp_path / "gone.parquet")))
    with pytest.raises(tables.Refused, match="no session of the calendar"):
        _asked(complete, day=DAYS[80] + pd.Timedelta(days=(5 - DAYS[80].dayofweek)))


@pytest.mark.parametrize("more", [{"panels": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00"}}, {"panel": ["a"]}, {"panel": {"files": []}}, {"panel": {"files": [], "fetched up to": "soon"}}, {"panel": {"files": [], "fetched up to": "2026-01-05"}}, {"panel": {"files": [], "fetched up to": "2026-01-05T22:04:00"}},
                                  {"panel": {"files": [], "fetched up to": "2026-01-05T22:04:00+09:00"}}, {"panel": {"files": [], "fetched up to": "2026-02-30T22:04:00+08:00"}},
                                  {"unusual": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00"}}, {"margin": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00"}}, {"panel": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00", "missing sessions": []}},
                                  {"margin": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00", "checked whole": "2026-01-02"}}, {"unusual": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00", "missing sessions": "2026-01-05"}},
                                  *({"unusual": {"files": [], "fetched up to": "2026-01-05T22:04:00+08:00", "missing sessions": x}} for x in (["2026-01-05", "2026-01-02"], ["2026-01-05", "2026-01-05"], ["2026-01-05T00:00:00+08:00"], None)), {"panel": {"files": ["a"], "fetched up to": "2026-01-05T22:04:00+08:00"}},
                                  {"panel": {"files": [{"path": "a", "sha256": "1"}], "fetched up to": "2026-01-05T22:04:00+08:00"}}, {"panel": {"files": [{"path": "a", "sha256": "0" * 64}] * 2, "fetched up to": "2026-01-05T22:04:00+08:00"}}])
def test_the_file_of_later_tables_has_one_form(more):
    with pytest.raises(tables.Refused, match="cannot be used"):
        tables.read_more(more)


FIVE = next(b / 100 for b in range(101, 300) if not b * 105 / 10000 / (b / 100) - 1 >= 0.05)
SHARES = {"symbol": "600002.SH", "total": [1e8, 1.1e8], "listed": [8e7, 8e7]}
SIZE = {"symbol": "600001.SH", "ex_date": "2026-01-05", "vendor": 1.0123, "exchange": 1.0119}


def test_two_notes_may_stand_beside_a_table_and_need_not(complete):
    """Missing says nothing. An ex-day of tomorrow is not told today."""
    assert _asked(complete).still_different(LAST) == [] == _asked(complete).size_disputed(LAST)
    rows = [{**SIZE, "ex_date": str(d.date()), "vendor": v} for d, v in ((DAYS[91], 1.05), (LAST, 1), (DAYS[85], 1.01))]
    raw = _asked(complete, lambda more: (more["shares"].update({"still different": [{**SHARES, "symbol": "000001.SZ"}, SHARES, {**SHARES, "symbol": "830001.BJ"}]}), more["adjust_factors"].update({"size disputed": rows})))
    assert raw.still_different(LAST) == [{**SHARES, "symbol": "000001.SZ"}, SHARES] and raw.size_disputed(LAST) == [["600001.SH", str(DAYS[85].date()), 1.01, 1.0119], ["600001.SH", str(LAST.date()), 1.0, 1.0119]]
    assert raw.still_different(CUT) == [] == raw.size_disputed(CUT)


@pytest.mark.parametrize(("name", "key", "value"), [
    *(("shares", "still different", x) for x in (None, SHARES, ["600002.SH"], [1], [SHARES, SHARES], [SHARES, {**SHARES, "symbol": "000001.SZ"}], [{**SHARES, "symbol": "600002"}], [{k: v for k, v in SHARES.items() if k != "listed"}], [{**SHARES, "why": "x"}],
                                                 [{**SHARES, "total": [1e8]}], [{**SHARES, "total": 1e8}], [{**SHARES, "total": [1e8, None]}], [{**SHARES, "total": [1e8, 0]}], [{**SHARES, "total": [True, 1e8]}], [{**SHARES, "total": [1e8, float("nan")]}], [{**SHARES, "total": [8e7, 8e7]}])),
    *(("adjust_factors", "size disputed", x) for x in (None, SIZE, [["600001.SH", "2026-01-05", 1.0, 1.1]], [{**SIZE, "why": "x"}], [{k: v for k, v in SIZE.items() if k != "vendor"}], [{**SIZE, "vendor": "1.0123"}], [{**SIZE, "vendor": True}], [{**SIZE, "exchange": 0}],
                                                      [{**SIZE, "exchange": float("nan")}], [{**SIZE, "ex_date": "20260105"}], [{**SIZE, "symbol": 600001}], [SIZE, {**SIZE, "vendor": 1.1}])),
    ("shares", "size disputed", []), ("adjust_factors", "still different", []), ("panel", "still different", []), ("shares", "still different ", [])])
def test_what_does_not_fit_beside_a_table_is_refused(complete, name, key, value):
    with pytest.raises(tables.Refused, match=f"cannot be used: {name}: not "):
        _asked(complete, lambda more: more[name].update({key: value}))


@pytest.mark.parametrize(("vendor", "exchange", "taken"), [(1.0499, 1, True), (1.05, 1, False), (0.9501, 1, True), (0.95, 1, False), (1.3, 1, False), (FIVE * 1.05, FIVE, False), (round(FIVE * 1.05 - 1e-5, 6), FIVE, True)])
def test_a_step_that_is_far_off_is_no_dispute_about_its_size(complete, vendor, exchange, taken):
    """Point (4) of the fourth supplement: from 5% on it is an ex-day that is not settled, and the program that fetched it has made a mistake."""
    rows = [{**SIZE, "vendor": round(vendor, 6), "exchange": exchange}]
    assert exchange != FIVE or taken or abs(round(vendor, 6) / exchange - 1) < tables.STEP_OFF                     # exactly 5% in decimals, and less than that in binary
    with nullcontext() if taken else pytest.raises(tables.Refused, match='an error of the program that fetched them.*"unresolved": 600001.SH') as ended:
        _asked(complete, lambda more: more["adjust_factors"].update({"size disputed": rows}))
    assert taken or ended.value.code == 8


def test_the_evening_and_the_program_that_fetches_agree_on_what_is_5_percent_off():
    """Every two prices from 1.00 to 30.00 of which one is exactly 5% off the other, and one cent to both sides: in whole cents nobody can be wrong about it. Binary numbers without the rounding are."""
    pairs = [(a + cent, b) for b in range(100, 3001) if b % 20 == 0 for a in (b * 21 // 20, b * 19 // 20) for cent in (-1, 0, 1) if 100 <= a + cent <= 3000]
    steps = pd.DataFrame(pairs, columns=["vendor", "exchange"]) / 100
    truth = [20 * abs(a - b) >= b for a, b in pairs]
    mine = [bool(tables.off(a, b) >= tables.STEP_OFF) for a, b in steps.itertuples(index=False)]
    assert mine == truth == later_tables.too_far(steps["vendor"], steps["exchange"]).tolist() == [bool(later_tables.too_far(a, b)) for a, b in steps.itertuples(index=False)]
    assert len(pairs) > 800 and (abs(steps["vendor"] / steps["exchange"] - 1) >= tables.STEP_OFF).tolist() != truth


def test_nothing_after_the_study_is_opened_before_the_owner_has_decided(complete, tmp_path):
    """The files are not there: who opened one would say so."""
    raw = replace(complete[0], end=tables.END, more={name: tables.Later({tmp_path / "gone": "0" * 64}, pd.Timestamp("2026-01-05 22:04")) for name in (*tables.TABLES, tables.EX_DAYS)})
    for ask in (lambda: tables.check(raw, pd.Timestamp("2026-01-05")), lambda: raw.later("shares", pd.Timestamp("2026-01-05")), lambda: raw.rest("panel"), lambda: raw.known("shares", pd.Timestamp("2026-01-05"))):
        with pytest.raises(tables.Refused, match="has not decided"):
            ask()
    with pytest.raises(FileNotFoundError):
        replace(raw, decision=AGREED).later("shares", pd.Timestamp("2026-01-05"))


def test_the_program_reads_the_file_for_a_later_day_only(complete, tmp_path, monkeypatch):
    raw, more = complete
    path = hybrid_cut.write_more(tmp_path / "more.json", more)
    for name, value in (("DATA", raw.data), ("FLOWS", raw.flows), ("CALENDAR", raw.calendar)):
        monkeypatch.setattr(program.first, name, value)
    monkeypatch.setattr(program.evening, "Raw", lambda *a: tables.Raw(*a, end=CUT))
    monkeypatch.setattr(program, "DAILY", tmp_path / "daily.parquet")
    days = pd.read_parquet(raw.calendar)
    days.to_parquet(program.DAILY)
    assert set(program.raw_tables(LAST, path).more) == {*tables.TABLES, tables.EX_DAYS} and program.raw_tables(CUT, path).more == {}
    assert program.raw_tables(LAST, path).calendar == program.DAILY and program.raw_tables(CUT, path).calendar == raw.calendar
    with monkeypatch.context() as patch:
        patch.setattr(program, "now", lambda: pd.Timestamp(LAST, tz="Asia/Shanghai"))
        with pytest.raises(tables.Refused, match="say that they were read later: .*panel"):
            program.raw_tables(LAST, path)
    days[days["trade_date"] != DAYS[60]].to_parquet(program.DAILY)
    with pytest.raises(tables.Refused, match="has other sessions up to"):
        program.raw_tables(LAST, path)
    days.to_parquet(program.DAILY)
    with pytest.raises(tables.Refused, match="nobody names what goes on with: panel, bars"):
        program.raw_tables(LAST)


def test_the_library_takes_the_factor_one_before_a_stocks_first_row():
    """689009.SH across its first step: every price is what it would be with a row of 1 from 1900 on, which all other stocks have."""
    bars = pd.DataFrame({"symbol": NAMES[1], "trade_date": DAYS[80:90], "open": 9.0, "high": 11.0, "low": 8.0, "close": np.arange(10.0, 20.0), "volume": 100.0, "amount": 1000.0})
    first = pd.DataFrame({"symbol": [NAMES[1]], "effective_date": [DAYS[86]], "hfq_factor": [1.25]})
    written = pd.concat([pd.DataFrame({"symbol": [NAMES[1]], "effective_date": [pd.Timestamp("1900-01-01")], "hfq_factor": [1.0]}), first])
    adjust = program.cuts.gold.gold_bridge.apply_adjustment
    out = adjust(bars, first, method="hfq")
    pd.testing.assert_frame_equal(out, adjust(bars, written, method="hfq"))
    assert out["adjust_factor"].tolist() == [1.0] * 6 + [1.25] * 4 and out["close"].iloc[5:7].tolist() == [15.0, 20.0]


@pytest.mark.parametrize(("change", "stays"), [
    (lambda f: f, True), (lambda f: f.assign(buy_excluded_reason="st_unknown"), True), (lambda f: f.assign(is_limit_up=True, limit_up_status="TRUE"), True), (lambda f: f.assign(is_limit_up=True, limit_up_status="UNKNOWN"), True),
    (lambda f: f.assign(volume=0.0), False), (lambda f: f.assign(is_suspended=True), False), (lambda f: f.assign(st_status="TRUE", is_st=True), False), (lambda f: f.assign(st_status="UNKNOWN"), False),
    (lambda f: f.assign(buy_excluded_reason="delisting_period"), False), (lambda f: f.assign(delisting_writeoff=True), False)])
def test_who_stays_on_a_list_although_its_ex_day_is_not_settled(complete, tmp_path, change, stays):
    """Every other condition of the scored universe holds, and only these: neither a price at its limit nor an unknown one takes it off."""
    def row(f):
        mine = f["symbol"].eq(NAMES[1]) & f["trade_date"].eq(LAST)
        return pd.concat([f[~mine], change(f[mine].assign(buy_excluded=True, buy_excluded_reason="adjustment_unknown"))]).sort_values(["symbol", "trade_date"], ignore_index=True)

    def all_of(more):
        _with(tmp_path, "panel", row, complete)(more)
        more["ex_days"].update(hybrid_cut.ex_days(tmp_path / "ex_days.parquet", [(NAMES[1], LAST, "unresolved"), (NAMES[2], LAST, "known since")]))

    raw = _asked(complete, all_of)
    assert raw.may_stay(LAST) == ([NAMES[1]] if stays else []) and raw.may_stay(CUT) == []


def test_a_young_stock_does_not_stay(complete, tmp_path, monkeypatch):
    def all_of(more):
        _with(tmp_path, "panel", lambda f: f.assign(buy_excluded=f["buy_excluded"] | f["symbol"].eq(NAMES[1]), buy_excluded_reason=f["buy_excluded_reason"].mask(f["symbol"].eq(NAMES[1]), "adjustment_unknown")), complete)(more)
        more["ex_days"].update(hybrid_cut.ex_days(tmp_path / "ex_days.parquet", [(NAMES[1], LAST, "unresolved")]))

    raw = _asked(complete, all_of)
    age = raw.sessions.get_loc(LAST) - raw.sessions.searchsorted(raw.listed[NAMES[1]])
    for least, stays in ((age, True), (age + 1, False)):
        monkeypatch.setattr(tables.fields, "SEASONING", least)
        assert raw.may_stay(LAST) == ([NAMES[1]] if stays else [])
