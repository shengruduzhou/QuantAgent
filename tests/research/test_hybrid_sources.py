"""The files of the hybrid model as they were on an evening: control 3 rebuilds from these alone."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quantagent.factors import fields as F  # noqa: E402
from quantagent.research import hybrid_sources as files  # noqa: E402
from tests.factors.test_fields import CALENDAR, DAYS, NAMES, _world  # noqa: E402


def _write(folder, world):
    def put(path, table):
        path = folder / path
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)

    put(F.PANELS["2016-01-04"], world["panel"])
    put(F.PANELS["2012-01-04"], world["panel"].iloc[:0].drop(columns="buy_excluded"))
    put("u0/pit/share_capital/share_capital.parquet", world["shares"])
    put("u0/pit/industry_sw/industry_sw.parquet", world["membership"])
    put("u0/security_master.parquet", world["listed"].rename("listing_date").rename_axis("symbol").reset_index())
    put("calendar.parquet", pd.DataFrame({"trade_date": CALENDAR, "is_open": True}))
    for name, table in world["flows"].items():
        put(F.MINUTES if name == "intraday" else f"flows/{name}.parquet", table)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """One company changes to an industry that has its first member on session 80, and whose name comes before the others."""
    folder, world = tmp_path_factory.mktemp("data"), _world()
    old = world["membership"].copy()
    old.loc[2, "end_date"] = DAYS[79]
    world["membership"] = pd.concat([old, pd.DataFrame({"symbol": [NAMES[2]], "industry": "Z first", "start_date": DAYS[80], "end_date": pd.NaT, "available_at": DAYS[80]})], ignore_index=True)
    _write(folder, world)
    return folder, F.build(**world)


def _until(folder, day):
    return files.fields_until(folder, folder / "flows", folder / "calendar.parquet", day)


@pytest.mark.parametrize("t", [25, 46, 70, 79, 85, 119])
def test_the_fields_of_a_day_come_out_again_from_what_was_public(made, t):
    folder, whole = made
    store, known = {**whole.values, "universe": whole.universe, "industry": whole.industry}, _until(folder, DAYS[t])
    assert known.sessions.equals(whole.sessions[:t + 1]) and len(known.symbols) == (5 if t < 30 else 6)                                    # one company comes to the market on session 30
    assert files.unlike(store, known, whole.symbols) == {}


def test_a_field_that_saw_a_later_day_is_named(made):
    folder, whole = made
    known, store = _until(folder, DAYS[25]), {name: x.copy() for name, x in {**whole.values, "universe": whole.universe, "industry": whole.industry}.items()}
    store["turnover"][1, 25] += 1e-6
    store["market_up"][0, 3] += 0.1
    store["universe"][2, 9] ^= True
    store["close"][list(whole.symbols).index("688006.SH"), 25] = 10                                    # not listed yet
    store["industry"][0, 10] += 1
    assert files.unlike(store, known, whole.symbols) == {"turnover": 1, "market_up": 1, "universe": 1, "close": 1, "industry": 1}
    with pytest.raises(ValueError, match="not in the store"):
        files.unlike(store, known, whole.symbols[1:])


def test_rows_made_public_later_change_nothing(made, tmp_path):
    folder, _ = made
    world, day = _world(), DAYS[60]
    before = _until(folder, day)
    late = day + pd.Timedelta(hours=23)
    world["flows"] = {name: table.assign(quality_status=table["quality_status"].where(table["available_at"] < late, "SUSPECT")) for name, table in world["flows"].items()}
    world["panel"] = world["panel"].assign(close=lambda p: p["close"].where(p["trade_date"] <= day, 1e6), is_st=lambda p: p["is_st"] | (p["trade_date"] > day))
    world["shares"] = world["shares"].assign(total_shares=lambda s: s["total_shares"].where(s["available_at"] <= day, 1.0))
    _write(tmp_path, world)
    after = _until(tmp_path, day)
    assert all(np.array_equal(x, after.values[name], equal_nan=True) for name, x in before.values.items()) and np.array_equal(before.universe, after.universe)


def _tables(folder):
    at = pd.DatetimeIndex([DAYS[10], DAYS[20] + pd.Timedelta(hours=21), DAYS[20] + pd.Timedelta(hours=23), pd.Timestamp("2025-09-01")])
    pd.DataFrame({"symbol": NAMES[:4], "report_period": DAYS[0], "ann_date": DAYS[9], "available_at": at, "holders": 5, "ratio_to_previous": 1.0, "same_number_quarters_ago": pd.NA,
                  "quality_status": "OK", "snippet": "x"}).to_parquet(folder / "holders.parquet")
    pd.DataFrame({"master_symbol": [*NAMES[:3], None], "symbol": "no", "available_at": at, "kind": "notice", "classes": "inquiry", "stage": ""}).to_parquet(folder / "notices.parquet")
    pd.DataFrame({"trade_date": DAYS[[10, 20, 21, 10]], "industry": ["b", "a", "a", "Z first"], "u28": [1.0, 2, 3, 4]}).to_parquet(folder / "news.parquet")
    return {name: folder / f"{name}.parquet" for name in ("holders", "notices", "news")}


def test_the_tables_of_the_flows_and_what_was_known_of_them(made, tmp_path):
    folder, whole = made
    got = files.sources(folder, _tables(tmp_path))
    assert len(got.holders) == 3 and list(got.notices["symbol"]) == NAMES[:3] and "master_symbol" not in got.notices                    # nothing after the last day, nothing of a stranger
    assert list(got.news["industry"]) == [2, 1, 1, 0] and whole.industry[2, 85] == 0 and whole.industry[2, 70] == 2                     # the numbers of the fields
    then = files.sources_until(got, DAYS[20])
    assert (len(then.holders), len(then.notices), list(then.news["u28"]), len(then.listed)) == (2, 2, [1, 2, 4], 5)                     # what came at 23:00 is of the next day
    assert files.sources(folder, {}).holders is None


def test_strange_tables_are_refused(made, tmp_path):
    folder, _ = made
    paths = _tables(tmp_path)
    with pytest.raises(ValueError, match="no such table"):
        files.sources(folder, {**paths, "top_holders": paths["news"]})
    for wrong in (pd.read_parquet(paths["news"]).replace("Z first", "nobody"), pd.read_parquet(paths["news"]).iloc[[0, 0]]):
        wrong.to_parquet(tmp_path / "wrong.parquet")
        with pytest.raises(ValueError, match="does not know, or one twice"):
            files.sources(folder, {"news": tmp_path / "wrong.parquet"})
