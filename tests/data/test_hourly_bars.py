"""Hourly bars (ALPHA_C38 sections 2 and 3): made-up minutes with known answers, the table, its gates and planted faults."""
from __future__ import annotations

import ast
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import minute_bars as M

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LABELS = np.r_[570:691, 781:901]                                                   # 09:30-11:30, 13:01-15:00
NAMES = ["600000.SH", "000001.SZ", "300002.SZ"]
DAYS = ["2016-08-29", "2016-08-30", "2016-08-31", "2016-09-01", "2024-04-29", "2024-04-30"]


def _place(clock: str) -> int:
    """Place of a label on the grid: 09:30 is 0, 11:30 is 120, 13:01 is 121, 15:00 is 240."""
    hour, minute = map(int, clock.split(":"))
    return int(np.flatnonzero(LABELS == hour * 60 + minute)[0])


def _minutes(day="2024-04-30", seed=0, quiet=(), base=20.0):
    """A session whose four prices differ; a minute without a trade repeats the price before it, as the source does."""
    g = np.random.default_rng(seed)
    close = np.round(base * np.exp(np.cumsum(g.normal(0, 2e-3, 241))), 2)
    volume = g.integers(1, 90, 241) * 100.0
    out = pd.DataFrame({"timestamp": pd.Timestamp(day) + pd.to_timedelta(LABELS, unit="min"),
                        "open": np.round(close + g.integers(-2, 3, 241) / 100, 2), "close": close, "volume": volume})
    out["high"] = np.round(out[["open", "close"]].max(axis=1) + g.integers(0, 4, 241) / 100, 2)
    out["low"] = np.round(out[["open", "close"]].min(axis=1) - g.integers(0, 4, 241) / 100, 2)
    for i in sorted(quiet):
        before = out.loc[i - 1, "close"] if i else 7.77
        out.loc[i, ["open", "high", "low", "close", "volume"]] = [before, before, before, before, 0.0]
    out["turnover"] = out["volume"] * out["close"]
    return out


def _one(bars) -> pd.Series:
    found = M.hour_bars(bars)
    assert len(found) == 1
    return found.iloc[0]


def test_the_four_bars_of_a_known_day() -> None:
    price = 10 + np.arange(241) / 100
    bars = pd.DataFrame({"timestamp": pd.Timestamp("2024-04-30") + pd.to_timedelta(LABELS, unit="min"), "open": price - 0.01,
                         "high": price + 0.05, "low": price - 0.05, "close": price, "volume": 100.0, "turnover": 100.0 * price})
    row = _one(bars)
    for number, (first, last) in enumerate((("09:30", "10:30"), ("10:31", "11:30"), ("13:01", "14:00"), ("14:01", "15:00")), 1):
        a, b = _place(first), _place(last)
        assert row[f"h{number}_volume"] == 100 * (b - a + 1) and row[f"h{number}_amount"] == pytest.approx((100 * price[a:b + 1]).sum())
        assert [row[f"h{number}_{name}"] for name in ("open", "high", "low", "close")] == pytest.approx(
            [10 + a / 100 - 0.01, 10 + b / 100 + 0.05, 10 + a / 100 - 0.05, 10 + b / 100])
    assert [row[f"h{k}_volume"] for k in (1, 2, 3, 4)] == [6100, 6000, 6000, 6000]     # the auction is in the first bar
    assert list(M.hour_bars(bars).columns) == ["trade_date", *M.HOURLY] and len(M.HOURLY) == 24


def test_a_price_in_single_precision_is_the_price_of_two_decimals() -> None:
    bars = _minutes()
    stored = bars.assign(**{name: bars[name].astype(np.float32).astype(float) for name in ("open", "high", "low", "close")})
    assert stored["close"].ne(bars["close"]).any()
    pd.testing.assert_frame_equal(M.hour_bars(stored), M.hour_bars(bars))


@pytest.mark.parametrize(("quiet", "empty"), [
    (range(1, 241), (2, 3, 4)),                      # the auction only
    (range(121, 241), (3, 4)),                       # halted in the afternoon
    (range(61, 121), (2,))])                         # an hour without a trade
def test_a_bar_without_a_trade_has_no_price_and_no_volume(quiet, empty) -> None:
    bars = _minutes(quiet=quiet)
    row = _one(bars)
    for number in (1, 2, 3, 4):
        prices = [row[f"h{number}_{name}"] for name in ("open", "high", "low", "close")]
        assert (np.isnan(prices).all() and row[f"h{number}_volume"] == row[f"h{number}_amount"] == 0) == (number in empty)
        assert np.isfinite(prices).all() == (number not in empty)
    if len(empty) == 3:
        assert row["h1_open"] == bars["open"][0] and row["h1_volume"] == bars["volume"][0]
    else:                                            # nothing is carried into the next bar with a trade
        later = max(empty) + 1
        if later <= 4:
            assert row[f"h{later}_open"] == bars["open"][M.HOURS[later - 1][0]]


def test_open_and_close_are_those_of_minutes_with_a_trade() -> None:
    first, last = _place("10:31"), _place("11:30")
    bars = _minutes(quiet=(first, first + 1, last))
    row = _one(bars)
    assert row["h2_open"] == bars["open"][first + 2] and row["h2_close"] == bars["close"][last - 1]
    bars.loc[first, "high"] = 999.0                  # a price in a minute without a trade is none
    assert _one(bars)["h2_high"] == bars["high"][first + 2:last].max()


def test_a_missing_label_shortens_its_bar_and_a_day_without_a_trade_is_no_row() -> None:
    bars = _minutes()
    gone = bars.drop(index=_place("10:31"))
    row = _one(gone)
    assert row["h2_open"] == bars["open"][_place("10:32")] and row["h2_volume"] == bars["volume"][_place("10:32"):_place("11:30") + 1].sum()
    assert M.stock_days(gone)[0]["complete"].all()
    halted = _minutes("2024-04-29").assign(volume=0.0, turnover=0.0)
    both = M.hour_bars(pd.concat([bars, halted]).sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(both, M.hour_bars(bars))


@pytest.mark.parametrize("column", M.HOURLY_PRICES)
def test_a_price_more_than_a_fen_outside_the_panel_is_outside_and_one_fen_is_not(script, column) -> None:
    low, high = np.array([9.5]), np.array([10.5])
    # one fen is 0.0101 with what a float adds: 1.1 fen is already too far
    for value, out in ((10.51, False), (10.511, True), (10.52, True), (9.49, False), (9.489, True), (9.48, True), (np.inf, True), (-np.inf, True)):
        hours = pd.DataFrame(10.0, index=[0], columns=list(M.HOURLY)).assign(**{column: value})
        assert M.outside_range(hours, low, high).tolist() == [out], (column, value)
    import u0_hourly_second

    for value, out in ((10.51, False), (10.511, True), (9.49, False), (9.489, True)):
        assert u0_hourly_second.outside({column: value}, 9.5, 10.5) == out, (column, value)
    empty = pd.DataFrame(np.nan, index=[0], columns=list(M.HOURLY))
    assert not M.outside_range(empty, low, high).any() and len(M.HOURLY_PRICES) == 16


def test_the_second_program_imports_nothing_of_the_first() -> None:
    tree = ast.parse((SCRIPTS / "u0_hourly_second.py").read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported == {"__future__", "pathlib", "numpy", "pandas"}


@pytest.fixture()
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import u0_minute_bars

    monkeypatch.setattr(u0_minute_bars, "CUT_DAYS", ("2016-08-31", "2024-04-30"))
    monkeypatch.setattr(u0_minute_bars, "CUT_SESSIONS", 2)
    monkeypatch.setattr(u0_minute_bars, "STOCKS_PER_GROUP", 2)
    _ONE["years"] = u0_minute_bars.required_years
    monkeypatch.setattr(u0_minute_bars, "required_years", lambda end: (2016, 2024))     # the made-up days are of these two
    return u0_minute_bars


#: (stock, day) -> places without a trade: a bar that starts and ends with quiet minutes, a halted afternoon on a cut day
#: whose next day trades again, and an hour without a trade
QUIET = {(0, 1): (0, 61, 62, 120, 121, 240), (1, 2): tuple(range(121, 241)), (2, 4): tuple(range(61, 121))}
REJECTED = (2, 3)                                    # 300002.SZ on 2016-09-01 is another session than the panel's


def _store(script, tmp_path, monkeypatch, shuffle=False, moved=(), edit=None, panel_edit=None, daily_edit=None, listed=()):
    """Raw minutes, the panel of their clean days, the daily table built from them; what ``edit`` does to the minutes of a
    day happens after the panel was made of them."""
    raw, data = tmp_path / "raw", tmp_path / "data"
    files, panel = {}, []
    for k, name in enumerate(NAMES):
        code, exchange = name.split(".")
        days = [_minutes(day, 10 * k + i, QUIET.get((k, i), ()), base=20 + 5 * i) for i, day in enumerate(DAYS)]
        for i, one in enumerate(days):
            traded = one[one["volume"] > 0]
            panel.append({"symbol": name, "trade_date": pd.Timestamp(DAYS[i]), "low": traded["low"].min(), "high": traded["high"].max(),
                          "close": traded["close"].iloc[-1], "volume": one["volume"].sum() * (2 if (k, i) == REJECTED else 1),
                          "amount": one["turnover"].sum(), "is_st": False, "is_suspended": False, "buy_excluded": False, "delisting_writeoff": False})
        if edit:
            days = [edit(one, name, DAYS[i]) for i, one in enumerate(days)]
            for i, one in enumerate(days):           # the panel holds the volume and the amount of the minutes as they are now
                panel[6 * k + i]["amount"] = one["turnover"].sum()
        bars = pd.concat(days, ignore_index=True)
        for column in ("open", "high", "low", "close"):
            bars[column] = bars[column].astype(np.float32).astype(float)         # as the source keeps them
        (raw / exchange).mkdir(parents=True, exist_ok=True)
        path = raw / exchange / f"{code}.parquet"
        (bars.sample(frac=1, random_state=k) if shuffle else bars).to_parquet(path, index=False)
        files[f"data/stock_1m/{exchange}/{code}.parquet"] = {"sha256": script.hash_file(path)}
    order = list(files)[::-1] if shuffle else list(files)
    (raw / "manifest.json").write_text(json.dumps({"files": {name: files[name] for name in order}, "source": "somewhere",
                                                   "retrieved_at": "2026-12-25T00:00:00Z", "license": "x", "providers": "y"}))
    panel = pd.DataFrame(panel)
    for name, day, column, by in moved:              # the daily panel saw a price that the minutes did not
        panel.loc[panel["symbol"].eq(name) & panel["trade_date"].eq(day), column] += by
    if panel_edit:
        panel_edit(panel)
    (data / "u0/pit").mkdir(parents=True)
    master = pd.DataFrame({"symbol": NAMES, "listing_date": pd.Timestamp("2015-01-05"),
                           "delisting_date": [pd.NaT, pd.Timestamp("2025-01-01"), pd.NaT]})
    for name, day in listed:
        master.loc[master["symbol"].eq(name), "listing_date"] = pd.Timestamp(day)
    master.to_parquet(data / "u0/security_master.parquet")
    calendar = pd.bdate_range("2015-01-01", "2024-12-31")
    pd.DataFrame({"trade_date": calendar, "is_open": True}).to_parquet(data / "u0/pit/trading_calendar.parquet")
    (data / "panel.parquet").parent.mkdir(exist_ok=True)
    panel.to_parquet(data / "panel.parquet", index=False)       # the second program reads files, not ``panel_rows``
    monkeypatch.setattr(script, "PANELS", {"2016-01-04": "panel.parquet"})
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: panel[panel["trade_date"].between(start, end)][columns].copy())
    monkeypatch.setattr(script, "panel_hashes", lambda data: {"panel from 2016-01-04": "its sha256"})
    options = ["--raw", str(raw), "--data", str(data), "--start", "2016-01-04", "--end", "2024-04-30", "--workers", "2"]
    assert script.main(["build", *options, "--out", str(data / "u0/minute_1m/v1")]) == 0
    if shuffle or daily_edit:                        # the daily table in another order or with another content, with its manifest
        path = data / "u0/minute_1m/v1/intraday.parquet"
        table = pd.read_parquet(path)
        if daily_edit:
            daily_edit(table)
        (table.sample(frac=1, random_state=3) if shuffle else table).to_parquet(path, index=False)
        manifest = path.with_name("intraday_manifest.json")
        said = json.loads(manifest.read_text())
        said["extra"]["file_sha256"] = script.hash_file(path)
        manifest.write_text(json.dumps(said))
    return [*options, "--hourly", "--out", str(tmp_path / "hourly")], tmp_path / "hourly"


def _checks(out):
    return json.loads((out / "checks.json").read_text())


def _failed(out) -> set[str]:
    return {name[0] for name, gate in _checks(out)["gates"].items() if gate["passed"] is False}


def test_the_table_and_its_gates(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    rows = pd.read_parquet(out / "hourly.parquet")
    assert list(rows.columns) == ["symbol", "trade_date", *M.HOURLY, "quality_status", "available_at", "source", "source_endpoint", "retrieved_at"]
    assert len(rows) == 18 and rows.equals(rows.sort_values(["symbol", "trade_date"])) and (rows[list(M.HOURLY)].dtypes == np.float64).all()
    rejected = rows["quality_status"].ne("OK")
    assert rows.loc[rejected, ["symbol", "quality_status"]].to_numpy().tolist() == [["300002.SZ", "OTHER_VOLUME"]]
    assert rows.loc[rejected, list(M.HOURLY)].isna().all(axis=None) and (rows["available_at"] - rows["trade_date"]).eq(pd.Timedelta(hours=21)).all()
    halted = rows.set_index(["symbol", "trade_date"]).loc[("000001.SZ", pd.Timestamp("2016-08-31"))]
    assert halted["h3_volume"] == halted["h4_amount"] == 0 and np.isnan(halted["h4_close"])
    assert not (out / "hourly_manifest.json").exists()                           # the manifest is the check's to write
    assert script.main(["check", *options]) == 0
    said, manifest = _checks(out), json.loads((out / "hourly_manifest.json").read_text())
    one, two, three, four, five, six = said["gates"].values()
    assert one["rows"] == 18 and one["accepted days"] == 17 and one["days not accepted"] == 1 and one["bars"] == 68 and one["bars without a trade"] == 3
    assert two["stock-days"] == 18 and two["of stocks delisted later"] == 6 and two["not accepted"] == 1 and two["values"] == 18 * 24
    assert three["2016-08-31"]["sessions"] == 2 and three["2016-08-31"]["rows"] == 6 and three["2024-04-30"]["differences"] == {}
    assert three["2024-04-30"]["sha256"] == script.hash_file(out / "cut_2024-04-30.parquet")
    shares = four["share of a bar in the day's volume, one stock a date"]
    assert four["passed"] is None and len(four["price of a bar to the day's close"]) == 17 and all(r["reason"] for r in shares)
    assert [r["trade_date"] for r in shares][:1] == ["2016-08-31"] and len({r["trade_date"] for r in shares}) == len(shares) == 6
    assert four["stock-days with all volume in one bar"] == {"count": 0, "dates with most": {}}
    against = said["minutes against the daily panel"]
    assert list(against["by exchange and year"]) == ["SH 2016", "SH 2024", "SZ 2016", "SZ 2024"]
    assert six["passed"] and six["days set aside"] == 0 and one["days set aside"] == 0 and one["raw files hashed"] == 3
    assert two["days set aside by the table"] == 0 and (out / "set_aside.csv").read_text() == "symbol,trade_date\n"
    gates = json.loads((out / "gates.json").read_text())
    assert gates == {"passed": False, "table": {"file": "hourly.parquet", "sha256": script.hash_file(out / "hourly.parquet")}, "gates": said["gates"]}
    assert gates["gates"]["4 extreme values"]["passed"] is None and not said["passed"] and said["all gates but the one that is read"]
    assert [name[0] for name in gates["gates"]] == list("123456") and all("passed" in gate for gate in gates["gates"].values())
    assert all(one[side]["days"] == 0 and one[side]["median bp"] is None for one in against["by exchange and year"].values() for side in ("highest", "lowest"))
    assert manifest["warnings"] == ["gate_4_extreme_values_not_read"] and manifest["extra"]["second_program"] == {"stock_days": 18, "seed": 38, "drawing": two["drawing"]}
    assert two["drawing"].startswith("40 stock-days of every year") and manifest["extra"]["daily_table_sha256"] in manifest["extra"]["cut_days"]
    assert five["by year"]["2016"] == {"rows": 12, "covered": 0.9167} and five["by year"]["2024"] == {"rows": 6, "covered": 1.0}   # the rejected day
    assert five["stocks delisted later"] == {"rows": 6, "covered": 1.0}
    assert manifest["row_count"] == 18 and manifest["column_count"] == 31 and manifest["pit_violation_count"] == 0
    assert manifest["quality_status"] == "unknown" and manifest["extra"]["quality_status_once_read"] == "passed"
    assert manifest["extra"]["file_sha256"] == script.hash_file(out / "hourly.parquet") == said["tables"]["hourly bars"]
    assert manifest["extra"]["gates"]["3 cut days"] is True and manifest["start_date"] == "2016-01-04" and manifest["extra"]["license"] == "x"
    with pytest.raises(SystemExit, match="never written over"):
        script.main(["build", *options])
    (tmp_path / "raw/manifest.json").write_text('{"files": {}}')
    with pytest.raises(SystemExit, match="not built from the files"):
        script.main(["check", *options])


def test_where_the_minutes_fall_short_of_the_panel_is_counted_and_fails_nothing(script, tmp_path, monkeypatch) -> None:
    moved = [("600000.SH", "2016-08-29", "high", 0.05), ("600000.SH", "2016-08-30", "high", 0.01),      # one tick is none
             ("000001.SZ", "2024-04-29", "low", -0.2), ("000001.SZ", "2024-04-30", "low", -0.1)]
    options, out = _store(script, tmp_path, monkeypatch, moved=moved)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    found = _checks(out)["minutes against the daily panel"]["by exchange and year"]
    rows = pd.read_parquet(out / "hourly.parquet").set_index(["symbol", "trade_date"])

    def close(name, day):
        return _minutes(day, 10 * NAMES.index(name) + DAYS.index(day), base=20 + 5 * DAYS.index(day))["close"].iloc[-1]
    high = 0.05 / close("600000.SH", "2016-08-29") * 1e4
    lows = [by / close("000001.SZ", day) * 1e4 for day, by in (("2024-04-29", 0.2), ("2024-04-30", 0.1))]
    assert found["SH 2016"]["accepted days"] == 4 and found["SH 2016"]["highest"] == {
        "days": 1, "share": 0.25, "median bp": pytest.approx(high, abs=0.1), "largest bp": pytest.approx(high, abs=0.1)}
    assert found["SZ 2024"]["accepted days"] == 4 and found["SZ 2024"]["lowest"] == {
        "days": 2, "share": 0.5, "median bp": pytest.approx(np.mean(lows), abs=0.1), "largest bp": pytest.approx(max(lows), abs=0.1)}
    assert found["SH 2016"]["lowest"]["days"] == found["SZ 2024"]["highest"]["days"] == found["SZ 2016"]["highest"]["days"] == 0
    assert found["SZ 2016"]["accepted days"] == 7                                    # the rejected day is none
    assert rows.loc[("600000.SH", pd.Timestamp("2016-08-29")), [f"h{k}_high" for k in (1, 2, 3, 4)]].max() == pytest.approx(
        _minutes("2016-08-29", 0, base=20)["high"].max())                             # nothing is filled from the panel
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    assert [w.split(",")[0] for w in manifest["warnings"][:-1]] == [f"minute_prices_short_of_the_daily_panel {key}" for key in ("SH 2016", "SZ 2024")]
    assert "highest on 25.00% (1 days" in manifest["warnings"][0] and manifest["extra"]["quality_status_once_read"] == "warning"


def test_the_order_of_files_and_rows_does_not_matter(script, tmp_path, monkeypatch) -> None:
    tables = []
    for shuffle in (False, True):
        options, out = _store(script, tmp_path / str(shuffle), monkeypatch, shuffle)
        assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
        tables.append(pd.read_parquet(out / "hourly.parquet").drop(columns=["retrieved_at"]))
    pd.testing.assert_frame_equal(*tables, check_exact=True)


def _edges(*hours):
    return lambda mp, script: mp.setattr(M, "HOURS", hours)


def _minutes_changed(change):
    """The builder sees other minutes than the file holds; the checks read the file."""
    def plant(mp, script):
        right = M.hour_bars
        mp.setattr(M, "hour_bars", lambda bars: right(change(bars.copy())))
    return plant


def _rows_changed(change):
    def plant(mp, script):
        right = M.hour_bars
        mp.setattr(M, "hour_bars", lambda bars: change(right(bars), bars))
    return plant


def _later_day(rows, bars):
    """A bar without a trade takes the price of the same bar of a later day."""
    prices = [name for name in M.HOURLY if not name.endswith(("volume", "amount"))]
    return rows.assign(**{name: rows[name].bfill() for name in prices})


def _carried(rows, bars):
    """A bar without a trade keeps the price before it."""
    for number in (2, 3, 4):
        for name in ("open", "high", "low", "close"):
            rows[f"h{number}_{name}"] = rows[f"h{number}_{name}"].fillna(rows[f"h{number - 1}_close"])
    return rows


def _any_minute(rows, bars):
    """Open of the first minute of the bar, with a trade or without."""
    at = pd.to_datetime(bars["timestamp"]).dt.strftime("%H:%M")
    for number, label in enumerate(("09:30", "10:31", "13:01", "14:01"), 1):
        opens = bars[at == label].set_index(bars.loc[at == label, "timestamp"].dt.normalize())["open"].round(3)
        rows[f"h{number}_open"] = opens.reindex(rows["trade_date"]).to_numpy()
    return rows


#: the right function, for the two faults that replace it; the workers are forked, so they see it
_ONE: dict = {}


def _keep_rejected(job, **options):
    rows = _ONE["hourly"]((job[0], job[1].assign(quality_status="OK")), **options)
    return rows.assign(quality_status=job[1]["quality_status"].astype(str).to_numpy())


def _drop_a_row(job, **options):
    return _ONE["hourly"](job, **options).iloc[1:]


def _replaced(function):
    def plant(mp, script):
        mp.setitem(_ONE, "hourly", script.one_hourly)
        mp.setattr(script, "one_hourly", function)
    return plant


FAULTS = {
    "wrong bar edge": (_edges((0, 60), (60, 121), (121, 181), (181, 241)), {"2"}),
    "auction in no bar": (_edges((1, 61), (61, 121), (121, 181), (181, 241)), {"1", "2"}),
    "last minute dropped": (_edges((0, 61), (61, 121), (121, 181), (181, 240)), {"1", "2"}),
    "bars shifted by one": (_edges((1, 62), (62, 122), (122, 182), (182, 241)), {"1", "2"}),
    "high taken from closes": (_minutes_changed(lambda b: b.assign(high=b["close"])), {"1", "2"}),
    "low taken from opens": (_minutes_changed(lambda b: b.assign(low=b["open"])), {"1", "2"}),
    "volume in lots": (_minutes_changed(lambda b: b.assign(volume=b["volume"] / 100)), {"1", "2"}),
    "amount of another unit": (_minutes_changed(lambda b: b.assign(turnover=b["turnover"] / 1000)), {"1", "2"}),
    "prices of one decimal": (_minutes_changed(lambda b: b.round({"open": 1, "close": 1, "high": 1, "low": 1})), {"1", "2"}),
    "a later day leaking in": (_rows_changed(_later_day), {"2", "3"}),     # its day leaves the range, so gate 1 sees no value
    "price carried into an empty bar": (_rows_changed(_carried), {"1", "2"}),
    "open of a minute without a trade": (_rows_changed(_any_minute), {"2"}),
    "values of a rejected day": (_replaced(_keep_rejected), {"1", "2"}),
    "a stock-day dropped": (_replaced(_drop_a_row), {"1", "2"}),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_a_planted_fault_is_caught_and_leaves_no_manifest(script, tmp_path, monkeypatch, fault) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    plant, caught = FAULTS[fault]
    plant(monkeypatch, script)
    assert script.main(["build", *options]) == 0
    assert script.main(["check", *options]) == 4
    assert caught <= _failed(out), _checks(out)["gates"]
    assert not (out / "hourly_manifest.json").exists()


def test_a_leak_that_only_the_cut_days_see(script, tmp_path, monkeypatch) -> None:
    """A change that depends on how many days are read: the table and the rebuilt days are no longer the same bits."""
    options, out = _store(script, tmp_path, monkeypatch)
    right = M.hour_bars
    monkeypatch.setattr(M, "hour_bars", lambda bars: right(bars).assign(h1_amount=lambda r: r["h1_amount"] * (1 + 1e-12 * len(r))))
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert _failed(out) == {"3"} and _checks(out)["gates"]["3 cut days"]["2016-08-31"]["differences"] == {"h1_amount": 6}


def test_a_later_failure_takes_the_manifest_away(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    monkeypatch.setattr(script, "MIN_UNIVERSE", 1.01)
    assert script.main(["check", *options]) == 4 and _failed(out) == {"5"}
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    assert manifest["quality_status"] == "failed"
    assert manifest["warnings"] == ["coverage_of_the_scoring_universe_too_low", "gate_4_extreme_values_not_read"]
    monkeypatch.setattr(script, "CUT_DAYS", ("2016-08-31", "2025-01-02"))        # a day outside the range is not passed
    assert script.main(["check", *options]) == 4 and "3" in _failed(out) and not (out / "hourly_manifest.json").exists()
    assert len(list(out.glob("hourly_manifest.superseded_*.json"))) >= 1


#: (stock, day) -> (place, columns, above the day's high or below its low, by): two days two fen out, one a single fen
SPIKES = {("600000.SH", "2016-08-29"): (100, ("high",), "high", 0.02), ("000001.SZ", "2024-04-29"): (0, ("low",), "low", -0.02),
          ("300002.SZ", "2016-08-30"): (181, ("open", "high"), "high", 0.01)}


def _spike(bars, name, day):
    if (name, day) in SPIKES:
        place, columns, side, by = SPIKES[name, day]
        clean = bars.loc[bars["volume"] > 0, side]
        bars.loc[place, list(columns)] = round((clean.max() if side == "high" else clean.min()) + by, 2)
    return bars


def _status(out) -> dict:
    rows = pd.read_parquet(out / "hourly.parquet")
    return {(r.symbol, f"{r.trade_date:%Y-%m-%d}"): r.quality_status for r in rows.itertuples() if r.quality_status != "OK"}


def test_a_day_with_a_price_outside_the_panels_range_has_no_value_at_all(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch, edit=_spike)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    assert _status(out) == {("000001.SZ", "2024-04-29"): "OTHER_RANGE", ("600000.SH", "2016-08-29"): "OTHER_RANGE",
                            ("300002.SZ", "2016-09-01"): "OTHER_VOLUME"}
    rows = pd.read_parquet(out / "hourly.parquet").set_index(["symbol", "trade_date"])
    assert rows.loc[rows["quality_status"].ne("OK"), list(M.HOURLY)].isna().all(axis=None)
    kept = rows.loc[("300002.SZ", pd.Timestamp("2016-08-30"))]                      # one fen is no reason, and nothing is clipped
    clean = _minutes("2016-08-30", 21, base=25)
    assert kept["quality_status"] == "OK" and kept["h4_open"] == pytest.approx(round(clean["high"].max() + 0.01, 2), abs=1e-9)
    assert (out / "set_aside.csv").read_text() == "symbol,trade_date\n600000.SH,2016-08-29\n000001.SZ,2024-04-29\n"
    one, two, three, _, five, six = _checks(out)["gates"].values()
    assert one["days set aside"] == 2 and one["days not accepted"] == 3 and one["accepted days"] == 15
    assert six["days set aside"] == 2 and six["accepted days with a price more than one fen outside the panel's range"] == 0
    assert two["days set aside by the table"] == 2 and two["set aside by this program too"] == 2 and two["rows that differ"] == 0
    assert three["2024-04-30"]["passed"] and five["by year"]["2016"] == {"rows": 12, "covered": round(10 / 12, 4)}
    daily = pd.read_parquet(tmp_path / "data/u0/minute_1m/v1/intraday.parquet")
    assert daily["quality_status"].value_counts().to_dict() == {"OK": 17, "OTHER_VOLUME": 1}   # the daily statistics stay
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    assert manifest["extra"]["set_aside"]["days"] == 2 and manifest["extra"]["set_aside"]["sha256"] == script.hash_file(out / "set_aside.csv")
    assert manifest["extra"]["rows_by_status"]["OTHER_RANGE"] == 2 and any(w.startswith("days_set_aside OTHER_RANGE: 2 ") for w in manifest["warnings"])


def test_days_set_aside_that_the_sample_misses_are_recomputed_too(script, tmp_path, monkeypatch) -> None:
    import u0_hourly_second

    for name, value in (("PER_YEAR", 1), ("OF_DELISTED", 0), ("OF_REJECTED", 0)):
        monkeypatch.setattr(u0_hourly_second, name, value)
    options, out = _store(script, tmp_path, monkeypatch, edit=_spike)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    two = _checks(out)["gates"]["2 a second program"]
    assert two["stock-days"] == 2 and two["of them recomputed beside the sample"] >= 1 and two["set aside by this program too"] == 2


def _only_first_hour(mp, script):
    mp.setattr(M, "HOURLY_PRICES", ("h1_open", "h1_high", "h1_low", "h1_close"))


def _clipped(job, **options):
    """The panel's price takes the place of the minutes'."""
    symbol, days = job
    rows = _ONE["hourly"]((symbol, days.assign(panel_low=-np.inf, panel_high=np.inf)), **options)
    for name in M.HOURLY_PRICES:
        rows[name] = np.clip(rows[name].to_numpy(), days["panel_low"].to_numpy(), days["panel_high"].to_numpy())
    return rows


def _volumes_kept(job, **options):
    """A day set aside keeps its volumes."""
    symbol, days = job
    rows = _ONE["hourly"](job, **options)
    whole = _ONE["hourly"]((symbol, days.assign(panel_low=-np.inf, panel_high=np.inf)), **options)
    for name in M.HOURLY:
        if name.endswith(("volume", "amount")):
            rows[name] = whole[name].to_numpy()
    return rows


@pytest.mark.parametrize(("plant", "caught"), [
    (lambda mp, script: mp.setattr(M, "outside_range", lambda hours, low, high: np.zeros(len(hours), bool)), {"2", "6"}),
    (_only_first_hour, {"2"}), (lambda mp, script: mp.setattr(M, "RANGE_TOL", 0.03), {"2"}),
    (lambda mp, script: mp.setattr(M, "RANGE_TOL", 0.001), {"2"}), (_replaced(_clipped), {"1", "2"}), (_replaced(_volumes_kept), {"1", "2"})],
    ids=["no range rule", "first hour only", "tolerance too wide", "tolerance too narrow", "the panel's price filled in", "volumes of a day set aside"])
def test_a_planted_fault_of_the_range_rule_is_caught(script, tmp_path, monkeypatch, plant, caught) -> None:
    options, out = _store(script, tmp_path, monkeypatch, edit=_spike)
    plant(monkeypatch, script)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert caught <= _failed(out), _checks(out)["gates"]


def test_a_list_of_days_set_aside_that_is_not_the_tables_fails(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch, edit=_spike)
    assert script.main(["build", *options]) == 0
    (out / "set_aside.csv").write_text("symbol,trade_date\n600000.SH,2016-08-29\n")
    assert script.main(["check", *options]) == 4 and _failed(out) == {"6"}
    assert _checks(out)["gates"]["6 no accepted day leaves the panel's range, no row is late"]["set aside in the table and not in the list, or the reverse"] == 2
    manifest = json.loads((out / "hourly_manifest.json").read_text())           # no other gate and no PIT count says so
    assert manifest["quality_status"] == "failed" and manifest["pit_violation_count"] == 0


def _gate_one(out) -> dict:
    """The counts of gate 1 that are not zero and should be."""
    gate = next(iter(_checks(out)["gates"].values()))
    counted = ("passed", "rows", "accepted days", "days not accepted", "days set aside", "raw files hashed", "bars", "bars without a trade",
               "bars with open or close outside high and low", "bars with open or close outside high and low, by year")
    return {name: value for name, value in gate.items() if name not in counted and value}


def _one_more(column):
    def edit(table):
        table.loc[table.index[table["quality_status"].eq("OK")][0], column] *= 1.001
    return edit


@pytest.mark.parametrize("column", ["volume", "amount"])
def test_gate_one_compares_with_the_daily_table(script, tmp_path, monkeypatch, column) -> None:
    options, out = _store(script, tmp_path, monkeypatch, daily_edit=_one_more(column))
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert _gate_one(out) == {f"{column} not the daily table's": 1} and not (out / "hourly_manifest.json").exists()


def test_gate_one_counts_amount_in_a_bar_without_volume(script, tmp_path, monkeypatch) -> None:
    def money_without_shares(bars, name, day):
        if (name, day) == ("000001.SZ", "2016-08-31"):                              # the halted afternoon
            bars.loc[150, "turnover"] = 500.0
        return bars
    options, out = _store(script, tmp_path, monkeypatch, edit=money_without_shares)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert _gate_one(out) == {"bars without volume and with amount": 1}


def _twice(job, **options):
    rows = _ONE["hourly"](job, **options)
    return pd.concat([rows.iloc[:1], rows], ignore_index=True)


def _another_source(job, **options):
    return _ONE["hourly"](job, **options).assign(source="another")


@pytest.mark.parametrize(("function", "counts"), [(_twice, {"rows twice": 3}), (_another_source, {"status or provenance not the daily table's": 18})],
                         ids=["rows twice", "another source"])
def test_gate_one_counts_doubled_rows_and_other_provenance(script, tmp_path, monkeypatch, function, counts) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    _replaced(function)(monkeypatch, script)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert counts.items() <= _gate_one(out).items()


def test_gate_one_does_not_pass_without_an_accepted_day(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch, panel_edit=lambda panel: panel.update(panel[["volume"]] * 3))
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    gate = next(iter(_checks(out)["gates"].values()))
    assert gate["accepted days"] == 0 and not gate["passed"] and not _gate_one(out)


def test_a_file_of_minutes_that_is_not_the_manifests_fails_gate_one(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    path = tmp_path / "raw/SH/600000.parquet"
    pd.read_parquet(path).to_parquet(path, index=False, compression="gzip")          # the same minutes in other bytes
    assert script.main(["check", *options]) == 4 and _gate_one(out) == {"raw files that are not the raw manifest's": 1}


def test_an_infinite_number_in_the_table_is_caught(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    rows = pd.read_parquet(out / "hourly.parquet")
    rows.loc[[0, 7], "h2_open"] = np.inf                                             # no other check looks at this column
    rows.to_parquet(out / "hourly.parquet", index=False)
    assert script.main(["check", *options]) == 4 and {"1", "2", "6"} <= _failed(out)
    assert _gate_one(out) == {"values that are infinite": 2}
    assert _checks(out)["gates"]["2 a second program"]["rows that differ"] == 2


def test_another_status_on_a_day_without_values_is_seen_by_both_programs(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    rows = pd.read_parquet(out / "hourly.parquet")
    rows.loc[rows["quality_status"].eq("OTHER_VOLUME"), "quality_status"] = "NOT_IN_PANEL"
    rows.to_parquet(out / "hourly.parquet", index=False)
    assert script.main(["check", *options]) == 4 and {"1", "2"} <= _failed(out)
    assert _checks(out)["gates"]["2 a second program"]["rows that differ"] == 1


def test_an_accepted_day_that_has_no_panel_row_at_the_check_is_counted(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    whole = script.panel_rows
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: whole(data, start, end, columns).iloc[1:])
    monkeypatch.setattr(script, "CUT_DAYS", ())                                      # the cut days would stop on the same row
    assert script.main(["check", *options]) == 4 and _failed(out) == {"6"}
    assert _checks(out)["gates"]["6 no accepted day leaves the panel's range, no row is late"]["accepted days without a panel row"] == 1


def test_a_folder_that_has_no_list_is_left_as_it_is(script, tmp_path, monkeypatch) -> None:
    """A table of the first version of this program has no list; a check must not move what it holds."""
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    (out / "set_aside.csv").unlink()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(SystemExit, match="nothing is touched"):
        script.main(["check", *options])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_gate_two_does_not_pass_on_an_empty_sample(script, tmp_path, monkeypatch) -> None:
    import u0_hourly_second

    for name in ("PER_YEAR", "OF_DELISTED", "OF_REJECTED"):
        monkeypatch.setattr(u0_hourly_second, name, 0)
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4 and _failed(out) == {"2"}


def test_gate_three_needs_all_its_sessions(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    monkeypatch.setattr(script, "CUT_SESSIONS", 4)                                   # the first cut day has three
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4 and _failed(out) == {"3"}
    three = _checks(out)["gates"]["3 cut days"]
    assert three["2016-08-31"] == {**three["2016-08-31"], "sessions": 3, "differences": {}, "passed": False} and three["2024-04-30"]["passed"]


def test_gate_five_needs_every_year(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path / "gap", monkeypatch)
    monkeypatch.setattr(script, "required_years", _ONE["years"])                    # 2017-2023 have no row
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4 and _failed(out) == {"5"}
    five = _checks(out)["gates"]["5 coverage of the scoring universe"]
    assert five["years without a row"] == list(range(2017, 2024)) and list(_ONE["years"]("2025-08-29")) == list(range(2016, 2026))

    def none_in_2024(panel):
        panel.loc[panel["trade_date"].dt.year.eq(2024), "volume"] *= 3
    monkeypatch.setattr(script, "required_years", lambda end: (2016, 2024))
    options, out = _store(script, tmp_path / "low", monkeypatch, panel_edit=none_in_2024)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4 and _failed(out) == {"5"}
    by_year = _checks(out)["gates"]["5 coverage of the scoring universe"]["by year"]
    assert by_year["2016"]["covered"] > 0.9 and by_year["2024"]["covered"] == 0


def test_gate_five_counts_the_scoring_universe_only(script, tmp_path, monkeypatch) -> None:
    def marks(panel):
        panel.loc[0, "is_st"] = True
        panel.loc[1, "delisting_writeoff"] = True
    options, out = _store(script, tmp_path, monkeypatch, panel_edit=marks, listed=[("300002.SZ", "2016-08-01")])
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    by_year = _checks(out)["gates"]["5 coverage of the scoring universe"]["by year"]
    # 12 rows of 2016: one ST, one written off, the four of a stock listed less than 60 sessions before
    assert by_year == {"2016": {"rows": 6, "covered": 1.0}, "2024": {"rows": 6, "covered": 1.0}}


def test_the_extreme_prices_are_the_farthest_in_either_direction(script, tmp_path, monkeypatch) -> None:
    def low_auction(bars, name, day):
        if (name, day) == ("600000.SH", "2016-08-31"):
            bars.loc[0, ["open", "low"]] = bars["close"].iloc[-1] - 6
        return bars
    monkeypatch.setattr(script, "EXTREMES", 1)
    options, out = _store(script, tmp_path, monkeypatch, edit=low_auction, moved=[("600000.SH", "2016-08-31", "low", -10.0)])
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    listed = _checks(out)["gates"]["4 extreme values"]["price of a bar to the day's close"]
    assert [(r["symbol"], r["trade_date"], r["column"]) for r in listed] in ([("600000.SH", "2016-08-31", "h1_open")],
                                                                            [("600000.SH", "2016-08-31", "h1_low")])
    assert listed[0]["ratio"] < -0.15


def test_a_row_that_is_known_too_late_is_counted(script, tmp_path, monkeypatch) -> None:
    def late(table):
        table.loc[table["trade_date"].eq("2016-08-29") & table["symbol"].eq("600000.SH"), "available_at"] += pd.Timedelta(hours=2)
    options, out = _store(script, tmp_path, monkeypatch, daily_edit=late)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4 and _failed(out) == {"6"}
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    assert manifest["pit_violation_count"] == 1 and manifest["quality_status"] == "failed"
    assert json.loads((out / "gates.json").read_text())["passed"] is False


def test_a_daily_table_that_is_not_its_manifests_is_refused(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    path = tmp_path / "data/u0/minute_1m/v1/intraday.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="not the table its manifest describes"):
        script.main(["build", *options])
    assert not out.exists()


def test_an_accepted_day_without_a_trade_stops_the_build_and_the_next_one_says_what_to_do(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    path = tmp_path / "raw/SH/600000.parquet"
    bars = pd.read_parquet(path)
    bars.loc[bars["timestamp"].dt.normalize().eq("2016-08-29"), ["volume", "turnover"]] = 0.0
    bars.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="accepted day without a trade"):
        script.main(["build", *options])
    assert not (out / "hourly.parquet").exists() and list(out.glob("*.part"))
    with pytest.raises(SystemExit, match=f"delete {out} and start again"):
        script.main(["build", *options])
    with pytest.raises(SystemExit, match="holds no table of this program"):
        script.main(["check", *options])


def test_a_check_that_stops_halfway_leaves_no_verdict(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    assert (out / "hourly_manifest.json").exists()
    (tmp_path / "raw/SZ/000001.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        script.main(["check", *options])
    assert not any((out / name).exists() for name in ("hourly_manifest.json", "gates.json", "checks.json"))
    assert {p.name.split(".")[0] for p in out.glob("*.superseded_*.json")} == {"hourly_manifest", "gates", "checks", "extremes"}


def test_two_checks_of_one_table_do_not_run_at_once(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    before = (out / "gates.json").read_bytes()
    with (out / "check.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another check"):
            script.main(["check", *options])
    assert (out / "gates.json").read_bytes() == before and script.main(["check", *options]) == 0


def _read(script, out, path, change=None, **top):
    """A causes file with a cause for every value of the lists, and what ``change`` does to it."""
    lists = json.loads((out / "extremes.json").read_text())
    values = [{"list": kind, "symbol": row["symbol"], "trade_date": row["trade_date"], "cause": "made up", "explained": True}
              for kind, name in script.LISTS.items() for row in lists[name]]
    if change:
        change(values)
    path.write_text(json.dumps({"table_sha256": script.hash_file(out / "hourly.parquet"),
                                "extremes_sha256": script.hash_file(out / "extremes.json"), "values": values, **top}))
    return path


def _checked(script, tmp_path, monkeypatch, **store):
    options, out = _store(script, tmp_path, monkeypatch, **store)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 0
    return options, out


def _gates(out) -> dict:
    return json.loads((out / "gates.json").read_text())


def test_every_gate_is_true_only_after_the_extreme_values_were_read(script, tmp_path, monkeypatch) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    before = _gates(out)
    assert before["passed"] is False and before["gates"]["4 extreme values"]["passed"] is None
    causes = _read(script, out, tmp_path / "causes.json")
    number = len(json.loads(causes.read_text())["values"])
    assert number and script.main(["gates", *options, "--causes", str(causes)]) == 0
    after = _gates(out)
    four = after["gates"]["4 extreme values"]
    assert after["passed"] is True and [gate["passed"] for gate in after["gates"].values()] == [True] * 6 and after["table"] == before["table"]
    assert four["values_read"] == number and four["unexplained"] == [] and four["causes_sha256"] == script.hash_file(causes)
    with pytest.raises(SystemExit, match="has been read"):
        script.main(["gates", *options, "--causes", str(causes)])
    assert script.main(["check", *options]) == 0 and _gates(out)["passed"] is False      # a new check, not yet read


def test_one_value_without_an_explanation_fails_gate_four(script, tmp_path, monkeypatch) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    causes = _read(script, out, tmp_path / "causes.json", change=lambda values: values[-1].update(cause="nothing found", explained=False))
    assert script.main(["gates", *options, "--causes", str(causes)]) == 4
    said = _gates(out)
    assert said["passed"] is False and said["gates"]["4 extreme values"]["passed"] is False
    assert len(said["gates"]["4 extreme values"]["unexplained"]) == 1


def _no_entry(values):
    values.pop()


def _empty_cause(values):
    values[0]["cause"] = "  "


def _no_verdict(values):
    values[0]["explained"] = "yes"


def _one_twice(values):
    values.append(values[0])


def _another_stock(values):
    values[0]["symbol"] = "600519.SH"


@pytest.mark.parametrize(("change", "top", "said"), [
    (_no_entry, {}, "missing"), (_empty_cause, {}, "are wanted"), (_no_verdict, {}, "are wanted"), (_one_twice, {}, "not in the lists"),
    (_another_stock, {}, "missing"), (None, {"table_sha256": "0" * 64}, "another table"), (None, {"extremes_sha256": "0" * 64}, "another table")],
    ids=["a value without an entry", "an empty cause", "explained is not a truth value", "a value twice", "a value of no list",
         "causes of another table", "causes of another list"])
def test_causes_that_do_not_fit_are_refused(script, tmp_path, monkeypatch, change, top, said) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    before = (out / "gates.json").read_bytes()
    causes = _read(script, out, tmp_path / "causes.json", change=change, **top)
    with pytest.raises(SystemExit, match=said):
        script.main(["gates", *options, "--causes", str(causes)])
    assert (out / "gates.json").read_bytes() == before


@pytest.mark.parametrize("name", ["hourly.parquet", "extremes.json"])
def test_a_table_or_list_changed_after_the_check_is_not_signed(script, tmp_path, monkeypatch, name) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    if name.endswith("parquet"):
        pd.read_parquet(out / name).iloc[1:].to_parquet(out / name, index=False)
    else:
        lists = json.loads((out / name).read_text())
        (out / name).write_text(json.dumps({key: rows[:1] for key, rows in lists.items()}))
    causes = _read(script, out, tmp_path / "causes.json")                                # written for what is there now
    with pytest.raises(SystemExit, match="not the one that gates.json names"):
        script.main(["gates", *options, "--causes", str(causes)])


def test_a_failed_gate_stays_failed_when_the_values_are_read(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    monkeypatch.setattr(script, "MIN_UNIVERSE", 1.01)
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert script.main(["gates", *options, "--causes", str(_read(script, out, tmp_path / "causes.json"))]) == 4
    said = _gates(out)
    assert said["passed"] is False and said["gates"]["4 extreme values"]["passed"] is True


def test_bars_that_leave_their_own_high_and_low_are_counted_by_year(script, tmp_path, monkeypatch) -> None:
    def close_below_low(bars, name, day):
        if (name, day) in (("600000.SH", "2016-08-30"), ("000001.SZ", "2024-04-29")):
            hour = bars.iloc[:61]
            bars.loc[60, "close"] = round(hour.loc[hour["volume"] > 0, "low"].min() - 0.01, 2)   # within a fen of the day's low
        return bars
    options, out = _checked(script, tmp_path, monkeypatch, edit=close_below_low)
    one = _checks(out)["gates"]["1 the bars add up to the minutes"]
    assert one["passed"] and one["bars with open or close outside high and low"] == 2
    assert one["bars with open or close outside high and low, by year"] == {"2016": 1, "2024": 1}
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    assert manifest["extra"]["bars_outside_own_high_and_low"] == {"bars": 2, "by_year": {"2016": 1, "2024": 1}}
    assert any(w.startswith("bars_with_open_or_close_outside_high_and_low: 2 ") for w in manifest["warnings"])


def test_a_file_of_minutes_for_which_the_raw_manifest_has_no_sha256_fails_gate_one(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    raw = tmp_path / "raw/manifest.json"
    said = json.loads(raw.read_text())
    del said["files"]["data/stock_1m/SH/600000.parquet"]["sha256"]
    raw.write_text(json.dumps(said))
    path = tmp_path / "data/u0/minute_1m/v1/intraday_manifest.json"
    daily = json.loads(path.read_text())
    daily["extra"]["raw_manifest_sha256"] = script.hash_file(raw)
    path.write_text(json.dumps(daily))
    assert script.main(["build", *options]) == 0 and script.main(["check", *options]) == 4
    assert _gate_one(out) == {"raw files that are not the raw manifest's": 1}


def test_a_table_that_changes_while_the_gates_run_gets_no_verdict(script, tmp_path, monkeypatch) -> None:
    options, out = _store(script, tmp_path, monkeypatch)
    assert script.main(["build", *options]) == 0
    right = script.panel_gates

    def and_the_table_is_written_again(raw, data, table, start, end):
        found = right(raw, data, table, start, end)
        pd.read_parquet(table).to_parquet(table, index=False, compression="gzip")
        return found
    monkeypatch.setattr(script, "panel_gates", and_the_table_is_written_again)
    with pytest.raises(SystemExit, match="changed while the gates ran"):
        script.main(["check", *options])
    assert not any((out / name).exists() for name in ("hourly_manifest.json", "gates.json", "checks.json", "extremes.json"))


def test_the_second_program_reads_no_panel_row_after_the_last_day(script, tmp_path) -> None:
    """The panel files go on into the quarantined window."""
    import u0_hourly_second

    days = pd.to_datetime(["2015-12-31", "2016-01-04", "2025-08-29", "2025-09-01"])
    panel = pd.DataFrame({"symbol": "600000.SH", "trade_date": days, "low": 1.0, "high": 2.0})
    for name in ("old", "new"):
        panel.to_parquet(tmp_path / name, index=False)
    ranges = u0_hourly_second.panel_ranges({"2012-01-04": tmp_path / "old", "2016-01-04": tmp_path / "new"}, ["600000.SH"], "2025-08-29")
    assert sorted(day for _, day in ranges.index) == list(days[:3])


def _verdicts(out) -> tuple:
    manifest = json.loads((out / "hourly_manifest.json").read_text())
    return _gates(out)["passed"], _checks(out)["passed"], manifest["quality_status"], manifest


def test_no_file_looks_passed_before_the_values_are_read_and_all_say_the_same_after(script, tmp_path, monkeypatch) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    gates, checks, status, manifest = _verdicts(out)
    assert (gates, checks, status) == (False, False, "unknown") and manifest["extra"]["gates"]["4 extreme values"] is None
    assert script.main(["gates", *options, "--causes", str(_read(script, out, tmp_path / "causes.json"))]) == 0
    gates, checks, status, manifest = _verdicts(out)
    assert (gates, checks, status, manifest["warnings"]) == (True, True, "passed", [])
    assert manifest["extra"]["gates"]["4 extreme values"] is True and manifest["extra"]["checks_sha256"] == script.hash_file(out / "checks.json")
    assert _checks(out)["gates"]["4 extreme values"] == _gates(out)["gates"]["4 extreme values"]


def test_a_value_that_is_not_explained_leaves_all_three_not_passed(script, tmp_path, monkeypatch) -> None:
    options, out = _checked(script, tmp_path, monkeypatch)
    causes = _read(script, out, tmp_path / "causes.json", change=lambda values: values[0].update(explained=False))
    assert script.main(["gates", *options, "--causes", str(causes)]) == 4
    gates, checks, status, manifest = _verdicts(out)
    assert (gates, checks, status) == (False, False, "failed")
    assert manifest["warnings"] == ["gate_4_extreme_values_not_explained"] and manifest["extra"]["gates"]["4 extreme values"] is False


def test_hourly_bars_of_a_quarantined_range_are_not_built(script, tmp_path) -> None:
    with pytest.raises(ValueError, match="(?i)quarantine"):
        script.main(["build", "--hourly", "--raw", str(tmp_path), "--data", str(tmp_path), "--out", str(tmp_path / "out"),
                     "--start", "2025-01-02", "--end", "2025-09-30"])
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        script.main(["fetch", "--hourly"])
