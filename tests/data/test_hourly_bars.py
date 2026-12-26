"""Hourly bars (ALPHA_C38 sections 2 and 3): made-up minutes with known answers, the table, its gates and planted faults."""
from __future__ import annotations

import ast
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
    return u0_minute_bars


#: (stock, day) -> places without a trade: a bar that starts and ends with quiet minutes, a halted afternoon on a cut day
#: whose next day trades again, and an hour without a trade
QUIET = {(0, 1): (0, 61, 62, 120, 121, 240), (1, 2): tuple(range(121, 241)), (2, 4): tuple(range(61, 121))}
REJECTED = (2, 3)                                    # 300002.SZ on 2016-09-01 is another session than the panel's


def _store(script, tmp_path, monkeypatch, shuffle=False, moved=()):
    raw, data = tmp_path / "raw", tmp_path / "data"
    files, panel = {}, []
    for k, name in enumerate(NAMES):
        code, exchange = name.split(".")
        days = [_minutes(day, 10 * k + i, QUIET.get((k, i), ()), base=20 + 5 * i) for i, day in enumerate(DAYS)]
        bars = pd.concat(days, ignore_index=True)
        for column in ("open", "high", "low", "close"):
            bars[column] = bars[column].astype(np.float32).astype(float)         # as the source keeps them
        (raw / exchange).mkdir(parents=True, exist_ok=True)
        (bars.sample(frac=1, random_state=k) if shuffle else bars).to_parquet(raw / exchange / f"{code}.parquet", index=False)
        files[f"data/stock_1m/{exchange}/{code}.parquet"] = {}
        for i, one in enumerate(days):
            traded = one[one["volume"] > 0]
            panel.append({"symbol": name, "trade_date": pd.Timestamp(DAYS[i]), "low": traded["low"].min(), "high": traded["high"].max(),
                          "close": traded["close"].iloc[-1], "volume": one["volume"].sum() * (2 if (k, i) == REJECTED else 1),
                          "amount": one["turnover"].sum(), "is_st": False, "is_suspended": False, "buy_excluded": False, "delisting_writeoff": False})
    order = list(files)[::-1] if shuffle else list(files)
    (raw / "manifest.json").write_text(json.dumps({"files": {name: {} for name in order}, "source": "somewhere",
                                                   "retrieved_at": "2026-12-25T00:00:00Z", "license": "x", "providers": "y"}))
    panel = pd.DataFrame(panel)
    for name, day, column, by in moved:              # the daily panel saw a price that the minutes did not
        panel.loc[panel["symbol"].eq(name) & panel["trade_date"].eq(day), column] += by
    (data / "u0/pit").mkdir(parents=True)
    pd.DataFrame({"symbol": NAMES, "listing_date": pd.Timestamp("2015-01-05"),
                  "delisting_date": [pd.NaT, pd.Timestamp("2025-01-01"), pd.NaT]}).to_parquet(data / "u0/security_master.parquet")
    calendar = pd.bdate_range("2015-01-01", "2024-12-31")
    pd.DataFrame({"trade_date": calendar, "is_open": True}).to_parquet(data / "u0/pit/trading_calendar.parquet")
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: panel[columns].copy())
    monkeypatch.setattr(script, "panel_hashes", lambda data: {"panel from 2016-01-04": "its sha256"})
    options = ["--raw", str(raw), "--data", str(data), "--start", "2016-01-04", "--end", "2024-04-30", "--workers", "2"]
    assert script.main(["build", *options, "--out", str(data / "u0/minute_1m/v1")]) == 0
    if shuffle:                                      # the daily table in another order, with its manifest
        path = data / "u0/minute_1m/v1/intraday.parquet"
        pd.read_parquet(path).sample(frac=1, random_state=3).to_parquet(path, index=False)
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
    one, two, three, four, five = said["gates"].values()
    assert one["rows"] == 18 and one["accepted days"] == 17 and one["days not accepted"] == 1 and one["bars"] == 68 and one["bars without a trade"] == 3
    assert two["stock-days"] == 18 and two["of stocks delisted later"] == 6 and two["not accepted"] == 1 and two["values"] == 18 * 24
    assert three["2016-08-31"]["sessions"] == 2 and three["2016-08-31"]["rows"] == 6 and three["2024-04-30"]["differences"] == {}
    assert three["2024-04-30"]["sha256"] == script.hash_file(out / "cut_2024-04-30.parquet")
    shares = four["share of a bar in the day's volume, one stock a date"]
    assert four["passed"] is None and len(four["price of a bar to the day's close"]) == 17 and all(r["reason"] for r in shares)
    assert [r["trade_date"] for r in shares][:1] == ["2016-08-31"] and len({r["trade_date"] for r in shares}) == len(shares) == 6
    assert four["stock-days with all volume in one bar"] == {"count": 0, "dates with most": {}}
    against = said["minutes against the daily panel"]
    assert against["a price outside the panel's range by more than a tick"] == 0 and list(against["by exchange and year"]) == [
        "SH 2016", "SH 2024", "SZ 2016", "SZ 2024"]
    assert all(one[side]["days"] == 0 and one[side]["median bp"] is None for one in against["by exchange and year"].values() for side in ("highest", "lowest"))
    assert manifest["warnings"] == [] and manifest["extra"]["second_program"] == {"stock_days": 18, "seed": 38, "drawing": two["drawing"]}
    assert two["drawing"].startswith("40 stock-days of every year") and manifest["extra"]["daily_table_sha256"] in manifest["extra"]["cut_days"]
    assert five["by year"]["2016"] == {"rows": 12, "covered": 0.9167} and five["by year"]["2024"] == {"rows": 6, "covered": 1.0}   # the rejected day
    assert five["stocks delisted later"] == {"rows": 6, "covered": 1.0}
    assert manifest["row_count"] == 18 and manifest["quality_status"] == "passed" and manifest["column_count"] == 31 and manifest["pit_violation_count"] == 0
    assert manifest["extra"]["file_sha256"] == script.hash_file(out / "hourly.parquet") == said["tables"]["hourly bars"]
    assert manifest["extra"]["gates"]["3 cut days"] is True and manifest["start_date"] == "2016-01-04" and manifest["extra"]["license"] == "x"
    with pytest.raises(FileExistsError):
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
    assert [w.split(",")[0] for w in manifest["warnings"]] == [f"minute_prices_short_of_the_daily_panel {key}" for key in ("SH 2016", "SZ 2024")]
    assert "highest on 25.00% (1 days" in manifest["warnings"][0] and manifest["quality_status"] == "warning"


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
    "a later day leaking in": (_rows_changed(_later_day), {"1", "2", "3"}),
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
    assert manifest["quality_status"] == "failed" and manifest["warnings"] == ["coverage_of_the_scoring_universe_too_low"]
    monkeypatch.setattr(script, "CUT_DAYS", ("2016-08-31", "2025-01-02"))        # a day outside the range is not passed
    assert script.main(["check", *options]) == 4 and "3" in _failed(out) and not (out / "hourly_manifest.json").exists()
    assert len(list(out.glob("hourly_manifest.superseded_*.json"))) >= 1


def test_hourly_bars_of_a_quarantined_range_are_not_built(script, tmp_path) -> None:
    with pytest.raises(ValueError, match="(?i)quarantine"):
        script.main(["build", "--hourly", "--raw", str(tmp_path), "--data", str(tmp_path), "--out", str(tmp_path / "out"),
                     "--start", "2025-01-02", "--end", "2025-09-30"])
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        script.main(["fetch", "--hourly"])
