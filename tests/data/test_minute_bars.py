"""Minute bars: the statistics of a session by hand, sessions that do not count, and a table that is checked against the panel."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.data.ashare import minute_bars as M

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LABELS = np.r_[570:691, 781:901]                                                   # 09:30-11:30, 13:01-15:00


def _bars(day="2024-03-01", seed=0, quiet=()):
    """A session of 241 bars; minutes without a trade repeat the price before them, as the source does."""
    g = np.random.default_rng(seed)
    close = np.round(20 * np.exp(np.cumsum(g.normal(0, 2e-3, 241))), 2)
    volume = g.integers(1, 90, 241) * 100.0
    for i in quiet:
        volume[i], close[i] = 0.0, close[i - 1] if i else 7.77                      # yesterday's price where the auction had no trade
    return pd.DataFrame({"timestamp": pd.Timestamp(day) + pd.to_timedelta(LABELS, unit="min"), "close": close,
                         "volume": volume, "turnover": volume * close})


def _by_hand(b):
    """The definitions once more, minute by minute."""
    start = next(row.close for row in b.itertuples() if row.volume > 0)
    price = []
    for row in b.itertuples():
        price.append(row.close if row.volume > 0 else price[-1] if price else start)
    v, m = b["volume"].tolist(), b["turnover"].tolist()
    step = [np.log(price[i] / price[i - 1]) for i in range(1, 238)]                 # 09:31-14:57
    five = [np.log(price[i + 5] / price[i]) for i in range(0, 240, 5)]
    s2 = sum(x * x for x in five)
    centred = np.array(five) - np.mean(five)
    order = sorted((i for i in range(237) if v[i + 1] > 0), key=lambda i: -abs(step[i]) / v[i + 1] ** 0.5)
    chosen, total = [], 0.0
    for i in order:
        if total >= 0.2 * sum(v[1:238]):
            break
        chosen.append(i + 1)
        total += v[i + 1]
    average = lambda which: sum(price[i] * v[i] for i in which) / sum(v[i] for i in which)  # noqa: E731
    return {
        "auction_amount": m[0], "first_half_hour_amount": sum(m[1:31]), "last_half_hour_amount": sum(m[211:]), "closing_amount": sum(m[238:]),
        "rising_amount": sum(m[i + 1] for i in range(237) if step[i] > 0), "falling_amount": sum(m[i + 1] for i in range(237) if step[i] < 0),
        "busiest_amount": sum(sorted(m[1:238])[-24:]), "first_half_hour_ret": price[30] / price[0] - 1, "last_half_hour_ret": price[240] / price[210] - 1,
        "intraday_vol": s2 ** 0.5, "downside_share": sum(x * x for x in five if x < 0) / s2, "intraday_skew": 48 ** 0.5 * sum(x ** 3 for x in five) / s2 ** 1.5,
        "intraday_kurt": 48 * sum(x ** 4 for x in five) / s2 ** 2, "path_efficiency": abs(sum(five)) / sum(map(abs, five)),
        "largest_rise": max(five), "largest_fall": min(five),
        "intraday_drawdown": max(1 - price[j] / price[i] for i in range(241) for j in range(i, 241)),
        "intraday_runup": max(price[j] / price[i] - 1 for i in range(241) for j in range(i, 241)),
        "return_autocorr": sum(centred[1:] * centred[:-1]) / sum(centred ** 2),
        "minutes_at_high": price.count(max(price)) / 241, "minutes_at_low": price.count(min(price)) / 241, "quiet_minutes": v[1:238].count(0) / 237,
        "price_volume_corr": np.corrcoef(price[1:238], v[1:238])[0, 1], "move_volume_corr": np.corrcoef(np.abs(step), v[1:238])[0, 1],
        "smart_price": average(chosen) / average(range(1, 238)) - 1, "twap": np.mean(price)}


@pytest.mark.parametrize("quiet", [(), (0, 1, 2, 50, 51, 120, 239, 240), tuple(range(0, 238, 3))])
def test_the_statistics_of_a_session_by_hand(quiet) -> None:
    b = _bars(quiet=quiet)
    row, five = M.stock_days(b)
    hand = _by_hand(b)
    assert [*hand, "comovement"] == list(M.STATISTICS) and five.shape == (1, 48) and row["complete"].all()
    for name, value in hand.items():
        assert row[name].item() == pytest.approx(value, rel=1e-9, abs=1e-12), name
    traded = b[b["volume"] > 0]
    assert row[["volume", "amount", "low", "high", "close"]].iloc[0].tolist() == pytest.approx(
        [traded.volume.sum(), traded.turnover.sum(), traded.close.min(), traded.close.max(), traded.close.iloc[-1]])


def test_a_session_whose_price_never_moves_has_no_shape() -> None:
    b = _bars().assign(close=10.0)
    row = M.stock_days(b)[0].iloc[0]
    missing = {name for name in M.STATISTICS if name in row and pd.isna(row[name])}
    assert missing == {"downside_share", "intraday_skew", "intraday_kurt", "path_efficiency", "return_autocorr", "price_volume_corr", "move_volume_corr"}
    assert row["minutes_at_high"] == row["minutes_at_low"] == 1 and row["intraday_vol"] == row["smart_price"] == 0


def test_a_day_depends_on_its_own_bars_and_a_halted_day_is_left_out() -> None:
    days = [_bars("2024-03-01", 1), _bars("2024-03-04", 2).assign(volume=0.0, turnover=0.0), _bars("2024-03-05", 3, quiet=(0, 7))]
    whole, five = M.stock_days(pd.concat(days).sample(frac=1, random_state=0))
    assert whole["trade_date"].tolist() == [pd.Timestamp("2024-03-01"), pd.Timestamp("2024-03-05")]
    for i, one in enumerate((days[0], days[2])):
        alone, mine = M.stock_days(one)
        pd.testing.assert_frame_equal(alone, whole.iloc[[i]].reset_index(drop=True))
        np.testing.assert_array_equal(mine[0], five[i])


@pytest.mark.parametrize(("broken", "whole"), [
    (lambda b: b, True), (lambda b: b.drop(index=77), True), (lambda b: b.drop(index=[77, 78]), False), (lambda b: pd.concat([b, b.iloc[[5]]]), False),
    (lambda b: pd.concat([b, b.iloc[[240]].assign(timestamp=pd.Timestamp("2024-03-01 15:01"))]), False),
    (lambda b: pd.concat([b, b.iloc[[240]].assign(timestamp=pd.Timestamp("2024-03-01 12:00"))]), False),
    (lambda b: b.assign(volume=b["volume"].where(b.index != 9, -100.0)), False), (lambda b: b.assign(turnover=b["turnover"].where(b.index != 9, -1.0)), False),
    (lambda b: b.assign(close=b["close"].where(b.index != 9, 0.0)), False), (lambda b: b.assign(close=b["close"].where(b.index != 9, np.nan)), False)])
def test_a_session_counts_only_when_it_is_whole(broken, whole) -> None:
    assert M.stock_days(broken(_bars()))[0]["complete"].tolist() == [whole]


def test_comovement_is_measured_against_the_stocks_of_the_same_day() -> None:
    g = np.random.default_rng(3)
    five, day = g.normal(size=(7, 48)), np.array(["2024-03-04", "2024-03-01"] * 3 + ["2024-03-05"], dtype="datetime64[D]")
    five[2] = 0.0                                                                    # no move, no correlation; it still counts in the average
    out = M.comovement(day, five)
    for i in (0, 1, 3, 4, 5):
        assert out[i] == pytest.approx(np.corrcoef(five[i], five[day == day[i]].mean(0))[0, 1])
    assert np.isnan(out[2]) and out[6] == pytest.approx(1)                           # alone on its day


def test_a_row_that_is_not_the_panels_session_says_why() -> None:
    panel = pd.DataFrame([dict(symbol="600000.SH", trade_date=pd.Timestamp("2024-03-01"), low=9.9, high=10.1, close=10.0, volume=1000.0)])
    good = dict(symbol="600000.SH", trade_date=pd.Timestamp("2024-03-01"), low=9.89, high=10.1, close=10.0, volume=1005.0, amount=10050.0, complete=True)
    cases = {"OK": {}, "NOT_IN_PANEL": {"trade_date": pd.Timestamp("2024-03-04")}, "INCOMPLETE": {"complete": False}, "OTHER_VOLUME": {"volume": 1011.0},
             "OTHER_TURNOVER": {"amount": 11000.0}}
    rows = pd.DataFrame([good | change for change in cases.values()], index=range(5, 10))
    assert M.compare(rows, panel).to_dict() == dict(zip(range(5, 10), cases))
    for change in ({"low": 9.88}, {"high": 10.12}, {"close": 10.6}):
        assert M.compare(pd.DataFrame([good | change]), panel).tolist() == ["OTHER_PRICE"]
    assert M.compare(pd.DataFrame([good]), panel.assign(volume=0.0)).tolist() == ["NOT_IN_PANEL"]


@pytest.fixture()
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import u0_minute_bars

    return u0_minute_bars


def _store(script, tmp_path, monkeypatch):
    days, names = ["2016-03-01", "2016-03-02", "2024-03-01"], ["600000.SH", "000001.SZ", "300002.SZ"]
    raw, files, panel = tmp_path / "raw", {}, []
    for k, name in enumerate([*names, "159001.SZ"]):                                 # a fund is not read
        code, exchange = name.split(".")
        bars = pd.concat([_bars(day, 10 * k + i) for i, day in enumerate(days)])
        (raw / exchange).mkdir(parents=True, exist_ok=True)
        bars.to_parquet(raw / exchange / f"{code}.parquet")
        files[f"data/stock_1m/{exchange}/{code}.parquet"] = {}
        rows = M.stock_days(bars)[0]
        panel.append(rows[["trade_date", "low", "high", "close", "volume", "amount"]].assign(symbol=name, amount_measured=True))
    (raw / "manifest.json").write_text(json.dumps({"files": files, "source": "somewhere", "retrieved_at": "2026-12-25T00:00:00Z", "license": "x", "providers": "y"}))
    panel = pd.concat(panel[:3], ignore_index=True)
    data = tmp_path / "data"
    (data / "u0").mkdir(parents=True)
    pd.DataFrame({"symbol": names, "delisting_date": [pd.NaT, pd.Timestamp("2025-01-01"), pd.NaT]}).to_parquet(data / "u0/security_master.parquet")
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: panel[columns].copy())
    monkeypatch.setattr(script, "panel_hashes", lambda data: {"panel from 2016-01-04": "its sha256"})
    monkeypatch.setattr(script, "PERIODS", {"a": (2016, 2016), "b": (2024, 2024)})
    monkeypatch.setattr(script, "MIN_DELISTED_NAMES", 1)
    return raw, data, panel


def test_the_table_is_built_from_the_a_shares_and_checked_against_the_panel(script, tmp_path, monkeypatch) -> None:
    raw, data, panel = _store(script, tmp_path, monkeypatch)
    panel.loc[8, "volume"] *= 2                                                      # 300002.SZ on the last day is another session
    options = ["--raw", str(raw), "--data", str(data), "--out", str(tmp_path / "v1"), "--start", "2016-01-04", "--end", "2024-03-29", "--workers", "2"]
    assert script.main(["build", *options]) == 0
    rows = pd.read_parquet(tmp_path / "v1/intraday.parquet")
    assert len(rows) == 9 and set(rows["symbol"]) == set(panel["symbol"]) and rows["trade_date"].is_monotonic_increasing
    bad = rows["quality_status"].ne("OK")
    assert rows.loc[bad, ["symbol", "quality_status"]].to_numpy().tolist() == [["300002.SZ", "OTHER_VOLUME"]] and rows.loc[bad, "comovement"].isna().all()
    assert (rows["available_at"] - rows["trade_date"]).unique() == [pd.Timedelta(hours=21)] and rows.loc[~bad, "comovement"].notna().all()
    last = rows[rows["trade_date"].eq("2024-03-01") & ~bad].set_index("symbol")["comovement"]
    five = [M.stock_days(_bars("2024-03-01", 10 * k + 2))[1][0] for k in (0, 1)]     # the average holds the two usable sessions only
    assert last.loc[["600000.SH", "000001.SZ"]].tolist() == pytest.approx([np.corrcoef(x, sum(five))[0, 1] for x in five], rel=1e-5)
    assert json.loads((tmp_path / "v1/intraday_manifest.json").read_text())["extra"]["rows_by_status"] == {"OK": 8, "OTHER_VOLUME": 1}
    assert script.main(["check", *options]) == 4                                     # a year of an exchange with a third missing
    said = json.loads((tmp_path / "v1/checks.json").read_text())
    assert not said["gates"]["covered in every year"]["passed"]
    assert said["panels"] == {"panel from 2016-01-04": "its sha256"} and said["tables"] == {"minute bars": script.hash_file(tmp_path / "v1/intraday.parquet")}
    monkeypatch.setattr(script, "MIN_COVERED", 0.5)
    assert script.main(["check", *options]) == 0
    monkeypatch.setattr(script, "MIN_DELISTED_NAMES", 2)
    assert script.main(["check", *options]) == 4
    monkeypatch.setattr(script, "MIN_DELISTED_NAMES", 1)
    panel["amount"] *= 1.02
    assert script.main(["check", *options]) == 4
    with pytest.raises(FileExistsError):
        script.main(["build", *options])


def _tencent(bars, lots):
    """The answer for one session: running totals, 11:30 once more at 13:00, trading at the closing price after 15:00."""
    unit, total = 100 if lots else 1, bars[["volume", "turnover"]].cumsum()
    lines = [f"{at:%H%M} {close:.2f} {volume / unit:.0f} {turnover:.2f}" for at, close, volume, turnover in
             zip(bars["timestamp"], bars["close"], total["volume"], total["turnover"], strict=True)]
    lines.insert(121, "1300" + lines[120][4:])
    price, volume, turnover = bars["close"].iloc[-1], *total.iloc[-1]
    return {"date": f"{bars['timestamp'].iloc[0]:%Y%m%d}", "data": [*lines, f"1505 {price:.2f} {volume / unit + 7:.0f} {turnover + 7 * unit * price:.2f}"], "prec": "20.00"}


@pytest.mark.parametrize("lots", [True, False])
def test_the_live_answer_gives_the_same_bars(lots) -> None:
    days = [_bars("2024-03-01", 1, quiet=(5, 6)), _bars("2024-03-04", 2)]
    found = M.live_bars([_tencent(b, lots) for b in days] + [{"date": "20240305", "data": []}, {"date": "20240306", "data": ["0930 9.50 0 0.00"]}])
    pd.testing.assert_frame_equal(found, pd.concat(days, ignore_index=True), check_dtype=False, rtol=1e-6)
    assert M.live_bars([]).empty and M.stock_days(found)[0]["complete"].all()
    odd = _tencent(days[0], lots)
    odd["data"] = [" ".join([*line.split()[:3], f"{float(line.split()[3]) * 10:.2f}"]) for line in odd["data"]]
    with pytest.raises(ValueError, match="20240301.*unit of the volume"):
        M.live_bars([odd])


def test_the_capture_keeps_every_answer_and_compares_it_with_the_closing_prices(script, tmp_path) -> None:
    from quantagent.data.ashare.http import FetchOutcome
    names, asked, silent = [f"60000{i}.SH" for i in range(8)], [], set()
    bars = {name: [_bars(day, 10 * i + j) for j, day in enumerate(("2024-03-01", "2024-03-04"))] for i, name in enumerate(names)}
    for j, day in enumerate(("2024-03-01", "2024-03-04")):
        rows = [{"symbol": name, "trade_date": pd.Timestamp(day), "low": b["close"].min(), "high": b["close"].max(), "close": b["close"].iloc[-1],
                 "volume": b["volume"].sum(), "amount": b["turnover"].sum()} for name, both in bars.items() for b in [both[j]]]
        rows += [{**rows[0], "symbol": "920001.BJ"}, {**rows[0], "symbol": "600009.SH", "volume": 0.0}]           # not asked for
        folder = tmp_path / "u0/eod_snapshots/published" / day
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(folder / "daily_bars.parquet")

    class Client:
        def get_json(self, url, params):
            asked.append(params["code"])
            name = f"{params['code'][2:]}.SH"
            if name in silent:
                return FetchOutcome(False, url, "RATE_LIMITED", 501, error="HTTP 501")
            return FetchOutcome(True, url, "OK", 200, payload={"data": {params["code"]: {"data": [_tencent(b, True) for b in bars[name]]}}})
    out = tmp_path / "live"
    silent |= set(names[2:])
    assert script.capture(tmp_path, out, Client()) == 1 and len(asked) == 2 + script.MAX_FAILURES                  # it does not go on asking
    silent.clear()
    silent.add(names[7])
    assert script.capture(tmp_path, out, Client()) == 1 and asked[7:] == [f"sh{name[:6]}" for name in names[2:]]
    assert not (out / "checks.json").exists() and not list(out.rglob("*.part"))
    silent.clear()
    assert script.capture(tmp_path, out, Client()) == 0 and asked[13:] == ["sh600007"]
    kept = json.loads(gzip.decompress((out / "SH/600003.json.gz").read_bytes()))
    assert kept["data"] == [_tencent(b, True) for b in bars["600003.SH"]] and kept["retrieved_at"] and kept["source_endpoint"].startswith("https://")
    assert json.loads((out / "checks.json").read_text()) == {"passed": True, "covered": {"2024-03-01": 1.0, "2024-03-04": 1.0}, "not_compared": [], "others": []}
    wrong = pd.read_parquet(folder / "daily_bars.parquet")
    wrong.loc[0, "volume"] *= 2
    wrong.to_parquet(folder / "daily_bars.parquet")
    (out / "SH/600001.json.gz").write_bytes(gzip.compress(json.dumps({"data": [_tencent(bars["600001.SH"][0], True)]}).encode()))
    assert script.capture(tmp_path, out, Client()) == 4 and len(asked) == 14
    assert json.loads((out / "checks.json").read_text())["others"] == [["600000.SH", "2024-03-04", "OTHER_VOLUME"], ["600001.SH", "2024-03-04", "absent"]]
    (tmp_path / "u0/eod_snapshots/published/2024-03-01/daily_bars.parquet").unlink()                              # nobody saved that day's closing prices
    script.capture(tmp_path, out, Client())
    said = json.loads((out / "checks.json").read_text())
    assert list(said["covered"]) == ["2024-03-04"] and said["not_compared"] == ["2024-03-01"]


def test_a_quarantined_range_is_not_built(script, tmp_path) -> None:
    (tmp_path / "manifest.json").write_text('{"files": {}}')
    with pytest.raises(ValueError, match="(?i)quarantine"):
        script.main(["build", "--raw", str(tmp_path), "--data", str(tmp_path), "--out", str(tmp_path / "v1"), "--start", "2025-01-02", "--end", "2025-09-30"])
    assert not (tmp_path / "v1").exists()


def test_only_the_pinned_file_is_kept_and_the_network_needs_a_word(script, tmp_path, monkeypatch) -> None:
    served, asked, path = [b"evil", b"good"], [], "data/stock_1m/SH/600000.parquet"             # of the right size, but another content
    monkeypatch.setattr(script, "_open", lambda url, timeout=0: asked.append(url) or io.BytesIO(served.pop(0)))
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    wanted = {"size": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
    assert script.download(path, wanted, tmp_path, attempts=1).startswith("FAILED another sha256") and not list(tmp_path.rglob("*.par*"))
    assert script.download(path, wanted, tmp_path) == "new" and (tmp_path / "SH/600000.parquet").read_bytes() == b"good"
    assert script.download(path, wanted, tmp_path) == "there" and len(asked) == 2 and all(script.REVISION in url for url in asked)
    with pytest.raises(SystemExit):
        script.main(["fetch", "--raw", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


def test_the_index_is_read_to_its_end_and_only_from_its_own_host(script, monkeypatch) -> None:
    def answer(names, following=None):
        body = io.BytesIO(json.dumps([{"path": f"data/stock_1m/SH/{n}.parquet", "size": 1, "lfs": {"oid": n * 2}} for n in names]).encode())
        body.headers = {"Link": f'<{following}>; rel="next"'} if following else {}
        return body

    pages = [answer(["600000"], script.HOST + "/page2"), answer(["600004"])]
    monkeypatch.setattr(script, "_open", lambda url: pages.pop(0))
    assert list(script.listing("SH")) == ["data/stock_1m/SH/600000.parquet", "data/stock_1m/SH/600004.parquet"]
    pages[:] = [answer(["600000"], "https://elsewhere.example/page2"), answer(["600004"])]
    with pytest.raises(RuntimeError, match="another address"):
        script.listing("SH")
    assert len(pages) == 1                                       # the other address was not asked


# --- the days since, from three sources ---------------------------------------------------------------------------------

WEEK = ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]
STOCKS = ["600000.SH", "688001.SH", "000001.SZ", "300002.SZ"]


def _second_lines(name, bars, hide=()):
    """A stock as the second collection keeps it: fen, minutes after midnight, no turnover where it is withheld."""
    minute = (bars["timestamp"] - bars["timestamp"].dt.normalize()).dt.total_seconds().astype(int) // 60
    money = (bars["turnover"] * 100).round().astype("Int64").where(~bars["timestamp"].isin(hide))
    return pd.DataFrame({"symbol": name[-2:] + name[:6], "date": bars["timestamp"].dt.date, "minute": minute.astype("int16"),
                         "close": (bars["close"] * 100).round().astype("int32"), "shares": bars["volume"].astype("int64"), "value_fen": money})


def _write_second(path, stocks):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = [pa.Table.from_pandas(lines, preserve_index=False) for lines in stocks]
    with pq.ParquetWriter(path, tables[0].schema) as writer:
        for table in tables:
            writer.write_table(table)


def _answers(folder, name, days, retrieved):
    path = folder / name[-2:] / f"{name[:6]}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps({"retrieved_at": retrieved, "data": [_tencent(b, name[:2] != "68") for b in days]}).encode()))


@pytest.fixture()
def week(script, tmp_path, monkeypatch):
    """The same minutes in all three forms, and the daily rows they belong to."""
    monkeypatch.setattr(M, "MIN_SHARED", 1)                                          # a market of four stocks
    bars = {name: {day: _bars(day, 10 * k + i) for i, day in enumerate(WEEK)} for k, name in enumerate(STOCKS)}
    for days in bars.values():                                                       # whole fen, as the second collection can hold
        for b in days.values():
            b["turnover"] = b["turnover"].round(2)
    files = {}
    for name, days in bars.items():
        path = tmp_path / "raw" / name[-2:] / f"{name[:6]}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(days.values()).to_parquet(path)
        files[f"data/stock_1m/{name[-2:]}/{name[:6]}.parquet"] = {}
    about = {"files": files, "source": "https://huggingface.co/datasets/some/one", "revision": "a" * 40, "retrieved_at": "2026-12-25T00:00:00Z",
             "license": "x", "providers": "y"}
    (tmp_path / "raw/manifest.json").write_text(json.dumps(about))
    for exchange in ("SH", "SZ"):
        mine = [name for name in STOCKS if name.endswith(exchange)]
        _write_second(tmp_path / f"second/{exchange}/202403.parquet", [_second_lines(name, pd.concat(bars[name].values())) for name in mine])
    (tmp_path / "second/manifest.json").write_text(json.dumps({**about, "source": "https://huggingface.co/datasets/an/other"}))
    for name, days in bars.items():
        _answers(tmp_path / "live", name, [days[day] for day in WEEK[1:]], "2024-03-08T12:00:00+00:00")
    daily = pd.concat([M.stock_days(b)[0][["trade_date", "low", "high", "close", "volume"]].assign(symbol=name) for name, days in bars.items() for b in days.values()])
    daily.to_parquet(tmp_path / "daily.parquet")
    (tmp_path / "data/u0/pit").mkdir(parents=True)
    sessions = pd.bdate_range("2024-02-01", "2025-12-31")
    pd.DataFrame({"trade_date": sessions, "is_open": True}).to_parquet(tmp_path / "data/u0/pit/trading_calendar.parquet")

    def run(command, *words, source="collection", raw=("raw",), daily=("daily.parquet",)):
        return script.main([command, "--source", source, *(w for r in raw for w in ("--raw", str(tmp_path / r))), "--data", str(tmp_path / "data"),
                            *(w for d in daily for w in ("--daily", str(tmp_path / d))), "--workers", "1", *map(str, words)])
    return run, bars, daily


RANGE = ("--start", "2024-03-04", "--end", "2024-03-08")


def _table(folder):
    return pd.read_parquet(folder / "intraday.parquet")


def test_chosen_days_of_the_collection_are_the_same_rows_as_the_whole_build(script, week, tmp_path, monkeypatch) -> None:
    run, _, daily = week
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: daily[columns])
    monkeypatch.setattr(script, "REVISION", "a" * 40)
    monkeypatch.setattr(script, "REPO", "some/one")
    assert script.main(["build", "--raw", str(tmp_path / "raw"), "--data", str(tmp_path / "data"), "--out", str(tmp_path / "v1"), "--start", "2024-03-01",
                        "--end", "2024-03-08", "--workers", "1"]) == 0
    assert run("days", *RANGE, "--out", tmp_path / "few") == 0
    whole = _table(tmp_path / "v1")
    pd.testing.assert_frame_equal(_table(tmp_path / "few"), whole[whole["trade_date"] >= "2024-03-04"].reset_index(drop=True), check_exact=True)
    said = json.loads((tmp_path / "few/intraday_manifest.json").read_text())["extra"]
    assert said["rows_by_status"] == {"OK": 20} and said["range"]["missing"] == [] and said["covered"]["2024-03-04"] == {"SH": 1.0, "SZ": 1.0}


def test_all_three_sources_give_the_same_statistics(week, tmp_path) -> None:
    run, _, _ = week
    assert run("days", *RANGE, "--out", tmp_path / "a") == 0
    assert run("days", *RANGE, "--out", tmp_path / "b", source="second", raw=("second",)) == 0
    assert run("days", *RANGE, "--out", tmp_path / "c", source="capture", raw=("live",)) == 0
    names = ["symbol", "trade_date", *M.STATISTICS, "quality_status", "available_at"]
    one, two, three = (_table(tmp_path / part) for part in "abc")
    pd.testing.assert_frame_equal(one[names], two[names], rtol=1e-6)
    pd.testing.assert_frame_equal(one[names], three[names], rtol=1e-5)
    assert two["source"].unique().tolist() == ["an/other@aaaaaaaaaaaa"] and three["source"].unique().tolist() == ["tencent"]
    assert three["retrieved_at"].unique().tolist() == ["2024-03-08T12:00:00+00:00"] and one["retrieved_at"].unique().tolist() == ["2026-12-25T00:00:00Z"]


def test_a_minute_without_turnover_makes_the_day_incomplete_and_is_not_estimated(week, tmp_path) -> None:
    run, bars, _ = week
    lines = [_second_lines(name, pd.concat(bars[name].values()), hide=[pd.Timestamp("2024-03-05 10:30")] if name == "600000.SH" else [])
             for name in STOCKS if name.endswith("SH")]
    _write_second(tmp_path / "second/SH/202403.parquet", lines)
    assert run("days", *RANGE, "--out", tmp_path / "b", source="second", raw=("second",)) == 4          # half of Shanghai on that day
    rows = _table(tmp_path / "b").set_index(["symbol", "trade_date"])
    assert rows["quality_status"].ne("OK").sum() == 1 and rows.loc[("600000.SH", "2024-03-05"), "quality_status"] == "INCOMPLETE"
    assert json.loads((tmp_path / "b/intraday_manifest.json").read_text())["extra"]["range"]["missing"] == ["2024-03-05"]


def test_the_second_collection_is_read_by_stock_and_only_where_the_days_are(script, week, tmp_path) -> None:
    run, bars, _ = week
    days = pd.DatetimeIndex(["2024-03-06"])
    path = tmp_path / "second/SH/202403.parquet"
    assert [(symbol, groups) for _, symbol, groups in script.second_groups([path], days)] == [("600000.SH", [0]), ("688001.SH", [1])]
    assert script.second_groups([path], pd.DatetimeIndex(["2024-04-01"])) == []
    _write_second(tmp_path / "second/SH/more.parquet", [_second_lines("600000.SH", bars["600000.SH"]["2024-03-05"])])
    with pytest.raises(SystemExit, match="in two files"):
        run("days", *RANGE, "--out", tmp_path / "b", source="second", raw=("second",))
    _write_second(tmp_path / "second/SH/more.parquet", [pd.concat([_second_lines(name, bars[name]["2024-03-05"]) for name in STOCKS[:2]])])
    with pytest.raises(SystemExit, match="more than one stock"):
        run("days", *RANGE, "--out", tmp_path / "b", source="second", raw=("second",))


def test_of_two_captures_the_newest_counts_and_none_from_before_the_day_was_over(week, tmp_path) -> None:
    run, bars, _ = week
    wrong = _bars("2024-03-08", 99)
    _answers(tmp_path / "older", "600000.SH", [wrong], "2024-03-08T10:00:00+00:00")                        # 18:00 in Beijing
    assert run("days", *RANGE, "--out", tmp_path / "a", source="capture", raw=("live", "older")) == 0      # the order of the folders is no matter
    _answers(tmp_path / "newer", "600000.SH", [wrong], "2024-03-08T13:00:00+00:00")
    assert run("days", *RANGE, "--out", tmp_path / "b", source="capture", raw=("newer", "live")) == 4
    rows = _table(tmp_path / "b").set_index(["symbol", "trade_date"]).loc[("600000.SH", "2024-03-08")]
    assert rows["quality_status"] != "OK" and rows["retrieved_at"] == "2024-03-08T13:00:00+00:00"
    for name in STOCKS:                                                                                    # 15:34: trading at the closing price is hardly over
        _answers(tmp_path / "live", name, [bars[name][day] for day in WEEK[1:]], "2024-03-08T07:34:00+00:00")
    assert run("days", "--evening", "2024-03-08", "--out", tmp_path / "c", source="capture", raw=("live",)) == 4     # without its own minutes an evening is not scored
    said = json.loads((tmp_path / "c/intraday_manifest.json").read_text())["extra"]["evening"]
    assert said == {"sessions": WEEK[1:], "missing": ["2024-03-08"], "score": False, "mark": False, "last_session_held": False}
    assert _table(tmp_path / "c")["trade_date"].max() == pd.Timestamp("2024-03-07")


def test_an_evening_with_two_sessions_missing_is_not_scored(week, tmp_path) -> None:
    run, bars, _ = week
    for name in STOCKS:
        _answers(tmp_path / "live", name, [bars[name][day] for day in (WEEK[1], WEEK[2], WEEK[5])], "2024-03-08T12:00:00+00:00")
    assert run("days", "--evening", "2024-03-08", "--out", tmp_path / "a", source="capture", raw=("live",)) == 4
    said = json.loads((tmp_path / "a/intraday_manifest.json").read_text())["extra"]["evening"]
    assert said["missing"] == WEEK[3:5] and not said["score"] and not said["mark"] and said["last_session_held"]


def test_an_evening_with_one_earlier_session_missing_is_scored_and_marked(week, tmp_path) -> None:
    run, bars, _ = week
    for name in STOCKS:
        _answers(tmp_path / "live", name, [bars[name][day] for day in WEEK[1:] if day != WEEK[3]], "2024-03-08T12:00:00+00:00")
    assert run("days", "--evening", "2024-03-08", "--out", tmp_path / "a", source="capture", raw=("live",)) == 0
    said = json.loads((tmp_path / "a/intraday_manifest.json").read_text())["extra"]["evening"]
    assert said["missing"] == [WEEK[3]] and said["score"] and said["mark"] and said["last_session_held"]


def _many(accepted, traded=100, unlisted=0, exchange="SH", day=WEEK[0]):
    """(rows, daily rows) of an exchange's stocks on one day"""
    names = [f"{(600000 if exchange == 'SH' else 1) + i:06d}.{exchange}" for i in range(traded + unlisted)]
    rows = pd.DataFrame({"symbol": names, "trade_date": pd.Timestamp(day), "quality_status": ["OK"] * accepted + ["INCOMPLETE"] * (traded - accepted) + ["NOT_IN_PANEL"] * unlisted})
    return rows, rows[["symbol", "trade_date"]].head(traded).assign(volume=1.0)


@pytest.mark.parametrize(("shanghai", "shenzhen", "held"), [
    ((98,), (98,), True), ((97,), (100,), False), ((100,), (97,), False), ((100, 100, 2), (100,), True), ((100, 100, 3), (100,), False), ((100,), (100, 100, 3), False)])
def test_a_session_counts_as_held_only_when_both_exchanges_are_covered(shanghai, shenzhen, held) -> None:
    parts = [_many(*shanghai), _many(*shenzhen, exchange="SZ")]
    rows, daily = (pd.concat(one, ignore_index=True) for one in zip(*parts))
    days = pd.DatetimeIndex(WEEK[:2])
    assert M.sessions_held(M.covered(rows, daily, days), 0.98).tolist() == [held, False]                # of the second day there is nothing
    alone = M.covered(parts[0][0], parts[0][1], days[:1])
    assert not M.sessions_held(alone, 0.98).any() and list(alone["accepted"]) == ["SH", "SZ"]


def _report(path):
    return json.loads(path.read_text())


def test_two_sources_that_agree_pass_and_no_value_is_written(week, tmp_path) -> None:
    run, _, _ = week
    words = (*RANGE, "--against", "capture", "--against-raw", tmp_path / "live", "--report", tmp_path / "said.json")
    assert run("sources", *words) == 4                                               # nobody has read the largest differences
    said = _report(tmp_path / "said.json")
    assert said["passed"] is None and said["numbers hold"] and said["stock-days compared"] == 20 and set(said["statistics"]) == set(M.STATISTICS) and not said["statistics that fail"]
    assert all(one["within"] == 1 and one["lowest rank correlation of a day"] > 0.999 for one in said["statistics"].values())
    values = _table_values(week[0], tmp_path)
    written = {f"{x:.4g}" for x in _numbers(said) if x not in (0, 1) and abs(x) > 1e-3}
    assert not {f"{x:.4g}" for x in values} & written
    with pytest.raises(SystemExit):
        run("sources", *words)                                                       # a report is not overwritten


def _table_values(run, tmp_path):
    run("days", *RANGE, "--out", tmp_path / "a")
    return _table(tmp_path / "a")[list(M.STATISTICS)].to_numpy().ravel()


def _numbers(said):
    if isinstance(said, dict):
        return [x for value in said.values() for x in _numbers(value)]
    if isinstance(said, list):
        return [x for value in said for x in _numbers(value)]
    return [float(said)] if isinstance(said, (int, float)) else []


def test_a_difference_is_found_counted_and_traced_to_its_minute(week, tmp_path) -> None:
    run, bars, _ = week
    b = bars["600000.SH"]["2024-03-06"]
    b.loc[200, "turnover"] *= 3                                                      # the price of that minute would leave the day's range, the day's average does not
    _write_second(tmp_path / "second/SH/202403.parquet", [_second_lines(name, pd.concat(bars[name].values())) for name in STOCKS[:2]])
    words = (*RANGE, "--against", "second", "--against-raw", tmp_path / "second", "--report", tmp_path / "said.json")
    assert run("sources", *words) == 4
    said = _report(tmp_path / "said.json")
    first = said["farthest"][0]
    assert (first["symbol"], first["trade_date"]) == ("600000.SH", "2024-03-06") and first["statistic"].endswith("_amount")
    assert first["minutes with another turnover"] == 1 and first["labels, turnover"] == ["14:20"] and first["minutes with another price"] == 0
    assert set(said["statistics that fail"]) <= {"rising_amount", "falling_amount", "busiest_amount"} and said["statistics that fail"]
    assert said["statistics"]["twap"]["within"] == 1 and not said["passed"]


def test_the_movement_is_compared_in_the_market_of_the_stocks_that_both_accepted(script, week, tmp_path, monkeypatch) -> None:
    """Which stocks a source holds is not the matter: with two of four in the second source all 27 statistics agree."""
    run, bars, _ = week
    for name in ("600000.SH", "000001.SZ"):
        _write_second(tmp_path / f"second/{name[-2:]}/202403.parquet", [_second_lines(name, pd.concat(bars[name].values()))])
    words = (*RANGE, "--against", "second", "--against-raw", tmp_path / "second", "--report")
    assert run("sources", *words, tmp_path / "half.json") == 4
    said = _report(tmp_path / "half.json")
    assert said["stocks compared"] == 2 and said["statistics"]["comovement"]["within"] == 1 and said["numbers hold"] and said["passed"] is None
    assert said["stocks a day that both accepted"] == dict.fromkeys(WEEK[1:], 2)
    monkeypatch.setattr(M, "MIN_SHARED", 3)                                          # two stocks are no market
    assert run("sources", *words, tmp_path / "few.json") == 4
    assert _report(tmp_path / "few.json")["passed"] is False and not _report(tmp_path / "few.json")["statistics that fail"]


def test_two_hundred_stocks_make_a_market() -> None:
    assert M.MIN_SHARED == 200


@pytest.mark.parametrize("bad", ["one", "other"])
def test_a_day_that_one_source_did_not_accept_belongs_to_neither_market(bad) -> None:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"symbol": [f"{600000 + i}.SH" for i in range(5)], "trade_date": pd.Timestamp("2024-03-01"), "quality_status": "OK", "comovement": 9.0})
    five = rng.normal(size=(5, 48)).astype(np.float32)
    refused = rows.assign(quality_status=["OK"] * 4 + ["INCOMPLETE"])
    one, other = M.among_shared((refused if bad == "one" else rows, five), (refused if bad == "other" else rows, five))
    wanted = [np.corrcoef(five[i], five[:4].mean(0))[0, 1] for i in range(4)]
    for found in (one, other):
        assert found["symbol"].tolist() == rows["symbol"].tolist()[:4] and np.allclose(found["comovement"], wanted, atol=1e-6)


def test_the_rule_of_a_pass_by_hand() -> None:
    days, n = pd.DatetimeIndex(["2024-03-01"]), 200
    base = pd.DataFrame({"symbol": [f"{600000 + i}.SH" for i in range(n)], "trade_date": days[0], **{name: np.arange(1.0, n + 1) for name in M.STATISTICS}})
    other = base.copy()
    other.loc[198:, "twap"] *= 1.02                                                   # two of 200: exactly 99 % are within
    other.loc[197:, "smart_price"] *= 1.02                                             # three are too many
    other.loc[0, "intraday_vol"] = np.nan
    other["first_half_hour_ret"] = base["first_half_hour_ret"] + 1e-3 * 179.1 * 0.99  # a thousandth of the spread, more than 1 % of the small ones
    other["intraday_skew"] = base["intraday_skew"].to_numpy()[::-1]
    base["minutes_at_low"], other["minutes_at_low"] = 0.5, 0.5                       # nobody moves on either side: alike
    base["minutes_at_high"], other["minutes_at_high"] = 0.5, np.r_[0.0, np.full(n - 1, 0.5)]
    base.loc[5, "intraday_kurt"] = other.loc[5, "intraday_kurt"] = np.nan
    said, apart, lone = M.difference(base, other)
    assert said["twap"]["passed"] and said["twap"]["within"] == 0.99 and said["twap"]["largest relative"] == pytest.approx(0.02)
    assert not said["smart_price"]["passed"] and said["intraday_vol"]["missing on one side"] == 1 and said["intraday_vol"]["within"] == 0.995
    assert said["first_half_hour_ret"]["within"] == 1 and said["first_half_hour_ret"]["within 1 %"] < 1 and said["first_half_hour_ret"]["passed"]
    assert not said["intraday_skew"]["passed"] and said["intraday_skew"]["lowest rank correlation of a day"] == pytest.approx(-1)
    assert said["intraday_kurt"] == {**said["intraday_kurt"], "within": 1.0, "missing on one side": 0, "equal": 1.0}
    assert said["minutes_at_low"]["passed"] and not said["minutes_at_high"]["passed"] and said["minutes_at_high"]["zero in one only"] == 1
    assert np.isnan(apart.loc[0, "intraday_vol"]) and lone["intraday_vol"].tolist() == [True] + [False] * (n - 1) and not lone.loc[5, "intraday_kurt"]
    assert said["intraday_kurt"]["missing on both sides"] == 1 and said["intraday_kurt"]["largest at"] is not None
    assert said["smart_price"]["largest at"] == ["600199.SH", "2024-03-01"]


def _two_days(n=1000):
    days = pd.DatetimeIndex(["2024-03-01", "2024-03-04"]).repeat(n)
    return pd.DataFrame({"symbol": [f"{600000 + i}.SH" for i in range(n)] * 2, "trade_date": days, **{name: np.tile(np.arange(1.0, n + 1), 2) for name in M.STATISTICS}})


@pytest.mark.parametrize(("change", "passed"), [
    (lambda x, n: x.where(x.index % n != 500, np.nan), True),
    (lambda x, n: x * 1.0099, True), (lambda x, n: x.where(x.index % 50 != 0, x * 1.0101), False),               # two in a hundred beyond 1 %
    (lambda x, n: x + 0.00099 * 900 * (x.index % 2), True), (lambda x, n: x.where(x > 50, x + 0.0015 * 900 * (x.index % 2)), False),
    (lambda x, n: x.where(x.index < n, x.sample(frac=1, random_state=1).to_numpy()), False)])
def test_the_limits_of_the_rule(change, passed) -> None:
    base, n = _two_days(), 1000
    other = base.assign(twap=change(base["twap"], n))
    assert M.difference(base, other)[0]["twap"]["passed"] is passed


def _swapped(blocks, n=1000):
    """Ranks shifted within the first ``blocks`` x 2 stocks of the second day by half a block; the values stay within 1 %."""
    values = np.arange(1e6, 1e6 + n)
    values[:2 * blocks] = np.r_[values[blocks:2 * blocks], values[:blocks]]
    return values


@pytest.mark.parametrize(("blocks", "passed"), [(40, True), (60, False)])
def test_the_worst_day_decides_the_ranks(blocks, passed) -> None:
    base = _two_days().assign(twap=np.tile(np.arange(1e6, 1e6 + 1000), 2))
    other = base.assign(twap=np.r_[base["twap"][:1000], _swapped(blocks)])
    said = M.difference(base, other)[0]["twap"]
    assert said["within"] == 1 and said["passed"] is passed and (0.99 < said["lowest rank correlation of a day"] < 0.999) is not passed


@pytest.mark.parametrize(("name", "beyond", "passed"), [
    ("quiet_minutes", 30, True), ("quiet_minutes", 31, False), *((name, n, ok) for name in M.STATISTICS if name != "quiet_minutes" for n, ok in ((20, True), (21, False)))])
def test_one_statistic_may_differ_on_more_stock_days_than_the_others(name, beyond, passed) -> None:
    """Of 2,000 stock-days so many by more than a hundredth, and no rank changes: 98.5 % for the quiet minutes, 99 % for the rest."""
    base = _two_days()
    base[name] = np.tile(np.arange(1e3, 1e3 + 1000) ** 3, 2)
    other = base.copy()
    other.loc[other.index[:beyond], name] *= 1 - 0.02 * np.linspace(1, 0.6, beyond)
    said = M.difference(base, other)[0]
    assert said[name]["within"] == pytest.approx(1 - beyond / 2000) and said[name]["lowest rank correlation of a day"] > 0.9999 and said[name]["passed"] is passed
    assert all(one["passed"] for other_name, one in said.items() if other_name != name)


@pytest.mark.parametrize(("name", "blocks", "passed"), [("quiet_minutes", 54, True), ("quiet_minutes", 56, False), ("twap", 54, False)])
def test_one_statistic_may_have_other_ranks_than_the_others(name, blocks, passed) -> None:
    base = _two_days().assign(**{name: np.tile(np.arange(1e6, 1e6 + 1000), 2)})
    said = M.difference(base, base.assign(**{name: np.r_[base[name][:1000], _swapped(blocks)]}))[0][name]
    assert said["within"] == 1 and said["passed"] is passed and (0.998 <= said["lowest rank correlation of a day"] < 0.999) is (blocks == 54)


def test_the_spread_is_the_days_own() -> None:
    base = _two_days()
    base.loc[1000:, "twap"] *= 1e-4                                                 # a quiet day after a loud one
    other = base.copy()
    other.loc[1000:1200, "twap"] += 5e-4                                            # more than a thousandth of its own spread, far less than the other's
    said, apart, _ = M.difference(base, other)
    assert not said["twap"]["passed"] and apart.loc[1000, "twap"] == pytest.approx(5e-4 / (900 * 1e-4 * 0.999), rel=0.01)


@pytest.mark.parametrize(("empty", "passed"), [(20, True), (21, False)])
def test_what_both_sides_lack_is_no_agreement(empty, passed) -> None:
    base = _two_days(500)
    base.loc[:empty - 1, "twap"] = np.nan
    said = M.difference(base, base.copy())[0]["twap"]
    assert said["passed"] is passed and said["missing on both sides"] == empty and said["within"] == 1


def _second_without(bars, tmp_path, change):
    """The second collection's Shanghai file with a change to each stock's minutes."""
    _write_second(tmp_path / "second/SH/202403.parquet", [_second_lines(name, change(name, pd.concat(bars[name].values()))) for name in STOCKS[:2]])


def test_the_largest_difference_comes_first_and_gaps_stand_apart(week, tmp_path) -> None:
    run, bars, _ = week

    def change(name, rows):
        rows = rows.reset_index(drop=True)
        for day, k in (("2024-03-05", 2.0), ("2024-03-06", 4.0)) if name == "600000.SH" else ():
            rows.loc[rows["timestamp"].eq(pd.Timestamp(f"{day} 14:20")), "turnover"] *= k
        return rows
    _second_without(bars, tmp_path, change)
    run("sources", *RANGE, "--against", "second", "--against-raw", tmp_path / "second", "--report", tmp_path / "said.json")
    said = _report(tmp_path / "said.json")
    assert [one["trade_date"] for one in said["farthest"][:2]] == ["2024-03-06", "2024-03-05"] and said["farthest"][0]["spreads"] > said["farthest"][1]["spreads"]
    assert said["one side only"] == [] and said["passed"] is False
    worst = max(said["statistics"], key=lambda name: said["statistics"][name]["largest in spreads"])
    assert said["statistics"][worst]["largest at"] == ["600000.SH", "2024-03-06"] and said["farthest"][0]["statistic"] == worst


@pytest.mark.parametrize("cut", [lambda d: d["symbol"].str.endswith("SH"), lambda d: d["symbol"].isin(["600000.SH", "000001.SZ"]), lambda d: d["trade_date"].lt("2024-03-08")])
def test_a_cut_daily_table_does_not_make_a_comparison_hold(week, tmp_path, cut) -> None:
    run, _, daily = week
    daily[cut(daily)].to_parquet(tmp_path / "cut.parquet")
    words = ("--against", "capture", "--against-raw", tmp_path / "live", "--report", tmp_path / "said.json")
    assert run("sources", *RANGE, *words, daily=("cut.parquet",)) == 4
    said = _report(tmp_path / "said.json")
    assert said["passed"] is False and not said["covered"]["one"]["passed"] and not said["covered"]["other"]["passed"] and not said["statistics that fail"]
    assert run("days", "--evening", "2024-03-08", "--out", tmp_path / "a", daily=("cut.parquet",)) == 4


@pytest.mark.parametrize("side", ["one", "other"])
@pytest.mark.parametrize("holed", ["collection", "capture", "second"])
def test_the_cover_is_asked_of_the_collection_and_the_live_source_and_not_of_the_second(week, tmp_path, holed, side) -> None:
    run, bars, _ = week
    if holed == "second":
        _write_second(tmp_path / "second/SH/202403.parquet", [_second_lines("600000.SH", pd.concat(bars["600000.SH"].values()))])
    elif holed == "capture":
        (tmp_path / "live/SH/688001.json.gz").unlink()
    else:
        (tmp_path / "raw/SH/688001.parquet").write_bytes((tmp_path / "raw/SH/688001.parquet").read_bytes())
        pd.concat(bars["688001.SH"].values()).query("turnover < 0").to_parquet(tmp_path / "raw/SH/688001.parquet")
    other = {"collection": "capture", "capture": "second", "second": "collection"}[holed]
    folder = {"collection": "raw", "capture": "live", "second": "second"}
    first, then = (holed, other) if side == "one" else (other, holed)
    assert run("sources", *RANGE, "--against", then, "--against-raw", tmp_path / folder[then], "--report", tmp_path / "said.json", source=first, raw=(folder[first],)) == 4
    said, rest = _report(tmp_path / "said.json"), {"one": "other", "other": "one"}[side]
    assert not said["covered"][side]["passed"] and said["covered"][rest]["passed"] and not said["statistics that fail"]
    assert said["covered"][side]["counts"] is (holed != "second") and said["numbers hold"] is (holed == "second")


@pytest.mark.parametrize(("share", "enough"), [(0.98, True), (0.979, False)])
def test_ninety_eight_of_a_hundred_stocks_have_to_be_there(script, week, tmp_path, monkeypatch, share, enough) -> None:
    run, *_ = week

    def covered(*what, kept=script.minute_bars.covered):
        said = kept(*what)
        return {**said, "accepted": said["accepted"].clip(upper=share)}
    monkeypatch.setattr(script.minute_bars, "covered", covered)
    run("sources", *RANGE, "--against", "capture", "--against-raw", tmp_path / "live", "--report", tmp_path / "said.json", source="collection", raw=("raw",))
    said = _report(tmp_path / "said.json")
    assert said["numbers hold"] is enough and said["rule"]["covered"] == 0.98
    assert said["rule"]["share within"] == 0.99 and said["rule"]["rank correlation of a day"] == 0.999
    assert said["rule"]["other limits"] == {"quiet_minutes": {"share within": 0.985, "rank correlation of a day": 0.998}}


def test_the_study_and_an_evening_take_the_market_from_the_same_stocks(script, week, tmp_path, monkeypatch) -> None:
    """All stocks of Shanghai and Shenzhen accepted that day: neither Beijing nor an index or a fund, nor a stock-day that does not
    fit its daily row, moves the market, whether the study's builder reads the collection or an evening reads the capture."""
    run, bars, daily = week
    others = ("830001.BJ", "000300.SH", "510300.SH", "399001.SZ", "159915.SZ")
    about = json.loads((tmp_path / "raw/manifest.json").read_text())
    odd = _bars("2024-03-05", 77)                                                    # 300002 on one day: another day than the daily row says
    for k, name in enumerate([*others, "300002.SZ"]):
        mine = {day: _bars(day, 500 + 10 * k + i) for i, day in enumerate(WEEK)} if name in others else {**bars[name], "2024-03-05": odd}
        path = tmp_path / "raw" / name[-2:] / f"{name[:6]}.parquet"
        path.parent.mkdir(exist_ok=True)
        pd.concat(mine.values()).to_parquet(path)
        about["files"][f"data/stock_1m/{name[-2:]}/{name[:6]}.parquet"] = {}
        _answers(tmp_path / "live", name, [mine[day] for day in WEEK[1:]], "2024-03-08T12:00:00+00:00")
        if name in others:
            daily = pd.concat([daily, *(M.stock_days(b)[0][["trade_date", "low", "high", "close", "volume"]].assign(symbol=name) for b in mine.values())])
    about["files"] = {name: {} for name in about["files"] if "/BJ/" not in name}     # the collection's list has the two exchanges only
    (tmp_path / "raw/manifest.json").write_text(json.dumps(about))
    daily.to_parquet(tmp_path / "daily.parquet")
    monkeypatch.setattr(script, "panel_rows", lambda data, start, end, columns: daily[columns])
    assert script.main(["build", "--raw", str(tmp_path / "raw"), "--data", str(tmp_path / "data"), "--out", str(tmp_path / "v1"), "--start", "2024-03-04",
                        "--end", "2024-03-08", "--workers", "1"]) == 0
    run("days", "--evening", "2024-03-08", "--out", tmp_path / "tonight", source="capture", raw=("live",))
    for folder in ("v1", "tonight"):
        rows = _table(tmp_path / folder)
        assert sorted(rows["symbol"].unique()) == sorted(STOCKS)
        good = rows[rows["quality_status"].eq("OK")]
        assert len(good) == 19
        for day, mine in good.groupby("trade_date"):
            five = np.array([M.stock_days(bars[name][f"{day.date()}"])[1][0] for name in mine["symbol"]])
            assert np.allclose(mine["comovement"], [np.corrcoef(one, five.mean(0))[0, 1] for one in five], atol=1e-4)


def _universe(names):
    return lambda data, start, end: pd.DataFrame({"symbol": names, "trade_date": pd.Timestamp(start), "inside": [name != "600003.SH" for name in names]})


def _sha(names):
    import hashlib
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def test_the_drawn_months_and_stocks_are_those_of_the_text(script, week, tmp_path, monkeypatch) -> None:
    names = [f"{600000 + i}.SH" for i in range(700)]
    asked = []
    monkeypatch.setattr(script, "universe_rows", lambda data, start, end: asked.append((start, end)) or _universe(names[::-1])(data, start, end))
    with pytest.raises(SystemExit, match="another list than the text says"):
        script.drawn(tmp_path / "data")
    rng = np.random.default_rng(20270103)
    months = sorted(rng.choice([f"{2024 + (8 + k) // 12}-{(8 + k) % 12 + 1:02d}" for k in range(11)], 3, replace=False))
    wanted = sorted(rng.choice([name for name in names if name != "600003.SH"], 500, replace=False))
    monkeypatch.setattr(script, "DRAW_SHA256", _sha(wanted))
    days, stocks = script.drawn(tmp_path / "data")
    assert months == ["2024-11", "2025-01", "2025-07"] and sorted(set(days.strftime("%Y-%m"))) == months and len(days) == 21 + 23 + 23      # weekdays
    assert stocks == wanted and set(asked) == {("2024-11-01", "2024-11-01")}


@pytest.fixture()
def draw(script, week, tmp_path, monkeypatch):
    """The draw of a small world: the week's days and three of its stocks."""
    stocks = ["000001.SZ", "300002.SZ", "600000.SH"]
    monkeypatch.setattr(script, "drawn", lambda data: (pd.DatetimeIndex(WEEK[1:]), stocks))
    monkeypatch.setattr(script, "DRAW_SHA256", _sha(stocks))
    return stocks


def test_the_drawn_comparison_reads_the_drawn_stocks_alone(week, draw, tmp_path) -> None:
    run, _, _ = week
    words = ("--drawn", "--against", "second", "--against-raw", tmp_path / "second", "--report")
    assert run("sources", *words, tmp_path / "said.json") == 4
    said = _report(tmp_path / "said.json")
    assert said["numbers hold"] and said["stocks compared"] == 3 and said["days"] == WEEK[1:] and said["drawn"] == {"stocks": 3, "sha256": _sha(draw)}
    for more in (("--start", WEEK[1]), RANGE):
        with pytest.raises(SystemExit):
            run("sources", *words, tmp_path / "other.json", *more)
    with pytest.raises(SystemExit):
        run("days", *RANGE, "--drawn", "--out", tmp_path / "a")


def test_the_drawn_part_of_the_second_collection_is_fetched_by_byte_ranges(script, week, draw, tmp_path, monkeypatch) -> None:
    import contextlib
    import io
    run, bars, _ = week
    there = tmp_path / "host/data/1m/history"
    monkeypatch.setattr(script, "SECOND_COLUMNS", script.SECOND_COLUMNS[:-1])          # the lines of these tests have no flags
    for exchange in ("SH", "SZ"):
        early = [_second_lines(name, pd.concat(bars[name].values())).assign(date=pd.Timestamp("2020-01-02").date()) for name in STOCKS if name.endswith(exchange)]
        _write_second(there / exchange / "0.parquet", [*early, *(_second_lines(name, pd.concat(bars[name].values())) for name in STOCKS if name.endswith(exchange))])
    asked = []

    @contextlib.contextmanager
    def serve(url, timeout=0, **headers):
        if "/tree/" in url:
            folder = there / url.split("/history/")[1].split("?")[0]
            yield io.BytesIO(json.dumps([{"path": f"data/1m/history/{folder.name}/0.parquet", "size": (folder / "0.parquet").stat().st_size}]).encode())
            return
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        answer = io.BytesIO((there / url.split("/history/")[1]).read_bytes()[first:last + 1])
        answer.status = 206
        asked.append(url)
        yield answer
    monkeypatch.setattr(script, "_open", serve)
    words = ["fetch-drawn", "--data", str(tmp_path / "data"), "--raw", str(tmp_path / "part")]
    with pytest.raises(SystemExit):
        script.main(words)
    assert not asked
    monkeypatch.setattr(script, "LEFT_FREE", 1e18)
    with pytest.raises(SystemExit, match="nothing is loaded"):
        script.main([*words, "--allow-network"])
    assert not list(tmp_path.glob("part/*/*"))
    monkeypatch.setattr(script, "LEFT_FREE", 0)
    assert script.main([*words, "--allow-network"]) == 0
    about = json.loads((tmp_path / "part/manifest.json").read_text())
    assert sorted(about["files"]) == ["SH/600000.parquet", "SZ/000001.parquet", "SZ/300002.parquet"] and about["stocks_the_source_lacks"] == []
    rows = pd.read_parquet(tmp_path / "part/SH/600000.parquet")
    pd.testing.assert_frame_equal(rows, _second_lines("600000.SH", pd.concat([bars["600000.SH"][day] for day in WEEK[1:]])).reset_index(drop=True), check_dtype=False)
    assert run("sources", "--drawn", "--against", "second", "--against-raw", tmp_path / "part", "--report", tmp_path / "said.json") == 4
    assert _report(tmp_path / "said.json")["numbers hold"]


def test_the_verdict_waits_for_the_causes(script, week, tmp_path) -> None:
    run, bars, _ = week

    def change(name, rows):                                                          # one hundredth more in one minute: far within the rule
        rows = rows.reset_index(drop=True)
        rows.loc[rows["timestamp"].eq(pd.Timestamp("2024-03-06 14:20")), "turnover"] *= 1.01
        return rows
    _second_without(bars, tmp_path, change)
    report, causes = tmp_path / "said.json", tmp_path / "causes.json"
    assert run("sources", *RANGE, "--against", "second", "--against-raw", tmp_path / "second", "--report", report) == 4
    said = _report(report)
    assert said["passed"] is None and said["farthest"]
    entries = [{**{key: one[key] for key in ("statistic", "symbol", "trade_date")}, "cause": "turnover of one minute", "explained": True} for one in said["farthest"]]

    def sign(entries, sha=script.hash_file(report)):
        causes.write_text(json.dumps({"report_sha256": sha, "differences": entries}))
        return script.main(["gates", "--report", str(report), "--causes", str(causes)])
    for bad in ((entries[1:],), ([*entries, entries[0]],), ([{**entries[0], "cause": " "}, *entries[1:]],), ([{**entries[0], "explained": None}, *entries[1:]],), (entries, "0")):
        with pytest.raises(SystemExit):
            sign(*bad)
    assert sign(entries) == 0 and _report(tmp_path / "said.verdict.json")["passed"] is True
    with pytest.raises(FileExistsError):
        sign(entries)
    (tmp_path / "said.verdict.json").unlink()
    assert sign([{**entries[0], "explained": False}, *entries[1:]]) == 4 and _report(tmp_path / "said.verdict.json")["passed"] is False
    report.write_text(json.dumps({**said, "passed": False}))
    with pytest.raises(SystemExit, match="do not hold"):
        sign(entries, script.hash_file(report))


def test_closed_days_need_a_reason_which_is_written_down(script, week, tmp_path, monkeypatch) -> None:
    run, _, _ = week
    window, log = type("W", (), {"start": pd.Timestamp("2024-03-06"), "end": pd.Timestamp("2027-12-31"), "reason": "a holdout", "evidence": "x"}), []
    monkeypatch.setattr(script, "check_window", lambda start, end: window if end >= "2024-03-06" else None)
    monkeypatch.setattr(script, "log_access", lambda window, *what, log_path, trust_class:
                        log.append((*what, trust_class, log_path.relative_to(tmp_path).as_posix())) or {"reason": what[0]})
    compared = ("--against", "capture", "--against-raw", tmp_path / "live", "--report", tmp_path / "said.json")
    for words in (("days", *RANGE, "--out", tmp_path / "a"), ("days", "--evening", "2024-03-08", "--out", tmp_path / "a"), ("sources", *RANGE, *compared)):
        for reason in ((), ("--allow-quarantined", " ")):
            with pytest.raises(SystemExit) as refused:
                run(*words, *reason)
            assert refused.value.code == 2
    assert not log and not (tmp_path / "a").exists() and not (tmp_path / "said.json").exists()
    assert run("days", *RANGE, "--out", tmp_path / "a", "--allow-quarantined", "inputs") == 0
    assert run("sources", *RANGE, *compared, "--allow-quarantined", "a comparison") == 4
    assert log == [(reason, "2024-03-04", "2024-03-08", "input_collection_no_evaluation", path)
                   for reason, path in (("inputs", "a/access_log.jsonl"), ("a comparison", "access_log.jsonl"))]
    assert json.loads((tmp_path / "a/intraday_manifest.json").read_text())["extra"]["quarantine_access"] == {"reason": "inputs"}
    assert _report(tmp_path / "said.json")["quarantine_access"] == {"reason": "a comparison"}
    assert run("days", "--start", "2024-03-01", "--end", "2024-03-05", "--out", tmp_path / "b") == 0 and len(log) == 2


@pytest.mark.parametrize(("command", "words", "daily"), [
    ("days", RANGE, ()), ("days", ("--start", "2024-03-04"), ("daily.parquet",)), ("days", (*RANGE, "--evening", "2024-03-08"), ("daily.parquet",)),
    ("days", ("--evening", "2024-03-09"), ("daily.parquet",)), ("days", RANGE, ("absent.parquet",)), ("sources", RANGE, ("daily.parquet",)),
    ("days", (*RANGE, "--hourly"), ("daily.parquet",)), ("sources", (*RANGE, "--hourly", "--against", "capture", "--against-raw", "live", "--report", "x.json"), ("daily.parquet",)),
    ("sources", (*RANGE, "--against", "collection", "--against-raw", "raw", "--report", "x.json"), ("daily.parquet",))])
def test_what_the_new_commands_refuse(week, tmp_path, monkeypatch, command, words, daily) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as refused:
        week[0](command, *words, *(("--out", tmp_path / "a") if command == "days" else ()), daily=daily)
    assert refused.value.code == 2 and not (tmp_path / "a").exists() and not (tmp_path / "x.json").exists()


def test_daily_rows_named_twice_are_refused_and_a_day_that_they_lack_is_missing(week, tmp_path) -> None:
    run, _, daily = week
    with pytest.raises(SystemExit, match="twice"):
        run("days", *RANGE, "--out", tmp_path / "a", daily=("daily.parquet", "daily.parquet"))
    daily[daily["trade_date"] < "2024-03-08"].to_parquet(tmp_path / "short.parquet")
    assert run("days", *RANGE, "--out", tmp_path / "a", daily=("short.parquet",)) == 4
    assert json.loads((tmp_path / "a/intraday_manifest.json").read_text())["extra"]["range"]["missing"] == ["2024-03-08"]


def test_the_movement_with_the_market_can_fail_a_comparison_alone(week, tmp_path, monkeypatch) -> None:
    run, _, _ = week
    real = M.among_shared
    monkeypatch.setattr(M, "among_shared", lambda one, other: (real(one, other)[0], real(one, other)[1].assign(comovement=0.0)))
    assert run("sources", *RANGE, "--against", "second", "--against-raw", tmp_path / "second", "--report", tmp_path / "said.json") == 4
    said = _report(tmp_path / "said.json")
    assert all(one["passed"] for one in said["covered"].values()) and said["statistics that fail"] == ["comovement"] and not said["numbers hold"]
