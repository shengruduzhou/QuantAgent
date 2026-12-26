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
