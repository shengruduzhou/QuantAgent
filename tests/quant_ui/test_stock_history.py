"""One stock's daily history for its page: what the raw bars, the factors and the snapshots give, and what is said."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantagent.data.ashare import notice_distributions
from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings
from services.quant_api.services import market_day, stock_history
from services.quant_api.services.stock_history import PANEL_FILE, PANELS, StockHistories

SYMBOL = "600000.SH"
#: Ten for ten on 23 December: the price halves. The exchange's previous close that day is 11.
DAYS = [("2026-12-21", 20.0, 1000.0), ("2026-12-22", 22.0, 1000.0), ("2026-12-23", 11.0, 2000.0), ("2026-12-24", 12.0, 2000.0)]


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "runtime").mkdir()
    return tmp_path / "runtime"


def _rows(days, symbol=SYMBOL) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": symbol, "trade_date": pd.Timestamp(day), "open": close, "high": close, "low": close,
                          "close": close, "volume": volume, "amount": close * volume, "quality_status": "OK"}
                         for day, close, volume in days])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _panel(runtime, rows, end="2026-12-24", **said) -> Path:
    folder = runtime / PANELS / end
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(folder / PANEL_FILE, index=False)
    (folder / "manifest.json").write_text(json.dumps({"extension_window": ["2026-07-24", end], "files": {PANEL_FILE: _sha(folder / PANEL_FILE)}, **said}))
    return folder


def _factors(runtime, steps=(("1900-01-01", 1.0), ("2026-12-23", 2.0)), read="2026-12-25T01:00:00+00:00", name="pit_2026-12-25",
             made="2026-12-25T02:00:00+00:00", symbol=SYMBOL):
    folder = runtime / "data/u0" / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"symbol": symbol, "effective_date": pd.Timestamp(day), "hfq_factor": value, "retrieved_at": read} for day, value in steps]
                 ).to_parquet(folder / "adjust_factors.parquet", index=False)
    (folder / "adjust_factors_manifest.json").write_text(json.dumps({"failed": 0, "rows": len(steps), "generated": made}))


def _actions(runtime, rows, name="pit_2026-12-25"):
    folder = runtime / "data/u0" / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"symbol": SYMBOL, "ex_date": pd.Timestamp(day), "cash_dividend_per_share": cash, "stock_dividend_ratio": shares,
                   "rights_ratio": 0.0} for day, cash, shares in rows]).to_parquet(folder / "corporate_actions.parquet", index=False)
    (folder / "corporate_actions_manifest.json").write_text(json.dumps({"failed": 0, "rows": len(rows), "generated": "2026-12-25T02:00:00+00:00"}))


def _snapshot(runtime, day, close, previous, volume=500.0, symbol=SYMBOL, quality="OK", status=None, **prices):
    folder = runtime / market_day.SNAPSHOTS / day
    folder.mkdir(parents=True, exist_ok=True)
    _rows([(day, close, volume)], symbol).assign(prev_close=previous, quality_status=quality, **prices).to_parquet(folder / "daily_bars.parquet", index=False)
    pd.DataFrame([{"symbol": symbol, "prev_close": previous, "limit_up": round(previous * 1.1, 2), "limit_down": round(previous * 0.9, 2),
                   "risk_warning": False, "security_name": "浦发银行", "trading_status": status or ("TRADED" if volume else "HALTED")}]).to_parquet(folder / "security_evidence.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps({"files": {name: {"sha256": _sha(folder / name)} for name in ("daily_bars.parquet", "security_evidence.parquet")}}))


def _of(runtime, symbol=SYMBOL):
    return StockHistories(runtime).of(symbol)


def test_the_prices_are_adjusted_forward_to_the_last_bar(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    history = _of(runtime)
    assert list(history.bars["close"]) == [10.0, 11.0, 11.0, 12.0] and list(history.raw["close"]) == [20.0, 22.0, 11.0, 12.0]
    assert list(history.bars["volume"]) == [2000.0] * 4 and list(history.bars["amount"]) == [20000.0, 22000.0, 22000.0, 24000.0]
    assert (history.adjustment, history.factors_through, history.previous, history.notes) == ("forward", "2026-12-24", 11.0, ())
    assert history.source.endswith(f"2026-12-24/{PANEL_FILE}")


def test_a_panel_that_is_not_the_one_of_its_manifest_is_no_history(runtime):
    folder = _panel(runtime, _rows(DAYS))
    _factors(runtime)
    _rows(DAYS[:2]).to_parquet(folder / PANEL_FILE, index=False)
    assert _of(runtime) is None
    _panel(runtime, _rows(DAYS[:2]), end="2026-12-22")  # an older whole one serves
    assert len(_of(runtime).bars) == 2


def test_snapshots_after_the_panel_go_on_and_shared_days_must_agree(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime, read="2026-12-29T01:00:00+00:00")
    _snapshot(runtime, "2026-12-24", 12.01, 11.0)
    _snapshot(runtime, "2026-12-25", 12.6, 12.0)
    history = _of(runtime)
    assert list(history.raw["close"])[-2:] == [12.0, 12.6] and history.previous == 12.0
    assert history.notes == ("日线面板与收盘快照在 2026-12-24 的价格不一致，图上用的是面板",)


def test_an_ex_date_the_factors_were_read_before_is_taken_from_the_exchange(runtime):
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))
    _factors(runtime)                                    # read 25 December: it knows the days up to the 24th
    _snapshot(runtime, "2026-12-25", 6.3, 6.0)           # five for five, says the exchange
    _snapshot(runtime, "2026-12-28", 6.4, 6.3)
    history = _of(runtime)
    assert list(history.bars["close"]) == [5.0, 5.5, 5.5, 6.0, 6.3, 6.4] and list(history.bars["volume"])[0] == 4000.0
    assert history.previous == 6.3 and "2026-12-25 除权：按交易所公布的昨收调整（复权因子读到这一天之前）" in history.notes
    assert history.factors_through == "2026-12-24"


def test_a_day_nobody_can_say_an_ex_date_of_is_named(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime, read="2026-12-23T01:00:00+00:00")   # read on the ex-date itself, without any snapshot
    assert any(note.startswith("复权因子读到 2026-12-23 之前，之后的 2 天") for note in _of(runtime).notes)


def test_what_is_wrong_or_lacking_is_said(runtime):
    rows = _rows(DAYS)
    rows.loc[0, "amount"] = 20000 * 100.0
    rows.loc[1, "amount"] = float("nan")
    _panel(runtime, rows, unexplained_sessions_by_name={SYMBOL: 3}, continuity={"withheld": [SYMBOL]})
    _factors(runtime, steps=(("1900-01-01", 1.0),))
    _actions(runtime, [("2026-12-23", 0.0, 1.0), ("2026-12-21", 1.0, 0.0)])   # the first bar has nothing before it
    assert _of(runtime).notes == (
        "续接日线与认证面板对不上，认证面板之后的部分没有接上", "有 3 个交易日缺记录，原因不明",
        "有 1 天的成交量与成交额对不上（最近一天 2026-12-21），用到成交量的数值在这些天前后不可靠",
        "有 1 天没有成交额（最近一天 2026-12-22）", "2026-12-23 公告过分红送转，复权因子里没有这一步：这些天的价格没有调整")


def test_the_newest_table_of_factors_that_has_the_stock_is_taken(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    _factors(runtime, steps=(("1900-01-01", 1.0),), name="pit", made="2026-12-30T00:00:00+00:00")
    _factors(runtime, symbol="000001.SZ", name="pit_2026-12-26", made="2026-12-26T00:00:00+00:00")
    assert list(_of(runtime).bars["close"])[:2] == [10.0, 11.0]


def test_without_factors_the_prices_are_not_adjusted_and_said_so(runtime, monkeypatch):
    _panel(runtime, _rows(DAYS))
    monkeypatch.setattr(notice_distributions, "load_notice_distributions", lambda: (pd.DataFrame(), pd.Series(dtype=object)))
    history = _of(runtime)
    assert list(history.bars["close"]) == [20.0, 22.0, 11.0, 12.0] and (history.adjustment, history.factors_through) == ("none", None)
    assert history.notes == ("没有这只股票的复权因子：价格不复权，除权日会出现缺口",)
    assert _of(runtime, "000001.SZ") is None


@pytest.fixture
def client(runtime):
    settings = ApiSettings(project_root=runtime.parent, runtime_root=runtime, cache_root=runtime / "cache", jobs_root=runtime / "jobs")
    with TestClient(create_app(settings)) as api:
        yield api


def test_the_stock_page_is_given_the_adjusted_history(client, runtime):
    _panel(runtime, _rows(DAYS[:3]), end="2026-12-23")
    _factors(runtime)
    stock = client.get(f"/api/market/stocks/{SYMBOL}/local").json()["data"]
    assert [bar["close"] for bar in stock["bars"]] == [10.0, 11.0, 11.0] and [bar["scale"] for bar in stock["bars"]] == [0.5, 0.5, 1.0]
    assert (stock["adjustment"], stock["factorsThrough"], stock["asOf"], stock["barsThrough"]) == ("forward", "2026-12-24", "2026-12-23", "2026-12-23")
    # the ex-date: the change is against the exchange's previous close, not against the 22 traded the day before
    assert (stock["snapshot"]["lastPrice"], stock["snapshot"]["prevClose"], stock["snapshot"]["changePercent"]) == (11.0, 11.0, 0.0)
    assert stock["flags"] == {"st": None, "limit": None} and stock["priceNotes"] == []
    _snapshot(runtime, "2026-12-24", 12.1, 11.0)
    stock = client.get(f"/api/market/stocks/{SYMBOL}/local").json()["data"]
    assert [bar["close"] for bar in stock["bars"]] == [10.0, 11.0, 11.0, 12.1] and stock["asOf"] == "2026-12-24"
    assert stock["flags"] == {"st": False, "limit": "up"} and stock["name"] == "浦发银行"


def test_the_english_page_is_told_in_english(client, runtime):
    _panel(runtime, _rows(DAYS), unexplained_sessions_by_name={SYMBOL: 3})
    _factors(runtime)
    stock = client.get(f"/api/market/stocks/{SYMBOL}/local", headers={"Accept-Language": "en"}).json()["data"]
    assert stock["priceNotes"] == ["Missing sessions without a known reason: 3"]


def test_the_daily_panel_alone_says_what_its_older_prices_are(client, runtime):
    path = runtime / market_day.PANEL
    path.parent.mkdir(parents=True)
    _rows(DAYS).assign(is_st=False, is_st_provenance="x", is_limit_up=0.0, is_limit_down=0.0,
                       trade_date=pd.to_datetime(["2026-05-15", "2026-05-18", "2026-05-19", "2026-05-20"])).to_parquet(path, index=False)
    stock = client.get(f"/api/market/stocks/{SYMBOL}/local").json()["data"]
    assert stock["adjustment"] == "none" and "前复权价" in stock["priceNotes"][0]


def test_the_history_is_read_again_only_when_a_file_changes(runtime, monkeypatch):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    histories, read = StockHistories(runtime), []
    reading = stock_history.pq.read_table
    monkeypatch.setattr(stock_history.pq, "read_table",           # pandas reads the other tables with it too
                        lambda path, **options: (read.append(path) if getattr(path, "name", None) == PANEL_FILE else None) or reading(path, **options))
    assert histories.of(SYMBOL) is histories.of(SYMBOL) and len(read) == 1
    _snapshot(runtime, "2026-12-28", 12.6, 12.0)
    assert len(histories.of(SYMBOL).bars) == 5 and len(read) == 2


def _calendar(runtime, days):
    path = runtime / "data/u0/pit/trading_calendar.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": pd.to_datetime(days), "is_open": True}).to_parquet(path, index=False)


#: The sessions of the examples below.
SESSIONS = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29"]


def test_a_missed_evening_is_not_taken_for_an_ex_date(runtime):
    """No capture of the 25th: the exchange's previous close of the 28th is the close of the 25th, which nobody holds."""
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))                                # ends on the 24th at 12.0
    _factors(runtime)
    _snapshot(runtime, "2026-12-28", 13.1, 13.0)
    history = _of(runtime)
    assert list(history.bars["close"]) == [10.0, 11.0, 11.0, 12.0, 13.1]
    assert "2026-12-24 与 2026-12-28 之间缺 2026-12-25，不知道其间有没有除权，价格没有调整" in history.notes
    assert not any("除权：按交易所" in note for note in history.notes)
    _snapshot(runtime, "2026-12-25", 13.0, 12.0)                # captured after all: an ordinary rise, and no ex-date
    assert list(_of(runtime).bars["close"]) == [10.0, 11.0, 11.0, 12.0, 13.0, 13.1]
    assert not any("除权" in note for note in _of(runtime).notes)


def test_a_record_set_aside_is_not_taken_for_an_ex_date(runtime):
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows([*DAYS[:2], DAYS[3]]))                # the 23rd is in quarantine
    _factors(runtime, steps=(("1900-01-01", 1.0),), read="2026-12-23T01:00:00+00:00")
    _snapshot(runtime, "2026-12-24", 12.0, 11.0)
    history = _of(runtime)
    assert list(history.bars["close"]) == [20.0, 22.0, 12.0]
    assert "2026-12-22 与 2026-12-24 之间缺 2026-12-23，不知道其间有没有除权，价格没有调整" in history.notes


def test_a_step_the_table_already_holds_is_not_applied_again(runtime):
    """Read on the ex-date itself, after the vendor had put it in."""
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))
    _factors(runtime, read="2026-12-23T01:00:00+00:00")         # the table has the step of the 23rd
    _snapshot(runtime, "2026-12-23", 11.0, 11.0)
    _snapshot(runtime, "2026-12-24", 12.0, 11.0)
    history = _of(runtime)
    assert list(history.bars["close"]) == [10.0, 11.0, 11.0, 12.0]
    assert not any("除权：按交易所" in note for note in history.notes)


def test_volume_published_100_times_too_large_is_put_right_where_the_row_proves_it(runtime):
    rows = _rows(DAYS)
    rows.loc[0, "volume"] = rows.loc[0, "volume"] * 100                     # value over volume / 100 is a price of the day
    rows.loc[1, "volume"] = rows.loc[1, "volume"] * 50                      # no proof: stays, and is said to be wrong
    _panel(runtime, rows)
    _factors(runtime)
    history = _of(runtime)
    assert list(history.raw["volume"]) == [1000.0, 50000.0, 2000.0, 2000.0]
    assert "在 1 天里，发布的成交量大了 100 倍，已按成交额更正" in history.notes
    assert any(note.startswith("有 1 天的成交量与成交额对不上") for note in history.notes)


def _market_day(client, runtime, days):
    path = runtime / market_day.PANEL
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = _rows([(day, 10.0, 1000.0) for day in days]).assign(is_st=False, is_st_provenance="x", is_limit_up=0.0, is_limit_down=0.0)
    other = pd.concat([frame.assign(symbol=code) for code in ("000001.SZ", "000002.SZ")])
    other.to_parquet(path, index=False)
    return client.get(f"/api/market/stocks/{SYMBOL}/local").json()["data"]


def test_a_stock_without_a_bar_on_the_markets_last_day_is_marked(client, runtime):
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    stock = _market_day(client, runtime, ["2026-12-25", "2026-12-28"])
    assert stock["trading"] == {"state": "halted", "lastDay": "2026-12-24", "since": "2026-12-25", "marketDay": "2026-12-28"}
    assert stock["industry"] is None


def test_a_delisted_stock_is_marked_with_its_last_day_and_names_lose_their_padding(client, runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    master = runtime / "data/u0/security_master.parquet"
    master.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"symbol": SYMBOL, "name": "五 粮 液 A", "status": "delisted", "board": "SH_Main", "listing_date": "2000-01-01",
                   "delisting_date": "2026-12-25"}]).to_parquet(master, index=False)
    stock = _market_day(client, runtime, ["2026-12-24", "2026-12-28"])
    assert stock["name"] == "五粮液 A" and stock["trading"]["state"] == "delisted" and stock["trading"]["lastDay"] == "2026-12-24"


def test_ex_dates_carry_the_announced_amounts_and_unannounced_steps_stand_alone(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)  # the price halves on 23 December
    assert _of(runtime).ex_dates == ({"date": "2026-12-23", "cash": None, "bonus": None, "transfer": None},)
    _actions(runtime, [("2026-12-22", 0.5, 0.0), ("2026-12-23", 0.0, 1.0)])
    assert _of(runtime).ex_dates == ({"date": "2026-12-22", "cash": 0.5, "bonus": 0.0, "transfer": 0.0},
                                     {"date": "2026-12-23", "cash": 0.0, "bonus": 1.0, "transfer": 0.0})


def test_a_halt_over_an_ex_date_with_every_evening_captured_is_adjusted(runtime):
    """Halted on 23 and 24 December, ten for ten meanwhile: the exchange's previous close of the 25th is 6 after 12."""
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS[:2]), end="2026-12-22")
    _factors(runtime, steps=(("1900-01-01", 1.0),), read="2026-12-23T01:00:00+00:00")
    for day in ("2026-12-23", "2026-12-24"):
        _snapshot(runtime, day, 22.0, 22.0, volume=0.0)        # named by the evidence, no trade
    _snapshot(runtime, "2026-12-25", 11.5, 11.0)
    history = _of(runtime)
    assert list(history.bars["close"]) == [10.0, 11.0, 11.5]
    assert "2026-12-25 除权：按交易所公布的昨收调整（复权因子读到这一天之前）" in history.notes
    assert not any("之间缺" in note for note in history.notes)


def test_a_snapshot_row_whose_prices_contradict_each_other_is_not_drawn_and_a_doubtful_one_is_said(runtime):
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    _snapshot(runtime, "2026-12-25", 13.0, 12.0, high=12.5, low=13.5)
    _snapshot(runtime, "2026-12-28", 13.1, 13.0, quality="SUSPECT")
    history = _of(runtime)
    assert [day.date().isoformat() for day in history.bars["trade_date"]][-2:] == ["2026-12-24", "2026-12-28"]
    assert history.doubtful == ("2026-12-28",)
    assert "2026-12-25 的收盘快照里这只股票的价格自相矛盾，没有用它" in history.notes
    assert "2026-12-28 的收盘快照把这只股票的记录标为存疑，图上仍用了它" in history.notes
    assert not any("除权：按交易所" in note for note in history.notes)  # the 25th traded: its change is no ex-date


def test_a_volume_100_times_too_large_is_put_right_though_the_days_range_cannot_prove_it(runtime):
    rows = _rows(DAYS)
    rows.loc[2, ["high", "low"]] = [11.02, 10.98]
    rows.loc[2, "amount"] = 11.3 * 20.0                      # over volume / 100 = 11.3, outside the narrow range
    _panel(runtime, rows)
    _factors(runtime)
    history = _of(runtime)
    assert list(history.raw["volume"]) == [1000.0, 1000.0, 20.0, 2000.0]


def test_a_day_that_traded_but_whose_bar_the_capture_refused_is_no_halt_and_makes_no_ex_date(runtime):
    """No volume came for the 25th, so there is no bar; the close of the 28th is told against its unknown close of 9."""
    _calendar(runtime, SESSIONS)
    _panel(runtime, _rows(DAYS))                                # ends on the 24th at 12.0
    _factors(runtime)
    _snapshot(runtime, "2026-12-25", 9.0, 12.0, volume=0.0, status="TRADED")
    _snapshot(runtime, "2026-12-28", 9.1, 9.0)
    history = _of(runtime)
    assert list(history.bars["close"]) == [10.0, 11.0, 11.0, 12.0, 9.1]
    assert "2026-12-24 与 2026-12-28 之间缺 2026-12-25，不知道其间有没有除权，价格没有调整" in history.notes
    assert not any("除权：按交易所" in note for note in history.notes)


def test_two_distributions_of_one_ex_date_are_summed(runtime):
    _panel(runtime, _rows(DAYS))
    _factors(runtime)
    _actions(runtime, [("2026-12-23", 0.1, 0.0), ("2026-12-23", 0.25, 0.5)])
    (event,) = _of(runtime).ex_dates
    assert event["date"] == "2026-12-23" and event["cash"] == pytest.approx(0.35) and event["bonus"] == pytest.approx(0.5)

