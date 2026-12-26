"""ENG_PANEL33: dated states of the certified panel, on made-up rows."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest.quarantine import load_windows
from quantagent.data.ashare import execution_panel as ep
from quantagent.data.ashare import gold_bridge as gb
from quantagent.data.ashare import panel_states as ps

REPO = Path(__file__).resolve().parents[2]
DAYS = pd.bdate_range("2024-03-04", periods=8)
NEW_COLUMNS = ["buy_excluded", "buy_excluded_reason", "amount_source"]  # not in r29's execution panel


def _rows(*symbols, days=DAYS):
    return pd.DataFrame([{"symbol": s, "trade_date": d} for s in symbols for d in days])


def _spells():
    shenzhen = pd.DataFrame({"symbol": ["000004.SZ"], "effective_start": [DAYS[1]], "effective_end": [DAYS[3]]})
    shanghai = pd.DataFrame({
        "symbol": ["600001.SH"] * 3, "start_date": [DAYS[0], DAYS[2], DAYS[6]],
        "end_date": [DAYS[1], DAYS[3], DAYS[7]], "is_st": [False, True, False], "evidence_id": "X"})
    return ps.st_spells(shenzhen, shanghai)


def _states(symbol, spells, complete=("SZ",)):
    return gb.spell_state(_rows(symbol), spells, complete=complete).tolist()


def test_shenzhens_end_day_is_the_first_day_out_of_st():
    assert _states("000004.SZ", _spells()) == ["FALSE", "TRUE", "TRUE"] + ["FALSE"] * 5


def test_the_old_interval_rule_was_one_day_too_long_on_shenzhens_register():
    """Guards the fix: r29 read the register with the suspensions' inclusive end."""
    spells = _spells().query("symbol == '000004.SZ'")
    old = gb._interval_mask(_rows("000004.SZ"), spells, available={"SZ"}).tolist()
    assert old == ["FALSE", "TRUE", "TRUE", "TRUE"] + ["FALSE"] * 4
    masked = gb.build_masks(_rows("000004.SZ").assign(close=10.0), master=_master("000004.SZ"),
                            st=spells, st_available={"SZ"})
    assert masked["mask_is_st"].tolist() == ["FALSE", "TRUE", "TRUE"] + ["FALSE"] * 5


def test_shanghais_end_day_is_the_last_day_in_and_a_day_without_a_spell_is_unknown():
    assert _states("600001.SH", _spells()) == [
        "FALSE", "FALSE", "TRUE", "TRUE", "UNKNOWN", "UNKNOWN", "FALSE", "FALSE"]
    assert set(_states("600002.SH", _spells())) == {"UNKNOWN"}
    assert set(_states("920001.BJ", _spells())) == {"UNKNOWN"}
    assert set(_states("000001.SZ", _spells())) == {"FALSE"}


def test_only_shenzhens_stocks_come_from_shenzhens_register():
    with pytest.raises(gb.GoldBridgeError, match="another exchange.*920001.BJ"):
        ps.st_spells(pd.DataFrame({"symbol": ["000004.SZ", "920001.BJ"], "effective_start": DAYS[1], "effective_end": DAYS[3]}),
                     pd.DataFrame(columns=["symbol", "start_date", "end_date", "is_st", "evidence_id"]))


def test_overlapping_spells_are_refused():
    twice = pd.concat([_spells(), _spells()], ignore_index=True)
    with pytest.raises(gb.GoldBridgeError, match="overlap"):
        _states("000004.SZ", twice)


def test_a_spell_that_starts_before_an_open_one_has_ended_is_refused():
    open_ended = pd.DataFrame({"symbol": "000004.SZ", "effective_start": [DAYS[1], DAYS[4]],
                               "effective_end": [pd.NaT, DAYS[6]], "state": ["TRUE", "FALSE"]})
    with pytest.raises(gb.GoldBridgeError, match="overlap"):
        _states("000004.SZ", open_ended)


def test_a_one_day_suspension_still_covers_its_day():
    halt = pd.DataFrame({"symbol": ["000004.SZ"], "effective_start": [DAYS[2]], "effective_end": [DAYS[2]]})
    masked = gb.build_masks(_rows("000004.SZ"), master=_master("000004.SZ"), suspension=halt)
    assert masked.loc[masked["mask_is_suspended"] == "TRUE", "trade_date"].tolist() == [DAYS[2]]


# ---- delisting periods ------------------------------------------------------
def _periods(tmp_path):
    names = pd.DataFrame({
        "code": ["000005", "000005", "000006"], "change_date": [DAYS[0], DAYS[2], DAYS[1]],
        "name_before": ["甲", "*ST甲", "乙"], "name_after": ["*ST甲", "甲退", "丙"]})
    event = {"event": "DELIST_PERIOD", "effective_basis": "body:delist_period_start", "title": "进入退市整理期",
             "announcement_date": DAYS[2], "effective_date": DAYS[3]}
    pd.DataFrame([{**event, "symbol": "600003.SH", "announcement_id": "1"},
                  # A notice of a month later does not start the period again; Shenzhen's start is the short name's.
                  {**event, "symbol": "600003.SH", "announcement_id": "2", "announcement_date": DAYS[2] + pd.Timedelta(days=40),
                   "effective_date": DAYS[3] + pd.Timedelta(days=40)},
                  {**event, "symbol": "000005.SZ", "announcement_id": "3"}]).to_parquet(tmp_path / "events.parquet")
    dates = pd.Series({"000005.SZ": DAYS[5], "600003.SH": DAYS[6], "600004.SH": DAYS[7], "000006.SZ": pd.NaT})
    bars = _rows("600004.SH", days=pd.bdate_range("2024-01-01", periods=40))
    return ps.delisting_periods(names, tmp_path / "events.parquet", dates, bars), bars


def test_a_period_runs_from_the_name_or_the_notice_to_the_delisting(tmp_path):
    periods, _ = _periods(tmp_path)
    known = ps.announced(periods).set_index("symbol", verify_integrity=True)
    assert known["effective_start"].to_dict() == {"000005.SZ": DAYS[2], "600003.SH": DAYS[3]}
    assert known["effective_end"].to_dict() == {"000005.SZ": DAYS[5], "600003.SH": DAYS[6]}


def test_a_stock_delisted_without_a_notice_is_counted_and_not_shown_in_any_row(tmp_path):
    periods, bars = _periods(tmp_path)
    silent = periods[periods["state"] == "UNKNOWN"]
    assert silent["symbol"].tolist() == ["600004.SH"]
    assert silent["effective_start"].iloc[0] == bars["trade_date"].iloc[-30]
    masked = gb.build_masks(bars.assign(close=10.0), master=_master("600004.SH"), st_available=True,
                            delisting_periods=ps.announced(periods))
    assert not masked["in_delisting_period"].any()


# ---- masks, limits, labels --------------------------------------------------
def _master(*symbols, board=None):
    boards = {"SH": "SH_Main", "SZ": "SZ_Main", "BJ": "BSE"}
    return pd.DataFrame([{"symbol": s, "board": board or boards[s[-2:]], "status": "listed",
                          "listing_date": pd.Timestamp("2001-01-02"), "delisting_date": pd.NaT} for s in symbols])


def _bars(symbol, closes, days=None):
    days = DAYS[:len(closes)] if days is None else days
    return pd.DataFrame({"symbol": symbol, "trade_date": days, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": 1e6, "amount": np.asarray(closes) * 1e6,
                         "adjust_factor": 1.0, "sessions_since_listing": 1000.0 + np.arange(len(closes))})


def _limit(symbol, closes, *, days=None, **kw):
    masked = gb.build_masks(_bars(symbol, closes, days), master=_master(symbol), st_available=True, **kw)
    return masked["mask_limit_up"].tolist()


def test_an_s_share_is_sealed_at_five_percent_until_its_reform():
    before = pd.bdate_range("2018-09-24", periods=3)
    after = pd.bdate_range("2018-10-08", periods=3)
    kw = {"limit_exceptions": ps.LIMIT_EXCEPTIONS}
    assert _limit("600733.SH", [10.0, 10.5, 10.5], days=before, **kw)[1] == "TRUE"
    assert _limit("600733.SH", [10.0, 10.5, 10.5], days=before)[1] == "FALSE"
    assert _limit("600733.SH", [10.0, 10.5, 10.5], days=after, **kw)[1] == "FALSE"
    from_july = pd.bdate_range("2026-07-13", periods=3)
    assert _limit("600182.SH", [10.0, 10.5, 10.5], days=from_july, **kw)[1] == "TRUE"
    # ST or not: other ST stocks have a 10 % limit from 2026-07-06 on.
    st = pd.DataFrame({"symbol": ["600182.SH"], "effective_start": [from_july[0]], "effective_end": [pd.NaT]})
    assert _limit("600182.SH", [10.0, 10.5, 10.5], days=from_july, st=st, **kw)[1] == "TRUE"
    assert _limit("600182.SH", [10.0, 10.5, 10.5], days=from_july, st=st)[1] == "FALSE"
    assert not ps.LIMIT_EXCEPTIONS.query("symbol == '600182.SH' and effective_start == '2026-07-06'")["verified"].any()


def test_a_known_wrong_reference_price_leaves_the_limit_unknown():
    wrong = pd.DataFrame({"symbol": ["600001.SH"], "trade_date": [DAYS[1]]})
    assert _limit("600001.SH", [10.0, 11.0, 11.0], unknown_reference=wrong)[1:] == ["UNKNOWN", "FALSE"]
    assert _limit("600001.SH", [10.0, 11.0, 11.0])[1] == "TRUE"


def _labelled(**kw):
    days = pd.bdate_range("2025-08-20", periods=12)
    bars = pd.concat([_bars(s, np.linspace(10, 11, 12), days) for s in ("000001.SZ", "600001.SH", "920001.BJ")])
    period = pd.DataFrame({"symbol": ["000001.SZ"], "effective_start": [days[4]], "effective_end": [pd.NaT],
                           "state": ["TRUE"]})
    masked = gb.build_masks(bars.reset_index(drop=True), master=_master("000001.SZ", "600001.SH", "920001.BJ"),
                            st_available={"SZ", "SH"}, delisting_periods=period)
    return gb.build_labels(masked, horizons=[1, 5], **kw), days


def test_unknown_st_and_the_delisting_period_leave_the_training_rows():
    (kept, reasons), days = _labelled()
    assert set(kept["symbol"]) == {"000001.SZ", "600001.SH"}
    assert reasons["st_unknown_at_t"] == 12 and reasons["delisting_period_at_t"] == 8
    assert kept.loc[kept["symbol"] == "000001.SZ", "trade_date"].max() == days[3]


def test_no_label_reads_a_price_after_the_last_exit():
    last = pd.Timestamp("2025-08-29")
    (kept, _), _ = _labelled(last_exit=last)
    (full, _), _ = _labelled()
    for h in (1, 5):
        ends_later = kept[f"label_end_{h}d"] > last
        assert ends_later.any() and kept.loc[ends_later, f"forward_return_{h}d"].isna().all()
        same = ~ends_later
        assert kept.loc[same, f"forward_return_{h}d"].equals(full.loc[same, f"forward_return_{h}d"])
    assert kept["label_withheld"].equals((kept[["label_end_1d", "label_end_5d"]] > last).any(axis=1))
    assert kept["trade_date"].equals(full["trade_date"])
    assert kept.loc[kept["trade_date"] >= last, "entry_close_t1"].isna().all()
    assert last < load_windows()[0][0].start


# ---- execution panel and evaluator ------------------------------------------
def _execution(tmp_path=None):
    symbols = ("000001.SZ", "600001.SH", "920001.BJ")
    bars = pd.concat([_bars(s, [10.0] * 8) for s in symbols], ignore_index=True)
    bars = bars[~((bars["symbol"] == "920001.BJ") & (bars["trade_date"] == DAYS[3]))].reset_index(drop=True)
    masks = {"mask_is_suspended": "FALSE", "mask_limit_up": "FALSE", "mask_limit_down": "FALSE"}
    spells = _spells().query("symbol == '600001.SH'")
    bars["mask_is_st"] = gb.spell_state(bars, spells, complete={"SZ"})
    period = pd.DataFrame({"symbol": ["000001.SZ"], "effective_start": [DAYS[5]], "effective_end": [pd.NaT],
                           "state": ["TRUE"]})
    gaps = pd.DataFrame({"symbol": ["920001.BJ"], "trade_date": [DAYS[3]], "classification": "SUSPENDED"})
    return ep.build_execution_panel(bars.assign(**masks), session_gaps=gaps, factors=None, st=spells,
                                    st_coverage={"SZ"}, delisting_periods=period)


def test_the_execution_panel_says_what_may_not_be_bought_and_why():
    panel, stats = _execution()
    got = panel.pivot(index="trade_date", columns="symbol", values="buy_excluded_reason")
    assert got["000001.SZ"].tolist() == [""] * 5 + ["delisting_period"] * 3
    assert got["600001.SH"].tolist() == [""] * 4 + ["st_unknown"] * 2 + [""] * 2
    assert set(got["920001.BJ"]) == {"st_unknown"}
    assert (panel["buy_excluded"] == (panel["buy_excluded_reason"] != "")).all()
    assert stats["buy_excluded_rows"] == {"st_unknown": 10, "delisting_period": 3}
    assert not panel.loc[panel["symbol"] == "600001.SH"].query("st_status == 'TRUE'")["buy_excluded"].any()


@pytest.fixture()
def protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    return importlib.import_module("baseline_protocol")


@pytest.mark.parametrize("top_k", [None, 2])
def test_no_book_targets_an_excluded_stock_and_a_panel_without_the_column_is_as_before(protocol, top_k):
    panel, _ = _execution()
    preds = panel.assign(alpha_score=panel["symbol"].map({"920001.BJ": 3.0, "000001.SZ": 2.0, "600001.SH": 1.0}))
    new = protocol._target_weights(preds, "alpha_score", top_k, eligible_only=True)
    held = new.stack()
    held = held[held > 0].index
    bad = panel[panel["buy_excluded"]].set_index(["trade_date", "symbol"]).index
    assert not held.isin(bad).any()
    assert "920001.BJ" not in new.columns
    without = preds.drop(columns=["buy_excluded", "buy_excluded_reason"])
    old = protocol._target_weights(without, "alpha_score", top_k, eligible_only=True)
    allowed = protocol._target_weights(preds.assign(buy_excluded=False), "alpha_score", top_k, eligible_only=True)
    pd.testing.assert_frame_equal(old, allowed)
    assert (old["920001.BJ"] > 0).any()


def _evaluate(protocol, tmp_path, panel, monkeypatch, **score_columns):
    """The whole evaluation: score file, panel file, targets, simulated orders."""
    monkeypatch.chdir(tmp_path)  # the simulator's audit log goes to the working folder
    scores = {"920001.BJ": 3.0, "000001.SZ": 2.0, "600001.SH": 1.0}
    preds = panel.loc[panel["volume"] > 0, ["symbol", "trade_date"]]
    preds.assign(alpha_score=preds["symbol"].map(scores), **score_columns).to_parquet(tmp_path / "preds.parquet")
    panel.to_parquet(tmp_path / "execution_panel.parquet", index=False)
    results: dict = {}
    out = protocol.evaluate(
        str(tmp_path / "preds.parquet"), top_k=2, start=str(DAYS[0].date()), end=str(DAYS[-1].date()), slippage_bps=8.0,
        variants=["B_flags_eligible"], panel_path=str(tmp_path / "execution_panel.parquet"), keep_results=results,
        initial_cash=100_900.0)  # leaves room for the costs of a full book
    trades = results["B_flags_eligible"].trades
    return out, trades[trades["filled_quantity"] > 0]


def _executed():
    return _execution()[0]


def test_a_full_evaluation_never_buys_an_excluded_stock_and_sells_one_that_becomes_so(protocol, tmp_path, monkeypatch):
    # The score file's own column says every stock may be bought; the panel decides.
    out, fills = _evaluate(protocol, tmp_path, _executed(), monkeypatch, buy_excluded=False)
    buys, sells = fills[fills["side"] == "buy"], fills[fills["side"] == "sell"]
    assert set(buys.loc[buys["symbol"] == "000001.SZ", "trade_date"].astype("datetime64[ns]")) <= set(DAYS[1:6])
    assert "000001.SZ" in set(buys["symbol"]) and "920001.BJ" not in set(buys["symbol"])
    # On day 5 no stock is allowed and the book stands still; the signal of day 6 sells.
    assert sells.loc[sells["symbol"] == "000001.SZ", "trade_date"].astype("datetime64[ns]").tolist() == [DAYS[7]]
    assert out["variants"]["B_flags_eligible"]["st_unknown_buy_value_share"] == 0
    # A panel without the column, as r29: the stock of unknown state is bought.
    _, before = _evaluate(protocol, tmp_path, _executed().drop(columns=NEW_COLUMNS), monkeypatch)
    assert "920001.BJ" in set(before.loc[before["side"] == "buy", "symbol"])


def test_a_full_evaluation_stops_where_a_scored_row_has_no_value(protocol, tmp_path, monkeypatch):
    panel = _executed()
    panel["buy_excluded"] = panel["buy_excluded"].astype("boolean").mask(
        (panel["symbol"] == "600001.SH") & (panel["trade_date"] == DAYS[2]))
    with pytest.raises(ValueError, match="1 scored rows have no buy_excluded value"):
        _evaluate(protocol, tmp_path, panel, monkeypatch)


@pytest.mark.parametrize("spoil", [
    lambda p: p.rename(columns={"buy_excluded": "excluded"}), lambda p: p.drop(columns="buy_excluded"),
    lambda p: p.drop(columns=["buy_excluded", "buy_excluded_reason"])])
def test_a_panel_of_the_new_kind_without_its_column_is_refused(protocol, tmp_path, monkeypatch, spoil):
    with pytest.raises(ValueError, match="without its column buy_excluded"):
        _evaluate(protocol, tmp_path, spoil(_executed()), monkeypatch)


def test_the_manifest_alone_tells_the_kind_of_a_panel(protocol, tmp_path, monkeypatch):
    bare = _executed().drop(columns=NEW_COLUMNS)
    (tmp_path / "execution_panel_manifest.json").write_text('{"schema": "s", "columns": ["symbol", "buy_excluded"]}')
    with pytest.raises(ValueError, match="without its column buy_excluded"):
        _evaluate(protocol, tmp_path, bare, monkeypatch)
