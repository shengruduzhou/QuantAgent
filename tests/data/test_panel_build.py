"""ENG_PANEL33: one small build from made-up inputs, from the raw bars to the files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts import build_u0_full_universe_gold as builder
from tests.blinded_panel import FALLEN
from tests.test_label_end_dates import _raw_store

LAST = pd.Timestamp("2025-08-29")


def _build(u0, out, monkeypatch, *extra):
    monkeypatch.setattr("sys.argv", ["x", "--u0-root", str(u0), "--output", str(out), "--start-date", "2023-07-03", *extra])
    return builder.main()


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    u0 = _raw_store(tmp_path_factory.mktemp("panel") / "u0")
    bars = pd.read_parquet(u0 / "panel/daily_bars_raw.parquet")
    # A Beijing stock, an empty turnover the second source has, an ex-date, a sealed limit-up.
    beijing = bars[bars["symbol"] == "600003.SH"].assign(symbol="920001.BJ")
    bars = pd.concat([bars, beijing], ignore_index=True).sort_values(["symbol", "trade_date"], ignore_index=True)
    first = bars.index[(bars["symbol"] == "600004.SH") & (bars["trade_date"] == "2024-05-06")][0]
    measured = bars.loc[[first], ["symbol", "trade_date", "amount"]].assign(source="second")
    bars.loc[first, "amount"] = np.nan
    seal = bars.index[(bars["symbol"] == "600005.SH") & (bars["trade_date"] == "2024-07-02")][0]
    prices = ["open", "high", "low", "close"]
    bars.loc[seal, prices] = round(round(bars.loc[seal - 1, "close"], 2) * 1.1 + 1e-9, 2)
    bars.loc[seal, "amount"] = bars.loc[seal, "close"] * bars.loc[seal, "volume"]
    bars.to_parquet(u0 / "panel/daily_bars_raw.parquet", index=False)
    measured.to_parquet(u0 / "second_source/measured_turnover.parquet")
    master = pd.read_parquet(u0 / "security_master.parquet")
    row = master.iloc[[0]].assign(symbol="920001.BJ", exchange="BSE", board="BSE")
    pd.concat([master, row], ignore_index=True).to_parquet(u0 / "security_master.parquet")
    factors = pd.read_parquet(u0 / "pit/adjust_factors.parquet")
    step = pd.DataFrame({"symbol": ["600001.SH"], "effective_date": [pd.Timestamp("2024-06-03")], "hfq_factor": 3.0})
    pd.concat([factors, step], ignore_index=True).to_parquet(u0 / "pit/adjust_factors.parquet")
    return u0


@pytest.fixture(scope="module")
def built(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("build") / "r"
    with pytest.MonkeyPatch.context() as patch:
        assert _build(store, out, patch) == 0
    return out


def _read(built, name):
    return pd.read_parquet(built / f"{name}.parquet")


def test_the_scoring_table_drops_nothing_that_is_known_only_later(built, store):
    scoring, dataset = _read(built, "scoring_panel"), _read(built, "dataset")
    bars = pd.read_parquet(store / "panel/daily_bars_raw.parquet")
    traded = bars[(bars["trade_date"] >= "2023-07-03") & (bars["volume"] > 0)]
    key = ["symbol", "trade_date"]
    assert scoring[key].equals(traded[key].reset_index(drop=True))
    day_before_seal = (scoring["symbol"] == "600005.SH") & (scoring["trade_date"] == "2024-07-01")
    assert day_before_seal.sum() == 1
    assert dataset.query("symbol == '600005.SH' and trade_date == '2024-07-01'").empty
    later = [c for c in scoring.columns if c.startswith(("forward_", "label_", "entry_")) or c in (
        "listing_status", "mask_post_delisting", "eligible_for_training", "unknown_masks")]
    assert later == []


def test_features_of_the_scoring_table_are_those_of_the_dataset(built):
    scoring, dataset = _read(built, "scoring_panel"), _read(built, "dataset")
    both = dataset.merge(scoring, on=["symbol", "trade_date"], how="left", suffixes=("", "_s"), validate="one_to_one")
    for column in builder.FEATURE_COLUMNS:
        pd.testing.assert_series_equal(both[column], both[f"{column}_s"], check_names=False)


def test_the_scoring_table_does_not_change_when_the_future_is_cut_off(built, store, tmp_path, monkeypatch):
    assert _build(store, tmp_path / "cut", monkeypatch, "--end-date", "2025-03-31") in (0, 2)
    cut = pd.read_parquet(tmp_path / "cut/scoring_panel.parquet")
    full = _read(built, "scoring_panel")
    pd.testing.assert_frame_equal(cut, full[full["trade_date"] <= "2025-03-31"].reset_index(drop=True))


def test_what_may_not_be_bought_is_not_trained_on(built):
    dataset, execution = _read(built, "dataset"), _read(built, "execution_panel")
    assert not dataset["symbol"].isin(["920001.BJ"]).any()
    assert set(dataset["mask_is_st"]) == {"FALSE"} and dataset["eligible_for_training"].notna().all()
    beijing = execution[execution["symbol"] == "920001.BJ"]
    assert len(beijing) and beijing["buy_excluded"].all()
    assert execution.query("symbol == @FALLEN")["is_st"].any()


def test_no_file_holds_a_return_that_ends_after_the_last_allowed_day(built):
    for name in ("dataset", "labels"):
        frame = _read(built, name)
        for h in builder.HORIZONS:
            assert (frame[f"label_end_{h}d"] <= LAST).equals(frame[f"forward_return_{h}d"].notna())
        assert frame["label_withheld"].any() and frame.loc[frame["trade_date"] >= LAST, "entry_close_t1"].isna().all()


def test_turnover_is_filled_only_where_it_was_empty_and_says_from_where(built):
    execution = _read(built, "execution_panel")
    filled = execution[execution["amount_source"] == "second"]
    assert filled[["symbol", "trade_date"]].values.tolist() == [["600004.SH", pd.Timestamp("2024-05-06")]]
    assert filled["amount_measured"].all()


def test_the_average_price_is_on_the_scale_of_the_other_prices(built):
    scoring = _read(built, "scoring_panel")
    after = scoring.query("symbol == '600001.SH' and trade_date >= '2024-06-03'")
    assert (after["adjust_factor"] == 3.0).all()
    assert np.allclose(after["adjusted_vwap"], after["close"])


def test_an_average_price_on_the_traded_scale_stops_the_build(built):
    scoring = _read(built, "scoring_panel")
    builder.check_average_price(builder.average_price_counts(scoring))
    adjusted = scoring.assign(adjust_factor=3.0, low=scoring["low"] * 3, high=scoring["high"] * 3)
    with pytest.raises(SystemExit, match="average price"):
        builder.check_average_price(builder.average_price_counts(adjusted))


def test_a_wrong_reference_day_and_the_volumes_that_differ_are_recorded(built):
    execution = _read(built, "execution_panel")
    row = execution.query("symbol == '600001.SH' and trade_date == '2024-06-03'").iloc[0]
    assert (row["limit_up_status"], row["limit_down_status"]) == ("UNKNOWN", "UNKNOWN")
    assert len(_read(built, "known_volume_differences")) == 1
    manifest = json.loads((built / "manifest.json").read_text())
    assert set(manifest["input_sha256"]) == set(builder.INPUT_FILES)
    assert all(len(v["sha256"]) == 64 for v in manifest["input_sha256"].values())
    assert "不得再分发" in manifest["source_terms"]["st_evidence_sse"]
    assert manifest["st_pit_complete"] is False


def test_blocks_of_stocks_change_nothing(built, store, tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "SYMBOLS_PER_BLOCK", 3)
    assert _build(store, tmp_path / "small", monkeypatch) == 0
    for name in ("dataset", "scoring_panel", "execution_panel", "labels"):
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / f"small/{name}.parquet"), _read(built, name))


def test_a_built_panel_is_never_overwritten_and_unaccepted_evidence_is_refused(built, store, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="already holds a panel"):
        _build(store, built, monkeypatch)
    manifest = store / "second_source/st35/st_evidence_sse.manifest.json"
    before = manifest.read_text()
    manifest.write_text(json.dumps({**json.loads(before), "accepted": False}))
    try:
        with pytest.raises(SystemExit, match="not the accepted"):
            _build(store, tmp_path / "x", monkeypatch)
    finally:
        manifest.write_text(before)
