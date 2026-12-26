"""ENG_PANEL33: one small build from made-up inputs, from the raw bars to the files."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from scripts import build_u0_full_universe_gold as builder
from tests.blinded_panel import FALLEN
from tests.test_label_end_dates import _raw_store, register_inputs

LAST = pd.Timestamp("2025-08-29")


def _build(u0, out, monkeypatch, *extra):
    monkeypatch.setattr("sys.argv", ["x", "--u0-root", str(u0), "--output", str(out), "--start-date", "2023-07-03", *extra])
    register_inputs(u0, monkeypatch)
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
    pd.DataFrame({"symbol": ["600001.SH", "600006.SH"], "ex_date": ["2024-06-03", "2024-06-05"]}).to_csv(
        u0 / "second_source/factor_errata.csv", index=False)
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


def test_average_price_and_volume_are_on_the_scale_of_the_other_prices(built):
    scoring = _read(built, "scoring_panel")
    after = scoring.query("symbol == '600001.SH' and trade_date >= '2024-06-03'")
    assert (after["adjust_factor"] == 3.0).all()
    assert np.allclose(after["adjusted_vwap"], after["close"])
    assert np.allclose(after["adjusted_volume"], after["volume"] / 3)
    known = scoring["adjusted_vwap"].notna()
    assert np.allclose((scoring["adjusted_vwap"] * scoring["adjusted_volume"])[known], scoring["amount"][known])


def test_the_volume_ratio_does_not_jump_at_a_share_ex_date():
    days = pd.bdate_range("2024-01-02", periods=60)
    factor = np.where(np.arange(60) < 40, 1.0, 2.0)
    bars = pd.DataFrame({"symbol": "600001.SH", "trade_date": days, **dict.fromkeys(("open", "high", "low", "close"), 10.0),
                         "volume": 1e6 * factor, "amount": 1e7, "adjust_factor": factor})
    assert np.allclose(builder.build_features(bars)["volume_ratio_5_20"].dropna(), 1.0)


@pytest.mark.parametrize("change,raises", [
    ({}, False), ({"adjust_factor": 3.0, "low": 30.0, "high": 30.0}, True),   # an average price on the traded scale
    ({"symbol": "920001.BJ", "low": 30.0, "high": 30.0}, False),              # Beijing is only counted
    ({"symbol": "300657.SZ", "far": 1}, False), ({"far": 1}, True), ({"filled": 1}, True),
    ({"near": 3}, False), ({"near": 4}, True), ({"near": 1, "trade_date": pd.Timestamp("2018-01-02")}, False),
    ({"near": 2, "trade_date": pd.Timestamp("2018-01-02")}, True)])          # at least 99.7 % inside, from 2018 on 99.9 %
def test_an_average_price_off_its_scale_stops_the_build(change, raises):
    rows = pd.DataFrame({"symbol": "600001.SH", "trade_date": pd.Timestamp("2017-05-26"), "low": 10.0, "high": 10.0,
                         "adjusted_vwap": 10.0, "adjust_factor": 1.0, "amount_source": "a", "serving_provider": "a"},
                        index=range(1000))
    if change.pop("far", 0):
        rows.loc[0, "adjusted_vwap"] = 12.0
    rows.loc[:change.pop("near", 0) - 1, "adjusted_vwap"] = 10.5
    if change.pop("filled", 0):
        rows.loc[0, ["adjusted_vwap", "amount_source"]] = [10.02, "second"]
    counts = builder.average_price_rows(rows.assign(**change))
    if raises:
        with pytest.raises(SystemExit, match="average price"):
            builder.check_average_price(counts)
    else:
        builder.check_average_price(counts)


def test_beijings_wrong_volumes_leave_the_average_price_empty(built, store, tmp_path, monkeypatch):
    path = store / "panel/daily_bars_raw.parquet"
    bars = pd.read_parquet(path)
    wrong = bars["symbol"].isin(["920001.BJ", "600002.SH"]) & (bars["trade_date"] == "2024-03-04")
    scoring = builder.scoring_rows(builder.build_features(builder.masked_block(
        bars.assign(volume=bars["volume"].where(~wrong, bars["volume"] * 5), amount_source="a"),
        builder.load_inputs(store, start="2023-07-03", end=""))))
    rows = scoring[scoring["trade_date"] == "2024-03-04"].set_index("symbol")["adjusted_vwap"]
    assert np.isnan(rows["920001.BJ"]) and rows["600002.SH"] > 0 and rows.isna().sum() == 1


def test_the_folds_end_on_the_last_day_whose_label_may_be_read(built):
    dataset = _read(built, "dataset")
    last = dataset.loc[dataset["forward_return_20d"].notna(), "trade_date"].max()
    assert builder.days_with_labels(dataset["trade_date"]).max() == last
    assert json.loads((built / "folds.json").read_text())["folds"][-1]["test_end"] == str(last.date())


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
    assert pd.read_csv(built / "price_limit_exceptions.csv")["symbol"].tolist() == ["600182.SH", "600182.SH", "600733.SH"]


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


@pytest.mark.parametrize("there", ["execution_panel.parquet", "dataset.parquet"])
def test_a_folder_with_either_half_of_a_panel_is_refused(there, tmp_path):
    (tmp_path / there).write_bytes(b"certified")
    with pytest.raises(SystemExit, match="already holds a panel"):
        builder.build(None, tmp_path, hashes={}, rebuild_command="", n_folds=1, volume_differences=None)
    assert [p.name for p in tmp_path.iterdir()] == [there]


def test_inputs_that_are_not_the_registered_ones_are_refused_before_they_are_read(store, tmp_path, monkeypatch):
    register_inputs(store, monkeypatch)
    registered = json.loads(builder.REGISTERED_INPUTS.read_text())
    registered["sha256"]["factor_errata"] = "0" * 64
    monkeypatch.setattr(builder, "REGISTERED_INPUTS", tmp_path / "other.json")
    builder.REGISTERED_INPUTS.write_text(json.dumps(registered))
    monkeypatch.setattr(builder, "load_inputs", lambda *a, **k: pytest.fail("read"))
    monkeypatch.setattr("sys.argv", ["x", "--u0-root", str(store), "--output", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match=r"\['factor_errata'\] are not the inputs registered"):
        builder.main()


def test_the_registered_inputs_are_those_of_the_registration():
    path = builder.REPO / "configs/certified_panel_inputs.json"
    registered = json.loads(path.read_text("utf-8"))
    table = (builder.REPO / registered["registration"].split(",")[0]).read_text("utf-8")
    assert set(registered["sha256"]) == set(builder.INPUT_FILES)
    assert all(len(sha) == 64 and f"`{sha[:16]}…`" in table for sha in registered["sha256"].values())


def test_a_turnover_that_is_there_is_never_replaced():
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])
    panel = pd.DataFrame({"symbol": "600001.SH", "trade_date": days, "amount": [5.0, np.nan], "serving_provider": "first"})
    measured = pd.DataFrame({"symbol": "600001.SH", "trade_date": days, "amount": [6.0, 7.0], "source": "second"})
    filled = builder.fill_measured_turnover(panel, measured)
    assert filled[["amount", "amount_source"]].values.tolist() == [[5.0, "first"], [7.0, "second"]]


def test_evidence_other_than_its_manifest_describes_is_refused(store, tmp_path):
    folder = shutil.copytree(store / "second_source/st35", tmp_path / "st35")
    path = folder / "st_evidence_sse.parquet"
    assert len(builder.accepted_shanghai_evidence(path))
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    with pytest.raises(SystemExit, match="not the accepted"):
        builder.accepted_shanghai_evidence(path)


def test_what_is_read_before_any_rule(store, tmp_path):
    """No B share, sessions counted from the listing day, the last traded rows of a stock without a notice."""
    u0 = shutil.copytree(store, tmp_path / "u0")
    bars, master = pd.read_parquet(u0 / "panel/daily_bars_raw.parquet"), pd.read_parquet(u0 / "security_master.parquet")
    first = bars.loc[bars["symbol"] == "600001.SH", "trade_date"].min()
    master.loc[master["symbol"] == "600001.SH", "listing_date"] = first
    bars.loc[bars.index[bars["symbol"] == FALLEN][-3:], ["volume", "amount"]] = 0.0
    bars = pd.concat([bars, bars[bars["symbol"] == "600001.SH"].assign(symbol="900901.SH")], ignore_index=True)
    master = pd.concat([master, master.iloc[[0]].assign(symbol="900901.SH", security_type="B_share")], ignore_index=True)
    bars.to_parquet(u0 / "panel/daily_bars_raw.parquet", index=False)
    master.to_parquet(u0 / "security_master.parquet")
    got = builder.load_inputs(u0, start="2024-07-01", end="")
    assert "900901.SH" not in set(got.panel["symbol"]) | set(got.master["symbol"]) and got.notes["b_shares_left_out"] == 1
    own = bars[bars["symbol"] == "600001.SH"].reset_index(drop=True)
    count = got.panel[got.panel["symbol"] == "600001.SH"].set_index("trade_date")["sessions_since_listing"]
    assert count.to_dict() == {day: float(i) for i, day in own["trade_date"].items() if day in count.index} and count.min() > 100
    silent = got.delisting_periods.set_index("symbol").loc[FALLEN]
    traded = bars.loc[(bars["symbol"] == FALLEN) & (bars["volume"] > 0), "trade_date"]
    assert silent["state"] == "UNKNOWN" and silent["effective_start"] == traded.iloc[-30]


def test_a_state_without_dated_evidence_fails_the_check(built):
    dataset, master = _read(built, "dataset"), pd.read_parquet(built / "dataset.parquet", columns=["symbol"]).drop_duplicates()
    counts = {"mask_is_st": {"BJ": {"FALSE": len(dataset)}}}
    failed = [builder.run_quality_checks(dataset, master, st_coverage={"SZ"}, st_dated=dated, mask_rows_by_exchange=counts)[
        "failed_checks"] for dated in (["SH"], ["SH", "BJ"])]
    assert "st_mask_measured_per_exchange" in failed[0] and "st_mask_measured_per_exchange" not in failed[1]


def test_the_manifest_calls_st_complete_only_when_every_exchange_has_evidence(store, tmp_path, monkeypatch):
    u0 = shutil.copytree(store, tmp_path / "u0")
    path = u0 / "second_source/st35/st_evidence_sse.parquet"
    evidence = pd.read_parquet(path)
    pd.concat([evidence, evidence[evidence["symbol"] == "600001.SH"].assign(symbol="920001.BJ")]).to_parquet(path)
    path.with_name("st_evidence_sse.manifest.json").write_text(json.dumps(
        {"accepted": True, "sha256": builder._file_sha256(path, short=False)}))
    _build(u0, tmp_path / "x", monkeypatch)
    assert json.loads((tmp_path / "x/manifest.json").read_text())["st_pit_complete"] is True


# ---- the comparison of two versions ------------------------------------------
def _compare(store, old, new):
    from scripts import compare_gold_panels as compare

    return compare.versions(store, old, new, "2023-07-03")


def _total(tables, name, what=None):
    table = tables["counts"].get(name, {})
    cells = [c for key, by_exchange in table.items() if what in (None, key) for c in by_exchange.values()]
    return sum(c["to_2025_08"] + c["later"] for c in cells)


def test_the_comparison_finds_each_rule_and_nothing_else(built, store):
    # The "old" file is the new one here: every difference it reports is one between the rules.
    tables = _compare(store, built, built)
    for name in tables["counts"]:
        assert not name.startswith(("P columns", "F1", "L ", "W ", "T2")), name
    for name in ("execution panel", "dataset"):
        assert set(tables["counts"][f"chain against the new {name}"]) == {"rows compared"}
    # The falling stock loses exactly 5 % a day; its made-up prices are not in whole cents.
    assert (_total(tables, "C1 ST rows", "rows"), _total(tables, "C1 ST rows", "outside 5 %")) == (10, 5)
    assert not any("NO REASON" in table for table in tables["counts"].values())
    st = tables["counts"]["stage 2 Shanghai ST: mask_is_st"]
    assert set(st) == {"UNKNOWN to TRUE", "UNKNOWN to FALSE"} and set(st["UNKNOWN to TRUE"]) == {"SH"}
    # Of the two ex-dates with a wrong factor one was unknown before: its close lies beyond every limit.
    assert _total(tables, "stage 3 price limits: mask_limit_up", "FALSE to UNKNOWN") == 1
    assert set(tables["counts"]["R rows out"]) == {"ST; ", "ST unknown; "}
    assert "R rows in" not in tables["counts"]
    assert _total(tables, "R rows out", "ST unknown; ") == _total(tables, "stage 5 unknown ST closed: rows of the dataset", "out")


def test_the_comparison_reports_a_changed_price_and_a_label_that_should_not_be_there(built, store, tmp_path):
    for file in ("execution_panel", "dataset"):
        frame = _read(built, file)
        if file == "execution_panel":
            frame.loc[10, "close"] += 0.01
            st = frame.index[frame["is_st"] & (frame["volume"] > 0)]
            frame.loc[st, "low"] *= 0.98
        else:
            late = frame.index[frame["label_withheld"]][-1]
            early = frame.index[frame["forward_return_1d"].notna()][5]
            frame.loc[late, "forward_return_1d"] = 0.0
            frame.loc[early, "forward_return_1d"] += 1e-12
            frame.loc[early, "ret_5d"] = 7.0
        frame.to_parquet(tmp_path / f"{file}.parquet", index=False)
    tables = _compare(store, built, tmp_path)
    assert _total(tables, "P columns that differ", "close") == 1
    assert _total(tables, "P columns that differ", "low") == 10
    assert _total(tables, "C1 ST rows", "outside 5 %") == 10
    assert _total(tables, "W labels after the last exit") == 1
    assert _total(tables, "L labels that differ") == 1
    assert _total(tables, "F1 features that differ elsewhere", "ret_5d") == 1


def test_a_table_is_compared_with_its_own_shorter_version(built, store, tmp_path, monkeypatch):
    from scripts import compare_gold_panels as compare

    assert _build(store, tmp_path / "cut", monkeypatch, "--end-date", "2025-03-31") in (0, 2)
    columns = [*builder.FEATURE_COLUMNS, "mask_is_st", "mask_limit_up", "forward_return_5d"]
    got = compare.prefix(built / "dataset.parquet", tmp_path / "cut/dataset.parquet", "2025-03-28", columns)
    assert got["differ"] == {} and got["rows_compared"] > 1000
    spoiled = _read(built, "scoring_panel")
    spoiled.loc[3, "ret_1d"] = 9.0
    spoiled.to_parquet(tmp_path / "spoiled.parquet", index=False)
    got = compare.prefix(tmp_path / "spoiled.parquet", tmp_path / "cut/scoring_panel.parquet", "2025-03-31", [])
    assert got["differ"] == {"ret_1d": 1}


def test_a_close_one_tick_from_the_limit_is_told_from_one_beyond_it():
    from scripts import compare_gold_panels as compare

    # 603885.SH 2024-09-26 closed a tick below its limit of 11.37, 300444.SZ 2017-08-01 two above its limit of 23.16.
    rows = pd.DataFrame({
        "symbol": ["603885.SH", "300444.SZ"], "trade_date": pd.to_datetime(["2024-09-26", "2017-08-01"]),
        "close": [11.36, 23.18], "reference": [10.341, 21.054348], "ex_date": True, "sessions_since_listing": 900.0,
        "mask_no_trade": "FALSE", **{f"mask_{s}{old}": v for old in ("", "_old") for s, v in (
            ("is_st", "FALSE"), ("limit_up", "UNKNOWN"), ("limit_down", "UNKNOWN"))}})
    report = compare.Report()
    compare.explain_states(rows, set(), report)
    assert [r["reason"] for r in report.rows["T4 mask_limit_up still unknown, listed"]] == [
        "one tick from the limit on an ex-date", "close beyond every limit"]
