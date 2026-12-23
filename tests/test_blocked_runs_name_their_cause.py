"""A run that stops for lack of data says which lack: the blinded periods, short history, or something else."""

from __future__ import annotations

import json

import numpy as np
import pytest

from quantagent.backtest.quarantine import excluded_windows_record
from quantagent.research.verdict import ResearchRejection
from tests.blinded_panel import labelled


def _train(data, tmp_path, **settings):
    from quantagent.training.v7_experiment import V7TrainingConfig, run_v7_training_experiment

    base = dict(horizons=(1, 5), model="ridge", n_splits=3, valid_size_days=15, min_train_days=60, min_train_rows=100,
                output_dir=str(tmp_path / "run"), registry_root=str(tmp_path / "registry"))
    return run_v7_training_experiment(data, V7TrainingConfig(**base | settings))


@pytest.mark.parametrize("dates, code", [
    (("2024-06-03", "2024-08-30"), "insufficient_history"),
    (("2025-06-02", "2026-07-31"), "insufficient_clean_dates"),
])
def test_short_history_is_not_blamed_on_the_blinded_periods(tmp_path, dates, code):
    with pytest.raises(ResearchRejection) as caught:
        _train(labelled(spoil=0, start=dates[0], end=dates[1]), tmp_path)
    assert (caught.value.verdict, caught.value.code) == ("blocked", code)
    assert ("blinded" in caught.value.summary()) is (code == "insufficient_clean_dates")
    assert "3 folds need 115 trading days" in caught.value.summary()


def test_a_factor_calibration_short_of_history_says_so():
    from quantagent.factors.experiment import chronological_calibration_slice

    with pytest.raises(ResearchRejection) as caught:
        chronological_calibration_slice(
            labelled(spoil=0, start="2024-06-03", end="2024-08-30"), calibration_days=126, holdout_days=63)
    assert caught.value.code == "insufficient_history"


def test_missing_feature_values_are_named_as_the_cause(tmp_path):
    data = labelled(spoil=0)
    data["gap"] = np.where(data["trade_date"] < "2025-08-20", np.nan, data["noise_a"])
    with pytest.raises(ResearchRejection) as caught:
        _train(data, tmp_path, feature_columns=("momentum_5d", "gap"), min_train_rows=200)
    assert caught.value.code == "insufficient_history"
    assert "of them with every feature" in caught.value.summary()


def test_a_point_in_time_violation_is_not_reported_as_missing_history(tmp_path):
    data = labelled(spoil=0).assign(point_in_time_valid=False)
    with pytest.raises(ValueError, match="pit_violations_present"):
        _train(data, tmp_path)


def test_a_dataset_with_a_point_in_time_violation_is_an_error_not_a_lack_of_dates(tmp_path, monkeypatch):
    from quantagent.data.dataset_builder import V7TrainingDatasetConfig, build_clean_v7_training_dataset, v7_training_dataset
    from tests.test_blinded_data_never_trains import _write_inputs

    inputs = _write_inputs(tmp_path, 0)
    gate = v7_training_dataset.evaluate_data_quality_gates

    def with_violation(frame, config):
        return gate(frame.assign(point_in_time_valid=False), config)

    monkeypatch.setattr(v7_training_dataset, "evaluate_data_quality_gates", with_violation)
    config = V7TrainingDatasetConfig(
        market_panel_path=str(inputs / "market.parquet"), labels_path=str(inputs / "labels.parquet"),
        output_path=str(tmp_path / "out.parquet"), horizons=(1, 5), factor_library="basic",
        enable_macro=False, enable_flow=False, enable_index=False,
    )
    with pytest.raises(ValueError, match="pit_violations_present"):
        build_clean_v7_training_dataset(config, stage="test")


@pytest.mark.parametrize("start, end, code", [
    ("2024-06-03", "2024-06-07", "insufficient_history"),
    ("2025-08-27", "2025-12-31", "insufficient_clean_dates"),
])
def test_a_market_panel_that_ends_early_is_short_of_history(tmp_path, start, end, code):
    from quantagent.data.dataset_builder import V7TrainingDatasetConfig, build_clean_v7_training_dataset
    from tests.test_blinded_data_never_trains import _write_inputs

    inputs = _write_inputs(tmp_path, 0, start=start, end=end)
    config = V7TrainingDatasetConfig(
        market_panel_path=str(inputs / "market.parquet"), labels_path=str(inputs / "labels.parquet"),
        output_path=str(tmp_path / "out.parquet"), horizons=(1,), factor_library="basic", min_dates=60,
        enable_macro=False, enable_flow=False, enable_index=False,
    )
    with pytest.raises(ResearchRejection) as caught:
        build_clean_v7_training_dataset(config, stage="test", output_dir=tmp_path)
    assert (caught.value.code, caught.value.output_dir) == (code, tmp_path)


def test_a_metrics_file_without_the_window_record_is_not_evaluated(tmp_path, monkeypatch):
    from tests.test_blinded_data_never_trains import _cli

    metrics = tmp_path / "metrics.json"
    common = ("evaluate-alpha-v7", "--metrics", metrics, "--output", tmp_path / "out" / "report.json")
    for recorded in ({}, {"excluded_windows": [["2025-09-01", "2026-05-18"]]}):
        metrics.write_text(json.dumps({"rank_ic_mean": 0.1, **recorded}))
        assert _cli(monkeypatch, *common) == 4
        assert json.loads((tmp_path / "out" / "research_verdict.json").read_text())["verdict"] == "blocked"
        assert not (tmp_path / "out" / "report.json").exists()
    metrics.write_text(json.dumps({"rank_ic_mean": 0.1, "excluded_windows": excluded_windows_record()}))
    assert _cli(monkeypatch, *common) == 0


def test_a_blocked_symbolic_search_files_its_verdict(tmp_path, monkeypatch):
    from tests.test_blinded_data_never_trains import _cli, _write_inputs

    inputs = _write_inputs(tmp_path, 0, start="2025-10-01")
    for mode in ("--legacy-ga", "--rd-agent"):
        out = tmp_path / mode
        assert _cli(
            monkeypatch, "synthesize-factors-v7", "--market-panel", inputs / "market.parquet",
            "--labels", inputs / "labels.parquet", "--output-dir", out, mode,
        ) == 4
        assert json.loads((out / "research_verdict.json").read_text())["verdict"] == "blocked"
