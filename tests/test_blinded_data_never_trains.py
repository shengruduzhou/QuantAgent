"""Training and selection ignore every value dated in, or read from, a blinded period.

The periods are in ``configs/quarantined_windows.json``. For each path the same
run is made on two panels that differ only inside them; the results must match
bit for bit. The sibling tests check that a run short of clean data stops as
blocked instead of answering with fewer folds.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantagent.backtest import quarantine
from quantagent.backtest.quarantine import excluded_windows_record
from quantagent.research.verdict import ResearchRejection
from tests.blinded_panel import BLINDED_FROM, SUSPENDED, labelled, prices


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --- the shared rule ---------------------------------------------------------


@pytest.mark.parametrize("label_ends", [True, False])
def test_a_label_that_ends_inside_a_blinded_period_is_dropped(label_ends):
    frame = labelled(spoil=0, horizons=(1, 5), label_ends=label_ends)
    kept = quarantine.exclude_blinded_rows(frame, stage="test")

    assert kept["trade_date"].max() < BLINDED_FROM
    other = kept[kept["symbol"] == "600002.SH"].set_index("trade_date")
    # Entry is the next session, exit five sessions later: 2025-08-21 exits on
    # 08-29 and 2025-08-22 exits on 09-01.
    assert np.isfinite(other.loc["2025-08-21", "forward_return_5d"])
    assert np.isnan(other.loc["2025-08-22", "forward_return_5d"])
    # Its 1-day label still ends on 08-26, so the row itself stays.
    assert np.isfinite(other.loc["2025-08-22", "forward_return_1d"])
    assert pd.Timestamp("2025-08-28") not in other.index  # 1-day exit: 09-01


@pytest.mark.parametrize("label_ends", [True, False])
def test_a_suspension_that_moves_the_exit_into_a_blinded_period_drops_the_label(label_ends):
    frame = labelled(spoil=0, horizons=(1, 5), label_ends=label_ends)
    kept = quarantine.exclude_blinded_rows(frame, stage="test")
    row = kept[(kept["symbol"] == SUSPENDED)].set_index("trade_date")
    # The market's fifth session after entry is 08-27, but the stock trades on
    # 08-21 and 08-29 only, so its own exit lies in September.
    assert np.isnan(row.loc["2025-08-19", "forward_return_5d"])
    calendar = kept[kept["symbol"] == "600002.SH"].set_index("trade_date")
    assert np.isfinite(calendar.loc["2025-08-19", "forward_return_5d"])


def test_clean_data_passes_through_unchanged():
    frame = labelled(spoil=0, end="2024-12-31")
    assert quarantine.exclude_blinded_rows(frame, stage="test") is frame
    assert quarantine.clip_to_clean_dates(frame) is frame


def test_a_label_without_a_provable_end_is_not_used():
    """The frame stops before the exit and carries no label_end column."""
    frame = labelled(spoil=0, horizons=(5,))
    cut = frame[frame["trade_date"] <= "2025-08-29"].drop(columns="label_end_5d")
    kept = quarantine.exclude_blinded_rows(cut, stage="test")
    assert kept.loc[kept["trade_date"] >= "2025-08-22", "forward_return_5d"].isna().all()


def test_only_blinded_data_is_blocked_not_an_empty_result():
    frame = labelled(spoil=0, start="2025-10-01")
    with pytest.raises(ResearchRejection) as caught:
        quarantine.exclude_blinded_rows(frame, stage="test")
    assert caught.value.verdict == "blocked"
    assert "2025-10-01..2026-07-31" in caught.value.summary()


# --- walk-forward training (train-alpha-v7, run-full-real-training-v7) --------


def _train(tmp_path, spoil, **overrides):
    from quantagent.training.v7_experiment import V7TrainingConfig, run_v7_training_experiment

    benchmark = prices(spoil=spoil, symbols=1)[["trade_date", "close"]].assign(label="csi300")
    benchmark_path = tmp_path / f"benchmark_{spoil}.parquet"
    benchmark.to_parquet(benchmark_path)
    settings = dict(
        horizons=(1, 5),
        model="ridge",
        n_splits=3,
        valid_size_days=15,
        min_train_days=60,
        min_train_rows=100,
        top_k=5,
        output_dir=str(tmp_path / f"run_{spoil}"),
        registry_root=str(tmp_path / "registry"),
        benchmark_path=str(benchmark_path),
    )
    dataset = overrides.pop("dataset", None)
    dataset = labelled(spoil=spoil) if dataset is None else dataset
    return run_v7_training_experiment(dataset, V7TrainingConfig(**settings | overrides))


@pytest.mark.parametrize("model", ["ridge", "lightgbm"])
def test_walk_forward_training_does_not_depend_on_blinded_data(tmp_path, model):
    if model == "lightgbm":
        pytest.importorskip("lightgbm")
    runs = [_train(tmp_path, spoil, model=model) for spoil in (0, 1)]
    frames = [pd.read_csv(r.artifact_paths["predictions"], parse_dates=["trade_date", "valid_end"]) for r in runs]

    pd.testing.assert_frame_equal(*frames, check_exact=True)
    assert frames[0]["valid_end"].max() < BLINDED_FROM
    for name in ("feature_schema.json", "metrics.json"):
        a, b = (json.dumps(_read(tmp_path / f"run_{s}" / name), sort_keys=True).replace(f"run_{s}", "run") for s in (0, 1))
        assert a == b, name
    if model == "ridge":
        assert _read(tmp_path / "run_0/model_coefficients.json")["coefficients"] == (
            _read(tmp_path / "run_1/model_coefficients.json")["coefficients"]
        )
    for name in ("training_manifest.json", "experiment_manifest.json", "metrics.json"):
        assert _read(tmp_path / "run_0" / name)["excluded_windows"] == excluded_windows_record()


def test_walk_forward_training_stops_when_clean_data_cannot_carry_the_folds(tmp_path):
    with pytest.raises(ResearchRejection) as caught:
        _train(tmp_path, 0, dataset=labelled(spoil=0, start="2025-06-02"))
    assert caught.value.verdict == "blocked"
    assert "3 folds need 115 trading days" in caught.value.summary()
    assert "trading days before 2025-06-02 are missing" in caught.value.summary()


def test_ft_transformer_does_not_depend_on_blinded_data_or_resume_an_unrecorded_fold(tmp_path):
    pytest.importorskip("torch")
    small = dict(
        model="ft_transformer", ft_max_epochs=1, ft_d_token=8, ft_n_blocks=1, ft_n_heads=2, ft_device="cpu",
        n_splits=2, skip_final_fit=True,
    )
    first, second = (_train(tmp_path, spoil, **small) for spoil in (0, 1))
    frames = [pd.read_csv(r.artifact_paths["predictions"]) for r in (first, second)]
    pd.testing.assert_frame_equal(*frames, check_exact=True)

    # A fold on disk that does not say which periods it left out is refitted.
    from quantagent.training.v7_experiment import _load_completed_ft_fold

    fold = tmp_path / "run_0" / "walk_forward" / "fold_000"
    assert _load_completed_ft_fold(fold, (1, 5))[0]
    metrics = fold / "fold_005d_strategy_metrics.json"
    metrics.write_text(json.dumps({k: v for k, v in _read(metrics).items() if k != "excluded_windows"}))
    assert _load_completed_ft_fold(fold, (1, 5)) == ([], [])


# --- deep alpha (train-deep-alpha-v7, run_walk_forward_deep_training) ---------


def _deep_config(tmp_path, spoil, **extra):
    from quantagent.training.v7_deep_trainer import V7DeepAlphaTrainerConfig

    return V7DeepAlphaTrainerConfig(
        horizons=(1, 5), hidden_sizes=(4,), max_epochs=2, use_torch=False, seed=5,
        output_dir=str(tmp_path / f"deep_{spoil}"), **extra,
    )


@pytest.mark.parametrize("separate_validation", [False, True])
def test_deep_training_does_not_depend_on_blinded_data(tmp_path, separate_validation):
    from quantagent.training.v7_deep_trainer import run_v7_deep_alpha_training

    states = []
    for spoil in (0, 1):
        data = labelled(spoil=spoil).assign(late_feature=0.0)
        validation = data[data["trade_date"] >= "2025-05-01"] if separate_validation else None
        train = data[data["trade_date"] < "2025-05-01"] if separate_validation else data
        trainer, saved = run_v7_deep_alpha_training(train, _deep_config(tmp_path, spoil), validation)
        states.append(trainer.state.to_dict())
        manifest = _read(saved.parent / "deep_alpha_experiment_manifest.json")
        assert manifest["excluded_windows"] == excluded_windows_record()
    assert states[0] == states[1]


def test_deep_training_on_blinded_data_only_is_blocked(tmp_path):
    from quantagent.training.v7_deep_trainer import V7DeepAlphaTrainer

    with pytest.raises(ResearchRejection) as caught:
        V7DeepAlphaTrainer(_deep_config(tmp_path, 0)).fit(labelled(spoil=0, start="2025-09-01"))
    assert caught.value.verdict == "blocked"


def test_walk_forward_deep_training_does_not_depend_on_blinded_data(tmp_path):
    from quantagent.training.splitters import WalkForwardSplitConfig
    from quantagent.training.v7_deep_trainer import run_walk_forward_deep_training

    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"feature_columns": ["momentum_5d", "volume_ratio"], "schema_hash": "h"}))
    split = WalkForwardSplitConfig(n_splits=2, valid_size_days=20, min_train_days=60, purge_days=6)

    def run(spoil, **panel):
        return run_walk_forward_deep_training(
            labelled(spoil=spoil, **panel), feature_schema_path=str(schema),
            base_config=_deep_config(tmp_path, spoil), split_config=split, output_dir=tmp_path / f"wf_{spoil}",
        )

    first, second = run(0), run(1)
    pd.testing.assert_frame_equal(first.oos_predictions, second.oos_predictions, check_exact=True)
    assert first.fold_metadata["valid_end"].max() < BLINDED_FROM
    assert first.run_manifest["excluded_windows"] == excluded_windows_record()
    with pytest.raises(ResearchRejection) as caught:
        run(0, start="2025-06-02")
    assert caught.value.verdict == "blocked"
