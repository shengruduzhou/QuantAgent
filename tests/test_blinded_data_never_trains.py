"""Training and selection ignore every value dated in, or read from, a blinded period.

The periods are in ``configs/quarantined_windows.json``. For each path the same
run is made on two panels that differ only inside them; the results must match
bit for bit. The sibling tests check that a run short of clean data stops as
blocked instead of answering with fewer folds.
"""

from __future__ import annotations

import json
from dataclasses import replace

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


def test_a_label_that_ends_inside_a_blinded_period_is_dropped():
    frame = labelled(spoil=0, horizons=(1, 5))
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


def test_a_suspension_that_moves_the_exit_into_a_blinded_period_drops_the_label():
    frame = labelled(spoil=0, horizons=(1, 5))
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
    cut = frame[frame["trade_date"] <= "2025-08-29"]
    kept = quarantine.exclude_blinded_rows(cut, stage="test")
    assert kept.loc[kept["trade_date"] >= "2025-08-22", "forward_return_5d"].isna().all()
    with pytest.raises(ResearchRejection, match="labels carry no end date"):
        quarantine.exclude_blinded_rows(cut.drop(columns="label_end_5d"), stage="test")


def test_only_blinded_data_is_blocked_not_an_empty_result():
    frame = labelled(spoil=0, start="2025-10-01")
    with pytest.raises(ResearchRejection) as caught:
        quarantine.exclude_blinded_rows(frame, stage="test")
    assert caught.value.verdict == "blocked"
    assert "2025-10-01..2026-07-31" in caught.value.summary()


def test_excess_and_rank_labels_carry_no_blinded_price():
    """The mean or rank of a date moves with every member, also one whose own label is dropped."""
    names = [f"{kind}_{h}d" for h in (1, 5) for kind in ("forward_excess_return", "forward_rank", "forward_return")]
    clean = [
        quarantine.exclude_blinded_rows(labelled(spoil=spoil), stage="test", horizons=(1, 5))[["trade_date", "symbol", *names]]
        for spoil in (0, 1)
    ]
    pd.testing.assert_frame_equal(*clean, check_exact=True)
    # The suspended name exits inside the window from 08-14 on; other names keep their own return.
    day = clean[0][clean[0]["trade_date"] == "2025-08-20"]
    assert day["forward_return_5d"].notna().sum() == len(day) - 1
    assert day["forward_excess_return_5d"].isna().all() and day["forward_rank_5d"].isna().all()


# --- what a model may read ---------------------------------------------------


def _ft_columns(frame):
    from quantagent.training.ft_transformer_trainer_impl import _auto_feature_columns

    return _auto_feature_columns(frame)


def _alpha_columns(frame):
    from quantagent.training.v7_experiment import _auto_feature_columns

    return _auto_feature_columns(frame)


def _deep_columns(frame):
    from quantagent.training.v7_deep_trainer import V7DeepAlphaTrainer, V7DeepAlphaTrainerConfig

    return V7DeepAlphaTrainer(V7DeepAlphaTrainerConfig())._auto_feature_columns(frame)


@pytest.mark.parametrize("choose", [_alpha_columns, _deep_columns, _ft_columns])
def test_a_column_from_after_the_decision_is_never_picked_as_a_feature(choose):
    columns = set(choose(labelled(spoil=0)))
    assert {"momentum_5d", "volume_ratio"} <= columns
    assert not {c for c in columns if c.startswith(("entry_", "forward_", "label_"))}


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


def test_walk_forward_deep_training_needs_labels_of_every_horizon_in_every_fold(tmp_path):
    from quantagent.training.splitters import WalkForwardSplitConfig
    from quantagent.training.v7_deep_trainer import run_walk_forward_deep_training

    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"feature_columns": ["momentum_5d", "volume_ratio"], "schema_hash": "h"}))
    with pytest.raises(ResearchRejection, match="holds no 60-day label"):
        run_walk_forward_deep_training(
            labelled(spoil=0, horizons=(1, 60)), feature_schema_path=str(schema),
            base_config=replace(_deep_config(tmp_path, 0), horizons=(1, 60)),
            split_config=WalkForwardSplitConfig(n_splits=2, valid_size_days=20, min_train_days=60, purge_days=6),
            output_dir=tmp_path / "wf",
        )


# --- building the dataset ----------------------------------------------------


@pytest.mark.parametrize("command", ["build-training-dataset-v7", "stream-build-training-dataset-v7"])
def test_factor_coverage_is_decided_on_clean_rows(tmp_path, monkeypatch, command):
    built = []
    for spoil in (0, 1):
        inputs = _write_inputs(tmp_path, spoil)
        wide = labelled(spoil=spoil)[["trade_date", "symbol", "noise_a", "late_feature"]]
        wide.to_parquet(inputs / "factors.parquet")
        out = tmp_path / f"built_{spoil}" / "dataset.parquet"
        assert _cli(
            monkeypatch, command, "--market-panel", inputs / "market.parquet", "--labels", inputs / "labels.parquet",
            "--cached-factors-path", inputs / "factors.parquet", "--output", out, "--horizons", "1,5",
        ) == 0
        built.append(pd.read_parquet(out))
    assert "noise_a" in built[0].columns
    assert "late_feature" not in built[0].columns  # 20% covered before September
    assert list(built[0].columns) == list(built[1].columns)
    # The file also feeds the daily scoring, so the recent rows stay in it.
    assert built[0]["trade_date"].max() > BLINDED_FROM


# --- the command line ---------------------------------------------------------


def _cli(monkeypatch, *args) -> int:
    from quantagent.cli.__main__ import main

    monkeypatch.setattr("sys.argv", ["quantagent", *map(str, args)])
    return main()


def _write_inputs(tmp_path, spoil, *, horizons=(1, 5), one_labelled_until=None, **panel):
    from quantagent.data import label_contract

    root = tmp_path / f"in_{spoil}"
    root.mkdir()
    data = labelled(spoil=spoil, horizons=horizons, **panel)
    # The execution simulator refuses a name without a bar on a session.
    data = data[data["symbol"] != SUSPENDED]
    market = data[["trade_date", "symbol", "open", "high", "low", "close", "volume", "amount", "available_at"]]
    market = market.assign(is_st=False, is_suspended=False, is_limit_up=False, is_limit_down=False)
    market.to_parquet(root / "market.parquet")
    labels = data[["trade_date", "symbol", *[c for h in horizons for c in (f"forward_return_{h}d", f"label_end_{h}d")]]]
    if one_labelled_until:
        early = (labels["trade_date"] < one_labelled_until) & (labels["symbol"] != labels["symbol"].min())
        labels.loc[early, [f"forward_return_{h}d" for h in horizons]] = np.nan
    label_contract.write_labels_file(labels, root / "labels.parquet", convention=label_contract.GOLD_DELAY1)
    return root


def _full_run(tmp_path, monkeypatch, spoil, *extra, n_splits=4, **panel):
    inputs = _write_inputs(tmp_path, spoil, symbols=20, **panel)
    out = tmp_path / f"full_{spoil}"
    code = _cli(
        monkeypatch, "run-full-real-training-v7",
        "--market-panel", inputs / "market.parquet", "--labels", inputs / "labels.parquet",
        "--output-dir", out, "--horizons", "1,5", "--primary-horizon", 5, "--n-splits", n_splits,
        "--valid-size-days", 20, "--min-train-days", 60, "--factor-library", "basic",
        "--factor-screening-mode", "off",
        "--selection-min-oos-days", 40, "--selection-min-holdout-days", 20,
        "--top-k-candidates", "5,8,12", "--stock-selection-modes", "none",
        "--min-selection-pressure", 1.0, "--allow-top-k-covers-universe", "--max-weight", 0.1, "--max-pbo", 1.0,
        "--min-dsr-probability", 0.0, "--max-spa-pvalue", 1.0,
        "--no-enable-macro", "--no-enable-flow", "--no-enable-index", *extra,
    )
    return code, out


def test_full_training_picks_the_same_top_k_whatever_blinded_data_says(tmp_path, monkeypatch):
    runs = [_full_run(tmp_path, monkeypatch, spoil, start="2023-01-02", end="2026-03-31") for spoil in (0, 1)]
    assert [code for code, _ in runs] == [0, 0]
    reports = []
    for spoil, (_, out) in enumerate(runs):
        report = _read(out / "reports" / "full_pipeline_report.json")
        assert report["excluded_windows"] == excluded_windows_record()
        frontier = json.dumps(report["portfolio_frontier"], sort_keys=True)
        reports.append(frontier.replace(f"full_{spoil}", "full"))
        assert report["portfolio_frontier"]["split"]["holdoutEnd"] < "2025-09-01"
    assert reports[0] == reports[1]
    # The blend weights and the portfolio search stop before the same holdout,
    # with the longest blended horizon left out between them.
    split = report["portfolio_frontier"]["split"]
    blend = report["target_weights"]["diagnostics"]["multi_horizon_blend"]
    assert (split["purgeDays"], split["holdoutStart"]) == (5, blend["holdoutStart"])
    for name in ("predictions/predictions.parquet", "portfolio/target_weights.parquet"):
        frames = [pd.read_parquet(out / name) for _, out in runs]
        pd.testing.assert_frame_equal(*frames, check_exact=True)


@pytest.mark.parametrize("start", ["2025-10-01", "2025-05-01"])
def test_full_training_without_enough_clean_data_exits_blocked(tmp_path, monkeypatch, start):
    code, out = _full_run(tmp_path, monkeypatch, 0, start=start)
    assert code == 4
    verdict = _read(out / "research_verdict.json")
    assert verdict["verdict"] == "blocked"
    assert "blinded periods" in json.dumps(verdict)


def test_full_training_with_fewer_folds_than_requested_is_blocked_before_training(tmp_path, monkeypatch):
    """The six folds the data can carry would satisfy the 66 days, but eight were asked for."""
    code, out = _full_run(tmp_path, monkeypatch, 0, start="2024-10-01", n_splits=8)
    assert code == 4
    verdict = _read(out / "research_verdict.json")
    assert verdict["code"] == "infeasible_oos_budget"
    assert verdict["metrics"]["requestedSplits"] == 8 > verdict["metrics"]["achievableSplits"]
    assert verdict["metrics"]["achievableOosDays"] >= verdict["metrics"]["requiredOosDays"] == 66
    assert not (out / "training").exists()


def test_a_run_blocked_inside_the_trainer_files_its_verdict_at_the_top(tmp_path, monkeypatch):
    # Enough dates for the check before training, too few rows for the first fold.
    code, out = _full_run(
        tmp_path, monkeypatch, 0, "--min-train-rows", 2000, one_labelled_until="2025-05-01",
        start="2023-01-02", end="2025-08-29",
    )
    assert code == 4
    assert _read(out / "research_verdict.json")["stage"] == "walk_forward_training"


def test_alpha_and_deep_commands_exit_blocked_on_blinded_data(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.parquet"
    labelled(spoil=0, start="2025-09-01").to_parquet(dataset)
    common = ("--dataset", dataset, "--output-dir", tmp_path / "out")
    assert _cli(monkeypatch, "train-alpha-v7", *common) == 4
    assert _cli(monkeypatch, "train-deep-alpha-v7", *common, "--horizons", "1,5", "--no-use-torch") == 4


# --- the factor library screen (scripts/evaluate_factor_library_v7.py) --------


def _factor_library(tmp_path, monkeypatch, spoil, **panel):
    from quantagent.research.verdict import run_script
    from scripts import evaluate_factor_library_v7

    inputs = _write_inputs(tmp_path, spoil, horizons=(5,), **panel)
    out = tmp_path / f"library_{spoil}"
    monkeypatch.setattr("sys.argv", [
        "x", "--market-panel-path", str(inputs / "market.parquet"), "--labels-path", str(inputs / "labels.parquet"),
        "--output-dir", str(out), "--factor-library", "alpha101", "--calibration-days", "100", "--holdout-days", "20",
    ])
    return run_script(evaluate_factor_library_v7.main), out


def test_factor_library_screen_does_not_depend_on_blinded_data(tmp_path, monkeypatch):
    # A panel that starts late: its first 100 sessions used to run into September.
    runs = [_factor_library(tmp_path, monkeypatch, spoil, start="2025-04-15") for spoil in (0, 1)]
    assert [code for code, _ in runs] == [0, 0]
    frames = [pd.read_csv(out / "factor_summary.csv") for _, out in runs]
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    assert _read(runs[0][1] / "factor_selection.json")["excluded_windows"] == excluded_windows_record()


def test_factor_library_screen_without_enough_clean_days_is_blocked(tmp_path, monkeypatch):
    code, out = _factor_library(tmp_path, monkeypatch, 0, start="2025-08-01")
    assert code == 4
    assert _read(out / "research_verdict.json")["stage"] == "factor_calibration"


# --- train-v8-deep with --test-end set to today -------------------------------


def _v8_run(tmp_path, monkeypatch, spoil, late_exit=None, **panel):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    inputs = _write_inputs(tmp_path, spoil, horizons=(5,), **panel)
    data = labelled(spoil=spoil, horizons=(5,), **panel)
    data = data[data["symbol"] != SUSPENDED].assign(point_in_time_valid=True)
    data = data.rename(columns={"noise_a": "alpha001", "volume_ratio": "alpha002", "late_feature": "alpha003"})
    if late_exit:
        moved = (data["symbol"] == "600002.SH") & (data["trade_date"] >= late_exit) & data["label_end_5d"].notna()
        data["label_end_5d"] = data["label_end_5d"].mask(moved, pd.Timestamp("2025-09-10"))
    data.to_parquet(inputs / "dataset.parquet")
    out = tmp_path / f"v8_{spoil}"
    code = _cli(
        monkeypatch, "train-v8-deep", "--dataset-path", inputs / "dataset.parquet",
        "--silver-panel-path", inputs / "market.parquet", "--train-start", "2024-01-02",
        "--train-end", "2025-04-30", "--test-end", "2026-06-30", "--embargo-days", 5, "--validation-days", 20,
        "--top-k", 3, "--max-epochs", 1, "--d-token", 8, "--n-blocks", 1, "--n-heads", 2,
        "--no-require-gpu", "--output-dir", out,
    )
    return code, out


def test_v8_deep_test_window_ends_before_the_blinded_period(tmp_path, monkeypatch):
    runs = [_v8_run(tmp_path, monkeypatch, spoil) for spoil in (0, 1)]
    assert [code for code, _ in runs] == [0, 0]
    frames = [pd.read_parquet(out / "predictions.parquet") for _, out in runs]
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    first, second = (_read(out / "split_manifest.json") for _, out in runs)
    assert first == second
    assert first["test_end"] == "2025-08-21"  # the last 5-day label that ends by 08-29
    assert first["excluded_windows"] == excluded_windows_record()
    assert (runs[0][1] / "backtest" / "nav.csv").read_text() == (runs[1][1] / "backtest" / "nav.csv").read_text()


def test_v8_deep_scores_a_stock_whose_exit_slides_into_the_blinded_period(tmp_path, monkeypatch):
    """Nobody knew at the close that it would be suspended; only its label is unusable."""
    code, out = _v8_run(tmp_path, monkeypatch, 0, late_exit="2025-08-14")
    assert code == 0
    scored = pd.read_parquet(out / "predictions.parquet")
    last_day = scored[scored["trade_date"] == scored["trade_date"].max()]
    assert last_day["trade_date"].iloc[0] == pd.Timestamp("2025-08-21")
    assert "600002.SH" in set(last_day["symbol"])


def test_v8_deep_without_enough_clean_data_is_blocked(tmp_path, monkeypatch):
    code, out = _v8_run(tmp_path, monkeypatch, 0, start="2025-05-01")
    assert code == 4
    assert "not enough sessions" in json.dumps(_read(out / "research_verdict.json"))


# --- synthesize-factors-v7 --legacy-ga ----------------------------------------


@pytest.mark.parametrize("labels_in_panel", [False, True])
def test_the_symbolic_search_does_not_depend_on_blinded_data(tmp_path, labels_in_panel):
    from quantagent.factors.factor_synthesis import SymbolicGAConfig, save_result, synthesize_factors

    results = []
    for spoil in (0, 1):
        panel = prices(spoil=spoil)
        data = labelled(spoil=spoil, horizons=(5,))[["trade_date", "symbol", "forward_return_5d", "label_end_5d"]]
        if labels_in_panel:
            panel, data = panel.merge(data, on=["trade_date", "symbol"]), None
        config = SymbolicGAConfig(population=12, generations=2, top_k=4, max_depth=3, fitness_sample_dates=250)
        results.append(synthesize_factors(panel, labels=data, config=config))
    assert len(results[0].leaderboard)
    pd.testing.assert_frame_equal(results[0].leaderboard, results[1].leaderboard, check_exact=True)
    pd.testing.assert_frame_equal(results[0].history, results[1].history, check_exact=True)
    manifest = _read(tmp_path / "ga" / "synthesis_manifest.json") if save_result(results[0], tmp_path / "ga") else {}
    assert manifest["excluded_windows"] == excluded_windows_record()


def test_the_symbolic_search_command_exits_blocked_on_blinded_data(tmp_path, monkeypatch):
    inputs = _write_inputs(tmp_path, 0, horizons=(5,), start="2025-10-01")
    assert _cli(
        monkeypatch, "synthesize-factors-v7", "--legacy-ga", "--market-panel", inputs / "market.parquet",
        "--labels", inputs / "labels.parquet", "--output-dir", tmp_path / "ga", "--population", 6, "--generations", 1,
    ) == 4


# --- the factor research cycles -----------------------------------------------


def _cycle_args(folder, spoil, governed, *, start="2025-01-02", window_end="2026-04-30"):
    folder.mkdir(exist_ok=True)
    panel = prices(spoil=spoil, start=start, symbols=12).query("symbol != @SUSPENDED")
    panel.to_csv(folder / f"market_{spoil}.csv", index=False)
    pd.DataFrame({"trade_date": sorted(panel["trade_date"].unique())}).to_csv(folder / "calendar.csv", index=False)
    if governed:
        from scripts.run_factor_research_cycle_governed import build_parser
    else:
        from scripts.run_factor_research_cycle import build_parser
    out = folder / f"out_{spoil}"
    argv = [
        "--market-panel", str(folder / f"market_{spoil}.csv"), "--market-calendar", str(folder / "calendar.csv"),
        "--start-date", start, "--end-date", window_end, "--factors", "rsi_14,momentum_20d", "--horizons", "1,5",
        "--output-dir", str(out),
    ]
    if governed:
        members = pd.DataFrame({
            "symbol": sorted(panel["symbol"].unique()), "effective_from": "2024-01-02", "effective_to": None,
            "universe_id": "members", "source": "test", "source_version": "v1",
            "available_at": "2024-01-01T18:00:00+08:00", "membership_reason": "member",
        })
        members.to_csv(folder / "members.csv", index=False)
        argv += ["--universe-mode", "point_in_time_membership", "--universe-membership", str(folder / "members.csv")]
    return build_parser().parse_args(argv), argv, out


@pytest.mark.parametrize("governed", [False, True])
def test_factor_research_cycle_does_not_depend_on_blinded_data(tmp_path, governed):
    if governed:
        from scripts.run_factor_research_cycle_governed import run_governed_cycle as run
    else:
        from scripts.run_factor_research_cycle import run_cycle as run
    manifests, outputs = [], []
    for spoil in (0, 1):
        args, _, out = _cycle_args(tmp_path, spoil, governed)
        manifests.append(run(args))
        outputs.append([(out / name).read_text() for name in (
            "factor_validity.json", "factor_lifecycle_diagnostics.json", "factor_values.csv", "market_panel.csv")])
    assert outputs[0] == outputs[1]
    assert manifests[0]["market_calendar"]["last_session"] == "2025-08-29"
    assert manifests[0]["excluded_windows"] == excluded_windows_record()
    assert pd.read_csv(out / "factor_values.csv")["trade_date"].max() == "2025-08-29"


@pytest.mark.parametrize("governed", [False, True])
@pytest.mark.parametrize("start", ["2025-10-01", "2025-08-27"])
def test_factor_research_cycle_without_clean_data_exits_blocked(tmp_path, monkeypatch, governed, start):
    from scripts import run_factor_research_cycle, run_factor_research_cycle_governed
    from quantagent.research.verdict import run_script

    _, argv, out = _cycle_args(tmp_path, 0, governed, start=start)
    script = run_factor_research_cycle_governed if governed else run_factor_research_cycle
    monkeypatch.setattr("sys.argv", ["script", *argv])
    assert run_script(script.main) == 4
    assert _read(out / "research_verdict.json")["verdict"] == "blocked"


# --- intraday do-T and fund-flow scripts --------------------------------------

_INTRADAY_DAYS = pd.bdate_range("2025-08-11", "2025-09-12")


def _minute_inputs(folder, spoil, days=_INTRADAY_DAYS, symbols=("600001.SH", "600002.SH", "600003.SH")):
    """Minute bars, a held book, daily closes and minute fund flow for ``days``."""
    folder.mkdir()
    (folder / "minute").mkdir()
    daily, keys, flow = [], [], []
    for index, symbol in enumerate(symbols):
        rng, bars, price = np.random.default_rng(index), [], 10.0 + index
        for day in days:
            noise = np.random.default_rng([spoil, index, day.dayofyear]) if day >= BLINDED_FROM else rng
            path = price * (1 + np.cumsum(noise.normal(0, 0.002, 60)))
            times = day + pd.Timedelta(hours=9, minutes=31) + pd.to_timedelta(np.arange(60), unit="min")
            bars.append(pd.DataFrame({
                "symbol": symbol, "trade_time": times, "open": path, "high": path * 1.002, "low": path * 0.998,
                "close": path, "volume": 1e6, "amount": path * 1e6,
            }))
            flow.append(pd.DataFrame({
                "symbol": symbol, "trade_time": times, "trade_date": day,
                "main_net": noise.normal(0, 1e5, 60).cumsum(), "super_net": noise.normal(0, 1e5, 60).cumsum(),
                "large_net": noise.normal(0, 1e5, 60).cumsum(),
            }))
            daily.append((symbol, day, path[-1]))
            keys.append((day, symbol, 0.1))
        pd.concat(bars).to_parquet(folder / "minute" / f"{symbol}.parquet")
    pd.DataFrame(daily, columns=["symbol", "trade_date", "close"]).to_parquet(folder / "panel.parquet")
    pd.DataFrame(keys, columns=["trade_date", "symbol", "weight"]).to_csv(folder / "book.csv", index=False)
    pd.concat(flow).to_parquet(folder / "flow.parquet")
    return folder


def _run_main(monkeypatch, script, *argv) -> int:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from quantagent.research.verdict import run_script

    # Eleven boosted models of 200 trees each say no more here than small trees,
    # which also run where LightGBM is not installed.
    small = {"max_depth": 4, "min_samples_leaf": 5, "random_state": 0}
    monkeypatch.setattr(
        "quantagent.training.do_t_models._estimator_factory",
        lambda *_: lambda kind: DecisionTreeClassifier(**small) if kind == "classifier" else DecisionTreeRegressor(**small),
    )
    monkeypatch.setattr("sys.argv", ["script", *map(str, argv)])
    return run_script(script.main)


def _ev_run(monkeypatch, folder, out, *extra):
    from scripts import intraday_dot_ev_backtest

    return _run_main(
        monkeypatch, intraday_dot_ev_backtest, "--minute-dir", folder / "minute", "--holdings-csv", folder / "book.csv",
        "--market-panel", folder / "panel.parquet", "--output-dir", out, "--horizon-minutes", 20, *extra,
    )


@pytest.mark.parametrize("cached", [False, True])
def test_intraday_ev_backtest_does_not_depend_on_blinded_data(tmp_path, monkeypatch, cached):
    from quantagent.research.intraday_dot_ev_backtest import EVBacktestConfig, build_feature_label_table
    from quantagent.training.do_t_models import load_models, predict_model_signals

    window = ["--start", "2025-08-11", "--end", "2025-09-12", "--train-end", "2025-08-20", "--validation-end", "2025-08-25"]
    reports, signals = [], []
    for spoil in (0, 1):
        folder = _minute_inputs(tmp_path / f"in_{spoil}", spoil)
        bars = pd.concat([pd.read_parquet(p) for p in sorted((folder / "minute").glob("*.parquet"))], ignore_index=True)
        bars["trade_date"] = bars["trade_time"].dt.normalize()
        table = build_feature_label_table(bars, EVBacktestConfig(horizon_minutes=20))
        extra = []
        if cached:  # a cache written before the rule holds blinded rows
            table.merge(bars.drop(columns=["amount", "close"]), on=["symbol", "trade_date", "trade_time"],
                        suffixes=("", "_bar")).to_parquet(folder / "table.parquet")
            extra = ["--cache-table", folder / "table.parquet"]
        out = tmp_path / f"out_{spoil}"
        assert _ev_run(monkeypatch, folder, out, *window, *extra) == 0
        reports.append(_read(out / "ev_backtest_report.json"))
        signals.append(predict_model_signals(
            load_models(out / "do_t_models.joblib"), table[table["trade_date"] < BLINDED_FROM]))
    assert reports[0] == reports[1]
    assert signals[0] == signals[1]
    assert reports[0]["diagnostics"]["test_symbol_days"] == 3 * 4  # 08-26..08-29
    assert reports[0]["diagnostics"]["excluded_windows"] == excluded_windows_record()


def test_intraday_ev_backtest_with_its_default_dates_is_blocked(tmp_path, monkeypatch):
    folder = _minute_inputs(tmp_path / "in", 0)
    assert _ev_run(monkeypatch, folder, tmp_path / "out") == 4
    assert _read(tmp_path / "out" / "research_verdict.json")["verdict"] == "blocked"
    assert not (tmp_path / "out" / "do_t_models.joblib").exists()


def _daily_flow(folder, spoil, start):
    folder.mkdir()
    panel = prices(spoil=spoil, start=start, end="2025-10-31", symbols=40)
    panel = panel.assign(is_st=False, is_suspended=False, is_limit_up=False, is_limit_down=False)
    panel.to_parquet(folder / "panel.parquet")
    flow = panel[["symbol", "trade_date"]].rename(columns={"trade_date": "date"})
    signal = panel.groupby("symbol")["close"].pct_change().fillna(0.0) * panel["amount"]
    flow.assign(main_net=signal, super_net=signal / 2, large_net=signal / 3).to_parquet(folder / "flow.parquet")
    return ["--fundflow", folder / "flow.parquet", "--panel", folder / "panel.parquet"]


def test_daily_fund_flow_factors_are_not_judged_on_blinded_data(tmp_path, monkeypatch, capsys):
    from scripts import eval_fundflow_daily_factor as script

    printed = []
    for spoil in (0, 1):
        assert _run_main(monkeypatch, script, *_daily_flow(tmp_path / str(spoil), spoil, "2025-06-02")) == 0
        printed.append(json.loads(capsys.readouterr().out))
    assert printed[0] == printed[1]
    assert printed[0]["coverage"]["date_range"][1] == "2025-08-29"
    assert printed[0]["excluded_windows"] == excluded_windows_record()
    for start in ("2025-09-08", "2025-08-29"):
        assert _run_main(monkeypatch, script, *_daily_flow(tmp_path / start, 0, start)) == 4


def _monitor(tmp_path, monkeypatch, name, spoil, days):
    from scripts import intraday_dot_ev_fundflow_monitor as monitor

    folder = _minute_inputs(tmp_path / name, spoil, days)
    (folder / "flow").mkdir()
    (folder / "flow.parquet").rename(folder / "flow" / "flow.parquet")
    monkeypatch.setattr(monitor, "FF_DIR", folder / "flow")
    monkeypatch.setattr(monitor, "MINUTE_DIR", str(folder / "minute"))
    monkeypatch.setattr(monitor, "PANEL", str(folder / "panel.parquet"))
    monkeypatch.setattr(monitor, "OUT", folder / "out")
    return _run_main(monkeypatch, monitor), folder / "out"


def test_the_fund_flow_monitor_never_trains_on_blinded_days(tmp_path, monkeypatch):
    # Fifteen clean days and ten blinded ones: enough to start training before.
    code, out = _monitor(tmp_path, monkeypatch, "in", 0, pd.bdate_range("2025-08-11", periods=25))
    assert code == 4
    assert not list(out.glob("verdict_*.json"))
    assert _read(out / "status.json")["ready"] is False
    assert _read(out / "status.json")["excluded_windows"] == excluded_windows_record()


def test_the_fund_flow_monitor_does_not_depend_on_blinded_data(tmp_path, monkeypatch):
    days = pd.bdate_range("2025-07-28", "2025-09-12")  # 25 clean days, then blinded ones
    runs = [_monitor(tmp_path, monkeypatch, f"in_{spoil}", spoil, days) for spoil in (0, 1)]
    assert [code for code, _ in runs] == [0, 0]
    first, second = (_read(out / "verdict_25d.json") for _, out in runs)
    assert first == second
    assert "WITH_fundflow" in first


# --- the reward ablation that compares RL arms --------------------------------


def _ablation(tmp_path, spoil, start, *, train_sessions=60, results="runs.jsonl"):
    from quantagent.research.verdict import run_script
    from quantagent.rl.reward_ablation_experiment import main

    panel = prices(spoil=spoil, start="2025-01-02", symbols=12).query("symbol != @SUSPENDED")
    panel = panel.assign(is_limit_up=False, is_limit_down=False, is_suspended=False)
    folder = tmp_path / f"rl_{spoil}"
    folder.mkdir(exist_ok=True)
    panel.to_parquet(folder / "panel.parquet")
    scores = panel[["trade_date", "symbol"]].assign(alpha_score=panel.groupby("symbol")["close"].pct_change(5).fillna(0.0))
    scores.to_parquet(folder / "scores.parquet")
    argv = ["--panel", folder / "panel.parquet", "--predictions", folder / "scores.parquet", "--start", start,
            "--end", "2026-03-31", "--train-sessions", train_sessions, "--top-k", 3, "--exit-rank", 5,
            "--min-hold-sessions", 5, "--arms", "zero,random", "--results", folder / results,
            "--book-report", folder / "book.json"]
    return run_script(lambda: main([str(a) for a in argv])), folder


def test_reward_arms_are_not_compared_on_blinded_data(tmp_path):
    pytest.importorskip("gymnasium")
    rows = []
    for spoil in (0, 1):
        code, folder = _ablation(tmp_path, spoil, "2025-03-03")
        assert code == 0
        lines = [json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()]
        rows.append([{k: v for k, v in line.items() if k != "wall_seconds"} for line in lines])
    assert rows[0] == rows[1]
    assert {row["eval_reward_end_limit"] for row in rows[0]} == {"2025-08-31"}
    assert _read(folder / "book.json")["excluded_windows"] == excluded_windows_record()
    # Runs stored before the date was recorded are not mixed in.
    old = [{k: v for k, v in row.items() if k != "eval_reward_end_limit"} for row in rows[0]]
    (folder / "old.jsonl").write_text("\n".join(json.dumps(row) for row in old))
    with pytest.raises(ValueError, match="new results path"):
        _ablation(tmp_path, 1, "2025-03-03", results="old.jsonl")


@pytest.mark.parametrize("start", ["2025-10-01", "2025-07-01"])
def test_reward_ablation_without_clean_evaluation_sessions_is_blocked(tmp_path, start):
    pytest.importorskip("gymnasium")
    code, folder = _ablation(tmp_path, 0, start)
    assert code == 4
    assert _read(folder / "research_verdict.json")["verdict"] == "blocked"
