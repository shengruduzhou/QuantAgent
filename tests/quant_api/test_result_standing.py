"""Withdrawn results must be labelled by the API, not left to each page."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantagent.backtest.execution_timing import EXECUTION_TIMING_SEMANTICS
from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.models import ModelAdapter
from services.quant_api.adapters.standing import standing
from services.quant_api.config import ApiSettings
from services.quant_api.adapters.securities import SecurityDirectory
from services.quant_api.runtime_indexer import RuntimeIndexer

RUN = Path("runtime/reports/run/backtest")


@pytest.fixture
def settings(tmp_path: Path) -> ApiSettings:
    runtime = tmp_path / "QuantAgent" / "runtime"
    return ApiSettings(project_root=runtime.parent, runtime_root=runtime,
                       cache_root=runtime / "cache", jobs_root=runtime / "jobs").ensure()


@pytest.mark.parametrize(("directory", "facts", "expected"), [
    (RUN, {"timing_canonical": True}, "unverified"),
    (RUN, {"timing_canonical": True, "verdict": "PASS"}, "passed"),
    (RUN, {"timing_canonical": True, "verdict": "FAIL"}, "failed"),
    (RUN, {"verdict": "DO_NOT_ENABLE"}, "failed"),
    (RUN, {"timing_canonical": False}, "withdrawn"),
    (RUN, {"quarantine_overlap": ["2025-09-01..2026-05-18"]}, "withdrawn"),
    (RUN, {"config": {"dataset_path": "runtime/data/v7/gold/x.parquet"}}, "withdrawn"),
    (RUN, {"config": {"dataset_path": "runtime/data/gold/full_universe_r29/dataset.parquet"}}, "unverified"),
    (Path("runtime/reports/_invalid_run4/ft"), {}, "withdrawn"),
    # A pass on invalid data is not a pass.
    (RUN, {"timing_canonical": False, "verdict": "PASS"}, "withdrawn"),
])
def test_standing(directory: Path, facts: dict, expected: str) -> None:
    result = standing(directory, **facts)
    assert result["standing"] == expected
    assert result["standingReasons"]


def _backtest(settings: ApiSettings, name: str, **metrics: object) -> Path:
    directory = settings.runtime_root / "research" / name / "strategy" / "backtest"
    directory.mkdir(parents=True)
    (directory / "nav.csv").write_text("trade_date,nav\n2024-01-02,1\n", encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(
        {"start_date": "2019-01-08", "end_date": "2024-08-29", "total_return": 1.8, **metrics}), encoding="utf-8")
    return directory


def test_backtests_carry_their_experiment_verdict_and_recorded_trust_class(settings: ApiSettings) -> None:
    judged = _backtest(settings, "e1", execution_timing_semantics=EXECUTION_TIMING_SEMANTICS,
                       trust_class="research_certified_panel_st_incomplete")
    (judged.parents[1] / "verdict.json").write_text(json.dumps({"experiment": "E1", "verdict": "FAIL", "criteria": {
        "excess_ci_lower_gt_0": {"pass": False, "point": 0.02, "ci95": [-0.07, 0.11]}, "years": {"pass": True}}}))
    _backtest(settings, "old")
    rows = {row["path"].split("/")[2]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}
    assert rows["e1"]["standing"] == "failed"
    assert rows["e1"]["trustClass"] == "research_certified_panel_st_incomplete"
    # The interval travels with the verdict: this failure means "cannot tell".
    assert rows["e1"]["preregistration"] == {
        "experiment": "E1", "verdict": "FAIL", "sourcePath": "runtime/research/e1/verdict.json", "criteria": [
            {"id": "excess_ci_lower_gt_0", "passed": False, "estimate": 0.02, "interval": [-0.07, 0.11]},
            {"id": "years", "passed": True, "estimate": None, "interval": None}]}
    assert rows["old"]["standing"] == "withdrawn"  # no clock stamp


def test_the_equal_weight_comparison_book_is_not_presented_as_a_strategy(settings: ApiSettings) -> None:
    for name, weighting in (("strategy_run", "top_k_equal"), ("control", "all_eligible_equal")):
        directory = _backtest(settings, name, execution_timing_semantics=EXECUTION_TIMING_SEMANTICS, top_k=50)
        (directory.parent / "evaluator.json").write_text(json.dumps({"weighting": weighting}))
    rows = {row["path"].split("/")[2]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}
    assert {name: row["isReference"] for name, row in rows.items()} == {"strategy_run": False, "control": True}
    assert rows["strategy_run"]["namesHeld"] == 50


def _register(settings: ApiSettings, version: str, output_dir: str | None) -> None:
    registry = settings.runtime_root / "models/v7_alpha/registry"
    registry.mkdir(parents=True, exist_ok=True)
    (registry / f"{version}.json").write_text(json.dumps(
        {"model_version": version, "metadata": {"output_dir": output_dir}, "metrics": {"ICIR": 1.4}}), encoding="utf-8")


def test_registrations_without_an_artifact_are_counted_not_listed(settings: ApiSettings) -> None:
    kept = settings.runtime_root / "reports/studio/training"
    kept.mkdir(parents=True)
    (kept / "training_config.json").write_text(json.dumps(
        {"universe_market_panel_path": "runtime/data/v7/silver/market_panel/market_panel.parquet"}))
    _register(settings, "kept", str(kept))
    _register(settings, "from_a_test_run", "/tmp/pytest-of-someone/pytest-1/out")
    _register(settings, "deleted", "runtime/models/gone")
    _register(settings, "unrecorded", None)
    adapter = ModelAdapter(settings)
    rows = adapter.list()
    assert [(row["version"], row["standing"]) for row in rows] == [("kept", "withdrawn")]
    assert adapter.registrations_without_artifact == 3


def test_a_rescan_keeps_the_previous_index_until_it_is_complete(settings: ApiSettings, monkeypatch) -> None:
    kept = settings.runtime_root / "reports/studio/training"
    kept.mkdir(parents=True)
    _register(settings, "kept", str(kept))
    adapter = ModelAdapter(settings)
    wanted = adapter.list()[0]["id"]
    visible: list[bool] = []
    discover = adapter._discover_deep_ft

    def probe(found, represented) -> None:
        visible.append(wanted in adapter._models)
        discover(found, represented)

    monkeypatch.setattr(adapter, "_discover_deep_ft", probe)
    adapter.list()
    assert visible == [True]
