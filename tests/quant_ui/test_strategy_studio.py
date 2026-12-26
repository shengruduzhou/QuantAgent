from __future__ import annotations

import json
import inspect
import re
from typing import get_args

import pandas as pd
import pytest

from quantagent.backtest.quarantine import exclude_blinded_rows
from quantagent.cli.v7_train import DATASET_BUILD_BYTES_PER_ROW, DATASET_BUILD_MEMORY_HEADROOM, run_full_real_training_v7
from quantagent.data.label_contract import BUILDER_CONVENTIONS, LABEL_ENDS_MANIFEST, read_labelled, write_labels_parquet
from services.quant_api.adapters.trading_calendar import TRADING_CALENDAR
from services.quant_api.app import create_app
from services.quant_api.config import CERTIFIED_DATASET
from services.quant_api.schemas.strategy import StrategyDraft
from services.quant_api.services import strategies
from services.quant_api.services.connections import ConnectionManager
from services.quant_api.services.jobs import COMMANDS, JobManager, JobRecord
from quantagent.data.v7_quality_gates import V7ModelAcceptanceGateConfig, evaluate_model_acceptance_gates
from tests.quant_ui.test_api import request


LABELS = "runtime/data/gold/full_universe_r29/labels.parquet"


def _write_labels(
    path,
    horizons: tuple[int, ...] = (1, 5, 20),
    trading_days: int = 400,
    end: str = "2024-07-12",
    symbols: int = 200,
    measured_ends: bool = True,
    stamped: bool = True,
    cut_by_signal_date: bool = False,
) -> None:
    """A labels file long and wide enough to seat the fixture's folds and books.

    Built from prices up to ``end``, so its newest rows have no return yet. With
    ``cut_by_signal_date`` it is a longer file with the rows after ``end`` dropped.
    """
    names = [f"{600000 + index}.SH" for index in range(symbols - 1)] + ["000001.SZ"]
    dates = pd.bdate_range(end=end, periods=trading_days)
    index = pd.MultiIndex.from_product([names, dates], names=["symbol", "trade_date"])
    frame = index.to_frame(index=False)
    for horizon in horizons:
        frame[f"forward_return_{horizon}d"] = 0.01
        if not cut_by_signal_date:
            # Bought at the next close, sold `horizon` closes later.
            frame.loc[frame["trade_date"] > dates[-2 - horizon], f"forward_return_{horizon}d"] = float("nan")
        if measured_ends:
            frame[f"label_end_{horizon}d"] = frame["trade_date"] + pd.offsets.BDay(horizon + 1)
    if stamped:
        write_labels_parquet(frame, path, convention=BUILDER_CONVENTIONS["delay1"])
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)


def _certified_inputs(settings, **labels) -> None:
    calendar = settings.runtime_root / TRADING_CALENDAR
    calendar.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": pd.bdate_range("2020-01-01", "2027-12-31")}).to_parquet(calendar, index=False)
    build = settings.runtime_root / CERTIFIED_DATASET
    _write_labels(build / "labels.parquet", **labels)
    pd.DataFrame({"symbol": ["000001.SZ"], "trade_date": [pd.Timestamp("2024-07-12")]}).to_parquet(
        build / "adjusted_market_panel.parquet", index=False
    )


def _validate(settings, **overrides) -> dict:
    checked = request(create_app(settings), "POST", "/api/strategies/validate", json={**_strategy_payload(), **overrides})
    assert checked.status_code == 200, checked.text
    return checked.json()["data"]


def _issue(data: dict, code: str) -> dict:
    return next(item for item in data["issues"] if item["code"] == code)


def _strategy_payload() -> dict:
    return {
        "name": "Reviewed A-share multi-factor",
        "hypothesis": "Reviewed factors retain cross-sectional excess return after A-share costs.",
        "invalidationCriteria": "Reject when OOS gates fail or drawdown exceeds the declared limit.",
        "marketPanelPath": "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet",
        "labelsPath": LABELS,
        "factorLibrary": "all_reviewed",
        "model": "ft_transformer",
        "researchPreset": "stable_alpha",
        "horizons": "1,5,20",
        "primaryHorizon": 5,
        "horizonBlendMethod": "adaptive_oos",
        "splitMode": "rolling",
        "nSplits": 7,
        "requireGpu": True,
        "topK": 30,
        "topKCandidates": [10, 20, 30, 50],
        "stockSelectionModes": ["none", "fundamental"],
        "fundamentalSelectionMode": "auto",
        "fundamentalSelectionThreshold": 0.5,
        "fundamentalBlendWeight": 0.4,
        "fundamentalThresholdCandidates": [0.25, 0.4, 0.55],
        "fundamentalBlendCandidates": [0.2, 0.4, 0.6],
        "selectionMaxCandidates": 64,
        "selectionMinOosDays": 80,
        "selectionMinHoldoutDays": 20,
        "maxPbo": 0.25,
        "minDsrProbability": 0.95,
        "maxSpaPValue": 0.05,
        "factorScreeningMode": "pretrain",
        "doTMode": "daily_swing",
        "maxWeightPerName": 0.08,
        "maxSectorWeight": 0.30,
        "maxTurnover": 0.50,
        "objective": "max_expected_alpha",
        "weighting": "rank",
        "initialCash": 1_000_000,
        "benchmarkSymbol": "000001.SZ",
        "objectiveWeights": {
            "excessReturn": 0.45,
            "annualReturn": 0.30,
            "drawdownControl": 0.25,
        },
        "riskLimits": {"maxDrawdown": 0.15, "minSharpe": 1.0},
        "humanApproved": True,
    }


def test_strategy_contract_validates_saves_and_builds_allowlisted_launch(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings)
    app = create_app(quant_ui_settings)

    validation = request(app, "POST", "/api/strategies/validate", json=_strategy_payload())

    assert validation.status_code == 200
    data = validation.json()["data"]
    assert data["valid"] is True
    assert data["launch"]["commandId"] == "run-full-real-training-v7"
    assert data["launch"]["armed"] is True
    assert data["launch"]["parameters"]["market_panel_path"].endswith("market_panel.parquet")
    assert data["launch"]["parameters"]["horizon_blend_method"] == "adaptive_oos"
    assert data["launch"]["parameters"]["acceptance_max_drawdown"] == 0.15
    assert data["launch"]["parameters"]["acceptance_min_sharpe"] == 1.0
    assert data["launch"]["parameters"]["factor_library"] == "all_reviewed"
    assert data["launch"]["parameters"]["top_k_candidates"] == [10, 20, 30, 50]
    assert data["launch"]["parameters"]["stock_selection_modes"] == ["none", "fundamental"]
    assert data["launch"]["parameters"]["fundamental_selection_mode"] == "auto"
    assert data["launch"]["parameters"]["fundamental_blend_candidates"] == [0.2, 0.4, 0.6]
    assert data["launch"]["parameters"]["selection_min_oos_days"] == 80
    assert data["launch"]["parameters"]["max_pbo"] == 0.25
    assert data["councilProtocolVersion"] == 2
    assert len(data["councilPolicyFingerprint"]) == 64
    assert [member["id"] for member in data["decisionCouncil"]] == [
        "data_acquisition", "data_quality", "microstructure",
        "factor_integrity", "model_validation", "fusion_search",
        "portfolio_risk", "execution_realism", "challenger",
        "compliance", "governance",
    ]
    assert all(member["veto"] for member in data["decisionCouncil"])

    saved = request(app, "POST", "/api/strategies", json=_strategy_payload())
    assert saved.status_code == 200
    manifest = saved.json()["data"]
    assert manifest["trustClass"] == "research_only"
    assert manifest["path"].startswith("runtime/strategies/")
    persisted = quant_ui_settings.runtime_root / manifest["path"].removeprefix("runtime/")
    payload = json.loads(persisted.read_text(encoding="utf-8"))
    assert payload["schemaVersion"] == "quantagent.strategy.v1"
    assert payload["contentHash"]

    spec = COMMANDS["run-full-real-training-v7"]
    assert spec["type"] == "strategy-pipeline"
    assert spec["option_aliases"]["market_panel_path"] == "market-panel"
    assert "mark_production_ready" not in spec["allowed"]
    # An output path that used to be listed as an input.
    assert "training_dataset_path" not in spec["allowed"]


def test_strategy_launch_is_atomic_and_direct_job_route_is_not_exposed(quant_ui_settings, monkeypatch) -> None:
    _certified_inputs(quant_ui_settings)
    app = create_app(quant_ui_settings)
    observed: dict = {}

    def fake_validate(job_type, command_id, parameters):
        observed["validated"] = (job_type, command_id, parameters)
        return {"valid": True}

    def fake_submit(job_type, command_id, parameters, **kwargs):
        observed["submitted"] = (job_type, command_id, parameters)
        observed["labels"] = kwargs.get("labels")
        return {
            "id": "job_strategy",
            "type": job_type,
            "status": "queued",
            "commandId": command_id,
            "createdAt": "2026-01-01T00:00:00+00:00",
            "progress": 0.0,
            "outputPaths": [],
        }

    monkeypatch.setattr(app.state.services.jobs, "validate", fake_validate)
    monkeypatch.setattr(app.state.services.jobs, "submit", fake_submit)

    launched = request(app, "POST", "/api/strategies/launch", json=_strategy_payload())

    assert launched.status_code == 200
    assert launched.json()["data"]["job"]["id"] == "job_strategy"
    assert launched.json()["data"]["strategy"]["trustClass"] == "research_only"
    assert observed["validated"][0] == "strategy-pipeline"
    parameters = observed["submitted"][2]
    assert parameters["acceptance_min_sharpe"] == 1.0
    run = launched.json()["data"]["run"]
    assert parameters["output_dir"] == run["outputDir"]
    assert run["outputDir"].endswith(f"/{run['strategyId']}/runs/{run['runId']}")
    # The pipeline writes its training dataset to this path when it is given;
    # the page used to fill in the certified dataset itself.
    assert "training_dataset_path" not in parameters

    direct = request(
        app,
        "POST",
        "/api/jobs/strategy-pipeline",
        json={"commandId": "run-full-real-training-v7", "parameters": {}},
    )
    assert direct.status_code in {404, 405}


def test_a_horizon_the_labels_do_not_have_is_refused_with_the_ones_they_do(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings)
    app = create_app(quant_ui_settings)
    invalid_primary = request(app, "POST", "/api/strategies/validate", json={**_strategy_payload(), "primaryHorizon": 10})
    assert invalid_primary.status_code == 422
    assert "primaryHorizon must be included in horizons" in invalid_primary.text

    data = _validate(quant_ui_settings, horizons="1,5,10,20", primaryHorizon=10)

    assert data["valid"] is False
    assert _issue(data, "missing_horizons")["evidence"] == {"missing": [10], "available": [1, 5, 20]}
    council = {member["id"]: member for member in data["decisionCouncil"]}
    assert council["data_quality"]["status"] == "blocked"
    assert council["model_validation"]["status"] == "blocked"
    assert council["portfolio_risk"]["status"] == "ready"
    assert council["governance"]["status"] == "blocked"


def test_strategy_auto_search_is_bounded_and_gpu_training_is_fail_closed(
    quant_ui_settings,
) -> None:
    app = create_app(quant_ui_settings)
    too_many = request(
        app,
        "POST",
        "/api/strategies/validate",
        json={
            **_strategy_payload(),
            "topKCandidates": [10, 20, 30, 40, 50, 60, 70, 80],
            "fundamentalThresholdCandidates": [0.1, 0.2, 0.3, 0.4],
            "fundamentalBlendCandidates": [0.2, 0.4, 0.6, 0.8],
            "selectionMaxCandidates": 64,
        },
    )
    assert too_many.status_code == 422
    assert "selectionMaxCandidates" in too_many.text

    cpu_deep = request(
        app,
        "POST",
        "/api/strategies/validate",
        json={**_strategy_payload(), "requireGpu": False},
    )
    assert cpu_deep.status_code == 422
    assert "requires GPU" in cpu_deep.text


def test_strategy_cli_signature_contains_every_allowlisted_search_parameter() -> None:
    parameters = inspect.signature(run_full_real_training_v7).parameters
    expected = {
        "top_k_candidates",
        "stock_selection_modes",
        "fundamental_selection_mode",
        "fundamental_selection_threshold",
        "fundamental_blend_weight",
        "fundamental_threshold_candidates",
        "fundamental_blend_candidates",
        "selection_max_candidates",
        "selection_min_oos_days",
        "selection_min_holdout_days",
        "max_pbo",
        "min_dsr_probability",
        "max_spa_pvalue",
        "objective_excess_weight",
        "objective_annual_weight",
        "objective_drawdown_weight",
        "horizon_blend_method",
    }
    assert expected <= set(parameters)


def test_only_the_certified_build_is_offered_as_input(quant_ui_settings) -> None:
    """Newest-mtime once picked the refuted v7 panel (Round 31 D-03); nothing else on disk is a candidate."""
    app = create_app(quant_ui_settings)
    empty = request(app, "GET", "/api/strategies/defaults").json()
    assert empty["status"] == "empty" and empty["data"] is None

    _write_labels(quant_ui_settings.runtime_root / "data/gold/full_universe/labels.parquet", horizons=(1, 5, 20, 60, 120))
    _certified_inputs(quant_ui_settings)
    data = request(app, "GET", "/api/strategies/defaults").json()["data"]

    assert data["labelsPath"] == LABELS
    assert data["horizons"] == [1, 5, 20]
    assert data["end"] == "2024-07-12"
    assert data["symbols"] == 200
    assert data["symbolsFile"] is None


def test_a_run_is_judged_on_the_last_days_before_the_sealed_windows(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings, end="2026-07-23", trading_days=700)

    data = _validate(quant_ui_settings)

    assert data["valid"] is True, data["issues"]
    # 140 days; the last one is sold 21 closes later, at the last price before the window.
    assert data["evaluation"] == {"start": "2025-01-17", "end": "2025-07-31", "days": 140, "readsUntil": "2025-08-29"}


@pytest.mark.parametrize("cut_by_signal_date", [False, True])
def test_the_check_keeps_the_days_the_pipeline_keeps(quant_ui_settings, cut_by_signal_date) -> None:
    """The same labels through the pipeline's own rule: its last day with every label is the last one announced here."""
    _certified_inputs(quant_ui_settings, end="2025-08-29" if cut_by_signal_date else "2026-07-23",
                      trading_days=700, symbols=60, cut_by_signal_date=cut_by_signal_date)
    announced = _validate(quant_ui_settings, topKCandidates=[10, 20])["evaluation"]

    labels = read_labelled(quant_ui_settings.runtime_root / CERTIFIED_DATASET / "labels.parquet")
    kept = exclude_blinded_rows(labels, stage="test", horizons=(1, 5, 20))
    assert announced["end"] == f"{kept.dropna(subset=['forward_return_20d'])['trade_date'].max():%Y-%m-%d}"
    source = inspect.getsource(run_full_real_training_v7)
    assert source.index("= exclude_blinded_rows(") < source.index("chronological_calibration_slice(\n")


def test_labels_without_end_dates_cannot_run_up_to_a_sealed_window(quant_ui_settings) -> None:
    """Issued beside the certified file, the dates count as well."""
    _certified_inputs(quant_ui_settings, end="2026-07-23", trading_days=700, measured_ends=False)
    draft = {"model": "ridge", "requireGpu": False}

    refused = _validate(quant_ui_settings, **draft)
    assert refused["launch"]["armed"] is False
    assert "盲测期" in _issue(refused, "labels_without_end_dates")["detail"]
    launched = request(create_app(quant_ui_settings), "POST", "/api/strategies/launch", json={**_strategy_payload(), **draft})
    assert launched.status_code == 422 and "标签没有写明结束日期" in launched.json()["detail"]["errors"]

    issued = {"issued_for": {"labels.parquet": "0" * 64}, "columns": ["label_end_1d", "label_end_5d", "label_end_20d"]}
    folder = quant_ui_settings.runtime_root / CERTIFIED_DATASET
    (folder / LABEL_ENDS_MANIFEST).write_text(json.dumps(issued))
    assert _validate(quant_ui_settings, **draft)["valid"] is True


@pytest.mark.parametrize("without", ["every label", "one label"])
def test_a_column_of_end_dates_counts_only_if_every_label_has_one(quant_ui_settings, without) -> None:
    _certified_inputs(quant_ui_settings, end="2026-07-23", trading_days=700)
    path = quant_ui_settings.runtime_root / CERTIFIED_DATASET / "labels.parquet"
    labels = read_labelled(path)
    labels.loc[slice(None) if without == "every label" else 5, "label_end_20d"] = pd.NaT
    write_labels_parquet(labels, path, convention=BUILDER_CONVENTIONS["delay1"])

    issue = _issue(_validate(quant_ui_settings, model="ridge", requireGpu=False), "labels_without_end_dates")

    assert issue["severity"] == "blocking" and "20" in issue["detail"]


def test_without_a_calendar_the_days_of_the_file_decide(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings, end="2026-07-23", trading_days=700)
    before = _validate(quant_ui_settings)["evaluation"]
    calendar = quant_ui_settings.runtime_root / TRADING_CALENDAR
    pd.DataFrame({"trade_date": pd.bdate_range("2026-01-01", "2027-12-31")}).to_parquet(calendar, index=False)
    assert _validate(quant_ui_settings)["evaluation"] == before           # one that starts too late
    calendar.unlink()

    assert _validate(quant_ui_settings)["evaluation"] == before


def test_a_pilot_is_judged_on_the_days_its_own_stocks_have(quant_ui_settings) -> None:
    """Stocks listed late: the file is long enough, their part of it is not."""
    _certified_inputs(quant_ui_settings, trading_days=700)
    path = quant_ui_settings.runtime_root / CERTIFIED_DATASET / "labels.parquet"
    labels = read_labelled(path)
    old, *young = sorted(labels["symbol"].unique())[:41]
    first = labels["trade_date"].drop_duplicates().nlargest(150).min()
    write_labels_parquet(labels[~labels["symbol"].isin(young) | labels["trade_date"].ge(first)], path,
                         convention=BUILDER_CONVENTIONS["delay1"])
    pilot = {"universeScope": "pilot", "topKCandidates": [10]}

    assert _validate(quant_ui_settings)["evaluation"]["days"] == 140
    refused = _validate(quant_ui_settings, **pilot, universeSymbols=",".join(young))
    assert "129 个可用交易日" in _issue(refused, "panel_too_short")["detail"] and refused["valid"] is False
    older = _validate(quant_ui_settings, **pilot, universeSymbols=",".join([old, *young]))
    assert older["evaluation"]["days"] == 140


def test_what_stops_a_run_is_listed_before_what_qualifies_it(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings, trading_days=200)

    severities = [issue["severity"] for issue in _validate(quant_ui_settings, universeScope="pilot", universeSymbols="600000.SH")["issues"]]

    assert severities == sorted(severities) and set(severities) == {"blocking", "warning"}


def test_a_strategy_needs_a_name_to_be_kept(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings)

    assert "名称" in _issue(_validate(quant_ui_settings, name=" "), "statement_missing")["detail"]
    saved = request(create_app(quant_ui_settings), "POST", "/api/strategies", json={**_strategy_payload(), "name": " "})
    assert saved.status_code == 422 and "名字" in saved.json()["detail"]


@pytest.mark.parametrize(("labels", "draft", "code"), [
    ({"measured_ends": False}, {"model": "ft_transformer", "requireGpu": True}, "label_end_missing"),
    ({"stamped": False}, {}, "labels_unstamped"),
    ({"trading_days": 200}, {}, "panel_too_short"),
    ({"symbols": 25}, {}, "selection_pressure"),
    ({}, {"universeScope": "pilot", "universeSymbols": "999999.SH"}, "pilot_empty"),
    ({}, {"valuationPath": "runtime/missing.parquet"}, "input_missing"),
    ({}, {"marketPanelPath": "runtime/data/v7/silver/market_panel/market_panel.parquet"}, "legacy_input"),
    ({}, {"marketPanelPath": "runtime/data/v7/silver/market_panel/market_panel.parquet"}, "input_lineage_mismatch"),
    ({}, {"labelsPath": "../outside.parquet"}, "input_unsafe"),
    ({}, {"valuationPath": "configs/production_blend.json"}, "input_unsafe"),
    ({}, {"valuationPath": "runtime/paper/fresh_blind/daily/composite_forward.parquet"}, "input_unsafe"),
    ({}, {"universeScope": "pilot", "universeSymbols": "600000.SH,all"}, "pilot_unreadable"),
    ({}, {"hypothesis": "有效"}, "statement_missing"),
    ({}, {"universeScope": "pilot"}, "pilot_empty"),
    ({}, {"topKCandidates": [20], "stockSelectionModes": ["none"], "fundamentalSelectionMode": "off"}, "too_few_candidates"),
])
def test_what_the_pipeline_would_refuse_later_is_refused_now(quant_ui_settings, labels, draft, code) -> None:
    _certified_inputs(quant_ui_settings, **labels)

    data = _validate(quant_ui_settings, **draft)

    assert _issue(data, code)["severity"] == "blocking"
    assert data["valid"] is False


def test_ridge_does_not_need_measured_label_ends(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings, measured_ends=False)

    assert _validate(quant_ui_settings, model="ridge", requireGpu=False)["valid"] is True


def test_a_pilot_is_judged_on_the_stocks_that_exist(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings)
    listed = ",".join(f"{600000 + index}.SH" for index in range(100))

    data = _validate(quant_ui_settings, universeScope="pilot", universeSymbols=f"{listed},999999.SH")

    assert "100 只股票" in _issue(data, "pilot_scope")["detail"]
    assert "另有 1 只不在标签里" in _issue(data, "pilot_scope")["detail"]
    crowded = _issue(data, "selection_pressure")
    assert crowded["severity"] == "warning" and "50 只" in crowded["detail"]


def test_a_build_too_large_for_this_machine_is_refused(quant_ui_settings, monkeypatch) -> None:
    import psutil

    _certified_inputs(quant_ui_settings)
    needed = 200 * 400 * DATASET_BUILD_BYTES_PER_ROW
    memory = type("Memory", (), {"total": needed / DATASET_BUILD_MEMORY_HEADROOM / 4})
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)

    issue = _issue(_validate(quant_ui_settings), "insufficient_memory")

    assert "不超过 50 只" in issue["detail"]


def test_the_preflight_assumes_the_defaults_the_pipeline_has() -> None:
    parameters = inspect.signature(run_full_real_training_v7).parameters
    defaults = {name: parameters[name].default.default for name in (
        "valid_size_days", "min_train_days", "embargo_days", "min_selection_pressure",
    )}
    assert defaults == {
        "valid_size_days": strategies.OOS_DAYS_PER_FOLD,
        "min_train_days": strategies._MIN_TRAIN_DAYS,
        "embargo_days": strategies._EMBARGO_DAYS,
        "min_selection_pressure": strategies._MIN_SELECTION_PRESSURE,
    }
    # Rows per stock can lengthen the training days, but not beyond the days asked for anyway.
    assert parameters["min_train_rows"].default.default <= strategies._MIN_TRAIN_DAYS


def test_the_form_offers_exactly_the_choices_the_command_accepts() -> None:
    choices = COMMANDS["run-full-real-training-v7"]["choices"]
    assert {name: set(get_args(StrategyDraft.model_fields[name].annotation)) for name in choices} == choices


def test_excess_return_objective_requires_a_benchmark(quant_ui_settings) -> None:
    _certified_inputs(quant_ui_settings)

    assert _issue(_validate(quant_ui_settings, benchmarkSymbol=""), "benchmark_missing")["severity"] == "blocking"


def test_a_launch_needs_a_human_and_real_inputs(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    refused = request(app, "POST", "/api/strategies/launch", json=_strategy_payload())
    assert refused.status_code == 422
    assert "收益标签不存在" in refused.json()["detail"]["errors"]

    _certified_inputs(quant_ui_settings)
    unapproved = {**_strategy_payload(), "humanApproved": False}
    checked = request(app, "POST", "/api/strategies/validate", json=unapproved).json()["data"]
    assert checked["valid"] is True and checked["launch"]["armed"] is False
    assert next(role for role in checked["decisionCouncil"] if role["id"] == "governance")["status"] == "waiting"
    refused = request(app, "POST", "/api/strategies/launch", json=unapproved)
    assert refused.status_code == 422
    assert refused.json()["detail"]["errors"] == ["还没有人工批准"]


def test_connection_vault_never_returns_or_persists_secret(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    secret = "tickflow-super-secret-value"

    connected = request(
        app,
        "POST",
        "/api/connections/tickflow",
        json={"credentials": {"TICKFLOW_API_KEY": secret}},
    )

    assert connected.status_code == 200
    body = connected.text
    assert secret not in body
    assert connected.json()["data"]["source"] == "session"
    assert app.state.services.connections.environment_for({"tickflow"})["TICKFLOW_API_KEY"] == secret
    state_path = quant_ui_settings.jobs_root / "jobs.json"
    assert not state_path.exists() or secret not in state_path.read_text(encoding="utf-8")

    disconnected = request(app, "DELETE", "/api/connections/tickflow")
    assert disconnected.status_code == 200
    assert disconnected.json()["data"]["connected"] is False


def test_connection_manager_rejects_unknown_fields() -> None:
    manager = ConnectionManager()
    try:
        manager.connect("tickflow", {"TICKFLOW_API_KEY": "valid-secret", "SHELL": "bash"})
    except ValueError as exc:
        assert "unsupported credential fields" in str(exc)
    else:
        raise AssertionError("unknown credential field was accepted")


def test_strategy_pipeline_uses_cli_aliases_and_omits_false_single_flag(
    quant_ui_settings,
    monkeypatch,
) -> None:
    observed: dict = {}
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak-to-strategy-job")

    class Process:
        stdout = []
        pid = 424242
        returncode = 0

        def __init__(self, command, **kwargs) -> None:
            # The job is wrapped by the exit-status supervisor; the command the
            # contract cares about is everything after the `--` separator.
            observed["supervised"] = command
            observed["command"] = command[command.index("--") + 1:]
            observed["env"] = kwargs["env"]

        def poll(self) -> int:
            return 0

        def wait(self, timeout=None) -> int:
            return 0

        def terminate(self) -> None:
            return None

    monkeypatch.setattr("services.quant_api.services.jobs.subprocess.Popen", Process)
    manager = JobManager(quant_ui_settings)
    manager._jobs["job_alias"] = JobRecord(
        id="job_alias",
        type="strategy-pipeline",
        status="queued",
        commandId="run-full-real-training-v7",
        createdAt="2026-01-01T00:00:00+00:00",
    )
    market = quant_ui_settings.runtime_root / "data/v7/silver/market_panel/market_panel.parquet"
    labels = quant_ui_settings.runtime_root / "labels.parquet"
    labels.write_bytes(b"fixture")
    output = quant_ui_settings.runtime_root / "reports/strategy"
    parameters = {
        "market_panel_path": str(market),
        "labels_path": str(labels),
        "output_dir": str(output),
        "require_gpu": False,
        "max_weight_per_name": 0.08,
    }

    manager._run(
        "job_alias",
        "run-full-real-training-v7",
        parameters,
        COMMANDS["run-full-real-training-v7"],
        quant_ui_settings.jobs_root / "job_alias.log",
    )

    assert observed["supervised"][1].endswith("scripts/job_supervisor.py")
    assert {f"--market-panel={market}", f"--labels={labels}", "--max-weight=0.08"} <= set(observed["command"])
    assert "--no-require-gpu" not in observed["command"]
    assert "OPENAI_API_KEY" not in observed["env"]


def test_declared_sharpe_and_drawdown_acceptance_limits_are_enforced() -> None:
    report = evaluate_model_acceptance_gates(
        {
            "rank_ic_mean": 0.01,
            "rank_ic_stability": 0.1,
            "turnover_adjusted_net_return": 0.05,
            "max_drawdown": -0.16,
            "sharpe": 0.8,
            "adverse_regime_passed": True,
            "excess_return_after_costs": 0.02,
            "selection_pressure_min": 4.0,
            "training_dataset_symbol_count": 100,
            "prediction_symbol_count": 100,
            "effective_universe_min": 100,
        },
        V7ModelAcceptanceGateConfig(
            max_drawdown=0.15,
            min_sharpe=1.0,
            require_paper_report=False,
            require_benchmark=False,
        ),
    )

    assert report.passed is False
    assert "max_drawdown_exceeded" in report.failures
    assert "sharpe_below_minimum" in report.failures


def test_launch_is_blocked_when_the_benchmark_is_absent_from_the_panel(quant_ui_settings) -> None:
    """The run would otherwise abort at the portfolio stage, after training.

    A full-universe stock panel holds no index symbol, so the previously
    suggested "use CSI 300" remedy produced a guaranteed late failure.
    """
    _certified_inputs(quant_ui_settings)

    issue = _issue(_validate(quant_ui_settings, benchmarkSymbol="000300.SH"), "benchmark_absent")

    assert issue["severity"] == "blocking"
    assert "000300.SH" in issue["detail"]


def test_launch_is_blocked_when_folds_cannot_produce_the_required_oos_days(quant_ui_settings) -> None:
    """4 folds x 20 days = 80 OOS days cannot satisfy an 80+20 protocol.

    This was the shipped default: every run reached the portfolio stage and
    aborted there, having already paid for the whole walk-forward training.
    """
    _certified_inputs(quant_ui_settings)

    issue = _issue(_validate(quant_ui_settings, nSplits=4), "insufficient_oos_days")

    assert issue["severity"] == "blocking"
    # 80 selection + 20 for the longest horizon + 20 holdout + 1 day consumed by NAV differencing.
    assert issue["evidence"] == {"projectedDays": 80, "requiredDays": 121, "minimumSplits": 7}
