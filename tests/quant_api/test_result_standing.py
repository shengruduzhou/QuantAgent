"""Withdrawn results must be labelled by the API, not left to each page."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from quantagent.backtest.execution_timing import EXECUTION_TIMING_SEMANTICS
from services.quant_api.adapters.backtests import BacktestAdapter
from services.quant_api.adapters.models import ModelAdapter
from services.quant_api.adapters.standing import REGISTER, _criterion, standing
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
    (RUN, {"quarantine_overlap": ["2025-09-01 至 2026-05-18"]}, "withdrawn"),
    (RUN, {"config": {"dataset_path": "runtime/data/v7/gold/x.parquet"}}, "withdrawn"),
    (RUN, {"config": {"dataset_path": "runtime/data/gold/full_universe_r29/dataset.parquet"}}, "unverified"),
    # A path the config names but the run never opens is not an input.
    (RUN, {"config": {"universe_market_panel_path": "runtime/data/v7/silver/x.parquet"}}, "unverified"),
    (RUN, {"config": {"universe_market_panel_path": "runtime/data/v7/silver/x.parquet",
                      "universe_filter_enabled": True}}, "withdrawn"),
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
        "a_excess_cagr_ci_lower_gt_0": {"pass": False, "point": 0.0226, "ci95": [-0.069, 0.1063]},
        "b_dsr_ge_095": {"pass": False, "absolute_net": {"dsr": 0.3158}, "active_vs_r0": {"dsr": 0.0099}},
        "c_ge4_of_6_years_positive": {"pass": False, "positive_years": 3}, "new_rule": {"pass": True}}}))
    _backtest(settings, "old")
    rows = {row["path"].split("/")[2]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}
    assert rows["e1"]["standing"] == "failed"
    assert rows["e1"]["trustClass"] == "research_certified_panel_st_incomplete"
    experiment = rows["e1"]["preregistration"]
    assert experiment["sourcePath"] == "runtime/research/e1/verdict.json"
    assert [(item["label"], item["passed"], item["measured"]) for item in experiment["criteria"]] == [
        ("超额年化的 95% 区间下限高于 0", False, "超额年化 +2.26 个百分点，95% 区间 −6.90 到 +10.63"),
        ("扣除“试得越多越容易碰上好成绩”之后，Sharpe 仍好过运气的概率（DSR）不低于 0.95，净收益和相对对照两个都要达到", False, "DSR 0.32（净收益），0.01（相对等权对照）"),
        ("6 个完整年份里至少 4 年跑赢对照", False, "跑赢的年份 3"),
        ("new_rule", True, None)]
    assert experiment["excess"] == {"point": 2.26, "low": -6.9, "high": 10.63} and experiment["measure"] is None
    assert rows["old"]["standing"] == "withdrawn"  # no clock stamp


def test_a_criterion_on_two_series_never_shows_only_the_better_one() -> None:
    assert _criterion("b_dsr_ge_095", {"pass": False, "absolute_net": {"dsr": 0.3158}})["measured"] == "DSR 0.32（净收益），没有记录（相对等权对照）"
    assert _criterion("b_dsr_ge_095", {"pass": False})["measured"] is None


@pytest.mark.parametrize(("interval", "passed", "inconclusive"), [
    ([-0.07, 0.11], False, True),   # the data cannot tell
    ([-0.12, -0.02], False, False),  # it did worse, and that is a finding
    ([0.01, 0.09], True, False),
    (None, False, False),
])
def test_a_failure_whose_interval_spans_zero_is_inconclusive(
    settings: ApiSettings, interval: list[float] | None, passed: bool, inconclusive: bool,
) -> None:
    judged = _backtest(settings, "e1", execution_timing_semantics=EXECUTION_TIMING_SEMANTICS)
    (judged.parents[1] / "verdict.json").write_text(json.dumps({
        "experiment": "E1", "verdict": "PASS" if passed else "FAIL",
        "criteria": {"excess": {"pass": passed, "point": 0.02, "ci95": interval}}}))
    row = BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()[0]
    assert row["preregistration"]["inconclusive"] is inconclusive
    assert row["preregistration"]["excess"] is None  # another rule's number is not called the excess


def test_the_equal_weight_comparison_book_is_not_presented_as_a_strategy(settings: ApiSettings) -> None:
    for name, weighting in (("strategy_run", "top_k_equal"), ("control", "all_eligible_equal")):
        directory = _backtest(settings, name, execution_timing_semantics=EXECUTION_TIMING_SEMANTICS, top_k=50)
        predictions = directory.parents[1] / "predictions.parquet"
        pd.DataFrame({"trade_date": pd.to_datetime(["2024-01-02"] * 2 + ["2024-01-09"] * 5), "symbol": list("abcdefg")}).to_parquet(predictions)
        (directory.parent / "evaluator.json").write_text(json.dumps({"weighting": weighting, "predictions": str(predictions)}))
        (directory.parent / "verdict.json").write_text(json.dumps({"experiment": "E1", "verdict": "FAIL"}))
    register = settings.project_root / REGISTER
    register.parent.mkdir(parents=True, exist_ok=True)
    register.write_text(json.dumps({"questions": [{"id": "E1", "question": "能不能跑赢等权组合？", "result": "无法判定。"}]}), encoding="utf-8")
    rows = {row["path"].split("/")[2]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}
    assert list(rows) == ["strategy_run", "control"]
    assert {name: row["isReference"] for name, row in rows.items()} == {"strategy_run": False, "control": True}
    # "unverified" said that a verdict on the comparison book was still open.
    assert {name: row["standing"] for name, row in rows.items()} == {"strategy_run": "failed", "control": "control"}
    assert {name: (row["title"], row["conclusion"]) for name, row in rows.items()} == {"strategy_run": ("能不能跑赢等权组合？", "无法判定。"), "control": (None, None)}
    # The comparison book's own "top_k" counts every stock it ever held.
    assert [(row["namesHeld"], row["namesPerSignal"]) for row in rows.values()] == [(50, None), (None, {"fewest": 2, "most": 5, "average": 4})]


def test_what_the_metrics_leave_out_comes_from_the_evaluator_beside_them(settings: ApiSettings) -> None:
    trusted = {"variant": "C", "trust_class": "research_certified_panel_st_incomplete"}
    full, late, bare = (_backtest(settings, name, **trusted, **more) for name, more in (("full", {}), ("late", {"end_date": "2026-09-30"}), ("bare", {})))
    (full.parent / "evaluator.json").write_text(json.dumps({"predictions": "/elsewhere/predictions.parquet", "weighting": "all_eligible_equal",
                                                            "variants": {"C": {"turnover": 0.3188, "st_unknown_buy_value_share": 0.5389}, "A": {"turnover": 9}}}))
    rows = {row["path"].split("/")[2]: row for row in BacktestAdapter(settings, RuntimeIndexer(settings), SecurityDirectory(settings)).list()}
    assert [(name, rows[name]["turnover"], rows[name]["trustNote"]) for name in ("full", "late", "bare")] == [
        ("full", 0.3188, "沪市和北交所全程没有 ST 证据；54% 的买入金额落在状态未知的股票上"),
        ("late", None, "沪市和北交所 2026-07-27 以前没有 ST 证据"),
        ("bare", None, "沪市和北交所全程没有 ST 证据")]
    assert rows["full"]["namesPerSignal"] is None  # a file outside the project is not read


def _register(settings: ApiSettings, version: str, output_dir: str | None, **extra: object) -> None:
    registry = settings.runtime_root / "models/v7_alpha/registry"
    registry.mkdir(parents=True, exist_ok=True)
    (registry / f"{version}.json").write_text(json.dumps(
        {"model_version": version, "metadata": {"output_dir": output_dir, "horizons": [1, 5, 20]},
         "metrics": {"ICIR": 1.4, "evaluated_days": 480}, **extra}), encoding="utf-8")


def test_registrations_without_an_artifact_are_counted_not_listed(settings: ApiSettings) -> None:
    kept = settings.runtime_root / "reports/studio/training"
    kept.mkdir(parents=True)
    _register(settings, "kept", str(kept))
    _register(settings, "from_a_test_run", "/tmp/pytest-of-someone/pytest-1/out")
    _register(settings, "deleted", "runtime/models/gone")
    _register(settings, "unrecorded", None)
    registry = settings.runtime_root / "models/v7_alpha/registry"
    # A copy of whichever run registered last, not another model.
    (registry / "latest.json").write_text((registry / "kept.json").read_text())
    adapter = ModelAdapter(settings)
    rows = adapter.list()
    assert [row["name"] for row in rows] == ["kept"]
    assert adapter.registrations_without_artifact == 3


def test_a_pipeline_model_is_judged_on_what_its_run_read_and_when(settings: ApiSettings) -> None:
    default = {"universe_market_panel_path": "runtime/data/v7/silver/market_panel/market_panel.parquet"}
    for name, panel, created in (
        ("july", "runtime/data/gold/full_universe/adjusted_market_panel.parquet", "2026-07-31T21:45:26Z"),
        ("legacy", "runtime/data/v7/silver/market_panel/market_panel.parquet", "2026-10-05T00:00:00Z"),
        ("current", "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet", "2026-10-05T00:00:00Z"),
    ):
        run = settings.runtime_root / "reports/studio" / name
        for part in ("training", "dataset"):
            (run / part).mkdir(parents=True)
        (run / "training/training_config.json").write_text(json.dumps(default))
        (run / "dataset/training_dataset.manifest.json").write_text(json.dumps({"raw_paths": [panel, "labels"]}))
        _register(settings, name, str(run / "training"), created_at=created)
    adapter = ModelAdapter(settings)
    rows = {row["name"]: row for row in adapter.list()}
    assert {name: row["standingReasons"][0][:7] for name, row in rows.items()} == {
        "july": "在执行时钟修复", "legacy": "使用已被证伪的", "current": "没有预先登记的"}
    assert rows["current"]["dataset"] == "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet"
    # 480 is 160 trading days counted once for each of three horizons.
    assert {item["key"]: item["value"] for item in adapter.detail(rows["july"]["id"])["metrics"]}["evaluated_days"] == 160


def test_a_rescan_keeps_the_previous_index_until_it_is_complete(settings: ApiSettings, monkeypatch) -> None:
    kept = settings.runtime_root / "reports/studio/training"
    kept.mkdir(parents=True)
    _register(settings, "kept", str(kept))
    adapter = ModelAdapter(settings)
    wanted = adapter.list()[0]["id"]
    visible: list[bool] = []
    discover = adapter._registered

    def probe():
        visible.append(wanted in adapter._models)
        yield from discover()

    monkeypatch.setattr(adapter, "_registered", probe)
    adapter.list()
    assert visible == [True]


def _policy(settings: ApiSettings, name: str, **records: dict) -> None:
    directory = settings.runtime_root / "models" / name
    directory.mkdir(parents=True)
    (directory / "policy.zip").write_bytes(b"policy")
    for record, payload in records.items():
        (directory / f"{record}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_a_model_judged_on_a_quarantined_window_is_withdrawn(settings: ApiSettings) -> None:
    _policy(settings, "burned", strict_eval_2026={"window": "2026-01-05..2026-05-06", "strict_annualized": 1.9651})
    _policy(settings, "clean", verdict={"window": "2024-01-02..2024-12-31", "verdict": "DO_NOT_ENABLE"})
    _policy(settings, "never_judged", training_summary={"status": "passed", "timesteps": 1000})
    _policy(settings, "unreadable", verdict={"window": "2026-13-45..", "verdict": "PASS"})
    deep = settings.runtime_root / "reports/only_an_end"
    (deep / "ft").mkdir(parents=True)
    (deep / "ft/ft_transformer_metrics.json").write_text("{}")
    (deep / "run_config.json").write_text(json.dumps({"test_end": "2026-01-30"}))
    rows = {row["name"]: row for row in ModelAdapter(settings).list()}
    assert {name: row["standing"] for name, row in rows.items()} == {
        "burned": "withdrawn", "clean": "failed", "never_judged": "unverified",
        "unreadable": "withdrawn", "only_an_end": "withdrawn"}
    assert "2025-09-01 至 2026-05-18" in rows["burned"]["standingReasons"][0]
    assert "日期无法解析" in rows["unreadable"]["standingReasons"][0]


def test_a_withdrawn_rejection_still_says_it_was_rejected() -> None:
    result = standing(RUN, quarantine_overlap=["2025-09-01 至 2026-05-18"], verdict="DO_NOT_ENABLE")
    assert result["standingReasons"][-1] == "当时的裁决也是未通过"


def test_the_environments_own_claim_is_not_a_model_result(settings: ApiSettings) -> None:
    _policy(settings, "claimed", eval_2026={"annualized": 2.7499, "sharpe": 5.157})
    adapter = ModelAdapter(settings)
    assert adapter.detail(adapter.list()[0]["id"])["metrics"] == []


def test_a_book_that_never_traded_reports_no_hit_rate(settings: ApiSettings) -> None:
    directory = settings.runtime_root / "reports/dot"
    directory.mkdir(parents=True)
    (directory / "do_t_models.joblib").write_bytes(b"models")
    (directory / "ev_backtest_report.json").write_text(json.dumps(
        {"verdict": "DO_NOT_ENABLE", "metrics": {"executed_legs": 0, "hit_rate": 0.0, "turnover": 0.0}}))
    adapter = ModelAdapter(settings)
    assert [(item["label"], item["value"]) for item in adapter.detail(adapter.list()[0]["id"])["metrics"]] == [("成交笔数", 0)]


def test_a_pickle_without_a_training_record_is_not_a_model(settings: ApiSettings) -> None:
    directory = settings.runtime_root / "reports/risk"
    directory.mkdir(parents=True)
    (directory / "scores_h5.pkl").write_bytes(b"scores")
    assert ModelAdapter(settings).list() == []


def test_search_never_hides_that_a_hit_is_withdrawn(settings: ApiSettings) -> None:
    from starlette.testclient import TestClient

    from services.quant_api.app import create_app

    _policy(settings, "burned_policy", verdict={"window": "2026-01-05..2026-05-06", "verdict": "PASS"})
    groups = TestClient(create_app(settings)).get("/api/search", params={"q": "burned_policy"}).json()["data"]["groups"]
    model = next(group for group in groups if group["type"] == "model")["items"][0]
    assert (model["label"], model["standing"]) == ("burned_policy", "withdrawn")
