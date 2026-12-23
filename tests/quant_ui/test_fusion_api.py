"""API contract for the factor-fusion page."""

from __future__ import annotations

import asyncio
import inspect
import json

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from quantagent.cli import app as cli
from services.quant_api.app import create_app
from services.quant_api.services.container import ServiceContainer
from services.quant_api.services.jobs import COMMANDS, command_line


def request(app, method: str, url: str, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


def _detail(settings, run_id: str = "fixture_search") -> dict:
    return request(create_app(settings), "GET", f"/api/fusion/runs/{run_id}").json()["data"]


def _gates(detail: dict) -> dict[str, dict]:
    return {gate["name"]: gate for gate in detail["acceptance"]["gates"]}


def _edit(settings, name: str, change) -> None:
    path = settings.runtime_root / "reports" / "fusion" / "fixture_search" / name
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _set_check(settings, name: str, *, observed, passed: bool) -> None:
    def change(promotion: dict) -> None:
        next(item for item in promotion["checks"] if item["name"] == name).update(observed=observed, passed=passed)

    _edit(settings, "promotion_gate.json", change)


# --------------------------------------------------------------------------- #
# Reading a search                                                            #
# --------------------------------------------------------------------------- #


def test_a_search_is_named_by_its_directory(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    [run] = request(app, "GET", "/api/fusion/runs").json()["data"]
    assert run["id"] == "fixture_search"
    assert run["path"] == "runtime/reports/fusion/fixture_search"
    assert run["evaluation"] == {"start": "2023-07-10", "end": "2024-12-31"}
    assert run["preferred"] == {"id": "ic_weighted", "label": "IC 加权", "isControl": False, "excessReturn": 0.14}
    assert (run["standing"], run["nTrials"]) == ("passed", 4)


@pytest.mark.parametrize(("preferred", "change", "headline"), [
    ("ic_weighted", {}, "融合跑赢了最好的单因子"),
    ("ic_weighted", {"single_alpha002": 0.14}, "融合没有跑赢最好的单因子"),
    ("ic_weighted", {"ic_weighted": -0.02, "single_alpha002": -0.04}, "融合比单因子好，但没有跑赢基准"),
    ("equal", {}, "对照方案胜出：等权基线。融合没有带来增量"),
    ("ic_weighted", {"single_alpha002": None}, "没有单因子基准，不能判断融合有没有用"),
    ("ic_weighted", {"ic_weighted": None}, "没有方案产生样本外结果"),
])
def test_the_headline_compares_the_blend_with_the_best_single_factor(quant_ui_settings, preferred, change, headline) -> None:
    def update(candidates: list[dict]) -> None:
        for item in candidates:
            if item["id"] in change:
                value = change[item["id"]]
                item["metrics"].update({"observations": 0} if value is None else {"excessReturn": value})

    _edit(quant_ui_settings, "fusion_candidates.json", update)
    _edit(quant_ui_settings, "promotion_gate.json", lambda gate: gate.update(preferredCandidate=preferred))
    assert _detail(quant_ui_settings)["headline"] == headline


def test_only_a_search_directly_inside_the_root_is_served(quant_ui_settings) -> None:
    assert request(create_app(quant_ui_settings), "GET", "/api/fusion/runs/nope").status_code == 404
    root = quant_ui_settings.runtime_root / "reports" / "fusion"
    for directory in (root, root.parent):
        (directory / "manifest.json").write_text((root / "fixture_search" / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
    fusion = ServiceContainer.create(quant_ui_settings).fusion
    for run_id in ("..", ".", "", "../fusion/fixture_search", str(root / "fixture_search")):
        with pytest.raises(KeyError):
            fusion.detail(run_id)


def test_no_search_is_an_empty_list(empty_quant_ui_settings) -> None:
    payload = request(create_app(empty_quant_ui_settings), "GET", "/api/fusion/runs").json()
    assert (payload["status"], payload["data"]) == ("empty", [])


def test_candidates_follow_the_searches_ranking_then_excess(quant_ui_settings) -> None:
    detail = _detail(quant_ui_settings)
    assert [item["id"] for item in detail["candidates"]] == ["ic_weighted", "equal", "single_alpha002", "random_00"]
    assert [item["onFrontier"] for item in detail["candidates"]] == [True, True, False, False]
    assert detail["trials"] == {"run": 4, "prior": None, "cumulative": 150}


def test_checks_state_what_was_measured_and_required(quant_ui_settings) -> None:
    gates = _gates(_detail(quant_ui_settings))
    assert (gates["pbo"]["measured"], gates["pbo"]["requirement"]) == ("0.180", "不超过 0.25")
    assert gates["dsr_probability"]["requirement"] == "至少 0.95"
    assert {gate["outcome"] for gate in gates.values()} == {"passed"}


def test_a_vanishing_probability_is_written_for_people(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "dsr_probability", observed=5.4e-10, passed=False)
    assert _detail(quant_ui_settings)["standingReasons"] == ["按试验次数校正后的 Sharpe 概率（DSR）：小于 0.001，要求至少 0.95"]


def test_a_single_factor_scheme_is_named_in_words(quant_ui_settings) -> None:
    _edit(quant_ui_settings, "fusion_candidates.json", lambda candidates: candidates[-1].update(weights={"ret_5d": 1.0}))
    labels = {item["id"]: item["label"] for item in _detail(quant_ui_settings)["candidates"]}
    assert (labels["single_alpha002"], labels["ic_weighted"]) == ("单因子：5 日涨跌幅", "IC 加权")


def test_a_typed_symbol_is_not_a_benchmark(quant_ui_settings) -> None:
    """The command passes ``explicit_benchmark`` on the symbol even when it read no index series."""
    _edit(quant_ui_settings, "fusion_summary.json", lambda summary: summary.update(benchmarkMode="universe_equal_weight"))
    detail = _detail(quant_ui_settings)
    assert _gates(detail)["explicit_benchmark"]["outcome"] == "unmeasured"
    assert detail["standing"] == "unverified"
    assert any("股票池等权" in note for note in detail["caveats"])


def test_an_unstated_holdout_is_not_a_failure_and_not_a_pass(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "untouched_holdout", observed=False, passed=False)
    detail = _detail(quant_ui_settings)
    assert _gates(detail)["untouched_holdout"]["outcome"] == "unmeasured"
    assert (detail["standing"], detail["standingReasons"]) == ("unverified", ["没有测量：最终留出段没有用过"])


def test_a_missed_check_fails_the_search_with_the_reason(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "pbo", observed=0.41, passed=False)
    _set_check(quant_ui_settings, "spa_p_value", observed=None, passed=False)
    detail = _detail(quant_ui_settings)
    assert detail["standing"] == "failed"
    assert detail["standingReasons"] == ["过拟合概率（PBO）：0.410，要求不超过 0.25"]
    assert _gates(detail)["spa_p_value"]["measured"] == "没有测量"


def test_a_search_without_checks_is_never_a_pass(quant_ui_settings) -> None:
    (quant_ui_settings.runtime_root / "reports/fusion/fixture_search/promotion_gate.json").unlink()
    detail = _detail(quant_ui_settings)
    assert (detail["standing"], detail["acceptance"]) == ("unverified", None)


def test_a_search_judged_on_a_quarantined_window_is_withdrawn(quant_ui_settings) -> None:
    _edit(quant_ui_settings, "fusion_summary.json", lambda summary: summary["foldWindows"][-1].update(testEnd="2025-12-31"))
    detail = _detail(quant_ui_settings)
    assert detail["standing"] == "withdrawn"
    assert "隔离窗" in detail["standingReasons"][0]


def test_caveats_name_the_cost_actually_charged(quant_ui_settings) -> None:
    """The cost is charged once per replaced holding, so 8 bps is a third of the standard rates."""
    assert not any("标准费率" in note for note in _detail(quant_ui_settings)["caveats"])
    _edit(quant_ui_settings, "fusion_summary.json", lambda summary: summary.update(transactionCostBps=8.0))
    notes = _detail(quant_ui_settings)["caveats"]
    assert "成本只按每次换仓 8 bps 计。按标准费率至少要 27 bps，收益偏高。" in notes
    assert any("每 5 个交易日一期" in note and "下限" in note for note in notes)


def test_curves_are_sent_only_for_the_candidates_asked_for(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    url = "/api/fusion/runs/fixture_search/nav?candidates="
    data = request(app, "GET", f"{url}ic_weighted,equal,missing").json()["data"]
    assert data["dates"] == ["2023-07-10", "2024-01-09", "2024-12-31"]
    assert data["series"] == {"ic_weighted": [1.0, 1.08, 1.19], "equal": [1.0, 1.03, 1.09]}
    assert request(app, "GET", f"{url}a,b,c,d,e").status_code == 422
    assert request(app, "GET", "/api/fusion/runs/nope/nav?candidates=a").status_code == 404


# --------------------------------------------------------------------------- #
# Launching a search                                                          #
# --------------------------------------------------------------------------- #


def test_options_come_from_the_certified_panel(quant_ui_settings, certified_panel) -> None:
    data = request(create_app(quant_ui_settings), "GET", "/api/fusion/options").json()["data"]
    assert data["factors"] == [{"name": "ret_5d", "label": "5 日涨跌幅"}, {"name": "brand_new", "label": "brand_new"}]
    assert (data["horizons"], data["quarantinedFrom"]) == ([1, 5, 20], "2025-09-01")
    assert (data["roundTripCostBps"], data["roundTripCostBpsNow"]) == (32, 27)
    # The documented pre-ledger trials count even before anything is recorded.
    assert data["priorTrials"] >= 146


def test_a_damaged_trial_ledger_gives_no_count(quant_ui_settings, certified_panel) -> None:
    ledger = quant_ui_settings.runtime_root / "state" / "trial_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text('{"broken": true}\n', encoding="utf-8")
    assert request(create_app(quant_ui_settings), "GET", "/api/fusion/options").json()["data"]["priorTrials"] is None


def test_without_a_certified_panel_nothing_is_offered(empty_quant_ui_settings) -> None:
    payload = request(create_app(empty_quant_ui_settings), "GET", "/api/fusion/options").json()
    assert (payload["status"], payload["data"]) == ("empty", None)
    assert payload["issues"][0]["code"] == "certified_panel_missing"


def test_fusion_search_is_a_governed_command() -> None:
    spec = COMMANDS["search-factor-fusion"]
    assert spec["type"] == "fusion-search"
    assert "entrypoint" not in spec, "must run through the quantagent CLI"
    assert spec["path_outputs"] == {"output_dir"}


def test_operator_cannot_declare_the_trial_count() -> None:
    """n_trials must stay derived; a caller-supplied value would break the DSR."""
    from quantagent.cli.nonlinear import audit_nonlinear_factors

    for names in (COMMANDS["search-factor-fusion"]["allowed"], inspect.signature(audit_nonlinear_factors).parameters):
        assert not any("trial" in name for name in names)


#: What the page sends, apart from the paths.
PAGE_PARAMETERS = {
    "factor_names": "alpha_a,alpha_b", "forward_column": "forward_return_5d", "horizon_days": 5,
    "top_k": 5, "n_folds": 3, "transaction_cost_bps": 32, "include_genetic": False,
    "random_controls": 2, "single_factor_baselines": 2,
}


def test_the_page_request_is_accepted_and_a_trial_count_is_not(quant_ui_settings) -> None:
    container = ServiceContainer.create(quant_ui_settings)
    panel = "runtime/data/v7/silver/market_panel/market_panel.parquet"
    parameters = {
        "factor_panel_path": panel, "forward_returns_path": panel,
        "output_dir": "runtime/reports/fusion/search_20261223-101500", **PAGE_PARAMETERS,
    }
    assert container.jobs.validate("fusion-search", "search-factor-fusion", parameters)["valid"] is True
    with pytest.raises(ValueError, match="n_trials"):
        container.jobs.validate("fusion-search", "search-factor-fusion", {**parameters, "n_trials": 3})


def _panel(start: str, *, signal: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates, symbols = pd.bdate_range(start, periods=420), [f"{600000 + index}.SH" for index in range(25)]
    index = pd.MultiIndex.from_product([dates, symbols], names=["trade_date", "symbol"])
    known = rng.normal(size=len(index))
    return pd.DataFrame({
        "alpha_a": known, "alpha_b": rng.normal(size=len(index)),
        "forward_return_5d": signal * known + 0.01 * rng.normal(size=len(index)),
        "label_end_5d": index.get_level_values("trade_date") + pd.offsets.BDay(6),
    }, index=index).reset_index()


def _search(settings, panel: pd.DataFrame, name: str):
    """Run the command itself, with the arguments a job would give it."""
    source = settings.runtime_root / f"{name}.parquet"
    panel.to_parquet(source, index=False)
    parameters = {
        "factor_panel_path": source, "forward_returns_path": source,
        "output_dir": settings.runtime_root / "reports/fusion" / name, **PAGE_PARAMETERS,
    }
    command = command_line(settings.project_root, "search-factor-fusion", COMMANDS["search-factor-fusion"], parameters)
    return CliRunner(env={"QUANTAGENT_HOME": str(settings.runtime_root)}).invoke(cli, command[3:])


def test_a_search_learns_nothing_from_a_sealed_window(quant_ui_settings) -> None:
    """The same history twice. In the second, a factor knows every return from September 2025 on."""
    noise = _panel("2024-06-03", signal=0)
    oracle, sealed = noise.copy(), noise["trade_date"] >= "2025-09-01"
    oracle.loc[sealed, "alpha_a"] = oracle.loc[sealed, "forward_return_5d"]
    for name, panel in (("noise", noise), ("oracle", oracle)):
        result = _search(quant_ui_settings, panel, name)
        assert result.exit_code == 0, result.output

    curves = [(quant_ui_settings.runtime_root / f"reports/fusion/{name}/fusion_nav.csv").read_text() for name in ("noise", "oracle")]
    assert curves[0] == curves[1]
    # The last day whose label, bought a day later and held for five, still ends in August.
    assert _detail(quant_ui_settings, "oracle")["evaluation"]["end"] == "2025-08-21"
    refused = _search(quant_ui_settings, oracle[sealed], "sealed")
    assert refused.exit_code and "quarantined" in str(refused.exception)


def test_the_real_command_round_trips_through_the_adapter_and_the_council(quant_ui_settings) -> None:
    """The fixture above is hand-written; this reads what the command itself writes.

    It also pins what a search launched here can reach: no index series, no
    visibility column and no holdout statement leave three checks unmeasured.
    """
    result = _search(quant_ui_settings, _panel("2023-01-02"), "round_trip")
    assert result.exit_code == 0, result.output

    detail = _detail(quant_ui_settings, "round_trip")
    outcomes = {name: gate["outcome"] for name, gate in _gates(detail).items()}
    assert {name for name, outcome in outcomes.items() if outcome == "unmeasured"} == {
        "spa_p_value", "explicit_benchmark", "point_in_time", "untouched_holdout",
    }
    assert detail["standing"] != "passed"
    # every scheme is a weighted sum, and the reader must not take "best" for more
    assert any("不含因子之间的交互" in note for note in detail["caveats"])
    assert len(detail["candidates"]) == detail["trials"]["run"] == 8
    assert detail["trials"]["cumulative"] == detail["trials"]["prior"] + 8
    assert detail["preferred"]["id"] == detail["candidates"][0]["id"]
    for candidate in detail["candidates"]:
        assert set(candidate["metrics"]) >= {
            "excessReturn", "annualReturn", "maxDrawdown", "sharpe", "averageTurnover", "robustness",
        }
        assert set(candidate["robustnessBreakdown"]) >= {
            "foldConsistency", "overfittingResistance", "deflatedSharpeProbability", "regimeConsistency",
        }
        assert [set(fold["weights"]) for fold in candidate["folds"]] == [{"alpha_a", "alpha_b"}] * 3

    app = create_app(quant_ui_settings)
    chosen = detail["candidates"][0]["id"]
    curve = request(app, "GET", f"/api/fusion/runs/round_trip/nav?candidates={chosen}").json()["data"]
    assert len(curve["dates"]) == len(curve["series"][chosen]) > 100
    review = request(app, "GET", "/api/council/review/fusion/round_trip").json()["data"]
    verdicts = {item["roleId"]: item["verdict"] for item in review["findings"]}
    assert (verdicts["data_acquisition"], verdicts["model_validation"]) == ("pass", "pass")
    assert verdicts["data_quality"] == "unknown" and verdicts["fusion_search"] != "pass"
    assert review["decision"]["eligibleForHumanGate"] is False
