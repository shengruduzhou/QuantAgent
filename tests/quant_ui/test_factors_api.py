"""The factor page: evidence only from evaluations that say what they measured."""
from __future__ import annotations

import csv
import json
import os

import pytest

from services.quant_api.app import create_app
from services.quant_api.config import CERTIFIED_DATASET
from services.quant_api.services.container import ServiceContainer
from tests.quant_ui.test_api import request

DATASET = "runtime/data/gold/full_universe_r29/dataset.parquet"
CLEAN = "entry_feasible, quarantine-clean label windows"


def _evaluate(settings, rows: list[dict], name: str = "current", *, at: str | None = None) -> None:
    path = settings.runtime_root / "reports" / "factor_evaluation" / name / "factor_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if at:
        from datetime import datetime

        moment = datetime.fromisoformat(at).timestamp()
        os.utime(path, (moment, moment))


def _row(name: str, rank_ic: float | str, **changes) -> dict:
    return {
        "factor_name": name, "rank_ic": rank_ic, "rank_icir": 0.5 if rank_ic != "" else "",
        "n_dates": 0 if rank_ic == "" else 2333, "label": "forward_return_5d", "domain": CLEAN, "dataset": DATASET, **changes,
    }


def _overview(settings) -> dict:
    return request(create_app(settings), "GET", "/api/factors").json()["data"]


def _factor(overview: dict, name: str) -> dict:
    return next(item for item in overview["factors"] if item["name"] == name)


def test_a_measured_factor_is_not_a_rejected_one(quant_ui_settings, certified_panel) -> None:
    """The producer writes no ``selected`` column; the old page read that as "rejected" for all 101."""
    _evaluate(quant_ui_settings, [_row("alpha001", 0.02), _row("alpha002", -0.05), _row("alpha096", ""), _row("alpha048", "")])
    overview = _overview(quant_ui_settings)

    assert [item["name"] for item in overview["factors"][:2]] == ["alpha002", "alpha001"], "strongest first, either sign"
    assert _factor(overview, "alpha002") == {
        **_factor(overview, "alpha002"), "state": "measured", "rankIc": -0.05, "icir": 0.5, "dates": 2333,
        "family": "Alpha101", "codeLocation": "src/quantagent/factors/alpha101.py",
    }
    assert "行业分类或市值" in _factor(overview, "alpha048")["note"]
    assert "20 只" in _factor(overview, "alpha096")["note"]
    assert {_factor(overview, name)["state"] for name in ("alpha048", "alpha096")} == {"not_computable"}
    assert _factor(overview, "gtja001")["state"] == "unmeasured"
    evaluation, = overview["evaluations"]
    assert (evaluation["horizonDays"], evaluation["dataset"]) == (5, DATASET)
    assert overview["caveats"] and overview["unused"] == []


def test_a_reading_made_with_the_wrong_average_price_says_so(quant_ui_settings, certified_panel) -> None:
    """The factor files beside r29 compare an unadjusted average price with adjusted prices (docs/DATA.md)."""
    assert CERTIFIED_DATASET.name == "full_universe_r29", "the files beside r33 are right: drop _WRONG_AVERAGE_PRICE, its caveat and this test"
    _evaluate(quant_ui_settings, [_row("alpha001", 0.02), _row("alpha005", -0.05), _row("alpha096", "")])
    overview = _overview(quant_ui_settings)
    assert _factor(overview, "alpha005")["state"] == "measured" and "均价" in _factor(overview, "alpha005")["note"]
    assert _factor(overview, "alpha001")["note"] is None
    assert "20 只" in _factor(overview, "alpha096")["note"], "without a reading the reason is another"
    assert any("†" in caveat for caveat in overview["caveats"])


@pytest.mark.parametrize(("changes", "at", "reason"), [
    ({"dataset": "runtime/data/v7/silver/market_panel/market_panel.parquet"}, None, "没有声明用的是当前认证的面板"),
    ({"dataset": "runtime/data/gold/full_universe/dataset.parquet"}, None, "没有声明用的是当前认证的面板"),
    ({"domain": "entry_feasible only"}, None, "没有声明标签窗口避开了隔离窗"),
    ({}, "2026-09-01T00:00:00+00:00", "评估早于当前认证的面板"),
])
def test_an_evaluation_that_cannot_be_quoted_gives_no_reading(quant_ui_settings, certified_panel, changes, at, reason) -> None:
    _evaluate(quant_ui_settings, [_row("alpha001", 0.02), _row("alpha002", 0.3, **changes)], at=at)
    overview = _overview(quant_ui_settings)
    assert [item["reason"] for item in overview["unused"]] == [reason]
    assert overview["evaluations"] == [] and _factor(overview, "alpha001")["rankIc"] is None


def test_the_newest_evaluation_of_a_factor_stands(quant_ui_settings, certified_panel) -> None:
    _evaluate(quant_ui_settings, [_row("alpha001", 0.02), _row("alpha002", 0.03)], "old", at="2026-11-01T00:00:00+00:00")
    _evaluate(quant_ui_settings, [_row("alpha001", 0.01)], "new", at="2026-12-01T00:00:00+00:00")
    overview = _overview(quant_ui_settings)
    assert (_factor(overview, "alpha001")["rankIc"], _factor(overview, "alpha002")["rankIc"]) == (0.01, 0.03)


def test_every_formula_is_listed_once(quant_ui_settings) -> None:
    """``alpha102``..``alpha181`` are second names for the CICC formulas, not 80 more factors."""
    factors = _overview(quant_ui_settings)["factors"]
    names = [item["name"] for item in factors]
    assert len(names) == len(set(names)) == 259
    assert "alpha102" not in names and _factor({"factors": factors}, "cicc_mmt_ret_1d")["alias"] == "alpha102"
    assert all(item["state"] in {"unmeasured", "not_computable"} for item in factors)
    found = request(create_app(quant_ui_settings), "GET", "/api/search?q=alpha102").json()["data"]["groups"]
    assert [item["id"] for group in found if group["type"] == "factor" for item in group["items"]] == ["cicc_mmt_ret_1d"]


# --------------------------------------------------------------------------- #
# Discovery                                                                   #
# --------------------------------------------------------------------------- #

#: What the page sends, apart from the paths.
PAGE_PARAMETERS = {
    "label_column": "forward_return_5d", "rounds": 4, "factors_per_round": 3, "validation_fraction": 0.25,
    "min_validation_tstat": 3, "fitness_sample_dates": 400, "fitness_sample_symbols": 500, "use_llm": False, "allow_network": False,
}


def _validate(settings, **changes) -> dict:
    parameters = {
        "market_panel_path": "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet",
        "labels_path": "runtime/data/gold/full_universe_r29/labels.parquet",
        "output_dir": "runtime/reports/factor_discovery/run_20261223-101500", **PAGE_PARAMETERS, **changes,
    }
    return ServiceContainer.create(settings).jobs.validate("factor-discovery", "synthesize-factors-v7", parameters)


def test_the_page_request_is_accepted_and_network_needs_its_own_consent(quant_ui_settings, certified_panel) -> None:
    assert "research candidates only" in _validate(quant_ui_settings)["warnings"][0]
    with pytest.raises(ValueError, match="allow_network must be explicitly confirmed"):
        _validate(quant_ui_settings, use_llm=True)
    armed = _validate(quant_ui_settings, use_llm=True, allow_network=True)
    assert any("LLM network execution" in warning for warning in armed["warnings"])


@pytest.mark.parametrize("option", [{"memory_path": "runtime/state/trial_ledger.jsonl"}, {"rd_agent": False}])
def test_discovery_cannot_write_through_an_input_or_skip_the_trial_ledger(quant_ui_settings, certified_panel, option) -> None:
    with pytest.raises(ValueError, match="unsupported parameters"):
        _validate(quant_ui_settings, **option)


def test_discovery_inputs_need_the_certified_panel(quant_ui_settings, certified_panel) -> None:
    offered = _overview(quant_ui_settings)["discovery"]
    assert offered["marketPanelPath"].endswith("full_universe_r29/adjusted_market_panel.parquet")
    assert (offered["horizons"], offered["quarantinedFrom"]) == ([1, 5, 20], "2025-09-01")
    assert offered["priorTrials"] >= 153
    ledger = quant_ui_settings.runtime_root / "state" / "trial_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text('{"broken": true}\n', encoding="utf-8")
    assert _overview(quant_ui_settings)["discovery"]["priorTrials"] is None
    (certified_panel / "adjusted_market_panel.parquet").unlink()
    assert _overview(quant_ui_settings)["discovery"] is None


def _job(directory: str, **changes) -> dict:
    return {
        "id": "job_1", "type": "factor-discovery", "status": "succeeded", "finishedAt": "2026-12-23T00:00:00+00:00", "outputPaths": [directory],
        "parameters": {"market_panel_path": "/x/runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet", "label_column": "forward_return_5d"},
        **changes,
    }


def test_the_real_command_round_trips_into_readable_reasons(quant_ui_settings, monkeypatch) -> None:
    import numpy as np
    import pandas as pd
    from typer.testing import CliRunner

    from quantagent.cli import app as cli
    from quantagent.data.label_contract import GOLD_DELAY1, write_labels_file

    runtime = quant_ui_settings.runtime_root
    monkeypatch.setenv("QUANTAGENT_HOME", str(runtime))
    rng = np.random.default_rng(7)
    index = pd.MultiIndex.from_product(
        [[f"{600000 + number}.SH" for number in range(25)], pd.bdate_range("2023-01-02", periods=160)], names=["symbol", "trade_date"],
    )
    panel = index.to_frame(index=False)
    panel["close"] = np.exp(rng.normal(2, 0.1, len(panel)))
    panel["open"], panel["high"], panel["low"] = panel["close"] * 0.99, panel["close"] * 1.02, panel["close"] * 0.98
    panel["volume"] = rng.lognormal(12, 1, len(panel))
    panel["amount"] = panel["volume"] * panel["close"]
    labels = index.to_frame(index=False).assign(forward_return_5d=rng.normal(0, 0.04, len(panel)))
    panel.to_parquet(runtime / "panel.parquet", index=False)
    write_labels_file(labels, runtime / "labels.parquet", convention=GOLD_DELAY1)
    output = runtime / "reports" / "factor_discovery" / "round_trip"
    flags = [
        part for name, value in PAGE_PARAMETERS.items() if not isinstance(value, bool)
        for part in (f"--{name.replace('_', '-')}", str(value))
    ]
    result = CliRunner().invoke(cli, [
        "synthesize-factors-v7", "--market-panel", str(runtime / "panel.parquet"), "--labels", str(runtime / "labels.parquet"),
        "--output-dir", str(output), *flags,
    ])
    assert result.exit_code == 0, result.output

    services = ServiceContainer.create(quant_ui_settings)
    run, = services.factors.discoveries([_job("runtime/reports/factor_discovery/round_trip")])
    assert len(run["candidates"]) == 12 and run["cumulativeTrials"] >= 153 + 12
    accepted = sum(candidate["accepted"] for candidate in run["candidates"])
    assert (run["standing"], run["horizonDays"], run["modelRounds"]) == ("unverified" if accepted else "failed", 5, None)
    for candidate in run["candidates"]:
        assert candidate["formula"] and not candidate["reason"].startswith("Rejected"), candidate["reason"]


def test_a_language_model_that_never_answered_is_not_credited(quant_ui_settings) -> None:
    """Without a provider the loop silently uses its templates for every round."""
    directory = quant_ui_settings.runtime_root / "reports" / "factor_discovery" / "asked"
    directory.mkdir(parents=True)
    (directory / "rd_agent_task_feedback.json").write_text("[]", encoding="utf-8")
    services = ServiceContainer.create(quant_ui_settings)
    job = _job("runtime/reports/factor_discovery/asked")
    job["parameters"]["use_llm"] = True
    for sources, rounds in ((["blueprint", "blueprint"], 0), (["blueprint", "llm", "llm"], 2)):
        (directory / "rd_agent_trace.json").write_text(json.dumps([{"source": source} for source in sources]), encoding="utf-8")
        assert services.factors.discoveries([job])[0]["modelRounds"] == rounds


@pytest.mark.parametrize(("accepted", "standing"), [(True, "unverified"), (False, "failed")])
def test_an_accepted_formula_waits_for_confirmation_and_none_is_a_conclusion(quant_ui_settings, accepted, standing) -> None:
    directory = quant_ui_settings.runtime_root / "reports" / "factor_discovery" / "certified"
    directory.mkdir(parents=True)
    (directory / "rd_agent_task_feedback.json").write_text(json.dumps([{"factor_name": "rd_x", "decision": accepted, "feedback": ""}]), encoding="utf-8")
    run, = ServiceContainer.create(quant_ui_settings).factors.discoveries([_job("runtime/reports/factor_discovery/certified")])
    assert run["standing"] == standing and len(run["standingReasons"]) == 1


def test_a_discovery_on_other_data_is_withdrawn_and_an_unfinished_one_is_absent(quant_ui_settings) -> None:
    directory = quant_ui_settings.runtime_root / "reports" / "factor_discovery" / "legacy"
    directory.mkdir(parents=True)
    (directory / "rd_agent_task_feedback.json").write_text(json.dumps([{
        "factor_name": "rd_x", "factor_formulation": "x", "decision": True, "feedback": "fine\nAccepted into the SOTA factor library for subsequent rounds.",
        "train_rank_ic": 0.1, "validation_rank_ic": 0.2,
    }]), encoding="utf-8")
    services = ServiceContainer.create(quant_ui_settings)
    legacy = _job("runtime/reports/factor_discovery/legacy", parameters={"market_panel_path": "runtime/data/v7/silver/market_panel/market_panel.parquet"})
    run, = services.factors.discoveries([legacy, _job("runtime/reports/factor_discovery/legacy", status="running"), _job("runtime/reports/factor_discovery/none")])
    assert (run["standing"], run["candidates"][0]["accepted"], run["candidates"][0]["reason"]) == ("withdrawn", True, "过了全部门槛")


# --------------------------------------------------------------------------- #
# Reviews                                                                     #
# --------------------------------------------------------------------------- #


def test_only_a_factor_with_a_valid_reading_can_be_approved(quant_ui_settings, certified_panel) -> None:
    """alpha005 has a reading, made with an average price that was not adjusted; alpha096 has none."""
    _evaluate(quant_ui_settings, [_row("alpha001", 0.02), _row("alpha005", 0.03), _row("alpha096", "")])
    app = create_app(quant_ui_settings)
    codes = {name: request(app, "POST", f"/api/factors/{name}/reviews", json={"action": "approve", "note": "看过衰减"}).status_code for name in ("alpha001", "alpha005", "alpha096")}
    assert codes == {"alpha001": 200, "alpha005": 422, "alpha096": 422}


def test_a_review_is_appended_and_changes_nothing_else(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    before = _overview(quant_ui_settings)
    for note in ("先看拥挤度", "暂时不用"):
        saved = request(app, "POST", "/api/factors/alpha102/reviews", json={"action": "revise", "note": note})
        assert saved.status_code == 200 and saved.json()["data"]["registryMutation"] is False
    # Filed under the formula, whichever of its names was used.
    notes = [item["note"] for item in request(app, "GET", "/api/factors/cicc_mmt_ret_1d/reviews").json()["data"]]
    assert set(notes) == {"先看拥挤度", "暂时不用"}
    assert _overview(quant_ui_settings) == before
    unmeasured = request(app, "POST", "/api/factors/alpha102/reviews", json={"action": "approve", "note": "看起来不错"})
    assert unmeasured.status_code == 422 and "没有可以引用的读数" in unmeasured.json()["detail"]
    assert request(app, "GET", "/api/factors/nope/reviews").status_code == 404
    assert request(app, "POST", "/api/factors/nope/reviews", json={"action": "reject", "note": "abc"}).status_code == 404
