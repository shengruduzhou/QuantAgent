"""Strategy lifecycle: identity, runs, results and deletion.

These cover the gaps that made saved strategies unmanageable: every save looked
like a new strategy, nothing linked a run to the job or artifacts it produced,
and there was no way to remove anything.
"""

from __future__ import annotations

import json
import re

import pytest

from quantagent.backtest.paper_report import PaperReportConfig, _load_quant_acceptance
from quantagent.data.v7_quality_gates import V7ModelAcceptanceGateConfig, evaluate_model_acceptance_gates
from quantagent.research.selection_governance import FrozenSelectionGateReport
from services.quant_api.app import create_app
from services.quant_api.services.job_diagnostics import diagnose, extract_exception
from services.quant_api.services.jobs import COMMANDS, JobRecord
from services.quant_api.services.run_results import RunResultResolver, _plain_reason
from services.quant_api.services.strategies import StrategyService
from tests.quant_ui.test_api import request
from tests.quant_ui.test_strategy_studio import _strategy_payload
from tests.test_v7_live_readiness_gates import _passing_metrics


def _save(app, **overrides) -> dict:
    payload = {**_strategy_payload(), **overrides}
    saved = request(app, "POST", "/api/strategies", json=payload)
    assert saved.status_code == 200, saved.text
    return saved.json()["data"]


# --- identity ----------------------------------------------------------------
def test_repeated_saves_are_versions_of_one_strategy_not_new_strategies(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)

    first = _save(app, id="alpha-one", name="Alpha One")
    second = _save(app, id="alpha-one", name="Alpha One")
    third = _save(app, id="alpha-one", name="Alpha One")
    assert len({first["version"], second["version"], third["version"]}) == 3

    listing = request(app, "GET", "/api/strategies").json()["data"]

    assert len(listing) == 1
    assert listing[0]["id"] == "alpha-one"
    assert listing[0]["versionCount"] == 3
    assert listing[0]["version"] == third["version"]  # newest is the head


def test_two_unnamed_strategies_never_become_versions_of_one(quant_ui_settings) -> None:
    """Ids keep only the ASCII part of a name, so every Chinese name was one strategy."""
    app = create_app(quant_ui_settings)

    reversal, momentum = _save(app, name="均值回归"), _save(app, name="低频动量")
    assert reversal["id"] != momentum["id"]
    assert _save(app, name="均值回归")["id"] == reversal["id"]
    # A shared ASCII part is not an identity either.
    assert _save(app, name="A 股反转 OOS")["id"] != _save(app, name="A 股动量 OOS")["id"]

    listing = request(app, "GET", "/api/strategies").json()["data"]
    assert sorted(item["name"] for item in listing) == sorted(["均值回归", "低频动量", "A 股反转 OOS", "A 股动量 OOS"])


def test_a_draft_read_in_english_is_the_draft_that_was_saved(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    saved = _save(app, name="均衡", hypothesis="小盘反转，周频", invalidationCriteria="回撤超过 15%，或者没有超额。")
    read = request(app, "GET", "/api/strategies", headers={"Accept-Language": "en"}).json()["data"][0]
    assert (read["name"], read["draft"]) == ("均衡", saved["draft"])


def test_a_strategy_exposes_its_full_version_history(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    _save(app, id="alpha-two", name="Alpha Two")
    head = _save(app, id="alpha-two", name="Alpha Two")

    detail = request(app, "GET", "/api/strategies/alpha-two").json()["data"]

    assert detail["version"] == head["version"]
    assert [item["version"] for item in detail["versions"]] == sorted(
        [item["version"] for item in detail["versions"]], reverse=True
    )
    assert len(detail["versions"]) == 2


def test_an_older_version_can_be_read_back_verbatim(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    first = _save(app, id="alpha-three", name="Alpha Three", topK=25)
    _save(app, id="alpha-three", name="Alpha Three", topK=40)

    detail = request(
        app, "GET", f"/api/strategies/alpha-three?version={first['version']}"
    ).json()["data"]

    assert detail["draft"]["topK"] == 25


# --- deletion ----------------------------------------------------------------
def test_deleting_a_strategy_archives_it_rather_than_destroying_the_record(
    quant_ui_settings,
) -> None:
    app = create_app(quant_ui_settings)
    _save(app, id="alpha-four", name="Alpha Four")

    removed = request(app, "DELETE", "/api/strategies/alpha-four").json()["data"]

    assert request(app, "GET", "/api/strategies").json()["data"] == []
    archive = quant_ui_settings.runtime_root / removed["archivedTo"].replace("runtime/", "", 1)
    assert archive.is_dir()
    assert list(archive.glob("*.json")), "the manifest must survive in the archive"


def test_deleting_one_version_keeps_the_strategy_alive(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    first = _save(app, id="alpha-five", name="Alpha Five")
    _save(app, id="alpha-five", name="Alpha Five")

    request(app, "DELETE", f"/api/strategies/alpha-five?version={first['version']}")

    listing = request(app, "GET", "/api/strategies").json()["data"]
    assert len(listing) == 1
    assert listing[0]["versionCount"] == 1


def test_deleting_an_unknown_strategy_is_a_404_not_a_silent_success(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    assert request(app, "DELETE", "/api/strategies/does-not-exist").status_code == 404


def test_only_a_version_the_strategy_has_can_be_moved(quant_ui_settings) -> None:
    """``?version=../../data/gold/…`` moved a dataset's certificate into the archive."""
    app = create_app(quant_ui_settings)
    _save(app, id="alpha-five", name="Alpha Five")
    certificate = quant_ui_settings.runtime_root / "data/gold/full_universe/quality_certificate.json"
    certificate.parent.mkdir(parents=True, exist_ok=True)
    certificate.write_text("{}", encoding="utf-8")

    for version in ("../../data/gold/full_universe/quality_certificate", str(certificate.with_suffix("")), "20200101T000000Z", ""):
        assert request(app, "DELETE", "/api/strategies/alpha-five", params={"version": version}).status_code == 404

    assert certificate.exists()
    assert not (quant_ui_settings.runtime_root / "archives").exists()


def test_an_id_only_selects_a_strategy(quant_ui_settings) -> None:
    """``.`` is the folder of all strategies, and ``..`` the whole runtime."""
    app = create_app(quant_ui_settings)
    _save(app, id="alpha-five", name="Alpha Five")
    runs = quant_ui_settings.runtime_root / "runs.jsonl"
    runs.write_text(json.dumps({"outputDir": "runtime/x/run_1"}) + "\n", encoding="utf-8")
    service = app.state.services.strategies

    for strategy_id in (".", "..", "../strategies/alpha-five", "alpha-five/."):
        with pytest.raises(KeyError):
            service.delete(strategy_id)
        assert service.get(strategy_id) is None and service.runs(strategy_id) == []

    assert request(app, "GET", "/api/strategies").json()["data"][0]["id"] == "alpha-five"


def test_the_last_version_takes_the_whole_strategy_into_the_archive(quant_ui_settings) -> None:
    """An unreadable older version used to be deleted for good."""
    app = create_app(quant_ui_settings)
    only = _save(app, id="alpha-six", name="Alpha Six")
    directory = quant_ui_settings.runtime_root / "strategies" / "alpha-six"
    (directory / "20200101T000000Z.json").write_text("{half", encoding="utf-8")

    removed = request(app, "DELETE", f"/api/strategies/alpha-six?version={only['version']}").json()["data"]

    assert not directory.exists()
    archive = quant_ui_settings.project_root / removed["archivedTo"]
    assert sorted(path.name for path in archive.iterdir()) == ["20200101T000000Z.json", f"{only['version']}.json"]


def _finished_run(app, strategy_id: str, name: str, *, seen: bool = True):
    """A run whose job failed after writing one file, and the file."""
    svc = app.state.services
    output = f"runtime/reports/strategy_studio/{strategy_id}/runs/run_{name}"
    file = svc.settings.project_root / output / "evidence.json"
    file.parent.mkdir(parents=True)
    file.write_text("{}", encoding="utf-8")
    job = JobRecord(
        id=f"job_{name}", type="strategy-pipeline", status="running" if seen else "failed", commandId="run-full-real-training-v7",
        createdAt="2026-01-01T00:00:00+00:00", parameters={"output_dir": str(file.parent)}, outputPaths=[output],
    )
    svc.jobs._jobs[job.id] = job
    if seen:
        svc.jobs._finalize(
            job.id, exit_code=1, exit_observed=True, cancelled=False, log_path=svc.settings.jobs_root / f"{job.id}.log",
            spec=COMMANDS[job.commandId], parameters=job.parameters,
        )
    svc.strategies.register_run(strategy_id=strategy_id, version="v1", job_id=job.id, output_dir=output, name=strategy_id)
    return file


@pytest.mark.parametrize(("wrote", "outcome"), [(True, "incomplete"), (False, "no_evidence")])
def test_a_run_whose_job_failed_gives_the_reason_of_the_job_everywhere(quant_ui_settings, wrote, outcome) -> None:
    """One failure read "could not be classified", "too few stocks to choose from" and "full_pipeline_report.json is missing", each on its own page."""
    app = create_app(quant_ui_settings)
    _save(app, id="small", name="small")
    file = _finished_run(app, "small", "a1")
    if wrote:
        (file.parent / "dataset").mkdir()
        (file.parent / "dataset/training_dataset.parquet").write_bytes(b"x")
    else:
        file.unlink()
    said = "ValueError: every portfolio candidate failed: selection_pressure=2.400 is below min_selection_pressure=3.000"
    job = app.state.services.jobs._jobs["job_a1"]
    job.message, job.failure = "未归类失败", {**diagnose(["no clue"], exit_code=1).to_dict(), "logTail": [said]}  # as an older version left it

    (shown,) = request(app, "GET", "/api/jobs").json()["data"]
    reason = "可选的股票太少，挑不出组合"
    assert (shown["message"], shown["failure"]["title"]) == (reason, reason)
    (run,) = request(app, "GET", "/api/strategies/runs").json()["data"]
    detail = request(app, "GET", "/api/strategies/runs/run_a1").json()["data"]
    for conclusion in (run["conclusion"], detail["result"]["conclusion"]):
        assert (conclusion["outcome"], conclusion["headline"], conclusion["reasons"]) == (outcome, f"没有跑完：{reason}", [])
        assert conclusion["remediation"] == shown["failure"]["remediation"]


def test_run_files_are_deleted_only_when_asked_and_only_together(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    for strategy_id in ("keeps", "takes", "unsure"):
        _save(app, id=strategy_id, name=strategy_id)
    kept = _finished_run(app, "keeps", "a1")
    taken = [_finished_run(app, "takes", "b1"), _finished_run(app, "takes", "b2")]
    unsure = [_finished_run(app, "unsure", "c1"), _finished_run(app, "unsure", "c2", seen=False)]

    assert request(app, "DELETE", "/api/strategies/keeps").status_code == 200
    assert kept.exists()

    removed = request(app, "DELETE", "/api/strategies/takes?deleteOutputs=true").json()["data"]
    assert len(removed["outputsRemoved"]) == 2 and not any(file.exists() for file in taken)

    refused = request(app, "DELETE", "/api/strategies/unsure?deleteOutputs=true")
    assert refused.status_code == 409 and "run_c2" in refused.json()["detail"]
    assert all(file.exists() for file in unsure)
    assert app.state.services.strategies.get("unsure") is not None


def test_a_strategy_with_an_unfinished_run_cannot_be_archived(quant_ui_settings, monkeypatch) -> None:
    app = create_app(quant_ui_settings)
    _save(app, id="alpha-busy", name="Alpha Busy")
    app.state.services.strategies.register_run(
        strategy_id="alpha-busy", version="v1", job_id="job_busy", output_dir="runtime/reports/x/runs/run_1", name="Alpha Busy",
    )
    job = {"id": "job_busy", "terminal": False}
    monkeypatch.setattr(app.state.services.jobs, "get", lambda job_id: job)

    assert request(app, "DELETE", "/api/strategies/alpha-busy").status_code == 409
    job["terminal"] = True
    assert request(app, "DELETE", "/api/strategies/alpha-busy").status_code == 200


# --- runs --------------------------------------------------------------------
def test_a_launched_run_links_strategy_version_job_and_output(quant_ui_settings) -> None:
    service = StrategyService(quant_ui_settings)

    run = service.register_run(
        strategy_id="alpha-seven", version="20260101T000000Z",
        job_id="job_abc", output_dir="runtime/reports/alpha-seven/run_1", name="Alpha Seven",
    )

    # One id everywhere: the job, the model and the files all name the directory.
    stored = service.run("run_1")
    assert run["runId"] == "run_1"
    assert stored["jobId"] == "job_abc"
    assert stored["strategyVersion"] == "20260101T000000Z"
    assert stored["outputDir"] == "runtime/reports/alpha-seven/run_1"


def test_a_retry_is_another_attempt_at_the_same_run(quant_ui_settings) -> None:
    service = StrategyService(quant_ui_settings)
    for job in ("job_first", "job_second"):
        service.register_run(strategy_id="again", version="v1", job_id=job, output_dir="runtime/reports/again/runs/run_9", name="Again")
    runs = service.runs("again")
    # Two rows would show the first, failed job with the second one's results.
    assert [(run["runId"], run["jobId"], run["attempts"]) for run in runs] == [("run_9", "job_second", 2)]


# --- result resolution -------------------------------------------------------
PASSED = {
    "acceptance": {"failures": [], "gates": [
        {"name": "no_pit_violations", "passed": True, "actual": 0, "threshold": "0"},
        {"name": "no_mock_or_synthetic", "passed": True, "actual": False, "threshold": "False"},
        {"name": "training_symbols", "passed": True, "actual": 150, "threshold": ">= 2"},
        {"name": "benchmark", "passed": True, "actual": None, "threshold": "required=False"},
    ]},
    "governance": {"accepted": True, "pbo": 0.05, "dsr_probability": 0.96, "spa_pvalue": 0.0, "cumulative_trials": 3, "rejection_reasons": []},
    "pipeline": {"QUANT_ACCEPTANCE_STATUS": "passed"},
}


def _write_run(root, *, acceptance=None, governance=None, verdict=None, pipeline=None,
               trained_at=None, window=("2016-07-29", "2017-03-28")):
    root.mkdir(parents=True, exist_ok=True)
    if trained_at is not None:
        span = {"start": window[0], "end": window[1]}
        (root / "training").mkdir(parents=True, exist_ok=True)
        (root / "training" / "training_manifest.json").write_text(json.dumps({"created_at": trained_at, "data_range": span}))
        (root / "training" / "training_config.json").write_text(json.dumps({"horizons": [1, 5, 20]}))
        (root / "training" / "metrics.json").write_text(json.dumps(
            {"rank_ic_mean": 0.11, "evaluated_days": 480, "fold_count": 24, "data_range": span}))
    if acceptance is not None:
        (root / "reports").mkdir(parents=True, exist_ok=True)
        (root / "reports" / "acceptance_report.json").write_text(
            json.dumps(acceptance), encoding="utf-8"
        )
    if governance is not None:
        (root / "portfolio_search").mkdir(parents=True, exist_ok=True)
        (root / "portfolio_search" / "selection_governance.json").write_text(
            json.dumps(governance), encoding="utf-8"
        )
    if verdict is not None:
        (root / "research_verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
    if pipeline is not None:
        (root / "reports").mkdir(parents=True, exist_ok=True)
        (root / "reports" / "full_pipeline_report.json").write_text(
            json.dumps(pipeline), encoding="utf-8"
        )


def test_a_missing_run_directory_reports_absence_not_an_empty_success(quant_ui_settings) -> None:
    resolver = RunResultResolver(quant_ui_settings)

    result = resolver.resolve("runtime/reports/never_ran")

    assert result["status"] == "absent"
    assert result["conclusion"]["outcome"] == "no_evidence"
    assert (result["standing"], result["standingReasons"]) == (
        "unverified", ["运行目录不存在：还没有写入产物，或者产物已被清理"])


def test_a_failed_gate_is_reported_as_a_conclusion_with_its_reasons(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "gated_run"
    _write_run(
        root,
        acceptance={
            "failures": ["single_factor_dominance_too_high"],
            "gates": [
                {"name": "rank_ic_mean", "passed": True, "actual": 0.1, "threshold": "> 0.0"},
                {"name": "single_factor_dominance", "passed": False, "actual": 0.71,
                 "threshold": "<= 0.6", "reason": "single_factor_dominance_too_high"},
            ],
        },
        governance={"accepted": True, "pbo": 0.12, "dsr_probability": 0.97,
                    "spa_pvalue": 0.0, "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "failed"},
    )

    result = RunResultResolver(quant_ui_settings).resolve(str(root))

    assert result["status"] == "complete"
    assert result["conclusion"]["outcome"] == "not_accepted"
    assert result["conclusion"]["promotable"] is False
    assert result["conclusion"]["reasons"] == ["最大单一因子占比：实测 71%，要求不超过 60%"]
    assert result["standing"] == "failed"
    assert result["acceptance"]["passedCount"] == 1
    assert result["acceptance"]["totalCount"] == 2


def test_a_clean_run_is_reported_as_accepted_but_still_research_only(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "clean_run"
    _write_run(
        root,
        acceptance={"failures": [], "gates": [
            {"name": "rank_ic_mean", "passed": True, "actual": 0.1, "threshold": "> 0.0"},
        ]},
        governance={"accepted": True, "pbo": 0.1, "dsr_probability": 0.98,
                    "spa_pvalue": 0.01, "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )

    conclusion = RunResultResolver(quant_ui_settings).resolve(str(root))["conclusion"]

    assert conclusion["outcome"] == "accepted"
    assert conclusion["promotable"] is True
    assert "research" in conclusion["remediation"] or "人工" in conclusion["remediation"]


def test_empty_or_non_boolean_gates_never_promote(quant_ui_settings) -> None:
    empty_root = quant_ui_settings.runtime_root / "reports" / "empty_gate_run"
    _write_run(
        empty_root,
        acceptance={"failures": [], "gates": []},
        governance={"accepted": True, "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )
    empty = RunResultResolver(quant_ui_settings).resolve(str(empty_root))["conclusion"]
    assert empty["outcome"] == "incomplete"
    assert empty["promotable"] is False

    string_root = quant_ui_settings.runtime_root / "reports" / "string_gate_run"
    _write_run(
        string_root,
        acceptance={"failures": [], "gates": [
            {"name": "rank_ic_mean", "passed": "true", "actual": 0.1, "threshold": "> 0"},
        ]},
        governance={"accepted": "true", "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )
    stringy = RunResultResolver(quant_ui_settings).resolve(str(string_root))["conclusion"]
    assert stringy["outcome"] == "not_accepted"
    assert stringy["promotable"] is False


def test_a_research_rejection_is_surfaced_with_its_remediation(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "rejected_run"
    _write_run(root, verdict={
        "verdict": "rejected", "code": "overfitting_governance_rejected",
        "title": "候选组合被过拟合治理闸门否决",
        "reasons": ["pbo=0.5429 exceeds 0.2500"],
        "remediation": "减少候选数量或延长 OOS 观测窗口。",
    })

    result = RunResultResolver(quant_ui_settings).resolve(str(root))

    assert result["status"] == "rejected"
    assert result["conclusion"]["outcome"] == "rejected"
    assert result["conclusion"]["reasons"] == ["过拟合概率（PBO）为 0.5429，上限 0.2500"]
    assert result["conclusion"]["remediation"]


AFTER_CLOCK_FIX = "2026-10-05T00:00:00Z"


@pytest.mark.parametrize(("verdict", "outcome", "standing", "reason"), [
    ({"verdict": "rejected", "title": "候选被否决"}, "rejected", "failed", "没有达到预先登记的标准"),
    # Nothing was measured, so nothing can have failed.
    ({"verdict": "blocked", "title": "内存不够"}, "blocked", "unverified", "没有跑成，什么都没有检验"),
    ({"verdict": "later"}, "incomplete", "unverified", "没有预先登记的裁决"),
    (["rejected"], "incomplete", "unverified", "没有预先登记的裁决"),
])
def test_a_run_that_could_not_be_carried_out_has_not_failed(quant_ui_settings, verdict, outcome, standing, reason) -> None:
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    run_id = _register_run(container.strategies, "early", quant_ui_settings.runtime_root / "reports" / "early", verdict=verdict)

    for run in (container.strategies.judged_runs()[0], container.strategies.run_result(run_id)["result"],
                container.strategies.compare_runs([run_id])["runs"][0]):
        assert (run["conclusion"]["outcome"], run["standing"], run["standingReasons"]) == (outcome, standing, [reason])
        assert run["conclusion"]["promotable"] is False
        assert run["conclusion"]["headline"].startswith("没有跑成：") is (outcome == "blocked")
    review = container.council.review_strategy_run(run_id, container.strategies.results, container.strategies)
    governance = next(item for item in review["findings"] if item["roleId"] == "governance")
    assert governance["verdict"] == ("blocked" if outcome == "rejected" else "unknown")
    assert governance["headline"] == {"rejected": "没有达到晋级条件", "blocked": "这次运行没有跑成"}.get(outcome, "没有完整的结论")


def test_a_verdict_nobody_can_read_does_not_leave_a_pass_standing(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "torn"
    _write_run(root, trained_at=AFTER_CLOCK_FIX, **PASSED)
    (root / "research_verdict.json").write_text("{", encoding="utf-8")

    result = RunResultResolver(quant_ui_settings).summary(str(root))

    assert (result["conclusion"]["outcome"], result["standing"]) == ("incomplete", "unverified")
    assert result["conclusion"]["reasons"] == ["research_verdict.json 里读不出结论"]


@pytest.mark.parametrize(("trained_at", "window", "standing"), [
    (AFTER_CLOCK_FIX, ("2016-07-29", "2017-03-28"), "passed"),
    ("2026-07-31T21:45:26Z", ("2016-07-29", "2017-03-28"), "withdrawn"),
    (AFTER_CLOCK_FIX, ("2025-06-01", "2025-10-01"), "withdrawn"),  # reaches into the burned holdout
    ("not a time", ("2016-07-29", "2017-03-28"), "withdrawn"),
])
def test_passing_every_gate_does_not_rescue_an_invalid_run(quant_ui_settings, trained_at, window, standing) -> None:
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    run_id = _register_run(container.strategies, "judged", quant_ui_settings.runtime_root / "reports" / "judged",
                           trained_at=trained_at, window=window, **PASSED)

    listed = container.strategies.judged_runs()[0]
    assert (listed["standing"], listed["conclusion"]["outcome"]) == (standing, "accepted")
    assert container.strategies.run_result(run_id)["result"]["standing"] == standing
    review = container.council.review_strategy_run(run_id, container.strategies.results, container.strategies)
    verdicts = {item["roleId"]: item["verdict"] for item in review["findings"]}
    assert verdicts["data_quality"] == ("pass" if standing == "passed" else "blocked")
    # The statistics were good, but nobody may vouch for a number that is void.
    assert verdicts["fusion_search"] == ("pass" if standing == "passed" else "unknown")
    last = next(item for item in review["findings"] if item["roleId"] == "governance")
    if standing == "withdrawn":  # and the last word is not that it may be promoted
        assert (last["verdict"], last["headline"]) == ("blocked", "这次运行已经作废")
    else:
        assert last["verdict"] != "blocked"


def test_evaluation_days_are_trading_days_not_days_times_horizons(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "days"
    _write_run(root, trained_at=AFTER_CLOCK_FIX, **PASSED)
    training = RunResultResolver(quant_ui_settings).resolve(str(root))["training"]
    assert (training["evaluatedDays"], training["foldCount"]) == (160, 8)
    assert "160 个评估交易日" in training["sampleWarning"]

    (root / "training" / "training_config.json").unlink()
    unknown = RunResultResolver(quant_ui_settings).resolve(str(root))["training"]
    assert (unknown["evaluatedDays"], unknown["foldCount"], unknown["sampleWarning"]) == (None, None, None)


def test_a_gate_nobody_asked_for_is_not_counted_as_passed(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "gates"
    _write_run(root, **PASSED)
    acceptance = RunResultResolver(quant_ui_settings).resolve(str(root))["acceptance"]
    assert (acceptance["passedCount"], acceptance["totalCount"]) == (3, 3)
    assert [gate["label"] for gate in acceptance["gates"] if gate["outcome"] == "not_required"] == ["基准对照"]


def test_every_check_the_acceptance_producer_can_write_is_understood(quant_ui_settings) -> None:
    """A contract with the producer: no waived check reads as passed, no raw name or threshold leaks out."""
    root = quant_ui_settings.runtime_root / "reports" / "contract"

    def gates(metrics: dict, **config) -> dict[str, dict]:
        report = evaluate_model_acceptance_gates(metrics, V7ModelAcceptanceGateConfig(**config)).to_dict()
        _write_run(root, **{**PASSED, "acceptance": report, "pipeline": {"QUANT_ACCEPTANCE_STATUS": "failed"}})
        read = RunResultResolver(quant_ui_settings).resolve(str(root))["acceptance"]["gates"]
        assert len(read) == len(report["gates"])
        for gate in read:
            assert re.search("[\u4e00-\u9fff]|Sharpe", gate["label"]), gate
            assert re.match("[\u4e00-\u9fff]", gate["requirement"]), gate
        return {gate["name"]: gate for gate in read}

    nothing = gates({}, min_sharpe=1.0)
    assert {gate["outcome"] for name, gate in nothing.items() if name not in {"paper_report", "benchmark"}} == {"unmeasured"}
    assert (nothing["benchmark"]["outcome"], nothing["benchmark"]["measured"]) == ("failed", "没有")

    waived = gates({"pit_violation_count": 7}, require_benchmark=False, require_paper_report=False, no_pit_violations=False,
                   no_mock_or_synthetic=False, require_survivorship_check=False, require_label_alignment_check=False)
    assert {name for name, gate in waived.items() if gate["outcome"] == "not_required"} == {
        "benchmark", "paper_report", "no_pit_violations", "no_mock_or_synthetic", "survivorship", "label_alignment"}

    measured = gates({"max_drawdown": -0.2, "pit_violation_count": 0, "survivorship_status": "fail"})
    assert (measured["max_drawdown"]["outcome"], measured["max_drawdown"]["measured"]) == ("failed", "−20%")
    assert (measured["no_pit_violations"]["outcome"], measured["no_pit_violations"]["requirement"]) == ("passed", "等于 0")
    assert (measured["survivorship"]["outcome"], measured["survivorship"]["measured"]) == ("failed", "不通过")

    invented = gates({"uses_mock_or_synthetic": True})["no_mock_or_synthetic"]
    assert (invented["outcome"], invented["measured"], invented["requirement"]) == ("failed", "有", "没有")
    assert nothing["no_mock_or_synthetic"]["measured"] == "没有测量"


def test_a_run_the_producers_pass_reads_as_accepted(quant_ui_settings) -> None:
    """Their own words for a pass; no run on this machine has ever written them."""
    root = quant_ui_settings.runtime_root / "reports" / "good"
    reports = root / "reports"
    reports.mkdir(parents=True)
    (reports / "paper_report.json").write_text("{}", encoding="utf-8")
    acceptance = evaluate_model_acceptance_gates(_passing_metrics(), paper_report_path=reports / "paper_report.json")
    _write_run(root, trained_at=AFTER_CLOCK_FIX, acceptance=acceptance.to_dict(), governance=FrozenSelectionGateReport(
        selected_candidate="none_top_10", pbo=0.05, dsr_probability=0.97, spa_pvalue=0.01, cumulative_trials=3,
        losing_fold_rate=0.25, observed_days=160, accepted=True, rejection_reasons=[]).to_dict())
    word = _load_quant_acceptance(PaperReportConfig(acceptance_report_path=reports / "acceptance_report.json"), reports)
    (reports / "full_pipeline_report.json").write_text(json.dumps({"QUANT_ACCEPTANCE_STATUS": word["status"]}))
    result = RunResultResolver(quant_ui_settings).resolve(str(root))
    assert (result["conclusion"]["outcome"], result["conclusion"]["reasons"]) == ("accepted", [])
    assert {gate["outcome"] for gate in result["acceptance"]["gates"]} == {"passed"}
    assert result["acceptance"]["passedCount"] == result["acceptance"]["totalCount"] == len(acceptance.gates)


@pytest.mark.parametrize(("reason", "expected"), [
    ("dsr=0.9411 below 0.9500", "按试验次数校正后的 Sharpe 概率（DSR）为 0.9411，下限 0.9500"),
    ("none_top_10: selection_pressure=2.400 is below min_selection_pressure=3.000", "持仓 10 只：选股压力只有 2.4，至少要 3"),
    ("none_top_30: top_k selection covers the eligible universe; increase the universe",
     "持仓 30 只：覆盖了全部可选股票，等于没有挑选"),
    ("none_top_30: something new went wrong", "none_top_30: something new went wrong"),
    ("an unexpected reason", "an unexpected reason"),
])
def test_reasons_are_translated_only_when_understood(reason: str, expected: str) -> None:
    assert _plain_reason(reason) == expected


def test_nav_is_read_from_the_simulator_mapping_shape(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "nav_run"
    (root / "reports").mkdir(parents=True)
    (root / "reports" / "walk_forward_backtest.json").write_text(
        json.dumps({
            "nav": {"2026-01-05": 1_250_000.0, "2026-01-02": 900_000.0, "2026-01-06": 1_100_000.0},
            "orders": [{}, {}], "skipped_orders": [{}], "failed_orders": [],
        }),
        encoding="utf-8",
    )

    backtest = RunResultResolver(quant_ui_settings).resolve(str(root))["backtest"]

    assert backtest["navPoints"] == 3
    assert [point["datetime"] for point in backtest["nav"]] == ["2026-01-02", "2026-01-05", "2026-01-06"]
    assert backtest["totalReturn"] == pytest.approx(1_100_000 / 900_000 - 1, abs=1e-6)
    assert [point["drawdown"] for point in backtest["nav"]] == [0.0, 0.0, pytest.approx(-0.12)]
    assert backtest["maxDrawdown"] == pytest.approx(-0.12)
    assert backtest["orderCount"] == 2


# --- failure diagnosis -------------------------------------------------------
@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("ValueError: insufficient OOS dates for nested portfolio selection", "insufficient_oos_dates"),
        ("ValueError: benchmark 000300.SH is absent from the market panel", "benchmark_absent"),
        ("torch.cuda.OutOfMemoryError: CUDA out of memory", "out_of_memory"),
        ("ModuleNotFoundError: No module named 'lightgbm'", "dependency_missing"),
        ("FileNotFoundError: No such file or directory: 'labels.parquet'", "input_missing"),
    ],
)
def test_known_failures_are_named_with_a_remediation(line: str, expected: str) -> None:
    failure = diagnose(["some earlier output", line], exit_code=1)

    assert failure.code == expected
    assert failure.remediation, "a named failure must say what to do next"
    assert failure.log_tail, "the evidence must travel with the diagnosis"


def test_an_unknown_failure_says_so_instead_of_guessing() -> None:
    failure = diagnose(["something went sideways"], exit_code=9)

    assert failure.code == "unclassified"
    assert failure.log_tail == ["something went sideways"]


def test_a_signal_death_is_distinguished_from_an_error_exit() -> None:
    failure = diagnose(["no clue"], exit_code=-9)

    assert failure.signal == 9
    assert failure.retryable is True


def test_rich_wrapped_tracebacks_still_yield_the_exception() -> None:
    """Typer renders exceptions inside box drawing; the message must survive."""
    lines = [
        "│ ❱ 1692 │   │   raise ValueError(                                    │",
        "╰──────────────────────────────────────────────────────────────────────╯",
        "ValueError: insufficient OOS dates for nested portfolio selection and final",
        "holdout: dates=60, required=100",
    ]

    assert "insufficient OOS dates" in (extract_exception(lines) or "")


# --- comparison --------------------------------------------------------------
def _register_run(service: StrategyService, strategy_id: str, root, **artifacts) -> str:
    _write_run(root, **artifacts)
    return service.register_run(
        strategy_id=strategy_id, version="v1", job_id=f"job_{strategy_id}",
        output_dir=str(root), name=strategy_id,
    )["runId"]


def test_comparison_aligns_runs_and_marks_the_better_value(quant_ui_settings) -> None:
    service = StrategyService(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports"
    left = _register_run(
        service, "left", root / "left",
        governance={"accepted": True, "pbo": 0.30, "dsr_probability": 0.91,
                    "spa_pvalue": 0.02, "rejection_reasons": []},
        acceptance={"failures": [], "gates": [
            {"name": "rank_ic_mean", "passed": True, "actual": 0.05, "threshold": "> 0.0"},
        ]},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )
    right = _register_run(
        service, "right", root / "right",
        governance={"accepted": True, "pbo": 0.10, "dsr_probability": 0.97,
                    "spa_pvalue": 0.01, "rejection_reasons": []},
        acceptance={"failures": ["x"], "gates": [
            {"name": "rank_ic_mean", "passed": False, "actual": 0.01, "threshold": "> 0.02"},
        ]},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "failed"},
    )

    comparison = service.compare_runs([left, right])

    assert [item["runId"] for item in comparison["runs"]] == [left, right]
    pbo = next(item for item in comparison["metrics"] if item["key"] == "governance.pbo")
    # PBO is better when lower, so the second run wins that column.
    assert pbo["direction"] == "lower"
    assert pbo["bestIndex"] == 1
    dsr = next(item for item in comparison["metrics"] if item["key"] == "governance.dsrProbability")
    assert dsr["bestIndex"] == 1
    gate = next(item for item in comparison["gates"] if item["name"] == "rank_ic_mean")
    assert gate["values"][0]["outcome"] == "passed"
    assert gate["values"][1]["outcome"] == "failed"


@pytest.mark.parametrize(("other", "differences"), [
    ({"trained_at": "2026-07-31T00:00:00Z"}, []),  # withdrawn
    ({"trained_at": AFTER_CLOCK_FIX, "window": ("2018-01-02", "2018-12-28")}, ["评估区间"]),
])
def test_no_cell_is_marked_better_when_the_runs_do_not_compare(quant_ui_settings, other, differences) -> None:
    service = StrategyService(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports"
    ids = [
        _register_run(service, "sound", root / "sound", trained_at=AFTER_CLOCK_FIX, **PASSED),
        _register_run(service, "other", root / "other", **{
            **PASSED, "governance": {**PASSED["governance"], "pbo": 0.01}, **other}),
    ]
    comparison = service.compare_runs(ids)
    pbo = next(item for item in comparison["metrics"] if item["key"] == "governance.pbo")
    assert pbo["values"] == [0.05, 0.01]
    assert pbo["bestIndex"] is None
    assert comparison["differences"] == differences


def test_a_run_that_never_produced_a_field_shows_a_gap_not_a_zero(quant_ui_settings) -> None:
    """A missing measurement must never be rendered as a measured value."""
    service = StrategyService(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports"
    complete = _register_run(
        service, "complete", root / "complete",
        governance={"accepted": True, "pbo": 0.10, "dsr_probability": 0.97,
                    "spa_pvalue": 0.0, "rejection_reasons": []},
    )
    aborted = _register_run(
        service, "aborted", root / "aborted",
        verdict={"verdict": "rejected", "code": "x", "title": "t", "reasons": []},
    )

    comparison = service.compare_runs([complete, aborted])

    pbo = next(item for item in comparison["metrics"] if item["key"] == "governance.pbo")
    assert pbo["values"][0] == 0.10
    assert pbo["values"][1] is None
    # With only one measured value there is no comparison to win.
    assert pbo["bestIndex"] is None


def test_comparison_is_bounded_and_rejects_unknown_runs(quant_ui_settings) -> None:
    service = StrategyService(quant_ui_settings)

    with pytest.raises(ValueError, match="bounded to 4"):
        service.compare_runs(["a", "b", "c", "d", "e"])
    with pytest.raises(KeyError):
        service.compare_runs(["run_does_not_exist"])
    with pytest.raises(ValueError, match="at least one"):
        service.compare_runs([])


def test_a_missing_acceptance_report_is_never_read_as_a_pass(quant_ui_settings) -> None:
    """The most dangerous failure mode: absent evidence rendered as success."""
    root = quant_ui_settings.runtime_root / "reports" / "no_gates_run"
    _write_run(root, pipeline={"TRAINING_STATUS": "validation_only"})

    result = RunResultResolver(quant_ui_settings).resolve(str(root))

    assert result["conclusion"]["outcome"] == "incomplete"
    assert result["conclusion"]["promotable"] is False
    assert any("acceptance_report.json" in reason for reason in result["conclusion"]["reasons"])


def test_governance_evidence_is_also_required_before_claiming_acceptance(
    quant_ui_settings,
) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "no_governance_run"
    _write_run(
        root,
        acceptance={"failures": [], "gates": [
            {"name": "rank_ic_mean", "passed": True, "actual": 0.1, "threshold": "> 0.0"},
        ]},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )

    conclusion = RunResultResolver(quant_ui_settings).resolve(str(root))["conclusion"]

    assert conclusion["outcome"] == "incomplete"
    assert any("selection_governance.json" in reason for reason in conclusion["reasons"])


# --- decision council over a completed run -----------------------------------
def test_council_reviews_a_run_and_reports_absent_evidence_as_unknown(
    quant_ui_settings,
) -> None:
    """The council's core discipline: a missing artifact is never a pass."""
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports" / "council_run"
    _write_run(
        root,
        acceptance={"failures": [], "gates": [
            {"name": "no_pit_violations", "passed": True, "actual": 0, "threshold": "0"},
            {"name": "no_mock_or_synthetic", "passed": True, "actual": False, "threshold": "False"},
            {"name": "training_symbols", "passed": True, "actual": 150, "threshold": ">= 2"},
        ]},
        governance={"accepted": True, "pbo": 0.05, "dsr_probability": 0.96,
                    "spa_pvalue": 0.0, "cumulative_trials": 3, "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"},
    )
    run = container.strategies.register_run(
        strategy_id="council", version="v1", job_id="job_c",
        output_dir=str(root), name="Council Run",
    )

    review = container.council.review_strategy_run(
        run["runId"], container.strategies.results, container.strategies
    )

    verdicts = {item["roleId"]: item["verdict"] for item in review["findings"]}
    assert verdicts["data_quality"] == "pass"
    assert verdicts["fusion_search"] == "pass"
    # No single_factor_dominance gate and no backtest were written, so those
    # roles must abstain rather than clear the run.
    assert verdicts["factor_integrity"] == "unknown"
    assert verdicts["execution_realism"] == "unknown"
    for finding in review["findings"]:
        assert finding["evidence"], "a verdict must name the fields it read"


def test_council_blocks_a_run_whose_gates_failed(quant_ui_settings) -> None:
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports" / "council_blocked"
    _write_run(
        root,
        acceptance={"failures": ["single_factor_dominance_too_high"], "gates": [
            {"name": "no_pit_violations", "passed": True, "actual": 0, "threshold": "0"},
            {"name": "no_mock_or_synthetic", "passed": True, "actual": False, "threshold": "False"},
            {"name": "single_factor_dominance", "passed": False, "actual": 0.72,
             "threshold": "<= 0.6"},
        ]},
        governance={"accepted": True, "pbo": 0.05, "dsr_probability": 0.96,
                    "spa_pvalue": 0.0, "rejection_reasons": []},
        pipeline={"QUANT_ACCEPTANCE_STATUS": "failed"},
    )
    run = container.strategies.register_run(
        strategy_id="council-blocked", version="v1", job_id="job_cb",
        output_dir=str(root), name="Council Blocked",
    )

    review = container.council.review_strategy_run(
        run["runId"], container.strategies.results, container.strategies
    )

    verdicts = {item["roleId"]: item["verdict"] for item in review["findings"]}
    assert verdicts["factor_integrity"] == "blocked"
    assert verdicts["governance"] == "blocked"
    assert review["decision"]["state"] == "BLOCKED"


def test_council_flags_an_unimplementable_book(quant_ui_settings) -> None:
    """Most orders refused by A-share constraints means the book is on paper only."""
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    root = quant_ui_settings.runtime_root / "reports" / "council_exec"
    _write_run(root, pipeline={"QUANT_ACCEPTANCE_STATUS": "passed"})
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "walk_forward_backtest.json").write_text(
        json.dumps({"nav": {}, "orders": [{}] * 28, "skipped_orders": [{}] * 644,
                    "failed_orders": []}),
        encoding="utf-8",
    )
    run = container.strategies.register_run(
        strategy_id="council-exec", version="v1", job_id="job_ce",
        output_dir=str(root), name="Council Exec",
    )

    review = container.council.review_strategy_run(
        run["runId"], container.strategies.results, container.strategies
    )

    execution = next(
        item for item in review["findings"] if item["roleId"] == "execution_realism"
    )
    assert execution["verdict"] == "warn"
    assert execution["evidence"]["skippedOrderCount"] == 644


def test_council_review_of_an_unknown_run_is_a_key_error(quant_ui_settings) -> None:
    from services.quant_api.services.container import ServiceContainer

    container = ServiceContainer.create(quant_ui_settings)
    with pytest.raises(KeyError):
        container.council.review_strategy_run(
            "run_nope", container.strategies.results, container.strategies
        )


def test_every_strategy_council_role_is_unknown_when_required_evidence_is_absent(
    quant_ui_settings,
) -> None:
    """No role, including the CIO, may turn an empty run into clearance."""
    from services.quant_api.services.container import ServiceContainer
    from services.quant_api.services.council import COUNCIL_ROLES

    container = ServiceContainer.create(quant_ui_settings)
    run = container.strategies.register_run(
        strategy_id="empty-council",
        version="v1",
        job_id="job_empty",
        output_dir="runtime/reports/never-produced",
        name="Empty Council",
    )
    review = container.council.review_strategy_run(
        run["runId"], container.strategies.results, container.strategies
    )

    assert [item["roleId"] for item in review["findings"]] == [
        role["id"] for role in COUNCIL_ROLES
    ]
    assert {item["verdict"] for item in review["findings"]} == {"unknown"}
    assert review["decision"]["state"] == "INSUFFICIENT_EVIDENCE"
    assert review["decision"]["eligibleForHumanGate"] is False
    assert review["decision"]["liveEligible"] is False
