"""Contract for the ATLAS decision council.

These tests encode the three properties that make the council worth having:
role-scoped verdicts, `unknown` never counting as a pass, and overrides that
are recorded rather than silently applied.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
from pathlib import Path

import httpx
import pytest

from services.quant_api.app import create_app
from services.quant_api.services.container import ServiceContainer
from services.quant_api.services.council import (
    _RUN_CHECKS,
    _SEARCH_CHECKS,
    COUNCIL_PROTOCOL_VERSION,
    COUNCIL_ROLES,
    CouncilService,
)


def request(app, method: str, url: str, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


def _run_id(app) -> str:
    payload = request(app, "GET", "/api/fusion/runs").json()
    return payload["data"][0]["id"]


def _findings(review: dict) -> dict[str, dict]:
    return {item["roleId"]: item for item in review["findings"]}


def _override_payload(
    review: dict,
    role_id: str,
    *,
    verdict: str = "warn",
    reason: str = "完整复核后记录该人工判断，不改变缺失证据的事实。",
    author: str = "researcher",
) -> dict:
    finding = _findings(review)[role_id]
    return {
        "subjectType": review["subject"]["type"],
        "subjectId": review["subject"]["id"],
        "subjectContentHash": review["subject"]["contentHash"],
        "candidateId": review["subject"].get("candidateId"),
        "roleId": role_id,
        "findingHash": finding["findingHash"],
        "originalVerdict": finding["verdict"],
        "verdict": verdict,
        "reason": reason,
        "author": author,
        "protocolVersion": review["protocolVersion"],
        "policyFingerprint": review["policyFingerprint"],
    }


# --------------------------------------------------------------------------- #
# Roster                                                                      #
# --------------------------------------------------------------------------- #


def test_roster_declares_every_role_with_a_veto_scope(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    payload = request(app, "GET", "/api/council/roster").json()
    roles = payload["data"]["roles"]
    assert len(roles) == 11
    assert len(roles) == len(COUNCIL_ROLES)
    for role in roles:
        assert role["vetoScope"], f"{role['id']} must declare what it can block"
        assert role["domain"]
    assert payload["data"]["protocolVersion"] == COUNCIL_PROTOCOL_VERSION
    assert len(payload["data"]["policyFingerprint"]) == 64
    assert [role["id"] for role in roles] == [
        "data_acquisition", "data_quality", "microstructure",
        "factor_integrity", "model_validation", "fusion_search",
        "portfolio_risk", "execution_realism", "challenger",
        "compliance", "governance",
    ]


def test_no_agent_claims_a_check_it_does_not_make() -> None:
    """The page prints these sentences. Nothing here reads price adjustment, fetch batches, duplicates, concentration or capacity."""
    claims = "".join(role["domain"] for role in COUNCIL_ROLES)
    assert not [word for word in ("复权", "抓取批次", "重复", "集中度", "容量") if word in claims]


def test_an_agent_that_can_only_warn_about_a_strategy_run_says_so() -> None:
    """The page lists what each agent can veto; what a rule can answer stands in its code."""
    def blocks(checks) -> set[str]:
        rules = {role: inspect.getsource(check) for role, check, _ in checks}
        return {role for role, rule in rules.items() if '"blocked"' in rule or "_overfitting_finding(" in rule}

    everyone = {role for role, _, _ in _RUN_CHECKS}
    assert blocks(_SEARCH_CHECKS) == everyone
    assert {role["id"] for role in COUNCIL_ROLES if "只限因子融合" in role["vetoScope"]} == everyone - blocks(_RUN_CHECKS)


def test_the_council_asks_no_language_model() -> None:
    """The page says so, so whatever the module starts to use has to pass by here."""
    module = ast.parse(Path(inspect.getfile(CouncilService)).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(module) if isinstance(node, ast.ImportFrom)}
    imported |= {name.name for node in ast.walk(module) if isinstance(node, ast.Import) for name in node.names}
    assert imported == {
        "__future__", "collections.abc", "dataclasses", "datetime", "hashlib", "json", "math", "pathlib", "typing",
        "services.quant_api.adapters.fusion", "services.quant_api.adapters.utils",
    }


def test_roster_exposes_the_promotion_thresholds(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    thresholds = request(app, "GET", "/api/council/roster").json()["data"]["thresholds"]
    assert thresholds["maxPbo"] == 0.25
    assert thresholds["minDeflatedSharpe"] == 0.95
    assert thresholds["maxSpaPValue"] == 0.05
    assert thresholds["minObservations"] == 60


# --------------------------------------------------------------------------- #
# Review                                                                      #
# --------------------------------------------------------------------------- #


def test_every_role_reviews_the_fusion_run(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert set(_findings(review)) == {role["id"] for role in COUNCIL_ROLES}
    for finding in review["findings"]:
        assert finding["verdict"] in {"pass", "warn", "blocked", "unknown"}
        assert finding["evidence"], "a verdict must name the evidence it used"
        assert finding["headline"]


def test_fixture_run_is_promotable_with_the_expected_evidence(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    findings = _findings(review)
    assert findings["data_quality"]["verdict"] == "pass"
    assert findings["fusion_search"]["evidence"]["nTrials"] == 4
    assert findings["fusion_search"]["evidence"]["pbo"] == 0.18
    assert review["decision"]["state"] in {"PROMOTABLE", "PROMOTABLE_WITH_WARNINGS"}


def test_control_candidate_is_flagged_by_governance(quant_ui_settings) -> None:
    """A control winning is a real finding, not a promotable strategy."""
    app = create_app(quant_ui_settings)
    review = request(
        app, "GET", f"/api/council/review/fusion/{_run_id(app)}?candidate=equal"
    ).json()["data"]
    governance = _findings(review)["governance"]
    assert governance["verdict"] == "blocked"
    assert "对照" in governance["headline"]
    assert review["decision"]["eligibleForHumanGate"] is False


def test_a_blend_that_loses_to_its_best_single_factor_is_blocked(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    candidates = json.loads((run_dir / "fusion_candidates.json").read_text(encoding="utf-8"))
    candidates.append({
        **candidates[0],
        "id": "single_alpha001",
        "label": "单因子 alpha001",
        "scheme": "single_factor",
        "isControl": True,
        "onFrontier": False,
        "metrics": {**candidates[0]["metrics"], "excessReturn": 0.30},
    })
    (run_dir / "fusion_candidates.json").write_text(
        json.dumps(candidates, ensure_ascii=False), encoding="utf-8"
    )
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    factor = _findings(review)["factor_integrity"]
    assert factor["verdict"] == "blocked"
    assert factor["evidence"]["bestSingleFactorExcessReturn"] == 0.30
    assert review["decision"]["state"] == "BLOCKED"
    assert "factor_integrity" in review["decision"]["blockedRoles"]


def _set_check(settings, name: str, **change) -> None:
    path = settings.runtime_root / "reports" / "fusion" / "fixture_search" / "promotion_gate.json"
    gate = json.loads(path.read_text(encoding="utf-8"))
    next(item for item in gate["checks"] if item["name"] == name).update(change)
    path.write_text(json.dumps(gate, ensure_ascii=False), encoding="utf-8")


def test_missing_pbo_is_reported_as_unknown_not_a_pass(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "pbo", observed=None)
    app = create_app(quant_ui_settings)
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert _findings(review)["fusion_search"]["verdict"] == "unknown"


def test_a_measured_failure_decides_even_when_another_statistic_is_missing(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "spa_p_value", observed=None, passed=False)
    _set_check(quant_ui_settings, "dsr_probability", observed=0.001, passed=False)
    app = create_app(quant_ui_settings)
    finding = _findings(request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"])["fusion_search"]
    assert (finding["verdict"], finding["detail"]) == ("blocked", "DSR 0.001，下限 0.95。")


def test_a_blend_below_its_benchmark_adds_nothing(quant_ui_settings) -> None:
    path = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search" / "fusion_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    for item in candidates:
        item["metrics"]["excessReturn"] -= 0.2
    path.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    app = create_app(quant_ui_settings)
    finding = _findings(request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"])["factor_integrity"]
    assert (finding["verdict"], finding["headline"]) == ("blocked", "融合没有跑赢基准")


def test_missing_trial_count_yields_unknown_and_blocks_a_clean_decision(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary = json.loads((run_dir / "fusion_summary.json").read_text(encoding="utf-8"))
    summary.pop("nTrials")
    (run_dir / "fusion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert _findings(review)["fusion_search"]["verdict"] == "unknown"
    assert review["decision"]["state"] == "INSUFFICIENT_EVIDENCE"


def test_missing_promotion_gate_never_receives_compliance_clearance(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    (run_dir / "promotion_gate.json").unlink()
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert _findings(review)["compliance"]["verdict"] == "unknown"
    assert _findings(review)["governance"]["verdict"] == "unknown"
    assert review["decision"]["state"] == "INSUFFICIENT_EVIDENCE"


def test_dsr_below_company_bar_is_blocked(quant_ui_settings) -> None:
    _set_check(quant_ui_settings, "dsr_probability", observed=0.94, passed=False)
    app = create_app(quant_ui_settings)
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert _findings(review)["fusion_search"]["verdict"] == "blocked"
    assert review["decision"]["state"] == "BLOCKED"


def test_a_withdrawn_search_blocks_on_the_data_role_and_vouches_for_no_number(quant_ui_settings) -> None:
    path = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search" / "fusion_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["foldWindows"][-1]["testEnd"] = "2025-12-31"
    path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    app = create_app(quant_ui_settings)
    findings = _findings(request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"])
    assert findings["data_quality"]["verdict"] == "blocked"
    for role in ("factor_integrity", "fusion_search", "portfolio_risk", "execution_realism", "challenger"):
        assert findings[role]["verdict"] == "unknown"


def test_a_cost_below_the_standard_rates_is_a_reservation(quant_ui_settings) -> None:
    """The command's own default charges 8 bps once per replaced holding."""
    path = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search" / "fusion_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    app = create_app(quant_ui_settings)
    for cost, headline in ((8.0, "成本低于标准费率"), (32.0, "没有模拟成交")):
        summary["transactionCostBps"] = cost
        path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        finding = _findings(request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"])["execution_realism"]
        assert (finding["verdict"], finding["headline"]) == ("warn", headline)


def test_overlapping_train_and_test_windows_are_blocked(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary = json.loads((run_dir / "fusion_summary.json").read_text(encoding="utf-8"))
    summary["foldWindows"] = [
        {
            "foldIndex": "0",
            "trainStart": "2021-01-04",
            "trainEnd": "2024-12-31",
            "testStart": "2024-07-08",
            "testEnd": "2024-12-31",
        },
        summary["foldWindows"][0],
        summary["foldWindows"][0],
    ]
    (run_dir / "fusion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    validation = _findings(review)["model_validation"]
    assert validation["verdict"] == "blocked"
    assert validation["evidence"]["overlappingFolds"]


def test_zero_cost_assumption_is_blocked_by_execution_realism(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary = json.loads((run_dir / "fusion_summary.json").read_text(encoding="utf-8"))
    summary["transactionCostBps"] = 0.0
    (run_dir / "fusion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    review = request(app, "GET", f"/api/council/review/fusion/{_run_id(app)}").json()["data"]
    assert _findings(review)["execution_realism"]["verdict"] == "blocked"


def test_review_404s_on_an_unknown_run(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    assert request(app, "GET", "/api/council/review/fusion/nope").status_code == 404


# --------------------------------------------------------------------------- #
# Overrides                                                                   #
# --------------------------------------------------------------------------- #


def test_override_requires_a_stated_reason(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    review = request(
        app, "GET", f"/api/council/review/fusion/{_run_id(app)}"
    ).json()["data"]
    response = request(
        app,
        "POST",
        "/api/council/overrides",
        json=_override_payload(review, "portfolio_risk", verdict="pass", reason="ok"),
    )
    assert response.status_code == 422


def test_override_rejects_an_unknown_role(quant_ui_settings) -> None:
    container = ServiceContainer.create(quant_ui_settings)
    try:
        container.council.record_override(
            subject_type="fusion_run", subject_id="x", subject_content_hash="a" * 64,
            candidate_id="candidate", role_id="not_a_role", finding_hash="b" * 64,
            original_verdict="blocked", verdict="pass",
            reason="a sufficiently long reason", author="me",
            protocol_version=COUNCIL_PROTOCOL_VERSION,
            policy_fingerprint=container.council.policy_fingerprint,
        )
    except ValueError as exc:
        assert "unknown council role" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected an unknown role to be rejected")


def test_override_replaces_the_verdict_and_is_recorded(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_id = _run_id(app)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary = json.loads((run_dir / "fusion_summary.json").read_text(encoding="utf-8"))
    summary["transactionCostBps"] = 0.0
    (run_dir / "fusion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    before = request(app, "GET", f"/api/council/review/fusion/{run_id}").json()["data"]
    assert _findings(before)["execution_realism"]["verdict"] == "blocked"

    created = request(
        app,
        "POST",
        "/api/council/overrides",
        json=_override_payload(
            before,
            "execution_realism",
            verdict="warn",
            reason="成本模型将在下游 A 股回测中重新施加，此处只做因子排序。",
            author="研究员甲",
        ),
    )
    assert created.status_code == 200

    after = request(app, "GET", f"/api/council/review/fusion/{run_id}").json()["data"]
    finding = _findings(after)["execution_realism"]
    # The original verdict is preserved next to the override, never erased.
    assert finding["verdict"] == "blocked"
    assert finding["override"]["verdict"] == "warn"
    assert finding["override"]["replacedVerdict"] == "blocked"
    assert finding["override"]["author"] == "研究员甲"
    assert "execution_realism" in after["decision"]["overriddenRoles"]
    assert "execution_realism" not in after["decision"]["blockedRoles"]


def test_override_log_is_append_only(quant_ui_settings) -> None:
    container = ServiceContainer.create(quant_ui_settings)
    council: CouncilService = container.council
    for index in range(3):
        council.record_override(
            subject_type="fusion_run", subject_id="run-x", subject_content_hash="a" * 64,
            candidate_id="candidate", role_id="portfolio_risk", finding_hash="b" * 64,
            original_verdict="pass", verdict="warn",
            reason=f"第 {index} 次复核，回撤在研究可接受范围内。", author="researcher",
            protocol_version=COUNCIL_PROTOCOL_VERSION,
            policy_fingerprint=council.policy_fingerprint,
        )
    records = council.overrides(subject_type="fusion_run", subject_id="run-x")
    assert len(records) == 3
    assert [record["reason"][:3] for record in records] == ["第 0", "第 1", "第 2"]


def test_overrides_are_scoped_to_their_subject(quant_ui_settings) -> None:
    container = ServiceContainer.create(quant_ui_settings)
    council: CouncilService = container.council
    council.record_override(
        subject_type="fusion_run", subject_id="run-a", subject_content_hash="a" * 64,
        candidate_id="candidate", role_id="governance", finding_hash="b" * 64,
        original_verdict="blocked", verdict="pass",
        reason="研究用途，已确认无实盘意图。", author="researcher",
        protocol_version=COUNCIL_PROTOCOL_VERSION,
        policy_fingerprint=council.policy_fingerprint,
    )
    assert council.overrides(subject_type="fusion_run", subject_id="run-b") == []
    assert len(council.overrides(subject_type="fusion_run", subject_id="run-a")) == 1


def test_a_single_factor_subject_is_not_faulted_for_not_beating_itself(quant_ui_settings) -> None:
    """Reviewing a single-factor candidate must not compare it against itself."""
    app = create_app(quant_ui_settings)
    review = request(
        app,
        "GET",
        f"/api/council/review/fusion/{_run_id(app)}?candidate=single_alpha002",
    ).json()["data"]
    factor = _findings(review)["factor_integrity"]
    assert factor["verdict"] == "blocked"
    assert factor["evidence"]["subjectIsSingleFactor"] is True
    assert "不构成融合" in factor["headline"]


@pytest.mark.parametrize("verdict", ["pass", "warn"])
def test_unknown_cannot_be_overridden_into_clearance(quant_ui_settings, verdict) -> None:
    app = create_app(quant_ui_settings)
    run_id = _run_id(app)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary = json.loads((run_dir / "fusion_summary.json").read_text(encoding="utf-8"))
    summary.pop("nTrials")
    (run_dir / "fusion_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    review = request(app, "GET", f"/api/council/review/fusion/{run_id}").json()["data"]

    assert _findings(review)["fusion_search"]["verdict"] == "unknown"
    response = request(
        app,
        "POST",
        "/api/council/overrides",
        json=_override_payload(review, "fusion_search", verdict=verdict),
    )
    assert response.status_code == 422
    assert "missing evidence" in response.text


def test_override_is_scoped_to_candidate_and_current_artifact_hash(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_id = _run_id(app)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary_path = run_dir / "fusion_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["transactionCostBps"] = 0.0
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    candidate_a = request(
        app, "GET", f"/api/council/review/fusion/{run_id}?candidate=ic_weighted"
    ).json()["data"]
    created = request(
        app,
        "POST",
        "/api/council/overrides",
        json=_override_payload(candidate_a, "execution_realism", verdict="warn"),
    )
    assert created.status_code == 200

    candidate_b = request(
        app, "GET", f"/api/council/review/fusion/{run_id}?candidate=equal"
    ).json()["data"]
    assert "override" not in _findings(candidate_b)["execution_realism"]
    assert any(item["scopeStatus"] == "stale_candidate" for item in candidate_b["overrides"])

    summary["transactionCostBps"] = 0.5
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    changed = request(
        app, "GET", f"/api/council/review/fusion/{run_id}?candidate=ic_weighted"
    ).json()["data"]
    assert "override" not in _findings(changed)["execution_realism"]
    assert any(item["scopeStatus"] == "stale_subject" for item in changed["overrides"])


def test_cio_never_passes_when_an_upstream_role_is_unknown(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    run_id = _run_id(app)
    run_dir = quant_ui_settings.runtime_root / "reports" / "fusion" / "fixture_search"
    summary_path = run_dir / "fusion_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.pop("nTrials")
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    review = request(app, "GET", f"/api/council/review/fusion/{run_id}").json()["data"]
    assert _findings(review)["fusion_search"]["verdict"] == "unknown"
    assert _findings(review)["governance"]["verdict"] == "unknown"
    assert review["decision"]["eligibleForHumanGate"] is False
    assert review["decision"]["liveEligible"] is False


@pytest.mark.parametrize("verdict", ["pass", "warn"])
def test_aggregate_cannot_promote_legacy_unknown_overrides(verdict):
    from services.quant_api.services.council import _aggregate_decision
    findings = [{"roleId": "legacy", "verdict": "unknown", "override": {"verdict": verdict}}]
    decision = _aggregate_decision(findings)
    assert decision["eligibleForHumanGate"] is False
    assert decision["unknownRoles"] == ["legacy"]
