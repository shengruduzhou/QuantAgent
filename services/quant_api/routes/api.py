from __future__ import annotations

from collections import Counter
import csv
import re
import shutil
import subprocess
from typing import Any, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
import polars as pl

from services.quant_api.adapters.evening_list import NoResult
from services.quant_api.adapters.model_result import published_result
from services.quant_api.adapters.risk import venue_rules
from services.quant_api.adapters.utils import page_slice
from services.quant_api.config import safe_project_path
from services.quant_api.runtime_indexer.previews import preview_file
from services.quant_api.schemas.models import CleanupRequest, CouncilOverrideRequest, FactorReviewRequest, FeedbackNote, JobRequest
from services.quant_api.schemas.paper import PaperOrderCancellation, PaperOrderSubmission
from services.quant_api.schemas.strategy import ConnectionRequest, StrategyDraft
from services.quant_api.services.jobs import shell_prefix
from services.quant_api.services.paper_orders import SubmissionRejected, WriterLockUnavailable
from services.quant_api.services.paper_reasons import REASONS
from quantagent.data.ashare.session_gaps import SessionGapError
from quantagent.execution.order_manager import IdempotencyConflict
from quantagent.safety.operating_mode import LiveTradingRejected


router = APIRouter(prefix="/api")


def services(request: Request):
    return request.app.state.services


def response(data: Any, *, issues: list[dict] | None = None, status: str | None = None, provenance: dict | None = None) -> dict:
    resolved_status = status or ("empty" if data in (None, [], {}) else "ready")
    payload = {"status": resolved_status, "data": data, "issues": issues or []}
    if provenance is not None:
        payload["provenance"] = provenance
    return payload


@router.get("/search")
def global_search(request: Request, q: str = Query(min_length=2, max_length=120), limit: int = Query(8, ge=1, le=20)) -> dict:
    """Every entity a query names, grouped by kind, with a link to its page.

    Models and backtests carry their standing: a withdrawn result must not look
    like an ordinary hit.
    """
    svc = services(request)
    needle = q.strip().lower()

    def matching(items: list[dict], *keys: str) -> list[dict]:
        return [item for item in items if needle in " ".join(str(item.get(key) or "") for key in keys).lower()][:limit]

    groups = [
        ("stock", "股票", [
            {"id": item["symbol"], "label": f"{item['name']} {item['symbol']}", "delisted": item["status"] != "listed",
             "detail": ((f"A 股，原名 {item['former']}" if item["former"] else "A 股") if item["status"] == "listed" else
                        f"已退市，原名 {item['former']}" if item["former"] else "已退市"),
             "path": f"/stock-replay?{urlencode({'symbol': item['symbol']})}"}
            for item in svc.securities.search(q, limit)
        ]),
        ("factor", "因子", [
            {"id": item["name"], "label": item["name"], "detail": item["family"], "path": f"/factors?{urlencode({'factor': item['name']})}"}
            for item in matching(svc.factors.list(), "name", "alias", "family", "description")
        ]),
        ("model", "模型", [
            {"id": item["id"], "label": item["name"], "detail": item["modelType"],
             "path": f"/models?{urlencode({'model': item['id']})}", "standing": item["standing"]}
            for item in matching(svc.models.list(), "id", "name", "modelType")
        ]),
        ("backtest", "回测", [
            {"id": item["id"], "label": item["title"] or item["name"], "detail": f"{item.get('startDate') or '未知'} 至 {item.get('endDate') or '未知'}",
             "path": f"/backtests?{urlencode({'run': item['id']})}", "standing": item["standing"]}
            for item in matching(svc.backtests.list(), "id", "name", "title")
        ]),
        ("artifact", "产物", [
            {"id": item["id"], "label": item["name"], "detail": item["path"], "path": f"/runtime?{urlencode({'query': item['path']})}"}
            for item in svc.indexer.filter(query=q)[:limit]
        ]),
    ]
    found = [{"type": kind, "label": label, "items": items} for kind, label, items in groups if items]
    return response({"query": q, "groups": found}, status="ready" if found else "empty")


@router.get("/data/sources")
def data_sources(request: Request) -> dict:
    """Where the research data come from, for which years, and what their checks found."""
    data = services(request).data_sources.view()
    return response(data, status="ready" if data["sources"] else "partial")


@router.get("/data/quarantine")
def data_quarantine(request: Request) -> dict:
    data = services(request).data_manager.quarantine_files()
    return response(data, status="ready" if data else "empty")


@router.get("/data/extent")
def data_extent(
    request: Request,
    path: str,
    date_column: str = Query("trade_date", alias="dateColumn"),
    symbol_column: str = Query("symbol", alias="symbolColumn"),
) -> dict:
    """What a Parquet file holds at a glance; ``/data/coverage`` reads every row."""
    try:
        return response(services(request).data_manager.extent(path, date_column=date_column, symbol_column=symbol_column))
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        raise HTTPException(422, str(exc))


@router.get("/data/coverage")
def data_coverage(
    request: Request,
    path: str,
    date_column: str = Query("trade_date", alias="dateColumn"),
    symbol_column: str = Query("symbol", alias="symbolColumn"),
) -> dict:
    try:
        return response(services(request).data_manager.coverage(path, date_column=date_column, symbol_column=symbol_column))
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        raise HTTPException(422, str(exc))


@router.get("/data/unexplained-gaps")
def unexplained_gaps(request: Request) -> dict:
    """The stocks the daily healthcheck counts as missing days without a reason, by name."""
    try:
        return response(services(request).data_manager.unexplained_gaps())
    except (OSError, ValueError, KeyError, SessionGapError) as exc:
        raise HTTPException(422, f"算不出是哪些股票：{exc}")


@router.get("/governance/status")
def governance_status(request: Request) -> dict:
    data = services(request).governance.status()
    known = all(section["status"] == "ready" for section in data.values())
    return response(data, status="ready" if known else "partial")


@router.get("/register")
def register(request: Request) -> dict:
    """What waits for the owner, what was decided, and what research has registered."""
    data = services(request).register.view()
    known = all(data[part] is not None for part in ("goal", "decisions", "questions", "deviations"))
    return response(data, status="ready" if known else "partial")


@router.get("/operations/health")
def operations_health(request: Request) -> dict:
    return response(services(request).operations.view())


@router.get("/operations/schedule")
def operations_schedule(request: Request) -> dict:
    """The jobs that run by themselves and whether each one really ran."""
    return response(services(request).schedule.view())


@router.get("/market/day")
def market_day(request: Request) -> dict:
    """What all stocks of the daily panel did, session by session. Nothing about a strategy."""
    return response(services(request).market_day.view())


@router.get("/market/stocks/{symbol}/local")
def local_stock(request: Request, symbol: str) -> dict:
    """One stock's stored daily prices: what a chart can show without a data key."""
    market, symbol = services(request).market_day, symbol.strip().upper()
    stock = market.stock(symbol)
    nowhere = None if stock else market.not_found(symbol)
    return response(stock, issues=[{"code": "unknown_symbol", "message": nowhere, "recoverable": True}] if nowhere else None)


@router.get("/market/formulas")
def market_formulas(request: Request) -> dict:
    """The owner's chart formulas of ``metric/``: what each draws and whether it can be computed."""
    return response(services(request).chart_formulas.catalogue())


@router.get("/market/stocks/{symbol}/formula")
def market_stock_formula(request: Request, symbol: str, name: str) -> dict:
    """One formula on one stock's whole history. ``name`` is a file of the folder, never a path."""
    try:
        return response(services(request).chart_formulas.of(symbol.strip().upper(), name))
    except KeyError:
        raise HTTPException(404, "没有这个公式")


@router.get("/market/industries/{name}")
def market_industry(request: Request, name: str) -> dict:
    return response(services(request).market_day.industry(name))


@router.get("/feedback")
def feedback(request: Request) -> dict:
    return response(services(request).feedback.notes())


@router.post("/feedback", status_code=201)
def add_feedback(request: Request, body: FeedbackNote) -> dict:
    try:
        return response(services(request).feedback.add(**body.model_dump()))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.delete("/feedback/{note_id}")
def withdraw_feedback(request: Request, note_id: str) -> dict:
    try:
        services(request).feedback.withdraw(note_id)
    except KeyError:
        raise HTTPException(404, "没有这条反馈，可能已经收回")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return response({"id": note_id})


@router.get("/system/resources")
def system_resources(request: Request) -> dict:
    """Return bounded host telemetry; never expose arbitrary shell execution."""

    payload: dict[str, Any] = {
        "cpuPercent": None,
        "memoryPercent": None,
        "memoryUsedBytes": None,
        "memoryTotalBytes": None,
        "diskFreeBytes": None,
        "diskTotalBytes": None,
        "gpus": [],
    }
    try:
        disk = shutil.disk_usage(services(request).settings.runtime_root)
        payload.update({"diskFreeBytes": disk.free, "diskTotalBytes": disk.total})
    except OSError:
        pass
    try:
        import psutil

        memory = psutil.virtual_memory()
        payload.update({
            "cpuPercent": float(psutil.cpu_percent(interval=None)),
            "memoryPercent": float(memory.percent),
            "memoryUsedBytes": int(memory.used),
            "memoryTotalBytes": int(memory.total),
        })
    except (ImportError, OSError):
        pass
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                fields = [item.strip() for item in line.split(",")]
                if len(fields) != 7:
                    continue
                payload["gpus"].append({
                    "index": int(fields[0]),
                    "name": fields[1],
                    "utilizationPercent": float(fields[2]),
                    "memoryUsedMiB": float(fields[3]),
                    "memoryTotalMiB": float(fields[4]),
                    "temperatureC": float(fields[5]),
                    "powerDrawW": float(fields[6]),
                })
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return response(
        payload,
        status="ready" if payload["gpus"] or payload["cpuPercent"] is not None else "unavailable",
    )


@router.get("/system/runtime-index")
def runtime_index(
    request: Request,
    kind: str | None = None,
    query: str | None = None,
    run_id: str | None = Query(None, alias="runId"),
    horizon: str | None = None,
    modified_after: str | None = Query(None, alias="modifiedAfter"),
    page: int = 1,
    page_size: int = Query(100, alias="pageSize", le=1_000),
) -> dict:
    """Files the runtime index knows, with how many of each kind match."""
    indexer = services(request).indexer
    matching, state = indexer.read(
        lambda: indexer.filter(query=query, run_id=run_id, horizon=horizon, modified_after=modified_after))
    items = [item for item in matching if not kind or item["kind"] == kind]
    return response(
        {
            **page_slice(items, page, page_size),
            "kinds": dict(Counter(item["kind"] for item in matching).most_common()),
            **state,
        },
        status="ready" if items else "empty",
    )


@router.get("/system/runtime-index/{artifact_id}/preview")
def runtime_preview(request: Request, artifact_id: str, limit: int = Query(100, le=1_000)) -> dict:
    """The first rows of a table, or the first page of a text (the last page of a log)."""
    svc = services(request)
    artifact = svc.indexer.get(artifact_id)
    if artifact is None:
        raise HTTPException(404, "索引里没有这个文件，它可能已经删除。")

    def without_preview(status: str, code: str, message: str) -> dict:
        return response(None, status=status, issues=[{"code": code, "message": message, "path": artifact["path"]}])

    if artifact["fileCount"] > 1:
        return without_preview("unavailable", "preview_not_applicable", f"这个目录由 {artifact['fileCount']:,} 个分片文件组成，没有单文件预览。")
    try:
        preview = preview_file(safe_project_path(svc.settings, artifact["path"]), limit)
    except (OSError, ValueError, csv.Error, pl.exceptions.PolarsError) as exc:
        return without_preview("error", "preview_error", f"读不出来：{exc}")
    if preview is None:
        return without_preview("unavailable", "preview_not_applicable", "这种格式没有预览。")
    return response(preview, status="ready", provenance={"sourcePath": artifact["path"]})


@router.get("/system/runtime-cleanup")
def runtime_cleanup_analysis(request: Request) -> dict:
    data = services(request).cleanup.analyze()
    return response(data, status="ready" if data["candidates"] else "empty")


@router.post("/system/runtime-cleanup")
def runtime_cleanup_execute(request: Request, body: CleanupRequest) -> dict:
    try:
        data = services(request).cleanup.execute(body.candidate_ids, body.confirmation)
        services(request).indexer.invalidate()
        return response(data, status="partial" if data["errors"] else "ready")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/backtests")
def list_backtests(request: Request) -> dict:
    items, state = services(request).indexer.read(services(request).backtests.list)
    return response(items, status="ready" if items else "empty", provenance=state)


@router.get("/backtests/{backtest_id}/equity")
def backtest_equity(request: Request, backtest_id: str) -> dict:
    try:
        return response(services(request).backtests.equity(backtest_id))
    except KeyError:
        raise HTTPException(404, "backtest not found")


@router.get("/backtests/{backtest_id}/trades")
def backtest_trades(
    request: Request,
    backtest_id: str,
    symbol: str | None = None,
    page: int = 1,
    page_size: int = Query(100, alias="pageSize", le=1_000),
) -> dict:
    try:
        data = services(request).backtests.trades(backtest_id, symbol=symbol, page=page, page_size=page_size)
        return response(
            data,
            status="ready" if data["items"] else "empty",
            issues=data.get("issues", []),
        )
    except KeyError:
        raise HTTPException(404, "backtest not found")


@router.get("/fusion/options")
def fusion_options(request: Request) -> dict:
    data = services(request).fusion.options()
    return response(
        data,
        status="ready" if data else "empty",
        issues=[] if data else [{
            "code": "certified_panel_missing",
            "message": "没有认证的训练面板，不能启动搜索。请先构建认证数据集。",
            "recoverable": True,
        }],
    )


@router.get("/fusion/runs")
def list_fusion_runs(request: Request) -> dict:
    data = services(request).fusion.list()
    return response(data, status="ready" if data else "empty")


@router.get("/fusion/runs/{run_id}")
def get_fusion_run(request: Request, run_id: str) -> dict:
    try:
        return response(services(request).fusion.detail(run_id))
    except KeyError:
        raise HTTPException(404, "fusion run not found")


@router.get("/fusion/runs/{run_id}/nav")
def get_fusion_nav(request: Request, run_id: str, candidates: str = Query("", max_length=500)) -> dict:
    names = [item for item in candidates.split(",") if item]
    try:
        data = services(request).fusion.navs(run_id, names)
    except KeyError:
        raise HTTPException(404, "fusion run not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return response(data, status="ready" if data["series"] else "empty")


@router.get("/council/roster")
def council_roster(request: Request) -> dict:
    return response(services(request).council.roster())


@router.get("/council/review/fusion/{run_id}")
def council_review_fusion(
    request: Request,
    run_id: str,
    candidate: str | None = None,
) -> dict:
    try:
        data = services(request).council.review_fusion_run(run_id, candidate)
    except KeyError as exc:
        raise HTTPException(404, f"subject not found: {exc}")
    return response(data)


@router.get("/council/review/run/{run_id}")
def council_review_strategy_run(request: Request, run_id: str) -> dict:
    """Role-scoped council review of a completed strategy-pipeline run."""
    svc = services(request)
    try:
        data = svc.council.review_strategy_run(
            run_id, svc.strategies.results, svc.strategies
        )
    except KeyError as exc:
        raise HTTPException(404, f"run not found: {exc}")
    return response(data)


@router.get("/council/overrides")
def council_overrides(
    request: Request,
    subjectType: str | None = None,
    subjectId: str | None = None,
) -> dict:
    data = services(request).council.overrides(
        subject_type=subjectType, subject_id=subjectId
    )
    return response(data, status="ready" if data else "empty")


@router.post("/council/overrides")
def create_council_override(request: Request, body: CouncilOverrideRequest) -> dict:
    svc = services(request)
    try:
        if body.subject_type == "fusion_run":
            review = svc.council.review_fusion_run(body.subject_id, body.candidate_id)
        elif body.subject_type == "strategy_run":
            if body.candidate_id is not None:
                raise ValueError("strategy_run overrides cannot declare candidateId")
            review = svc.council.review_strategy_run(
                body.subject_id, svc.strategies.results, svc.strategies
            )
        else:
            raise ValueError("override subjectType must be fusion_run or strategy_run")
        finding = next(
            (item for item in review["findings"] if item["roleId"] == body.role_id),
            None,
        )
        if finding is None:
            raise ValueError(f"unknown council role: {body.role_id}")
        expected = {
            "protocolVersion": review["protocolVersion"],
            "policyFingerprint": review["policyFingerprint"],
            "subjectContentHash": review["subject"]["contentHash"],
            "candidateId": review["subject"].get("candidateId"),
            "findingHash": finding["findingHash"],
            "originalVerdict": finding["verdict"],
        }
        submitted = {
            "protocolVersion": body.protocol_version,
            "policyFingerprint": body.policy_fingerprint,
            "subjectContentHash": body.subject_content_hash,
            "candidateId": body.candidate_id,
            "findingHash": body.finding_hash,
            "originalVerdict": body.original_verdict,
        }
        stale = [key for key, value in expected.items() if submitted.get(key) != value]
        if stale:
            raise ValueError(
                "override scope is stale; refresh the review before submitting: "
                + ", ".join(stale)
            )
        data = svc.council.record_override(
            subject_type=body.subject_type,
            subject_id=body.subject_id,
            subject_content_hash=body.subject_content_hash,
            candidate_id=body.candidate_id,
            role_id=body.role_id,
            finding_hash=body.finding_hash,
            original_verdict=body.original_verdict,
            verdict=body.verdict,
            reason=body.reason,
            author=body.author,
            protocol_version=body.protocol_version,
            policy_fingerprint=body.policy_fingerprint,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    return response(data)


@router.get("/factors")
def list_factors(request: Request) -> dict:
    return response(services(request).factors.overview())


@router.get("/factors/model-inputs")
def model_inputs(request: Request) -> dict:
    """What goes into the hybrid model, item by item, and how far the data tables are."""
    data, issues = services(request).model_inputs.view()
    return response(data, issues=issues, status="partial" if issues else "ready")


@router.get("/factors/model-result")
def model_result(request: Request) -> dict:
    """The one real test of the hybrid model; null while nothing is published."""
    return response(published_result(services(request).backtests))


@router.get("/factors/evening-list")
def evening_list(request: Request, day: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$")) -> dict:
    """The hybrid's list of an evening (the newest by default) and what became of the evenings since."""
    try:
        data = services(request).evening_list.view(day)
    except KeyError as exc:
        raise HTTPException(404, f"no list of {day}") from exc
    return response(data, status="empty" if data["state"] in ("none", "noResult") else "partial" if data["state"] == "unreadable" else "ready")


@router.get("/factors/evening-list/contributions")
def evening_list_contributions(request: Request, day: str = Query(pattern=r"^\d{4}-\d{2}-\d{2}$"), symbol: str = Query(max_length=16)) -> dict:
    """What the groups of inputs gave each learner for one stock of that list."""
    try:
        return response(services(request).evening_list.contributions(day, symbol))
    except KeyError as exc:
        raise HTTPException(404, f"{symbol} is not on a list of {day}") from exc
    except NoResult as exc:
        raise HTTPException(409, "no list is shown: the registered test has no published result") from exc
    except ValueError as exc:
        raise HTTPException(409, "the files of that evening do not hold") from exc


@router.get("/factors/discoveries")
def factor_discoveries(request: Request) -> dict:
    svc = services(request)
    return response(svc.factors.discoveries(svc.jobs.list()))


@router.get("/factors/{factor_name}/reviews")
def factor_reviews(request: Request, factor_name: str) -> dict:
    try:
        return response(services(request).factors.reviews(factor_name))
    except KeyError:
        raise HTTPException(404, "factor not found")


@router.post("/factors/{factor_name}/reviews")
def create_factor_review(request: Request, factor_name: str, body: FactorReviewRequest) -> dict:
    try:
        return response(services(request).factors.record_review(factor_name, body.action, body.note))
    except KeyError:
        raise HTTPException(404, "factor not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/models")
def list_models(request: Request) -> dict:
    adapter = services(request).models
    data = adapter.list()
    missing = adapter.registrations_without_artifact
    return response(data, status="ready" if data else "empty", issues=[{
        "code": "model_registrations_without_artifact",
        "message": f"{missing} 条登记指向已删除或项目外的目录，没有可查看的模型，未列出。",
        "path": "runtime/models/**/registry",
        "recoverable": True,
    }] if missing else [])


@router.get("/models/{model_id}")
def get_model(request: Request, model_id: str) -> dict:
    try:
        return response(services(request).models.detail(model_id))
    except KeyError:
        raise HTTPException(404, "model not found")


@router.get("/risk/rules")
def risk_rules() -> dict:
    return response(venue_rules())


@router.get("/connections")
def list_connections(request: Request) -> dict:
    return response(services(request).connections.list())


@router.post("/connections/{provider_id}")
def connect_provider(request: Request, provider_id: str, body: ConnectionRequest) -> dict:
    try:
        return response(services(request).connections.connect(provider_id, body.credentials))
    except KeyError:
        raise HTTPException(404, "connector not found")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.delete("/connections/{provider_id}")
def disconnect_provider(request: Request, provider_id: str) -> dict:
    try:
        return response(services(request).connections.disconnect(provider_id))
    except KeyError:
        raise HTTPException(404, "connector not found")


@router.get("/strategies")
def list_strategies(request: Request, include_versions: bool = Query(False, alias="includeVersions")) -> dict:
    data = services(request).strategies.list(include_versions=include_versions)
    return response(data, status="ready" if data else "empty")


@router.get("/strategies/defaults")
def strategy_defaults(request: Request) -> dict:
    data = services(request).strategies.defaults()
    return response(data, status="ready" if data else "empty")


def _with_reason(conclusion: dict, job: dict | None) -> dict:
    """A run that reached no verdict because its job failed has the job's reason: which file is missing only follows from it."""
    failure = (job or {}).get("failure")
    if not failure or conclusion["outcome"] not in {"incomplete", "no_evidence"}:
        return conclusion
    return {**conclusion, "headline": f"没有跑完：{failure['title']}", "reasons": [], "remediation": failure["remediation"]}


@router.get("/strategies/runs")
def list_strategy_runs(
    request: Request,
    strategy_id: str | None = Query(None, alias="strategyId"),
) -> dict:
    """Every launched run with its live job, conclusion and standing."""
    svc = services(request)
    enriched = []
    for run in svc.strategies.judged_runs(strategy_id):
        job = svc.jobs.get(run.get("jobId"))
        enriched.append({**run, "job": job, "conclusion": _with_reason(run["conclusion"], job)})
    return response(enriched, status="ready" if enriched else "empty")


@router.get("/strategies/runs/compare")
def compare_strategy_runs(
    request: Request,
    runs: str = Query("", max_length=400),
) -> dict:
    """Align up to four runs on the same fields, read from their own artifacts."""
    ids = [item.strip() for item in runs.split(",") if item.strip()]
    if not ids:
        return response({"runs": [], "metrics": [], "gates": []}, status="empty")
    try:
        data = services(request).strategies.compare_runs(ids)
    except KeyError as exc:
        raise HTTPException(404, f"run not found: {exc.args[0]}")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return response(data)


@router.get("/strategies/runs/{run_id}")
def get_strategy_run(request: Request, run_id: str) -> dict:
    svc = services(request)
    data = svc.strategies.run_result(run_id)
    if data is None:
        raise HTTPException(404, "strategy run not found")
    data["job"] = svc.jobs.get(data.get("jobId"))
    data["result"] = {**data["result"], "conclusion": _with_reason(data["result"]["conclusion"], data["job"])}
    result_status = data["result"]["status"]
    return response(
        data,
        status="ready" if result_status in {"complete", "rejected", "blocked"} else "partial",
    )


@router.get("/strategies/{strategy_id}")
def get_strategy(
    request: Request,
    strategy_id: str,
    version: str | None = None,
) -> dict:
    svc = services(request)
    data = svc.strategies.get(strategy_id, version)
    if data is None:
        raise HTTPException(404, "strategy not found")
    data["runs"] = [
        {**run, "job": svc.jobs.get(run.get("jobId"))}
        for run in data.get("runs", [])
    ]
    return response(data)


@router.delete("/strategies/{strategy_id}")
def delete_strategy(
    request: Request,
    strategy_id: str,
    version: str | None = None,
    delete_outputs: bool = Query(False, alias="deleteOutputs"),
) -> dict:
    """Archive a strategy or one of its versions; what its runs wrote only on request."""
    svc = services(request)
    if svc.strategies.get(strategy_id, version) is None:
        raise HTTPException(404, "strategy not found")
    runs = svc.strategies.runs(strategy_id)
    if any((svc.jobs.get(run["jobId"]) or {}).get("terminal") is False for run in runs):
        raise HTTPException(409, "这个策略还有运行没有结束，请先停止它。")
    try:
        jobs = [run["jobId"] for run in runs if version in (None, run.get("strategyVersion"))]
        removed = svc.jobs.delete_outputs(jobs) if delete_outputs else []
        return response({**svc.strategies.delete(strategy_id, version=version), "outputsRemoved": removed})
    except (OSError, ValueError) as exc:
        raise HTTPException(409, str(exc))


@router.post("/strategies/validate")
def validate_strategy(request: Request, body: StrategyDraft) -> dict:
    return response(services(request).strategies.validate(body))


@router.post("/strategies")
def save_strategy(request: Request, body: StrategyDraft) -> dict:
    try:
        return response(services(request).strategies.save(body))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/strategies/launch")
def launch_strategy(request: Request, body: StrategyDraft) -> dict:
    svc = services(request)
    validation = svc.strategies.validate(body)
    launch = validation["launch"]
    if not launch["armed"]:
        blocking = [issue["title"] for issue in validation["issues"] if issue["severity"] == "blocking"]
        raise HTTPException(422, {"message": "现在不能启动", "errors": blocking or ["还没有人工批准"]})
    output_dir = svc.strategies.new_run_dir(svc.strategies.identity(body))
    parameters = {**launch["parameters"], "output_dir": output_dir}
    try:
        svc.jobs.validate(launch["jobType"], launch["commandId"], parameters)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    manifest = svc.strategies.save(body)
    job = svc.jobs.submit(
        launch["jobType"],
        launch["commandId"],
        parameters,
        # Labels travel with the job so a run found in the task centre can be
        # traced back to the strategy version that produced it.
        labels={
            "strategyId": manifest["id"],
            "strategyVersion": manifest["version"],
            "strategyName": manifest["name"],
        },
    )
    run = svc.strategies.register_run(
        strategy_id=manifest["id"],
        version=manifest["version"],
        job_id=job["id"],
        output_dir=output_dir,
        name=manifest["name"],
    )
    return response({"job": job, "strategy": manifest, "run": run})


@router.post("/jobs/data")
def create_data_job(request: Request, body: JobRequest) -> dict:
    return _create_job(request, "data", body)


@router.post("/jobs/factor-discovery")
def create_factor_discovery_job(request: Request, body: JobRequest) -> dict:
    return _create_job(request, "factor-discovery", body)


@router.post("/jobs/fusion-search")
def create_fusion_search_job(request: Request, body: JobRequest) -> dict:
    return _create_job(request, "fusion-search", body)


@router.get("/jobs")
def list_jobs(request: Request) -> dict:
    svc = services(request)
    data = svc.strategies.with_runs(svc.jobs.list())
    return response(data, status="ready" if data else "empty")


@router.post("/jobs/{job_id}/retry")
def retry_job(request: Request, job_id: str) -> dict:
    """Re-run a finished job with the parameters it actually ran with.

    This replays a job that already passed its gate — it cannot introduce new
    parameters — which is why there is still no route for submitting a
    strategy pipeline directly. A retry of a strategy run is registered against
    the same strategy, so its results stay attached to the research record
    rather than appearing as an orphan output directory.
    """
    svc = services(request)
    try:
        job = svc.jobs.retry(job_id)
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    labels = job.get("labels") or {}
    run = None
    if labels.get("strategyId") and job.get("parameters", {}).get("output_dir"):
        run = svc.strategies.register_run(
            strategy_id=labels["strategyId"],
            version=labels.get("strategyVersion", ""),
            job_id=job["id"],
            output_dir=job["parameters"]["output_dir"],
            name=labels.get("strategyName", labels["strategyId"]),
        )
    return response({**job, "run": run})


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict:
    try:
        return response(services(request).jobs.cancel(job_id))
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/jobs/{job_id}/pause")
def pause_job(request: Request, job_id: str) -> dict:
    try:
        return response(services(request).jobs.pause(job_id))
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/jobs/{job_id}/resume")
def resume_job(request: Request, job_id: str) -> dict:
    try:
        return response(services(request).jobs.resume(job_id))
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.delete("/jobs/{job_id}")
def purge_job(
    request: Request,
    job_id: str,
    delete_outputs: bool = Query(False, alias="deleteOutputs"),
) -> dict:
    try:
        return response(
            services(request).jobs.purge(job_id, delete_outputs=delete_outputs)
        )
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.get("/jobs/{job_id}/logs")
def job_logs(request: Request, job_id: str, limit: int = Query(500, le=10_000)) -> dict:
    if services(request).jobs.get(job_id) is None:
        raise HTTPException(404, "job not found")
    data = services(request).jobs.logs(job_id, limit)
    return response(data, status="ready" if data else "empty")


@router.get("/jobs/{job_id}/stream")
def job_stream(request: Request, job_id: str, last_event_id: str = Header("")):
    if services(request).jobs.get(job_id) is None:
        raise HTTPException(404, "job not found")
    position = int(last_event_id) if re.fullmatch(r"[0-9]{1,18}", last_event_id) else 0
    return StreamingResponse(services(request).jobs.stream(job_id, position), media_type="text/event-stream")


def _create_job(request: Request, job_type: str, body: JobRequest) -> dict:
    try:
        data = services(request).jobs.submit(job_type, body.command_id, body.parameters)
        return response(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


# ---------------------------------------------------------------------------
# Paper orders — the only economic submission path in this API
# ---------------------------------------------------------------------------
# Every route here refuses live intent before it does anything else, and the
# broker it reaches has no connector, no credential and no network call. The
# submission is *queued*, not executed inline: making the HTTP response the
# execution would collapse "crash after responding" and "crash before executing"
# into one indistinguishable window, and those are the two that produce duplicates.
@router.get("/paper/policy")
def paper_policy(request: Request) -> dict:
    """The safety boundary, stated rather than implied."""
    service = services(request).paper_orders
    state = service.mode.to_dict()
    # `OperatingModeState.to_dict` is snake_case (it is `asdict`); this API is
    # camelCase. Translating at the boundary rather than changing the domain type,
    # which other surfaces already read.
    return response(
        {
            "mode": state["mode"],
            "declaredAt": state["declared_at"],
            "liveTradingAvailable": state["live_trading_available"],
            "banner": state["banner"],
            "executable": state["executable"],
            "simulatesOrders": state["simulatesOrders"],
            "paperBannerLines": state["paperBannerLines"],
            "writable": service.writable,
            "writerLockError": service.writer_lock_error,
        }
    )


def refusal(exc: SubmissionRejected) -> str:
    """The machine reason first, then what a person needs to know, in words where there are some."""
    return f"{exc.reason}: {exc.text}"


@router.post("/paper/orders")
def submit_paper_order(request: Request, body: PaperOrderSubmission) -> dict:
    try:
        data = services(request).paper_orders.submit(
            body.model_dump(by_alias=True)
        )
    except LiveTradingRejected as exc:
        # 451: the request is refused on policy grounds, not because it was
        # malformed. A 422 would invite the client to "fix" it and retry.
        raise HTTPException(451, str(exc))
    except IdempotencyConflict as exc:
        raise HTTPException(409, str(exc))
    except WriterLockUnavailable as exc:
        # 409: the request is well-formed and permitted; this instance is simply
        # not the writer. Retrying against the writer will succeed.
        raise HTTPException(409, str(exc))
    except SubmissionRejected as exc:
        raise HTTPException(422, refusal(exc))
    return response(data, status="ready")


@router.post("/paper/orders/drain")
def drain_paper_orders(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict:
    """Run the worker once. Exposed so an operator can drive it without a terminal."""
    return response(services(request).paper_orders.drain(limit=limit))


@router.post("/paper/orders/recover")
def recover_paper_orders(request: Request) -> dict:
    """Settle every queued submission against the ledger after a restart."""
    return response(services(request).paper_orders.recover())


@router.get("/paper/orders")
def list_paper_orders(request: Request) -> dict:
    data = services(request).paper_orders.orders()
    return response(data, status="ready" if data else "empty")


@router.get("/paper/orders/preview")
def preview_paper_order(
    request: Request, symbol: str = Query(min_length=1, max_length=32), side: Literal["BUY", "SELL"] = "BUY",
    quantity: int = Query(gt=0, le=100_000_000), limit_price: float | None = Query(None, gt=0, allow_inf_nan=False, alias="limitPrice"),
) -> dict:
    """What an order would cost at the last close, and for which session it would be. Writes nothing."""
    try:
        return response(services(request).paper_orders.preview(symbol, side, quantity, limit_price))
    except WriterLockUnavailable as exc:
        raise HTTPException(409, str(exc))
    except SubmissionRejected as exc:
        raise HTTPException(422, refusal(exc))


@router.get("/paper/submissions")
def list_paper_submissions(request: Request) -> dict:
    """Every order entered here with its session and outcome, the newest first."""
    try:
        data = services(request).paper_orders.submissions()
    except WriterLockUnavailable as exc:
        raise HTTPException(409, str(exc))
    return response(data, status="ready" if data else "empty")


@router.get("/paper/orders/{idempotency_key}")
def get_paper_order(request: Request, idempotency_key: str, run_id: str = Query(alias="runId")) -> dict:
    data = services(request).paper_orders.status(idempotency_key, run_id)
    if data is None:
        raise HTTPException(404, "no submission is recorded for that key and run")
    return response(data)


@router.post("/paper/orders/{idempotency_key}/cancel")
def cancel_paper_order(
    request: Request, idempotency_key: str, body: PaperOrderCancellation
) -> dict:
    try:
        data = services(request).paper_orders.cancel(idempotency_key, body.run_id)
    except WriterLockUnavailable as exc:
        raise HTTPException(409, str(exc))
    except SubmissionRejected as exc:
        raise HTTPException(422, refusal(exc))
    return response(data)


@router.get("/paper/account")
def paper_account(request: Request) -> dict:
    """Cash, positions, PnL and NAV — replayed from the ledger, never from memory."""
    try:
        return response(services(request).paper_orders.account() | {"shell": shell_prefix(services(request).settings.project_root)})
    except WriterLockUnavailable as exc:
        raise HTTPException(409, str(exc))
