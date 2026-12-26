from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from pathlib import Path

import httpx
import pandas as pd

from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings


def request(app, method: str, url: str, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


def test_api_smoke_and_required_routes(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    health = request(app, "GET", "/health")
    assert health.status_code == 200

    backtests = request(app, "GET", "/api/backtests").json()
    assert backtests["status"] == "ready"
    backtest_id = backtests["data"][0]["id"]

    urls = [
        "/api/system/runtime-index?pageSize=5",
        "/api/system/runtime-cleanup",
        f"/api/backtests/{backtest_id}/equity",
        f"/api/backtests/{backtest_id}/trades",
        "/api/factors",
        "/api/factors/alpha001/reviews",
        "/api/factors/discoveries",
        "/api/models",
        "/api/risk/rules",
        "/api/jobs",
        "/api/search?q=000001",
    ]
    for url in urls:
        result = request(app, "GET", url)
        assert result.status_code == 200, (url, result.text)
        assert result.json()["status"] in {"ready", "partial", "empty"}

    models = request(app, "GET", "/api/models").json()["data"]
    detail = request(app, "GET", f"/api/models/{models[0]['id']}")
    assert detail.status_code == 200
    assert detail.json()["data"]["files"]
    assert request(app, "GET", "/api/models/unknown").status_code == 404


def test_job_api_rejects_arbitrary_command_and_path_escape(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)

    def refused(command: str, parameters: dict) -> str:
        result = request(app, "POST", "/api/jobs/data", json={"commandId": command, "parameters": parameters})
        assert result.status_code == 422
        return result.json()["detail"]

    transfer = {"operation": "export", "source": "../../outside", "output": "runtime/exports/x.parquet"}
    assert "not allowed" in refused("bash", {})
    assert "missing required parameters" in refused("data-manager-transfer", {})
    assert "outside the QuantAgent project" in refused("data-manager-transfer", transfer)
    assert "does not exist" in refused("data-manager-transfer", {**transfer, "source": "runtime/data/none.parquet"})
    assert request(app, "GET", "/api/jobs").json()["data"] == []


def test_global_search_returns_typed_drill_down_entities(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)

    stock_result = request(app, "GET", "/api/search", params={"q": "000001"})
    assert stock_result.status_code == 200
    stock_groups = stock_result.json()["data"]["groups"]
    stock = next(group for group in stock_groups if group["type"] == "stock")["items"][0]
    assert stock["id"] == "000001.SZ"
    assert stock["label"] == "平安银行 000001.SZ"
    assert stock["path"] == "/stock-replay?symbol=000001.SZ"

    delisted = request(app, "GET", "/api/search", params={"q": "000003"}).json()["data"]["groups"][0]["items"][0]
    assert (delisted["id"], delisted["detail"]) == ("000003.SZ", "已退市")

    # Renamed since the security master was made: the newest closing snapshot has the name, and the old one still finds the stock.
    folder = quant_ui_settings.runtime_root / "data/u0/eod_snapshots/published/2026-12-25"
    folder.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ"], "security_name": ["平安控股"]}).to_parquet(folder / "security_evidence.parquet")
    digest = hashlib.sha256((folder / "security_evidence.parquet").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"files": {"security_evidence.parquet": {"sha256": digest}}}))
    for needle, detail in (("平安银行", "A 股，原名 平安银行"), ("平安控股", "A 股")):
        stock = request(app, "GET", "/api/search", params={"q": needle}).json()["data"]["groups"][0]["items"][0]
        assert (stock["label"], stock["detail"]) == ("平安控股 000001.SZ", detail)

    groups = {group["type"]: group["items"] for group in request(app, "GET", "/api/search", params={"q": "fixture"}).json()["data"]["groups"]}
    assert {"model", "backtest", "artifact"} <= set(groups)
    # Whether a result may be used travels with the hit, not only with its page.
    assert all(item["standing"] in {"withdrawn", "failed", "passed", "unverified"} for item in [*groups["model"], *groups["backtest"]])


def test_empty_runtime_api(empty_quant_ui_settings) -> None:
    app = create_app(empty_quant_ui_settings)
    for url in ("/api/backtests", "/api/models"):
        result = request(app, "GET", url)
        assert result.status_code == 200
        assert result.json()["status"] == "empty"


def test_the_file_index_counts_kinds_across_the_search_not_the_page(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    index = request(app, "GET", "/api/system/runtime-index", params={"query": "fixture_run", "pageSize": 1}).json()["data"]
    models = request(app, "GET", "/api/system/runtime-index", params={"query": "fixture_run", "kind": "model"}).json()["data"]

    assert len(index["items"]) == 1 and index["hasNext"]
    assert sum(index["kinds"].values()) == index["total"] > 1
    assert models["total"] == index["kinds"]["model"]
    assert models["kinds"] == index["kinds"]
    assert index["indexedAt"]


def test_cleanup_over_http_needs_the_typed_word(quant_ui_settings) -> None:
    result = request(create_app(quant_ui_settings), "POST", "/api/system/runtime-cleanup",
                     json={"candidateIds": ["cleanup_x"], "confirmation": "yes"})

    assert result.status_code == 422
    assert "DELETE" in result.json()["detail"]


def test_a_backtest_carries_the_trust_its_manifest_proves(quant_ui_settings) -> None:
    backtest = request(create_app(quant_ui_settings), "GET", "/api/backtests").json()["data"][0]

    assert (backtest["trustClass"], backtest["validationStatus"]) == ("production_ready", "verified")


def test_api_reads_runtime_outside_repository(
    quant_ui_settings,
    tmp_path: Path,
) -> None:
    external_runtime = tmp_path / "external-runtime"
    shutil.copytree(quant_ui_settings.runtime_root, external_runtime)
    project_root = tmp_path / "checkout-without-runtime"
    project_root.mkdir()
    settings = ApiSettings(
        project_root=project_root,
        runtime_root=external_runtime,
        cache_root=external_runtime / "cache" / "quant_ui_external",
        jobs_root=external_runtime / "jobs" / "quant_ui_external",
        index_ttl_seconds=0,
    ).ensure()

    app = create_app(settings)
    backtests = request(app, "GET", "/api/backtests").json()
    runtime_index = request(
        app,
        "GET",
        "/api/system/runtime-index",
        params={"query": "metrics.json"},
    ).json()

    assert backtests["status"] == "ready"
    assert backtests["data"][0]["path"].startswith("runtime/")
    artifact = next(item for item in runtime_index["data"]["items"] if item["name"] == "metrics.json")
    assert artifact["path"].startswith("runtime/")
    assert artifact["validationStatus"] == "verified"


def test_resource_endpoint_reports_the_machine(quant_ui_settings) -> None:
    assert "gpus" in request(create_app(quant_ui_settings), "GET", "/api/system/resources").json()["data"]
