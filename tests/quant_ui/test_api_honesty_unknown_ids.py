"""API honesty for unknown ids and unmeasured risk (round-29 R5, live GET sweep)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from services.quant_api.app import create_app
from services.quant_api.config import ApiSettings


def _settings(tmp_path: Path) -> ApiSettings:
    # Reuse the repository's own runtime fixture so the app has real runs.
    import importlib.util

    wt = Path(__import__("services").__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "quant_ui_conftest_fixture", wt / "tests" / "quant_ui" / "conftest.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    project_root = tmp_path / "QuantAgent"
    runtime = project_root / "runtime"
    settings = ApiSettings(
        project_root=project_root,
        runtime_root=runtime,
        cache_root=runtime / "cache" / "quant_ui",
        jobs_root=runtime / "jobs" / "quant_ui",
        index_ttl_seconds=300,
    ).ensure()
    mod._write_runtime_fixture(settings)
    return settings


def _get(app, url: str) -> httpx.Response:
    async def run():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(url)

    return asyncio.run(run())


def test_an_unknown_backtest_is_404_not_another_run(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    for view in ("equity", "trades"):
        assert _get(app, f"/api/backtests/backtest_DOES_NOT_EXIST/{view}").status_code == 404


def test_factor_ic_with_no_measurement_is_not_ready(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    listing = _get(app, "/api/factors").json()["data"]
    items = listing if isinstance(listing, list) else listing.get("items", [])
    if not items:
        return
    name = items[0].get("name") or items[0].get("factorName")
    body = _get(app, f"/api/factors/{name}/ic").json()
    data = body["data"]
    statistics = [data.get(k) for k in ("ic", "rankIc", "icir", "rankIcir")]
    if all(v is None for v in statistics) and not data.get("icSeries"):
        assert body["status"] != "ready"


def test_panel_and_labels_from_different_builds_are_a_blocking_mismatch() -> None:
    """Round-29 R6: defaults paired the v7 silver panel with gold labels and passed."""
    from services.quant_api.services.strategies import _input_family

    assert _input_family("runtime/data/v7/silver/market_panel/market_panel.parquet") == "v7"
    assert _input_family("runtime/data/gold/full_universe/labels.parquet") == "gold/full_universe"
    assert _input_family("runtime/data/gold/full_universe_r29/dataset.parquet") == "gold/full_universe_r29"
