from __future__ import annotations

from dataclasses import replace
import json
from hashlib import sha256

import pytest

from services.quant_api.app import create_app
from services.quant_api.config import safe_project_path
from services.quant_api.runtime_indexer import RuntimeIndexer
from services.quant_api.runtime_indexer import indexer as indexer_module
from services.quant_api.runtime_indexer.parsers import parse_log
from tests.quant_ui.test_api import request


def test_runtime_indexer_classifies_and_excludes_internal_cache(quant_ui_settings) -> None:
    indexer = RuntimeIndexer(quant_ui_settings)
    artifacts = indexer.scan(force=True)

    assert artifacts
    assert any(item["kind"] == "backtest" and item["name"] == "metrics.json" for item in artifacts)
    assert any(item["kind"] == "model" and item["name"] == "ft_transformer.pt" for item in artifacts)
    assert any(item["kind"] == "selection" and item["name"] == "hybrid_stock_pool.parquet" for item in artifacts)
    assert all("runtime/cache/quant_ui" not in item["path"] for item in artifacts)
    assert all("/feature_cache/" not in item["path"] for item in artifacts)
    assert all(item["path"].startswith("runtime/") for item in artifacts)

    metrics = next(item for item in artifacts if item["name"] == "metrics.json")
    assert metrics["schemaVersion"] == "quantagent.backtest.metrics.1"
    assert metrics["trustClass"] == "production_ready"
    assert metrics["validationStatus"] == "verified"
    assert metrics["manifestPath"].endswith("metrics.json.manifest.json")
    assert "production_display" in metrics["capabilities"]
    assert "paper_execution" in metrics["capabilities"]
    assert metrics["declaredKind"] == "backtest_metrics"
    assert metrics["kindSource"] == "manifest"
    assert metrics["runIdSource"] == "manifest"
    assert metrics["producer"] == "run-strict-a-share-backtest-v8"
    assert metrics["qualityStatus"] == "passed"
    assert metrics["rows"] == 1
    assert metrics["dateStart"] == "2026-01-02"
    assert metrics["dateEnd"] == "2026-01-05"

    second = indexer.scan()
    assert [item["id"] for item in second] == [item["id"] for item in artifacts]

    filtered = indexer.filter(run_id="fixture_run", horizon="short_5d")
    assert filtered
    assert all(item["runId"] == "fixture_run" for item in filtered)
    assert all(item["horizon"] == "short_5d" for item in filtered)

    catalog = indexer.catalog()
    assert catalog["summary"]["runCount"] >= 1
    assert catalog["summary"]["byCapability"]["production_display"] >= 1
    assert catalog["summary"]["manifestCoverage"] > 0
    assert catalog["runs"][0]["artifactCount"] >= 1

    lineage = indexer.lineage(metrics["id"])
    assert lineage is not None
    assert lineage["status"] == "complete"
    assert lineage["upstream"][0]["artifact"]["name"] == "nav.csv"


def test_empty_runtime_indexer(empty_quant_ui_settings) -> None:
    indexer = RuntimeIndexer(empty_quant_ui_settings)
    assert indexer.scan(force=True) == []
    assert indexer.stats()["artifactCount"] == 0


def test_log_parser_reads_tail_without_returning_entire_file(tmp_path) -> None:
    path = tmp_path / "large.log"
    path.write_text("".join(f"line-{index}\n" for index in range(10_000)), encoding="utf-8")

    result = parse_log(path, limit=3)

    assert result["data"] == ["line-9997", "line-9998", "line-9999"]


def test_unclassified_and_contaminated_artifacts_are_not_production_capable(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "trust_contracts"
    root.mkdir(parents=True)
    unclassified = root / "legacy.json"
    unclassified.write_text('{"value": 1}', encoding="utf-8")

    contaminated = root / "forensics.json"
    contaminated.write_text('{"value": 2}', encoding="utf-8")
    (root / "forensics.json.manifest.json").write_text(
        json.dumps({
            "schema_version": "quantagent.forensics.1",
            "trust_class": "contaminated_holdout_forensics",
            "output_sha256": sha256(contaminated.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )

    artifacts = RuntimeIndexer(quant_ui_settings).scan(force=True)
    legacy_row = next(item for item in artifacts if item["path"].endswith("legacy.json"))
    contaminated_row = next(item for item in artifacts if item["path"].endswith("forensics.json"))

    assert legacy_row["trustClass"] == "unclassified"
    assert legacy_row["validationStatus"] == "unverified"
    assert "production_display" not in legacy_row["capabilities"]
    assert contaminated_row["trustClass"] == "contaminated"
    assert contaminated_row["validationStatus"] == "verified"
    assert "production_display" not in contaminated_row["capabilities"]


def test_hash_mismatch_fails_closed(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "broken_contract"
    root.mkdir(parents=True)
    artifact = root / "result.json"
    artifact.write_text('{"value": 1}', encoding="utf-8")
    (root / "result.json.manifest.json").write_text(
        json.dumps({
            "schema_version": "quantagent.result.1",
            "trust_class": "production_ready",
            "output_sha256": "0" * 64,
        }),
        encoding="utf-8",
    )

    row = next(
        item for item in RuntimeIndexer(quant_ui_settings).scan(force=True)
        if item["path"].endswith("result.json")
    )

    assert row["status"] == "error"
    assert row["validationStatus"] == "invalid"
    assert "production_display" not in row["capabilities"]
    assert row["issues"][0]["code"] == "content_hash_mismatch"


def _write(root, relative: str, text: str = "{}"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_blind_paper_material_and_archives_are_never_indexed(empty_quant_ui_settings) -> None:
    root = empty_quant_ui_settings.runtime_root
    _write(root, "paper/fresh_blind/.unblind_key")
    _write(root, "paper/fresh_blind/order_logs/2026-07-31_S1_weights.json")
    _write(root, "paper/fresh_blind/daily/2026-07-31_sleeve_scores.json")
    _write(root, "archives/audits/round31/report.md")
    _write(root, "paper/forward/state.json")
    assert [item["path"] for item in RuntimeIndexer(empty_quant_ui_settings).scan(force=True)] == [
        "runtime/paper/forward/state.json"]


@pytest.mark.parametrize("relative", [
    "runtime/paper/fresh_blind/.unblind_key",
    "runtime/paper/fresh_blind/encrypted_performance/2026-08-12_S2.bin",
    "runtime/paper/fresh_blind/daily/../encrypted_performance",
])
def test_no_api_path_can_resolve_to_sealed_blind_results(empty_quant_ui_settings, relative: str) -> None:
    with pytest.raises(ValueError, match="sealed"):
        safe_project_path(empty_quant_ui_settings, relative)


def test_a_directory_of_shards_is_one_dataset(empty_quant_ui_settings) -> None:
    root = empty_quant_ui_settings.runtime_root
    count = indexer_module.SHARD_THRESHOLD + 1
    for index in range(count):
        _write(root, f"data/u0/bars/tickflow_raw/sym_{index:06d}_SZ.parquet", "12")
    rows = RuntimeIndexer(empty_quant_ui_settings).scan(force=True)
    assert [(row["path"], row["kind"], row["fileCount"], row["sizeBytes"], row["capabilities"]) for row in rows] == [
        ("runtime/data/u0/bars/tickflow_raw", "dataset", count, 2 * count, ["metadata"])]


def test_previewing_a_shard_directory_explains_itself(empty_quant_ui_settings) -> None:
    for index in range(indexer_module.SHARD_THRESHOLD + 1):
        _write(empty_quant_ui_settings.runtime_root, f"data/u0/bars/raw/sym_{index:06d}.parquet")
    app = create_app(empty_quant_ui_settings)
    rows = request(app, "GET", "/api/system/runtime-index").json()["data"]["items"]
    row = next(item for item in rows if item["fileCount"] > 1)
    preview = request(app, "GET", f"/api/system/runtime-index/{row['id']}/preview").json()
    assert (preview["status"], preview["data"]) == ("unavailable", None)
    assert preview["issues"][0]["code"] == "preview_not_applicable"


def test_each_manifest_is_read_once_per_walk(empty_quant_ui_settings, monkeypatch) -> None:
    root = empty_quant_ui_settings.runtime_root
    _write(root, "reports/run/manifest.json", json.dumps({"schema_version": "x.1", "run_id": "r1"}))
    for index in range(20):
        _write(root, f"reports/run/part{index}/result.json")
    reads: list = []
    original = indexer_module.ManifestLookup._read
    monkeypatch.setattr(indexer_module.ManifestLookup, "_read",
                        staticmethod(lambda path: reads.append(path) or original(path)))
    rows = RuntimeIndexer(empty_quant_ui_settings).scan(force=True)
    assert sum(row["runId"] == "r1" for row in rows) == 20  # the manifest does not describe itself
    assert len(reads) == 1


def test_a_file_name_containing_ic_is_not_a_factor(empty_quant_ui_settings) -> None:
    root = empty_quant_ui_settings.runtime_root
    for relative in ("reports/run/training_metrics.json", "data/u0/bars/tickflow.json", "reports/run/ic_series.json"):
        _write(root, relative)
    kinds = {row["name"]: row["kind"] for row in RuntimeIndexer(empty_quant_ui_settings).scan(force=True)}
    assert kinds == {"training_metrics.json": "report", "tickflow.json": "dataset", "ic_series.json": "factor"}


def test_a_restart_answers_from_the_old_index_while_it_rebuilds(empty_quant_ui_settings, monkeypatch) -> None:
    settings = replace(empty_quant_ui_settings, index_background_refresh=True, index_ttl_seconds=0)
    _write(settings.runtime_root, "reports/run/a.json")
    RuntimeIndexer(settings).scan(force=True)
    _write(settings.runtime_root, "reports/run/b.json")
    restarted = RuntimeIndexer(settings)
    refreshed: list[bool] = []
    monkeypatch.setattr(restarted, "_refresh_in_background", lambda: refreshed.append(True))
    monkeypatch.setattr(restarted, "_rebuild", lambda: pytest.fail("a restart must not block on a walk"))
    assert [row["name"] for row in restarted.scan()] == ["a.json"]
    assert refreshed == [True]
