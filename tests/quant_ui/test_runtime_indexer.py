from __future__ import annotations

from dataclasses import replace
import json
from hashlib import sha256
import threading
import time

import pytest

from services.quant_api.app import create_app
from services.quant_api.config import safe_project_path
from services.quant_api.runtime_indexer import RuntimeIndexer
from services.quant_api.runtime_indexer import indexer as indexer_module
from tests.quant_ui.test_api import request


def test_runtime_indexer_classifies_and_excludes_internal_cache(quant_ui_settings) -> None:
    indexer = RuntimeIndexer(quant_ui_settings)
    artifacts = indexer.scan(force=True)

    assert artifacts
    assert any(item["kind"] == "backtest" and item["name"] == "metrics.json" for item in artifacts)
    assert any(item["kind"] == "model" and item["name"] == "ft_transformer.pt" for item in artifacts)
    assert all("runtime/cache/quant_ui" not in item["path"] for item in artifacts)
    assert all("/feature_cache/" not in item["path"] for item in artifacts)
    assert all(item["path"].startswith("runtime/") for item in artifacts)

    metrics = next(item for item in artifacts if item["name"] == "metrics.json")
    assert (metrics["trustClass"], metrics["validationStatus"], metrics["issues"]) == ("production_ready", "verified", [])
    assert metrics["manifestPath"].endswith("metrics.json.manifest.json")
    assert metrics["producer"] == "run-strict-a-share-backtest-v8"
    assert metrics["upstreamPaths"] == ["runtime/reports/v8/deep/fixture_run/short_5d/backtest/nav.csv"]
    assert metrics["rows"] == 1
    assert metrics["dateStart"] == "2026-01-02"
    assert metrics["dateEnd"] == "2026-01-05"

    second = indexer.scan()
    assert [item["id"] for item in second] == [item["id"] for item in artifacts]


def test_every_index_filter_narrows_the_list(quant_ui_settings) -> None:
    indexer = RuntimeIndexer(quant_ui_settings)
    everything = indexer.scan(force=True)
    by_run = indexer.filter(run_id="fixture_run", horizon="short_5d")

    assert by_run and all((item["runId"], item["horizon"]) == ("fixture_run", "short_5d") for item in by_run)
    assert 0 < len(indexer.filter(kind="model")) < len(everything)
    assert [item["name"] for item in indexer.filter(query="FT_TRANSFORMER.PT")] == ["ft_transformer.pt"]
    newest = everything[0]["modifiedAt"]
    assert all(item["modifiedAt"] == newest for item in indexer.filter(modified_after=newest))
    assert indexer.filter(modified_after="2999-01-01") == []


def test_empty_runtime_indexer(empty_quant_ui_settings) -> None:
    indexer = RuntimeIndexer(empty_quant_ui_settings)
    assert indexer.scan(force=True) == []


def test_a_directory_manifest_does_not_lend_its_row_count_to_every_file(quant_ui_settings) -> None:
    root = quant_ui_settings.runtime_root / "reports" / "dataset"
    root.mkdir(parents=True)
    for name in ("dataset.parquet", "certificate.json"):
        (root / name).write_text("{}", encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({
        "rebuild_command": "python scripts/build_gold.py --output /srv/x", "row_count": 10_561_245, "start_date": "2016-01-04", "end_date": "2026-07-23",
        "output": "dataset.parquet", "sha256": sha256(b"{}").hexdigest(),
    }), encoding="utf-8")

    rows = {item["name"]: item for item in RuntimeIndexer(quant_ui_settings).scan(force=True) if "/reports/dataset/" in item["path"]}

    assert (rows["dataset.parquet"]["rows"], rows["dataset.parquet"]["dateEnd"]) == (10_561_245, "2026-07-23")
    assert rows["dataset.parquet"]["validationStatus"] == "verified"
    assert (rows["certificate.json"]["rows"], rows["certificate.json"]["dateEnd"]) == (None, None)
    assert rows["certificate.json"]["validationStatus"] == "unverified"
    assert rows["certificate.json"]["producer"] == "scripts/build_gold.py"  # it wrote the whole directory


def test_a_contaminated_file_stays_marked_whatever_its_hash_says(quant_ui_settings) -> None:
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

    assert (legacy_row["trustClass"], legacy_row["validationStatus"]) == ("unclassified", "unverified")
    assert (contaminated_row["trustClass"], contaminated_row["validationStatus"]) == ("contaminated", "verified")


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

    assert (row["trustClass"], row["validationStatus"]) == ("unclassified", "invalid")
    assert [issue["code"] for issue in row["issues"]] == ["content_hash_mismatch", "production_trust_unverified"]


def test_working_files_of_running_processes_are_not_listed(empty_quant_ui_settings) -> None:
    for name in ("filings.sqlite", "filings.sqlite-shm", "filings.sqlite-wal", "writer.lock"):
        _write(empty_quant_ui_settings.runtime_root, f"data/{name}")

    assert [item["name"] for item in RuntimeIndexer(empty_quant_ui_settings).scan(force=True)] == ["filings.sqlite"]


def test_the_file_list_and_the_counts_made_from_it_say_when_a_newer_one_is_being_built(empty_quant_ui_settings, monkeypatch) -> None:
    settings = replace(empty_quant_ui_settings, index_background_refresh=True)
    _write(settings.runtime_root, "reports/old.json")
    app = create_app(settings)
    indexer = app.state.services.indexer
    walk, walk_may_end = indexer._walk, threading.Event()
    before = request(app, "GET", "/api/system/runtime-index").json()["data"]

    monkeypatch.setattr(indexer, "_walk", lambda: walk_may_end.wait(5) and walk())
    _write(settings.runtime_root, "reports/new.json")
    indexer.invalidate()
    during = request(app, "GET", "/api/system/runtime-index").json()["data"]
    # The start page counts the backtests: a count from the old list is not the last word.
    assert request(app, "GET", "/api/backtests").json()["provenance"] == {"indexedAt": before["indexedAt"], "refreshing": True, "refreshFailed": False}
    walk_may_end.set()
    _until_quiet(indexer)
    after = request(app, "GET", "/api/system/runtime-index").json()["data"]

    assert [(page["refreshing"], page["total"]) for page in (before, during, after)] == [(False, 1), (True, 1), (False, 2)]
    assert request(app, "GET", "/api/backtests").json()["provenance"] == {"indexedAt": after["indexedAt"], "refreshing": False, "refreshFailed": False}
    assert before["indexedAt"] == during["indexedAt"] < after["indexedAt"]  # the list that is served says from when it is


def test_after_a_failed_walk_the_old_list_says_so_and_from_when_it_is(empty_quant_ui_settings, monkeypatch) -> None:
    """It answered as if nothing had happened: the start page showed the old counts as final."""
    settings = replace(empty_quant_ui_settings, index_background_refresh=True)
    _write(settings.runtime_root, "reports/old.json")
    app = create_app(settings)
    indexer = app.state.services.indexer
    ask = lambda: (request(app, "GET", "/api/system/runtime-index").json()["data"], request(app, "GET", "/api/backtests").json()["provenance"])
    made = ask()[0]["indexedAt"]

    def broken():
        raise OSError("the disk does not answer")

    with monkeypatch.context() as patched:
        patched.setattr(indexer, "_walk", broken)
        indexer.invalidate()  # a job ended
        _until_quiet(indexer)
        files, backtests = ask()
    assert backtests == {"indexedAt": made, "refreshing": False, "refreshFailed": True}
    assert {key: files[key] for key in backtests} == backtests and files["total"] == 1
    indexer.scan(force=True)
    assert ask()[1]["refreshFailed"] is False


def test_an_index_that_cannot_be_saved_is_no_failed_walk(empty_quant_ui_settings, monkeypatch, caplog) -> None:
    settings = replace(empty_quant_ui_settings, index_background_refresh=True)
    _write(settings.runtime_root, "reports/old.json")
    indexer = RuntimeIndexer(settings)
    indexer.scan()
    _write(settings.runtime_root, "reports/new.json")
    settings.cache_root.joinpath("runtime_index.tmp").mkdir()  # the place where it is written first
    indexer.invalidate()
    _until_quiet(indexer)
    made, state = indexer.read(indexer.scan)
    assert (len(made), state["refreshing"], state["refreshFailed"]) == (2, False, False)
    assert "could not be saved" in caplog.text


def _until_quiet(indexer: RuntimeIndexer) -> None:
    deadline = time.monotonic() + 5
    while indexer.refreshing and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not indexer.refreshing


def test_a_list_from_an_index_that_was_replaced_while_it_was_made_is_not_the_last_word(empty_quant_ui_settings, monkeypatch) -> None:
    """The flag was read after the list: a walk that ended in between left an old list marked as final."""
    settings = replace(empty_quant_ui_settings, index_background_refresh=True)
    _write(settings.runtime_root, "reports/old.json")
    app = create_app(settings)
    indexer, backtests = app.state.services.indexer, app.state.services.backtests
    indexer.scan()

    def replaced_after(make):
        def made(**asked):
            found = make(**asked)
            _write(settings.runtime_root, "reports/new.json")
            indexer.scan(force=True)
            return found
        return made

    with monkeypatch.context() as patched:
        patched.setattr(indexer, "filter", replaced_after(indexer.filter))
        old = request(app, "GET", "/api/system/runtime-index").json()["data"]
    with monkeypatch.context() as patched:
        patched.setattr(backtests, "list", replaced_after(backtests.list))
        assert request(app, "GET", "/api/backtests").json()["provenance"]["refreshing"] is True
    new = request(app, "GET", "/api/system/runtime-index").json()["data"]
    assert [(page["refreshing"], page["total"]) for page in (old, new)] == [(True, 1), (False, 2)]
    assert old["indexedAt"] < new["indexedAt"]  # each list names the index it was made from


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
    _write(root, "data/u0/second_source/unpacked/features/sh600000/close.day.bin")  # thousands of folders of a vendor's store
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
    assert [(row["path"], row["kind"], row["fileCount"], row["sizeBytes"]) for row in rows] == [
        ("runtime/data/u0/bars/tickflow_raw", "dataset", count, 2 * count)]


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
