from __future__ import annotations

import pytest

from services.quant_api.services.jobs import JobManager, JobRecord


def test_job_stream_reads_log_incrementally_and_finishes(quant_ui_settings) -> None:
    manager = JobManager(quant_ui_settings)
    job_id = "job_fixture"
    manager._jobs[job_id] = JobRecord(
        id=job_id,
        type="strategy-pipeline",
        status="succeeded",
        commandId="run-full-real-training-v7",
        createdAt="2026-01-01T00:00:00+00:00",
        startedAt="2026-01-01T00:00:01+00:00",
        finishedAt="2026-01-01T00:00:02+00:00",
    )
    log_path = quant_ui_settings.jobs_root / f"{job_id}.log"
    log_path.write_text("epoch 1\ncompleted", encoding="utf-8")

    events = list(manager.stream(job_id))

    assert any('"line": "epoch 1"' in event for event in events)
    assert any('"line": "completed"' in event for event in events)
    assert events[-1].startswith("event: status")


def test_purge_removes_trace_and_only_owned_runtime_outputs(quant_ui_settings) -> None:
    manager = JobManager(quant_ui_settings)
    owned = quant_ui_settings.runtime_root / "reports" / "owned_run"
    shared = quant_ui_settings.runtime_root / "data" / "shared.parquet"
    owned.mkdir(parents=True)
    (owned / "result.json").write_text("{}", encoding="utf-8")
    shared.parent.mkdir(parents=True, exist_ok=True)
    shared.write_text("shared", encoding="utf-8")
    job_id = "job_purge_fixture"
    manager._jobs[job_id] = JobRecord(
        id=job_id,
        type="strategy-pipeline",
        status="failed",
        commandId="run-full-real-training-v7",
        createdAt="2026-01-01T00:00:00+00:00",
        outputPaths=["runtime/reports/owned_run", "runtime/data/shared.parquet"],
        ownedOutputPaths=["runtime/reports/owned_run"],
    )
    log_path = quant_ui_settings.jobs_root / f"{job_id}.log"
    log_path.write_text("failed", encoding="utf-8")

    result = manager.purge(job_id, delete_outputs=True)

    assert result["status"] == "purged"
    assert not owned.exists()
    assert shared.read_text(encoding="utf-8") == "shared"
    assert not log_path.exists()
    assert manager.get(job_id) is None


LIVE_PANEL = "runtime/data/v7/silver/market_panel/market_panel.parquet"


@pytest.fixture
def manager(quant_ui_settings, monkeypatch) -> JobManager:
    """Accepts and registers jobs; starts no process."""
    monkeypatch.setattr(JobManager, "_run", lambda *_args: None)
    return JobManager(quant_ui_settings)


def _export(output: str) -> dict[str, str]:
    return {"operation": "export", "source": LIVE_PANEL, "output": output}


@pytest.mark.parametrize(("command", "parameters"), [
    ("data-manager-transfer", _export(LIVE_PANEL)),
    ("fetch-tickflow-daily", {
        "symbols": "000001.SZ", "start_date": "2026-01-01", "end_date": "2026-01-31",
        "output": LIVE_PANEL, "allow_network": True,
    }),
    # Replaces the live panel's manifest below this directory.
    ("build-akshare-market-panel-v7", {
        "symbols": "000001.SZ", "start_date": "2026-01-01", "end_date": "2026-01-31",
        "output_root": "runtime/data/v7", "output": "runtime/exports/bars.parquet", "allow_network": True,
    }),
])
def test_a_job_never_writes_over_what_is_already_there(manager, quant_ui_settings, command, parameters) -> None:
    panel = quant_ui_settings.runtime_root.parent / LIVE_PANEL
    before = panel.read_bytes()

    for action in (manager.validate, manager.submit):
        with pytest.raises(ValueError, match="已经有内容"):
            action("data", command, parameters)

    assert manager.list() == []
    assert panel.read_bytes() == before


def test_two_jobs_never_write_to_the_same_place(manager) -> None:
    first = manager.submit("data", "data-manager-transfer", _export("runtime/exports/slice.parquet"))

    with pytest.raises(ValueError, match=f"任务 {first['id']} 正在写"):
        manager.submit("data", "data-manager-transfer", _export("runtime/exports/slice.parquet"))
    assert len(manager.list()) == 1


def test_a_retry_returns_only_to_an_output_its_own_run_created(manager, quant_ui_settings) -> None:
    first = manager.submit("data", "data-manager-transfer", _export("runtime/exports/slice.parquet"))
    manager._update(first["id"], status="failed")
    output = quant_ui_settings.runtime_root / "exports" / "slice.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("half written", encoding="utf-8")

    with pytest.raises(ValueError, match="已经有内容"):
        manager.submit("data", "data-manager-transfer", _export("runtime/exports/slice.parquet"))
    second = manager.retry(first["id"])
    assert second["attempt"] == 2
    manager._update(second["id"], status="failed")
    assert manager.retry(second["id"])["attempt"] == 3

    # A record from before this rule, whose output was somebody else's.
    manager._jobs["job_old"] = JobRecord(
        id="job_old", type="data", status="failed", commandId="data-manager-transfer",
        createdAt="2026-01-01T00:00:00+00:00", parameters=_export(LIVE_PANEL), outputPaths=[LIVE_PANEL],
    )
    with pytest.raises(ValueError, match="已经有内容"):
        manager.retry("job_old")
