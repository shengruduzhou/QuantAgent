from __future__ import annotations

import re

import pytest

from services.quant_api.app import create_app
from services.quant_api.services import jobs as jobs_module
from services.quant_api.services.jobs import COMMANDS, JobManager, JobRecord
from tests.quant_ui.test_api import request


def _app(settings, manager: JobManager):
    app = create_app(settings)
    app.state.services.jobs = manager
    return app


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
    log_path.write_text("第 1 轮\ncompleted", encoding="utf-8")

    first, second, status = manager.stream(job_id)

    assert '"line": "第 1 轮"' in first
    assert '"line": "completed"' in second
    assert status == 'event: status\ndata: {"status": "succeeded"}\n\n'  # the job itself comes from /api/jobs, in the reader's language
    # A browser that lost the connection sends back the last id it saw.
    (seen,) = re.findall(r"^id: (\d+)$", first, re.MULTILINE)
    for header, expected in ((seen, [second, status]), (None, [first, second, status]), ("-1", [first, second, status])):
        headers = {"Last-Event-ID": header} if header else {}
        answer = request(_app(quant_ui_settings, manager), "GET", f"/api/jobs/{job_id}/stream", headers=headers)
        assert answer.text == "".join(expected)


def test_a_line_is_streamed_once_it_is_complete(quant_ui_settings, monkeypatch) -> None:
    manager = JobManager(quant_ui_settings)
    manager._jobs["job_live"] = JobRecord(
        id="job_live", type="data", status="running", commandId="record-tickflow-quotes", createdAt="2026-01-01T00:00:00+00:00")
    log = quant_ui_settings.jobs_root / "job_live.log"
    whole = "下载完成\n".encode()
    log.write_bytes(b"start\n" + whole[:4])  # the second character is cut in half
    monkeypatch.setattr(jobs_module.time, "sleep", lambda _seconds: log.write_bytes(b"start\n" + whole))

    events = manager.stream("job_live")

    assert ['"line": "start"' in next(events), next(events).startswith("event: status"), '"line": "下载完成"' in next(events)] == [True] * 3


LIVE_PANEL = "runtime/data/v7/silver/market_panel/market_panel.parquet"
SLICE = "runtime/exports/today/slice.parquet"


@pytest.fixture
def manager(quant_ui_settings, monkeypatch) -> JobManager:
    """Accepts and registers jobs; starts no process."""
    monkeypatch.setattr(JobManager, "_run", lambda *_args: None)
    return JobManager(quant_ui_settings)


def _export(output: str) -> dict[str, str]:
    return {"operation": "export", "source": LIVE_PANEL, "output": output}


def _submit(manager: JobManager, output: str) -> str:
    return manager.submit("data", "data-manager-transfer", _export(output))["id"]


def _write(manager: JobManager, path: str, text: str):
    target = manager.settings.project_root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def _end(manager: JobManager, job_id: str, *, exit_code: int = 1) -> None:
    """The job's process is gone; what it wrote is on disk by now."""
    record = manager._jobs[job_id]
    manager._finalize(
        job_id, exit_code=exit_code, exit_observed=True, cancelled=False,
        log_path=manager.settings.jobs_root / f"{job_id}.log", spec=COMMANDS[record.commandId], parameters=record.parameters,
    )


@pytest.mark.parametrize("command", [command for command, spec in COMMANDS.items() if spec["path_outputs"]])
def test_a_result_goes_only_where_its_command_files_results(manager, command) -> None:
    spec = COMMANDS[command]
    for place in (
        "runtime", "runtime/data/gold/full_universe_r31", "runtime/data/v7/new", "runtime/paper/fresh_blind/daily/new",
        "runtime/strategies/alpha-one", "configs/new", "runtime/exports/../data/gold/new",
        *(f"runtime/{home}" for home in spec["output_homes"]),
    ):
        for key in spec["path_outputs"]:
            with pytest.raises(ValueError, match="只能放在"):
                manager._normalize_parameters(spec, {key: place})


@pytest.mark.parametrize("there", [SLICE, f"{SLICE}.manifest.json", f"{SLICE}/part.parquet", "runtime/exports/today"])
def test_a_job_never_writes_over_what_is_already_there(manager, there) -> None:
    file = _write(manager, there, "somebody else's")

    for action in (manager.validate, manager.submit):
        with pytest.raises(ValueError, match="已经有内容"):
            action("data", "data-manager-transfer", _export(SLICE))

    assert manager.list() == []
    assert file.read_text(encoding="utf-8") == "somebody else's"


@pytest.mark.parametrize("other", [SLICE, f"{SLICE}/part.parquet", "runtime/exports/today"])
def test_no_two_jobs_share_a_place(manager, other) -> None:
    """Deleting the outer output would have taken the inner one with it."""
    first = _submit(manager, SLICE)

    with pytest.raises(ValueError, match=f"任务 {first} 正在写"):
        _submit(manager, other)
    _end(manager, first)
    with pytest.raises(ValueError, match=first):
        _submit(manager, other)
    assert [job["id"] for job in manager.list()] == [first]


def test_a_retry_replaces_only_what_its_job_left(manager) -> None:
    first = _submit(manager, SLICE)
    file = _write(manager, SLICE, "half written")
    _end(manager, first)
    second = manager.retry(first)
    assert (second["attempt"], second["retryOf"]) == (2, first)

    _end(manager, second["id"])
    # The place now belongs to the second attempt.
    with pytest.raises(ValueError, match=second["id"]):
        manager.retry(first)
    file.write_text("put there by hand", encoding="utf-8")
    with pytest.raises(ValueError, match="不一样"):
        manager.retry(second["id"])
    assert file.read_text(encoding="utf-8") == "put there by hand"
    file.unlink()
    assert manager.retry(second["id"])["attempt"] == 3


def test_a_place_nobody_saw_the_job_leave_is_not_written_again(manager) -> None:
    """Records from before this rule, and jobs that ended while the API was down."""
    old = JobRecord(id="job_old", type="data", status="failed", commandId="data-manager-transfer",
                    createdAt="2026-01-01T00:00:00+00:00", parameters=_export(SLICE), outputPaths=[SLICE])
    manager._jobs[old.id] = old
    assert manager.get("job_old")["canRetry"] is True
    file = _write(manager, SLICE, "whose?")

    assert manager.get("job_old")["canRetry"] is False
    with pytest.raises(ValueError, match="不一样"):
        manager.retry("job_old")
    with pytest.raises(ValueError, match="不一样"):
        manager.purge("job_old", delete_outputs=True)
    assert file.exists() and manager.get("job_old")
    manager.purge("job_old")
    assert file.exists() and manager.get("job_old") is None


def test_deleting_an_earlier_attempt_leaves_the_later_ones_result(manager) -> None:
    first = _submit(manager, SLICE)
    file = _write(manager, SLICE, "half written")
    _end(manager, first)
    second = manager.retry(first)["id"]
    file.write_text("result", encoding="utf-8")
    manifest = _write(manager, f"{SLICE}.manifest.json", "{}")
    _end(manager, second, exit_code=0)

    with pytest.raises(ValueError, match=second):
        manager.purge(first, delete_outputs=True)
    assert file.read_text(encoding="utf-8") == "result" and manager.get(first)
    manager.purge(first)

    log = _write(manager, f"runtime/jobs/quant_ui/{second}.log", "done")
    result = manager.purge(second, delete_outputs=True)
    assert sorted(result["removedOutputs"]) == sorted([SLICE, f"{SLICE}.manifest.json"])
    assert not file.exists() and not manifest.exists() and not log.exists()
    assert manager.list() == []


def test_deleting_takes_everything_or_nothing(manager) -> None:
    job = _submit(manager, SLICE)
    file, manifest = _write(manager, SLICE, "result"), _write(manager, f"{SLICE}.manifest.json", "{}")
    _end(manager, job, exit_code=0)
    file.write_text("changed since", encoding="utf-8")

    with pytest.raises(ValueError, match="不一样"):
        manager.purge(job, delete_outputs=True)
    assert file.exists() and manifest.exists() and manager.get(job)


@pytest.mark.parametrize("status", ["queued", "starting", "running", "paused", "cancelling"])
def test_a_job_that_has_not_ended_cannot_be_deleted(manager, status) -> None:
    job = _submit(manager, SLICE)
    file = _write(manager, SLICE, "half written")
    manager._update(job, status=status)

    with pytest.raises(ValueError, match="先停止"):
        manager.purge(job, delete_outputs=True)
    assert file.exists() and manager.get(job)


def test_an_old_failure_speaks_the_words_of_todays_rules(manager) -> None:
    """A job of August kept its title of that day, for which the English pages have no words any more."""
    def shown(code: str, log: list[str]) -> str:
        manager._jobs["job_old"] = JobRecord(
            id="job_old", type="strategy-pipeline", status="failed", commandId="run-full-real-training-v7", createdAt="2026-08-01T00:00:00+00:00",
            failure={"code": code, "title": "旧的说法", "remediation": "旧的说法", "logTail": log, "exitCode": 1})
        return manager.get("job_old")["failure"]["title"]

    lost_module = ["ModuleNotFoundError: No module named 'lightgbm'"]
    assert [shown(code, lost_module) for code in ("dependency_missing", "unclassified")] == ["缺少一个 Python 模块"] * 2
    assert shown("dependency_missing", []) == "旧的说法", "a cause known then is not lost with its log"


def test_recorded_quotes_are_shared_and_outlive_their_job(manager) -> None:
    job = manager.submit("data", "record-tickflow-quotes", {"symbols": "000001.SZ", "allow_network": True})["id"]
    snapshot = _write(manager, "runtime/data/v7/silver/tick_snapshots/2026-12-24/093000.parquet", "quotes")
    _end(manager, job)

    assert manager.purge(job, delete_outputs=True)["removedOutputs"] == []
    assert snapshot.exists()
