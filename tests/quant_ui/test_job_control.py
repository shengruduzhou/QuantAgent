"""Pause / resume control plane."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import signal
import subprocess
import time

import httpx
import pytest

from services.quant_api.app import create_app
from services.quant_api.services import jobs as jobs_module
from services.quant_api.services.container import ServiceContainer
from services.quant_api.services.jobs import COMMANDS, JobManager, JobRecord
from services.quant_api.services.process_supervisor import process_is_alive, process_start_ticks


def request(app, method: str, url: str, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


def _wait_for(manager: JobManager, job_id: str, status: str, timeout: float = 12.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = manager.get(job_id)
        if record and record["status"] == status:
            return record
        time.sleep(0.05)
    raise AssertionError(
        f"job {job_id} never reached {status}; last status "
        f"{(manager.get(job_id) or {}).get('status')}"
    )


@pytest.fixture
def long_running_job(quant_ui_settings, monkeypatch):
    """A slow no-op command, so pause/resume is observable."""
    script = quant_ui_settings.project_root / "scripts" / "slow_fixture.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "import sys, time\n"
        "for index in range(400):\n"
        "    print(f'[{index} / 400] working', flush=True)\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(COMMANDS, "slow-fixture", {
        "type": "data", "entrypoint": "scripts/slow_fixture.py",
        "allowed": set(), "path_inputs": set(), "path_outputs": set(),
    })
    container = ServiceContainer.create(quant_ui_settings)
    job = container.jobs.submit("data", "slow-fixture", {})
    _wait_for(container.jobs, job["id"], "running")
    yield container, job["id"]
    # Never leave a suspended child behind: it ignores SIGTERM until it is continued.
    if not container.jobs.get(job["id"])["terminal"]:
        container.jobs.cancel(job["id"])
        _wait_for(container.jobs, job["id"], "cancelled")


# --------------------------------------------------------------------------- #
# Pause / resume                                                              #
# --------------------------------------------------------------------------- #


def test_pause_suspends_a_running_job(long_running_job) -> None:
    container, job_id = long_running_job
    paused = container.jobs.pause(job_id)
    assert paused["status"] == "paused"
    assert "memory retained" in paused["message"]


def test_a_paused_job_stops_making_progress(long_running_job) -> None:
    container, job_id = long_running_job
    container.jobs.pause(job_id)
    first = container.jobs.get(job_id)["progress"]
    time.sleep(0.6)
    second = container.jobs.get(job_id)["progress"]
    assert first == second, "a paused process must not advance"


def test_resume_continues_the_same_process(long_running_job) -> None:
    container, job_id = long_running_job
    container.jobs.pause(job_id)
    before = container.jobs.get(job_id)["progress"]
    resumed = container.jobs.resume(job_id)
    assert resumed["status"] == "running"
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if (container.jobs.get(job_id)["progress"] or 0) > (before or 0):
            break
        time.sleep(0.05)
    else:  # pragma: no cover
        raise AssertionError("resumed job never advanced")


def test_pausing_a_job_twice_is_rejected(long_running_job) -> None:
    container, job_id = long_running_job
    container.jobs.pause(job_id)
    with pytest.raises(ValueError, match="only a running job"):
        container.jobs.pause(job_id)


def test_resuming_a_job_that_is_not_paused_is_rejected(long_running_job) -> None:
    container, job_id = long_running_job
    with pytest.raises(ValueError, match="only a paused job"):
        container.jobs.resume(job_id)


def test_cancelling_a_paused_job_actually_terminates_it(long_running_job) -> None:
    """SIGTERM alone never reaches a suspended process; cancel must SIGCONT first.

    Without the continue, the process stays stopped indefinitely and the log
    reader blocks on its stdout pipe — the job never reaches a terminal state.
    """
    container, job_id = long_running_job
    container.jobs.pause(job_id)
    container.jobs.cancel(job_id)
    record = _wait_for(container.jobs, job_id, "cancelled", timeout=10.0)
    assert record["status"] == "cancelled"


def test_a_job_lasts_as_long_as_its_command(long_running_job) -> None:
    """Killing only the supervisor once showed the job as failed while it went on writing."""
    container, job_id = long_running_job
    deadline = time.monotonic() + 5
    while container.jobs._jobs[job_id].workerStartTicks is None and time.monotonic() < deadline:
        time.sleep(0.05)
    os.kill(container.jobs._jobs[job_id].pid, signal.SIGKILL)

    deadline = time.monotonic() + 5
    while not container.jobs.get(job_id)["adopted"] and time.monotonic() < deadline:
        time.sleep(0.05)
    job = container.jobs.get(job_id)
    assert (job["status"], job["adopted"], job["message"]) == ("running", True, jobs_module.ORPHAN_MESSAGE)
    with pytest.raises(ValueError):
        container.jobs.retry(job_id)

    # The end of the command is the end of the job. Its exit code nobody saw.
    os.kill(container.jobs._jobs[job_id].workerPid, signal.SIGKILL)
    ended = _wait_for(container.jobs, job_id, "failed")
    assert (ended["exitCode"], ended["exitStatusObserved"], ended["failure"]["code"]) == (None, False, "exit_status_unknown")


# --------------------------------------------------------------------------- #
# A number is not a process: it is given to another one, above all after a     #
# reboot. The victim could be the nightly data job.                           #
# --------------------------------------------------------------------------- #


@pytest.fixture
def stranger():
    """A process that has nothing to do with any job."""
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    yield process
    process.kill()
    process.wait()


def _reaches(pid: int, state: str) -> bool:
    """Whether a process gets into this state, T for suspended and S for waiting."""
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == state:
            return True
        time.sleep(0.02)
    return False


def _record(status: str, process: subprocess.Popen, *, ticks_off: int) -> JobRecord:
    ticks = process_start_ticks(process.pid) + ticks_off
    return JobRecord(
        id="job_old", type="data", status=status, commandId="record-tickflow-quotes", createdAt="2026-01-01T00:00:00+00:00",
        pid=process.pid, processStartTicks=ticks, workerPid=process.pid, workerStartTicks=ticks,
    )


def test_deleting_an_old_job_signals_nobody(quant_ui_settings, stranger) -> None:
    manager = JobManager(quant_ui_settings)
    # Even with the right start time: the job is over, so there is nothing to stop.
    for ticks_off in (1, 0):
        manager._jobs["job_old"] = _record("failed", stranger, ticks_off=ticks_off)
        manager.purge("job_old")
    time.sleep(0.2)
    assert stranger.poll() is None


@pytest.mark.parametrize(("action", "status"), [("cancel", "running"), ("cancel", "paused"), ("pause", "running"), ("resume", "paused")])
def test_a_signal_reaches_only_the_jobs_own_process(quant_ui_settings, stranger, action, status) -> None:
    manager = JobManager(quant_ui_settings)
    manager._jobs["job_old"] = _record(status, stranger, ticks_off=1)

    with pytest.raises(ValueError, match="已经结束"):
        getattr(manager, action)("job_old")

    time.sleep(0.2)
    assert stranger.poll() is None and _reaches(stranger.pid, "S")
    # Whatever the job left behind decides how it ended, not the late click.
    assert manager.get("job_old")["status"] == status
    assert "job_old" not in manager._cancel_requested


def test_a_process_that_only_waits_to_be_collected_has_ended() -> None:
    process = subprocess.Popen(["true"])
    ticks = process_start_ticks(process.pid)
    assert _reaches(process.pid, "Z")
    assert process_is_alive(process.pid, ticks) is False
    process.wait()


def test_pausing_works_through_the_half_that_is_left(quant_ui_settings, stranger) -> None:
    """The supervisor can die while the training it started goes on."""
    manager = JobManager(quant_ui_settings)
    record = _record("running", stranger, ticks_off=0)
    record.pid, record.processStartTicks = stranger.pid, 1
    manager._jobs["job_old"] = record

    assert manager.pause("job_old")["status"] == "paused"
    assert _reaches(stranger.pid, "T")
    assert manager.resume("job_old")["status"] == "running"
    assert _reaches(stranger.pid, "S")


def test_a_job_cancelled_while_it_is_being_prepared_never_starts(quant_ui_settings, monkeypatch) -> None:
    manager = JobManager(quant_ui_settings)
    started = []
    monkeypatch.setattr(jobs_module.subprocess, "Popen", lambda *args, **kwargs: started.append(args))
    manager._jobs["job_new"] = JobRecord(
        id="job_new", type="data", status="queued", commandId="record-tickflow-quotes", createdAt="2026-01-01T00:00:00+00:00")
    prepare = jobs_module.command_line

    def cancelled_meanwhile(*args):
        manager.cancel("job_new")
        return prepare(*args)

    monkeypatch.setattr(jobs_module, "command_line", cancelled_meanwhile)
    spec = COMMANDS["record-tickflow-quotes"]
    manager._run("job_new", "record-tickflow-quotes", {"symbols": "000001.SZ"}, spec, quant_ui_settings.jobs_root / "job_new.log")

    assert started == []
    assert manager.get("job_new")["status"] == "cancelled"


def test_pause_and_resume_are_reachable_over_http(quant_ui_settings) -> None:
    app = create_app(quant_ui_settings)
    assert request(app, "POST", "/api/jobs/does-not-exist/pause").status_code == 404
    assert request(app, "POST", "/api/jobs/does-not-exist/resume").status_code == 404


def test_pausing_an_unknown_job_raises_key_error(quant_ui_settings) -> None:
    container = ServiceContainer.create(quant_ui_settings)
    with pytest.raises(KeyError):
        container.jobs.pause("job_missing")
