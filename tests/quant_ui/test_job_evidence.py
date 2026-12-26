"""What a job may be asked to do, and what counts as proof that it did it."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from services.quant_api.services.connections import ConnectionManager
from services.quant_api.services.jobs import (
    COMMANDS,
    JobManager,
    JobRecord,
    _missing_output_evidence,
    _now,
    _output_evidence_snapshot,
    _parse_event_line,
    _unchanged_output_evidence,
    command_line,
)

EXPORT = {"operation": "export", "source": "runtime/data/v7/silver/market_panel/market_panel.parquet"}


def test_no_command_takes_a_free_form_shell_field() -> None:
    forbidden = {"shell", "command", "cmd", "exec", "script", "eval", "bash", "sh"}
    assert {command for command, spec in COMMANDS.items() if set(spec["allowed"]) & forbidden} == set()


@pytest.mark.parametrize("command", [key for key, spec in COMMANDS.items() if "allow_network" in spec.get("required", ())])
def test_a_job_that_goes_online_needs_an_explicit_yes(quant_ui_settings, command) -> None:
    parameters = {"symbols": "000001.SZ", "start_date": "2026-01-01", "end_date": "2026-01-31",
                  "output_root": "runtime/data/imported/web", "output": "runtime/data/imported/web/bars.parquet"}
    parameters = {key: value for key, value in parameters.items() if key in COMMANDS[command]["allowed"]}
    manager = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="allow_network must be explicitly confirmed"):
        manager.validate("data", command, {**parameters, "allow_network": False})
    assert manager.validate("data", command, {**parameters, "allow_network": True})["valid"]


def test_the_backfill_refuses_without_allow_network() -> None:
    """The script itself refuses (exit 2) before any vendor call."""
    repo = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, str(repo / "scripts/u0_full_universe_backfill.py"), "fetch"],
                          capture_output=True, text=True, cwd=repo, timeout=60)
    assert proc.returncode == 2
    assert "allow-network" in (proc.stdout + proc.stderr) or "refusing" in (proc.stdout + proc.stderr)


def test_a_parameter_or_job_type_that_is_not_the_commands_own_is_refused(quant_ui_settings) -> None:
    manager = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="unsupported parameters"):
        manager.validate("data", "data-manager-transfer", {**EXPORT, "output": "runtime/exports/x.parquet", "shell": "rm -rf /"})
    for job_type, command in (("data", "run-full-real-training-v7"), ("fusion-search", "data-manager-transfer")):
        with pytest.raises(ValueError, match="not allowed"):
            manager.validate(job_type, command, {})


PANEL = EXPORT["source"]


@pytest.mark.parametrize(("job_type", "command", "parameters"), [
    ("fusion-search", "search-factor-fusion", {
        "factor_panel_path": PANEL, "forward_returns_path": PANEL, "output_dir": "runtime/reports/fusion/new",
        "factor_names": True, "forward_column": ["--output-dir=runtime/data/gold/full_universe"]}),
    ("factor-discovery", "synthesize-factors-v7", {
        "market_panel_path": PANEL, "output_dir": "runtime/reports/factor_discovery/new",
        "label_column": True, "rounds": ["--memory-path=runtime/state/trial_ledger.jsonl"]}),
    ("data", "build-akshare-market-panel-v7", {
        "symbols": "600519.SH", "output_root": "runtime/data/imported/new", "output": "runtime/data/imported/new/bars.parquet",
        "allow_network": True, "start_date": True, "end_date": [f"--output={PANEL}"]}),
])
def test_a_request_cannot_smuggle_in_an_option(quant_ui_settings, job_type, command, parameters) -> None:
    """``true`` left the option's name bare; the command took the next name as its value, and then this one as an option."""
    manager = JobManager(quant_ui_settings)
    with pytest.raises(ValueError):
        manager.validate(job_type, command, parameters)


HOSTILE = [True, ["--output=/x"], [True], [["a"]], {"a": 1}, "--output=/x", "a\nb"]


@pytest.mark.parametrize("command", COMMANDS)
def test_a_parameter_takes_only_its_own_kind_of_value(quant_ui_settings, command) -> None:
    manager, spec = JobManager(quant_ui_settings), COMMANDS[command]
    for key in spec["allowed"]:
        for value in ["true", 1, [True]] if key in spec["flags"] else HOSTILE:
            with pytest.raises(ValueError):
                manager._normalize_parameters(spec, {key: value})


@pytest.mark.parametrize("command", COMMANDS)
def test_no_value_can_become_an_option(quant_ui_settings, command) -> None:
    """The last word if a value slips through: each option and its value are one word of the command line."""
    spec = COMMANDS[command]
    values = spec["allowed"] - spec["flags"]
    argv = command_line(quant_ui_settings.project_root, command, spec, dict.fromkeys(values, ["--output=/x", "--output"]))
    words = argv[2:] if "entrypoint" in spec else argv[4:]
    assert len(words) == len(values)
    assert all(word.partition("=")[2] == "--output=/x,--output" for word in words)


#: Settings, secrets, the blind-paper window and the archive, where past audits keep copies of its scores.
CLOSED = (
    ".env", "configs/settings.json", "runtime/.env",
    "runtime/paper/fresh_blind/daily/composite_forward.parquet",
    "runtime/data/../paper/fresh_blind/daily/composite_forward.parquet",
    "runtime/linked.parquet",
    "runtime/archives/audits/old/composite_forward.parquet",
    # A folder is read with everything below it.
    "runtime", "runtime/paper",
)


def test_a_name_the_file_system_cannot_hold_is_refused_with_a_reason(quant_ui_settings) -> None:
    (quant_ui_settings.runtime_root / "bars.csv").write_text("symbol,trade_date\n", encoding="utf-8")
    parameters = {"operation": "export", "source": "runtime/bars.csv", "output": f"runtime/exports/{'行' * 100}.parquet"}
    refused = JobManager(quant_ui_settings)
    with pytest.raises(ValueError, match="名字太长"):
        refused.validate("data", "data-manager-transfer", parameters)
    deep = "/".join(["行" * 60] * 30)                                      # every name is short enough, the whole is not
    with pytest.raises(ValueError, match="名字太长"):
        refused.validate("data", "data-manager-transfer", {**parameters, "output": f"runtime/exports/{deep}.parquet"})
    for source in (f"runtime/{deep}.csv", f"runtime/{'行' * 100}.csv"):
        with pytest.raises(ValueError, match="文件名太长"):
            refused.validate("data", "data-manager-transfer", {**parameters, "source": source})
    assert refused.validate("data", "data-manager-transfer", {**parameters, "output": "runtime/exports/行情.parquet"})["valid"] is True


@pytest.fixture
def closed_files(quant_ui_settings) -> tuple[str, ...]:
    for value in CLOSED:
        path = quant_ui_settings.project_root / value
        if path.suffix == ".parquet" or not value.startswith("runtime") or path.name == ".env":
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name != "linked.parquet":
                path.write_text("SECRET=hunter2", encoding="utf-8")
    (quant_ui_settings.runtime_root / "linked.parquet").symlink_to(
        quant_ui_settings.runtime_root / "paper/fresh_blind/daily/composite_forward.parquet")
    return CLOSED


def test_no_job_reads_a_closed_file(quant_ui_settings, closed_files) -> None:
    """An export of the blind scores made them an ordinary file that the preview opened."""
    manager = JobManager(quant_ui_settings)
    readers = [(command, key) for command, spec in COMMANDS.items() for key in spec["path_inputs"]]
    assert len(readers) > 10
    for command, key in readers:
        for value in closed_files:
            with pytest.raises(ValueError):
                manager._normalize_parameters(COMMANDS[command], {key: value})


def test_a_symbol_file_holds_stock_codes_and_is_never_quoted(quant_ui_settings) -> None:
    """Its lines reach the job's log and the data vendor."""
    spec, manager = COMMANDS["run-full-real-training-v7"], JobManager(quant_ui_settings)
    path = quant_ui_settings.runtime_root / "codes.txt"
    path.write_text("# pilot\n000001.SZ\n\n600519.SH  # Moutai\n", encoding="utf-8")
    assert manager._normalize_parameters(spec, {"symbols_file": "runtime/codes.txt"}) == {"symbols_file": str(path)}
    for content, reason in [
        (b"000001.SZ\nAPI_KEY=hunter2\nPASSWORD=hunter2\n", "2"),
        (b"PAR1\xff\xfe\x00", "文本"),
        (b"000001.SZ\n" * 200_000, "太大"),
        (b"# nothing\n", "没有"),
    ]:
        path.write_bytes(content)
        with pytest.raises(ValueError, match=reason) as refused:
            manager._normalize_parameters(spec, {"symbols_file": "runtime/codes.txt"})
        assert "hunter2" not in str(refused.value)
    with pytest.raises(ValueError, match="runtime"):
        manager._normalize_parameters(spec, {"symbols_file": "runtime/data"})


@pytest.mark.parametrize("command", [command for command, spec in COMMANDS.items() if "symbols" in spec["allowed"]])
def test_symbols_are_stock_codes(quant_ui_settings, command) -> None:
    manager, spec = JobManager(quant_ui_settings), COMMANDS[command]
    for good in ("000001.SZ", "000001.SZ,600519.SH, 920002.BJ", ["000001.SZ", "600519.SH"]):
        assert manager._normalize_parameters(spec, {"symbols": good}) == {"symbols": good}
    for bad in ("all", "000001", "000001.SZ,API/KEY", ["000001.SZ", "x"], "000001.sz", ","):
        with pytest.raises(ValueError):
            manager._normalize_parameters(spec, {"symbols": bad})


def test_a_job_receives_only_the_credentials_its_command_declares(quant_ui_settings, monkeypatch) -> None:
    secrets = {
        "TICKFLOW_API_KEY", "HITHINK_FINANCE_API_KEY", "OPENAI_API_KEY", "TUSHARE_TOKEN", "ALPACA_API_KEY", "ALPACA_API_SECRET",
        "GEMINI_API_KEY", "DEEPSEEK_APIKEY", "MAIL_PASSWORD", "AWS_ACCESS_KEY_ID", "google_API_KEY",
    }
    for name in secrets:
        monkeypatch.setenv(name, "fixture-value")
    monkeypatch.setenv("QUANTAGENT_LLM_API_KEY_ENV", "DEEPSEEK_APIKEY")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    connections = ConnectionManager()
    manager = JobManager(quant_ui_settings, connection_environment=connections.environment_for)
    environments = {command: manager._process_environment(spec) for command, spec in COMMANDS.items()}
    assert {command: names for command, environment in environments.items() if (names := secrets & set(environment))} == {
        "fetch-tickflow-daily": {"TICKFLOW_API_KEY"},
        "record-tickflow-quotes": {"TICKFLOW_API_KEY"},
        # The language model may be another vendor's; its client looks up these names.
        "synthesize-factors-v7": {"OPENAI_API_KEY", "GEMINI_API_KEY", "google_API_KEY", "DEEPSEEK_APIKEY"},
    }
    for environment in environments.values():  # these only sound like secrets
        assert {"QUANTAGENT_LLM_API_KEY_ENV", "TOKENIZERS_PARALLELISM", "PATH"} <= set(environment)
    connections.disconnect("openai")
    assert "OPENAI_API_KEY" not in manager._process_environment(COMMANDS["synthesize-factors-v7"])


def test_no_job_takes_requests_from_the_price_update(quant_ui_settings) -> None:
    """TickFlow answers ten requests a minute; a job beside the 06:00 chain made it miss its window."""
    lock = quant_ui_settings.runtime_root / "paper/fresh_blind/.catchup_supervisor.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    manager, quotes = JobManager(quant_ui_settings), {"symbols": "000001.SZ", "allow_network": True}
    with lock.open("w") as handle:
        assert manager.validate("data", "record-tickflow-quotes", quotes)["valid"], "the file alone means nothing"
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="TickFlow"):
            manager.validate("data", "record-tickflow-quotes", quotes)
        with pytest.raises(ValueError, match="TickFlow"):
            manager.submit("data", "record-tickflow-quotes", quotes)
    assert manager.validate("data", "record-tickflow-quotes", quotes)["valid"] and not manager.list()


def test_declared_output_symlink_is_rejected_before_queueing(quant_ui_settings) -> None:
    target = quant_ui_settings.runtime_root / "custom" / "real_output"
    link = quant_ui_settings.runtime_root / "custom" / "declared_output"
    target.mkdir(parents=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")

    with pytest.raises(ValueError, match="output path cannot be a symlink"):
        JobManager(quant_ui_settings).validate("data", "data-manager-transfer", {**EXPORT, "output": str(link)})


# --- cancellation / resume ---------------------------------------------------
def test_queued_job_cancels_before_process_start(quant_ui_settings) -> None:
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_x"] = JobRecord(id="job_x", type="data", status="queued",
                                  commandId="record-tickflow-quotes", createdAt=_now())
    result = jm.cancel("job_x")
    assert result["status"] == "cancelled"


def test_restart_reports_a_vanished_job_as_unknown_not_as_a_diagnosis(quant_ui_settings) -> None:
    """A job whose process is gone gets an honest 'exit status unknown'.

    The old behaviour flatly declared every in-flight job failed. That is a
    claim the API cannot support: the process may well have finished its work.
    """
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_live"] = JobRecord(id="job_live", type="data", status="running",
                                     commandId="record-tickflow-quotes", createdAt=_now(),
                                     pid=None)
    jm._persist()
    reloaded = JobManager(quant_ui_settings)   # simulates an API restart
    record = reloaded._jobs["job_live"]
    assert record.status == "failed"
    assert record.failure["code"] == "lost_after_restart"
    assert record.failure["retryable"] is True
    assert record.exitStatusObserved is False


@pytest.mark.parametrize("exit_code", [None, 143])
def test_a_cancelled_job_stays_cancelled_over_a_restart(quant_ui_settings, exit_code) -> None:
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_x"] = JobRecord(id="job_x", type="data", status="cancelling",
                                  commandId="record-tickflow-quotes", createdAt=_now())
    jm._persist()
    if exit_code is not None:
        status = {"state": "exited", "exitCode": exit_code}
        (quant_ui_settings.jobs_root / "job_x.status.json").write_text(json.dumps(status), encoding="utf-8")

    reloaded, deadline = JobManager(quant_ui_settings), time.time() + 5
    while not reloaded.get("job_x")["terminal"] and time.time() < deadline:
        time.sleep(0.05)
    job = reloaded.get("job_x")
    assert (job["status"], job["failure"]) == ("cancelled", None)


def test_restart_finalises_from_the_supervisor_exit_code(quant_ui_settings) -> None:
    """When the supervisor recorded an exit code, the restart uses it."""
    jm = JobManager(quant_ui_settings)
    output_path = quant_ui_settings.project_root / COMMANDS["record-tickflow-quotes"]["fixed_outputs"][0]
    jm._jobs["job_done"] = JobRecord(
        id="job_done", type="data", status="running",
        commandId="record-tickflow-quotes", createdAt=_now(),
        statusPath=None,
        outputEvidenceBaseline=_output_evidence_snapshot(
            quant_ui_settings, [str(output_path)]
        ),
    )
    status_path = quant_ui_settings.jobs_root / "job_done.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    output_path.mkdir(parents=True)
    (output_path / "quotes.parquet").write_text("{}", encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_done"].status == "running":
        time.sleep(0.05)
    assert reloaded._jobs["job_done"].status == "succeeded"
    assert reloaded._jobs["job_done"].exitStatusObserved is True


def test_zero_exit_without_declared_output_evidence_is_failed(quant_ui_settings) -> None:
    """A process exit code is not evidence that its promised artifact exists."""
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_no_output"] = JobRecord(
        id="job_no_output", type="data", status="running",
        commandId="record-tickflow-quotes", createdAt=_now(), statusPath=None,
    )
    status_path = quant_ui_settings.jobs_root / "job_no_output.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_no_output"].status == "running":
        time.sleep(0.05)
    record = reloaded._jobs["job_no_output"]
    assert record.status == "failed"
    assert record.failure["code"] == "output_evidence_missing"
    assert record.exitStatusObserved is True


def test_the_requested_output_is_the_proof_of_completion(quant_ui_settings) -> None:
    custom_output = quant_ui_settings.runtime_root / "custom" / "mt5_probe"

    jm = JobManager(quant_ui_settings)
    jm._jobs["job_custom_output"] = JobRecord(
        id="job_custom_output",
        type="data",
        status="running",
        commandId="fetch-tickflow-daily",
        createdAt=_now(),
        statusPath=None,
        parameters={"output": str(custom_output)},
        outputPaths=["runtime/custom/mt5_probe"],
        outputEvidenceBaseline=_output_evidence_snapshot(
            quant_ui_settings, [str(custom_output)]
        ),
    )
    custom_output.mkdir(parents=True)
    (custom_output / "capability_matrix.json").write_text("{}", encoding="utf-8")
    status_path = quant_ui_settings.jobs_root / "job_custom_output.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps({"state": "exited", "exitCode": 0}),
        encoding="utf-8",
    )
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_custom_output"].status == "running":
        time.sleep(0.05)

    record = reloaded._jobs["job_custom_output"]
    assert record.status == "succeeded"
    assert record.exitStatusObserved is True
    # It ended while no API was watching, so what is there now may be somebody else's.
    assert reloaded.get("job_custom_output")["canDeleteOutputs"] is False


def test_restart_rejects_unchanged_retry_artifacts_as_stale(quant_ui_settings) -> None:

    output = quant_ui_settings.runtime_root / "custom" / "stale_retry"
    output.mkdir(parents=True)
    (output / "capability_matrix.json").write_text("old", encoding="utf-8")
    baseline = _output_evidence_snapshot(quant_ui_settings, [str(output)])
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_stale"] = JobRecord(
        id="job_stale", type="data", status="running",
        commandId="fetch-tickflow-daily", createdAt=_now(), statusPath=None,
        parameters={"output": str(output)}, retryOf="job_previous", attempt=2,
        outputEvidenceBaseline=baseline,
    )
    status_path = quant_ui_settings.jobs_root / "job_stale.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_stale"].status == "running":
        time.sleep(0.05)
    record = reloaded._jobs["job_stale"]
    assert record.status == "failed"
    assert record.failure["code"] == "output_evidence_stale"


def test_legacy_zero_exit_without_freshness_baseline_fails_closed(quant_ui_settings) -> None:
    output = quant_ui_settings.runtime_root / "custom" / "legacy_output"
    output.mkdir(parents=True)
    (output / "capability_matrix.json").write_text("legacy", encoding="utf-8")
    jm = JobManager(quant_ui_settings)
    jm._jobs["job_legacy"] = JobRecord(
        id="job_legacy", type="data", status="running",
        commandId="fetch-tickflow-daily", createdAt=_now(), statusPath=None,
        parameters={"output": str(output)},
    )
    status_path = quant_ui_settings.jobs_root / "job_legacy.status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps({"state": "exited", "exitCode": 0}), encoding="utf-8")
    jm._persist()

    reloaded = JobManager(quant_ui_settings)
    deadline = time.time() + 5
    while time.time() < deadline and reloaded._jobs["job_legacy"].status == "running":
        time.sleep(0.05)
    assert reloaded._jobs["job_legacy"].failure["code"] == "output_freshness_unknown"


def test_every_declared_output_must_change_for_attempt_freshness(quant_ui_settings) -> None:
    first = quant_ui_settings.runtime_root / "custom" / "multi_first.json"
    second = quant_ui_settings.runtime_root / "custom" / "multi_second.json"
    first.parent.mkdir(parents=True)
    first.write_text("old-first", encoding="utf-8")
    second.write_text("old-second", encoding="utf-8")
    baseline = _output_evidence_snapshot(
        quant_ui_settings,
        [str(first), str(second)],
    )

    first.write_text("new-first-with-new-size", encoding="utf-8")

    assert _unchanged_output_evidence(
        quant_ui_settings,
        [str(first), str(second)],
        baseline,
    ) == [f"{second}:unchanged_since_attempt_start"]


def test_output_symlink_is_not_accepted_as_attempt_evidence(quant_ui_settings) -> None:
    target = quant_ui_settings.runtime_root / "custom" / "outside.json"
    link = quant_ui_settings.runtime_root / "custom" / "declared.json"
    target.parent.mkdir(parents=True)
    target.write_text("external evidence", encoding="utf-8")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")

    snapshot = _output_evidence_snapshot(quant_ui_settings, [str(link)])
    key = str(link.relative_to(quant_ui_settings.project_root))
    assert snapshot[key]["kind"] == "symlink"
    assert _missing_output_evidence(
        quant_ui_settings,
        [str(link)],
    ) == [f"{link}:symlink_not_allowed"]


def test_zero_byte_file_does_not_make_output_directory_complete(quant_ui_settings) -> None:
    output = quant_ui_settings.runtime_root / "empty_artifact_directory"
    output.mkdir(parents=True)
    (output / "placeholder.json").touch()

    missing = _missing_output_evidence(
        quant_ui_settings,
        [str(output)],
    )

    assert missing == [f"{output}:empty_directory"]


# --- progress / stage parsing ------------------------------------------------
def test_progress_parses_paginated_counter() -> None:
    assert _parse_event_line("[25 / 100] fetching")["progress"] == pytest.approx(0.25)
    assert _parse_event_line(
        json.dumps({"rows_written": 3, "total_rows": 6})
    )["progress"] == pytest.approx(0.5)
    assert _parse_event_line("no progress here") is None
    # A line may use the word for something else; an error here would end the supervision of the job.
    assert _parse_event_line('{"progress": 0.5, "verdict": {"S1": "rejected"}}')["progress"] == pytest.approx(0.5)


def test_stage_and_message_survive_parsing(quant_ui_settings) -> None:
    """The stage a run is in must reach the UI, not just a percentage."""
    event = _parse_event_line(json.dumps({
        "progress": 0.48, "stage": "training", "message": "walk-forward training completed",
    }))
    assert event["stage"] == "training"
    assert event["message"] == "walk-forward training completed"
    assert event["progress"] == pytest.approx(0.48)
