"""Every job the workstation can start gets past its command's own option parser.

Four TickFlow jobs and factor discovery never did: the allowlist sent
``--allow-network`` to scripts that have no such option, and
``--market-panel-path`` to a command that calls it ``--market-panel``. Nobody
had pressed those buttons, so nobody had noticed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess

import pytest
import typer

from quantagent.cli import app
from services.quant_api.services.jobs import COMMANDS, command_line

ROOT = Path(__file__).resolve().parents[2]
CLI = typer.main.get_command(app).commands
OPTION = re.compile(r"(?<![\w-])--[a-z0-9][a-z0-9-]*")


def _argv(command_id: str, keys: set[str], value: object = True) -> list[str]:
    spec = COMMANDS[command_id]
    subcommand = {key: min(spec["choices"][key]) for key in spec.get("positional", ())}
    return command_line(ROOT, command_id, spec, dict.fromkeys(sorted(keys), value) | subcommand)


def _options(argv: list[str]) -> set[str]:
    return {item for item in argv if item.startswith("--")}


def _command_options(command_id: str) -> tuple[set[str], set[str]]:
    """(accepted, required), from the command itself."""
    if "entrypoint" not in COMMANDS[command_id]:
        parameters = CLI[command_id].params
        return (
            {option for item in parameters for option in (*item.opts, *item.secondary_opts)},
            {item.opts[0] for item in parameters if item.required},
        )
    shown = subprocess.run(
        [*_argv(command_id, set()), "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=60, check=True,
        env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}", "COLUMNS": "200"},
    )
    usage = shown.stdout.split("\n\n")[0]
    required = usage
    while required != (shorter := re.sub(r"\[[^\[\]]*\]", "", required)):  # optional parts, inside out
        required = shorter
    return set(OPTION.findall(usage)), set(OPTION.findall(required))


@pytest.fixture(scope="module")
def command_options() -> dict[str, tuple[set[str], set[str]]]:
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(COMMANDS, pool.map(_command_options, COMMANDS)))


def test_no_job_sends_an_option_its_command_does_not_have(command_options) -> None:
    unknown = {
        command_id: sorted(
            (_options(_argv(command_id, spec["allowed"])) | _options(_argv(command_id, spec["allowed"], False)))
            - command_options[command_id][0]
        )
        for command_id, spec in COMMANDS.items()
    }
    assert {command_id: options for command_id, options in unknown.items() if options} == {}


def test_no_command_needs_an_option_the_allowlist_does_not_ask_for(command_options) -> None:
    forgotten = {
        command_id: sorted(command_options[command_id][1] - _options(_argv(command_id, spec.get("required", set()))))
        for command_id, spec in COMMANDS.items()
    }
    assert {command_id: options for command_id, options in forgotten.items() if options} == {}


def test_a_consent_the_script_does_not_know_is_still_required() -> None:
    consent = {command_id for command_id, spec in COMMANDS.items() if spec.get("consent_only")}
    assert consent == {"fetch-tickflow-daily", "fetch-tickflow-minute", "record-tickflow-depth", "record-tickflow-quotes"}
    assert all(COMMANDS[command_id]["consent_only"] <= COMMANDS[command_id]["control"] for command_id in consent)
