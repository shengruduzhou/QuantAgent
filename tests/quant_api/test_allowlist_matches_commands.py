"""The allowlist holds what a page starts, and each job gets past its command's own option parser.

Three data jobs and factor discovery never did: the allowlist sent
``--allow-network`` to scripts that have no such option, and
``--market-panel-path`` to a command that calls it ``--market-panel``. Nobody
had pressed those buttons, so nobody had noticed. Forty more had no button.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import os
from pathlib import Path
import re
import subprocess

import pandas as pd
import pytest
import typer

from quantagent.cli import app
from quantagent.data.providers.base import ProviderRequest
from quantagent.data.providers.tickflow_provider import TickflowProvider
from services.quant_api.services.jobs import COMMANDS, command_line
from services.quant_api.services.strategies import StrategyService

ROOT = Path(__file__).resolve().parents[2]
CLI = typer.main.get_command(app).commands
OPTION = re.compile(r"(?<![\w-])--[a-z0-9][a-z0-9-]*")


def test_every_job_on_the_list_is_one_a_page_starts() -> None:
    page = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "apps/quant-ui/src").rglob("*.ts*")
                     if ".test." not in path.name)
    launch = (ROOT / "services/quant_api/services/strategies.py").read_text(encoding="utf-8")
    assert set(re.findall(r'"?commandId"?: "([a-z0-9-]+)"', page + launch)) == set(COMMANDS)


def test_every_parameter_on_the_list_is_one_a_page_sends() -> None:
    """An option nobody uses is only one more thing an attacker may set."""
    pages = {path: path.read_text(encoding="utf-8") for path in (ROOT / "apps/quant-ui/src").rglob("*.ts")
             if ".test." not in path.name}
    pages[ROOT] = inspect.getsource(StrategyService.launch_parameters) + '"run-full-real-training-v7" "output_dir"'
    unsent = {}
    for command_id, spec in COMMANDS.items():
        sender = "\n".join(text for text in pages.values() if f'"{command_id}"' in text)
        unsent[command_id] = sorted(key for key in spec["allowed"] if not re.search(rf"\b{key}\b", sender))
    assert {command_id: keys for command_id, keys in unsent.items() if keys} == {}


def _argv(command_id: str, keys: set[str], value: object = True) -> list[str]:
    return command_line(ROOT, command_id, COMMANDS[command_id], dict.fromkeys(sorted(keys), value))


def _options(argv: list[str]) -> set[str]:
    return {item.partition("=")[0] for item in argv if item.startswith("--")}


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


def test_the_declared_flags_are_the_commands_own(command_options) -> None:
    """Whether an option takes a value decides how it is written; a wrong guess swallows the next one."""
    for command_id, spec in COMMANDS.items():
        if "entrypoint" in spec:
            assert spec["flags"] <= spec.get("consent_only", set()), "these scripts have no flags"
            continue
        parameters = {item.opts[0]: item for item in CLI[command_id].params}
        option = {key: parameters[_argv(command_id, {key}, "x" if key not in spec["flags"] else True)[-1].partition("=")[0]]
                  for key in spec["allowed"]}
        assert spec["flags"] == {key for key, item in option.items() if item.is_flag}, command_id
        # Switched on unless told otherwise: "off" has to be said.
        assert {key for key in spec["flags"] if option[key].default} == set(spec.get("dual_boolean_options", ()))


def test_the_commands_parser_reads_such_a_value_as_a_value() -> None:
    file = str(Path(__file__))
    asked = {"factor_panel_path": file, "forward_returns_path": file, "output_dir": "c",
             "factor_names": "--output-dir=/x", "forward_column": "--seed"}
    argv = command_line(ROOT, "search-factor-fusion", COMMANDS["search-factor-fusion"], asked)
    read = CLI["search-factor-fusion"].make_context("search", argv[4:]).params
    assert {key: str(read[key]) for key in asked} == asked


def test_a_consent_the_script_does_not_know_is_still_required() -> None:
    consent = {command_id for command_id, spec in COMMANDS.items() if spec.get("consent_only")}
    assert consent == {"fetch-tickflow-daily", "record-tickflow-quotes"}
    assert all(COMMANDS[command_id]["consent_only"] <= COMMANDS[command_id]["control"] for command_id in consent)


def test_the_page_says_how_downloaded_tickflow_prices_are_adjusted(monkeypatch) -> None:
    """The vendor adjusts prices forward to the day of the download unless asked not to."""
    asked: list[str | None] = []
    monkeypatch.setattr(TickflowProvider, "_fetch_daily", lambda self, request, *, adjust=None, **_: (
        asked.append(adjust), pd.DataFrame())[1])
    TickflowProvider()._call_tickflow_daily(ProviderRequest("2026-12-01", "2026-12-02", ("600519.SH",)))
    page = (ROOT / "apps/quant-ui/src/vnext/data/operations.ts").read_text(encoding="utf-8")
    sentence = next(line for line in page.splitlines() if '"fetch-tickflow-daily"' in line)
    said = "none" if "价格和成交量都没有复权" in sentence else "forward" if "价格已按下载当天前复权" in sentence else None
    assert [said] == [adjust or "forward" for adjust in asked]
