"""The pytest commands in the workflows pass in a fresh checkout with CI variables set.

A runner of our own hides what only the real command line does: `--junitxml`, a
log written by `tee` and pytest's first cache directory all create files, and the
write guard (tests/repo_write_guard.py) fails the run for a file in the checkout.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
#: Replaces the test paths of each command. Everything else runs as written.
SELECTION = "tests/test_repo_write_guard.py"
#: How the job with PyTorch finds its test files.
FOUND = re.compile(r"\$\(git grep .*? -- tests\)")


def _pytest_steps() -> list:
    steps = []
    for name in ("ci.yml", "dependency-drift.yml"):
        workflow = yaml.safe_load((REPO / ".github" / "workflows" / name).read_text(encoding="utf-8"))
        for job, body in workflow["jobs"].items():
            for step in body["steps"]:
                if "-m pytest" in step.get("run", ""):
                    steps.append(pytest.param(step, id=f"{name}:{job}:{step['name']}"))
    return steps


def _uploaded(workflow: str) -> str:
    return (REPO / ".github" / "workflows" / workflow).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def checkout(tmp_path_factory) -> Path:
    """The working tree's files, as a runner would check them out: no caches, no runtime/."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO, capture_output=True, check=False,
    )
    if listed.returncode:
        pytest.skip("not a git checkout")
    root = tmp_path_factory.mktemp("ci") / "checkout"
    for name in filter(None, listed.stdout.decode().split("\0")):
        if name.startswith("apps/") or not (REPO / name).is_file():
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, root / name)
    return root


def _run(step: dict, checkout: Path, temp: Path, selection: str = SELECTION) -> subprocess.CompletedProcess:
    script = re.sub(r"(?<=\s)tests/\S*(\s+\\\n\s*tests/\S*)*", selection, FOUND.sub("tests/", step["run"]))
    assert script.count(selection) == step["run"].count("-m pytest"), script
    for stale in (".pytest_cache", "runtime"):
        shutil.rmtree(checkout / stale, ignore_errors=True)
    runner, bin_dir = temp / "runner", temp / "bin"
    runner.mkdir()
    bin_dir.mkdir()
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_dir / "python").chmod(0o755)
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("QUANTAGENT_", "PYTEST_", "PYTHONPATH"))}
    environment |= {
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "RUNNER_TEMP": str(runner),
        "PATH": f"{bin_dir}{os.pathsep}{environment['PATH']}",
    }
    (temp / "step.sh").write_text(script)
    # The two shells GitHub uses: `shell: bash`, and the default for a step without one.
    shell = ["bash", "--noprofile", "--norc", "-eo", "pipefail"] if "shell" in step else ["bash", "-e"]
    return subprocess.run(
        [*shell, str(temp / "step.sh")],
        cwd=checkout, env=environment, capture_output=True, text=True, timeout=300,
    )


@pytest.mark.parametrize("step", _pytest_steps())
def test_workflow_command_passes_in_a_fresh_checkout(step, checkout, tmp_path):
    result = _run(step, checkout, tmp_path)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    for name in re.findall(r"\$RUNNER_TEMP/([\w.-]+)", step["run"]):
        assert (tmp_path / "runner" / name).stat().st_size > 0, name
        assert f"${{{{ runner.temp }}}}/{name}" in _uploaded("ci.yml") + _uploaded("dependency-drift.yml")


@pytest.mark.parametrize("job", ["test", "torch-contract"])
def test_a_failing_test_is_named_in_the_annotations(job, checkout, tmp_path):
    """They can be read without an account, the log cannot."""
    steps = yaml.safe_load(_uploaded("ci.yml"))["jobs"][job]["steps"]
    broken = checkout / "tests" / "test_broken.py"
    broken.write_text("def test_that_fails():\n    assert False\n")
    try:
        result = _run(next(step for step in steps if "/pytest.log" in step.get("run", "")), checkout, tmp_path, "tests/test_broken.py")
    finally:
        broken.unlink()
    assert result.returncode != 0
    annotate = next(step for step in steps if step["name"] == "Annotate failing tests")
    said = subprocess.run(["bash", "-c", annotate["run"]], env={**os.environ, "RUNNER_TEMP": str(tmp_path / "runner")},
                          capture_output=True, text=True, check=True).stdout
    assert annotate["if"] == "failure()" and said.startswith("::error title=pytest::FAILED tests/test_broken.py::test_that_fails")


def test_the_job_with_pytorch_finds_every_file_that_needs_it():
    """The other jobs skip these files. One that asks for torch in another way would be skipped everywhere."""
    listed = subprocess.run(["git", "ls-files", "tests"], cwd=REPO, capture_output=True, text=True, check=False)
    if listed.returncode:
        pytest.skip("not a git checkout")
    needs = [name for name in listed.stdout.split() if name.endswith(".py") and (REPO / name).is_file()
             and re.search(r"(importorskip|find_spec)\(\s*['\"]torch\b", (REPO / name).read_text(encoding="utf-8"))]
    command = next(found[0] for step in _pytest_steps() if (found := FOUND.search(step.values[0]["run"])))
    found = subprocess.run(["bash", "-c", f"echo {command}"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert needs and sorted(found) == sorted(needs)


def test_every_frontend_test_a_workflow_names_exists():
    """vitest runs the rest of its list without a word about a file that is gone."""
    named = re.findall(r"\bsrc/[\w/.-]+\.test\.tsx?", _uploaded("ci.yml"))
    assert named
    assert [name for name in named if not (REPO / "apps" / "quant-ui" / name).is_file()] == []


@pytest.mark.parametrize("path", ["stray.log", "runtime/stray.parquet"])
def test_workflow_command_still_fails_on_a_stray_file(path, checkout, tmp_path):
    stray = checkout / "tests" / "test_stray.py"
    stray.write_text(
        "import subprocess\n\n\ndef test_child_process_writes_into_the_checkout():\n"
        f"    subprocess.run(['sh', '-c', 'mkdir -p runtime && echo x > {path}'], check=True)\n"
    )
    step = next(p.values[0] for p in _pytest_steps() if "--junitxml" in p.values[0]["run"])
    try:
        result = _run(step, checkout, tmp_path, "tests/test_stray.py")
    finally:
        stray.unlink()
        (checkout / path).unlink(missing_ok=True)
    assert result.returncode != 0
    assert f"changed on disk: {path}" in result.stdout


def test_output_paths_given_to_pytest_are_accepted_inside_the_checkout(checkout, tmp_path):
    step = {"run": "python -m pytest tests/ -q --junitxml=out/results.xml -o cache_dir=.cache-x --basetemp=tmp-x"}
    result = _run(step, checkout, tmp_path)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert (checkout / "out" / "results.xml").is_file()
    assert (checkout / ".cache-x").is_dir()
    for made in ("out", ".cache-x", "tmp-x"):
        shutil.rmtree(checkout / made)
