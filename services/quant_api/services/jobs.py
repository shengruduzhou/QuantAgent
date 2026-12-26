from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from threading import RLock, Thread
import time
from typing import Any, Callable, Iterator
from uuid import uuid4

from quantagent.cli._utils import merge_symbols
from quantagent.research.verdict import (
    CONFIGURATION_BLOCKED_EXIT_CODE,
    RESEARCH_REJECTED_EXIT_CODE,
)
from quantagent.safety.operating_mode import reject_live_intent
from services.quant_api.config import (
    PROJECT_ROOT,
    ApiSettings,
    input_path,
    overlaps,
    project_relative,
    safe_project_path,
)
from services.quant_api.events import EventBroker
from services.quant_api.runtime_indexer.previews import tail_lines
from services.quant_api.services.connections import holds_secret
from services.quant_api.services.job_diagnostics import LOG_CODES, UNCLASSIFIED, JobFailure, diagnose
from services.quant_api.services.process_supervisor import (
    process_is_alive,
    process_start_ticks,
    sample_process,
    signal_tree,
    terminate_tree,
)


# `rejected` is terminal but is not a failure: the run completed and a
# pre-registered gate refused the candidate.
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "rejected", "blocked"})
#: Verdicts a run can print on stdout to declare its own terminal conclusion.
TERMINAL_VERDICTS = frozenset({"rejected", "blocked"})
_VERDICT_BY_EXIT_CODE = {RESEARCH_REJECTED_EXIT_CODE: "rejected", CONFIGURATION_BLOCKED_EXIT_CODE: "blocked"}
# Retry is for recovering from an interruption, not for repeating a finished
# experiment: a completed run's evidence must not be silently overwritten.
RETRYABLE_STATUSES = frozenset({"failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "starting", "running", "paused", "cancelling"})
_STOCK_CODE = re.compile(r"\d{6}\.(SH|SZ|BJ)")
#: Fifteen times a list of every listed stock.
_SYMBOL_FILE_BYTES = 1_000_000
POLL_SECONDS = 1.0
RESOURCE_SAMPLE_SECONDS = 5.0


#: scripts/catchup_supervisor.sh holds it for as long as it runs.
_PRICE_UPDATE_LOCK = Path("paper/fresh_blind/.catchup_supervisor.lock")


def _declared_output_path(
    settings: ApiSettings,
    value: str | Path,
) -> tuple[Path, str, bool]:
    """Return the lexical output path, stable key and symlink status.

    ``safe_project_path`` intentionally resolves paths, which is correct for
    containment but would hide that the declared output itself was replaced by
    a symlink. Completion evidence keeps the lexical path so that substitution
    is rejected instead of attributed to the symlink target.
    """
    candidate = Path(value)
    if not candidate.is_absolute():
        if candidate.parts and candidate.parts[0] == "runtime":
            candidate = settings.runtime_root.joinpath(*candidate.parts[1:])
        else:
            candidate = settings.project_root / candidate
    lexical = Path(os.path.abspath(candidate))
    runtime_root = Path(os.path.abspath(settings.runtime_root))
    project_root = Path(os.path.abspath(settings.project_root))
    if lexical == runtime_root or runtime_root in lexical.parents:
        relative = lexical.relative_to(runtime_root)
        key = (Path("runtime") / relative).as_posix() if relative.parts else "runtime"
        root = runtime_root
    elif lexical == project_root or project_root in lexical.parents:
        key = lexical.relative_to(project_root).as_posix()
        root = project_root
    else:  # pragma: no cover - the resolved containment check normally fires first
        raise ValueError("path is outside the QuantAgent project and runtime roots")

    current = root
    has_symlink = False
    for part in lexical.relative_to(root).parts:
        current /= part
        try:
            if stat.S_ISLNK(current.lstat().st_mode):
                has_symlink = True
                break
        except FileNotFoundError:
            break
        except OSError:
            # The evidence reader will report the final path as unreadable.
            break
    # Resolve non-link paths once for the existing containment contract. A
    # declared link is never followed: it remains identifiable even when its
    # target escapes the project, and the caller rejects it as evidence.
    if not has_symlink:
        safe_project_path(settings, lexical)
    return lexical, key, has_symlink


def _missing_output_evidence(settings: ApiSettings, outputs: list[str]) -> list[str]:
    """Return declared outputs that do not contain any persisted evidence."""
    missing: list[str] = []
    for value in outputs:
        try:
            path, _, has_symlink = _declared_output_path(settings, value)
        except ValueError:
            missing.append(f"{value}:unsafe")
            continue
        if has_symlink:
            missing.append(f"{value}:symlink_not_allowed")
            continue
        try:
            path_stat = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            missing.append(f"{value}:missing")
            continue
        except OSError:
            missing.append(f"{value}:unreadable")
            continue
        if stat.S_ISREG(path_stat.st_mode):
            if path_stat.st_size <= 0:
                missing.append(f"{value}:empty_file")
            continue
        if stat.S_ISDIR(path_stat.st_mode):
            try:
                if not any(
                    stat.S_ISREG(item.stat(follow_symlinks=False).st_mode)
                    and item.stat(follow_symlinks=False).st_size > 0
                    for item in path.rglob("*")
                ):
                    missing.append(f"{value}:empty_directory")
            except OSError:
                missing.append(f"{value}:unreadable")
            continue
        missing.append(f"{value}:not_regular_evidence")
    return missing


def _own_outputs(settings: ApiSettings, spec: dict[str, Any], parameters: dict[str, Any]) -> list[str]:
    """The places a request names, each after the files its command puts beside it."""
    own: list[str] = []
    for key, value in parameters.items():
        if key in spec["path_outputs"] and value not in (None, ""):
            _, path, _ = _declared_output_path(settings, value)
            own += [*(path + ending for ending in spec.get("beside_output", ())), path]
    return list(dict.fromkeys(own))


def _required_output_evidence(settings: ApiSettings, spec: dict[str, Any], parameters: dict[str, Any]) -> list[str]:
    """The files whose existence proves that a zero-exit run completed.

    The job's own, or the shared place of a command that takes no output.
    """
    return _own_outputs(settings, spec, parameters) or list(spec.get("fixed_outputs", ()))


def _has_content(path: Path) -> bool:
    """Whether something is there, or a file where a folder above it would have to be."""
    if path.is_dir():
        return any(path.iterdir())
    return path.exists() or any(parent.is_file() for parent in path.parents)


def _output_evidence_snapshot(
    settings: ApiSettings,
    outputs: list[str],
) -> dict[str, dict[str, Any]]:
    """Capture a bounded metadata fingerprint for each declared output.

    Retries deliberately reuse the original output directory. Existence alone
    therefore cannot prove that the current attempt produced anything: an old
    non-empty artifact would otherwise turn an immediate zero exit into a false
    success. The fingerprint streams file metadata into a digest without
    reading model/data contents or retaining every path in memory. ``ctime_ns``
    complements size and mtime so replacing a same-sized file is still visible
    on normal local filesystems.
    """
    snapshots: dict[str, dict[str, Any]] = {}
    for value in outputs:
        raw_key = str(value)
        try:
            path, key, has_symlink = _declared_output_path(settings, raw_key)
        except ValueError:
            snapshots[raw_key] = {"kind": "unsafe"}
            continue
        if has_symlink:
            snapshots[key] = {"kind": "symlink"}
            continue
        try:
            root_stat = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            snapshots[key] = {"kind": "missing"}
            continue
        except OSError:
            snapshots[key] = {"kind": "unreadable"}
            continue
        if stat.S_ISREG(root_stat.st_mode):
            snapshots[key] = {
                "kind": "file",
                "size": int(root_stat.st_size),
                "mtimeNs": int(root_stat.st_mtime_ns),
                "ctimeNs": int(root_stat.st_ctime_ns),
                "device": int(root_stat.st_dev),
                "inode": int(root_stat.st_ino),
            }
            continue
        if not stat.S_ISDIR(root_stat.st_mode):
            snapshots[key] = {
                "kind": "other",
                "mode": int(root_stat.st_mode),
            }
            continue

        digest = hashlib.sha256()
        file_count = 0
        non_empty_count = 0
        total_size = 0
        unreadable_count = 0
        for current_root, directory_names, file_names in os.walk(
            path,
            topdown=True,
            followlinks=False,
        ):
            current = Path(current_root)
            # Do not let a Runtime symlink turn a completion check into a scan
            # outside the bounded output tree. Sorting keeps the digest stable
            # while retaining only one directory listing at a time.
            directory_names[:] = sorted(
                name for name in directory_names
                if not (current / name).is_symlink()
            )
            for name in sorted(file_names):
                item = current / name
                try:
                    item_stat = item.stat(follow_symlinks=False)
                except OSError:
                    unreadable_count += 1
                    continue
                if not stat.S_ISREG(item_stat.st_mode):
                    continue
                relative = item.relative_to(path).as_posix()
                encoded = (
                    f"{relative}\0{item_stat.st_size}\0{item_stat.st_mtime_ns}\0"
                    f"{item_stat.st_ctime_ns}\0{item_stat.st_dev}\0{item_stat.st_ino}\n"
                ).encode("utf-8", errors="surrogateescape")
                digest.update(encoded)
                file_count += 1
                total_size += int(item_stat.st_size)
                if item_stat.st_size > 0:
                    non_empty_count += 1
        snapshots[key] = {
            "kind": "directory",
            "fileCount": file_count,
            "nonEmptyFileCount": non_empty_count,
            "totalSize": total_size,
            "unreadableCount": unreadable_count,
            "metadataSha256": digest.hexdigest(),
        }
    return snapshots


def _unchanged_output_evidence(
    settings: ApiSettings,
    outputs: list[str],
    baseline: dict[str, dict[str, Any]],
) -> list[str]:
    """Return declared outputs with no evidence change since job submission."""
    current = _output_evidence_snapshot(settings, outputs)
    unchanged: list[str] = []
    for value in outputs:
        try:
            _, key, _ = _declared_output_path(settings, value)
        except ValueError:
            key = str(value)
        if key not in baseline or current.get(key) == baseline.get(key):
            unchanged.append(f"{value}:unchanged_since_attempt_start")
    return unchanged

# The supervisor ships with this code, so its location follows the package
# rather than whatever project root the settings point at.
JOB_SUPERVISOR = PROJECT_ROOT / "scripts" / "job_supervisor.py"

STAGE_LABELS: dict[str, str] = {
    "contract": "研究契约校验",
    "dataset": "PIT 数据集构建",
    "factor_screening": "因子筛选",
    "training": "滚动样本外训练",
    "prediction": "样本外预测",
    "portfolio": "组合与目标权重",
    "portfolio_selection": "组合候选选择",
    "backtest": "A 股回测",
    "risk": "风控与验收闸门",
    "evidence": "证据归档",
    "verdict": "研究结论",
}


@dataclass
class JobRecord:
    id: str
    type: str
    status: str
    commandId: str
    createdAt: str
    startedAt: str | None = None
    finishedAt: str | None = None
    progress: float | None = None
    message: str | None = None
    outputPaths: list[str] = field(default_factory=list)
    error: str | None = None
    logPath: str | None = None
    # --- reproducibility -----------------------------------------------------
    # Without the parameters a finished job cannot be re-run, compared, or even
    # explained; "what did this run actually do" required reading the log's
    # first line.
    parameters: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    retryOf: str | None = None
    attempt: int = 1
    # Metadata-only snapshot captured before launch. It survives API restarts
    # and prevents a retry from claiming artifacts left by an earlier attempt.
    outputEvidenceBaseline: dict[str, dict[str, Any]] = field(default_factory=dict)
    # What the job had written when it ended, or None when nobody saw it end. Only
    # while its outputs still look like this may a retry or a deletion touch them.
    outputsAtEnd: dict[str, dict[str, Any]] | None = None
    # --- observability -------------------------------------------------------
    stage: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    lastOutputAt: str | None = None
    resources: dict[str, Any] | None = None
    exitCode: int | None = None
    exitStatusObserved: bool = False
    failure: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None
    # --- process identity (survives an API restart) --------------------------
    pid: int | None = None
    workerPid: int | None = None
    processStartTicks: int | None = None
    workerStartTicks: int | None = None
    statusPath: str | None = None
    adopted: bool = False


#: The file system allows 255; a command adds its own endings, such as ``.manifest.json``.
MAX_NAME_BYTES = 200
MAX_PATH_BYTES = 3900
#: The supervisor is gone and the command it started still runs.
ORPHAN_MESSAGE = "监督进程已消失，但训练进程仍在运行，已直接接管"
CANCELLED_MESSAGE = "cancelled by operator"


def _chain(job: JobRecord) -> str:
    """The first attempt, which all retries of a job share."""
    return job.retryOf or job.id


def _placed(job: JobRecord) -> list[str]:
    """The outputs that are the job's alone. A folder that all jobs of a command fill is not."""
    shared = COMMANDS.get(job.commandId, {}).get("fixed_outputs", ())
    return [path for path in job.outputPaths if path not in shared]


def _live_process(job: JobRecord) -> tuple[int, int | None]:
    """The half of an unfinished job that still runs: the command, else its supervisor.

    Both are in one session, so a signal reaches the other half as well.
    """
    for pid, start_ticks in ((job.workerPid, job.workerStartTicks), (job.pid, job.processStartTicks)):
        if pid and process_is_alive(pid, start_ticks):
            return pid, start_ticks
    raise ValueError("任务的进程已经结束，结果马上会显示出来。")


def _is_locked(path: Path) -> bool:
    """Whether a process holds ``path``. Read from the kernel's table: trying the lock would
    make the price update, which does not wait for it, give up if it started just then."""
    try:
        inode, table = path.stat().st_ino, Path("/proc/locks").read_text(encoding="ascii")
    except OSError:
        return False
    return any(line.split()[-3].endswith(f":{inode}") for line in table.splitlines())


def stock_codes(symbols: str | None, symbols_file: Path | None = None) -> tuple[str, ...]:
    """The stocks a request names, read the way the commands read them.

    The commands print these entries and send them to the vendor. An entry that is
    no stock code could be anything, so it is refused and only counted, never quoted.
    """
    if symbols_file is not None:
        if not symbols_file.is_file():
            raise ValueError("股票清单要是 runtime 目录里的一个文件。")
        if symbols_file.stat().st_size > _SYMBOL_FILE_BYTES:
            raise ValueError("这份股票清单太大，不像一份代码清单。")
    try:
        codes = merge_symbols(symbols, symbols_file)
    except UnicodeDecodeError:
        raise ValueError("股票清单不是文本文件。") from None
    unreadable = sum(not _STOCK_CODE.fullmatch(code) for code in codes)
    if unreadable:
        raise ValueError(f"有 {unreadable} 项不是股票代码。要写成 600519.SH 这样，文件里一行一个。")
    return codes


def shell_prefix(project_root: Path) -> str:
    """What stands before one of this repository's scripts to run it from any folder, with the Python of this server."""
    python = Path(sys.executable)
    return f"cd {shlex.quote(str(project_root))} && {shlex.quote(str(python.relative_to(project_root) if python.is_relative_to(project_root) else python))}"


def command_line(project_root: Path, command_id: str, spec: dict[str, Any], parameters: dict[str, Any]) -> list[str]:
    """The argv of a job. Only the values come from the request.

    An option and its value are one word, so no value can be read as an option.
    """
    entrypoint = spec.get("entrypoint")
    command = (
        [sys.executable, str(project_root / entrypoint)]
        if entrypoint
        else [sys.executable, "-m", "quantagent.cli", command_id]
    )
    for key, value in parameters.items():
        if value is None or key in spec.get("consent_only", ()):
            continue
        option_name = spec.get("option_aliases", {}).get(key, key.replace("_", "-"))
        if key in spec["flags"]:
            if value:
                command.append(f"--{option_name}")
            elif key in spec.get("dual_boolean_options", ()):
                command.append(f"--no-{option_name}")
        else:
            text = ",".join(map(str, value)) if isinstance(value, list) else str(value)
            command.append(f"--{option_name}={text}")
    return command


#: What each page may start, with the parameters it sends and no others.
#: ``flags``: options without a value; everything else takes one.
#: ``output_homes``: the runtime folders its results may go into, as something new.
#: ``beside_output``: endings of files the command adds next to its output.
#: ``control``: the request must confirm it. ``consent_only``: confirmed here but
#: not passed on, because the script always goes online and has no such option.
COMMANDS: dict[str, dict[str, Any]] = {
    "run-full-real-training-v7": {
        "type": "strategy-pipeline",
        "required": {"market_panel_path", "labels_path", "output_dir"},
        "allowed": {
            # A pilot scope makes the difference between an hours-long
            # all-or-nothing run and a run an operator can validate first.
            "symbols", "symbols_file",
            "market_panel_path", "labels_path", "output_dir", "sector_map_path",
            "fundamentals_root", "valuation_path", "disclosures_path",
            "synthesized_factors_path", "factor_library",
            "model", "horizons", "primary_horizon", "split_mode", "n_splits",
            "horizon_blend_method",
            "require_gpu", "top_k", "max_weight_per_name", "max_sector_weight",
            "max_turnover", "objective", "weighting", "initial_cash",
            "benchmark_symbol", "acceptance_max_drawdown",
            "acceptance_min_sharpe", "top_k_candidates",
            "stock_selection_modes", "fundamental_selection_mode",
            "fundamental_selection_threshold", "fundamental_blend_weight",
            "fundamental_threshold_candidates", "fundamental_blend_candidates",
            "selection_max_candidates", "selection_min_oos_days",
            "selection_min_holdout_days", "max_pbo",
            "min_dsr_probability", "max_spa_pvalue",
            "factor_screening_mode", "objective_excess_weight",
            "objective_annual_weight", "objective_drawdown_weight",
            "do_t_mode", "minute_panel_path",
        },
        "flags": {"require_gpu"},
        "path_inputs": {
            "market_panel_path", "labels_path", "sector_map_path",
            "synthesized_factors_path",
            "fundamentals_root", "valuation_path", "disclosures_path",
            "minute_panel_path", "symbols_file",
        },
        "path_outputs": {"output_dir"},
        "output_homes": ("reports/strategy_studio",),
        "option_aliases": {
            "market_panel_path": "market-panel",
            "labels_path": "labels",
            "sector_map_path": "sector-map",
            "synthesized_factors_path": "synthesized-factors",
            "valuation_path": "valuation",
            "disclosures_path": "disclosures",
            "max_weight_per_name": "max-weight",
            "max_sector_weight": "max-sector",
        },
        "choices": {
            "factor_library": {"all_reviewed", "basic", "alpha101", "alpha181", "cicc_ashare80"},
            "model": {"ridge", "ft_transformer"},
            "split_mode": {"rolling", "expanding"},
            "objective": {"max_expected_alpha", "mean_variance", "min_variance"},
            "weighting": {"equal", "rank", "softmax"},
            "factor_screening_mode": {"off", "evaluate_only", "pretrain"},
            "fundamental_selection_mode": {"auto", "fixed", "off"},
            "do_t_mode": {"off", "intraday", "daily_swing", "both"},
            "horizon_blend_method": {
                "adaptive_oos",
                "balanced",
                "short_tactical",
                "long_fundamental",
                "primary_only",
            },
        },
    },
    "synthesize-factors-v7": {
        # Two options stay off this list on purpose. ``memory_path`` reads like
        # an input but the loop appends to it, so a caller could write lines
        # into any runtime file, the hash-chained trial ledger included.
        # ``rd_agent=false`` selects the old genetic search, which records no
        # trials at all.
        "type": "factor-discovery",
        "required": {"market_panel_path", "output_dir"},
        "allowed": {
            "market_panel_path", "labels_path", "output_dir",
            "label_column", "rounds", "factors_per_round", "validation_fraction", "min_validation_tstat",
            "fitness_sample_dates", "fitness_sample_symbols", "use_llm", "allow_network",
        },
        "flags": {"use_llm", "allow_network"},
        "path_inputs": {"market_panel_path", "labels_path"},
        "path_outputs": {"output_dir"},
        "output_homes": ("reports/factor_discovery",),
        "option_aliases": {"market_panel_path": "market-panel", "labels_path": "labels"},
        "control": {"allow_network"},
        "conditional_controls": {"allow_network": "use_llm"},
        "credential_providers": {"openai"},
    },
    "search-factor-fusion": {
        "type": "fusion-search",
        "required": {"factor_panel_path", "forward_returns_path", "factor_names", "output_dir"},
        "allowed": {
            "factor_panel_path", "forward_returns_path", "factor_names", "output_dir",
            "forward_column", "horizon_days", "top_k", "n_folds", "transaction_cost_bps",
            "include_genetic", "random_controls", "single_factor_baselines",
        },
        "flags": {"include_genetic"},
        "path_inputs": {"factor_panel_path", "forward_returns_path"},
        "path_outputs": {"output_dir"},
        "output_homes": ("reports/fusion",),
        # `n_trials` is intentionally absent: it is derived from the enumerated
        # search space so an operator cannot deflate their own Sharpe ratio.
        "dual_boolean_options": {"include_genetic"},
    },
    "fetch-tickflow-daily": {
        "type": "data",
        "entrypoint": "scripts/fetch_tickflow_daily_klines.py",
        "required": {"symbols", "start_date", "end_date", "output", "allow_network"},
        "allowed": {"symbols", "start_date", "end_date", "output", "allow_network"},
        "flags": {"allow_network"},
        "path_inputs": set(),
        "path_outputs": {"output"},
        "output_homes": ("data/imported",),
        "control": {"allow_network"},
        "consent_only": {"allow_network"},
        "credential_providers": {"tickflow"},
    },
    "build-akshare-market-panel-v7": {
        "type": "data",
        # Without ``output_root`` the command replaces the manifest of the live
        # panel in runtime/data/v7/manifests, whatever ``output`` says.
        "required": {"symbols", "start_date", "end_date", "output_root", "output", "allow_network"},
        "allowed": {"symbols", "start_date", "end_date", "output_root", "output", "allow_network"},
        "flags": {"allow_network"},
        "path_inputs": set(),
        "path_outputs": {"output_root", "output"},
        "output_homes": ("data/imported",),
        "control": {"allow_network"},
    },
    "record-tickflow-quotes": {
        "type": "data",
        "entrypoint": "scripts/record_tickflow_quotes.py",
        "required": {"symbols", "allow_network"},
        "allowed": {"symbols", "loop_seconds", "max_iterations", "allow_network"},
        "flags": {"allow_network"},
        "path_inputs": set(),
        "path_outputs": set(),
        "fixed_outputs": ("runtime/data/v7/silver/tick_snapshots",),
        "control": {"allow_network"},
        "consent_only": {"allow_network"},
        "credential_providers": {"tickflow"},
    },
    "data-manager-transfer": {
        "type": "data",
        "entrypoint": "scripts/data_manager_transfer.py",
        "required": {"operation", "source", "output"},
        "allowed": {"operation", "source", "output", "date_column", "symbol_column", "start_date", "end_date", "symbols"},
        "flags": set(),
        "path_inputs": {"source"},
        "path_outputs": {"output"},
        "output_homes": ("data/imported", "exports"),
        "beside_output": (".manifest.json",),
        "control": set(),
        "choices": {"operation": {"import", "export"}},
    },
}


class JobManager:
    def __init__(
        self,
        settings: ApiSettings,
        events: EventBroker | None = None,
        on_success: Callable[[], None] | None = None,
        connection_environment: Callable[[set[str] | tuple[str, ...]], dict[str, str]] | None = None,
    ) -> None:
        self.settings = settings
        self.events = events
        self.on_success = on_success
        self.connection_environment = connection_environment
        self.state_path = settings.jobs_root / "jobs.json"
        self._lock = RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._cancel_requested: set[str] = set()
        self._load()

    def submit(
        self,
        job_type: str,
        command_id: str,
        parameters: dict[str, Any],
        *,
        labels: dict[str, str] | None = None,
        previous: JobRecord | None = None,
    ) -> dict[str, Any]:
        spec, normalized = self._validate(job_type, command_id, parameters)
        job_id = f"job_{uuid4().hex[:16]}"
        log_path = self.settings.jobs_root / f"{job_id}.log"
        outputs = _required_output_evidence(self.settings, spec, normalized)
        record = JobRecord(
            id=job_id,
            type=job_type,
            status="queued",
            commandId=command_id,
            createdAt=_now(),
            message="queued",
            logPath=project_relative(self.settings, log_path),
            outputPaths=outputs,
            parameters=dict(normalized),
            labels=dict(labels or {}),
            retryOf=_chain(previous) if previous else None,
            attempt=previous.attempt + 1 if previous else 1,
            outputEvidenceBaseline=_output_evidence_snapshot(self.settings, outputs),
            statusPath=project_relative(self.settings, self.settings.jobs_root / f"{job_id}.status.json"),
        )
        with self._lock:
            # Checked and registered in one step: a double click must not start
            # two jobs that write to the same place.
            self._refuse_overwrite(spec, normalized, previous)
            self._jobs[job_id] = record
            self._persist()
        self._emit(record)
        Thread(target=self._run, args=(job_id, command_id, normalized, spec, log_path), daemon=True).start()
        return self._public(record)

    def retry(self, job_id: str) -> dict[str, Any]:
        """Re-submit a finished job with exactly the parameters it ran with.

        Re-running is the normal response to a transient failure, and doing it
        by hand means re-typing a parameter set nobody kept. The new job records
        which attempt it is and which job it descends from, so a chain of
        retries stays legible instead of looking like unrelated runs.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status not in TERMINAL_STATUSES:
                raise ValueError(
                    f"job {job_id} is {record.status}; only a finished job can be retried"
                )
            if record.status not in RETRYABLE_STATUSES:
                # A retry replays the same parameters into the same output
                # directory. For a run that already produced a conclusion that
                # would overwrite its evidence and reproduce the same answer;
                # a new experiment belongs in a new run directory.
                raise ValueError(
                    f"job {job_id} finished as {record.status}; retrying would overwrite its "
                    "evidence with an identical run. Launch a new run from the strategy instead."
                )
            if not record.parameters:
                raise ValueError(
                    f"job {job_id} predates parameter capture and cannot be replayed; "
                    "resubmit it from the page that created it"
                )
        return self.submit(record.type, record.commandId, dict(record.parameters), labels=record.labels, previous=record)

    def validate(self, job_type: str, command_id: str, parameters: dict[str, Any]) -> dict[str, Any]:
        spec, normalized = self._validate(job_type, command_id, parameters)
        self._refuse_overwrite(spec, normalized, None)
        outputs = _required_output_evidence(self.settings, spec, parameters)
        warnings = ["GPU availability is checked by the training process"] if parameters.get("require_gpu") else []
        if command_id == "synthesize-factors-v7":
            warnings.append("Factor discovery writes research candidates only; registration and training remain separate human-gated steps")
            if parameters.get("use_llm"):
                warnings.append("LLM network execution is armed for this research job")
        if command_id == "run-full-real-training-v7":
            warnings.extend([
                "End-to-end strategy pipeline remains research/paper only; no live order route is enabled",
                "Acceptance objectives are evaluated from persisted OOS and backtest artifacts, never promised in advance",
            ])
        return {
            "valid": True,
            "type": job_type,
            "commandId": command_id,
            "entrypoint": spec.get("entrypoint") or "quantagent.cli",
            "outputPaths": outputs,
            "warnings": warnings,
        }

    def _validate(
        self,
        job_type: str,
        command_id: str,
        parameters: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Live-order intent is refused before anything else happens: before the
        # command is resolved, before parameters are normalised, and before a
        # JobRecord exists. Checking later would mean an intent to trade real
        # money had already been routed or queued by the time it was refused.
        reject_live_intent(
            {"job_type": job_type, "command_id": command_id, "parameters": parameters},
            where="job submission",
        )

        spec = COMMANDS.get(command_id)
        if spec is None or spec["type"] != job_type:
            raise ValueError(f"command {command_id!r} is not allowed for {job_type}")
        unknown = set(parameters) - set(spec["allowed"])
        if unknown:
            raise ValueError(f"unsupported parameters: {sorted(unknown)}")
        missing = {
            key for key in spec.get("required", set())
            if parameters.get(key) in (None, "", [])
        }
        if missing:
            raise ValueError(f"missing required parameters: {sorted(missing)}")
        for key, choices in spec.get("choices", {}).items():
            value = parameters.get(key)
            if value is not None and value not in choices:
                raise ValueError(f"{key} must be one of {sorted(choices)}")
        conditional_controls = spec.get("conditional_controls", {})
        for control_key in spec.get("control", set()):
            trigger_key = conditional_controls.get(control_key)
            required = trigger_key is None or parameters.get(trigger_key) is True
            if required and parameters.get(control_key) is not True:
                raise ValueError(f"{control_key} must be explicitly confirmed")
        if "tickflow" in spec.get("credential_providers", ()) and _is_locked(self.settings.runtime_root / _PRICE_UPDATE_LOCK):
            raise ValueError("早上的行情更新还在用 TickFlow，它每分钟只有 10 次请求。等更新结束再试。")
        normalized = self._normalize_parameters(spec, parameters)
        return spec, normalized

    def _refuse_overwrite(self, spec: dict[str, Any], parameters: dict[str, Any], previous: JobRecord | None) -> None:
        """The commands replace whatever is at their output without asking, so the place has to be free."""
        for path in _own_outputs(self.settings, spec, parameters):
            obstacle = self._obstacle(path, previous)
            if obstacle:
                raise ValueError(obstacle)

    def _obstacle(self, path: str, owner: JobRecord | None) -> str | None:
        """Why ``path`` may not be written, replaced or deleted, or None.

        The one rule for a new job, a retry and a deletion. A place belongs to the
        last job sent there, for as long as it holds exactly what that job left.
        """
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if owner and (job is owner or (_chain(job) == _chain(owner) and job.attempt < owner.attempt)):
                continue
            taken = next((other for other in job.outputPaths if overlaps(Path(path), Path(other))), None)
            if taken and job.status not in TERMINAL_STATUSES:
                return f"任务 {job.id} 正在写 {taken}，等它结束再试。"
            if taken:
                return f"{taken} 是任务 {job.id} 的结果，这里不会动它。"
        location, _, _ = _declared_output_path(self.settings, path)
        if not _has_content(location):
            return None
        if owner is None:
            return f"{path} 已经有内容，任务不会覆盖它。请换一个新的输出位置。"
        if (owner.outputsAtEnd or {}).get(path) != _output_evidence_snapshot(self.settings, [path])[path]:
            return f"{path} 和任务结束时留下的不一样，或者当时没有记录，所以这里不会动它。确实不要了，请到服务器上删除。"
        return None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._public(record)
                for record in sorted(self._jobs.values(), key=lambda item: item.createdAt, reverse=True)
            ]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return self._public(record) if record else None

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status in TERMINAL_STATUSES:
                raise ValueError(f"job {job_id} already finished with status {record.status}")
            target = _live_process(record) if record.pid else None
            was_paused = record.status == "paused"
            self._cancel_requested.add(job_id)
            if target is None:
                record.status = "cancelled"
                record.message = "cancelled before process start"
                record.finishedAt = _now()
            else:
                record.status = "cancelling"
                record.message = "termination requested"
            self._persist()
            public = self._public(record)
        self._emit(record)
        if target is not None:
            try:
                terminate_tree(*target, was_paused=was_paused)
            except ProcessLookupError:
                pass  # it ended by itself in the meantime
        return public

    def pause(self, job_id: str) -> dict[str, Any]:
        """Suspend a running job's process without losing its progress.

        Uses SIGSTOP rather than termination so a long search can yield the
        machine to a higher-priority run and then continue from where it was.
        The process keeps its memory, so a paused job still holds RAM and GPU
        allocations — this is a scheduling control, not a resource release.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status != "running":
                raise ValueError(f"job {job_id} is {record.status}, only a running job can be paused")
            target = _live_process(record)
            try:
                signal_tree(*target, signal.SIGSTOP)
            except OSError as exc:
                raise ValueError(f"could not pause job {job_id}: {exc}") from exc
            record.status = "paused"
            record.message = "paused by operator; process suspended, memory retained"
            self._persist()
            public = self._public(record)
        self._emit(record)
        return public

    def resume(self, job_id: str) -> dict[str, Any]:
        """Continue a paused job from exactly where it was suspended."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status != "paused":
                raise ValueError(f"job {job_id} is {record.status}, only a paused job can be resumed")
            target = _live_process(record)
            try:
                signal_tree(*target, signal.SIGCONT)
            except OSError as exc:
                raise ValueError(f"could not resume job {job_id}: {exc}") from exc
            record.status = "running"
            record.message = "resumed by operator"
            self._persist()
            public = self._public(record)
        self._emit(record)
        return public

    def purge(self, job_id: str, *, delete_outputs: bool = False) -> dict[str, Any]:
        """Take a finished job off the list, with its log and, when asked, what it wrote."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            self._require_ended(record)
            removed = self.delete_outputs([job_id]) if delete_outputs else []
            del self._jobs[job_id]
            self._persist()
        for ending in ("log", "status.json"):
            (self.settings.jobs_root / f"{job_id}.{ending}").unlink(missing_ok=True)
        return {"id": job_id, "status": "purged", "removedOutputs": removed}

    def delete_outputs(self, job_ids: list[str]) -> list[str]:
        """Delete what these finished jobs wrote: all of it, or nothing and the reason.

        The lock is held throughout, so no retry can start in a place being cleared.
        """
        with self._lock:
            paths: list[str] = []
            for job_id in job_ids:
                record = self._jobs.get(job_id)
                if record is None:
                    raise ValueError(f"任务 {job_id} 的记录已经不在，没法确认它写出的文件有没有变过，所以不会删除。")
                self._require_ended(record)
                for path in _placed(record):
                    obstacle = self._obstacle(path, record)
                    if obstacle:
                        raise ValueError(obstacle)
                    paths.append(path)
            removed = []
            for path in paths:
                location, _, _ = _declared_output_path(self.settings, path)
                if not location.exists():
                    continue
                try:
                    shutil.rmtree(location) if location.is_dir() else location.unlink()
                except OSError as exc:
                    raise ValueError(f"{path} 没有全部删掉：{exc}") from exc
                removed.append(path)
            return removed

    @staticmethod
    def _require_ended(record: JobRecord) -> None:
        if record.status not in TERMINAL_STATUSES:
            raise ValueError("任务还没有结束，请先停止它。")

    def logs(self, job_id: str, limit: int = 500) -> list[str]:
        with self._lock:
            record = self._jobs.get(job_id)
        if record is None or not record.logPath:
            return []
        path = safe_project_path(self.settings, record.logPath)
        if not path.exists():
            return []
        return tail_lines(path, max(1, limit))

    def stream(self, job_id: str, position: int = 0) -> Iterator[str]:
        """Server-sent events until the job ends: its log from ``position`` on, and the word for its state.

        The id of a line is the position after it. A browser that lost the connection
        sends back the last one, and gets what it missed instead of the whole log.
        """
        path = self.settings.jobs_root / f"{job_id}.log"
        while True:
            record = self.get(job_id)
            if record is None:
                yield f"event: error\ndata: {json.dumps({'message': 'job not found'})}\n\n"
                return
            terminal = record["terminal"]
            if path.exists():
                with path.open("rb") as handle:
                    handle.seek(position)
                    chunk = handle.read()
                for line in chunk.splitlines(keepends=True):
                    if not terminal and not line.endswith((b"\n", b"\r")):
                        break  # still being written
                    position += len(line)
                    text = json.dumps({"line": line.decode("utf-8", errors="replace").rstrip()}, ensure_ascii=False)
                    yield f"id: {position}\nevent: log\ndata: {text}\n\n"
            yield f"event: status\ndata: {json.dumps({'status': record['status']})}\n\n"
            if terminal:
                return
            time.sleep(1.0)

    def _run(
        self,
        job_id: str,
        command_id: str,
        parameters: dict[str, Any],
        spec: dict[str, Any],
        log_path: Path,
    ) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or job_id in self._cancel_requested or record.status == "cancelled":
                return
        # `startedAt` is stamped here, but the job is not reported as `running`
        # until its process is registered below. Flipping the status first left a
        # window where an operator could see "running" and have pause rejected
        # for having no process to signal.
        self._update(job_id, status="starting", startedAt=_now(), progress=0.0, message="starting")
        command = command_line(self.settings.project_root, command_id, spec, parameters)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        status_path = self.settings.jobs_root / f"{job_id}.status.json"
        status_path.unlink(missing_ok=True)
        # The command is wrapped by a supervisor that records the real exit code
        # to disk. Its argv is fixed here; the job's own argv is passed through
        # unchanged after `--`.
        # Invoked by path, deliberately outside the `services.quant_api`
        # namespace: an operator restarting the API with
        # `pkill -f services.quant_api` would otherwise kill the supervisors of
        # every running job along with it.
        supervised = [
            sys.executable,
            str(JOB_SUPERVISOR),
            "--status-file",
            str(status_path),
            "--job-id",
            job_id,
            "--",
            *command,
        ]
        # Capture immediately before spawn, not merely when the request was
        # queued. This is the attempt boundary that survives an API restart.
        evidence_outputs = _required_output_evidence(self.settings, spec, parameters)
        self._update(
            job_id,
            outputEvidenceBaseline=_output_evidence_snapshot(
                self.settings,
                evidence_outputs,
            ),
        )
        try:
            # The child writes straight to the log file rather than through a
            # pipe this process must keep draining. With a pipe, an API restart
            # left the training process blocked on a full 64KB buffer forever —
            # a job that looked "running" but could never progress again.
            handle = log_path.open("w", encoding="utf-8")
            with handle:
                handle.write(f"$ {' '.join(command)}\n")
                handle.flush()
                with self._lock:
                    # In one step with a cancellation: either it came first and
                    # nothing starts, or it will find this process to stop.
                    if job_id not in self._jobs or job_id in self._cancel_requested:
                        return
                    process = subprocess.Popen(
                        supervised,
                        cwd=self.settings.project_root,
                        env=self._process_environment(spec),
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        # Its own session, so restarting or interrupting the API
                        # does not take a multi-hour training down with it.
                        start_new_session=True,
                    )
                    record.pid = process.pid
                    record.processStartTicks = process_start_ticks(process.pid)
                    record.status = "running"
        except OSError as exc:
            self._update(
                job_id, status="failed", finishedAt=_now(), message="failed to start",
                error=str(exc),
                failure={
                    "code": "spawn_failed",
                    "title": "无法启动任务进程",
                    "detail": str(exc),
                    "remediation": "确认 Python 环境与入口脚本存在，然后重试。",
                    "retryable": True,
                    "logTail": [],
                    "exitCode": None,
                    "signal": None,
                },
            )
            return

        self._update(job_id, message="running", lastOutputAt=_now())
        self._supervise(
            job_id,
            process=process,
            log_path=log_path,
            status_path=status_path,
            spec=spec,
            parameters=parameters,
        )

    # ------------------------------------------------------------------
    # supervision
    # ------------------------------------------------------------------

    def _supervise(
        self,
        job_id: str,
        *,
        process: subprocess.Popen | None,
        log_path: Path,
        status_path: Path,
        spec: dict[str, Any],
        parameters: dict[str, Any],
        pid: int | None = None,
        start_ticks: int | None = None,
    ) -> None:
        """Follow a job to completion, whether we spawned it or adopted it.

        An adopted job passes ``process=None`` and is followed by PID instead;
        the record's own ``adopted`` flag is what the UI reads.
        """
        position = 0
        next_sample = 0.0
        worker_pid: int | None = None
        worker_ticks: int | None = None
        while True:
            # Asked first, so that what the supervisor wrote before it ended is read below.
            ended = not process_is_alive(pid, start_ticks) if process is None else process.poll() is not None
            if worker_pid is None:
                worker_pid = self._read_worker_pid(status_path)
                if worker_pid is not None:
                    worker_ticks = process_start_ticks(worker_pid)
                    self._update(job_id, workerPid=worker_pid, workerStartTicks=worker_ticks)
            position = self._drain_log(job_id, log_path, position)
            monotonic = time.monotonic()
            if monotonic >= next_sample:
                next_sample = monotonic + RESOURCE_SAMPLE_SECONDS
                self._sample_resources(job_id, worker_pid or pid or (process.pid if process else None))
            if ended:
                if worker_pid == pid or not process_is_alive(worker_pid, worker_ticks):
                    break
                # Only the supervisor was killed. The job is the command it started: follow
                # that one, whose exit code nobody will see.
                process, pid, start_ticks = None, worker_pid, worker_ticks
                self._update(job_id, adopted=True, message=ORPHAN_MESSAGE)
            time.sleep(POLL_SECONDS)

        # A final drain: the last lines are usually the ones that explain the end.
        position = self._drain_log(job_id, log_path, position)
        with self._lock:
            cancelled = job_id in self._cancel_requested
        exit_code, observed = self._resolve_exit_code(process, status_path)
        self._finalize(
            job_id,
            exit_code=exit_code,
            exit_observed=observed,
            cancelled=cancelled,
            log_path=log_path,
            spec=spec,
            parameters=parameters,
        )

    def _resolve_exit_code(
        self,
        process: subprocess.Popen | None,
        status_path: Path,
    ) -> tuple[int | None, bool]:
        """Prefer the supervisor's on-disk record; fall back to our own wait()."""
        status = _read_json(status_path)
        if isinstance(status, dict) and status.get("state") in {"exited", "start_failed"}:
            code = status.get("exitCode")
            if isinstance(code, int):
                return code, True
        if process is not None:
            return process.returncode, process.returncode is not None
        return None, False

    def _read_worker_pid(self, status_path: Path) -> int | None:
        status = _read_json(status_path)
        if isinstance(status, dict):
            worker = status.get("workerPid")
            if isinstance(worker, int):
                return worker
        return None

    def _drain_log(self, job_id: str, log_path: Path, position: int) -> int:
        """Read new log bytes and turn structured lines into job state."""
        if not log_path.exists():
            return position
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(position)
                chunk = handle.read()
                position = handle.tell()
        except OSError:
            return position
        if not chunk:
            return position
        changes: dict[str, Any] = {"lastOutputAt": _now()}
        last_text = ""
        for line in chunk.splitlines():
            text = line.strip()
            if not text:
                continue
            last_text = text
            event = _parse_event_line(text)
            if event is None:
                continue
            if event.get("verdict") in TERMINAL_VERDICTS:
                changes["verdict"] = event["payload"]
            if event.get("progress") is not None:
                changes["progress"] = event["progress"]
            if event.get("stage"):
                changes["stage"] = event["stage"]
                changes["stages"] = self._advance_stage(
                    job_id,
                    stage=str(event["stage"]),
                    message=str(event.get("message") or ""),
                    progress=event.get("progress"),
                )
            if event.get("message"):
                changes["message"] = str(event["message"])[:240]
        # Even unstructured output is evidence the job is alive; showing the last
        # line beats showing "running" for an hour with no other signal.
        changes.setdefault("message", last_text[:240] or "running")
        self._update(job_id, **changes)
        return position

    def _advance_stage(
        self,
        job_id: str,
        *,
        stage: str,
        message: str,
        progress: float | None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            record = self._jobs.get(job_id)
            stages = list(record.stages) if record else []
        now = _now()
        if stages and stages[-1]["id"] == stage:
            stages[-1].update({"message": message or stages[-1].get("message"), "progress": progress})
            return stages
        if stages:
            stages[-1]["completedAt"] = now
            stages[-1]["status"] = "completed"
        stages.append({
            "id": stage,
            "label": STAGE_LABELS.get(stage, stage),
            "startedAt": now,
            "completedAt": None,
            "status": "running",
            "message": message,
            "progress": progress,
        })
        return stages

    def _sample_resources(self, job_id: str, pid: int | None) -> None:
        if not pid:
            return
        sample = sample_process(pid, now=_now())
        if sample is not None:
            self._update(job_id, resources=sample.to_dict())

    def _finalize(
        self,
        job_id: str,
        *,
        exit_code: int | None,
        exit_observed: bool,
        cancelled: bool,
        log_path: Path,
        spec: dict[str, Any],
        parameters: dict[str, Any],
        end_seen: bool = True,
    ) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record and end_seen:
                record.outputsAtEnd = _output_evidence_snapshot(self.settings, _placed(record))
            stages = list(record.stages) if record else []
            verdict = dict(record.verdict) if record and record.verdict else None
            output_baseline = dict(record.outputEvidenceBaseline) if record else {}
        for stage in stages:
            if stage.get("completedAt") is None:
                stage["completedAt"] = _now()
                stage["status"] = "completed" if exit_code == 0 else "stopped"

        if cancelled:
            self._update(
                job_id, status="cancelled", finishedAt=_now(), stages=stages,
                message=CANCELLED_MESSAGE,
                exitCode=exit_code, exitStatusObserved=exit_observed,
            )
            return
        if exit_code == 0:
            required_outputs = _required_output_evidence(
                self.settings,
                spec,
                parameters,
            )
            missing_outputs = _missing_output_evidence(
                self.settings,
                required_outputs,
            )
            if missing_outputs:
                if stages:
                    stages[-1]["status"] = "stopped"
                    stages[-1]["message"] = "declared output evidence missing"
                failure = JobFailure(
                    code="output_evidence_missing",
                    title="任务退出为 0，但未产出声明的证据",
                    detail="; ".join(missing_outputs),
                    remediation="检查输出参数、磁盘权限与运行日志后重试；空目录不能证明任务完成。",
                    retryable=True,
                    log_tail=_read_tail(log_path, 80)[-40:],
                    exit_code=0,
                )
                self._update(
                    job_id,
                    status="failed",
                    finishedAt=_now(),
                    stages=stages,
                    message=failure.title,
                    error=failure.detail,
                    failure=failure.to_dict(),
                    exitCode=0,
                    exitStatusObserved=exit_observed,
                )
                return
            baseline_keys: list[str] = []
            for value in required_outputs:
                try:
                    _, evidence_key, _ = _declared_output_path(self.settings, value)
                    baseline_keys.append(evidence_key)
                except ValueError:
                    baseline_keys.append(str(value))
            has_complete_baseline = all(
                key in output_baseline for key in baseline_keys
            )
            if required_outputs and not has_complete_baseline:
                if stages:
                    stages[-1]["status"] = "stopped"
                    stages[-1]["message"] = "output freshness baseline unavailable"
                failure = JobFailure(
                    code="output_freshness_unknown",
                    title="任务退出为 0，但无法证明产物属于本次尝试",
                    detail="; ".join(
                        f"{value}:freshness_baseline_missing" for value in required_outputs
                    ),
                    remediation=(
                        "该记录来自旧版或损坏的 supervisor 边界；请从原策略发起新运行，"
                        "不要把已有非空文件当作本次成功证据。"
                    ),
                    retryable=True,
                    log_tail=_read_tail(log_path, 80)[-40:],
                    exit_code=0,
                )
                self._update(
                    job_id,
                    status="failed",
                    finishedAt=_now(),
                    stages=stages,
                    message=failure.title,
                    error=failure.detail,
                    failure=failure.to_dict(),
                    exitCode=0,
                    exitStatusObserved=exit_observed,
                )
                return
            stale_outputs = (
                _unchanged_output_evidence(
                    self.settings,
                    required_outputs,
                    output_baseline,
                )
                if required_outputs
                else []
            )
            if stale_outputs:
                if stages:
                    stages[-1]["status"] = "stopped"
                    stages[-1]["message"] = "declared output evidence is stale"
                failure = JobFailure(
                    code="output_evidence_stale",
                    title="任务退出为 0，但没有本次尝试的新证据",
                    detail="; ".join(stale_outputs),
                    remediation=(
                        "检查 worker 是否在当前尝试中原子更新了全部声明产物；"
                        "重试不得复用上一次的非空文件作为成功证据。"
                    ),
                    retryable=True,
                    log_tail=_read_tail(log_path, 80)[-40:],
                    exit_code=0,
                )
                self._update(
                    job_id,
                    status="failed",
                    finishedAt=_now(),
                    stages=stages,
                    message=failure.title,
                    error=failure.detail,
                    failure=failure.to_dict(),
                    exitCode=0,
                    exitStatusObserved=exit_observed,
                )
                return
            if self.on_success is not None:
                try:
                    self.on_success()
                except Exception:
                    pass
            self._update(
                job_id, status="succeeded", finishedAt=_now(), progress=1.0, stages=stages,
                message="completed; runtime catalog invalidated",
                exitCode=0, exitStatusObserved=exit_observed, failure=None,
            )
            return
        lines = _read_tail(log_path, 400)
        verdict = verdict or _own_verdict(lines)
        # The exit code decides. Where nobody saw it, the run's own word does.
        conclusion = _VERDICT_BY_EXIT_CODE.get(exit_code) if exit_observed else (verdict or {}).get("verdict")
        if conclusion is not None:
            if self.on_success is not None:
                try:
                    self.on_success()
                except Exception:
                    pass
            self._update(
                job_id, finishedAt=_now(), stages=stages,
                exitCode=exit_code, exitStatusObserved=exit_observed, **_concluded(conclusion, verdict),
            )
            return

        if not exit_observed:
            failure = JobFailure(
                code="exit_status_unknown",
                title="任务在服务重启期间结束，退出状态未知",
                detail=(
                    "进程在本 API 进程之外结束，没有留下退出码。"
                    "下方日志尾部是它最后写出的内容。"
                ),
                remediation="根据日志判断是否已完成；要重跑，请回到原来的页面重新开始。",
                retryable=True,
                log_tail=lines[-40:],
                exit_code=None,
            )
        else:
            failure = diagnose(lines, exit_code=exit_code, cancelled=False)
        self._update(
            job_id,
            status="failed",
            finishedAt=_now(),
            stages=stages,
            message=failure.title,
            error=failure.detail,
            failure=failure.to_dict(),
            exitCode=exit_code,
            exitStatusObserved=exit_observed,
        )

    def _process_environment(self, spec: dict[str, Any]) -> dict[str, str]:
        environment = {name: value for name, value in os.environ.items() if not holds_secret(name)}
        providers = set(spec.get("credential_providers", set()))
        if providers and self.connection_environment is not None:
            environment.update(self.connection_environment(providers))
        return environment

    def _normalize_parameters(self, spec: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key, value in parameters.items():
            if value is None:
                normalized[key] = None
            elif key in spec["flags"]:
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be true or false")
                normalized[key] = value
            elif key in spec["path_inputs"] | spec["path_outputs"]:
                if not isinstance(value, str) or any(character in value for character in "\x00\n\r"):
                    raise ValueError(f"{key} must be one path")
                if key in spec["path_outputs"]:
                    path, _, has_symlink = _declared_output_path(
                        self.settings, str(value)
                    )
                    if has_symlink:
                        raise ValueError(f"output path cannot be a symlink: {key}")
                    runtime = Path(os.path.abspath(self.settings.runtime_root))
                    if not any(runtime / home in path.parents for home in spec["output_homes"]):
                        homes = " 或 ".join(f"runtime/{home}" for home in spec["output_homes"])
                        raise ValueError(f"这个任务的结果只能放在 {homes} 里的新位置。")
                    if len(os.fsencode(path)) > MAX_PATH_BYTES or any(
                        len(os.fsencode(part)) > MAX_NAME_BYTES for part in path.parts
                    ):
                        raise ValueError("输出位置的名字太长，请换一个短一些的。")
                else:
                    path = input_path(self.settings, value)
                    if not path.exists():
                        raise ValueError(f"input path does not exist: {key}")
                    if key == "symbols_file" and not stock_codes(None, path):
                        raise ValueError("股票清单里没有代码。")
                normalized[key] = str(path)
            else:
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, bool) or not isinstance(item, (str, int, float)):
                        raise ValueError(f"{key} takes text or numbers")
                    if not re.fullmatch(r"[\w.,:+/ -]*", str(item)):
                        raise ValueError(f"unsupported characters in {key}")
                if key == "symbols" and not stock_codes(",".join(map(str, value)) if isinstance(value, list) else str(value)):
                    raise ValueError("没有股票代码。")
                normalized[key] = value
        return normalized

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            for key, value in changes.items():
                setattr(record, key, value)
            self._persist()
        self._emit(record)

    def _emit(self, record: JobRecord) -> None:
        if self.events is None:
            return
        self.events.publish(
            topic=f"jobs:{record.id}",
            event_type="job.status",
            payload={"job": {"id": record.id, "status": record.status}},
            source="quant_api.jobs",
            correlation_id=record.id,
        )

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self._jobs = {}
            return
        known = {item.name for item in fields(JobRecord)}
        self._jobs = {}
        for item in payload:
            if not isinstance(item, dict) or "id" not in item:
                continue
            # Records written by older builds lack the newer fields; drop unknown
            # keys rather than refusing to load the entire history.
            self._jobs[item["id"]] = JobRecord(**{k: v for k, v in item.items() if k in known})
        for record in list(self._jobs.values()):
            if record.status in ACTIVE_STATUSES:
                self._recover(record)
        self._persist()

    def _recover(self, record: JobRecord) -> None:
        """Reconcile one in-flight job against reality after an API restart.

        Three outcomes, in order of how much we actually know:
        the supervisor recorded an exit code (finalize from it); the process is
        demonstrably still running (re-adopt and keep following it); or neither
        (say the exit status is unknown instead of inventing "failed").
        """
        job_id = record.id
        status_path = (
            safe_project_path(self.settings, record.statusPath)
            if record.statusPath
            else self.settings.jobs_root / f"{job_id}.status.json"
        )
        log_path = (
            safe_project_path(self.settings, record.logPath)
            if record.logPath
            else self.settings.jobs_root / f"{job_id}.log"
        )
        spec = COMMANDS.get(record.commandId) or {"path_outputs": set()}
        status = _read_json(status_path)
        exit_code = status.get("exitCode") if isinstance(status, dict) else None
        state = status.get("state") if isinstance(status, dict) else None
        cancelled = record.status == "cancelling"
        if cancelled:
            self._cancel_requested.add(job_id)

        if state in {"exited", "start_failed"} and isinstance(exit_code, int):
            record.status = "running"  # so _finalize's transition is meaningful
            Thread(
                target=self._finalize,
                args=(job_id,),
                kwargs={
                    "exit_code": exit_code,
                    "exit_observed": True,
                    "cancelled": cancelled,
                    "log_path": log_path,
                    "spec": spec,
                    "parameters": record.parameters,
                    "end_seen": False,
                },
                daemon=True,
            ).start()
            return

        worker_pid = status.get("workerPid") if isinstance(status, dict) else None
        if isinstance(worker_pid, int):
            record.workerPid = worker_pid
        # Follow whichever half of the pair is still alive. The supervisor can
        # die while the training it started keeps running for hours, and a
        # workstation that declared that training dead would be lying about the
        # most expensive thing on the machine.
        follow_pid, follow_ticks = None, None
        if process_is_alive(record.pid, record.processStartTicks):
            follow_pid, follow_ticks = record.pid, record.processStartTicks
        elif process_is_alive(record.workerPid, record.workerStartTicks):
            follow_pid, follow_ticks = record.workerPid, record.workerStartTicks
        if follow_pid is not None:
            record.adopted = True
            record.message = (
                "已在服务重启后重新接管该进程"
                if follow_pid == record.pid
                else ORPHAN_MESSAGE
            )
            Thread(
                target=self._supervise,
                args=(job_id,),
                kwargs={
                    "process": None,
                    "log_path": log_path,
                    "status_path": status_path,
                    "spec": spec,
                    "parameters": record.parameters,
                    "pid": follow_pid,
                    "start_ticks": follow_ticks,
                },
                daemon=True,
            ).start()
            return

        if cancelled:
            record.status, record.finishedAt, record.message = "cancelled", _now(), CANCELLED_MESSAGE
            return
        lines = _read_tail(log_path, 400)
        verdict = _own_verdict(lines)
        if verdict is not None:
            for name, value in _concluded(verdict["verdict"], verdict).items():
                setattr(record, name, value)
            record.finishedAt = record.finishedAt or _now()
            return

        record.status = "failed"
        record.finishedAt = _now()
        failure = JobFailure(
            code="lost_after_restart",
            title="服务重启后该任务的进程已不存在",
            detail=(
                "API 重启时该任务仍在运行，重启后进程已消失且没有留下退出码，"
                "因此无法断定它是完成还是中断。"
            ),
            remediation="查看日志尾部与输出目录判断进度；要重跑，请回到原来的页面重新开始。",
            retryable=True,
            log_tail=lines[-40:],
            exit_code=None,
        )
        record.failure = failure.to_dict()
        record.error = failure.detail
        record.message = failure.title
        record.exitStatusObserved = False

    def _persist(self) -> None:
        # A per-write temp name: supervision threads and recovery threads persist
        # concurrently, and a shared "jobs.tmp" meant one thread's rename could
        # delete the file another was about to rename.
        with self._lock:
            snapshot = [asdict(record) for record in self._jobs.values()]
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_name(f"jobs.{os.getpid()}.{uuid4().hex[:8]}.tmp")
        try:
            temp.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(self.state_path)
        except OSError:
            temp.unlink(missing_ok=True)
            raise

    def _public(self, record: JobRecord) -> dict[str, Any]:
        data = asdict(record)
        for private in ("logPath", "outputEvidenceBaseline", "outputsAtEnd", "processStartTicks", "statusPath"):
            data.pop(private)
        data["terminal"] = record.status in TERMINAL_STATUSES
        data["elapsedSeconds"] = _elapsed_seconds(record)
        if record.failure and record.failure.get("code") in LOG_CODES:
            # In the words of today's rules, and a rule written since may know the cause; one known then is not lost.
            read = diagnose(record.failure.get("logTail") or [], exit_code=record.failure.get("exitCode"))
            if read.code != UNCLASSIFIED.code or record.failure["code"] == UNCLASSIFIED.code:
                data["failure"] = read.to_dict()
                data["message"] = read.title  # every list says the same reason
        # A first answer for the buttons. Asking for either compares the files.
        with self._lock:
            latest = not any(_chain(job) == _chain(record) and job.attempt > record.attempt for job in self._jobs.values())
        seen = record.outputsAtEnd is not None
        data["canRetry"] = bool(
            latest and record.status in RETRYABLE_STATUSES and record.parameters and record.commandId in COMMANDS
            and (seen or not any(_has_content(_declared_output_path(self.settings, path)[0]) for path in _placed(record)))
        )
        data["canDeleteOutputs"] = latest and seen and any(
            state["kind"] in ("file", "directory") for state in record.outputsAtEnd.values())
        return data


def _elapsed_seconds(record: JobRecord) -> float | None:
    if not record.startedAt:
        return None
    started = _parse_time(record.startedAt)
    if started is None:
        return None
    end = _parse_time(record.finishedAt) if record.finishedAt else datetime.now(timezone.utc)
    if end is None:
        return None
    return round((end - started).total_seconds(), 1)


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_tail(path: Path, limit: int) -> list[str]:
    """Last `limit` lines without loading a multi-gigabyte log into memory."""
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        window = min(size, 512 * 1024)
        with path.open("rb") as handle:
            handle.seek(size - window)
            data = handle.read(window)
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    if window < size:
        text = text.split("\n", 1)[-1]
    return text.splitlines()[-limit:]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_event_line(line: str) -> dict[str, Any] | None:
    """Extract progress, stage, message and verdict from one output line.

    Commands publish structured JSON lines; anything else is treated as plain
    output. The previous implementation read only `progress` and then used the
    entire raw JSON blob as the human-facing message, which is why the UI could
    never say which stage a run was in.
    """
    text = line.strip()
    bracket = re.search(r"\[(\d+)\s*/\s*(\d+)\]", text)
    if bracket and int(bracket.group(2)) > 0:
        return {
            "progress": min(0.99, int(bracket.group(1)) / int(bracket.group(2))),
            "stage": None,
            "message": text[:240],
        }
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    event: dict[str, Any] = {"progress": None, "stage": None, "message": None}
    if str(payload.get("verdict")) in TERMINAL_VERDICTS:
        event["verdict"] = payload["verdict"]
        event["payload"] = payload
    value = payload.get("progress")
    if isinstance(value, (int, float)):
        event["progress"] = min(1.0, max(0.0, float(value)))
    else:
        for current_key, total_key in (
            ("batch", "total_batches"),
            ("iteration", "total_iterations"),
            ("rows_written", "total_rows"),
            ("fold", "total_folds"),
        ):
            current, total = payload.get(current_key), payload.get(total_key)
            if isinstance(current, (int, float)) and isinstance(total, (int, float)) and total > 0:
                event["progress"] = min(0.99, max(0.0, float(current) / float(total)))
                break
    if isinstance(payload.get("stage"), str):
        event["stage"] = payload["stage"]
    if isinstance(payload.get("message"), str):
        event["message"] = payload["message"]
    return event if any(value is not None for value in event.values()) else None


def _own_verdict(lines: list[str]) -> dict[str, Any] | None:
    """What a run printed as its own conclusion, if it came that far."""
    events = (_parse_event_line(line) for line in reversed(lines))
    return next((event["payload"] for event in events if event and "payload" in event), None)


def _concluded(conclusion: str, verdict: dict[str, Any] | None) -> dict[str, Any]:
    """The fields of a run that ended itself, which is no failure.

    ``blocked``: the configuration could not answer its own question, and nothing
    was measured. ``rejected``: a pre-registered gate refused the candidate, and the
    evidence is intact.
    """
    title = "配置无法执行该研究协议" if conclusion == "blocked" else "研究闸门否决了该候选"
    verdict = verdict or {"verdict": conclusion, "title": title, "reasons": []}
    return {"status": conclusion, "verdict": verdict, "message": verdict.get("title") or title, "progress": 1.0, "failure": None}
